---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
{}
---

# RFProteína numerical engine

BioIR runs RFProteína's encoder, velocity network, numerical integration and
decoder. The host application owns generation workflows, search, scoring,
sequence constraints, atom selection, motif assignment and structure output,
and runs the same application code on every backend. Choose the public API
based on which part of the computation the application owns:

- `RFProteina.partial_simulation(...)` advances an existing state with the
  optimized feature builder and integrator. A host's BioIR backend uses this
  API for generation, partial diffusion and search.
- `RFProteina.predict_step(...)` evaluates the same network once and returns
  velocities and optional logits. The caller owns integration.
- `RFProteinaTrunk.forward_features(...)` runs the numerical trunk on
  caller-built representations. Use it to change feature preparation,
  integration, autoencoders or readouts independently of BioIR.

## Public API

```python
from bionemo_ir.models.rfproteina import RFProteina, SamplingContext

model = RFProteina.from_reference_state_dicts(
    flow_weights,
    ae_weights,
    simulation_config=simulation_config,
    reference_config=training_nn_config,
    device="cuda",
)
model.configure_graphs()

with SamplingContext.graph_safe(features["padding_mask"].device, seed=42) as rng:
    result = model.partial_simulation(
        features,
        state,
        start_step=0,
        end_step=20,
        ts=ts,
        gt=gt,
        recycle_depths=recycle_depths,
        context=rng,
    )
    resumed = model.partial_simulation(
        features,
        result.state,
        start_step=20,
        end_step=60,
        ts=ts,
        gt=gt,
        recycle_depths=recycle_depths,
        initial_clean=result.clean_prediction,
        context=rng,
    )

decoded = model.decode(resumed.state, features["padding_mask"], can_be_encoded=emit_mask)
```

`features` is the already-tensorized batch. `state` contains `bb_ca` [B, N, 3]
in nanometres and `local_latents` [B, N, latent_dim]. The caller initializes
that state and supplies one time grid `ts` and noise-rate array `gt` per
modality, plus explicit `recycle_depths`. Interval indices are absolute. The
same context continues the random stream across segments. Inputs are not
modified, so branches can share their starting tensors.

Pass the preceding clean prediction to continue self-conditioning. Set
`carry_self_condition=False` when the application intentionally restarts it.
For inverse folding, `target_backbone` supplies the clean backbone whose
forward marginal is resampled during integration.

`partial_simulation` integrates a supplied state, as the host's own simulation
method does. It does not initialize partial diffusion. For that workflow the
application takes the clean state from
`encode(features, generator=rng.generator)`, corrupts it, and chooses the
schedule, then calls this numerical operation. The full interval is the
default; `start_step` and `end_step` allow resuming.

### Single evaluation

Use `predict_step` when the application needs the raw network output before
it updates the state. A BioIR workflow normally calls `advance` to integrate
a segment through `partial_simulation`. Both paths share the feature builder
and trunk, but `predict_step` does not advance the workflow or its schedule.

```python
from bionemo_ir.models.rfproteina import RFProteinaPrediction, SamplingContext

features = model.prepare_batch(batch)
rng = SamplingContext.create(model.device, seed=42)
prediction: RFProteinaPrediction = model.predict_step(
    features, state, times, self_conditioning=previous_clean, recycle_depth=depth, context=rng
)
```

`prepare_batch` accepts a flat mapping or a workflow batch with `features`.
It validates canonical condition names, drops non-tensor metadata and moves
tensors to the model device. Skip this call if the frontend already provides
the model's tensor-only batch and masks. See the
[tensor condition interface](../ref/rfproteina.md#tensor-condition-interface).

`times` maps each state key to a scalar tensor or a tensor of shape `[B]`.
`previous_clean` is `None` on the first call. Read each velocity from
`prediction[modality]["v"]`. The optional `sequence` and `insertion` entries
contain `logits`. The model runs without autograd; a caller cannot backpropagate
through `predict_step`. Reuse `rng` to continue its stream, or pass `seed`
to start an isolated stream for one call.

Prepare each batch once and reuse its tensors. BioIR caches static tracks
for the two most recently used batches. Replacing a tensor or changing its
PyTorch version causes a cache miss. Tensors created in inference mode have
no version counter and bypass this cache. Call `model.reset_graphs()` before
changing weights to release both the tracks and captured graphs.

## Sampler settings

`RFProteinaSimulationConfig` contains numerical parameters only, and the host
supplies it: `from_reference_state_dicts` requires `simulation_config` and has
no fallback. The built-in defaults serve tests and toy examples. They are not
the released sampler settings (`sc_scale_noise`, `t_lim_ode` and `tsr_sigma`
differ, and `tsr_scaled_score_drift` is off), so a rollout that relies on them
follows a different trajectory. Modality and step-parameter names follow the
host's configuration (`bb_ca`, `local_latents`, `sc_scale_noise`, `t_lim_ode`,
`t_lim_ode_below`), so build the config from the host's own mappings:

```python
from bionemo_ir.models.rfproteina.config import (
    RFProteinaModalitySimulationConfig,
    RFProteinaReferenceConfig,
    RFProteinaSimulationConfig,
    RFProteinaVFStepConfig,
)

simulation_config = RFProteinaSimulationConfig(
    **{
        modality: RFProteinaModalitySimulationConfig(
            step=RFProteinaVFStepConfig(**step_params[modality]),
            reference=RFProteinaReferenceConfig(**reference_params[modality]),
        )
        for modality in ("bb_ca", "local_latents")
    }
)
```

`step_params[modality]` holds that modality's step parameters: `sampling_mode`,
`sc_scale_noise`, `t_lim_ode`, `t_lim_ode_below`, `tsr_k`, `tsr_sigma` and, for
the stochastic VF-TSR update, `tsr_scaled_score_drift`.
`reference_params[modality]` holds its reference-noise settings. Keys the
configs do not define raise an error.

## Decoder contract

`decode()` returns `coords` [B, N, 37, 3] in nanometres, `sequence_logits`
[B, N, classes], their `residue_type` argmax [B, N], and, when the checkpoint
has the head, raw `atom_presence_logits` [B, N, 37]. Undecoded tokens have
zero coordinates, residue ID -1 and presence logits of negative infinity.

Sequence conditions remain inputs to the decoder network. The application
applies residue overrides, legal-atom tables, presence thresholds and required
atoms. It also restores conditioned coordinates and formats ligand and motif
outputs. BioIR does not return alternative "complex" or "final" structure views.

## Numerical example

```bash
python examples/design/rfproteina.py \
  --flow /path/to/flow.ckpt --autoencoder /path/to/autoencoder.ckpt \
  --length 128 --seed 42
```

This supplies a toy state and explicit ODE grids, then prints tensor shapes. A
host application provides assembled structures, partial redesign, inverse
folding and search. For an experimental workflow wrapper running
unconditional, partial, best-of-N, and beam-search design with annotated
mmCIF I/O and design metrics, refer to `examples/programs/design_samples.py` and
[Workflows](../ref/workflows.md#design).

## Serving released checkpoints through the design workflow

A service that answers RFD4 requests runs one `build_workflow` call per
request on a model it has loaded once.

- **Loading.** `RFProteina.from_checkpoints(flow, autoencoder,
  use_checkpoint_config=True)` reads the Lightning checkpoints without
  trusting them: tensors are rebuilt, every other global the file names stays
  inert. It then takes what the flow checkpoint recorded about its training
  where the caller passed nothing: the adapter's `lora_alpha` (`cfg_exp.lora`),
  the reference-noise laws (`cfg_exp.product_flowmatcher`) and the network
  settings (`cfg_exp.nn`). The design factory turns this on for
  `checkpoint_path` models; `use_checkpoint_config=False` opts out.
  `read_rfproteina_checkpoint` returns the tensors and the recorded config.
- **Sampler.** `SamplerSpec` holds upstream's inference defaults
  (`inference_base.yaml`). A request changes the step count and the recycle
  bands by assigning `model.sampler`, then passes the loaded model as
  `engine_kwargs={"model": model}`.
- **Partial runs.** `PartialSpec(t=...)` starts at a point of the full plan.
  `SamplerSpec(partial=PartialStartSpec(t_backbone=..., t_latent=...))`, or one
  time with `couple=True`, lays the schedule over `[t, 1]` of each modality
  instead; start the program at `t=0.0`.
- **Metrics.** Use the [design provider](../ref/workflows.md#metrics-providers)
  for scoring and reporting. The service translates request tags into
  `families` and supplies its output names in `structure_metric_names`.
  To retain the former defaults, select `structure`, `reference`, `sequence`,
  `secondary_structure` and `local`. The service controls which local fields
  to publish, including insertion counts.
- **Seeds.** `DesignEngineSpec(rng_mode="compat")` draws from one sequential
  stream per seed, as a service that seeds the process once per request does.
  In `compat` mode, branches and lookahead rollouts share one generator.
  Each draw advances it, so branches receive different noise in call order.
  `rng_mode="rfd4"` gives each initial state, branch and rollout its own
  stream by beam rank, branch and step. Beam search uses the active interval
  boundaries, including the saved step when resuming.
- **Sampler values.** `StepSpec` carries `sc_scale_noise`, `t_lim_ode`,
  `tsr_sigma` and the TSR noise law (`tsr_scaled_score_drift`,
  `tsr_matched_noise`), so a service that pins other step values than the
  released defaults states them in `runtime_args`.
- **Replicates.** `SinglePassSpec(rows=n)` and `PartialSpec(rows=n)` run the
  replicates as the rows of one batched state that share one noise draw.
- **Streams of the feature builder.** On an input with coordinate groups the
  builder permutes the group labels at every trunk pass.
  `engine_kwargs={"permutation_stream": "separate"}` draws them from a stream of
  their own, as a service does that draws them from the process-wide generator.
- **Inputs.** `DesignReaderStageConfig(segment_seed="upstream")` draws the
  lengths of expandable segments as the upstream code does. A file that states
  conditions through `mask_<condition>` columns reads as if it stated them
  under their `condition_` names.
- **Inserted residues.** BioIR fills sequence conditions and probabilities
  across each inserted residue. Upstream exports can leave these values
  unset on unmatched atoms, including the first atom that residue metrics
  read. Atom-level conditions still apply only to matched atoms.
- **Files.** In `DesignWriterStageConfig`, set `include_entities=False` to
  omit the mmCIF entity categories. Set `legacy_annotations=True` to use
  per-atom source labels and the input's legacy mask defaults. The RFD4
  service uses both options together.
- **Network settings.** `noise_align_chirality` comes from the checkpoint's
  recorded config, which says `True` for the released flow checkpoint. A
  service whose older code ran it as `False` states
  `engine_kwargs={"noise_align_chirality": False}`.

## Graphs and reproducibility

`configure_graphs()`, `graph_status()` and `reset_graphs()` control and inspect
the numerical trunk cache. Recycle steps share captured graphs; workflow and
search logic stay outside capture.

Paired backend comparisons require the same seed, input shape, schedule and
recycle depths. Every backend receives the same unbucketed sampling shapes:
compiler length buckets pad inside the native trunk, after random draws and
features, and BioIR pads inside its trunk only for kernel alignment.
Floating-point kernels can still produce different trajectories and search
selections after identical random draws.

## Migration

The removed `redesign()` and `inverse_fold()` workflows and structure-output
helpers belong to the host application. Replace `RFProteinaPredictionOutput`
and its materialized views with simulation results and raw decoder tensors.
Replace `advance_segment` with `partial_simulation` and `encode_clean_state`
with `encode`; supply `ts`, `gt` and `recycle_depths` explicitly. Replace
imports from the internal RFProteina package root with imports from the
module that defines each symbol. The public entry points remain under
`bionemo_ir.models.rfproteina`; detailed configuration and weight conversion
remain in its `config` and `convert` modules.

## Frontend-owned heads and features

Pass a PyTorch `heads` module to `RFProteina.from_reference_state_dicts` to keep
readout computation in the frontend. It implements
`forward(single, pair, padding_mask, emit_masks)` and declares `requires_pair`.
A rollout passes the masks it integrates with as `emit_masks`: `bb_ca` marks the
generated tokens and `local_latents` the tokens whose latents it emits, so the
readout and the sampler cannot disagree. The module receives unpadded features;
a requested pair is the final trunk pair, before recycle projection. Heads run
outside the captured trunk. Single-only heads do not retain or copy the final
pair. The engine owns and loads the supplied module in the trunk dtype,
preserving integer and boolean buffers. Its source weights live under
`nn.heads.`. Caller-owned readouts can replace every released head; trunk shape
inference does not require released head parameter names.

Pass `reference_config` with the training network configuration when using the
optimized feature builder. Conversion rejects source parameters consumed by none
of the responsible components, and checks supported feature order and numerical
settings. Arbitrary code changes with identical weights/configuration still
require numerical parity tests.

### Trunk-only API

A frontend can supply representations directly, without constructing the full
engine. Construct the trunk once, then call it at each denoising step:

```python
import torch
from bionemo_ir.models.rfproteina import RFProteinaTrunk
from bionemo_ir.models.rfproteina.config import trunk_graph_config

trunk = RFProteinaTrunk.from_reference_state_dict(flow_weights, heads=heads, device="cuda")
trunk.trunk_graph.enable(trunk_graph_config())
with torch.inference_mode():
    single_out, pair_out = trunk.forward_features(
        single.to(trunk.dtype), pair.to(trunk.dtype), condition.to(trunk.dtype),
        padding_mask, recycle_depth=3, return_pair=trunk.heads.requires_pair,
    )
    output = trunk.heads(single_out, pair_out, padding_mask, emit_masks)
```

`flow_weights` holds merged native `nn.*` weights; `heads` is the caller's
readout module. Inputs are CUDA tensors: `single` [B, N, token_dim], `pair`
[B, N, N, pair_dim], and boolean `padding_mask` [B, N]. The widths are in
`trunk.config`. `condition` is the raw factory output before the two condition
transitions: [B, N, condition_dim], or [recycle_depth, B, N, condition_dim]
for different conditions at each recycle.
Outputs remain valid after later graph replays. Use `return_pair=False` when the
frontend consumes only single features. Pair output needs two graph variants for
multiple recycles; the standard single-only path uses one per shape.

Feature semantics, integration and readouts are caller-owned here. The tensor
contract and supported trunk architecture still apply. Rebuild the trunk after
changing its weights or architecture.

### Why a host uses partial simulation

The full engine prepares static feature contributions and attention masks once
per interval, then reuses them across steps. Its feature builder writes pairs
directly into the trunk's input buffers. A trunk-only frontend must perform that
work itself. Both APIs expose the same numerical trunk; partial simulation adds
these optimizations without taking ownership of the host's workflow.

In the released-checkpoint H200 comparison, partial simulation reduced warm
request time by 15.7–35.3% at batch 1 and 1.9–7.8% at batch 8 versus a
trunk-only frontend with compiled native features. Six cases covered 100–250
tokens, protein-only, PPI, DNA and enzyme inputs, each with 60 steps and 180
trunk passes. Each pair used the same GPU and inputs, two warmups and four timed
requests, repeated in reverse order. Benefits depend on the frontend and shape.
