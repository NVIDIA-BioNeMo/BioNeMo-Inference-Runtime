---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
{}
---

# Architecture

## About BioNeMo Inference Runtime Architecture

BioNeMo Inference Runtime (BioIR) is NVIDIA's Python library for accelerating
biomolecular structure model inference on NVIDIA GPUs. It targets specialized
operations that general-purpose inference stacks do not fully optimize,
including Pairformer and Evoformer stacks, triangle operations, pairwise
attention, diffusion transformers, and atom-level modules.

BioIR supports complete structure-prediction pipelines and reusable optimized
modules. Both paths stay in PyTorch: models remain ordinary `nn.Module`s, with
no engine build, export step, or separate build artifact between a checkpoint
and the forward pass.

This page maps those product workflows to the data pipeline and optimized
modules, then explains three levels of acceleration, configuration flow, and
repository layout. For use cases, start with the [overview][overview]. For model
and GPU coverage, refer to the [support matrix][support-matrix]. For the calling
surface, refer to the [API reference][api].

## Two Inference Workflows

Choose a workflow based on whether BioIR runs the complete prediction path or
supplies optimized building blocks to your architecture:

- **Workflow 1—run end-to-end structure prediction.** Run any supported folding
  model (listed in the [support matrix][support-matrix]) from biomolecular
  inputs. BioIR writes the resulting PDB or mmCIF structures. Start with [the
  end-to-end folding pipeline](#workflow-1-the-end-to-end-folding-pipeline) and
  run it with [`build_workflow`][api].
- **Workflow 2—accelerate a custom model.** Keep your architecture and replace
  matching components with BioIR modules such as a Pairformer stack, diffusion
  transformer, or Evoformer. Your complete model does not need to belong to a
  supported end-to-end family. Start with [optimized modules for custom
  models](#workflow-2-optimized-modules-for-custom-models), then follow the
  conversion process in [Accelerate a Custom Model][custom-model].

These workflows map to the repository's model packages. Workflow 1 runs the
folding stages in `bionemo_ir/experimental/workflows/tasks/folding/` over a
family's data path and compute path, both in `bionemo_ir/models/<family>/`.
Workflow 2 uses the compute path and shared layers in `bionemo_ir/_torch/`
without the pipeline.

To add a native model implementation, follow [Port a Model to
BioIR](../advanced/port-model.md). That contributor workflow builds the
network from BioIR components and connects a data pipeline when requested.

## How BioIR Accelerates

BioIR accelerates three levels of computation. The remaining acceleration
sections describe one or more of these levels.

1. **Kernel.** Inference-only custom kernels address recurring structure-model
   patterns such as outer product mean, pair-weighted averaging, gated sigmoid,
   fused layer normalization, and dual GEMMs. BioIR implements supported paths
   with NVIDIA CuTeDSL and other CUDA kernels. Refer to [fused
   operations](#fused-ops).
2. **Module and layer.** NVIDIA CUDA graphs accelerate supported modules.
   Attention backends, fused projections, and chunking optimize work inside
   layers. Refer to [what `optimize()` does](#what-optimize-actually-does) and
   [attention backends](#attention-backends).
3. **Pipeline.** The orchestration layer overlaps raw input loading,
   featurization, the neural forward pass, and output writing. It also scales
   independent predictions across GPU replicas. Refer to [the end-to-end folding
   pipeline](#workflow-1-the-end-to-end-folding-pipeline).

Kernel and module optimizations apply to both workflows because they are
properties of the modules themselves. Pipeline optimization applies only to
Workflow 1.

## Workflow 1: The End-to-End Folding Pipeline

End-to-end inference runs through five stages, with an optional collector stage
in front. Ray maps them onto a distributed
[Ray Data][ray-data] pipeline; the serial executor runs the same stage UDFs
sequentially in one process. The stages serve every supported model — per-model
behavior comes from a factory registry, not from branching inside them.

```mermaid
flowchart TD
    IN[InputRequest JSON<br/>FASTA / A3M MSA] --> C["CollectorStage<br/>(optional)"]
    C --> P[ParserStage]
    P --> T[TokenizerStage]
    T --> F[FeatureGeneratorStage]
    F --> E[ProgramStage / FoldingEngine]
    E --> W[WriterStage]
    W --> OUT[PDB / mmCIF<br/>scores JSON]
```

| Stage                       | Turns                                    | Into                     | Source                       |
| --------------------------- | ---------------------------------------- | ------------------------ | ---------------------------- |
| `CollectorStage` (optional) | `InputRequest` without MSAs or templates | `InputRequest` with them | `stage.py` / `collectors/`   |
| `ParserStage`               | `InputRequest` + files                   | parsed records           | `parser_stage.py`            |
| `TokenizerStage`            | parsed records                           | token context            | `tokenizer_stage.py`         |
| `FeatureGeneratorStage`     | token context                            | feature dict of tensors  | `feature_generator_stage.py` |
| `ProgramStage`              | feature dict                             | `FoldingOutput`          | `stage.py` / `engine.py`     |
| `WriterStage`               | `FoldingOutput`                          | PDB / mmCIF + scores     | `writer_stage.py`            |

**Collector (optional).** Off unless `WorkflowConfig.collectors` is non-empty.
When enabled, it runs before `prep_stages` and fills missing external inputs
such as protein MSAs, paired MSAs, templates, or custom plugin data. It
deduplicates identical fetches across a batch window, streams completed rows
into downstream CPU/GPU stages on `pipelined`, supports atomic disk caching,
and never replaces inputs the request already carries. Refer to
[Fill MSAs and Templates with Collectors][collectors].

**Parser.** Materializes what the request references: FASTA through
`data/parsers/fasta.py`, A3M MSAs through `data/parsers/a3m.py`.
`FileContentCache` deduplicates by MD5 content hash and by path, so a file or
inline block shared by several requests is read and stored once.

**Tokenizer.** Runs a set of context generators, merges their outputs with a
merger function, then applies optional transforms. Model-family metadata (CCD
paths, `mol_dir` for the ligand-capable models) is threaded in through stage
metadata.

**Feature generator.** Runs feature generators, merges their outputs with the
context, then applies collators to assemble the final batch tensors.

**Folding engine.** Delegates to `FoldingEngine` in `engine.py`,
which builds the `nn.Module`, moves it to the device, calls `optimize` when an
`AcceleratedConfig` dict is present, runs the forward pass under
`torch.inference_mode()`, then the postprocessor. Under Ray, replicas are
placed one per GPU (`ParallelismMode.REPLICA`), so the forward pass is the
parallelism unit.

**Writer.** Serializes each `FoldingOutput` to disk. Default format is PDB
(`pdb_writer.py`); configure `format=["pdb", "cif"]` to also emit mmCIF
(`cif_writer.py`) from the same coordinates in one pass. Scores
(pLDDT, pTM, ipTM, PAE) go in a JSON payload. `scores` and `output_paths` are
JSON-encoded **strings**, so PyArrow sees one column type across rows.

### Ray and Serial Processors

`build_workflow` takes a `WorkflowConfig` and selects the executor from
`execution.backend`:

- `backend="ray"` → `Processor`, running the stages as a distributed Ray Data
  pipeline. This is the throughput path.
- `backend="pipelined"` (default) → `PipelinedSerialProcessor`
  (`workflows/processor/pipelined.py`). Inference stays on the calling thread;
  CPU preparation runs on a worker thread alongside inference. Device outputs
  buffer for the entire call; writer work starts after all device batches
  succeed, so an engine exception leaves no partial writer output. Output
  order and per-row errors match the inline processor.
- `backend="inline"` → `SerialProcessor`, running every stage sequentially on
  the calling thread.

The staged Ray layout exists to hide latency and scale the bottleneck: the
CPU-bound stages (parse, tokenize, featurize, write) overlap with GPU inference,
and the engine stage scales independently by adding replicas. Omitting
`EngineStageConfig.compute` under Ray automatically sizes one replica per
visible GPU. Per-row timings under Ray are therefore not comparable to serial
numbers — use serial to ask "what does the model cost?" and Ray to ask "what
does the system deliver?".

## Workflow 2: Optimized Modules for Custom Models

You do not have to adopt a supported model to get the acceleration. The layers
below are plain `nn.Module`s with their own configs, so a custom architecture
can construct one, remap its weights, and swap it in for the equivalent module.
The step-by-step conversion — config mapping, `state_dict` remapping, adapter
shims, numerics checks — is in [Accelerate a Custom Model][custom-model].

### Transformer Primitives

`_torch/layers/` is the primitive layer — attention, triangle nodes,
transitions, normalization, linear projections, outer product mean, pair
averaging, conditioning, position encoders. Nothing in it is model-specific; a
family picks the pieces it needs and wires them in `modeling.py`.

`_torch/layers/transformers/` composes those into the stacks a family assembles
from:

| Module                         | Stacks                                                                    |
| ------------------------------ | ------------------------------------------------------------------------- |
| `pairformer.py`                | `PairformerModule` (V1/V2 layers), `PairformerNoSeqModule`                |
| `evoformer.py`                 | `EvoformerStack`, `EvoformerBlock`                                        |
| `msa_module.py`                | `MSAModuleStack`                                                          |
| `template_pair.py`             | `TemplatePairStack`                                                       |
| `diffusion_transformer.py`     | `DiffusionTransformerLayer` + `Boltz` / `OpenFold3` / `Protenix` variants |
| `atom.py`                      | `AtomTransformer`, `AtomAttentionEncoder`, `AtomAttentionDecoder`         |
| `blocks.py`                    | `ConditionedTransformerBlock`, `PairUpdateBlock`                          |
| `local_latents_transformer.py` | `LocalLatentsTransformer`                                                 |

Only `transformers/__init__.py` re-exports a public surface (`EvoformerStack`,
`PairformerModule`, `ConditionedTransformerBlock`, `PairUpdateBlock`,
`BoltzDiffusionTransformer`, `OpenFold3DiffusionTransformer`,
`LocalLatentsTransformer`). By contrast, `layers/__init__.py` exports nothing,
so import primitives directly from their module.

### Modules, Adapters, and Weight Conversion

The reusable layers live under `_torch/layers/`, composite stacks under
`_torch/layers/transformers/`, and family-specific glue under
`_torch/modules/<family>/`. Assembling a model is mostly a wiring exercise over
the [primitives above](#transformer-primitives).

The cost of sharing them is that upstream checkpoints do not map key for key —
the optimized modules fuse projections that upstream keeps separate. Two
consequences:

- Composite modules expose their own `load_weights(weights)` instead of relying
  on `load_state_dict`. `recursive_calling_load_weights` in
  `_torch/utils.py` walks the tree depth-first and calls it where
  present.
- Converters are per component, not per model. `models/convert_utils.py` holds
  shared building-block helpers (`convert_hf_*` and `get_*_weights`,
  re-exported by `models/boltz1/convert.py`) for Boltz-style checkpoints; model
  families that share that layout reuse them rather than reimplementing them.
  New conversion code is needed only for a genuinely different layout.

Checkpoints themselves resolve through `hubs/`: `load_weights` tries
the local hub, then Hugging Face, unless `hub=` pins one. `hubs/metadata.py`
handles CCD/mol archives and the cache directory
(`BIOIR_CACHE`). Refer to [model weights][model-weights].

## Acceleration

The kernel and module levels above, in detail. There is a single supported
inference path — `torch` — so compute-heavy submodules route to accelerated
implementations chosen by config fields that
`get_pretrained_config` resolves once, subtree by subtree. Because those are
plain config fields you can override them: set them on the config after the
pretrained config is built, then pass it through `engine_kwargs["config"]`.
Which GPUs take the accelerated path is in the
[support matrix][support-matrix].

Two mechanisms deliver it, and they are selected at different moments:
**attention backends** are named in the config and resolved when a module is
constructed; **fused ops** are picked by a getter at call-setup time from the
GPU, dtype, and shape. Neither is `optimize()`.

```mermaid
flowchart TB
    subgraph C["Construction — once per engine"]
        PC["get_pretrained_config(model_name)"]
        PC -->|"backend names + dtypes"| CFG["config tree"]
        CFG --> BUILD["ModelClass(config)"]
        BUILD -->|"create_attention(name)"| BOUND["backend class bound<br/>into each attention layer"]
    end

    subgraph R["Forward pass — every call"]
        FW["model(feed_dict, **runtime_args)"]
        FW --> STACK["Pairformer / Evoformer /<br/>diffusion + atom transformers"]
        STACK --> PRIM["primitive layers<br/>TriangleAttention, TriangleMultiplicationNode,<br/>OuterProductMean, AdaLN, Transition"]
        PRIM --> ATT["attention call<br/>(backend already bound)"]
        PRIM --> GET["get_*_op(dtype, shape)"]
    end

    BOUND -.-> ATT
    ATT --> KC["CuTeDSL kernel"]
    ATT --> KE["cuEquivariance"]
    ATT --> KS["SDPA / VANILLA"]

    GET -->|"SM + dtype + shape supported"| KC
    GET --> KT["Triton kernel"]
    GET -->|"otherwise"| KP["PyTorch reference"]
```

The dotted edge is the point of the diagram: the attention backend is decided
in the left box and merely *used* on the right, while the fused-op getter
decides on every call. Both bottom out in the same set of implementations, and
both have a PyTorch path to fall back to.

### Attention Backends

`_torch/attention_backend/` is a small dispatcher over two attention shapes,
`AttentionType.TRIANGLE` and `AttentionType.PAIRWISE`. Every backend computes
the same function; the choice affects speed and memory, not results.

| Name      | Triangle | Pairwise | Notes                                              |
| --------- | -------- | -------- | -------------------------------------------------- |
| `VANILLA` | yes      | yes      | pure-PyTorch reference                             |
| `SDPA`    | yes      | yes      | `torch.nn.functional.scaled_dot_product_attention` |
| `CUEQUIV` | yes      | —        | cuEquivariance, needs `cuequivariance_ops_torch`   |
| `CuTeDSL` | yes      | yes      | left-mask kernel, half precision only              |

Names are literal strings and the casing matters — `CuTeDSL`, not `CUTEDSL`.
An unknown name raises `ValueError` listing the valid ones. Which name
auto-selection picks for a given GPU and dtype is the
[support matrix][support-matrix]; the mechanism is what matters here:

1. `auto_select_triangle_attention_backend(dtype)` and
   `auto_select_pairwise_attention_backend(dtype)` return a backend *name*
   from the GPU's SM version and the dtype.
2. `get_pretrained_config` calls them **once** and pushes the result into the
   subtrees with `set_triangle_attention_backend` /
   `set_pairwise_attention_backend`. Trunk, template module, structure module,
   and confidence module are set independently.
3. Some submodules keep a portable backend regardless of what auto-selection
   returned, where a windowed or otherwise incompatible layout requires it.
4. `get_attention_backend(name, type)` resolves the name to a class and
   `create_attention(...)` instantiates it when the module is built.

Because the choice is a plain config field, overriding it is a one-line edit
(`config.trunk.set_triangle_attention_backend("SDPA")`) applied after the
pretrained config is built.

Sequence-local atom attention on prepared pair biases can also run on a windowed
attention backend, which the layer picks rather than the config.
`enable_window_attention` asks
`auto_select_window_attention_backend(dtype, head_dim, n_queries, n_keys, device)`
for a name, again whenever the module moves, and
`create_window_attention(name, n_queries, n_keys)` binds it. Layers without one,
and calls it does not serve, keep the pairwise backend.

One consequence worth knowing: the **mask representation is
backend-dependent**. `precompute_pair_masks` / `precompute_single_masks` build
the per-row mask once before the layer loop rather than per layer, and what
they produce differs — an additive bias of shape `[B, I, 1, 1, J]` for the
default backends, versus an `int32` count of valid KV positions per row for the
left-mask kernel. A registry keyed by backend name (`register_precompute_*`)
supplies the right one.

### Fused Ops

`_torch/custom_ops/` holds the fused operations the layers call — one package
per op, each exposing a single `get_*_op` getter. Which ops exist and which
GPUs take the fused path is the [fused-kernel table][support-matrix]; the
contract is what matters here.

A getter takes the dtype and problem shape and returns **either** the fused
callable **or** the PyTorch reference, so the call site is unconditional — no
`if fused:` in `_torch/layers/`, and an unsupported GPU degrades instead of
failing. Unlike an attention backend, this is decided per call, not by the
config tree. Per-shape tuning is JSON, overridable with
`BIOIR_TUNED_CONFIG_FOLDER`.

The fused implementations ship precompiled, without source.
`CUTEDSL_FORCE_CUBIN=1` makes a checkout that still has sources take the
packaged path, reproducing what a released artifact executes.

### What `optimize()` Actually Does

`optimize()` selects nothing about kernels — it is the **CUDA-graph path**.
A `GraphRegion` captures one repeated call in place, so the model keeps its
modules and state-dict keys; a region whose config carries a policy captures
by default. `optimize()` re-enables regions (every region when called without
configs) and can replace a region's policy. A key that names no region
raises.

```mermaid
flowchart TB
    CFG["engine_kwargs['accelerated_configs']<br/>dict[str, AcceleratedConfig]"]
    CFG --> OPT["model.optimize(configs)"]
    OPT --> ROLE{"every key names a GraphRegion<br/>role or path?"}
    ROLE -->|no| ERR["raise — a typo is never<br/>read as 'nothing to do'"]
    ROLE -->|yes| ENABLE["enable each region,<br/>under the key's policy if given"]
    ENABLE --> RUN["capture once per shape,<br/>then replay the graph"]
    RUN -.->|"capture or replay fails"| EAGER["run that shape eagerly"]
```

Three things follow:

- **Regions are declared.** A model names its regions in `GRAPH_REGIONS`
  (`"trunk"`, `"diffusion_module"`, `"confidence_pairformer"`); a submodule
  inside a region, such as the diffusion token transformer, is captured as
  part of it.
- **Opting out is per region.** `config.disable_cuda_graphs()` keeps every
  region eager; a `None` policy in the model config, or `enabled = False` on a
  live region, keeps one region eager without a global switch.
- **Capture follows repeated compute.** Boltz-1/2, OpenFold3, and Protenix
  capture diffusion across sampling steps. Boltz-2, OpenFold3, and Protenix
  also capture recycle trunks and repeated confidence Pairformers. OpenFold2
  / AlphaFold2 capture the recycle trunk, including extra-MSA and Evoformer;
  structure generation stays outside.
- **A graph is keyed on every input leaf.** Tensor shapes, dtypes and
  strides enter the key, and so do non-tensor values. A region that takes a
  feature dict lists the keys it reads in its policy's `feature_kwargs`, so
  request metadata and unread tensors, such as MSA rows in a denoising step,
  cannot recapture a same-shape graph. A same-shape capture that differs only
  in nested non-tensor values logs a warning naming them.

### Where the Memory Savings Come From

Lower GPU memory pressure is a side effect of the same three levels, not a
separate feature. Three mechanisms account for most of it:

- **Fused ops never materialize the intermediates their eager equivalents do.**
  Pair-weighted averaging is the clearest case: the unchunked PyTorch reference
  builds the full intermediate that fusing exists to avoid
  (`custom_ops/pair_weighted_averaging/_config.py`).
- **Output-row chunking bounds peak activations.** Pair activations are
  `O(N^2)`, so `_torch/utils/auto_chunk.py` slices position-wise ops along an
  output dimension and concatenates the results, capping internal activations at
  the chunk size while leaving the dense result unchanged. The threshold scales
  with the square root of total device memory — 2560 residues on an 80 GB GPU —
  and engages only above it.
- **Masks are built once and sized to the backend.** `precompute_pair_masks` /
  `precompute_single_masks` run before the layer loop rather than per layer, and
  the left-mask kernel takes an `int32` count of valid KV positions per row
  instead of the `[B, I, 1, 1, J]` additive bias the default backends need.

To port these patterns onto a module of your own rather than adopt a BioIR
layer, refer to the [pairwise memory optimization patterns][mem-opt].

## Config Propagation

Model configs (`BaseConfig`) and workflow configs
(`WorkflowConfig`, `FoldingEngineSpec`, `FoldingStagesSpec`, `ExecutionSpec`,
and `*StageConfig`) are two trees. How they are laid out, what propagates, and
how they meet at the engine is in [config architecture][config].

`BaseConfig` in `configs/base.py` is a pydantic model with
`extra = "allow"`, so a family adds fields without touching the base. Shared
settings propagate **by value** down the tree, through `_recursive_set` and the
`set_*` helpers (`set_dtype`, `set_max_seq_len`, …). Reference fields — one
sub-config pointing at another's field — are not supported. That is the
assumption that most often surprises a first reader.

Class defaults are not what a run uses. The engine stage takes the model config
from `engine_kwargs["config"]` when you supply one, and otherwise calls the
model class's `get_pretrained_config(model_name)` (refer to
`engine_stage.py`). That method — in `modeling.py`, not
`config.py` — is where a family sets its real dtypes and per-subtree execution
settings. Read a class default as the value *before* the pretrained config
runs.

## Internals

Below this line is implementation detail. It matters when you are extending
BioIR or debugging it, and not before.

### Registry and Factory Model

Per-model components resolve through `registry.py`, not through
conditionals in the stages. Each family defines its factories in
`bionemo_ir/models/<family>/factory.py`. Every built-in factory subclasses
`ModelComponentsFactory`, the contract in
`bionemo_ir/experimental/workflows/components.py`, and exposes
`get_model_class`, `get_default_runtime_args`, and
`get_supported_model_names`. Folding factories add the multi-stage hooks
(`get_tokenizer`, `get_feature_factory`, `get_postprocessor`), design
factories add the task-adapter hooks (`get_featurizer`,
`build_postprocessor`, `create_model`, `capabilities`, `validate_args`), and
scoring factories combine whichever hooks their pipeline uses.
`register_all_factories` runs as an import side effect of `import bionemo_ir`,
so the registry is populated before any stage runs. A factory imports its
components and its network only when asked for them, so registering every
model loads no network.

Registered factories: `OpenFold2Factory`, `OpenFold2MultimerFactory`,
`Boltz1Factory`, `Boltz2Factory`, `Boltz2AffinityFactory`, `OpenFold3Factory`,
`ProtenixFactory`, and `RFProteinaFactory`.

`OptimizedModuleSetterMixin` scopes isolated Triton compilers to model
construction. It wraps the constructor of every model class that uses it,
including subclasses that extend or inherit a constructor, so construction
through `FoldingEngine` and direct construction behave alike, and every
registered model class must use the mixin. Code that builds other modules can
enter `model_construction_scope()` itself. On a cold
cache, the scope starts up to four workers, and the constructor queues each
kernel configuration and goes on; the workers compile the queue in parallel, and
each kernel loads from the disk cache when first used. Nested construction
shares the workers of its thread. A warm cache starts no worker. Construction
loads the remaining kernels and stops its workers before it returns, and a
failed construction stops them at once. A worker that fails to compile a
configuration keeps serving, and that configuration retries once in a one-shot
process. A worker that times out or breaks its replies stops for the rest of the
construction; a timed-out configuration compiles in-process rather than wait out
a second timeout, and once no worker is left the rest compile one-shot.
After a construction that compiled cold configurations, one worker
stays up for the kernels the first requests build lazily. Each caller still
waits for its own kernels, but no longer starts an interpreter per
configuration. Concurrent callers start more workers, up to the same limit. A
worker never creates a CUDA context and stops after 120 seconds idle; a later
cold configuration starts a new one. It exits when the process that started it
closes its pipe, and on Linux the kernel also kills it mid-compile when that
process dies.
The same scope folds each TriMul node's KF weights once, from the weights the
node holds when its constructor returns, rather than on placeholders and again
after each load.

Boltz-1/2 and OpenFold3 default to `recycling_steps=3`,
`num_sampling_steps=200`, `diffusion_samples=1` (OpenFold3 remaps those
Boltz-style names onto its own cycle / rollout knobs). AlphaFold2 / OpenFold2
take no extra runtime args — recycle count comes from the feature axis.

Every key in `FoldingSupportMatrix` (`hubs/support_matrix.py`) is registered to
a factory, though registration does not guarantee a usable end-to-end pipeline.
`ProtenixFactory` supplies a native tokenizer, feature factory, and
postprocessor; it defaults to the release runner's nine recycles (ten trunk
cycles), 200 diffusion steps, and five samples, selecting the highest upstream
ranking score. Generative design models register in `GenerativeSupportMatrix`
(for example `rfproteina` via `RFProteinaFactory`) and expose their model
class (`RFProteina`, implementing `GenerativeModel` directly alongside
`partial_simulation`), featurizer, and postprocessor for `DesignAdapter`.
Forward-scoring models register in `ScoringSupportMatrix` (for example
`boltz-2-affinity` via `Boltz2AffinityFactory`) and expose their model class
(`Boltz2Affinity`), tokenizer, feature factory, featurizer, and postprocessor
for `ScoringAdapter`.

### The Two Halves of a Model Package

A family lives in one package, `bionemo_ir/models/<family>/`, whose two
halves answer different questions.

The **compute path** is how features become coordinates. It holds
`modeling.py` (the top-level module, its `load_weights`,
`get_pretrained_config`), `config.py` (the config tree and
`PRETRAINED_CONFIG_REGISTRY`), and `convert.py` (upstream checkpoint names →
internal ones).

The **data path**, in `components/`, is how a request becomes a feature
dict. For folding and scoring families, it holds subclasses of the base classes
in `bionemo_ir/experimental/workflows/components.py` (context generators,
transforms, feature generators, collators, tokenizer, feature factory,
postprocessor) plus the pydantic `*Spec` objects that declare them in order. For
generative design (`rfproteina/`), it holds the model's featurizer, sampler
schedule, and restore/postprocessor alongside `modeling.py` (`RFProteina`, which
runs directly under `DesignEngine`). Both halves
read `const.py`. The package loads its network only when you use it, so the CPU
stages import `components` without it.

These model families are supported:

| `models/<family>/` | Module classes                  | `components/` | Model keys served                           |
| ------------------ | ------------------------------- | ------------- | ------------------------------------------- |
| `boltz1/`          | `Boltz1`                        | yes           | `boltz-1`                                   |
| `boltz2/`          | `Boltz2`                        | yes           | `boltz-2`                                   |
| `boltz2_affinity/` | `Boltz2Affinity`                | yes (scoring) | `boltz-2-affinity` (`ScoringSupportMatrix`) |
| `openfold2/`       | `OpenFold2`                     | yes           | every `openfold2_*` and `alphafold2_*` key  |
| `openfold3/`       | `OpenFold3`                     | yes           | `openfold3`                                 |
| `protenix/`        | `Protenix`                      | yes           | `protenix-v2`                               |
| `rfproteina/`      | `RFProteina`, `RFProteinaTrunk` | yes (design)  | `rfproteina` (`GenerativeSupportMatrix`)    |

`openfold2/` is one compute path behind many keys: the AlphaFold2 and
AlphaFold2-multimer keys are `OpenFold2` with a different pretrained config,
and the multimer keys additionally get their own tokenizer and feature
factory in the data path.

The split separates data preparation from model execution; both read the family
configuration. Different front ends can drive the same model. To add a data path
for a new family, refer to [Port a Data Pipeline][port-pipeline].

### Conventions in the Data Path

Three conventions carry most of the weight, and all three exist so the declared
pipeline keeps the same shape from one request to the next:

- A generator that does not apply to a request returns `False` from
  `is_enabled()`. Specs are not conditionally dropped from the list.
- Per-request state — the random seed above all — arrives on the `context`
  dict. The feature factory's `pre_init` hook (threaded into both the tokenizer
  and feature-generator stages) runs before the generators and decides what to
  do with it.
- Repetition is a collator, not a loop in the caller. OpenFold2's
  `SampleRepeater` re-runs a sub-list of collators and stacks the results,
  which is how resampling over one context is expressed.

`TokenizerBase` and `FeatureFactoryBase` in
`bionemo_ir/experimental/workflows/components.py` document the order these run
in (`context_generator → merger → transform` and
`pre_init → feature_generator → merger → collator`).

### The Packed `__data__` Column

Between stages, each row's payload is pickled into a single `__data__` column
instead of being spread across typed columns. Folding payloads are deeply
nested and heterogeneous — dicts of tensors, arrays, and Python objects whose
shape varies per model and per request — and handing those to Arrow forces
schema inference that is slow and error-prone. Only `__inference_error__` and
`__record_id` stay as plain top-level columns; they have uniform scalar types.

The terminal writer stage sets `pack_output = False` and emits flat
Arrow-friendly columns, since its output schema is flat. Packing lives in
`workflows/stage.py`; use `unpack_pipeline_row` there to read
packed rows. The same file also records per-stage wall time into
`stage_timing_s` and captures per-row exceptions into `__inference_error__`
rather than failing the batch — a bad request does not take down the run.

## Repository Map

| Path                                               | What lives there                                                                                |
| -------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| `bionemo_ir/experimental/workflows/`               | workflow contracts and programs; component contracts in `components.py`                         |
| `bionemo_ir/experimental/workflows/stage.py`       | stage machinery, shared stage settings, program stage (`ProgramStage`)                          |
| `bionemo_ir/experimental/workflows/processor/`     | executors (`base`, `pipelined`, `utils`)                                                        |
| `bionemo_ir/experimental/workflows/adapter.py`     | `ProcessorAdapter` (`prep -> model -> post`) and adapter registry                               |
| `bionemo_ir/experimental/workflows/config.py`      | `WorkflowConfig`, `ScorerSpec`, and strict section models                                       |
| `bionemo_ir/experimental/workflows/workflow.py`    | `build_workflow`, `Workflow`, `WorkflowScorer`                                                  |
| `bionemo_ir/experimental/workflows/tasks/folding/` | folding stages, `FoldingEngine`, `FoldingAdapter`, `FoldingEngineSpec`                          |
| `bionemo_ir/experimental/workflows/tasks/design/`  | model-agnostic `DesignEngine`, `DesignAdapter`, stages, `DesignMetricsProvider`                 |
| `bionemo_ir/experimental/workflows/tasks/scoring/` | model-agnostic `ScoringEngine`, `ScoringAdapter`, reader and writer stages                      |
| `bionemo_ir/pipeline/`                             | deprecated compatibility proxy for `bionemo_ir.experimental.workflows` and `build_processor`    |
| `bionemo_ir/models/`                               | per family: network, `const.py`, data path (`components/`), `factory.py`                        |
| `bionemo_ir/_torch/`                               | layers, transformers, attention backends, fused ops, graph optimization                         |
| `bionemo_ir/configs/`                              | `BaseConfig`, `AcceleratedConfig`, `EngineConfig`                                               |
| `bionemo_ir/data/`                                 | schemas (`basic`, `design`, `provider`, `scoring`), FASTA/A3M/CIF parsers, writers, `features/` |
| `bionemo_ir/hubs/`                                 | checkpoint and metadata resolution, support matrices                                            |
| `bionemo_ir/runtime/`                              | backend and buffer helpers                                                                      |
| `cpp/`                                             | native extension build (CMake)                                                                  |
| `3rdparty/`                                        | git submodules: pinned upstream references and `cutlass`                                        |
| `examples/`, `tests/`                              | folding and design demos and sample data; CPU/GPU test suites                                   |

## Related

- [Overview][overview] — what BioIR is, who it is for, and how to start.
- [API reference][api] — the calling surface these components sit behind.
- [Config architecture][config] — model configs and pipeline stage configs.
- [Support matrix][support-matrix] — models, GPUs, scope boundaries.
- [Performance benchmarks][benchmarks] — speed, peak memory, and accuracy
  against OSS PyTorch baselines.
- [Model weights][model-weights] — where checkpoints resolve from.
- [Developer guide][devguide] — environment setup, build, tests.
- [Coding guidelines][coding] — the rules this code is written to.
- [Advanced guides][custom-model] — accelerate a custom model, and port and
  validate a new model's data pipeline.
- [Agent skills][nvidia-skills] — install BioIR's published skills
  (`bioir-model-onboard`, `bioir-make-data-pipeline`, `bioir-bench-perf-oss`)
  without cloning this repository; see [docs.nvidia.com/skills][skills-docs]
  for setup instructions, or browse the source playbooks in [`skills/`][skills]
  and [`.agents/skills/`][agent-skills].

[agent-skills]: ../../.agents/skills
[api]: api.md
[benchmarks]: benchmark.md
[coding]: ../coding.md
[collectors]: ../advanced/collect-inputs.md
[config]: config.md
[custom-model]: ../advanced/accelerate-custom-model.md
[devguide]: ../dev.md
[mem-opt]: ../../.agents/skills/scan-mem-opt-patterns/SKILL.md
[model-weights]: model-weights.md
[nvidia-skills]: https://github.com/NVIDIA/skills
[overview]: ../overview.mdx
[port-pipeline]: ../advanced/port-data-pipeline.md
[ray-data]: https://docs.ray.io/en/latest/data/data.html
[skills]: ../../skills
[skills-docs]: https://docs.nvidia.com/skills
[support-matrix]: support-matrix.md
