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

# RFProteína architecture

RFProteína (RFD4) is a generative protein-design model: one conditional
sampler replaces a per-task pipeline. This page describes what it generates,
the networks that generate it, and the kernels BioIR runs underneath. For the
design tasks and runnable commands, see
[Design Proteins with RFProteína](../advanced/design-with-rfproteina.md).

## What the model generates

RFProteína samples a **product state** of two modalities that share a token
axis of length $N$ and integrate jointly on independent schedules:

$$
X = \bigl(X^{\mathrm{bb}},\, X^{\mathrm{lat}}\bigr), \qquad
X^{\mathrm{bb}} \in \mathbb{R}^{B \times N \times 3}, \qquad
X^{\mathrm{lat}} \in \mathbb{R}^{B \times N \times d_z}
$$

$X^{\mathrm{bb}}$ holds backbone $\mathrm{C}_\alpha$ coordinates.
$X^{\mathrm{lat}}$ holds a per-residue latent of width $d_z$. The latent is the
code space of a separately trained autoencoder, so a frozen decoder maps a
clean $X^{\mathrm{lat}}$ to residue identity and all-atom geometry.

Two consequences drive everything below:

- Sequence is generated, not appended afterwards by a separate inverse-folding
  model, and it co-evolves with the backbone along the whole trajectory.
- The sampler never sees amino acids, only a $d_z$-dimensional continuous
  vector. The same Gaussian-interpolant machinery therefore covers sequence
  and geometry with no discrete-diffusion special case.

## Two networks around one state

Inference runs two networks, shipped as two checkpoints and trained in
sequence rather than jointly. At inference the only shape they share is the
latent width $d_z$.

- **The velocity network** (the LDM checkpoint) is the generative model. It
  maps a noisy product state and a time to a velocity per modality. It is the
  only network inside the sampling loop and is where essentially all inference
  time goes. Its checkpoint also carries the **representation builder**, the
  embedding and projection stack that turns conditioning annotations plus the
  current state into the three tracks the trunk consumes.
- **The autoencoder** (the AE checkpoint) defines what a latent *means*. The
  encoder maps an existing structure to clean latents; the decoder maps clean
  latents plus backbone positions to a sequence and all-atom geometry. Neither
  half runs in the loop.

Shapes below are the released values.

```mermaid
flowchart LR
    subgraph V["Velocity network — LDM checkpoint, in the sampling loop"]
        direction LR
        VIN["noisy state x(t)<br/>time t<br/>static features"] --> RB["representation builder<br/>FP32"]
        RB --> S["single<br/>B × N × 768"]
        RB --> Z["pair<br/>B × N × N × 384"]
        RB --> C["condition<br/>B × N × 256"]
        S --> TR
        Z --> TR
        C --> TR
        TR["velocity trunk — BF16<br/>14 layers, 12 heads<br/>AdaLN pair-biased attention + SwiGLU<br/>pair update every 2nd layer, 7 total"]
        TR --> VB["backbone velocity<br/>B × N × 3"]
        TR --> VL["latent velocity<br/>B × N × 12"]
        TR -.->|"recycle, dᵢ ≤ 6 passes"| RB
    end

    subgraph A["Autoencoder — AE checkpoint, FP32, outside the loop"]
        direction LR
        AIN["atom37 coordinates + mask<br/>residue type, token kind"] --> ENC["encoder<br/>12 layers, 768 wide<br/>no pair bias"]
        ENC --> POST["mean, log-scale<br/>2 × B × N × 12"] --> ZC["clean latent<br/>B × N × 12"]
        DIN["clean latent + backbone"] --> DEC["decoder<br/>12 layers, 768 wide<br/>no pair update"]
        DEC --> SL["sequence logits<br/>B × N × 33"]
        DEC --> AC["atom37 coordinates<br/>B × N × 37 × 3"]
    end

    ZC -.->|"starts a redesign"| VIN
    VL -.->|"final clean state"| DIN
```

The pair track is the quadratic one, which is why triangle multiplication and
pair-biased attention are the hot kernels. The autoencoder is 256 wide on its
pair track and 128 on its condition track, and the released autoencoder is
unconditional, so its condition track is a learned constant carrying no input
information.

BioIR reads these shapes from the checkpoint tensor headers rather than from
the upstream config: the training base advertises a pair width of 512 and a
pair update every layer, and the promoted checkpoint does neither.

### Inside the velocity network

The representation builder emits a per-token **single** track, a
per-token-pair **pair** track, and a per-token **condition** track. The pair
track is $[B, N, N, 384]$, so it dominates memory and compute, and it is what
makes triangle multiplication and pair-biased attention the hot kernels.

The 14-layer stack is asymmetric. Each layer is adaptive-LayerNorm pair-biased
attention followed by a conditioned SwiGLU transition, with AdaLN-zero output
gates. Only every second layer is followed by a pair update, and only for the
first 13 layers, giving 7 pair updates. One pair update is a sequence-to-pair
injection followed by outgoing triangle multiplication, incoming triangle
multiplication, and a pair transition, each applied as a masked residual.

Recycling lives inside the network, not the sampler. When enabled, the trunk
starts from zeroed single and pair tracks and iterates: each pass adds a
normalized, linearly projected copy of the previous pass's output to the
builder's tracks and re-runs all 14 layers. Only the last pass reaches the
heads. The depth schedule is therefore a quality-versus-latency dial, not a
correctness setting.

## End-to-end inference

```mermaid
flowchart TB
    F["Tensorized static features"] --> I["Initial state at t ≈ 0<br/>draw from reference"]
    S["Existing structure"] --> E["AE encoder"] --> P["Noise clean state to t₀<br/>partial redesign"] --> I
    I --> R
    subgraph LOOP["Sampling loop — one integrator step per iteration"]
      R["Representation builder"] --> T["Velocity trunk × dᵢ recycling passes"] --> U["Integrator step, per modality"]
      U -->|"x(i+1)"| R
    end
    U --> C["Clean state at t = 1"] --> D["AE decoder"] --> O["Sequence + all-atom structure"]
    IF["Resample backbone each step<br/>inverse folding"] --> U
```

Only the boxed region repeats, and only the representation builder and the
trunk are network evaluations. The loop does not contain the encoder, the
decoder, structure writing, or metric evaluation. In an application search,
scoring runs at configured checkpoints. Profiling a design run and finding
autoencoder time on the critical path indicates a configuration bug, not a
performance problem.

The builder cannot be hoisted out of the loop: it consumes the current state
and time embedding alongside the static conditioning, so it re-runs every
step. What *is* loop-invariant is the purely feature-derived part of its work,
which BioIR precomputes once.

### Execution budget

One unconditional design costs one representation build and $d_i$ trunk passes
per sampling step, plus exactly one decoder pass. The step count and the
recycling depth schedule come from the caller. A front-loaded medium recycling
schedule, for example, uses 60 sampling steps and 180 trunk passes. Other task
schedules differ. Trunk passes, not steps alone, determine the runtime.

Partial redesign and inverse folding add one encoder pass. A host's beam search
multiplies the loop cost by the branching factor at each checkpoint and adds
the evaluator cost, which for an external structure oracle can exceed the
entire sampling budget.

## Numerical simulation

`RFProteina.partial_simulation` integrates a supplied product-space state over
`[start_step, end_step)` using full time grids. It returns numerical state,
clean prediction, optional logits, and trajectory tensors. Applications can
compose these calls with their own scoring, branching, and selection.
Reuse the random context and carry the clean prediction to resume a trajectory.
The method does not decode or evaluate rewards.

`RFProteina.predict_step` returns velocities and optional logits for one
evaluation without updating the state. Call `RFProteina.prepare_batch` once
to convert a workflow batch to tensor-only inputs. A frontend that already
supplies these tensors can call `predict_step` directly.

`RFProteinaTrunk.forward_features(single, pair, condition, padding_mask, ...)`
exposes the same trunk without the feature builder, autoencoder or integrator.
The caller can replace those components and all readouts. A host's BioIR backend
uses `partial_simulation` to reuse static features and masks across steps;
the trunk-only API is the extension point for caller-built representations.
See the [public API examples](../advanced/design-with-rfproteina.md).

## Tensor condition interface

Import `condition_names`, `CONDITION_NAMES`, `condition_names_for_schema` and
`validate_conditions` from `bionemo_ir.models.rfproteina`. These exports do
not load the network. `CONDITION_NAMES` and `RFProteina.condition_names`
list the same keys across all supported schemas. For one checkpoint, use
`condition_names_for_schema(input_schema)` or `model.schema_condition_names`.
The subset includes metadata; not every key affects the representation.

Frontends must translate annotations and aliases to the keys in
`condition_names`. For example, the BioIR featurizer accepts the RFD4
v0.0.3 column `condition_ChainCentroid_1_atom` but emits only
`condition_ChainCentroid_1_chain`. Passing the old key directly in a tensor
batch raises `ValueError`.

`validate_conditions` checks names against the full set. It rejects unknown
`condition_*`, `mask_*` and `na_ss_*` keys and non-tensor condition values.
It does not read or copy tensor data or check shapes, dtypes or ranges.
`prepare_batch`, `encode`, `predict_step`, `partial_simulation` and
representation preparation run this check before numerical work.

Here `B` is batch size and `N` is token count. Atom tensors use the model's
37-slot layout. Integer values are model vocabulary or category codes;
frontends must convert their own labels to those codes. Floating values use
the units below; masks are boolean. The following keys have a `condition_`
prefix:

| Key after `condition_`                                                                             | Shape              | Values                                                                                  |
| -------------------------------------------------------------------------------------------------- | ------------------ | --------------------------------------------------------------------------------------- |
| `sequence_1_residue`                                                                               | `[B, N]`           | Integer residue type IDs                                                                |
| `sequence-probability-{token}_1_residue`                                                           | `[B, N]` per token | Floating probabilities; NaN means unspecified                                           |
| `coordinate_1_atom`, `InternalCoordinate_1_atom`                                                   | `[B, N, 37, 3]`    | Floating coordinates in ångströms                                                       |
| `CoordinateGroup_1_atom`                                                                           | `[B, N, 37]`       | Integer groups: -1 unspecified, 0 absolute, positive internal                           |
| `ChainCentroid_1_chain`                                                                            | `[B, N, 3]`        | Floating targets in ångströms, broadcast over the chain's tokens; NaN means unspecified |
| `secondary-structure_1_residue`                                                                    | `[B, N]`           | Integer secondary-structure codes                                                       |
| `cath-label_1_residue`                                                                             | `[B, N, 3]`        | Integer class, architecture and topology codes; -1 unspecified                          |
| `index-group_1_token`                                                                              | `[B, N]`           | Integer index groups                                                                    |
| `hotspot_1_atom`, `pistack_1_atom`, `hydrophobic_1_atom`                                           | `[B, N, 37]`       | Boolean selections                                                                      |
| `rasa-binned_1_atom`, `hbond_1_atom`, `pication_1_atom`, `saltbridge_1_atom`, `metal-coord_1_atom` | `[B, N, 37]`       | Integer category codes; 0 unspecified                                                   |
| `index_1_residue`                                                                                  | `[B, N, 37]`       | Boolean metadata; positional effects are carried by token indices and index groups      |

The sequence-probability schema requires all keys in
`SEQUENCE_PROBABILITY_KEYS`, ordered by `SEQUENCE_PROBABILITY_TOKENS`.
Supply NaNs for unspecified probabilities.

- `mask_sequence_1_residue` selects sequence constraints with shape `[B, N]`.
- `mask_coordinate_1_atom` and `mask_InternalCoordinate_1_atom` select
  coordinate constraints with shape `[B, N, 37]`. When absent, absolute
  coordinates use finite values; internal coordinates use positive coordinate
  groups. Both coordinate inputs are converted to nanometres inside BioIR.
- `mask_index_1_residue` has shape `[B, N]` or `[B, N, 37]`. The atom form
  reduces over occupied slots from `atom37_mask` to identify known indices.
- `mask_not-cysteine_1_residue` has shape `[B, N]`.
- `na_ss_state` and `na_ss_state_mask` have shape `[B, N]`;
  `na_ss_pair` and `na_ss_pair_mask` have shape `[B, N, N]`. These are
  featurized nucleic-acid secondary-structure values with explicit masks.

Shapes and encodings must match the selected checkpoint schema. This
interface does not add absent conditions or change their values. Parsing,
annotation renames and unit conversion into this contract belong to the
caller; `encode`, `partial_simulation` and `decode` remain numerical APIs.

## Kernel support

Counts are per trunk pass, so multiply by the caller's total trunk passes
— 180 for that front-loaded medium schedule — for a full design.

| Component                                          | Backend           | Per pass   | Fused work                                               |
| -------------------------------------------------- | ----------------- | ---------- | -------------------------------------------------------- |
| LayerNorm / RMSNorm                                | Triton rewrite    | all sites  | norm, optional transpose and pad                         |
| AdaLN                                              | CuTeDSL to CUBIN  | 28         | norm, sigmoid scale, bias                                |
| Pair-biased attention                              | CuTeDSL to CUBIN  | 14         | left-masked attention                                    |
| Attention epilogue (BF16)                          | CuTeDSL to CUBIN  | 14         | attention gate, output projection, adaLN-zero gate, add  |
| Pair-bias projection                               | Triton            | 14         | norm, project, moveaxis, pad                             |
| Gated sigmoid                                      | CuTeDSL to CUBIN  | 14 (or 28) | transition output gate (plus attention gate on fallback) |
| SwiGLU transition                                  | CuTeDSL or Triton | 14         | dual GEMM, SiLU, multiply                                |
| Triangle multiplication, SM90, SM100, SM103, SM107 | CuTeDSL KF chain  | 14         | folded norms, gate, contraction, output gate, masked add |
| Triangle input gate, other SMs                     | CuTeDSL `x_x`     | 14         | dual GEMM, sigmoid, mask, transpose                      |
| Triangle contraction, other SMs                    | `torch.einsum`    | 14         | —                                                        |
| Triangle output gate, other SMs                    | CuTeDSL `x0_x1`   | 14         | dual GEMM, sigmoid                                       |
| Pair transition                                    | CuTeDSL to CUBIN  | 7          | both linears, ReLU, mask, residual                       |
| Masked residual                                    | Triton            | 14 (or 28) | add, mask (28 when triangle multiplication is unfused)   |
| Dense projections                                  | cuBLAS            | —          | —                                                        |

Three points matter more than the individual rows. First, triangle
multiplication has two implementations: on SM90, SM100, SM103, and SM107 it
runs as the fused KF chain described below, which also absorbs the masked
residual, whereas other SMs run the `x_x` gate, `torch.einsum` contraction,
`x0_x1` gate, and Triton masked residual. Second, on SM80, SM86, SM89, SM90,
SM100, SM103, and SM107 in BF16, the attention epilogue fuses each trunk
layer's attention gate, output projection, adaLN-zero gate, and residual add,
leaving 14 standalone gated-sigmoid calls for the transition output gates (or
28 when the epilogue falls back). Third, dense projections stay on cuBLAS,
because a library GEMM at these widths is already near roofline.

### Triangle multiplication on SM90, SM100, SM103, and SM107

On SM90, SM100, SM103, and SM107, a supported node replaces the whole
gate–contract–gate sequence with a three-kernel chain, `trimul_kf_k1` into
`trimul_kf_k2` into `trimul_kf_k3`:

- **K1** applies the input projection with the input LayerNorm folded into its
  weights, producing the gated operands.
- **K2** performs the contraction itself, compiled for one hidden width and one
  direction (outgoing or incoming).
- **K3** applies the output gate, output projection, and masked residual with
  both LayerNorms folded into its weights.

Folding the norms into the projection weights removes the separate
normalization passes, and K2 replaces the `einsum` round trip on these
architectures. The chain engages when the device is SM90, SM100, SM103, or
SM107, the dtype is BF16, the owning model pads token axes to multiples of 8,
and a tuned tile ships for the node's `(dim, hidden_dim)` pair. RFProteína's
released pair width of 384 with a triangle width of 256 is one of those pairs,
so runs on Hopper, Blackwell datacenter GPUs, and Vera Rubin take this path;
any node that misses a condition falls back to the three-step form in the table
above.

The chain uses BF16 operands by default. To opt in to FP8, set
`enable_fp8=True` on `RFProteinaConfig` before constructing the model.
`RFProteina.from_checkpoints`, `RFProteina.from_bundle`, and
`RFProteina.from_reference_state_dicts` accept the same keyword. The model
factory reads it from `engine_kwargs`.

With this option enabled on SM90, K1 writes and K2 reads FP8 E4M3
operands at widths `(384, 256)` when the padded token count exceeds 224.
K2 accumulates in FP32 and writes a BF16 product for K3.
Rounding to E4M3 can change the result. SM100, SM103, SM107, and SM120
keep BF16 operands even with FP8 enabled. On SM90 the chain also keeps
BF16 if either kernel lacks FP8 support for the shape or layout.

### Dual-GEMM gates

The triangle multiplicative update and the SwiGLU transition share a shape:
project one or two inputs through two weight matrices, apply a nonlinearity to
one branch, and multiply. BioIR fuses each pair into one kernel in two
variants, distinguished by whether the two GEMMs share an input:

- `x_x` — one input, two weights:
  $\sigma(x W_g^\top + b_g) \odot (x W_p^\top + b_p)$. Used for the triangle
  *input* gate, where both projections read the normalized pair tensor, and
  for SwiGLU transitions, where the nonlinearity is SiLU.
- `x0_x1` — two inputs, two weights:
  $\sigma(x_0 W_g^\top + b_g) \odot (x_1 W_p^\top + b_p)$. Used for the
  triangle *output* gate, where $x_0$ is the normalized input pair tensor and
  $x_1$ the contracted hidden tensor — two tensors of two different widths,
  which is why the second variant exists.

The input-gate kernel also consumes the left-aligned pair mask as per-row
valid counts and can emit its output already transposed for the contraction,
absorbing masking and layout change. Row counts are computed once per forward
and reused by all 7 pair updates.

Not every candidate shape is worth fusing. The $(768, 3072)$ token transition
is the highest-count dual-GEMM request in the model, and it was tuned,
measured, and **rejected**: it reached only 0.38–0.74 times the throughput of
the existing fused projection plus Triton SwiGLU. A fused kernel wins by
avoiding a memory round trip on the intermediate, and at 3072 output columns
that intermediate is large enough that a well-tuned library GEMM plus a cheap
elementwise pass is simply better. Fusion is not monotone in the size of what
is fused.

### Dispatch and fallback

Every custom path is selected at runtime. For a dual-GEMM call: use CuTeDSL if
a tuned configuration and packaged CUBIN exist for this `(K, N, gate)` on this
SM and the mask is left-aligned; otherwise, if the gate is not a sigmoid, fall
back to two plain GEMMs; otherwise try cuEquivariance for the shapes it covers;
otherwise fall back to two plain GEMMs. The attention backend is chosen the
same way, with CuTeDSL on SM80, SM86, SM89, SM90, SM100, SM103, and SM107 in
half precision and `F.scaled_dot_product_attention` everywhere else.

The pair transition tries two fused kernels, then ordinary linears.
`transition_mlp_w_norm` runs first. It folds the LayerNorm into the first
linear and keeps the ReLU, the mask, and any residual in that launch. It ships
on SM90, SM100, SM103, and SM107. When that kernel declines, `transition_mlp`
runs the LayerNorm on its own, then both linears, the ReLU, the mask, and any
residual in one launch, with the hidden activation on chip. That second kernel
uses `cp.async` on SM80, SM86, and SM89, TMA on SM90, and `tcgen05` on SM100,
SM103, and SM107. With no tuned tile for `(width, hidden)` on either kernel,
the layer uses ordinary linears. The released pair width of 384 with an
expansion of 2 takes `transition_mlp_w_norm` on SM90, SM100, SM103, and SM107,
and `transition_mlp` on SM80, SM86, and SM89. The token transition at 768 by
3072 has no such tile, which is the fallback in action rather than a gap.

In a source-free wheel, dispatch checks that a precompiled CUBIN ships for the
current SM, dtype, and shape before selecting CuTeDSL, and falls back to
cuEquivariance or PyTorch otherwise. Setting `CUTEDSL_FORCE_CUBIN=1` turns a
missing binary into an error instead of falling back.

## Measured results

**Numerical parity.** Against an FP32 upstream reference with BioIR also in
strict FP32 and TF32 disabled, across short, medium, and long monomers plus a
padded two-example batch, at recycling depths 1 and 5. Worst observed values:
velocity relative $L^2$ of $1.05 \times 10^{-6}$, decoded all-atom RMSD of
$5.17 \times 10^{-5}$ Å — four orders of magnitude below the 0.2 Å gate — and
exact sequence identity in every case. The encoder is excluded, so tasks that
start from an existing structure exercise a component this evidence does not
cover.

**End-to-end latency.** Reported in [Benchmarks](benchmark.md#rfproteína),
measured as complete design time across 15 sequence lengths (128 to 1,024
residues) on sixteen GPUs (batch sizes 1, 2, and 4 on GPUs with at least 79 GiB
of memory; batch size 1 on smaller GPUs and GB10), together with peak allocated
memory and architecture-specific caveats.

**Earlier design-quality benchmark.** Three unconditional monomer inputs with 50
replicates each give 150 designs per implementation, with zero failures on both
sides. The two distributions agree to well under a percentage point on
secondary-structure content and to parts in $10^5$ on geometry violations. These
are unpaired distributional summaries, not a matched-sample test: equal integer
seeds did not produce equal random tensors in that benchmark. The current
backends share the random stream and unbucketed sampling shapes; numerical
kernel differences can still change trajectories.

## Related pages

- [RFProteína numerical engine](../advanced/design-with-rfproteina.md) —
  API, tensor contracts, and a runnable numerical example.
- [Workflows (design task)](workflows.md#design) — experimental `DesignAdapter`,
  `DesignEngine`, annotated mmCIF I/O, and
  `examples/programs/design_samples.py`.
- [Sampling architecture](sampling.md) — the shared rollout runtime the
  flow-matching integrator plugs into.
- [Custom structure oracles](oracles.md) and
  [metrics providers](workflows.md#metrics-providers) — the consolidated batch
  provider contracts used for search rewards and custom design metrics.
