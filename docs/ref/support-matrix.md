---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
{}
---

# BioIR Support Matrix

What BioNeMo Inference Runtime (BioIR) runs, on which GPUs, and which fused
kernels it uses. How to construct a model or call `build_workflow` is in
[Python API](api.md).

Model keys are the strings in `bionemo_ir.hubs.FoldingSupportMatrix`. Pass them
as `FoldingEngineSpec.model_source` or as `model_name=` on the
constructor. Generative protein design models live in
`bionemo_ir.hubs.GenerativeSupportMatrix` (currently `rfproteina`; refer to
[RFProteína](rfproteina.md) and [Workflows — Design](workflows.md#design)).
Forward-scoring models live in `bionemo_ir.hubs.ScoringSupportMatrix` (currently
`boltz-2-affinity`; refer to [Workflows — Scoring](workflows.md#scoring)).

## Wheel Compatibility

- **OS:** Linux with glibc 2.34 or newer.
- **CPU:** x86_64 (amd64) or aarch64 (arm64). Each architecture has its own
  wheel, compatible with CPython 3.12, 3.13, and 3.14.
- **GPU and driver:** An NVIDIA GPU listed below and driver 580 or newer
  (R615 on Vera Rubin).

See [Installation](../install.md) for build tools, dependencies, and setup.

## Models and Data Pipeline

Every model below runs on the **optimized PyTorch backend**.

Distributed execution in `build_workflow` is **replica mode** only: each
engine worker holds a full model copy on a single GPU and folds independent
inputs (`ParallelismMode.REPLICA`;
[`api.md` Ray replicas](api.md#ray-multi-gpu-replicas)). Splitting one
forward pass across GPUs (model / context parallelism, as in
[Fold-CP](https://github.com/NVIDIA-Digital-Bio/boltz-cp)) is planned, not
available yet.

| Model key                                                                  | `nn.Module`                   | Pipeline (`build_workflow`) | Default `runtime_args`                                                          |
| -------------------------------------------------------------------------- | ----------------------------- | --------------------------- | ------------------------------------------------------------------------------- |
| `alphafold2_1` … `alphafold2_5`                                            | `OpenFold2`                   | Yes                         | `{}` — recycle count is the feature axis (`max_recycling_iters + 1`, default 4) |
| `alphafold2_1_ptm` … `alphafold2_5_ptm`                                    | `OpenFold2`                   | Yes                         | same as `alphafold2_*`; the pTM head is on, so pTM and PAE are scored           |
| `alphafold2_multimer_1` … `_5`                                             | `OpenFold2` (multimer config) | Yes                         | `{}`                                                                            |
| `openfold2_finetuning_2` … `_5`, `openfold2_ptm_*`, `openfold2_no_templ_*` | `OpenFold2`                   | Yes                         | `{}`                                                                            |
| `boltz-1`                                                                  | `Boltz1`                      | Yes                         | `{recycling_steps: 3, num_sampling_steps: 200, diffusion_samples: 1}`           |
| `boltz-2`                                                                  | `Boltz2`                      | Yes                         | same as Boltz-1                                                                 |
| `openfold3`                                                                | `OpenFold3`                   | Yes                         | same Boltz-style names ([`api.md` runtime args](api.md#runtime-args))           |
| `protenix-v2`                                                              | `Protenix`                    | Yes                         | `{recycling_steps: 9, num_sampling_steps: 200, diffusion_samples: 5}`           |
| `opendde`                                                                  | `OpenDDE`                     | Yes                         | `{recycling_steps: 9, num_sampling_steps: 200, diffusion_samples: 5}`           |
| `boltz-2-affinity`                                                         | `Boltz2Affinity`              | Scoring workflow only       | `{recycling_steps: 5, num_sampling_steps: 200, diffusion_samples: 3}`           |

The `alphafold2_{k}_ptm` presets add pTM and PAE scores to the corresponding
monomer models. Both variants load DeepMind's `.npz` files directly without JAX
or upstream OpenFold. See
[AlphaFold2 parameters](model-weights.md#alphafold2-parameters) for the matching
files and a folding demo.

`boltz-2-affinity` belongs to `ScoringSupportMatrix` (`ScoringRegistry`), not
`FoldingSupportMatrix`. Run it through the experimental `scoring` workflow or
`EngineScorerSpec` ([Workflows — Scoring](workflows.md#scoring)) rather than
`FoldingEngineSpec`.

`protenix-v2` builds the same model inputs as the Protenix v2.0.0 release
data pipeline. Its postprocessor requires `return_full_data=True`;
`FoldingEngineSpec` rejects `False`. The pipeline defaults to
`consume_input_features=True`, which frees model inputs during the forward
except the postprocessor's (`keep_input_features`). The default
`compact_confidence=True` sets `ProtenixConfig.compact_output`.

`opendde` implements OpenDDE v2.0.0 (`c_s=512`, `c_z=512`,
`c_z_pair_diffusion=256`), reusing the Protenix v2 pipeline and adding
structural tokens, `distance_constraint` conditioning, and unknown-residue
binder backbone design. Refer to [OpenDDE](opendde.md).

Like the Protenix v2.0.0 release, the trunk keeps a random subset of MSA rows
on every recycle (`msa_module_config.sample_rows`, seeded by the request seed).
The release also applies Monte Carlo dropout to the recycled pair state for a
random 40% of requests; BioIR does not.

Ligand *structure* prediction on Boltz-1/2, OpenFold3, Protenix, and OpenDDE
is supported; affinity prediction is not.

Input coverage for the bundled data pipeline (`InputRequest` → parser →
writer). "Supported" means the pipeline accepts the input and produces a
structure. "—" means the mode does not apply to that family.

| Model                | Monomer | Homo- / hetero-oligomer | Unpaired MSA        | Paired MSA | Templates (caller-supplied CIF) | RNA / DNA | Ligands (CCD / SMILES) | Ligand affinity |
| -------------------- | ------- | ----------------------- | ------------------- | ---------- | ------------------------------- | --------- | ---------------------- | --------------- |
| AF2 / OF2 monomer    | Yes     | —                       | Required            | —          | Yes (protein)                   | —         | —                      | —               |
| AF2 multimer         | —       | Yes                     | Required            | Optional   | Yes (protein)                   | —         | —                      | —               |
| `boltz-1`, `boltz-2` | Yes     | Yes                     | Required on protein | Optional   | Yes (protein)                   | Yes       | Yes                    | —               |
| `openfold3`          | Yes     | Yes                     | Required on protein | Optional   | Yes (protein)                   | Yes       | Yes                    | —               |
| `protenix-v2`        | Yes     | Yes                     | Optional            | Optional   | Yes (protein)                   | Yes       | Yes                    | —               |
| `opendde`            | Yes     | Yes                     | Optional            | Optional   | Yes (protein)                   | Yes       | Yes                    | —               |

Notes:

- Nucleic acids and ligands are Boltz-1/2, OpenFold3, Protenix, and OpenDDE
  only. OpenFold2 / AlphaFold2 fold protein chains exclusively.
- Templates are allowed only on `polymer_type="protein"`. BioIR does
  **not** run HHsearch / HMMsearch; pass CIF (or PDB) hits you already have.
  Protenix accepts mmCIF only, attaches every supplied template that aligns,
  and fills the slots in the supplied order.
- Nucleic-acid and ligand chains carry no MSA. Protenix reads supplied RNA
  MSAs only with `ProtenixConfig.use_rna_msa=True`; the release default is off.
- AF2 monomer takes a single unpaired a3m per chain. AF2 multimer accepts
  paired a3m (some sample builders require it on every chain). Boltz-1/2 and
  OpenFold3 treat paired MSAs as optional. Protenix pairs protein rows by
  species identifiers and includes them in the unpaired pool by default.

`Polymer.polymer_type` is `"protein"`, `"rna"`, `"dna"`, `"ccd_ligand"` (a
CCD code or `_`-joined list), or `"smiles_ligand"` (a SMILES string in
`sequence`). Schema details: [`api.md` input requests](api.md#input-requests).

## GPUs

**This table is backend compatibility, not release qualification.** It says
which fused kernels apply on each architecture; every row runs. The devices
this release is qualified on are H200, H100, A100, L40S, GB200, and GB300, with
measured results for each in [Benchmarks](benchmark.md). The
rest of the table works and is not part of that set.

Precompiled CuTeDSL kernels cover Ampere through Hopper, Blackwell datacenter
GPUs (SM100 and SM103), and Vera Rubin (SM107) across every fused family, plus
SM120 and SM121 for pair-weighted averaging, AdaLN, and gated sigmoid.
SM120 also runs CuTeDSL for both dual GEMMs (`x_x` and `x0_x1`) and supports
native attention epilogue, TriMul KF, outer-product mean, transition MLP,
transition with LayerNorm, and conditioned transition MLP when the installed
wheel includes their `sm_120a` images. The kernel table below lists the exact
SMs per kernel.

On SM90, pair-weighted averaging runs Hopper TMA + WGMMA kernels at `D=32` and
`D=8` and fuses at every size in bf16 and fp16. On a 96 GB H100, that fused
layer beats eager at every size measured through 12,288 tokens, where eager
runs out of memory at `D=32` and on Protenix. On SM100, both shapes run
tcgen05 kernels and fuse at every size in bf16 and fp16, as on SM90: the Boltz
shape (`D=32`, `c_m=64`) assigns a CTA 1, 2, or 4 MSA rows, while `D=8` uses
CTA pairs and thread-block clusters that multicast `w` and `v` (with `v`
transposed so each head's values load in 128-byte rows). On B200, that fused
layer beats eager at 128–16,384 tokens with 1–4,096 MSA rows wherever eager fits
in memory. SM103 runs the SM100 kernels and tables at every size (tuned on B200,
not measured on B300). SM107 (Vera Rubin) ships precompiled `sm_107a` CUBINs
for the same tcgen05 kernels with its own tile tables, tuned on one Rubin GPU
(212 SMs against 148 on B200). SM120 and SM121 ship precompiled CUBINs on the
Ampere kernel and fuse `D=32` bf16 through 2,048 tokens, where the tables
record a win.

Outer-product mean runs CuTeDSL only where it has a native kernel and Triton on
every other SM80+ SKU. On **SM120**, its native kernel (TMA loads feeding warp
MMAs) runs from source or precompiled `sm_120a` CUBINs when the installed wheel
includes them, falling back to Triton otherwise. Because Triton cannot compile
for SM107, that layer normalizes and projects in PyTorch before the CuTeDSL
kernel on Vera Rubin, and runs any remaining calls in PyTorch. On **SM100**,
**SM103**, and **SM107**, CuTeDSL triangle attention serves head dims 32, 64,
and 128, while cuEquivariance serves other supported head dims. On **SM120**,
CuTeDSL triangle attention serves head dims 16, 32, 64, and 128, CuTeDSL
pairwise attention serves head dims 24, 32, 48, and 64 via native TMA and
warp-MMA kernels, and both dual GEMMs use CuTeDSL, while cuEquivariance serves
other supported triangle head dims. On **SM121**, triangle attention and both
dual GEMMs use cuEquivariance. The PyTorch backend still *runs* on any of these
SKUs; the table below lists which fused kernels apply.

| Architecture       | Compute capability | Datacenter / client GPUs     | Optimized kernels                                                                                                                                                                                                                                       |
| ------------------ | ------------------ | ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Ampere**         | SM80               | A100, A30                    | CuTeDSL CUBIN                                                                                                                                                                                                                                           |
| **Ampere (GA10x)** | SM86               | A10, A16, A40, RTX A6000     | CuTeDSL CUBIN                                                                                                                                                                                                                                           |
| **Ada Lovelace**   | SM89               | L40, L40S                    | CuTeDSL CUBIN                                                                                                                                                                                                                                           |
| **Hopper**         | SM90               | H100, H200, GH200            | CuTeDSL CUBIN; ClaudeKit CUDA (BF16 D=32 triangle attention ≥ 23M scores)                                                                                                                                                                               |
| **Blackwell**      | SM100              | B100, B200, GB200            | CuTeDSL CUBIN (all fused families; cuEquivariance for triangle head dims outside 32, 64, 128)                                                                                                                                                           |
| **Blackwell**      | SM103              | B300, GB300                  | CuTeDSL CUBIN (all fused families; cuEquivariance for triangle head dims outside 32, 64, 128)                                                                                                                                                           |
| **Blackwell**      | SM120              | RTX 5090, RTX 6000 Blackwell | CuTeDSL CUBIN (triangle attention D=16/32/64/128, pairwise attention D=24/32/48/64, dual GEMMs, TriMul KF, OPM, window attention, attention epilogue, transition MLP, transition with LayerNorm, conditioned transition MLP, PWA, AdaLN, gated sigmoid) |
| **Blackwell**      | SM121              | DGX Spark (GB10)             | CuTeDSL CUBIN (PWA, AdaLN, gated sigmoid); cuEquivariance (triangle attention, dual GEMM); Triton (OPM)                                                                                                                                                 |
| **Rubin**          | SM107              | Vera Rubin                   | CuTeDSL CUBIN (all fused families; cuEquivariance for triangle head dims outside 32, 64, 128)                                                                                                                                                           |

Check the device:

```bash
python -c 'import torch; print(torch.cuda.get_device_capability())'
```

`(8, 0)` is A100 / Ampere, `(8, 9)` is L40 / Ada, `(9, 0)` is H100 / Hopper,
`(10, 0)` is B200 / SM100, `(10, 3)` is B300 / SM103, `(12, 0)` is SM120,
`(12, 1)` is DGX Spark / SM121, `(10, 7)` is Vera Rubin / SM107.

By default, for inputs up to 1024 tokens, Boltz-2, OpenFold3, and Protenix
(`protenix-v2`) capture one trunk recycle, one diffusion step, and the
confidence Pairformer as CUDA graphs; Boltz-1 captures the diffusion step;
OpenFold2 / AlphaFold2 capture one trunk recycle. The diffusion step captures up
to 2048 tokens on a device with at least 64 GiB. Replays skip per-kernel launch
overhead (largest win on short sequences). Limits and opt-out: [`api.md` CUDA
graphs](api.md#cuda-graphs).

## Fused Kernels

`get_pretrained_config` selects the **Heuristic** triangle-attention backend and
CuTeDSL pairwise attention on SM80 / SM86 / SM89 / SM90 / SM100 / SM103 /
SM107 / SM120 for fp16 / bf16.
Heuristic sends SM90 BF16 D=32 triangle attention of at
least 23M attention scores (`batch * i_dim * tokens^2 * heads`, for example 184
tokens with four heads) to the source-visible **ClaudeKit** CUDA kernel and
every other shape to the CuTeDSL CUBIN. On SM100, SM103 and SM107, CuTeDSL
triangle attention takes head dims 32, 64 and 128; on SM120 it takes head dims
16, 32, 64 and 128; other head dims use **cuEquivariance** where it takes the
shape, else SDPA. On SM120, CuTeDSL pairwise attention takes head dims 24, 32,
48, and 64 and both dual GEMMs use CuTeDSL; on SM121
triangle attention and both dual GEMMs use cuEquivariance (no CuTeDSL CUBIN).
Other SKUs or fp32 fall back to cuEquivariance (triangle
attention if installed) or PyTorch SDPA.

Call through the dispatchers below (`bionemo_ir._torch.attention_backend`
and `bionemo_ir._torch.custom_ops`). Layers wrap the same ops:
`TriangleAttention` / `AttentionPairBias`, `TriangleMultiplicationNode`,
`PairWeightedAveraging`, `OuterProductMean`, `AdaLN`, `LNProjMoveaxisPad`,
`Transition`, `ConditionedTransitionBlock`, `PairTransition`, `MSATransition`.

| Kernel                              | Used for                                                                                                        | Implementation                                                  | SM (optimized)                                          | Calling interface                                                                                                                                                                           |
| ----------------------------------- | --------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------- | ------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Triangle attention                  | Pairformer / Evoformer triangle attn                                                                            | Heuristic → ClaudeKit CUDA / CuTeDSL CUBIN; else CUEQUIV / SDPA | 80, 86, 89, 90, 100, 103, 107, 120                      | [`create_attention`](../../bionemo_ir/_torch/attention_backend/utils.py) (`AttentionType.TRIANGLE`)                                                                                         |
| Pairwise attention                  | Token / atom attention with pair bias                                                                           | CuTeDSL source (when present) / CUBIN; else SDPA                | 80, 86, 89, 90, 100, 103, 107, 120                      | [`create_attention`](../../bionemo_ir/_torch/attention_backend/utils.py) (`AttentionType.PAIRWISE`)                                                                                         |
| Windowed atom attention             | Diffusion atom encoder / decoder attention                                                                      | CuTeDSL → CUBIN; else SDPA                                      | 80, 86, 89, 90, 100, 103, 107, 120                      | [`auto_select_window_attention_backend`](../../bionemo_ir/_torch/attention_backend/utils.py) → [`create_window_attention`](../../bionemo_ir/_torch/attention_backend/utils.py)              |
| Dual-GEMM `x_x`                     | Triangle multiplication; SwiGLU projection                                                                      | CuTeDSL → CUBIN; else CUEQUIV / PyTorch                         | 80, 86, 89, 90, 100, 103, 107, 120; CUEQUIV on 121      | [`get_dual_gemm_x_x_op`](../../bionemo_ir/_torch/custom_ops/dual_gemm_x_x/ops.py) / [`get_cute_dual_gemm_x_x_op`](../../bionemo_ir/_torch/custom_ops/dual_gemm_x_x/ops.py)                  |
| Dual-GEMM `x0_x1`                   | Triangle multiplication                                                                                         | CuTeDSL → CUBIN; else CUEQUIV                                   | 80, 86, 89, 90, 100, 103, 107, 120; CUEQUIV on 121      | [`get_dual_gemm_x0_x1_op`](../../bionemo_ir/_torch/custom_ops/dual_gemm_x0_x1/ops.py)                                                                                                       |
| TriMul KF chain                     | Triangle multiplication on padded tokens                                                                        | CuTeDSL → CUBIN (bf16)                                          | 90, 100, 103, 107, 120                                  | [`get_trimul_kf_k1_op`](../../bionemo_ir/_torch/custom_ops/trimul_kf_k1/ops.py) → `get_trimul_kf_k2_op` → `get_trimul_kf_k3_op`                                                             |
| Pair-weighted averaging (PWA)       | Pair → single update                                                                                            | CuTeDSL → CUBIN                                                 | 80, 90, 100, 103, 107, 120, 121                         | [`get_pair_weighted_averaging_op`](../../bionemo_ir/_torch/custom_ops/pair_weighted_averaging/ops.py)                                                                                       |
| Outer-product mean (OPM)            | Single → pair update                                                                                            | CuTeDSL → CUBIN on native SMs (90: bf16); else Triton / PyTorch | 80, 86, 89, 90, 100, 103, 107, 120; Triton on other 80+ | [`get_outer_product_mean_op`](../../bionemo_ir/_torch/custom_ops/outer_product_mean/ops.py)                                                                                                 |
| Gated sigmoid                       | Attention output gate                                                                                           | CuTeDSL → CUBIN                                                 | 80, 86, 89, 90, 100, 103, 107, 120, 121                 | [`get_gated_sigmoid_op`](../../bionemo_ir/_torch/custom_ops/gated_sigmoid/ops.py)                                                                                                           |
| Attention epilogue                  | Attention gate + output projection + residual                                                                   | CuTeDSL → CUBIN (bf16)                                          | 80, 86, 89, 90, 100, 103, 107, 120                      | [`get_attn_epilogue_op`](../../bionemo_ir/_torch/custom_ops/attn_epilogue/ops.py)                                                                                                           |
| AdaLN (LayerNorm/RMSNorm + sigmoid) | Diffusion adaptive normalization                                                                                | CuTeDSL → CUBIN                                                 | 80, 86, 89, 90, 100, 103, 107, 120, 121                 | [`get_adaln_layernorm_sigmoid_op`](../../bionemo_ir/_torch/custom_ops/adaln_layernorm_sigmoid/ops.py)                                                                                       |
| Fused LN + proj + moveaxis/pad      | Pair-bias LayerNorm + linear + layout                                                                           | Triton                                                          | all CUDA                                                | [`LNProjMoveaxisPad`](../../bionemo_ir/_torch/custom_ops/fused_ln_proj_moveaxis_pad.py) / [`fused_ln_proj_moveaxis_pad`](../../bionemo_ir/dsl_kernels/triton/fused_ln_proj_moveaxis_pad.py) |
| Transition MLP                      | SwiGLU / ReLU transition, hidden kept on chip                                                                   | CuTeDSL → CUBIN (bf16)                                          | 80, 86, 89, 90, 100, 103, 107, 120                      | [`get_transition_mlp_op`](../../bionemo_ir/_torch/custom_ops/transition_mlp/ops.py)                                                                                                         |
| Transition with LayerNorm           | ReLU (C 64–384) and SwiGLU (SM90, SM100: C 64–512; SM103, SM107, SM120: C 64–256 in wheels, C 64–512 in source) | CuTeDSL → CUBIN (bf16)                                          | 90, 100, 103, 107, 120                                  | [`get_transition_mlp_w_norm_op`](../../bionemo_ir/_torch/custom_ops/transition_mlp_w_norm/ops.py)                                                                                           |
| Conditioned transition MLP          | Atom/token AdaLN + 2-/3-way SwiGLU + gate                                                                       | CuTeDSL → CUBIN (bf16); else AdaLN + transition MLP             | 100, 103, 107, 120                                      | [`get_conditioned_transition_mlp_op`](../../bionemo_ir/_torch/custom_ops/conditioned_transition_mlp/ops.py)                                                                                 |
| Fused SwiGLU                        | Transition / FFN                                                                                                | Triton                                                          | all CUDA                                                | [`FusedSwiGLU`](../../bionemo_ir/dsl_kernels/triton/fused_swiglu.py) / [`fused_swiglu`](../../bionemo_ir/dsl_kernels/triton/fused_swiglu.py)                                                |

On SM100, SM103, and SM107, the attention epilogue runs two native kernels at
any head split. In public wheels, a 2-SM kernel serves `(H·D, C)` of 128/128 and
256/256 with a residual and an optional output-projection bias, as the triangle
and MSA attentions use it (at 128/128 it also takes an output gate), plus
512/512 on SM100 (streaming two 256-column weight halves from HBM, with residual
and optional bias and output gate). A second kernel serves token transformers at
768/768 with a residual, an output gate, and an optional output-projection bias,
as in the diffusion token transformer and RFProteína's trunk. On SM103 and
SM107, source mode also adds 512/512 support until the matching kernel packs are
published. Both kernels carry fixed launch cost on small calls, so small calls
take the Ampere kernel instead. On SM100 and SM103 (tuned on B200; 512/512 tuned
on both B200 and B300), the crossover sits at 19,200 pair rows for 128/128 (N =
138 for triangle attention), 9,792 for 256/256 (N = 98), 5,120 for 512/512
(between `R = 2048` and `R = 8192` anchors), and 752 for 768/768 (150 tokens of
5 samples). On SM107 (Vera Rubin), the tables keep SM103's tiles for 128/128,
256/256, and 768/768 with higher native anchors measured on Rubin — 43,808 rows
for 128/128, 17,288 for 256/256, and 1,616 for 768/768 (switching above 1,120
rows at the token width) — and add Rubin-tuned 512/512 tiles switching to the
native streamed kernel above 6,784 rows (between `R = 5120` and `R = 8448`
anchors). Other layers on these SMs take PyTorch.

On SM120, public wheels ship `sm_120a` images for five attention epilogue shapes
(`(H·D, C)` of `(128, 128)`, `(256, 128)`, `(512, 128)`, `(256, 256)`, and
`(768, 768)` serving both `H=12, D=64` and `H=16, D=48`), with optional bias,
residual-free projections, and output gating (`C=128` requires `H·D` of 128 or
256, excluding `(512, 128)`; streamed channels have no `H·D` restriction).
Source mode also adds `(512, 512)` (serving both `H=8, D=64` and `H=16, D=32`)
until the matching kernel pack is published. At 768 channels, calls with up to
336 folded rows select `R=160` and use the channel-tiled SM80 kernel compiled
for SM120. All other calls use the native TMA warp-MMA kernel.

The diffusion atom encoders and decoders of Boltz-1, Boltz-2, OpenFold3, and
Protenix run windowed atom attention on the pair biases they prepare once per
sampling rollout, which carry the key mask. The kernel serves bf16 and fp16
atom transformers (the shipped presets run them in bf16) with 32-dim heads in
32-query windows over 128 keys; other calls, dtypes, and GPUs, including SM121,
take SDPA. SM107 (Vera Rubin) ships precompiled CUBINs for bf16 on a native
tcgen05 kernel for that window shape and for fp16 on the warp-MMA kernel. SM120
ships precompiled `sm_120a` CUBINs on a native TMA warp-MMA kernel for both bf16
and fp16.

A normalizing `Transition` first tries the fused LayerNorm route described
below. Its SwiGLU MLP otherwise takes the first path that ships for its shape:
the transition MLP; then, in `ConditionedTransitionBlock` only, the `x_x` dual
GEMM's silu gate for the gated projection; then the Triton fused SwiGLU. On
SM100, SM103, SM107, and SM120, the transition MLP serves the SwiGLU
`Transition` at `(width, hidden)` of (64, 128), (64, 256), (128, 256), (128,
512), (256, 512), and (256, 1024), masked or not, while small width-256 calls
keep the unfused path because it is faster there. At (128, 256) it also serves
the MLP of the atom-transformer `ConditionedTransitionBlock`: 2-way SwiGLU in
OpenFold3 and Protenix, 3-way in Boltz-1. Other 2-way
`ConditionedTransitionBlock` calls project through the Blackwell `x_x` kernels,
and other 3-way ones run the Triton fused SwiGLU.

On SM100, SM103, SM107, and SM120, the OpenFold3 and Protenix atom transformers
fuse their whole `ConditionedTransitionBlock` while sampling. Each rollout
projects the block's conditioning once into a per-atom table of AdaLN scale,
shift, and output-gate values, which every diffusion step reuses. On SM100,
SM103, and SM107, the block runs its AdaLN, SwiGLU MLP, gate, and residual as
one bf16 kernel from precompiled CUBINs for `(128, 256)` on a rollout of one
batch item with any number of samples; SM107 uses its own Rubin-tuned tile
settings. On SM120, the family ships native warp-MMA kernels for both atom
`(128, 256)` (single fused kernel) and token `(768, 1536)` (three-stage
pipeline) blocks across both 2-way and 3-way SwiGLU. Batches of several items
run the AdaLN, transition MLP, and gate separately.

`PairTransition`, `MSATransition`, and a `Transition` that normalizes its input
run the LayerNorm and both linears as one `transition_mlp_w_norm` kernel in bf16
wherever the op ships the layer's width, hidden width, and activation. The
kernel reads each row of the pair or MSA map once, with or without the mask and
the residual. Each layer folds its LayerNorm into the first linear's weights
when it is built, and again after `load_weights` or `load_state_dict`.

In public wheels, SM100, SM103, and SM107 ship every SM90 shape and activation
up to `C = 384` (SwiGLU up to `C = 256`) plus ReLU at 256 → 512, and SM100 also
ships `C = 512` SwiGLU (`512 → 1024` and `512 → 2048`); on SM103 and SM107,
source mode also adds `C = 512` SwiGLU until the matching kernel packs are
published. SM103 runs SM100's configs up to `C = 384` until tuned on a B300
(with `C = 512` tuned on B300), and SM107 ships its own Rubin-tuned tables. At
`C = 384` ReLU, the Blackwell and Rubin path overlaps tile boundaries and runs
the second GEMM in fp16 when a weight-derived range bound guarantees no
saturation; SwiGLU images from `C = 128` up run a runtime MMA loop to avoid
register spills. When a call is too small to fill the GPU, the kernel splits
each row tile's hidden width across two to eight CTA pairs, which sum their
partial outputs in a fixed order so every call size can run fused. Only ReLU at
384 → 768 below about 2,560 rows (N ≤ 50) runs slower than the unfused path
would. Other shapes, other GPUs, and inputs the op declines (such as strided
ones) take the LayerNorm followed by the transition MLP where it ships for the
call, else by the layer's own linears. On SM90, the transition MLP ships only
for ReLU at 256 → 512 and for SwiGLU at 128 → 256 without the residual. On
SM120, public wheels support seven `(C, H)` widths (ReLU up to `C = 384` and
SwiGLU up to `C = 256`) when the installed wheel includes the `sm_120a` images,
and source mode adds `C = 512` SwiGLU (`H = 1024` and `H = 2048`) until the
matching kernel pack is published; a wheel without those images falls back.

SM107 (Vera Rubin) ships precompiled `sm_107a` CUBINs for both dual GEMMs on
the SM100 tcgen05 kernels. Its tables keep SM103's anchors, gates, and
`min_rows`; the `x_x` tiles are tuned on Rubin, and the `x0_x1` tiles stay
SM103's, which a sweep on Rubin did not beat.

SM120 ships precompiled `sm_120a` CUBINs for both dual GEMMs. On `x_x`, SM120
combines native 1-CTA TMA warp-MMA kernels with Ampere-ABI kernels per shape
and sequence bucket across sigmoid, shared sigmoid/SwiGLU, and SwiGLU-only
bundles with `min_rows` set to `0`. On `x0_x1`, SM120 ships only the
fused-residual path, running native 1-CTA TMA warp-MMA kernels across all six
tuned shapes.

An `x_x` tuning bundle may declare `min_rows`, below which the dual GEMM's fixed
cost outweighs a separate projection and SwiGLU pass. On SM100, SM103, and
SM107, the 768-wide diffusion-token `ConditionedTransitionBlock` therefore takes
the Triton fused SwiGLU path below 2,305 rows (samples × tokens).

`TriangleMultiplicationNode` runs the TriMul KF chain when its model pads tokens
(`enable_token_pad`, on by default) and the node is bf16 with a
`(dim, hidden_dim)` of 32/32, 64/64, 128/128, 256/256, 384/256, or 512/512
(SM90, SM100, and, in source mode until their kernel packs are published, SM103,
SM107, and SM120), without `trimul_high_precision` or
`trimul_mean_normalization`. K1 applies the input LayerNorm and gated
projections, K2 the triangle contraction, and K3 the output LayerNorm,
projection, gate, and masked residual. The Boltz, Protenix, OpenDDE, and
OpenFold3 trunks run it in their MSA, template, and pairformer stacks; OpenFold2
in its Evoformer and extra-MSA stacks; RFProteína in its velocity-network pair
updates. Confidence heads, OpenFold2 templates, and calls whose token counts are
not multiples of 8 take the dual-GEMM path. SM107 (Vera Rubin) ships precompiled
`sm_107a` CUBINs for the SM100 K1, K2, and K3 kernels and selects their tiles
and variants from its own Rubin-tuned tables. SM120 uses dense intermediate
planes. For a source-free build, the kernel-pack refresh must provide K1, K2,
and K3 for the selected shape. A wheel with an older or incomplete corpus uses
the regular path; a config file alone does not enable KF.

Override backends on a config if you need a reference path, for example
`config.trunk.set_triangle_attention_backend("SDPA")`.

**CuTeDSL source is not open-sourced, and there is no plan to publish it.**
The public tree and wheels ship the Python callables plus precompiled CUBIN
payloads for every CuTeDSL kernel in the table above. They do not ship the
CuTeDSL kernel implementations used to generate those CUBINs.
The Apache-2.0/BSD-3-Clause ClaudeKit D=32 SM90 source is the exception: it
ships in `cpp/kernels/claude_kit_triangle_attention_sm90_D32/` and is compiled
with the wheel's native extension.
Loading a CUBIN skips CuTeDSL JIT (`cute.compile`), so those kernels run at
full speed on the first iterations — no kernel-JIT warmup is required to hide
compile latency. If a CUBIN is missing for the current SM / dtype, those ops
fall back to PyTorch (SDPA or a vanilla reference) rather than JIT-compiling
CuTeDSL. Triton fused ops in `bionemo_ir.dsl_kernels.triton` remain
ordinary Python source and still JIT on first use.
