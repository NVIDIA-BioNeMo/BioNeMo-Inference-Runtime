---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
{}
---

# Changelog

Each final release of BioNeMo Inference Runtime, newest first. Release
candidates are not listed.

## 0.3.0

### Compatibility

- **Vera Rubin support.** BioIR now runs on NVIDIA Vera Rubin GPUs with
  precompiled GPU binaries shipped in the wheel across attention, triangle
  multiplication, outer-product mean, pair-weighted averaging, adaptive
  normalization, and transition layers. Vera Rubin hosts require the R615
  driver.
- **Dependencies.** BioIR now requires PyTorch 2.13, setuptools 84.1.0, and
  higher minimum versions for transitive runtime packages—including
  `opentelemetry-proto` 1.45.2 in the `all` extra, Pillow, msgpack, filelock,
  virtualenv, pyasn1, and Pydantic—to include known security fixes. Relaxed
  upper bounds now allow `biotite` 2.x and `cuEquivariance` 0.14.0, and the
  unused `datasets` dependency is removed.

### Installation and Default Behavior Changes

Existing customer Python API calls remain compatible. The changes below affect
only package installation for data-pipeline users and default sampler settings
on Protenix and OpenFold3:

- **Model-only base install.** `pip install bionemo-ir` now installs only the
  models; model-only callers need no changes. Running the data pipelines
  (input parsing, featurization, Ray serving, and CIF output) requires
  `pip install "bionemo-ir[all]"`, which installs the same packages a plain
  install previously pulled. `bionemo-ir[core]` names the model-only install
  explicitly. Without the `all` extra, importing a pipeline module fails with
  an error naming the install command, so container images and install scripts
  that run data pipelines must switch to `bionemo-ir[all]` (application Python
  code does not change).
- **Prediction reuse by default.** `frame_reuse_period` now defaults to
  `"auto"` on Protenix and OpenFold3. Existing API calls continue to work
  without code changes; at 100, 150, 200, and 400 sampling steps, both models
  reuse predictions with period 4 in the churn-free tail and run exact at all
  other step counts. Because default outputs at those step counts change, set
  `frame_reuse_period = 0` to restore the exact sampler bit for bit.

### Performance Improvements

- **Vera Rubin acceleration.** Folding and design models run fused GPU paths
  tuned for Vera Rubin across triangle attention, pair-biased attention,
  windowed atom attention, attention epilogues, triangle multiplication,
  dual-product paths, outer-product mean, gated sigmoid, adaptive
  normalization, transition MLPs, LayerNorm-fused transitions, and
  conditioned transition MLPs.
- **Boltz-2 prediction reuse.** Boltz-2 supports opt-in prediction reuse
  through `atom_diffusion.frame_reuse_period = "auto"` (default `0`, exact)
  at 200 and 400 sampling steps without steering.
- **Blackwell transitions.** LayerNorm-fused transitions run faster on B200,
  B300, and Vera Rubin across the RFProteína pair track and SwiGLU
  transitions.
- **Protenix compact confidence.** In pipeline compact mode, Protenix skips
  unused distogram, PDE, resolved heads, and chain summaries while keeping
  pLDDT, PAE, global pTM/ipTM, clash scoring, and sample ranking unchanged.
- **Lazy model imports.** Importing a model package or building a pipeline
  loads only the requested model's modules rather than eagerly importing
  every model family.

### Fixed Issues

- **Boltz-2 CCD ligand chemistry.** Boltz-2 now loads `ccd_ligand` components
  from `mol_dir` instead of `ccd.pkl`, matching upstream Boltz-2's aromatic
  bonds and implicit hydrogens. Canonical residues and any ligand code absent
  from `mol_dir` still come from `ccd.pkl`, while Boltz-1 keeps reading
  ligands from `ccd.pkl` to match upstream Boltz-1.
- **Pair mutation in Boltz MSA.** `MSALayer` no longer mutates its input pair
  tensor `z` in place before the outer residual sum reads it, preventing
  double accumulation of the first outer-product mean update in Boltz-1 and
  Boltz-2.
- **Boltz single-window inputs.** `AtomEmbedding` now preserves the window
  axis when an input has 32 or fewer atoms (`K = 1`), fixing a rank-mismatch
  failure during structure prediction in Boltz-1 and Boltz-2.
- **RFProteína checkpoint loading.** `load_local_weights("rfproteina")` no
  longer unpickles the checkpoint with the default pickle module. It reads
  the tensors through the same restricted unpickler as `RFProteina`, which
  resolves only tensor-rebuilding globals and stubs all others so a crafted
  checkpoint cannot execute arbitrary code. This is not PyTorch's
  `weights_only` mode: the loader still passes `weights_only=False` alongside
  that restricted unpickler.
- **NGC CLI bootstrap.** `scripts/fetch_weights.sh` selects the pinned NGC CLI
  package for the host's operating system and CPU architecture (Linux
  x86_64/aarch64 and macOS) rather than assuming Linux x86_64.

## 0.2.2

### Compatibility

- **RFProteína backends.** Select the execution backend with
  `inference_backend`: `eager`, `compile`, or `bioir`. `compile` remains
  the default, so existing compiled runs keep their behavior.

### Breaking Changes

- **RFProteína is a numerical engine.** BioIR runs the encoder, the
  velocity network, the integrator, and the decoder. The host application
  owns generation, partial diffusion, search, scoring, sequence
  constraints, motif assignment, and structure output. The same host code
  runs on every backend.
- **Public API.** `sample`, `sample_partial`, `redesign`, `inverse_fold`,
  and `search` are removed. Advance a prepared state with
  `partial_simulation`, which can resume from the previous clean
  prediction. For custom feature preparation, integration, or readouts, use
  `RFProteinaTrunk.forward_features`.
- **Explicit sampler settings.** `from_reference_state_dicts` requires
  `simulation_config`. The built-in defaults serve tests and toy examples
  only. They do not match the released sampler settings, so a rollout that
  relies on them follows a different trajectory.
- **Batch lengths.** Sampling uses the actual length of each batch. Compiler
  buckets stay inside the native trunk, so seeds that came from the older
  bucket-padded path can produce different outputs.

### Performance Improvements

- **RFProteína sampling.** On an H200 with 60 steps and 180 trunk passes,
  BioIR is faster than the compiled backend in every configuration we
  measured. Single monomers run 2.3× to 4.7× faster, and batches of 8 and
  32 run 1.4× to 1.9× faster. Peak memory stays within 1.7% of the
  previous BioIR path.

## 0.2.1

### Compatibility

- **Portable wheels.** Each Linux wheel supports CPython 3.12, 3.13, and
  3.14 on its CPU architecture, either x86_64 or aarch64. The host needs
  NVIDIA driver 580 or newer and glibc 2.34 or newer. An NGC image and a
  local CUDA Toolkit are no longer required to install or run the wheel.
  Some dependencies need build tools; Triton also needs a C compiler and
  Python headers when it first runs a model.

### Breaking Changes

- **CUDA graph configuration.** `optimize()` accepts graph region roles
  or paths. Former module keys such as `token_transformer` and
  `structure_pairformer` now raise `ValueError`; use the enclosing
  region's role or path instead.

### Performance Improvements

- **Protenix sampling.** An optional frame-reuse mode skips some denoiser
  evaluations during a 200-step rollout. It is off by default and is an
  approximation, so enabling it can change predictions.
- **Attention.** Protenix atom attention and pair-biased attention use
  faster paths for supported inputs.

### Fixed Issues

- **Graph replay.** Each CUDA graph owns its cuBLAS workspace, preventing
  invalid memory access when another graph is evicted.
- **RFProteína checkpoints.** Released checkpoints with LoRA adapters can
  be loaded directly through `from_reference_state_dicts`.
- **Template chain IDs.** Templates with blank PDB chain IDs now raise a
  descriptive error instead of failing with an attribute error.
- **Dependencies.** Runtime dependency minimum versions include fixes for
  known security issues.

## 0.2.0

### Key Features and Enhancements

- **RFProteína.** BioIR runs RFProteína (RFD4) as a conditional sampler.
  One call returns a sequence and an all-atom structure from a length and
  optional conditioning.
- **Design tasks.** One model covers unconditional generation, fold-class
  and secondary-structure steering, indexed and unindexed motif
  scaffolding, protein and small-molecule binders, nucleic-acid binders,
  partial redesign, inverse folding, and metric-guided beam search.
- **Checkpoints.** Load the released velocity-network and autoencoder
  checkpoints and call `RFProteina`. Checkpoints that carry training
  metadata load.
- **Sampling schedule.** The default is the released medium policy: 60
  steps, 185 trunk passes, a denser tail on both modalities, and a decoder
  conditioned on the predicted sequence.
- **Design replay.** Sampling records one trunk recycle and replays it, so
  a shape is captured once whatever depths that schedule uses.
- **Motif coordinates.** Motif scaffolding reads internal-coordinate
  conditioning from the coordinate group. A motif supplied only as
  internal coordinates is no longer dropped.

### Performance Improvements

- **Folding replay.** For inputs up to 1024 tokens, Boltz-2, OpenFold3,
  and Protenix record one trunk recycle, one diffusion step, and the
  confidence Pairformer, and replay them on later calls of the same shape.
  Boltz-1 records the diffusion step. OpenFold2 and AlphaFold2 record one
  trunk recycle. The diffusion step extends to 2048 tokens on GPUs with at
  least 64 GiB. Larger inputs run without replay. Token counts are padded
  so nearby lengths share one recording. A serving request does not rerun
  the first recording to check it.
- **Stable replay inputs.** A replay copies only tensors that changed.
  Diffusion steps keep features, trunk outputs, and prepared biases in
  place.
- **Conditioning reuse.** Noise-independent pair and single conditioning,
  atom-pair biases, and diffusion noise levels are computed once per
  rollout. Boltz deduplicates diffusion conditioning across samples.
  Protenix reuses denoiser conditioning across samples, layers, and steps.
- **Triangle updates.** Boltz-2, Protenix, and OpenFold3 embed relative
  position in one pass. Below 512 tokens, triangle attention uses a
  narrower tile.
- **Fused triangle multiplication.** With token padding on, Boltz,
  Protenix, and OpenFold3 run triangle multiplication in the MSA,
  template, and pairformer stacks as one chain: input normalization and
  gated projections, the contraction, then output normalization,
  projection, gate, and masked residual. OpenFold2 does this in the
  Evoformer and extra-MSA stacks. RFProteína does it in the
  velocity-network pair updates. Confidence heads, OpenFold2 templates,
  and token counts that are not multiples of 8 take the dual-product
  path, including a residual add. On Hopper the output-tile weights stay
  resident while rows stream past. On Blackwell that projection also feeds
  conditioned transitions.
- **Fused attention output.** Triangle attention and pair-biased attention
  fuse the output gate, projection, and residual, including the diffusion
  adaptive output gate. A residual-free form leaves the add to the caller.
  Token transformers use it when they add the residual themselves. The
  sigmoid gate can carry the residual.
- **Fused transitions.** A transition keeps its hidden activation on chip.
  A conditioned transition that does not take that path uses the
  dual-product SwiGLU gate, then a fused SwiGLU. Adaptive normalization
  fuses the norm and the sigmoid gate.
- **Fused pair updates.** Pair-to-single averaging and single-to-pair
  outer products are fused. OpenFold2 runs the dense outer product in
  BF16. Pair-bias normalization, projection, and layout share one pass.
- **Atom transformers.** OpenFold3 and Protenix run atom attention in BF16
  inside the FP32 encoder and decoder, and gather each local atom window
  in one pass. Boltz gathers atoms by token instead of a one-hot product.
  OpenFold3 projects only the atom pairs it reads, applies the encoder
  activation inside the atom reduction, and drops the unused atom-index
  matrix.
- **Protenix trunk.** Pairformer nodes whose weights are zero are skipped.
  Triangle-bias heads are projected in the same pass as LayerNorm.
  Confidence summaries stay on the host. pLDDT weights are not rebuilt for
  every atom.
- **Longer OpenFold3 inputs.** OpenFold3 fits longer sequences with the
  same recycles, diffusion steps, samples, and confidence outputs. Static
  atom conditioning and pair conditioning stay on the device for the
  rollout. Protein conformers are prefetched.
- **Structure math.** OpenFold2 fuses inference rotation products.
  Quaternion conversion is fused. Rigid alignment reuses its solver setup.
  Diffusion noise increments are prepared once per rollout and do not
  change the random draws.
- **Less host time.** Deep MSA decoding, template binning, and the
  OpenFold2 and OpenFold3 tokenizers take less time. Boltz-2 no longer
  waits on the device at every diffusion step. A serial processor overlaps
  CPU stages with inference instead of starting a distributed runtime.
- **Pipeline confidence.** Pipelines keep the confidence scores and maps
  the writer uses and omit unused heads. Distance bins and their
  projection are fused. Existing calls keep the same arguments, and the
  written structure and confidence scores stay in place.
- **Design sampling.** RFProteína projects shared pair biases in one pass
  and conditions pair adaptive normalization once per design. The first
  pass does not recycle a zero state. Sampling does not copy results back
  to the host on every step.

### Fixed Issues

- **Ligand atom names.** Atoms outside the standard chemical vocabulary
  keep their real names and elements when a pipeline writes them.
- **SMILES ligands.** A SMILES ligand is no longer written as protein
  only, and it no longer fails at the writer with duplicate atom ids.
- **PDB templates.** OpenFold2 and OpenFold3 accept protein templates in
  PDB as well as mmCIF. Author chain ids, insertion codes, and unresolved
  residues are preserved.
- **Template chain ids.** PDB inputs use author chain ids. mmCIF inputs
  keep label chain ids. When the sequence is taken from observed residues,
  selenomethionine is mapped to methionine.
- **Protenix MSA.** MSA rows are resampled on each recycle with a fixed
  depth, so a recorded recycle still replays.
- **Protenix seed.** An omitted sampler seed follows the caller's random
  state. An explicit sampling seed still overrides it.
- **Protenix features.** Stock unbatched features are accepted, and missing
  atom windows are built inside the forward pass.
- **Protenix memory.** On GPUs with at most 24 GiB, activations are chunked
  above 1024 tokens instead of running out of memory.
- **Revised structures.** A revised RCSB entry is taken from the wwPDB
  archive when the newest RCSB file is a later remediation.
- **Downloaded archives.** Archives are checked before they are used.

The full public history for this release is on
[GitHub](https://github.com/NVIDIA-BioNeMo/BioNeMo-Inference-Runtime/commits/v0.2.0).

## 0.1.1 (2026-10-02)

### Fixed Issues

- **Sequence validation.** Protein, RNA, and DNA sequences with unsupported
  characters are
  [now rejected instead of being silently treated as unknown residues](https://github.com/NVIDIA-BioNeMo/BioNeMo-Inference-Runtime/commit/b6d02a7392e9d7d265a3e0f1d4b5d52a79c4582d).
  Ambiguous residues are normalized, and FASTA records that differ only by
  case are kept as one molecule. MSA rows with invalid characters are
  rejected.
- **OpenFold3 confidence.** pTM and ipTM
  [now score only tokens that have a valid structural frame](https://github.com/NVIDIA-BioNeMo/BioNeMo-Inference-Runtime/commit/86edd266133634c1ba1ca437316d39a63938ab8c).
  Scores no longer drop valid ligand frames or include polymers with missing
  backbone atoms.
- **Reproducible sampling.** A seed set on a request is
  [now applied when the model runs](https://github.com/NVIDIA-BioNeMo/BioNeMo-Inference-Runtime/commit/71c3fab9d0020fa4eada47b114b77fbcfaa2d8f7).
  Results no longer change based on how requests are batched. An explicit
  sampling seed still overrides the request seed.
- **Safer file access.** MSA and template paths
  [stay inside the configured input directory](https://github.com/NVIDIA-BioNeMo/BioNeMo-Inference-Runtime/commit/8c2db08b2f57d9650f5fa456a91f3aa99a0e1f00),
  and written outputs
  [stay inside the configured output directory](https://github.com/NVIDIA-BioNeMo/BioNeMo-Inference-Runtime/commit/d3505e2f60e071631af84aa374a8face44794752).
- **More reliable runs.** Model artifacts are
  [checked](https://github.com/NVIDIA-BioNeMo/BioNeMo-Inference-Runtime/commit/5721de02e95c24cf8027fef8be09d024418fae02)
  [before use](https://github.com/NVIDIA-BioNeMo/BioNeMo-Inference-Runtime/commit/6e298cb3c93d067557f7008b4992c9a0e98dde4c),
  installs are
  [more stable](https://github.com/NVIDIA-BioNeMo/BioNeMo-Inference-Runtime/commit/6b9b6fed1c843ab189889ad66e2531ff14f39674),
  and inference
  [performance](https://github.com/NVIDIA-BioNeMo/BioNeMo-Inference-Runtime/commit/c271d4d4add4e18aefd8771ab6c97072e7a2dd8c)
  and
  [runtime behavior](https://github.com/NVIDIA-BioNeMo/BioNeMo-Inference-Runtime/commit/baf13efb4cf15fbd2ac87351ae44a4c4134d251d)
  are improved.

The full public history for this release is on
[GitHub](https://github.com/NVIDIA-BioNeMo/BioNeMo-Inference-Runtime/commits/v0.1.1).

## 0.1.0 (2026-09-10)

### Key Features and Enhancements

- **First public release.** BioIR
  [runs structure-prediction models](https://github.com/NVIDIA-BioNeMo/BioNeMo-Inference-Runtime/commit/a768bda05e51855b70193e70310ad80a312e942c)
  as ordinary PyTorch modules through a GPU pipeline, from FASTA and MSA
  input to PDB or mmCIF output with confidence scores. Pipelines cover
  AlphaFold2, AlphaFold2-Multimer, OpenFold2, Boltz-1, Boltz-2, and
  OpenFold3.
- **Install from PyPI.** Python 3.12 wheels for Linux x86_64 and aarch64,
  built against CUDA 13.2,
  [install with `pip install bionemo-ir`](https://github.com/NVIDIA-BioNeMo/BioNeMo-Inference-Runtime/commit/bbf5f9ecb553a0a6707a5d37747041e0f58c81fe).
  The same wheels are attached to the GitHub release with `SHA256SUMS`.

### Compatibility

- [Release-qualified GPUs](https://github.com/NVIDIA-BioNeMo/BioNeMo-Inference-Runtime/commit/a768bda05e51855b70193e70310ad80a312e942c)
  are H200, H100, A100, L40S, GB200, and GB300. The runtime requires
  NVIDIA driver 580 or newer.
