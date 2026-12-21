---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
{}
---

<div align="center">

# BioNeMo Inference Runtime

Easy, fast, and memory-efficient structure prediction inference

GPU-accelerated inference for protein, nucleic-acid, and ligand structure
prediction models — from FASTA/MSA to PDB/mmCIF.

[![Documentation][docs-badge]][docs-site] [![License][license-badge]][license]
[![CUDA][cuda-badge]][cuda-downloads] [![PyTorch][torch-badge]][pytorch]
[![PyPI][pypi-badge]][pypi]

</div>

## News

- **2026-12-17 — BioIR 0.3.0**: Up to **17.75x** folding speedup over OSS
  PyTorch eager and **17.84x** over `torch.compile` on Blackwell (`GB300`:
  `17.75x` OpenFold2 monomer, `16.81x` OpenFold3, `10.60x` Boltz-2, `9.70x`
  Protenix-v2, and `9.25x` OpenFold2 multimer vs. eager; `10.18x` on RFProteína
  design vs. eager), plus **1.60x–1.89x** lower BioIR latency on `GB300` vs.
  `H100` (up to **13.73x** vs. `torch.compile` and **13.51x** vs. eager on
  `H100`). Ships Blackwell transition optimizations, default
  `frame_reuse_period="auto"` on OpenFold3 and Protenix-v2, and model-only base
  install (`bionemo-ir`) with `bionemo-ir[all]` for full pipelines
  ([Changelog](CHANGELOG.md), [Benchmarks](docs/ref/benchmark.md)).
- **2026-11-19 — BioIR 0.2.2**: Refactored RFProteína into a standalone
  numerical engine with selectable `eager`, `compile`, and `bioir` backends
  ([Changelog](CHANGELOG.md)).
- **2026-10-29 — BioIR 0.2.1**: Shipped portable `manylinux_2_34` Linux wheels
  for CPython 3.12–3.14 (`x86_64` and `aarch64`) with no local CUDA Toolkit or
  NGC container required ([Changelog](CHANGELOG.md)).
- **2026-10-20 — BioIR 0.2.0**: Added RFProteína (`RFD4`) protein design,
  CUDA-graph replay across folding and design models, and fused CuTeDSL kernels
  from Ampere through Blackwell ([Changelog](CHANGELOG.md)).
- **2026-09-10 — BioIR 0.1.0**: First public PyPI release covering AlphaFold2,
  OpenFold2, Boltz-1, Boltz-2, and OpenFold3 ([Changelog](CHANGELOG.md)).

## About

BioNeMo Inference Runtime (BioIR) is NVIDIA's library for structure-prediction
inference. A five-stage GPU pipeline turns AlphaFold-lineage and all-atom models
into PDB/mmCIF with confidence scores. Models stay ordinary `nn.Module`s — no
TensorRT engine build.

## Disclaimer

BioIR is in a Beta state, may not be fully functional, may contain errors or
design flaws, and may be changed at any time without notice. We appreciate your
feedback to improve and iterate on our products.

## Getting Started

The [notice and disclaimer](#notice-and-disclaimer) applies to separately
downloaded dependencies, model checkpoints, and metadata.

### Prerequisites

- **Linux, x86_64 or aarch64**, with an NVIDIA GPU. The wheels are
  `manylinux_2_34`, so the host needs glibc 2.34 or newer — Ubuntu 22.04, RHEL 9
  or later.
- **Driver 580 or newer.** The dev image carries a CUDA 13.4 build of PyTorch.
  An older driver runs it only through the forward-compatibility shim, which we
  have measured hanging and crashing part-way through a run rather than merely
  running slowly — results taken on one are discarded, not corrected.
  Vera Rubin (SM107) needs the R615 driver; the CUDA 13.4 preview driver is
  not enough.
- **CPython 3.12, 3.13, or 3.14.** Each architecture's wheel uses the
  `cp312-abi3` stable ABI and supports all three versions.
- **Docker** and the **NVIDIA Container Toolkit**, to build from source in the
  dev container. Installing the wheel needs neither.

PyTorch and the CUDA math libraries arrive as wheel dependencies, or in
`nvcr.io/nvidia/pytorch:26.09-py3` when you use the container. Building the
extension from source outside a container needs a C++17 compiler and CUDA
headers as well — [`docs/dev.md`][dev-prerequisites].

[dev-prerequisites]: docs/dev.md#prerequisites-for-bioir-development-workflow

### Supported GPUs

BioIR runs on the Ampere, Ada Lovelace, Hopper, Blackwell, and Vera Rubin GPUs
listed in the [support matrix](docs/ref/support-matrix.md#gpus). That page also
shows which fused kernels apply to each architecture. The
[Benchmarks](docs/ref/benchmark.md) page reports measured speedup, peak memory,
and accuracy across sixteen GPUs, including the six qualified for this release
(H200, H100, A100, L40S, GB200, and GB300).

### Install

BioIR is published on PyPI, one wheel per CPU architecture. Choose one of the
two installs.

The models and the data pipelines, which the examples need:

```bash
pip install "bionemo-ir[all]"
```

The models only, for code that prepares its own input tensors:

```bash
pip install bionemo-ir
```

The wheel ships the kernels precompiled. It needs the driver's `libcuda.so.1`,
but no local CUDA Toolkit or NGC image. pip installs PyTorch, CUDA libraries,
and other dependencies separately. Some dependencies build from source, and
Triton needs a C compiler and Python headers on first use. See
[`docs/install.md`](docs/install.md) for the full requirements. The container
below is for working on BioIR itself.

> **Version note:** Repository files can be ahead of the latest PyPI release.
> When using an installed wheel, open
> [docs.nvidia.com/bionemo/inference-runtime][docs-site] and select your
> installed version in the version selector.

### Build from source

Clone the repository over HTTPS and fetch its submodules and LFS objects:

```bash
git lfs install &&
  GIT_LFS_SKIP_SMUDGE=0 \
    git clone --recurse-submodules \
    https://github.com/NVIDIA-BioNeMo/BioNeMo-Inference-Runtime.git &&
  cd BioNeMo-Inference-Runtime
```

If you use [SSH authentication with GitHub][github-ssh], clone
`git@github.com:NVIDIA-BioNeMo/BioNeMo-Inference-Runtime.git` instead.

On a host with the required compiler and CUDA headers, uv provisions the pinned
Python and exact dependency set, builds the editable extension, and runs tools
inside that environment:

```bash
uv sync --locked
uv run --locked scripts/fetch_weights.sh --model boltz-2
uv run --locked python examples/folding/run_demo.py --output-dir output
```

The supported container workflow remains available when the host is not
configured:

```bash
docker/dev.sh
```

Then run inside its shell:

```bash
uv lock --check
uv pip install --no-deps -e .
scripts/fetch_weights.sh --model boltz-2
python examples/folding/run_demo.py --output-dir output
```

Checkpoints come from their upstream publishers and need no NVIDIA credentials;
anything that cannot be fetched is skipped, and the tests needing it skip too.
Running `uv run --locked scripts/run_tests.sh` on the host, or
`scripts/run_tests.sh` in the container, stages weights and runs the suite the
way CI does.

See [`docs/dev.md`](docs/dev.md#prerequisites-for-bioir-development-workflow)
for the host prerequisites, environment details and wheel build.
[`docs/ref/docker-images.md`](docs/ref/docker-images.md) covers the images and
what `docker/dev.sh` mounts.

## Documentation

BioIR documentation lives under [`docs/`](docs/) and is published with Fern.
See the [full documentation index](docs/README.md) for every page:

- **Get started**: [Overview](docs/overview.mdx),
  [Installation](docs/install.md), [Quickstart](docs/quickstart.md), and
  [Troubleshooting](docs/troubleshooting.md)
- **Scale & optimize**: [Ray multi-GPU inference](docs/ray.md),
  [Optimize Ray workflows](docs/ray.md#optimize-ray-workflows), and
  [Benchmarks](docs/ref/benchmark.md)
- **Reference**: [API reference](docs/ref/api.md),
  [Architecture](docs/ref/architecture.md),
  [Configuration](docs/ref/config.md),
  [Support matrix](docs/ref/support-matrix.md), and
  [Model weights](docs/ref/model-weights.md)
- **Advanced guides**: [Port a model](docs/advanced/port-model.md),
  [Port a data pipeline](docs/advanced/port-data-pipeline.md),
  [Accelerate a custom model](docs/advanced/accelerate-custom-model.md),
  [Collectors](docs/advanced/collect-inputs.md), and
  [RFProteína design](docs/advanced/design-with-rfproteina.md)
- **Examples & development**: [Folding example](examples/folding/README.md),
  [Programs example](examples/programs/README.md),
  [Developer guide](docs/dev.md), [Coding guidelines](docs/coding.md), and
  [Changelog](CHANGELOG.md)

## Benchmarks

### Methodology

Folding benchmarks over a bench set the shipped
[`rebuild_dataset.py`](skills/bench-perf-oss/dataset/) builds from RCSB
and NVIDIA's MSA Search NIM — there is no dataset release to download.
Template-bearing samples included: both sides load every bundled MSA and attach
every listed template.

- One GPU, serial, one structure per forward call.
- Time only GPU-synchronized `model.forward()`. Featurization, transfers,
  postprocessing, writing, and scoring stay outside the window.
- Discard one warmup forward, then report one measured forward per sample.
- BioIR runs its default optimized config, which captures CUDA graphs of each
  model's trunk recycle, diffusion step, and confidence Pairformer (OpenFold2:
  trunk recycle only) for inputs up to 1024 tokens, or 2048 for the diffusion
  step on GPUs with at least 64 GiB; larger inputs run those regions eagerly.
  OpenFold3 and Protenix-v2 use BioIR's default `frame_reuse_period="auto"`,
  while Boltz-2 runs exact (`frame_reuse_period=0`). The results below were
  measured 2026-12-16 on BioIR 0.3.0.
- OSS runs its own inference script: eager always, plus `torch.compile` when it
  passes a dynamic-shape probe.
- Runtime knobs match on both sides — 200 sampling steps, 3 or 5 diffusion
  samples, and per-model recycling.
- Score written structures with OpenStructure lDDT and DockQ. Speedup is
  `OSS forward / BioIR forward`; above 1 favors BioIR.

### Results

![BioIR vs. OSS inference latency and generational scaling across Hopper and Blackwell](docs/assets/latency-comparison.png)

<!-- BEGIN generated: benchmark summary -->

| Model                           | H100            | H200            | B200            | GB200           | GB300           |
| ------------------------------- | --------------- | --------------- | --------------- | --------------- | --------------- |
| Boltz-2                         | 4.83x / 8.44x   | 4.68x / 7.58x   | 5.31x / 8.60x   | 5.82x / 10.00x  | 6.62x / 10.60x  |
| OpenFold3                       | 7.94x / 11.15x  | 7.34x / 10.48x  | 9.88x / 13.61x  | 11.80x / 15.16x | 12.40x / 16.81x |
| OpenFold2 / AlphaFold2 monomer  | 13.73x / 13.51x | 12.56x / 12.80x | 13.10x / 14.12x | 16.43x / 16.51x | 17.84x / 17.75x |
| OpenFold2 / AlphaFold2 multimer | 6.06x / 6.99x   | 5.84x / 6.85x   | 6.52x / 7.93x   | 6.98x / 8.36x   | 7.72x / 9.25x   |
| Protenix-v2                     | — / 6.62x       | — / 6.05x       | — / 7.17x       | — / 8.57x       | — / 9.70x       |

Geomean speedup, `vs OSS torch.compile / vs OSS PyTorch eager`; above 1 favors
BioIR. Protenix-v2 has no `torch.compile` path. All sixteen GPUs (including
A100, Ada, B300, Blackwell workstation/server, GB10, and Vera Rubin), per-model
latency, accuracy and peak memory, RFProteína results, and how to reproduce any
of it: [`docs/ref/benchmark.md`](docs/ref/benchmark.md).

<!-- END generated: benchmark summary -->

The [`bench-perf-oss` agent skill](skills/bench-perf-oss/SKILL.md) has
the full gates, environment isolation, result schema, and charting protocol.

[github-ssh]:
  https://docs.github.com/en/authentication/connecting-to-github-with-ssh

## Contributing

We welcome contributions. See [`CONTRIBUTING.md`](docs/CONTRIBUTING.md) for
policy and [`docs/dev.md`](docs/dev.md) for the development workflow.

## Citation

If you use BioIR in your research, please cite it via
[`CITATION.cff`](CITATION.cff).

## Contact / Support

- Bugs and feature requests:
  [GitHub Issues](https://github.com/NVIDIA-BioNeMo/BioNeMo-Inference-Runtime/issues/new/choose)
- Usage questions:
  [GitHub Discussions](https://github.com/NVIDIA-BioNeMo/BioNeMo-Inference-Runtime/discussions)
- Security vulnerabilities: see [`SECURITY.md`](docs/SECURITY.md) — do **not**
  file a public issue

## License

NVIDIA-authored BioIR code is licensed under the [Apache License 2.0][license].
Distribution compliance material is available here:

- [Third-party notices and attributions][third-party-notices]
- [Full third-party license texts][third-party-licenses]
- [Gemmi 0.7.5 corresponding source][gemmi-source], licensed under MPL-2.0 or
  LGPL-3.0-or-later; BioIR distributes it under the MPL-2.0 option

### Git submodules

This repository declares four git submodules in [`.gitmodules`](.gitmodules).
One provides headers compiled into the released extension, while the other three
are reference-test submodules not bundled in the released wheel:

- `3rdparty/cutlass` — <https://github.com/NVIDIA/cutlass.git> — BSD-3-Clause
  (compiled into the released extension)
- `3rdparty/openfold-3` — <https://github.com/aqlaboratory/openfold-3.git> —
  Apache-2.0 (reference-test submodule)
- `3rdparty/protenix` — <https://github.com/bytedance/Protenix.git> —
  Apache-2.0 (reference-test submodule)
- `3rdparty/RFD4-Proteina` —
  <https://github.com/RosettaCommons/RFD4-Proteina.git> — BSD-3-Clause
  (reference-test submodule)

See [`THIRD_PARTY_NOTICES.md`][third-party-notices] for full provenance and
distribution details.

## Notice and Disclaimer

The following notice applies to separately downloaded components, including
runtime dependencies, model checkpoints, and chemical metadata.

**NOTICE AND DISCLAIMER:** This software automatically retrieves, accesses or
interacts with external materials. Those retrieved materials are not distributed
with this software and are governed solely by separate terms, conditions and
licenses. You are solely responsible for finding, reviewing and complying with
all applicable terms, conditions, and licenses, and for verifying the security,
integrity and suitability of any retrieved materials for your specific use case.
This software is provided "AS IS", without warranty of any kind. The author
makes no representations or warranties regarding any retrieved materials, and
assumes no liability for any losses, damages, liabilities or legal consequences
from your use or inability to use this software or any retrieved materials. Use
this software and the retrieved materials at your own risk.

[gemmi-source]: https://github.com/project-gemmi/gemmi/tree/v0.7.5
[cuda-badge]:
https://img.shields.io/badge/CUDA-13.4-76B900.svg?style=flat&logo=nvidia&logoColor=white
[cuda-downloads]: https://developer.nvidia.com/cuda-downloads
[docs-badge]:
  https://img.shields.io/badge/docs-latest-brightgreen.svg?style=flat
[docs-site]: https://docs.nvidia.com/bionemo/inference-runtime/
[license]: LICENSE
[license-badge]:
  https://img.shields.io/badge/license-Apache%202.0-blue.svg?style=flat
[pypi]: https://pypi.org/project/bionemo-ir/
[pypi-badge]: https://img.shields.io/pypi/v/bionemo-ir.svg?style=flat&label=PyPI
[pytorch]: https://pytorch.org/
[torch-badge]:
https://img.shields.io/badge/PyTorch-%3E%3D2.13-EE4C2C.svg?style=flat&logo=pytorch&logoColor=white
[third-party-licenses]: LICENSES
[third-party-notices]: THIRD_PARTY_NOTICES.md
