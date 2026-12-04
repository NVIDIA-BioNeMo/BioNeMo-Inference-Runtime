---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
{}
---

# Development Workflow

How to build, run, test, and lint BioNeMo Inference Runtime (BioIR). For coding
style and conventions, refer to [Coding Guidelines](coding.md); for the public
API, refer to [Python API](ref/api.md).

## Prerequisites for BioIR Development Workflow

- **GPU**: An NVIDIA GPU listed in the [BioIR Support Matrix][support-matrix].
  - BioIR's CuTeDSL kernels, CUDA graphs, and CUDA runtime paths use NVIDIA GPU
    capabilities; they do not run on CPU-only or non-NVIDIA systems. Which
    architectures the fused kernels cover, and what the rest fall back to, is in
    [Support Matrix][support-matrix].
  - H200, H100, A100, L40S, GB200, and GB300 are release-qualified with measured
    speed, peak memory, and accuracy in the [benchmarks][benchmarks].

- **Driver**: minimum version [580][driver-580] (R615 on Vera Rubin).
  - The NVIDIA Container Toolkit (below) reads the CUDA version requirement off
    the image label and enforces it at `docker run`.

- **Docker**: [Docker Engine][docker-engine] (minimum version 23.0.1), and the
  [NVIDIA Container Toolkit][container-toolkit] (minimum version 1.13.5).
  - They are needed for `docker/dev.sh` and `make -C docker wheel`.
  - Ignore them if the host already has Python and the toolchain below, and
    docker is not used.

- **Python**: 3.12 for source development. `.python-version` selects the latest
  3.12 patch through uv, and the extension targets `cp312-abi3`. The package
  metadata declares `requires-python >=3.12,<3.15`; `uv.lock` resolves Python
  3.12, 3.13 and 3.14 on x86_64 and aarch64, and CI installs and tests the
  release wheel on each. Lift the cap only after the dependencies publish wheels
  for the next Python and CI tests it.

- **uv**: 0.13.x on a configured host. [Install uv][uv-install] if it is not
  already available. The development image includes the repository's minimum
  accepted version.

- **Toolchain**: a C++17 compiler and the CUDA toolkit, including `nvcc`, to
  build the extension from source. CMake and nanobind are declared build
  dependencies, so the build frontend supplies them.

Verify these requirements with the commands in
[Collecting System Information][system-information]. If the requirements are
not met, follow the [GPU Stack][gpu-stack] guide.

CuTeDSL kernels are **precompiled**. The default extension also compiles the
ClaudeKit SM90 triangle-attention kernel with `nvcc`, on both x86_64 and
aarch64. Running a wheel needs no CUDA compiler: it needs the driver's
`libcuda.so.1`, plus a C compiler and `Python.h` for Triton's launcher.

Host and development-container commands use uv and the committed lock. The
container reuses its preinstalled locked dependencies for native rebuilds.

For convenience, `docker/dev.sh` builds the dev image and opens a shell in it,
with the checkout and the caches — weights, ccache, uv/pip, compiled kernels —
mounted from the host; refer to [Docker Images][docker-images].

[system-information]: ref/system-information.md
[gpu-stack]: ref/gpu-stack.md
[docker-images]: ref/docker-images.md
[support-matrix]: ref/support-matrix.md#gpus
[benchmarks]: ref/benchmark.md
[driver-580]: https://docs.nvidia.com/datacenter/tesla/tesla-release-notes-580-65-06
[docker-engine]: https://docs.docker.com/engine/install
[container-toolkit]: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/index.html
[uv-install]: https://docs.astral.sh/uv/getting-started/installation/

## Clone the Repository

Clone the repository over HTTPS and fetch its Git LFS objects and submodules:

```bash
git lfs install &&
  GIT_LFS_SKIP_SMUDGE=0 \
    git clone --recurse-submodules \
      https://github.com/NVIDIA-BioNeMo/BioNeMo-Inference-Runtime.git &&
  cd BioNeMo-Inference-Runtime
```

If you use [SSH authentication with GitHub][github-ssh], replace the URL with
`git@github.com:NVIDIA-BioNeMo/BioNeMo-Inference-Runtime.git`.

That leaves you on the host checkout.

## Create the development environment

### Configured host

From the repository root, create the locked Python 3.12 environment and build
the editable native extension:

```bash
uv sync --locked
uv run --locked python -c "from bionemo_ir._torch.attention_backend.triangle_attention.claude_kit import _load_claude_kit_modules; _load_claude_kit_modules()"
uv run --locked prek install
```

uv downloads a compatible Python when the host has no Python 3.12 interpreter.
It installs the `dev` dependency group by default. Put the CUDA toolkit's
`bin/` directory on `PATH` before building. `CUDA_TAG` overrides only the
wheel's version tag; it does not replace the CUDA compiler:

```bash
CUDA_TAG=cu134 uv sync --locked
```

### Development container

Build the image and open its shell from the host:

```bash
docker/dev.sh
```

The image already contains the third-party dependencies. Verify the checked-out
lock, register the editable project in its writable environment, and install the
hooks inside the shell:

```bash
uv lock --check
uv pip install --no-deps -e .
prek install
```

## Build

### Build a Wheel

From the host, invoke the containerized wheel build. The source is copied into
the image rather than mounted, so your checkout is untouched and only `dist/` is
written.

```bash
# Run from the host; this command builds the wheel in a container.
make -C docker wheel
ls dist
```

The artifact is `bionemo_ir-<version>+cu<xyz>-cp312-abi3-linux_<arch>.whl`.

To build directly on a configured host or inside the development container, use
the lock-constrained repository wrapper:

```bash
scripts/build_wheel.sh --out-dir dist
```

The wrapper exports the exact `build` group from `uv.lock`, constrains the
isolated PEP 517 environment with its hashes, and invokes `uv build`. It shares
`build/` with the [editable install](#editable-install), and it deletes the
extension from the source tree on its way through — every real build does, so a
stale copy cannot shadow the fresh one — but only an editable install puts one
back. Until you reinstall, `pytest` refuses to collect: the session starts by
requiring the extension and stops with the reason it could not load it.

Restore the host editable build with:

```bash
uv sync --locked --reinstall-package bionemo-ir
```

### Editable Install

On a configured host, `uv sync` creates `.venv`, installs the locked `dev`
group and installs BioIR in editable mode. Activate that environment for plain
`python`, `pip`, and `prek` commands:

```bash
uv sync --locked
source .venv/bin/activate
```

Inside the development container, verify the lock and register the mounted
checkout without resolving dependencies again:

```bash
uv lock --check
uv pip install --no-deps -e .
```

Both paths compile `bionemo_ir.libs._cutedsl_kernels`, a CPython 3.12 stable ABI
(`.abi3.so`) nanobind extension embedding verified CUBIN build artifacts.
ClaudeKit links the CUDA runtime statically; the host supplies `libcuda.so.1`.
Generated packs and records are excluded from Git. Before an isolated build,
obtain the matching complete `build/cubin_corpus` artifact from CI and select
its extracted directory:

```bash
export BIOIR_CUBIN_ARTIFACT_ROOT="$PWD/build/cubin_corpus"
```

A source-free checkout uses the matching corpus from CI with the same
`BIOIR_CUBIN_ARTIFACT_ROOT` setting. Source distributions stage verified
payloads inside the archive, so their native build needs no private compiler
code. Verify the active environment:

```bash
python -c "from bionemo_ir._torch.attention_backend.triangle_attention.claude_kit import _load_claude_kit_modules; _load_claude_kit_modules()"
```

Importing the extension alone does not prove it contains the SM90 launcher.
Keep `BIOIR_BUILD_CUTEDSL_KERNELS=1` for source builds used on Hopper. A
missing launcher makes the heuristic router log a warning once per process
and use the slower SM80 CuTeDSL kernel for eligible BF16 D=32 calls.

After warmup or inference, each `HeuristicTriangleAttention` backend exposes
`route_provenance`: a JSON-serializable list of selected delegates keyed by
device, dtype, batch, tokens, rows, heads, head dimension and LSE request.
Save it with run metadata outside the timed region. It includes every cached
shape, including routes used by CUDA graph replays; `last_backend_name` only
describes the most recent Python call.

### CuTeDSL Compiler

The compiler and its TVM-FFI launcher live in the `cutedsl` dependency group,
which `dev` includes. The package itself does not depend on them. Without the
compiler, supported variants launch their shipped CUBINs, as a source-free
build does. Configurations without a shipped CUBIN use the operator's fallback
where available, such as AdaLN's vanilla PyTorch implementation. Only functions
that compile from source import the compiler.

`nvidia-cutlass-dsl[cu13]` declares both `nvidia-cutlass-dsl-libs-cu12` and
`nvidia-cutlass-dsl-libs-cu13`, plus `nvidia-cutlass-dsl-libs-base` and
`nvidia-cutlass-dsl-libs-core`. The 4.8.0 toolkit wheels do not share paths:
each installs its own `_cutlass_ir.cu12` or `_cutlass_ir.cu13` module, and the
loader selects the newest flavor the CUDA driver supports. Installing the
CUDA 13 wheel last therefore does not replace the CUDA 12 compiler. The CUDA
12 wheel embeds ptxas 12.9; the CUDA 13 wheel embeds ptxas 13.4.
`pyproject.toml` excludes `nvidia-cutlass-dsl-libs-cu12`, so a locked install
on this image only has the CUDA 13 compiler.

Use the `nvidia-cutlass-dsl` version `pyproject.toml` pins. The CUBIN build
tooling refuses to publish packs when the imported compiler is not that
wheel.

uv's host project workflow builds in an isolated environment constrained by the
`build` group in `uv.lock`. The image installs the same build and development
groups on top of the NGC Python environment so it keeps the tested torch,
Triton, and CUDA stack; `--no-deps` adds only the mounted checkout to its
writable development venv. Do not use the container command in a general
interpreter because it suppresses dependencies the package requires.

The isolated build environment does not have `torch`. The wheel's CUDA tag
comes from `nvcc` first. To label a build explicitly while keeping the native
extension enabled:

```bash
# Configured host.
CUDA_TAG=cu134 uv sync --locked

# Development container.
CUDA_TAG=cu134 uv pip install --no-deps -e .
```

On a configured host, uv tracks `setup.py`, the CMake and C++ sources,
committed CUBIN indexes and packs, `build.env`, and build-affecting environment
variables in the editable project's cache key. A later `uv run` or `uv sync`
rebuilds the extension when one of those inputs changes. Python-only edits
remain immediately visible through the editable install.

### Change dependencies

Consumer dependency ranges live in `[project.dependencies]` in `pyproject.toml`.
Development-only requirements live in `[dependency-groups]`. The focused `build`
group pins PEP 517 requirements; `cutedsl` holds the kernel compiler; `release`
adds artifact inspection tools and is not installed in the default environment.

Regenerate and verify the exact development resolution after either dependency
source changes:

```bash
uv lock
uv sync --locked
```

The lock covers Python 3.12, 3.13, and 3.14 on Linux x86_64 and aarch64.
Resolution fails when a wheel-only dependency does not support any of those
targets. Upgrade deliberately with `uv lock --upgrade`, inspect the lock diff,
then run the same locked sync and test gates; routine `uv lock` preserves
versions already selected.

## Run

### Data Dependencies

The commands below use the configured-host form. Inside the development
container, omit the `uv run --locked` prefix. In a release-wheel environment,
also omit it and run the script from a checkout with the environment
activated, for example `scripts/fetch_weights.sh --model boltz-2`:
`uv run --locked` builds BioIR from source. The script needs `bash` and `curl`.

Two things are needed:

- **Inputs**: `examples/data/samples/` carries small, real inputs — monomers,
  heterooligomers, `RNA/DNA/ligand` complexes, MSAs, and templates — so both
  routes below have something to fold without assembling your own data.

- **Weights**: pull the Boltz-2 and OpenFold2 checkpoints into the shared
  cache.

  ```bash
  uv run --locked scripts/fetch_weights.sh --model boltz-2
  uv run --locked scripts/fetch_weights.sh --model openfold2
  ```

  OpenFold3 uses a gated Hugging Face checkpoint. Create a Hugging Face account,
  request access and accept the terms on [`OpenFold/OpenFold3`][openfold3-hf],
  then export a token and fetch the checkpoint:

  ```bash
  export HF_TOKEN=hf_...
  uv run --locked scripts/fetch_weights.sh --model openfold3
  ```

  The script reads only `HF_TOKEN`. A token stored by `hf auth login` covers
  only the automatic download on the first prediction.

  Protenix-v2 weights are not public: `--source ngc` stages them from NGC,
  and BioIR never fetches them or the chemical metadata from a public
  source. Stage the metadata, or weights without NGC access, by hand as
  described in [Protenix metadata](ref/model-weights.md#protenix-metadata).

  Refer to [Model Weights](ref/model-weights.md) for the other
  families, cache layout, token alternatives, and manual checkpoint staging.

### Run From the Wheel

The wheel is self-contained: the CUBINs are compiled into the extension, so
running needs no source checkout, no CMake, and no CUDA toolkit — only a driver
providing `libcuda.so.1` and the [build tools][install-build-tools] Triton uses
for its launcher.

[install-build-tools]: install.md#install-build-tools

In the dev image every dependency is already installed, so build the venv on top
of them and install the wheel alone:

```bash
python -m venv --system-site-packages /tmp/venv
/tmp/venv/bin/pip install --no-deps dist/bionemo_ir-*.whl
/tmp/venv/bin/python examples/folding/run_demo.py --output-dir /tmp/bioir-demo
```

An empty environment instead makes pip resolve the whole dependency closure —
torch, ray, and the rest — from PyPI, which takes a while on a cold pip cache.
The demo runs the data pipeline, so ask for the `all` extra. Without it, pip
installs the models only:

```bash
python -m venv /tmp/venv
/tmp/venv/bin/pip install "$(echo dist/bionemo_ir-*.whl)[all]"
```

That is the slower path and the stricter one: `--no-deps` above says nothing
about whether the wheel's dependencies are declared correctly.

Python puts the script's own directory on `sys.path`, not the repo root, so this
imports the installed package even when run from the checkout. That makes it the
check that a change survives packaging: a module that only imports because the
source tree happened to be on `sys.path` fails here. The
[minimal runtime image](ref/docker-images.md#minimal-runtime-image) applies both
checks at once, on a CUDA base carrying nothing else.

### Run From the Code

With the editable install from [Build](#build):

```bash
uv run --locked python examples/folding/run_demo.py            # Boltz-2 on the bundled T1031 sample
uv run --locked python examples/folding/run_demo.py \
    --model-source openfold3 \
    --input examples/data/samples/monomers/T1031.json \
    --output-dir output
uv run --locked python examples/folding/run_demo.py \
    --model-source protenix-v2 \
    --input examples/data/samples/heterooligomers/7sfy.json \
    --output-dir output
uv run --locked python examples/folding/run_demo.py --help
```

The default run writes `T1031.cif` and `T1031_scores.json` to the output
directory, and takes a few minutes on an A100. Which model sources the demo can
drive is in [the folding demo README](../examples/folding/README.md) —
it is narrower than the support matrix.

## Test

```bash
uv run --locked scripts/run_tests.sh
```

This stages missing model weights, then runs pytest in two phases: an
xdist-parallel bulk phase, then the trees that must run serially.

Expect a green run with a large number of skips, from missing checkpoints or
inputs — what actually runs depends on what you staged.

```bash
uv run --locked scripts/run_tests.sh --no-weights
uv run --locked scripts/run_tests.sh --help
```

For one tree, file, or case, call `pytest` directly:

```bash
uv run --locked pytest -q tests/ops
uv run --locked pytest -q tests/_torch
uv run --locked pytest -q tests/ops/test_gated_sigmoid.py::test_gated_sigmoid_config_selection_is_source_free
```

`BIOIR_DEBUG_ASSERTS=1` turns on device-side input validation (for example
the left-aligned pair-mask check of the CuTeDSL attention backends). Each
check reads a device tensor back to the host, which stalls the launch queue
and is illegal inside CUDA-graph capture, so it is off by default.

## Lint and Format

Style is enforced by [prek](https://github.com/j178/prek), which runs the hooks
pinned in `prek.toml`. The default `dev` group installs it; wire up the git
hooks once:

```bash
uv run --locked prek install
```

They then run on `git commit`. To run them by hand:

```bash
uv run --locked prek run
uv run --locked prek run --all-files
```

A clean `uv run --locked prek run --all-files` is required for every PR, and
CI runs the same hooks. `prek.toml` lists them: a formatter and a linter per
language in the tree, plus the SPDX license header every source file carries.
Inside the development container, use the equivalent bare `prek` commands.

Both CI systems run their CPU gates through `scripts/ci/`: `style.sh` wraps the
hooks above, and `contract.sh` runs the build-contract and CUBIN suites with no
GPU and no built extension.

Release CI checks the installed wheel's dependencies without modifying their
metadata. It treats the known cuSPARSELt ARM64 wheel-tag defect as a warning
because PyTorch's exact dependency pin excludes the corrected post-release.
Every other dependency-check failure blocks wheel acceptance. See the
[installation note][wheel-installation].

[wheel-installation]: install.md#install-the-package

## Open a Pull Request

Fork, then sign commits with `git commit -s`; refer to
[Contributing](CONTRIBUTING.md). Ensure all three pass:

- **Style** — `uv run --locked prek run --all-files`
- **Build** — `uv sync --locked`, then import the extension
- **Tests** — `uv run --locked scripts/run_tests.sh`

Write the MR/PR title as the commit you want in history; squash is the default.
Refer to [Commits](coding.md#commits).

[github-ssh]: https://docs.github.com/en/authentication/connecting-to-github-with-ssh
[openfold3-hf]: https://huggingface.co/OpenFold/OpenFold3
