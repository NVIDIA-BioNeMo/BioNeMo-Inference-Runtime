---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
{}
---

# Docker Images

In the BioNemo Inference Runtime (BioIR) repository,
`docker/Dockerfile` is the single source of truth for every image this project
builds. `docker/Makefile` wraps it; `.devcontainer/` consumes the `dev` target.

## Building

```bash
make -C docker help
make -C docker deps        # dependency-only image
make -C docker dev         # daily dev image
make -C docker wheel       # wheel into ./dist
make -C docker runtime     # minimal runtime image
make -C docker submodules  # check out the pinned third-party sources
```

- `deps` — runtime and dev dependencies, no source. `pyproject.toml` and
  `uv.lock` invalidate its rolling CI build cache.
- `dev` — `deps` plus a user whose UID matches yours, for daily work on a GPU.
  [`docker/dev.sh`](#without-vs-code) builds it with `TAG=dev-<dirname>` so each
  worktree gets its own image, then runs and enters the container.
- `wheel` — copies the source in with a `COPY .`, so `.dockerignore` has to stay
  accurate; builds the wheel and writes it to `./dist`.
- `runtime` — that wheel on a minimal CUDA base, for end-to-end tests and for
  deploying.
- `submodules` — builds nothing; runs `git submodule update --init --recursive`.

The dependency stages install into the digest-pinned NGC Python interpreter.
They preserve its torch and Triton builds and omit the PyPI CUDA wheels pulled
by those packages. Every package layered on top comes from a hash-checked
`uv.lock` export. This image-specific policy retains the curated NGC framework
stack without allowing the remaining dependencies to drift.

Base images are overridable:

```bash
make -C docker dev BASE_IMAGE=nvcr.io/nvidia/pytorch BASE_TAG=26.09-py3
```

`deps` deliberately is not. It builds from the Dockerfile's digest-pinned
default base, which is the compile identity the tracked CUBIN packs were built
against; a `--build-arg` there would let a rebased image claim it. `BASE_TAG`
still names the `deps` tag, though, so passing it renames the image without
changing its base — pass it only to label a build you know matches the pin.

CuTeDSL kernels ship precompiled. The default build also uses `nvcc` to compile
the source-visible ClaudeKit CUDA kernel. The toolkit version stamps the
wheel's `+cuXYZ` local version; `CUDA_TAG` overrides that version tag, and
`BUILD_JOBS` caps the compile parallelism:

```bash
make -C docker wheel CUDA_TAG=cu130 BUILD_JOBS=8
```

The wheel stage forces `BIOIR_BUILD_CUTEDSL_KERNELS=1`, overriding an opted-out
local `build.env`. The runtime stage checks the installed extension and its
library dependencies. On a GPU host, verify the SM90 launcher before testing
or benchmarking a wheel or editable install:

```bash
python -c "from bionemo_ir._torch.attention_backend.triangle_attention.claude_kit import _load_claude_kit_modules; _load_claude_kit_modules()"
```

Below is the Dockerfile stages graph

```mermaid
flowchart TB
    base --> deps
    deps --> devdeps
    devdeps --> dev
    devdeps --> wheel
    wheel -. "installs the wheel" .-> runtime
```

## Daily Development

The `dev` image carries the dependencies and no source: the checkout is
bind-mounted, so edits on the host are live and the image stays valid across
branches. Install the package once per container:

```bash
uv pip install --no-deps -e .
```

### VS Code Dev Container

The [Dev Containers][devcontainers] extension's "Reopen in Container" builds the
`dev` target through Compose and, on first create, runs that install plus
`prek install`. C++ IntelliSense stays empty until you have built once — the
install writes the `compile_commands.json` that `.clangd` reads. Delete `build/`
to force a clean configure.

### Without VS Code

From anywhere in the worktree:

```bash
docker/dev.sh
```

It builds the image, then starts or joins a long-lived container named after the
worktree directory, so a second terminal joins the shell already running.
`docker/dev.sh --help` lists the flags and the environment variables.

It mounts the same host directories the dev container does:

| Host                  | Container     | Holds                                                 |
| --------------------- | ------------- | ----------------------------------------------------- |
| the worktree          | `/bioir`      | the checkout, `build/`, the compiled `*.so`           |
| `<cache>/cache`       | `/cache`      | ccache, uv/pip caches, compiled kernels, bash history |
| `<cache>/home-cache`  | `~/.cache`    | HuggingFace hub files, torch hub, `prek` environments |
| `~/.cache/bionemo_ir` | the same path | staged checkpoints and raw downloads                  |

`<cache>` is `bionemo-ir-dev` under `XDG_CACHE_HOME`, or under `~/.cache` when
that is unset, and is **shared by every worktree**; `BIOIR_HOST_CACHE` moves it.
The weight cache is mounted at the same absolute path on both sides, so a fetch
on the host and a fetch in the container fill the same one. `BIOIR_CACHE` is
read when the container is created — change it with `docker/dev.sh --reset`.

`HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `BIOIR_NGC_ORG`, `BIOIR_NGC_TEAM` and
`NGC_API_KEY` are passed through when set. GPUs are attached when the host has
the NVIDIA container runtime; `BIOIR_GPUS` overrides that (`none`, `all`,
`"device=0"`).

## Minimal Runtime Image

`runtime` installs the built wheel onto `nvidia/cuda:*-base`, adding `gcc` and
the Python headers for Triton JIT compilation.

The CUDA base supplies `libcudart` for the source-built ClaudeKit kernel.
The host driver supplies `libcuda.so.1` through `docker run --gpus`.
The build checks that every other extension dependency resolves and rejects
CUDA math and JIT libraries outside this base's supported closure.

```bash
make -C docker runtime TAG=local
docker run --rm --gpus all bionemo-ir:runtime-local \
    python -c "import bionemo_ir; print(bionemo_ir.__version__)"
```

`runtime` is used for testing and deploying the `wheel` with minimal image size.
To run folding with it, mount the data and weights inside the container, e.g:

```bash
docker run --rm --gpus all \
    --shm-size 10g \
    --user "$(id -u):$(id -g)" --env HOME=/tmp/bioir \
    --env "USER=$(id -un)" --env "LOGNAME=$(id -un)" \
    --volume "$HOME/.cache:/tmp/bioir/.cache" \
    --volume "$HOME/.cache/bionemo_ir:$HOME/.cache/bionemo_ir" \
    --env "BIOIR_CACHE=$HOME/.cache/bionemo_ir" \
    --env BIOIR_KERNEL_CACHE_DIR=/tmp/bioir/.cache/bioir-kernels \
    --volume "$PWD:/repo:ro" \
    --workdir /tmp \
    bionemo-ir:runtime-local \
    python /repo/examples/folding/run_demo.py
```

Stage the weights first with [`scripts/fetch_weights.sh`][fetch]

`BIOIR_KERNEL_CACHE_DIR` must name a directory owned by the runtime user. Do
not place it on a filesystem writable by untrusted users. BioIR restricts the
CuTe DSL cache directory to mode `0700` and ignores cached objects it does not
own.

The runtime image precompiles Python bytecode when it installs the wheel.
The development and runtime images set `CUDA_MODULE_LOADING=LAZY` so the
CUDA driver can defer loading unused kernels. To override this for a
specific run, pass `--env CUDA_MODULE_LOADING=EAGER` to Docker.

The `devdeps`, `dev` and runtime images set `CUDA_CACHE_MAXSIZE=4294967296`, the
driver's maximum JIT cache size; CI's GPU jobs run in `devdeps`. A driver newer
than PyTorch's build can JIT PyTorch's own kernels, over 1 GiB for one model
across token counts. With the 1 GiB default the driver evicts modules, and the
next process spends seconds compiling them again. The setting applies to every
CUDA process in the container and lets the cache under `$HOME/.nv/ComputeCache`,
or `CUDA_CACHE_PATH` when set, grow to 4 GiB of disk. Mount that directory to
keep the cache across containers, and pass `--env CUDA_CACHE_MAXSIZE=<bytes>` to
choose another limit. Importing `bionemo_ir` does not change it; outside these
images, set it before the process initializes CUDA.

[devcontainers]: https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-containers
[fetch]: ../../scripts/fetch_weights.sh
