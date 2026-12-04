---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
{}
---

# Troubleshooting

Common installation, authentication, API-version, and runtime errors in BioNeMo
Inference Runtime (BioIR), with exact remedies. For host driver installation,
Docker, and Secure Boot issues, refer to [GPU Stack](ref/gpu-stack.md).

## Missing `[all]` Extra on Pipeline Imports

**Error:**

```text
ModuleNotFoundError: The 'rdkit' package is not installed. It is part of the BioIR data pipeline. Install it with: pip install "bionemo-ir[all]"
```

**Cause:** Starting in BioIR 0.3.0, `pip install bionemo-ir` installs only the
model runtime. The data pipelines (input parsing, featurization, Ray serving,
and CIF writing) require the `all` extra.

**Fix:** Install the `all` extra into the active environment:

```bash
pip install "bionemo-ir[all]"
```

If your code prepares input tensors directly and calls model modules without the
data pipeline, keep the base `bionemo-ir` install.

## API and Installed Wheel Version Mismatch

**Error:**

```text
ModuleNotFoundError: No module named 'bionemo_ir.experimental.workflows'
```

**Cause:** Your script imports an API from a different BioIR release than the
wheel installed in the active environment (for example, calling a newer workflow
module against an older release wheel).

**Fix:** Check your installed version first:

```bash
python -c "import bionemo_ir; print(bionemo_ir.__version__)"
```

Then open
[docs.nvidia.com/bionemo/inference-runtime](https://docs.nvidia.com/bionemo/inference-runtime/)
and select the version reported by that command in the version selector, or
upgrade your wheel to match the documentation you are following.

## OpenFold3 Download Fails with HTTP 401

**Error:** `401 Client Error: Unauthorized` when loading `openfold3`, or
`scripts/fetch_weights.sh --model openfold3` skips the download.

**Cause:** The OpenFold3 checkpoint on Hugging Face (`OpenFold/OpenFold3`) is
gated and rejects anonymous requests.

**Fix:**

1. Create a Hugging Face account and accept the model terms on
   [`OpenFold/OpenFold3`](https://huggingface.co/OpenFold/OpenFold3).
2. Generate a read access token and export it before fetching or running:

```bash
export HF_TOKEN="<your-huggingface-token>"
scripts/fetch_weights.sh --model openfold3
```

Refer to [Model Weights](ref/model-weights.md) for offline staging, NGC
Protenix-v2 weights, and cache paths.

## GPU Out of Memory (`torch.OutOfMemoryError`)

**Cause:** Pairwise representations scale as `O(N^2)` in token count `N`, and
CUDA graph capture reserves workspace for captured regions.

**Fixes:**

- **Keep compact confidence enabled.** Pipeline workflows default to
  `compact_confidence=True`, which streams pair projections and skips unused
  confidence heads. Do not disable it on long inputs.
- **Free consumed input features on Protenix.** Keep the pipeline default
  `consume_input_features=True` in `runtime_args`.
- **Reduce parallel diffusion samples.** Set `max_parallel_samples=1` (or lower
  `diffusion_samples`) in `runtime_args` for Boltz-1, Boltz-2, and OpenFold3.
- **Disable CUDA graphs on tight VRAM.** By default, BioIR captures graphs up to
  1,024 tokens (2,048 for diffusion on GPUs with at least 64 GiB) and runs
  larger inputs eagerly. On 24 GiB cards, disable graph capture explicitly when
  memory is tight; refer to [CUDA graphs](ref/api.md#cuda-graphs).

## Unsupported NVIDIA Driver Version

**Symptom:** CUDA initialization failures, silent hangs, or `SIGFPE` crashes on
hosts with NVIDIA driver older than 580, or launch failures on Vera Rubin hosts
running a preview driver.

**Cause:** BioIR wheels require NVIDIA driver **580 or newer** (and **R615** on
Vera Rubin). Drivers older than 580 rely on the CUDA forward-compatibility shim,
which is unsupported.

**Fix:** Verify the driver with `nvidia-smi` and upgrade following
[GPU Stack](ref/gpu-stack.md).

## Triton Launcher Compilation Failures

**Error:** `fatal error: Python.h: No such file or directory` above a
`CalledProcessError` naming Triton's `driver.c`, or `Failed to find C compiler`.

**Cause:** Triton compiles a tiny C launcher on first use and needs a C compiler
and the active interpreter's `Python.h` headers.

**Fix:** Install build tools (`build-essential` and `python3.12-dev` on Ubuntu,
or `gcc gcc-c++ make` and `python3.12-devel` on RHEL) or use a uv-managed or
conda Python that bundles `Python.h`. Refer to
[Install Build Tools](install.md#install-build-tools).

## Numerical Drift, NaNs, or BF16 Precision Issues

**Cause:** Unmasked padding rows, mismatched token padding, or running a
sensitive custom layer in reduced precision without validating against FP32.

**Fix:**

- Check that sequence and pair masks zero invalid positions before custom blocks
  and that token-padding rules match [Token Padding](ref/token-padding.md).
- For exact diffusion comparison against upstream OpenFold3 or Protenix, set
  `frame_reuse_period = 0` to disable default frame-aware prediction reuse
  ([Sampling](ref/sampling.md)).
- For custom-model swaps and NaN debugging, refer to
  [Accelerate a Custom Model](advanced/accelerate-custom-model.md).
