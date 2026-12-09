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
"""Source/CUBIN tests for dual-GEMM ``x0_x1``."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import torch

from bionemo_ir._torch.custom_ops.dual_gemm_x0_x1 import DualGemmX0X1CuTe
from bionemo_ir._torch.custom_ops.dual_gemm_x0_x1 import _config as dg_config
from bionemo_ir._torch.custom_ops.dual_gemm_x0_x1 import cutedsl as dg_cutedsl
from bionemo_ir._torch.custom_ops.dual_gemm_x0_x1._cubin import DualGemmX0X1CubinExecutable
from bionemo_ir._torch.utils.kernel import _cutedsl_kernel_library as library_runtime
from tests._torch import SM_VERSION, cutedsl_test_modes, require_cubin_library, skip_if_no_cutedsl

_SOURCE_MODULE = "bionemo_ir._torch.custom_ops.dual_gemm_x0_x1._source"
_MODES = cutedsl_test_modes(_SOURCE_MODULE)
# Configs select Ampere split-K, Hopper ping-pong, Blackwell 2-SM UMMA, or
# SM120 1-CTA TMA by device, and every one of these SMs ships only the
# fused-residual CUBINs.
_CUBIN_SMS = (80, 86, 89, 90, 100, 103, 107, 120)
_RESIDUAL_ONLY_SMS = _CUBIN_SMS
_BLACKWELL_SMS = (100, 103, 107, 120)
_OP = "dual_gemm_x0_x1"
_MODE_CACHES: dict[str, dict] = {"source": {}, "cubin": {}}

CONFIG_DIR = Path(dg_config._CONFIGS_DIR)
_CUBIN_INDEX = Path(__file__).resolve().parents[2] / "cpp/kernels/cutedsl_dual_gemm_x0_x1/cubins/index.json"


def _require_published_cubin_pack() -> None:
    """Skip a CUBIN-library test on an SM the committed pack has no image for yet (SM107 until the CUBIN refresh)."""
    packs = json.loads(_CUBIN_INDEX.read_text())["packs"]
    if f"sm_{SM_VERSION}" not in packs and f"sm_{SM_VERSION}a" not in packs:
        pytest.skip(f"the dual-GEMM x0_x1 CUBIN pack has no image for SM{SM_VERSION} yet")


_SYMMETRIC_CONFIG_RE = re.compile(r"K(\d+)_N(\d+)_sm(\d+)\.json")
_ASYMMETRIC_CONFIG_RE = re.compile(r"K0(\d+)_K1(\d+)_N(\d+)_sm(\d+)\.json")


def _skip_unless_cubin_has_x0_x1(
    K: int,
    N: int,
    K1: int,
    *,
    has_bias: bool = True,
    bucket: int = 128,
    fused_residual: bool = False,
) -> None:
    """Skip cubin-mode asymmetric-shape cases until the artifact-only refresh lands."""
    launcher = require_cubin_library().dual_gemm_x0_x1
    try:
        launcher.make_kernel_config(
            SM_VERSION,
            K,
            N,
            bucket,
            launcher.DType.BFLOAT16,
            has_bias,
            K1=K1,
            fused_residual=fused_residual,
        )
    except (TypeError, ValueError):
        pytest.skip(f"dual_gemm_x0_x1 CUBIN corpus has no SM{SM_VERSION} K0={K} K1={K1} N={N} yet")


def _configure_mode(mode: str, monkeypatch) -> None:
    """Force one implementation path without allowing silent fallback."""
    monkeypatch.setattr(DualGemmX0X1CuTe, "_compiled_cache", _MODE_CACHES[mode])

    if mode == "cubin":
        if SM_VERSION not in _CUBIN_SMS:
            pytest.skip(f"dual_gemm x0_x1 CUBINs cover SM{_CUBIN_SMS} (current SM{SM_VERSION})")
        require_cubin_library()

        def source_unavailable(_implementation):
            raise ModuleNotFoundError("CuTeDSL source disabled by CUBIN test mode")

        monkeypatch.setattr(dg_config, "resolve_implementation", source_unavailable)
        monkeypatch.setattr(library_runtime, "_kernel_library", None)
        return

    def reject_cubin_fallback(*_args, **_kwargs):
        raise AssertionError("source test mode unexpectedly fell back to the CUBIN library")

    monkeypatch.setattr(dg_cutedsl, "populate_compiled_cache_from_library", reject_cubin_fallback)


def _reference(X0, X1, W0, W1, bias0, bias1) -> torch.Tensor:
    """fp32 reference mirroring the vanilla backend."""
    d0 = torch.nn.functional.linear(X0.float(), W0.float(), None if bias0 is None else bias0.float())
    d1 = torch.nn.functional.linear(X1.float(), W1.float(), None if bias1 is None else bias1.float())
    return (d0.sigmoid() * d1).to(X0.dtype).contiguous()


def _run(op, K, N, M, dtype, has_bias, *, row_stride_pad=0):
    W0 = torch.randn(N, K, dtype=dtype, device="cuda")
    W1 = torch.randn(N, K, dtype=dtype, device="cuda")
    bias0 = torch.randn(N, dtype=dtype, device="cuda") if has_bias else None
    bias1 = torch.randn(N, dtype=dtype, device="cuda") if has_bias else None
    if row_stride_pad:
        # Preserve inner contiguity while changing the row stride.
        X0 = torch.randn(M, K + row_stride_pad, device="cuda").to(dtype)[:, :K]
        X1 = torch.randn(M, K + row_stride_pad, device="cuda").to(dtype)[:, :K]
        assert X0.stride(0) == K + row_stride_pad and X0.stride(1) == 1
    else:
        X0 = torch.randn(M, K, device="cuda").to(dtype)
        X1 = torch.randn(M, K, device="cuda").to(dtype)
    return op(X0, X1, W0, W1, bias0, bias1), _reference(X0, X1, W0, W1, bias0, bias1)


def _config_shape(path: Path) -> tuple[int, int, int, int]:
    match = _SYMMETRIC_CONFIG_RE.fullmatch(path.name)
    if match is not None:
        K, N, sm = map(int, match.groups())
        return K, K, N, sm
    match = _ASYMMETRIC_CONFIG_RE.fullmatch(path.name)
    if match is None:
        raise AssertionError(f"unexpected dual_gemm x0_x1 config name: {path.name}")
    return tuple(map(int, match.groups()))


@pytest.mark.parametrize("cutedsl_mode", _MODES, ids=lambda mode: f"impl-{mode}")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("has_bias", [False, True], ids=["nobias", "bias"])
@pytest.mark.parametrize(
    ("K", "N", "M"),
    [
        (128, 128, 64),  # minimum: one tile in each dimension
        (128, 128, 100 * 100),  # tail rows, mid bucket
        (128, 128, 1024 * 1024),  # aligned, large bucket
        (128, 128, 1023 * 1023),  # tail rows, large bucket
        (256, 256, 128 * 128),  # ProtenixV2 width at a bucket boundary
        (256, 256, 257 * 257),  # tail rows just past a bucket boundary
    ],
    ids=["K128-min", "K128-tail", "K128-aligned", "K128-large-tail", "K256-boundary", "K256-tail"],
)
def test_matches_fp32_reference(cutedsl_mode, dtype, has_bias, K, N, M, monkeypatch):
    skip_if_no_cutedsl(_OP)
    if cutedsl_mode == "cubin":
        _skip_unless_cubin_has_x0_x1(K, N, K, has_bias=has_bias)
    _configure_mode(cutedsl_mode, monkeypatch)
    torch.manual_seed(42)
    out, ref = _run(DualGemmX0X1CuTe(), K, N, M, dtype, has_bias)
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("cutedsl_mode", _MODES, ids=lambda mode: f"impl-{mode}")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("has_bias", [False, True], ids=["nobias", "bias"])
@pytest.mark.parametrize(
    ("K0", "K1", "N"),
    [(64, 64, 64), (128, 128, 256), (512, 256, 512)],
    ids=["template-64", "legacy-128x256", "n512-k0-512-k1-256"],
)
def test_new_shapes_match_fp32_reference(
    cutedsl_mode,
    dtype,
    has_bias,
    K0,
    K1,
    N,
    monkeypatch,
):
    """Cover both operand signatures and every newly tuned width."""
    skip_if_no_cutedsl(_OP)
    if cutedsl_mode == "cubin":
        _skip_unless_cubin_has_x0_x1(K0, N, K1, has_bias=has_bias)
    _configure_mode(cutedsl_mode, monkeypatch)
    torch.manual_seed(84)

    M = 65
    X0 = torch.randn(M, K0, dtype=dtype, device="cuda") * 0.1
    X1 = torch.randn(M, K1, dtype=dtype, device="cuda") * 0.1
    W0 = torch.randn(N, K0, dtype=dtype, device="cuda") * 0.1
    W1 = torch.randn(N, K1, dtype=dtype, device="cuda") * 0.1
    bias0 = torch.randn(N, dtype=dtype, device="cuda") * 0.1 if has_bias else None
    bias1 = torch.randn(N, dtype=dtype, device="cuda") * 0.1 if has_bias else None

    out = DualGemmX0X1CuTe()(X0, X1, W0, W1, bias0, bias1)
    ref = _reference(X0, X1, W0, W1, bias0, bias1)
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("cutedsl_mode", _MODES, ids=lambda mode: f"impl-{mode}")
def test_mismatched_row_stride_is_rejected_by_both_paths(cutedsl_mode, monkeypatch):
    """Both paths reject the shared row-stride ABI mismatch."""
    skip_if_no_cutedsl(_OP)
    _configure_mode(cutedsl_mode, monkeypatch)
    torch.manual_seed(7)
    with pytest.raises(ValueError, match="stride"):
        _run(DualGemmX0X1CuTe(), 128, 128, 512, torch.bfloat16, True, row_stride_pad=64)


@pytest.mark.parametrize("cutedsl_mode", _MODES, ids=lambda mode: f"impl-{mode}")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize(
    ("K0", "K1", "N"),
    [(384, 256, 384)],
    ids=["declared-256"],
)
def test_asymmetric_source_and_cubin_match_reference(
    cutedsl_mode,
    dtype,
    K0,
    K1,
    N,
    monkeypatch,
):
    """Exercise independent K1 shape/stride symbols and odd M tails."""
    skip_if_no_cutedsl(_OP)
    if cutedsl_mode == "cubin":
        _skip_unless_cubin_has_x0_x1(K0, N, K1)
    _configure_mode(cutedsl_mode, monkeypatch)
    torch.manual_seed(91)

    M = 65
    X0_storage = torch.randn(M, K0 + 8, dtype=dtype, device="cuda") * 0.1
    X0_storage[:, K0:] = torch.nan
    X0 = X0_storage[:, :K0]
    X1_storage = torch.randn(M, K1 + 8, dtype=dtype, device="cuda") * 0.1
    X1_storage[:, K1:] = torch.nan
    X1 = X1_storage[:, :K1]
    assert X0.stride() == (K0 + 8, 1)
    assert X1.stride() == (K1 + 8, 1)
    W0 = torch.randn(N, K0, dtype=dtype, device="cuda") * 0.1
    W1 = torch.randn(N, K1, dtype=dtype, device="cuda") * 0.1
    bias0 = torch.randn(N, dtype=dtype, device="cuda") * 0.1
    bias1 = torch.randn(N, dtype=dtype, device="cuda") * 0.1

    op = DualGemmX0X1CuTe()
    out = op(X0, X1, W0, W1, bias0, bias1)
    ref = _reference(X0, X1, W0, W1, bias0, bias1)
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)
    if cutedsl_mode == "cubin":
        assert isinstance(op._last_exe, DualGemmX0X1CubinExecutable)
        assert op._last_exe._config.spec.K1 == K1


@pytest.mark.parametrize("cutedsl_mode", _MODES, ids=lambda mode: f"impl-{mode}")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("K1", [256], ids=["K1-256"])
def test_sm90_resident_weight_asymmetric_kernel_supports_no_bias(
    cutedsl_mode,
    dtype,
    K1,
    monkeypatch,
):
    """Exercise the no-bias ABI for the resident-weight kernel."""
    skip_if_no_cutedsl(_OP)
    if SM_VERSION != 90:
        pytest.skip(f"resident-weight asymmetric kernel requires SM90 (current SM{SM_VERSION})")
    if cutedsl_mode == "cubin":
        _skip_unless_cubin_has_x0_x1(384, 384, K1, has_bias=False)
    _configure_mode(cutedsl_mode, monkeypatch)
    torch.manual_seed(93)

    M, K0, N = 65, 384, 384
    X0 = torch.randn(M, K0, dtype=dtype, device="cuda") * 0.1
    X1 = torch.randn(M, K1, dtype=dtype, device="cuda") * 0.1
    W0 = torch.randn(N, K0, dtype=dtype, device="cuda") * 0.1
    W1 = torch.randn(N, K1, dtype=dtype, device="cuda") * 0.1

    out = DualGemmX0X1CuTe()(X0, X1, W0, W1)
    ref = _reference(X0, X1, W0, W1, None, None)
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("cutedsl_mode", _MODES, ids=lambda mode: f"impl-{mode}")
@pytest.mark.parametrize("K1", [256], ids=["K1-256"])
@pytest.mark.parametrize(
    "M",
    [1, 63, 64, 65, 127, 128, 129, 512 * 512],
    ids=["one", "tile-1", "tile", "tile+1", "two-tiles-1", "two-tiles", "two-tiles+1", "grouped-anchor"],
)
def test_sm90_resident_weight_scheduler_boundaries(cutedsl_mode, K1, M, monkeypatch):
    """Cover idle warp-group, tile-tail, and grouped-K scheduling boundaries."""
    skip_if_no_cutedsl(_OP)
    if SM_VERSION != 90:
        pytest.skip(f"resident-weight asymmetric kernel requires SM90 (current SM{SM_VERSION})")
    bucket = dg_config.get_nearest_bucket(90, 384, 384, dg_config.compute_S(M), True, K1=K1)
    if cutedsl_mode == "cubin":
        _skip_unless_cubin_has_x0_x1(384, 384, K1, bucket=bucket)
    _configure_mode(cutedsl_mode, monkeypatch)
    torch.manual_seed(94 + M)

    K0, N = 384, 384
    X0 = torch.randn(M, K0, dtype=torch.bfloat16, device="cuda") * 0.1
    X1 = torch.randn(M, K1, dtype=torch.bfloat16, device="cuda") * 0.1
    W0 = torch.randn(N, K0, dtype=torch.bfloat16, device="cuda") * 0.1
    W1 = torch.randn(N, K1, dtype=torch.bfloat16, device="cuda") * 0.1
    bias0 = torch.randn(N, dtype=torch.bfloat16, device="cuda") * 0.1
    bias1 = torch.randn(N, dtype=torch.bfloat16, device="cuda") * 0.1

    out = DualGemmX0X1CuTe()(X0, X1, W0, W1, bias0, bias1)
    ref = _reference(X0, X1, W0, W1, bias0, bias1)
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("cutedsl_mode", _MODES, ids=lambda mode: f"impl-{mode}")
@pytest.mark.parametrize("has_bias", [False, True], ids=["nobias", "bias"])
@pytest.mark.parametrize("M", [256 * 256, 512 * 512], ids=["S256", "S512"])
def test_sm90_resident_weight_unit_cluster_matches_reference(cutedsl_mode, has_bias, M, monkeypatch):
    """Cover the asymmetric buckets whose cluster is [1, 1, 1].

    The z12 shape picks a unit cluster above the smallest bucket, which puts
    the activation operands on the plain load atom instead of the multicast
    one. Small-M cases never reach it.
    """
    skip_if_no_cutedsl(_OP)
    if SM_VERSION != 90:
        pytest.skip(f"resident-weight asymmetric kernel requires SM90 (current SM{SM_VERSION})")
    K0, K1, N = 512, 256, 512
    bucket = dg_config.get_nearest_bucket(90, K0, N, dg_config.compute_S(M), has_bias, K1=K1)
    if cutedsl_mode == "cubin":
        _skip_unless_cubin_has_x0_x1(K0, N, K1, has_bias=has_bias, bucket=bucket)
    _configure_mode(cutedsl_mode, monkeypatch)
    torch.manual_seed(95)

    X0 = torch.randn(M, K0, dtype=torch.bfloat16, device="cuda") * 0.1
    X1 = torch.randn(M, K1, dtype=torch.bfloat16, device="cuda") * 0.1
    W0 = torch.randn(N, K0, dtype=torch.bfloat16, device="cuda") * 0.1
    W1 = torch.randn(N, K1, dtype=torch.bfloat16, device="cuda") * 0.1
    bias0 = torch.randn(N, dtype=torch.bfloat16, device="cuda") * 0.1 if has_bias else None
    bias1 = torch.randn(N, dtype=torch.bfloat16, device="cuda") * 0.1 if has_bias else None

    out = DualGemmX0X1CuTe()(X0, X1, W0, W1, bias0, bias1)
    ref = _reference(X0, X1, W0, W1, bias0, bias1)
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("cutedsl_mode", _MODES, ids=lambda mode: f"impl-{mode}")
@pytest.mark.parametrize("has_bias", [False, True], ids=["nobias", "bias"])
@pytest.mark.parametrize(
    ("K0", "K1", "N"),
    [(64, 64, 64), (128, 128, 128), (128, 128, 256), (384, 256, 384), (512, 256, 512)],
    ids=[
        "resident-weight-n64",
        "resident-weight-n128",
        "pingpong",
        "resident-weight-cluster2",
        "resident-weight-cluster1",
    ],
)
def test_fused_residual_masks_output(cutedsl_mode, has_bias, K0, K1, N, monkeypatch):
    """Fuse the rounded gate, residual add, and left mask."""
    skip_if_no_cutedsl(_OP)
    _configure_mode(cutedsl_mode, monkeypatch)

    batch, tokens, padded_tokens, valid = 2, 256, 256, 249
    bucket = dg_config.get_nearest_bucket(SM_VERSION, K0, N, padded_tokens, has_bias, K1=K1)
    if cutedsl_mode == "cubin":
        _skip_unless_cubin_has_x0_x1(
            K0,
            N,
            K1,
            bucket=bucket,
            has_bias=has_bias,
            fused_residual=True,
        )
    torch.manual_seed(96)
    dtype = torch.bfloat16

    def rand(*shape):
        return (torch.randn(*shape, dtype=dtype, device="cuda") * 0.03).contiguous()

    x0 = torch.zeros(batch, padded_tokens, padded_tokens, K0, dtype=dtype, device="cuda")
    x1 = torch.zeros(batch, padded_tokens, padded_tokens, K1, dtype=dtype, device="cuda")
    x0[:, :tokens, :tokens] = rand(batch, tokens, tokens, K0)
    x1[:, :tokens, :tokens] = rand(batch, tokens, tokens, K1)
    w0, w1 = rand(N, K0), rand(N, K1)
    bias0 = rand(N) if has_bias else None
    bias1 = rand(N) if has_bias else None
    residual = rand(batch, tokens, tokens, N)
    token_mask = torch.arange(tokens, device="cuda") < valid
    pair_mask = token_mask[:, None] & token_mask[None, :]
    mask_value = pair_mask[None, :, :, None].to(dtype).expand(batch, -1, -1, -1)
    actual_seqlen = torch.zeros(batch, padded_tokens, dtype=torch.int32, device="cuda")
    actual_seqlen[:, :valid] = valid

    op = DualGemmX0X1CuTe()
    update = _reference(x0, x1, w0, w1, bias0, bias1)[:, :tokens, :tokens]
    expected = (residual + update) * mask_value
    actual = op(
        x0,
        x1,
        w0,
        w1,
        bias0,
        bias1,
        actual_seqlen=actual_seqlen,
        residual=residual,
    )[:, :tokens, :tokens]

    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)
    assert torch.count_nonzero(actual[:, valid:]) == 0
    assert torch.count_nonzero(actual[:, :, valid:]) == 0


def test_sm80_residual_source_logic_on_hopper(monkeypatch):
    """Exercise the SM80 implementation on Hopper without making a latency claim."""
    skip_if_no_cutedsl(_OP)
    if SM_VERSION != 90:
        pytest.skip("the cross-generation diagnostic runs only on Hopper")

    with monkeypatch.context() as capability:
        capability.setattr(torch.cuda, "get_device_capability", lambda *_args, **_kwargs: (8, 0))
        op = DualGemmX0X1CuTe()

    torch.manual_seed(97)
    batch, tokens, valid = 1, 64, 57
    K0, K1, N = 384, 256, 384
    dtype = torch.bfloat16

    def rand(*shape):
        return (torch.randn(*shape, dtype=dtype, device="cuda") * 0.03).contiguous()

    x0, x1 = rand(batch, tokens, tokens, K0), rand(batch, tokens, tokens, K1)
    w0, w1, bias0, bias1 = rand(N, K0), rand(N, K1), rand(N), rand(N)
    residual = rand(batch, tokens, tokens, N)
    axis = torch.arange(tokens, device="cuda") < valid
    mask = (axis[:, None] & axis[None, :])[None, :, :, None]
    actual_seqlen = torch.zeros(batch, tokens, dtype=torch.int32, device="cuda")
    actual_seqlen[:, :valid] = valid

    update = op(x0, x1, w0, w1, bias0, bias1)
    actual = op(
        x0,
        x1,
        w0,
        w1,
        bias0,
        bias1,
        actual_seqlen=actual_seqlen,
        residual=residual,
    )
    torch.testing.assert_close(actual, (residual + update) * mask, atol=0, rtol=0)


@pytest.mark.parametrize("cutedsl_mode", _MODES, ids=lambda mode: f"impl-{mode}")
@pytest.mark.parametrize(
    ("K0", "K1", "N"),
    [(384, 256, 384)],
    ids=["resident-weight-K1-256"],
)
def test_asymmetric_output_store_stays_in_bounds(cutedsl_mode, K0, K1, N, monkeypatch):
    """Canary the odd-M output tail in both source and direct-CUBIN modes."""
    skip_if_no_cutedsl(_OP)
    if cutedsl_mode == "cubin":
        _skip_unless_cubin_has_x0_x1(K0, N, K1)
    _configure_mode(cutedsl_mode, monkeypatch)
    torch.manual_seed(92)

    M = 65
    X0 = torch.randn(M, K0, dtype=torch.bfloat16, device="cuda") * 0.1
    X1 = torch.randn(M, K1, dtype=torch.bfloat16, device="cuda") * 0.1
    W0 = torch.randn(N, K0, dtype=torch.bfloat16, device="cuda") * 0.1
    W1 = torch.randn(N, K1, dtype=torch.bfloat16, device="cuda") * 0.1
    bias0 = torch.randn(N, dtype=torch.bfloat16, device="cuda") * 0.1
    bias1 = torch.randn(N, dtype=torch.bfloat16, device="cuda") * 0.1
    op = DualGemmX0X1CuTe()
    op(X0, X1, W0, W1, bias0, bias1)

    output_elements = M * N
    arena = torch.full((output_elements + 4096,), 7.0, dtype=torch.bfloat16, device="cuda")
    canary = arena[output_elements:].clone()
    real_empty = torch.empty

    def guarded_empty(*size, **kwargs):
        normalized = tuple(size[0]) if len(size) == 1 and isinstance(size[0], (tuple, list)) else tuple(size)
        if normalized == (M, N):
            return arena[:output_elements].view(M, N)
        return real_empty(*size, **kwargs)

    monkeypatch.setattr(torch, "empty", guarded_empty)
    out = op(X0, X1, W0, W1, bias0, bias1)
    torch.cuda.synchronize()
    assert out.data_ptr() == arena.data_ptr()
    assert torch.equal(arena[output_elements:], canary)


def test_asymmetric_rejects_unsafe_operand_metadata():
    """Reject contracts that a raw CUBIN cannot infer from bare pointers."""
    skip_if_no_cutedsl(_OP)

    M, K0, K1, N = 4, 256, 200, 256
    dtype = torch.bfloat16
    X0 = torch.randn(M, K0, dtype=dtype, device="cuda")
    X1_storage = torch.randn(M, K1 + 1, dtype=dtype, device="cuda")
    X1 = X1_storage[:, :K1]
    W0 = torch.randn(N, K0, dtype=dtype, device="cuda")
    W1 = torch.randn(N, K1, dtype=dtype, device="cuda")
    bias0 = torch.randn(N, dtype=dtype, device="cuda")
    bias1 = torch.randn(N, dtype=dtype, device="cuda")
    op = DualGemmX0X1CuTe()

    with pytest.raises(ValueError, match="row stride"):
        op(X0, X1, W0, W1, bias0, bias1)
    with pytest.raises(ValueError, match="W1 must match"):
        op(X0, X1.contiguous(), W0, W1.float(), bias0, bias1)


def test_cubin_mode_selects_the_cubin_adapter(monkeypatch):
    """CUBIN mode must actually reach the library, not a cached source kernel."""
    skip_if_no_cutedsl(_OP)
    _require_published_cubin_pack()
    _configure_mode("cubin", monkeypatch)
    torch.manual_seed(0)
    op = DualGemmX0X1CuTe()
    if SM_VERSION in _RESIDUAL_ONLY_SMS:
        M, K, N = 512, 128, 128
        X0 = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        X1 = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        W0 = torch.randn(N, K, dtype=torch.bfloat16, device="cuda")
        W1 = torch.randn(N, K, dtype=torch.bfloat16, device="cuda")
        bias0 = torch.randn(N, dtype=torch.bfloat16, device="cuda")
        bias1 = torch.randn(N, dtype=torch.bfloat16, device="cuda")
        actual_seqlen = torch.tensor([M], dtype=torch.int32, device="cuda")
        residual = torch.randn(M, N, dtype=torch.bfloat16, device="cuda")
        op(X0, X1, W0, W1, bias0, bias1, actual_seqlen=actual_seqlen, residual=residual)
    else:
        _run(op, 128, 128, 512, torch.bfloat16, True)
    executable = op._last_exe
    assert isinstance(executable, DualGemmX0X1CubinExecutable)
    config = executable._config
    assert config.variant_id
    assert config.spec.target_sm == SM_VERSION
    assert config.spec.K == 128 and config.spec.N == 128
    assert config.has_bias is True
    assert config.dynamic_smem_bytes > 0


def test_cubin_and_python_agree_on_the_bucket(monkeypatch):
    """Nearest-anchor selection is implemented twice; they must not diverge."""
    skip_if_no_cutedsl(_OP)
    _require_published_cubin_pack()
    _configure_mode("cubin", monkeypatch)
    library = require_cubin_library()
    launcher = library.dual_gemm_x0_x1
    for K, N in ((128, 128), (256, 256)):
        anchors = dg_config.bucket_anchors(dg_config.load_bundle(SM_VERSION, K, N).configs, True)
        assert anchors
        for S in [1, 64, 200, 400, 900, 1500, 5000]:
            expected = dg_config.get_nearest_bucket(SM_VERSION, K, N, S, True)
            config = launcher.make_kernel_config(
                SM_VERSION,
                K,
                N,
                S,
                launcher.DType.BFLOAT16,
                True,
                fused_residual=SM_VERSION in _RESIDUAL_ONLY_SMS,
            )
            assert config.spec.bucket == expected, f"K={K} N={N} S={S}"


def test_every_shipped_config_is_reachable_through_the_cubin_path(monkeypatch):
    """A tuned entry the CUBIN path cannot select is a variant nobody runs."""
    skip_if_no_cutedsl(_OP)
    _require_published_cubin_pack()
    _configure_mode("cubin", monkeypatch)
    library = require_cubin_library()
    launcher = library.dual_gemm_x0_x1
    dtypes = {"bf16": launcher.DType.BFLOAT16, "fp16": launcher.DType.FLOAT16}
    checked = 0
    for path in sorted(CONFIG_DIR.glob(f"K*_N*_sm{SM_VERSION}.json")):
        K, K1, N, _ = _config_shape(path)
        bundle = json.loads(path.read_text())
        for key in bundle["configs"]:
            key_match = re.fullmatch(r"S=(\d+)(?:\|b=([01]))?", key)
            bucket = int(key_match.group(1))
            raw_bias = key_match.group(2)
            bias_modes = (False, True) if raw_bias is None else (bool(int(raw_bias)),)
            fused_modes = (True,) if SM_VERSION in _RESIDUAL_ONLY_SMS else (False, True)
            for name, library_dtype in dtypes.items():
                for has_bias in bias_modes:
                    for fused_residual in fused_modes:
                        try:
                            config = launcher.make_kernel_config(
                                SM_VERSION,
                                K,
                                N,
                                bucket,
                                library_dtype,
                                has_bias,
                                K1=K1,
                                fused_residual=fused_residual,
                            )
                        except ValueError as error:
                            if "No embedded dual-GEMM x0_x1 CUBIN" in str(error):
                                raise AssertionError(f"{path.name} {key} {name}: {error}") from error
                            raise
                        assert config.spec.bucket == bucket, f"{path.name} {key} {name}"
                        assert config.spec.K1 == K1
                        assert config.has_bias == has_bias
                        checked += 1
    assert checked > 0


def test_production_cubin_corpus_excludes_plain_variants():
    """Production packs ship only the triangle-multiplication residual ABI."""
    skip_if_no_cutedsl(_OP)
    _require_published_cubin_pack()
    if SM_VERSION not in _RESIDUAL_ONLY_SMS:
        pytest.skip(f"residual-only corpus policy does not apply to SM{SM_VERSION}")
    library = require_cubin_library()
    launcher = library.dual_gemm_x0_x1
    args = (SM_VERSION, 128, 128, 256, launcher.DType.BFLOAT16, True)
    with pytest.raises(ValueError, match="No embedded dual-GEMM x0_x1 CUBIN"):
        launcher.make_kernel_config(*args)
    config = launcher.make_kernel_config(*args, fused_residual=True)
    assert config.spec.fused_residual is True


def test_unavailable_variant_raises_instead_of_falling_back(monkeypatch):
    """An unsupported shape must fail loudly, not silently pick another kernel."""
    skip_if_no_cutedsl(_OP)
    _require_published_cubin_pack()
    _configure_mode("cubin", monkeypatch)
    library = require_cubin_library()
    launcher = library.dual_gemm_x0_x1
    # nanobind maps the launcher's std::invalid_argument onto ValueError.
    with pytest.raises(ValueError, match="No embedded dual-GEMM x0_x1 CUBIN"):
        launcher.make_kernel_config(SM_VERSION, 512, 512, 128, launcher.DType.BFLOAT16, True)


def test_force_cubin_names_the_flag_when_a_variant_is_missing(monkeypatch):
    """``CUTEDSL_FORCE_CUBIN`` must not be mistaken for missing sources."""
    skip_if_no_cutedsl(_OP)
    monkeypatch.setattr(DualGemmX0X1CuTe, "_compiled_cache", {})
    monkeypatch.setenv("CUTEDSL_FORCE_CUBIN", "1")
    op = DualGemmX0X1CuTe()
    variant = dg_cutedsl._DualGemmX0X1Variant(dtype=torch.bfloat16, K=512, N=512, bucket=128, has_bias=True, K1=512)
    with pytest.raises(RuntimeError, match="CUTEDSL_FORCE_CUBIN"):
        op._load_cubin_executable(variant)


def _blackwell_residual_case(K0, K1, N, has_bias, masked, *, seed=101):
    """Inputs and fp32 reference for one Blackwell fused-residual call on a 2 x 7 x 93 pair grid."""
    torch.manual_seed(seed)
    dtype = torch.bfloat16
    batch, rows, cols = 2, 7, 93
    x0 = torch.randn(batch, rows, cols, K0, dtype=dtype, device="cuda") * 0.1
    x1 = torch.randn(batch, rows, cols, K1, dtype=dtype, device="cuda") * 0.1
    w0 = torch.randn(N, K0, dtype=dtype, device="cuda") * 0.1
    w1 = torch.randn(N, K1, dtype=dtype, device="cuda") * 0.1
    bias0 = torch.randn(N, dtype=dtype, device="cuda") * 0.1 if has_bias else None
    bias1 = torch.randn(N, dtype=dtype, device="cuda") * 0.1 if has_bias else None
    residual = torch.randn(batch, rows, cols, N, dtype=dtype, device="cuda")
    actual_seqlen = None
    expected = residual.float() + _reference(x0, x1, w0, w1, bias0, bias1).float()
    if masked:
        actual_seqlen = torch.randint(0, cols + 1, (batch, rows), dtype=torch.int32, device="cuda")
        keep = torch.arange(cols, device="cuda") < actual_seqlen[..., None]
        expected = expected * keep[..., None]
    return (x0, x1, w0, w1, bias0, bias1), actual_seqlen, residual, expected


@pytest.mark.parametrize("cutedsl_mode", _MODES, ids=lambda mode: f"impl-{mode}")
@pytest.mark.parametrize("has_bias", [False, True], ids=["nobias", "bias"])
@pytest.mark.parametrize("masked", [False, True], ids=["mask0", "mask1"])
@pytest.mark.parametrize(("K0", "K1", "N"), [(128, 128, 128), (384, 256, 384)], ids=["equal-width", "asymmetric"])
def test_blackwell_residual_needs_no_mask(cutedsl_mode, has_bias, masked, K0, K1, N, monkeypatch):
    """Blackwell reads the mask through a nullable pointer, so a residual comes with or without one."""
    skip_if_no_cutedsl(_OP)
    if SM_VERSION not in _BLACKWELL_SMS:
        pytest.skip(f"the nullable Blackwell mask requires SM100/103/107 (current SM{SM_VERSION})")
    _configure_mode(cutedsl_mode, monkeypatch)
    if cutedsl_mode == "cubin":
        _skip_unless_cubin_has_x0_x1(K0, N, K1, has_bias=has_bias, fused_residual=True)
    operands, actual_seqlen, residual, expected = _blackwell_residual_case(K0, K1, N, has_bias, masked)

    op = DualGemmX0X1CuTe()
    actual = op(*operands, actual_seqlen=actual_seqlen, residual=residual)

    torch.testing.assert_close(actual.float(), expected, atol=2e-2, rtol=2e-2)
    assert isinstance(op._last_exe, DualGemmX0X1CubinExecutable) == (cutedsl_mode == "cubin")


@pytest.mark.skipif(
    set(_MODES) != {"source", "cubin"},
    reason="both implementations are required for a bitwise equivalence check",
)
@pytest.mark.parametrize("has_bias", [False, True], ids=["nobias", "bias"])
@pytest.mark.parametrize("masked", [False, True], ids=["mask0", "mask1"])
@pytest.mark.parametrize(("K0", "K1", "N"), [(128, 128, 128), (384, 256, 384)], ids=["equal-width", "asymmetric"])
def test_blackwell_source_and_cubin_agree_bitwise(has_bias, masked, K0, K1, N, monkeypatch):
    """The direct launcher must reproduce the CuTe host launch exactly."""
    skip_if_no_cutedsl(_OP)
    if SM_VERSION not in _BLACKWELL_SMS:
        pytest.skip(f"the Blackwell launcher requires SM100/103/107 (current SM{SM_VERSION})")
    operands, actual_seqlen, residual, _ = _blackwell_residual_case(K0, K1, N, has_bias, masked)
    with monkeypatch.context() as source_patch:
        _configure_mode("source", source_patch)
        source = DualGemmX0X1CuTe()(*operands, actual_seqlen=actual_seqlen, residual=residual)
    with monkeypatch.context() as cubin_patch:
        _configure_mode("cubin", cubin_patch)
        _skip_unless_cubin_has_x0_x1(K0, N, K1, has_bias=has_bias, fused_residual=True)
        op = DualGemmX0X1CuTe()
        cubin = op(*operands, actual_seqlen=actual_seqlen, residual=residual)
        assert isinstance(op._last_exe, DualGemmX0X1CubinExecutable)

    torch.testing.assert_close(cubin, source, atol=0.0, rtol=0.0)


def test_sm120_cubin_adapter_allows_nullable_mask(monkeypatch):
    """SM120 CUBIN adapter must accept ``actual_seqlen=None`` when ``fused_residual=True``."""
    from types import SimpleNamespace

    from bionemo_ir._torch.custom_ops.dual_gemm_x0_x1 import _cubin as x0_x1_cubin

    captured: dict[str, object] = {}

    class _FakeLaunchParams:
        def __init__(self):
            self.actual_seqlen = None
            self.residual = None
            self.i_dim = 0

    class _FakeLauncher:
        DType = SimpleNamespace(FLOAT16="fp16", BFLOAT16="bf16")
        LaunchParams = _FakeLaunchParams

        def make_kernel_config(self, *_args, **_kwargs):
            return SimpleNamespace(has_bias=False, spec=SimpleNamespace(kernel_sm=120))

        def launch(self, _config, params):
            captured["params"] = params

    fake_library = SimpleNamespace(
        Tensor1View=lambda ptr, shape, strides, dev: ("t1", ptr, shape, strides, dev),
        Tensor2View=lambda ptr, shape, strides, dev: ("t2", ptr, shape, strides, dev),
    )
    monkeypatch.setattr(x0_x1_cubin, "current_stream_handle", lambda _t: 0)

    exe = DualGemmX0X1CubinExecutable(
        fake_library,
        _FakeLauncher(),
        target_sm=120,
        K=128,
        N=128,
        bucket=128,
        dtype=torch.bfloat16,
        has_bias=False,
        fused_residual=True,
    )
    x0 = torch.empty((16, 128), dtype=torch.bfloat16)
    x1 = torch.empty((16, 128), dtype=torch.bfloat16)
    w0 = torch.empty((128, 128), dtype=torch.bfloat16)
    w1 = torch.empty((128, 128), dtype=torch.bfloat16)
    residual = torch.empty((16, 128), dtype=torch.bfloat16)
    out = torch.empty((16, 128), dtype=torch.bfloat16)

    exe(x0, x1, w0, w1, None, None, None, residual, out, 16)
    assert captured["params"].actual_seqlen is None
    assert captured["params"].residual is not None
    assert captured["params"].i_dim == 16


def test_fast_hit_does_not_corrupt_slow_path_variant_dispatch(monkeypatch):
    """Interleaved fast-cache hit on variant A must not return A's exe on variant B slow miss."""
    skip_if_no_cutedsl(_OP)
    _configure_mode("source", monkeypatch)
    torch.manual_seed(0)
    op = DualGemmX0X1CuTe()
    dtype = torch.bfloat16

    # Variant A (no bias, M=64) and Variant B (bias, M=64 -> fast cache, then M=65 -> slow miss).
    x0_a = torch.randn(64, 128, dtype=dtype, device="cuda")
    x1_a = torch.randn(64, 128, dtype=dtype, device="cuda")
    w0 = torch.randn(128, 128, dtype=dtype, device="cuda")
    w1 = torch.randn(128, 128, dtype=dtype, device="cuda")
    b0 = torch.randn(128, dtype=dtype, device="cuda")
    b1 = torch.randn(128, dtype=dtype, device="cuda")

    op(x0_a, x1_a, w0, w1)  # populate A
    op(x0_a, x1_a, w0, w1, b0, b1)  # populate B (_last_variant = B)
    op(x0_a, x1_a, w0, w1)  # fast hit on A (_last_exe = exe_A, _last_variant still B)

    x0_b2 = torch.randn(65, 128, dtype=dtype, device="cuda")
    x1_b2 = torch.randn(65, 128, dtype=dtype, device="cuda")
    out_b2 = op(x0_b2, x1_b2, w0, w1, b0, b1)
    ref_b2 = _reference(x0_b2, x1_b2, w0, w1, b0, b1)
    torch.testing.assert_close(out_b2.float(), ref_b2.float(), atol=2e-2, rtol=2e-2)


def test_sm120_hybrid_residual_needs_no_mask_on_sm80_bucket(monkeypatch):
    """SM120 fused-residual calls must support ``actual_seqlen=None`` at bucket 384."""
    skip_if_no_cutedsl(_OP)
    if SM_VERSION != 120:
        pytest.skip(f"SM120 fused-residual check requires SM120 (current SM{SM_VERSION})")
    _configure_mode("source", monkeypatch)
    torch.manual_seed(7)
    S, K, N = 384, 128, 128
    dtype = torch.bfloat16
    x0 = torch.randn(1, S, S, K, dtype=dtype, device="cuda")
    x1 = torch.randn(1, S, S, K, dtype=dtype, device="cuda")
    w0 = torch.randn(N, K, dtype=dtype, device="cuda")
    w1 = torch.randn(N, K, dtype=dtype, device="cuda")
    residual = torch.randn(1, S, S, N, dtype=dtype, device="cuda")

    op = DualGemmX0X1CuTe()
    actual = op(x0, x1, w0, w1, residual=residual)
    expected = residual.float() + _reference(x0, x1, w0, w1, None, None).float()
    torch.testing.assert_close(actual.float(), expected, atol=2e-2, rtol=2e-2)


def test_rejects_misaligned_base_pointer():
    """Contiguous offset views with non-16-byte-aligned base addresses must raise ValueError."""
    skip_if_no_cutedsl(_OP)
    dtype = torch.bfloat16
    M, K, N = 16, 128, 128
    buf = torch.randn(M * K + 1, dtype=dtype, device="cuda")
    x0_bad = buf[1:].view(M, K)
    x1 = torch.randn(M, K, dtype=dtype, device="cuda")
    w0 = torch.randn(N, K, dtype=dtype, device="cuda")
    w1 = torch.randn(N, K, dtype=dtype, device="cuda")
    assert x0_bad.is_contiguous() and x0_bad.data_ptr() % 16 != 0

    op = DualGemmX0X1CuTe()
    with pytest.raises(ValueError, match="16-byte aligned"):
        op(x0_bad, x1, w0, w1)


def test_rejects_misaligned_bias_pointer():
    """Contiguous offset bias views with non-16-byte-aligned base addresses must raise ValueError."""
    skip_if_no_cutedsl(_OP)
    dtype = torch.bfloat16
    M, K, N = 16, 128, 128
    x0 = torch.randn(M, K, dtype=dtype, device="cuda")
    x1 = torch.randn(M, K, dtype=dtype, device="cuda")
    w0 = torch.randn(N, K, dtype=dtype, device="cuda")
    w1 = torch.randn(N, K, dtype=dtype, device="cuda")
    b0_buf = torch.randn(N + 1, dtype=dtype, device="cuda")
    b1 = torch.randn(N, dtype=dtype, device="cuda")
    b0_bad = b0_buf[1:]
    assert b0_bad.is_contiguous() and b0_bad.data_ptr() % 16 != 0

    op = DualGemmX0X1CuTe()
    with pytest.raises(ValueError, match="bias0 must be 16-byte aligned"):
        op(x0, x1, w0, w1, bias0=b0_bad, bias1=b1)


def test_sm120_hybrid_mask_without_residual_on_sm80_bucket(monkeypatch):
    """SM120 bundles must support ``residual=None`` with ``actual_seqlen`` at bucket 384."""
    skip_if_no_cutedsl(_OP)
    if SM_VERSION != 120:
        pytest.skip(f"SM120 masked non-residual check requires SM120 (current SM{SM_VERSION})")
    _configure_mode("source", monkeypatch)
    torch.manual_seed(11)
    S, K, N = 384, 128, 128
    dtype = torch.bfloat16
    x0 = torch.randn(1, S, S, K, dtype=dtype, device="cuda")
    x1 = torch.randn(1, S, S, K, dtype=dtype, device="cuda")
    w0 = torch.randn(N, K, dtype=dtype, device="cuda")
    w1 = torch.randn(N, K, dtype=dtype, device="cuda")
    actual_seqlen = torch.full((S,), S // 2, dtype=torch.int32, device="cuda")

    op = DualGemmX0X1CuTe()
    actual = op(x0, x1, w0, w1, actual_seqlen=actual_seqlen)
    expected = _reference(x0, x1, w0, w1, None, None).float()
    row_keep = (torch.arange(S, device="cuda") < (S // 2)).view(1, 1, S, 1)
    expected = torch.where(row_keep, expected, torch.zeros_like(expected))
    torch.testing.assert_close(actual.float(), expected, atol=2e-2, rtol=2e-2)


def test_x0_x1_sm120_disk_cache_key_separates_persistent_num_sms(monkeypatch: pytest.MonkeyPatch) -> None:
    """Persistent SM120 source kernels bake ``num_sms`` into their host grid, so cache keys must separate SKUs."""
    from types import SimpleNamespace

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (12, 0))
    backend = DualGemmX0X1CuTe()
    variant = dg_cutedsl._DualGemmX0X1Variant(torch.bfloat16, 256, 256, 512, True, 256, True)
    config = SimpleNamespace(arch="sm120", tile_params={"persistent": True})
    k82 = SimpleNamespace(persistent=True, num_sms=82)
    k188 = SimpleNamespace(persistent=True, num_sms=188)

    assert backend._disk_cache_key(variant, config, k82) != backend._disk_cache_key(variant, config, k188)
    assert backend._disk_cache_key(variant, config, k82) == backend._disk_cache_key(variant, config, k82)


def test_x0_x1_1d_input_with_actual_seqlen_and_sm120_post_mask(monkeypatch: pytest.MonkeyPatch) -> None:
    """1-D ``X0``/``X1`` with ``actual_seqlen`` must derive ``i_dim=1`` and apply hybrid SM120 post-masking."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (12, 0))
    backend = DualGemmX0X1CuTe()
    monkeypatch.setattr(DualGemmX0X1CuTe, "_compiled_cache", {})
    monkeypatch.setattr(DualGemmX0X1CuTe, "_compiled_arch", {})
    monkeypatch.setattr(backend, "_kernel_abi", lambda *_args: "sm80")
    monkeypatch.setattr(backend, "_get_executable", lambda *_args: object())
    monkeypatch.setattr(
        dg_cutedsl,
        "launch_compiled_kernel",
        lambda _exe, _x0, _x1, _w0, _w1, _b0, _b1, out: out.fill_(3.0),
    )

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    def _as_fake_cuda(t: torch.Tensor) -> torch.Tensor:
        return t.as_subclass(_FakeCudaTensor)

    x0 = _as_fake_cuda(torch.randn(128, dtype=torch.bfloat16))
    x1 = _as_fake_cuda(torch.randn(128, dtype=torch.bfloat16))
    w0 = _as_fake_cuda(torch.randn(128, 128, dtype=torch.bfloat16))
    w1 = _as_fake_cuda(torch.randn(128, 128, dtype=torch.bfloat16))
    # Misaligned bias0/bias1 must raise ValueError before kernel dispatch.
    b_buf = torch.randn(129, dtype=torch.bfloat16)
    b_bad = _as_fake_cuda(b_buf[1:])
    b_ok = _as_fake_cuda(torch.randn(128, dtype=torch.bfloat16))
    assert b_bad.data_ptr() % 16 != 0
    with pytest.raises(ValueError, match="bias0 must be 16-byte aligned"):
        backend(x0, x1, w0, w1, bias0=b_bad, bias1=b_ok)
    with pytest.raises(ValueError, match="bias1 must be 16-byte aligned"):
        backend(x0, x1, w0, w1, bias0=b_ok, bias1=b_bad)
    # Zero length masks the single row to exact 0 via applies_sm120_post_mask.
    seq_buf = torch.tensor([99, 0], dtype=torch.int32)
    seq_bad = seq_buf[1:]
    assert seq_bad.data_ptr() % 16 != 0
    out = backend(x0, x1, w0, w1, actual_seqlen=seq_bad)
    assert out.shape == (128,)
    assert torch.equal(out, torch.zeros_like(out))
    # Non-zero length keeps the single row.
    out_kept = backend(x0, x1, w0, w1, actual_seqlen=torch.tensor([1], dtype=torch.int32))
    assert torch.equal(out_kept, torch.full_like(out_kept, 3.0))
