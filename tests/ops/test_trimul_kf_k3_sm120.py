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
"""SM120 TriMul KF K3: every shipped ``(C, D)`` against the fp32 reference, graph replay, and configs."""

from __future__ import annotations

import json
from typing import Any

import pytest
import torch

from bionemo_ir._torch.custom_ops import trimul_kf_k3 as k3
from bionemo_ir._torch.custom_ops.trimul_kf_k3 import _config as k3_config
from bionemo_ir._torch.custom_ops.trimul_kf_k3 import cutedsl as k3_cutedsl
from bionemo_ir._torch.utils.kernel import CuTeDSLKernelLibraryExecutable
from tests._torch import SM_VERSION, source_module_available

from .test_trimul_kf import (
    _ATOL,
    _CUTEDSL_MODES,
    _EPS,
    _k1_reference,
    _k2_reference,
    _k3_reference,
    _problem,
    _use_mode,
    library_carries,
)

_SOURCE = "bionemo_ir._torch.custom_ops.trimul_kf_k3._source"
_VARIANTS = {(32, 32): "K3_S0", (64, 64): "K3_S0", (128, 128): "K3_S0", (256, 256): "K3_S1", (384, 256): "K3_S1"}
_SHIPPED_VARIANTS = _VARIANTS | {(512, 512): "K3_S1"}

_TINY_CASES = [(B, N, C, D) for (C, D) in _VARIANTS for N in (8, 16, 24, 40, 64) for B in (1, 2)]
_CASES = [
    (2, 136, 32, 32, "random", True),
    (1, 256, 32, 32, "tail", False),
    (3, 168, 64, 64, "random", True),
    (4, 384, 64, 64, "full", True),
    (2, 136, 128, 128, "random", True),
    (1, 376, 128, 128, "tail", True),
    (1, 384, 128, 128, "random", False),
    (2, 264, 256, 256, "random", True),
    (1, 384, 256, 256, "tail", False),
    (2, 200, 384, 256, "random", False),
    (1, 384, 384, 256, "tail", True),
    (1, 768, 64, 64, "tail", True),
    (1, 768, 128, 128, "tail", True),
    (1, 1016, 256, 256, "tail", False),
    (1, 1024, 384, 256, "tail", True),
    (1, 1536, 32, 32, "random", False),
]


_Case = tuple[int, int, int, int, str, bool]


def _case_id(case: _Case) -> str:
    B, N, C, D, lengths, has_bias = case
    return f"B{B}-N{N}-C{C}-D{D}-{lengths}-bias{int(has_bias)}"


def _fold(problem: dict[str, Any]) -> k3.TrimulKFOutputFold:
    return k3.fold_output_weights(
        problem["norm_out_weight"],
        problem["norm_out_bias"],
        problem["norm_in_weight"],
        problem["norm_in_bias"],
        problem["p_out_weight"],
        problem["g_out_weight"],
        problem["p_out_bias"],
        problem["g_out_bias"],
    )


def _k3_problem(
    B: int, N: int, C: int, D: int, lengths: str, has_bias: bool, seed: int = 0
) -> tuple[dict[str, Any], torch.Tensor, k3.TrimulKFOutputFold]:
    problem = _problem(B, N, C, has_bias, lengths, seed=seed, D=D)
    a, b = _k1_reference(problem)
    prod = _k2_reference(a.to(torch.bfloat16), b.to(torch.bfloat16), True).to(torch.bfloat16).contiguous()
    return problem, prod, _fold(problem)


def _op(C: int, D: int, residual: bool) -> k3.TrimulKFK3Op:
    op = k3.get_trimul_kf_k3_op(torch.bfloat16, C, D, residual)
    assert op is not None and op.select(384).kernel_variant == _VARIANTS[(C, D)]
    return op


def _run(
    op: k3.TrimulKFK3Op,
    prod: torch.Tensor,
    problem: dict[str, Any],
    fold: k3.TrimulKFOutputFold,
    residual: bool,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    seqlen = problem["out_seqlen"] if residual else None
    return op(prod, problem["x"], fold, None, _EPS, residual=residual, actual_seqlen=seqlen, out=out)


# --- configs and selection (no GPU work) ---------------------------------------------------------------------------


def test_sm120_k3_configs_and_selection() -> None:
    """SM120 ships all six (C, D) bundles under the ``sm120`` ABI with dense-only product reads."""
    assert k3_config.KERNEL_ABIS[120] == "sm120"
    assert k3_config.shipped_shapes(120) == frozenset(_SHIPPED_VARIANTS)
    for (C, D), expected_variant in _SHIPPED_VARIANTS.items():
        bundle = json.loads((k3_config.CONFIGS_DIR / f"C{C}_D{D}_sm120.json").read_text())
        assert bundle["kernel_abi"] == "sm120"
        assert k3_config.supports(expected_variant, C, D)
        for n in (8, 128, 376, 384, 768, 1024):
            sel = k3_config.select(120, C, D, n)
            assert sel is not None
            assert sel.kernel_variant == expected_variant
            assert not sel.reads_pitch
            assert not sel.reads_stats
    assert not k3_config.supports("K3_S0", 256, 256)
    assert not k3_config.supports("K3_S1", 128, 128)


def test_sm120_k3_source_rejects_pitched() -> None:
    """SM120 K3 rejects pitched products, unsupported shapes, and passes ``--gpu-arch sm_120a``."""
    if not source_module_available(_SOURCE):
        pytest.skip("needs the K3 kernel sources")
    from bionemo_ir._torch.custom_ops.trimul_kf_k3 import _source as k3_source

    with pytest.raises(ValueError, match="dense"):
        k3_source.make_kernel("K3_S0", 128, 128, True, 82, pitched=True)
    with pytest.raises(ValueError, match="Unsupported trimul KF K3 sm120 config"):
        k3_source.make_kernel("K3_S0", 96, 96, True, 82)

    captured_options: list[str] = []

    def fake_compile(*_args: Any, **kwargs: Any) -> str:
        captured_options.append(kwargs.get("options", ""))
        return "compiled"

    k3_source.compile_trimul_kf_k3_source(fake_compile, "K3_S0", 64, 64, True, 82)
    assert "--gpu-arch sm_120a" in captured_options[0]


@pytest.mark.skipif(SM_VERSION != 120, reason="requires SM120 tensor storage")
def test_sm120_k3_accepts_rejects_unaligned_x() -> None:
    """``accepts`` rejects a contiguous bf16 ``x`` view whose base pointer is not 16-byte aligned."""
    from bionemo_ir._torch.custom_ops.trimul_kf_k3 import cutedsl as k3_cutedsl

    op = k3.TrimulKFK3Op(k3_cutedsl.TrimulKFK3CuTe(120), 64, 64)
    prod = torch.empty(1, 64, 16, 16, dtype=torch.bfloat16, device="cuda")
    buf = torch.empty(1 * 16 * 16 * 64 + 1, dtype=torch.bfloat16, device="cuda")
    assert op.accepts(prod, buf[:-1].view(1, 16, 16, 64))
    assert not op.accepts(prod, buf[1:].view(1, 16, 16, 64))


# --- kernels against the fp32 reference ----------------------------------------------------------------------------


@pytest.mark.usefixtures("sm120_k3_backend")
@pytest.mark.parametrize("residual", [True, False], ids=["res", "nores"])
@pytest.mark.parametrize("case", _CASES, ids=_case_id)
def test_sm120_k3_matches_reference(case: _Case, residual: bool) -> None:
    """Both K3_S0 and K3_S1 match fp32 with and without fused masked residual."""
    B, N, C, D, lengths, has_bias = case
    op = _op(C, D, residual)
    problem, prod, fold = _k3_problem(B, N, C, D, lengths, has_bias, seed=N + C + B)
    out = _run(op, prod, problem, fold, residual)
    assert out.shape == problem["x"].shape and out.dtype == torch.bfloat16
    torch.testing.assert_close(out.float(), _k3_reference(prod, problem, residual), atol=_ATOL, rtol=0)
    if residual:
        masked = ~(torch.arange(N, device=out.device) < problem["out_seqlen"].reshape(B, N, 1))
        assert not out[masked].any()


@pytest.mark.usefixtures("sm120_k3_backend")
@pytest.mark.parametrize("residual", [True, False], ids=["res", "nores"])
@pytest.mark.parametrize(("B", "N", "C", "D"), _TINY_CASES, ids=lambda v: str(v))
def test_sm120_k3_tiny_token_counts_match_reference(B: int, N: int, C: int, D: int, residual: bool) -> None:
    """Tiny N (< tile size) and multi-batch partial tiles match fp32."""
    op = _op(C, D, residual)
    problem, prod, fold = _k3_problem(B, N, C, D, "random", True, seed=N + B)
    out = _run(op, prod, problem, fold, residual)
    torch.testing.assert_close(out.float(), _k3_reference(prod, problem, residual), atol=_ATOL, rtol=0)


@pytest.mark.usefixtures("sm120_k3_backend")
@pytest.mark.parametrize("residual", [True, False], ids=["res", "nores"])
@pytest.mark.parametrize(
    ("B", "N", "C", "D"),
    [(2, 136, 64, 64), (1, 256, 128, 128), (1, 264, 256, 256), (1, 200, 384, 256)],
    ids=lambda v: str(v),
)
def test_sm120_k3_graph_replay_matches_eager(B: int, N: int, C: int, D: int, residual: bool) -> None:
    """A captured K3 (covering both K3_S0 and K3_S1) replayed on new inputs equals eager bit for bit."""
    op = _op(C, D, residual)
    problem, prod0, fold = _k3_problem(B, N, C, D, "random", True, seed=0)
    sp, sx = prod0.clone(), problem["x"].clone()
    out_buf = torch.empty_like(sx)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _run(op, sp, problem | {"x": sx}, fold, residual, out=out_buf)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _run(op, sp, problem | {"x": sx}, fold, residual, out=out_buf)
    for seed in range(1, 4):
        p2, prod2, _ = _k3_problem(B, N, C, D, "random", True, seed=seed)
        sp.copy_(prod2)
        sx.copy_(p2["x"])
        if residual:
            if seed < 3:
                problem["out_seqlen"].fill_(N if seed == 1 else 0)
            else:
                problem["out_seqlen"].copy_(p2["out_seqlen"])
        graph.replay()
        eager = _run(op, prod2, problem | {"x": p2["x"]}, fold, residual)
        torch.testing.assert_close(out_buf, eager, atol=0, rtol=0)


@pytest.mark.parametrize("mode", _CUTEDSL_MODES)
@pytest.mark.parametrize("residual", [True, False], ids=["res", "nores"])
@pytest.mark.parametrize(
    ("B", "N", "lengths", "has_bias"),
    [
        (1, 8, "random", True),
        (1, 264, "tail", True),
        (1, 504, "random", False),
        (1, 776, "tail", True),
        (1, 1000, "tail", True),
    ],
)
def test_sm120_k3_c512_matches_reference(
    mode: str,
    B: int,
    N: int,
    lengths: str,
    has_bias: bool,
    residual: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SM120 K3 at (512, 512) dispatches K3_S1 dense across tail lengths and matches fp32."""
    if SM_VERSION != 120:
        pytest.skip(f"requires SM120, got SM{SM_VERSION}")
    if mode == "cubin" and not library_carries("trimul_kf_k3", SM_VERSION):
        pytest.skip("this library carries no SM120 K3 images")
    _use_mode(mode, monkeypatch)
    cache = k3_cutedsl.TrimulKFK3CuTe._compiled_cache
    op = k3.get_trimul_kf_k3_op(torch.bfloat16, 512, 512, residual)
    if mode == "cubin" and op is None:
        pytest.skip(f"SM120 K3 CUBIN pack does not yet ship (512, 512) residual={residual}")
    assert op is not None and op.select(N).kernel_variant == "K3_S1"
    problem, prod, fold = _k3_problem(B, N, 512, 512, lengths, has_bias, seed=N + 512)
    out = _run(op, prod, problem, fold, residual)
    assert cache and all(isinstance(v, CuTeDSLKernelLibraryExecutable) == (mode == "cubin") for v in cache.values())
    assert out.shape == problem["x"].shape and out.dtype == torch.bfloat16
    torch.testing.assert_close(out.float(), _k3_reference(prod, problem, residual), atol=_ATOL, rtol=0)
    if residual:
        masked = ~(torch.arange(N, device=out.device) < problem["out_seqlen"].reshape(B, N, 1))
        assert not out[masked].any()


@pytest.mark.parametrize("mode", _CUTEDSL_MODES)
@pytest.mark.parametrize("residual", [True, False], ids=["res", "nores"])
def test_sm120_k3_c512_graph_replay_matches_eager(mode: str, residual: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """SM120 K3 (512, 512) CUDA-Graph replay matches eager bitwise for both residual modes."""
    if SM_VERSION != 120:
        pytest.skip(f"requires SM120, got SM{SM_VERSION}")
    if mode == "cubin" and not library_carries("trimul_kf_k3", SM_VERSION):
        pytest.skip("this library carries no SM120 K3 images")
    _use_mode(mode, monkeypatch)
    cache = k3_cutedsl.TrimulKFK3CuTe._compiled_cache
    op = k3.get_trimul_kf_k3_op(torch.bfloat16, 512, 512, residual)
    if mode == "cubin" and op is None:
        pytest.skip(f"SM120 K3 CUBIN pack does not yet ship (512, 512) residual={residual}")
    assert op is not None
    N = 264
    problem, prod0, fold = _k3_problem(1, N, 512, 512, "random", True, seed=0)
    sp, sx = prod0.clone(), problem["x"].clone()
    out_buf = torch.empty_like(sx)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _run(op, sp, problem | {"x": sx}, fold, residual, out=out_buf)
    torch.cuda.current_stream().wait_stream(stream)
    assert cache and all(isinstance(v, CuTeDSLKernelLibraryExecutable) == (mode == "cubin") for v in cache.values())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _run(op, sp, problem | {"x": sx}, fold, residual, out=out_buf)
    for seed in (1, 2, 3):
        p2, prod2, _ = _k3_problem(1, N, 512, 512, "random", True, seed=seed)
        sp.copy_(prod2)
        sx.copy_(p2["x"])
        if residual:
            if seed == 1:
                problem["out_seqlen"].fill_(N)
            elif seed == 2:
                problem["out_seqlen"].zero_()
            else:
                problem["out_seqlen"].copy_(p2["out_seqlen"])
        graph.replay()
        eager = _run(op, prod2, problem | {"x": p2["x"].clone()}, fold, residual)
        torch.testing.assert_close(out_buf, eager, atol=0, rtol=0)
