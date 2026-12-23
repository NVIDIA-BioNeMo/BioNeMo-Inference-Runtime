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
"""SM120 TriMul KF K1: every shipped ``(C, D)`` against the fp32 reference, graph replay, and configs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from bionemo_ir._torch.custom_ops import trimul_kf_k1 as k1
from bionemo_ir._torch.custom_ops.trimul_kf_k1 import _config as k1_config
from bionemo_ir._torch.custom_ops.trimul_kf_k1 import cutedsl as k1_cutedsl
from bionemo_ir._torch.utils.kernel import CuTeDSLKernelLibraryExecutable
from tests._torch import SM_VERSION, source_module_available

from .test_trimul_kf import _ATOL, _CUTEDSL_MODES, _EPS, _k1_reference, _problem, _use_mode, library_carries

_SOURCE = "bionemo_ir._torch.custom_ops.trimul_kf_k1._source"
_SHAPES = [(32, 32), (64, 64), (128, 128), (256, 256), (384, 256)]
_SHIPPED_SHAPES = [*_SHAPES, (512, 512)]
_VARIANTS = {
    (32, 32): "K1_S0",
    (64, 64): "K1_S0",
    (128, 128): "K1_S1",
    (256, 256): "K1_S1",
    (384, 256): "K1_S1",
    (512, 512): "K1_S1",
}
_Case = tuple[int, int, int, int, bool, str]

# Tiny N and partial-tile shapes across all five (C, D) widths.
_TINY_CASES = [
    (B, N, C, D, (B + N // 8) % 2 == 0, "random" if (N // 8 + C) % 2 else "tail")
    for C, D in _SHAPES
    for N in (8, 16, 24, 40, 64)
    for B in (1, 2)
]
_CASES = [
    *_TINY_CASES,
    (2, 136, 32, 32, False, "random"),
    (4, 168, 64, 64, True, "random"),
    (4, 384, 64, 64, True, "full"),
    (2, 136, 128, 128, True, "random"),
    (1, 376, 128, 128, True, "tail"),
    (1, 384, 128, 128, False, "random"),
    (2, 264, 256, 256, True, "random"),
    (1, 384, 256, 256, True, "tail"),
    (2, 200, 384, 256, False, "random"),
    (1, 384, 384, 256, True, "tail"),
    (1, 520, 128, 128, True, "tail"),
    (1, 768, 128, 128, True, "tail"),
    (1, 1016, 256, 256, True, "tail"),
    (1, 1024, 64, 64, False, "random"),
    (1, 1032, 64, 64, True, "random"),
    (1, 1024, 384, 256, True, "tail"),
    (1, 1536, 128, 128, True, "tail"),
    (1, 2056, 32, 32, False, "random"),
]


def _case_id(case: _Case) -> str:
    B, N, C, D, has_bias, lengths = case
    return f"B{B}-N{N}-C{C}-D{D}-bias{int(has_bias)}-{lengths}"


def _fold(problem: dict[str, Any]) -> k1.TrimulKFInputFold:
    return k1.fold_input_weights(
        problem["norm_in_weight"],
        problem["norm_in_bias"],
        problem["p_in_weight"],
        problem["g_in_weight"],
        problem["p_in_bias"],
        problem["g_in_bias"],
    )


def _op(C: int, D: int) -> k1.TrimulKFK1Op:
    op = k1.get_trimul_kf_k1_op(torch.bfloat16, C, D)
    assert op is not None
    return op


# --- configs and selection (no GPU work) ---------------------------------------------------------------------------


def test_sm120_k1_configs_and_selection() -> None:
    """SM120 ships all six (C, D) bundles under the ``sm120`` ABI with dense a/b planes."""
    assert k1_config.KERNEL_ABIS[120] == "sm120"
    assert k1_config.shipped_shapes(120) == frozenset(_SHIPPED_SHAPES)
    backend = k1_cutedsl.TrimulKFK1CuTe(120)
    assert backend.kernel_abi == "sm120"
    assert not backend.chunks_batches
    for C, D in _SHIPPED_SHAPES:
        bundle = json.loads((k1_config.CONFIGS_DIR / f"C{C}_D{D}_sm120.json").read_text())
        assert bundle["kernel_abi"] == "sm120"
        expected_variant = _VARIANTS[(C, D)]
        for n in (8, 128, 376, 384, 768, 1024, 1536):
            sel = k1_config.select(120, C, D, n)
            assert sel is not None
            assert sel.kernel_variant == expected_variant
            assert sel.ab_layout == "dense"
            assert sel.tile is None
            assert not sel.writes_stats
        # A config describes its layout even in a stripped build whose library predates SM120.
        assert backend.supports(C, D, expected_variant, "dense") == backend.ships(C, D)
        assert not backend.supports(C, D, expected_variant, "padded")
    assert backend.supports(384, 256, "K1_S1", "padded", ab_dtype="e4m3") == backend.ships(384, 256)
    assert k1_config.ab_dtypes(120, 384, 256) == {128: "e4m3"}
    assert set(k1_config.ab_dtypes(120, 128, 128).values()) == {"bf16"}
    assert k1_config.select(120, 384, 256, 256).ab_dtype == "e4m3"
    assert k1_config.select(120, 384, 256, 256).planes(256, "e4m3").ab_layout == "dense"
    assert k1_config.select(120, 384, 256, 264).ab_dtype == "e4m3"
    assert k1_config.select(120, 384, 256, 264).planes(264, "e4m3").ab_layout == "padded"
    assert k1_config.select(120, 384, 256, 504).ab_dtype == "e4m3"
    assert k1_config.select(120, 384, 256, 504).planes(504, "e4m3").ab_layout == "padded"
    assert k1_config.select(120, 384, 256, 256).planes(256, "bf16").ab_dtype == "bf16"


def test_sm120_k1_invalid_variant_shape_rejected_at_selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bundle = {"kernel_abi": "sm120", "configs": {"S=8": {"kernel_variant": "K1_S0"}}}
    (tmp_path / "C128_D128_sm120.json").write_text(json.dumps(bundle))
    monkeypatch.setenv("BIOIR_TUNED_CONFIG_FOLDER", str(tmp_path))
    with pytest.raises(ValueError, match=r"C128_D128_sm120\.json: S=8: K1_S0 does not run C=128, D=128"):
        k1_config.select(120, 128, 128, 8)


def test_sm120_k1_source_rejects_padded_and_tile() -> None:
    """SM120 K1 rejects padded layouts, tile overrides, unsupported shapes, and passes ``--gpu-arch sm_120a``."""
    if not source_module_available(_SOURCE):
        pytest.skip("needs the K1 kernel sources")
    from bionemo_ir._torch.custom_ops.trimul_kf_k1 import _source as k1_source

    with pytest.raises(ValueError, match="dense"):
        k1_source.make_kernel("K1_S0", 64, 64, 82, ab_layout="padded")
    with pytest.raises(ValueError, match="no tile"):
        k1_source.make_kernel("K1_S1", 128, 128, 82, tile=k1_config.TrimulKFK1Tile(128, 16, 2, 4, 2, 1, 2))
    with pytest.raises(ValueError, match="Unsupported trimul KF K1 sm120 config"):
        k1_source.make_kernel("K1_S0", 96, 96, 82)

    captured_options: list[str] = []

    def fake_compile(*_args: Any, **kwargs: Any) -> str:
        captured_options.append(kwargs.get("options", ""))
        return "compiled"

    k1_source.compile_trimul_kf_k1_source(fake_compile, "K1_S0", 64, 64, 82)
    assert "--gpu-arch sm_120a" in captured_options[0]


@pytest.mark.skipif(SM_VERSION != 120, reason="requires SM120 tensor storage")
def test_sm120_k1_accepts_pair_rejects_unaligned_base() -> None:
    """``accepts_pair`` rejects a contiguous bf16 view whose base pointer is not 16-byte aligned."""
    op = k1.TrimulKFK1Op(k1_cutedsl.TrimulKFK1CuTe(120), 64, 64)
    buf = torch.empty(1 * 16 * 16 * 64 + 1, dtype=torch.bfloat16, device="cuda")
    aligned = buf[:-1].view(1, 16, 16, 64)
    unaligned = buf[1:].view(1, 16, 16, 64)
    assert op.accepts_pair(aligned)
    assert not op.accepts_pair(unaligned)


# --- kernels against the fp32 reference ----------------------------------------------------------------------------


@pytest.mark.usefixtures("sm120_k1_backend")
@pytest.mark.parametrize("case", _CASES, ids=_case_id)
def test_sm120_k1_matches_reference(case: _Case) -> None:
    """a and b match fp32 within tolerance, are strictly zero on masked positions, and write no stats."""
    B, N, C, D, has_bias, lengths = case
    op = _op(C, D)
    problem = _problem(B, N, C, has_bias, lengths, seed=N + C + B, D=D)
    selection = op.select(N)
    assert selection.kernel_variant == _VARIANTS[(C, D)]
    a, b, stats = op(problem["x"], problem["seqlen"], _fold(problem), _EPS)
    assert stats is None
    assert a.shape == b.shape == (B, D, N, N) and a.dtype == b.dtype == torch.bfloat16
    assert a.stride() == b.stride() and a.stride(2) == N
    a_ref, b_ref = _k1_reference(problem)
    torch.testing.assert_close(a.float(), a_ref, atol=_ATOL, rtol=1e-2)
    torch.testing.assert_close(b.float(), b_ref, atol=_ATOL, rtol=1e-2)
    masked = ~(torch.arange(N, device=a.device) < problem["seqlen"].reshape(B, N, 1))
    assert not a.permute(0, 2, 3, 1)[masked].any() and not b.permute(0, 2, 3, 1)[masked].any()


@pytest.mark.usefixtures("sm120_k1_backend")
@pytest.mark.parametrize(
    ("B", "N", "C", "D"),
    [(1, 16, 32, 32), (2, 40, 64, 64), (2, 136, 128, 128), (1, 264, 256, 256), (1, 384, 384, 256)],
    ids=lambda v: str(v),
)
def test_sm120_k1_graph_replay_matches_eager(B: int, N: int, C: int, D: int) -> None:
    """Replay with new activations and changed lengths in the captured buffer."""
    op = _op(C, D)
    problem = _problem(B, N, C, True, "random", D=D)
    fold = _fold(problem)
    static_x = problem["x"].clone()
    seqlen = problem["seqlen"]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        op(static_x, seqlen, fold, _EPS)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        a, b, _ = op(static_x, seqlen, fold, _EPS)
    for seed in range(1, 4):
        other = _problem(B, N, C, True, "random", seed=seed, D=D)
        static_x.copy_(other["x"])
        if seed < 3:
            seqlen.fill_(N if seed == 1 else 0)
        else:
            seqlen.copy_(other["seqlen"])
        graph.replay()
        a_eager, b_eager, _ = op(other["x"], seqlen, fold, _EPS)
        torch.testing.assert_close(a, a_eager, atol=0, rtol=0)
        torch.testing.assert_close(b, b_eager, atol=0, rtol=0)


@pytest.mark.parametrize("mode", _CUTEDSL_MODES)
@pytest.mark.parametrize(
    ("B", "N", "has_bias", "lengths"),
    [
        (1, 8, True, "random"),
        (1, 264, True, "tail"),
        (1, 504, False, "random"),
        (1, 776, True, "tail"),
        (1, 1000, True, "tail"),
    ],
)
def test_sm120_k1_c512_matches_reference(
    mode: str, B: int, N: int, has_bias: bool, lengths: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SM120 K1 at (512, 512) dispatches K1_S1 dense planes across tail lengths and matches fp32."""
    if SM_VERSION != 120:
        pytest.skip(f"requires SM120, got SM{SM_VERSION}")
    if mode == "cubin" and not library_carries("trimul_kf_k1", SM_VERSION):
        pytest.skip("this library carries no SM120 K1 images")
    _use_mode(mode, monkeypatch)
    cache = k1_cutedsl.TrimulKFK1CuTe._compiled_cache
    op = k1.get_trimul_kf_k1_op(torch.bfloat16, 512, 512)
    if mode == "cubin" and op is None:
        pytest.skip("SM120 K1 CUBIN pack does not yet ship (512, 512)")
    assert op is not None and op.select(N).kernel_variant == "K1_S1"
    problem = _problem(B, N, 512, has_bias, lengths, seed=N + 512, D=512)
    a, b, stats = op(problem["x"], problem["seqlen"], _fold(problem), _EPS)
    assert cache and all(isinstance(v, CuTeDSLKernelLibraryExecutable) == (mode == "cubin") for v in cache.values())
    assert stats is None
    assert a.shape == b.shape == (B, 512, N, N) and a.dtype == b.dtype == torch.bfloat16
    a_ref, b_ref = _k1_reference(problem)
    torch.testing.assert_close(a.float(), a_ref, atol=_ATOL, rtol=1e-2)
    torch.testing.assert_close(b.float(), b_ref, atol=_ATOL, rtol=1e-2)
    masked = ~(torch.arange(N, device=a.device) < problem["seqlen"].reshape(B, N, 1))
    assert not a.permute(0, 2, 3, 1)[masked].any() and not b.permute(0, 2, 3, 1)[masked].any()


@pytest.mark.parametrize("mode", _CUTEDSL_MODES)
def test_sm120_k1_c512_graph_replay_matches_eager(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """SM120 K1 (512, 512) CUDA-Graph replay matches eager bitwise across changed activations and lengths."""
    if SM_VERSION != 120:
        pytest.skip(f"requires SM120, got SM{SM_VERSION}")
    if mode == "cubin" and not library_carries("trimul_kf_k1", SM_VERSION):
        pytest.skip("this library carries no SM120 K1 images")
    _use_mode(mode, monkeypatch)
    cache = k1_cutedsl.TrimulKFK1CuTe._compiled_cache
    op = k1.get_trimul_kf_k1_op(torch.bfloat16, 512, 512)
    if mode == "cubin" and op is None:
        pytest.skip("SM120 K1 CUBIN pack does not yet ship (512, 512)")
    assert op is not None
    N = 264
    problem = _problem(1, N, 512, True, "random", D=512)
    fold = _fold(problem)
    static_x = problem["x"].clone()
    seqlen = problem["seqlen"]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        op(static_x, seqlen, fold, _EPS)
    torch.cuda.current_stream().wait_stream(stream)
    assert cache and all(isinstance(v, CuTeDSLKernelLibraryExecutable) == (mode == "cubin") for v in cache.values())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        a, b, _ = op(static_x, seqlen, fold, _EPS)
    for seed in (1, 2):
        other = _problem(1, N, 512, True, "random", seed=seed, D=512)
        static_x.copy_(other["x"])
        seqlen.copy_(other["seqlen"])
        graph.replay()
        a_eager, b_eager, _ = op(other["x"], seqlen, fold, _EPS)
        torch.testing.assert_close(a, a_eager, atol=0, rtol=0)
        torch.testing.assert_close(b, b_eager, atol=0, rtol=0)
