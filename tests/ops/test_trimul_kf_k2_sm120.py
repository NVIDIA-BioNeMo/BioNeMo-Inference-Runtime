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
"""SM120 TriMul KF K2: shipped tiles against the fp32 reference, graph replay, and configs."""

from __future__ import annotations

import json
from typing import Any

import pytest
import torch

from bionemo_ir._torch.custom_ops import trimul_kf_k2 as k2
from bionemo_ir._torch.custom_ops.trimul_kf_k2 import _config as k2_config
from bionemo_ir._torch.custom_ops.trimul_kf_k2 import cutedsl as k2_cutedsl
from bionemo_ir._torch.utils.kernel import CuTeDSLKernelLibraryExecutable
from tests._torch import SM_VERSION, source_module_available

from .test_trimul_kf import (
    _ATOL,
    _CUTEDSL_MODES,
    _assert_k2_matches_reference,
    _k2_reference,
    _use_mode,
    library_carries,
)

_SOURCE = "bionemo_ir._torch.custom_ops.trimul_kf_k2._source"
_WIDTHS = (32, 64, 128, 256, 512)
_T = k2_config.TrimulKFK2Sm120Tile
_PAD = 64


def _masked_planes(B: int, N: int, D: int, lengths: str, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Random bf16 ``a``, ``b`` ``[B, D, N, N]`` with left-aligned mask ``j < seqlen[b, i]``."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    seqlen = torch.full((B, N), N, device="cuda")
    if lengths == "tail":
        seqlen[:, N - 5 :] = 0
        seqlen[:, : N - 5] = N - 5
    elif lengths == "random":
        seqlen = torch.randint(0, N + 1, (B, N), device="cuda", generator=generator)
    mask = (torch.arange(N, device="cuda") < seqlen[..., None]).unsqueeze(1)
    a, b = ((torch.randn(B, D, N, N, device="cuda", generator=generator) * 0.5 * mask).to(torch.bfloat16) for _ in "ab")
    return a, b


def _padded(t: torch.Tensor, pitch: int) -> torch.Tensor:
    """Offset, independently pitched planes; NaNs make reads outside the logical square visible."""
    B, D, N, _ = t.shape
    plane = N * pitch + 32
    storage = torch.full((8 + B * D * plane,), float("nan"), dtype=t.dtype, device=t.device)
    view = storage.as_strided(t.shape, (D * plane, plane, pitch, 1), storage_offset=8)
    view.copy_(t)
    return view


def _op(D: int, outgoing: bool) -> k2.TrimulKFK2Op:
    op = k2.get_trimul_kf_k2_op(torch.bfloat16, D, outgoing)
    assert op is not None
    return op


# --- configs and selection (no GPU work) ---------------------------------------------------------------------------


def test_sm120_k2_configs_and_selection() -> None:
    """SM120 ships all five width bundles under the ``sm120`` ABI with valid tiles across N = 8..4096."""
    assert k2_config.KERNEL_ABIS[120] == "sm120"
    assert k2_config.shipped_widths(120) == frozenset(_WIDTHS)
    for D in _WIDTHS:
        bundle = json.loads((k2_config.CONFIGS_DIR / f"D{D}_sm120.json").read_text())
        assert bundle["kernel_abi"] == "sm120"
        for outgoing in (True, False):
            seen = set()
            for n in range(8, 4097, 8):
                _, tile = k2_config.select(120, D, n, outgoing)
                assert isinstance(tile, _T)
                assert not tile.dynamic
                assert tile.padded(n) >= n and tile.padded(n) % tile.tile_n == 0
                seen.add(tile.kernel_variant)
            assert seen == ({"K2_S1"} if D == 512 else {"K2_S0", "K2_S1"})

    for outgoing in (True, False):
        assert k2_config.select(120, 256, 256, outgoing, "e4m3") is not None
        assert k2_config.select(120, 256, 256, outgoing, "e4m3")[1].ab_dtype == "e4m3"
        assert k2_config.select(120, 256, 264, outgoing, "e4m3") is not None
        assert k2_config.select(120, 256, 264, outgoing, "e4m3")[1].ab_dtype == "e4m3"
        assert k2_config.select(120, 256, 504, outgoing, "e4m3") is not None
        assert k2_config.select(120, 256, 504, outgoing, "e4m3")[1].ab_dtype == "e4m3"
        assert k2_config.select(120, 256, 224, outgoing, "e4m3") is None
        assert k2_config.select(120, 128, 256, outgoing, "e4m3") is None


@pytest.mark.parametrize(("width", "anchor"), [(64, 384), (128, 256), (256, 256), (256, 384), (512, 384)])
def test_sm120_k2_uses_the_narrower_tile_only_when_it_saves_padding(width: int, anchor: int) -> None:
    """Both directions use 128 columns on a tie and 64 for the short tail in the same bucket."""
    for outgoing in (True, False):
        for n, tile_n in ((anchor - 8, 128), (anchor, 128), (anchor + 32, 64)):
            bucket, tile = k2_config.select(120, width, n, outgoing)
            assert (bucket, tile.tile_n) == (anchor, tile_n)


def test_sm120_k2_d512_s256_outgoing_stays_wide_and_incoming_uses_narrow_tail() -> None:
    """At D=512 S=256, outgoing keeps 128x128x64 (+23% over tile_n=64 at N=264) while incoming narrows on tails."""
    for n in (248, 256, 264, 288):
        assert k2_config.select(120, 512, n, True) == (256, k2_config.select(120, 512, 256, True)[1])
        assert k2_config.select(120, 512, n, True)[1].tile_n == 128
    for n, expected_tile_n in ((248, 128), (256, 128), (264, 64), (288, 64)):
        bucket, tile = k2_config.select(120, 512, n, False)
        assert (bucket, tile.tile_n) == (256, expected_tile_n)


@pytest.mark.parametrize(("width", "anchor", "tile_at_plus_32"), [(32, 256, 128), (32, 384, 64), (128, 384, 128)])
def test_sm120_k2_wide_anchors_and_tails(width: int, anchor: int, tile_at_plus_32: int) -> None:
    """All three anchors use 128 columns. Only D32 at N=416 switches to 64."""
    for outgoing in (True, False):
        for offset in (-8, 0, 8, 32, 56, 64):
            bucket, tile = k2_config.select(120, width, anchor + offset, outgoing)
            assert (bucket, tile.tile_n) == (anchor, tile_at_plus_32 if offset == 32 else 128)


def test_sm120_k2_parse_rejects_invalid_tile() -> None:
    """Invalid SM120 tile fields, thread counts, SMEM budgets, or variants fail at config parse time."""
    valid = {
        "kernel_variant": "K2_S1",
        "tile_m": 128,
        "tile_n": 64,
        "tile_k": 32,
        "stages": 3,
        "warp_m": 2,
        "warp_n": 2,
        "blocks_per_sm": 2,
        "epi_n": 32,
        "epi_stages": 1,
    }
    assert isinstance(k2_config.parse_tile(valid, "test", kernel_abi="sm120"), _T)
    with pytest.raises(ValueError, match="unknown SM120 K2 variant"):
        k2_config.parse_tile(valid | {"kernel_variant": "K2_B0"}, "test", kernel_abi="sm120")
    with pytest.raises(ValueError, match="unsupported"):
        k2_config.parse_tile(valid | {"blocks_per_sm": 3}, "test", kernel_abi="sm120")
    with pytest.raises(ValueError, match="unsupported"):
        k2_config.parse_tile(valid | {"epi_n": 0}, "test", kernel_abi="sm120")
    # Integer type checks (reject float, None, bool with source-qualified ValueError)
    for bad_value in (64.5, None, True):
        with pytest.raises(ValueError, match="test: tile_m must be an integer"):
            k2_config.parse_tile(valid | {"tile_m": bad_value}, "test", kernel_abi="sm120")
    # SMEM limit check: 2-stage 128x128x64 (99,328 B) passes; 3-stage (132,096 B) fails
    two_stage = {
        "kernel_variant": "K2_S0",
        "tile_m": 128,
        "tile_n": 128,
        "tile_k": 64,
        "stages": 2,
        "warp_m": 2,
        "warp_n": 4,
        "blocks_per_sm": 1,
        "epi_n": 64,
        "epi_stages": 2,
    }
    parsed_two = k2_config.parse_tile(two_stage, "test", kernel_abi="sm120")
    assert k2_config.sm120_tile_smem_bytes(parsed_two) == 99_328
    with pytest.raises(ValueError, match="SMEM"):
        k2_config.parse_tile(two_stage | {"stages": 3}, "test", kernel_abi="sm120")
    # Producer-warp thread count check: K2_S1 8x4 warps + 1 producer warp = 1,056 threads > 1,024
    with pytest.raises(ValueError, match="threads"):
        k2_config.parse_tile(
            valid | {"tile_m": 128, "tile_n": 64, "warp_m": 8, "warp_n": 4, "epi_n": 64, "epi_stages": 1},
            "test",
            kernel_abi="sm120",
        )


def test_sm120_k2_constructor_and_compile_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """SM120 K2 validates SMEM parity, dense pitch rejection before compile, and ``--gpu-arch sm_120a``."""
    tile = _T("K2_S0", 128, 128, 64, 2, 2, 4, 1, 64, 2)
    backend = k2_cutedsl.TrimulKFK2CuTe(120)
    monkeypatch.setattr(backend, "_get_or_compile", lambda *_a, **_kw: pytest.fail("compiled before pitch check"))
    a = torch.empty(1, 32, 136, 136, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="dense product"):
        backend.run(a, a, True, tile, prod_pitch=192)

    if not source_module_available(_SOURCE):
        pytest.skip("needs the K2 kernel sources")
    from bionemo_ir._torch.custom_ops.trimul_kf_k2 import _source as k2_source

    kernel = k2_source.make_sm120_kernel(True, tile, 82)
    assert kernel.dynamic_smem_bytes() == k2_config.sm120_tile_smem_bytes(tile)

    captured_options: list[str] = []

    def fake_compile(*_args: Any, **kwargs: Any) -> str:
        captured_options.append(kwargs.get("options", ""))
        return "compiled"

    k2_source.compile_trimul_kf_k2_sm120_source(fake_compile, True, tile, 82)
    assert "--gpu-arch sm_120a" in captured_options[0]


# --- kernels against the fp32 reference ----------------------------------------------------------------------------


_CASES = [
    # Tiny N (< tile size and non-power-of-two multiples of 8)
    (1, 8, 32, "random"),
    (2, 24, 64, "tail"),
    (1, 40, 128, "random"),
    (2, 56, 256, "tail"),
    # Every SM120 anchor and representative token counts
    (1, 128, 128, "tail"),
    (2, 136, 32, "random"),
    (1, 256, 64, "random"),
    (1, 256, 256, "full"),
    (1, 320, 128, "tail"),
    (1, 376, 128, "tail"),
    (4, 384, 64, "full"),
    (1, 384, 256, "tail"),
    (1, 416, 32, "full"),
    (1, 416, 64, "random"),
    (1, 512, 128, "random"),
    (2, 648, 32, "random"),
    (1, 768, 128, "tail"),
    (1, 768, 256, "random"),
    (2, 904, 32, "tail"),
    (1, 1024, 64, "random"),
    (1, 1024, 128, "tail"),
    (1, 1024, 256, "tail"),
    (1, 1536, 128, "tail"),
    (1, 2056, 32, "random"),
]


@pytest.mark.usefixtures("sm120_k2_backend")
@pytest.mark.parametrize("outgoing", [True, False], ids=["out", "in"])
@pytest.mark.parametrize(("B", "N", "D", "lengths"), _CASES, ids=lambda v: str(v))
def test_sm120_k2_matches_reference(B: int, N: int, D: int, lengths: str, outgoing: bool) -> None:
    """Both K2_S0 and K2_S1 match the fp32 reference on dense and pitched inputs."""
    op = _op(D, outgoing)
    a, b = _masked_planes(B, N, D, lengths, seed=N + D + int(outgoing))
    ref = _k2_reference(a, b, outgoing)
    prod = op(a, b)
    assert prod.shape == ref.shape and prod.dtype == torch.bfloat16 and prod.is_contiguous()
    torch.testing.assert_close(prod.float(), ref, atol=_ATOL, rtol=1e-2)

    if N <= 384 or N in (648, 904):
        pitch = N + 8 if N in (648, 904) else -(-N // _PAD) * _PAD
        prod_p = op(_padded(a, pitch), _padded(b, pitch))
        torch.testing.assert_close(prod_p.float(), ref, atol=_ATOL, rtol=1e-2)


@pytest.mark.usefixtures("sm120_k2_backend")
@pytest.mark.parametrize("outgoing", [True, False], ids=["out", "in"])
@pytest.mark.parametrize(("B", "N", "D"), [(2, 128, 64), (1, 384, 128), (1, 768, 128), (1, 904, 32)], ids=str)
def test_sm120_k2_graph_replay_matches_eager(B: int, N: int, D: int, outgoing: bool) -> None:
    """A captured K2 (covering both K2_S1 and K2_S0) replayed on new inputs equals eager bit for bit."""
    op = _op(D, outgoing)
    a0, b0 = _masked_planes(B, N, D, "random", seed=0)
    sa, sb = a0.clone(), b0.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        op(sa, sb)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        prod = op(sa, sb)
    for seed in range(1, 4):
        a, b = _masked_planes(B, N, D, "random", seed=seed)
        sa.copy_(a)
        sb.copy_(b)
        graph.replay()
        torch.testing.assert_close(prod, op(a, b), atol=0, rtol=0)


@pytest.mark.parametrize("mode", _CUTEDSL_MODES)
@pytest.mark.parametrize("outgoing", [True, False], ids=["out", "in"])
@pytest.mark.parametrize(
    ("B", "N", "lengths", "expected_tile_n"),
    [
        (1, 128, "tail", {True: 128, False: 128}),
        (1, 256, "random", {True: 128, False: 128}),
        (1, 264, "tail", {True: 128, False: 64}),
        (1, 288, "random", {True: 128, False: 64}),
        (1, 416, "tail", {True: 64, False: 64}),
        (1, 504, "tail", {True: 128, False: 128}),
        (1, 776, "tail", {True: 128, False: 128}),
        (1, 1000, "tail", {True: 128, False: 128}),
    ],
)
def test_sm120_k2_d512_matches_reference(
    mode: str,
    B: int,
    N: int,
    lengths: str,
    expected_tile_n: dict[bool, int],
    outgoing: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SM120 K2 at D=512 dispatches measured padding crossovers and matches fp32 across tail lengths."""
    if SM_VERSION != 120:
        pytest.skip(f"requires SM120, got SM{SM_VERSION}")
    if mode == "cubin" and not library_carries("trimul_kf_k2", SM_VERSION):
        pytest.skip("this library carries no SM120 K2 images")
    _use_mode(mode, monkeypatch)
    cache = k2_cutedsl.TrimulKFK2CuTe._compiled_cache
    op = k2.get_trimul_kf_k2_op(torch.bfloat16, 512, outgoing)
    if mode == "cubin" and op is None:
        pytest.skip("SM120 K2 CUBIN pack does not yet ship D=512")
    assert op is not None
    _, tile = k2_config.select(120, 512, N, outgoing)
    assert tile.tile_n == expected_tile_n[outgoing]
    a, b = _masked_planes(B, N, 512, lengths, seed=N + 512 + int(outgoing))
    prod = op(a, b)
    assert cache and all(isinstance(v, CuTeDSLKernelLibraryExecutable) == (mode == "cubin") for v in cache.values())
    _assert_k2_matches_reference(prod, a, b, outgoing, atol=_ATOL, rtol=1e-2)


@pytest.mark.parametrize("mode", _CUTEDSL_MODES)
@pytest.mark.parametrize("outgoing", [True, False], ids=["out", "in"])
@pytest.mark.parametrize("N", [264, 504], ids=["N264_tail64", "N504_tile128"])
def test_sm120_k2_d512_graph_replay_matches_eager(
    mode: str, N: int, outgoing: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Captured SM120 K2 D=512 replays bitwise-identically to eager across both tile_n=64 and tile_n=128."""
    if SM_VERSION != 120:
        pytest.skip(f"requires SM120, got SM{SM_VERSION}")
    if mode == "cubin" and not library_carries("trimul_kf_k2", SM_VERSION):
        pytest.skip("this library carries no SM120 K2 images")
    _use_mode(mode, monkeypatch)
    cache = k2_cutedsl.TrimulKFK2CuTe._compiled_cache
    op = k2.get_trimul_kf_k2_op(torch.bfloat16, 512, outgoing)
    if mode == "cubin" and op is None:
        pytest.skip("SM120 K2 CUBIN pack does not yet ship D=512")
    assert op is not None
    a0, b0 = _masked_planes(1, N, 512, "random", seed=0)
    sa, sb = a0.clone(), b0.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        op(sa, sb)
    torch.cuda.current_stream().wait_stream(stream)
    assert cache and all(isinstance(v, CuTeDSLKernelLibraryExecutable) == (mode == "cubin") for v in cache.values())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        prod = op(sa, sb)
    for seed in (1, 2):
        a, b = _masked_planes(1, N, 512, "random", seed=seed)
        sa.copy_(a)
        sb.copy_(b)
        graph.replay()
        torch.testing.assert_close(prod, op(a, b), atol=0, rtol=0)
