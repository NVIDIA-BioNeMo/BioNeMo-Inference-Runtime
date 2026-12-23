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
"""SM120 attention epilogue correctness, OOB canary, and source/CUBIN parity tests."""

from __future__ import annotations

import pytest
import torch

from bionemo_ir._torch.custom_ops.attn_epilogue import cutedsl as epilogue_cutedsl
from bionemo_ir._torch.custom_ops.attn_epilogue._config import nearest_anchor, tuned_configs
from bionemo_ir._torch.custom_ops.attn_epilogue.ops import get_attn_epilogue_op
from bionemo_ir._torch.utils.kernel import _cutedsl_kernel_library as library_runtime
from tests._torch import cutedsl_test_modes, require_cubin_family, run_cutedsl_test_mode

pytestmark = [
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
        reason="requires an SM120 GPU",
    ),
]
_SOURCE_MODULE = "bionemo_ir._torch.custom_ops.attn_epilogue._source"
MODES = cutedsl_test_modes(_SOURCE_MODULE)


def _require_mode(mode: str, *, channels: int | None = None) -> None:
    if mode != "cubin":
        return
    require_cubin_family("attn_epilogue")
    launcher = getattr(library_runtime._load_kernel_library(), "attn_epilogue", None)
    specs = launcher.kernel_specs() if launcher is not None else ()
    if not any(spec.target_sm == 120 for spec in specs):
        pytest.skip("SM120 CUBIN pack not published in this checkout")
    if channels == 512 and not any(spec.target_sm == 120 and spec.channels == 512 for spec in specs):
        pytest.skip("SM120 CUBIN pack does not yet ship H8_D64_C512")


def _reference(
    o: torch.Tensor,
    g: torch.Tensor,
    w: torch.Tensor,
    z: torch.Tensor | None,
    b: torch.Tensor | None,
    y: torch.Tensor | None,
) -> torch.Tensor:
    batch, rows, columns, width = g.shape
    gated = (torch.sigmoid(g.float()).bfloat16().float() * o.reshape(batch, rows, columns, width).float()).bfloat16()
    out = torch.matmul(gated.float(), w.float().T)
    if b is not None:
        out = out + b.float()
    update = out.bfloat16()
    if z is None:
        return update
    if y is not None:
        rep = rows // y.shape[1]
        update = (torch.sigmoid(y.repeat_interleave(rep, dim=1).float()).bfloat16().float() * update.float()).bfloat16()
    return (z.float() + update.float()).bfloat16()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    ("heads", "head_dim", "channels", "rows_i", "cols_j"),
    [
        (4, 32, 128, 13, 37),
        (4, 64, 128, 64, 65),
        (4, 128, 128, 128, 129),
        (4, 64, 256, 200, 193),
        # OpenDDE v2 C=512 (H=8, D=64 and H=16, D=32 share H8_D64_C512_sm120.json) across all 5 anchors + tails.
        (8, 64, 512, 1, 264),
        (16, 32, 512, 1, 504),
        (8, 64, 512, 1, 1000),
        (8, 64, 512, 1, 2048),
        (16, 32, 512, 1, 4096),
        (8, 64, 512, 264, 264),
        # OpenDDE v2 diffusion H=16, D=48, C=768 dispatches directly to H12_D64_C768_sm120.json.
        (16, 48, 768, 5, 264),
        # The midpoint belongs to R=160 (SM80 tiled); the next row selects R=512 (native SM120).
        (12, 64, 768, 1, 336),
        (12, 64, 768, 1, 337),
        (12, 64, 768, 1, 1025),
        (12, 64, 768, 1, 4097),
        (12, 64, 768, 1, 65537),
    ],
)
@pytest.mark.parametrize(
    ("has_bias", "has_output_gate", "has_residual"),
    [
        (False, False, True),
        (True, False, True),
        (False, False, False),
        (True, False, False),
        (False, True, True),
        (True, True, True),
    ],
)
def test_sm120_attn_epilogue_matches_reference(
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
    heads: int,
    head_dim: int,
    channels: int,
    rows_i: int,
    cols_j: int,
    has_bias: bool,
    has_output_gate: bool,
    has_residual: bool,
) -> None:
    width = heads * head_dim
    if has_output_gate and width == 512 and channels == 128:
        pytest.skip("H*D=512 C=128 has no output-gate epilogue")
    _require_mode(mode, channels=channels)

    op = get_attn_epilogue_op(
        torch.bfloat16,
        heads,
        head_dim,
        channels,
        has_bias=has_bias,
        has_output_gate=has_output_gate,
        has_residual=has_residual,
    )
    assert op is not None

    expected_anchor: int | None = None
    if channels == 768:
        expected_anchor = {336: 160, 337: 512, 5 * 264: 1024}.get(rows_i * cols_j)
    elif channels == 512:
        expected_anchor = nearest_anchor([512, 1024, 2048, 4096, 65536], rows_i * cols_j)
    selected: list[int | None] = []
    if expected_anchor is not None:
        assert expected_anchor in op._anchors and expected_anchor in op._backends
        # Start recording after construction, which resolves every available anchor.
        executable = epilogue_cutedsl.AttnEpilogueCuTe.executable

        def record_anchor(backend: epilogue_cutedsl.AttnEpilogueCuTe, device_index: int) -> object:
            kernel = executable(backend, device_index)
            selected.append(backend._anchor)
            if mode == "cubin":
                # The launcher can substitute the nearest image if the requested anchor is absent.
                assert kernel._config.spec.bucket == expected_anchor
            return kernel

        monkeypatch.setattr(epilogue_cutedsl.AttnEpilogueCuTe, "executable", record_anchor)

    torch.manual_seed(1234)
    scale = width**-0.5
    o = (torch.randn((1, rows_i, cols_j, heads, head_dim), device="cuda") * scale).bfloat16()
    g = torch.randn((1, rows_i, cols_j, width), device="cuda", dtype=torch.bfloat16)
    w = (torch.randn((channels, width), device="cuda") * scale).bfloat16()
    z = torch.randn((1, rows_i, cols_j, channels), device="cuda", dtype=torch.bfloat16) if has_residual else None
    b = torch.randn((channels,), device="cuda", dtype=torch.bfloat16) if has_bias else None
    y_rows = 1 if rows_i == 1 else (rows_i // 4 if rows_i % 4 == 0 else rows_i)
    y = torch.randn((1, y_rows, cols_j, channels), device="cuda", dtype=torch.bfloat16) if has_output_gate else None

    # NaN-poison destination to verify has_residual=False never reads destination and TMA clips ragged J cleanly.
    pad = 16
    guarded = torch.full((1, rows_i, cols_j + 2 * pad, channels), float("nan"), device="cuda", dtype=torch.bfloat16)
    guarded[:, :, :pad, :] = 3.25
    guarded[:, :, cols_j + pad :, :] = -3.25
    dest = guarded[:, :, pad : cols_j + pad, :]

    def _run() -> torch.Tensor:
        dest.fill_(float("nan"))
        result = op(o, g, w, z, output=dest, bias=b, output_gate=y)
        if expected_anchor is not None:
            assert selected == [expected_anchor]
            selected.clear()
        return result

    out = run_cutedsl_test_mode(mode, monkeypatch, epilogue_cutedsl.AttnEpilogueCuTe, epilogue_cutedsl, _run)
    assert out is dest
    assert not torch.isnan(out).any()
    assert (guarded[:, :, :pad, :] == 3.25).all()
    assert (guarded[:, :, cols_j + pad :, :] == -3.25).all()

    ref = _reference(o, g, w, z, b, y)
    diff = (out.float() - ref.float()).abs()
    assert diff.max().item() <= 0.0625
    assert (out == ref).float().mean().item() >= 0.70


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("ending", [False, True])
@pytest.mark.parametrize("inplace", [False, True])
def test_sm120_attn_epilogue_ending_and_inplace(
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
    ending: bool,
    inplace: bool,
) -> None:
    _require_mode(mode)
    op = get_attn_epilogue_op(torch.bfloat16, 4, 64, 128, has_bias=True, has_output_gate=True, has_residual=True)
    assert op is not None

    torch.manual_seed(7)
    n = 65
    o = (torch.randn((1, n, n, 4, 64), device="cuda") / 16.0).bfloat16()
    g = torch.randn((1, n, n, 256), device="cuda", dtype=torch.bfloat16)
    w = (torch.randn((128, 256), device="cuda") / 16.0).bfloat16()
    z = torch.randn((1, n, n, 128), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((128,), device="cuda", dtype=torch.bfloat16)
    y = torch.randn((1, n, n, 128), device="cuda", dtype=torch.bfloat16)

    if ending:
        o = o.transpose(1, 2).contiguous()
        g = g.transpose(1, 2)
        z = z.transpose(1, 2)
        y = y.transpose(1, 2)

    ref = _reference(o, g, w, z, b, y)

    def _run() -> torch.Tensor:
        z_in = z.clone()
        out = op(o, g, w, z_in, output=(z_in if inplace else None), bias=b, output_gate=y)
        if inplace:
            assert out is z_in
        return out

    out = run_cutedsl_test_mode(mode, monkeypatch, epilogue_cutedsl.AttnEpilogueCuTe, epilogue_cutedsl, _run)
    assert (out.float() - ref.float()).abs().max().item() <= 0.0625


def test_sm120_configs_cover_all_six_shapes() -> None:
    """All six SM120 shapes are native except the smallest 768-channel R=160 anchor (SM80 tiled)."""
    for heads, head_dim, channels in [
        (4, 32, 128),
        (4, 64, 128),
        (4, 128, 128),
        (4, 64, 256),
        (8, 64, 512),
        (12, 64, 768),
    ]:
        configs = tuned_configs(120, heads, head_dim, channels)
        if channels == 768:
            anchors = [cfg.rows for cfg in configs]
            assert nearest_anchor(anchors, 336) == 160
            assert nearest_anchor(anchors, 337) == 512
            small, *configs = configs
            assert (small.rows, small.kernel_abi, small.kernel_variant) == (160, "sm80", "tiled")
        elif channels == 512:
            assert [cfg.rows for cfg in configs] == [512, 1024, 2048, 4096, 65536]
        assert {cfg.kernel_abi for cfg in configs} == {"sm120"}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(("heads", "head_dim", "rows_i", "cols_j"), [(8, 64, 1, 504), (16, 32, 264, 264)])
def test_sm120_c512_cuda_graph_and_inplace_residual(
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
    heads: int,
    head_dim: int,
    rows_i: int,
    cols_j: int,
) -> None:
    """C=512 SM120 attention epilogue replays bitwise-identically under CUDA graphs with in-place residual."""
    channels = 512
    _require_mode(mode, channels=channels)
    op = get_attn_epilogue_op(
        torch.bfloat16, heads, head_dim, channels, has_bias=True, has_output_gate=True, has_residual=True
    )
    assert op is not None
    expected_anchor = nearest_anchor([512, 1024, 2048, 4096, 65536], rows_i * cols_j)
    assert expected_anchor in op._anchors and expected_anchor in op._backends

    torch.manual_seed(42)
    scale = channels**-0.5
    o_s = (torch.randn((1, rows_i, cols_j, heads, head_dim), device="cuda") * scale).bfloat16()
    g_s = torch.randn((1, rows_i, cols_j, channels), device="cuda", dtype=torch.bfloat16)
    w = (torch.randn((channels, channels), device="cuda") * scale).bfloat16()
    z_s = torch.randn((1, rows_i, cols_j, channels), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((channels,), device="cuda", dtype=torch.bfloat16)
    y_s = torch.randn((1, rows_i, cols_j, channels), device="cuda", dtype=torch.bfloat16)

    def _run() -> None:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            out = op(o_s, g_s, w, z_s, output=z_s, bias=b, output_gate=y_s)
            assert out is z_s
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            op(o_s, g_s, w, z_s, output=z_s, bias=b, output_gate=y_s)

        o_new = (torch.randn_like(o_s) * scale).bfloat16()
        g_new = torch.randn_like(g_s)
        z_new = torch.randn_like(z_s)
        y_new = torch.randn_like(y_s)
        o_s.copy_(o_new)
        g_s.copy_(g_new)
        z_s.copy_(z_new)
        y_s.copy_(y_new)
        graph.replay()
        torch.cuda.synchronize()
        eager = op(o_new, g_new, w, z_new.clone(), output=None, bias=b, output_gate=y_new)
        assert torch.equal(z_s, eager)

    run_cutedsl_test_mode(mode, monkeypatch, epilogue_cutedsl.AttnEpilogueCuTe, epilogue_cutedsl, _run)
