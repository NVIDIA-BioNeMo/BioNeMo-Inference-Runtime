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
"""SM120 native attention epilogue correctness, OOB canary, and source/CUBIN parity tests."""

from __future__ import annotations

import pytest
import torch

from bionemo_ir._torch.custom_ops.attn_epilogue import cutedsl as epilogue_cutedsl
from bionemo_ir._torch.custom_ops.attn_epilogue._config import tuned_configs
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


def _require_mode(mode: str) -> None:
    if mode != "cubin":
        return
    require_cubin_family("attn_epilogue")
    launcher = getattr(library_runtime._load_kernel_library(), "attn_epilogue", None)
    if launcher is None or not any(spec.target_sm == 120 for spec in launcher.kernel_specs()):
        pytest.skip("SM120 CUBIN pack not published in this checkout")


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
    _require_mode(mode)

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
        return op(o, g, w, z, output=dest, bias=b, output_gate=y)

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


def test_sm120_configs_cover_all_five_shapes() -> None:
    for heads, head_dim, channels in [(4, 32, 128), (4, 64, 128), (4, 128, 128), (4, 64, 256), (12, 64, 768)]:
        configs = tuned_configs(120, heads, head_dim, channels)
        assert configs
        assert {cfg.kernel_abi for cfg in configs} == {"sm120"}
