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
"""SM120 K3 cancellation, masked NaNs, and multi-CTA ownership of wide outputs."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from bionemo_ir._torch.custom_ops import trimul_kf_k3 as k3

from .test_trimul_kf import _EPS

pytestmark = pytest.mark.usefixtures("sm120_k3_backend")
_WIDTHS = [(128, 128), (256, 256), (384, 256)]


def _fold(wo: torch.Tensor, wg: torch.Tensor, ob: torch.Tensor, gb: torch.Tensor) -> k3.TrimulKFOutputFold:
    vec = torch.cat((wo.float().sum(-1), ob, wg.float().sum(-1), gb))
    return k3.TrimulKFOutputFold(wo, wg, vec)


@pytest.mark.parametrize(("C", "D"), _WIDTHS)
@pytest.mark.parametrize("residual", [False, True], ids=["update", "residual"])
def test_constant_rows_keep_bias_and_mask_nans(C: int, D: int, residual: bool) -> None:
    """Cancel the large dot before adding either bias. A masked NaN must become positive zero."""
    # Two batches with a partial final 128-row tile. Fill out with NaNs to expose a missing channel group.
    B, N = 2, 24
    kw = {"device": "cuda", "dtype": torch.bfloat16}
    prod = torch.full((B, D, N, N), 1248.0, **kw)
    x = torch.full((B, N, N, C), 0.0 if residual else 1248.0, **kw)
    prod[0].fill_(1024.0)
    if not residual:
        x[0].fill_(1024.0)
    wo = torch.ones((C, D), **kw)
    wg = torch.zeros((C, C), **kw)
    # Constant rows have no signal even if the raw MMA and folded row sum round differently.
    gen = torch.Generator(device="cuda").manual_seed(C)
    wo[1::2].normal_(std=D**-0.5, generator=gen)
    wg[1::2].normal_(std=C**-0.5, generator=gen)
    ob = torch.full((C,), 0.25, device=x.device)
    gb = torch.zeros_like(ob)
    gb[1::2] = 0.25
    fold = _fold(wo, wg, ob, gb)
    expected = (ob * torch.sigmoid(gb)).to(x.dtype).expand_as(x)
    lengths = None
    if residual:
        lengths = (torch.arange(B * N, device=x.device, dtype=torch.int32) % (N + 1)).view(B, N)
        valid = torch.arange(N, device=x.device) < lengths[:, :, None]
        x.masked_fill_(~valid[..., None], torch.nan)
        prod.masked_fill_(~valid[:, None], torch.nan)
        expected = torch.where(valid[..., None], expected, 0.0)

    op = k3.get_trimul_kf_k3_op(x.dtype, C, D, residual)
    assert op is not None
    out = torch.full_like(x, torch.nan)
    assert op(prod, x, fold, None, _EPS, residual=residual, actual_seqlen=lengths, out=out) is out
    # The even channels are (.25 + 0) * sigmoid(0) = .125 exactly; compare zero's sign too.
    torch.testing.assert_close(out.view(torch.int16), expected.contiguous().view(torch.int16), rtol=0, atol=0)


def test_underflowed_variance_is_not_a_constant_row() -> None:
    """Distinct tiny BF16 inputs can have a zero FP32 sum of squares and still project to a finite signal."""
    C = D = 128
    N = 8
    kw = {"device": "cuda", "dtype": torch.bfloat16}
    prod = torch.zeros((1, D, N, N), **kw)
    prod[:, 1] = 2.0**-90
    x = torch.zeros((1, N, N, C), **kw)
    wo = torch.zeros((C, D), **kw)
    wo[:, 1] = 2.0**90
    bias = torch.zeros(C, device=x.device)
    op = k3.get_trimul_kf_k3_op(x.dtype, C, D, residual=False)
    assert op is not None
    out = op(prod, x, _fold(wo, torch.zeros_like(wo), bias, bias), None, eps=1.0)
    torch.testing.assert_close(out, torch.full_like(out, (1.0 - 1.0 / D) * 0.5), atol=0, rtol=0)


@pytest.mark.parametrize("residual", [False, True], ids=["update", "residual"])
def test_dense_gate_cancels_fractional_ulp_mean(residual: bool) -> None:
    """A constant gate weight dots a zero-mean row to zero, even when the mean is not representable in FP32."""
    c, d, n = 384, 256, 8
    rows = torch.arange(n * n, device="cuda").view(1, n, n, 1)
    base = torch.where(rows % 2 == 0, 16, -64).bfloat16()
    x = base.expand(1, n, n, c).clone()
    # Step away from zero so adding the residual does not create a BF16 rounding tie at an exponent boundary.
    x.scatter_(-1, 1 + rows % (c - 1), base * (1 + 2**-7))
    prod = x.new_zeros((1, d, n, n))
    # A large row sum amplifies rounding of mean(x) before centring. The value projection is identically 1.
    wg = x.new_full((c, c), 64)
    wg[1::2].neg_()
    bias = torch.ones(c, device=x.device)
    fold = _fold(x.new_zeros((c, d)), wg, bias, torch.zeros_like(bias))
    op = k3.get_trimul_kf_k3_op(x.dtype, c, d, residual)
    assert op is not None
    lengths = torch.arange(1, n + 1, device=x.device, dtype=torch.int32) if residual else None
    expected = torch.full_like(x, 0.5)
    if residual:
        expected = (x + expected).masked_fill((rows[..., 0] % n >= lengths[:, None])[..., None], 0)
    for eps in (1e-5, 1e-3):
        out = op(prod, x, fold, None, eps, residual=residual, actual_seqlen=lengths)
        torch.testing.assert_close(out, expected, atol=0, rtol=0)


@pytest.mark.parametrize(("C", "D"), _WIDTHS)
def test_rare_bf16_perturbations_preserve_variance(C: int, D: int) -> None:
    """Two BF16 neighbors of 1024 among hundreds of equal values stress both variance reductions."""
    B, N = 2, 24
    kw = {"device": "cuda", "dtype": torch.bfloat16}
    # Vary the shift between adjacent rows; on half the rows the first channel itself is an outlier.
    rows = torch.arange(B * N * N, device="cuda").view(B, N, N)
    sign = torch.where(rows % 3 == 0, -1, 1)

    def activations(width: int, swap: bool) -> torch.Tensor:
        a = torch.full((B, N, N, width), 1024.0, **kw)
        a[..., 0] = torch.where(rows % 2 == int(swap), 1024.0, 1032.0)
        a[..., -2] = torch.where(rows % 2 == int(swap), 1032.0, 1024.0)
        a[..., -1] = 1020.0
        return a * sign[..., None]

    p = activations(D, False)
    x = activations(C, True)
    prod = p.movedim(-1, 1).contiguous()
    wo = torch.zeros((C, D), **kw)
    wg = torch.zeros((C, C), **kw)
    # Even output channels expose P's normalization alone. Odd channels expose X's gate alone.
    # Vary projection rows across output tiles to catch loading the first CTA's weights for all groups.
    scale = (1 + torch.arange(C, device=x.device) // 32).float() / 64
    wo[::2, 0], wo[::2, -1] = scale[::2], -scale[::2]
    wg[1::2, -1], wg[1::2, 0] = scale[1::2], -scale[1::2]
    ob = torch.zeros(C, device=x.device)
    ob[1::2] = 1.0
    fold = _fold(wo, wg, ob, torch.zeros_like(ob))

    op = k3.get_trimul_kf_k3_op(x.dtype, C, D, residual=False)
    assert op is not None
    out = op(prod, x, fold, None, _EPS)
    p_norm = F.layer_norm(p.double(), (D,), eps=_EPS)
    x_norm = F.layer_norm(x.double(), (C,), eps=_EPS)
    expected = (F.linear(p_norm, wo.double(), ob.double()) * torch.sigmoid(F.linear(x_norm, wg.double()))).to(x.dtype)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


@pytest.mark.parametrize(("C", "D"), _WIDTHS)
def test_split_and_persistent_grids_agree(C: int, D: int) -> None:
    """A pair of single-tile samples is identical across output groups and persistent row-tile iterations."""
    N = 8  # One row tile per batch item, including a partial tile for the streaming variant.
    kw = {"device": "cuda", "dtype": torch.bfloat16, "generator": torch.Generator(device="cuda").manual_seed(C)}
    x = torch.randn((2, N, N, C), **kw)
    p = torch.randn((2, D, N, N), **kw)
    wo = torch.randn((C, D), **kw) / D**0.5
    wg = torch.randn((C, C), **kw) / C**0.5
    bias = torch.linspace(-0.5, 0.5, C, device=x.device)
    fold = _fold(wo, wg, bias, -bias)
    lengths = torch.arange(2 * N, device=x.device, dtype=torch.int32).view(2, N) % (N + 1)
    op = k3.get_trimul_kf_k3_op(x.dtype, C, D, residual=True)
    assert op is not None
    short = op(p, x, fold, None, _EPS, residual=True, actual_seqlen=lengths)
    # The resident variant can launch two CTAs per SM; exceed that even on the largest device.
    copies = torch.cuda.get_device_properties(x.device).multi_processor_count + 1
    long = op(
        p.repeat(copies, 1, 1, 1),
        x.repeat(copies, 1, 1, 1),
        fold,
        None,
        _EPS,
        residual=True,
        actual_seqlen=lengths.repeat(copies, 1),
    )
    torch.testing.assert_close(long.view(copies, *short.shape), short.expand(copies, *short.shape), rtol=0, atol=0)
