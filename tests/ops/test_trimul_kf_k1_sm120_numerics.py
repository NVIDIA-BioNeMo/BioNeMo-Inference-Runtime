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
"""SM120 K1: cancellation in LayerNorm and folded projections, NaN masks, and split output groups."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from bionemo_ir._torch.custom_ops import trimul_kf_k1 as k1

from .test_trimul_kf import _problem

pytestmark = pytest.mark.usefixtures("sm120_k1_backend")


def _op(c: int, d: int) -> k1.TrimulKFK1Op:
    op = k1.get_trimul_kf_k1_op(torch.bfloat16, c, d)
    assert op is not None
    return op


@pytest.mark.parametrize(("scale", "eps", "atol"), [(1.0, 1e-5, 4e-4), (1.0, 0.5, 4e-4), (2**-82, 1e-30, 2e-12)])
def test_one_ulp_variance_and_folded_mean(scale: float, eps: float, atol: float) -> None:
    """One BF16 ULP in one of 384 channels must survive both the variance and the projected mean."""
    b, n, c, d = 2, 8, 384, 256
    row = torch.arange(b * n * n, device="cuda").view(b, n, n, 1)
    # At the smallest scale squared deviations underflow in fp32, but the input is not constant.
    base = (torch.where(row % 3 == 0, -1024.0, 512.0) * scale).bfloat16()
    x = base.expand(b, n, n, c).clone()
    x.scatter_(-1, row * 47 % c, base * (1 + 2**-7))
    seqlen = torch.full((b, n), n, dtype=torch.int32, device="cuda")
    proj = torch.eye(c, device="cuda", dtype=x.dtype)[torch.arange(2 * d, device="cuda") % c]
    # One-hot projections expose individual inputs; the all-ones projection must retain only its bias.
    proj[d - 1].fill_(1)
    bias = torch.zeros_like(proj[:, 0])
    bias[d - 1] = 0.25
    fold = k1.fold_input_weights(torch.ones_like(x[0, 0, 0]), None, proj, torch.zeros_like(proj), bias)
    a, b_plane, _ = _op(c, d)(x, seqlen, fold, eps)
    centered = x.double() - x.double().mean(-1, keepdim=True)
    norm = centered * torch.rsqrt(centered.square().mean(-1, keepdim=True) + eps)
    expected = (0.5 * F.linear(norm, proj.double(), bias.double())).permute(0, 3, 1, 2)
    torch.testing.assert_close(torch.cat((a, b_plane), dim=1).float(), expected.float(), atol=atol, rtol=5e-3)


@pytest.mark.parametrize(("c", "d"), [(64, 64), (384, 256)])
def test_constant_bias_and_masked_nan(c: int, d: int) -> None:
    """A constant row yields just the bias. Masked NaNs become +0; a valid NaN still propagates."""
    n = 16
    x = torch.full((1, n, n, c), 1024.0, device="cuda", dtype=torch.bfloat16)
    seqlen = (3 * torch.arange(n, device="cuda", dtype=torch.int32) % (n + 1))[None]
    keep = torch.arange(n, device="cuda") < seqlen[..., None]
    x[~keep] = torch.nan
    x[0, 1, 0, 0] = torch.nan
    proj = torch.ones((2 * d, c), device="cuda", dtype=x.dtype)
    gen = torch.Generator(device="cuda").manual_seed(c)
    proj[1::2].normal_(std=c**-0.5, generator=gen)
    bias = torch.full_like(proj[:, 0], 0.25)
    fold = k1.fold_input_weights(torch.ones_like(proj[0]), None, proj, torch.zeros_like(proj), bias)
    a, b, _ = _op(c, d)(x, seqlen, fold, 1e-5)
    finite = keep.clone()
    finite[0, 1, 0] = False
    for plane in (a, b):
        values = plane.permute(0, 2, 3, 1)
        assert (values[finite] == 0.125).all()
        assert (values[~keep].view(torch.int16) == 0).all()
        assert values[0, 1, 0].isnan().all()


@pytest.mark.parametrize(
    ("b", "n", "c", "d", "eps"), [(2, 24, 128, 128, 0.1), (1, 120, 256, 256, 0.5), (1, 160, 384, 256, 1e-3)]
)
def test_random_fold_across_channel_splits(b: int, n: int, c: int, d: int, eps: float) -> None:
    """Cover full, partial and unsplit groups on 188 SMs, including tails in two batches."""
    p = _problem(b, n, c, True, "random", seed=n, D=d)
    gamma, beta = p["norm_in_weight"], p["norm_in_bias"]
    wp, wg, bp, bg = p["p_in_weight"], p["g_in_weight"], p["p_in_bias"], p["g_in_bias"]
    x, seqlen = p["x"], p["seqlen"]
    a, b_plane, _ = _op(c, d)(x, seqlen, k1.fold_input_weights(gamma, beta, wp, wg, bp, bg), eps)
    norm = F.layer_norm(x.float(), (c,), gamma.float(), beta.float(), eps)
    result = F.linear(norm, wp.float(), bp.float()) * torch.sigmoid(F.linear(norm, wg.float(), bg.float()))
    keep = torch.arange(n, device=x.device) < seqlen[..., None]
    expected = result.masked_fill(~keep[..., None], 0).permute(0, 3, 1, 2)
    torch.testing.assert_close(torch.cat((a, b_plane), dim=1).float(), expected, atol=0.025, rtol=0.01)
