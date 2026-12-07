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
"""SM120 native triangle-attention parity, CUDA graph replay, config validation, and numerical edge cases."""

from __future__ import annotations

import functools
import math
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from tests._torch import SM_VERSION, source_module_available

_SOURCE = "bionemo_ir._torch.attention_backend.triangle_attention._source"

_SM120_BUCKETS = {
    16: (384, 512),
    32: (1024, 1536),
    64: (128, 224),
    128: (512, 768),
}


def _require_sm120_source() -> None:
    if SM_VERSION != 120:
        pytest.skip("requires SM120")
    if not source_module_available(_SOURCE):
        pytest.skip("requires triangle-attention CuTeDSL sources")


@functools.lru_cache(maxsize=64)
def _compile_sm120_bucket(head_dim: int, bucket: int, dtype: torch.dtype, packed: bool) -> Any:
    """Compile and cache one SM120 triangle-attention kernel directly from CuTeDSL sources."""
    cutlass = pytest.importorskip("cutlass")
    import cutlass.cute as cute

    from bionemo_ir._torch.attention_backend.triangle_attention import _config, _source

    ct_dtype = cutlass.BFloat16 if dtype == torch.bfloat16 else cutlass.Float16
    cfg = _config.get_kernel_config(120, head_dim, bucket)
    assert cfg.arch == "sm120"
    assert cfg.can_implement(ct_dtype, head_dim)
    kernel = cfg.kernel_factory(head_dim)
    return _source.compile_triangle_attention_source(
        lambda op, *args: cute.compile(op, *args, options="--enable-tvm-ffi"),
        kernel,
        cfg.arch,
        head_dim,
        packed,
        ct_dtype,
        8,
        head_dim**-0.5,
        1,
    )


# --- config & invariant validation (CPU-safe when sources are present) ---------------------------------------------


def test_sm120_can_implement_validates_tile_and_tuning_invariants() -> None:
    """``can_implement`` rejects non-positive tile dims and stays aligned with ``__init__`` validation."""
    if not source_module_available(_SOURCE):
        pytest.skip("requires triangle-attention CuTeDSL sources")
    cutlass = pytest.importorskip("cutlass")

    from bionemo_ir._torch.attention_backend.triangle_attention import _config, _source

    kernel_cls = type(_config.get_kernel_config(120, 64, 128).kernel_factory(64))

    assert kernel_cls.can_implement(cutlass.BFloat16, 64, 64, 64, 128)
    assert kernel_cls.can_implement(cutlass.Float16, 64, 64, 64, 128)

    # Non-positive tile sizes must be rejected.
    assert not kernel_cls.can_implement(cutlass.BFloat16, 64, 0, 64, 128)
    assert not kernel_cls.can_implement(cutlass.BFloat16, 64, -64, 64, 128)
    assert not kernel_cls.can_implement(cutlass.BFloat16, 64, 64, 0, 128)
    assert not kernel_cls.can_implement(cutlass.BFloat16, 64, 64, -64, 128)

    # Tuning options rejected by __init__ must also be rejected by can_implement and _build_sm120_config.
    invalid_kwargs: list[dict[str, Any]] = [
        {"row_schedule": "bogus"},
        {"v_stages": 3},
        {"frag_ring_slots": 1},
        {"frag_ring_slots": -1},
        {"l2_swizzle_group": 0},
    ]
    for kwargs in invalid_kwargs:
        assert not kernel_cls.can_implement(cutlass.BFloat16, 64, 64, 64, 128, **kwargs)
        cfg = _source._build_sm120_config(kernel_cls, **kwargs)
        assert not cfg.can_implement(cutlass.BFloat16, 64)
        with pytest.raises(ValueError):
            cfg.kernel_factory(64)

    # Every shipped SM120 bucket config must pass both can_implement and kernel_factory construction.
    for head_dim, buckets in _SM120_BUCKETS.items():
        for bucket in buckets:
            cfg = _config.get_kernel_config(120, head_dim, bucket)
            assert cfg.arch == "sm120"
            for ct_dtype in (cutlass.BFloat16, cutlass.Float16):
                assert cfg.can_implement(ct_dtype, head_dim)
            kernel = cfg.kernel_factory(head_dim)
            assert isinstance(kernel, kernel_cls)


# --- SM120 GPU parity, CUDA graph replay, and extreme numerical edge cases -----------------------------------------


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("with_lse", [True, False], ids=["lse", "null_lse"])
@pytest.mark.parametrize(
    ("head_dim", "bucket", "heads", "tokens", "logical_dim"),
    [
        (16, 384, 4, 65, 16),
        (16, 512, 4, 137, 12),
        (32, 1024, 3, 63, 32),
        (32, 1536, 4, 193, 24),
        (64, 128, 2, 129, 64),
        (64, 224, 4, 257, 48),
        (128, 512, 2, 129, 128),
        (128, 768, 3, 193, 128),
    ],
)
def test_sm120_triangle_attention_parity_and_graph(
    dtype: torch.dtype,
    packed: bool,
    with_lse: bool,
    head_dim: int,
    bucket: int,
    heads: int,
    tokens: int,
    logical_dim: int,
) -> None:
    """Verify every SM120 tuned bucket against FP32 reference across dtypes, packing, LSE, and CUDA graphs."""
    _require_sm120_source()

    torch.manual_seed(tokens + heads + head_dim)
    batch = 2
    i_dim = 5
    rows = batch * i_dim
    if packed:
        projection = torch.randn(rows, tokens, 3 * heads * head_dim, device="cuda", dtype=dtype)
        q, k, v = (x.view(rows, tokens, heads, head_dim) for x in projection.chunk(3, dim=-1))
    else:
        q, k, v = (torch.randn(rows, tokens, heads, head_dim, device="cuda", dtype=dtype) for _ in range(3))
    for tensor in (q, k, v):
        tensor[..., logical_dim:] = 0
    bias = torch.randn(batch, heads, tokens, tokens, device="cuda", dtype=dtype)
    padded_bias = F.pad(bias, (0, (-tokens) % 8))
    lengths = torch.tensor(
        [tokens, tokens - 1, min(tokens, 64), 1, 0, tokens, 31, 0, min(tokens, 65), tokens],
        device="cuda",
        dtype=torch.int32,
    )
    output = torch.empty_like(q)
    lse = (
        torch.empty(rows, tokens, heads, 1, device="cuda", dtype=torch.float32)
        if with_lse
        else torch.empty((0, tokens, heads, 1), device="cuda", dtype=torch.float32)
    )
    executable = _compile_sm120_bucket(head_dim, bucket, dtype, packed)
    scale = logical_dim**-0.5

    def run() -> None:
        executable(q, k, v, padded_bias, lengths, output, lse, scale * math.log2(math.e), scale, i_dim)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    output.fill_(float("nan"))
    if with_lse:
        lse.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()

    q_b = q.float().view(batch, i_dim, tokens, heads, head_dim)
    k_b = k.float().view(batch, i_dim, tokens, heads, head_dim)
    v_b = v.float().view(batch, i_dim, tokens, heads, head_dim)
    scores = torch.einsum("biqhd,bikhd->bihqk", q_b, k_b) * scale + bias.float()[:, None]
    keys = torch.arange(tokens, device="cuda")
    len_b = lengths.view(batch, i_dim)
    scores.masked_fill_(keys[None, None, None, None, :] >= len_b[:, :, None, None, None], -torch.inf)
    expected = torch.einsum("bihqk,bikhd->biqhd", scores.softmax(dim=-1), v_b).reshape(rows, tokens, heads, head_dim)
    expected_lse = scores.logsumexp(dim=-1).permute(0, 1, 3, 2).reshape(rows, tokens, heads)

    live = lengths > 0
    torch.testing.assert_close(output[live].float(), expected[live], atol=3e-2, rtol=2e-2)
    assert output[~live].count_nonzero().item() == 0
    if with_lse:
        torch.testing.assert_close(lse[live, :, :, 0], expected_lse[live], atol=2e-3, rtol=1e-3)
        assert torch.isneginf(lse[~live]).all()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    ("case", "head_dim", "bucket", "batch", "i_dim", "heads", "tokens"),
    [
        ("near_overflow", 64, 224, 1, 5, 4, 128),
        ("subnormals", 32, 1024, 1, 5, 4, 128),
        ("extreme_neg_bias_1e4", 16, 512, 1, 5, 4, 128),
        ("extreme_neg_bias_inf", 16, 512, 1, 5, 4, 128),
        ("extreme_pos_bias", 64, 224, 1, 5, 4, 128),
        ("mixed_inf_finite_r1", 32, 1024, 1, 5, 4, 137),
        ("mixed_inf_finite_r2", 16, 512, 1, 5, 4, 137),
        ("upper_inf_finite_r1", 32, 1024, 1, 5, 4, 137),
        ("upper_inf_finite_r2", 16, 512, 1, 5, 4, 137),
        ("odd_i_r2_unmasked", 32, 1536, 2, 3, 4, 193),
        ("constant_rows", 64, 128, 1, 5, 4, 128),
        ("extreme_dynamic_range", 64, 224, 1, 5, 4, 137),
        ("d128_partial_n_tail", 128, 768, 1, 5, 3, 193),
        ("swizzle_gx1_gy1", 16, 384, 1, 1, 1, 64),
        ("swizzle_gy_lt_8", 64, 224, 1, 3, 2, 129),
        ("swizzle_gy_mod_8", 16, 384, 2, 13, 4, 137),
    ],
)
def test_sm120_extreme_numerical_ranges_and_edge_grids(
    dtype: torch.dtype,
    case: str,
    head_dim: int,
    bucket: int,
    batch: int,
    i_dim: int,
    heads: int,
    tokens: int,
) -> None:
    """Verify NaN-free accuracy across extreme numerical ranges, partial tails, and swizzle edge grids."""
    _require_sm120_source()

    torch.manual_seed(1234 + tokens + head_dim)
    rows = batch * i_dim
    q = torch.randn(rows, tokens, heads, head_dim, device="cuda", dtype=dtype)
    k = torch.randn(rows, tokens, heads, head_dim, device="cuda", dtype=dtype)
    v = torch.randn(rows, tokens, heads, head_dim, device="cuda", dtype=dtype)
    bias = torch.randn(batch, heads, tokens, tokens, device="cuda", dtype=dtype)
    lengths = torch.full((rows,), tokens, device="cuda", dtype=torch.int32)

    if case == "near_overflow":
        # Keep Q*K/sqrt(D) in FP32-safe range while pushing V & inputs near half-precision upper range.
        q = (torch.randn_like(q.float()) * (50.0 if dtype == torch.float16 else 100.0)).to(dtype)
        k = (torch.randn_like(k.float()) * (50.0 if dtype == torch.float16 else 100.0)).to(dtype)
        v = (torch.randn_like(v.float()) * (200.0 if dtype == torch.float16 else 1000.0)).to(dtype)
    elif case == "subnormals":
        tiny = 6e-8 if dtype == torch.float16 else 1e-38
        q = (torch.randn_like(q.float()) * tiny).to(dtype)
        k = (torch.randn_like(k.float()) * tiny).to(dtype)
        v = (torch.randn_like(v.float()) * tiny).to(dtype)
        bias = (torch.randn_like(bias.float()) * tiny).to(dtype)
    elif case == "extreme_neg_bias_1e4":
        bias = torch.full_like(bias, -1e4)
    elif case == "extreme_neg_bias_inf":
        bias = torch.full_like(bias, float("-inf"))
    elif case == "extreme_pos_bias":
        bias = torch.full_like(bias, 1e4)
    elif case in ("mixed_inf_finite_r1", "mixed_inf_finite_r2"):
        bias[..., : tokens // 2] = float("-inf")
        lengths[0] = tokens // 2
        if rows > 1:
            lengths[1] = 0
    elif case in ("upper_inf_finite_r1", "upper_inf_finite_r2"):
        # Upper half -inf makes the backward loop's first (highest-index) tile all -inf,
        # followed by finite interior tiles — exercises guard_neg_inf across tile transitions.
        bias[..., tokens // 2 :] = float("-inf")
        lengths[0] = tokens
        if rows > 1:
            lengths[1] = 0
    elif case == "odd_i_r2_unmasked":
        # Trailing odd-I CTA (i=2 live, i=3 OOB) takes the mask-free interior loop for full tiles.
        lengths = torch.tensor([tokens, tokens, tokens, tokens, 65, tokens][:rows], device="cuda", dtype=torch.int32)
    elif case == "constant_rows":
        q.fill_(1.0)
        k.fill_(1.0)
        bias.fill_(0.5)
    elif case == "extreme_dynamic_range":
        bias = (
            torch.linspace(-1e4, 1e3, tokens, device="cuda", dtype=dtype)
            .view(1, 1, 1, tokens)
            .expand_as(bias)
            .contiguous()
        )
    elif case == "d128_partial_n_tail":
        lengths = torch.tensor([0, 1, 65, 128, tokens][:rows], device="cuda", dtype=torch.int32)
    elif case.startswith("swizzle_"):
        lengths = torch.tensor(
            [tokens if r % 3 != 0 else max(0, tokens - 7 * r) for r in range(rows)],
            device="cuda",
            dtype=torch.int32,
        )

    padded_bias = F.pad(bias, (0, (-tokens) % 8))
    output = torch.empty_like(q)
    lse = torch.empty(rows, tokens, heads, 1, device="cuda", dtype=torch.float32)
    scale = head_dim**-0.5

    exe = _compile_sm120_bucket(head_dim, bucket, dtype, False)
    exe(q, k, v, padded_bias, lengths, output, lse, scale * math.log2(math.e), scale, i_dim)
    torch.cuda.synchronize()

    assert not torch.isnan(output).any(), f"{case} ({dtype}): NaN in output"
    assert not torch.isnan(lse).any(), f"{case} ({dtype}): NaN in lse"

    qf = q.float().view(batch, i_dim, tokens, heads, head_dim).transpose(2, 3)
    kf = k.float().view(batch, i_dim, tokens, heads, head_dim).transpose(2, 3)
    vf = v.float().view(batch, i_dim, tokens, heads, head_dim).transpose(2, 3)
    scores = (qf @ kf.transpose(-1, -2)) * scale + bias.float()[:, None]
    key_idx = torch.arange(tokens, device="cuda")
    scores = scores.masked_fill(key_idx >= lengths.view(batch, i_dim, 1, 1, 1), float("-inf"))
    all_neg_inf = torch.isneginf(scores).all(dim=-1, keepdim=True)
    probs = torch.where(all_neg_inf, torch.zeros_like(scores), torch.softmax(scores, dim=-1))
    expected = (probs @ vf).transpose(2, 3).reshape_as(output)

    if case == "near_overflow":
        torch.testing.assert_close(output.float(), expected, atol=5.0, rtol=3e-2)
    elif case == "subnormals":
        torch.testing.assert_close(output.float(), expected, atol=1e-5, rtol=2e-2)
    else:
        torch.testing.assert_close(output.float(), expected, atol=3e-2, rtol=2e-2)
