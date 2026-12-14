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

"""Unit tests for fused transition conditioning builder and Linear narrow flatten."""

import pytest
import torch
import torch.nn.functional as F

from bionemo_ir._torch.layers.linear import Linear
from bionemo_ir.dsl_kernels.triton.fused_token_cond import (
    _cached_builder,
    build_transition_cond,
    prepare_transition_cond_builder,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("dim", [128, 384, 768])
@pytest.mark.parametrize(("n_layers", "n_rows"), [(1, 17), (4, 128), (2, 0)])
def test_build_transition_cond_matches_eager(dtype: torch.dtype, dim: int, n_layers: int, n_rows: int) -> None:
    """``build_transition_cond`` packs [sigmoid(scale), shift, sigmoid(gate)] identically to eager."""
    torch.manual_seed(42)
    device = torch.device("cuda")
    prepare_transition_cond_builder(dtype, dim, device)

    adaln = torch.randn(n_rows, 4 * n_layers * dim, device=device, dtype=dtype)
    gates = torch.randn(n_rows, 2 * n_layers * dim, device=device, dtype=dtype)

    actual = build_transition_cond(adaln, gates, n_layers, dim)
    assert actual.shape == (n_layers, n_rows, 3 * dim)
    assert actual.is_contiguous()

    expected_layers = []
    for i in range(n_layers):
        t_scale = adaln[:, (4 * i + 2) * dim : (4 * i + 3) * dim]
        t_shift = adaln[:, (4 * i + 3) * dim : (4 * i + 4) * dim]
        t_gate = gates[:, (n_layers + i) * dim : (n_layers + i + 1) * dim]
        expected_layers.append(
            torch.cat([torch.sigmoid(t_scale.float()).to(dtype), t_shift, torch.sigmoid(t_gate.float()).to(dtype)], -1)
        )
    expected = torch.stack(expected_layers, dim=0)
    torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-3)


def test_linear_apply_linear_narrow_contiguous_and_non_contiguous() -> None:
    """``Linear.apply_linear`` matches ``F.linear`` on narrowed contiguous and non-contiguous views."""
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    linear = Linear(32, 48, bias=False, dtype=torch.float32, skip_create_weights=True)
    linear.weight = torch.nn.Parameter(torch.randn(48, 32, device=device, dtype=torch.float32), requires_grad=False)
    linear.register_parameter("bias", None)

    # Contiguous narrowed view with outer stride > numel / shape[0] (triggers 2D flatten path).
    full = torch.randn(1, 1, 16, 32, device=device)
    narrow_contig = full.narrow(2, 0, 8)
    assert narrow_contig.is_contiguous()
    assert narrow_contig.stride(0) * narrow_contig.shape[0] != narrow_contig.numel()
    torch.testing.assert_close(linear(narrow_contig), F.linear(narrow_contig, linear.weight))

    # Non-contiguous narrowed view (stays on standard F.linear path without error).
    narrow_noncontig = torch.randn(2, 16, 32, device=device).narrow(1, 0, 8)
    assert not narrow_noncontig.is_contiguous()
    torch.testing.assert_close(linear(narrow_noncontig), F.linear(narrow_noncontig, linear.weight))

    # Zero-width input (numel == 0, stride(0) * shape[0] != 0) stays on standard F.linear path.
    empty_linear = Linear(0, 48, bias=False, dtype=torch.float32, skip_create_weights=True)
    empty_linear.weight = torch.nn.Parameter(
        torch.empty(48, 0, device=device, dtype=torch.float32), requires_grad=False
    )
    empty_linear.register_parameter("bias", None)
    zero_width = torch.empty(1, 1, 0, device=device, dtype=torch.float32)
    torch.testing.assert_close(empty_linear(zero_width), F.linear(zero_width, empty_linear.weight))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_prepare_transition_cond_builder_normalizes_implicit_cuda_index() -> None:
    """``prepare_transition_cond_builder`` with ``torch.device('cuda')`` warms the same entry ``build_transition_cond`` uses."""
    _cached_builder.cache_clear()
    prepare_transition_cond_builder(torch.bfloat16, 128, torch.device("cuda"))
    after_prepare = _cached_builder.cache_info()
    assert after_prepare.misses == 1

    adaln = torch.randn(4, 4 * 128, device="cuda", dtype=torch.bfloat16)
    gates = torch.randn(4, 2 * 128, device="cuda", dtype=torch.bfloat16)
    build_transition_cond(adaln, gates, n_layers=1, dim=128)
    after_build = _cached_builder.cache_info()
    assert after_build.misses == 1
    assert after_build.hits == 1
