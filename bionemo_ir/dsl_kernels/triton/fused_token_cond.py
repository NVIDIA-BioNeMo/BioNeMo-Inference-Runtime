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

"""Fused per-layer conditioning table builder for diffusion transformers.

Packs ``[sigmoid(transition_scale), transition_shift, sigmoid(transition_gate)]``
for all ``L`` layers in a single pass from the shared batched AdaLN and gate
projections into ``[L, N, 3 * D]`` contiguous memory.
"""

from __future__ import annotations

from functools import cache

import torch
import triton
import triton.language as tl

from bionemo_ir.dsl_kernels.triton_cache import CachedKernel, TritonKernelCache

_BLOCK_D = 256


@triton.jit(do_not_specialize=["n_rows", "n_layers"])
def _build_transition_cond_kernel(
    adaln_ptr,
    trans_gates_ptr,
    out_ptr,
    n_rows: tl.int64,
    n_layers: tl.int64,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_ln = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    layer = pid_ln // n_rows
    row = pid_ln % n_rows
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    # adaln: [n_rows, n_layers, 4, D] -> slots 2 (scale) and 3 (shift).
    base_a = (row * n_layers + layer) * (4 * D) + offs_d
    t_scale = tl.load(adaln_ptr + base_a + 2 * D, mask=mask_d, other=0.0).to(tl.float32)
    t_shift = tl.load(adaln_ptr + base_a + 3 * D, mask=mask_d, other=0.0)

    # trans_gates: [n_rows, n_layers, D] (row-strided by 2 * n_layers * D in the combined gates buffer).
    base_g = (row * (2 * n_layers) + n_layers + layer) * D + offs_d
    t_gate = tl.load(trans_gates_ptr + base_g, mask=mask_d, other=0.0).to(tl.float32)

    out_dtype = out_ptr.dtype.element_ty
    sc_sig = tl.sigmoid(t_scale).to(out_dtype)
    gt_sig = tl.sigmoid(t_gate).to(out_dtype)

    base_o = (layer * n_rows + row) * (3 * D) + offs_d
    tl.store(out_ptr + base_o, sc_sig, mask=mask_d)
    tl.store(out_ptr + base_o + D, t_shift, mask=mask_d)
    tl.store(out_ptr + base_o + 2 * D, gt_sig, mask=mask_d)


class _TransitionCondBuilder(TritonKernelCache):
    def __init__(self, dtype: torch.dtype, dim: int) -> None:
        self.kernel = self.compile_for_dtypes(
            _build_transition_cond_kernel,
            dtypes=[dtype],
            make_dummy_args=lambda dt: (
                torch.empty(16, device="cuda", dtype=dt),
                torch.empty(16, device="cuda", dtype=dt),
                torch.empty(16, device="cuda", dtype=dt),
                2,
                2,
            ),
            grid=(0,),
            D=dim,
            BLOCK_D=_BLOCK_D,
        )[dtype]


@cache
def _cached_builder(device: int, dtype: torch.dtype, dim: int) -> CachedKernel:
    with torch.cuda.device(device):
        return _TransitionCondBuilder(dtype, dim).kernel


def prepare_transition_cond_builder(dtype: torch.dtype, dim: int, device: torch.device) -> None:
    """Pre-compile the transition-cond builder outside CUDA graph capture."""
    if device.type == "cuda":
        device_index = torch.cuda.current_device() if device.index is None else device.index
        _cached_builder(device_index, dtype, dim)


def build_transition_cond(
    adaln: torch.Tensor,
    gates: torch.Tensor,
    n_layers: int,
    dim: int,
) -> torch.Tensor:
    """Build contiguous ``[n_layers, n_rows, 3 * dim]`` transition conditioning in one launch.

    Args:
        adaln: Contiguous ``[n_rows, 4 * n_layers * dim]`` projected AdaLN halves.
        gates: Contiguous ``[n_rows, 2 * n_layers * dim]`` projected attention then transition gates.
        n_layers: Number of transformer layers ``L``.
        dim: Feature width ``D``.
    """
    n_rows = adaln.shape[0]
    out = torch.empty((n_layers, n_rows, 3 * dim), device=adaln.device, dtype=adaln.dtype)
    if out.numel() == 0:
        return out
    grid = (n_layers * n_rows, triton.cdiv(dim, _BLOCK_D))
    with torch.cuda.device(adaln.device):
        kernel = _cached_builder(adaln.device.index, adaln.dtype, dim)
        driver = kernel.driver
        if driver is not None:
            driver.launch_with(
                (adaln.data_ptr(), gates.data_ptr(), out.data_ptr(), n_rows, n_layers),
                *grid,
            )
        else:
            kernel.launch(grid, adaln, gates, out, n_rows, n_layers, dim, _BLOCK_D)
    return out
