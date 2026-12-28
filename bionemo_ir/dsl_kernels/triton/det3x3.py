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

"""Fused Triton kernels for batched 3x3 determinants and post-SVD proper rotations.

Replaces the 14-kernel eager determinant chain and the ~20-kernel post-SVD
``(U * diag(1, 1, sign(det(U @ Vt)))) @ Vt`` assembly with single-launch
register-only kernels that read arbitrary (including cuSOLVER column-major)
3x3 strides directly without copying.
"""

from __future__ import annotations

import math
import threading

import torch
import triton
import triton.language as tl
from triton.runtime.jit import JITFunction

from bionemo_ir.dsl_kernels.triton_cache import TritonKernelCache

_BLOCK = 128
_DET_DTYPES = (torch.float32, torch.float64)


@triton.jit
def _det3x3_scalars(a00, a01, a02, a10, a11, a12, a20, a21, a22):
    return a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20) + a02 * (a10 * a21 - a11 * a20)


@triton.jit(do_not_specialize=["M", "rows", "stride_n", "stride_r", "stride_c"])
def _det3x3_kernel(M, O, rows, stride_n, stride_r, stride_c, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = row < rows
    base = row * stride_n
    r1 = stride_r
    r2 = 2 * stride_r
    c1 = stride_c
    c2 = 2 * stride_c
    a00 = tl.load(M + base, mask=valid, other=0.0)
    a01 = tl.load(M + base + c1, mask=valid, other=0.0)
    a02 = tl.load(M + base + c2, mask=valid, other=0.0)
    a10 = tl.load(M + base + r1, mask=valid, other=0.0)
    a11 = tl.load(M + base + r1 + c1, mask=valid, other=0.0)
    a12 = tl.load(M + base + r1 + c2, mask=valid, other=0.0)
    a20 = tl.load(M + base + r2, mask=valid, other=0.0)
    a21 = tl.load(M + base + r2 + c1, mask=valid, other=0.0)
    a22 = tl.load(M + base + r2 + c2, mask=valid, other=0.0)
    tl.store(O + row, _det3x3_scalars(a00, a01, a02, a10, a11, a12, a20, a21, a22), mask=valid)


@triton.jit(
    do_not_specialize=[
        "U",
        "VT",
        "rows",
        "u_stride_n",
        "u_stride_r",
        "u_stride_c",
        "vt_stride_n",
        "vt_stride_r",
        "vt_stride_c",
    ]
)
def _proper_rotation_from_svd_kernel(
    U,
    VT,
    O,
    rows,
    u_stride_n,
    u_stride_r,
    u_stride_c,
    vt_stride_n,
    vt_stride_r,
    vt_stride_c,
    BLOCK: tl.constexpr,
):
    """Compute ``(U * diag(1, 1, sign(det(U) * det(Vt)))) @ Vt`` in registers."""
    row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = row < rows

    ub = row * u_stride_n
    ur1, ur2 = u_stride_r, 2 * u_stride_r
    uc1, uc2 = u_stride_c, 2 * u_stride_c
    u00 = tl.load(U + ub, mask=valid, other=0.0)
    u01 = tl.load(U + ub + uc1, mask=valid, other=0.0)
    u02 = tl.load(U + ub + uc2, mask=valid, other=0.0)
    u10 = tl.load(U + ub + ur1, mask=valid, other=0.0)
    u11 = tl.load(U + ub + ur1 + uc1, mask=valid, other=0.0)
    u12 = tl.load(U + ub + ur1 + uc2, mask=valid, other=0.0)
    u20 = tl.load(U + ub + ur2, mask=valid, other=0.0)
    u21 = tl.load(U + ub + ur2 + uc1, mask=valid, other=0.0)
    u22 = tl.load(U + ub + ur2 + uc2, mask=valid, other=0.0)

    vb = row * vt_stride_n
    vr1, vr2 = vt_stride_r, 2 * vt_stride_r
    vc1, vc2 = vt_stride_c, 2 * vt_stride_c
    v00 = tl.load(VT + vb, mask=valid, other=0.0)
    v01 = tl.load(VT + vb + vc1, mask=valid, other=0.0)
    v02 = tl.load(VT + vb + vc2, mask=valid, other=0.0)
    v10 = tl.load(VT + vb + vr1, mask=valid, other=0.0)
    v11 = tl.load(VT + vb + vr1 + vc1, mask=valid, other=0.0)
    v12 = tl.load(VT + vb + vr1 + vc2, mask=valid, other=0.0)
    v20 = tl.load(VT + vb + vr2, mask=valid, other=0.0)
    v21 = tl.load(VT + vb + vr2 + vc1, mask=valid, other=0.0)
    v22 = tl.load(VT + vb + vr2 + vc2, mask=valid, other=0.0)

    d = _det3x3_scalars(u00, u01, u02, u10, u11, u12, u20, u21, u22) * _det3x3_scalars(
        v00, v01, v02, v10, v11, v12, v20, v21, v22
    )
    # Match torch.sign for positive, negative, zero, and NaN.
    sign = tl.where(d > 0.0, 1.0, tl.where(d < 0.0, -1.0, tl.where(d == 0.0, 0.0, d)))
    u02 = u02 * sign
    u12 = u12 * sign
    u22 = u22 * sign

    ob = row * 9
    tl.store(O + ob + 0, (u00 * v00 + u01 * v10) + u02 * v20, mask=valid)
    tl.store(O + ob + 1, (u00 * v01 + u01 * v11) + u02 * v21, mask=valid)
    tl.store(O + ob + 2, (u00 * v02 + u01 * v12) + u02 * v22, mask=valid)
    tl.store(O + ob + 3, (u10 * v00 + u11 * v10) + u12 * v20, mask=valid)
    tl.store(O + ob + 4, (u10 * v01 + u11 * v11) + u12 * v21, mask=valid)
    tl.store(O + ob + 5, (u10 * v02 + u11 * v12) + u12 * v22, mask=valid)
    tl.store(O + ob + 6, (u20 * v00 + u21 * v10) + u22 * v20, mask=valid)
    tl.store(O + ob + 7, (u20 * v01 + u21 * v11) + u22 * v21, mask=valid)
    tl.store(O + ob + 8, (u20 * v02 + u21 * v12) + u22 * v22, mask=valid)


class _Det3x3Kernel(TritonKernelCache):
    def __init__(self, dtype: torch.dtype) -> None:
        self.kernel = self.compile_for_dtypes(
            _det3x3_kernel,
            dtypes=[dtype],
            make_dummy_args=lambda dt: (
                torch.empty(9, device="cuda", dtype=dt),
                torch.empty(1, device="cuda", dtype=dt),
                2**63 - 1,
                2**63 - 1,
                2**63 - 1,
                2**63 - 1,
            ),
            grid=(0,),
            BLOCK=_BLOCK,
            enable_fp_fusion=False,
        )[dtype]


class _ProperRotationSvdKernel(TritonKernelCache):
    def __init__(self) -> None:
        self.kernel = self.compile_for_dtypes(
            _proper_rotation_from_svd_kernel,
            dtypes=[torch.float32],
            make_dummy_args=lambda dt: (
                torch.empty(9, device="cuda", dtype=dt),
                torch.empty(9, device="cuda", dtype=dt),
                torch.empty(9, device="cuda", dtype=dt),
                2**63 - 1,
                2**63 - 1,
                2**63 - 1,
                2**63 - 1,
                2**63 - 1,
                2**63 - 1,
                2**63 - 1,
            ),
            grid=(0,),
            BLOCK=_BLOCK,
            enable_fp_fusion=False,
        )[torch.float32]


_CACHE_LOCK = threading.Lock()
_DET_KERNELS: dict[tuple[int, torch.dtype], _Det3x3Kernel] = {}
_PROPER_ROT_KERNELS: dict[int, _ProperRotationSvdKernel] = {}


def _flatten_3x3(tensor: torch.Tensor) -> tuple[torch.Tensor, int, int, int, int]:
    """Return ``(tensor, n, stride_n, stride_r, stride_c)`` with zero copy whenever leading dims are linear."""
    batch_shape = tensor.shape[:-2]
    n = math.prod(batch_shape)
    if n <= 1:
        return tensor, n, 0, tensor.stride(-2), tensor.stride(-1)
    if tensor.ndim == 3:
        return tensor, n, tensor.stride(0), tensor.stride(1), tensor.stride(2)
    base_stride: int | None = None
    expected = 0
    for dim in range(tensor.ndim - 3, -1, -1):
        size = tensor.shape[dim]
        if size == 1:
            continue
        stride = tensor.stride(dim)
        if base_stride is None:
            base_stride = stride
            expected = stride * size
        elif stride == expected:
            expected *= size
        else:
            contig = tensor.contiguous()
            return contig, n, 9, 3, 1
    assert base_stride is not None
    return tensor, n, base_stride, tensor.stride(-2), tensor.stride(-1)


def det3x3(matrix: torch.Tensor) -> torch.Tensor | None:
    """Compute ``det(matrix)`` for CUDA FP32/FP64 ``[..., 3, 3]`` tensors in one Triton launch, else ``None``."""
    if (
        not matrix.is_cuda
        or matrix.ndim < 2
        or matrix.shape[-2:] != (3, 3)
        or matrix.dtype not in _DET_DTYPES
        or (torch.is_grad_enabled() and matrix.requires_grad)
        or torch.compiler.is_compiling()
        or matrix.is_neg()
    ):
        return None
    batch_shape = matrix.shape[:-2]
    output = torch.empty(batch_shape, device=matrix.device, dtype=matrix.dtype)
    rows = output.numel()
    if rows == 0:
        return output
    flat, rows, stride_n, stride_r, stride_c = _flatten_3x3(matrix)
    key = (matrix.device.index, matrix.dtype)
    with torch.cuda.device(matrix.device):
        cached = _DET_KERNELS.get(key)
        capturing = torch.cuda.is_current_stream_capturing()
        if cached is None:
            if capturing:
                return None
            with _CACHE_LOCK:
                cached = _DET_KERNELS.get(key)
                if cached is None:
                    cached = _Det3x3Kernel(matrix.dtype)
                    _DET_KERNELS[key] = cached
        kernel = cached.kernel
        if capturing and isinstance(kernel.compiled, JITFunction):
            return None
        grid = triton.cdiv(rows, _BLOCK)
        driver = kernel.driver
        if driver is not None:
            driver.launch_with((flat.data_ptr(), output.data_ptr(), rows, stride_n, stride_r, stride_c), grid)
        else:
            kernel.launch((grid,), flat, output, rows, stride_n, stride_r, stride_c, _BLOCK)
    return output


def proper_rotation_from_svd(left: torch.Tensor, right_t: torch.Tensor) -> torch.Tensor | None:
    """Assemble ``(left * diag(1, 1, sign(det(left @ right_t)))) @ right_t`` in one Triton launch, else ``None``."""
    if (
        not left.is_cuda
        or not right_t.is_cuda
        or left.device != right_t.device
        or left.dtype != torch.float32
        or right_t.dtype != torch.float32
        or left.ndim < 2
        or left.shape != right_t.shape
        or left.shape[-2:] != (3, 3)
        or (torch.is_grad_enabled() and (left.requires_grad or right_t.requires_grad))
        or torch.compiler.is_compiling()
        or left.is_neg()
        or right_t.is_neg()
    ):
        return None
    output = torch.empty(left.shape, device=left.device, dtype=torch.float32)
    rows = output.numel() // 9
    if rows == 0:
        return output
    u_flat, rows, u_sn, u_sr, u_sc = _flatten_3x3(left)
    vt_flat, _, vt_sn, vt_sr, vt_sc = _flatten_3x3(right_t)
    dev_idx = left.device.index
    with torch.cuda.device(left.device):
        cached = _PROPER_ROT_KERNELS.get(dev_idx)
        capturing = torch.cuda.is_current_stream_capturing()
        if cached is None:
            if capturing:
                return None
            with _CACHE_LOCK:
                cached = _PROPER_ROT_KERNELS.get(dev_idx)
                if cached is None:
                    cached = _ProperRotationSvdKernel()
                    _PROPER_ROT_KERNELS[dev_idx] = cached
        kernel = cached.kernel
        if capturing and isinstance(kernel.compiled, JITFunction):
            return None
        grid = triton.cdiv(rows, _BLOCK)
        driver = kernel.driver
        if driver is not None:
            driver.launch_with(
                (
                    u_flat.data_ptr(),
                    vt_flat.data_ptr(),
                    output.data_ptr(),
                    rows,
                    u_sn,
                    u_sr,
                    u_sc,
                    vt_sn,
                    vt_sr,
                    vt_sc,
                ),
                grid,
            )
        else:
            kernel.launch(
                (grid,),
                u_flat,
                vt_flat,
                output,
                rows,
                u_sn,
                u_sr,
                u_sc,
                vt_sn,
                vt_sr,
                vt_sc,
                _BLOCK,
            )
    return output
