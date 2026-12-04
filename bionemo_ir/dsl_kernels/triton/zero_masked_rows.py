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
"""Zero invalid rows without reading or rewriting valid output values."""

import torch
import triton
import triton.language as tl


@triton.jit
def _zero_masked_rows_kernel(
    output,
    mask,
    M: tl.constexpr,
    N: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    CHANNEL_STRIDE: tl.constexpr,
    INT64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    block = tl.program_id(0)
    if INT64:
        block = block.to(tl.int64)
    index = block * BLOCK + tl.arange(0, BLOCK)
    if ROW_STRIDE == 1:
        row, channel = index % M, index // M
    else:
        row, channel = index // N, index % N
    valid = tl.load(mask + row, mask=index < M * N, other=1)
    tl.store(output + row * ROW_STRIDE + channel * CHANNEL_STRIDE, 0, mask=(index < M * N) & (valid == 0))


def zero_masked_rows_(output: torch.Tensor, mask: torch.Tensor) -> None:
    """Set invalid rows of a CUDA matrix to zero in place, including NaNs.

    Args:
        output: Writable ``[rows, channels]`` matrix; either axis may be contiguous.
        mask: Binary mask with one element per row, on the same device.
    """
    if output.ndim != 2 or mask.numel() != output.shape[0] or mask.device != output.device or not output.is_cuda:
        raise ValueError("Expected a CUDA matrix and a same-device mask with one element per row")
    if not output.numel():
        return
    rows, channels = output.shape
    row_stride, channel_stride = output.stride()
    max_offset = (rows - 1) * row_stride + (channels - 1) * channel_stride
    _zero_masked_rows_kernel[(triton.cdiv(output.numel(), 1024),)](
        output,
        mask.contiguous(),
        rows,
        channels,
        row_stride,
        channel_stride,
        max(max_offset, output.numel()) >= 2**31,
        1024,
    )


def clear_masked_gemm_rows(output: torch.Tensor, mask: torch.Tensor | None, transpose_out: bool) -> torch.Tensor:
    """Select +0 for zero-weight rows without changing any nonzero-weight row.

    ``output`` is a fresh contiguous GEMM result; channels come first for a transposed output and last otherwise.
    A backend that multiplies by the mask has already applied fractional weights, but can leave a masked NaN.
    """
    if mask is None:
        return output
    if output.requires_grad:
        rows = output.shape[1:] if transpose_out else output.shape[:-1]
        return output.masked_fill((mask == 0).reshape(rows).unsqueeze(0 if transpose_out else -1), 0)
    # In inference, write only invalid positions and avoid allocating a second pair tensor.
    count = mask.numel()
    matrix = output.view(output.shape[0], count).T if transpose_out else output.view(count, output.shape[-1])
    zero_masked_rows_(matrix, mask)
    return output
