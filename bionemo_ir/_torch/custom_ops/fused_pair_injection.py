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
"""Fused sequence-to-pair injection with masking.

Replaces the pair-write sequence at the head of every RFProteína pair update::

    sum:       pair = pair + row.unsqueeze(1)
               pair.add_(column.unsqueeze(2))
               pair.mul_(mask)

    hadamard:  pair = pair + row.unsqueeze(1) * column.unsqueeze(2)
               pair.mul_(mask)

with a single Triton kernel. Valid finite values are bit-identical to the chain,
and invalid pairs become exact zero. Unsupported operands use the eager chain.

Usage sites:
    - ``PairUpdateBlock`` (single-to-pair injection)
"""

import torch
import torch.nn as nn

from bionemo_ir._torch.utils.tensor import tensors_overlap
from bionemo_ir.dsl_kernels.triton.fused_pair_injection import FusedPairInjection as _TritonPairInjection

#: Dtypes the Triton kernel pre-compiles for.
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


class PairInjection(nn.Module):
    """Write two per-token projections into a pair representation, then mask.

    Args:
        pair_dim: Pair feature width, ``C``.
        pair_write: ``"sum"`` adds ``row`` and ``column`` into the pair
            separately; ``"hadamard"`` adds their product.
        dtype: Compute dtype (default ``torch.bfloat16``).
    """

    def __init__(
        self,
        pair_dim: int,
        pair_write: str = "sum",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if pair_write not in ("sum", "hadamard"):
            raise ValueError(f"pair_write must be 'sum' or 'hadamard', got {pair_write!r}")
        self.pair_dim = pair_dim
        self.pair_write = pair_write
        self._fused_kernel: _TritonPairInjection | None = None
        try:
            self._fused_kernel = _TritonPairInjection(
                pair_dim=pair_dim,
                hadamard=pair_write == "hadamard",
                dtype=dtype,
            )
        except Exception:
            pass

    def forward(
        self,
        pair: torch.Tensor,
        row: torch.Tensor,
        column: torch.Tensor,
        mask: torch.Tensor,
        *,
        inplace: bool = False,
    ) -> torch.Tensor:
        """Inject ``row`` and ``column`` into ``pair`` and re-apply ``mask``.

        When ``inplace`` is False (the default), the result is always storage
        this call owns, on both the fused and eager paths, so a caller may
        accumulate later pair-sized residuals into it in place without mutating
        its own input. When ``inplace`` is True and gradients are disabled, the
        update writes back into ``pair`` when contiguous and no dtype promotion
        is required.

        Args:
            pair: ``[B, N, N, C]`` pair representation.
            row: ``[B, N, C]`` projection indexed by the second token axis.
            column: ``[B, N, C]`` projection indexed by the first token axis.
            mask: ``[B, N, N, 1]`` pair mask in the operand dtype, holding 0 or 1.
            inplace: Write directly into ``pair`` when gradients are disabled.

        Returns:
            ``[B, N, N, C]`` injected pair representation.
        """
        can_inplace = (
            inplace
            and not torch.is_grad_enabled()
            and not any(tensors_overlap(pair, operand) for operand in (row, column, mask))
        )
        fused_shapes_ok = (
            self._fused_kernel is not None
            and pair.ndim == 4
            and pair.shape[1] == pair.shape[2]
            and pair.shape[3] == getattr(self._fused_kernel, "pair_dim", self.pair_dim)
            and row.shape == (pair.shape[0], pair.shape[1], pair.shape[3])
            and column.shape == row.shape
            and mask.shape
            in ((pair.shape[0], pair.shape[1], pair.shape[1]), (pair.shape[0], pair.shape[1], pair.shape[1], 1))
        )
        use_fused = (
            fused_shapes_ok
            and not (torch.is_grad_enabled() and any(t.requires_grad for t in (pair, row, column)))
            and pair.device.type == "cuda"
            and pair.device == row.device == column.device == mask.device
            and pair.dtype in _SUPPORTED_DTYPES
            and pair.dtype == row.dtype == column.dtype == mask.dtype
        )
        if use_fused:
            contiguous_pair = pair if pair.is_contiguous() else pair.contiguous()
            out = pair if can_inplace and contiguous_pair is pair else None
            return self._fused_kernel(contiguous_pair, row, column, mask.contiguous(), output=out)

        row_b = row.unsqueeze(1)
        col_b = column.unsqueeze(2)
        try:
            full_shape = torch.broadcast_shapes(pair.shape, row_b.shape, col_b.shape, mask.shape)
        except RuntimeError:
            full_shape = None

        # The first add allocates when not in place, giving the caller owned storage.
        can_eager_inplace = (
            can_inplace
            and pair.is_contiguous()
            and full_shape == pair.shape
            and pair.dtype == torch.result_type(pair, row) == torch.result_type(pair, column)
        )
        if self.pair_write == "sum":
            injected = pair.add_(row_b) if can_eager_inplace else pair + row_b
            try:
                col_fits = torch.broadcast_shapes(injected.shape, col_b.shape) == injected.shape
            except RuntimeError:
                col_fits = False
            if not torch.is_grad_enabled() and col_fits and injected.dtype == torch.result_type(injected, column):
                injected.add_(col_b)
            else:
                injected = injected + col_b
        else:
            product = row_b * col_b
            injected = pair.add_(product) if can_eager_inplace else pair + product
        if not torch.is_grad_enabled() and full_shape == injected.shape:
            return injected.masked_fill_(~mask.bool(), 0)
        return injected.masked_fill(~mask.bool(), 0)
