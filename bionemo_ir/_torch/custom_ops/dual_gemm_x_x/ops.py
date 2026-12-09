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
"""Dual-GEMM ``x_x`` public operator selection."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F

from bionemo_ir.dsl_kernels.triton.zero_masked_rows import clear_masked_gemm_rows
from bionemo_ir.utils import get_sm_version

from ._config import _has_direct_config_for_gate, get_min_rows
from .cutedsl import DualGemmXxCuTe, ships

_GATES = ("sigmoid", "silu")
_CUTE_SMS = (80, 86, 89, 90, 100, 103, 107, 120)
_CUEQUIV_FALLBACK_SHAPES = {(128, 128), (256, 128)}


def _invoke_vanilla_dual_gemm_x_x(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    bias1: torch.Tensor | None = None,
    bias2: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    transpose_out: bool = False,
    actual_seqlen: torch.Tensor | None = None,
    gate: str = "sigmoid",
) -> torch.Tensor:
    """Run the unfused PyTorch fallback."""
    del actual_seqlen
    if gate not in _GATES:
        raise ValueError(f"Unsupported dual_gemm x_x gate {gate!r}; expected one of {_GATES}")
    gate_fn = torch.sigmoid if gate == "sigmoid" else F.silu
    result = gate_fn(F.linear(x, w1, bias1)) * F.linear(x, w2, bias2)
    if mask is not None:
        weight = mask.unsqueeze(-1)
        # A padded NaN must not reach the contraction. Keep nonbinary mask weights for other callers.
        result = (
            torch.where(weight, result, 0)
            if weight.dtype == torch.bool
            else (result * weight).masked_fill_(weight == 0, 0)
        )
    if transpose_out:
        result = result.moveaxis(-1, 0)
    return result.contiguous()


def _invoke_cuequiv_dual_gemm_x_x(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    bias1: torch.Tensor | None = None,
    bias2: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    transpose_out: bool = False,
    actual_seqlen: torch.Tensor | None = None,
    gate: str = "sigmoid",
) -> torch.Tensor:
    """Run the cuEquivariance fused fallback."""
    from cuequivariance_ops_torch.gated_gemm_torch import fused_sigmoid_gated_dual_gemm

    del actual_seqlen
    if gate != "sigmoid":
        raise ValueError(f"cuEquivariance fuses only the sigmoid gate; {gate!r} needs the CuTe or torch backend")
    result = fused_sigmoid_gated_dual_gemm(
        x,
        w1,
        w2,
        mask,
        transpose_out=transpose_out,
        b1=bias1,
        b2=bias2,
        precision=-1,
    )
    return clear_masked_gemm_rows(result, mask, transpose_out)


_DUAL_GEMM_XX_CUTE: DualGemmXxCuTe | None = None


def _get_cute_dual_gemm_x_x() -> DualGemmXxCuTe:
    """Return a CuTe backend configured for the current GPU's architecture."""
    global _DUAL_GEMM_XX_CUTE
    backend = _DUAL_GEMM_XX_CUTE
    if backend is None or backend._sm_version != get_sm_version():
        backend = _DUAL_GEMM_XX_CUTE = DualGemmXxCuTe()
    return backend


def _invoke_cute_dual_gemm_x_x(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    bias1: torch.Tensor | None = None,
    bias2: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    transpose_out: bool = False,
    actual_seqlen: torch.Tensor | None = None,
    gate: str = "sigmoid",
) -> torch.Tensor:
    """Run the source-or-CUBIN CuTe backend."""
    if x.get_device() == torch.cuda.current_device():
        return _get_cute_dual_gemm_x_x()(
            x,
            w1,
            w2,
            bias0=bias1,
            bias1=bias2,
            mask=mask,
            transpose_out=transpose_out,
            actual_seqlen=actual_seqlen,
            gate=gate,
        )
    with torch.cuda.device(x.device):
        return _get_cute_dual_gemm_x_x()(
            x,
            w1,
            w2,
            bias0=bias1,
            bias1=bias2,
            mask=mask,
            transpose_out=transpose_out,
            actual_seqlen=actual_seqlen,
            gate=gate,
        )


def get_dual_gemm_x_x_op(
    dtype: torch.dtype,
    transpose_out: bool = False,
    N: int = 128,
    K: int = 128,
    pair_mask_left_aligned: bool = True,
    gate: str = "sigmoid",
) -> Callable:
    """Return the best backend for one dtype, shape, and device.

    ``gate`` selects the epilogue activation. Every backend here accepts it,
    but only the CuTe kernels and the torch fallback implement ``"silu"``, so
    a silu request never routes to cuEquivariance. A source-free build takes
    CuTe only where it packages an image for the shape.
    """
    if gate not in _GATES:
        raise ValueError(f"Unsupported dual_gemm x_x gate {gate!r}; expected one of {_GATES}")
    if dtype not in (torch.float16, torch.bfloat16):
        return _invoke_vanilla_dual_gemm_x_x
    sm = get_sm_version()
    has_cute_config = (
        sm in _CUTE_SMS and _has_direct_config_for_gate(sm, K, N, gate) and ships(sm, dtype, K, N, transpose_out, gate)
    )
    if has_cute_config:
        return _invoke_cute_dual_gemm_x_x if pair_mask_left_aligned else _invoke_cute_dual_gemm_x_x_masked
    if gate != "sigmoid":
        return _invoke_vanilla_dual_gemm_x_x
    if (N, K) in _CUEQUIV_FALLBACK_SHAPES:
        return _invoke_cuequiv_dual_gemm_x_x
    return _invoke_vanilla_dual_gemm_x_x


def _invoke_cute_dual_gemm_x_x_masked(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    bias1: torch.Tensor | None = None,
    bias2: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    transpose_out: bool = False,
    actual_seqlen: torch.Tensor | None = None,
    gate: str = "sigmoid",
) -> torch.Tensor:
    """Project every position, then zero rows selected by an arbitrary mask."""
    del actual_seqlen
    output = _invoke_cute_dual_gemm_x_x(x, w1, w2, bias1, bias2, transpose_out=transpose_out, gate=gate)
    return clear_masked_gemm_rows(output, mask, transpose_out)


def get_cute_dual_gemm_x_x_op(
    dtype: torch.dtype,
    *,
    N: int,
    K: int,
    gate: str,
) -> Callable | None:
    """Return the CuTe implementation only when this exact variant ships.

    Returns ``None`` instead of the generic two-GEMM fallback.
    """
    op = get_dual_gemm_x_x_op(dtype, N=N, K=K, gate=gate)
    return op if op is _invoke_cute_dual_gemm_x_x else None


def get_cute_dual_gemm_x_x_min_rows(*, N: int, K: int) -> int:
    """Rows below which this target's tuning prefers the caller's unfused path to the CuTe kernel.

    Pairs with :func:`get_cute_dual_gemm_x_x_op`: a caller that also has a
    separate projection and gate pass should take it for fewer rows, where the
    kernel's fixed cost dominates. Returns 0 when the target declares none.
    """
    sm = get_sm_version()
    return get_min_rows(sm, K, N) if sm in _CUTE_SMS else 0
