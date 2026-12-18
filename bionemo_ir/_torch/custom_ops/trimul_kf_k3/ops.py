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
"""Variant selection, output weight fold and PyTorch reference for the SM90, SM100/SM103/SM107 and SM120 TriMul KF K3."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch._subclasses.fake_tensor import FakeTensor

from bionemo_ir._torch.utils.weight_centring import centre_rows
from bionemo_ir.utils import get_sm_version

from ..trimul_kf_k1.cutedsl import MAX_LAUNCH_ROWS, stats_rows
from ..trimul_kf_k1.ops import valid_row_lengths
from ._config import PITCHED_VARIANTS, TrimulKFK3Selection
from .cutedsl import TrimulKFK3CuTe

_SUPPORTED_DTYPE = torch.bfloat16
#: Token counts must keep every channel-major row 16-byte aligned for TMA.
TOKEN_ALIGN = 8
#: Output columns per column tile of the centred weights; their rows are permuted within each tile.
CENTRED_TILE = 128
#: Rounding passes of :func:`centre_rows_bf16`: each takes the row sum of the rounded weights an order of
#: magnitude closer to zero; eight leave under 1e-6 of the row's absolute sum.
_CENTRE_PASSES = 8
# One backend per SM version, so a process that drives GPUs of different SMs gets each its own configs.
_trimul_kf_k3_instances: dict[int, TrimulKFK3CuTe] = {}


def _bf16_neighbour(r: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """The bf16 value next to each entry of ``r``: towards +inf where ``up``, else towards -inf."""
    bits = r.view(torch.int16).to(torch.int32)
    # bf16 is sign-magnitude: one step of the magnitude bits moves away from zero
    away = torch.where(bits < 0, ~up, up)
    stepped = torch.where(away, bits + 1, bits - 1)
    zero = (bits & 0x7FFF) == 0
    stepped = torch.where(zero, torch.where(up, 1, -32767), stepped)
    return stepped.to(torch.int16).view(torch.bfloat16)


def centre_rows_bf16(w: torch.Tensor, passes: int = _CENTRE_PASSES) -> torch.Tensor:
    """Every row of ``w`` minus its mean, in bf16, rounded so the row still sums to about zero.

    ``a @ centred.T == (a - mean(a)) @ w.T`` for any row ``a``: a kernel multiplying by the centred rows
    needs no mean term of a LayerNorm in front. Rounding each entry to nearest leaves a row sum of about
    ``sqrt(K)`` rounding steps, which would multiply the input's mean; each pass moves entries one step
    against the remaining sum, the largest steps that fit in it first, never further than 1.5 steps from
    the exact value. The pass count is fixed: no data-dependent control flow, so a fold under graph
    capture records no host synchronization.

    For contiguous CUDA weights outside a capture, run the first call eagerly. When the shape recurs,
    replay the passes as one CUDA graph to avoid hundreds of small launches per layer. The graph runs
    the same kernels on the same values, so the result is bit-identical. Calls from several threads or
    streams take turns with the graph's buffers.
    """
    return centre_rows(w, passes, _centre_rows, capture_threshold=2)


def _centre_rows(w: torch.Tensor, passes: int) -> torch.Tensor:
    exact = w.double() - w.double().mean(-1, keepdim=True)
    r = exact.to(torch.bfloat16)
    for _ in range(passes):
        rd = r.double()
        rest = rd.sum(-1, keepdim=True)
        moved = _bf16_neighbour(r, (rest < 0).expand_as(r))
        md = moved.double()
        step = (md - rd).abs()
        # the moved entry's error in its own steps: 0.5 is as good as rounding to nearest; an entry is moved
        # only while it stays within 1.5 steps of its exact value
        cost = (md - exact).abs() / step.clamp_min(1e-300)
        fits = (step <= rest.abs()) & (cost <= 1.5)
        # the largest steps that fit first (like making change), the least costly among equal steps
        by_cost = torch.argsort(torch.where(fits, cost, torch.inf), dim=-1, stable=True)
        by_step = torch.argsort(torch.where(fits, -step, 0.0).gather(-1, by_cost), dim=-1, stable=True)
        order = by_cost.gather(-1, by_step)
        total = torch.where(fits, step, 0.0).gather(-1, order).cumsum(-1)
        take = (total <= rest.abs()) & fits.gather(-1, order)
        r = torch.where(torch.zeros_like(take).scatter(-1, order, take), moved, r)
    return r.contiguous()


def _centred_row_order(C: int, device: torch.device) -> torch.Tensor:
    """Row ``j`` of every 128-row tile of the centred weights is the folded row ``sig(j)`` of that tile.

    A WGMMA accumulator gives thread ``t`` of a warp columns ``8 v + 2 (t % 4) + e``; with this order its
    columns ``v = 4 Q + u`` are output columns ``32 Q + 8 (t % 4) + 2 u + e``: 8 consecutive ones per ``Q``,
    one 16-byte store.
    """
    j = torch.arange(CENTRED_TILE, device=device)
    v, t, e = j // 8, (j % 8) // 2, j % 2
    sig = 32 * (v // 4) + 8 * t + 2 * (v % 4) + e
    return (torch.arange(C // CENTRED_TILE, device=device)[:, None] * CENTRED_TILE + sig).reshape(-1)


@dataclass(frozen=True)
class TrimulKFOutputFold:
    """Both LayerNorms folded into K3's weights; see :func:`fold_output_weights`.

    Attributes:
        w_out: bf16 ``[C, D]`` output projection scaled by the output LayerNorm weight.
        w_gate: bf16 ``[C, C]`` gate projection scaled by the input LayerNorm weight.
        vec: fp32 ``[4C]``: for every output channel, the sum of its folded projection row, then
            ``W_out @ ln_out_bias + p_out_bias``, then the same two terms of the gate.
        e4m3_w_out: optional per-row E4M3 quantized ``w_out`` ``[C, D]`` for SM120 dynamic-scale E4M3 K3.
        e4m3_w_gate: optional per-row E4M3 quantized ``w_gate`` ``[C, C]`` for SM120 dynamic-scale E4M3 K3.
        e4m3_vec: optional fp32 ``[4C]`` holding ``(s_wo, out_shift, s_wg, gate_shift)`` for SM120 E4M3 K3.
        centred: ``(w_out, w_gate)`` for the :data:`~._config.CENTRED_VARIANTS`: every row centred by
            :func:`centre_rows_bf16`, rows reordered within each 128-row tile by :func:`_centred_row_order`;
            ``None`` unless ``C`` is a multiple of 128.
    """

    w_out: torch.Tensor
    w_gate: torch.Tensor
    vec: torch.Tensor
    e4m3_w_out: torch.Tensor | None = field(default=None, repr=False, compare=False)
    e4m3_w_gate: torch.Tensor | None = field(default=None, repr=False, compare=False)
    e4m3_vec: torch.Tensor | None = field(default=None, repr=False, compare=False)
    C: int = field(init=False)
    D: int = field(init=False)
    device: torch.device = field(init=False)
    centred: tuple[torch.Tensor, torch.Tensor] | None = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        C, D = self.w_out.shape
        if (
            self.w_gate.shape != (C, C)
            or self.vec.shape != (4 * C,)
            or self.vec.dtype != torch.float32
            or any(w.dtype != _SUPPORTED_DTYPE or not w.is_contiguous() for w in (self.w_out, self.w_gate))
            or not self.vec.is_contiguous()
            or any(t.device != self.w_out.device for t in (self.w_gate, self.vec))
        ):
            raise ValueError("TrimulKFOutputFold needs the contiguous bf16 folds and fp32 terms of fold_output_weights")
        e4m3_fields = (self.e4m3_w_out, self.e4m3_w_gate, self.e4m3_vec)
        if any(t is not None for t in e4m3_fields):
            if (
                any(t is None for t in e4m3_fields)
                or self.e4m3_w_out.shape != (C, D)
                or self.e4m3_w_gate.shape != (C, C)
                or self.e4m3_vec.shape != (4 * C,)
                or self.e4m3_w_out.dtype != torch.float8_e4m3fn
                or self.e4m3_w_gate.dtype != torch.float8_e4m3fn
                or self.e4m3_vec.dtype != torch.float32
                or any(not t.is_contiguous() or t.device != self.w_out.device for t in e4m3_fields)
            ):
                raise ValueError(
                    "TrimulKFOutputFold E4M3 weights must be contiguous matching tensors on w_out's device"
                )
        object.__setattr__(self, "C", C)
        object.__setattr__(self, "D", D)
        object.__setattr__(self, "device", self.w_out.device)
        centred = None
        if C % CENTRED_TILE == 0:
            order = _centred_row_order(C, self.w_out.device)
            centred = tuple(centre_rows_bf16(w)[order].contiguous() for w in (self.w_out, self.w_gate))
        object.__setattr__(self, "centred", centred)

    def weights(
        self, selection: TrimulKFK3Selection, *, e4m3: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(w_out, w_gate, vec)`` as ``selection``'s variant reads them.

        Args:
            selection: K3 variant selection determining whether centred BF16 weights are required.
            e4m3: Return the pre-quantized E4M3 weights and scale vector; requires a fold built with
                ``fold_output_weights(..., quantize_e4m3=True)``.
        """
        if e4m3:
            if self.e4m3_w_out is None or self.e4m3_w_gate is None or self.e4m3_vec is None:
                raise ValueError("trimul KF K3 E4M3 execution needs fold_output_weights(..., quantize_e4m3=True)")
            return self.e4m3_w_out, self.e4m3_w_gate, self.e4m3_vec
        if not selection.centred:
            return self.w_out, self.w_gate, self.vec
        if self.centred is None:
            raise ValueError(f"trimul KF K3 {selection.kernel_variant} needs C % {CENTRED_TILE} == 0, got C={self.C}")
        return (*self.centred, self.vec)


def _quantize_e4m3_rows(w_fp32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row dynamic E4M3 quantization of an fp32 ``[C, K]`` folded weight matrix."""
    amax = w_fp32.abs().amax(dim=-1)
    safe_amax = amax.clamp_min(1e-30)
    nonzero = amax > 0.0
    scale = torch.where(nonzero, safe_amax / 448.0, torch.zeros_like(amax)).contiguous()
    inv_scale = torch.where(nonzero, 448.0 / safe_amax, torch.zeros_like(amax))
    q = (w_fp32 * inv_scale[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return q, scale


def fold_output_weights(
    norm_out_weight: torch.Tensor,
    norm_out_bias: torch.Tensor | None,
    norm_in_weight: torch.Tensor,
    norm_in_bias: torch.Tensor | None,
    p_out_weight: torch.Tensor,
    g_out_weight: torch.Tensor,
    p_out_bias: torch.Tensor | None = None,
    g_out_bias: torch.Tensor | None = None,
    *,
    quantize_e4m3: bool = False,
) -> TrimulKFOutputFold:
    """Fold the output LayerNorm into the output projection and the input LayerNorm into the gate.

    The gate reads ``LayerNorm_in(x)``, so it takes the input LayerNorm's parameters. Any output
    biases fold into the bias terms. The fold is fixed for fixed weights. A missing LayerNorm
    bias is a zero beta.

    Args:
        norm_out_weight: ``[D]`` output LayerNorm weight.
        norm_out_bias: ``[D]`` output LayerNorm bias, or ``None`` when the norm learns none.
        norm_in_weight: ``[C]`` input LayerNorm weight.
        norm_in_bias: ``[C]`` input LayerNorm bias, or ``None`` when the norm learns none.
        p_out_weight: ``[C, D]`` output projection weight.
        g_out_weight: ``[C, C]`` gate weight.
        p_out_bias: Optional ``[C]`` output projection bias.
        g_out_bias: Optional ``[C]`` gate bias.
        quantize_e4m3: Also pre-quantize folded weights per row into E4M3 for SM120 dynamic-scale E4M3 K3.
    """

    def fold(
        weight: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor | None, bias: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        weight = weight.float()
        gamma = gamma.float()
        beta = torch.zeros_like(gamma) if beta is None else beta.float()
        scaled = weight * gamma
        folded = scaled.to(torch.bfloat16)
        shift = weight @ beta
        if bias is not None:
            shift = shift + bias.float()
        return folded.contiguous(), folded.float().sum(-1), shift, scaled

    w_out, out_sum, out_shift, out_scaled = fold(p_out_weight, norm_out_weight, norm_out_bias, p_out_bias)
    w_gate, gate_sum, gate_shift, gate_scaled = fold(g_out_weight, norm_in_weight, norm_in_bias, g_out_bias)
    vec = torch.cat((out_sum, out_shift, gate_sum, gate_shift)).contiguous()
    if quantize_e4m3:
        e4m3_w_out, s_wo = _quantize_e4m3_rows(out_scaled)
        e4m3_w_gate, s_wg = _quantize_e4m3_rows(gate_scaled)
        e4m3_vec = torch.cat((s_wo, out_shift, s_wg, gate_shift)).contiguous()
        return TrimulKFOutputFold(w_out, w_gate, vec, e4m3_w_out, e4m3_w_gate, e4m3_vec)
    return TrimulKFOutputFold(w_out, w_gate, vec)


def _overlaps_product(start: int, end: int, prod: torch.Tensor) -> bool:
    """Whether the contiguous byte interval ``[start, end)`` intersects any row K3 reads."""
    base = prod.data_ptr()
    width = prod.shape[-1] * prod.element_size()
    pitch = prod.stride(2) * prod.element_size()
    rows = prod.numel() // prod.shape[-1]
    if end <= base or start >= base + (rows - 1) * pitch + width:
        return False
    if start <= base or pitch == width:
        return True
    # An interval starting in a row's padding overlaps only if it reaches into the next row.
    column = (start - base) % pitch
    return column < width or end - start > pitch - column


@dataclass(frozen=True)
class TrimulKFK3Op:
    """K3 bound to one ``(C, D)``; see :func:`get_trimul_kf_k3_op`."""

    backend: TrimulKFK3CuTe
    C: int
    D: int
    allow_e4m3: bool = False
    _selections: dict[int, TrimulKFK3Selection] = field(default_factory=dict, init=False, repr=False, compare=False)
    _pitched: dict[tuple[str, bool, bool], bool] = field(default_factory=dict, init=False, repr=False, compare=False)
    _e4m3_ok: dict[tuple[str, bool, bool], bool] = field(default_factory=dict, init=False, repr=False, compare=False)

    def select(self, n: int) -> TrimulKFK3Selection:
        """The anchor and variant a call over ``n`` tokens runs, including whether it reads K1's statistics."""
        selection = self._selections.get(n)
        if selection is None:
            selection = self.backend.select(self.C, self.D, n, allow_e4m3=self.allow_e4m3)
            if selection is None:
                raise ValueError(f"trimul KF K3 ships no config for C={self.C}, D={self.D}")
            self._selections[n] = selection
        return selection

    def supports_e4m3(self, n: int, residual: bool) -> bool:
        """Whether a call over ``n`` tokens with ``residual`` runs the dynamic-scale E4M3 K3 image.

        Args:
            n: Token count used to select the K3 variant anchor.
            residual: Whether the fused residual-add variant is queried.
        """
        if not self.allow_e4m3:
            return False
        selection = self.select(n)
        if selection.w_dtype != "e4m3":
            return False
        variant = selection.kernel_variant
        key = (variant, residual, self.backend.force_cubin())
        supported = self._e4m3_ok.get(key)
        if supported is None:
            supported = self._e4m3_ok[key] = self.backend.supports_e4m3(self.C, self.D, variant, residual)
        return supported

    @property
    def runs_e4m3(self) -> bool:
        """Whether this op can execute dynamic-scale E4M3 K3 on this build."""
        if not self.allow_e4m3 or not self.backend.offers_e4m3(self.C, self.D):
            return False
        return self.supports_e4m3(128, True) or self.supports_e4m3(128, False)

    def reads_pitch(self, n: int, residual: bool) -> bool:
        """Whether a call over ``n`` tokens takes K2's ``pitched`` product: its anchor's rule reads one at ``n``
        (``select(n).reads_pitch``) and this build ships that image with or without the residual."""
        selection = self.select(n)
        if not selection.reads_pitch:
            return False
        variant = selection.kernel_variant
        key = (variant, residual, self.backend.force_cubin())
        supported = self._pitched.get(key)
        if supported is None:
            supported = self._pitched[key] = self.backend.supports_pitch(self.C, self.D, variant, residual)
        return supported

    def _launch_size_ok(self, batch: int, n: int) -> bool:
        rows = n * n
        if rows > MAX_LAUNCH_ROWS:
            return False
        if self.backend._sm_version == 90 or batch * rows <= MAX_LAUNCH_ROWS:
            return True
        # SM90 chunks the batch. The single-launch ABIs index lengths and schedule tiles in int32.
        # A 16-row MMA is a lower bound on rows per work unit, independent of the selected tile.
        return max(batch * n, batch * (-(-rows // 16))) <= 2**31 - 1

    def accepts(self, prod: torch.Tensor, x: torch.Tensor) -> bool:
        """Whether a call on ``prod`` ``[B, D, N, N]`` and ``x`` ``[B, N, N, C]`` can run.

        ``prod`` is dense, or pitched as K2 writes it (``pitched``) when the variant for ``N`` can read a pitch
        (:data:`~._config.PITCHED_VARIANTS`).
        """
        if (
            x.dim() != 4
            or x.dtype != _SUPPORTED_DTYPE
            or not x.is_cuda
            or not x.is_contiguous()
            or isinstance(x, FakeTensor)
            or x.data_ptr() % 16 != 0
        ):
            return False
        B, N, N_j, C = x.shape
        if not (
            B > 0
            and 0 < N == N_j
            and C == self.C
            and N % TOKEN_ALIGN == 0
            and get_sm_version(x.device) == self.backend._sm_version
            and self._launch_size_ok(B, N)
            and prod.dtype == _SUPPORTED_DTYPE
            and prod.device == x.device
            and not isinstance(prod, FakeTensor)
            and prod.shape == (B, self.D, N, N)
        ):
            return False
        pitch, plane = prod.stride(2), prod.stride(1)
        if pitch != N and self.select(N).kernel_variant not in PITCHED_VARIANTS:
            return False
        # Rows pitch elements apart and channels N rows apart (B > 1: batch items D channels apart), every TMA
        # stride and the base a whole 16 bytes; a dense product has pitch N.
        return (
            prod.stride(3) == 1
            and pitch >= N
            and pitch % TOKEN_ALIGN == 0
            and plane == N * pitch
            and (B == 1 or prod.stride(0) == self.D * plane)
            and prod.data_ptr() % 16 == 0
        )

    def __call__(
        self,
        prod: torch.Tensor,
        x: torch.Tensor,
        fold: TrimulKFOutputFold,
        stats: torch.Tensor | None,
        eps: float,
        *,
        residual: bool = False,
        actual_seqlen: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The TriMul update of ``x``, or ``(x + update) * mask`` with ``residual``.

        Args:
            prod: bf16 ``[B, D, N, N]`` product from ``trimul_kf_k2``: dense, or written ``pitched`` for a
                variant that can read a pitch (the chain does where ``reads_pitch``).
            x: bf16 ``[B, N, N, C]`` input pair representation, ``N`` a multiple of 8.
            fold: The weights folded by :func:`fold_output_weights`.
            stats: The row statistics K1 returned; required exactly when ``select(N).reads_stats``,
                which no SM100/SM103/SM107 variant does.
            eps: The LayerNorms' epsilon.
            residual: Fuse ``(x + update) * mask``.
            actual_seqlen: int32 prefix lengths, one per ``(b, i)`` output row; required exactly
                with ``residual``.
            out: Optional contiguous bf16 output shaped like ``x``. Its bytes must be disjoint from every
                operand this variant reads, including the live rows of a pitched product.
        """
        if not self.accepts(prod, x):
            raise ValueError(
                f"trimul KF K3 needs non-empty contiguous bf16 CUDA x [B, N, N, {self.C}] with N a multiple of {TOKEN_ALIGN} "
                f"and prod [B, {self.D}, N, N], dense or pitched as K2 writes it for a variant that reads a pitch"
            )
        B, N, _, _ = x.shape
        if stats is not None and (
            stats.dtype != torch.float32
            or stats.shape != (B, stats_rows(N), 2)
            or stats.device != x.device
            or not stats.is_contiguous()
            or isinstance(stats, FakeTensor)
            or stats.data_ptr() % 16
        ):
            raise ValueError("trimul KF K3 needs K1's fp32 row statistics for the same batch and token count")
        if residual != (actual_seqlen is not None):
            raise ValueError("trimul KF K3 masks the fused residual: pass actual_seqlen exactly with residual")
        if actual_seqlen is not None and not valid_row_lengths(actual_seqlen, x.device, B * N):
            raise ValueError("trimul KF K3 needs contiguous int32 actual_seqlen [B, N] on x's device")
        return self._run_selected(prod, x, fold, stats, eps, self.select(N), actual_seqlen, out)

    def _run_selected(
        self,
        prod: torch.Tensor,
        x: torch.Tensor,
        fold: TrimulKFOutputFold,
        stats: torch.Tensor | None,
        eps: float,
        selection: TrimulKFK3Selection,
        actual_seqlen: torch.Tensor | None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply K3 to the matching K1 statistics, K2 product and validated input rows."""
        if (stats is not None) != selection.reads_stats:
            raise ValueError(
                f"trimul KF K3 {selection.kernel_variant} {'reads' if selection.reads_stats else 'takes no'} "
                "row statistics; pair it with the K1 variant selected for the same token count"
            )
        if fold.C != self.C or fold.D != self.D or fold.device != x.device:
            raise ValueError(f"trimul KF K3 needs the C={self.C}, D={self.D} fold on x's device")
        use_e4m3 = fold.e4m3_w_out is not None and self.supports_e4m3(x.shape[1], actual_seqlen is not None)
        weights = fold.weights(selection, e4m3=use_e4m3)
        if any(t.data_ptr() % 16 for t in weights):
            raise ValueError("trimul KF K3 needs 16-byte-aligned folded weights and terms")
        if out is None:
            out = torch.empty_like(x)
        else:
            if (
                out.shape != x.shape
                or out.dtype != x.dtype
                or out.device != x.device
                or not out.is_contiguous()
                or isinstance(out, FakeTensor)
                or out.data_ptr() % 16
            ):
                raise ValueError(
                    "trimul KF K3 output must be contiguous, 16-byte aligned and match x's shape and device"
                )
            start = out.data_ptr()
            end = start + out.nbytes
            for name, tensor in zip(
                ("x", "w_out", "w_gate", "vec", "stats", "actual_seqlen"),
                (x, *weights, stats, actual_seqlen),
                strict=True,
            ):
                if tensor is not None and (base := tensor.data_ptr()) < end and start < base + tensor.nbytes:
                    raise ValueError(f"trimul KF K3 output must not alias {name}")
            if _overlaps_product(start, end, prod):
                raise ValueError("trimul KF K3 output must not alias prod")
        if use_e4m3:
            return self.backend.run(prod, x, *weights, stats, actual_seqlen, float(eps), selection, out, w_dtype="e4m3")
        return self.backend.run(prod, x, *weights, stats, actual_seqlen, float(eps), selection, out)


def get_trimul_kf_k3_op(
    dtype: torch.dtype | None, dim: int, hidden_dim: int, residual: bool = True, *, allow_e4m3: bool = False
) -> TrimulKFK3Op | None:
    """Return K3 when this build ships it for ``(dim, hidden_dim)`` and the residual setting, else ``None``.

    SM90, SM100, SM103, SM107 and SM120 run it from source or the packaged CUBINs: under ``CUTEDSL_FORCE_CUBIN=1``,
    or in a build without kernel sources, it returns ``None`` unless every image the configs name ships.

    Args:
        dtype: Model operand dtype (must be ``torch.bfloat16``).
        dim: Pair channel width ``C``.
        hidden_dim: TriMul hidden width ``D``.
        residual: Whether the fused residual-add variant is requested.
        allow_e4m3: Permit dynamic-scale E4M3 K3 weights where supported (SM120 ``C=384, D=256``); falls back
            to BF16 when the E4M3 image is unavailable.
    """
    if dtype != _SUPPORTED_DTYPE or not torch.cuda.is_available():
        return None
    major, minor = torch.cuda.get_device_capability()
    sm_version = major * 10 + minor
    backend = _trimul_kf_k3_instances.get(sm_version)
    if backend is None:
        backend = _trimul_kf_k3_instances.setdefault(sm_version, TrimulKFK3CuTe(sm_version))
    if not backend.ships(dim, hidden_dim, residual):
        return None
    return TrimulKFK3Op(backend, dim, hidden_dim, allow_e4m3=allow_e4m3)
