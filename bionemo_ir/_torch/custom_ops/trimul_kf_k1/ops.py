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
"""Variant selection, input weight fold and PyTorch reference for the TriMul KF K1 on SM90, SM100/SM103/SM107 and SM120."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from torch._subclasses.fake_tensor import FakeTensor

from bionemo_ir._torch.utils.weight_centring import centre_rows
from bionemo_ir.utils import get_sm_version

from ._config import TrimulKFK1Selection, ab_pitch
from .cutedsl import MAX_LAUNCH_ROWS, TrimulKFK1CuTe, TrimulKFK1Output

_SUPPORTED_DTYPE = torch.bfloat16
#: Largest finite E4M3 value.
E4M3_MAX = torch.finfo(torch.float8_e4m3fn).max
#: Token counts must keep every channel-major row 16-byte aligned for TMA.
TOKEN_ALIGN = 8
# One backend per SM version, so a process that drives GPUs of different SMs gets each its own configs.
_trimul_kf_k1_instances: dict[int, TrimulKFK1CuTe] = {}
#: Passes of :func:`_centred_rows_bf16`; one bf16 step of one entry per row each.
_CENTRE_PASSES = 128
# A 128-pass graph costs more than eager centring for shallow trunks such as RFProteina's 14 layers.
_CENTRE_CAPTURE_THRESHOLD = 16


def valid_row_lengths(lengths: torch.Tensor, device: torch.device, rows: int, *, check_storage: bool = True) -> bool:
    """Whether ``lengths`` lays out ``rows`` consecutive int32 prefix lengths on ``device``.

    Shape-only consumers such as token-padding precomputation need no storage pointer.
    """
    return (
        lengths.dtype == torch.int32
        and lengths.device == device
        and lengths.is_contiguous()
        and lengths.numel() == rows
        and (
            not check_storage
            or (not isinstance(lengths, FakeTensor) and not lengths.is_meta and lengths.data_ptr() % 4 == 0)
        )
    )


@dataclass(frozen=True)
class TrimulKFInputFold:
    """The input LayerNorm folded into K1's projection weights; see :func:`fold_input_weights`.

    Attributes:
        proj: ``[2D, C]`` projection rows scaled by the LayerNorm weight (bf16 normally, or ``float8_e4m3fn``
            when ``gemm_e4m3`` is set), read by ``K1_0`` and the SM100 variants.
        gate: ``[2D, C]`` gate rows scaled the same way (bf16 normally, or ``float8_e4m3fn`` when
            ``gemm_e4m3`` is set), read by ``K1_0`` and the SM100 variants.
        interleaved: ``[4D, C]`` (bf16 normally, or ``float8_e4m3fn`` when ``gemm_e4m3`` is set): ``proj``
            and ``gate`` in alternating 8-row blocks, read by the ping-pong variants.
        vec: fp32 ``[8D]``: for every output row, ``[proj_term, proj_shift, gate_term, gate_shift]`` where
            ``*_shift`` is ``W @ ln_bias + bias`` and ``*_term`` is the folded row sum for bf16 weights, or
            the per-channel fp32 E4M3 dequantization scale ``w_scale`` when ``gemm_e4m3`` is set.
        centred: Whether every folded row is centred (sums to about zero), as a K1 that drops the
            LayerNorm mean term needs; any K1 reads a centred fold correctly. Always ``False`` when
            ``gemm_e4m3`` is set because E4M3 ``K1_2`` centres activations in-kernel.
        ab_scale: fp32 ``[2D]`` power-of-two scale every projection row was divided by (:func:`e4m3_ab_scales`),
            for a K1 writing E4M3 planes, or ``None`` for bf16 planes.
        gemm_e4m3: Whether ``proj``, ``gate``, and ``interleaved`` store per-channel ``float8_e4m3fn`` weights
            for SM90 E4M3 WGMMA ``K1_2``, with per-channel scales in the row-sum slots of ``vec``.
        prod_scale: fp32 ``[D]`` product of the ``a`` and ``b`` scales of every channel, which K2 multiplies
            back into the product of E4M3 planes; ``None`` without ``ab_scale``.
    """

    proj: torch.Tensor
    gate: torch.Tensor
    interleaved: torch.Tensor
    vec: torch.Tensor
    centred: bool = False
    ab_scale: torch.Tensor | None = None
    gemm_e4m3: bool = False
    e4m3_proj: torch.Tensor | None = None
    e4m3_gate: torch.Tensor | None = None
    e4m3_vec: torch.Tensor | None = None
    C: int = field(init=False)
    D: int = field(init=False)
    device: torch.device = field(init=False)
    prod_scale: torch.Tensor | None = field(init=False)

    def __post_init__(self) -> None:
        rows, C = self.proj.shape
        D = rows // 2
        weights = (self.proj, self.gate, self.interleaved)
        expected_dtype = torch.float8_e4m3fn if self.gemm_e4m3 else _SUPPORTED_DTYPE
        if (
            rows != 2 * D
            or self.gate.shape != (rows, C)
            or self.interleaved.shape != (2 * rows, C)
            or self.vec.shape != (8 * D,)
            or self.vec.dtype != torch.float32
            or any(w.dtype != expected_dtype for w in weights)
            or any(not t.is_contiguous() or t.device != self.proj.device for t in (*weights, self.vec))
        ):
            raise ValueError(
                "TrimulKFInputFold needs the contiguous folded weights and fp32 terms of fold_input_weights"
            )
        if self.gemm_e4m3 and self.ab_scale is None:
            raise ValueError("TrimulKFInputFold gemm_e4m3 requires ab_scale for E4M3 planes")
        if self.ab_scale is not None and (
            self.ab_scale.shape != (rows,)
            or self.ab_scale.dtype != torch.float32
            or self.ab_scale.device != self.proj.device
            or not self.ab_scale.is_contiguous()
        ):
            raise ValueError(f"TrimulKFInputFold needs a contiguous fp32 ab_scale [{rows}] beside the folds")
        if any(t is not None for t in (self.e4m3_proj, self.e4m3_gate, self.e4m3_vec)) and (
            self.e4m3_proj is None
            or self.e4m3_gate is None
            or self.e4m3_vec is None
            or self.e4m3_proj.shape != (rows, C)
            or self.e4m3_gate.shape != (rows, C)
            or self.e4m3_vec.shape != (8 * D,)
            or self.e4m3_proj.dtype != torch.float8_e4m3fn
            or self.e4m3_gate.dtype != torch.float8_e4m3fn
            or self.e4m3_vec.dtype != torch.float32
            or any(
                not t.is_contiguous() or t.device != self.proj.device
                for t in (self.e4m3_proj, self.e4m3_gate, self.e4m3_vec)
            )
        ):
            raise ValueError("TrimulKFInputFold E4M3 weights must be contiguous float8_e4m3fn [2D, C] + fp32 [8D]")
        object.__setattr__(self, "C", C)
        object.__setattr__(self, "D", D)
        object.__setattr__(self, "device", self.proj.device)
        prod_scale = None if self.ab_scale is None else (self.ab_scale[:D] * self.ab_scale[D:]).contiguous()
        object.__setattr__(self, "prod_scale", prod_scale)

    @property
    def ab_dtype(self) -> str:
        """The planes a K1 reading this fold writes: ``e4m3`` with :attr:`ab_scale`, else ``bf16``."""
        return "bf16" if self.ab_scale is None else "e4m3"


def _centred_rows_bf16(w: torch.Tensor, passes: int = _CENTRE_PASSES) -> torch.Tensor:
    """Every row of ``w`` minus its mean, in bf16, rounded so the row still sums to about zero.

    ``x @ centred.T == (x - mean(x)) @ w.T`` for any row ``x``, so a K1 reading the centred rows needs
    no LayerNorm mean term. Rounding each entry to nearest leaves a row sum of about ``sqrt(C)`` half
    steps, which the input's mean would multiply. Each pass moves one entry per row by one bf16 step
    against the remaining sum: the entry adding the least rounding error per unit of sum it removes
    (entries near a rounding midpoint first), and only a step under twice the sum. The pass count is
    fixed: no data-dependent control flow, so a fold under graph capture records no host synchronization.
    """
    exact = w.double() - w.double().mean(-1, keepdim=True)
    r = exact.to(torch.bfloat16)
    for _ in range(passes):
        rd = r.double()
        rest = rd.sum(-1, keepdim=True)
        # bf16 is sign-magnitude: one step of the bits moves away from zero; this lowers |rest|
        bits = r.view(torch.int16).to(torch.int32)
        moved = (bits + torch.where((rd > 0) == (rest > 0), -1, 1)).to(torch.int16).view(torch.bfloat16)
        md = moved.double()
        step = md - rd
        fits = (rd != 0) & torch.isfinite(md) & (step * rest < 0) & (step.abs() < 2 * rest.abs())
        cost = ((md - exact).abs() - (rd - exact).abs()) / step.abs().clamp_min(1e-300)
        best = torch.where(fits, cost, torch.inf).argmin(-1, keepdim=True)
        r = torch.where(fits.gather(-1, best), r.scatter(-1, best, moved.gather(-1, best)), r)
    return r.contiguous()


def pow2_ceil(x: torch.Tensor) -> torch.Tensor:
    """The smallest power of two at least finite non-negative ``x``, elementwise in fp32, exactly; 1 where ``x``
    is zero. No host synchronization, so a fold under graph capture records none."""
    x = x.float()
    # x == m * 2**e with m in [0.5, 1): a power of two has m == 0.5 and is its own ceiling
    mantissa, exponent = torch.frexp(x)
    exponent = torch.where(mantissa == 0.5, exponent - 1, exponent)
    return torch.where(x == 0, torch.ones_like(x), torch.ldexp(torch.ones_like(x), exponent))


def e4m3_ab_scales(
    norm_in_weight: torch.Tensor,
    norm_in_bias: torch.Tensor | None,
    p_in_weight: torch.Tensor,
    p_in_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """The fp32 ``[2D]`` power-of-two scale per ``a``/``b`` channel under which E4M3 planes never saturate.

    A LayerNorm row has ``||(x - mean) * rstd||_2 <= sqrt(C)`` and the gate is at most 1, so channel ``c``
    stays within ``bound_c = sqrt(C) * ||gamma * W_c||_2 + |W_c . beta| + |bias_c|``. The scale is
    ``2**ceil(log2(bound_c / 448))``: the planes hold ``a / s`` in E4M3's range, and dividing the
    projection rows by a power of two rounds nothing. Computed in fp32, once per fold.

    Args:
        norm_in_weight: ``[C]`` LayerNorm weight ``gamma``.
        norm_in_bias: ``[C]`` LayerNorm bias ``beta``, or ``None``.
        p_in_weight: ``[2D, C]`` projection weight.
        p_in_bias: Optional ``[2D]`` projection bias.
    """
    gamma = norm_in_weight.float()
    w = p_in_weight.float()
    bound = math.sqrt(w.shape[1]) * torch.linalg.vector_norm(w * gamma, dim=-1)
    if norm_in_bias is not None:
        bound = bound + (w @ norm_in_bias.float()).abs()
    if p_in_bias is not None:
        bound = bound + p_in_bias.float().abs()
    return pow2_ceil(bound / E4M3_MAX).contiguous()


def fold_input_weights(
    norm_in_weight: torch.Tensor,
    norm_in_bias: torch.Tensor | None,
    p_in_weight: torch.Tensor,
    g_in_weight: torch.Tensor,
    p_in_bias: torch.Tensor | None = None,
    g_in_bias: torch.Tensor | None = None,
    centred: bool = False,
    ab_scale: torch.Tensor | None = None,
    gemm_e4m3: bool = False,
) -> TrimulKFInputFold:
    """Fold the input LayerNorm, and any projection biases, into K1's weights.

    ``LayerNorm(x) @ W.T + bias == rstd * (x @ (W * gamma).T - mean * rowsum(W * gamma)) + W @ beta + bias``,
    so K1 applies the LayerNorm from per-row statistics on raw ``x``. The fold is fixed for fixed
    weights. A missing LayerNorm bias is a zero beta. A centred fold also subtracts every folded row's
    mean, so ``rowsum`` is about zero and the mean term drops out: the fold a K1 whose op is
    :attr:`TrimulKFK1Op.centred` reads.

    Args:
        norm_in_weight: ``[C]`` LayerNorm weight ``gamma``.
        norm_in_bias: ``[C]`` LayerNorm bias ``beta``, or ``None`` when the norm learns none.
        p_in_weight: ``[2D, C]`` projection weight; rows ``[0, D)`` make ``a``, ``[D, 2D)`` make ``b``.
        g_in_weight: ``[2D, C]`` gate weight, rows matching ``p_in_weight``.
        p_in_bias: Optional ``[2D]`` projection bias.
        g_in_bias: Optional ``[2D]`` gate bias.
        centred: Centre every folded row (:func:`_centred_rows_bf16`). Ignored when ``gemm_e4m3`` is ``True``,
            which returns an uncentred fold (``centred=False``) because E4M3 ``K1_2`` centres activations
            in-kernel.
        ab_scale: Optional fp32 ``[2D]`` powers of two (:func:`e4m3_ab_scales`) to divide every projection row
            and bias by before folding, so K1 writes ``a / s`` as E4M3 planes and K2 scales the product back.
        gemm_e4m3: Quantize the folded rows per channel to ``float8_e4m3fn`` for SM90 ``K1_2`` / SM100 ``K1_B0``
            E4M3 GEMM and store their fp32 per-channel scales in the row-sum slots of ``vec`` (takes precedence over
            ``centred=True``). Requires ``ab_scale``.
    """
    if gemm_e4m3 and ab_scale is None:
        raise ValueError("fold_input_weights gemm_e4m3 requires ab_scale")
    gamma = norm_in_weight.float()
    beta = torch.zeros_like(gamma) if norm_in_bias is None else norm_in_bias.float()
    rows, C = p_in_weight.shape
    if ab_scale is not None:
        ab_scale = ab_scale.to(device=p_in_weight.device, dtype=torch.float32).contiguous()
        if ab_scale.shape != (rows,):
            raise ValueError(f"fold_input_weights needs an ab_scale [{rows}], got {tuple(ab_scale.shape)}")
        p_in_weight = p_in_weight.float() / ab_scale[:, None]
        p_in_bias = None if p_in_bias is None else p_in_bias.float() / ab_scale
    scaled = torch.cat((p_in_weight.float(), g_in_weight.float())) * gamma
    if gemm_e4m3:
        # E4M3 K1 subtracts row mean before quantizing x to E4M3, so weights need no centring.
        amax = scaled.abs().amax(dim=-1)
        min_scale = torch.finfo(torch.float32).tiny
        w_scale = torch.where(amax > 0, (amax / E4M3_MAX).clamp(min=min_scale), torch.ones_like(amax))
        quantized = (scaled / w_scale[:, None]).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
        proj = quantized[:rows].contiguous()
        gate = quantized[rows:].contiguous()
        proj_shift = p_in_weight.float() @ beta
        if p_in_bias is not None:
            proj_shift = proj_shift + p_in_bias.float()
        gate_shift = g_in_weight.float() @ beta
        if g_in_bias is not None:
            gate_shift = gate_shift + g_in_bias.float()
        pairs = torch.stack((proj.view(-1, 8, C), gate.view(-1, 8, C)), dim=1).reshape(2 * rows, C).contiguous()
        vec = torch.cat((w_scale[:rows], proj_shift, w_scale[rows:], gate_shift)).contiguous()
        return TrimulKFInputFold(proj, gate, pairs, vec, False, ab_scale, gemm_e4m3=True)

    if centred:
        # An E4M3 fold follows its BF16 fold on every layer, so start sharing the graph on the first pair.
        threshold = 2 if ab_scale is not None else _CENTRE_CAPTURE_THRESHOLD
        folded = centre_rows(scaled, _CENTRE_PASSES, _centred_rows_bf16, capture_threshold=threshold)
    else:
        folded = scaled.to(torch.bfloat16)

    def fold(
        folded: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        shift = weight.float() @ beta
        if bias is not None:
            shift = shift + bias.float()
        return folded.contiguous(), folded.float().sum(-1), shift

    proj, proj_sum, proj_shift = fold(folded[:rows], p_in_weight, p_in_bias)
    gate, gate_sum, gate_shift = fold(folded[rows:], g_in_weight, g_in_bias)
    pairs = torch.stack((proj.view(-1, 8, C), gate.view(-1, 8, C)), dim=1).reshape(2 * rows, C)
    vec = torch.cat((proj_sum, proj_shift, gate_sum, gate_shift)).contiguous()
    e4m3_proj = e4m3_gate = e4m3_vec = None
    if ab_scale is not None:

        def quant_rows(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            row_max = w.abs().amax(dim=-1)
            scale = torch.where(row_max > 0, row_max / E4M3_MAX, torch.ones_like(row_max))
            q = (w / scale[:, None]).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
            return q, scale.contiguous()

        e4m3_proj, s_wp = quant_rows(scaled[:rows])
        e4m3_gate, s_wg = quant_rows(scaled[rows:])
        e4m3_vec = torch.cat((s_wp, proj_shift, s_wg, gate_shift)).contiguous()
    return TrimulKFInputFold(
        proj,
        gate,
        pairs,
        vec,
        centred,
        ab_scale,
        e4m3_proj=e4m3_proj,
        e4m3_gate=e4m3_gate,
        e4m3_vec=e4m3_vec,
    )


@dataclass(frozen=True)
class TrimulKFK1Op:
    """K1 bound to one ``(C, D)``; see :func:`get_trimul_kf_k1_op`."""

    backend: TrimulKFK1CuTe
    C: int
    D: int
    allow_e4m3: bool = True
    # Source and forced-CUBIN calls can support different plane layouts and dtypes on the same op.
    _selections: dict[tuple[int, bool, bool], TrimulKFK1Selection] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def select(self, n: int, *, transpose_ab: bool = False) -> TrimulKFK1Selection:
        """Select the K1 variant, BF16 layout and available plane dtype for ``n`` tokens.

        Set ``transpose_ab`` for incoming E4M3 to check the transposed image. A missing BF16 layout
        falls back to dense planes and a missing E4M3 image falls back to BF16.
        """
        key = (n, transpose_ab, self.backend.force_cubin())
        selection = self._selections.get(key)
        if selection is None:
            selection = self.backend.select(self.C, self.D, n)
            if selection is None:
                raise ValueError(f"trimul KF K1 ships no config for C={self.C}, D={self.D}")
            variant, tile = selection.kernel_variant, selection.tile
            if not self.backend.supports(self.C, self.D, variant, selection.ab_layout, tile):
                selection = selection._replace(ab_layout="dense")
            if selection.ab_dtype == "e4m3":
                layout = selection.planes(n, "e4m3", transpose_ab).ab_layout
                if (
                    self.allow_e4m3
                    and selection.gemm_e4m3
                    and self.backend.supports(self.C, self.D, variant, layout, tile, "e4m3", gemm_e4m3=True)
                ):
                    selection = selection._replace(gemm_e4m3=True)
                elif self.allow_e4m3 and self.backend.supports(self.C, self.D, variant, layout, tile, "e4m3"):
                    selection = selection._replace(gemm_e4m3=False)
                else:
                    selection = selection._replace(ab_dtype="bf16", gemm_e4m3=False)
            self._selections[key] = selection
        return selection

    @property
    def centred(self) -> bool:
        """Whether a variant this op runs drops the LayerNorm mean term, so its fold must be centred
        (``fold_input_weights(..., centred=True)``)."""
        return self.backend.centred(self.C, self.D)

    @property
    def offers_e4m3(self) -> bool:
        """Whether this op allows E4M3 planes and an anchor names them."""
        return self.allow_e4m3 and self.backend.offers_e4m3(self.C, self.D)

    @property
    def runs_gemm_e4m3(self) -> bool:
        """Whether this op allows E4M3 and E4M3 GEMM layouts are available before graph capture."""
        return self.allow_e4m3 and self.backend.runs_gemm_e4m3(self.C, self.D)

    @property
    def runs_e4m3(self) -> bool:
        """Whether this op allows E4M3 and all three layouts are available before graph capture."""
        return self.allow_e4m3 and self.backend.runs_e4m3(self.C, self.D)

    def _launch_size_ok(self, batch: int, n: int) -> bool:
        planes = 1 if self.backend.chunks_batches else batch
        # Only consult the selection near the boundary. A dense layout (always used on SM120)
        # can still fit even if the hypothetical padded pitch would overflow.
        return planes * n * ab_pitch(n, "padded") <= MAX_LAUNCH_ROWS or (
            planes * n * n <= MAX_LAUNCH_ROWS and planes * n * self.select(n).ab_pitch(n) <= MAX_LAUNCH_ROWS
        )

    def accepts_pair(self, x: torch.Tensor) -> bool:
        """Whether ``x`` ``[B, N, N, C]`` meets K1's layout, dtype, alignment and launch-size limits."""
        if (
            x.dim() != 4
            or x.dtype != _SUPPORTED_DTYPE
            or not x.is_cuda
            or not x.is_contiguous()
            or isinstance(x, FakeTensor)
        ):
            return False
        B, N, N_j, C = x.shape
        return (
            B > 0
            and 0 < N == N_j
            and C == self.C
            and N % TOKEN_ALIGN == 0
            and x.data_ptr() % 16 == 0
            and get_sm_version(x.device) == self.backend._sm_version
            and self._launch_size_ok(B, N)
        )

    def accepts(self, x: torch.Tensor, actual_seqlen: torch.Tensor) -> bool:
        """Whether a call on ``x`` ``[B, N, N, C]`` can run."""
        return self.accepts_pair(x) and valid_row_lengths(actual_seqlen, x.device, x.shape[0] * x.shape[1])

    def __call__(
        self,
        x: torch.Tensor,
        actual_seqlen: torch.Tensor,
        fold: TrimulKFInputFold,
        eps: float,
        *,
        transpose_ab: bool = False,
    ) -> TrimulKFK1Output:
        """``a``, ``b`` and the row statistics K3 reads, for the variant tuned for ``x``'s token count.

        Args:
            x: bf16 ``[B, N, N, C]`` pair representation, ``N`` a multiple of 8.
            actual_seqlen: int32 prefix lengths, one per ``(b, i)`` row of ``x``.
            fold: The input weights folded by :func:`fold_input_weights`; non-GEMM launches require a centred
                fold when :attr:`centred` is set, while ``gemm_e4m3`` folds are uncentred. A fold with an
                ``ab_scale`` makes K1 write E4M3 planes, which only a selection whose ``ab_dtype`` is ``e4m3`` can.
            eps: The input LayerNorm's epsilon.
            transpose_ab: For incoming SM90 E4M3, store i contiguously while preserving the logical
                (i, j) indices of the returned views and the original order of K3's statistics.

        Returns:
            Channel-major ``a`` and ``b`` ``[B, D, N, N]`` (views of ``[B, D, P, P]`` planes, ``P`` the
            selection's row pitch) in bf16, or in E4M3 holding ``a / s`` for the fold's scales ``s``, and fp32
            row statistics when the variant hands them to K3 (``select(N).writes_stats``), else ``None``.
        """
        if not self.accepts(x, actual_seqlen):
            raise ValueError(
                f"trimul KF K1 needs a non-empty contiguous bf16 CUDA x [B, N, N, {self.C}] with N a multiple of "
                f"{TOKEN_ALIGN} and int32 actual_seqlen [B, N] beside it"
            )
        n = x.shape[1]
        selection = self.select(n, transpose_ab=transpose_ab)
        launch = selection.planes(n, fold.ab_dtype, transpose_ab, gemm_e4m3=fold.gemm_e4m3)
        if launch.ab_dtype == "e4m3" and not self.backend.supports(
            self.C,
            self.D,
            launch.kernel_variant,
            launch.ab_layout,
            launch.tile,
            launch.ab_dtype,
            gemm_e4m3=launch.gemm_e4m3,
        ):
            raise ValueError(
                f"trimul KF K1 backend (SM{self.backend._sm_version}, force_cubin={self.backend.force_cubin()}) "
                f"has no image for {launch.kernel_variant} {launch.ab_layout} {launch.ab_dtype} "
                f"(gemm_e4m3={launch.gemm_e4m3})"
            )
        planes = self._run_selected(x, actual_seqlen, fold, eps, launch)
        if transpose_ab:
            return TrimulKFK1Output(planes.a.mT, planes.b.mT, planes.stats)
        return planes

    def _run_selected(
        self,
        x: torch.Tensor,
        actual_seqlen: torch.Tensor,
        fold: TrimulKFInputFold,
        eps: float,
        launch: TrimulKFK1Selection,
    ) -> TrimulKFK1Output:
        """Launch on accepted inputs, keeping the planes in K2's physical order."""
        if fold.C != self.C or fold.D != self.D or fold.device != x.device:
            raise ValueError(f"trimul KF K1 needs the C={self.C}, D={self.D} fold on x's device")
        if fold.gemm_e4m3 != launch.gemm_e4m3:
            raise ValueError(
                f"trimul KF K1 fold gemm_e4m3={fold.gemm_e4m3} does not match launch gemm_e4m3={launch.gemm_e4m3}"
            )
        if launch.centred and not launch.gemm_e4m3 and not fold.centred:
            raise ValueError(f"trimul KF K1 {launch.kernel_variant} needs fold_input_weights(..., centred=True)")
        use_e4m3_weights = (
            self.backend.kernel_abi == "sm120" and launch.ab_dtype == "e4m3" and launch.kernel_variant == "K1_S1"
        )
        if use_e4m3_weights:
            if fold.e4m3_proj is None or fold.e4m3_gate is None or fold.e4m3_vec is None:
                raise ValueError("SM120 E4M3 trimul KF K1 requires fold_input_weights(..., ab_scale=...)")
            w_in, w_gate_in, vec_in = fold.e4m3_proj, fold.e4m3_gate, fold.e4m3_vec
        else:
            w_in, w_gate_in = (fold.interleaved, None) if launch.interleaved else (fold.proj, fold.gate)
            vec_in = fold.vec
        if any(t.data_ptr() % 16 for t in (w_in, w_gate_in, vec_in) if t is not None):
            raise ValueError("trimul KF K1 needs 16-byte-aligned folded weights and terms")
        return self.backend.run(x, actual_seqlen, w_in, w_gate_in, vec_in, float(eps), launch)


def get_trimul_kf_k1_op(
    dtype: torch.dtype | None, dim: int, hidden_dim: int, *, allow_e4m3: bool = True
) -> TrimulKFK1Op | None:
    """Return K1 when this build ships it for ``(dim, hidden_dim)`` on the current GPU, else ``None``.

    The kernels run in bf16 on SM90, SM100, SM103, SM107 and SM120, from source in a private checkout and from
    packaged CUBINs otherwise. A missing E4M3 image leaves the BF16 path available.
    Set ``allow_e4m3=False`` to skip E4M3 image lookups and weight folding for this caller.
    The backend is shared across models, so the precision choice belongs to the bound op.
    """
    if dtype != _SUPPORTED_DTYPE or not torch.cuda.is_available():
        return None
    major, minor = torch.cuda.get_device_capability()
    sm_version = major * 10 + minor
    backend = _trimul_kf_k1_instances.get(sm_version)
    if backend is None:
        backend = _trimul_kf_k1_instances.setdefault(sm_version, TrimulKFK1CuTe(sm_version))
    if not backend.ships(dim, hidden_dim):
        return None
    return TrimulKFK1Op(backend, dim, hidden_dim, allow_e4m3=allow_e4m3)
