# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import functools
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from enum import IntEnum
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensor

from bionemo_ir._torch.layers.linear import Linear, WeightMode, WeightsLoadingConfig
from bionemo_ir._torch.utils import CHUNK_REGISTRY, TRIANGLE_ATTENTION, ChunkPolicy
from bionemo_ir._torch.utils.common import defer_weight_fold, defer_weight_folds
from bionemo_ir._torch.utils.tensor import tensors_overlap
from bionemo_ir.dsl_kernels.triton.fused_layer_norm_transpose import layer_norm_transpose
from bionemo_ir.dsl_kernels.triton.ln_pair_bias import LNPairBias
from bionemo_ir.logger import logger
from bionemo_ir.runtime.buffers import PreallocatedBuffers

from ..attention_backend import AttentionMetadata
from ..attention_backend.utils import precompute_pair_masks, triangle_bias_pad_multiple
from ..custom_ops.dual_gemm_x0_x1 import (
    _invoke_vanilla_dual_gemm_x0_x1,
    get_cute_dual_gemm_x0_x1_residual_op,
    get_dual_gemm_x0_x1_op,
)
from ..custom_ops.dual_gemm_x_x import _invoke_cute_dual_gemm_x_x, _invoke_vanilla_dual_gemm_x_x, get_dual_gemm_x_x_op
from ..custom_ops.dual_gemm_x_x.ops import _invoke_cute_dual_gemm_x_x_masked
from ..custom_ops.trimul_kf_k1 import (
    TrimulKFInputFold,
    TrimulKFK1Op,
    e4m3_ab_scales,
    fold_input_weights,
    get_trimul_kf_k1_op,
)
from ..custom_ops.trimul_kf_k1.ops import valid_row_lengths
from ..custom_ops.trimul_kf_k2 import TrimulKFK2Op, get_trimul_kf_k2_op
from ..custom_ops.trimul_kf_k3 import TrimulKFK3Op, TrimulKFOutputFold, fold_output_weights, get_trimul_kf_k3_op
from .attention import TriangleAttention
from .normalization import FusedLayerNorm


def _round_up(value: int, multiple: int) -> int:
    return -(-value // multiple) * multiple


#: Token multiple that keeps the contraction on cuBLAS's SM90 bf16 kernels.
_GEMM_TOKEN_ALIGN = 8


class TriangleAttentionNodeType(IntEnum):
    STARTING = 0
    ENDING = 1


@functools.cache
def _warn_missing_e4m3_images(sm_version: int, C: int, D: int) -> None:
    """Say once per shape that the configs name E4M3 a/b planes this build cannot run, so the chain keeps bf16."""
    logger.warning(
        f"TriMul KF on SM{sm_version}, C={C}, D={D}: the configs name E4M3 a/b planes, but this build lacks their "
        "K1 or K2 images; the chain runs bf16 planes"
    )


class TriangleMultiplicationNodeType(IntEnum):
    INCOMING = 0
    OUTGOING = 1


@dataclass(frozen=True)
class TriangleMultiplicationMetadata:
    """Token alignment and prefix lengths shared by a TriMul stack.

    ``outgoing_actual_seqlen`` counts valid columns along each original pair row. Both directions project
    those rows before the contraction. ``incoming_actual_seqlen`` describes the transposed mask instead.
    """

    token_pad_multiple: int = -1
    outgoing_actual_seqlen: torch.Tensor | None = None
    incoming_actual_seqlen: torch.Tensor | None = None
    padded_outgoing_actual_seqlen: torch.Tensor | None = None
    padded_incoming_actual_seqlen: torch.Tensor | None = None


def _pad_actual_seqlen(actual_seqlen: torch.Tensor, rows: int, rows_padded: int) -> torch.Tensor:
    counts = actual_seqlen.reshape(-1, rows)
    padded = counts.new_zeros((counts.shape[0], rows_padded))
    padded[:, :rows] = counts
    return padded


def precompute_trimul_metadata(
    x: torch.Tensor,
    outgoing_actual_seqlen: torch.Tensor | None,
    incoming_actual_seqlen: torch.Tensor | None,
    *,
    enabled: bool = True,
) -> TriangleMultiplicationMetadata:
    """Prepare row lengths and optional token padding once per stack."""
    if not enabled:
        outgoing_actual_seqlen = incoming_actual_seqlen = None
    token_pad = -1
    padded_outgoing = padded_incoming = None
    can_pad = (
        (outgoing_actual_seqlen is not None or incoming_actual_seqlen is not None)
        and x.device.type == "cuda"
        and x.dtype in (torch.bfloat16, torch.float16)
        and (x.shape[1] % _GEMM_TOKEN_ALIGN != 0 or x.shape[2] % _GEMM_TOKEN_ALIGN != 0)
    )
    if can_pad:
        token_pad = _GEMM_TOKEN_ALIGN
        if outgoing_actual_seqlen is not None and valid_row_lengths(
            outgoing_actual_seqlen, x.device, x.shape[0] * x.shape[1], check_storage=False
        ):
            padded_outgoing = _pad_actual_seqlen(
                outgoing_actual_seqlen,
                x.shape[1],
                _round_up(x.shape[1], token_pad),
            )
        if incoming_actual_seqlen is not None and valid_row_lengths(
            incoming_actual_seqlen, x.device, x.shape[0] * x.shape[2], check_storage=False
        ):
            padded_incoming = _pad_actual_seqlen(
                incoming_actual_seqlen,
                x.shape[2],
                _round_up(x.shape[2], token_pad),
            )
    return TriangleMultiplicationMetadata(
        token_pad_multiple=token_pad,
        outgoing_actual_seqlen=outgoing_actual_seqlen,
        incoming_actual_seqlen=incoming_actual_seqlen,
        padded_outgoing_actual_seqlen=padded_outgoing,
        padded_incoming_actual_seqlen=padded_incoming,
    )


class TriangleAttentionNode(nn.Module):
    def __init__(
        self,
        c_in: int,
        c_hidden: int,
        num_heads: int,
        node_type: TriangleAttentionNodeType = TriangleAttentionNodeType.STARTING,
        inf: float = 1e9,
        layer_idx: int = 0,
        dtype: torch.dtype = None,
        chunk_policy: ChunkPolicy | None = None,
        skip_create_weights: bool = False,
        attn_backend: str = "VANILLA",
        mha_bias_flags: dict[str, bool] | None = None,
        pair_mask_left_aligned: bool = True,
        transposed_bias: bool = False,
    ):
        """
        Args:
            c_in (int): input channel dimension
            c_hidden (int): hidden channel dimension
            num_heads (int): number of attention heads
            node_type (TriangleAttentionNodeType): whether this is the starting node
            inf (float): infinity value
            dtype (torch.dtype): data type
            chunk_policy (ChunkPolicy | None): query-row chunking policy; ``None`` uses the
                shared ``triangle_attention`` policy from ``CHUNK_REGISTRY``.
            skip_create_weights (bool): whether to skip creating weights
            attn_backend (str): attention backend
            pair_mask_left_aligned: Whether the mask is prefix-shaped along
                both pair axes.
            transposed_bias: Build the shared triangle bias from the transposed
                pair representation. OpenFold-3 v0.5.0 adopted this for the
                ending node; AlphaFold-2, Boltz and Protenix do not.
                See https://github.com/aqlaboratory/openfold-3/commit/1baf2c71.
        """
        super().__init__()
        if mha_bias_flags is None:
            mha_bias_flags = {"q": False, "k": False, "v": False, "g": False, "o": False}
        self.c_in = c_in
        self.c_hidden = c_hidden
        self.num_heads = num_heads
        self.node_type = node_type
        self.inf = inf
        self.dtype = dtype
        self.attn_backend = attn_backend
        self.pair_mask_left_aligned = pair_mask_left_aligned
        self.layer_norm = nn.LayerNorm(self.c_in, dtype=dtype)
        self.transposed_bias = transposed_bias
        self.pair_bias_proj = Linear(
            self.c_in, num_heads, bias=False, dtype=dtype, skip_create_weights=skip_create_weights
        )
        self._bias_pad_multiple = triangle_bias_pad_multiple(attn_backend)
        self._ln_pair_bias = LNPairBias(
            c_in,
            num_heads,
            swap_ij=node_type == TriangleAttentionNodeType.ENDING,
            transposed=transposed_bias,
            dtype=dtype,
        )
        self.mha = TriangleAttention(
            layer_idx=layer_idx,
            hidden_size=self.c_in,
            head_dim=c_hidden,
            num_attention_heads=self.num_heads,
            num_key_value_heads=self.num_heads,
            gating=True,
            bias_flags=mha_bias_flags,
            # Row chunks bound the [chunk, J, H, ...] attention temporaries at large N.
            chunk_policy=chunk_policy if chunk_policy is not None else CHUNK_REGISTRY.get(TRIANGLE_ATTENTION),
            dtype=dtype,
            skip_create_weights=skip_create_weights,
            attn_backend=attn_backend,
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        mask_bias: torch.Tensor | None = None,
        attn_metadata: AttentionMetadata | None = None,
        buffers: PreallocatedBuffers | None = None,
        *,
        residual: bool = False,
        inplace_residual: bool = False,
    ) -> torch.Tensor:
        """
        Forward pass for the triangle attention node. Currently supports only
        batch_size = 1.

        Args:
            x (torch.Tensor): input tensor, shape [B, I, J, c_in]
            mask (torch.Tensor | None): mask tensor [B, I, J].
                Ignored when *mask_bias* is provided.
            mask_bias (torch.Tensor | None): precomputed additive mask bias
                ([B, I, 1, 1, J] for starting, [B, J, 1, 1, I] for ending).
                When supplied, the per-layer mask->bias computation is skipped.
            attn_metadata (AttentionMetadata | None): attention metadata
            buffers: Shared pre-allocated buffer dict.
            residual: Return ``x + update`` instead of the update; on SM90 the
                output projection's epilogue adds ``x``.
            inplace_residual: Accumulate into ``x``, which the caller must own.
        """
        if x.dtype != self.dtype:
            x = x.to(self.dtype)
        ending = self.node_type == TriangleAttentionNodeType.ENDING
        normed, triangle_bias = self._norm_and_bias(x, ending)
        if ending:
            x = x.transpose(1, 2)

        if mask_bias is None:
            if mask is None:
                mask = x.new_ones(x.shape[:-1])
            if self.node_type == TriangleAttentionNodeType.ENDING:
                mask = mask.transpose(1, 2)
            precomputed = precompute_pair_masks(self.attn_backend, mask, inf=self.inf, dtype=self.dtype)
            mask_bias = precomputed.mask_bias

        output = self.mha(
            normed,
            mask_bias,
            triangle_bias=triangle_bias,
            attn_metadata=attn_metadata,
            buffers=buffers,
            use_kv_lengths=self.pair_mask_left_aligned,
            residual=x if residual else None,
            inplace_residual=inplace_residual,
        )
        if self.node_type == TriangleAttentionNodeType.ENDING:
            output = output.transpose(2, 1)
        return output

    def _norm_and_bias(self, x: torch.Tensor, ending: bool) -> tuple[torch.Tensor, torch.Tensor]:
        """``(LayerNorm(x), triangle bias)`` from :class:`LNPairBias`, or from PyTorch without a kernel."""
        norm, weight = self.layer_norm, self.pair_bias_proj.weight
        fused = self._ln_pair_bias(x, norm.weight, norm.bias, norm.eps, weight, pad_multiple=self._bias_pad_multiple)
        if fused is not None:
            return fused
        if ending and isinstance(norm, FusedLayerNorm):
            normed = norm.forward_swap_ij(x)
        else:
            normed = norm(x.transpose(1, 2) if ending else x)
        bias = F.linear(normed, weight)
        bias = (bias.transpose(1, 2) if self.transposed_bias else bias).permute(0, 3, 1, 2)
        pad = -bias.shape[-1] % self._bias_pad_multiple if self._bias_pad_multiple > 0 else 0
        return normed, F.pad(bias, (0, pad)).contiguous()


_TRI_ATTN_IN_PROJ_KEYS = ("tri_attn_start.mha.in_proj", "tri_attn_end.mha.in_proj")


def split_pair_bias_proj(weights: dict) -> dict:
    """Move the bias-head segment ending each triangle-attention node's ``mha.in_proj`` to ``pair_bias_proj``."""
    for key in [key for key in weights if key.endswith(_TRI_ATTN_IN_PROJ_KEYS)]:
        node = key.removesuffix(".mha.in_proj")
        if f"{node}.pair_bias_proj" in weights:
            continue
        *in_proj, bias = weights[key]
        weights[key] = in_proj
        weights[f"{node}.pair_bias_proj"] = [{"weight": bias["weight"]}]
    return weights


class TriangleAttentionStartingNode(TriangleAttentionNode):
    def __init__(self, *args, **kwargs):
        kwargs["node_type"] = TriangleAttentionNodeType.STARTING
        super().__init__(*args, **kwargs)


class TriangleAttentionEndingNode(TriangleAttentionNode):
    def __init__(self, *args, **kwargs):
        kwargs["node_type"] = TriangleAttentionNodeType.ENDING
        super().__init__(*args, **kwargs)


# Existing callers can continue to scope TriMul preparation explicitly.
defer_kf_folds = defer_weight_folds


def _refold_after_load_state_dict(node: "TriangleMultiplicationNode", *args: object) -> None:
    """Refold the weights ``load_state_dict`` loaded, as ``recursive_calling_load_weights`` does through the node."""
    node.post_load_weights()


def _usable_kf_out(
    out: torch.Tensor | None,
    x: torch.Tensor,
    *operands: torch.Tensor | None,
) -> torch.Tensor | None:
    """Return ``out`` if K3 can write into it safely without aliasing ``x`` or ``operands``."""
    if (
        out is None
        or torch.is_grad_enabled()
        or out.shape != x.shape
        or out.dtype != x.dtype
        or out.device != x.device
        or not out.is_contiguous()
        or isinstance(out, FakeTensor)
        or out.data_ptr() % 16 != 0
    ):
        return None
    if any(tensors_overlap(out, tensor) for tensor in (x, *operands)):
        return None
    return out


class _KFFolds(NamedTuple):
    """Weights from one load on one device. Invalidate both input precisions together."""

    bf16: TrimulKFInputFold
    output: TrimulKFOutputFold
    e4m3: TrimulKFInputFold | None


class TriangleMultiplicationNode(nn.Module):
    def __init__(
        self,
        layer_idx: int = 0,
        dim: int = 128,
        hidden_dim: int | None = None,
        eps: float = 1e-5,
        multiplication_type: TriangleMultiplicationNodeType = TriangleMultiplicationNodeType.OUTGOING,
        bias_flags: dict[str, bool] | None = None,
        dtype: torch.dtype = None,
        skip_create_weights: bool = False,
        high_precision: bool = True,
        mean_normalization: bool = False,
        pair_mask_left_aligned: bool = True,
        align_contraction_tokens: bool = True,
        pad_tokens: bool = False,
        norm_bias: bool = True,
        enable_fp8: bool = False,
    ):
        """Triangle multiplication node.

        Supported BF16 shapes may dispatch to the TriMul KF chain on SM90,
        SM100, SM103, SM107 and SM120 when the model pads tokens. A node on the chain folds
        its weights for it once they exist: here, on :meth:`set_token_padding`,
        and on :meth:`post_load_weights`, which ``load_state_dict`` also runs.

        Args:
            pair_mask_left_aligned: Whether each mask row is ``1...1 0...0``,
                as required by CuTe's prefix-length masking. ``False`` disables
                the CuTe dual GEMM.
            align_contraction_tokens: Pad both token axes to multiples of 8 for
                fast SM90 GEMMs. Requires CuTe and ``actual_seqlen``.
            pad_tokens: Whether the owning model pads token axes to multiples
                of 8 before this node runs (its ``enable_token_pad``). Enables
                the TriMul KF chain for the ``(dim, hidden_dim)`` pairs it
                ships; see :meth:`set_token_padding`.
            norm_bias: Whether the input and output LayerNorms learn a bias.
                False for checkpoints trained without one, which would
                otherwise load a bias the weights do not carry.
            enable_fp8: Allow K1 and K2 to exchange E4M3 planes where both
                kernels support them, and enable K3 to use dynamic-scale E4M3
                weights independently on SM120. K2 still writes a BF16 product
                for K3.
        """
        super().__init__()
        if hidden_dim is None:
            hidden_dim = dim
        if bias_flags is None:
            bias_flags = {"p_in": False, "g_in": False, "p_out": False, "g_out": False}
        self.dtype = dtype
        self.high_precision = high_precision
        self.enable_fp8 = enable_fp8
        self.mean_normalization = mean_normalization
        self.pair_mask_left_aligned = pair_mask_left_aligned
        self.align_contraction_tokens = align_contraction_tokens
        self.eps = eps

        self.dim = dim
        self.hidden_dim = hidden_dim
        self.multiplication_type = multiplication_type
        self.norm_in = nn.LayerNorm(self.dim, dtype=dtype, eps=eps, bias=norm_bias)
        self.p_in = Linear(
            self.dim,
            2 * self.hidden_dim,
            bias=bias_flags["p_in"],
            dtype=dtype,
            weights_loading_config=WeightsLoadingConfig(weight_mode=WeightMode.FUSED_KV_LINEAR),
            skip_create_weights=skip_create_weights,
        )
        self.g_in = Linear(
            self.dim,
            2 * self.hidden_dim,
            bias=bias_flags["g_in"],
            dtype=dtype,
            weights_loading_config=WeightsLoadingConfig(weight_mode=WeightMode.FUSED_KV_LINEAR),
            skip_create_weights=skip_create_weights,
        )
        # Use float32 for the output layers
        if self.high_precision:
            self.high_precision_dtype = torch.float32
        else:
            self.high_precision_dtype = dtype
        self.norm_out = nn.LayerNorm(self.hidden_dim, dtype=self.high_precision_dtype, eps=eps, bias=norm_bias)
        self.p_out = Linear(
            self.hidden_dim,
            self.dim,
            bias=bias_flags["p_out"],
            dtype=self.high_precision_dtype,
            skip_create_weights=skip_create_weights,
        )
        self.g_out = Linear(
            self.dim,
            self.dim,
            bias=bias_flags["g_out"],
            dtype=self.high_precision_dtype,
            skip_create_weights=skip_create_weights,
        )

        self._ops_device = torch.cuda.current_device() if torch.cuda.is_available() else None
        self._select_dual_gemms(self._ops_device)
        self._kf_ops: tuple[TrimulKFK1Op, TrimulKFK2Op, TrimulKFK3Op] | None = None
        self._kf_folds: _KFFolds | None = None
        self.set_token_padding(pad_tokens)
        self.register_load_state_dict_post_hook(_refold_after_load_state_dict)

    def _select_dual_gemms(self, device: int | None) -> None:
        """Select the regular projections under ``device``'s context, or vanilla without CUDA."""
        paired_output_bias = self.g_out.has_bias == self.p_out.has_bias
        output = (
            get_dual_gemm_x0_x1_op(self.high_precision_dtype, N=self.dim, K0=self.dim, K1=self.hidden_dim)
            if device is not None
            else _invoke_vanilla_dual_gemm_x0_x1
        )
        residual = (
            get_cute_dual_gemm_x0_x1_residual_op(
                self.high_precision_dtype,
                N=self.dim,
                K0=self.dim,
                K1=self.hidden_dim,
            )
            if device is not None and paired_output_bias and self.pair_mask_left_aligned
            else None
        )
        # Route interior-zero masks around CuTe's prefix-mask kernel.
        project = (
            get_dual_gemm_x_x_op(
                self.dtype,
                transpose_out=True,
                N=2 * self.hidden_dim,
                K=self.dim,
                pair_mask_left_aligned=self.pair_mask_left_aligned,
            )
            if device is not None
            else _invoke_vanilla_dual_gemm_x_x
        )
        # CuTe has one bias flag for both projections. cuEquivariance and vanilla take the biases independently.
        if self.g_in.has_bias != self.p_in.has_bias and project in (
            _invoke_cute_dual_gemm_x_x,
            _invoke_cute_dual_gemm_x_x_masked,
        ):
            project = _invoke_vanilla_dual_gemm_x_x
        self._dual_gemm_x0_x1_op = output
        self._dual_gemm_x0_x1_residual_op = residual
        self._dual_gemm_x_x_op_transpose = project
        # Only the CuTe backend takes the token extent from ``actual_seqlen``.
        # The others read it off ``mask``, which stays unpadded, so a padded
        # operand would not line up.
        self._token_align_backend = project is _invoke_cute_dual_gemm_x_x

    def _bind_device_ops(self, device: int | None) -> None:
        """Reselect both paths on a move; a new K1 can require a different input fold."""
        if device != self._ops_device:
            with torch.cuda.device(device) if device is not None else nullcontext():
                kf_ops = self._get_kf_ops() if self.pad_tokens and device is not None else None
                self._select_dual_gemms(device)
                self._ops_device = device
                self._kf_ops = kf_ops
                self._kf_folds = None

    def _apply(self, fn: Callable, recurse: bool = True) -> nn.Module:
        result = super()._apply(fn, recurse=recurse)
        if recurse:
            weight = self.norm_in.weight
            device = weight.get_device() if weight.is_cuda and not isinstance(weight, FakeTensor) else None
            if device != self._ops_device:
                self._bind_device_ops(device)
                self._prepare_kf_weights()
        return result

    @property
    def kf_available(self) -> bool:
        """Whether the fused TriMul KF chain is configured for this node (``_kf_ops`` is set).

        :meth:`forward` tries the chain on every call of a configured node. Calls the chain does
        not accept, such as ones whose token axes are not 8-aligned, take the regular path.
        """
        return self._kf_ops is not None

    @property
    def _kf_e4m3_fold(self) -> TrimulKFInputFold | None:
        """The optional scaled fold, absent until both input precisions are ready."""
        return None if self._kf_folds is None else self._kf_folds.e4m3

    def set_token_padding(self, enabled: bool) -> None:
        """Set whether the owning model pads token axes to multiples of 8.

        Padding enables the TriMul KF chain ``trimul_kf_k1`` ->
        ``trimul_kf_k2`` -> ``trimul_kf_k3`` when :meth:`_get_kf_ops` finds all
        three for this node, which then folds its weights for them.
        """
        self.pad_tokens = enabled
        with torch.cuda.device(self._ops_device) if self._ops_device is not None else nullcontext():
            self._kf_ops = self._get_kf_ops() if enabled and self._ops_device is not None else None
        self._prepare_kf_weights()

    def _get_kf_ops(self) -> tuple[TrimulKFK1Op, TrimulKFK2Op, TrimulKFK3Op] | None:
        """The KF K1, K2 and K3 ops for this node, or ``None`` when any does not ship.

        The chain covers the ``(dim, hidden_dim)`` pairs its configs ship with
        bf16 output projections, plain sums and prefix-shaped masks, so
        ``high_precision``, ``mean_normalization`` and non-left-aligned masks
        keep the regular path.
        """
        if self.high_precision or self.mean_normalization or not self.pair_mask_left_aligned:
            return None
        outgoing = self.multiplication_type == TriangleMultiplicationNodeType.OUTGOING
        ops = (
            get_trimul_kf_k1_op(self.dtype, self.dim, self.hidden_dim, allow_e4m3=self.enable_fp8),
            get_trimul_kf_k2_op(self.dtype, self.hidden_dim, outgoing),
            get_trimul_kf_k3_op(self.dtype, self.dim, self.hidden_dim, allow_e4m3=self.enable_fp8),
        )
        return None if any(op is None for op in ops) else ops

    @torch.no_grad()
    def _prepare_kf_weights(self, device: torch.device | None = None) -> None:
        """Fold the LayerNorms and biases into the KF chain's weights, on ``device`` (default: the projections').

        The node folds whenever it is on the chain and its weights exist: at
        construction, where the weights hold placeholders until
        ``load_weights`` or ``load_state_dict`` fills them in place, and again
        in :meth:`post_load_weights`. Inside :func:`defer_kf_folds`, both wait
        for the scope to exit. The LayerNorms may still be on the CPU
        then; the fold reads every weight on ``device``. The input fold is
        centred where K1 drops the LayerNorm mean term
        (``TrimulKFK1Op.centred``). When the model opts in and both K1 and
        K2 support E4M3 planes, the node also keeps a second input fold
        whose projection rows carry the planes' per-channel scales
        (``e4m3_ab_scales``).
        """
        self._kf_folds = None
        projections = (self.p_in, self.g_in, self.p_out, self.g_out)
        if self._kf_ops is None or not all(layer._weights_created for layer in projections):
            return
        if any(
            layer.weight.is_meta or isinstance(layer.weight, FakeTensor)
            for layer in (*projections, self.norm_in, self.norm_out)
        ):
            return
        if device is None:
            if defer_weight_fold(self, self._prepare_kf_weights):
                return
            device = self.p_in.weight.device

        def on(weight: torch.Tensor | None) -> torch.Tensor | None:
            return None if weight is None else weight.to(device)

        k1, k2, k3 = self._kf_ops
        norm = on(self.norm_in.weight), on(self.norm_in.bias)
        proj, bias = on(self.p_in.weight), on(self.p_in.bias)
        inputs = (*norm, proj, on(self.g_in.weight), bias, on(self.g_in.bias))
        centred = k1.centred
        bf16 = fold_input_weights(*inputs, centred=centred)
        e4m3 = None
        if k1.runs_e4m3 and k2.runs_e4m3:
            scale = e4m3_ab_scales(*norm, proj, bias)
            e4m3 = fold_input_weights(*inputs, centred=centred, ab_scale=scale, gemm_e4m3=k1.runs_gemm_e4m3)
        elif k1.offers_e4m3 and k2.offers_e4m3:
            _warn_missing_e4m3_images(k2.backend.sm_version, k1.C, k1.D)
        output = fold_output_weights(
            on(self.norm_out.weight),
            on(self.norm_out.bias),
            *norm,
            on(self.p_out.weight),
            on(self.g_out.weight),
            on(self.p_out.bias),
            on(self.g_out.bias),
            quantize_e4m3=k3.runs_e4m3,
        )
        self._kf_folds = _KFFolds(bf16, output, e4m3)

    def post_load_weights(self) -> None:
        """Refold the KF chain's weights from the loaded ones."""
        self._prepare_kf_weights()

    def _kf_forward_if_supported(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        trimul_metadata: TriangleMultiplicationMetadata,
        residual: bool,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Run the KF chain K1 -> K2 -> K3, or return ``None`` for the regular path.

        A call takes it when its token axes are 8-aligned, as model-level
        padding guarantees. Both K1 and the residual epilogue read original
        (b, i) rows. Only K2 changes the contraction direction.
        """
        if (
            not x.is_cuda
            or isinstance(x, FakeTensor)
            or (torch.is_grad_enabled() and (x.requires_grad or any(p.requires_grad for p in self.parameters())))
        ):
            return None
        self._bind_device_ops(x.get_device())
        if self._kf_ops is None:
            return None
        k1, k2, k3 = self._kf_ops
        seqlen = trimul_metadata.outgoing_actual_seqlen
        if seqlen is None:
            seqlen = (mask > 0).sum(-1, dtype=torch.int32)
        if not k1.accepts(x, seqlen):
            return None
        folds = self._kf_folds
        if folds is None or folds.bf16.device != x.device:
            with torch.cuda.device(x.device):
                self._prepare_kf_weights(x.device)
                folds = self._kf_folds
                if folds is None:
                    return None
                if torch.cuda.is_current_stream_capturing():
                    # Replay fills these tensors. Do not hand them to an eager caller before then.
                    self._kf_folds = None

        n = x.shape[1]
        fold = folds.e4m3
        tile = k2.e4m3_tile(n) if fold is not None else None
        transpose = tile is not None and k2.transpose_e4m3
        selection = k1.select(n, transpose_ab=transpose)
        if fold is None or tile is None or selection.ab_dtype != "e4m3" or fold.gemm_e4m3 != selection.gemm_e4m3:
            fold, tile, transpose = folds.bf16, k2.select(n), False
        # The node checked x and the lengths once. K1 produces exactly the physical planes K2 reads.
        launch = selection.planes(n, fold.ab_dtype, transpose, gemm_e4m3=fold.gemm_e4m3)
        a, b, stats = k1._run_selected(x, seqlen, fold, self.eps, launch)
        pitched = a.stride(2) != n and k3.reads_pitch(n, residual)
        prod = k2._run_selected(a, b, tile, pitched, fold.prod_scale)
        del a, b
        k3_seqlen = seqlen if residual else None
        output_fold = folds.output
        fold_tensors: tuple[torch.Tensor | None, ...] = (
            getattr(output_fold, "w_out", None),
            getattr(output_fold, "w_gate", None),
            getattr(output_fold, "vec", None),
            getattr(output_fold, "e4m3_w_out", None),
            getattr(output_fold, "e4m3_w_gate", None),
            getattr(output_fold, "e4m3_vec", None),
            *(getattr(output_fold, "centred", None) or ()),
        )
        kf_out = _usable_kf_out(out, x, k3_seqlen, stats, prod, *fold_tensors)
        return k3._run_selected(prod, x, output_fold, stats, self.eps, k3.select(n), k3_seqlen, out=kf_out)

    def _einsum_compute(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if self.multiplication_type == TriangleMultiplicationNodeType.OUTGOING:
            return torch.einsum("bikd,bjkd->bijd", a, b)
        return torch.einsum("bkid,bkjd->bijd", a, b)

    def _contract_projection(self, projected: torch.Tensor, mask: torch.Tensor, *, transposed: bool) -> torch.Tensor:
        """Contract a dual-GEMM projection while limiting temporary lifetimes."""
        split_dim = 0 if transposed else -1
        a, b = torch.chunk(projected, 2, dim=split_dim)
        if self.mean_normalization:
            n_valid = mask[:, 0, :].sum(dim=-1)
            denominator = n_valid[None, :, None, None] if transposed else n_valid[:, None, None, None]
            b = b / (denominator + 1e-3)

        if not transposed:
            return self._einsum_compute(a, b)
        if self.multiplication_type == TriangleMultiplicationNodeType.OUTGOING:
            return torch.einsum("dbik,dbjk->dbij", a, b)
        return torch.einsum("dbki,dbkj->dbij", a, b)

    def can_fuse_residual(self, x: torch.Tensor) -> bool:
        """Whether the residual matches the output gate's aligned layout."""
        if x.ndim != 4:
            return False
        if x.is_meta or isinstance(x, FakeTensor):
            # Shape-only callers probe the configured dual GEMM before allocating actual pair storage.
            return self._dual_gemm_x0_x1_residual_op is not None and all(
                n % _GEMM_TOKEN_ALIGN == 0 for n in x.shape[1:3]
            )
        if not x.is_cuda:
            return False
        self._bind_device_ops(x.get_device())
        if (
            self._dual_gemm_x0_x1_residual_op is not None
            and x.dtype == self.high_precision_dtype
            and x.shape[0] > 0
            and 0 < x.shape[1] == x.shape[2]
            and x.shape[1] % _GEMM_TOKEN_ALIGN == 0
            and x.shape[3] == self.dim
            and x.is_contiguous()
            and x.data_ptr() % 16 == 0
        ):
            return True
        return self._kf_ops is not None and self._kf_ops[0].accepts_pair(x)

    def _output_gate(
        self,
        x0: torch.Tensor,
        x1: torch.Tensor,
        *,
        actual_seqlen: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the output gate, optionally fusing the masked residual."""
        operation = self._dual_gemm_x0_x1_op
        if residual is not None:
            if self._dual_gemm_x0_x1_residual_op is None or actual_seqlen is None:
                raise ValueError("fused triangle residual requires a supported CuTe kernel and actual_seqlen")
            operation = self._dual_gemm_x0_x1_residual_op
        return operation(
            x0,
            x1,
            self.g_out.weight,
            self.p_out.weight,
            self.g_out.bias,
            self.p_out.bias,
            actual_seqlen=actual_seqlen,
            residual=residual,
        )

    def _ensure_dtype(self, x: torch.Tensor) -> torch.Tensor:
        """Ensure the dtype of the input"""
        if x.dtype != self.dtype:
            x = x.to(self.dtype)
        return x

    def _forward_impl(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        trimul_metadata: TriangleMultiplicationMetadata,
        *,
        residual: bool = False,
    ) -> torch.Tensor:
        """Run triangle multiplication with feature-major intermediates.

        Args:
            x (torch.Tensor): input tensor, shape [B, I, J, c_in]
            mask (torch.Tensor): mask tensor [B, I, J]
            trimul_metadata: precomputed token padding and row lengths.
        """
        residual_pair = x
        x = self._ensure_dtype(x)
        tokens_i, tokens_j = x.shape[1], x.shape[2]
        outgoing = trimul_metadata.outgoing_actual_seqlen
        padded_outgoing = trimul_metadata.padded_outgoing_actual_seqlen
        check_storage = not x.is_meta and not isinstance(x, FakeTensor)
        if outgoing is not None and not valid_row_lengths(
            outgoing, x.device, x.shape[0] * tokens_i, check_storage=check_storage
        ):
            # The prefix metadata was unusable. Trust the original mask, not a cast or a reshape of those counts.
            # Without a residual epilogue, the regular projections already take the mask directly.
            outgoing = (
                (mask > 0).sum(-1, dtype=torch.int32)
                if residual and self._dual_gemm_x0_x1_residual_op is not None
                else None
            )
            padded_outgoing = None
        use_token_pad = (
            self.align_contraction_tokens
            and self._token_align_backend
            and trimul_metadata.token_pad_multiple > 0
            and padded_outgoing is not None
            and valid_row_lengths(
                padded_outgoing,
                x.device,
                x.shape[0] * _round_up(tokens_i, trimul_metadata.token_pad_multiple),
                check_storage=check_storage,
            )
        )
        token_pad = trimul_metadata.token_pad_multiple if use_token_pad else -1
        actual_seqlen = padded_outgoing if use_token_pad else outgoing
        x = layer_norm_transpose(
            x,
            self.norm_in.weight,
            self.norm_in.bias,
            eps=self.eps,
            layout="bijd->bijd",
            token_pad_multiple=token_pad,
        )
        x_in = x
        # Gated dual gemm
        x = self._contract_projection(
            self._dual_gemm_x_x_op_transpose(
                x,
                self.g_in.weight,
                self.p_in.weight,
                self.g_in.bias,
                self.p_in.bias,
                mask,
                transpose_out=True,
                actual_seqlen=actual_seqlen,
            ),
            mask,
            transposed=True,
        )

        # Output normalization.
        x = layer_norm_transpose(
            x,
            self.norm_out.weight,
            self.norm_out.bias,
            eps=self.eps,
            layout="dbij->bijd",
        )

        # Output gating
        fuse_residual = (
            residual
            and self._dual_gemm_x0_x1_residual_op is not None
            and self.can_fuse_residual(residual_pair)
            and actual_seqlen is not None
        )
        out = self._output_gate(
            x_in.to(self.high_precision_dtype),
            x.to(self.high_precision_dtype),
            actual_seqlen=actual_seqlen if fuse_residual else None,
            residual=residual_pair if fuse_residual else None,
        )
        if token_pad > 0:
            # Hand back the caller's token extents as a view, so the padding
            # costs no copy at all.
            out = out[:, :tokens_i, :tokens_j]
        if residual and not fuse_residual:
            out = residual_pair + out
            if self._dual_gemm_x0_x1_residual_op is None and self.can_fuse_residual(residual_pair):
                out.masked_fill_(~mask.bool().unsqueeze(-1), 0)
        return out

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        trimul_metadata: TriangleMultiplicationMetadata,
        *,
        residual: bool = False,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x: input pair tensor ``[B, I, J, c_in]``.
            mask: pair mask ``[B, I, J]`` (1 = valid, 0 = padded).
            trimul_metadata: precomputed token padding and row lengths.
            residual: fuse ``x + update`` and the output mask when supported.
            out: optional contiguous output buffer shaped like ``x`` for the KF
                chain when gradients are disabled and ``out`` is disjoint from ``x``.
        """
        switch_device = x.is_cuda and not isinstance(x, FakeTensor) and x.get_device() != torch.cuda.current_device()
        with torch.cuda.device(x.device) if switch_device else nullcontext():
            kf_output = self._kf_forward_if_supported(x, mask, trimul_metadata, residual, out)
            if kf_output is not None:
                return kf_output
            return self._forward_impl(x, mask, trimul_metadata=trimul_metadata, residual=residual)


def set_trimul_token_padding(module: nn.Module, enabled: bool) -> None:
    """Propagate a model's token-padding config to every triangle multiplication under ``module``.

    The owning model pads token axes to multiples of 8 before running
    ``module``, which lets each :class:`TriangleMultiplicationNode` take the
    TriMul KF chain. A node still falls back on any call that arrives
    unaligned.
    """
    for submodule in module.modules():
        if isinstance(submodule, TriangleMultiplicationNode):
            submodule.set_token_padding(enabled)
