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

"""Reusable inference blocks accepting caller-defined tensor masks."""

import dataclasses
from contextlib import nullcontext
from typing import Literal

import torch
import torch.nn as nn

from bionemo_ir._torch.attention_backend.interface import AttentionMetadata
from bionemo_ir._torch.attention_backend.utils import PrecomputedPairMasks, PrecomputedSingleMasks
from bionemo_ir._torch.custom_ops.fused_masked_residual import fused_masked_residual
from bionemo_ir._torch.custom_ops.fused_pair_injection import PairInjection
from bionemo_ir._torch.graph_optimization.config import CUDAGraphOptimizationConfig, GraphOptimizationMode
from bionemo_ir._torch.graph_optimization.cuda_graph.runtime import CUDAGraphOptimizationTracker
from bionemo_ir._torch.layers.attention import AttentionPairBias
from bionemo_ir._torch.layers.normalization import AdaLN, fused_norm_pair
from bionemo_ir._torch.layers.transition import ConditionedTransitionBlock, PairTransition
from bionemo_ir._torch.layers.triangle_nodes import (
    TriangleMultiplicationMetadata,
    TriangleMultiplicationNode,
    TriangleMultiplicationNodeType,
    precompute_trimul_metadata,
)
from bionemo_ir._torch.utils import CHUNK_REGISTRY, PAIR_TRANSITION
from bionemo_ir._torch.utils.tensor import tensors_overlap
from bionemo_ir.runtime.buffers import PreallocatedBuffers

__all__ = [
    "ConditionedTransformerBlock",
    "PairUpdateBlock",
    "TriangleMultiplicationMetadata",
    "pair_subbatch_size",
    "precompute_trimul_metadata",
    "with_cuda_graph",
]


#: Pair rows (``B_sub * N * N``) one pair-update wave may hold before :class:`PairUpdateBlock` splits the batch.
#: At ``pair_dim=384`` in BF16 each pair-sized activation of a full wave takes 768 MiB.
PAIR_SUBBATCH_MAX_ROWS = 1 << 21


def pair_subbatch_size(batch: int, tokens: int, pair_subbatch: int | None = None) -> int:
    """Designs per pair-update wave: ``batch`` unless the waves must split, then balanced so no tail is short.

    Args:
        batch: Designs in the pair track.
        tokens: Pair-track token count ``N``.
        pair_subbatch: Most designs per wave, or ``None`` to bound each wave to ``PAIR_SUBBATCH_MAX_ROWS`` pair rows.

    Returns:
        ``0`` for an empty batch and ``batch`` for an empty pair track, which run as one wave.

    Raises:
        ValueError: If ``batch`` or ``tokens`` is negative or ``pair_subbatch`` is below one.
    """
    if batch < 0 or tokens < 0:
        raise ValueError(f"batch and tokens must be non-negative, got batch={batch}, tokens={tokens}")
    if pair_subbatch is not None and pair_subbatch < 1:
        raise ValueError(f"pair_subbatch must be positive or None, got {pair_subbatch}")
    if batch == 0 or tokens == 0:
        return batch
    limit = max(1, PAIR_SUBBATCH_MAX_ROWS // (tokens * tokens)) if pair_subbatch is None else pair_subbatch
    waves = -(-batch // limit)
    return -(-batch // waves)


def _batch_rows[T](value: T, batch: int, start: int, stop: int) -> T:
    """Designs ``start:stop`` of a tensor whose leading axis is ``batch`` designs, or of each such dataclass field.

    A leading axis of ``batch * k`` rows, as flattened per-row lengths have, keeps its ``k`` rows per design.
    """
    if isinstance(value, torch.Tensor):
        if value.ndim == 0 or (value.shape[0] == 1 and batch > 1):
            return value
        return value.unflatten(0, (batch, -1))[start:stop].flatten(0, 1)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = {
            field.name: _batch_rows(getattr(value, field.name), batch, start, stop)
            for field in dataclasses.fields(value)
            if field.init
        }
        return dataclasses.replace(value, **fields)
    return value


def _apply_masked_residual(
    value: torch.Tensor,
    update: torch.Tensor,
    mask: torch.Tensor,
    mask_value: torch.Tensor | None = None,
) -> torch.Tensor:
    if mask_value is None:
        mask_value = mask.unsqueeze(-1).to(value.dtype)
    output = fused_masked_residual(value, update, mask_value)
    if output is not None:
        return output
    return (value + update).masked_fill(~mask_value.bool(), 0)


class ConditionedTransformerBlock(nn.Module):
    """Inference-only conditioned attention and transition with masked residuals.

    The caller supplies a boolean valid-token mask; no token semantics are
    inferred. ``sanitize_masked_inputs`` removes non-finite values from invalid
    positions. Callers that already maintain exact-zero padding may disable it
    to avoid copying the pair representation on every layer.
    """

    def __init__(
        self,
        layer_idx: int,
        token_dim: int,
        pair_dim: int,
        condition_dim: int,
        num_heads: int,
        transition_expansion: int,
        backend: str,
        mask_inf: float,
        use_qk_norm: bool,
        eps: float,
        dtype: torch.dtype,
        norm_type: Literal["rms_norm", "layer_norm"] = "rms_norm",
        cond_norm_bias: bool = False,
        use_pair_bias: bool = True,
        mask_left_aligned: bool = False,
        sanitize_masked_inputs: bool = True,
        require_inference_mode: bool = True,
    ) -> None:
        super().__init__()
        if backend == "CuTeDSL" and not use_pair_bias:
            raise ValueError("CuTeDSL attention requires pair bias; select SDPA for mask-only attention")
        self.backend = backend
        self.layer_idx = layer_idx
        self.use_pair_bias = use_pair_bias
        self.sanitize_masked_inputs = sanitize_masked_inputs
        self.require_inference_mode = require_inference_mode
        self.adaln = AdaLN(
            token_dim, condition_dim, eps=eps, dtype=dtype, norm_type=norm_type, cond_norm_bias=cond_norm_bias
        )
        self.mha = AttentionPairBias(
            layer_idx=layer_idx,
            c_s=token_dim,
            c_z=pair_dim,
            num_heads=num_heads,
            initial_norm=True,
            norm_type=norm_type,
            bias_proj=use_pair_bias,
            pair_norm=True,
            pair_norm_type=norm_type,
            use_qk_norm=use_qk_norm,
            kv_bias=True,
            out_bias=True,
            output_gate_dim=condition_dim,
            use_ada_layer_norm=False,
            inf=mask_inf,
            eps=eps,
            dtype=dtype,
            attn_backend=backend,
            mask_left_aligned=mask_left_aligned,
        )
        # The attention's output gate is the adaLN-zero gate, so the epilogue applies it with the residual add.
        nn.init.zeros_(self.mha.output_projection.weight)
        nn.init.constant_(self.mha.output_projection.bias, -2.0)
        self.transition = ConditionedTransitionBlock(
            dim_single=token_dim,
            dim_single_cond=condition_dim,
            expansion_factor=transition_expansion,
            eps=eps,
            dtype=dtype,
            using_silu=True,
            norm_type=norm_type,
            cond_norm_bias=cond_norm_bias,
            output_gate_bias_init=-2.0,
        )

    def project_condition(self, condition: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Project ``condition`` ``[B, N, condition_dim]`` for the attention and transition AdaLNs.

        A trunk that runs this block on several passes under one condition projects it once
        and passes the pair as ``forward(projected_condition=...)``.
        """
        if self.sanitize_masked_inputs:
            condition = condition.masked_fill(~mask.unsqueeze(-1), 0)
        return self._project_condition(condition)

    def _project_condition(self, condition: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Both AdaLNs' ``project_condition`` of ``condition``; their two condition norms share one launch."""
        attention, transition = self.adaln, self.transition.adaln
        attention_normed, transition_normed = fused_norm_pair(attention.s_norm, transition.s_norm, condition, condition)
        return attention.fused_s_scale_s_bias(attention_normed), transition.fused_s_scale_s_bias(transition_normed)

    def forward(
        self,
        x: torch.Tensor,
        pair: torch.Tensor | None,
        condition: torch.Tensor,
        mask: torch.Tensor,
        metadata: AttentionMetadata | None = None,
        buffers: PreallocatedBuffers | None = None,
        precomputed_single_masks: PrecomputedSingleMasks | None = None,
        projected_condition: tuple[torch.Tensor, torch.Tensor] | None = None,
        projection_stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        """Run conditioned attention, then the conditioned transition, each with a masked residual.

        ``precomputed_single_masks`` may carry ``excluded`` and ``value_mask`` forms of
        ``mask``; ``projected_condition`` is :meth:`project_condition` of ``condition``.
        A trunk computes both once instead of in every layer. The caller forks ``projection_stream`` after
        producing the single and condition. Attention joins it before using the pair bias.
        """
        if self.require_inference_mode and torch.is_grad_enabled():
            raise RuntimeError("BioIR blocks require no_grad or inference_mode; use native blocks for gradients")
        if self.sanitize_masked_inputs:
            x = x.masked_fill(~mask.unsqueeze(-1), 0)
            condition = condition.masked_fill(~mask.unsqueeze(-1), 0)
            if pair is not None:
                pair_mask = mask.unsqueeze(-1) & mask.unsqueeze(-2)
                pair = pair.masked_fill(~pair_mask.unsqueeze(-1), 0)
        excluded = value_mask = mask_bias = None
        if precomputed_single_masks is not None:
            excluded = precomputed_single_masks.excluded
            value_mask = precomputed_single_masks.value_mask
            mask_bias = precomputed_single_masks.mask_bias
        if projection_stream is not None and self.sanitize_masked_inputs:
            projection_stream.wait_stream(torch.cuda.current_stream(x.device))
        with torch.cuda.stream(projection_stream) if projection_stream is not None else nullcontext():
            attention_condition, transition_condition = projected_condition or self._project_condition(condition)
            attended = self.adaln(x, condition, mask=mask, excluded=excluded, projected_condition=attention_condition)
        residual = x
        # Where tuned, one epilogue kernel gates the attention output, projects it, applies the adaLN-zero gate
        # and adds the residual. Masked rows hold residual plus update until the transition's masked residual
        # zeroes them.
        x = self.mha(
            attended,
            pair,
            mask,
            single_embedding=condition,
            attn_metadata=metadata,
            mask_bias=mask_bias,
            buffers=buffers,
            residual=residual,
            projection_stream=projection_stream,
        )

        if projection_stream is not None:
            transition_condition.record_stream(torch.cuda.current_stream(x.device))
        residual = x
        x = self.transition(
            x,
            condition,
            mask=mask,
            excluded=excluded,
            mask_value=value_mask,
            projected_condition=transition_condition,
        )
        return _apply_masked_residual(x, residual, mask, value_mask)


class PairUpdateBlock(nn.Module):
    """Sequence-to-pair injection, triangle multiplication, and pair transition.

    A :class:`PrecomputedPairMasks` bundle supplies the outgoing and incoming
    trimul row lengths so every pair-update layer avoids repeating mask
    reductions. Passing ``enable_fp8=True`` forwards FP8 opt-in to both TriMul
    and ``PairTransition`` (even when ``use_tri_mult=False``); ``PairTransition``
    stays on BF16 when its E4M3 variant is unavailable. ``pair_subbatch`` caps the designs one pair-update
    wave holds; ``None`` sizes waves from the pair track (:func:`pair_subbatch_size`).
    """

    def __init__(
        self,
        layer_idx: int,
        token_dim: int,
        pair_dim: int,
        trimul_hidden_dim: int,
        pair_transition_expansion: int,
        pair_mask_left_aligned: bool,
        trimul_high_precision: bool,
        eps: float,
        dtype: torch.dtype,
        pair_write: Literal["sum", "hadamard"] = "sum",
        use_tri_mult: bool = True,
        trimul_bias: bool = True,
        enable_fp8: bool = False,
        pair_subbatch: int | None = None,
    ) -> None:
        super().__init__()
        if pair_write not in ("sum", "hadamard"):
            raise ValueError(f"pair_write must be 'sum' or 'hadamard', got {pair_write!r}")
        if pair_subbatch is not None and pair_subbatch < 1:
            raise ValueError(f"pair_subbatch must be positive or None, got {pair_subbatch}")
        self.pair_subbatch = pair_subbatch
        self.pair_write = pair_write
        self.pair_mask_left_aligned = pair_mask_left_aligned
        self.use_tri_mult = use_tri_mult
        self.layer_norm_in = nn.LayerNorm(token_dim, eps=eps, dtype=dtype)
        self.linear_x = nn.Linear(token_dim, 2 * pair_dim, bias=False, dtype=dtype)
        trimul_kwargs = {
            "layer_idx": layer_idx,
            "dim": pair_dim,
            "hidden_dim": trimul_hidden_dim,
            "eps": eps,
            "bias_flags": {
                "p_in": trimul_bias,
                "g_in": trimul_bias,
                "p_out": trimul_bias,
                "g_out": trimul_bias,
            },
            "norm_bias": trimul_bias,
            "dtype": dtype,
            "high_precision": trimul_high_precision,
            "enable_fp8": enable_fp8,
            "mean_normalization": False,
            "pair_mask_left_aligned": pair_mask_left_aligned,
        }
        if use_tri_mult:
            self.tri_mult_out = TriangleMultiplicationNode(
                multiplication_type=TriangleMultiplicationNodeType.OUTGOING, **trimul_kwargs
            )
            self.tri_mult_in = TriangleMultiplicationNode(
                multiplication_type=TriangleMultiplicationNodeType.INCOMING, **trimul_kwargs
            )
        self.transition_out = PairTransition(
            c_z=pair_dim,
            n=pair_transition_expansion,
            eps=eps,
            dtype=dtype,
            auto_chunk_policy=CHUNK_REGISTRY.get(PAIR_TRANSITION),
            enable_fp8=enable_fp8,
        )
        self.pair_injection = PairInjection(
            pair_dim=pair_dim,
            pair_write=pair_write,
            dtype=dtype or torch.bfloat16,
        )

    def _masked_residual(
        self,
        pair: torch.Tensor,
        update: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Accumulate ``update`` into ``pair`` and re-apply ``mask``.

        The Triton kernel accepts the strided ``update`` a token-padded trimul
        returns. ``pair`` must be storage this update owns, because both the
        fused path and the eager fallback accumulate in place.
        """
        fused = fused_masked_residual(pair, update, mask)
        if fused is not None:
            return fused
        return pair.add_(update).masked_fill_(~mask.bool(), 0)

    def forward(
        self,
        single: torch.Tensor,
        pair: torch.Tensor,
        mask: torch.Tensor,
        trimul_metadata: TriangleMultiplicationMetadata,
        precomputed_masks: PrecomputedPairMasks | None = None,
        precomputed_single_masks: PrecomputedSingleMasks | None = None,
        *,
        inplace_pair: bool = False,
        pair_scratch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Inject the single track into the pair, then run triangle multiplication and the pair transition.

        ``precomputed_masks.value_mask`` and ``precomputed_single_masks.excluded``, when a trunk
        computed them once, replace this block's own mask conversions. Designs are independent, so a batch
        that :func:`pair_subbatch_size` splits runs in waves of designs that write one output, which bounds
        the update's activations by the wave. The waves depend only on ``(B, N)``, so a CUDA graph
        captures them as it does one pass.

        Args:
            inplace_pair: Write the pair-injection step back into ``pair`` when the caller already
                owns mutable storage for it. Defaults to False so caller inputs stay untouched.
            pair_scratch: Optional caller-owned scratch buffer disjoint from ``pair`` (and from the
                allocated pair buffer) that the outgoing KF triangle multiplication may write into
                before incoming ping-pongs back. Ignored if it overlaps ``pair`` when ``inplace_pair``
                is False.
        """
        if torch.is_grad_enabled():
            raise RuntimeError("BioIR blocks require no_grad or inference_mode; use native blocks for gradients")
        args = (single, pair, mask, trimul_metadata, precomputed_masks, precomputed_single_masks)
        batch = pair.shape[0]
        wave = pair_subbatch_size(batch, pair.shape[1], self.pair_subbatch)
        if wave == batch:
            return self._forward_wave(*args, inplace_pair=inplace_pair, pair_scratch=pair_scratch)
        # Contiguous like the single-wave path's output, whatever the input's strides.
        output = (
            pair
            if inplace_pair and pair.is_contiguous()
            else torch.empty_like(pair, memory_format=torch.contiguous_format)
        )
        for start in range(0, batch, wave):
            stop = min(start + wave, batch)
            output[start:stop].copy_(self._forward_wave(*(_batch_rows(arg, batch, start, stop) for arg in args)))
        return output

    def _forward_pre_transition(
        self,
        single: torch.Tensor,
        pair: torch.Tensor,
        mask: torch.Tensor,
        trimul_metadata: TriangleMultiplicationMetadata,
        precomputed_masks: PrecomputedPairMasks | None = None,
        precomputed_single_masks: PrecomputedSingleMasks | None = None,
        *,
        inplace_pair: bool = False,
        pair_scratch: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run pair injection and triangle multiplications for a single wave, stopping before ``transition_out``."""
        if torch.is_grad_enabled():
            raise RuntimeError("BioIR blocks require no_grad or inference_mode; use native blocks for gradients")
        return self._forward_wave_pre_transition(
            single,
            pair,
            mask,
            trimul_metadata,
            precomputed_masks,
            precomputed_single_masks,
            inplace_pair=inplace_pair,
            pair_scratch=pair_scratch,
        )

    def _forward_wave(
        self,
        single: torch.Tensor,
        pair: torch.Tensor,
        mask: torch.Tensor,
        trimul_metadata: TriangleMultiplicationMetadata,
        precomputed_masks: PrecomputedPairMasks | None,
        precomputed_single_masks: PrecomputedSingleMasks | None,
        *,
        inplace_pair: bool = False,
        pair_scratch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """:meth:`forward` on designs that run as one wave."""
        buf_a, pair_mask_value = self._forward_wave_pre_transition(
            single,
            pair,
            mask,
            trimul_metadata,
            precomputed_masks,
            precomputed_single_masks,
            inplace_pair=inplace_pair,
            pair_scratch=pair_scratch,
        )
        return self.transition_out(buf_a, mask=pair_mask_value, residual=True, inplace=True)

    def _forward_wave_pre_transition(
        self,
        single: torch.Tensor,
        pair: torch.Tensor,
        mask: torch.Tensor,
        trimul_metadata: TriangleMultiplicationMetadata,
        precomputed_masks: PrecomputedPairMasks | None,
        precomputed_single_masks: PrecomputedSingleMasks | None,
        *,
        inplace_pair: bool = False,
        pair_scratch: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-wave pair injection and triangle multiplications, stopping before ``transition_out``."""
        pair_mask = (
            precomputed_masks.pair_mask if precomputed_masks is not None else mask.unsqueeze(-1) & mask.unsqueeze(-2)
        )
        pair_mask = pair_mask.to(torch.bool)

        # layer_norm_in and linear_x are row-independent, and pair_injection masks every invalid pair.
        row, column = self.linear_x(self.layer_norm_in(single)).chunk(2, dim=-1)
        pair_mask_value = precomputed_masks.value_mask if precomputed_masks is not None else None
        if pair_mask_value is None or pair_mask_value.dtype != pair.dtype:
            pair_mask_value = pair_mask.unsqueeze(-1).to(pair.dtype)

        # Produces storage this update owns (fresh by default, or caller-owned when
        # inplace_pair=True), so downstream ops ping-pong / accumulate without touching
        # any external pair tensor.
        buf_a = self.pair_injection(pair, row, column, pair_mask_value, inplace=inplace_pair)
        del row, column

        if self.use_tri_mult:
            if self.tri_mult_out.can_fuse_residual(buf_a):
                use_scratch = (
                    pair_scratch is not None
                    and not tensors_overlap(pair_scratch, buf_a)
                    and (inplace_pair or not tensors_overlap(pair_scratch, pair))
                    and not tensors_overlap(pair_scratch, pair_mask)
                    and not tensors_overlap(pair_scratch, pair_mask_value)
                    and self.tri_mult_out.kf_available
                    and self.tri_mult_in.can_fuse_residual(buf_a)
                    and self.tri_mult_in.kf_available
                )
                buf_b = self.tri_mult_out(
                    buf_a,
                    pair_mask,
                    trimul_metadata=trimul_metadata,
                    residual=True,
                    out=pair_scratch if use_scratch else None,
                )
            else:
                update = self.tri_mult_out(buf_a, pair_mask, trimul_metadata=trimul_metadata)
                buf_b = self._masked_residual(buf_a, update, pair_mask_value)
                del update
            if self.tri_mult_in.can_fuse_residual(buf_b):
                reuse_buf_a = self.tri_mult_in.kf_available and not tensors_overlap(buf_a, buf_b)
                out_buf = buf_a if reuse_buf_a else None
                if not reuse_buf_a:
                    del buf_a
                buf_a = self.tri_mult_in(
                    buf_b,
                    pair_mask,
                    trimul_metadata=trimul_metadata,
                    residual=True,
                    out=out_buf,
                )
                del buf_b, out_buf
            else:
                if not tensors_overlap(buf_a, buf_b):
                    del buf_a
                update = self.tri_mult_in(buf_b, pair_mask, trimul_metadata=trimul_metadata)
                buf_a = self._masked_residual(buf_b, update, pair_mask_value)
                del update, buf_b
        return buf_a, pair_mask_value


def with_cuda_graph(block: nn.Module, *, max_graphs: int = 1) -> CUDAGraphOptimizationTracker:
    """Warm, verify and replay an inference block using bounded exact-shape graphs.

    Tensor values (including masks) are refreshed on every call. Outputs own their
    storage. Capture failures use the same eager block and are logged by the runtime.
    Call ``reset()`` before changing weights or moving an already-captured module.
    """
    if max_graphs < 1:
        raise ValueError("max_graphs must be positive")
    return CUDAGraphOptimizationTracker(
        CUDAGraphOptimizationConfig(
            graph_optimization_mode=GraphOptimizationMode.CUDA_GRAPH_VIA_TORCH,
            num_graphs_max_for_this_module=max_graphs,
            verify_capture=True,
        ),
        inner_module=block,
    )
