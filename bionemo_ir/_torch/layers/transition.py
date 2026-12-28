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
"""Transition (feed-forward) layers.

Each layer runs a call on the first path that accepts it:

1. ``transition_mlp_w_norm``: the LayerNorm, both linears, the mask and the residual in one kernel
   (:class:`_LayerNormFusedPath`), where it ships for the layer's shape.
2. The LayerNorm, then ``transition_mlp``: both linears, the mask and the residual in one kernel with the hidden
   activation on chip.
3. The PyTorch modules.
"""

from collections.abc import Callable

import torch
import torch.nn as nn

from bionemo_ir._torch.custom_ops.conditioned_transition_mlp import get_conditioned_transition_mlp_op
from bionemo_ir._torch.custom_ops.dual_gemm_x_x import get_cute_dual_gemm_x_x_min_rows, get_cute_dual_gemm_x_x_op
from bionemo_ir._torch.custom_ops.gated_sigmoid import get_gated_sigmoid_op
from bionemo_ir._torch.custom_ops.transition_mlp import get_transition_mlp_op
from bionemo_ir._torch.custom_ops.transition_mlp_w_norm import (
    TransitionMlpWNormOp,
    TransitionMlpWNormPack,
    get_transition_mlp_w_norm_op,
    pack_weights,
)
from bionemo_ir._torch.layers.linear import Linear, WeightMode, WeightsLoadingConfig
from bionemo_ir._torch.layers.normalization import AdaLN, AdaLNNormType, FusedLayerNorm
from bionemo_ir._torch.utils import ChunkPolicy, chunk_apply, iter_chunks
from bionemo_ir._torch.utils.common import defer_weight_fold
from bionemo_ir._torch.utils.tensor import tensors_overlap
from bionemo_ir.dsl_kernels.triton.fused_swiglu import FusedSwiGLU
from bionemo_ir.runtime.buffers import PreallocatedBuffers


def _get_silu_projection_op(dtype: torch.dtype | None, K: int, N: int):
    """Resolve the no-intermediate SwiGLU projection when it ships."""
    resolved_dtype = dtype or torch.get_default_dtype()
    if resolved_dtype not in (torch.float16, torch.bfloat16) or not torch.cuda.is_available():
        return None
    return get_cute_dual_gemm_x_x_op(resolved_dtype, K=K, N=N, gate="silu")


def _refold_after_load_state_dict(layer: "_LayerNormFusedPath", *args: object) -> None:
    """Refold the weights ``load_state_dict`` loaded, as ``recursive_calling_load_weights`` does through the layer."""
    layer.post_load_weights()


def _align_mask_for_chunking(x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor | None:
    """Align ``mask`` to ``x``'s trailing axes via zero-copy views so chunking slices matching extents."""
    if mask is None or mask.ndim >= x.ndim:
        return mask
    if mask.ndim == x.ndim - 1:
        mask = mask.unsqueeze(-1)
    if mask.ndim < x.ndim:
        mask = mask.reshape(*((1,) * (x.ndim - mask.ndim)), *mask.shape)
    return mask


def _chunk_inplace(
    x: torch.Tensor,
    aligned_mask: torch.Tensor | None,
    dim: int,
    chunk_size: int,
    slice_fn: Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor],
) -> torch.Tensor:
    """Apply ``slice_fn`` over chunks of ``x`` along ``dim``, writing each result back in-place."""
    mask_dim = None
    if aligned_mask is not None:
        candidate = aligned_mask.ndim + (dim - x.ndim)
        if aligned_mask.shape[candidate] == x.shape[dim]:
            mask_dim = candidate
    for start, length in iter_chunks(x.shape[dim], chunk_size):
        part = x.narrow(dim, start, length)
        part_mask = aligned_mask if mask_dim is None else aligned_mask.narrow(mask_dim, start, length)
        updated = slice_fn(part, part_mask)
        if updated is not part:
            part.copy_(updated)
    return x


def _row_mask(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor | None:
    """``mask`` as the LayerNorm-fused kernel reads it: one value per row of ``x``, ``[*x.shape[:-1]]`` in its dtype.

    The unfused paths scale each row's update by ``mask``, with or without a trailing axis of size 1, broadcast over
    the rows. ``None`` for a mask that does not hold one value per row.
    """
    rows = x.shape[:-1]
    if mask.shape == rows and mask.dtype == x.dtype and mask.is_contiguous():
        return mask
    if mask.ndim == x.ndim and mask.shape[-1] == 1:
        mask = mask.squeeze(-1)
    if mask.ndim != len(rows) or any(size not in (1, count) for size, count in zip(mask.shape, rows, strict=True)):
        return None
    return mask.expand(rows).to(x.dtype).contiguous()


class _LayerNormFusedPath:
    """A transition layer's LayerNorm and both linears as one ``transition_mlp_w_norm`` kernel, where it ships.

    The kernel reads the input once and writes ``[x +] mask * update`` once. The layer folds the LayerNorm into
    the first linear's weights at construction and after a checkpoint load through :meth:`post_load_weights`.
    Inside a model constructor those preparations
    wait until the outermost scope exits, so the pack uses the final weights. A forward on another device or after
    a weight edit prepares the pack on demand. The kernel holds no activation beyond its output, so it takes a
    whole input that the layer's chunk policy would split.
    """

    _w_norm_op: TransitionMlpWNormOp | None
    _w_norm_pack: TransitionMlpWNormPack | None
    _w_norm_state: tuple[tuple[int, int], ...] | None
    _w_norm_activation: str

    def _w_norm_parts(self) -> tuple[nn.LayerNorm, Linear, Linear]:
        """The LayerNorm and the two linears the kernel runs."""
        raise NotImplementedError

    def _init_w_norm(self, op: TransitionMlpWNormOp | None, activation: str) -> None:
        """Take the kernel's op, ``None`` when it does not ship for the layer, and fold the weights for it."""
        self._w_norm_op = op
        self._w_norm_activation = activation
        self.post_load_weights()
        self.register_load_state_dict_post_hook(_refold_after_load_state_dict)

    def _w_norm_weight_state(self, parts: tuple[nn.LayerNorm, Linear, Linear]) -> tuple[tuple[int, int], ...] | None:
        """The weights of ``parts`` (:meth:`_w_norm_parts`): each one's address and in-place write count, or ``None``
        where versions are not tracked.

        A load into one child module, an in-place edit or a replaced parameter changes it. Inference tensors keep no
        version counter; for them the pack refolds only as :meth:`post_load_weights` and device moves do.
        """
        if self._w_norm_op is None:
            return None
        state = []
        try:
            for module in parts:
                parameters = module._parameters  # Module.__getattr__ costs about as much as the rest of the check
                for name in ("weight", "bias"):
                    weight = parameters.get(name)
                    if weight is not None:
                        state.append((weight.data_ptr(), weight._version))
        except RuntimeError:
            return None
        return tuple(state)

    @torch.no_grad()
    def _fold_w_norm_weights(self, device: torch.device | None = None) -> TransitionMlpWNormPack | None:
        """The weights folded on ``device`` (default: the first linear's), or ``None`` off the kernel, without them,
        or for weights the kernel cannot hold.

        The LayerNorm may still be on the CPU while the linears are on the GPU; the fold reads every weight on
        ``device``.
        """
        norm, linear_1, linear_2 = self._w_norm_parts()
        if self._w_norm_op is None or not (linear_1._weights_created and linear_2._weights_created):
            return None
        if device is None:
            device = linear_1.weight.device

        def on(weight: torch.Tensor | None) -> torch.Tensor | None:
            return None if weight is None else weight.to(device)

        try:
            ab_dtype = "e4m3" if self._w_norm_op.runs_e4m3 else "bf16"
            return pack_weights(
                on(norm.weight),
                on(norm.bias),
                on(linear_1.weight),
                on(linear_1.bias),
                on(linear_2.weight),
                on(linear_2.bias),
                activation=self._w_norm_activation,
                ab_dtype=ab_dtype,
            )
        except ValueError:
            # Weights the kernel cannot hold (beyond fp16's range where GEMM2 runs in fp16, or non-finite FP32
            # E4M3 scales), or ones it cannot check under graph capture: the unfused path.
            return None

    def post_load_weights(self) -> None:
        """Refold the LayerNorm-fused kernel's weights from the loaded ones."""
        if self._w_norm_op is not None and defer_weight_fold(self, self.post_load_weights):
            self._w_norm_pack = self._w_norm_state = None
            return
        self._w_norm_pack = self._fold_w_norm_weights()
        self._w_norm_state = self._w_norm_weight_state(self._w_norm_parts())

    def _apply(self, fn: Callable, recurse: bool = True) -> nn.Module:
        """Keep the folded pack and its weight state aligned across ``to()`` / ``cuda()`` / dtype transforms."""
        result = super()._apply(fn, recurse=recurse)
        if not recurse or getattr(self, "_w_norm_op", None) is None:
            return result
        parts = self._w_norm_parts()
        _, linear_1, linear_2 = parts
        if not (linear_1._weights_created and linear_2._weights_created):
            return result
        state = self._w_norm_weight_state(parts)
        if (
            state is not None
            and state == self._w_norm_state
            and (self._w_norm_pack is None or self._w_norm_pack.device == linear_1.weight.device)
        ):
            return result
        # Fold eagerly only when every weight sits on the same CUDA device; moving to CPU or meta
        # drops any stale GPU pack without running the CUDA-only fold on CPU.
        target = linear_1.weight.device
        if target.type != "cuda" or any(
            p.device != target
            for module in parts
            for name in ("weight", "bias")
            if (p := module._parameters.get(name)) is not None
        ):
            self._w_norm_pack = None
            self._w_norm_state = None
            return result
        self.post_load_weights()
        return result

    def _forward_w_norm(
        self, x: torch.Tensor, mask: torch.Tensor | None, *, residual: bool, inplace: bool = False
    ) -> torch.Tensor | None:
        """``mask * update``, or ``x`` plus it with ``residual``, from the kernel; ``None`` if it declines the call.

        With ``residual`` and ``inplace`` the kernel writes the sum into ``x``.
        """
        op = self._w_norm_op
        if op is None or (
            torch.is_grad_enabled() and (x.requires_grad or any(p.requires_grad for p in self.parameters()))
        ):
            return None
        row_mask = None if mask is None else _row_mask(x, mask)
        if (mask is not None and row_mask is None) or not op.accepts(x, row_mask):
            return None
        parts = self._w_norm_parts()
        pack = self._w_norm_pack
        state = self._w_norm_weight_state(parts)
        expected_ab_dtype = "e4m3" if op.runs_e4m3 else "bf16"
        if pack is None or pack.device != x.device or pack.ab_dtype != expected_ab_dtype or state != self._w_norm_state:
            pack = self._fold_w_norm_weights(x.device)
            if pack is None:
                return None
            # A fold under graph capture is filled only when the graph replays: this call uses it, later ones refold.
            if not torch.cuda.is_current_stream_capturing():
                self._w_norm_pack, self._w_norm_state = pack, state
        out = x if residual and inplace and not torch.is_grad_enabled() else None
        if out is not None and any(
            tensors_overlap(out, operand)
            for operand in (row_mask, getattr(pack, "image", None), getattr(pack, "vec", None))
        ):
            out = None
        return op.launch(x, row_mask, pack, parts[0].eps, residual=residual, out=out)


class Transition(_LayerNormFusedPath, nn.Module):
    def __init__(
        self,
        dim: int,
        hidden: int,
        out_dim: int | None = None,
        layer_idx: int = 0,
        eps: float = 1e-5,
        dtype: torch.dtype = None,
        skip_create_weights: bool = False,
        auto_chunk_policy: ChunkPolicy | None = None,
        normalize: bool = True,
    ):
        """SwiGLU feed-forward transition.

        A layer with its LayerNorm and an output as wide as its input runs as one ``transition_mlp_w_norm`` kernel
        where it ships for ``(dim, hidden)``; see :class:`_LayerNormFusedPath`.

        Args:
            normalize: If True (default), apply LayerNorm before the FFN.
                Set this to False when AdaLN (or no pre-norm)
                already ran outside the block.
        """
        super().__init__()
        if out_dim is None:
            out_dim = dim

        self.auto_chunk_policy = auto_chunk_policy
        self.normalize = normalize

        self.dtype = dtype
        self.hidden = hidden
        self.norm = nn.LayerNorm(dim, eps=eps, dtype=dtype) if normalize else None

        self.fused_fc2_fc1 = Linear(
            dim,
            2 * hidden,
            dtype=dtype,
            bias=False,
            skip_create_weights=skip_create_weights,
            weights_loading_config=WeightsLoadingConfig(weight_mode=WeightMode.FUSED_KV_LINEAR),
        )
        self._swiglu = FusedSwiGLU(d=self.hidden, three_way=False, dtype=dtype or torch.bfloat16)
        self.fc3 = Linear(hidden, out_dim, dtype=dtype, bias=False, skip_create_weights=skip_create_weights)
        # Both fused kernels write an output as wide as their input.
        op_dtype = dtype or torch.get_default_dtype()
        self._fused_mlp_ops = {
            (has_mask, has_residual): get_transition_mlp_op(
                op_dtype,
                width=dim,
                hidden=hidden,
                activation="silu_gate",
                has_bias=False,
                has_mask=has_mask,
                has_residual=has_residual,
            )
            for has_mask in (False, True)
            for has_residual in (False, True)
            if out_dim == dim
        }
        w_norm_op = None
        if normalize and out_dim == dim:
            w_norm_op = get_transition_mlp_w_norm_op(op_dtype, width=dim, hidden=hidden, activation="silu_gate")
        self._init_w_norm(w_norm_op, "silu_gate")

    def _w_norm_parts(self) -> tuple[nn.LayerNorm, Linear, Linear]:
        return self.norm, self.fused_fc2_fc1, self.fc3

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        *,
        residual: bool = False,
        inplace: bool = False,
    ) -> torch.Tensor:
        """The SwiGLU update, or ``x`` plus it when ``residual`` is set.

        Args:
            inplace: With ``residual``, write the sum into ``x`` as ``x += update`` would.
        """
        output = self._forward_w_norm(x, mask, residual=residual, inplace=inplace)
        if output is not None:
            return output
        policy = self.auto_chunk_policy
        if policy is None or not policy.should_chunk(x):
            return self._forward_slice(x, mask, residual=residual, inplace=inplace)
        dim = policy.dim if policy.dim >= 0 else x.ndim + policy.dim
        aligned_mask = _align_mask_for_chunking(x, mask)
        if residual and inplace:
            # Write each slice back directly; chunk_apply would allocate another full output.
            return _chunk_inplace(
                x,
                aligned_mask,
                dim,
                policy.chunk_size,
                lambda part, part_mask: self._forward_slice(part, part_mask, residual=True, inplace=True),
            )
        chunk_policy = policy if policy.dim < 0 else policy.replace(dim=dim - x.ndim)
        if self._fused_mlp_ops.get((mask is not None, residual)) is None:
            # Keep one full residual add when every slice stays unfused.
            update = chunk_apply(self._forward_impl, x, aligned_mask, policy=chunk_policy)
            return x + update if residual else update
        return chunk_apply(
            self._forward_slice, x, aligned_mask, policy=chunk_policy, residual=residual, inplace=inplace
        )

    def _forward_slice(
        self, x: torch.Tensor, mask: torch.Tensor | None, *, residual: bool, inplace: bool
    ) -> torch.Tensor:
        """Run one dense slice, including its residual, without rechecking the chunk policy."""
        output = self._forward_fused(x, mask, residual=residual, inplace=inplace)
        if output is not None:
            return output
        update = self._forward_impl(x, mask)
        if not residual:
            return update
        return x.add_(update) if inplace else x + update

    def _forward_fused(
        self, x: torch.Tensor, mask: torch.Tensor | None, *, residual: bool, inplace: bool
    ) -> torch.Tensor | None:
        """Normalize, then one kernel for the SwiGLU, ``fc3``, the mask and any residual.

        The hidden activation stays on chip. Returns ``None`` when the call needs the unfused path.
        """
        op = self._fused_mlp_ops.get((mask is not None, residual))
        if op is None:
            return None
        weights = (self.fused_fc2_fc1.weight, None, self.fc3.weight, None)
        if not op.accepts(x, mask, *weights):
            return None
        normed = x if self.norm is None else self.norm(x)
        if not residual:
            return op(normed, *weights, None, mask)
        output = op(normed, *weights, x, mask, out=x if inplace and x.is_contiguous() else None)
        if output is not None and inplace and output is not x:
            x.copy_(output)
            return x
        return output

    def _forward_impl(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.norm is not None:
            x = self.norm(x)
        x = self.fc3(self._swiglu(self.fused_fc2_fc1(x)))

        if mask is not None:
            if mask.ndim == x.ndim - 1:
                mask = mask.unsqueeze(-1)
            x = x * mask.to(dtype=x.dtype)
        return x


class ConditionedTransitionBlock(nn.Module):
    def __init__(
        self,
        dim_single: int,
        dim_single_cond: int,
        expansion_factor: int = 2,
        eps: float = 1e-5,
        dtype: torch.dtype = None,
        skip_create_weights: bool = False,
        using_silu: bool = False,
        norm_type: AdaLNNormType = "layer_norm",
        cond_norm_bias: bool = False,
        output_gate_bias_init: float | None = None,
    ):
        """Conditioned SwiGLU transition with AdaLN and gated output.

        Args:
            using_silu: If True, use 2-way SwiGLU; otherwise use 3-way.
            norm_type: AdaLN primary/condition norm (``layer_norm`` or
                ``rms_norm``).
            cond_norm_bias: Give the AdaLN condition norm a bias.
            output_gate_bias_init: If set, zero the output-gate weight and
                fill its bias (AdaLN-zero variants use ``-2.0``).
        """
        super().__init__()
        self.dtype = dtype

        self.dim_single = dim_single
        self.dim_single_cond = dim_single_cond
        self.expansion_factor = expansion_factor

        self.adaln = AdaLN(
            dim_single, dim_single_cond, eps=eps, dtype=dtype, norm_type=norm_type, cond_norm_bias=cond_norm_bias
        )
        self.dim_inner = int(dim_single * expansion_factor)
        self.using_silu = using_silu
        # Value rows, then gate rows, then (3-way only) the second value's rows.
        self.fused_swl_a_to_b = Linear(
            self.dim_single,
            (2 if using_silu else 3) * self.dim_inner,
            bias=False,
            dtype=dtype,
            skip_create_weights=skip_create_weights,
            weights_loading_config=WeightsLoadingConfig(
                weight_mode=WeightMode.FUSED_KV_LINEAR if using_silu else WeightMode.FUSED_QKV_LINEAR
            ),
        )
        self._swiglu = FusedSwiGLU(d=self.dim_inner, three_way=not using_silu, dtype=dtype or torch.bfloat16)
        self.b_to_a = Linear(
            self.dim_inner, self.dim_single, bias=False, dtype=dtype, skip_create_weights=skip_create_weights
        )
        # The SwiGLU MLP runs on one kernel path: the fused transition op, which keeps the hidden
        # activation on chip where a config ships for this width, or else, for a 2-way SwiGLU, the
        # dual GEMM for the gated projection ahead of b_to_a. Below the dual GEMM's tuned row count,
        # where its fixed cost dominates, the separate projection and SwiGLU pass run instead.
        self._fused_mlp_op = get_transition_mlp_op(
            dtype or torch.get_default_dtype(),
            width=self.dim_single,
            hidden=self.dim_inner,
            activation="silu_gate" if using_silu else "silu_gate_3way",
            has_bias=False,
            has_mask=False,
            has_residual=False,
        )
        self._dual_gemm_silu_op = None
        self._dual_gemm_min_rows = 0
        if using_silu:
            self._dual_gemm_silu_op = _get_silu_projection_op(dtype, K=self.dim_single, N=self.dim_inner)
            if self._dual_gemm_silu_op is not None:
                self._dual_gemm_min_rows = get_cute_dual_gemm_x_x_min_rows(K=self.dim_single, N=self.dim_inner)

        self.output_projection = Linear(
            self.dim_single_cond, self.dim_single, bias=True, dtype=dtype, skip_create_weights=skip_create_weights
        )
        if output_gate_bias_init is not None and not skip_create_weights:
            nn.init.zeros_(self.output_projection.weight)
            nn.init.constant_(self.output_projection.bias, output_gate_bias_init)
        self._gated_sigmoid_op = get_gated_sigmoid_op(
            dtype or torch.get_default_dtype(),
            N=self.dim_single,
            K=self.dim_single_cond,
        )
        self._conditioned_op = get_conditioned_transition_mlp_op(
            dtype or torch.get_default_dtype(),
            width=self.dim_single,
            hidden=self.dim_inner,
            activation="silu_gate" if using_silu else "silu_gate_3way",
            eps=eps,
            norm_type=norm_type,
        )

    def fused_condition(
        self, s: torch.Tensor, scale: torch.Tensor | None = None, shift: torch.Tensor | None = None
    ) -> torch.Tensor | None:
        """Project a step-invariant ``s`` into the fused kernel's per-row table, or ``None`` without the kernel.

        Args:
            s: ``[..., d_cond]`` conditioning, one row per atom.
            scale, shift: The AdaLN's ``project_condition(s)`` halves, if already projected.

        Returns:
            ``[rows, 3 d]`` contiguous ``[sigmoid(scale), shift, sigmoid(s Wo^T + bo)]`` in ``s``'s dtype, for
            :meth:`forward`'s ``fused_condition``. It is built whenever the block has the kernel, so a captured
            graph's inputs keep one structure even where the kernel declines a call and the block runs unfused.
        """
        if self._conditioned_op is None:
            return None
        if scale is None or shift is None:
            scale, shift = self.adaln.project_condition(s).split([self.dim_single, self.dim_single], dim=-1)
        gate = torch.nn.functional.linear(s, self.output_projection.weight, self.output_projection.bias)
        cond = torch.cat([torch.sigmoid(scale), shift, torch.sigmoid(gate)], dim=-1)
        return cond.to(s.dtype).reshape(-1, 3 * self.dim_single).contiguous()

    def run_fused(self, a: torch.Tensor, fused_condition: torch.Tensor) -> torch.Tensor | None:
        """``a + gate * MLP(AdaLN(a))`` in one kernel from :meth:`fused_condition`, or ``None`` if it can't run."""
        if self._conditioned_op is None:
            return None
        return self._conditioned_op(a, self.fused_swl_a_to_b.weight, self.b_to_a.weight, fused_condition)

    def forward(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        buffers: PreallocatedBuffers | None = None,
        buffer_key: str = "cond_trans_adaln",
        mask: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        excluded: torch.Tensor | None = None,
        mask_value: torch.Tensor | None = None,
        projected_condition: torch.Tensor | None = None,
        fused_condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            a: [B, I, d]
            s: [B, I, d_cond]
            buffers: optional preallocated buffer dict, forwarded to AdaLN.
            buffer_key: key into ``buffers`` for the AdaLN output tensor.
            mask: optional binary mask ``[B, I]`` applied after AdaLN and
                after the output gate.
            residual: optional tensor shaped like ``a``, added to the output.
            excluded: optional ``~mask`` as a bool ``[B, I, 1]`` for the
                AdaLN, precomputed by a caller that masks many layers.
            mask_value: optional ``mask`` as ``[B, I, 1]`` in ``a``'s dtype,
                precomputed likewise; the output gate then skips its cast.
            projected_condition: the AdaLN's ``project_condition(s)``,
                precomputed.
            fused_condition: :meth:`fused_condition` of ``s``, ``[A, 3d]``,
                where row ``r`` of ``a`` takes row ``r % A``. With
                ``residual`` ``a`` and no mask, the block runs as one kernel.

        Returns:
            a: [B, I, d]
        """
        if fused_condition is not None and residual is a and mask is None:
            out = self.run_fused(a, fused_condition)
            if out is not None:
                return out
        a = self.adaln(
            a,
            s,
            buffers=buffers,
            buffer_key=buffer_key,
            mask=mask,
            excluded=excluded,
            projected_condition=projected_condition,
        )
        a = self._swiglu_mlp(a)

        # The gated-sigmoid op broadcasts `s` (gate) across the multiplicity
        # dim of `a` when their leading shapes differ, and applies the mask and
        # residual in the same pass. Without a residual, reuse the AdaLN output
        # buffer: the MLP consumed it above. A residual sum outlives the next
        # block's AdaLN, so it gets its own tensor.
        output = buffers.get(buffer_key) if buffers is not None and residual is None else None
        return self._gated_sigmoid_op(
            s,
            self.output_projection.weight,
            a,
            self.output_projection.bias,
            output=output,
            residual=residual,
            mask=mask if mask_value is None else mask_value,
        )

    def _swiglu_mlp(self, a: torch.Tensor) -> torch.Tensor:
        """``b_to_a(swiglu(fused_swl_a_to_b(a)))`` on the chosen kernel path, else unfused."""
        weight = self.fused_swl_a_to_b.weight
        if self._fused_mlp_op is not None:
            # The op declines, with None, any call it cannot run; a is already computed, so no accepts() first.
            output = self._fused_mlp_op(a, weight, None, self.b_to_a.weight, None, None, None)
            if output is not None:
                return output
        if self._dual_gemm_silu_op is not None and a.numel() >= self._dual_gemm_min_rows * self.dim_single:
            # The dual GEMM gates its first weight; the projection holds value rows, then gate rows.
            b = self._dual_gemm_silu_op(a, weight[self.dim_inner :], weight[: self.dim_inner], gate="silu")
        else:
            b = self._swiglu(self.fused_swl_a_to_b(a))
        return self.b_to_a(b)


class _ReluTransition(_LayerNormFusedPath, nn.Module):
    """``linear_2(relu(linear_1(LayerNorm(x))))``, both linears with biases, over ``[..., width]``.

    The body :class:`PairTransition` and :class:`MSATransition` share. It runs as one ``transition_mlp_w_norm`` kernel
    where it ships for ``(width, n * width)``; see :class:`_LayerNormFusedPath`.
    """

    def __init__(
        self,
        width: int,
        n: int,
        layer_norm: nn.Module,
        *,
        dtype: torch.dtype | None,
        skip_create_weights: bool,
        enable_fp8: bool = False,
    ) -> None:
        super().__init__()
        self.dtype = dtype
        self.n = n
        self._width = width
        self.enable_fp8 = enable_fp8

        self.layer_norm = layer_norm
        self.linear_1 = Linear(width, n * width, bias=True, dtype=dtype, skip_create_weights=skip_create_weights)
        self.linear_2 = Linear(n * width, width, bias=True, dtype=dtype, skip_create_weights=skip_create_weights)
        self.relu = nn.ReLU()
        op_dtype = dtype or torch.get_default_dtype()
        self._fused_mlp_ops = {
            has_residual: get_transition_mlp_op(op_dtype, width=width, hidden=n * width, has_residual=has_residual)
            for has_residual in (False, True)
        }
        self._init_w_norm(
            get_transition_mlp_w_norm_op(
                op_dtype, width=width, hidden=n * width, activation="relu", allow_e4m3=enable_fp8
            ),
            "relu",
        )

    def _w_norm_parts(self) -> tuple[nn.LayerNorm, Linear, Linear]:
        return self.layer_norm, self.linear_1, self.linear_2

    def _forward_fused(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None,
        *,
        residual: bool,
        inplace: bool = False,
    ) -> torch.Tensor | None:
        """LayerNorm, then one ``transition_mlp`` kernel for both linears, the mask and any residual; ``None`` if
        declined.

        The hidden activation stays on chip, which saves most of the layer's DRAM traffic. The op takes masked calls
        only.
        """
        if torch.is_grad_enabled() and (x.requires_grad or any(p.requires_grad for p in self.parameters())):
            return None
        op = self._fused_mlp_ops[residual]
        weights = (self.linear_1.weight, self.linear_1.bias, self.linear_2.weight, self.linear_2.bias)
        if op is None or mask is None or not op.accepts(x, mask, *weights):
            return None
        normed = self.layer_norm(x)
        if not residual:
            return op(normed, *weights, None, mask)
        if (
            inplace
            and not torch.is_grad_enabled()
            and x.is_contiguous()
            and not any(tensors_overlap(x, operand) for operand in (normed, mask, *weights))
        ):
            output = op(normed, *weights, x, mask, out=x)
            if output is not None:
                return output
        return op(normed, *weights, x, mask, out=None)


class PairTransition(_ReluTransition):
    def __init__(
        self,
        c_z: int,
        n: int,
        eps: float = 1e-5,
        dtype: torch.dtype = None,
        skip_create_weights: bool = False,
        auto_chunk_policy: ChunkPolicy | None = None,
        enable_fp8: bool = False,
    ):
        """ReLU pair transition ``linear_2(relu(linear_1(LayerNorm(z))))`` over ``[*, N, N, c_z]``.

        It runs as one ``transition_mlp_w_norm`` kernel where it ships for ``(c_z, n * c_z)``; see
        :class:`_LayerNormFusedPath`.

        Args:
            c_z: Pair channel width.
            n: Hidden expansion ratio (hidden width is ``n * c_z``).
            eps: LayerNorm epsilon.
            dtype: Weight dtype; ``None`` uses PyTorch's default.
            skip_create_weights: Defer weight allocation until weights are loaded.
            auto_chunk_policy: Optional chunking policy for the unfused fallback path.
            enable_fp8: Opt-in FP8 E4M3 operand path (changes numerics). Selects E4M3 on SM90, SM100, and SM120
                ``(c_z=384, n * c_z=768)`` when the config specifies E4M3 and E4M3 images are
                available; otherwise stays on BF16.
        """
        super().__init__(
            c_z,
            n,
            FusedLayerNorm(c_z, eps=eps, dtype=dtype),
            dtype=dtype,
            skip_create_weights=skip_create_weights,
            enable_fp8=enable_fp8,
        )
        self.c_z = c_z
        self.auto_chunk_policy = auto_chunk_policy

    def _chunk_inplace_safe(self, z: torch.Tensor, mask: torch.Tensor | None) -> bool:
        """Whether chunked residual updates can overwrite ``z`` slice by slice without changing shape or dtype."""
        if not z.is_contiguous():
            return False
        compute_dtype = (
            torch.get_autocast_dtype(z.device.type)
            if torch.is_autocast_enabled(z.device.type)
            else (
                self.linear_2.weight.dtype
                if self.linear_2._weights_created
                else (self.dtype or torch.get_default_dtype())
            )
        )
        if z.dtype != compute_dtype:
            return False
        if mask is None:
            return True
        if tensors_overlap(z, mask):
            return False
        mask_shape = (*mask.shape, 1) if mask.ndim == z.ndim - 1 else tuple(mask.shape)
        try:
            return torch.broadcast_shapes(z.shape, mask_shape) == z.shape
        except RuntimeError:
            return False

    def forward(
        self,
        z: torch.Tensor,
        mask: torch.Tensor | None = None,
        *,
        residual: bool = False,
        inplace: bool = False,
    ) -> torch.Tensor:
        """The masked MLP update, or ``z`` plus it when ``residual`` is set.

        Args:
            z: Pair activation tensor of shape ``[..., c_z]``.
            mask: Optional validity mask broadcastable to ``z``.
            residual: When ``True``, add the masked transition update to ``z``.
            inplace: With ``residual`` (and when gradients are disabled), write the sum into ``z`` when ``z`` is
                contiguous and neither the mask nor dtype promotion changes ``z``'s shape or dtype.
        """
        can_inplace = inplace and not torch.is_grad_enabled()
        output = self._forward_w_norm(z, mask, residual=residual, inplace=can_inplace)
        if output is not None:
            return output
        policy = self.auto_chunk_policy
        if policy is None or not policy.should_chunk(z):
            return self._forward_slice(z, mask, residual=residual, inplace=can_inplace)
        dim = policy.dim if policy.dim >= 0 else z.ndim + policy.dim
        aligned_mask = _align_mask_for_chunking(z, mask)
        if residual and can_inplace and self._chunk_inplace_safe(z, aligned_mask):
            # Write each slice back directly; chunk_apply would allocate another full output.
            return _chunk_inplace(
                z,
                aligned_mask,
                dim,
                policy.chunk_size,
                lambda part, part_mask: self._forward_slice(part, part_mask, residual=True, inplace=True),
            )
        chunk_policy = policy if policy.dim < 0 else policy.replace(dim=dim - z.ndim)
        return chunk_apply(self._forward_slice, z, aligned_mask, policy=chunk_policy, residual=residual, inplace=False)

    def _forward_slice(
        self,
        z: torch.Tensor,
        mask: torch.Tensor | None,
        *,
        residual: bool,
        inplace: bool = False,
    ) -> torch.Tensor:
        """Run a dense slice through the fused kernel, or ordinary linears when it declines."""
        output = self._forward_fused(z, mask, residual=residual, inplace=inplace)
        return output if output is not None else self._forward_impl(z, mask, residual=residual, inplace=inplace)

    def _forward_impl(
        self,
        z: torch.Tensor,
        mask: torch.Tensor | None,
        *,
        residual: bool = False,
        inplace: bool = False,
    ) -> torch.Tensor:
        old_z = z
        no_grad = not torch.is_grad_enabled()
        # [*, N_res, N_res, C_z]
        z = self.layer_norm(z)

        # [*, N_res, N_res, C_hidden]
        z = self.linear_1(z)
        z = z.relu_() if no_grad else self.relu(z)

        # [*, N_res, N_res, C_z]
        z = self.linear_2(z)
        if mask is not None:
            if mask.ndim == z.ndim - 1:
                mask = mask.unsqueeze(-1)
            mask_value = mask.to(dtype=z.dtype)
            mask_fits = mask_value.ndim == 0 or (
                mask_value.ndim <= z.ndim
                and all(m in (1, s) for m, s in zip(mask_value.shape, z.shape[-mask_value.ndim :], strict=True))
            )
            if no_grad and mask_fits:
                z.mul_(mask_value)
            else:
                z = z * mask_value
        if residual:
            if inplace and no_grad and old_z.is_contiguous() and z.shape == old_z.shape and z.dtype == old_z.dtype:
                return old_z.add_(z)
            z = z + old_z

        return z


class MSATransition(_ReluTransition):
    def __init__(
        self,
        c_m: int,
        n: int,
        eps: float = 1e-5,
        dtype: torch.dtype = None,
        skip_create_weights: bool = False,
    ) -> None:
        """ReLU MSA transition ``linear_2(relu(linear_1(LayerNorm(m))))`` over ``[*, S, N, c_m]``.

        It runs as one ``transition_mlp_w_norm`` kernel where it ships for ``(c_m, n * c_m)``; see
        :class:`_LayerNormFusedPath`.
        """
        super().__init__(
            c_m,
            n,
            nn.LayerNorm(c_m, eps=eps, dtype=dtype),
            dtype=dtype,
            skip_create_weights=skip_create_weights,
        )
        self.c_m = c_m

    def forward(self, m: torch.Tensor, mask: torch.Tensor, *, residual: bool = False) -> torch.Tensor:
        """The masked MLP update, or ``m`` plus it when ``residual`` is set."""
        output = self._forward_w_norm(m, mask, residual=residual)
        if output is None:
            output = self._forward_fused(m, mask, residual=residual)
        if output is not None:
            return output
        output = self._forward_impl(m, mask)
        return m + output if residual else output

    def _forward_impl(self, m: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask = mask.unsqueeze(-1)
        m = self.layer_norm(m)
        m = self.linear_1(m)
        m = self.relu(m)
        m = self.linear_2(m)
        return m * mask
