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

import contextlib
import threading
import weakref
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from bionemo_ir._torch.attention_backend import AttentionMetadata
from bionemo_ir._torch.attention_backend.utils import PrecomputedSingleMasks, precompute_single_masks
from bionemo_ir._torch.layers.attention import AttentionPairBias, _pad_keys
from bionemo_ir._torch.layers.normalization import AdaLN, FusedLayerNorm
from bionemo_ir._torch.layers.sequence_local_atom import build_local_attn_metadata, to_blocks
from bionemo_ir._torch.layers.transition import ConditionedTransitionBlock
from bionemo_ir._torch.utils import recursive_calling_load_weights
from bionemo_ir.configs import BaseConfig
from bionemo_ir.dsl_kernels.triton.fused_layer_norm_transpose import layer_norm_transpose
from bionemo_ir.dsl_kernels.triton.fused_token_cond import (
    build_transition_cond,
    prepare_transition_cond_builder,
)
from bionemo_ir.runtime.buffers import PreallocatedBuffers


def _invalidate_folded_weights_hook(module: nn.Module, *_args: object) -> None:
    """Picklable ``load_state_dict`` post-hook that drops folded-weight caches."""
    module._invalidate_folded_weights()  # type: ignore[operator]


class _PairBiasMegaCacheMixin:
    """Picklable per-module cache lifecycle for folded pair-bias mega-weights and offsets."""

    def _init_bias_mega_cache(self) -> None:
        self._bias_mega_lock = threading.Lock()
        self._bias_mega_gen = 0
        self._bias_mega_cache: (
            tuple[
                _ParamCacheKey,
                torch.Tensor,
                torch.Tensor | None,
                tuple[torch.cuda.Stream, torch.cuda.Event] | None,
            ]
            | None
        ) = None
        self.register_load_state_dict_post_hook(_invalidate_folded_weights_hook)  # type: ignore[attr-defined]

    def __getstate__(self) -> dict[str, object]:
        state = dict(super().__getstate__())  # type: ignore[misc]
        state.pop("_bias_mega_lock", None)
        state["_bias_mega_cache"] = None
        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        super().__setstate__(state)  # type: ignore[misc]
        self._bias_mega_lock = threading.Lock()
        self._bias_mega_gen = getattr(self, "_bias_mega_gen", 0)
        self._bias_mega_cache = None

    def _invalidate_folded_weights(self) -> None:
        with self._bias_mega_lock:
            self._bias_mega_gen += 1
            self._bias_mega_cache = None

    def post_load_weights(self) -> None:
        """Drop cached folded pair-bias weights so the next forward rebuilds them.

        Call this after out-of-band ``.data`` mutations that bypass PyTorch's
        parameter version counter.
        """
        self._invalidate_folded_weights()

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True):
        self._invalidate_folded_weights()
        return super()._apply(fn, recurse=recurse)  # type: ignore[misc]

    def _get_or_build_bias_mega_weights(
        self,
        layers: Sequence[nn.Module],
        *,
        attn_attr: str,
        build_weight: Callable[..., torch.Tensor],
        build_offset: Callable[..., torch.Tensor | None],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        param = getattr(layers[0], attn_attr).proj_z[-1].weight
        capturing = _is_device_stream_capturing(param.device)
        params = None if capturing or torch.is_grad_enabled() else _bias_projection_params(layers, attn_attr=attn_attr)
        cache_key = None if params is None else _params_cache_key(params)
        gen = -1
        if cache_key is not None and params is not None:
            with self._bias_mega_lock:
                gen = self._bias_mega_gen
                cached = self._bias_mega_cache
                if cached is not None and _params_cache_matches(cached[0], cache_key[0], params):
                    _sync_cuda_cache_consumer((cached[1], cached[2]), cached[3])
                    return cached[1], cached[2]
        with torch.autocast(device_type=param.device.type, enabled=False):
            w_mega = build_weight(layers, attn_attr=attn_attr)
            bias_offset = build_offset(layers, attn_attr=attn_attr)
        if cache_key is not None:
            ready = _record_cuda_cache_ready((w_mega, bias_offset))
            with self._bias_mega_lock:
                if self._bias_mega_gen == gen:
                    self._bias_mega_cache = (cache_key, w_mega, bias_offset, ready)
        return w_mega, bias_offset


def _record_cuda_cache_ready(
    tensors: Iterable[torch.Tensor | None],
) -> tuple[torch.cuda.Stream, torch.cuda.Event] | None:
    """Record a completion event on the producing CUDA stream for cached folded tensors."""
    device = next((tensor.device for tensor in tensors if tensor is not None and tensor.is_cuda), None)
    if device is None:
        return None
    stream = torch.cuda.current_stream(device)
    event = torch.cuda.Event()
    event.record(stream)
    return stream, event


def _sync_cuda_cache_consumer(
    tensors: Iterable[torch.Tensor | None],
    ready: tuple[torch.cuda.Stream, torch.cuda.Event] | None,
) -> None:
    """Synchronize cross-stream reads of cached CUDA tensors and extend allocator lifetime."""
    if ready is None:
        return
    producer_stream, event = ready
    device = next((tensor.device for tensor in tensors if tensor is not None and tensor.is_cuda), None)
    if device is None:
        return
    consumer_stream = torch.cuda.current_stream(device)
    if consumer_stream != producer_stream:
        consumer_stream.wait_event(event)
        for tensor in tensors:
            if tensor is not None and tensor.is_cuda:
                tensor.record_stream(consumer_stream)


_ParamFingerprint = tuple[int, int, tuple[int, ...], tuple[int, ...], torch.dtype]
_ParamCacheKey = tuple[tuple[_ParamFingerprint, ...], tuple[weakref.ref[torch.Tensor], ...]]


def _is_device_stream_capturing(device: torch.device) -> bool:
    """Return whether ``device``'s current CUDA stream is capturing a graph."""
    if device.type != "cuda":
        return False
    with torch.cuda.device(device):
        return torch.cuda.is_current_stream_capturing()


def _params_fingerprint(params: Sequence[torch.Tensor]) -> tuple[_ParamFingerprint, ...] | None:
    """Return ``(data_ptr, _version, shape, stride, dtype)`` for each tracked parameter."""
    try:
        return tuple(
            (param.data_ptr(), param._version, tuple(param.shape), tuple(param.stride()), param.dtype)
            for param in params
        )
    except RuntimeError:
        return None


def _params_cache_key(params: Sequence[torch.Tensor]) -> _ParamCacheKey | None:
    """Return metadata and weak identities for ``params``, or ``None`` if any parameter is untracked."""
    meta = _params_fingerprint(params)
    if meta is None:
        return None
    return meta, tuple(weakref.ref(param) for param in params)


def _params_cache_matches(
    cached_key: _ParamCacheKey,
    live_meta: tuple[_ParamFingerprint, ...],
    live_params: Sequence[torch.Tensor],
) -> bool:
    """Return whether ``live_params`` match ``cached_key`` by metadata and live object identity."""
    cached_meta, cached_refs = cached_key
    return (
        cached_meta == live_meta
        and len(cached_refs) == len(live_params)
        and all(ref() is param for ref, param in zip(cached_refs, live_params, strict=True))
    )


def _bias_projection_params(
    layers: Sequence[nn.Module], attn_attr: str = "pair_bias_attn"
) -> tuple[torch.Tensor, ...] | None:
    """Collect the LayerNorm and projection parameter tensors read by pair-bias folding."""
    params: list[torch.Tensor] = []
    try:
        for layer in layers:
            proj_z = layer._modules[attn_attr]._modules["proj_z"]
            mods = proj_z._modules
            if len(mods) > 1:
                ln_params = mods["0"]._parameters
                w_ln = ln_params.get("weight")
                if w_ln is not None:
                    params.append(w_ln)
                beta = ln_params.get("bias")
                if beta is not None:
                    params.append(beta)
                w_proj = mods[str(len(mods) - 1)]._parameters["weight"]
            else:
                w_proj = mods["0"]._parameters["weight"]
            if w_proj is None:
                return None
            params.append(w_proj)
    except KeyError:
        return None
    return tuple(params)


def bias_projection_weight_state(
    layers: Sequence[nn.Module], attn_attr: str = "pair_bias_attn"
) -> tuple[_ParamFingerprint, ...] | None:
    """Return ``(data_ptr, _version, shape, stride, dtype)`` for every parameter read by pair-bias folding.

    Args:
        layers: Transformer layers whose ``getattr(layer, attn_attr).proj_z``
            module sequence holds either a single linear projection or a leading
            LayerNorm followed by a linear projection.
        attn_attr: Attribute name of the pairwise-bias attention module on each
            layer (for example, ``"pair_bias_attn"`` or ``"mha"``).

    Returns:
        Tuple of ``(data_ptr, _version, shape, stride, dtype)`` entries for
        each LayerNorm weight, optional LayerNorm bias, and projection weight
        in ``layers``, or ``None`` when any parameter is untracked (such as an
        inference tensor) or the expected module layout is absent. Direct
        ``.data`` mutations bypass PyTorch's ``_version`` counter and require
        calling ``post_load_weights()``.
    """
    params = _bias_projection_params(layers, attn_attr=attn_attr)
    return None if params is None else _params_fingerprint(params)


def build_bias_mega_weight(
    layers: Sequence[nn.Module], attn_attr: str = "pair_bias_attn", dtype: torch.dtype | None = None
) -> torch.Tensor:
    """Fold LayerNorm gamma into pair-bias weights and stack them.

    Args:
        layers: transformer layers, each holding an ``AttentionPairBias``.
        attn_attr: attribute name of that attention on each layer.
        dtype: Dtype of the folded products; ``None`` keeps the weights'.
            FP32 keeps every BF16 product exact.

    Returns ``[num_layers * num_heads, c_z]`` for one shared normalization.
    """
    proj_zs = [getattr(layer, attn_attr).proj_z for layer in layers]
    if all(len(proj_z) > 1 for proj_z in proj_zs):
        # Every layer normalizes: one multiply folds them all, for callers that fold on every forward.
        weights = torch.stack([proj_z[-1].weight.data for proj_z in proj_zs])  # [N, H, D]
        gammas = torch.stack([proj_z[0].weight.data for proj_z in proj_zs])  # [N, D]
        if dtype is not None:
            weights, gammas = weights.to(dtype), gammas.to(dtype)
        return (weights * gammas.unsqueeze(1)).reshape(-1, weights.shape[-1])  # [N*H, D]
    parts: list[torch.Tensor] = []
    for proj_z in proj_zs:
        ln = proj_z[0] if len(proj_z) > 1 else None
        w = proj_z[-1].weight.data if dtype is None else proj_z[-1].weight.data.to(dtype)  # [H, D]
        if ln is not None:
            gamma = ln.weight.data if dtype is None else ln.weight.data.to(dtype)
            w = w * gamma.unsqueeze(0)  # [H, D] * [1, D]
        parts.append(w)
    return torch.cat(parts, dim=0).contiguous()  # [N*H, D]


def build_bias_mega_offset(layers: nn.ModuleList, attn_attr: str = "pair_bias_attn") -> torch.Tensor | None:
    """Fold a biased pair LayerNorm's beta into a per-head constant.

    ``W @ (gamma * z_hat + beta)`` splits into the gamma term handled by
    :func:`build_bias_mega_weight` and ``W @ beta``, one constant per head.
    Adding a constant to every logit of a softmax row is mathematically a
    no-op, but it is folded in anyway (free, as the GEMM's epilogue) so the
    precomputed path stays bit-comparable with the per-layer path.

    Returns ``[num_layers * num_heads]``, or ``None`` when no pair LayerNorm
    carries a bias (OpenFold3 and Protenix force ``bias=False`` there).
    """
    parts: list[torch.Tensor] = []
    for layer in layers:
        proj_z = getattr(layer, attn_attr).proj_z
        ln = proj_z[0] if len(proj_z) > 1 else None
        beta = getattr(ln, "bias", None) if ln is not None else None
        proj = proj_z[-1]
        if beta is None:
            parts.append(torch.zeros(proj.weight.shape[0], dtype=proj.weight.dtype, device=proj.weight.device))
        else:
            parts.append(proj.weight.data @ beta.data)  # [H, D] @ [D] -> [H]
    offset = torch.cat(parts, dim=0).contiguous()  # [N*H]
    return None if not offset.any() else offset


def precompute_pair_biases(
    z: torch.Tensor,
    w_mega: torch.Tensor,
    num_layers: int,
    num_heads: int,
    norm_eps: float,
    bias_pad_multiple: int = -1,
    bias_offset: torch.Tensor | None = None,
    rms_norm: bool = False,
) -> list[torch.Tensor]:
    """Project every layer's pair bias with one normalization and GEMM.

    Args:
        z: pair representation ``[*, I, J, c_z]`` (contiguous).
        w_mega: fused projection ``[num_layers * num_heads, c_z]`` from
            :func:`build_bias_mega_weight`.
        bias_pad_multiple: key padding multiple; ``<= 0`` disables padding.
        bias_offset: optional ``[num_layers * num_heads]`` per-head constant
            from :func:`build_bias_mega_offset`, applied in the GEMM epilogue.
        rms_norm: Normalize pair features with RMSNorm instead of LayerNorm.

    Returns:
        ``num_layers`` tensors, each ``[*, num_heads, I, J_pad]``.
    """
    *batch_dims, I, J, D = z.shape
    b_flat = 1
    for d in batch_dims:
        b_flat *= d
    J_pad = ((J + bias_pad_multiple - 1) // bias_pad_multiple) * bias_pad_multiple if bias_pad_multiple > 0 else J
    if J_pad != J:
        z = F.pad(z, (0, 0, 0, J_pad - J))
    z_hat = layer_norm_transpose(
        z.reshape(-1, D),
        None,
        None,
        eps=norm_eps,
        elementwise_affine=False,
        layout="nd->nd",  # codespell:ignore nd
        rms_norm=rms_norm,
    ).view_as(z)
    # cuBLAS takes the transpose as an operand flag; copying this tall, skinny matrix costs far more than the GEMM.
    z_flat_t = z_hat.reshape(-1, D).t()
    if bias_offset is None:
        out = torch.mm(w_mega, z_flat_t)
    else:
        out = torch.addmm(bias_offset.unsqueeze(1), w_mega, z_flat_t)
    out = out.reshape(num_layers, num_heads, b_flat, I, J_pad)
    if bias_offset is not None and J_pad != J:
        out[..., J:] = 0
    biases: list[torch.Tensor] = []
    for i in range(num_layers):
        if b_flat == 1:
            b = out[i].squeeze(1).unsqueeze(0)  # [1, H, I, J_pad] view
        else:
            b = out[i].permute(1, 0, 2, 3).contiguous()
        biases.append(b.view(*batch_dims, num_heads, I, J_pad))
    return biases


def _prepare_layer_biases(layers: nn.ModuleList, z: torch.Tensor) -> list[torch.Tensor]:
    """Project ``z`` into each layer's pair bias with that layer's own weights."""
    if not all(layer.pair_bias_attn.bias_proj for layer in layers):
        raise ValueError("pair bias preparation requires bias projection")
    return [layer.pair_bias_attn.project_pair_bias(z) for layer in layers]


def _add_key_masks(
    layers: nn.ModuleList,
    pair_biases: list[torch.Tensor],
    mask: torch.Tensor | None,
    attn_metadata: AttentionMetadata | None,
) -> list[torch.Tensor]:
    """Add each layer's key mask to its prepared pair bias; unchanged without a mask."""
    if mask is None:
        return pair_biases
    return [
        layer.pair_bias_attn.add_key_mask(pair_bias, mask, attn_metadata)
        for layer, pair_bias in zip(layers, pair_biases, strict=True)
    ]


@contextlib.contextmanager
def _projected_pair_biases(layers: nn.ModuleList, biases: list[torch.Tensor]) -> Iterator[None]:
    """Let every layer take its entry of ``biases`` as an already projected pair bias."""
    if len(biases) != len(layers):
        raise ValueError("Prepared pair bias count must match transformer depth")
    for layer in layers:
        layer.pair_bias_attn.bias_proj = False
    try:
        yield
    finally:
        for layer in layers:
            layer.pair_bias_attn.bias_proj = True


class DiffusionTransformerLayer(nn.Module):
    def __init__(
        self,
        layer_idx: int,
        num_heads: int,
        dim: int = 384,
        dim_single_cond: int | None = None,
        dim_pairwise: int = 128,
        bias_proj: bool = False,
        pair_norm: bool = True,
        dtype: torch.dtype = None,
        eps: float = 1e-5,
        inf: float = 1e9,
        attention_initial_norm: bool = False,
        post_layer_norm: bool = False,
        use_ada_layer_norm: bool = True,
        use_separate_layer_norm: bool = False,
        chain_kv_norm: bool = False,
        skip_create_weights: bool = False,
        initial_norm: bool = True,
        conditioned_transition_using_silu: bool = False,
        attn_output_gate: bool = True,
        transition_expansion_factor: int = 2,
        attn_backend: str = "VANILLA",
    ):
        super().__init__()

        self.initial_norm = initial_norm
        self.use_separate_layer_norm = use_separate_layer_norm

        if initial_norm:
            self.adaln = AdaLN(dim, dim_single_cond, eps=eps, dtype=dtype, skip_create_weights=skip_create_weights)

        self.pair_bias_attn = AttentionPairBias(
            layer_idx=layer_idx,
            c_s=dim,
            c_z=dim_pairwise,
            num_heads=num_heads,
            initial_norm=attention_initial_norm,
            bias_proj=bias_proj,
            pair_norm=pair_norm,
            use_ada_layer_norm=use_ada_layer_norm,
            use_separate_layer_norm=use_separate_layer_norm,
            chain_kv_norm=chain_kv_norm,
            output_gate_dim=dim_single_cond if attn_output_gate else None,
            eps=eps,
            inf=inf,
            dtype=dtype,
            skip_create_weights=skip_create_weights,
            attn_backend=attn_backend,
        )
        self.transition = ConditionedTransitionBlock(
            dim_single=dim,
            dim_single_cond=dim_single_cond,
            expansion_factor=transition_expansion_factor,
            dtype=dtype,
            skip_create_weights=skip_create_weights,
            using_silu=conditioned_transition_using_silu,
        )
        self.post_lnorm = None
        if post_layer_norm:
            self.post_lnorm = nn.LayerNorm(dim, dtype=dtype, eps=eps)

    def forward(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        bias: torch.Tensor,
        mask: torch.Tensor | None = None,
        attn_metadata: AttentionMetadata | None = None,
        precomputed_single_masks: PrecomputedSingleMasks | None = None,
        buffers: PreallocatedBuffers | None = None,
        transition_cond: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Forward for a single layer.

        Args:
            a: ``[B, (mult), ..., N, C]`` token or windowed atom activations.
            s: Conditioning with ``a``'s leading dimensions, where one of them
                may be 1 and broadcast, such as the multiplicity.
            transition_cond: The transition's :meth:`ConditionedTransitionBlock.fused_condition`
                of ``s``, projected once per rollout; the transition then runs as one kernel.
        """
        if self.initial_norm:
            b = self.adaln(a, s, buffers=buffers, buffer_key="dit_bsd_scratch")
        else:
            b = a

        mask_bias = precomputed_single_masks.mask_bias if precomputed_single_masks else None
        mask_bias_local = precomputed_single_masks.mask_bias_local if precomputed_single_masks else None
        a = self.pair_bias_attn(
            s=b,
            z=bias,
            single_embedding=s,
            mask=mask,
            attn_metadata=attn_metadata,
            mask_bias=mask_bias,
            mask_bias_local=mask_bias_local,
            buffers=buffers,
            residual=a,
        )
        a = self.transition(
            a, s, buffers=buffers, buffer_key="dit_bsd_scratch", residual=a, fused_condition=transition_cond
        )
        if self.post_lnorm is not None:
            a = self.post_lnorm(a)
        return a


class _WindowAttentionLayers:
    """Windowed attention for a layer stack; see :meth:`AttentionPairBias.enable_window_attention`."""

    layers: nn.ModuleList

    @property
    def window_attention_enabled(self) -> bool:
        """Whether every layer has a windowed attention backend."""
        return bool(self.layers) and all(layer.pair_bias_attn.window_attention is not None for layer in self.layers)

    def enable_window_attention(self, n_queries: int, n_keys: int) -> None:
        """Run every layer's sequence-local calls with key-masked prepared biases on a windowed backend."""
        for layer in self.layers:
            layer.pair_bias_attn.enable_window_attention(n_queries, n_keys)

    def disable_window_attention(self) -> None:
        """Run every layer's calls on the attention backend."""
        for layer in self.layers:
            layer.pair_bias_attn.disable_window_attention()


class TokenLayerConditioning(NamedTuple):
    """One token layer's AdaLN halves and output-gate logits, projected for all layers at once.

    ``transition_cond`` optionally holds the fused transition table for one batch item.
    """

    attn_scale: torch.Tensor
    attn_shift: torch.Tensor
    attn_gate: torch.Tensor
    transition_scale: torch.Tensor
    transition_shift: torch.Tensor
    transition_cond: torch.Tensor | None = None


class _TokenConditioningLayers:
    """Project every token layer's AdaLN and output-gate conditioning once per step."""

    def _conditioning_supported(self) -> bool:
        """Whether every layer conditions through a bias-free fused LayerNorm with one shared eps."""
        eps = None
        for layer in self.layers:
            attention, transition = layer.pair_bias_attn, layer.transition
            if (
                not layer.initial_norm
                or layer.post_lnorm is not None
                or attention.use_separate_layer_norm
                or attention.output_projection is None
                or attention.output_projection.bias is None
                or transition.output_projection.bias is None
            ):
                return False
            for adaln in (layer.adaln, transition.adaln):
                norm = adaln.s_norm
                if (
                    adaln.norm_type != "layer_norm"
                    or not isinstance(norm, FusedLayerNorm)
                    or norm.weight is None
                    or getattr(norm, "bias", None) is not None
                    or adaln.fused_s_scale_s_bias.bias is None
                    or (eps is not None and norm.eps != eps)
                ):
                    return False
                eps = norm.eps
        return True

    def conditioning_weights(self) -> tuple[torch.Tensor, ...] | None:
        """The layers' AdaLN and output-gate weights, concatenated for one GEMM per kind, or ``None``.

        Returns ``(w_adaln [c, 2L * 2d], b_adaln [2L * 2d], w_gate [c, 2L * d], b_gate [2L * d])``. AdaLN block
        ``2i`` is layer ``i``'s attention, ``2i + 1`` its transition, and each block's rows carry that AdaLN's
        LayerNorm scale, ``gamma[:, None] * W.T`` rounded once from fp32. Gate columns ``0..L-1`` are attention
        output gates and ``L..2L-1`` are transition output gates. Both weight matrices are transposed views of
        row-major ``[N, K]`` buffers so ``torch.addmm`` dispatches TN GEMMs. Read from the live parameters: the
        rollout cache takes them once per rollout.
        """
        if not self.layers or not self._conditioning_supported():
            return None
        with torch.no_grad():
            adalns = [adaln for layer in self.layers for adaln in (layer.adaln, layer.transition.adaln)]
            attn_gates = [layer.pair_bias_attn.output_projection for layer in self.layers]
            trans_gates = [layer.transition.output_projection for layer in self.layers]
            weight = torch.stack([adaln.fused_s_scale_s_bias.weight for adaln in adalns])  # [2L, 2d, c]
            gamma = torch.stack([adaln.s_norm.weight for adaln in adalns])  # [2L, c]
            # In place on the stacked copy. A bf16 or fp16 multiply computes in fp32, where the product is exact,
            # and rounds once. Keep row-major [N, K] and transpose so addmm uses the fast TN GEMM path.
            folded = weight.mul_(gamma[:, None, :])
            w_adaln = folded.reshape(-1, folded.shape[-1]).t()
            w_gate = torch.cat([g.weight for g in attn_gates] + [g.weight for g in trans_gates], dim=0).t()
            dim = attn_gates[0].weight.shape[0]
            if w_adaln.is_cuda:
                prepare_transition_cond_builder(w_adaln.dtype, dim, w_adaln.device)
            return (
                w_adaln,
                torch.cat([adaln.fused_s_scale_s_bias.bias for adaln in adalns]),
                w_gate,
                torch.cat([g.bias for g in attn_gates] + [g.bias for g in trans_gates]),
            )

    def prepare_token_conditioning(
        self, s: torch.Tensor, weights: tuple[torch.Tensor, ...] | None = None
    ) -> list[TokenLayerConditioning] | None:
        """Project every layer's AdaLN and output-gate conditioning of ``s`` in two GEMMs.

        One unscaled fused LayerNorm of ``s`` serves every AdaLN, whose LayerNorm scales are folded into the
        concatenated weights. Each output is one rounding of its fp32 accumulation and bias, as in the layers' own
        Linears; the folded weight rounds where the layers round their scaled activations, a bf16-rounding
        difference.

        Args:
            s: ``[*, N, c_s]`` token conditioning.
            weights: :meth:`conditioning_weights` of this rollout; read from the parameters when ``None``.

        Returns:
            One :class:`TokenLayerConditioning` per layer, as column views of two shared outputs, or ``None`` when the
            batched path does not apply.
        """
        if not s.is_cuda or torch.is_autocast_enabled("cuda"):  # the layers' Linears choose the dtype under autocast
            return None
        if weights is None:
            weights = self.conditioning_weights()
            if weights is None:
                return None
        w_adaln, b_adaln, w_gate, b_gate = weights
        if s.dtype != w_adaln.dtype:
            return None
        lead, width = s.shape[:-1], s.shape[-1]
        rows = s.reshape(-1, width)
        x_hat = layer_norm_transpose(
            rows,
            None,
            None,
            eps=self.layers[0].adaln.s_norm.eps,
            elementwise_affine=False,
            layout="nd->nd",  # codespell:ignore nd
        )
        # The bias epilogue adds each bias to the fp32 accumulation before the output's single rounding. One plain
        # GEMM per kind keeps the outputs in bf16: a batched GEMM per layer would stage them in fp32.
        adaln_2d = torch.addmm(b_adaln, x_hat, w_adaln)
        gates_2d = torch.addmm(b_gate, rows, w_gate)
        adaln = adaln_2d.view(*lead, -1)
        gates = gates_2d.view(*lead, -1)
        n_layers = len(self.layers)
        dim = w_gate.shape[-1] // (2 * n_layers)
        # Build all layers' [N, 3*D] transition conditioning tables in one Triton pass when batch == 1.
        use_fused_trans = s.shape[0] == 1 and all(layer.transition._conditioned_op is not None for layer in self.layers)
        cond_all = build_transition_cond(adaln_2d, gates_2d, n_layers, dim) if use_fused_trans else None
        conditioning = []
        for i, layer in enumerate(self.layers):
            # Layer i's attention AdaLN, then its transition AdaLN, each a scale half and a shift half.
            attn_scale, attn_shift, transition_scale, transition_shift = adaln[
                ..., 4 * i * dim : 4 * (i + 1) * dim
            ].split(dim, dim=-1)
            if cond_all is not None:
                transition_cond = cond_all[i]
            elif s.shape[0] == 1:
                transition_cond = layer.transition.fused_condition(s, transition_scale, transition_shift)
            else:
                transition_cond = None
            conditioning.append(
                TokenLayerConditioning(
                    attn_scale,
                    attn_shift,
                    gates[..., i * dim : (i + 1) * dim],
                    transition_scale,
                    transition_shift,
                    transition_cond,
                )
            )
        return conditioning


class BoltzDiffusionTransformer(_TokenConditioningLayers, _WindowAttentionLayers, nn.Module):
    def __init__(self, config: BaseConfig):
        """
        Args:
            config: bionemo_ir.configs.modules.DiffusionTransformerConfig
                The configuration of the token transformer module.
        """
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList()
        self.version = config.version
        self.num_blocks = config.num_blocks
        self.pairwise_attention_backend = config.pairwise_attention_backend
        self.mask_inf = config.mask_inf
        for i in range(config.num_blocks):
            self.layers.append(
                DiffusionTransformerLayer(
                    layer_idx=i,
                    num_heads=config.num_heads,
                    dim=config.dim,
                    dim_single_cond=config.dim_single_cond,
                    dim_pairwise=config.dim_pairwise,
                    post_layer_norm=config.post_layer_norm,
                    bias_proj=False,
                    dtype=config.torch_dtype,
                    eps=config.norm_epsilon,
                    inf=config.mask_inf,
                    attention_initial_norm=config.attention_initial_norm,
                    skip_create_weights=config.skip_create_weights,
                    attn_output_gate=getattr(config, "attn_output_gate", True),
                    transition_expansion_factor=getattr(config, "transition_expansion_factor", 2),
                    attn_backend=config.pairwise_attention_backend,
                )
            )

    def load_weights(self, weights: dict):
        loaded_weight = recursive_calling_load_weights(self, weights)
        # Every entry of ``weights`` must have been consumed.
        not_loaded_weights = set(weights.keys()) - loaded_weight
        if not_loaded_weights:
            raise ValueError(f"The following weights are not loaded: {not_loaded_weights}")

    def _pad_bias(self, z: torch.Tensor) -> torch.Tensor:
        """Pad Sk and lay out z for efficient per-layer slicing by CuTeDSL.

        For CuTeDSL the kernel requires Sk to be aligned to 128 bits
        (multiple of 8 for bf16/fp16).  We also move the layer dim L to the
        front so that ``z[i]`` returns a contiguous ``[*, H, Sq, Sk_padded]``
        slice — avoiding a ``contiguous()`` copy inside each layer's forward.

        Input ``z`` has shape ``[*, H, Sq, Sk, L]`` after moveaxis.
        CuTeDSL returns ``[L, *, H, Sq, Sk_padded]`` (contiguous).
        Other backends return ``[*, H, Sq, Sk, L]`` (contiguous, no pad).
        """
        if self.pairwise_attention_backend != "CuTeDSL":
            return z.contiguous()
        Sk = z.shape[-2]
        align = 8
        Sk_padded = ((Sk + align - 1) // align) * align
        if Sk_padded != Sk:
            z = F.pad(z, (0, 0, 0, Sk_padded - Sk))
        # Move L (layer index, last dim) to front: [*, H, Sq, Sk_padded, L] → [L, *, H, Sq, Sk_padded]
        return z.movedim(-1, 0).contiguous()

    def prepare_pair_biases(
        self,
        z: torch.Tensor,
        mask: torch.Tensor | None = None,
        attn_metadata: AttentionMetadata | None = None,
    ) -> list[torch.Tensor]:
        """Lay out a step-invariant ``[*, N, N, L*heads]`` bias once, as :meth:`forward` does per call.

        Args:
            z: The step-invariant bias.
            mask: The sequence-local mask :meth:`forward` would receive. Each bias
                then carries its key mask, and :meth:`forward` takes them with
                ``mask=None``.
            attn_metadata: Sequence-local metadata, required with ``mask``.

        Returns:
            One bias per layer: a contiguous ``[*, heads, N, N_padded]`` for
            CuTeDSL, otherwise a ``[*, heads, N, N]`` view.
        """
        L = self.num_blocks
        N, M, D = z.shape[-3:]
        z = z.view(*z.shape[:-3], N, M, L, D // L)  # [*, N, N, L, heads]
        z = self._pad_bias(torch.moveaxis(z, -1, -4))  # [*, heads, N, N, L]
        # CuTeDSL: z is [L, *, H, Sq, Sk_padded] -> z[i] is contiguous
        # Others:  z is [*, H, Sq, Sk, L]        -> z[..., i]
        biases = list(z.unbind(0)) if self.pairwise_attention_backend == "CuTeDSL" else list(z.unbind(-1))
        return _add_key_masks(self.layers, biases, mask, attn_metadata)

    def prepare_transition_conds(self, s: torch.Tensor) -> list[torch.Tensor | None] | None:
        """Each layer's fused transition table of a step-invariant ``s``
        (:meth:`ConditionedTransitionBlock.fused_condition`), for :meth:`forward`; ``None`` where no layer has the
        fused kernel, or ``s`` holds more than one batch item, which the table's row broadcast cannot follow."""
        if s.shape[0] != 1:
            return None
        conds = [layer.transition.fused_condition(s) for layer in self.layers]
        return conds if any(cond is not None for cond in conds) else None

    def forward(
        self,
        a: torch.Tensor = None,
        s: torch.Tensor = None,
        z: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        attn_metadata: AttentionMetadata | None = None,
        precomputed_single_masks: PrecomputedSingleMasks | None = None,
        buffers: PreallocatedBuffers | None = None,
        prepared_pair_biases: list[torch.Tensor] | None = None,
        prepared_transition_conds: list[torch.Tensor | None] | None = None,
        prepared_conditioning_weights: tuple[torch.Tensor, ...] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Apply every layer.

        ``prepared_pair_biases`` from :meth:`prepare_pair_biases` replaces ``z``,
        ``prepared_transition_conds`` from :meth:`prepare_transition_conds` runs each
        transition as one kernel, and ``prepared_conditioning_weights`` from
        :meth:`conditioning_weights` batches token-path AdaLN and gate projections.
        """
        biases = prepared_pair_biases if prepared_pair_biases is not None else self.prepare_pair_biases(z)
        if len(biases) != len(self.layers):
            raise ValueError("Prepared pair bias count must match transformer depth")

        if precomputed_single_masks is None and mask is not None:
            query_to_keys = attn_metadata.query_to_keys if attn_metadata else None
            precomputed_single_masks = precompute_single_masks(
                self.pairwise_attention_backend, mask, inf=self.mask_inf, query_to_keys=query_to_keys
            )

        if buffers is None and self.pairwise_attention_backend == "CuTeDSL":
            buffers = {}

        local = attn_metadata is not None and attn_metadata.query_to_keys is not None
        token_conditioning = None
        if not local and prepared_transition_conds is None and s is not None:
            token_conditioning = self.prepare_token_conditioning(s, prepared_conditioning_weights)
        if token_conditioning is not None:
            for layer, bias, conditioning in zip(self.layers, biases, token_conditioning, strict=True):
                a = _conditioned_token_layer(layer, a, s, bias, mask, buffers, conditioning, precomputed_single_masks)
            return a

        conds = prepared_transition_conds or [None] * len(self.layers)
        for layer, bias, cond in zip(self.layers, biases, conds, strict=True):
            a = layer(
                a,
                s,
                bias,
                mask,
                attn_metadata,
                precomputed_single_masks=precomputed_single_masks,
                buffers=buffers,
                transition_cond=cond,
            )
        return a


class OpenFold3DiffusionTransformer(_TokenConditioningLayers, _WindowAttentionLayers, nn.Module):
    def __init__(self, config: BaseConfig):
        """
        Args:
            config: DiffusionTransformerConfig for the token transformer.
                ``config.precompute_bias`` (default True): when True and
                ``bias_proj`` is enabled, all per-layer pair biases are
                computed **before** the layer loop via a single transposed
                mega-GEMM.  Per-layer LN γ weights are fused into the
                projection weights so only one normalization (no affine)
                + one ``W_mega @ z_hat.T`` call is needed.  The GEMM output
                ``[NH, BIJ]`` has J contiguous, giving zero-copy
                ``[B, H, I, J]`` views for B=1.
        """
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList()
        self.version = config.version
        self.num_blocks = config.num_blocks
        self.dtype = config.torch_dtype
        self.pairwise_attention_backend = config.pairwise_attention_backend
        self.mask_inf = config.mask_inf
        shared_pair_norm = getattr(config, "shared_pair_norm", False)

        if shared_pair_norm:
            self.layer_norm_z = nn.LayerNorm(config.dim_pairwise, bias=False, eps=config.norm_epsilon, dtype=self.dtype)
        for i in range(config.num_blocks):
            layer = DiffusionTransformerLayer(
                layer_idx=i,
                num_heads=config.num_heads,
                dim=config.dim,
                dim_single_cond=config.dim_single_cond,
                dim_pairwise=config.dim_pairwise,
                post_layer_norm=config.post_layer_norm,
                bias_proj=config.bias_proj,
                pair_norm=not shared_pair_norm,
                dtype=config.torch_dtype,
                eps=config.norm_epsilon,
                inf=config.mask_inf,
                attention_initial_norm=config.attention_initial_norm,
                skip_create_weights=config.skip_create_weights,
                conditioned_transition_using_silu=config.conditioned_transition_using_silu,
                initial_norm=True if not hasattr(config, "initial_norm") else config.initial_norm,
                use_ada_layer_norm=True if not hasattr(config, "use_ada_layer_norm") else config.use_ada_layer_norm,
                use_separate_layer_norm=False
                if not hasattr(config, "use_separate_layer_norm")
                else config.use_separate_layer_norm,
                attn_output_gate=getattr(config, "attn_output_gate", True),
                transition_expansion_factor=getattr(config, "transition_expansion_factor", 2),
                attn_backend=config.pairwise_attention_backend,
            )

            if not shared_pair_norm and config.bias_proj:
                # Replace the default bias=True LayerNorm in proj_z[0] with
                # bias=False to match the reference model.
                dim = layer.pair_bias_attn.proj_z[0].weight.shape
                eps = layer.pair_bias_attn.proj_z[0].eps
                layer.pair_bias_attn.proj_z[0] = nn.LayerNorm(dim, bias=False, eps=eps, dtype=config.torch_dtype)
            self.layers.append(layer)

        # Mega-GEMM precomputed bias: fuse per-layer LN γ into projection
        # weights → single W_mega [N*H, D].  Forward does:
        #   z_hat = layer_norm(z)          # one normalization, no affine
        #   out   = W_mega @ z_hat.T       # [NH, BIJ], J contiguous
        #   slice → N × [B, H, I, J]      # zero-copy views (B=1)
        self._precompute_bias = (
            getattr(config, "precompute_bias", True) and getattr(config, "bias_proj", False) and not shared_pair_norm
        )
        if self._precompute_bias:
            self._num_heads = config.num_heads
            self._dim_pairwise = config.dim_pairwise
            self._norm_eps = config.norm_epsilon
            self._bias_pad_multiple = 8 if config.pairwise_attention_backend == "CuTeDSL" else -1
            self._W_mega: torch.Tensor | None = None

    def _build_mega_weight(self) -> None:
        """Fuse per-layer LN gamma into projection weights -> cached ``[N*H, D]``."""
        self._W_mega = build_bias_mega_weight(self.layers)

    def _precompute_all_biases(self, z: torch.Tensor) -> list[torch.Tensor]:
        """Project all pair biases with the cached mega weight."""
        if self._W_mega is None:
            self._build_mega_weight()
        return precompute_pair_biases(
            z, self._W_mega, len(self.layers), self._num_heads, self._norm_eps, self._bias_pad_multiple
        )

    def prepare_pair_biases(
        self,
        z: torch.Tensor,
        mask: torch.Tensor | None = None,
        attn_metadata: AttentionMetadata | None = None,
    ) -> list[torch.Tensor]:
        """Prepare pair biases once when the pair representation is step-invariant.

        ``z`` is cast to this transformer's dtype first, as :meth:`forward` receives it.

        Args:
            z: The step-invariant pair representation.
            mask: The sequence-local mask :meth:`forward` would receive. Each bias
                then carries its key mask, and :meth:`forward` takes them with
                ``mask=None``.
            attn_metadata: Sequence-local metadata, required with ``mask``.
        """
        z = z.to(self.dtype)
        if hasattr(self, "layer_norm_z"):
            z = self.layer_norm_z(z)
        if self._precompute_bias:
            biases = self._precompute_all_biases(z)
        else:
            biases = _prepare_layer_biases(self.layers, z)
        return _add_key_masks(self.layers, biases, mask, attn_metadata)

    def prepare_local_conditioning(
        self, s: torch.Tensor, attn_metadata: AttentionMetadata
    ) -> list[tuple[torch.Tensor, ...]] | None:
        """Project a step-invariant atom conditioning for every layer once per rollout.

        Args:
            s: ``[B, 1, K, W, c]`` blocked conditioning, as :meth:`forward` receives it.
            attn_metadata: Sequence-local metadata whose ``query_to_keys`` gathers the key windows.

        Returns:
            Per layer, the :class:`LocalLayerConditioning` fields as a tuple, or ``None`` when a layer does not
            condition through separate query and key AdaLNs.
        """
        if not _local_conditioning_supported(self.layers):
            return None
        return _project_local_conditioning(self.layers, s.to(self.dtype), attn_metadata)

    def load_weights(self, weights: dict):
        loaded_weight = recursive_calling_load_weights(self, weights)
        # Every entry of ``weights`` must have been consumed.
        not_loaded_weights = set(weights.keys()) - loaded_weight
        if not_loaded_weights:
            raise ValueError(f"The following weights are not loaded: {not_loaded_weights}")
        if self._precompute_bias:
            self._W_mega = None

    def forward(
        self,
        a: torch.Tensor = None,
        s: torch.Tensor = None,
        z: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        attn_metadata: AttentionMetadata | None = None,
        buffers: PreallocatedBuffers | None = None,
        prepared_pair_biases: list[torch.Tensor] | None = None,
        prepared_conditioning: list[tuple[torch.Tensor, ...]] | None = None,
        prepared_conditioning_weights: tuple[torch.Tensor, ...] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        Args:
            prepared_conditioning: :meth:`prepare_local_conditioning` of ``s``; replaces every layer's
                projections of ``s``. Needs ``prepared_pair_biases`` that carry the key mask, with ``mask=None``.
            prepared_conditioning_weights: the token path's :meth:`conditioning_weights` of this rollout.
        """
        if prepared_conditioning is not None and (prepared_pair_biases is None or mask is not None):
            raise ValueError("prepared conditioning needs prepared pair biases that carry the mask")
        if prepared_pair_biases is None and hasattr(self, "layer_norm_z"):
            z = self.layer_norm_z(z)

        precomputed_single_masks = None
        if mask is not None:
            query_to_keys = attn_metadata.query_to_keys if attn_metadata else None
            precomputed_single_masks = precompute_single_masks(
                self.pairwise_attention_backend, mask, inf=self.mask_inf, query_to_keys=query_to_keys
            )

        if buffers is None and self.pairwise_attention_backend == "CuTeDSL":
            buffers = {}

        biases = prepared_pair_biases
        if biases is None and self._precompute_bias:
            biases = self._precompute_all_biases(z)
        # Local atom attention takes prepared conditioning; the token stack projects its own once per call.
        token_conditioning = None
        if prepared_conditioning is None and attn_metadata is None and s is not None:
            token_conditioning = self.prepare_token_conditioning(s, prepared_conditioning_weights)
        return _run_layers(
            self.layers,
            a,
            s,
            z,
            biases,
            mask,
            attn_metadata,
            precomputed_single_masks,
            buffers,
            token_conditioning=token_conditioning,
            local_conditioning=prepared_conditioning,
        )


def _conditioned_token_layer(
    layer: DiffusionTransformerLayer,
    a: torch.Tensor,
    s: torch.Tensor,
    bias: torch.Tensor,
    mask: torch.Tensor | None,
    buffers: PreallocatedBuffers | None,
    conditioning: TokenLayerConditioning,
    masks: PrecomputedSingleMasks | None = None,
) -> torch.Tensor:
    """``DiffusionTransformerLayer.forward`` on the token path with projected conditioning."""
    b = layer.adaln.normalize(
        a, conditioning.attn_scale, conditioning.attn_shift, buffers=buffers, buffer_key="dit_bsd_scratch"
    )
    a = layer.pair_bias_attn(
        s=b,
        z=bias,
        single_embedding=s,
        mask=mask,
        mask_bias=None if masks is None else masks.mask_bias,
        buffers=buffers,
        residual=a,
        output_gate_logits=conditioning.attn_gate,
    )
    # ConditionedTransitionBlock.forward with its AdaLN projection precomputed.
    transition = layer.transition
    if conditioning.transition_cond is not None:
        out = transition.run_fused(a, conditioning.transition_cond)
        if out is not None:
            return out
    t = transition.adaln.normalize(
        a, conditioning.transition_scale, conditioning.transition_shift, buffers=buffers, buffer_key="dit_bsd_scratch"
    )
    t = transition._swiglu_mlp(t)
    return transition._gated_sigmoid_op(
        s,
        transition.output_projection.weight,
        t,
        transition.output_projection.bias,
        output=None,
        residual=a,
    )


class LocalLayerConditioning(NamedTuple):
    """One atom layer's conditioning, projected once per rollout; ``cond`` is the blocked ``s``.

    ``transition_cond`` optionally holds the fused transition table for one batch item.
    """

    q_scale: torch.Tensor
    q_shift: torch.Tensor
    k_scale: torch.Tensor
    k_shift: torch.Tensor
    attn_gate: torch.Tensor
    transition_scale: torch.Tensor
    transition_shift: torch.Tensor
    cond: torch.Tensor
    transition_cond: torch.Tensor | None = None


def _local_conditioning_supported(layers: nn.ModuleList) -> bool:
    """Whether every atom layer conditions only through separate query and key AdaLNs, the output gate and the
    transition, so that :func:`_conditioned_local_layer` can run it on projected conditioning."""
    for layer in layers:
        attention = layer.pair_bias_attn
        if (
            layer.initial_norm
            or layer.post_lnorm is not None
            or not (attention.use_separate_layer_norm and attention.use_ada_layer_norm)
            or attention.output_projection is None
            or attention.output_projection.bias is None
            or layer.transition.output_projection.bias is None
        ):
            return False
    return True


def _project_local_conditioning(
    layers: nn.ModuleList, s_q: torch.Tensor, attn_metadata: AttentionMetadata
) -> list[tuple[torch.Tensor, ...]]:
    """Project the blocked atom conditioning ``s_q`` ``[B, 1, K, W, c]`` with each layer's own modules.

    Each projection reads the rows the layer's own call would: the key AdaLN the gathered key windows, or the
    query rows on the windowed kernel.
    """
    windowed = [layer.pair_bias_attn.window_attention is not None for layer in layers]
    s_k = None if all(windowed) else attn_metadata.query_to_keys(s_q)  # [B, 1, K, H, c]
    conditioning = []
    for layer, layer_windowed in zip(layers, windowed, strict=True):
        attention, transition = layer.pair_bias_attn, layer.transition

        def project(adaln: AdaLN, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return adaln.project_condition(rows).split([adaln.dim, adaln.dim], dim=-1)

        q_scale, q_shift = project(attention.layer_norm_a_q, s_q)
        k_scale, k_shift = project(attention.layer_norm_a_k, s_q if layer_windowed else s_k)
        transition_scale, transition_shift = project(transition.adaln, s_q)
        # The fused table broadcasts over samples of one batch item, as row r % atoms.
        transition_cond = (
            transition.fused_condition(s_q, transition_scale, transition_shift) if s_q.shape[0] == 1 else None
        )
        conditioning.append(
            tuple(
                LocalLayerConditioning(
                    q_scale,
                    q_shift,
                    k_scale,
                    k_shift,
                    attention.output_projection(s_q),
                    transition_scale,
                    transition_shift,
                    s_q,
                    transition_cond,
                )
            )
        )
    return conditioning


def _conditioned_local_layer(
    layer: DiffusionTransformerLayer,
    a: torch.Tensor,
    bias: torch.Tensor,
    attn_metadata: AttentionMetadata,
    buffers: PreallocatedBuffers | None,
    conditioning: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    """``DiffusionTransformerLayer.forward`` on the atom path with projected conditioning.

    ``bias`` carries the key mask; ``conditioning`` is a plain tuple so that graph capture can clone it.
    """
    conditioning = LocalLayerConditioning(*conditioning)
    a = layer.pair_bias_attn(
        s=a,
        z=bias,
        single_embedding=conditioning.cond,
        mask=None,
        attn_metadata=attn_metadata,
        buffers=buffers,
        residual=a,
        output_gate_logits=conditioning.attn_gate,
        adaln_conditioning=(conditioning.q_scale, conditioning.q_shift, conditioning.k_scale, conditioning.k_shift),
    )
    # ConditionedTransitionBlock.forward with its AdaLN projection precomputed.
    transition = layer.transition
    if conditioning.transition_cond is not None:
        out = transition.run_fused(a, conditioning.transition_cond)
        if out is not None:
            return out
    t = transition.adaln.normalize(
        a, conditioning.transition_scale, conditioning.transition_shift, buffers=buffers, buffer_key="dit_bsd_scratch"
    )
    t = transition._swiglu_mlp(t)
    return transition._gated_sigmoid_op(
        conditioning.cond,
        transition.output_projection.weight,
        t,
        transition.output_projection.bias,
        output=None,
        residual=a,
    )


def _run_layers(
    layers: nn.ModuleList,
    a: torch.Tensor,
    s: torch.Tensor | None,
    z: torch.Tensor | None,
    biases: list[torch.Tensor] | None,
    mask: torch.Tensor | None,
    attn_metadata: AttentionMetadata | None,
    masks: PrecomputedSingleMasks | None,
    buffers: PreallocatedBuffers | None,
    token_conditioning: list[TokenLayerConditioning] | None = None,
    local_conditioning: list[tuple[torch.Tensor, ...]] | None = None,
) -> torch.Tensor:
    """Run ``layers`` over ``a``, each on its prepared pair bias or else on ``z``, with any prepared conditioning.

    Args:
        biases: Projected pair biases, one per layer; ``None`` lets every layer project ``z`` itself.
        masks: The layers' ``precomputed_single_masks``.
        token_conditioning: :meth:`_TokenConditioningLayers.prepare_token_conditioning` of ``s``.
        local_conditioning: One :class:`LocalLayerConditioning` tuple per layer; takes precedence over
            ``token_conditioning``.
    """
    pair_inputs = [z] * len(layers) if biases is None else biases
    with contextlib.nullcontext() if biases is None else _projected_pair_biases(layers, biases):
        for index, (layer, bias) in enumerate(zip(layers, pair_inputs, strict=True)):
            if local_conditioning is not None:
                a = _conditioned_local_layer(layer, a, bias, attn_metadata, buffers, local_conditioning[index])
            elif token_conditioning is not None:
                a = _conditioned_token_layer(layer, a, s, bias, mask, buffers, token_conditioning[index], masks)
            else:
                a = layer(a, s, bias, mask, attn_metadata, precomputed_single_masks=masks, buffers=buffers)
    return a


class ProtenixDiffusionTransformer(_TokenConditioningLayers, _WindowAttentionLayers, nn.Module):
    """Protenix transformer for local atom and global token diffusion.

    Pass ``n_queries`` and ``n_keys`` for windowed atom attention; omit both for
    global token attention. Construction flags must match the selected path.
    The local path requires SDPA, while the global path also supports CuTeDSL.
    ``precompute_bias`` projects every layer's pair bias in one GEMM.
    """

    def __init__(self, config: BaseConfig) -> None:
        super().__init__()
        dtype = config.torch_dtype
        self.dtype = dtype
        c_a = config.dim
        # Dims-only configs default to the local atom variant.
        bias_proj = True if config.bias_proj is None else config.bias_proj
        cts = config.conditioned_transition_using_silu
        cts = True if cts is None else cts
        attn_backend = config.pairwise_attention_backend
        self.layers = nn.ModuleList()
        for i in range(config.num_blocks):
            layer = DiffusionTransformerLayer(
                layer_idx=i,
                num_heads=config.num_heads,
                dim=c_a,
                dim_single_cond=config.dim_single_cond or c_a,
                dim_pairwise=config.dim_pairwise,
                bias_proj=bias_proj,
                pair_norm=getattr(config, "pair_norm", True),
                initial_norm=getattr(config, "initial_norm", False),
                attention_initial_norm=bool(config.attention_initial_norm),
                use_ada_layer_norm=getattr(config, "use_ada_layer_norm", True),
                use_separate_layer_norm=getattr(config, "use_separate_layer_norm", True),
                chain_kv_norm=getattr(config, "chain_kv_norm", True),
                attn_output_gate=config.attn_output_gate,
                conditioned_transition_using_silu=cts,
                transition_expansion_factor=config.transition_expansion_factor,
                dtype=dtype,
                skip_create_weights=config.skip_create_weights,
                attn_backend=attn_backend,
            )
            # Protenix ``layernorm_z`` has no offset (create_offset=False).
            proj_ln = layer.pair_bias_attn.proj_z[0]
            layer.pair_bias_attn.proj_z[0] = nn.LayerNorm(
                proj_ln.normalized_shape, bias=False, eps=proj_ln.eps, dtype=dtype
            )
            self.layers.append(layer)

        self._num_heads = config.num_heads
        self._norm_eps = config.norm_epsilon
        self.pairwise_attention_backend = attn_backend
        self._bias_pad_multiple = 8 if attn_backend == "CuTeDSL" else -1
        self._precompute_bias = bool(getattr(config, "precompute_bias", True)) and bias_proj

    @staticmethod
    def build_attn_metadata(num_blocks: int, n_queries: int, n_keys: int, device: torch.device) -> AttentionMetadata:
        """Build local-window metadata.

        ``num_blocks`` and ``device`` are kept for API compatibility; the window
        gather derives both from its input.
        """
        return build_local_attn_metadata(n_queries, n_keys, bias_cache={})

    def _precompute_all_biases(self, z: torch.Tensor) -> list[torch.Tensor]:
        # Rebuild to observe direct weight mutations.
        w_mega = build_bias_mega_weight(self.layers)
        return precompute_pair_biases(
            z, w_mega, len(self.layers), self._num_heads, self._norm_eps, self._bias_pad_multiple
        )

    def prepare_local_conditioning(
        self, s: torch.Tensor, n_queries: int, num_blocks: int, attn_metadata: AttentionMetadata
    ) -> list[tuple[torch.Tensor, ...]] | None:
        """Project a step-invariant atom conditioning ``s`` for every layer once per rollout, with each layer's
        own modules (query and key AdaLNs, output gate, transition AdaLN).

        Args:
            s: ``[B, N, c]`` conditioning of the batch items the prepared biases cover; each item's samples share it.
            n_queries: Window size ``W``.
            num_blocks: Window count ``K``.
            attn_metadata: Local-window metadata whose ``query_to_keys`` gathers the keys.

        Returns:
            Per layer, the :class:`LocalLayerConditioning` fields as a tuple, or ``None`` when a layer does not
            condition through separate query and key AdaLNs.
        """
        if not _local_conditioning_supported(self.layers):
            return None
        s_q = to_blocks(s.to(self.dtype), num_blocks, n_queries).unsqueeze(1)  # [B, 1, K, W, c]
        return _project_local_conditioning(self.layers, s_q, attn_metadata)

    def prepare_pair_biases(
        self,
        z: torch.Tensor,
        mask: torch.Tensor | None = None,
        attn_metadata: AttentionMetadata | None = None,
        *,
        pair_mask: torch.Tensor | None = None,
        extra_bias: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        """Project static pairs shaped ``[*, Q, K, C_z]`` once per rollout, in this transformer's dtype.

        Args:
            z: Static pairs; the local path's ``[B, 1, blocks, W, Kv, C_z]``.
            mask: The local path's ``[B, N]`` mask :meth:`forward` would receive. Each
                bias then carries its key mask, and :meth:`forward` takes them with
                ``mask=None``.
            attn_metadata: Local-window metadata, required with ``mask``.
            pair_mask: Optional global token-pair validity ``[B, Q, K]``.
            extra_bias: Optional ``[B, Q, K]`` bias added to every head of every
                layer's projected bias (OpenDDE's structural-token bias).
        """
        z = z.to(self.dtype)
        biases = self._precompute_all_biases(z) if self._precompute_bias else _prepare_layer_biases(self.layers, z)
        if extra_bias is not None and biases:
            # Broadcast over heads; keys may be padded for CuTeDSL alignment.
            extra = _pad_keys(extra_bias, biases[0].shape[-1]).unsqueeze(-3).to(biases[0].dtype)
            biases = [b + extra for b in biases]
        if pair_mask is not None and biases:
            # The CuTeDSL projection aligns the key dimension. Padded keys carry the same exclusion.
            excluded = ~F.pad(pair_mask.bool(), (0, biases[0].shape[-1] - pair_mask.shape[-1])).unsqueeze(-3)
            biases = [bias.masked_fill(excluded, torch.finfo(bias.dtype).min) for bias in biases]
        if mask is not None:
            # Blocked as forward blocks it for the local path.
            mask = to_blocks(mask.unsqueeze(-1).to(self.dtype), z.shape[-4], z.shape[-3]).squeeze(-1).unsqueeze(1)
        return _add_key_masks(self.layers, biases, mask, attn_metadata)

    def forward(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        z: torch.Tensor,
        mask: torch.Tensor,
        n_queries: int | None = None,
        n_keys: int | None = None,
        attn_metadata: AttentionMetadata | None = None,
        buffers: PreallocatedBuffers | None = None,
        prepared_pair_biases: list[torch.Tensor] | None = None,
        prepared_conditioning_weights: tuple[torch.Tensor, ...] | None = None,
        prepared_conditioning: list[tuple[torch.Tensor, ...]] | None = None,
        extra_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply local atom or global token diffusion attention.

        Args:
            a: ``[B, N, C]`` locally or ``[B, S, N, C]`` globally.
            s: conditioning with the same leading dimensions as ``a``.
            z: ``[B, K, Q, Kv, C_z]`` locally or ``[B, N, N, C_z]`` globally;
                global ``z`` broadcasts over ``S``.
            mask: validity mask ``[B, N]``; locally ``None`` when the prepared
                biases carry the key mask.
            n_queries / n_keys: window sizes; both enable the local path.
            attn_metadata: optional local gather metadata.
            buffers: optional shared layer-stack buffers.
            prepared_pair_biases: projected biases; local windows include a singleton sample axis. Locally they
                may cover fewer batch items than ``a``, ``B = items * samples`` with each item's samples
                consecutive; ``z`` then only gives the window count.
            prepared_conditioning_weights: the token path's :meth:`conditioning_weights` of this rollout.
            prepared_conditioning: the atom path's :meth:`prepare_local_conditioning` of ``s`` for the items of
                ``prepared_pair_biases``; ``s`` may then be ``None``.
            extra_bias: optional ``[B, N, N]`` bias added to every global token attention head. Cannot be
                combined with ``prepared_pair_biases`` (which must already include ``extra_bias`` via
                :meth:`prepare_pair_biases`) or the local window path; either combination raises ``ValueError``.

        Returns:
            Updated representation with the same shape as ``a``.
        """
        local = n_queries is not None and n_keys is not None
        if local:
            B, N, _ = a.shape
            W, K = n_queries, z.shape[1]
            if attn_metadata is None:
                attn_metadata = self.build_attn_metadata(K, n_queries, n_keys, a.device)
            # Prepared conditioning needs prepared biases that carry the key mask.
            if prepared_conditioning is not None and (prepared_pair_biases is None or mask is not None):
                if s is None:
                    raise ValueError("prepared conditioning without s needs prepared pair biases that carry the mask")
                prepared_conditioning = None
            # Each batch item's samples take the sample axis, over which its prepared bias and conditioning
            # broadcast.
            items = B if prepared_pair_biases is None else prepared_pair_biases[0].shape[0]
            blocks = (items, B // items, K, W)
            a_in = to_blocks(a, K, W).view(*blocks, -1)  # [items, samples, K, W, c_a]
            s_in = None if prepared_conditioning is not None else to_blocks(s, K, W).view(*blocks, -1)
            z_in = z.unsqueeze(1)  # [B, 1, K, W, H, c_z]
            mask_in = None
            if mask is not None:
                mask_in = to_blocks(mask.unsqueeze(-1).to(a.dtype), K, W).view(blocks)  # [items, samples, K, W]
        else:
            # Global self-attention: no windowing, full pair bias, no gather.
            a_in, s_in, z_in, mask_in = a, s, z, mask
            attn_metadata = None

        # CuTeDSL reuses shared output buffers across layers.
        if buffers is None and self.pairwise_attention_backend == "CuTeDSL":
            buffers = {}

        # Count the CuTeDSL kernel's valid keys once for all layers, as the backend does.
        masks = None
        if not local and mask_in is not None and self.pairwise_attention_backend == "CuTeDSL":
            counts = (mask_in > 0.5).sum(dim=-1, dtype=torch.int32)
            masks = PrecomputedSingleMasks(single_mask=mask_in, mask_bias=counts)

        biases = prepared_pair_biases
        if extra_bias is not None:
            if local:
                raise ValueError("extra_bias is only supported for global token diffusion attention")
            if biases is not None:
                raise ValueError(
                    "extra_bias cannot be combined with prepared_pair_biases; "
                    "pass extra_bias to prepare_pair_biases instead"
                )
            biases = self.prepare_pair_biases(z_in, extra_bias=extra_bias)
        elif biases is None and self._precompute_bias:
            biases = self._precompute_all_biases(z_in)
        a_in = _run_layers(
            self.layers,
            a_in,
            s_in,
            z_in,
            biases,
            mask_in,
            attn_metadata,
            masks,
            buffers,
            token_conditioning=None if local else self.prepare_token_conditioning(s_in, prepared_conditioning_weights),
            local_conditioning=prepared_conditioning if local else None,
        )
        if local:
            return a_in.reshape(B, K * W, -1)[:, :N]
        return a_in
