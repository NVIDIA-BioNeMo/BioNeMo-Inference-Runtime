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

import dataclasses
import math
import os
import threading
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from typing import NamedTuple

import torch
import torch.nn as nn

from bionemo_ir._torch.attention_backend.interface import AttentionMetadata
from bionemo_ir._torch.attention_backend.utils import (
    PrecomputedPairMasks,
    PrecomputedSingleMasks,
    precompute_pair_masks,
    precompute_single_masks,
)
from bionemo_ir._torch.custom_ops.fused_ln_proj_moveaxis_pad import LNProjMoveaxisPad
from bionemo_ir._torch.custom_ops.kf_pair_transition_sm90 import (
    PackedPairTransitionWeights,
    invalidate_pair_transition_pack,
    is_kf_pair_transition_sm90_available,
    is_pack_current,
    pack_pair_transition_weights,
    run_kf_pair_transition_bias,
)
from bionemo_ir._torch.graph_optimization.region import GraphRegion
from bionemo_ir._torch.layers.attention import attention_projection_stream
from bionemo_ir._torch.layers.token_padding import (
    pad_single_token_dim,
    pad_trunk_tokens,
    round_up_tokens,
    unpad_trunk_tokens,
)
from bionemo_ir._torch.layers.transformers.blocks import (
    ConditionedTransformerBlock,
    PairUpdateBlock,
    pair_subbatch_size,
)
from bionemo_ir._torch.layers.transformers.diffusion_transformer import (
    _bias_projection_params,
    _invalidate_folded_weights_hook,
    _is_device_stream_capturing,
    _ParamCacheKey,
    _params_cache_key,
    _params_cache_matches,
    _record_cuda_cache_ready,
    _sync_cuda_cache_consumer,
    build_bias_mega_weight,
)
from bionemo_ir._torch.layers.transition import Transition
from bionemo_ir._torch.layers.triangle_nodes import (
    TriangleMultiplicationMetadata,
    precompute_trimul_metadata,
    set_trimul_token_padding,
)
from bionemo_ir.configs import BaseConfig
from bionemo_ir.dsl_kernels.triton.rms_linear_add import rms_linear_add
from bionemo_ir.runtime.buffers import PreallocatedBuffers

# Tracks the LocalLatentsTransformer instance currently driving its own trunk_graph.
# Unmanaged enclosing CUDA graphs cannot be invalidated on weight edits or retain
# pre-quantized E4M3 packs across repacking, so the SM90a fused path only runs under
# capture when trunk_graph owns the capture.
_ACTIVE_TRUNK_GRAPH_OWNER: ContextVar[int | None] = ContextVar("_bioir_active_trunk_graph_owner", default=None)


class RFProteinaTrunkLayer(ConditionedTransformerBlock):
    """Compatibility name for the RFProteína conditioned transformer block."""


class RFProteinaPairUpdate(PairUpdateBlock):
    """Compatibility name for the RFProteína pair-update block."""


# Datacenter Hopper and Blackwell parts whose SM count leaves a small pair update room to overlap attention.
_FORK_ATTENTION_ARCHES = frozenset({(9, 0), (10, 0), (10, 3), (10, 7)})
# Pair rows ``B * N * N`` where the overlap pays: tuned on GB300 for one design of 120 to 280 tokens.
_FORK_ATTENTION_PAIR_ROWS = (120 * 120, 280 * 280)

# The streaming pair-bias kernel projects at most this many heads in one pass.
_MAX_SHARED_PAIR_BIAS_HEADS = 64


def _shared_pair_bias_groups(
    pair_update_layers: nn.ModuleList, num_layers: int, max_layers: int
) -> list[tuple[int, ...]]:
    """Runs of consecutive layers that read one pair tensor, at most ``max_layers`` long."""
    groups, current = [], [0]
    for i in range(1, num_layers):
        updated = i - 1 < len(pair_update_layers) and pair_update_layers[i - 1] is not None
        if updated or len(current) == max_layers:
            groups.append(tuple(current))
            current = []
        current.append(i)
    groups.append(tuple(current))
    return groups


class TrunkMasks(NamedTuple):
    """A token mask padded as the trunk's layers run it, and the masks its passes derive from it."""

    padding_mask: torch.Tensor
    precomputed_masks: PrecomputedPairMasks | None
    precomputed_single_masks: PrecomputedSingleMasks
    trimul_metadata: TriangleMultiplicationMetadata


def _masked_pair(
    pair: torch.Tensor,
    padding_mask: torch.Tensor,
    tokens: int,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """``pair`` zeroed outside its pair mask and zero-padded to ``tokens`` along both token axes, in one pass.

    Equals padding first and masking the padded pair after, which reads and writes the pair twice.

    Args:
        pair: ``[B, N, N, C]`` pair representation.
        padding_mask: ``[B, N]`` boolean mask of real tokens.
        tokens: Padded token count, at least ``N``.
        out: Optional two ``[B, tokens, tokens, C]`` buffers, which both receive the result.

    Returns:
        ``[B, tokens, tokens, C]`` masked pair, the first of ``out`` when given.
    """
    mask = (padding_mask.unsqueeze(-1) & padding_mask.unsqueeze(-2)).unsqueeze(-1).to(pair.dtype)
    batch, n = padding_mask.shape
    if out is None and tokens == n:
        return pair * mask
    first = pair.new_empty((batch, tokens, tokens, pair.shape[-1])) if out is None else out[0]
    torch.mul(pair, mask, out=first[:, :n, :n])
    first[:, n:].zero_()
    first[:, :n, n:].zero_()
    if out is not None:
        out[1].copy_(first)
    return first


class LocalLatentsTransformer(nn.Module):
    """RFProteína velocity trunk operating on precomputed representations.

    Feature construction remains an external boundary for the model-first
    integration. ``single``, ``pair``, and ``condition`` correspond to the
    outputs of RFProteina's sequence, pair, and conditioning factories.

    As in Pairformer, backend-specific pair and single mask payloads are
    computed once before the layer loop and shared by every consumer. With
    ``enable_token_pad``, the layer loop runs on token dims zero-padded to a
    multiple of 8, and the heads read the trunk output sliced back to ``N``.
    """

    @classmethod
    def from_reference_state_dict(
        cls,
        weights: Mapping[str, torch.Tensor],
        *,
        heads: nn.Module | None = None,
        dtype: str = "bfloat16",
        attention_backend: str = "SDPA",
        enable_fp8: bool = False,
        device: torch.device | str | None = None,
    ) -> "LocalLatentsTransformer":
        """Load an inference trunk without an autoencoder, feature builder or simulator.

        Args:
            weights: Native score-network tensors under ``nn.``; merge adapters first.
            heads: Optional caller-owned readouts with ``requires_pair`` and
                ``forward(single, pair, padding_mask, emit_masks)``. Omit to use released heads.
            dtype: Numerical precision of the trunk and its readouts.
            attention_backend: BioIR pairwise-attention backend.
            enable_fp8: Allow FP8 operands for supported SM90/SM120 TriMul contractions and supported
                PairTransition layers (including when ``use_tri_mult`` is ``False``); PairTransition
                retains BF16 when its E4M3 variant is unavailable.
            device: Optional device to place the loaded module on.
        """
        from bionemo_ir.models.rfproteina.convert import (
            FEATURE_BUILDER_PREFIXES,
            load_rfproteina_trunk_checkpoint,
            reject_unused_source,
            rfproteina_trunk_config_from_weights,
        )

        config = rfproteina_trunk_config_from_weights(
            weights, dtype=dtype, pairwise_attention_backend=attention_backend, enable_fp8=enable_fp8
        )
        module = cls(config, heads=heads)
        report = load_rfproteina_trunk_checkpoint(module, weights)
        reject_unused_source(report, component="trunk", expected_unused=FEATURE_BUILDER_PREFIXES)
        module.eval()
        return module if device is None else module.to(device)

    def __init__(self, config: BaseConfig, heads: nn.Module | None = None, *, enable_fp8: bool | None = None) -> None:
        """
        Args:
            config: a :class:`~bionemo_ir.configs.BaseConfig` carrying the
                RFProteína trunk fields (see
                ``bionemo_ir.models.rfproteina.config.RFProteinaTrunkConfig``):
                ``token_dim``, ``pair_dim``, ``condition_dim``, ``latent_dim``,
                ``num_layers``, ``num_heads``, the transition / pair-update
                expansions, ``use_qk_norm`` / ``use_insertion_head`` /
                ``enable_token_pad`` toggles, ``pairwise_attention_backend``,
                and ``dtype`` / ``norm_epsilon``.
            enable_fp8: Override the trunk config's FP8 setting for this instance.
        """
        super().__init__()
        self.config = config
        self.dtype = config.torch_dtype
        self._fork_attention = (
            os.environ.get("BIOIR_RFD4_FORK_ATTN", "1") != "0"
            and (config.token_dim, config.pair_dim, config.num_heads) == (768, 384, 12)
            and config.pairwise_attention_backend in ("CuTeDSL", "SDPA")
        )
        self.token_dim = config.token_dim
        self.heads = None if heads is None else heads.to(dtype=self.dtype)

        cond_hidden = int(config.condition_dim * config.condition_transition_expansion)
        self.transition_c_1 = Transition(
            config.condition_dim,
            cond_hidden,
            dtype=self.dtype,
            normalize=False,
        )
        self.transition_c_2 = Transition(
            config.condition_dim,
            cond_hidden,
            dtype=self.dtype,
            normalize=False,
        )
        self.transformer_layers = nn.ModuleList(
            [
                RFProteinaTrunkLayer(
                    layer_idx=i,
                    token_dim=config.token_dim,
                    pair_dim=config.pair_dim,
                    condition_dim=config.condition_dim,
                    num_heads=config.num_heads,
                    transition_expansion=config.transition_expansion,
                    backend=config.pairwise_attention_backend,
                    mask_inf=config.mask_inf,
                    use_qk_norm=config.use_qk_norm,
                    eps=config.norm_epsilon,
                    dtype=self.dtype,
                    mask_left_aligned=config.pair_mask_left_aligned,
                    sanitize_masked_inputs=False,
                    require_inference_mode=False,
                )
                for i in range(config.num_layers)
            ]
        )
        self._enable_fp8 = config.enable_fp8 if enable_fp8 is None else enable_fp8
        self._sm90_ptb_eligible = (
            self._enable_fp8
            and self.dtype == torch.bfloat16
            and config.pair_dim == 384
            and config.pair_transition_expansion == 2
            and config.num_heads == 12
            and abs(float(config.norm_epsilon) - 1e-5) <= 1e-9
        )
        self.pair_update_layers = nn.ModuleList(
            [
                RFProteinaPairUpdate(
                    layer_idx=i,
                    token_dim=config.token_dim,
                    pair_dim=config.pair_dim,
                    trimul_hidden_dim=config.trimul_hidden_dim,
                    pair_transition_expansion=config.pair_transition_expansion,
                    pair_write=config.pair_write,
                    pair_mask_left_aligned=config.pair_mask_left_aligned,
                    trimul_high_precision=config.trimul_high_precision,
                    enable_fp8=self._enable_fp8,
                    eps=config.norm_epsilon,
                    dtype=self.dtype,
                    trimul_bias=config.trimul_bias,
                    pair_subbatch=config.pair_subbatch,
                )
                if i % config.pair_update_every == 0
                else None
                for i in range(config.num_layers - 1)
            ]
        )
        # Layers between two pair updates read one pair tensor, so one streaming pass projects all of their pair
        # biases. Each layer's RMSNorm gamma is folded into its projection in FP32, which reproduces the
        # per-layer kernel's own fold bit for bit.
        groups = _shared_pair_bias_groups(
            self.pair_update_layers, config.num_layers, max(1, _MAX_SHARED_PAIR_BIAS_HEADS // config.num_heads)
        )
        # The last group reads the pair a pass returns. Its projection also leaves each row's sum of squares, from
        # which the next pass's recycle norm takes its statistics, so a recycling trunk projects that group here
        # even when it is one layer.
        self._shared_pair_bias_groups = [
            group for group in groups if len(group) > 1 or (config.recycle_enabled and group == groups[-1])
        ]
        self._shared_pair_bias: dict[int, LNProjMoveaxisPad] = {}
        for size in {len(group) for group in self._shared_pair_bias_groups}:
            projection = LNProjMoveaxisPad(
                D=config.pair_dim,
                H=size * config.num_heads,
                dtype=self.dtype,
                rms_norm=True,
                eps=config.norm_epsilon,
                fp32_projection=True,
            )
            if projection.streams(self.dtype):
                self._shared_pair_bias[size] = projection
        self._pair_bias_pad_multiple = 8 if config.pairwise_attention_backend == "CuTeDSL" else -1

        self.recycle_enabled = config.recycle_enabled
        if self.recycle_enabled:
            # Per-pass flags for the pair recycle: a step's last pass has no next pass to recycle for. The kernel
            # reads the flag on the device, so one captured pass serves both.
            self.register_buffer("_recycle_next", torch.ones(1, dtype=torch.int32), persistent=False)
            self.register_buffer("_recycle_none", torch.zeros(1, dtype=torch.int32), persistent=False)
            self.s_cycle_norm = nn.RMSNorm(config.token_dim, eps=config.norm_epsilon, dtype=self.dtype)
            self.z_cycle_norm = nn.RMSNorm(config.pair_dim, eps=config.norm_epsilon, dtype=self.dtype)
            self.s_cycle_proj = nn.Linear(config.token_dim, config.token_dim, bias=False, dtype=self.dtype)
            self.z_cycle_proj = nn.Linear(config.pair_dim, config.pair_dim, bias=False, dtype=self.dtype)

        if heads is None:
            self._init_heads(config)

        self.enable_token_pad = config.enable_token_pad
        self.token_pad_spec = config.token_pad_spec
        spec = config.token_pad_spec
        self._pad_spec_per_call = dataclasses.replace(
            spec,
            pair_channel=tuple(k for k in spec.pair_channel if k != "pair"),
            single_last=tuple(k for k in spec.single_last if k != "padding_mask"),
        )
        set_trimul_token_padding(self, self.enable_token_pad)
        self._sm90_ptb_captured: dict[int, tuple[nn.Module, PackedPairTransitionWeights]] = {}
        self._sm90_ptb_in_flight = 0
        self.trunk_graph = GraphRegion(self, "trunk_step", config.graph_optimization_config)
        self._folded_weights_lock = threading.Lock()
        self._folded_weights_gen = 0
        self._shared_pair_bias_cache: (
            tuple[
                _ParamCacheKey,
                dict[int, tuple[tuple[int, ...], torch.Tensor, torch.Tensor]],
                dict[int, tuple[torch.Tensor, torch.Tensor | None]] | None,
                tuple[torch.Tensor, ...],
                tuple[torch.cuda.Stream, torch.cuda.Event] | None,
            ]
            | None
        ) = None
        self._z_cycle_weight_cache: (
            tuple[
                tuple[torch.dtype, _ParamCacheKey],
                torch.Tensor,
                tuple[torch.cuda.Stream, torch.cuda.Event] | None,
            ]
            | None
        ) = None
        self.register_load_state_dict_post_hook(_invalidate_folded_weights_hook)

    def __getstate__(self) -> dict[str, object]:
        state = dict(super().__getstate__())
        state.pop("_folded_weights_lock", None)
        state["_shared_pair_bias_cache"] = None
        state["_z_cycle_weight_cache"] = None
        state["_sm90_ptb_captured"] = {}
        state["_sm90_ptb_in_flight"] = 0
        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        super().__setstate__(state)
        self._folded_weights_lock = threading.Lock()
        self._folded_weights_gen = getattr(self, "_folded_weights_gen", 0)
        self._shared_pair_bias_cache = None
        self._z_cycle_weight_cache = None
        self._sm90_ptb_captured = {}
        self._sm90_ptb_in_flight = 0

    def _invalidate_folded_weights(self) -> None:
        with self._folded_weights_lock:
            self._folded_weights_gen += 1
            self._shared_pair_bias_cache = None
            self._z_cycle_weight_cache = None

    def _reset_sm90_ptb_state(self) -> None:
        """Reset captured trunk graphs (when pinned to SM90a packs) and clear transition packs."""
        with self._folded_weights_lock:
            has_captured = bool(self._sm90_ptb_captured)
        if has_captured:
            self.trunk_graph.reset()
            with self._folded_weights_lock:
                self._sm90_ptb_captured.clear()
        for pair_update in self.pair_update_layers:
            if pair_update is not None:
                invalidate_pair_transition_pack(pair_update.transition_out)

    def post_load_weights(self) -> None:
        """Drop cached folded weights so the next pass rebuilds them from loaded parameters.

        Call this after out-of-band ``.data`` mutations that bypass PyTorch's
        parameter version counter.
        """
        self._invalidate_folded_weights()
        self._reset_sm90_ptb_state()

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> "LocalLatentsTransformer":
        self._invalidate_folded_weights()
        if hasattr(self, "pair_update_layers"):
            self._reset_sm90_ptb_state()
        return super()._apply(fn, recurse=recurse)

    def _init_heads(self, config: BaseConfig) -> None:
        """Released-checkpoint readouts for standalone use without caller-owned heads."""
        self.local_latents_linear = nn.Sequential(
            nn.RMSNorm(config.token_dim, eps=config.norm_epsilon, dtype=self.dtype),
            nn.Linear(config.token_dim, config.latent_dim, bias=False, dtype=self.dtype),
        )
        self.ca_linear = nn.Sequential(
            nn.RMSNorm(config.token_dim, eps=config.norm_epsilon, dtype=self.dtype),
            nn.Linear(config.token_dim, 3, bias=False, dtype=self.dtype),
        )
        self.use_sequence_readout = config.use_sequence_readout
        if self.use_sequence_readout:
            self.sequence_readout = nn.Sequential(
                nn.RMSNorm(config.token_dim, eps=config.norm_epsilon, dtype=self.dtype),
                nn.Linear(config.token_dim, config.sequence_readout_classes, bias=False, dtype=self.dtype),
            )
        self.use_insertion_head = config.use_insertion_head
        if self.use_insertion_head:
            self.insertion_q_proj = nn.Linear(config.token_dim, config.token_dim, bias=False, dtype=self.dtype)
            self.insertion_k_proj = nn.Linear(config.token_dim, config.token_dim, bias=False, dtype=self.dtype)
            self._insertion_head_scale = config.token_dim**-0.5

    def _invalidate_stale_sm90_ptb_graphs(self) -> None:
        """Drop captured trunk graphs if any pair-transition weight baked into an SM90a E4M3 pack changed."""
        with self._folded_weights_lock:
            items = tuple(self._sm90_ptb_captured.values())
            in_flight = self._sm90_ptb_in_flight
        if not items:
            return
        if in_flight == 0 and not any(tracker.graph_state_by_key for tracker in self.trunk_graph.all_trackers()):
            with self._folded_weights_lock:
                if self._sm90_ptb_in_flight == 0:
                    self._sm90_ptb_captured.clear()
            return
        if any(not is_pack_current(transition, packed) for transition, packed in items):
            self.trunk_graph.reset()
            with self._folded_weights_lock:
                self._sm90_ptb_captured.clear()

    def _padded_tokens(self, tokens: int) -> int:
        """The token count the layers run at: ``tokens`` rounded up to the TriMul alignment when padding is on."""
        return round_up_tokens(tokens) if self.enable_token_pad else tokens

    def initial_pair_buffers(
        self, batch: int, tokens: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """The trunk's buffers for a step's initial pair when its passes would run as CUDA graphs, else ``None``.

        Both are ``[batch, padded, padded, pair_dim]``, ``padded`` being the trunk's token padding of ``tokens``:
        the first holds the step's ``pair_init`` and the second the first pass's ``pair``, which the passes then
        recycle in place. The captured passes borrow both, so a producer that writes the masked pair into both,
        with zeros outside it, spares the graph its input copies; see ``pair_in_buffers`` of :meth:`forward`. The
        graph region keeps them as long as it keeps graphs.
        """
        padded = self._padded_tokens(tokens)
        if not self.trunk_graph.captures(num_tokens=padded):
            return None
        shape = (batch, padded, padded, self.config.pair_dim)
        key = ("initial_pair", shape, device)

        def _allocate() -> tuple[torch.Tensor, torch.Tensor]:
            if device.type == "cuda":
                needed_bytes = 2 * math.prod(shape) * self.dtype.itemsize
                free_bytes, _ = torch.cuda.mem_get_info(device)
                cached_free = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
                if needed_bytes > free_bytes + cached_free:
                    raise MemoryError("insufficient CUDA memory for trunk initial_pair_buffers")
            return tuple(torch.zeros(shape, device=device, dtype=self.dtype) for _ in range(2))

        try:
            return self.trunk_graph.borrowed_buffers(key, _allocate)
        except (MemoryError, torch.cuda.OutOfMemoryError):
            return None

    def prepare_masks(self, padding_mask: torch.Tensor) -> TrunkMasks:
        """The token mask padded as the layers run it, and the masks the passes derive from it.

        A rollout's steps share their mask, so a rollout builds these once and hands them to every
        :meth:`forward`; the captured passes then find these stable inputs unchanged and copy none of them in.

        Args:
            padding_mask: ``[B, N]`` mask of real tokens.

        Returns:
            The padded ``[B, P]`` boolean mask, the pair masks, the single masks and the TriMul metadata.
        """
        padding_mask = padding_mask.to(torch.bool)
        batch, tokens = padding_mask.shape
        padded = self._padded_tokens(tokens)
        if padded != tokens and "padding_mask" in self.token_pad_spec.single_last:
            padding_mask = pad_single_token_dim(padding_mask, padded - tokens, has_channel=False)
        # Every layer masks with these, so each form is computed once.
        pair_mask = padding_mask.unsqueeze(-1) & padding_mask.unsqueeze(-2)
        precomputed_masks = None
        if self.config.pair_mask_left_aligned:
            precomputed_masks = precompute_pair_masks(
                "CuTeDSL",
                pair_mask,
                inf=self.config.mask_inf,
                dtype=self.dtype,
                activation_dtype=self.dtype,
            )
        # The TriMul metadata reads only the padded pair's layout.
        layout = torch.empty((batch, padded, padded, 0), device=padding_mask.device, dtype=self.dtype)
        return TrunkMasks(
            padding_mask=padding_mask,
            precomputed_masks=precomputed_masks,
            precomputed_single_masks=precompute_single_masks(
                self.config.pairwise_attention_backend,
                padding_mask,
                inf=self.config.mask_inf,
                activation_dtype=self.dtype,
            ),
            trimul_metadata=precompute_trimul_metadata(
                layout,
                precomputed_masks.mask_bias if precomputed_masks is not None else None,
                precomputed_masks.mask_bias_transposed if precomputed_masks is not None else None,
                enabled=self.config.pair_mask_left_aligned,
            ),
        )

    def _fold_shared_pair_bias_weights(self) -> dict[int, tuple[tuple[int, ...], torch.Tensor, torch.Tensor]]:
        """Each shared group, its FP32 folded projection and a unit gamma, keyed by the group's first layer.

        Rebuilt per call so weight loading and in-place edits are observed, as the decoder's bias precompute is;
        one fold covers every shared layer, and each group takes its rows.
        """
        shared, _ = self._fold_shared_pair_bias_weights_and_bf16(want_bf16=False)
        return shared

    def _fold_shared_pair_bias_weights_and_bf16(
        self, *, want_bf16: bool = False
    ) -> tuple[
        dict[int, tuple[tuple[int, ...], torch.Tensor, torch.Tensor]],
        dict[int, tuple[torch.Tensor, torch.Tensor | None]],
    ]:
        """Fold shared pair-bias weights (FP32) and optionally pre-cast contiguous BF16 slices for SM90a fusion."""
        groups = [group for group in self._shared_pair_bias_groups if len(group) in self._shared_pair_bias]
        if not groups:
            return {}, {}
        layers = [self.transformer_layers[i] for group in groups for i in group]
        param = layers[0].mha.proj_z[-1].weight
        capturing = _is_device_stream_capturing(param.device)
        params = None if capturing or torch.is_grad_enabled() else _bias_projection_params(layers, attn_attr="mha")
        cache_key = None if params is None else _params_cache_key(params)
        gen = -1
        if cache_key is not None and params is not None:
            with self._folded_weights_lock:
                gen = self._folded_weights_gen
                cached = self._shared_pair_bias_cache
                if cached is not None and _params_cache_matches(cached[0], cache_key[0], params):
                    if not want_bf16 or cached[2] is not None:
                        _sync_cuda_cache_consumer(cached[3], cached[4])
                        return cached[1], cached[2] or {}
        folded = build_bias_mega_weight(layers, attn_attr="mha", dtype=torch.float32)  # [layers * heads, pair_dim]
        unit_gamma = torch.ones(folded.shape[-1], device=folded.device, dtype=torch.float32)
        build_bf16 = want_bf16 or (self._sm90_ptb_eligible and self.dtype == torch.bfloat16)
        folded_bf16 = folded.to(torch.bfloat16).contiguous() if build_bf16 else None
        shared, shared_bf16, start = {}, {}, 0
        heads = self.config.num_heads
        for group in groups:
            rows = len(group) * heads
            shared[group[0]] = (group, folded[start : start + rows], unit_gamma)
            if folded_bf16 is not None and len(group) in (1, 2):
                f0 = folded_bf16[start : start + heads]
                f1 = folded_bf16[start + heads : start + 2 * heads] if len(group) == 2 else None
                shared_bf16[group[0]] = (f0, f1)
            start += rows
        if cache_key is not None:
            tensors: tuple[torch.Tensor, ...] = (
                (folded, unit_gamma, folded_bf16) if folded_bf16 is not None else (folded, unit_gamma)
            )
            ready = _record_cuda_cache_ready(tensors)
            with self._folded_weights_lock:
                if self._folded_weights_gen == gen:
                    self._shared_pair_bias_cache = (
                        cache_key,
                        shared,
                        shared_bf16 if folded_bf16 is not None else None,
                        tensors,
                        ready,
                    )
        return shared, shared_bf16

    def _project_shared_pair_biases(
        self,
        pair: torch.Tensor,
        group: tuple[int, ...],
        weight: torch.Tensor,
        unit_gamma: torch.Tensor,
        with_row_sumsq: bool = False,
    ) -> tuple[dict[int, torch.Tensor], torch.Tensor | None]:
        """Project a group's pair biases in one pass; an empty dict leaves each layer to project its own.

        Args:
            pair: ``[B, N, N, pair_dim]`` pair representation that the group's layers read.
            group: Indices of consecutive layers that read ``pair``.
            weight: The group's FP32 folded projection ``[len(group) * num_heads, pair_dim]``.
            unit_gamma: FP32 ones ``[pair_dim]``; the gammas are already in ``weight``.
            with_row_sumsq: Also return each pair row's sum of squares, which the projection takes as it reads
                ``pair``.

        Returns:
            Each layer's ``[B, num_heads, N, N_padded]`` bias, a view of one projection, and the FP32 ``[B, N, N]``
            row sums when asked for and projected here, else ``None``.
        """
        if not (pair.is_cuda and pair.is_contiguous() and pair.dtype == self.dtype):
            return {}, None
        row_sumsq = pair.new_empty(pair.shape[:-1], dtype=torch.float32) if with_row_sumsq else None
        bias = self._shared_pair_bias[len(group)](
            pair, unit_gamma, None, weight, pad_multiple=self._pair_bias_pad_multiple, row_sumsq=row_sumsq
        )
        heads = self.config.num_heads
        return {layer: bias.narrow(-3, k * heads, heads) for k, layer in enumerate(group)}, row_sumsq

    def _recycles_pair_from_sums(self) -> bool:
        """Whether the pair recycle takes its norm statistics from the last pair-bias projection's row sums."""
        return self.recycle_enabled and len(self._shared_pair_bias_groups[-1]) in self._shared_pair_bias

    def _recycle_pair(
        self,
        pair: torch.Tensor,
        pair_init: torch.Tensor,
        pair_sumsq: torch.Tensor | None,
        out: torch.Tensor | None = None,
        active: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``pair_init + z_cycle_proj(z_cycle_norm(pair))``, the next pass's pair.

        Given each row's sum of squares, the norm needs no pass of its own: its gamma folds into the projection
        weight, and one GEMM reads the raw pair, scales each row of its FP32 product by the row's rstd and adds
        ``pair_init`` before rounding (:func:`rms_linear_add`). That rounds the folded weight to the pair's dtype
        where the plain form rounds the normalized pair and the product.

        Args:
            pair: ``[B, N, N, pair_dim]`` pair a pass ends with.
            pair_init: ``[B, N, N, pair_dim]`` initial pair representation.
            pair_sumsq: FP32 ``[B, N, N]`` sums of squares of ``pair``'s rows, or ``None`` to normalize ``pair``.
            out: Optional output, which may share ``pair``'s storage.
            active: Optional ``[1]`` int32 device flag; zero skips the fused GEMM and leaves the result undefined.
                The plain form always computes it.

        Returns:
            ``out``, or a new contiguous ``[B, N, N, pair_dim]`` tensor.
        """
        if pair_sumsq is None:
            update = self.z_cycle_proj(self.z_cycle_norm(pair))
            return (pair_init + update).contiguous() if out is None else torch.add(pair_init, update, out=out)
        weight = self._folded_z_cycle_weight(pair.dtype)
        return rms_linear_add(pair_init, pair, weight, pair_sumsq, eps=self.z_cycle_norm.eps, out=out, active=active)

    def _folded_z_cycle_weight(self, dtype: torch.dtype) -> torch.Tensor:
        proj_w = self.z_cycle_proj.weight
        norm_w = self.z_cycle_norm.weight
        capturing = _is_device_stream_capturing(proj_w.device)
        if capturing or torch.is_grad_enabled():
            return (proj_w * norm_w).to(dtype)
        params = (proj_w, norm_w)
        cache_key = _params_cache_key(params)
        gen = -1
        if cache_key is not None:
            with self._folded_weights_lock:
                gen = self._folded_weights_gen
                cached = self._z_cycle_weight_cache
                if (
                    cached is not None
                    and cached[0][0] == dtype
                    and _params_cache_matches(cached[0][1], cache_key[0], params)
                ):
                    _sync_cuda_cache_consumer((cached[1],), cached[2])
                    return cached[1]
        weight = (proj_w * norm_w).to(dtype)
        if cache_key is not None:
            ready = _record_cuda_cache_ready((weight,))
            with self._folded_weights_lock:
                if self._folded_weights_gen == gen:
                    self._z_cycle_weight_cache = ((dtype, cache_key), weight, ready)
        return weight

    def _attention_streams(
        self, single: torch.Tensor, metadata: AttentionMetadata | None
    ) -> tuple[torch.cuda.Stream | None, torch.cuda.Stream | None]:
        """Streams for a captured pass whose pair updates leave the GPU room to overlap the next layer's head.

        A pair track of ``B * N * N`` rows within :data:`_FORK_ATTENTION_PAIR_ROWS` does not fill the GPU, so the
        next layer's AdaLN and projections run alongside each even layer's pair update. The fork is captured once;
        eager calls would pay its host scheduling cost on every layer.
        """
        batch, tokens = single.shape[:2]
        low, high = _FORK_ATTENTION_PAIR_ROWS
        if not (
            self._fork_attention
            and single.is_cuda
            and single.dtype == torch.bfloat16
            and metadata is None
            and low <= batch * tokens * tokens <= high
            and torch.cuda.get_device_capability(single.device) in _FORK_ATTENTION_ARCHES
        ):
            return None, None
        # Capture state is per device, so ask the one the pass runs on.
        with torch.cuda.device(single.device):
            if not torch.cuda.is_current_stream_capturing():
                return None, None
        main = torch.cuda.current_stream(single.device)
        return main, attention_projection_stream(main)

    def _sm90_bias_norms_compatible(self, group: tuple[int, ...]) -> bool:
        """Whether every consumer in ``group`` uses bias-free RMSNorm with ``eps == 1e-5``."""
        for idx in group:
            proj_z = self.transformer_layers[idx].mha.proj_z
            if (
                len(proj_z) <= 1
                or not isinstance(proj_z[0], nn.RMSNorm)
                or getattr(proj_z[0], "bias", None) is not None
                or getattr(proj_z[-1], "bias", None) is not None
            ):
                return False
            eps = getattr(proj_z[0], "eps", None)
            if eps is None or abs(float(eps) - 1e-5) > 1e-9:
                return False
        return True

    def _run_pair_update(
        self,
        pair_update: RFProteinaPairUpdate,
        single: torch.Tensor,
        pair: torch.Tensor,
        padding_mask: torch.Tensor,
        trimul_metadata: TriangleMultiplicationMetadata,
        *,
        precomputed_masks: PrecomputedPairMasks | None,
        precomputed_single_masks: PrecomputedSingleMasks | None,
        inplace_pair: bool,
        pair_scratch: torch.Tensor | None,
        next_bias_entry: tuple[tuple[int, ...], torch.Tensor, torch.Tensor | None] | None,
        next_bias_bf16: tuple[torch.Tensor, torch.Tensor | None] | None = None,
        carried: torch.Tensor,
        pair_init: torch.Tensor,
        padded_keys: int,
        want_sumsq: bool,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor] | None, torch.Tensor | None]:
        """Run one pair-update block, fusing ``transition_out`` + next-layer pair biases on SM90a when eligible."""
        if (
            next_bias_entry is not None
            and pair_subbatch_size(pair.shape[0], pair.shape[1], pair_update.pair_subbatch) == pair.shape[0]
        ):
            group, weight_fp32, _ = next_bias_entry
            if (
                len(group) in (1, 2)
                and weight_fp32.shape == (len(group) * 12, 384)
                and self._sm90_bias_norms_compatible(group)
                and (packed := pack_pair_transition_weights(pair_update.transition_out, pair.device)) is not None
            ):
                z_pre, pair_mask_value = pair_update._forward_pre_transition(
                    single,
                    pair,
                    padding_mask,
                    trimul_metadata,
                    precomputed_masks=precomputed_masks,
                    precomputed_single_masks=precomputed_single_masks,
                    inplace_pair=inplace_pair,
                    pair_scratch=pair_scratch,
                )
                z_pre = z_pre.contiguous()
                pair_storage = pair.untyped_storage().data_ptr()
                reuse_pair = (
                    pair_storage != carried.untyped_storage().data_ptr()
                    and pair_storage != pair_init.untyped_storage().data_ptr()
                    and pair.is_contiguous()
                )
                if next_bias_bf16 is not None:
                    fold0, fold1 = next_bias_bf16
                else:
                    fold0 = weight_fp32[:12].to(torch.bfloat16).contiguous()
                    fold1 = weight_fp32[12:24].to(torch.bfloat16).contiguous() if len(group) == 2 else None
                fused = run_kf_pair_transition_bias(
                    z_pre,
                    packed,
                    padding_mask,
                    fold0,
                    fold1,
                    z_out=pair if reuse_pair else None,
                    padded_keys=padded_keys,
                    with_row_sumsq=want_sumsq,
                )
                if fused is not None:
                    if _is_device_stream_capturing(pair.device):
                        # Only trunk_graph-owned captures reach this branch; pin the packed tensors
                        # so eager re-quantization cannot free addresses baked into a live trunk graph.
                        with self._folded_weights_lock:
                            self._sm90_ptb_captured[id(pair_update.transition_out)] = (
                                pair_update.transition_out,
                                packed,
                            )
                    z_out, bout0, bout1, rs_out = fused
                    biases = {group[0]: bout0}
                    if bout1 is not None:
                        biases[group[1]] = bout1
                    return z_out, biases, rs_out if want_sumsq else None
                return pair_update.transition_out(z_pre, mask=pair_mask_value, residual=True, inplace=True), None, None

        updated = pair_update(
            single,
            pair,
            padding_mask,
            trimul_metadata,
            precomputed_masks=precomputed_masks,
            precomputed_single_masks=precomputed_single_masks,
            inplace_pair=inplace_pair,
            pair_scratch=pair_scratch,
        )
        return updated, None, None

    def trunk_step(
        self,
        *,
        single: torch.Tensor,
        pair: torch.Tensor,
        single_init: torch.Tensor,
        pair_init: torch.Tensor,
        condition: torch.Tensor,
        padding_mask: torch.Tensor,
        trimul_metadata: TriangleMultiplicationMetadata,
        precomputed_masks: PrecomputedPairMasks | None,
        precomputed_single_masks: PrecomputedSingleMasks,
        metadata: AttentionMetadata | None,
        buffers: PreallocatedBuffers | None,
        recycles: torch.Tensor | None = None,
        return_pair: bool = False,
        prepare_condition: bool = False,
        inplace_single: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one pass of the layer stack between the recycles of its single and its pair.

        This is the repeated computation: every recycle of every denoising step runs it, over the
        per-step tensors the caller resolves once. A recycling trunk folds the running single state
        in first; the zero state it starts from contributes exactly zero through the bias-free norm
        and projection, so the first pass needs no separate form.

        The pair recycles at the end of the pass instead (:meth:`_recycle_pair`), into ``pair``,
        which nothing reads after the first pair update, so a captured step hands that static
        buffer back without a copy. A first pass given ``pair_init`` itself, which every pass reads
        again, writes a new tensor instead. ``recycles`` is a device flag that is zero for a step's last pass,
        whose recycle no pass would read. With ``inplace_single``, overwrite and return the single input as well.
        With ``prepare_condition``, run both condition transitions before applying the layer stack.

        Returns:
            ``(single, pair)``: the pass's single representation and the next pass's pair, or the
            pass's own pair without recycling.
        """
        single_state = single
        if prepare_condition:
            condition = self.transition_c_2(self.transition_c_1(condition, padding_mask), padding_mask)
        if self.recycle_enabled:
            single = single_init + self.s_cycle_proj(self.s_cycle_norm(single))
        carried = pair
        initial = carried.untyped_storage().data_ptr() == pair_init.untyped_storage().data_ptr()
        can_overwrite_carried = self.recycle_enabled and not return_pair and not initial
        pair_owned = False
        tokens = pair.shape[1]
        capturing = _is_device_stream_capturing(pair.device)
        use_sm90_ptb = (
            self._sm90_ptb_eligible
            and pair.dtype == torch.bfloat16
            and 16 <= tokens <= 65535
            and (not capturing or _ACTIVE_TRUNK_GRAPH_OWNER.get() == id(self))
            and is_kf_pair_transition_sm90_available(pair.device)
        )
        shared_bias_weights, shared_bias_bf16 = self._fold_shared_pair_bias_weights_and_bf16(want_bf16=use_sm90_ptb)
        # The last shared projection reads the pair the pass ends with, so its row sums are the recycle's.
        sums_layer = self._shared_pair_bias_groups[-1][0] if self._recycles_pair_from_sums() else None
        pair_sumsq = None
        pair_biases: dict[int, torch.Tensor] = {}
        main, aux = self._attention_streams(single, metadata)
        forked = False
        pad_mult = self._pair_bias_pad_multiple
        padded_keys = ((tokens + pad_mult - 1) // pad_mult) * pad_mult if pad_mult > 0 else tokens
        for i, layer in enumerate(self.transformer_layers):
            if i in shared_bias_weights and i not in pair_biases:
                pair_biases, pair_sumsq = self._project_shared_pair_biases(
                    pair, *shared_bias_weights[i], with_row_sumsq=i == sums_layer
                )
            pair_bias = pair_biases.pop(i, None)
            # As the decoder's bias precompute does, the layer takes its projected bias in place of the pair.
            if pair_bias is not None:
                layer.mha.bias_proj = False
            try:
                single = layer(
                    single,
                    pair if pair_bias is None else pair_bias,
                    condition,
                    padding_mask,
                    metadata=metadata,
                    buffers=buffers,
                    precomputed_single_masks=precomputed_single_masks,
                    projection_stream=aux if forked else None,
                )
            finally:
                forked = False
                if pair_bias is not None:
                    layer.mha.bias_proj = True
            if i >= len(self.pair_update_layers) or (pair_update := self.pair_update_layers[i]) is None:
                continue
            if aux is not None and i % 2 == 0:
                aux.wait_stream(main)
                forked = True
            pair_scratch = (
                carried
                if (
                    can_overwrite_carried
                    and pair_owned
                    and carried.untyped_storage().data_ptr() != pair.untyped_storage().data_ptr()
                )
                else None
            )
            next_idx = i + 1
            pair, fused_biases, fused_sumsq = self._run_pair_update(
                pair_update,
                single,
                pair,
                padding_mask,
                trimul_metadata,
                precomputed_masks=precomputed_masks,
                precomputed_single_masks=precomputed_single_masks,
                inplace_pair=pair_owned,
                pair_scratch=pair_scratch,
                next_bias_entry=shared_bias_weights.get(next_idx) if use_sm90_ptb else None,
                next_bias_bf16=shared_bias_bf16.get(next_idx) if use_sm90_ptb else None,
                carried=carried,
                pair_init=pair_init,
                padded_keys=padded_keys,
                want_sumsq=next_idx == sums_layer,
            )
            if fused_biases is not None:
                pair_biases = fused_biases
                if fused_sumsq is not None:
                    pair_sumsq = fused_sumsq
            pair_owned = True
        if self.recycle_enabled and not return_pair:
            pair = self._recycle_pair(pair, pair_init, pair_sumsq, out=None if initial else carried, active=recycles)
        if inplace_single:
            single = single_state.copy_(single)
        return single, pair

    def forward_features(
        self,
        single: torch.Tensor,
        pair: torch.Tensor,
        condition: torch.Tensor,
        padding_mask: torch.Tensor,
        metadata: AttentionMetadata | None = None,
        buffers: PreallocatedBuffers | None = None,
        recycle_depth: int = 1,
        pair_in_buffers: bool = False,
        masks: TrunkMasks | None = None,
        return_pair: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return final trunk features for caller-owned PyTorch readouts.

        Args:
            single: Initial token representation ``[B, N, token_dim]``.
            pair: Initial pair representation ``[B, N, N, pair_dim]``.
            condition: Initial condition representation
                ``[B, N, condition_dim]``, or one row per trunk pass
                ``[recycle_depth, B, N, condition_dim]`` when the checkpoint
                conditions on the recycle index. A single condition is shared
                by every pass.
            padding_mask: Boolean valid-token mask ``[B, N]``.
            metadata: Optional pairwise-attention metadata.
            buffers: Optional preallocated Torch buffers.
            recycle_depth: Number of trunk passes for this denoising step.
            pair_in_buffers: ``pair`` is the first of :meth:`initial_pair_buffers` cut to ``[B, N, N, C]``, and
                both buffers already hold the masked pair, zero-padded.
            masks: :meth:`prepare_masks` of ``padding_mask``, which a rollout builds once; built here when omitted.
            return_pair: Return the final pair track before recycling, with both token axes unpadded.
                False avoids retaining/copying that track when heads only consume single features.

        Returns:
            Single ``[B, N, token_dim]`` and pair ``[B, N, N, pair_dim]`` (or ``None``).
            Outputs remain valid after subsequent calls, including CUDA graph replay.
        """
        if recycle_depth < 0:
            raise ValueError(f"recycle_depth must be non-negative, got {recycle_depth}")
        if not self.recycle_enabled and recycle_depth > 1:
            raise ValueError("recycle_depth > 1 requires a recycling checkpoint")
        padding_mask = padding_mask.to(torch.bool)
        if masks is None:
            masks = self.prepare_masks(padding_mask)
        n_true = padding_mask.shape[-1]
        padded = self._padded_tokens(n_true)
        enclosing_capture = _is_device_stream_capturing(pair.device)
        if not pair_in_buffers and not enclosing_capture:
            self._invalidate_stale_sm90_ptb_graphs()
        pair_buffers = (
            self.initial_pair_buffers(padding_mask.shape[0], n_true, padding_mask.device)
            if pair_in_buffers or pair.dtype == self.dtype
            else None
        )
        if pair_in_buffers:
            if pair_buffers is None or pair.data_ptr() != pair_buffers[0].data_ptr():
                raise ValueError("pair_in_buffers needs pair to be the first of the trunk's initial-pair buffers")
            pair_init, first_pair = pair_buffers
            if not enclosing_capture:
                self._invalidate_stale_sm90_ptb_graphs()
        else:
            pair_init = _masked_pair(pair, padding_mask, padded, out=pair_buffers)
            first_pair = pair_init if pair_buffers is None else pair_buffers[1]
        # The caller's pair is only read once, by the masked init.
        del pair
        if self.enable_token_pad:
            tracks, _, n_true = pad_trunk_tokens(
                {"single": single, "condition": condition}, n_true, self._pad_spec_per_call
            )
            single, condition = tracks["single"], tracks["condition"]
            del tracks
        padding_mask, precomputed_masks, precomputed_single_masks, trimul_metadata = masks

        depth = max(1, recycle_depth)
        # A leading pass axis supplies one condition per trunk pass. A single
        # condition is shared, which is every checkpoint that has no recycle feature.
        if condition.ndim == 4:
            if condition.shape[0] != depth:
                raise ValueError(f"condition has {condition.shape[0]} recycle passes, but recycle_depth is {depth}")
        elif condition.ndim != 3:
            raise ValueError(f"condition must be [B, N, C] or [recycle_depth, B, N, C], got {tuple(condition.shape)}")

        # Keep each GEMM's row count unchanged. Per-pass conditions run inside the trunk graph;
        # a condition shared by several passes still needs its transitions only once.
        prepare_condition = condition.ndim == 4
        if not prepare_condition:
            condition = self.transition_c_2(self.transition_c_1(condition, padding_mask), padding_mask)
        single_init = single * padding_mask.unsqueeze(-1).to(single.dtype)
        del single

        step = {
            "single_init": single_init,
            "pair_init": pair_init,
            "padding_mask": padding_mask,
            "trimul_metadata": trimul_metadata,
            "precomputed_masks": precomputed_masks,
            "precomputed_single_masks": precomputed_single_masks,
            "metadata": metadata,
            "buffers": buffers,
        }
        # Recycling the zero state contributes exactly zero, so the first pass takes the same form
        # as the rest and one captured step serves every recycle depth. The pair recycles at the end
        # of each pass, so the first pass reads the initial pair: ``pair_init`` itself, or the
        # second initial-pair buffer, which holds the same values.
        inplace_single = self.recycle_enabled and pair_buffers is not None
        single = torch.zeros_like(single_init) if self.recycle_enabled else single_init
        pair = first_pair
        passes = depth if self.recycle_enabled else 1
        owner_token = None
        if not enclosing_capture:
            with self._folded_weights_lock:
                self._sm90_ptb_in_flight += 1
            owner_token = _ACTIVE_TRUNK_GRAPH_OWNER.set(id(self))
        try:
            for cycle in range(passes):
                recycles = None
                if self.recycle_enabled:
                    recycles = self._recycle_next if cycle + 1 < passes else self._recycle_none
                single, pair = self.trunk_graph(
                    single=single,
                    pair=pair,
                    condition=condition[cycle] if condition.ndim == 4 else condition,
                    prepare_condition=prepare_condition,
                    inplace_single=inplace_single,
                    recycles=recycles,
                    return_pair=return_pair and cycle + 1 == passes,
                    **step,
                )
        finally:
            if owner_token is not None:
                _ACTIVE_TRUNK_GRAPH_OWNER.reset(owner_token)
                with self._folded_weights_lock:
                    self._sm90_ptb_in_flight -= 1

        (single,) = unpad_trunk_tokens(single, n_true=n_true, kinds=("single",))
        if inplace_single:
            # Replays hand back their static state. Only the final pass escapes to the caller.
            single = single.clone()
        if not return_pair:
            return single, None
        (pair,) = unpad_trunk_tokens(pair, n_true=n_true, kinds=("pair",))
        return single, pair

    def forward(
        self,
        single: torch.Tensor,
        pair: torch.Tensor,
        condition: torch.Tensor,
        padding_mask: torch.Tensor,
        metadata: AttentionMetadata | None = None,
        buffers: PreallocatedBuffers | None = None,
        recycle_depth: int = 1,
        pair_in_buffers: bool = False,
        masks: TrunkMasks | None = None,
        emit_masks: dict[str, torch.Tensor] | None = None,
        *,
        compute_insertion_logits: bool = True,
    ) -> dict[str, dict[str, torch.Tensor]]:
        """Apply ordinary PyTorch heads to accelerated trunk features in the caller's token layout.

        When caller-supplied ``heads`` are attached, they receive the trunk features directly and
        ``compute_insertion_logits`` does not affect their outputs.
        """
        padding_mask = padding_mask.to(torch.bool)
        single, pair = self.forward_features(
            single,
            pair,
            condition,
            padding_mask,
            metadata,
            buffers,
            recycle_depth,
            pair_in_buffers,
            masks,
            return_pair=self.heads is not None and self.heads.requires_pair,
        )
        if self.heads is not None:
            return self.heads(single, pair, padding_mask, emit_masks)
        valid = padding_mask.unsqueeze(-1).to(single.dtype)
        output = {
            "bb_ca": {"v": self.ca_linear(single) * valid},
            "local_latents": {"v": self.local_latents_linear(single) * valid},
        }
        if self.use_sequence_readout:
            # Upstream trains this probe on a detached track; detaching keeps
            # the inference graph identical to it.
            output["sequence"] = {"logits": self.sequence_readout(single.detach()) * valid}
        if self.use_insertion_head and compute_insertion_logits:
            insertion_single = single.detach()
            q = self.insertion_q_proj(insertion_single)
            k = self.insertion_k_proj(insertion_single)
            logits = torch.bmm(q, k.transpose(1, 2))
            output["insertion"] = {"logits": logits * self._insertion_head_scale}
        return output
