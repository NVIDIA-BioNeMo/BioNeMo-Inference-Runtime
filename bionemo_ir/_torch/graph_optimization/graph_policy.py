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

"""Construct graph execution policies from model-owned routing declarations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import torch

from .config import (
    CUDAGraphOptimizationConfig,
    GraphOptimizationMode,
    InputAcceptanceDimSpec,
    InputKeyMethod,
    InputRoutingConfig,
    NamedDimTies,
)
from .cuda_graph.runtime import CUDAGraphState, current_graph_stream_slot

if TYPE_CHECKING:
    from .region import GraphRegion

# Verifying a capture re-runs its region eagerly once per new shape and compares bit for bit, which costs about
# 0.15 s on a Boltz-2 trunk. The test suite turns it on (tests/conftest.py); serving does not pay for it.
_VERIFY_REPEATED_CAPTURES = False


_STALE_POOL_RELEASE_THRESHOLD_BYTES = 2 << 30


def _state_num_tokens(state: CUDAGraphState, routing: InputRoutingConfig) -> int | None:
    """Extract the cached ``num_tokens`` dimension from a graph state's recorded host shapes."""
    host_shapes = state.cached_input_tensor_shapes_host
    if not host_shapes:
        return None
    for tie in routing.named_dim_ties:
        if tie.name != "num_tokens":
            continue
        for tensor_name, axes in tie.input_dims:
            shape = host_shapes.get(f"{tensor_name}_shape")
            if shape is not None and axes:
                dim_idx = axes[0]
                if -len(shape) <= dim_idx < len(shape):
                    return int(shape[dim_idx])
    return None


def _stale_pool_under_pressure(regions: Sequence[GraphRegion], num_tokens: int) -> bool:
    """Reclaim a large graph pool only when the request misses every live shape."""
    accepted = {num_tokens, -(-num_tokens // 8) * 8}
    working_set = warmup_peak = capacity = budget = 0
    for region in regions:
        policy = region.policy
        capacity = max(capacity, policy.num_graphs_max_for_this_module)
        budget = max(budget, policy.graph_cache_budget_bytes or 0)
        for state in region.tracker.graph_state_by_key.values():
            if _state_num_tokens(state, policy.input_routing_config) in accepted:
                return False
            working_set += state.working_set_bytes
            warmup_peak = max(warmup_peak, state.warmup_peak_activation_bytes)

    threshold = _STALE_POOL_RELEASE_THRESHOLD_BYTES
    if capacity > 2:
        threshold = max(threshold, budget // 2)
    unused_reserved = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    return max(unused_reserved, working_set + warmup_peak) >= threshold


def _release_unused_graphs(regions: Sequence[GraphRegion], *, num_tokens: int) -> None:
    """Drop out-of-range graphs and reclaim stale, memory-heavy pools before allocating activations."""
    if current_graph_stream_slot() != 0:
        return

    live = [region for region in regions if region.tracker is not None and region.tracker.graph_state_by_key]
    if not live or torch.cuda.is_current_stream_capturing():
        return

    released = 0
    in_range = []
    for region in live:
        routing = region.policy.input_routing_config if region.policy is not None else None
        if routing is None:
            continue
        maximum = next((spec.dim_len_max for spec in routing.input_acceptance_dims if spec.name == "num_tokens"), None)
        if maximum is not None and num_tokens > maximum:
            released += region.tracker._evict_all_keys()
        else:
            in_range.append(region)

    if in_range and torch.cuda.is_initialized() and _stale_pool_under_pressure(in_range, num_tokens):
        for region in in_range:
            released += region.tracker._evict_all_keys()

    if released:
        # The tracker releases its tensors and invalidates the pool when its last graph goes away.
        torch.cuda.empty_cache()


def diffusion_graph_max_tokens() -> int:
    """Token cap of a denoising-step graph: 2048 on a current device with at least 64 GiB, else 1024."""
    if not torch.cuda.is_available():
        return 1024
    return 2048 if torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory >= 64 << 30 else 1024


def exact_graph_config(
    *,
    named_dims: Sequence[NamedDimTies],
    max_tokens: int,
    repeated: bool = False,
    static_args: Sequence[str] = (),
    workspace_kwargs: Sequence[str] = (),
    stable_kwargs: Sequence[str] = (),
    state_kwargs: Sequence[str] = (),
    borrowed_kwargs: Sequence[str] = (),
    feature_kwargs: Mapping[str, Sequence[str]] | None = None,
) -> CUDAGraphOptimizationConfig:
    """Build an exact policy with model-declared dimensions and acceptance.

    Args:
        named_dims: Input/output axes defined by the model's region signature.
        max_tokens: Inclusive token limit; larger inputs run eagerly.
        repeated: Prepare the first eligible repeated-region call, and verify its capture when
            ``_VERIFY_REPEATED_CAPTURES`` is set.
        static_args: Arguments whose structural metadata enters routing keys.
        workspace_kwargs: Scratch arguments owned by each graph state.
        stable_kwargs: Read-only inputs that stay fixed during a rollout.
        state_kwargs: Inputs the module overwrites with its next call's input and returns, which go back to the
            caller uncloned.
        borrowed_kwargs: Inputs whose caller-owned tensor the graph reads in place of a copy.
        feature_kwargs: Dict inputs mapped to the keys the module reads; the region passes only those.
    """
    return CUDAGraphOptimizationConfig(
        graph_optimization_mode=GraphOptimizationMode.CUDA_GRAPH_VIA_TORCH,
        input_key_method=InputKeyMethod.EXACT,
        input_routing_config=InputRoutingConfig(
            named_dim_ties=list(named_dims),
            input_acceptance_dims=[InputAcceptanceDimSpec(name="num_tokens", dim_len_max=max_tokens)],
            static_args=list(static_args),
            internal_workspace_kwargs=list(workspace_kwargs),
            stable_input_kwargs=list(stable_kwargs),
            state_input_kwargs=list(state_kwargs),
            borrowed_input_kwargs=list(borrowed_kwargs),
            feature_kwargs={name: list(keys) for name, keys in (feature_kwargs or {}).items()},
        ),
        num_calls_for_kernel_compilation=1,
        num_calls_for_memory_allocator=1 if repeated else 3,
        capture_on_first_call=True,
        verify_capture=repeated and _VERIFY_REPEATED_CAPTURES,
        num_graphs_max_for_this_module=2 if repeated else 1,
        graph_cache_budget_bytes=(4 << 30) if repeated else None,
    )


def trunk_graph_config() -> CUDAGraphOptimizationConfig:
    """Exact policy for one trunk recycle that maps ``(s, z, s_init, z_init, ...)`` to ``(s, z)``."""
    return exact_graph_config(
        named_dims=(
            NamedDimTies(
                name="num_tokens",
                input_dims=(("s", (-2,)), ("z", (-2, -3)), ("s_init", (-2,)), ("z_init", (-2, -3))),
                output_dims=((0, (-2,)), (1, (-2, -3))),
            ),
        ),
        max_tokens=1024,
        repeated=True,
    )


def pairformer_graph_config() -> CUDAGraphOptimizationConfig:
    """Exact policy for a Pairformer stack called once per sample, such as a confidence head's."""
    return exact_graph_config(
        named_dims=(
            NamedDimTies(
                name="num_tokens",
                input_dims=(("s", (-2,)), ("z", (-2, -3)), ("mask", (-1,)), ("pair_mask", (-1, -2))),
                output_dims=((0, (-2,)), (1, (-2, -3))),
            ),
        ),
        max_tokens=1024,
        repeated=True,
        static_args=("mask", "pair_mask"),
        workspace_kwargs=("buffers",),
    )
