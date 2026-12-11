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
"""Model-level CUDA-graph cache coordinator with shared VRAM budgeting and reclamation.

Individual :class:`~bionemo_ir._torch.graph_optimization.region.GraphRegion` trackers each enforce
their own local LRU and byte budget independently. Across a heterogeneous offline campaign, multiple
regions capturing distinct shapes fragment PyTorch's caching allocator and hold private graph pools
well past live activation memory. :class:`GraphCacheCoordinator` enforces one shared graph-cache
budget across every region of a model, evicts stale shapes before out-of-range or memory-tight
batches, and reclaims unused allocator segments when fragmentation crowds the configured budget.
"""

from __future__ import annotations

import gc
from collections import Counter
from dataclasses import dataclass

import torch
import torch.nn as nn

from bionemo_ir._torch.graph_optimization.config import acceptance_max_by_name
from bionemo_ir._torch.graph_optimization.cuda_graph.runtime import (
    CUDAGraphOptimizationTracker,
    CUDAGraphState,
    SharedGraphPool,
)
from bionemo_ir._torch.graph_optimization.region import GraphRegion
from bionemo_ir.logger import logger

_GRAPH_COUNTERS = ("warmup", "capture", "replay", "eviction", "fallback", "out_of_range", "cache_release")
_DEFAULT_RECLAIM_GAP_BYTES = 2 << 30  # 2 GiB unused reserved gap before triggering empty_cache under pressure


@dataclass(frozen=True)
class GraphCacheSnapshot:
    """Point-in-time accounting across all :class:`GraphRegion` trackers of a model."""

    region_count: int
    cached_graphs: int
    estimated_pool_bytes: int
    counters: dict[str, int]


def _state_bytes(state: CUDAGraphState) -> int:
    return int(state.working_set_bytes) + int(state.warmup_peak_activation_bytes)


class GraphCacheCoordinator:
    """Coordinate CUDA-graph memory budgets, eviction, and allocator reclamation across a model.

    Args:
        model: Model whose :class:`GraphRegion` submodules are managed.
        budget_bytes: Shared estimated byte ceiling across all regions' cached graphs. ``None``
            leaves per-region defaults unchanged while still supporting explicit eviction and
            fragmentation reclamation.
        reclaim_gap_bytes: Minimum unused cached allocator gap (``reserved - allocated``) that
            justifies calling ``torch.cuda.empty_cache()`` when memory approaches the VRAM budget.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        budget_bytes: int | None = None,
        reclaim_gap_bytes: int = _DEFAULT_RECLAIM_GAP_BYTES,
    ) -> None:
        if budget_bytes is not None and (isinstance(budget_bytes, bool) or budget_bytes <= 0):
            raise ValueError(f"budget_bytes must be a positive integer or None, got {budget_bytes!r}")
        if isinstance(reclaim_gap_bytes, bool) or reclaim_gap_bytes < 0:
            raise ValueError(f"reclaim_gap_bytes must be non-negative, got {reclaim_gap_bytes!r}")
        self.model = model
        self.budget_bytes = budget_bytes
        self.reclaim_gap_bytes = reclaim_gap_bytes
        self._regions: list[tuple[str, GraphRegion]] = [
            (path, module) for path, module in model.named_modules() if isinstance(module, GraphRegion)
        ]
        self._shared_pool: SharedGraphPool | None = SharedGraphPool() if len(self._regions) > 1 else None
        if self._shared_pool is not None:
            for _, region in self._regions:
                region.set_shared_graph_pool(self._shared_pool)
        self._apply_per_region_budget_cap()
        self.coordinator_evictions = 0
        self.allocator_reclaims = 0

    def _apply_per_region_budget_cap(self) -> None:
        """Ensure no single region's local budget exceeds the shared coordinator budget."""
        if self.budget_bytes is None:
            return
        for _, region in self._regions:
            if region.policy is None:
                continue
            current = region.policy.graph_cache_budget_bytes
            if current is None or current > self.budget_bytes:
                region.policy.graph_cache_budget_bytes = self.budget_bytes

    def _active_trackers(self) -> list[tuple[str, GraphRegion, CUDAGraphOptimizationTracker]]:
        out: list[tuple[str, GraphRegion, CUDAGraphOptimizationTracker]] = []
        for path, region in self._regions:
            all_fn = getattr(region, "all_trackers", None)
            trackers = all_fn() if callable(all_fn) else ([region.tracker] if region.tracker is not None else [])
            for tracker in trackers:
                out.append((path, region, tracker))
        return out

    def estimated_resident_bytes(self) -> int:
        """Return total estimated bytes held across every region's cached graph states.

        Trackers sharing a ``_shared_graph_pool`` handle reuse transient activation blocks
        across sequential replays, so each shared pool contributes ``max(warmup_peak)`` once
        plus the sum of static ``working_set_bytes`` across its states.
        """
        total_working_set = 0
        unpooled_act = 0
        pooled_act_peaks: dict[int, int] = {}
        for _, _, tracker in self._active_trackers():
            pool = getattr(tracker, "_shared_graph_pool", None)
            for state in tracker.graph_state_by_key.values():
                total_working_set += int(state.working_set_bytes)
                act = int(state.warmup_peak_activation_bytes)
                if pool is not None:
                    pool_id = id(pool)
                    prev = pooled_act_peaks.get(pool_id, 0)
                    if act > prev:
                        pooled_act_peaks[pool_id] = act
                else:
                    unpooled_act += act
        return total_working_set + unpooled_act + sum(pooled_act_peaks.values())

    def cached_graph_count(self) -> int:
        """Return total number of live cached graph entries across all regions."""
        return sum(len(tracker.graph_state_by_key) for _, _, tracker in self._active_trackers())

    def snapshot(self) -> GraphCacheSnapshot:
        """Return aggregated region counters and estimated graph-pool bytes."""
        totals: Counter[str] = Counter()
        for _, _, tracker in self._active_trackers():
            for key in _GRAPH_COUNTERS:
                totals[key] += int(tracker.execution_counts.get(key, 0))
        return GraphCacheSnapshot(
            region_count=len(self._regions),
            cached_graphs=self.cached_graph_count(),
            estimated_pool_bytes=self.estimated_resident_bytes(),
            counters={key: totals[key] for key in _GRAPH_COUNTERS},
        )

    def evict_out_of_range(self, *, num_tokens: int) -> int:
        """Evict cached graphs from regions whose ``num_tokens`` acceptance cap is below ``num_tokens``."""
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return 0
        evicted = 0
        for _, region, tracker in self._active_trackers():
            policy = region.policy
            routing = policy.input_routing_config if policy is not None else None
            if routing is None or not tracker.graph_state_by_key:
                continue
            max_tokens = acceptance_max_by_name(routing).get("num_tokens")
            if max_tokens is not None and num_tokens > max_tokens:
                evicted += tracker._evict_all_keys()
        if evicted:
            self.coordinator_evictions += evicted
            self._reclaim_cuda_memory()
        return evicted

    def enforce_budget(self, *, incoming_bytes: int = 0) -> int:
        """Evict oldest cached graphs across regions until total residency fits ``budget_bytes``."""
        if self.budget_bytes is None:
            return 0
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return 0

        evicted = 0
        while self.estimated_resident_bytes() + incoming_bytes > self.budget_bytes:
            victim: tuple[int, CUDAGraphOptimizationTracker, str] | None = None
            for _, _, tracker in self._active_trackers():
                states = tracker.graph_state_by_key
                if not states:
                    continue
                peek_last = getattr(states, "peek_last_item", None)
                if callable(peek_last):
                    oldest_key, oldest_state = peek_last()
                else:
                    oldest_key, oldest_state = next(reversed(states.items()))
                size = _state_bytes(oldest_state)
                if victim is None or size > victim[0]:
                    victim = (size, tracker, oldest_key)
            if victim is None:
                break
            _, tracker, oldest_key = victim
            tracker._evict_key(oldest_key)
            evicted += 1

        if evicted:
            self.coordinator_evictions += evicted
            self._reclaim_cuda_memory()
            logger.debug(
                "GraphCacheCoordinator evicted %d graph(s) to honor %.2f GiB budget",
                evicted,
                self.budget_bytes / (1024**3),
            )
        return evicted

    def prepare_for_batch(
        self,
        *,
        num_tokens: int,
        predicted_activation_bytes: int,
        vram_budget_bytes: int,
        device: torch.device | int | None = None,
    ) -> int:
        """Enforce graph budgets and reclaim fragmented allocator segments before a batch runs.

        Args:
            num_tokens: Target padded token length of the upcoming batch.
            predicted_activation_bytes: Estimated peak activation bytes for the upcoming batch.
            vram_budget_bytes: Total usable VRAM ceiling for this worker.
            device: CUDA device to inspect; defaults to the current CUDA device.

        Returns:
            Number of cached graphs evicted in preparation.
        """
        evicted = self.evict_out_of_range(num_tokens=num_tokens)
        evicted += self.enforce_budget()

        if not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
            return evicted

        reserved = torch.cuda.memory_reserved(device)
        allocated = torch.cuda.memory_allocated(device)
        free_driver, _ = torch.cuda.mem_get_info(device)
        unused_cached = max(0, reserved - allocated)

        # If unused caching-allocator segments push reserved memory past the configured budget
        # or crowd free driver memory ahead of the upcoming batch, flush them cleanly.
        exceeds_budget = reserved + predicted_activation_bytes > vram_budget_bytes
        exceeds_free = free_driver < predicted_activation_bytes
        if exceeds_budget or exceeds_free:
            if unused_cached >= self.reclaim_gap_bytes or exceeds_free or exceeds_budget:
                self._reclaim_cuda_memory()
                # If still tight against physical free memory or the worker VRAM ceiling after
                # reclaiming unused segments, drop cached graphs so execution fits the budget.
                reserved_after = torch.cuda.memory_reserved(device)
                free_after, _ = torch.cuda.mem_get_info(device)
                if (
                    free_after < predicted_activation_bytes
                    or reserved_after + predicted_activation_bytes > vram_budget_bytes
                ) and self.cached_graph_count() > 0:
                    evicted += self.evict_all()
        return evicted

    def evict_all(self) -> int:
        """Evict every cached graph across all regions and reclaim freed CUDA pools."""
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return 0
        evicted = 0
        for _, _, tracker in self._active_trackers():
            if tracker.graph_state_by_key:
                evicted += tracker._evict_all_keys()
        if evicted:
            self.coordinator_evictions += evicted
            if self._shared_pool is not None:
                self._shared_pool.invalidate()
            self._reclaim_cuda_memory()
        return evicted

    def _reclaim_cuda_memory(self) -> None:
        gc.collect()
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.empty_cache()
            self.allocator_reclaims += 1


__all__ = ["GraphCacheCoordinator", "GraphCacheSnapshot"]
