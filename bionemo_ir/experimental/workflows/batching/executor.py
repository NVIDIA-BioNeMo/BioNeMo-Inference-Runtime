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
"""Memory-aware batch executor with bounded OOM recovery and dynamic chunk escalation."""

from __future__ import annotations

import gc
import queue
import time
import traceback
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from typing import Any

import torch

from bionemo_ir._torch.graph_optimization.coordinator import GraphCacheCoordinator
from bionemo_ir._torch.graph_optimization.cuda_graph.runtime import eager_graphs, graph_stream_slot
from bionemo_ir._torch.memory.budget import MemoryEstimator, VRAMBudget
from bionemo_ir._torch.utils.auto_chunk import (
    CHUNK_TIER_LADDER,
    ChunkPolicy,
    build_pair_chunk_overrides,
    chunk_scope,
)
from bionemo_ir.experimental.workflows.batching.config import OfflineBatchConfig
from bionemo_ir.experimental.workflows.batching.contracts import (
    BatchExecutionMetrics,
    BatchItemError,
    BatchItemOutcome,
    BatchItemSpec,
    BatchPlan,
)
from bionemo_ir.logger import logger
from bionemo_ir.utils import is_device_fatal

BatchRunFn = Callable[[Sequence[BatchItemSpec], BatchPlan], list[Any]]


def is_cuda_oom(error: BaseException) -> bool:
    """Return True when ``error`` is a recoverable CUDA out-of-memory error (never a sticky device fault)."""
    if is_device_fatal(error):
        return False
    if isinstance(error, torch.cuda.OutOfMemoryError):
        return True
    if isinstance(error, RuntimeError):
        msg = str(error).lower()
        return "out of memory" in msg and "cuda" in msg
    return False


class SafeBatchExecutor:
    """Execute planned batches with coordinated graph budgets, dynamic chunking, and bounded OOM recovery.

    Recovery ladder on an unexpected CUDA OOM (never alters scientific settings such as recycles,
    diffusion steps, sample counts, or precision):

    1. Release failed tensors, flush PyTorch caching allocator, evict cached CUDA graphs, and
       nudge :class:`MemoryEstimator` safety margin upward.
    2. If CUDA graphs were enabled, retry the same batch eagerly via ``eager_graphs(True)``.
    3. If ``batch_size > 1``, split the batch into two halves and run each sub-batch independently.
    4. If ``batch_size == 1``, step down pair-row chunking along :data:`CHUNK_TIER_LADDER`
       (``512 -> 256 -> 128 -> 64``) up to ``config.max_oom_retries``.
    5. If ``batch_size == 1`` still OOMs at the minimum chunk tier, return an explicit terminal
       per-request failure without losing or duplicating any sibling request.
    """

    def __init__(
        self,
        config: OfflineBatchConfig,
        estimator: MemoryEstimator,
        vram_budget: VRAMBudget,
        graph_coordinator: GraphCacheCoordinator | None = None,
        metrics: BatchExecutionMetrics | None = None,
    ) -> None:
        self.config = config
        self.estimator = estimator
        self.vram_budget = vram_budget
        self.graph_coordinator = graph_coordinator
        self.metrics = metrics if metrics is not None else BatchExecutionMetrics()
        self._slot_streams: dict[int, torch.cuda.Stream] = {}

    def _get_slot_stream(self, slot_id: int) -> torch.cuda.Stream:
        stream = self._slot_streams.get(slot_id)
        if stream is None:
            stream = torch.cuda.Stream(device=self.vram_budget.device)
            self._slot_streams[slot_id] = stream
        return stream

    def _admit_concurrent_plans(
        self,
        plans: Sequence[BatchPlan],
        eligible_indices: Sequence[int],
        max_streams: int,
    ) -> tuple[list[int], list[int], int]:
        """Select plans that can safely overlap under the combined VRAM budget and cap ``k_workers``.

        Shared model weights are counted once, resident graph pools (live coordinator residency and
        per-plan ``graph_pool_bytes``) are reserved, and any plan that cannot overlap within the
        remaining budget is returned for serial execution.
        """
        if max_streams <= 1 or len(eligible_indices) < 2:
            return [], list(eligible_indices), 0

        weights_bytes = max(0, int(self.estimator.weights_bytes))
        live_graph_bytes = (
            max(0, int(self.graph_coordinator.estimated_resident_bytes())) if self.graph_coordinator is not None else 0
        )
        effective_budget = max(0, int(self.vram_budget.effective_budget_bytes))

        # Per-plan (slot_bytes, budget_cap_bytes), where slot_bytes combines per-plan activations and
        # any per-slot graph pool beyond the residency already reported once by graph_coordinator.
        plan_mem: dict[int, tuple[int, int]] = {}
        for idx in eligible_indices:
            plan = plans[idx]
            plan_graph = max(0, int(plan.graph_pool_bytes))
            act_bytes = max(0, int(plan.predicted_bytes) - weights_bytes - plan_graph)
            extra_graph = max(0, plan_graph - live_graph_bytes)
            slot_bytes = act_bytes + extra_graph
            budget_cap = min(effective_budget, int(plan.budget_bytes)) if plan.budget_bytes > 0 else effective_budget
            plan_mem[idx] = (slot_bytes, budget_cap)

        def _fits_concurrency(group: Sequence[int], concurrency: int) -> bool:
            if concurrency < 2 or len(group) < concurrency:
                return False
            slot_costs_desc = sorted((plan_mem[idx][0] for idx in group), reverse=True)
            min_cap = min(plan_mem[idx][1] for idx in group)
            return weights_bytes + live_graph_bytes + sum(slot_costs_desc[:concurrency]) <= min_cap

        def _headroom(idx: int) -> int:
            slot_bytes, budget_cap = plan_mem[idx]
            return budget_cap - weights_bytes - live_graph_bytes - slot_bytes

        ordered = sorted(
            eligible_indices,
            key=lambda idx: (plan_mem[idx][0], -plan_mem[idx][1], idx),
        )
        admitted: list[int] = [ordered[0]]
        demoted: list[int] = []
        for idx in ordered[1:]:
            trial = [*admitted, idx]
            if _fits_concurrency(trial, 2):
                admitted.append(idx)
            elif len(admitted) == 1 and _headroom(idx) > _headroom(admitted[0]):
                demoted.append(admitted[0])
                admitted = [idx]
            else:
                demoted.append(idx)

        if len(admitted) < 2:
            return [], list(eligible_indices), 0

        k_workers = 0
        for candidate_k in range(min(max_streams, len(admitted)), 1, -1):
            if _fits_concurrency(admitted, candidate_k):
                k_workers = candidate_k
                break
        if k_workers < 2:
            return [], list(eligible_indices), 0

        return sorted(admitted), sorted(demoted), k_workers

    def execute_plans(
        self,
        plans: Sequence[BatchPlan],
        run_fn: BatchRunFn,
        *,
        should_continue_on_error: bool = True,
    ) -> list[list[BatchItemOutcome]]:
        """Execute a window of planned batches, optionally overlapping eligible batches across CUDA streams.

        When ``config.concurrent_streams <= 1`` or CUDA is unavailable, executes each plan serially
        via :meth:`execute_plan`. When ``config.concurrent_streams > 1``, eligible plans run concurrently
        across ``K`` dedicated CUDA streams and isolated per-slot CUDA-graph trackers (sharing one
        resident copy of read-only model weights). Any plan that encounters CUDA OOM in a concurrent
        slot cleanly falls back to serial :meth:`execute_plan` with full OOM recovery.
        """
        if not plans:
            return []
        max_streams = int(self.config.concurrent_streams)
        if max_streams <= 1 or len(plans) <= 1 or not (torch.cuda.is_available() and torch.cuda.is_initialized()):
            return [
                self.execute_plan(plan, run_fn, should_continue_on_error=should_continue_on_error) for plan in plans
            ]

        eligible_indices: list[int] = []
        serial_indices: list[int] = []
        for idx, plan in enumerate(plans):
            if not plan.oversized and plan.target_tokens <= self.config.concurrent_max_tokens and plan.batch_size <= 2:
                eligible_indices.append(idx)
            else:
                serial_indices.append(idx)

        concurrent_indices, demoted_serial_indices, k_workers = self._admit_concurrent_plans(
            plans, eligible_indices, max_streams
        )
        serial_indices = sorted([*serial_indices, *demoted_serial_indices])

        results: list[list[BatchItemOutcome] | None] = [None] * len(plans)
        oom_retry_indices: list[int] = []

        # Run admitted plans concurrently across K persistent CUDA streams (slots 1..K).
        if k_workers > 1 and len(concurrent_indices) > 1:
            slot_queue: queue.Queue[int] = queue.Queue()
            for slot_id in range(1, k_workers + 1):
                self._get_slot_stream(slot_id)
                slot_queue.put(slot_id)

            def _run_concurrent_plan(
                plan_idx: int,
            ) -> tuple[int, list[BatchItemOutcome] | None, bool, int, int, bool]:
                plan = plans[plan_idx]
                slot_id = slot_queue.get()
                slot_stream = self._get_slot_stream(slot_id)
                t0 = time.perf_counter()
                graph_ctx = nullcontext() if plan.use_cuda_graphs else eager_graphs(True)
                chunk_ctx = chunk_scope(plan.chunk_overrides) if plan.chunk_overrides else nullcontext()
                tier_idx = self._initial_tier_index(plan.chunk_overrides)
                outputs: Sequence[Any] | None = None
                try:
                    with torch.cuda.stream(slot_stream), graph_stream_slot(slot_id), graph_ctx, chunk_ctx:
                        outputs = run_fn(plan.items, plan)
                    slot_stream.synchronize()
                except Exception as exc:
                    if is_device_fatal(exc):
                        raise
                    if is_cuda_oom(exc) and self.config.oom_recovery:
                        traceback.clear_frames(exc.__traceback__)
                        exc.__traceback__ = None
                        return plan_idx, None, True, 0, 0, False
                    trace = traceback.format_exc()
                    terminal_outcomes = self._build_terminal_outcomes(
                        items=plan.items,
                        error=exc,
                        retries_used=0,
                        used_eager_fallback=not plan.use_cuda_graphs,
                        chunk_tier_idx=tier_idx,
                        should_continue_on_error=should_continue_on_error,
                        trace=trace,
                    )
                    return plan_idx, terminal_outcomes, False, 0, len(plan.items), False
                finally:
                    slot_queue.put(slot_id)

                assert outputs is not None
                elapsed_s = time.perf_counter() - t0
                outcomes, completed, failed = self._build_outcomes(
                    items=plan.items,
                    outputs=outputs,
                    padding_overhead=plan.padding_overhead,
                    retries_used=0,
                    used_eager_fallback=not plan.use_cuda_graphs,
                    chunk_tier_idx=tier_idx,
                    elapsed_s=elapsed_s,
                    should_continue_on_error=should_continue_on_error,
                )
                return plan_idx, outcomes, False, completed, failed, True

            # Ensure all prior default-stream work is visible before concurrent slots begin.
            torch.cuda.synchronize(self.vram_budget.device)
            self._prepare_gpu_for_concurrent(plans, concurrent_indices, k_workers)
            with ThreadPoolExecutor(max_workers=k_workers) as pool:
                for plan_idx, outcomes, needs_oom_retry, completed, failed, record_batch in pool.map(
                    _run_concurrent_plan, concurrent_indices
                ):
                    if needs_oom_retry:
                        self.metrics.oom_events += 1
                        oom_retry_indices.append(plan_idx)
                    else:
                        assert outcomes is not None
                        plan = plans[plan_idx]
                        if record_batch:
                            self.metrics.record_batch(len(plan.items), plan.padding_overhead)
                        self.metrics.requests_completed += completed
                        self.metrics.requests_failed += failed
                        results[plan_idx] = outcomes
            torch.cuda.synchronize(self.vram_budget.device)
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                self.metrics.peak_alloc_bytes = max(
                    self.metrics.peak_alloc_bytes, int(torch.cuda.max_memory_allocated(self.vram_budget.device))
                )
                self.metrics.peak_reserved_bytes = max(
                    self.metrics.peak_reserved_bytes, int(torch.cuda.max_memory_reserved(self.vram_budget.device))
                )
        else:
            serial_indices = sorted([*concurrent_indices, *serial_indices])

        if oom_retry_indices:
            # One cleanup and safety-margin nudge per concurrent wave (avoid compounding 1.2x per slot).
            self._cleanup_after_oom()

        for plan_idx in [*serial_indices, *oom_retry_indices]:
            results[plan_idx] = self.execute_plan(
                plans[plan_idx],
                run_fn,
                should_continue_on_error=should_continue_on_error,
            )

        return [r for r in results if r is not None]

    def execute_plan(
        self,
        plan: BatchPlan,
        run_fn: BatchRunFn,
        *,
        should_continue_on_error: bool = True,
    ) -> list[BatchItemOutcome]:
        """Run ``plan`` via ``run_fn`` and return one :class:`BatchItemOutcome` per item in order."""
        # Shared upper bound on total OOM recovery attempts across all split branches so a
        # cascading OOM across many sub-batches cannot amplify recovery work without bound.
        max_total_recoveries = max(
            self.config.max_oom_retries,
            self.config.max_oom_retries * max(len(plan.items), 1) + len(plan.items),
        )
        return self._run_with_recovery(
            items=plan.items,
            plan=plan,
            run_fn=run_fn,
            use_cuda_graphs=plan.use_cuda_graphs,
            chunk_overrides=plan.chunk_overrides,
            chunk_tier_idx=self._initial_tier_index(plan.chunk_overrides),
            retries_used=0,
            used_eager_fallback=not plan.use_cuda_graphs,
            should_continue_on_error=should_continue_on_error,
            remaining_recovery_budget=[max_total_recoveries],
        )

    @staticmethod
    def _initial_tier_index(overrides: dict[str, ChunkPolicy] | Any | None) -> int:
        if not overrides:
            return -1
        sizes = [p.chunk_size for p in overrides.values() if isinstance(p, ChunkPolicy)]
        if not sizes:
            return -1
        largest = max(sizes)
        for idx, tier in enumerate(CHUNK_TIER_LADDER):
            if largest >= tier:
                return idx
        return len(CHUNK_TIER_LADDER) - 1

    def _cleanup_after_oom(self) -> None:
        gc.collect()
        if self.graph_coordinator is not None:
            self.graph_coordinator.evict_all()
        elif torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        new_margin = self.estimator.record_oom()
        logger.warning("CUDA OOM caught; evicted graphs/cache and raised safety_margin to %.2fx", new_margin)

    def _prepare_gpu_for_concurrent(
        self,
        plans: Sequence[BatchPlan],
        concurrent_indices: Sequence[int],
        k_workers: int,
    ) -> None:
        if self.graph_coordinator is None or not concurrent_indices:
            return
        max_tokens = max(plans[idx].target_tokens for idx in concurrent_indices)
        weights_bytes = max(0, int(self.estimator.weights_bytes))
        acts_desc = sorted(
            (
                max(0, int(plans[idx].predicted_bytes) - weights_bytes - max(0, int(plans[idx].graph_pool_bytes)))
                for idx in concurrent_indices
            ),
            reverse=True,
        )
        combined_act_bytes = sum(acts_desc[:k_workers])
        self.graph_coordinator.prepare_for_batch(
            num_tokens=max_tokens,
            predicted_activation_bytes=combined_act_bytes,
            vram_budget_bytes=self.vram_budget.effective_budget_bytes,
            device=self.vram_budget.device,
        )
        self.metrics.graph_evictions = self.graph_coordinator.coordinator_evictions
        self.metrics.allocator_reclaims = self.graph_coordinator.allocator_reclaims

    def _prepare_gpu(self, plan: BatchPlan) -> None:
        if self.graph_coordinator is None:
            return
        # Subtract both model weights and the resident graph-pool bytes already included in
        # plan.predicted_bytes so prepare_for_batch never double-counts pools against reserved VRAM.
        act_bytes = max(0, plan.predicted_bytes - self.estimator.weights_bytes - plan.graph_pool_bytes)
        self.graph_coordinator.prepare_for_batch(
            num_tokens=plan.target_tokens,
            predicted_activation_bytes=act_bytes,
            vram_budget_bytes=self.vram_budget.effective_budget_bytes,
            device=self.vram_budget.device,
        )
        self.metrics.graph_evictions = self.graph_coordinator.coordinator_evictions
        self.metrics.allocator_reclaims = self.graph_coordinator.allocator_reclaims

    def _run_with_recovery(
        self,
        *,
        items: Sequence[BatchItemSpec],
        plan: BatchPlan,
        run_fn: BatchRunFn,
        use_cuda_graphs: bool,
        chunk_overrides: dict[str, ChunkPolicy] | Any | None,
        chunk_tier_idx: int,
        retries_used: int,
        used_eager_fallback: bool,
        should_continue_on_error: bool,
        remaining_recovery_budget: list[int] | None = None,
    ) -> list[BatchItemOutcome]:
        if remaining_recovery_budget is None:
            remaining_recovery_budget = [max(self.config.max_oom_retries, 1) * max(len(items), 1)]

        active_plan = BatchPlan(
            items=tuple(items),
            target_tokens=plan.target_tokens if len(items) == len(plan.items) else max(x.num_tokens for x in items),
            target_atoms=plan.target_atoms if len(items) == len(plan.items) else max(x.num_atoms for x in items),
            # Recover at native MSA depth if a padded allocation exhausted VRAM.
            target_msa=plan.target_msa if retries_used == 0 else None,
            padding_overhead=plan.padding_overhead if len(items) == len(plan.items) else 0.0,
            predicted_bytes=plan.predicted_bytes,
            budget_bytes=plan.budget_bytes,
            graph_pool_bytes=plan.graph_pool_bytes,
            chunk_overrides=chunk_overrides,
            use_cuda_graphs=use_cuda_graphs,
            oversized=plan.oversized,
            admission_reason=plan.admission_reason,
        )

        self._prepare_gpu(active_plan)
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.reset_peak_memory_stats(self.vram_budget.device)

        t0 = time.perf_counter()
        graph_ctx = nullcontext() if use_cuda_graphs else eager_graphs(True)
        chunk_ctx = chunk_scope(chunk_overrides) if chunk_overrides else nullcontext()

        outputs: list[Any] | None = None
        oom_exc_text: str | None = None
        oom_trace: str | None = None
        terminal_exc: Exception | None = None
        terminal_trace: str | None = None

        try:
            with graph_ctx, chunk_ctx:
                outputs = run_fn(items, active_plan)
        except Exception as exc:
            if is_device_fatal(exc):
                raise
            if not is_cuda_oom(exc) or not self.config.oom_recovery:
                terminal_trace = traceback.format_exc()
                terminal_exc = exc
            else:
                oom_exc_text = str(exc)
                oom_trace = traceback.format_exc()
                # Detach traceback frame references so GPU tensors allocated in the failed forward
                # are freed immediately once this except block exits, before cleanup and retries.
                traceback.clear_frames(exc.__traceback__)
                exc.__traceback__ = None

        if terminal_exc is not None:
            return self._handle_terminal_error(
                items=items,
                error=terminal_exc,
                retries_used=retries_used,
                used_eager_fallback=used_eager_fallback,
                chunk_tier_idx=chunk_tier_idx,
                should_continue_on_error=should_continue_on_error,
                trace=terminal_trace,
            )

        if oom_exc_text is not None:
            self.metrics.oom_events += 1
            self._cleanup_after_oom()

            if retries_used >= self.config.max_oom_retries or remaining_recovery_budget[0] <= 0:
                return self._handle_terminal_error(
                    items=items,
                    error=RuntimeError(
                        f"exhausted max_oom_retries={self.config.max_oom_retries} after CUDA OOM: {oom_exc_text}"
                    ),
                    retries_used=retries_used,
                    used_eager_fallback=used_eager_fallback,
                    chunk_tier_idx=chunk_tier_idx,
                    should_continue_on_error=should_continue_on_error,
                    trace=oom_trace,
                )

            remaining_recovery_budget[0] -= 1

            # Step 1: Drop CUDA graphs and retry eagerly before splitting or chunking.
            if use_cuda_graphs:
                self.metrics.eager_fallbacks += 1
                outcomes = self._run_with_recovery(
                    items=items,
                    plan=active_plan,
                    run_fn=run_fn,
                    use_cuda_graphs=False,
                    chunk_overrides=chunk_overrides,
                    chunk_tier_idx=chunk_tier_idx,
                    retries_used=retries_used + 1,
                    used_eager_fallback=True,
                    should_continue_on_error=should_continue_on_error,
                    remaining_recovery_budget=remaining_recovery_budget,
                )
                if retries_used == 0 and any(o.error is None for o in outcomes):
                    self.metrics.oom_recoveries += 1
                return outcomes

            # Step 2: Split B > 1 into two halves so each sub-batch gets half the activation footprint.
            if len(items) > 1:
                self.metrics.batch_splits += 1
                mid = len(items) // 2
                left = self._run_with_recovery(
                    items=items[:mid],
                    plan=active_plan,
                    run_fn=run_fn,
                    use_cuda_graphs=False,
                    chunk_overrides=chunk_overrides,
                    chunk_tier_idx=chunk_tier_idx,
                    retries_used=retries_used + 1,
                    used_eager_fallback=True,
                    should_continue_on_error=should_continue_on_error,
                    remaining_recovery_budget=remaining_recovery_budget,
                )
                right = self._run_with_recovery(
                    items=items[mid:],
                    plan=active_plan,
                    run_fn=run_fn,
                    use_cuda_graphs=False,
                    chunk_overrides=chunk_overrides,
                    chunk_tier_idx=chunk_tier_idx,
                    retries_used=retries_used + 1,
                    used_eager_fallback=True,
                    should_continue_on_error=should_continue_on_error,
                    remaining_recovery_budget=remaining_recovery_budget,
                )
                combined = [*left, *right]
                if retries_used == 0 and any(o.error is None for o in combined):
                    self.metrics.oom_recoveries += 1
                return combined

            # Step 3: B == 1 — step down chunk size along CHUNK_TIER_LADDER.
            next_tier = chunk_tier_idx + 1
            if self.config.dynamic_chunking and next_tier < len(CHUNK_TIER_LADDER):
                self.metrics.chunk_stepdowns += 1
                next_overrides = build_pair_chunk_overrides(CHUNK_TIER_LADDER[next_tier], min_size=0)
                outcomes = self._run_with_recovery(
                    items=items,
                    plan=active_plan,
                    run_fn=run_fn,
                    use_cuda_graphs=False,
                    chunk_overrides=next_overrides,
                    chunk_tier_idx=next_tier,
                    retries_used=retries_used + 1,
                    used_eager_fallback=True,
                    should_continue_on_error=should_continue_on_error,
                    remaining_recovery_budget=remaining_recovery_budget,
                )
                if retries_used == 0 and any(o.error is None for o in outcomes):
                    self.metrics.oom_recoveries += 1
                return outcomes

            # Terminal failure: B == 1 at minimum chunk size still OOMed.
            return self._handle_terminal_error(
                items=items,
                error=RuntimeError(
                    f"request {items[0].record_id!r} (tokens={items[0].num_tokens}) cannot fit in VRAM "
                    f"even at B=1 and minimum chunking: {oom_exc_text}"
                ),
                retries_used=retries_used,
                used_eager_fallback=True,
                chunk_tier_idx=chunk_tier_idx,
                should_continue_on_error=should_continue_on_error,
                trace=oom_trace,
            )

        assert outputs is not None
        elapsed_s = time.perf_counter() - t0
        outcomes, completed, failed = self._build_outcomes(
            items=items,
            outputs=outputs,
            padding_overhead=active_plan.padding_overhead,
            retries_used=retries_used,
            used_eager_fallback=used_eager_fallback,
            chunk_tier_idx=chunk_tier_idx,
            elapsed_s=elapsed_s,
            should_continue_on_error=should_continue_on_error,
        )

        if torch.cuda.is_available() and torch.cuda.is_initialized():
            peak_alloc = int(torch.cuda.max_memory_allocated(self.vram_budget.device))
            peak_reserved = int(torch.cuda.max_memory_reserved(self.vram_budget.device))
            self.metrics.peak_alloc_bytes = max(self.metrics.peak_alloc_bytes, peak_alloc)
            self.metrics.peak_reserved_bytes = max(self.metrics.peak_reserved_bytes, peak_reserved)
            self.estimator.record_observation(active_plan.predicted_bytes, peak_alloc)

        self.metrics.record_batch(len(items), active_plan.padding_overhead)
        self.metrics.requests_completed += completed
        self.metrics.requests_failed += failed
        return outcomes

    @staticmethod
    def _build_outcomes(
        *,
        items: Sequence[BatchItemSpec],
        outputs: Sequence[Any],
        padding_overhead: float,
        retries_used: int,
        used_eager_fallback: bool,
        chunk_tier_idx: int,
        elapsed_s: float,
        should_continue_on_error: bool,
    ) -> tuple[list[BatchItemOutcome], int, int]:
        """Convert per-item runner outputs into ``(outcomes, completed, failed)``."""
        if len(outputs) != len(items):
            raise RuntimeError(f"Batch runner returned {len(outputs)} outputs for {len(items)} items")
        chunk_val = CHUNK_TIER_LADDER[chunk_tier_idx] if 0 <= chunk_tier_idx < len(CHUNK_TIER_LADDER) else None
        per_item_s = elapsed_s / len(items)
        outcomes: list[BatchItemOutcome] = []
        completed = 0
        failed = 0
        for item, out in zip(items, outputs, strict=True):
            if isinstance(out, BatchItemError):
                if not should_continue_on_error:
                    raise out.error
                failed += 1
                outcomes.append(
                    BatchItemOutcome(
                        item=item,
                        error=f"{type(out.error).__name__}: {out.error}",
                        traceback=out.traceback,
                        batch_size=len(items),
                        padding_overhead=padding_overhead,
                        oom_retries=retries_used,
                        used_eager_fallback=used_eager_fallback,
                        chunk_tier_used=chunk_val,
                        elapsed_s=per_item_s,
                    )
                )
            else:
                completed += 1
                outcomes.append(
                    BatchItemOutcome(
                        item=item,
                        output=out,
                        batch_size=len(items),
                        padding_overhead=padding_overhead,
                        oom_retries=retries_used,
                        used_eager_fallback=used_eager_fallback,
                        chunk_tier_used=chunk_val,
                        elapsed_s=per_item_s,
                    )
                )
        return outcomes, completed, failed

    @staticmethod
    def _build_terminal_outcomes(
        *,
        items: Sequence[BatchItemSpec],
        error: Exception,
        retries_used: int,
        used_eager_fallback: bool,
        chunk_tier_idx: int,
        should_continue_on_error: bool,
        trace: str | None = None,
    ) -> list[BatchItemOutcome]:
        if not should_continue_on_error:
            raise error
        if trace is None:
            trace = traceback.format_exc()
        chunk_val = CHUNK_TIER_LADDER[chunk_tier_idx] if 0 <= chunk_tier_idx < len(CHUNK_TIER_LADDER) else None
        msg = f"{type(error).__name__}: {error}"
        return [
            BatchItemOutcome(
                item=item,
                error=msg,
                traceback=trace,
                batch_size=len(items),
                oom_retries=retries_used,
                used_eager_fallback=used_eager_fallback,
                chunk_tier_used=chunk_val,
            )
            for item in items
        ]

    def _handle_terminal_error(
        self,
        *,
        items: Sequence[BatchItemSpec],
        error: Exception,
        retries_used: int,
        used_eager_fallback: bool,
        chunk_tier_idx: int,
        should_continue_on_error: bool,
        trace: str | None = None,
    ) -> list[BatchItemOutcome]:
        outcomes = self._build_terminal_outcomes(
            items=items,
            error=error,
            retries_used=retries_used,
            used_eager_fallback=used_eager_fallback,
            chunk_tier_idx=chunk_tier_idx,
            should_continue_on_error=should_continue_on_error,
            trace=trace,
        )
        self.metrics.requests_failed += len(items)
        return outcomes


__all__ = ["BatchRunFn", "SafeBatchExecutor", "is_cuda_oom"]
