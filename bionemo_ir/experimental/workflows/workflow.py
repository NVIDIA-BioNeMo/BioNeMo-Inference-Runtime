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

"""Workflow builder and runnable ``Workflow``: binding programs, scorers, processors and I/O."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import batched
from operator import itemgetter
from pathlib import Path
from typing import Any, Literal

from bionemo_ir._extras import pipeline_extra
from bionemo_ir.data.columns import (
    INFERENCE_ERROR_COLUMN,
    RANDOM_SEED_COLUMN,
)
from bionemo_ir.data.features.rng import coerce_seed, fresh_request_seed
from bionemo_ir.data.schemas.provider import ProviderStatus
from bionemo_ir.experimental.workflows.adapter import EngineBinding, ProcessorAdapter, cpu_stage_defaults, get_adapter
from bionemo_ir.experimental.workflows.batching.checkpoint import CampaignCheckpointStore
from bionemo_ir.experimental.workflows.batching.planner import estimate_request_length
from bionemo_ir.experimental.workflows.candidates import Candidate, CandidateSet
from bionemo_ir.experimental.workflows.config import WorkflowConfig
from bionemo_ir.experimental.workflows.contracts import (
    CostModel,
    ResourceProfile,
    ScoreResult,
    check_capabilities,
)
from bionemo_ir.experimental.workflows.processor import (
    PipelinedSerialProcessor,
    Processor,
    ProcessorConfig,
    SerialProcessor,
    build_cpu_stage_map_kwargs,
)
from bionemo_ir.experimental.workflows.stage import (
    CollectorStage,
    CollectorStageConfig,
    ProgramStage,
    ProgramStageUDF,
    StatefulStage,
    StatefulStageUDF,
    resolve_stage_config,
    unpack_pipeline_row,
)

_RECORD_ID = StatefulStageUDF.RECORD_ID_IN_BATCH_COLUMN
_RAY_TARGET_WINDOWS_PER_REPLICA = 6


def _resolve_ray_program_batch_size(
    n_rows: int,
    configured_window: int,
    replicas: int,
    max_batch_size: int,
) -> int:
    """Aim for six windows per replica, preserving packed batches when enough work is available."""
    if replicas <= 1 or n_rows <= 0:
        return configured_window
    # Largest window for which ceil(n_rows / window) >= replicas, down to one row each.
    cap = max(1, (n_rows - 1) // (replicas - 1))
    target = math.ceil(n_rows / (replicas * _RAY_TARGET_WINDOWS_PER_REPLICA))
    return min(configured_window, cap, max(max_batch_size, target))


def _order_rows_for_execution(
    rows: list[dict[str, Any]],
    *,
    replicas: int,
    window_size: int | None = None,
) -> list[dict[str, Any]]:
    """Sort by length, spreading expensive requests across concurrent multi-GPU windows."""
    if len(rows) <= 1:
        return rows
    weighted = [(estimate_request_length(row["record"]), row) for row in rows]
    weighted.sort(key=itemgetter(0), reverse=replicas > 1)
    if replicas <= 1 or not window_size or window_size <= 1:
        return [row for _, row in weighted]

    ordered = []
    for wave in batched(weighted, replicas * window_size):
        # Leave nearby lengths packed together unless the heaviest window exceeds mean cost by 15%.
        windows = list(batched(wave, window_size))
        costs = [sum(max(1, length) ** 2 for length, _ in window) for window in windows]
        if len(wave) <= replicas or max(costs) <= 1.15 * sum(costs) / len(costs):
            ordered.extend(row for _, row in wave)
            continue
        # Greedy longest-processing-time first. Keep the final partial window at its original size.
        buckets: list[list[dict[str, Any]]] = [[] for _ in windows]
        loads = [0] * len(windows)
        for length, row in wave:
            available = (i for i, window in enumerate(windows) if len(buckets[i]) < len(window))
            target = min(available, key=lambda i: (loads[i], len(buckets[i])))
            buckets[target].append(row)
            loads[target] += max(1, length) ** 2
        for bucket in buckets:
            ordered.extend(bucket)
    return ordered


def _merge_compute(first: Any, second: Any) -> Any:
    """Intersect two Ray ``ActorPoolStrategy`` bounds, keeping the stricter upper limit."""
    if not (
        hasattr(first, "min_size")
        and hasattr(first, "max_size")
        and hasattr(second, "min_size")
        and hasattr(second, "max_size")
    ):
        return first
    max_sizes = [size for size in (first.max_size, second.max_size) if size is not None]
    max_size = min(max_sizes) if max_sizes else None
    min_sizes = [size for size in (first.min_size, second.min_size) if size is not None]
    min_size = max(min_sizes) if min_sizes else 1
    if max_size is not None:
        min_size = min(min_size, max_size)
    return type(first)(min_size=min_size, max_size=max_size)


def _merge_map_batches_kwargs(bindings: Sequence[EngineBinding]) -> dict[str, Any]:
    """Aggregate ``map_batches_kwargs`` across every engine sharing ``ProgramStage``."""
    merged: dict[str, Any] = {}
    for binding in bindings:
        for key, value in binding.map_batches_kwargs.items():
            if value is None:
                continue
            if key not in merged:
                merged[key] = dict(value) if isinstance(value, Mapping) else value
                continue
            current = merged[key]
            if key in ("num_gpus", "num_cpus", "memory"):
                merged[key] = max(current, value)
            elif key in ("batch_size", "max_concurrency"):
                merged[key] = min(current, value)
            elif key == "zero_copy_batch":
                merged[key] = bool(current and value)
            elif key == "compute":
                merged[key] = _merge_compute(current, value)
            elif key == "runtime_env" and isinstance(current, dict) and isinstance(value, Mapping):
                for env_key, env_value in value.items():
                    if env_key in current and isinstance(current[env_key], Mapping) and isinstance(env_value, Mapping):
                        current[env_key] = {**env_value, **current[env_key]}
                    else:
                        current.setdefault(env_key, env_value)
    return merged


def build_workflow(config: WorkflowConfig) -> Workflow:
    """Build the :class:`Workflow` binding ``config``'s engines, program, scorers, stages and executor.

    Capabilities of every configured engine are checked against ``config.program`` before any
    weights load. The runtime then places one :class:`ProgramStage` model slot between
    ``adapter.prep_stages(...)`` and ``adapter.post_stages(...)``, so exactly one model slot
    holds by construction.
    """
    adapter = get_adapter(config.resolved_adapter())
    engine_specs = config.resolved_engines()
    declared_caps = {slot: get_adapter(spec.family).capabilities(spec) for slot, spec in engine_specs.items()}
    engine_labels = {slot: get_adapter(spec.family).engine_label(spec) for slot, spec in engine_specs.items()}
    check_capabilities(declared_caps, config.program.build(), engine_labels=engine_labels)

    execution = config.execution
    if execution.backend == "ray":
        with pipeline_extra():
            import ray

        if not ray.is_initialized():
            ray.init(runtime_env=execution.runtime_env, ignore_reinit_error=True)

    primary_spec = config.primary_engine()
    collector_stages: list[StatefulStage] = []
    enabled_collectors = tuple(spec for spec in config.collectors if spec.enabled)
    if enabled_collectors:
        collector_cfg = resolve_stage_config(
            config.stages.collector,
            CollectorStageConfig,
            cpu_stage_defaults(execution),
        )
        if collector_cfg.enabled:
            collector_map_kwargs = build_cpu_stage_map_kwargs(collector_cfg) if execution.backend == "ray" else {}
            collector_stages.append(
                CollectorStage.create(
                    enabled_collectors,
                    stage_cfg=collector_cfg,
                    map_batches_kwargs=collector_map_kwargs,
                )
            )
    prep = list(adapter.prep_stages(primary_spec, config.stages, execution))
    post = list(adapter.post_stages(primary_spec, config.stages, execution))

    if engine_specs:
        primary_slot = next(
            (slot for slot, spec in engine_specs.items() if spec is primary_spec), next(iter(engine_specs))
        )
        bindings: dict[str, tuple[ProcessorAdapter, EngineBinding]] = {}
        for slot, spec in engine_specs.items():
            slot_adapter = get_adapter(spec.family)
            slot_stages = (
                config.stages
                if slot == primary_slot and isinstance(config.stages, slot_adapter.stages_spec)
                else slot_adapter.stages_spec()
            )
            binding = slot_adapter.engine_binding(spec, slot_stages, execution)
            if config.scorers and binding.engine_args.get("defer_restore"):
                binding = replace(binding, engine_args={**binding.engine_args, "defer_restore": False})
            bindings[slot] = (slot_adapter, binding)
        primary_binding = bindings[primary_slot][1]
        ordered_bindings = [
            primary_binding,
            *(binding for slot, (_, binding) in bindings.items() if slot != primary_slot),
        ]
        map_kwargs = _merge_map_batches_kwargs(ordered_bindings)
        program_batch_size: int | None = None
        if execution.batching is not None and execution.backend == "ray":
            program_batch_size = execution.batching.window_size
            map_kwargs["batch_size"] = program_batch_size
        model_stage = ProgramStage.create(
            adapter,
            None,
            config.program,
            engines={slot: (slot_adapter, binding.engine_args) for slot, (slot_adapter, binding) in bindings.items()},
            scorers=config.scorers,
            should_continue_on_error=execution.should_continue_on_error,
            map_batches_kwargs=map_kwargs,
            drop_keys=primary_binding.drop_keys,
            batching=execution.batching,
            batch_size=program_batch_size,
        )
    else:
        model_stage = ProgramStage.create(
            adapter,
            None,
            config.program,
            engines={},
            scorers=config.scorers,
            should_continue_on_error=execution.should_continue_on_error,
            batching=execution.batching,
        )

    stages = [*collector_stages, *prep, model_stage, *post]
    if config.plugins:  # every stage's worker imports them, not only the model slot's
        for stage in stages:
            stage.fn_constructor_kwargs["plugins"] = tuple(config.plugins)
    processor_config = ProcessorConfig(
        batch_size=execution.batch_size,
        prefetch_workers=execution.prefetch_workers,
        max_prefetch_host_bytes=execution.max_prefetch_host_bytes,
        pin_memory=execution.pin_memory,
        accelerator_type=execution.accelerator_type,
        concurrency=execution.concurrency,
        model_source=primary_spec.model_source if primary_spec is not None else None,
        runtime_env=execution.runtime_env,
        max_pending_requests=execution.max_pending_requests,
        max_concurrent_batches=execution.max_concurrent_batches,
        should_continue_on_error=execution.should_continue_on_error,
        executor_backend="ray" if execution.backend == "ray" else None,
    )
    processor: Processor | SerialProcessor
    if execution.backend == "ray":
        processor = Processor(processor_config, stages)
    elif execution.backend == "inline":
        processor = SerialProcessor(processor_config, stages)
    else:
        processor = PipelinedSerialProcessor(
            processor_config,
            stages,
            prefetch=execution.prefetch,
            device_window_size=execution.batching.window_size if execution.batching is not None else 1,
            stream_epilogue=execution.batching.stream_writer if execution.batching is not None else False,
        )
    return Workflow(config, adapter, processor)


@dataclass(frozen=True)
class CampaignSummary:
    """Summary metrics and failure accounting for :meth:`Workflow.run_campaign`."""

    total_requests: int
    completed: int
    failed: int
    skipped_completed: int
    wall_s: float
    structures_per_hour: float
    gpu_hours_per_1k: float
    failed_records: dict[str, str] = field(default_factory=dict)
    batch_metrics: dict[str, Any] = field(default_factory=dict)
    graph_stats: dict[str, Any] = field(default_factory=dict)


class Workflow:
    """A runnable workflow binding a program, scorers, named engines and a processor.

    Built by :func:`build_workflow`. Offers :meth:`run`, :meth:`as_processor`, :meth:`as_scorer`,
    :meth:`close`, and the context-manager protocol.
    """

    def __init__(
        self,
        config: WorkflowConfig,
        adapter: ProcessorAdapter,
        processor: Processor | SerialProcessor,
    ) -> None:
        self.config = config
        self.adapter = adapter
        self._processor = processor

    def _prepare_rows(
        self,
        requests: Sequence[Any],
        record_ids: list[str],
        random_seeds: Sequence[int | None] | None,
        overrides: Sequence[Mapping[str, Any] | None] | Mapping[str, Any] | None,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = [
            {"record": request, _RECORD_ID: record_id} for request, record_id in zip(requests, record_ids, strict=True)
        ]
        pinned = self.adapter.configured_seed(self.config)
        seeds = [None] * len(rows) if random_seeds is None else random_seeds
        if isinstance(overrides, Mapping):
            shared = self.adapter.request_columns(self.config, overrides)
            for row, request, seed in zip(rows, requests, seeds, strict=True):
                row[RANDOM_SEED_COLUMN] = self._seed_of(request, seed, pinned)
                row.update(shared)
        else:
            per_request = self._overrides_of(overrides, len(rows))
            for row, request, seed, request_overrides in zip(rows, requests, seeds, per_request, strict=True):
                row[RANDOM_SEED_COLUMN] = self._seed_of(request, seed, pinned)
                row.update(self.adapter.request_columns(self.config, request_overrides))
        return rows

    def _build_ray_dataset(self, rows: list[dict[str, Any]], *, sort_by_length: bool) -> Any:
        with pipeline_extra():
            import ray

        assert isinstance(self._processor, Processor)
        replicas = self._processor.program_replica_count()
        batching = self.config.execution.batching
        window = None
        if batching is not None and replicas > 1:
            window = _resolve_ray_program_batch_size(len(rows), batching.window_size, replicas, batching.max_batch_size)
        if sort_by_length:
            rows = _order_rows_for_execution(rows, replicas=replicas, window_size=window)
        if window is None:
            return self._processor(ray.data.from_items(rows))
        # Target one block per window. Ray can split the tail across blocks.
        dataset = ray.data.from_items(rows, override_num_blocks=math.ceil(len(rows) / window))
        return self._processor(dataset, stage_batch_overrides={"ProgramStage": window})

    def run(
        self,
        requests: Sequence[Any],
        random_seeds: Sequence[int | None] | None = None,
        overrides: Sequence[Mapping[str, Any] | None] | Mapping[str, Any] | None = None,
    ) -> list[CandidateSet]:
        """Run every request and return their candidate sets in request order.

        Args:
            requests: One request per result.
            random_seeds: A seed per request, in order; ``None`` for one that names none. A request without one takes
                its own seed (``ProcessorAdapter.record_seed``), then the seed its configuration pins
                (``ProcessorAdapter.configured_seed``), and otherwise draws a fresh one. Its candidates record the seed
                in ``provenance["seed"]``, so running the request again with that seed reproduces them.
            overrides: Settings for single requests that the configuration fixes for the workflow: one mapping for
                every request, or a sequence with one mapping (or ``None``) per request. The names an adapter takes
                are its ``request_overrides`` (folding: ``runtime_args``, merged over the engine's, and
                ``writer_format``; scoring: ``runtime_args``). They ride on the request's row, so they reach the stage
                that reads them on any backend, ``ray`` included, and every request keeps its own.

        Raises:
            ValueError: A request has no id, two share one, ``random_seeds`` or ``overrides`` do not match the
                requests, or an override is one the adapter does not take or its stages cannot honor.
        """
        record_ids = self._validate_record_ids(requests)
        if random_seeds is not None and len(random_seeds) != len(requests):
            raise ValueError(f"got {len(random_seeds)} seeds for {len(requests)} requests")
        rows = self._prepare_rows(requests, record_ids, random_seeds, overrides)
        by_id = {str(row[_RECORD_ID]): row for row in self._run_rows(rows) if row.get(_RECORD_ID) is not None}
        return [self._candidate_set(record_id, by_id.pop(record_id, None)) for record_id in record_ids]

    def run_campaign(
        self,
        requests: Sequence[Any],
        *,
        random_seeds: Sequence[int | None] | None = None,
        overrides: Sequence[Mapping[str, Any] | None] | Mapping[str, Any] | None = None,
        checkpoint_dir: str | Path | None = None,
        resume: bool = True,
        chunk_size: int | None = None,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> CampaignSummary:
        """Run a large offline campaign in bounded-RAM chunks with optional checkpoint/restart.

        Unlike :meth:`run`, this method does not accumulate every :class:`CandidateSet` in driver
        memory. When ``checkpoint_dir`` is provided, completed and failed outcomes are flushed in
        batches to disk so an interrupted campaign resumes without duplicating work. On Ray, all
        pending requests stream through one persistent actor pool via ``iter_rows()`` so GPU workers
        never cold-restart between chunks.
        """
        t0 = time.perf_counter()
        total = len(requests)
        if random_seeds is not None and len(random_seeds) != total:
            raise ValueError(f"got {len(random_seeds)} seeds for {total} requests")
        per_overrides = None if isinstance(overrides, Mapping) else self._overrides_of(overrides, total)
        record_ids = self._validate_record_ids(requests)

        store = CampaignCheckpointStore(checkpoint_dir) if checkpoint_dir is not None else None
        already_done = store.completed_ids() if (store is not None and resume) else set()

        pending_indices = [i for i, rid in enumerate(record_ids) if rid not in already_done]
        skipped = total - len(pending_indices)

        batching = self.config.execution.batching
        should_sort = batching is None or batching.sort_by_length
        is_ray = isinstance(self._processor, Processor)
        if should_sort and not is_ray:
            pending_indices.sort(key=lambda i: estimate_request_length(requests[i]))

        if chunk_size is not None and (
            isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1
        ):
            raise ValueError(f"chunk_size must be a positive integer or None, got {chunk_size!r}")
        step = chunk_size if chunk_size is not None else (max(batching.window_size, 32) if batching is not None else 32)

        def results() -> Iterator[CandidateSet]:
            # Ray streams one dataset through a single actor pool. Serial processing bounds input memory by step.
            for indices in batched(pending_indices, max(1, len(pending_indices)) if is_ray else step):
                chunk = [requests[i] for i in indices]
                seeds = [random_seeds[i] for i in indices] if random_seeds is not None else None
                options = [per_overrides[i] for i in indices] if per_overrides is not None else overrides
                if not is_ray:
                    yield from self.run(chunk, random_seeds=seeds, overrides=options)
                    continue
                pending_ids = [record_ids[i] for i in indices]
                rows = self._prepare_rows(chunk, pending_ids, seeds, options)
                yield from self._stream_ray_results(rows, pending_ids, sort_by_length=should_sort)

        completed = 0
        failed_records: dict[str, str] = {}
        journal: list[tuple[str, Literal["completed", "failed"], str | None, str | None]] = []

        def flush() -> None:
            nonlocal journal
            # Detach the batch first so a write or progress callback failure cannot replay it in finally.
            batch, journal = journal, []
            if store is not None:
                store.record_batch(batch)
            if progress_callback is not None:
                progress_callback(
                    {
                        "total_requests": total,
                        "completed": completed,
                        "failed": len(failed_records),
                        "skipped_completed": skipped,
                        "elapsed_s": round(time.perf_counter() - t0, 3),
                    }
                )

        try:
            for result in results():
                if result.error is not None:
                    failed_records[result.task_id] = result.error
                    journal.append((result.task_id, "failed", None, result.error))
                else:
                    completed += 1
                    payload = result.candidates[0].payload if result.candidates else None
                    path = payload.get("output_path") if isinstance(payload, Mapping) else None
                    journal.append((result.task_id, "completed", path, None))
                if len(journal) == step:
                    flush()
        finally:
            if journal:
                flush()

        wall_s = time.perf_counter() - t0
        sph = (completed * 3600.0 / wall_s) if wall_s > 0 and completed > 0 else 0.0
        gpu_hr_1k = (1000.0 / sph) if sph > 0 else 0.0

        batch_metrics: dict[str, Any] = {}
        graph_stats: dict[str, Any] = {}
        if isinstance(self._processor, SerialProcessor):
            udf = self._processor.get_existing_stage_udf("ProgramStage")
            if isinstance(udf, ProgramStageUDF):
                batch_metrics, graph_stats = udf.batch_telemetry()

        return CampaignSummary(
            total_requests=total,
            completed=completed,
            failed=len(failed_records),
            skipped_completed=skipped,
            wall_s=round(wall_s, 3),
            structures_per_hour=round(sph, 2),
            gpu_hours_per_1k=round(gpu_hr_1k, 3),
            failed_records=failed_records,
            batch_metrics=batch_metrics,
            graph_stats=graph_stats,
        )

    def _validate_record_ids(self, requests: Sequence[Any]) -> list[str]:
        """Validate that every request carries a distinct non-empty string id."""
        record_ids: list[str] = []
        for index, request in enumerate(requests):
            record_id = self.adapter.record_id(request)
            if not isinstance(record_id, str) or not record_id:
                raise ValueError(
                    f"request {index} needs a non-empty string id in its `input_id` field, got {record_id!r}"
                )
            record_ids.append(record_id)
        if len(set(record_ids)) != len(record_ids):
            raise ValueError("every request needs a distinct id")
        return record_ids

    @staticmethod
    def _overrides_of(
        overrides: Sequence[Mapping[str, Any] | None] | None, count: int
    ) -> Sequence[Mapping[str, Any] | None]:
        """Return one overrides mapping (or ``None``) per request."""
        if overrides is None:
            return [None] * count
        if isinstance(overrides, str | bytes) or not isinstance(overrides, Sequence):
            raise ValueError(f"overrides must be a mapping or sequence of mappings, got {type(overrides).__name__}")
        if len(overrides) != count:
            raise ValueError(f"got {len(overrides)} overrides for {count} requests")
        return overrides

    def _seed_of(self, request: Any, caller_seed: int | None, pinned: int | None) -> int:
        """Return the seed ``request`` runs under: the caller's, the request's own, the pinned one, else a fresh draw."""
        for seed in (caller_seed, self.adapter.record_seed(request), pinned):
            if seed is not None:
                return coerce_seed(seed)
        return fresh_request_seed()

    def _stream_ray_results(
        self, rows: list[dict[str, Any]], record_ids: list[str], *, sort_by_length: bool
    ) -> Iterator[CandidateSet]:
        """Account for each pending request once, including any missing at the end of the stream."""
        remaining = dict.fromkeys(record_ids)
        dataset = self._build_ray_dataset(rows, sort_by_length=sort_by_length)
        for raw_row in dataset.iter_rows():
            row = unpack_pipeline_row(dict(raw_row))
            rid = row.get(_RECORD_ID)
            if rid in remaining:
                del remaining[rid]
                yield self._candidate_set(rid, row)
        for rid in remaining:
            yield self._candidate_set(rid, None)

    def _run_rows(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not rows:
            return []
        batching = self.config.execution.batching
        sort_by_length = batching is not None and batching.sort_by_length
        if isinstance(self._processor, Processor):
            outputs = self._build_ray_dataset(rows, sort_by_length=sort_by_length).materialize().iter_rows()
        else:
            if sort_by_length:
                rows = _order_rows_for_execution(rows, replicas=1)
            outputs = self._processor(rows)
        return [unpack_pipeline_row(dict(row)) for row in outputs]

    def _candidate_set(self, record_id: str, row: Mapping[str, Any] | None) -> CandidateSet:
        if row is None:
            return CandidateSet(record_id, [], error="the processor returned no row for this request")
        error = (row.get(INFERENCE_ERROR_COLUMN) or {}).get("error_msg")
        if error:
            return CandidateSet(record_id, [], error=str(error))
        return self.adapter.from_row(row, record_id)

    def as_processor(self) -> Processor | SerialProcessor:
        """Return the row-based processor that runs this workflow's stages."""
        return self._processor

    def as_scorer(
        self,
        name: str,
        to_request: Callable[[Candidate], Any],
        *,
        refine: bool = False,
        cost: CostModel | None = None,
        resources: ResourceProfile | None = None,
    ) -> WorkflowScorer:
        """Return a scorer that runs this workflow on a request built from each candidate."""
        if not name:
            raise ValueError("scorer name must not be empty")
        self.config.execution.require_in_caller("a scoring workflow")
        return WorkflowScorer(name, self, to_request, refine=refine, cost=cost, resources=resources)

    def close(self) -> None:
        """Stop workers and release scorers/engines owned by the processor."""
        close = getattr(self._processor, "close", None)
        if callable(close):
            close()

    def __enter__(self) -> Workflow:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class WorkflowScorer:
    """Score candidates by running a workflow on a request built from each one."""

    def __init__(
        self,
        name: str,
        workflow: Workflow,
        to_request: Callable[[Candidate], Any],
        *,
        refine: bool = False,
        cost: CostModel | None = None,
        resources: ResourceProfile | None = None,
    ) -> None:
        self.name = name
        self.workflow = workflow
        self.to_request = to_request
        self.refine = refine
        self.cost = cost or CostModel(relative_cost=10.0, batched=True)
        if resources is not None:
            self.resources = resources
        else:
            exec_cfg = workflow.config.execution
            self.resources = ResourceProfile(
                num_gpus=1.0 if workflow.config.resolved_engines() else 0.0,
                num_cpus=float(
                    exec_cfg.concurrency[1] if isinstance(exec_cfg.concurrency, tuple) else exec_cfg.concurrency
                ),
                external_process=False,
            )

    def score(self, candidates: Sequence[Candidate]) -> ScoreResult:
        """Return ``{name}.{metric}`` (and refined candidates if enabled) aligned with ``candidates``."""
        # Each request runs under the seed its candidate was made with, so a refold of one candidate is replayable.
        sets = self.workflow.run(
            [self.to_request(candidate) for candidate in candidates],
            random_seeds=[candidate.seed for candidate in candidates],
        )
        metrics = [
            {f"{self.name}.{key}": value for key, value in (s.candidates[0].metrics if s.candidates else {}).items()}
            for s in sets
        ]
        failures = [
            {f"{self.name}.status": ProviderStatus.FAILED.value, f"{self.name}.error": s.error}
            if s.error is not None
            else {}
            for s in sets
        ]
        provenance = failures if any(failures) else None
        if not self.refine:
            return ScoreResult(metrics=metrics, provenance=provenance)
        refined: list[Candidate] = []
        for original, candidate_set in zip(candidates, sets, strict=True):
            if candidate_set.candidates:
                kept = candidate_set.candidates[0]
                nested_provenance = {f"{self.name}.{key}": value for key, value in kept.provenance.items()}
                refined.append(
                    replace(
                        original,
                        payload=kept.payload,
                        provenance={**original.provenance, **nested_provenance},
                    )
                )
            else:
                refined.append(original)
        return ScoreResult(metrics=metrics, candidates=refined, provenance=provenance)
