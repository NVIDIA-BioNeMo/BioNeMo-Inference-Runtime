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

# Adapted from Ray 2.53.0 under Apache-2.0, for the stage machinery (``unpack_pipeline_row``,
# ``StatefulStageUDF`` and ``StatefulStage``):
# https://github.com/ray-project/ray/blob/ray-2.53.0/python/ray/llm/_internal/batch/stages/base.py
# All per-row data is packed into a single pickled DATA_COLUMN between stages
# so that PyArrow never has to infer schemas for complex/heterogeneous nested dicts.
"""Workflow stages: the stage machinery, the settings every stage shares, and the program stage.

A stage maps a batch of rows to a batch of rows. :class:`StatefulStage` declares one, and its
:class:`StatefulStageUDF` runs it on a Ray Data worker or in process. Every workflow shares the base
stage settings and the engine stage's resources. :class:`ProgramStage` is the model slot of a
processor: it builds the configured engines and scorers on the worker, runs the program per task,
maps results back to rows, and closes owned scorers when torn down.
"""

from __future__ import annotations

import asyncio
import gc
import importlib
import inspect
import math
import pickle
import time
import traceback
import weakref
from abc import ABCMeta
from collections.abc import AsyncIterator, Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from bionemo_ir._extras import pipeline_extra
from bionemo_ir.data.columns import (
    INFERENCE_ERROR_COLUMN,
    OVERRIDE_COLUMNS,
    RESULT_COLUMNS,
    STAGE_TIMING_COLUMN,
)
from bionemo_ir.experimental.workflows.collectors.cache import DiskCollectorCache, job_cache_key
from bionemo_ir.experimental.workflows.collectors.contracts import (
    CollectJob,
    Collector,
    CollectorCache,
    CollectorContext,
    ConcurrencyLimiter,
    SharedStore,
    SingleFlight,
)
from bionemo_ir.experimental.workflows.contracts import DEFAULT_ENGINE_NAME, Engine, Scorer, check_capabilities
from bionemo_ir.logger import logger

if TYPE_CHECKING:
    from bionemo_ir._torch.graph_optimization.coordinator import GraphCacheCoordinator
    from bionemo_ir.experimental.workflows.adapter import ProcessorAdapter
    from bionemo_ir.experimental.workflows.batching.config import OfflineBatchConfig
    from bionemo_ir.experimental.workflows.batching.contracts import BatchAdapter, BatchExecutionMetrics
    from bionemo_ir.experimental.workflows.batching.executor import SafeBatchExecutor
    from bionemo_ir.experimental.workflows.batching.planner import BatchPlanner
    from bionemo_ir.experimental.workflows.collectors.registry import CollectorSpecBase
    from bionemo_ir.experimental.workflows.programs.specs import ProgramSpec


def load_plugins(modules: Sequence[str]) -> None:
    """Import each plugin module, so what it registers is known in this process.

    Raises:
        ValueError: ``modules`` is not a list of module names.
    """
    if (
        isinstance(modules, str | bytes | Mapping)
        or not isinstance(modules, Iterable)
        or not all(isinstance(name, str) and name for name in modules)
    ):
        raise ValueError(f"plugins must be a list of module names, got {modules!r}")
    for module in modules:
        importlib.import_module(module)


def unpack_pipeline_row(row: dict[str, Any]) -> dict[str, Any]:
    """Unpack a row from the pipeline's packed data-column format.

    After pipeline execution, each row has a pickled ``__data__`` column
    containing the actual payload.  Call this when iterating over pipeline
    output rows (e.g. ``ds.iter_rows()``) to get the original flat dict.
    """
    data = row.get(StatefulStageUDF.DATA_COLUMN)
    if data is None:
        return row
    unpacked = pickle.loads(data) if isinstance(data, bytes) else data
    unpacked[INFERENCE_ERROR_COLUMN] = row.get(INFERENCE_ERROR_COLUMN)
    record_id = row.get(StatefulStageUDF.RECORD_ID_IN_BATCH_COLUMN)
    if record_id is not None:
        unpacked[StatefulStageUDF.RECORD_ID_IN_BATCH_COLUMN] = record_id
    return unpacked


class _PluginLoading(ABCMeta):
    """Metaclass of stage UDFs: a ``plugins`` constructor argument names modules to import before the UDF builds.

    A worker process starts without the registrations the driver made at import time. ``build_workflow`` hands every
    stage the plugins of its configuration, and this class imports them in the process that constructs the UDF, so
    a stage never has to know about them.
    """

    def __call__(cls, *args: Any, plugins: Sequence[str] = (), **kwargs: Any) -> Any:
        load_plugins(plugins)
        return super().__call__(*args, **kwargs)


class StatefulStageUDF(metaclass=_PluginLoading):
    """A stage UDF wrapper that processes the input and output columns
    before and after the UDF.

    Between stages, all per-row data is packed into a single pickled column
    (``DATA_COLUMN``) so that PyArrow never needs to infer schemas for complex
    nested Python objects.  Only ``__inference_error__`` and ``__record_id``
    are kept as plain top-level columns (they have uniform, simple types).

    The first stage in the pipeline receives flat columns from
    ``ray.data.from_items``; subsequent stages receive the packed format.
    """

    IDX_IN_BATCH_COLUMN: str = "__idx_in_batch"
    RECORD_ID_IN_BATCH_COLUMN: str = "__record_id"
    DATA_COLUMN: str = "__data__"

    # Keys that live as top-level Arrow columns (not inside DATA_COLUMN).
    _TOP_LEVEL_KEYS = frozenset({INFERENCE_ERROR_COLUMN, "__record_id"})

    pack_output: bool = True
    #: Columns of a program's result, and of a request's per-request overrides, that a stage replacing its row leaves
    #: as it found them: a stage need not list them. A stage that writes flat, Arrow-friendly rows narrows this to what
    #: Arrow holds.
    carried_columns: tuple[str, ...] = (*RESULT_COLUMNS, *OVERRIDE_COLUMNS)
    # In-process serial execution hands rows to the next stage by reference;
    # only Arrow/Ray boundaries need the pickled bytes.
    pickle_packed_rows: bool = True

    def __init__(
        self,
        compute_by_rows: bool = True,
        drop_keys: list[str] | None = None,
        expected_input_keys: list[str] | None = None,
        update_row: bool = True,
    ):
        self.expected_input_keys = set(expected_input_keys or [])
        self.compute_by_rows = compute_by_rows
        self.drop_keys = drop_keys
        self.update_row = update_row

    # ------------------------------------------------------------------
    # Row unpacking helpers
    # ------------------------------------------------------------------

    def _unpack_rows_from_batch(self, batch: dict[str, Any]) -> list[dict[str, Any]]:
        """Convert a columnar batch into a list of row dicts.

        If the batch contains DATA_COLUMN (packed format from a previous
        stage), each element is unpickled and top-level columns are merged in.
        Otherwise, the batch is in flat-column format (from ray.data.from_items)
        and is converted the traditional way.
        """
        if self.DATA_COLUMN in batch:
            packed = batch[self.DATA_COLUMN]
            if hasattr(packed, "tolist"):
                packed = packed.tolist()
            n_rows = len(packed)

            error_col = batch.get(INFERENCE_ERROR_COLUMN)
            if error_col is None:
                error_col = [None] * n_rows
            elif hasattr(error_col, "tolist"):
                error_col = error_col.tolist()

            record_col = batch.get(self.RECORD_ID_IN_BATCH_COLUMN)
            if record_col is None:
                record_col = [None] * n_rows
            elif hasattr(record_col, "tolist"):
                record_col = record_col.tolist()

            rows: list[dict[str, Any]] = []
            for i in range(n_rows):
                row = pickle.loads(packed[i]) if isinstance(packed[i], bytes) else packed[i]
                row[INFERENCE_ERROR_COLUMN] = error_col[i]
                row[self.RECORD_ID_IN_BATCH_COLUMN] = record_col[i]
                rows.append(row)
            return rows

        # Flat columns (first stage from ray.data.from_items)
        rows: list[dict[str, Any]] = []
        for column, values in batch.items():
            if hasattr(values, "tolist"):
                values = values.tolist()
            if len(rows) == 0:
                rows = [{} for _ in range(len(values))]
            for row, value in zip(rows, values, strict=False):
                row[column] = value
        return rows

    def _pack_rows_to_output(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        """Pack processed rows back into columnar format.

        All per-row data (except top-level keys) is pickled into
        DATA_COLUMN so Arrow only sees uniform ``bytes`` columns.
        """
        output: dict[str, Any] = {}

        output[INFERENCE_ERROR_COLUMN] = [row.pop(INFERENCE_ERROR_COLUMN, None) for row in rows]
        record_ids = [row.pop(self.RECORD_ID_IN_BATCH_COLUMN, None) for row in rows]
        output[self.RECORD_ID_IN_BATCH_COLUMN] = record_ids

        if self.drop_keys:
            for key in self.drop_keys:
                for row in rows:
                    row.pop(key, None)

        output[self.DATA_COLUMN] = [pickle.dumps(row) for row in rows] if self.pickle_packed_rows else rows
        return output

    def _flatten_rows_to_output(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        """Convert processed rows back to flat columnar format.

        Used by terminal stages (e.g. writer) whose output schema is simple
        and Arrow-friendly, so packing into DATA_COLUMN is unnecessary.
        """
        if self.drop_keys:
            for key in self.drop_keys:
                for row in rows:
                    row.pop(key, None)

        output: dict[str, Any] = {}
        if not rows:
            return output

        all_keys: set = set()
        for row in rows:
            all_keys.update(row.keys())

        for key in all_keys:
            output[key] = [row.get(key) for row in rows]
        return output

    # ------------------------------------------------------------------

    async def __call__(self, batch: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        """Process a batch of data through the stage UDF.

        Supports two processing modes:
        1. Row-based (compute_by_rows=True): columnar → rows → UDF → packed columnar.
        2. Batch-based (compute_by_rows=False): direct batch UDF.
        """
        if not isinstance(batch, dict):
            # Ray can emit empty Arrow tables. Inline batches are dictionaries.
            with pipeline_extra():
                import pyarrow

            if isinstance(batch, pyarrow.Table) and batch.num_rows == 0:
                yield {}
                return

        if self.compute_by_rows:
            rows = self._unpack_rows_from_batch(batch)

            self.validate_rows_input(rows)
            for idx, row in enumerate(rows):
                row[self.IDX_IN_BATCH_COLUMN] = idx

            normal_rows = []
            error_row_indices = set()
            for idx, row in enumerate(rows):
                if _row_has_error(row):
                    error_row_indices.add(idx)
                else:
                    normal_rows.append(row)
            not_outputed_rows = set(range(len(rows))) - error_row_indices
            if normal_rows:
                async for output in self.udf_for_rows(normal_rows):
                    if self.IDX_IN_BATCH_COLUMN not in output:
                        raise ValueError(f"The output of the UDF must contain the column {self.IDX_IN_BATCH_COLUMN}.")
                    idx_in_batch = output.pop(self.IDX_IN_BATCH_COLUMN)
                    if idx_in_batch not in not_outputed_rows:
                        raise ValueError(
                            f"The row {idx_in_batch} is outputted twice. "
                            "This is likely due to the UDF is not one-to-one."
                        )
                    not_outputed_rows.remove(idx_in_batch)

                    if id(rows[idx_in_batch]) != id(output):
                        rows[idx_in_batch].pop(self.IDX_IN_BATCH_COLUMN)
                    _id = rows[idx_in_batch].get(self.RECORD_ID_IN_BATCH_COLUMN)
                    if self.update_row:
                        rows[idx_in_batch].update(output)
                    else:
                        rows[idx_in_batch] = output
                    if _id is not None:
                        rows[idx_in_batch][self.RECORD_ID_IN_BATCH_COLUMN] = _id
            if not_outputed_rows:
                raise ValueError(f"The rows {not_outputed_rows} are not outputted.")
            for idx in error_row_indices:
                if self.update_row:
                    rows[idx].pop(self.IDX_IN_BATCH_COLUMN, None)
                else:
                    # Replace upstream payloads on skipped error rows so intermediate columns
                    # (such as ``record`` or tensors) cannot leak past an ``update_row=False`` stage.
                    infer_err = rows[idx].get(INFERENCE_ERROR_COLUMN)
                    _id = rows[idx].get(self.RECORD_ID_IN_BATCH_COLUMN)
                    msg = (infer_err or {}).get("error_msg") or ""
                    stripped = dict(self.on_row_error(rows[idx], RuntimeError(str(msg))))
                    stripped[INFERENCE_ERROR_COLUMN] = infer_err
                    if _id is not None:
                        stripped[self.RECORD_ID_IN_BATCH_COLUMN] = _id
                    rows[idx] = stripped

            yield self._format_output_rows(rows)
        else:
            output = await self.udf_for_batch(batch)
            if self.drop_keys:
                for key in self.drop_keys:
                    if key in output:
                        del output[key]
            _ids = batch.get(self.RECORD_ID_IN_BATCH_COLUMN, None)
            if _ids is not None:
                output[self.RECORD_ID_IN_BATCH_COLUMN] = _ids
            yield output

    def _format_output_rows(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        return self._pack_rows_to_output(rows) if self.pack_output else self._flatten_rows_to_output(rows)

    def validate_rows_input(self, inputs: list[dict[str, Any]]):
        """Validate the inputs to make sure the required keys are present.

        Args:
            inputs: The inputs.

        Raises:
            ValueError: If the required keys are not found.
        """
        for inp in inputs:
            if _row_has_error(inp):
                continue
            input_keys = set(inp.keys())

            if self.IDX_IN_BATCH_COLUMN in input_keys:
                raise ValueError(f"The input column {self.IDX_IN_BATCH_COLUMN} is reserved for internal use.")

            if not self.expected_input_keys:
                continue

            missing_required = self.expected_input_keys - input_keys
            if missing_required:
                raise ValueError(
                    f"Required input keys {missing_required} not found at the input of "
                    f"{self.__class__.__name__}. Input keys: {input_keys}"
                )

    async def udf_for_batch(self, batch: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        raise NotImplementedError("StageUDF must implement the udf_for_batch method")

    async def udf_for_rows(self, rows: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        import time as _time

        for row in rows:
            idx = row[self.IDX_IN_BATCH_COLUMN]
            try:
                _t0 = _time.perf_counter()
                result = await self.udf_for_item(row)
                # Accumulate per-stage wall time (always on). Carrying the prior dict
                # means it survives both update_row=True (merge) and =False (replace).
                _timing = dict(row.get(STAGE_TIMING_COLUMN) or {})
                _timing[self.__class__.__name__] = _time.perf_counter() - _t0
                result[STAGE_TIMING_COLUMN] = _timing
                if not self.update_row:
                    for column in self.carried_columns:
                        if column in row and column not in result:
                            result[column] = row[column]
                result[INFERENCE_ERROR_COLUMN] = _error_payload()
            except Exception as e:
                result = self.on_row_error(row, e)
                result[INFERENCE_ERROR_COLUMN] = _error_payload(e, tb=traceback.format_exc())
            result[self.IDX_IN_BATCH_COLUMN] = idx
            yield result

    def on_row_error(self, row: dict[str, Any], error: Exception) -> dict[str, Any]:
        return {}

    def prepare(self) -> None:
        """Load lazily initialised resources before the first row arrives."""

    def close(self) -> None:
        """Release any resources owned by this stage UDF."""

    async def udf_for_item(self, row: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError(
            f"{self.__class__.__name__} inherits from StatefulStageUDF must implement the udf_for_item method"
        )


class StatefulStage(BaseModel):
    """A Pydantic configuration model for Ray Data map_batches pipeline stages."""

    fn: type[StatefulStageUDF] = Field(description="The well-optimized stateful UDF for this stage.")
    fn_constructor_kwargs: dict[str, Any] = Field(
        default_factory=dict,
        description="The keyword arguments of the UDF constructor.",
    )
    map_batches_kwargs: dict[str, Any] = Field(
        default_factory=lambda: {"concurrency": 1},
        description="The arguments of .map_batches(). Default {'concurrency': 1}.",
    )
    batch_size: int | None = Field(
        default=None,
        ge=1,
        description="Optional per-stage batch size override; takes precedence over processor batch_size when set.",
    )
    batched_input: bool = Field(
        default=False,
        description="Whether this stage benefits from windowed/batched inputs (such as cross-row collector dedup).",
    )

    compute_by_rows: bool = Field(
        default=True,
        description="Convert to rows mode and compute.",
    )
    drop_keys: list[str] | None = Field(
        default=None,
        description="The keys to drop from the output.",
    )
    update_row: bool = Field(
        default=True,
        description="Whether to update the input with the output, else replace the input with the output.",
    )

    def get_required_input_keys(self) -> dict[str, str]:
        return {}

    def get_optional_input_keys(self) -> dict[str, str]:
        return {}

    def get_dataset_map_batches_kwargs(self, batch_size: int) -> dict[str, Any]:
        kwargs = self.map_batches_kwargs.copy()
        effective_batch_size = self.batch_size if self.batch_size is not None else batch_size
        batch_size_in_kwargs = kwargs.get("batch_size", effective_batch_size)
        if batch_size_in_kwargs != effective_batch_size:
            logger.warning(
                "batch_size is set to %d in map_batches_kwargs, but it will be "
                "overridden by the effective stage batch size %d.",
                batch_size_in_kwargs,
                effective_batch_size,
            )
        kwargs["batch_size"] = effective_batch_size

        kwargs.update({"fn_constructor_kwargs": self.fn_constructor_kwargs.copy()})
        if "compute_by_rows" in kwargs["fn_constructor_kwargs"]:
            raise ValueError("'compute_by_rows' cannot be used as in fn_constructor_kwargs.")

        kwargs["fn_constructor_kwargs"]["compute_by_rows"] = self.compute_by_rows
        kwargs["fn_constructor_kwargs"]["drop_keys"] = self.drop_keys
        kwargs["fn_constructor_kwargs"]["expected_input_keys"] = list(self.get_required_input_keys().keys())
        kwargs["fn_constructor_kwargs"]["update_row"] = self.update_row
        return kwargs

    model_config = ConfigDict(arbitrary_types_allowed=True, validate_assignment=True)


# Stage settings every workflow shares: the base fields and the engine stage's resources.


class ParallelismMode(str, Enum):
    """Engine stage parallelism mode."""

    REPLICA = "replica"
    """Data-parallel: one engine per GPU; multiple independent replicas."""


def _reject_bool_number(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("expected a number, got bool")
    return value


class StageConfigBase(BaseModel):
    """Settings every stage shares: whether it runs, its batch size and its Ray resources. A stage subclasses it."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=True, description="Whether this stage is enabled.")
    # Optional overrides; processor-level defaults still apply
    batch_size: int | None = Field(default=None, description="Rows per batch.")
    compute: int | tuple[int, int] | None = Field(default=None, description="Actor pool size or range for this stage.")
    runtime_env: dict[str, Any] | None = Field(default=None, description="Optional runtime env for this stage.")
    num_cpus: float | None = Field(
        default=None,
        description="Number of CPUs to reserve for each map worker in this stage.",
    )
    memory: float | None = Field(
        default=None,
        description="Heap memory in bytes to reserve for each map worker in this stage.",
    )
    compute_by_rows: bool = Field(
        default=True,
        description="Convert to rows mode and compute.",
    )
    drop_keys: list[str] | None = Field(
        default=None,
        description="The keys to drop from the output.",
    )

    @field_validator("batch_size", "num_cpus", "memory", mode="before")
    @classmethod
    def _reject_bool_resources(cls, value: Any) -> Any:
        return _reject_bool_number(value)

    @field_validator("num_cpus", "memory")
    @classmethod
    def _non_negative_resources(cls, value: float | None) -> float | None:
        if value is not None and (not math.isfinite(value) or value < 0.0):
            raise ValueError(f"resource reservation must be finite and non-negative, got {value}")
        return value


class EngineStageConfig(StageConfigBase):
    parallelism_mode: ParallelismMode = Field(
        default=ParallelismMode.REPLICA,
        description="Parallelism mode: REPLICA (one engine per GPU).",
    )
    num_gpus: float = Field(
        default=1.0,
        description="Number of GPUs to reserve for each engine replica.",
    )

    @field_validator("num_gpus", mode="before")
    @classmethod
    def _reject_bool_gpus(cls, value: Any) -> Any:
        return _reject_bool_number(value)

    @field_validator("num_gpus")
    @classmethod
    def _positive_gpus(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"num_gpus must be positive and finite, got {value}")
        return value


def resolve_stage_config[T: StageConfigBase](
    stage_cfg_value: bool | dict[str, Any] | StageConfigBase,
    stage_config_cls: type[T],
    processor_defaults: dict[str, Any] | None = None,
) -> T:
    """Resolve a stage config value (bool | dict | StageConfig) into a typed StageConfig."""
    processor_defaults = processor_defaults or {}

    if isinstance(stage_cfg_value, stage_config_cls):
        resolved = stage_config_cls.model_validate(stage_cfg_value.model_dump())
    elif isinstance(stage_cfg_value, bool):
        resolved = stage_config_cls(enabled=stage_cfg_value)
    elif isinstance(stage_cfg_value, dict):
        resolved = stage_config_cls(**stage_cfg_value)
    else:
        raise TypeError(
            f"Unsupported type for stage config: {type(stage_cfg_value).__name__}. "
            f"Expected bool, dict, or {stage_config_cls.__name__} instance. "
            f"Got: {stage_cfg_value}"
        )

    default_fields = ["batch_size", "compute", "runtime_env", "model_source"]
    for field_name in default_fields:
        if not hasattr(resolved, field_name):
            continue
        if getattr(resolved, field_name, None) is None and field_name in processor_defaults:
            setattr(resolved, field_name, processor_defaults[field_name])

    return resolved


# The program stage: the model slot of a workflow processor.


class ProgramStageError(RuntimeError):
    """A program failed on a row. The original exception is ``__cause__``.

    Args:
        record_ids: The records of the failed rows.
        cause: The exception the program raised.
    """

    def __init__(self, record_ids: list[Any], cause: Exception) -> None:
        self.record_ids = record_ids
        super().__init__(f"the program failed for record_ids={record_ids}: {type(cause).__name__}: {cause}")


def _close_owned(closers: list[Callable[[], None]]) -> None:
    errors: list[BaseException] = []
    while closers:
        closer = closers.pop()
        try:
            closer()
        except BaseException as exc:
            errors.append(exc)
    if errors:
        raise errors[0]


class ProgramStageUDF(StatefulStageUDF):
    """Run a program over one or more engines and scorers, one row per task.

    The stage carries its :class:`ProcessorAdapter` (plus per-slot adapters when engines come from
    multiple domains), builds the engines and scorers once in ``__init__``, verifies capabilities
    against the built engines, and tears down owned scorers on :meth:`close`.
    """

    def __init__(
        self,
        compute_by_rows: bool,
        drop_keys: list[str] | None,
        expected_input_keys: list[str] | None,
        update_row: bool,
        adapter: ProcessorAdapter,
        engine_args: Mapping[str, Any] | None = None,
        program: ProgramSpec | None = None,
        should_continue_on_error: bool = False,
        *,
        engines: Mapping[str, tuple[ProcessorAdapter, Mapping[str, Any]]] | None = None,
        scorers: Mapping[str, Any] | None = None,
        batching: OfflineBatchConfig | None = None,
    ) -> None:
        if not compute_by_rows:
            raise ValueError("ProgramStage requires compute_by_rows=True")
        if program is None:
            raise ValueError("ProgramStageUDF requires a program")
        super().__init__(
            compute_by_rows=compute_by_rows,
            drop_keys=drop_keys,
            expected_input_keys=expected_input_keys,
            update_row=update_row,
        )
        self.adapter = adapter
        self.program = program.build()
        self.should_continue_on_error = should_continue_on_error
        self.batching_config = batching
        self._closers: list[Callable[[], None]] = []
        self._finalizer = weakref.finalize(self, _close_owned, self._closers)

        if engines is not None:
            engine_specs = dict(engines)
        elif engine_args is not None:
            engine_specs = {DEFAULT_ENGINE_NAME: (adapter, engine_args)}
        else:
            engine_specs = {}
        # The adapter's own settings (device, rng mode) come from the first engine it serves.
        self.engine_args: Mapping[str, Any] = next(
            (args for slot_adapter, args in engine_specs.values() if slot_adapter.name == adapter.name), {}
        )

        self.graph_coordinator: GraphCacheCoordinator | None = None
        self.batch_planner: BatchPlanner | None = None
        self.batch_executor: SafeBatchExecutor | None = None
        self.batch_metrics: BatchExecutionMetrics | None = None
        self._batch_adapter: BatchAdapter | None = None

        try:
            self.engines: dict[str, Engine] = {
                slot: slot_adapter.create_engine(args) for slot, (slot_adapter, args) in engine_specs.items()
            }
            self.engine: Engine | None = self.engines.get(DEFAULT_ENGINE_NAME) or (
                next(iter(self.engines.values())) if self.engines else None
            )
            check_capabilities(self.engines, self.program)
            self.scorers: dict[str, Scorer] = {}
            for name, spec in (scorers or {}).items():
                scorer, closer = spec.build_managed(name)
                if closer is not None:
                    self._closers.append(closer)
                self.scorers[name] = scorer
            if self.scorers:
                for engine_obj in self.engines.values():
                    if getattr(engine_obj, "defer_restore", False):
                        engine_obj.defer_restore = False
            if self.batching_config is not None:
                self._init_batching()
        except BaseException:
            self.close()
            raise

    def _init_batching(self) -> None:
        import torch

        from bionemo_ir._torch.graph_optimization.coordinator import GraphCacheCoordinator
        from bionemo_ir._torch.memory.budget import MemoryEstimator, VRAMBudget
        from bionemo_ir.experimental.workflows.batching import (
            BatchExecutionMetrics,
            BatchPlanner,
            SafeBatchExecutor,
        )

        cfg = self.batching_config
        model = getattr(self.engine, "model", None)
        model_name = str(getattr(self.engine, "model_name", None) or self.engine_args.get("model") or "default")
        device = None
        if model is not None:
            first_param = next(model.parameters(), None)
            if first_param is not None and first_param.is_cuda:
                device = first_param.device

        weights_bytes: int | None = None
        if torch.cuda.is_available() and device is not None:
            weights_bytes = int(torch.cuda.memory_allocated(device)) or None

        vram_budget = VRAMBudget(
            budget_fraction=cfg.vram_budget_fraction,
            budget_gb=cfg.vram_budget_gb,
            reserve_gb=cfg.reserve_vram_gb,
            device=device,
        )
        estimator = MemoryEstimator(
            model_name,
            weights_bytes=weights_bytes,
            safety_margin=cfg.safety_margin,
        )
        if model is not None:
            graph_budget = cfg.resolved_graph_cache_budget_bytes(vram_budget.effective_budget_bytes)
            self.graph_coordinator = GraphCacheCoordinator(model, budget_bytes=graph_budget)

        self._batch_adapter = getattr(self.engine, "batch_adapter", None)
        self.batch_metrics = BatchExecutionMetrics()
        self.batch_planner = BatchPlanner(cfg, estimator, vram_budget, adapter=self._batch_adapter)
        self.batch_executor = SafeBatchExecutor(
            cfg,
            estimator,
            vram_budget,
            graph_coordinator=self.graph_coordinator,
            metrics=self.batch_metrics,
        )

    def _can_use_multi_input_batching(self) -> bool:
        from bionemo_ir.experimental.workflows.batching.contracts import BatchableEngine
        from bionemo_ir.experimental.workflows.programs import SinglePass

        return (
            self.batching_config is not None
            and self.batch_planner is not None
            and self.batch_executor is not None
            and isinstance(self.engine, BatchableEngine)
            and self._batch_adapter is not None
            and isinstance(self.program, SinglePass)
            and not self.scorers
            and len(self.engines) == 1
        )

    def batch_telemetry(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return ``(batch_metrics, graph_stats)`` snapshots for campaign reporting."""
        batch_metrics = self.batch_metrics.to_dict() if self.batch_metrics is not None else {}
        graph_stats: dict[str, Any] = {}
        if self.graph_coordinator is not None:
            snap = self.graph_coordinator.snapshot()
            graph_stats = {
                "region_count": snap.region_count,
                "cached_graphs": snap.cached_graphs,
                "estimated_pool_gb": round(snap.estimated_pool_bytes / (1 << 30), 3),
                "counters": snap.counters,
                "coordinator_evictions": self.graph_coordinator.coordinator_evictions,
                "allocator_reclaims": self.graph_coordinator.allocator_reclaims,
            }
        return batch_metrics, graph_stats

    def close(self) -> None:
        """Close all scorers and providers owned by this stage UDF."""
        if self._finalizer.alive:
            _close_owned(self._closers)
            self._finalizer.detach()
        else:
            _close_owned(self._closers)

    async def udf_for_rows(self, rows: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        """Run the program on ``rows``, packing compatible batches when offline batching is enabled."""
        if not self._can_use_multi_input_batching():
            for row in rows:
                yield self._run(row)
            return

        for output_row in self._run_batched_rows(rows):
            yield output_row

    def _run_batched_rows(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        from bionemo_ir.data.columns import SAMPLING_SEED_COLUMN
        from bionemo_ir.experimental.workflows.overrides import row_runtime_args
        from bionemo_ir.experimental.workflows.programs.common import assign_task
        from bionemo_ir.utils import is_device_fatal

        cfg = self.batching_config
        engine = self.engine
        assert engine is not None
        engine_runtime_args = dict(getattr(engine, "runtime_args", None) or self.engine_args.get("runtime_args") or {})

        # Describe each row and plan compatible VRAM-admitted batches in windows.
        all_specs = []
        output_by_idx: dict[int, dict[str, Any]] = {}
        for idx, row in enumerate(rows):
            record_id = str(row.get(self.RECORD_ID_IN_BATCH_COLUMN) or idx)
            try:
                merged_args = {**engine_runtime_args, **row_runtime_args(row)}
                spec = self._batch_adapter.describe_item(idx, record_id, row, merged_args)
            except Exception as error:
                trace = traceback.format_exc()
                logger.error("batch item description failed:\n%s", trace)
                record_ids = [row.get(self.RECORD_ID_IN_BATCH_COLUMN)]
                if is_device_fatal(error) or not self.should_continue_on_error:
                    raise ProgramStageError(record_ids, error) from error
                output_by_idx[idx] = {
                    INFERENCE_ERROR_COLUMN: _error_payload(error, tb=trace),
                    self.IDX_IN_BATCH_COLUMN: row[self.IDX_IN_BATCH_COLUMN],
                }
                if self.batch_metrics is not None:
                    self.batch_metrics.requests_failed += 1
                continue
            all_specs.append(spec)
        window = cfg.window_size
        for start in range(0, len(all_specs), window):
            chunk_specs = all_specs[start : start + window]
            graph_pool = self.graph_coordinator.estimated_resident_bytes() if self.graph_coordinator is not None else 0
            plans = self.batch_planner.plan_window(chunk_specs, graph_pool_bytes=graph_pool)

            def _run_batch(batch_items, active_plan):
                return engine.execute_batch(
                    batch_items,
                    self._batch_adapter,
                    target_tokens=active_plan.target_tokens,
                    target_atoms=active_plan.target_atoms,
                    **({"target_msa": active_plan.target_msa} if active_plan.target_msa is not None else {}),
                )

            all_plan_outcomes = self.batch_executor.execute_plans(
                plans,
                _run_batch,
                should_continue_on_error=self.should_continue_on_error,
            )
            for outcomes in all_plan_outcomes:
                for outcome in outcomes:
                    row = dict(outcome.item.row)
                    idx_in_batch = row[self.IDX_IN_BATCH_COLUMN]
                    if outcome.error is not None:
                        output_by_idx[outcome.item.index] = {
                            INFERENCE_ERROR_COLUMN: {"error_msg": outcome.error, "traceback": outcome.traceback},
                            self.IDX_IN_BATCH_COLUMN: idx_in_batch,
                        }
                        continue
                    try:
                        plan_rng = self.adapter.rng_plan(row, self.program, self.engine_args)
                        task = replace(self.adapter.to_task(row), provenance=self.adapter.run_provenance(row, plan_rng))
                        raw_seed = row.get(SAMPLING_SEED_COLUMN)
                        seed = int(raw_seed) if raw_seed is not None else None
                        candidates = engine.readout_output(row, outcome.output, seed=seed, what="final")
                        assigned = assign_task(candidates, task)
                        ranked = self.program._ranked(task, assigned, plan_rng)
                        result_set = replace(
                            ranked,
                            info={
                                **ranked.info,
                                "batch_size": outcome.batch_size,
                                "padding_overhead": outcome.padding_overhead,
                                "oom_retries": outcome.oom_retries,
                                "used_eager_fallback": outcome.used_eager_fallback,
                                "chunk_tier_used": outcome.chunk_tier_used,
                            },
                        )
                        packed = self.adapter.to_row(row, result_set, outcome.elapsed_s)
                    except Exception as error:
                        trace = traceback.format_exc()
                        logger.error("post-inference row packing failed:\n%s", trace)
                        record_ids = [row.get(self.RECORD_ID_IN_BATCH_COLUMN)]
                        if is_device_fatal(error) or not self.should_continue_on_error:
                            raise ProgramStageError(record_ids, error) from error
                        output_by_idx[outcome.item.index] = {
                            INFERENCE_ERROR_COLUMN: {
                                "error_msg": f"{type(error).__name__}: {error}",
                                "traceback": trace,
                            },
                            self.IDX_IN_BATCH_COLUMN: idx_in_batch,
                        }
                        continue
                    output_by_idx[outcome.item.index] = {
                        **packed,
                        INFERENCE_ERROR_COLUMN: {"error_msg": None, "traceback": None},
                        self.IDX_IN_BATCH_COLUMN: idx_in_batch,
                    }

        return [output_by_idx[i] for i in range(len(rows))]

    def _run(self, row: dict[str, Any]) -> dict[str, Any]:
        start = time.perf_counter()
        output: dict[str, Any] | None = None
        try:
            plan = self.adapter.rng_plan(row, self.program, self.engine_args)
            task = replace(self.adapter.to_task(row), provenance=self.adapter.run_provenance(row, plan))
            [result] = self.program.run([task], self.engines, self.scorers, plan)
            if result.error is None:
                output = self.adapter.to_row(row, result, time.perf_counter() - start)
        except Exception as error:
            import torch

            from bionemo_ir.utils import is_device_fatal

            trace = traceback.format_exc()
            logger.error("the program failed on a row:\n%s", trace)
            record_ids = [row.get(self.RECORD_ID_IN_BATCH_COLUMN)]
            # A sticky device error leaves the context unusable for every later row, and releasing
            # memory would raise it again and bury the original traceback.
            if is_device_fatal(error) or not self.should_continue_on_error:
                raise ProgramStageError(record_ids, error) from error
            gc.collect()
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
            return {
                INFERENCE_ERROR_COLUMN: _error_payload(error, tb=trace),
                self.IDX_IN_BATCH_COLUMN: row[self.IDX_IN_BATCH_COLUMN],
            }
        if result.error is not None:
            logger.error(f"the program returned an error on a row: {result.error}")
            record_ids = [row.get(self.RECORD_ID_IN_BATCH_COLUMN)]
            error_msg = str(result.error) or "program returned an error"
            if not self.should_continue_on_error:
                cause = RuntimeError(error_msg)
                raise ProgramStageError(record_ids, cause) from cause
            return {
                INFERENCE_ERROR_COLUMN: {"error_msg": error_msg, "traceback": None},
                self.IDX_IN_BATCH_COLUMN: row[self.IDX_IN_BATCH_COLUMN],
            }
        assert output is not None
        return {
            **output,
            INFERENCE_ERROR_COLUMN: _error_payload(),
            self.IDX_IN_BATCH_COLUMN: row[self.IDX_IN_BATCH_COLUMN],
        }


class ProgramStage(StatefulStage):
    """The model slot of a workflow processor: runs a program over named engines and scorers.

    The builder places this stage between ``prep_stages`` and ``post_stages`` so exactly one
    model slot exists by construction.
    """

    fn: type[StatefulStageUDF] = ProgramStageUDF
    update_row: bool = False

    @classmethod
    def create(
        cls,
        adapter: ProcessorAdapter,
        engine_args: Mapping[str, Any] | None,
        program: ProgramSpec,
        *,
        engines: Mapping[str, tuple[ProcessorAdapter, Mapping[str, Any]]] | None = None,
        scorers: Mapping[str, Any] | None = None,
        should_continue_on_error: bool = False,
        map_batches_kwargs: Mapping[str, Any] | None = None,
        compute_by_rows: bool = True,
        drop_keys: list[str] | None = None,
        batching: OfflineBatchConfig | None = None,
        batch_size: int | None = None,
    ) -> ProgramStage:
        """Return a program stage running ``program`` with the configured engines and scorers."""
        if not compute_by_rows:
            raise ValueError("ProgramStage requires compute_by_rows=True")
        ctor_kwargs: dict[str, Any] = {
            "adapter": adapter,
            "program": program,
            "should_continue_on_error": should_continue_on_error,
        }
        if engines is not None:
            ctor_kwargs["engines"] = {
                slot: (slot_adapter, dict(args)) for slot, (slot_adapter, args) in engines.items()
            }
        elif engine_args is not None:
            ctor_kwargs["engine_args"] = dict(engine_args)
        if scorers:
            ctor_kwargs["scorers"] = dict(scorers)
        if batching is not None:
            ctor_kwargs["batching"] = batching
        return cls(
            fn_constructor_kwargs=ctor_kwargs,
            map_batches_kwargs=dict(map_batches_kwargs or {}),
            batch_size=batch_size,
            compute_by_rows=compute_by_rows,
            drop_keys=drop_keys,
        )


# The collector stage: runs configured Collector plugins before adapter prep stages.

DEFAULT_COLLECTOR_BATCH_SIZE = 32


class CollectorStageConfig(StageConfigBase):
    """Execution settings for the workflow collector stage.

    Inherits Ray resource fields (``compute``, ``num_cpus``, ``memory``,
    ``runtime_env``, ``drop_keys``) from :class:`StageConfigBase`. Defaults
    ``batch_size`` to ``32`` so cross-row deduplication and concurrency remain
    active even when ``execution.batch_size == 1``.
    """

    enabled: bool = Field(default=True, description="Whether the collector stage runs when collectors are configured.")
    batch_size: int | None = Field(
        default=DEFAULT_COLLECTOR_BATCH_SIZE,
        description="Rows per collector batch (enables cross-row deduplication and concurrency).",
    )
    max_concurrency: int = Field(
        default=8,
        ge=1,
        description="Default maximum remote collector jobs in flight per worker.",
    )
    cache_dir: str | None = Field(
        default=None,
        description="Directory for the content-addressed disk cache; None disables disk caching.",
    )

    @field_validator("max_concurrency", mode="before")
    @classmethod
    def _reject_bool_max_concurrency(cls, value: Any) -> Any:
        return _reject_bool_number(value)

    @field_validator("batch_size")
    @classmethod
    def _positive_batch_size(cls, value: int | None) -> int | None:
        if value is not None and value < 1:
            raise ValueError(f"batch_size must be a positive integer, got {value}")
        return value

    @field_validator("compute_by_rows")
    @classmethod
    def _require_compute_by_rows(cls, value: bool) -> bool:
        if not value:
            raise ValueError("stages.collector does not support compute_by_rows=False")
        return value


@dataclass(frozen=True)
class _BoundCollector:
    collector: Collector
    max_concurrency: int
    limiter: ConcurrencyLimiter
    use_cache: bool
    uses_batch_fetch: bool


def _accepts_limiter(collector: Collector) -> bool:
    try:
        sig = inspect.signature(collector.afetch_batch)
    except (TypeError, ValueError):
        return False
    return any(
        param.kind is inspect.Parameter.VAR_KEYWORD
        or (
            param.name == "limiter"
            and param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        )
        for param in sig.parameters.values()
    )


def _copy_dict_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _copy_dict_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_copy_dict_value(v) for v in value]
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "O":
            return [_copy_dict_value(v) for v in value.tolist()]
        if value.dtype.kind in ("U", "S"):
            return value.tolist()
    return value


def _prepare_collector_record(raw: Any) -> Any:
    """Return a mutable copy for dict records (converting PyArrow arrays) without walking numeric arrays."""
    if isinstance(raw, dict):
        return _copy_dict_value(raw)
    return raw


def _error_payload(error: BaseException | None = None, *, tb: str | None = None) -> dict[str, str | None]:
    if error is None:
        return {"error_msg": None, "traceback": None}
    return {
        "error_msg": f"{type(error).__name__}: {error}",
        "traceback": "".join(traceback.format_exception(error)) if tb is None else tb,
    }


def _row_has_error(row: Mapping[str, Any]) -> bool:
    infer_err = row.get(INFERENCE_ERROR_COLUMN) or {}
    return infer_err.get("error_msg") is not None


class CollectorStageUDF(StatefulStageUDF):
    """Run an ordered sequence of :class:`Collector` plugins over rows.

    Collectors are constructed on the worker from serializable
    :class:`CollectorSpecBase` specs (after ``_PluginLoading`` imports
    ``WorkflowConfig.plugins``) or passed directly as live :class:`Collector`
    instances for local in-process testing.

    Features:
        - Ordered enrichment: collector ``k + 1`` inspects the record enriched by ``k``.
        - Cross-row deduplication and in-flight coalescing across rows and threads.
        - Codec-aware content-addressed caching with shape validation on reads.
        - Per-row error isolation without aborting healthy rows in the same batch.
        - Per-row streaming via :meth:`stream_rows` for :class:`PipelinedSerialProcessor`.
    """

    def __init__(
        self,
        *args: Any,
        collector_specs: Sequence[CollectorSpecBase] = (),
        collectors: Sequence[Collector] = (),
        max_concurrency: int = 8,
        cache_dir: str | Path | None = None,
        cache: CollectorCache | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if not self.compute_by_rows:
            raise ValueError("CollectorStageUDF requires compute_by_rows=True")
        if max_concurrency < 1:
            raise ValueError(f"max_concurrency must be positive, got {max_concurrency}")

        self.max_concurrency = max_concurrency
        resolved_cache: CollectorCache | None = (
            cache if cache is not None else (DiskCollectorCache(cache_dir) if cache_dir is not None else None)
        )
        if isinstance(resolved_cache, DiskCollectorCache) and not resolved_cache.enabled:
            resolved_cache = None
        self._cache: CollectorCache | None = resolved_cache
        self._shared = SharedStore()
        self._limiter = ConcurrencyLimiter(max_concurrency)
        self._context = CollectorContext(shared=self._shared, cache=self._cache, limiter=self._limiter)
        self._closers: list[Callable[[], None]] = []
        self._finalizer = weakref.finalize(self, _close_owned, self._closers)
        self._flight = SingleFlight()
        self._bound: list[_BoundCollector] = []

        self._closers.append(self._shared.clear)
        try:
            for spec in collector_specs:
                if not spec.enabled:
                    continue
                collector = spec.build()
                self._bind_collector(
                    collector,
                    max_concurrency=spec.max_concurrency,
                    use_cache=spec.cache,
                )
            for collector in collectors:
                self._bind_collector(
                    collector,
                    max_concurrency=None,
                    use_cache=True,
                )
            # Cover concurrent blocking fetches simultaneously while leaving headroom for disk cache I/O.
            non_batch = [entry for entry in self._bound if not entry.uses_batch_fetch]
            shared_workers = (
                self.max_concurrency
                if any(entry.limiter is self._limiter or entry.limiter.parent is self._limiter for entry in non_batch)
                else 0
            )
            override_workers = sum(
                entry.max_concurrency
                for entry in non_batch
                if entry.limiter is not self._limiter and entry.limiter.parent is not self._limiter
            )
            max_workers = max(shared_workers + override_workers, 1) + 4
            self._executor: ThreadPoolExecutor = ThreadPoolExecutor(
                max_workers=max_workers, thread_name_prefix="bioir-collect"
            )
            self._closers.append(self._executor.shutdown)
        except BaseException:
            self.close()
            raise

    def _bind_collector(self, collector: Collector, *, max_concurrency: int | None, use_cache: bool) -> None:
        uses_batch_fetch = type(collector).afetch_batch is not Collector.afetch_batch
        if uses_batch_fetch and not _accepts_limiter(collector):
            raise TypeError(
                f"{type(collector).__name__}.afetch_batch() must accept a 'limiter' keyword argument "
                "(or **kwargs) to enforce the worker-owned ConcurrencyLimiter across overlapping calls"
            )
        if max_concurrency is None or max_concurrency == self.max_concurrency:
            effective_max = self.max_concurrency
            limiter = self._limiter
            context = self._context
        elif max_concurrency < self.max_concurrency:
            effective_max = max_concurrency
            limiter = ConcurrencyLimiter(max_concurrency, parent=self._limiter)
            context = CollectorContext(shared=self._shared, cache=self._cache, limiter=limiter)
        else:
            effective_max = max_concurrency
            limiter = ConcurrencyLimiter(max_concurrency)
            context = CollectorContext(shared=self._shared, cache=self._cache, limiter=limiter)

        collector.setup(context)
        collector._concurrency_limiter = limiter

        def _teardown_collector(c: Collector = collector) -> None:
            try:
                c.teardown()
            finally:
                c._concurrency_limiter = None

        self._closers.append(_teardown_collector)
        self._bound.append(
            _BoundCollector(
                collector=collector,
                max_concurrency=effective_max,
                limiter=limiter,
                use_cache=use_cache,
                uses_batch_fetch=uses_batch_fetch,
            )
        )

    def close(self) -> None:
        """Tear down all owned collectors, worker pool, and shared state."""
        self._finalizer.detach()
        _close_owned(self._closers)

    async def _in_pool[T](self, fn: Callable[..., T], *args: Any) -> T:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, fn, *args)

    async def _resolve_cache_identity(self, entry: _BoundCollector) -> Mapping[str, Any] | None | Exception:
        if not entry.use_cache or self._cache is None:
            return None
        try:
            return await self._in_pool(entry.collector.cache_identity)
        except Exception as exc:  # noqa: BLE001 — e.g. setup/config error inside cache_identity()
            return exc

    @staticmethod
    def _cache_get(cache: CollectorCache, entry: _BoundCollector, job: CollectJob, key: str) -> tuple[bool, Any]:
        try:
            codec = entry.collector.cache_codec(job)
            raw = cache.get(key, extension=codec.extension)
        except Exception as exc:  # noqa: BLE001 — cache read failure counts as a miss
            logger.warning(
                "Could not read collector cache entry for %s/%s: %s: %s",
                entry.collector.name,
                job.kind,
                type(exc).__name__,
                exc,
            )
            return False, None
        if raw is None:
            return False, None
        try:
            decoded = codec.decode(raw)
            valid = entry.collector.is_valid_cached(job, decoded)
        except Exception as exc:  # noqa: BLE001 — corrupt cache entry counts as a miss
            logger.warning(
                "Ignoring unreadable cached %s/%s result: %s: %s",
                entry.collector.name,
                job.kind,
                type(exc).__name__,
                exc,
            )
            return False, None
        if not valid:
            logger.warning("Ignoring cached %s/%s result with unexpected shape", entry.collector.name, job.kind)
            return False, None
        return True, decoded

    @staticmethod
    def _cache_put(cache: CollectorCache, entry: _BoundCollector, job: CollectJob, key: str, value: Any) -> None:
        try:
            codec = entry.collector.cache_codec(job)
            encoded = codec.encode(value)
            cache.put(key, encoded, extension=codec.extension)
        except Exception as exc:  # noqa: BLE001 — cache write failure must not fail a good fetch
            logger.warning(
                "Could not write collector cache entry for %s/%s: %s: %s",
                entry.collector.name,
                job.kind,
                type(exc).__name__,
                exc,
            )

    @classmethod
    def _check_cache_sync(
        cls,
        cache: CollectorCache,
        entry: _BoundCollector,
        identity: Mapping[str, Any],
        job: CollectJob,
    ) -> tuple[str, bool, Any]:
        key = job_cache_key(entry.collector.name, identity, job)
        hit, value = cls._cache_get(cache, entry, job, key)
        return key, hit, value

    async def _run_single_job(
        self,
        c_idx: int,
        entry: _BoundCollector,
        job: CollectJob,
        stats: dict[str, int],
        identity: Mapping[str, Any] | None,
    ) -> Any | Exception:
        cache = self._cache
        key: str | None = None
        try:
            if cache is not None and identity is not None:
                # Check disk cache before acquiring the remote limiter so cached rows never stall behind slow fetches.
                key, hit, value = await self._in_pool(self._check_cache_sync, cache, entry, identity, job)
                if hit:
                    stats["cache_hits"] += 1
                    return value
            async with entry.limiter:
                coalesced, value = await self._in_pool(
                    self._flight.do, (c_idx, job), lambda: entry.collector.fetch(job)
                )
        except Exception as exc:  # noqa: BLE001 — apply() handles per-request fallback
            return exc
        if coalesced:
            stats["coalesced"] += 1
        else:
            stats["fetched"] += 1
            if cache is not None and key is not None:
                await self._in_pool(self._cache_put, cache, entry, job, key, value)
        return value

    async def _run_batch_collector(
        self,
        c_idx: int,
        entry: _BoundCollector,
        unique_jobs: list[CollectJob],
        stats: dict[str, int],
    ) -> dict[CollectJob, Any | Exception]:
        if not unique_jobs:
            return {}
        identity = await self._resolve_cache_identity(entry)
        if isinstance(identity, Exception):
            return dict.fromkeys(unique_jobs, identity)

        if not entry.uses_batch_fetch:
            values = await asyncio.gather(
                *(self._run_single_job(c_idx, entry, job, stats, identity) for job in unique_jobs)
            )
            return dict(zip(unique_jobs, values, strict=True))

        resolved: dict[CollectJob, Any | Exception] = {}
        missed: list[CollectJob] = []
        cache_keys: dict[CollectJob, str] = {}
        cache = self._cache

        if cache is not None and identity is not None:
            keyed_jobs: list[tuple[CollectJob, str]] = []
            for job in unique_jobs:
                try:
                    key = job_cache_key(entry.collector.name, identity, job)
                except Exception as exc:  # noqa: BLE001
                    resolved[job] = exc
                    continue
                cache_keys[job] = key
                keyed_jobs.append((job, key))
            if keyed_jobs:
                lookups = await asyncio.gather(
                    *(self._in_pool(self._cache_get, cache, entry, job, key) for job, key in keyed_jobs)
                )
                for (job, _), (hit, value) in zip(keyed_jobs, lookups, strict=True):
                    if hit:
                        stats["cache_hits"] += 1
                        resolved[job] = value
                    else:
                        missed.append(job)
        else:
            missed = list(unique_jobs)

        if missed:
            try:
                fetched = await entry.collector.afetch_batch(
                    missed, max_concurrency=entry.max_concurrency, limiter=entry.limiter
                )
            except Exception as exc:  # noqa: BLE001 — propagate failure to every affected row
                for job in missed:
                    resolved[job] = exc
            else:
                writes: list[tuple[CollectJob, str, Any]] = []
                for job in missed:
                    if job not in fetched:
                        resolved[job] = RuntimeError(
                            f"collector {entry.collector.name!r} returned no result for job {job!r}"
                        )
                        continue
                    value = fetched[job]
                    resolved[job] = value
                    if not isinstance(value, Exception):
                        stats["fetched"] += 1
                        key = cache_keys.get(job)
                        if cache is not None and key is not None:
                            writes.append((job, key, value))
                if cache is not None and writes:
                    await asyncio.gather(
                        *(self._in_pool(self._cache_put, cache, entry, job, key, val) for job, key, val in writes)
                    )
        return resolved

    @staticmethod
    def _new_stats() -> dict[str, int]:
        return {"fetched": 0, "cache_hits": 0, "deduplicated": 0, "coalesced": 0}

    def _log_stats(self, verb: str, count: int, elapsed: float, stats: Mapping[str, int]) -> None:
        if self._bound:
            logger.info(
                "%s %d request(s) in %.2fs: %d fetched, %d cached, %d deduplicated, %d coalesced",
                verb,
                count,
                elapsed,
                stats["fetched"],
                stats["cache_hits"],
                stats["deduplicated"],
                stats["coalesced"],
            )

    async def _run_collector_over_rows(
        self,
        c_idx: int,
        indices: Iterable[int],
        records: dict[int, Any],
        errors: dict[int, BaseException],
        stats: dict[str, int],
    ) -> None:
        entry = self._bound[c_idx]
        plans: dict[int, list[CollectJob]] = {}
        for idx in indices:
            if idx in errors:
                continue
            try:
                plans[idx] = list(dict.fromkeys(entry.collector.plan(records[idx])))
            except Exception as exc:  # noqa: BLE001 — isolate bad rows
                errors[idx] = exc
        planned = [job for jobs in plans.values() for job in jobs]
        unique = list(dict.fromkeys(planned))
        stats["deduplicated"] += len(planned) - len(unique)
        results = await self._run_batch_collector(c_idx, entry, unique, stats) if unique else {}
        for idx, jobs in plans.items():
            try:
                records[idx] = entry.collector.apply(records[idx], {job: results[job] for job in jobs})
            except Exception as exc:  # noqa: BLE001 — isolate bad rows
                errors[idx] = exc

    def _finish_row(
        self,
        row: dict[str, Any],
        record: Any,
        error: BaseException | None,
        elapsed: float,
        *,
        idx_in_batch: int | None = None,
    ) -> dict[str, Any]:
        timing = dict(row.get(STAGE_TIMING_COLUMN) or {})
        timing[self.__class__.__name__] = elapsed
        result: dict[str, Any] = {INFERENCE_ERROR_COLUMN: _error_payload(error), STAGE_TIMING_COLUMN: timing}
        if error is None:
            result["record"] = record
        if idx_in_batch is not None:
            result[self.IDX_IN_BATCH_COLUMN] = idx_in_batch
        return result

    async def udf_for_rows(self, rows: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        """Enrich a batch of rows across all configured collectors in order."""
        batch_start = time.perf_counter()
        records: dict[int, Any] = {}
        errors: dict[int, BaseException] = {}
        row_starts: dict[int, float] = {}
        stats = self._new_stats()

        for row in rows:
            idx = row[self.IDX_IN_BATCH_COLUMN]
            row_starts[idx] = time.perf_counter()
            records[idx] = _prepare_collector_record(row["record"])

        indices = list(records)
        for c_idx in range(len(self._bound)):
            await self._run_collector_over_rows(c_idx, indices, records, errors, stats)

        self._log_stats("Collected", len(rows), time.perf_counter() - batch_start, stats)
        for row in rows:
            idx = row[self.IDX_IN_BATCH_COLUMN]
            yield self._finish_row(
                row,
                records[idx],
                errors.get(idx),
                time.perf_counter() - row_starts[idx],
                idx_in_batch=idx,
            )

    async def stream_rows(
        self,
        rows: list[dict[str, Any]],
        on_row_ready: Callable[[int, dict[str, Any]], None],
    ) -> None:
        """Collect a window of rows concurrently and invoke ``on_row_ready`` as each row finishes.

        Used by :class:`~bionemo_ir.experimental.workflows.processor.pipelined.PipelinedSerialProcessor`
        so cross-row deduplication and bounded concurrency run across the window while
        completed rows stream immediately into downstream CPU/GPU stages.
        """
        if not rows:
            return

        window_start = time.perf_counter()
        stats = self._new_stats()
        self.validate_rows_input(rows)

        records: dict[int, Any] = {}
        errors: dict[int, BaseException] = {}
        row_starts: dict[int, float] = {}
        active_indices: list[int] = []

        for pos, row in enumerate(rows):
            row_starts[pos] = time.perf_counter()
            if _row_has_error(row):
                on_row_ready(pos, self._format_output_rows([dict(row)]))
                continue
            records[pos] = _prepare_collector_record(row["record"])
            active_indices.append(pos)

        if not active_indices:
            return

        # Any collector overriding afetch_batch needs the whole active window together.
        last_bulk = max((i for i, entry in enumerate(self._bound) if entry.uses_batch_fetch), default=-1)
        for c_idx in range(last_bulk + 1):
            await self._run_collector_over_rows(c_idx, active_indices, records, errors, stats)

        stream_start_idx = last_bulk + 1
        identity_tasks: dict[int, asyncio.Task[Mapping[str, Any] | None | Exception]] = {}
        inflight: dict[tuple[int, CollectJob], asyncio.Task[Any | Exception]] = {}

        async def _run_stream_job(c_idx: int, entry: _BoundCollector, job: CollectJob) -> Any | Exception:
            id_task = identity_tasks.get(c_idx)
            if id_task is None:
                id_task = asyncio.create_task(self._resolve_cache_identity(entry))
                identity_tasks[c_idx] = id_task
            identity = await id_task
            if isinstance(identity, Exception):
                return identity
            return await self._run_single_job(c_idx, entry, job, stats, identity)

        def _get_or_spawn(c_idx: int, job: CollectJob) -> asyncio.Task[Any | Exception]:
            key = (c_idx, job)
            task = inflight.get(key)
            if task is not None:
                stats["deduplicated"] += 1
                return task
            task = asyncio.create_task(_run_stream_job(c_idx, self._bound[c_idx], job))
            inflight[key] = task
            return task

        async def _drive_row(pos: int) -> None:
            for c_idx in range(stream_start_idx, len(self._bound)):
                if pos in errors:
                    break
                entry = self._bound[c_idx]
                try:
                    jobs = list(dict.fromkeys(entry.collector.plan(records[pos])))
                except Exception as exc:  # noqa: BLE001 — isolate bad rows
                    errors[pos] = exc
                    break
                if jobs:
                    values = await asyncio.gather(*(_get_or_spawn(c_idx, job) for job in jobs))
                    job_results = dict(zip(jobs, values, strict=True))
                else:
                    job_results = {}
                try:
                    records[pos] = entry.collector.apply(records[pos], job_results)
                except Exception as exc:  # noqa: BLE001 — isolate bad rows
                    errors[pos] = exc
                    break
            row = rows[pos]
            record = records.pop(pos, None)
            update = self._finish_row(row, record, errors.get(pos), time.perf_counter() - row_starts[pos])
            on_row_ready(pos, self._format_output_rows([{**row, **update}]))

        await asyncio.gather(*(_drive_row(pos) for pos in active_indices))
        self._log_stats("Stream-collected", len(active_indices), time.perf_counter() - window_start, stats)


class CollectorStage(StatefulStage):
    """Pipeline stage that runs configured :class:`Collector` plugins before ``prep_stages``."""

    fn: type[StatefulStageUDF] = CollectorStageUDF
    batched_input: bool = True

    def get_required_input_keys(self) -> dict[str, str]:
        return {"record": "Raw workflow request record to enrich before adapter prep stages."}

    @classmethod
    def create(
        cls,
        collector_specs: Sequence[CollectorSpecBase],
        *,
        stage_cfg: CollectorStageConfig,
        map_batches_kwargs: Mapping[str, Any] | None = None,
    ) -> CollectorStage:
        """Construct a :class:`CollectorStage` from validated specs and stage settings."""
        ctor_kwargs: dict[str, Any] = {
            "collector_specs": tuple(collector_specs),
            "max_concurrency": stage_cfg.max_concurrency,
            "cache_dir": stage_cfg.cache_dir,
        }
        return cls(
            fn_constructor_kwargs=ctor_kwargs,
            map_batches_kwargs=dict(map_batches_kwargs or {}),
            batch_size=stage_cfg.batch_size,
            compute_by_rows=True,
            drop_keys=stage_cfg.drop_keys,
            update_row=True,
        )
