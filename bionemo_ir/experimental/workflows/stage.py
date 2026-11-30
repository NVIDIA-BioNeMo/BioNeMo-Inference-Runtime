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

import gc
import importlib
import math
import pickle
import time
import traceback
import weakref
from abc import ABCMeta
from collections.abc import AsyncIterator, Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from enum import Enum
from typing import TYPE_CHECKING, Any

import torch
from pydantic import BaseModel, ConfigDict, Field, field_validator

from bionemo_ir._extras import pipeline_extra
from bionemo_ir.data.columns import (
    INFERENCE_ERROR_COLUMN,
    OVERRIDE_COLUMNS,
    RESULT_COLUMNS,
    STAGE_TIMING_COLUMN,
)
from bionemo_ir.experimental.workflows.contracts import DEFAULT_ENGINE_NAME, Engine, Scorer, check_capabilities
from bionemo_ir.logger import logger
from bionemo_ir.utils import is_device_fatal

if TYPE_CHECKING:
    from bionemo_ir.experimental.workflows.adapter import ProcessorAdapter
    from bionemo_ir.experimental.workflows.programs.specs import ProgramSpec

with pipeline_extra():
    import pyarrow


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
        if isinstance(batch, pyarrow.lib.Table) and batch.num_rows == 0:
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
                infer_err = row.get(INFERENCE_ERROR_COLUMN) or {}
                if infer_err.get("error_msg") is not None:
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

            if self.pack_output:
                yield self._pack_rows_to_output(rows)
            else:
                yield self._flatten_rows_to_output(rows)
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

    def validate_rows_input(self, inputs: list[dict[str, Any]]):
        """Validate the inputs to make sure the required keys are present.

        Args:
            inputs: The inputs.

        Raises:
            ValueError: If the required keys are not found.
        """
        for inp in inputs:
            infer_err = inp.get(INFERENCE_ERROR_COLUMN) or {}
            if infer_err.get("error_msg") is not None:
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
                result[INFERENCE_ERROR_COLUMN] = {"error_msg": None, "traceback": None}
            except Exception as e:
                result = self.on_row_error(row, e)
                result[INFERENCE_ERROR_COLUMN] = {
                    "error_msg": f"{type(e).__name__}: {str(e)}",
                    "traceback": traceback.format_exc(),
                }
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
        batch_size_in_kwargs = kwargs.get("batch_size", batch_size)
        if batch_size_in_kwargs != batch_size:
            logger.warning(
                "batch_size is set to %d in map_batches_kwargs, but it will be "
                "overridden by the batch size configured by the processor %d.",
                batch_size_in_kwargs,
                batch_size,
            )
        kwargs["batch_size"] = batch_size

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
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """Close all scorers and providers owned by this stage UDF."""
        if self._finalizer.alive:
            _close_owned(self._closers)
            self._finalizer.detach()
        else:
            _close_owned(self._closers)

    async def udf_for_rows(self, rows: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        """Run the program on each row in turn and yield the rows the next stage reads."""
        for row in rows:
            yield self._run(row)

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
                INFERENCE_ERROR_COLUMN: {"error_msg": f"{type(error).__name__}: {error}", "traceback": trace},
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
            INFERENCE_ERROR_COLUMN: {"error_msg": None, "traceback": None},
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
        return cls(
            fn_constructor_kwargs=ctor_kwargs,
            map_batches_kwargs=dict(map_batches_kwargs or {}),
            compute_by_rows=compute_by_rows,
            drop_keys=drop_keys,
        )
