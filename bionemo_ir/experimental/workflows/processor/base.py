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

"""Core executor config and base processors: serial in-process and Ray Data."""

from __future__ import annotations

import asyncio
import contextvars
from collections import OrderedDict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from bionemo_ir._extras import pipeline_extra
from bionemo_ir.experimental.workflows.processor._ray_pool import ProgramPool
from bionemo_ir.experimental.workflows.stage import ProgramStageUDF, StatefulStage, StatefulStageUDF

if TYPE_CHECKING:
    from ray.data import Dataset


def _run_async(coro: Any) -> Any:
    """Execute ``coro`` to completion, offloading to a thread when an event loop is already running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        running = False
    else:
        running = True
    if not running:
        return asyncio.run(coro)
    context = contextvars.copy_context()
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(context.run, asyncio.run, coro).result()


class ProcessorConfig(BaseModel):
    """The executor configuration shared by serial and Ray processors."""

    batch_size: int = Field(
        default=1,
        ge=1,
        description="Rows per batch handed to each stage.",
    )
    prefetch_workers: int = Field(
        default=1, ge=1, description="CPU preparation workers. Multiple workers run in separate processes."
    )
    max_prefetch_host_bytes: int | None = Field(
        default=None, ge=1, description="Maximum queued prepared array bytes. A larger request queues alone."
    )
    pin_memory: bool = Field(default=False, description="Stage prepared IPC buffers in pinned host memory for CUDA.")
    accelerator_type: str | None = Field(
        default=None,
        description="The accelerator type used by the engine stage in a processor.",
    )
    concurrency: int | tuple[int, int] = Field(
        default=1,
        description="The number of workers for data parallelism, or a (min, max) autoscaling range.",
    )
    model_source: str | None = Field(
        default=None,
        description="Optional registered model name (used by model-backed tasks such as folding).",
    )
    runtime_env: dict[str, Any] | None = Field(
        default=None,
        description="The runtime environment to use for Ray processing.",
    )
    max_pending_requests: int | None = Field(
        default=None,
        description="The maximum number of pending requests.",
    )
    max_concurrent_batches: int = Field(
        default=8,
        ge=1,
        description="The maximum number of concurrent batches in the Ray engine stage.",
    )
    should_continue_on_error: bool = Field(
        default=False,
        description="If True, report failed rows on '__inference_error__' instead of raising.",
    )
    executor_backend: Literal["ray"] | None = Field(
        default=None,
        description="Execution backend. None = in-process serial; 'ray' = distributed Ray Data.",
    )

    @field_validator(
        "batch_size", "max_concurrent_batches", "prefetch_workers", "max_prefetch_host_bytes", mode="before"
    )
    @classmethod
    def _reject_bool_int(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("expected a positive integer, got bool")
        return value

    @field_validator("concurrency", mode="before")
    @classmethod
    def _reject_bool_concurrency(cls, concurrency: Any) -> Any:
        if isinstance(concurrency, bool) or (
            isinstance(concurrency, tuple | list) and any(isinstance(c, bool) for c in concurrency)
        ):
            raise ValueError("concurrency must be a positive int or 2-tuple of positive ints, got bool")
        return concurrency

    @field_validator("concurrency")
    def validate_concurrency(cls, concurrency: int | tuple[int, int]) -> int | tuple[int, int]:
        def require(condition: bool, message: str) -> None:
            if not condition:
                raise ValueError(message)

        if isinstance(concurrency, int):
            require(
                concurrency > 0,
                f"A positive integer for `concurrency` is expected! Got: `{concurrency}`.",
            )
        elif isinstance(concurrency, tuple):
            require(
                all(c > 0 for c in concurrency),
                f"`concurrency` tuple items must be positive integers! Got: `{concurrency}`.",
            )
            min_concurrency, max_concurrency = concurrency
            require(
                min_concurrency <= max_concurrency,
                f"min > max in the concurrency tuple `{concurrency}`!",
            )
        return concurrency

    def get_concurrency(self, autoscaling_enabled: bool = True) -> tuple[int, int]:
        """Return a normalized ``(min, max)`` worker range from ``self.concurrency``."""
        if isinstance(self.concurrency, int):
            if autoscaling_enabled:
                return 1, self.concurrency
            return self.concurrency, self.concurrency
        return self.concurrency

    model_config = ConfigDict(extra="forbid", validate_assignment=True, arbitrary_types_allowed=True)


class _ProcessorBase:
    """Shared bookkeeping for both serial and Ray processors."""

    def __init__(self, config: ProcessorConfig, stages: list[StatefulStage]):
        self.config = config
        self.stages: OrderedDict[str, StatefulStage] = OrderedDict()
        for stage in stages:
            self._append_stage(stage)

    def _append_stage(self, stage: StatefulStage) -> None:
        stage_name = type(stage).__name__
        if stage_name in self.stages:
            num_same_type_stage = sum(1 for s in self.stages.values() if type(s) is type(stage))
            stage_name = f"{stage_name}_{num_same_type_stage}"
        self.stages[stage_name] = stage

    @staticmethod
    def _validate_input_keys(keys: Iterable[str]) -> None:
        if StatefulStageUDF.DATA_COLUMN in keys:
            raise ValueError(f"Input column {StatefulStageUDF.DATA_COLUMN} is reserved.")

    def list_stage_names(self) -> list[str]:
        return list(self.stages.keys())

    def get_stage_by_name(self, name: str) -> StatefulStage:
        if name in self.stages:
            return self.stages[name]
        raise ValueError(f"Stage {name} not found")

    def close(self) -> None:
        """Release any resources owned by this processor."""


class Processor(_ProcessorBase):
    """Ray-based distributed processor."""

    def __init__(self, config: ProcessorConfig, stages: list[StatefulStage]):
        with pipeline_extra():
            from ray.data import DataContext

        super().__init__(config, stages)

        self._program_pool = ProgramPool()
        data_context = DataContext.get_current()
        data_context.wait_for_min_actors_s = 600
        data_context._enable_actor_pool_on_exit_hook = True

    def program_replica_count(self) -> int:
        """Return the configured Ray actor replica count for ``ProgramStage`` (defaults to 1)."""
        stage = self.stages.get("ProgramStage")
        if stage is None:
            return 1
        kwargs = stage.map_batches_kwargs or {}
        for key in ("compute", "concurrency"):
            val = kwargs.get(key)
            if val is None:
                continue
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                return val
            if isinstance(val, tuple) and val:
                nums = [v for v in val if isinstance(v, int) and not isinstance(v, bool) and v > 0]
                if nums:
                    return max(nums)
            max_sz = getattr(val, "max_size", None)
            min_sz = getattr(val, "min_size", None)
            if isinstance(max_sz, int) and max_sz > 0:
                return max_sz
            if isinstance(min_sz, int) and min_sz > 0:
                return min_sz
        return 1

    def __call__(
        self,
        dataset: Dataset,
        *,
        stage_batch_overrides: dict[str, int] | None = None,
    ) -> Dataset:
        self._validate_input_keys(dataset.columns())
        for stage_name, stage in self.stages.items():
            kwargs = stage.get_dataset_map_batches_kwargs(batch_size=self.config.batch_size)
            if stage_batch_overrides and stage_name in stage_batch_overrides:
                kwargs["batch_size"] = int(stage_batch_overrides[stage_name])
            if stage.fn is ProgramStageUDF and self._program_pool.supports(kwargs):
                dataset = self._program_pool.map_batches(dataset, stage.fn, kwargs)
            else:
                dataset = dataset.map_batches(stage.fn, **kwargs)
        return dataset

    def close(self) -> None:
        """Release GPU replicas owned by this processor."""
        self._program_pool.close()


def build_stage_udf(stage: StatefulStage) -> StatefulStageUDF:
    """Instantiate a stage UDF for in-process execution."""
    ctor_kwargs = stage.fn_constructor_kwargs.copy()
    ctor_kwargs["compute_by_rows"] = stage.compute_by_rows
    ctor_kwargs["drop_keys"] = stage.drop_keys
    ctor_kwargs["expected_input_keys"] = list(stage.get_required_input_keys().keys())
    ctor_kwargs["update_row"] = stage.update_row
    udf = stage.fn(**ctor_kwargs)
    # Rows stay in this process, so the next stage takes ownership without a pickle copy.
    udf.pickle_packed_rows = False
    return udf


class SerialProcessor(_ProcessorBase):
    """In-process serial processor — no Ray dependency."""

    def __init__(self, config: ProcessorConfig, stages: list[StatefulStage]):
        super().__init__(config, stages)
        self._udf_instances: OrderedDict[str, StatefulStageUDF] = OrderedDict()

    def _get_or_create_udf(self, name: str, stage: StatefulStage) -> StatefulStageUDF:
        if name not in self._udf_instances:
            self._udf_instances[name] = build_stage_udf(stage)
        return self._udf_instances[name]

    def get_stage_udf(self, name: str) -> StatefulStageUDF:
        """Create or return a serial stage's live execution object."""
        return self._get_or_create_udf(name, self.get_stage_by_name(name))

    def get_existing_stage_udf(self, name: str) -> StatefulStageUDF | None:
        """Return an already-instantiated serial stage UDF without creating it."""
        return self._udf_instances.get(name)

    def close(self) -> None:
        """Close all instantiated stage UDFs and clear cached instances."""
        udfs = list(self._udf_instances.values())
        self._udf_instances.clear()
        errors: list[BaseException] = []
        for udf in reversed(udfs):
            try:
                udf.close()
            except BaseException as exc:
                errors.append(exc)
        if errors:
            raise errors[0]

    def __enter__(self) -> SerialProcessor:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def __call__(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Run all stages serially on the given records."""
        self._validate_input_keys(key for record in records for key in record)
        batch: dict[str, Any] = self._rows_to_columnar(records)

        for name, stage in self.stages.items():
            udf = self._get_or_create_udf(name, stage)
            batch = _run_async(self._run_udf(udf, batch))

        return self._columnar_to_rows(batch)

    @staticmethod
    async def _run_udf(udf, batch: dict[str, Any]) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        async for chunk in udf(batch):
            for k, v in chunk.items():
                if k in merged:
                    if isinstance(merged[k], list) and isinstance(v, list):
                        merged[k].extend(v)
                    else:
                        merged[k] = v
                else:
                    merged[k] = v
        return merged

    @staticmethod
    def _rows_to_columnar(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {}
        all_keys: set = set()
        for row in rows:
            all_keys.update(row.keys())
        return {k: [row.get(k) for row in rows] for k in all_keys}

    @staticmethod
    def _columnar_to_rows(batch: dict[str, Any]) -> list[dict[str, Any]]:
        if not batch:
            return []
        first_col = next(iter(batch.values()))
        n = len(first_col) if isinstance(first_col, list) else 1
        rows: list[dict[str, Any]] = [{} for _ in range(n)]
        for k, vals in batch.items():
            if not isinstance(vals, list):
                vals = [vals]
            for i, v in enumerate(vals):
                rows[i][k] = v
        return rows
