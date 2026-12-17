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
"""Workflow-owned GPU replicas for fixed-size Ray Data program stages."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ray.actor import ActorHandle
    from ray.data import Dataset

    from bionemo_ir.experimental.workflows.stage import StatefulStageUDF


_WORKER_OPTIONS = {"num_gpus", "num_cpus", "memory", "accelerator_type", "runtime_env", "max_concurrency"}
_SUPPORTED_OPTIONS = _WORKER_OPTIONS | {"compute", "batch_size", "zero_copy_batch", "fn_constructor_kwargs"}


class _ProgramWorker:
    """Own one program and its engines until the workflow closes."""

    def __init__(self, fn: type[StatefulStageUDF], kwargs: dict[str, Any]) -> None:
        self._udf = fn(**kwargs)

    async def run(self, batch: dict[str, Any]) -> list[dict[str, Any]]:
        return [chunk async for chunk in self._udf(batch)]

    def close(self) -> None:
        self._udf.close()


class _Dispatch:
    """Pass Ray Data batches to available replicas without blocking the event loop."""

    def __init__(self, workers: list[ActorHandle]) -> None:
        self._available: asyncio.Queue[ActorHandle] = asyncio.Queue()
        for worker in workers:
            self._available.put_nowait(worker)

    async def __call__(self, batch: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        worker = await self._available.get()
        try:
            chunks = await worker.run.remote(batch)
        finally:
            self._available.put_nowait(worker)
        for chunk in chunks:
            yield chunk


class ProgramPool:
    """Keep fixed GPU actors across datasets. Ray Data still owns the CPU stages."""

    def __init__(self) -> None:
        self._workers: list[ActorHandle] = []

    @staticmethod
    def supports(kwargs: dict[str, Any]) -> bool:
        """Leave autoscaling, CPU work and custom scheduling options to Ray Data."""
        from ray.data import ActorPoolStrategy

        compute = kwargs.get("compute")
        return (
            kwargs.keys() <= _SUPPORTED_OPTIONS
            and kwargs.get("num_gpus", 0) > 0
            and isinstance(compute, ActorPoolStrategy)
            and compute.min_size == compute.max_size
            and compute.max_tasks_in_flight_per_actor is None
        )

    def map_batches(self, dataset: Dataset, fn: type[StatefulStageUDF], kwargs: dict[str, Any]) -> Dataset:
        from ray import remote
        from ray.data import ActorPoolStrategy

        # ActorPoolStrategy normally stops its actors at the end of each dataset.
        # Only the dispatcher is dataset-local. The workflow retains every model.
        if not self._workers:
            options = {key: kwargs[key] for key in _WORKER_OPTIONS if key in kwargs}
            worker = remote(_ProgramWorker).options(**options)
            try:
                for _ in range(kwargs["compute"].min_size):
                    self._workers.append(worker.remote(fn, kwargs["fn_constructor_kwargs"]))
            except BaseException:
                self._stop()
                raise

        concurrency = len(self._workers) * kwargs.get("max_concurrency", 1)
        return dataset.map_batches(
            _Dispatch,
            fn_constructor_kwargs={"workers": self._workers.copy()},
            compute=ActorPoolStrategy(size=1, max_tasks_in_flight_per_actor=concurrency),
            max_concurrency=concurrency,
            num_cpus=0,
            batch_size=kwargs["batch_size"],
            zero_copy_batch=kwargs.get("zero_copy_batch", True),
        )

    def _stop(self) -> None:
        import ray

        workers, self._workers = self._workers, []
        if ray.is_initialized():
            for worker in workers:
                ray.kill(worker, no_restart=True)

    def close(self) -> None:
        """Run the stage cleanup hooks and release GPU reservations, including on error."""
        if not self._workers:
            return
        import ray

        try:
            if ray.is_initialized():
                ray.get([worker.close.remote() for worker in self._workers], timeout=30)
        finally:
            self._stop()
