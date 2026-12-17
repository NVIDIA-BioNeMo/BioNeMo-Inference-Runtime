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
"""Workflow lifetime and resource ownership of Ray GPU replicas."""

from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from bionemo_ir.experimental.workflows.processor._ray_pool import _Dispatch
from bionemo_ir.experimental.workflows.processor.base import Processor, ProcessorConfig
from bionemo_ir.experimental.workflows.stage import ProgramStage, ProgramStageUDF


@pytest.fixture
def ray(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Replace the scheduler only. Exercise the processor's actual dataset wiring."""
    api = Mock()
    api.is_initialized.return_value = True
    api.data.ActorPoolStrategy = SimpleNamespace
    monkeypatch.setitem(sys.modules, "ray", api)
    monkeypatch.setitem(sys.modules, "ray.data", api.data)
    return api


def _processor(gpus: int = 1, min_size: int = 2) -> Processor:
    stage = ProgramStage(
        fn_constructor_kwargs={"plugins": ("my_plugin",)},
        map_batches_kwargs={
            "compute": SimpleNamespace(min_size=min_size, max_size=2, max_tasks_in_flight_per_actor=None),
            "num_gpus": gpus,
            "num_cpus": 2,
            "accelerator_type": "H200",
            "runtime_env": {"env_vars": {"MODE": "test"}},
            "memory": 1234,
            "max_concurrency": 3,
        },
    )
    return Processor(ProcessorConfig(executor_backend="ray"), [stage])


def _dataset() -> Mock:
    dataset = Mock()
    dataset.columns.return_value = ["record"]
    return dataset


def test_fixed_gpu_replicas_survive_datasets_and_close_once(ray: Mock) -> None:
    workers = [Mock(), Mock()]
    factory = ray.remote.return_value.options.return_value
    factory.remote.side_effect = workers
    processor = _processor()
    ray.remote.assert_not_called()
    for size in (12, 3):
        dataset = _dataset()
        processor(dataset, stage_batch_overrides={"ProgramStage": size})
        assert dataset.map_batches.call_args.args == (_Dispatch,)
        kwargs = dataset.map_batches.call_args.kwargs
        assert kwargs["batch_size"] == size
        assert kwargs["fn_constructor_kwargs"]["workers"] == workers
        assert "num_gpus" not in kwargs
    ray.remote.return_value.options.assert_called_once_with(
        num_gpus=1,
        num_cpus=2,
        accelerator_type="H200",
        memory=1234,
        runtime_env={"env_vars": {"MODE": "test"}},
        max_concurrency=3,
    )
    assert factory.remote.call_count == 2
    assert factory.remote.call_args.args[1]["plugins"] == ("my_plugin",)
    processor.close()
    processor.close()
    for worker in workers:
        worker.close.remote.assert_called_once_with()
    assert ray.kill.call_args_list == [call(worker, no_restart=True) for worker in workers]


@pytest.mark.parametrize(("gpus", "minimum"), [(0, 2), (1, 1)])
def test_ray_data_owns_cpu_and_autoscaling_pools(ray: Mock, gpus: int, minimum: int) -> None:
    processor = _processor(gpus, minimum)
    dataset = _dataset()
    processor(dataset)
    assert dataset.map_batches.call_args.args == (ProgramStageUDF,)
    assert dataset.map_batches.call_args.kwargs["compute"].min_size == minimum
    processor.close()
    ray.remote.assert_not_called()
    ray.kill.assert_not_called()


def test_custom_scheduling_stays_on_ray_data(ray: Mock) -> None:
    processor = _processor()
    stage = processor.stages["ProgramStage"]
    stage.map_batches_kwargs["resources"] = {"custom": 1}
    dataset = _dataset()
    processor(dataset)
    assert dataset.map_batches.call_args.args == (ProgramStageUDF,)
    assert dataset.map_batches.call_args.kwargs["resources"] == {"custom": 1}
    ray.remote.assert_not_called()


def test_partial_startup_releases_already_created_actors(ray: Mock) -> None:
    worker = Mock()
    ray.remote.return_value.options.return_value.remote.side_effect = [worker, RuntimeError("startup failed")]
    processor = _processor()
    with pytest.raises(RuntimeError, match="startup failed"):
        processor(_dataset())
    processor.close()
    ray.kill.assert_called_once_with(worker, no_restart=True)


def test_close_failure_still_releases_replicas(ray: Mock) -> None:
    processor = _processor()
    processor(_dataset())
    ray.get.side_effect = RuntimeError("cleanup failed")
    with pytest.raises(RuntimeError, match="cleanup failed"):
        processor.close()
    processor.close()
    assert ray.kill.call_count == 2


def test_dispatch_returns_worker_after_a_failed_batch() -> None:
    async def run(batch: dict[str, int]) -> list[dict[str, int]]:
        if not batch:
            raise ValueError("missing input")
        return [batch]

    async def check() -> None:
        dispatch = _Dispatch([SimpleNamespace(run=SimpleNamespace(remote=run))])
        with pytest.raises(ValueError, match="missing input"):
            _ = [chunk async for chunk in dispatch({})]
        assert [chunk async for chunk in dispatch({"x": 1})] == [{"x": 1}]

    asyncio.run(asyncio.wait_for(check(), timeout=5))
