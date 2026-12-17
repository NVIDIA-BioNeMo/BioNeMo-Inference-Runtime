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

"""Ray CPU-stage sizing and device-count helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from bionemo_ir._extras import pipeline_extra
from bionemo_ir.experimental.workflows.stage import StageConfigBase

if TYPE_CHECKING:
    from ray.data import ActorPoolStrategy


def normalize_cpu_stage_concurrency(concurrency: int | tuple[int, int] | None) -> ActorPoolStrategy:
    """Normalize concurrency specification to ActorPoolStrategy for CPU stages."""
    with pipeline_extra():
        from ray.data import ActorPoolStrategy

    if concurrency is None:
        return ActorPoolStrategy(min_size=1, max_size=1)
    if isinstance(concurrency, int):
        return ActorPoolStrategy(min_size=1, max_size=concurrency)
    return ActorPoolStrategy(min_size=concurrency[0], max_size=concurrency[1])


def build_cpu_stage_map_kwargs(stage_cfg: StageConfigBase) -> dict[str, Any]:
    """Return the Ray ``map_batches`` arguments of a CPU stage: its actor pool, batch size and resources."""
    resources = {"runtime_env": stage_cfg.runtime_env, "num_cpus": stage_cfg.num_cpus, "memory": stage_cfg.memory}
    return dict(
        zero_copy_batch=True,
        compute=normalize_cpu_stage_concurrency(stage_cfg.compute),
        batch_size=stage_cfg.batch_size,
        **{key: value for key, value in resources.items() if value is not None},
    )


def build_engine_stage_map_kwargs(
    stage_cfg: StageConfigBase,
    *,
    num_gpus: float = 1.0,
    max_concurrent_batches: int = 8,
    accelerator_type: str | None = None,
    runtime_env: dict[str, Any] | None = None,
    executor_backend: str | None = None,
) -> dict[str, Any]:
    """Return ``map_batches_kwargs`` for a model-slot stage, sizing Ray actors when ``executor_backend == 'ray'``.

    Args:
        stage_cfg: Stage settings supplying the actor pool size, batch size and per-actor resources.
        num_gpus: GPUs each replica reserves; zero places the stage on CPU.
        max_concurrent_batches: Batches one actor may have in flight.
        accelerator_type: Ray accelerator label the actors must land on, such as a GPU model name.
        runtime_env: Ray runtime environment, used when the stage names none of its own.
        executor_backend: ``ray`` sizes an actor pool; anything else only reports the GPU reservation.
    """
    if executor_backend != "ray":
        return {"num_gpus": num_gpus} if num_gpus > 0 else {}

    if num_gpus > 0:
        available_gpus = get_cluster_gpu_count()
        compute = stage_cfg.compute
        if compute is None:
            compute = max(1, int(available_gpus / num_gpus))
        compute_range = (compute, compute) if isinstance(compute, int) else compute
        max_replicas = compute_range[1]
        total_gpus_needed = max_replicas * num_gpus
        if total_gpus_needed > available_gpus:
            raise ValueError(
                f"Engine stage requires up to {max_replicas} replicas * "
                f"{num_gpus} GPUs ({total_gpus_needed} total), "
                f"but only {available_gpus} available."
            )
    else:
        compute = stage_cfg.compute or 1
        compute_range = (compute, compute) if isinstance(compute, int) else compute

    kwargs: dict[str, Any] = {
        "zero_copy_batch": True,
        "compute": normalize_cpu_stage_concurrency(compute_range),
        "max_concurrency": max_concurrent_batches,
        "num_gpus": num_gpus,
    }
    if stage_cfg.batch_size is not None:
        kwargs["batch_size"] = stage_cfg.batch_size
    if accelerator_type is not None:
        kwargs["accelerator_type"] = accelerator_type
    resolved_env = stage_cfg.runtime_env or runtime_env
    if resolved_env is not None:
        kwargs["runtime_env"] = resolved_env
    if stage_cfg.num_cpus is not None:
        kwargs["num_cpus"] = stage_cfg.num_cpus
    if stage_cfg.memory is not None:
        kwargs["memory"] = stage_cfg.memory
    return kwargs


def get_available_gpu_count() -> int:
    """Return the number of visible CUDA devices, or 1 without CUDA."""
    import torch

    return torch.cuda.device_count() if torch.cuda.is_available() else 1


def get_cluster_gpu_count() -> int:
    """Return the GPUs a Ray workflow may place actors on.

    Replicas run as Ray actors, which the cluster schedules, so a stage is sized by the cluster's GPUs rather
    than by what the driver happens to see. Before Ray starts, and when the cluster reports none, the driver's
    own devices are the best estimate.
    """
    try:
        import ray

        if ray.is_initialized():
            return int(ray.cluster_resources().get("GPU", 0)) or get_available_gpu_count()
    except (ImportError, AttributeError):
        # No Ray, or a build that does not report cluster resources: the driver's devices are what is known.
        pass
    return get_available_gpu_count()
