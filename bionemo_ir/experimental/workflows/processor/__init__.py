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

"""Executors: run a workflow's stages over its requests.

- ``base``: :class:`ProcessorConfig`, :class:`SerialProcessor`, :class:`Processor` (Ray), and
  :func:`build_stage_udf`.
- ``pipelined``: :class:`PipelinedSerialProcessor`, overlapping CPU stages with the device stage.
- ``_ray_pool``: workflow-owned GPU replicas for fixed Ray stages.
- ``utils``: Ray CPU-stage sizing and GPU-count helpers.
"""

from typing import TYPE_CHECKING, Any

from bionemo_ir.experimental.workflows.processor.base import (
    Processor,
    ProcessorConfig,
    SerialProcessor,
    _ProcessorBase,
    build_stage_udf,
)
from bionemo_ir.experimental.workflows.processor.utils import (
    build_cpu_stage_map_kwargs,
    build_engine_stage_map_kwargs,
    get_available_gpu_count,
    normalize_cpu_stage_concurrency,
)

if TYPE_CHECKING:
    from .pipelined import PipelinedSerialProcessor

__all__ = [
    "PipelinedSerialProcessor",
    "Processor",
    "ProcessorConfig",
    "SerialProcessor",
    "_ProcessorBase",
    "build_cpu_stage_map_kwargs",
    "build_engine_stage_map_kwargs",
    "build_stage_udf",
    "get_available_gpu_count",
    "normalize_cpu_stage_concurrency",
]


def __getattr__(name: str) -> Any:
    """Keep the pipelined executor's PyTorch dependencies out of Ray dispatchers."""
    if name != "PipelinedSerialProcessor":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from .pipelined import PipelinedSerialProcessor

    globals()[name] = PipelinedSerialProcessor
    return PipelinedSerialProcessor


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
