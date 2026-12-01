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

"""Deprecated compatibility proxy for ``bionemo_ir.experimental.workflows.processor``."""

from bionemo_ir.pipeline._deprecation import deprecated_module_proxy as _deprecated_module_proxy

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

__getattr__, __dir__ = _deprecated_module_proxy(
    __name__,
    "bionemo_ir.experimental.workflows.processor",
    allowed=__all__,
)
