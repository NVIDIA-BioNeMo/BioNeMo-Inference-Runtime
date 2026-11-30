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

"""The generative design task: registered design models behind the workflow runtime.

Exports load on first use so importing a stage does not load model weights or workflow runtime builders.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS = {
    "DesignAdapter": ".adapter",
    "DesignEngineSpec": ".adapter",
    "DesignStagesSpec": ".adapter",
    "DesignEngine": ".engine",
    "GenerativeModel": ".engine",
    "DesignState": ".engine",
    "partial_t_for_fraction": ".engine",
    "remaining_steps": ".engine",
    "DesignMetricsProvider": ".metrics",
    "compute_ca_geometry_metrics": ".metrics",
    "compute_design_metrics": ".metrics",
    "compute_refolding_metrics": ".metrics",
    "design_refolding_metrics": ".metrics",
    "DesignReaderStage": ".stages",
    "DesignReaderStageConfig": ".stages",
    "DesignReaderUDF": ".stages",
    "DesignWriterStage": ".stages",
    "DesignWriterStageConfig": ".stages",
    "DesignWriterUDF": ".stages",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
