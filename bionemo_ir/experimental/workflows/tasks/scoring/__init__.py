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
"""The scoring workflow task: registered scoring models on the workflow runtime."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS = {
    "ScoringAdapter": ".adapter",
    "ScoringEngineSpec": ".adapter",
    "ScoringStagesSpec": ".adapter",
    "ScoringEngine": ".engine",
    "ScoringReaderStage": ".stages",
    "ScoringReaderStageConfig": ".stages",
    "ScoringReaderUDF": ".stages",
    "ScoringWriterStage": ".stages",
    "ScoringWriterStageConfig": ".stages",
    "ScoringWriterUDF": ".stages",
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
