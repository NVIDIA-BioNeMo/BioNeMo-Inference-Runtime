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

"""The folding processor adapter: registered folding models on the workflow runtime.

:class:`FoldingEngine` runs a registered folding model; it serves the folding model slot through
``execute`` and programs through the ``Engine`` contract. :class:`FoldingAdapter` puts it behind
the runtime's ``prep -> model -> post`` processor with the folding stages around it, and
:class:`WorkflowOracle` refolds candidates with a folding workflow. Each model's data pipeline
lives with the model, in ``bionemo_ir.models.<model>.components``.

Exports load on first use, so importing a folding stage does not load the processor adapter or the
oracle.
"""

from __future__ import annotations

import importlib
from typing import Any

# Public name -> submodule that defines it, relative to this package.
_EXPORTS = {
    "FoldingEngine": ".engine",
    "confidence_metrics": ".engine",
    "FoldingAdapter": ".adapter",
    "FoldingEngineSpec": ".adapter",
    "FoldingStagesSpec": ".adapter",
    "WorkflowOracle": ".oracle",
    "complex_request": ".oracle",
    "protein_request": ".oracle",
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
