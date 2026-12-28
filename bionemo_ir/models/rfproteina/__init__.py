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
"""RFProteina numerical engine and its input/output contracts.

Exports load on first use, so importing a submodule such as ``factory`` or ``components`` does not
load the network. Detailed configuration lives in ``config``; checkpoint conversion lives in
``convert``.
"""

from __future__ import annotations

import importlib
from typing import Any

_CONDITIONS = "bionemo_ir._torch.modules.rfproteina.condition_names"

# Public name -> (module path, attribute name or None for the module itself)
_EXPORTS: dict[str, tuple[str, str | None]] = {
    "CONDITION_NAMES": (_CONDITIONS, "CONDITION_NAMES"),
    "FlowMatchingSchedule": ("bionemo_ir._torch.sampling.flow_matching", "FlowMatchingSchedule"),
    "RFProteina": ("bionemo_ir.models.rfproteina.modeling", "RFProteina"),
    "RFProteinaCleanStateEncoding": (
        "bionemo_ir._torch.modules.rfproteina.contracts",
        "RFProteinaCleanStateEncoding",
    ),
    "RFProteinaConfig": ("bionemo_ir.models.rfproteina.config", "RFProteinaConfig"),
    "RFProteinaDecodedOutput": ("bionemo_ir._torch.modules.rfproteina.contracts", "RFProteinaDecodedOutput"),
    "RFProteinaPrediction": ("bionemo_ir._torch.modules.rfproteina.contracts", "RFProteinaPrediction"),
    "RFProteinaPreparedBatch": ("bionemo_ir.models.rfproteina.modeling", "RFProteinaPreparedBatch"),
    "RFProteinaSimulationConfig": ("bionemo_ir.models.rfproteina.config", "RFProteinaSimulationConfig"),
    "RFProteinaSimulationOutput": ("bionemo_ir._torch.modules.rfproteina.contracts", "RFProteinaSimulationOutput"),
    "RFProteinaState": ("bionemo_ir._torch.modules.rfproteina.contracts", "RFProteinaState"),
    "RFProteinaTrajectoryFrame": ("bionemo_ir._torch.modules.rfproteina.contracts", "RFProteinaTrajectoryFrame"),
    "RFProteinaTrunk": (
        "bionemo_ir._torch.layers.transformers.local_latents_transformer",
        "LocalLatentsTransformer",
    ),
    "SamplingContext": ("bionemo_ir._torch.sampling.contracts", "SamplingContext"),
    "UnsupportedModelSemanticsError": ("bionemo_ir.models.rfproteina.convert", "UnsupportedModelSemanticsError"),
    "SCHEMA_CONDITION_NAMES": (_CONDITIONS, "SCHEMA_CONDITION_NAMES"),
    "SEQUENCE_PROBABILITY_KEYS": (_CONDITIONS, "SEQUENCE_PROBABILITY_KEYS"),
    "SEQUENCE_PROBABILITY_TOKENS": (_CONDITIONS, "SEQUENCE_PROBABILITY_TOKENS"),
    "condition_names": (_CONDITIONS, None),
    "condition_names_for_schema": (_CONDITIONS, "condition_names_for_schema"),
    "validate_conditions": (_CONDITIONS, "validate_conditions"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(module_name)
    value = module if attr_name is None else getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
