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
"""Model-specific components of this design model: featurizer, sampler, and restore/postprocessor."""

from __future__ import annotations

import importlib
from typing import Any

from bionemo_ir.models.rfproteina.components.sampler import (
    MODALITIES,
    RECYCLE_PRESETS,
    ModalitySampler,
    NoiseRateSpec,
    PartialStartSpec,
    SamplerSpec,
    Schedule,
    ScheduleSpec,
    StepSpec,
    build_schedule,
    recycle_depths,
    simulation_config_from_sampler,
    start_times,
    tsr_ratio,
)

_LAZY = {
    "PostProcessor": "restore",
    "RFProteinaPostProcessor": "restore",
    "batch_identity": "features",
    "condition_features_on_sequence": "restore",
    "decode_to_atoms": "restore",
    "featurize": "features",
    "restore_design": "restore",
    "restore_structure": "restore",
}

__all__ = [
    "MODALITIES",
    "PostProcessor",
    "RECYCLE_PRESETS",
    "ModalitySampler",
    "NoiseRateSpec",
    "RFProteinaPostProcessor",
    "PartialStartSpec",
    "SamplerSpec",
    "Schedule",
    "ScheduleSpec",
    "StepSpec",
    "batch_identity",
    "build_schedule",
    "condition_features_on_sequence",
    "decode_to_atoms",
    "featurize",
    "recycle_depths",
    "restore_design",
    "restore_structure",
    "simulation_config_from_sampler",
    "start_times",
    "tsr_ratio",
]


def __getattr__(name: str) -> Any:
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f"{__name__}.{module_name}"), name)
    globals()[name] = value
    return value
