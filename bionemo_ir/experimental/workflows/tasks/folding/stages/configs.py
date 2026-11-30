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
"""Settings of the folding data stages: parser, tokenizer, feature generator and writer.

The shared stage settings live in :mod:`bionemo_ir.experimental.workflows.stage`;
this module re-exports them alongside the folding stage configurations.
"""

from typing import Any

from pydantic import Field

from bionemo_ir.experimental.workflows.stage import (
    EngineStageConfig,
    ParallelismMode,
    StageConfigBase,
    resolve_stage_config,
)

__all__ = [
    "EngineStageConfig",
    "FeatureGeneratorStageConfig",
    "ParallelismMode",
    "ParserStageConfig",
    "TokenizerStageConfig",
    "WriterStageConfig",
    "StageConfigBase",
    "resolve_stage_config",
]


class ParserStageConfig(StageConfigBase):
    input_root: str | None = Field(
        default=None,
        description=(
            "Optional directory that must contain every MSA and template file. "
            "Set this when processing paths supplied by untrusted callers. "
            "When unset, file reads are unrestricted and the parser logs a warning."
        ),
    )


class TokenizerStageConfig(StageConfigBase):
    init_context: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Optional context passed to the tokenizer-stage pre_init hook. "
            "For OpenFold3, set random_seed here (or on feature_generator_stage) "
            "so RDKit ETKDG runs after RNG seeding."
        ),
    )


class FeatureGeneratorStageConfig(StageConfigBase):
    init_context: dict[str, Any] | None = Field(
        default=None,
        description="The context to initialize the feature generator with.",
    )


class WriterStageConfig(StageConfigBase):
    output_path: str | None = Field(
        default=None,
        description="The path to write the output to.",
    )
    format: str | list[str] | None = Field(
        default=None,
        description='Output format(s). A single string (e.g. "pdb") or a '
        'list of strings (e.g. ["pdb", "cif"]) to write multiple '
        "formats from the same prediction in one pass.",
    )
