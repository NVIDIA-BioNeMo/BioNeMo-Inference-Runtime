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

from string import Formatter
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

from bionemo_ir.experimental.workflows.stage import (
    EngineStageConfig,
    ParallelismMode,
    StageConfigBase,
    resolve_stage_config,
)

__all__ = [
    "EngineStageConfig",
    "FeatureGeneratorStageConfig",
    "FoldingFileNames",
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


class FoldingFileNames(BaseModel):
    """File stems for a kept structure and its sidecars. The writer supplies the extensions."""

    model_config = ConfigDict(extra="forbid")

    request_subdir: bool = Field(default=False, description="Use a request directory even for one kept candidate.")
    structure: str | None = Field(
        default=None,
        description="Stem using {input_id}, {candidate_id} and zero-based {rank}. Defaults to input or candidate ID.",
    )
    scores: str | None = Field(default="{stem}_scores", description="Scores JSON stem, or None to skip the file.")
    confidence: str = Field(default="{stem}_confidence", description="Confidence JSON stem.")
    pae: str = Field(default="{stem}_pae", description="PAE matrix stem.")
    pde: str = Field(default="{stem}_pde", description="PDE matrix stem.")

    @field_validator("structure", "scores", "confidence", "pae", "pde")
    @classmethod
    def _validate_template(cls, template: str | None, info: ValidationInfo) -> str | None:
        if template is None:
            return None
        if not template.strip() or template in (".", "..") or any(c in template for c in ("/", "\\", "\x00")):
            raise ValueError(f"Expected a single file stem, got {template!r}")
        allowed = {"input_id", "candidate_id", "rank"} if info.field_name == "structure" else {"stem"}
        fields = set()
        for _, field, spec, conversion in Formatter().parse(template):
            if field is None:
                continue
            if field not in allowed or spec or conversion:
                raise ValueError(f"Invalid template {template!r}, use only {sorted(allowed)}")
            fields.add(field)
        if not info.data.get("request_subdir") and fields <= {"rank"}:
            raise ValueError("Include the request or candidate name in shared directories, or set request_subdir=True")
        return template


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
    file_names: FoldingFileNames = Field(
        default_factory=FoldingFileNames,
        description="Templates for structure and sidecar names, without extensions.",
    )
    cif_atom_order: Literal["slot", "token"] = Field(
        default="slot",
        description="Use canonical CIF atom slots or the producer's order within each token when available.",
    )
    write_full_pae: bool = Field(default=False, description="Save each available PAE matrix as a float32 NPZ file.")
    write_full_pde: bool = Field(default=False, description="Save each available PDE matrix as a float32 NPZ file.")
    inline_pair_matrices: bool = Field(
        default=True,
        description="Include matrices saved to NPZ in the returned scores and extras as well.",
    )
    write_confidence_summary: bool = Field(
        default=False,
        description="Save a JSON summary of each structure's finite confidence scores and available chain tables.",
    )
    confidence_fields: list[str] | dict[str, str] | None = Field(
        default=None,
        description="Select confidence JSON fields by name or map source names to output names. None keeps all scores.",
    )

    @field_validator("confidence_fields")
    @classmethod
    def _validate_confidence_fields(
        cls, fields: list[str] | dict[str, str] | None
    ) -> list[str] | dict[str, str] | None:
        if fields is not None:
            names = fields.values() if isinstance(fields, dict) else fields
            if not fields or any(not key.strip() for key in (*fields, *names)) or len(set(names)) != len(fields):
                raise ValueError("confidence_fields needs nonempty field names and unique output names")
        return fields
