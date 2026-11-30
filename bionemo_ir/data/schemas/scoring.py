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
"""Model-agnostic schemas for scoring workflows."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ScoringRequest(BaseModel):
    """Input request for any registered scoring workflow model.

    Provide sequence/entity definitions (``polymers``), a structure input (``structure``,
    ``structure_path``, or ``structure_text``), or both, plus optional model-specific
    ``options`` (for example selecting a binder chain or scoring target).
    """

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

    input_id: str = Field(min_length=1, description="Unique identifier for this scoring request.")
    polymers: list[dict[str, Any]] | None = Field(
        default=None,
        description="Optional polymer/ligand definitions matching basic Polymer dicts.",
    )
    structure_path: str | None = Field(
        default=None,
        description="Optional path to a PDB or mmCIF structure supplying 3D coordinates.",
    )
    structure_text: str | None = Field(
        default=None,
        description="Optional inline PDB or mmCIF text supplying 3D coordinates.",
    )
    structure: Any = Field(
        default=None,
        description="Optional in-memory structure object (FoldingOutput, AtomArray, or AnnotatedStructure).",
    )
    options: dict[str, Any] = Field(
        default_factory=dict,
        description="Model-specific scoring parameters (for example binder chain selection).",
    )

    @model_validator(mode="after")
    def _validate_inputs(self) -> ScoringRequest:
        if self.structure_path is not None and self.structure_text is not None:
            raise ValueError("Specify at most one of 'structure_path' and 'structure_text'")
        if (
            self.polymers is None
            and self.structure_path is None
            and self.structure_text is None
            and self.structure is None
            and not self.model_extra
        ):
            raise ValueError("ScoringRequest requires 'polymers', a structure input, or domain payload fields")
        return self


class ScoringOutput(dict):
    """Structured output emitted by a scoring postprocessor or engine."""

    def __init__(
        self,
        scores: Mapping[str, float],
        *,
        structure: Any = None,
        embeddings: Mapping[str, Any] | None = None,
        **extras: Any,
    ) -> None:
        clean_scores = {
            str(k): float(v)
            for k, v in scores.items()
            if isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(float(v))
        }
        payload: dict[str, Any] = {"scores": clean_scores, **clean_scores}
        if structure is not None:
            payload["structure"] = structure
        if embeddings is not None:
            payload["embeddings"] = dict(embeddings)
        payload.update(extras)
        super().__init__(**payload)

    def get_scores(self) -> dict[str, float]:
        """Return JSON-serializable scalar scores."""
        return dict(self.get("scores") or {})


__all__ = ["ScoringOutput", "ScoringRequest"]
