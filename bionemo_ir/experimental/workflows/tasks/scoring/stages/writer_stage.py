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
"""Post stage of the scoring task: write scalar score JSON artifacts when configured."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import Field, field_validator

from bionemo_ir.data.columns import CANDIDATES_COLUMN, INFO_COLUMN, STAGE_TIMING_COLUMN
from bionemo_ir.experimental.workflows.stage import StageConfigBase, StatefulStage, StatefulStageUDF


def _sanitize_filename(name: str) -> str:
    candidate = Path(name)
    if candidate.is_absolute() or ".." in candidate.parts or len(candidate.parts) != 1:
        raise ValueError(f"filename_template must resolve to a single relative file name, got {name!r}")
    return candidate.name


def _sanitize_id(raw_id: Any) -> str:
    text = str(raw_id or "scoring")
    cleaned = text.replace("/", "_").replace("\\", "_")
    if not cleaned or cleaned in (".", "..") or ".." in Path(cleaned).parts:
        raise ValueError(f"invalid record identifier for score filename: {raw_id!r}")
    return cleaned


class ScoringWriterStageConfig(StageConfigBase):
    """Settings for :class:`ScoringWriterStage`."""

    output_dir: str | None = Field(default=None, description="Directory where score JSON files are written.")
    output_path: str | None = Field(
        default=None,
        description="Alias for output_dir matching folding writer configuration.",
    )
    filename_template: str = Field(
        default="{input_id}_scores.json",
        min_length=1,
        description="Output JSON filename template formatted with 'input_id'.",
    )

    @field_validator("filename_template")
    @classmethod
    def _validate_template(cls, value: str) -> str:
        formatted = value.format(input_id="sample")
        _sanitize_filename(formatted)
        return value


class ScoringWriterUDF(StatefulStageUDF):
    """Write finite scalar scores for each scored item when an output directory is set."""

    pack_output: bool = False

    def __init__(
        self,
        *,
        output_dir: str | None = None,
        output_path: str | None = None,
        filename_template: str = "{input_id}_scores.json",
        pack_output: bool = False,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("compute_by_rows", True)
        kwargs.setdefault("update_row", True)
        super().__init__(**kwargs)
        self.pack_output = pack_output
        target_dir = output_dir if output_dir is not None else output_path
        self.output_dir = None if target_dir is None else Path(target_dir).expanduser().resolve()
        self.filename_template = filename_template

    async def udf_for_item(self, row: dict[str, Any]) -> dict[str, Any]:
        raw_scores = row.get("scores") or row.get("metrics") or {}
        scores = {
            str(k): float(v)
            for k, v in (raw_scores.items() if isinstance(raw_scores, Mapping) else ())
            if isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(float(v))
        }
        record_id = row.get(self.RECORD_ID_IN_BATCH_COLUMN) or row.get("example_id") or "scoring"
        written_path: str | None = None
        if self.output_dir is not None:
            safe_id = _sanitize_id(record_id)
            filename = _sanitize_filename(self.filename_template.format(input_id=safe_id))
            item_dir = self.output_dir / safe_id
            item_dir.mkdir(parents=True, exist_ok=True)
            out_file = item_dir / filename
            out_file.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            written_path = str(out_file)

        out: dict[str, Any] = {
            "scores": scores,
            "time_taken": float(row.get("time_taken") or 0.0),
        }
        if written_path is not None:
            out["output_file"] = written_path
        if STAGE_TIMING_COLUMN in row:
            out[STAGE_TIMING_COLUMN] = dict(row[STAGE_TIMING_COLUMN])
        return out

    def on_row_error(self, row: dict[str, Any], error: Exception) -> dict[str, Any]:
        del row, error
        return {"scores": {}, "time_taken": 0.0}


class ScoringWriterStage(StatefulStage):
    """Post stage optionally writing JSON scores to disk."""

    fn: type[StatefulStageUDF] = ScoringWriterUDF
    pack_output: bool = False
    update_row: bool = True

    @classmethod
    def create(
        cls,
        *,
        output_dir: str | None = None,
        output_path: str | None = None,
        filename_template: str = "{input_id}_scores.json",
        map_batches_kwargs: Mapping[str, Any] | None = None,
        drop_keys: list[str] | None = None,
        pack_output: bool = False,
    ) -> ScoringWriterStage:
        return cls(
            fn_constructor_kwargs={
                "output_dir": output_dir,
                "output_path": output_path,
                "filename_template": filename_template,
                **({"pack_output": True} if pack_output else {}),
            },
            map_batches_kwargs=dict(map_batches_kwargs or {}),
            # Flat rows leave this stage as Arrow columns, which cannot hold candidate lists or arbitrary extras;
            # packing into bytes (used when keep_extras=True) preserves nested arrays and candidate payloads for Ray.
            drop_keys=list(drop_keys or []) if pack_output else [CANDIDATES_COLUMN, INFO_COLUMN, *(drop_keys or [])],
        )


__all__ = ["ScoringWriterStage", "ScoringWriterStageConfig", "ScoringWriterUDF"]
