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
"""Prep stage of the scoring task: validate inputs, confine paths, and call the model featurizer."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from pydantic import Field

from bionemo_ir.data.columns import RANDOM_SEED_COLUMN, STAGE_TIMING_COLUMN
from bionemo_ir.data.features.rng import ensure_seed
from bionemo_ir.data.schemas.scoring import ScoringRequest
from bionemo_ir.experimental.workflows.stage import StageConfigBase, StatefulStage, StatefulStageUDF


class ScoringReaderStageConfig(StageConfigBase):
    """Settings for :class:`ScoringReaderStage`."""

    input_root: str | None = Field(
        default=None,
        description="Optional root directory that structure_path inputs must stay inside.",
    )


def _validate_input_path(path_value: str, input_root: Path | None) -> str:
    resolved = Path(path_value).expanduser().resolve()
    if input_root is not None and not resolved.is_relative_to(input_root):
        raise ValueError(f"structure_path {path_value!r} escapes input_root {str(input_root)!r}")
    return str(resolved)


def _accepts_context(featurizer: Callable[..., Any]) -> bool:
    """Return whether ``featurizer`` accepts a ``context`` keyword argument."""
    try:
        params = inspect.signature(featurizer).parameters
    except (TypeError, ValueError):
        return False
    return "context" in params or any(param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values())


class ScoringReaderUDF(StatefulStageUDF):
    """Read a scoring request or mapping and run an optional model-supplied featurizer."""

    def __init__(
        self,
        featurizer: Callable[..., Mapping[str, Any]] | None = None,
        input_root: str | None = None,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("compute_by_rows", True)
        kwargs.setdefault("update_row", False)
        super().__init__(**kwargs)
        self.featurizer = featurizer
        self._featurizer_accepts_context = featurizer is not None and _accepts_context(featurizer)
        self.input_root = None if input_root is None else Path(input_root).expanduser().resolve()

    async def udf_for_item(self, row: dict[str, Any]) -> dict[str, Any]:
        record = row["record"]
        seed = ensure_seed(row)

        if isinstance(record, ScoringRequest):
            payload = record.model_dump()
            example_id = record.input_id
        elif isinstance(record, Mapping):
            payload = dict(record)
            raw_id = payload.get("input_id") or row.get(self.RECORD_ID_IN_BATCH_COLUMN) or "scoring"
            example_id = str(raw_id)
        else:
            raise TypeError(f"expected ScoringRequest or mapping, got {type(record).__name__}")

        if payload.get("structure_path") is not None:
            payload["structure_path"] = _validate_input_path(str(payload["structure_path"]), self.input_root)

        payload.setdefault(RANDOM_SEED_COLUMN, seed)

        if self.featurizer is not None:
            if self._featurizer_accepts_context:
                out = dict(self.featurizer(payload, example_id, context={RANDOM_SEED_COLUMN: seed}))
            else:
                out = dict(self.featurizer(payload, example_id))
            out.setdefault("example_id", example_id)
        else:
            out = {**payload, "example_id": example_id}

        out[RANDOM_SEED_COLUMN] = seed
        if STAGE_TIMING_COLUMN in row:
            out[STAGE_TIMING_COLUMN] = dict(row[STAGE_TIMING_COLUMN])
        return out

    def on_row_error(self, row: dict[str, Any], error: Exception) -> dict[str, Any]:
        del row, error
        return {}


class ScoringReaderStage(StatefulStage):
    """Prep stage reading scoring requests and running an optional model featurizer."""

    fn: type[StatefulStageUDF] = ScoringReaderUDF
    update_row: bool = False

    @classmethod
    def create(
        cls,
        *,
        featurizer: Callable[..., Mapping[str, Any]] | None = None,
        input_root: str | None = None,
        map_batches_kwargs: Mapping[str, Any] | None = None,
        drop_keys: list[str] | None = None,
    ) -> ScoringReaderStage:
        return cls(
            fn_constructor_kwargs={
                "featurizer": featurizer,
                "input_root": input_root,
            },
            map_batches_kwargs=dict(map_batches_kwargs or {}),
            drop_keys=drop_keys,
        )


__all__ = ["ScoringReaderStage", "ScoringReaderStageConfig", "ScoringReaderUDF"]
