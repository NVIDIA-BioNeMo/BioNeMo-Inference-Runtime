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
"""Prep stage of the design task: read a design request and invoke the model's featurizer."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from bionemo_ir.data.columns import RANDOM_SEED_COLUMN, STAGE_TIMING_COLUMN
from bionemo_ir.data.features.rng import ensure_seed
from bionemo_ir.data.parsers.annotated_structure import (
    read_annotated_structure,
    realize_segments,
    unconditional_structure,
)
from bionemo_ir.data.schemas.design import AnnotatedStructure, DesignRequest
from bionemo_ir.experimental.workflows.stage import StageConfigBase, StatefulStage, StatefulStageUDF


class DesignReaderStageConfig(StageConfigBase):
    """Settings for :class:`DesignReaderStage`."""

    input_root: str | None = Field(
        default=None,
        description="Optional root directory that structure_path values must stay inside.",
    )


def _is_annotated_request(record: Any) -> bool:
    if isinstance(record, DesignRequest):
        return True
    if isinstance(record, Mapping):
        return any(k in record for k in ("structure_path", "structure_text", "length"))
    return False


def _coerce_request(record: Any) -> DesignRequest:
    if isinstance(record, DesignRequest):
        return record
    if isinstance(record, Mapping):
        return DesignRequest.model_validate(dict(record))
    raise TypeError(f"expected DesignRequest or mapping, got {type(record).__name__}")


def _validate_input_path(path_value: str, input_root: Path | None) -> Path:
    resolved = Path(path_value).expanduser().resolve()
    if input_root is not None and not resolved.is_relative_to(input_root):
        raise ValueError(f"structure_path {path_value!r} escapes input_root {str(input_root)!r}")
    return resolved


class DesignReaderUDF(StatefulStageUDF):
    """Read, realize, and optionally featurize one design request per row.

    A model's featurizer is called ``featurizer(item, example_id, context=context)``, as the scoring reader calls its
    own. ``context`` is ``{RANDOM_SEED_COLUMN: seed}``: the request's seed (``Workflow.run`` gives every request one, the
    caller's or a fresh one; a row that reaches the reader without one is seeded here). A featurizer that draws random
    numbers draws from that seed, so two featurizations of one request agree and the pipelined backend, which prepares
    the next request while the engine runs, cannot disturb a stream.
    """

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
        self.input_root = None if input_root is None else Path(input_root).expanduser().resolve()

    def _read_annotated(self, request: DesignRequest, seed: int) -> AnnotatedStructure:
        if request.length is not None:
            raw_structure = unconditional_structure(request.length)
        elif request.structure_text is not None:
            # As bytes, so a single-line text is never taken for a path, which would skip the input_root check.
            raw_structure = read_annotated_structure(request.structure_text.encode())
        else:
            assert request.structure_path is not None
            path = _validate_input_path(request.structure_path, self.input_root)
            raw_structure = read_annotated_structure(path)
        return realize_segments(raw_structure, rng=np.random.default_rng(seed))

    async def udf_for_item(self, row: dict[str, Any]) -> dict[str, Any]:
        record = row["record"]
        seed = ensure_seed(row)
        context = {RANDOM_SEED_COLUMN: seed}
        custom_model = isinstance(record, BaseModel) and not isinstance(record, DesignRequest)
        if custom_model:
            # A model's own request schema: its fields reach the model's featurizer as a mapping.
            record = record.model_dump()
        if not custom_model and _is_annotated_request(record):
            request = _coerce_request(record)
            example_id = request.input_id
            realized = self._read_annotated(request, seed)
            out: dict[str, Any] = (
                dict(self.featurizer(realized, example_id, context=context))
                if self.featurizer is not None
                else {
                    "structure": realized,
                    "example_id": example_id,
                }
            )
            out.setdefault("structure", realized)
            out.setdefault("example_id", example_id)
        elif isinstance(record, Mapping):
            raw_id = record.get("input_id") or row.get(self.RECORD_ID_IN_BATCH_COLUMN) or "design"
            example_id = str(raw_id)
            if self.featurizer is None:
                out = {**record, "example_id": example_id}
            else:
                out = dict(self.featurizer(record, example_id, context=context))
                out.setdefault("example_id", example_id)
        else:
            raise TypeError(f"expected DesignRequest or mapping, got {type(record).__name__}")

        out[RANDOM_SEED_COLUMN] = seed
        if STAGE_TIMING_COLUMN in row:
            out[STAGE_TIMING_COLUMN] = dict(row[STAGE_TIMING_COLUMN])
        return out

    def on_row_error(self, row: dict[str, Any], error: Exception) -> dict[str, Any]:
        del row, error
        return {}


class DesignReaderStage(StatefulStage):
    """Prep stage reading a design request and running an optional model featurizer."""

    fn: type[StatefulStageUDF] = DesignReaderUDF
    update_row: bool = False

    @classmethod
    def create(
        cls,
        *,
        featurizer: Callable[..., Mapping[str, Any]] | None = None,
        input_root: str | None = None,
        map_batches_kwargs: Mapping[str, Any] | None = None,
        drop_keys: list[str] | None = None,
    ) -> DesignReaderStage:
        return cls(
            fn_constructor_kwargs={"featurizer": featurizer, "input_root": input_root},
            map_batches_kwargs=dict(map_batches_kwargs or {}),
            drop_keys=drop_keys,
        )


__all__ = ["DesignReaderStage", "DesignReaderStageConfig", "DesignReaderUDF"]
