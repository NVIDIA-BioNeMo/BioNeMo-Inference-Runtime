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
"""Fused CPU prep stage for Ray execution: runs Parser -> Tokenizer -> FeatureGenerator in one actor.

Eliminates two Ray Plasma serialization/deserialization hops (``Parser -> Tokenizer``
and ``Tokenizer -> FeatureGenerator``) while preserving exact per-stage timings
(``STAGE_TIMING_COLUMN``), error isolation (``INFERENCE_ERROR_COLUMN``), and
in-memory ``PackedA3m`` / RDKit / dataclass references across the three stages.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from typing import Any

from bionemo_ir.experimental.workflows.processor.base import SerialProcessor, build_stage_udf
from bionemo_ir.experimental.workflows.stage import StatefulStage, StatefulStageUDF

_ENV_VAR = "BIOIR_FUSE_RAY_PREP"
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})


def fuse_ray_prep_enabled() -> bool:
    """Return True when Ray CPU prep stage fusion is enabled (default: True)."""
    raw = os.environ.get(_ENV_VAR)
    if raw is None:
        return True
    return raw.strip().lower() not in _FALSE_VALUES


class FusedPrepUDF(StatefulStageUDF):
    """Runs Parser, Tokenizer, and FeatureGenerator sequentially inside one worker process."""

    def __init__(
        self,
        compute_by_rows: bool,
        drop_keys: list[str] | None,
        expected_input_keys: list[str] | None,
        update_row: bool,
        stages: list[StatefulStage],
    ) -> None:
        super().__init__(
            compute_by_rows=False,
            drop_keys=None,
            expected_input_keys=expected_input_keys,
            update_row=update_row,
        )
        self._udfs: list[StatefulStageUDF] = [build_stage_udf(stage) for stage in stages]
        # Intermediate stages stay in-process without pickling; the terminal stage packs for Ray.
        for udf in self._udfs[:-1]:
            udf.pickle_packed_rows = False
        if self._udfs:
            self._udfs[-1].pickle_packed_rows = self.pickle_packed_rows
        self._prepared = False

    def prepare(self) -> None:
        if not self._prepared:
            for udf in self._udfs:
                udf.prepare()
            self._prepared = True

    def close(self) -> None:
        errors: list[BaseException] = []
        for udf in reversed(self._udfs):
            try:
                udf.close()
            except BaseException as exc:
                errors.append(exc)
        if errors:
            raise errors[0]

    async def udf_for_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        self.prepare()
        if self._udfs:
            self._udfs[-1].pickle_packed_rows = self.pickle_packed_rows
        current = batch
        for udf in self._udfs:
            current = await SerialProcessor._run_udf(udf, current)
        return current

    async def __call__(self, batch: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        yield await self.udf_for_batch(batch)


class FusedPrepStage(StatefulStage):
    """Single Ray stage wrapping Parser, Tokenizer, and FeatureGenerator."""

    fn: type[StatefulStageUDF] = FusedPrepUDF
    compute_by_rows: bool = False
    update_row: bool = False

    def get_required_input_keys(self) -> dict[str, str]:
        return {"record": "A record of the input. See bionemo_ir.data.schemas.InputRequest for details."}
