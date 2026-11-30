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

"""A minimal processor adapter around the batched toy engine, for tests of rows, results and registration.

It overrides only what an adapter must: capabilities, the engine slot and how a request becomes a row. Everything
else (the row layout of a candidate set, the RNG plan, the task) is the base class, which is what these tests pin.
The ``toy_adapter`` fixture of this package's ``conftest.py`` registers it for one test.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from bionemo_ir.experimental.workflows import (
    CONDITIONING_COLUMN,
    Capabilities,
    Engine,
    EngineBinding,
    EngineSpec,
    ExecutionSpec,
    ProcessorAdapter,
    StagesSpec,
    WorkflowConfig,
)
from bionemo_ir.experimental.workflows.stage import StatefulStage, StatefulStageUDF
from tests.experimental.workflows.toy_engines import ToyBatchedEngine


class _Featurize(StatefulStageUDF):
    """Prep stage: the request names the drift and how many members one task holds."""

    async def udf_for_item(self, row: dict[str, Any]) -> dict[str, Any]:
        record = row["record"]
        out = {"drift": float(record.get("drift", 0.3)), "members": int(record.get("members", 1))}
        if "target" in record:
            out[CONDITIONING_COLUMN] = {"target": record["target"]}
        return out


class _Writer(StatefulStageUDF):
    """Post stage that knows nothing of a result's bookkeeping: it writes the primary payload and nothing else."""

    async def udf_for_item(self, row: dict[str, Any]) -> dict[str, Any]:
        return {"x": row["x"], "score": row["score"], "written": True}


class ToyRowsAdapter(ProcessorAdapter):
    """Runs any program on :class:`ToyBatchedEngine`; every result row is the base class's."""

    name = "toy_rows"
    engine_spec = EngineSpec
    stages_spec = StagesSpec

    def capabilities(self, engine: EngineSpec) -> Capabilities:
        del engine
        return ToyBatchedEngine().capabilities

    def prep_stages(self, engine: Any, stages: Any, execution: ExecutionSpec) -> Sequence[StatefulStage]:
        del engine, stages, execution
        return [StatefulStage(fn=_Featurize)]

    def engine_binding(self, engine: EngineSpec, stages: Any, execution: ExecutionSpec) -> EngineBinding:
        del stages, execution
        return EngineBinding(engine_args=dict(engine.engine_kwargs))

    def post_stages(self, engine: Any, stages: Any, execution: ExecutionSpec) -> Sequence[StatefulStage]:
        del engine, stages, execution
        return [StatefulStage(fn=_Writer, update_row=False)]

    def create_engine(self, engine_args: Mapping[str, Any]) -> Engine:
        del engine_args
        return ToyBatchedEngine()

    def result_metrics(self, row: Mapping[str, Any]) -> dict[str, float]:
        return {"score": float(row["score"])} if "score" in row else {}


def toy_config(program: Any = None, **sections: Any) -> WorkflowConfig:
    """A configuration of the toy adapter that runs inline and reports a failed request on its result."""
    return WorkflowConfig.model_validate(
        {
            "engine": {"family": "toy_rows", "model_source": "toy-rows"},
            "execution": {"backend": "inline", "should_continue_on_error": True},
            **({"program": program} if program is not None else {}),
            **sections,
        }
    )
