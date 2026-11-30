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

"""The workflow runtime knows no domain: toy adapters run programs, scorers and multi-engine funnels.

Nothing here imports folding code. Tests exercise ``ProcessorAdapter`` (``prep -> model -> post``),
``WorkflowConfig.scorers`` lifecycle, real nested ``WorkflowScorer`` execution inside
``ProgramStageUDF``, ``CascadeSpec``, ``RoundsSpec``, ``RescoreSpec``, stage error cleanup, and
bounded parser caching.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar
from unittest.mock import MagicMock

import pytest
import torch
from pydantic import Field, ValidationError

from bionemo_ir.data.schemas import (
    AtomIdentity,
    AtomTypes,
    EncodedStructure,
    OracleRequest,
    OracleResponse,
    OracleStatus,
    PolymerType,
    ResidueIdentity,
    ResolvedStructure,
    ResTypes,
)
from bionemo_ir.experimental.workflows import (
    BestOfN,
    BestOfNSpec,
    Candidate,
    CandidateSet,
    Capabilities,
    CapabilityError,
    CascadeSpec,
    CascadeStepSpec,
    Engine,
    EngineBinding,
    EngineScorerSpec,
    EngineSpec,
    ExecutionSpec,
    HeadScorerSpec,
    OracleProvider,
    OracleScorerSpec,
    ProcessorAdapter,
    ProgramStage,
    ProgramStageError,
    RescoreSpec,
    RngPlan,
    RoundsSpec,
    ScoreEngine,
    SinglePassSpec,
    StagesSpec,
    Task,
    Workflow,
    WorkflowConfig,
    WorkflowScorerSpec,
    adapters,
    build_workflow,
    get_adapter,
    register_adapter,
)
from bionemo_ir.experimental.workflows import adapter as adapter_registry
from bionemo_ir.experimental.workflows.processor import PipelinedSerialProcessor, ProcessorConfig, SerialProcessor
from bionemo_ir.experimental.workflows.stage import StatefulStage, StatefulStageUDF
from bionemo_ir.experimental.workflows.tasks.folding.stages.parser_stage import FileContentCache
from tests.experimental.workflows.toy_engines import ToyEuclideanEngine, ToyPhaseSpaceEngine


class _Featurize(StatefulStageUDF):
    """Prep stage: reads the drift out of the request."""

    async def udf_for_item(self, row: dict[str, Any]) -> dict[str, Any]:
        if row["record"].get("broken"):
            raise ValueError("cannot featurize")
        return {"drift": float(row["record"]["drift"]), "members": 1}


class _TagWriter(StatefulStageUDF):
    """Post stage: serializes output rows as flat Arrow-friendly columns."""

    pack_output = False
    written: ClassVar[list[str]] = []

    async def udf_for_item(self, row: dict[str, Any]) -> dict[str, Any]:
        type(self).written.append(str(row.get("__record_id")))
        return {
            "x": row["x"],
            "score": row["score"],
            "summary": json.dumps({k: v for k, v in row.items() if isinstance(v, int | float)}),
            "time_taken": row["time_taken"],
        }

    def on_row_error(self, row: dict[str, Any], error: Exception) -> dict[str, Any]:
        return {"x": None, "score": None, "summary": None, "time_taken": None}


class _FailingEngine(ToyEuclideanEngine):
    def advance(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("the engine diverged")


class _ToyStages(StagesSpec):
    featurize: bool = Field(default=True, description="Run the featurize prep stage.")
    write: bool = Field(default=False, description="Run the trailing writer post stage.")


class _ToyEngineSpec(EngineSpec):
    pass


class _ToyAdapter(ProcessorAdapter):
    """A domain with optional prep and post stages and a toy generative engine."""

    name = "toy"
    engine_spec = _ToyEngineSpec
    stages_spec = _ToyStages
    created: ClassVar[list[Engine]] = []

    def capabilities(self, engine: EngineSpec) -> Capabilities:
        return ToyEuclideanEngine(segmentable=engine.engine_kwargs.get("segmentable", True)).capabilities

    def prep_stages(self, engine: Any, stages: _ToyStages, execution: ExecutionSpec) -> Sequence[StatefulStage]:
        del engine, execution
        return [StatefulStage(fn=_Featurize)] if stages.featurize else []

    def engine_binding(self, engine: EngineSpec, stages: Any, execution: ExecutionSpec) -> EngineBinding:
        del stages, execution
        return EngineBinding(
            engine_args=engine.engine_kwargs,
            map_batches_kwargs={"num_gpus": 1},
        )

    def post_stages(self, engine: Any, stages: _ToyStages, execution: ExecutionSpec) -> Sequence[StatefulStage]:
        del engine, execution
        return [StatefulStage(fn=_TagWriter, update_row=False)] if stages.write else []

    def create_engine(self, engine_args: Mapping[str, Any]) -> Engine:
        engine_cls = _FailingEngine if engine_args.get("fail") else ToyEuclideanEngine
        engine = engine_cls(segmentable=engine_args.get("segmentable", True))
        self.created.append(engine)
        return engine

    def to_row(self, row: Mapping[str, Any], result: CandidateSet, elapsed: float) -> dict[str, Any]:
        [kept] = result.candidates
        return {
            "x": kept.payload.tolist(),
            "score": kept.metrics["score"],
            "metrics": dict(kept.metrics),
            "provenance": dict(kept.provenance),
            "time_taken": elapsed,
        }

    def result_metrics(self, row: Mapping[str, Any]) -> dict[str, float]:
        if "metrics" in row:
            return {k: float(v) for k, v in row["metrics"].items()}
        return {"score": float(row["score"])}


class _ToyPhaseAdapter(_ToyAdapter):
    name = "toy_phase"

    def capabilities(self, engine: EngineSpec) -> Capabilities:
        del engine
        return ToyPhaseSpaceEngine().capabilities

    def create_engine(self, engine_args: Mapping[str, Any]) -> Engine:
        del engine_args
        return ToyPhaseSpaceEngine()


@pytest.fixture(autouse=True)
def toy_adapter() -> Any:
    register_adapter(_ToyAdapter)
    register_adapter(_ToyPhaseAdapter)
    _ToyAdapter.created.clear()
    _TagWriter.written.clear()
    yield
    adapter_registry._REGISTRY.pop(_ToyAdapter.name, None)
    adapter_registry._REGISTRY.pop(_ToyPhaseAdapter.name, None)


def _config(
    program: Any = None,
    *,
    backend: str = "inline",
    continue_on_error: bool = True,
    scorers: dict[str, Any] | None = None,
    stages: dict[str, Any] | None = None,
    **engine: Any,
) -> WorkflowConfig:
    sections: dict[str, Any] = {
        "engine": {"family": "toy", "model_source": "toy-walk", "engine_kwargs": engine},
        "execution": {"backend": backend, "should_continue_on_error": continue_on_error},
    }
    if program is not None:
        sections["program"] = program
    if scorers is not None:
        sections["scorers"] = scorers
    if stages is not None:
        sections["stages"] = stages
    return WorkflowConfig.model_validate(sections)


def _request(input_id: str, drift: float = 0.3, **extra: Any) -> dict[str, Any]:
    return {"input_id": input_id, "drift": drift, **extra}


# Adapters and configuration ---------------------------------------------------------------------


def test_the_adapter_validates_its_own_sections() -> None:
    config = _config()
    assert isinstance(config.stages, _ToyStages) and config.stages.featurize
    assert adapters() == sorted({"design", "folding", "scoring", "toy", "toy_phase"})
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        WorkflowConfig.model_validate({"engine": {"family": "toy", "model_source": "m"}, "stages": {"writer": True}})
    with pytest.raises(ValidationError, match="unknown processor adapter 'docking'"):
        WorkflowConfig.model_validate({"engine": {"family": "docking", "model_source": "m"}})
    with pytest.raises(ValidationError):
        WorkflowConfig.model_validate({"engine": "boltz-2"})
    with pytest.raises(ValidationError):
        WorkflowConfig.model_validate({"engine": {"family": ["folding"], "model_source": "boltz-2"}})
    with pytest.raises(ValidationError, match="does not match adapter"):
        WorkflowConfig(engine=EngineSpec(family="folding", model_source="boltz-2"), stages=_ToyStages())


def test_a_name_belongs_to_one_adapter_class() -> None:
    class _Other(_ToyAdapter):
        pass

    with pytest.raises(ValueError, match="already registered"):
        register_adapter(_Other)
    register_adapter(_ToyAdapter)
    assert type(get_adapter("toy")) is _ToyAdapter


# build_workflow ---------------------------------------------------------------------------------


@pytest.mark.parametrize(("backend", "kind"), [("inline", SerialProcessor), ("pipelined", PipelinedSerialProcessor)])
def test_a_single_pass_runs_on_either_serial_executor(backend: str, kind: type) -> None:
    with build_workflow(_config(backend=backend)) as workflow:
        assert type(workflow.as_processor()) is kind
        first, second = workflow.run([_request("a"), _request("b", drift=0.9)])

    assert (first.task_id, second.task_id) == ("a", "b") and first.error is None
    assert set(first.candidates[0].metrics) == {"score"} and len(first.candidates[0].payload["x"]) == 3
    assert len(_ToyAdapter.created) == 1, "the program stage creates the engine once"


def test_prep_model_post_stage_placement_holds_by_construction() -> None:
    with build_workflow(_config(stages={"featurize": True, "write": True})) as wf:
        names = list(wf.as_processor().stages.values())
        assert [type(s) for s in names] == [StatefulStage, ProgramStage, StatefulStage]
        [res] = wf.run([_request("r0")])
    assert _TagWriter.written == ["r0"]
    assert res.candidates[0].metrics == {"score": pytest.approx(res.candidates[0].payload["score"])}


def test_best_of_n_through_the_runtime_matches_running_the_program_directly() -> None:
    program = {"kind": "best_of_n", "n": 4, "metric": "score"}
    with build_workflow(_config(program)) as workflow:
        [via_workflow] = workflow.run([_request("a")], random_seeds=[0])

    [direct] = BestOfN(n=4, metric="score").run(
        [Task("a", {"drift": 0.3, "members": 1})], ToyEuclideanEngine(), {}, RngPlan.keyed(0)
    )
    assert via_workflow.candidates[0].payload["x"] == direct.candidates[0].payload.tolist()
    assert via_workflow.candidates[0].metrics["score"] == pytest.approx(direct.candidates[0].metrics["score"])


def test_a_program_the_engine_cannot_serve_fails_before_the_engine_exists() -> None:
    beam = {"kind": "beam_search", "checkpoints": [2], "beam_width": 2, "n_branch": 2, "metric": "score"}
    with pytest.raises(CapabilityError, match="segmentable, branchable, which the toy-walk toy engine"):
        build_workflow(_config(beam, segmentable=False))
    assert _ToyAdapter.created == []


def test_program_stage_rejects_compute_by_rows_false() -> None:
    with pytest.raises(ValueError, match="compute_by_rows=True"):
        ProgramStage.create(_ToyAdapter(), {}, SinglePassSpec(), compute_by_rows=False)


def test_a_failed_stage_or_program_is_reported_on_the_request() -> None:
    with build_workflow(_config(fail=True)) as workflow:
        [diverged] = workflow.run([_request("a")])
    with build_workflow(_config()) as workflow:
        broken, fine = workflow.run([_request("b", broken=True), _request("c")])

    assert list(diverged.candidates) == [] and "the engine diverged" in diverged.error
    assert list(broken.candidates) == [] and "cannot featurize" in broken.error
    assert fine.error is None and len(fine) == 1


def test_a_failed_program_raises_unless_errors_continue() -> None:
    with (
        build_workflow(_config(fail=True, continue_on_error=False)) as workflow,
        pytest.raises(ProgramStageError) as err,
    ):
        workflow.run([_request("a")])
    assert err.value.record_ids == ["a"] and "the engine diverged" in str(err.value.__cause__)


def test_program_candidate_set_error_reaches_caller_without_calling_to_row() -> None:
    from bionemo_ir.experimental.workflows.candidates import CandidateSet
    from bionemo_ir.experimental.workflows.contracts import Program

    class _ReturningErrorProgram(Program):
        requires = Capabilities()

        def run(self, tasks, engines, scorers, rng):
            del engines, scorers, rng
            return [CandidateSet(task.task_id, [], error="program reported failure") for task in tasks]

    class _ReturningErrorSpec(SinglePassSpec):
        def build(self) -> Program:
            return _ReturningErrorProgram()

    class _StrictToRowAdapter(_ToyAdapter):
        name = "toy_strict_to_row"
        to_row_calls = 0

        def to_row(self, row, result, elapsed):
            type(self).to_row_calls += 1
            return self.kept_payload(result)

    register_adapter(_StrictToRowAdapter)
    try:
        cfg_continue = WorkflowConfig(
            engine=_ToyEngineSpec(family="toy_strict_to_row", model_source="toy-walk"),
            program=_ReturningErrorSpec(),
            execution=ExecutionSpec(backend="inline", should_continue_on_error=True),
        )
        with build_workflow(cfg_continue) as workflow:
            [failed] = workflow.run([_request("a")])
        assert failed.candidates == []
        assert failed.error == "program reported failure"
        assert _StrictToRowAdapter.to_row_calls == 0

        cfg_raise = WorkflowConfig(
            engine=_ToyEngineSpec(family="toy_strict_to_row", model_source="toy-walk"),
            program=_ReturningErrorSpec(),
            execution=ExecutionSpec(backend="inline", should_continue_on_error=False),
        )
        with (
            build_workflow(cfg_raise) as workflow,
            pytest.raises(ProgramStageError) as err,
        ):
            workflow.run([_request("b")])
        assert err.value.record_ids == ["b"]
        assert "program reported failure" in str(err.value.__cause__)
        assert _StrictToRowAdapter.to_row_calls == 0
    finally:
        adapter_registry._REGISTRY.pop("toy_strict_to_row", None)


# Configured scorers, nested workflows, multi-engine Cascade/Rounds -------------------------------


def _dummy_structure() -> ResolvedStructure:
    encoded = EncodedStructure(
        coordinates=torch.zeros((1, 1, 3)).numpy(),
        atom_mask=torch.ones((1, 1), dtype=torch.bool).numpy(),
        residue_type_indices=torch.zeros(1, dtype=torch.int64).numpy(),
        atom_type_indices=torch.zeros((1, 1), dtype=torch.int64).numpy(),
        source_token_indices=torch.zeros(1, dtype=torch.int64).numpy(),
    )
    return ResolvedStructure(
        encoded=encoded,
        residues=(ResidueIdentity(0, ResTypes.A, "A", PolymerType.PROTEIN),),
        atoms=((AtomIdentity(0, AtomTypes.CA, "C"),),),
    )


class _LifecycleOracle(OracleProvider):
    def __init__(self) -> None:
        self.setup_calls = 0
        self.teardown_calls = 0
        self.batches = 0

    @property
    def name(self) -> str:
        return "lifecycle"

    def setup(self) -> None:
        self.setup_calls += 1

    def teardown(self) -> None:
        self.teardown_calls += 1

    def run(self, requests: Sequence[OracleRequest]) -> Sequence[OracleResponse]:
        self.batches += 1
        return [
            OracleResponse(
                r.request_id,
                OracleStatus.OK,
                metrics={"energy": -float(r.metadata["x"].norm())},
            )
            for r in requests
        ]


def _oracle_request(candidate: Candidate) -> OracleRequest:
    return OracleRequest(candidate.candidate_id, _dummy_structure(), metadata={"x": candidate.payload})


class _ScaleScore(ScoreEngine):
    def evaluate(self, prepared: Any) -> Mapping[str, float]:
        return {"neg_sum": -float(prepared.abs().sum())}


@pytest.mark.parametrize("outer_backend", ["inline", "pipelined"])
@pytest.mark.parametrize("inner_backend", ["inline", "pipelined"])
def test_workflow_config_scorers_run_end_to_end_and_close_with_workflow(outer_backend: str, inner_backend: str) -> None:
    """Real nested WorkflowScorer + OracleScorer + EngineScorer + HeadScorer inside ProgramStageUDF."""
    oracle = _LifecycleOracle()
    nested_cfg = WorkflowConfig(
        engine=_ToyEngineSpec(family="toy", model_source="toy-refold"),
        program=SinglePassSpec(),
        execution=ExecutionSpec(backend=inner_backend, should_continue_on_error=True),
    )

    def to_nested_req(candidate: Candidate) -> dict[str, Any]:
        return {"input_id": candidate.candidate_id, "drift": float(candidate.payload[0].abs())}

    cfg = _config(
        program=BestOfNSpec(n=3, metric="nested.score"),
        backend=outer_backend,
        scorers={
            "head": HeadScorerSpec(source="score"),
            "eng": EngineScorerSpec(engine=_ScaleScore()),
            "ora": OracleScorerSpec(provider=oracle, to_request=_oracle_request),
            "nested": WorkflowScorerSpec(workflow=nested_cfg, to_request=to_nested_req),
        },
    )
    with build_workflow(cfg) as wf:
        [res1] = wf.run([_request("a")])
        [res2] = wf.run([_request("b")])
        assert oracle.setup_calls == 1 and oracle.teardown_calls == 0
    # Closing the workflow tears down the OracleProvider and nested scorer workflow.
    assert oracle.teardown_calls == 1
    assert oracle.batches == 2
    assert {"head", "eng.neg_sum", "ora.energy", "nested.score"} <= set(res1.candidates[0].metrics)
    assert res2.error is None


def test_workflow_config_cascade_and_rounds_with_named_engines() -> None:
    cfg = WorkflowConfig(
        adapter="toy",
        engines={
            "gen": _ToyEngineSpec(family="toy", model_source="euc"),
            "polish": _ToyEngineSpec(family="toy_phase", model_source="phase"),
        },
        program=CascadeSpec(
            steps=(
                CascadeStepSpec(name="sample", program=BestOfNSpec(n=3, metric="score"), engine="gen"),
                CascadeStepSpec(name="rescore", program=RescoreSpec(), scorer_names=("h",)),
            )
        ),
        scorers={"h": HeadScorerSpec(source="score")},
        execution=ExecutionSpec(backend="inline"),
    )
    # Round-trip the multi-engine CascadeSpec through JSON.
    reloaded = WorkflowConfig.model_validate_json(cfg.model_dump_json())
    with build_workflow(reloaded) as wf:
        [res] = wf.run([_request("r")])
    assert res.candidates[0].metrics["h"] == pytest.approx(res.candidates[0].metrics["score"])

    rounds_cfg = _config(program=RoundsSpec(program=SinglePassSpec(), max_rounds=3, metric="score", keep=1))
    reloaded_rounds = WorkflowConfig.model_validate_json(rounds_cfg.model_dump_json())
    with build_workflow(reloaded_rounds) as wf:
        [res] = wf.run([_request("r")])
    assert len(res.candidates) == 1 and "round" in res.candidates[0].payload["provenance"]


def test_multi_engine_program_stage_aggregates_map_batches_kwargs_across_all_bindings() -> None:
    from dataclasses import dataclass

    from bionemo_ir.experimental.workflows.adapter import EngineBinding

    @dataclass
    class _Pool:
        min_size: int | None
        max_size: int | None

    class _LightAdapter(_ToyAdapter):
        name = "toy_light_res"

        def engine_binding(self, engine: Any, stages: Any, execution: Any) -> EngineBinding:
            base = super().engine_binding(engine, stages, execution)
            return EngineBinding(
                engine_args=base.engine_args,
                map_batches_kwargs={
                    "num_cpus": 1,
                    "memory": 100,
                    "batch_size": 8,
                    "max_concurrency": 8,
                    "zero_copy_batch": True,
                    "compute": _Pool(min_size=3, max_size=4),
                    "runtime_env": {"env_vars": {"PRIMARY": "1"}},
                },
            )

    class _HeavyAdapter(_ToyAdapter):
        name = "toy_heavy_res"

        def engine_binding(self, engine: Any, stages: Any, execution: Any) -> EngineBinding:
            base = super().engine_binding(engine, stages, execution)
            return EngineBinding(
                engine_args=base.engine_args,
                map_batches_kwargs={
                    "num_gpus": 1.0,
                    "num_cpus": 4,
                    "memory": 800,
                    "batch_size": 2,
                    "max_concurrency": 3,
                    "zero_copy_batch": False,
                    "accelerator_type": "H100",
                    "compute": _Pool(min_size=1, max_size=2),
                    "runtime_env": {"env_vars": {"SECONDARY": "2", "PRIMARY": "ignored"}, "pip": ["pkg"]},
                },
            )

    register_adapter(_LightAdapter)
    register_adapter(_HeavyAdapter)
    try:
        cfg = WorkflowConfig(
            adapter="toy_light_res",
            engines={
                "first": _ToyEngineSpec(family="toy_light_res", model_source="euc"),
                "second": _ToyEngineSpec(family="toy_heavy_res", model_source="euc"),
            },
            program=CascadeSpec(
                steps=(
                    CascadeStepSpec(name="a", program=SinglePassSpec(), engine="first"),
                    CascadeStepSpec(name="b", program=SinglePassSpec(), engine="second"),
                )
            ),
            execution=ExecutionSpec(backend="inline"),
        )
        with build_workflow(cfg) as wf:
            stage = wf.as_processor().get_stage_by_name("ProgramStage")
            kwargs = stage.map_batches_kwargs
        assert kwargs == {
            "num_gpus": 1.0,
            "num_cpus": 4,
            "memory": 800,
            "batch_size": 2,
            "max_concurrency": 3,
            "zero_copy_batch": False,
            "accelerator_type": "H100",
            "compute": _Pool(min_size=2, max_size=2),
            "runtime_env": {"env_vars": {"PRIMARY": "1", "SECONDARY": "2"}, "pip": ["pkg"]},
        }
    finally:
        adapter_registry._REGISTRY.pop("toy_light_res", None)
        adapter_registry._REGISTRY.pop("toy_heavy_res", None)


def test_rescore_workflow_without_engine() -> None:
    class _PassThroughPrep(StatefulStageUDF):
        async def udf_for_item(self, row: dict[str, Any]) -> dict[str, Any]:
            return {
                "candidates": [
                    Candidate("c0", payload=torch.tensor([row["record"]["drift"]]), metrics={"raw": 2.5, "score": 2.5})
                ]
            }

    class _PrepOnlyAdapter(_ToyAdapter):
        name = "prep_only"

        def prep_stages(self, engine: Any, stages: Any, execution: Any) -> Sequence[StatefulStage]:
            del engine, stages, execution
            return [StatefulStage(fn=_PassThroughPrep)]

        def to_task(self, row: Mapping[str, Any]) -> Task:
            return Task(task_id=str(row["__record_id"]), candidates=row["candidates"])

    register_adapter(_PrepOnlyAdapter)
    try:
        cfg = WorkflowConfig(
            adapter="prep_only",
            program=RescoreSpec(),
            scorers={"renamed": HeadScorerSpec(source="raw")},
            execution=ExecutionSpec(backend="inline"),
        )
        with build_workflow(cfg) as wf:
            [res] = wf.run([_request("r0")])
        assert res.candidates[0].metrics["renamed"] == 2.5
    finally:
        adapter_registry._REGISTRY.pop("prep_only", None)


# Stage error hardening & FileContentCache bounds ------------------------------------------------


def test_stateful_stage_handles_none_error_col_and_strips_error_payloads_on_replace() -> None:
    class _FailFirst(StatefulStageUDF):
        async def udf_for_item(self, row: dict[str, Any]) -> dict[str, Any]:
            if row["record"]["bad"]:
                raise ValueError("bad input")
            return {"val": 10}

    class _ReplaceTerminal(StatefulStageUDF):
        pack_output = False
        update_row = False

        async def udf_for_item(self, row: dict[str, Any]) -> dict[str, Any]:
            return {"out": row["val"] * 2}

        def on_row_error(self, row: dict[str, Any], error: Exception) -> dict[str, Any]:
            return {"out": None}

    proc = SerialProcessor(
        ProcessorConfig(),
        [StatefulStage(fn=_FailFirst), StatefulStage(fn=_ReplaceTerminal, update_row=False)],
    )
    rows = proc([{"record": {"bad": True}, "__record_id": "bad"}, {"record": {"bad": False}, "__record_id": "ok"}])
    # Error row must not leak 'record' into the terminal flattened row of valid rows.
    assert "record" not in rows[1]
    assert rows[1]["out"] == 20 and rows[0]["out"] is None
    assert "ValueError: bad input" in rows[0]["__inference_error__"]["error_msg"]

    # Explicit INFERENCE_ERROR_COLUMN: None must not raise TypeError.
    udf = _FailFirst()
    out = asyncio.run(
        SerialProcessor._run_udf(
            udf,
            {"record": [{"bad": False}], "__record_id": ["x"], "__inference_error__": [None]},
        )
    )
    assert out["__inference_error__"] == [{"error_msg": None, "traceback": None}]


def test_file_content_cache_evicts_lru_entries() -> None:
    cache = FileContentCache(max_entries=2, max_chars=20)
    cache.cache_content("aaaaaa", path="/a")
    cache.cache_content("bbbbbb", path="/b")
    assert cache.get_by_path("/a") == "aaaaaa"  # touch /a -> /b is LRU
    cache.cache_content("cccccc", path="/c")
    assert cache.get_by_path("/b") is None
    assert cache.get_by_path("/a") == "aaaaaa"
    assert cache.get_by_path("/c") == "cccccc"
    # Single oversized entry does not blow max_chars.
    cache.cache_content("z" * 100, path="/big")
    assert cache.get_by_path("/big") is None
    assert cache.stats["unique_contents"] <= 2


# Workflow --------------------------------------------------------------------------------------


class _Rows:
    """Stands in for a processor: returns prepared rows, in reverse order, and records its input."""

    def __init__(self, outputs: dict[str, dict]) -> None:
        self.outputs = outputs
        self.seen: list[dict] = []

    def __call__(self, rows: list[dict]) -> list[dict]:
        self.seen = rows
        return [self.outputs[row["__record_id"]] for row in reversed(rows) if row["__record_id"] in self.outputs]


def _workflow(outputs: dict[str, dict], *, continue_on_error: bool = True) -> tuple[Workflow, _Rows]:
    processor = _Rows(outputs)
    return Workflow(_config(continue_on_error=continue_on_error), get_adapter("toy"), processor), processor


def test_run_checks_ids_and_seeds() -> None:
    workflow, processor = _workflow({"a": {"__record_id": "a", "score": 1}, "b": {"__record_id": "b", "score": 2}})
    with pytest.raises(ValueError, match="request 0 needs a non-empty string id in its `input_id` field, got None"):
        workflow.run([{"drift": 0.3}])
    with pytest.raises(ValueError, match="request 1 needs a non-empty string id in its `input_id` field, got ''"):
        workflow.run([_request("a"), _request("")])
    with pytest.raises(ValueError, match="distinct id"):
        workflow.run([_request("a"), _request("a")])
    with pytest.raises(ValueError, match="2 seeds for 1 requests"):
        workflow.run([_request("a")], random_seeds=[1, 2])

    workflow.run([_request("a"), _request("b")], random_seeds=[7, 8])
    assert [row["random_seed"] for row in processor.seen] == [7, 8]


def test_a_request_without_an_output_row_is_reported() -> None:
    workflow, _ = _workflow({})
    [result] = workflow.run([_request("a")])
    assert list(result.candidates) == [] and "no row" in result.error


def test_as_scorer_requires_continue_on_error_and_a_name() -> None:
    workflow, _ = _workflow({}, continue_on_error=False)
    with pytest.raises(ValueError, match="should_continue_on_error"):
        workflow.as_scorer("walk", _request_for)
    valid, _ = _workflow({})
    with pytest.raises(ValueError, match="must not be empty"):
        valid.as_scorer("", _request_for)


def _request_for(candidate: Candidate) -> dict[str, Any]:
    return _request(candidate.candidate_id)


def test_a_workflow_scores_the_candidates_of_another_program() -> None:
    """BestOfN over one engine keeps the member that a nested workflow scores highest."""
    targets = []

    def to_request(candidate: Candidate) -> dict[str, Any]:
        targets.append(candidate.conditioning["target"])
        return _request(candidate.candidate_id)

    workflow, _ = _workflow({f"t_{k}": {"__record_id": f"t_{k}", "score": k / 10} for k in range(4)})
    [result] = BestOfN(n=4, metric="walk.score").run(
        [Task("t", {"members": 1}, conditioning={"target": "A"})],
        ToyEuclideanEngine(),
        {"walk": workflow.as_scorer("walk", to_request)},
        RngPlan.keyed(seed=0),
    )

    assert result.candidates[0].candidate_id == "t_3"
    assert targets == ["A"] * 4, "the scorer sees the task's conditioning on every candidate"


def test_close_stops_a_pipelined_processor() -> None:
    processor = MagicMock(spec=PipelinedSerialProcessor)
    with Workflow(_config(), get_adapter("toy"), processor):
        pass
    processor.close.assert_called_once_with()


def test_run_refuses_an_override_the_adapter_does_not_take() -> None:
    workflow, processor = _workflow({"a": {"__record_id": "a", "score": 1}})

    with pytest.raises(ValueError, match=r"takes no per-request override \['runtime_args'\]; it takes none"):
        workflow.run([_request("a")], overrides={"runtime_args": {"steps": 2}})
    with pytest.raises(ValueError, match=r"takes no per-request override \['runtime_args'\]; it takes none"):
        workflow.run([], overrides={"runtime_args": {"steps": 2}})
    with pytest.raises(ValueError, match="got 2 overrides for 1 requests"):
        workflow.run([_request("a")], overrides=[None, None])
    with pytest.raises(ValueError, match="overrides must be a mapping or sequence of mappings"):
        workflow.run([_request("a")], overrides="x")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="overrides must be a mapping or None"):
        workflow.run([_request("a")], overrides=[123])  # type: ignore[list-item]
    assert processor.seen == [] or all("__runtime_args__" not in row for row in processor.seen)

    workflow.run([_request("a")], overrides=[None])
    workflow.run([_request("a")], overrides={})
    assert all("__runtime_args__" not in row for row in processor.seen), "no override puts no column on a row"
