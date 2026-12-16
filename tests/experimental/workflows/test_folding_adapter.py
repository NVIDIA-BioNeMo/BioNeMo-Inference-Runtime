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

"""The folding adapter on CPU, without model weights and without Ray.

The folding stage builders are replaced by recorders where needed, so these tests check what
``FoldingAdapter`` provides: its configuration, ``prep -> model -> post`` placement, the engine it
loads, and the rows and metrics it reads and writes.
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from pydantic import ValidationError

from bionemo_ir.data.columns import CANDIDATES_COLUMN, CONSIDERED_COLUMN
from bionemo_ir.data.schemas import InputRequest, Polymer
from bionemo_ir.experimental.workflows import (
    SEED_PROVENANCE,
    BestOfNSpec,
    Candidate,
    CandidateSet,
    CapabilityError,
    ExecutionSpec,
    ProgramSpec,
    ProgramStage,
    ProgramStageUDF,
    RescoreSpec,
    SinglePassSpec,
    Workflow,
    WorkflowConfig,
    build_workflow,
    get_adapter,
    stage_seconds,
)
from bionemo_ir.experimental.workflows import workflow as build_module
from bionemo_ir.experimental.workflows.processor import PipelinedSerialProcessor, ProcessorConfig, SerialProcessor
from bionemo_ir.experimental.workflows.processor import utils as processor_utils
from bionemo_ir.experimental.workflows.stage import StatefulStage, StatefulStageUDF
from bionemo_ir.experimental.workflows.tasks.folding import (
    FoldingAdapter,
    FoldingEngine,
    FoldingEngineSpec,
    FoldingStagesSpec,
)
from bionemo_ir.experimental.workflows.tasks.folding import adapter as adapter_module
from bionemo_ir.experimental.workflows.tasks.folding.stages import ParserStage, WriterStage
from bionemo_ir.experimental.workflows.tasks.folding.stages import engine_stage as stable_engine_stage
from bionemo_ir.experimental.workflows.tasks.folding.stages.configs import WriterStageConfig
from bionemo_ir.experimental.workflows.tasks.folding.stages.writer_stage import WriterUDF
from tests.common.test_utils.basic import files_under
from tests.common.test_utils.synthetic_folding_outputs import multi_polymer_folding, of3_mappings


def _config(
    program: ProgramSpec | dict[str, object] | None = None,
    execution: ExecutionSpec | None = None,
    stages: FoldingStagesSpec | dict[str, Any] | None = None,
) -> WorkflowConfig:
    """A Boltz-2 workflow with the given sections; an omitted section keeps its default."""
    sections = {"program": program, "execution": execution, "stages": stages}
    return WorkflowConfig(
        engine=FoldingEngineSpec(model_source="boltz-2"), **{k: v for k, v in sections.items() if v is not None}
    )


def _request(input_id: str) -> InputRequest:
    return InputRequest(input_id=input_id, polymers=[Polymer(chain_id="A", sequence="MKV")])


def _skip_model_resolution(monkeypatch: pytest.MonkeyPatch, engine_kwargs: dict[str, Any] | None = None) -> None:
    """Resolve neither runtime arguments nor metadata, and fix the engine kwargs when given, so no model is looked up."""
    monkeypatch.setattr(FoldingEngineSpec, "resolve_runtime_args", lambda self: dict(self.runtime_args))
    monkeypatch.setattr(FoldingEngineSpec, "resolve_metadata", lambda self: None)
    if engine_kwargs is not None:
        monkeypatch.setattr(FoldingEngineSpec, "folding_engine_kwargs", lambda self: dict(engine_kwargs))


# Configuration ---------------------------------------------------------------------------------


def test_folding_is_the_default_adapter() -> None:
    config = WorkflowConfig.model_validate({"engine": {"model_source": "boltz-2"}})
    assert config.engine.family == "folding" and type(get_adapter("folding")) is FoldingAdapter
    assert isinstance(config.engine, FoldingEngineSpec) and isinstance(config.stages, FoldingStagesSpec)
    assert config.engine.compact_confidence and config.program == SinglePassSpec()


@pytest.mark.parametrize(
    "bad",
    [
        {"programme": {"kind": "single_pass"}},
        {"engine": {"model_source": "boltz-2", "runtime_arg": {}}},
        {"execution": {"prefetc": 1}},
        {"stages": {"writers": True}},
        {"stages": {"writer": {"output_pat": "/tmp/out"}}},
        {"program": {"kind": "single_pass", "n": 2}},
    ],
    ids=["top-level", "engine", "execution", "stages", "stage-dict", "program"],
)
def test_unknown_fields_are_errors(bad: dict) -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        WorkflowConfig.model_validate({"engine": {"model_source": "boltz-2"}, **bad})


def test_the_program_kind_selects_its_spec() -> None:
    config = WorkflowConfig.model_validate(
        {"engine": {"model_source": "boltz-2"}, "program": {"kind": "best_of_n", "n": 3, "metric": "ptm"}}
    )
    assert config.program == BestOfNSpec(n=3, metric="ptm")
    with pytest.raises(ValidationError):
        _config(program={"kind": "beam_search"})
    # A state of several rows holds more than n members, so the spec no longer bounds keep by n.
    assert BestOfNSpec(n=2, metric="ptm", keep=3).keep == 3


def test_a_folding_workflow_keeps_one_member_unless_the_program_keeps_several() -> None:
    assert _config(program=BestOfNSpec(n=4, metric="plddt_mean")).program.keep == 1
    assert _config(program=BestOfNSpec(n=4, metric="ptm", keep=2)).program.keep == 2, "independent samples"
    with pytest.raises(ValidationError, match="reads one structure per forward, so SinglePass cannot keep 3"):
        _config(program=SinglePassSpec(metric="ptm", keep=3))


def test_the_config_round_trips_through_json() -> None:
    for writer in (
        {"output_path": "/tmp/out", "format": "cif"},
        WriterStageConfig(output_path="/tmp/out", format="cif"),
    ):
        config = WorkflowConfig(
            engine=FoldingEngineSpec(model_source="boltz-2", runtime_args={"recycling_steps": 3}),
            program=BestOfNSpec(n=4, metric="ptm"),
            stages=FoldingStagesSpec(writer=writer),
            execution=ExecutionSpec(backend="inline", concurrency=(1, 2)),
        )
        assert WorkflowConfig.model_validate_json(config.model_dump_json()) == config


def test_invalid_stage_and_execution_settings_fail_on_construction() -> None:
    with pytest.raises(ValidationError, match="min > max"):
        _config(execution=ExecutionSpec(concurrency=(3, 2)))
    with pytest.raises(ValidationError, match="got bool"):
        _config(execution=ExecutionSpec(concurrency=(True, 2)))
    with pytest.raises(ValidationError, match="got bool"):
        _config(execution={"batch_size": True})
    with pytest.raises(ValidationError, match="got bool"):
        ProcessorConfig(concurrency=True)
    with pytest.raises(ValidationError, match="got bool"):
        BestOfNSpec(n=True, metric="ptm")
    with pytest.raises(ValidationError, match="Unsupported writer format"):
        _config(stages={"writer": {"format": "xyz"}})
    with pytest.raises(ValidationError, match="Unsupported writer format"):
        _config(stages=FoldingStagesSpec(writer=WriterStageConfig(format="xyz")))
    with pytest.raises(ValidationError, match="min > max"):
        _config(stages={"engine": {"compute": (3, 2)}})
    with pytest.raises(ValidationError, match="num_gpus must be positive"):
        _config(stages={"engine": {"num_gpus": 0}})
    with pytest.raises(ValidationError, match="cannot be False"):
        _config(stages={"writer": False})
    with pytest.raises(ValidationError, match="enabled=False is not supported"):
        _config(stages=FoldingStagesSpec(writer=WriterStageConfig(enabled=False)))


def test_switching_off_the_writer_says_how_to_write_no_file() -> None:
    hint = r"set stages.writer.output_path=None"
    with pytest.raises(ValidationError, match=hint):
        _config(stages={"writer": False})
    with pytest.raises(ValidationError, match=hint):
        _config(stages=FoldingStagesSpec(writer=WriterStageConfig(enabled=False)))
    with pytest.raises(ValidationError, match=r"always run \[type=value_error"):
        _config(stages={"parser": False})


def test_a_writer_without_an_output_path_renders_each_structure_and_writes_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    res_types, atom_types = of3_mappings()
    writer = WriterUDF(
        compute_by_rows=True,
        drop_keys=[],
        expected_input_keys=[],
        update_row=False,
        mappings={"res_type_mapping": res_types, "atom_type_mapping": atom_types},
        format="cif",
        output_path=None,
    )
    output = multi_polymer_folding()
    row = {
        "__record_id": "r",
        "__idx_in_batch": 0,
        CANDIDATES_COLUMN: [{"candidate_id": "r", "payload": dict(output), "metrics": {}, "provenance": {}}],
        **output,
    }

    result = asyncio.run(writer.udf_for_item(row))

    assert result["output_path"] is None and json.loads(result["output_paths"]) == {"cif": None}
    assert "_atom_site" in result["output_raw"] and "ptm" in json.loads(result["scores"])
    assert files_under(tmp_path) == []


# Stages ----------------------------------------------------------------------------------------


@pytest.fixture
def recorded_build(monkeypatch: pytest.MonkeyPatch) -> dict[str, list]:
    """Skip runtime-argument and metadata resolution; record prep, engine binding and post."""
    calls: dict[str, list] = {"prep": [], "post": []}
    parser = ParserStage()
    writer = WriterStage(fn_constructor_kwargs={"mappings": {}, "output_path": None, "format": "cif"})

    def prep_stages(self: FoldingAdapter, engine: FoldingEngineSpec, stages: Any, execution: ExecutionSpec) -> list:
        calls["prep"].append((engine, stages, execution))
        return [parser]

    def post_stages(self: FoldingAdapter, engine: FoldingEngineSpec, stages: Any, execution: ExecutionSpec) -> list:
        calls["post"].append((engine, stages, execution))
        return [writer]

    _skip_model_resolution(monkeypatch, {"config": "compact"})
    monkeypatch.setattr(FoldingAdapter, "prep_stages", prep_stages)
    monkeypatch.setattr(FoldingAdapter, "post_stages", post_stages)
    return calls


@pytest.mark.parametrize(("backend", "kind"), [("inline", SerialProcessor), ("pipelined", PipelinedSerialProcessor)])
def test_the_backend_selects_the_executor(recorded_build: dict[str, list], backend: str, kind: type) -> None:
    with build_workflow(_config(execution=ExecutionSpec(backend=backend, prefetch=3))) as workflow:
        processor = workflow.as_processor()
    assert type(processor) is kind
    if kind is PipelinedSerialProcessor:
        assert processor.prefetch == 3


def test_the_ray_backend_builds_the_ray_processor(
    recorded_build: dict[str, list], monkeypatch: pytest.MonkeyPatch
) -> None:
    ray_data = SimpleNamespace(ActorPoolStrategy=lambda min_size, max_size: (min_size, max_size))
    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(is_initialized=lambda: True, data=ray_data))
    monkeypatch.setitem(sys.modules, "ray.data", ray_data)
    monkeypatch.setattr(processor_utils, "get_cluster_gpu_count", lambda: 1)
    built = []

    class RayProcessor:
        def __init__(self, config: Any, stages: list) -> None:
            built.append(config)

    monkeypatch.setattr(build_module, "Processor", RayProcessor)
    workflow = build_workflow(_config(execution=ExecutionSpec(backend="ray")))

    assert isinstance(workflow.as_processor(), RayProcessor) and built[0].executor_backend == "ray"
    with pytest.raises(ValueError, match="inline"):
        workflow.as_scorer("refold", _request_for)


def test_program_stage_sits_between_prep_and_post(recorded_build: dict[str, list]) -> None:
    program = BestOfNSpec(n=4, metric="plddt_mean")
    config = _config(
        program=program,
        stages=FoldingStagesSpec(engine={"drop_keys": ["feats"]}),
        execution=ExecutionSpec(backend="inline", batch_size=2, concurrency=4),
    )
    with build_workflow(config) as workflow:
        prep, stage, writer = workflow.as_processor().stages.values()
    [(seen_engine, seen_stages, seen_execution)] = recorded_build["prep"]

    assert type(prep) is ParserStage and type(stage) is ProgramStage and type(writer) is WriterStage
    assert stage.fn is ProgramStageUDF
    assert type(stage.fn_constructor_kwargs["adapter"]) is FoldingAdapter
    assert "default" in stage.fn_constructor_kwargs["engines"]
    slot_adapter, slot_args = stage.fn_constructor_kwargs["engines"]["default"]
    assert type(slot_adapter) is FoldingAdapter
    assert slot_args == {"model": "boltz-2", "engine_kwargs": {"config": "compact"}, "runtime_args": None}
    assert stage.map_batches_kwargs == {"num_gpus": 1} and stage.drop_keys == ["feats"] and not stage.update_row
    assert seen_engine == config.engine and seen_stages == config.stages and seen_execution == config.execution


def test_execution_concurrency_propagates_to_cpu_stages(monkeypatch: pytest.MonkeyPatch) -> None:
    from ray.data import ActorPoolStrategy

    _skip_model_resolution(monkeypatch, {})
    monkeypatch.setattr(adapter_module, "get_all_residue_types", lambda model_source: [])
    monkeypatch.setattr(adapter_module, "get_all_atom_types", lambda model_source: [])
    monkeypatch.setattr(processor_utils, "get_cluster_gpu_count", lambda: 2)

    engine_spec = FoldingEngineSpec(model_source="boltz-2")
    stages_spec = FoldingStagesSpec()
    execution = ExecutionSpec(backend="ray", concurrency=(2, 4))
    cpu_defaults = adapter_module._cpu_defaults(engine_spec, execution)
    parser = adapter_module._build_parser_stage(stages_spec, execution, cpu_defaults)
    [writer] = FoldingAdapter().post_stages(engine_spec, stages_spec, execution)
    binding = FoldingAdapter().engine_binding(engine_spec, stages_spec, execution)
    assert parser.map_batches_kwargs["compute"] == ActorPoolStrategy(min_size=2, max_size=4)
    assert writer.map_batches_kwargs["compute"] == ActorPoolStrategy(min_size=2, max_size=4)
    assert binding.map_batches_kwargs["compute"] == ActorPoolStrategy(min_size=2, max_size=2)


@pytest.mark.parametrize(
    ("model", "program", "missing"),
    [
        ("alphafold2_1", {"kind": "best_of_n", "n": 2, "metric": "ptm"}, "BestOfN requires context_rng"),
        ("boltz-2", {"kind": "partial", "t": 0.5}, "Partial requires partial"),
        (
            "boltz-2",
            {"kind": "beam_search", "checkpoints": [2], "beam_width": 2, "n_branch": 2, "metric": "ptm"},
            "BeamSearch requires segmentable, branchable",
        ),
    ],
    ids=["best_of_n-deterministic-model", "partial", "beam_search"],
)
def test_an_unsupported_program_fails_before_anything_loads(
    monkeypatch: pytest.MonkeyPatch, model: str, program: dict, missing: str
) -> None:
    monkeypatch.setattr(FoldingEngineSpec, "resolve_runtime_args", MagicMock(side_effect=AssertionError("resolved")))
    config = WorkflowConfig(engine=FoldingEngineSpec(model_source=model), program=program)
    with pytest.raises(CapabilityError, match=f"{missing}, which the {model} folding engine does not declare"):
        build_workflow(config)


def test_pinned_sampling_seed_reports_why_context_rng_is_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(FoldingEngineSpec, "resolve_runtime_args", MagicMock(side_effect=AssertionError("resolved")))
    config = WorkflowConfig(
        engine=FoldingEngineSpec(model_source="boltz-2", runtime_args={"sampling_seed": 7}),
        program={"kind": "best_of_n", "n": 2, "metric": "ptm"},
    )
    with pytest.raises(CapabilityError, match=r"with pinned sampling_seed"):
        build_workflow(config)


def test_capabilities_checks_merged_default_runtime_args(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(adapter_module, "get_default_runtime_args", lambda model: {"sampling_seed": 9})
    caps = FoldingAdapter().capabilities(FoldingEngineSpec(model_source="boltz-2"))
    assert caps.context_rng is False


# Engine, rows and metrics ----------------------------------------------------------------------


def test_the_engine_loads_as_the_stable_stage_loads_it(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = MagicMock()
    load = MagicMock(return_value=engine)
    monkeypatch.setattr(stable_engine_stage, "FoldingEngine", load)
    for name in ("get_model_class", "get_postprocessor", "EngineConfig", "DeviceConfig"):
        monkeypatch.setattr(stable_engine_stage, name, MagicMock())
    monkeypatch.setattr(stable_engine_stage, "get_engine_class", lambda model: None)

    created = FoldingAdapter().create_engine({"model": "m", "engine_kwargs": {}, "runtime_args": {"steps": 2}})

    assert created is engine and load.call_args.kwargs == {"runtime_args": {"steps": 2}}


def test_a_folding_row_is_the_kept_output_timed_as_the_stable_stage_times_it() -> None:
    output = {"coords": 1, "model_inference_time": 1.5}
    result = CandidateSet("r", [Candidate("r", payload=output)])
    row = {"stage_timing_s": {"ParserUDF": 0.1}, "feats": 1}

    assert FoldingAdapter().to_row(row, result, elapsed=2.0) == {
        "coords": 1,
        "model_inference_time": 1.5,
        CONSIDERED_COLUMN: 1,
        CANDIDATES_COLUMN: [
            {
                "candidate_id": "r",
                "payload": output,
                "metrics": {},
                "provenance": {},
                "conditioning": {},
            }
        ],
        "time_taken": 2.0,
        "stage_timing_s": {"ParserUDF": 0.1, "FoldingEngine": 1.5},
    }


def test_a_folding_row_lists_any_number_of_candidates_so_a_derived_adapter_may_keep_several() -> None:
    kept = [Candidate(name, payload={"coords": index}, provenance={"seed": index}) for index, name in enumerate("ab")]
    row = FoldingAdapter().to_row({}, CandidateSet("r", kept, considered=2), elapsed=2.0)
    assert [entry["candidate_id"] for entry in row[CANDIDATES_COLUMN]] == ["a", "b"] and row["coords"] == 0
    assert FoldingAdapter().to_row({}, CandidateSet("r", []), elapsed=2.0)[CANDIDATES_COLUMN] == []


def test_the_stock_writer_refuses_a_row_that_lists_no_structure() -> None:
    writer = WriterUDF(
        compute_by_rows=True, drop_keys=[], expected_input_keys=[], update_row=False, mappings={}, format="pdb"
    )
    with pytest.raises(ValueError, match="no structure to write: the program kept none"):
        asyncio.run(writer.udf_for_item({CANDIDATES_COLUMN: []}))


def test_the_default_seed_a_configuration_pins_is_the_one_a_seedless_request_takes() -> None:
    adapter = FoldingAdapter()
    assert adapter.configured_seed(_config()) is None
    pinned = _config(stages={"feature_generator": {"init_context": {"random_seed": 42}}})
    assert adapter.configured_seed(pinned) == 42
    both = _config(
        stages={
            "tokenizer": {"init_context": {"random_seed": 7}},
            "feature_generator": {"init_context": {"random_seed": 42}},
        }
    )
    assert adapter.configured_seed(both) == 7, "the tokenizer's context wins, as it does when the stages are built"


def _stub_engine(monkeypatch: pytest.MonkeyPatch, execute: Any, execute_samples: Any = None) -> list[dict]:
    """Make the folding adapter create a ``FoldingEngine`` whose ``execute`` is ``execute``.

    The engine keeps every sample, through ``execute_samples``, when the configuration asked for ``all_samples``.
    """
    seen: list[dict] = []

    class _Seeded:
        def forward(self, batch: dict, sampling_seed: int | None = None) -> dict:  # pragma: no cover
            raise AssertionError

    def create(self: FoldingAdapter, engine_args: dict) -> FoldingEngine:
        engine = FoldingEngine.__new__(FoldingEngine)
        engine.model_cls, engine.runtime_args = _Seeded, {}
        kwargs = engine_args.get("engine_kwargs", {})
        engine.config = SimpleNamespace(
            all_samples=bool(kwargs.get("all_samples")), keep_extras=bool(kwargs.get("keep_extras"))
        )
        engine.execute = lambda batch: seen.append(batch) or execute(batch)  # type: ignore[method-assign]
        if execute_samples is not None:
            engine.execute_samples = lambda batch: seen.append(batch) or execute_samples(batch)  # type: ignore[method-assign]
        return engine

    monkeypatch.setattr(FoldingAdapter, "create_engine", create)
    return seen


def _udf(program: ProgramSpec) -> ProgramStageUDF:
    return ProgramStageUDF(
        compute_by_rows=True,
        drop_keys=[],
        expected_input_keys=[],
        update_row=False,
        adapter=FoldingAdapter(),
        engine_args={},
        program=program,
    )


def _rows(udf: ProgramStageUDF, rows: list[dict]) -> list[dict]:
    async def collect() -> list[dict]:
        return [row async for row in udf.udf_for_rows(rows)]

    return asyncio.run(collect())


def test_a_single_pass_writes_the_engine_output_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    output = {"coords": 1}
    seen = _stub_engine(monkeypatch, lambda batch: output)
    row = {"__record_id": "r", "__idx_in_batch": 0, "feats": 1}

    [written] = _rows(_udf(SinglePassSpec()), [row])

    assert seen == [row], "the row reaches the engine unchanged"
    assert written["coords"] == 1 and written["__idx_in_batch"] == 0
    assert written["__inference_error__"] == {"error_msg": None, "traceback": None}


def test_best_of_n_members_get_their_own_seeds_per_request(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _stub_engine(monkeypatch, lambda batch: {"ptm": (batch["__sampling_seed"] % 89) / 89})
    udf = _udf(BestOfNSpec(n=3, metric="ptm"))

    def seeds(row: dict) -> list[int]:
        seen.clear()
        _rows(udf, [row])
        return [batch["__sampling_seed"] for batch in seen]

    first = seeds({"__record_id": "r", "__idx_in_batch": 0, "__sampling_seed": 3})
    assert len(set(first)) == 3 and seeds({"__record_id": "r", "__idx_in_batch": 0, "__sampling_seed": 3}) == first
    unnamed = [seeds({"__record_id": None, "__idx_in_batch": i, "__sampling_seed": 0}) for i in (0, 1)]
    assert unnamed[0] != unnamed[1], "rows without __record_id are named by their batch index"


def test_result_metrics_come_from_the_writer_scores() -> None:
    scores = {"ptm": 0.8, "iptm": 1, "plddt": [90.0, 80.0], "nan_score": float("nan"), "converged": True}
    outputs = {
        "a": {"__record_id": "a", "scores": json.dumps(scores), "output_raw": "data_a"},
        "b": {"__record_id": "b", "scores": {"ptm": 0.5, "plddt": np.array([1.0, 3.0])}},
    }
    workflow = Workflow(
        _config(execution=ExecutionSpec(backend="inline")),
        get_adapter("folding"),
        lambda rows: [outputs[row["__record_id"]] for row in rows],
    )
    first, second = workflow.run([_request("a"), _request("b")])

    assert first.candidates[0].metrics == {"ptm": 0.8, "iptm": 1.0, "plddt_mean": 85.0, "plddt_max": 90.0}
    assert first.candidates[0].payload["output_raw"] == "data_a"
    assert second.candidates[0].metrics == {"ptm": 0.5, "plddt_mean": 2.0, "plddt_max": 3.0}


def _request_for(candidate: Candidate) -> InputRequest:
    return _request(candidate.candidate_id)


# Several kept samples ----------------------------------------------------------------------------


class _StampSeed(StatefulStageUDF):
    """Stands in for the feature generator, which gives the model the request's seed as ``__sampling_seed``."""

    async def udf_for_item(self, row: dict[str, Any]) -> dict[str, Any]:
        return {"__sampling_seed": row["random_seed"]}


def _extras(rank: int) -> dict[str, Any]:
    """What a postprocessor adds to the output of sample ``rank`` beyond the structure fields."""
    return {
        "gpde": 7.5 + rank,
        "best_sample_idx": rank,
        "missing_score": None,
        "pde": np.full((2, 2), 0.25 * rank, dtype=np.float32),
        "pair_chains_iptm": {"0": {"1": 0.5 + rank / 10}},
        "model_inference_time": 1.5,
    }


@pytest.fixture
def fold(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Callable[..., list[CandidateSet]]:
    """Return ``fold(program, seeds)``: an inline folding workflow with a stub engine and the stock writer.

    The engine's ``ptm`` is a function of its sampling seed, and the writer writes ``cif`` and ``pdb`` files under
    ``tmp_path``, so a test reads back what a workflow of the real stages hands the caller.
    """
    res_types, atom_types = of3_mappings()

    def writer(engine: FoldingEngineSpec) -> WriterStage:
        return WriterStage(
            fn_constructor_kwargs={
                "mappings": {"res_type_mapping": res_types, "atom_type_mapping": atom_types},
                "output_path": str(tmp_path),
                "format": ["cif", "pdb"],
                "extras": engine.keep_extras,
            }
        )

    _skip_model_resolution(monkeypatch)
    monkeypatch.setattr(
        FoldingAdapter, "prep_stages", lambda self, engine, stages, execution: [StatefulStage(fn=_StampSeed)]
    )
    monkeypatch.setattr(FoldingAdapter, "post_stages", lambda self, engine, stages, execution: [writer(engine)])
    seen = _stub_engine(
        monkeypatch,
        lambda batch: {**multi_polymer_folding(), **_extras(1), "ptm": (batch["__sampling_seed"] % 89) / 89},
        # the samples of one forward in the postprocessor's order: pTM 0.9, 0.5, 0.7 less the request's seed in 100ths
        lambda batch: [
            {**multi_polymer_folding(), **_extras(rank), "ptm": ptm - batch["__sampling_seed"] / 100}
            for rank, ptm in enumerate((0.9, 0.5, 0.7))
        ],
    )

    def fold(
        program: ProgramSpec,
        seeds: list[int | None],
        all_samples: bool = False,
        keep_extras: bool = False,
        overrides: Any = None,
    ) -> list[CandidateSet]:
        requests = [_request(name) for name in ("reqA", "reqB", "reqC")[: len(seeds)]]
        config = WorkflowConfig(
            engine=FoldingEngineSpec(
                model_source="boltz-2", compact_confidence=False, all_samples=all_samples, keep_extras=keep_extras
            ),
            program=program,
            execution=ExecutionSpec(backend="inline"),
        )
        with build_workflow(config) as workflow:
            return workflow.run(requests, random_seeds=seeds, overrides=overrides)

    fold.seen = seen  # type: ignore[attr-defined]
    return fold


def test_a_folding_workflow_by_default_writes_one_structure_named_after_its_request(
    fold: Callable[..., list[CandidateSet]], tmp_path: Path
) -> None:
    [result] = fold(SinglePassSpec(), [5])

    assert files_under(tmp_path) == ["reqA.cif", "reqA.pdb", "reqA_scores.json"]
    [only] = result.candidates
    assert only.candidate_id == "reqA" and result.considered == 1 and result.error is None
    assert only.metrics == {"ptm": 5 / 89}, "the engine ran under the request's seed"
    assert only.provenance == {SEED_PROVENANCE: 5}, "the flat row keeps the seed as a column"
    assert "random_seed" not in only.payload, "a column that describes the candidate is not its payload"


def test_a_program_that_keeps_several_samples_gets_each_one_written_and_listed(
    fold: Callable[..., list[CandidateSet]], tmp_path: Path
) -> None:
    [result] = fold(BestOfNSpec(n=3, metric="ptm", keep=2), [5])

    assert files_under(tmp_path) == sorted(
        f"reqA/reqA_{member}{suffix}" for member in (0, 2) for suffix in (".cif", ".pdb", "_scores.json")
    ), "one directory per request, one file set per kept sample"
    first, second = result.candidates
    assert (first.candidate_id, second.candidate_id) == ("reqA_0", "reqA_2") and result.considered == 3
    assert first.metrics["ptm"] > second.metrics["ptm"], "best first"
    for candidate in result.candidates:
        member = candidate.provenance["member"]
        assert candidate.provenance[SEED_PROVENANCE] == 5 and candidate.provenance["rng_mode"] == "keyed"
        assert candidate.provenance["sampling_seed"] != 5, "each member draws its own sampling seed"
        assert candidate.payload["output_path"] == str(tmp_path / f"reqA/reqA_{member}.cif")
        assert json.loads(candidate.payload["scores"])["ptm"] == pytest.approx(candidate.metrics["ptm"], abs=1e-4)
        assert (tmp_path / f"reqA/reqA_{member}_scores.json").read_text() == candidate.payload["scores"]


def test_one_kept_sample_is_named_after_its_request_whatever_the_program(
    fold: Callable[..., list[CandidateSet]], tmp_path: Path
) -> None:
    [result] = fold(BestOfNSpec(n=3, metric="ptm"), [5])

    [best] = result.candidates
    assert best.candidate_id == "reqA" and result.considered == 3, "a flat row is the request's one candidate"
    assert best.payload["output_path"] == str(tmp_path / "reqA.cif")
    assert "__program_metrics__" not in best.payload and "__provenance__" not in best.payload
    [keeps_two] = fold(BestOfNSpec(n=3, metric="ptm", keep=2), [5])
    assert dict(best.provenance) == dict(keeps_two.candidates[0].provenance), (
        "every provenance entry survives the flat row"
    )
    assert all("__program_metrics__" not in c.payload for c in keeps_two.candidates)


def test_configured_seed_refuses_bool_and_stages_ignore_explicit_none_seed() -> None:
    from bionemo_ir.experimental.workflows.tasks.folding.stages.feature_generator_stage import FeatureGeneratorUDF
    from bionemo_ir.experimental.workflows.tasks.folding.stages.tokenizer_stage import TokenizerUDF

    with pytest.raises(ValueError, match="seed must be an integer"):
        FoldingAdapter().configured_seed(_config(stages={"tokenizer": {"init_context": {"random_seed": True}}}))

    seen_tok: list[dict[str, Any]] = []
    tok = TokenizerUDF(
        compute_by_rows=True,
        drop_keys=[],
        expected_input_keys=[],
        update_row=False,
        context_generators={},
        pre_init=lambda context: seen_tok.append(dict(context)) or context,
        init_context={"random_seed": 42},
    )
    asyncio.run(tok.udf_for_item({"random_seed": None}))
    assert seen_tok == [{"random_seed": 42}]

    seen_fg: list[dict[str, Any]] = []
    fg = FeatureGeneratorUDF(
        compute_by_rows=True,
        drop_keys=[],
        expected_input_keys=[],
        update_row=False,
        feature_generators=[],
        pre_init=lambda context: seen_fg.append({k: v for k, v in context.items() if k != "_row"}) or context,
        init_context={"random_seed": 42},
    )
    asyncio.run(fg.udf_for_item({"random_seed": None}))
    assert seen_fg == [{"random_seed": 42}]


def test_requests_keep_their_samples_apart(fold: Callable[..., list[CandidateSet]], tmp_path: Path) -> None:
    first, second = fold(BestOfNSpec(n=2, metric="ptm", keep=2), [5, 6])

    assert files_under(tmp_path) == sorted(
        f"{request}/{request}_{member}{suffix}"
        for request in ("reqA", "reqB")
        for member in (0, 1)
        for suffix in (".cif", ".pdb", "_scores.json")
    )
    assert {c.provenance[SEED_PROVENANCE] for c in first.candidates} == {5}
    assert {c.provenance[SEED_PROVENANCE] for c in second.candidates} == {6}
    assert all(c.payload["output_path"].startswith(str(tmp_path / "reqB")) for c in second.candidates)


def test_the_samples_of_a_run_replay_under_their_recorded_seed(fold: Callable[..., list[CandidateSet]]) -> None:
    [first] = fold(BestOfNSpec(n=3, metric="ptm", keep=2), [None])
    seed = first.candidates[0].provenance[SEED_PROVENANCE]
    [again] = fold(BestOfNSpec(n=3, metric="ptm", keep=2), [seed])

    assert [c.candidate_id for c in again.candidates] == [c.candidate_id for c in first.candidates]
    assert [c.provenance for c in again.candidates] == [c.provenance for c in first.candidates]
    assert [c.metrics for c in again.candidates] == [c.metrics for c in first.candidates]


def test_every_diffusion_sample_of_a_forward_is_kept_when_the_engine_reads_them_out(
    fold: Callable[..., list[CandidateSet]], tmp_path: Path
) -> None:
    [result] = fold(SinglePassSpec(metric="ptm", keep=2), [5], all_samples=True)

    assert files_under(tmp_path) == sorted(
        f"reqA/reqA_{rank}{suffix}" for rank in (0, 2) for suffix in (".cif", ".pdb", "_scores.json")
    ), "the two best of three samples, one forward"
    first, second = result.candidates
    assert (first.candidate_id, second.candidate_id) == ("reqA_0", "reqA_2") and result.considered == 3
    assert first.metrics["ptm"] > second.metrics["ptm"]
    assert [c.provenance["sample_rank"] for c in result.candidates] == [0, 2]
    assert all(c.provenance[SEED_PROVENANCE] == 5 for c in result.candidates)


def test_the_default_program_keeps_all_samples_of_an_engine_that_reads_them_out(
    fold: Callable[..., list[CandidateSet]], tmp_path: Path
) -> None:
    [every] = fold(SinglePassSpec(), [5], all_samples=True)
    assert [c.candidate_id for c in every.candidates] == ["reqA_0", "reqA_1", "reqA_2"] and every.considered == 3
    assert len(files_under(tmp_path)) == 9, "three structures, each as cif, pdb and scores"

    [one] = fold(SinglePassSpec(), [5])
    assert [c.candidate_id for c in one.candidates] == ["reqA"], "without the flag a forward gives one structure"


def test_the_samples_of_one_forward_are_a_setting_of_the_engine() -> None:
    kwargs = FoldingEngineSpec(model_source="boltz-2", compact_confidence=False).folding_engine_kwargs()
    assert "all_samples" not in kwargs, "an engine that keeps the best sample is built as it always was"
    keeping = FoldingEngineSpec(model_source="boltz-2", compact_confidence=False, all_samples=True)
    assert keeping.folding_engine_kwargs()["all_samples"] is True
    assert FoldingEngineSpec.model_validate_json(keeping.model_dump_json()).all_samples is True

    config = WorkflowConfig(engine=keeping, program=SinglePassSpec(metric="ptm", keep=3))
    assert config.program.keep == 3, "an engine that reads every sample can keep several of them"


# Extras of the output --------------------------------------------------------------------------


def test_extras_stay_out_of_the_result_unless_asked_for(
    fold: Callable[..., list[CandidateSet]], tmp_path: Path
) -> None:
    [result] = fold(SinglePassSpec(), [5], all_samples=True)

    for candidate in result.candidates:
        assert "extras" not in candidate.payload and "__extras__" not in candidate.payload
        assert set(candidate.metrics) == {"ptm"}, "the default metrics are the fixed confidences"
        assert "gpde" not in (tmp_path / f"reqA/{candidate.candidate_id}_scores.json").read_text()


def test_a_postprocessors_extras_reach_every_kept_sample(fold: Callable[..., list[CandidateSet]]) -> None:
    [result] = fold(SinglePassSpec(), [5], all_samples=True, keep_extras=True)

    assert [c.candidate_id for c in result.candidates] == ["reqA_0", "reqA_1", "reqA_2"]
    for rank, candidate in enumerate(result.candidates):
        extras = candidate.payload["extras"]
        assert extras["gpde"] == 7.5 + rank and extras["best_sample_idx"] == rank, "each sample keeps its own"
        assert extras["missing_score"] is None
        assert extras["pde"] == [[0.25 * rank] * 2] * 2, "an array comes back as nested lists"
        assert extras["pair_chains_iptm"] == {"0": {"1": 0.5 + rank / 10}}
        assert "model_inference_time" not in extras, "a timing the engine adds is not a model result"
        assert not {"atom_positions", "plddt", "ptm", "output_raw"} & set(extras), "the structure fields stay out"
        assert candidate.metrics["gpde"] == 7.5 + rank and candidate.metrics["best_sample_idx"] == float(rank)
        assert "missing_score" not in candidate.metrics and "pde" not in candidate.metrics, "metrics are scalar"
        assert "__extras__" not in candidate.payload and "output_raw" in candidate.payload


def test_the_extras_of_a_lone_sample_survive_the_flat_row(fold: Callable[..., list[CandidateSet]]) -> None:
    [result] = fold(SinglePassSpec(), [5], keep_extras=True)

    [only] = result.candidates
    assert only.candidate_id == "reqA" and only.payload["extras"]["gpde"] == 8.5
    assert only.metrics["gpde"] == 8.5 and only.metrics["ptm"] == 5 / 89
    assert "__extras__" not in only.payload and "__program_metrics__" not in only.payload


def test_custom_files_follow_kept_rank_without_changing_candidate_metrics(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _skip_model_resolution(monkeypatch)
    monkeypatch.setattr(FoldingAdapter, "prep_stages", lambda *args: [StatefulStage(fn=_StampSeed)])
    samples = [{**multi_polymer_folding(), **_extras(i), "ptm": ptm} for i, ptm in enumerate((0.6, 0.4, 0.8))]
    _stub_engine(monkeypatch, lambda batch: samples[0], lambda batch: samples)
    config = WorkflowConfig(
        engine=FoldingEngineSpec(
            model_source="openfold3", compact_confidence=False, all_samples=True, keep_extras=True
        ),
        program=SinglePassSpec(metric="ptm", keep=2),
        stages=FoldingStagesSpec(
            writer={
                "output_path": str(tmp_path),
                "format": "cif",
                "file_names": {"structure": "{input_id}_pick_{rank}", "scores": None, "confidence": "quality_{stem}"},
                "write_confidence_summary": True,
                "confidence_fields": {"gpde": "error", "ptm": "quality"},
            }
        ),
        execution=ExecutionSpec(backend="inline"),
    )
    restored = WorkflowConfig.model_validate_json(config.model_dump_json())
    assert restored == config
    with build_workflow(restored) as workflow:
        [result] = workflow.run([_request("req")], random_seeds=[5])
    assert result.error is None
    assert [candidate.candidate_id for candidate in result.candidates] == ["req_2", "req_0"]
    for rank, candidate in enumerate(result.candidates):
        stem = f"req_pick_{rank}"
        assert candidate.payload["output_path"] == str(tmp_path / "req" / f"{stem}.cif")
        assert json.loads(candidate.payload["scores"])["ptm"] == candidate.metrics["ptm"]
        assert "best_sample_idx" in candidate.metrics
        summary = Path(json.loads(candidate.payload["artifact_paths"])["confidence"])
        assert summary == tmp_path / "req" / f"quality_{stem}.json"
        assert json.loads(summary.read_text()) == {
            "error": candidate.metrics["gpde"],
            "quality": candidate.metrics["ptm"],
        }
    assert not list(tmp_path.rglob("*_scores.json"))


@pytest.mark.parametrize("all_samples", [False, True])
@pytest.mark.parametrize("save_matrices", [False, True])
def test_saved_matrices_can_stay_out_of_workflow_json(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, all_samples: bool, save_matrices: bool
) -> None:
    """The public workflow passes writer options through and preserves each candidate's metrics."""
    _skip_model_resolution(monkeypatch)
    monkeypatch.setattr(FoldingAdapter, "prep_stages", lambda *args: [StatefulStage(fn=_StampSeed)])
    samples = [
        {**multi_polymer_folding(), **_extras(i), "pae": np.full((2, 2), i + 0.5, dtype=np.float32)} for i in range(2)
    ]
    _stub_engine(monkeypatch, lambda batch: samples[0], lambda batch: samples)
    config = WorkflowConfig(
        engine=FoldingEngineSpec(
            model_source="openfold3",
            compact_confidence=False,
            all_samples=all_samples,
            keep_extras=True,
        ),
        stages=FoldingStagesSpec(
            writer=WriterStageConfig(
                format="cif",
                output_path=str(tmp_path) if save_matrices else None,
                write_full_pae=True,
                write_full_pde=True,
                write_confidence_summary=True,
                inline_pair_matrices=False,
            )
        ),
        execution=ExecutionSpec(backend="inline"),
    )
    with build_workflow(config) as workflow:
        [result] = workflow.run([_request("req")], random_seeds=[5])
    assert not result.error
    assert len(result.candidates) == (2 if all_samples else 1)
    for i, candidate in enumerate(result.candidates):
        payload = candidate.payload
        scores = json.loads(payload["scores"])
        assert candidate.metrics["gpde"] == payload["extras"]["gpde"] == 7.5 + i
        if save_matrices:
            assert scores["pae"] is None and "pde" not in payload["extras"]
            paths = json.loads(payload["artifact_paths"])
            for key in ("pae", "pde"):
                with np.load(paths[key]) as arrays:
                    np.testing.assert_array_equal(arrays[key], samples[i][key])
            summary = json.loads(Path(paths["confidence"]).read_text())
            assert summary["gpde"] == 7.5 + i
        else:
            assert "artifact_paths" not in payload
            assert scores["pae"] == samples[i]["pae"].tolist()
            assert payload["extras"]["pde"] == samples[i]["pde"].tolist()


def test_extras_are_a_setting_of_the_engine_and_the_writer() -> None:
    spec = FoldingEngineSpec(model_source="boltz-2", compact_confidence=False)
    assert "keep_extras" not in spec.folding_engine_kwargs(), "an engine that keeps no extras is built as it was"
    assert spec.model_copy(update={"keep_extras": True}).folding_engine_kwargs()["keep_extras"] is True
    for keep, expected in ((False, False), (True, True)):
        engine = spec.model_copy(update={"keep_extras": keep})
        [writer] = FoldingAdapter().post_stages(engine, FoldingStagesSpec(), ExecutionSpec(backend="inline"))
        assert writer.fn_constructor_kwargs.get("extras", False) is expected


def test_an_extra_that_json_cannot_hold_fails_the_write_by_name(fold: Callable[..., list[CandidateSet]]) -> None:
    from bionemo_ir.experimental.workflows.tasks.folding.extras import extras_json

    with pytest.raises(TypeError, match="an extra of type object cannot be written as JSON"):
        extras_json({"gpde": 1.0, "handle": object()})
    assert extras_json({"ptm": 0.5}) is None, "a field of the output is not an extra"


# Per-request overrides -------------------------------------------------------------------------


def test_each_request_carries_its_own_runtime_args_and_writer_format(
    fold: Callable[..., list[CandidateSet]], tmp_path: Path
) -> None:
    first, second, third = fold(
        SinglePassSpec(),
        [5, 6, 7],
        overrides=[
            {"runtime_args": {"diffusion_samples": 3}, "writer_format": "pdb"},
            None,
            {"writer_format": ["cif"]},
        ],
    )

    assert files_under(tmp_path) == [
        "reqA.pdb",
        "reqA_scores.json",
        "reqB.cif",
        "reqB.pdb",
        "reqB_scores.json",
        "reqC.cif",
        "reqC_scores.json",
    ], "the writer formats follow the request, and a request without an override keeps the configured ones"
    assert first.candidates[0].payload["format"] == "pdb" and third.candidates[0].payload["format"] == "cif"
    assert second.candidates[0].payload["format"] == "cif"
    assert first.candidates[0].payload["output_path"] == str(tmp_path / "reqA.pdb")


def test_a_runtime_arg_override_reaches_only_the_row_it_names(fold: Callable[..., list[CandidateSet]]) -> None:
    fold(SinglePassSpec(), [5, 6], overrides=[{"runtime_args": {"diffusion_samples": 3}}, None])

    first, second = fold.seen
    assert json.loads(first["__runtime_args__"]) == {"diffusion_samples": 3}
    assert second.get("__runtime_args__") is None, "a request without an override has no arguments of its own"


def test_one_override_mapping_covers_every_request(fold: Callable[..., list[CandidateSet]]) -> None:
    fold(SinglePassSpec(), [5, 6], overrides={"runtime_args": {"diffusion_samples": 2}})

    assert [json.loads(b["__runtime_args__"]) for b in fold.seen] == [{"diffusion_samples": 2}] * 2


def test_overrides_are_checked_before_anything_runs(fold: Callable[..., list[CandidateSet]]) -> None:
    for overrides, message in (
        ({"runtime_args": {"diffusion_sample": 2}}, r"forward takes no runtime_args \['diffusion_sample'\]"),
        ({"runtime_args": {"self": 1}}, r"forward takes no runtime_args \['self'\]"),
        ({"runtime_args": {"feed_dict": 1}}, r"forward takes no runtime_args \['feed_dict'\]"),
        ({"runtime_args": {"sampling_seed": 2}}, "name the request's seed in random_seeds"),
        ({"runtime_args": [("diffusion_samples", 2)]}, "runtime_args must be a mapping"),
        ({"runtime_args": {"diffusion_samples": float("nan")}}, "must be JSON-serializable"),
        ({"writer_format": "xyz"}, "writer_format must name one or more of"),
        ({"writer_format": []}, "writer_format must name one or more of"),
        ({"writer_format": 123}, "writer_format must name one or more of"),
        ({"writer_format": {"cif": 1}}, "writer_format must name one or more of"),
        ({"write_format": "pdb"}, r"takes no per-request override \['write_format'\]"),
    ):
        with pytest.raises(ValueError, match=message):
            fold(SinglePassSpec(), [5], overrides=overrides)
    assert fold.seen == [], "no request ran"


def test_folding_override_edge_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = FoldingEngineSpec(model_source="boltz-2")
    config = WorkflowConfig(engine=spec)
    adapter = FoldingAdapter()

    assert adapter.request_columns(config, {"runtime_args": {}}) == {}
    assert adapter.request_columns(config, {"runtime_args": None}) == {}
    assert adapter.request_columns(config, {"writer_format": ["cif", "pdb", "cif"]}) == {
        "__writer_format__": '["cif", "pdb"]'
    }

    # Boltz-2 does not override featurization_config, so validation must not build pretrained config / probe CUDA.
    monkeypatch.setattr(
        FoldingEngineSpec,
        "get_model_pretrained_config",
        lambda self: (_ for _ in ()).throw(AssertionError("should not build pretrained config")),
    )
    assert adapter.request_columns(config, {"runtime_args": {"diffusion_samples": 2}}) == {
        "__runtime_args__": '{"diffusion_samples": 2}'
    }

    # Zero-engine workflow (Rescore) rejects runtime_args cleanly with ValueError instead of AttributeError.
    rescore_cfg = WorkflowConfig(adapter="folding", program=RescoreSpec())
    with pytest.raises(ValueError, match="requires a folding engine"):
        adapter.request_columns(rescore_cfg, {"runtime_args": {"diffusion_samples": 2}})


def test_a_runtime_arg_the_features_depend_on_cannot_change_per_request() -> None:
    spec = FoldingEngineSpec(model_source="openfold2_ptm_1", runtime_args={"recycling_steps": 3})
    config = WorkflowConfig(engine=spec)
    adapter = FoldingAdapter()

    assert adapter.request_columns(config, {"runtime_args": {"recycling_steps": 3}}), "the built value is no change"
    with pytest.raises(ValueError, match=r"runtime_args \['recycling_steps'\] change how the openfold2_ptm_1 features"):
        adapter.request_columns(config, {"runtime_args": {"recycling_steps": 2}})


def test_the_engine_merges_a_rows_runtime_args_over_its_own() -> None:
    seen: list[dict[str, Any]] = []

    def forward(batch: dict, **kwargs: Any) -> dict:
        seen.append(kwargs)
        return {"ptm": 0.5}

    engine = FoldingEngine.__new__(FoldingEngine)
    engine.runtime_args = {"diffusion_samples": 1, "recycling_steps": 3}
    engine.config = SimpleNamespace(profile_inference=False)
    engine.device_config = SimpleNamespace(device="cpu")
    engine.model = forward  # type: ignore[assignment]
    engine.postprocessor = lambda batch, output: output  # type: ignore[assignment]

    engine.execute({"x": np.zeros(2)})
    engine.execute({"x": np.zeros(2), "__runtime_args__": json.dumps({"diffusion_samples": 4}), "__sampling_seed": 9})

    assert seen == [
        {"diffusion_samples": 1, "recycling_steps": 3},
        {"diffusion_samples": 4, "recycling_steps": 3, "sampling_seed": 9},
    ]
    assert engine.runtime_args == {"diffusion_samples": 1, "recycling_steps": 3}, "the engine's own are not changed"


# Timings of the run -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("program", "all_samples"),
    [(SinglePassSpec(), False), (BestOfNSpec(n=3, metric="ptm", keep=2), False), (SinglePassSpec(), True)],
    ids=["one-sample", "several-members", "several-samples"],
)
def test_the_timings_of_a_run_reach_the_set_whatever_the_number_of_candidates(
    fold: Callable[..., list[CandidateSet]], program: ProgramSpec, all_samples: bool
) -> None:
    [result] = fold(program, [5], all_samples=all_samples)

    timing = result.info["timing"]
    assert set(timing) == {"time_taken", "model_inference_time", "stage_timing_s"}
    assert timing["time_taken"] > 0 and timing["model_inference_time"] == 1.5
    assert {"_StampSeed", "FoldingEngine", "WriterUDF"} <= set(timing["stage_timing_s"])
    assert all(seconds >= 0 for seconds in timing["stage_timing_s"].values())
    if "stage_timing_s" in result.candidates[0].payload:
        assert timing["stage_timing_s"] is not result.candidates[0].payload["stage_timing_s"]


def test_stage_seconds_sums_the_udf_keys_and_refuses_a_stage_name(fold: Callable[..., list[CandidateSet]]) -> None:
    [result] = fold(SinglePassSpec(), [5])
    timing = result.info["timing"]

    assert stage_seconds(timing, "FoldingEngine", "WriterUDF") == (
        timing["stage_timing_s"]["FoldingEngine"] + timing["stage_timing_s"]["WriterUDF"]
    )
    # The stage name is not a key. A lookup with a default would have read it as zero seconds.
    assert timing["stage_timing_s"].get("WriterStage", 0.0) == 0.0
    with pytest.raises(KeyError, match=r"WriterStage.*keyed by.*WriterUDF"):
        stage_seconds(timing, "WriterStage")
    with pytest.raises(KeyError, match="holds no 'stage_timing_s'"):
        stage_seconds({"time_taken": 1.0}, "WriterUDF")


def test_a_programs_own_info_wins_a_name_the_timings_share() -> None:
    adapter = get_adapter("folding")
    row = {
        "__candidates__": [{"candidate_id": "r", "payload": {}, "metrics": {}, "provenance": {}}],
        "time_taken": 2.0,
        "__info__": {"timing": "mine", "trail": [1]},
    }

    assert adapter.from_row(row, "r").info == {"timing": "mine", "trail": [1]}
    assert adapter.from_row({**row, "__info__": {}}, "r").info == {"timing": {"time_taken": 2.0}}
    assert adapter.from_row({"__candidates__": row["__candidates__"]}, "r").info == {}, "no timings, none reported"
