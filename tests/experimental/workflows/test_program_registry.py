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

"""Program specs are a registry: a program written outside the package is named, validated and serialized by kind."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Literal

import pytest
from pydantic import Field, ValidationError

from bionemo_ir.experimental.workflows import (
    BestOfNSpec,
    Candidate,
    CandidateSet,
    Capabilities,
    CascadeSpec,
    CascadeStepSpec,
    EngineInput,
    InitMode,
    Program,
    ProgramSpecBase,
    RescoreSpec,
    RngPlan,
    RoundsSpec,
    Scorer,
    Segment,
    SinglePassSpec,
    Task,
    WorkflowConfig,
    apply_scorers,
    lineage,
    program_kinds,
    register_program_spec,
    register_task_mapper,
    resolve_engine,
)
from bionemo_ir.experimental.workflows.programs import cascade as cascade_module
from bionemo_ir.experimental.workflows.programs import specs as specs_module
from tests.experimental.workflows.toy_adapter import toy_config
from tests.experimental.workflows.toy_engines import ToyEuclideanEngine

pytestmark = pytest.mark.usefixtures("toy_adapter")


class _Repeat(Program):
    """A program written outside the package: draw the same engine ``times`` times, one member each."""

    requires = Capabilities(context_rng=True)

    def __init__(self, times: int) -> None:
        self.times = times

    def run(
        self, tasks: Sequence[Task], engines: EngineInput, scorers: Mapping[str, Scorer], rng: RngPlan
    ) -> list[CandidateSet]:
        engine = resolve_engine(engines)
        sets = []
        for task in tasks:
            prepared = engine.prepare(task.batch)
            members: list[Candidate] = []
            for index in range(self.times):
                ctx = rng.context(task.task_id, index)
                state = engine.init_state(prepared, InitMode("noise"), ctx)
                state = engine.advance(prepared, state, Segment(0, engine.plan(task).num_steps), ctx)
                members += lineage(task, str(index), engine.readout(prepared, state), {"member": index})
            sets.append(CandidateSet(task.task_id, apply_scorers(members, scorers)))
        return sets


class _RepeatSpec(ProgramSpecBase):
    kind: Literal["repeat"] = Field(default="repeat")
    times: int = Field(ge=1)

    def build(self) -> _Repeat:
        return _Repeat(self.times)


@pytest.fixture
def repeat_registered(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(specs_module, "_SPECS", dict(specs_module._SPECS))
    register_program_spec(_RepeatSpec)


def test_a_registered_spec_is_named_by_its_kind(repeat_registered: None) -> None:
    config = toy_config({"kind": "repeat", "times": 3})
    assert isinstance(config.program, _RepeatSpec) and config.program.times == 3
    assert isinstance(config.program.build(), _Repeat)


def test_an_unknown_kind_names_the_known_ones() -> None:
    with pytest.raises(ValidationError, match=r"unknown program kind 'repeat'; known: \['beam_search'"):
        toy_config({"kind": "repeat", "times": 3})


def test_a_kind_belongs_to_one_class(repeat_registered: None) -> None:
    register_program_spec(_RepeatSpec)  # the same class again is a no-op

    class _Other(ProgramSpecBase):
        kind: Literal["repeat"] = Field(default="repeat")

    with pytest.raises(ValueError, match="program kind 'repeat' is already registered by _RepeatSpec"):
        register_program_spec(_Other)


def test_a_spec_must_declare_its_kind_and_build_its_program() -> None:
    class _NoKind(ProgramSpecBase):
        pass

    with pytest.raises(ValueError, match="must declare kind"):
        register_program_spec(_NoKind)

    class _NoBuild(ProgramSpecBase):
        kind: Literal["no_build"] = Field(default="no_build")

    with pytest.raises(TypeError, match="abstract"):
        _NoBuild()


def test_a_registered_spec_survives_a_dump_and_a_load(repeat_registered: None) -> None:
    config = toy_config({"kind": "repeat", "times": 2})
    dumped = json.loads(config.model_dump_json())
    assert dumped["program"] == {"kind": "repeat", "times": 2}, "the registered spec's fields are dumped"
    assert WorkflowConfig.model_validate(dumped).program == config.program


def test_a_registered_spec_nests_in_a_cascade_and_in_rounds(repeat_registered: None) -> None:
    config = toy_config(
        {
            "kind": "cascade",
            "steps": [
                {"name": "draw", "program": {"kind": "repeat", "times": 2}},
                {"name": "score", "program": {"kind": "rescore"}},
            ],
        }
    )
    assert isinstance(config.program, CascadeSpec)
    assert isinstance(config.program.steps[0].program, _RepeatSpec)
    rounds = RoundsSpec(program=_RepeatSpec(times=1), max_rounds=2)
    assert toy_config(rounds.model_dump()).model_dump()["program"]["program"] == {"kind": "repeat", "times": 1}


def test_every_registered_kind_round_trips_through_a_dump(repeat_registered: None) -> None:
    examples = {
        "single_pass": SinglePassSpec(metric="score", keep=2),
        "best_of_n": BestOfNSpec(n=2, metric="score", keep=3),
        "partial": {"kind": "partial", "t": 0.5, "members": 2},
        "beam_search": {"kind": "beam_search", "checkpoints": [2], "beam_width": 2, "n_branch": 2, "metric": "score"},
        "population_search": {
            "kind": "population_search",
            "selector": {"kind": "multinomial", "temperature": 0.5},
            "metric": "score",
            "steps": [2],
            "rows": 2,
            "n_branch": 2,
        },
        "rescore": RescoreSpec(),
        "cascade": {"kind": "cascade", "steps": [{"name": "a", "program": {"kind": "single_pass"}}]},
        "rounds": {"kind": "rounds", "program": {"kind": "single_pass"}, "max_rounds": 2},
        "repeat": _RepeatSpec(times=2),
    }
    assert set(program_kinds()) == set(examples), "a new kind needs an example here"
    for kind, example in examples.items():
        config = toy_config(example if isinstance(example, dict) else example.model_dump())
        again = WorkflowConfig.model_validate(json.loads(config.model_dump_json()))
        assert again.program == config.program, kind


def test_a_step_names_its_hand_off_and_its_metric_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cascade_module, "_TASK_MAPPERS", dict(cascade_module._TASK_MAPPERS))

    @register_task_mapper("test-handoff")
    def hand_off(candidate: Candidate, origin: Task) -> Task:
        return Task(candidate.candidate_id, batch={**origin.batch, "from": candidate.candidate_id})

    step = CascadeStepSpec(name="b", program=SinglePassSpec(), to_task="test-handoff", metric_prefix="refine")
    built = step.build()
    assert built.to_task is hand_off and built.metric_prefix == "refine"
    assert CascadeStepSpec.model_validate(step.model_dump()) == step
    unregistered = CascadeStepSpec(
        name="c", program=SinglePassSpec(), to_task="missing"
    )  # a plugin may register it later
    with pytest.raises(ValueError, match="unknown task mapper 'missing'"):
        unregistered.build()
    with pytest.raises(ValidationError, match="unknown task mapper 'missing'"):
        toy_config({"kind": "cascade", "steps": [unregistered.model_dump()]})
    with pytest.raises(ValueError, match="already registered"):
        register_task_mapper("test-handoff", lambda c, o: o)
    with pytest.raises(TypeError, match="must be callable"):
        register_task_mapper("not-a-function", "payload")  # type: ignore[arg-type]


def test_the_helpers_a_program_needs_are_public() -> None:
    engine = ToyEuclideanEngine()
    task = Task("t", {"members": 1})
    [kept] = _Repeat(2).run([task], engine, {}, RngPlan.keyed(0))[0].candidates[:1]
    assert kept.candidate_id == "t_0" and kept.task_id == "t"


def test_single_pass_ranking_needs_a_metric() -> None:
    with pytest.raises(ValidationError, match="keep needs a metric"):
        SinglePassSpec(keep=2)
    assert SinglePassSpec().build().metric is None
