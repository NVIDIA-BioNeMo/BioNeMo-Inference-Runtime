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
"""The design engine satisfies the contract the programs drive, on a toy model that needs no weights.

The toy numerics stand in for a design model: a two-modality state that each step moves by a fixed amount, so a
segmented run and a single run must agree exactly. They are synthetic on purpose; the model's own numerics are checked
against the upstream references elsewhere in this directory.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest
import torch

from bionemo_ir.experimental.workflows.conformance import check_engine
from bionemo_ir.experimental.workflows.contracts import Capabilities, InitMode, Segment, Task
from bionemo_ir.experimental.workflows.programs import Partial, SinglePass
from bionemo_ir.experimental.workflows.rng import NULL_CONTEXT, RngPlan
from bionemo_ir.experimental.workflows.tasks.design.engine import (
    SCHEDULE,
    DesignEngine,
    DesignState,
    GenerativeModel,
    partial_t_for_fraction,
)

STEPS = 10
MODALITIES = ("a", "b")
ROWS_CAPABILITIES = Capabilities(segmentable=True, branchable=True, batched=True, context_rng=True)


class _ToyDesignModel:
    """A model whose state moves by one per step, so every segmentation gives the same answer."""

    def __init__(self, members: int = 1) -> None:
        self.members = members
        self.calls: list[tuple[int, int]] = []

    def plan_steps(self) -> int:
        return STEPS

    def schedule(self) -> Any:
        return {name: torch.linspace(0, 1, STEPS + 1) for name in MODALITIES}

    def _zeros(self, width: int) -> dict[str, torch.Tensor]:
        return {name: torch.zeros(self.members, 4, width) for name in MODALITIES}

    def encode_state(self, batch: Mapping[str, Any], generator: torch.Generator | None) -> Any:
        del generator
        return {name: torch.full((self.members, 4, 3), float(batch["clean"])) for name in MODALITIES}

    def sample_reference(self, batch: Mapping[str, Any], generator: torch.Generator | None) -> Any:
        del batch
        return {
            name: torch.randn(self.members, 4, 3, generator=generator)
            if generator is not None
            else self._zeros(3)[name]
            for name in MODALITIES
        }

    def corrupt(
        self, batch: Mapping[str, Any], clean: Any, step: int, schedule: Any, generator: torch.Generator | None
    ) -> Any:
        del batch, generator
        time = schedule[MODALITIES[0]][step]
        return {name: value * time for name, value in clean.items()}

    def advance(
        self,
        batch: Mapping[str, Any],
        state: Any,
        segment: tuple[int, int],
        schedule: Any,
        generator: torch.Generator | None,
        clean_prediction: Any | None,
    ) -> tuple[Any, Any, Mapping[str, Any]]:
        del batch, schedule, generator
        start, end = segment
        self.calls.append(segment)
        moved = {name: value + float(end - start) for name, value in state.items()}
        clean = {name: value + 100.0 for name, value in moved.items()}
        return moved, clean, {"resumed": clean_prediction is not None, "last": end}

    def decode(self, batch: Mapping[str, Any], state: Any, extras: Mapping[str, Any]) -> Mapping[str, Any]:
        del batch
        return {"sum": float(sum(value.sum() for value in state.values())), **dict(extras)}


class _RowsModel(_ToyDesignModel):
    """A model whose state holds several members: it takes the row count and splits its decoded batch."""

    def encode_state(self, batch: Mapping[str, Any], generator: torch.Generator | None, rows: int | None = None) -> Any:
        del rows  # A deterministic encoder may leave the broadcast to the engine.
        return super().encode_state(batch, generator)

    def sample_reference(
        self, batch: Mapping[str, Any], generator: torch.Generator | None, rows: int | None = None
    ) -> Any:
        del batch
        count = self.members if rows is None else rows
        return {name: torch.randn(count, 4, 3, generator=generator) for name in MODALITIES}

    def decode(self, batch: Mapping[str, Any], state: Any, extras: Mapping[str, Any]) -> Mapping[str, Any]:
        del batch, extras
        return {"sums": sum(value.sum(dim=(1, 2)) for value in state.values())}

    def split_rows(self, decoded: Mapping[str, Any], prepared: Any) -> list[Mapping[str, Any]]:
        del prepared
        return [{"sum": float(total)} for total in decoded["sums"]]


def _engine(members: int = 1, self_conditions: bool = True) -> DesignEngine:
    return DesignEngine(_ToyDesignModel(members), self_conditions=self_conditions)


def test_the_toy_model_satisfies_the_protocol_the_engine_takes() -> None:
    assert isinstance(_ToyDesignModel(), GenerativeModel)


def test_a_model_that_defines_prepare_gets_the_featurized_batch_and_decides_what_the_program_holds() -> None:
    seen: list[Any] = []

    class _Device(_ToyDesignModel):
        def prepare(self, batch: Mapping[str, Any]) -> Any:
            seen.append(batch)
            return {**batch, "on_device": True}

    plain = _engine().prepare({"clean": 1.0})
    prepared = DesignEngine(_Device()).prepare({"clean": 1.0})

    assert plain == {"clean": 1.0}, "a model without the hook gets its batch back as it came"
    assert prepared == {"clean": 1.0, "on_device": True} and seen == [{"clean": 1.0}]


def test_the_engine_declares_what_a_search_program_needs() -> None:
    capabilities = _engine().capabilities
    assert capabilities.segmentable and capabilities.branchable and capabilities.partial
    assert capabilities.context_rng and capabilities.carries_aux_state
    assert capabilities.state_kind == "product"
    assert not _engine(self_conditions=False).capabilities.carries_aux_state


def test_the_plan_carries_the_models_schedule_without_interpreting_it() -> None:
    plan = _engine().plan(Task("t"))
    assert plan.num_steps == STEPS
    assert set(plan.data[SCHEDULE]) == set(MODALITIES)


def test_a_segmented_run_equals_one_run_over_the_whole_plan() -> None:
    engine = _engine()
    prepared = engine.prepare({"clean": 1.0})
    whole = engine.advance(
        prepared, engine.init_state(prepared, InitMode("noise"), NULL_CONTEXT), Segment(0, STEPS), NULL_CONTEXT
    )
    state = engine.init_state(prepared, InitMode("noise"), NULL_CONTEXT)
    for start, end in ((0, 3), (3, 7), (7, STEPS)):
        state = engine.advance(prepared, state, Segment(start, end), NULL_CONTEXT)
    assert state.step == whole.step == STEPS
    for name in MODALITIES:
        assert torch.equal(state.value[name], whole.value[name])
    # a resumed segment is told it continues a previous one
    assert state.extras["resumed"] and not whole.extras["resumed"]


def test_advancing_leaves_the_state_it_was_given_untouched() -> None:
    engine = _engine()
    prepared = engine.prepare({"clean": 1.0})
    state = engine.init_state(prepared, InitMode("noise"), NULL_CONTEXT)
    before = {name: value.clone() for name, value in state.value.items()}
    engine.advance(prepared, state, Segment(0, 4), NULL_CONTEXT)
    for name in MODALITIES:
        assert torch.equal(state.value[name], before[name])


def test_a_branch_can_be_cloned_and_subset_without_sharing_tensors() -> None:
    engine = _engine(members=3)
    prepared = engine.prepare({"clean": 1.0})
    state = engine.advance(
        prepared, engine.init_state(prepared, InitMode("noise"), NULL_CONTEXT), Segment(0, 2), NULL_CONTEXT
    )
    clone = state.clone()
    clone.value[MODALITIES[0]] += 1.0
    assert not torch.equal(clone.value[MODALITIES[0]], state.value[MODALITIES[0]])
    picked = state.select([2, 0, 0])
    assert picked.value[MODALITIES[0]].shape[0] == 3
    assert torch.equal(picked.value[MODALITIES[0]][1], state.value[MODALITIES[0]][0])
    assert len({state.serialize() for _ in range(2)}) == 1
    assert state.serialize() != clone.serialize()


def test_select_and_clone_keep_sequence_extras_whole() -> None:
    state = DesignState(
        value=torch.zeros(2, 3), step=0, extras={"history": [torch.tensor([1.0, 2.0]), torch.tensor(3.0)]}
    )
    for derived in (state.select([1, 0]), state.clone()):
        assert [item.tolist() for item in derived.extras["history"]] == [[1.0, 2.0], 3.0]


def test_a_partial_run_starts_at_the_step_its_fraction_leaves() -> None:
    engine = _engine()
    prepared = engine.prepare({"clean": 2.0})
    state = engine.init_state(prepared, InitMode("corrupt", t=partial_t_for_fraction(STEPS, 0.3)), NULL_CONTEXT)
    assert state.step == 7
    # the corrupted state is the encoded input scaled by the time of its start step
    assert float(state.value[MODALITIES[0]][0, 0, 0]) == pytest.approx(2.0 * 0.7)
    final = engine.advance(prepared, state, Segment(state.step, STEPS), NULL_CONTEXT)
    assert final.step == STEPS


def test_the_generic_programs_drive_the_engine_end_to_end() -> None:
    engine = _engine()
    tasks = [Task("one", {"clean": 1.0}), Task("two", {"clean": 2.0})]
    results = SinglePass().run(tasks, engine, {}, RngPlan.keyed(seed=3))
    assert [r.task_id for r in results] == ["one", "two"]
    assert all(len(r.candidates) == 1 for r in results)
    assert engine.model.calls == [(0, STEPS), (0, STEPS)]

    engine = _engine()
    partial = Partial(t=partial_t_for_fraction(STEPS, 0.5), members=2)
    [result] = partial.run([tasks[0]], engine, {}, RngPlan.keyed(seed=3))
    assert len(result.candidates) == 2
    assert engine.model.calls == [(5, STEPS), (5, STEPS)]
    assert all(c.provenance["start_step"] == 5 for c in result.candidates)


def test_a_readout_returns_the_decoded_design_and_can_read_the_clean_prediction() -> None:
    engine = _engine()
    prepared = engine.prepare({"clean": 1.0})
    state = engine.advance(
        prepared, engine.init_state(prepared, InitMode("noise"), NULL_CONTEXT), Segment(0, 4), NULL_CONTEXT
    )
    [final] = engine.readout(prepared, state)
    [clean] = engine.readout(prepared, state, what="clean")
    assert clean.payload["sum"] > final.payload["sum"]
    assert final.provenance == {"step": 4, "what": "final"}


def test_a_state_this_engine_did_not_produce_is_refused() -> None:
    engine = _engine()
    prepared = engine.prepare({"clean": 1.0})
    for call in (
        lambda: engine.advance(prepared, object(), Segment(0, 1), NULL_CONTEXT),
        lambda: engine.readout(prepared, object()),
    ):
        with pytest.raises(TypeError, match="design state"):
            call()
    with pytest.raises(ValueError, match="needs a state"):
        engine.init_state(prepared, InitMode("given"), NULL_CONTEXT)


def test_a_segment_that_does_not_continue_the_state_is_refused() -> None:
    engine = _engine()
    prepared = engine.prepare({"clean": 1.0})
    state = engine.advance(
        prepared, engine.init_state(prepared, InitMode("noise"), NULL_CONTEXT), Segment(0, 3), NULL_CONTEXT
    )
    with pytest.raises(ValueError, match="does not start where the state sits"):
        engine.advance(prepared, state, Segment(0, 5), NULL_CONTEXT)
    with pytest.raises(ValueError, match="exceeds a plan"):
        engine.advance(prepared, state, Segment(3, STEPS + 1), NULL_CONTEXT)
    assert engine.advance(prepared, state, Segment(3, 3), NULL_CONTEXT) is state


def test_an_unusable_init_mode_or_readout_is_refused() -> None:
    engine = _engine()
    prepared = engine.prepare({"clean": 1.0})
    with pytest.raises(ValueError, match="needs a time t"):
        engine.init_state(prepared, InitMode("corrupt"), NULL_CONTEXT)
    with pytest.raises(ValueError, match="leaves no step"):
        engine.init_state(prepared, InitMode("corrupt", t=1.0), NULL_CONTEXT)
    state = engine.init_state(prepared, InitMode("noise"), NULL_CONTEXT)
    with pytest.raises(ValueError, match="no clean prediction yet"):
        engine.readout(prepared, state, what="clean")
    with pytest.raises(ValueError, match="reads out 'final' or 'clean'"):
        engine.readout(prepared, state, what="trajectory")


def test_a_resumed_state_is_taken_as_given() -> None:
    engine = _engine()
    prepared = engine.prepare({"clean": 1.0})
    state = engine.advance(
        prepared, engine.init_state(prepared, InitMode("noise"), NULL_CONTEXT), Segment(0, 6), NULL_CONTEXT
    )
    resumed = engine.init_state(prepared, InitMode("given", given=state), NULL_CONTEXT)
    assert isinstance(resumed, DesignState) and resumed.step == 6
    assert engine.advance(prepared, resumed, Segment(6, STEPS), NULL_CONTEXT).step == STEPS


def test_a_batched_model_gets_the_row_count_and_reads_out_one_candidate_per_row() -> None:
    capabilities = ROWS_CAPABILITIES
    engine = DesignEngine(_RowsModel(members=2), capabilities=capabilities)
    prepared = engine.prepare({"clean": 1.0})
    ctx = RngPlan.keyed(0).context("t", 0)

    own_count = engine.init_state(prepared, InitMode("noise"), ctx)
    assert [c.candidate_id for c in engine.readout(prepared, own_count)] == ["0", "1"], "the task's count, when unnamed"

    named = engine.advance(
        prepared, engine.init_state(prepared, InitMode("noise", rows=3), ctx), Segment(0, STEPS), ctx
    )
    candidates = engine.readout(prepared, named)
    assert [c.candidate_id for c in candidates] == ["0", "1", "2"]
    assert all(c.provenance == {"step": STEPS, "what": "final"} for c in candidates)

    branched = engine.readout(prepared, named.select([2, 2, 0, 1]))
    assert [c.payload["sum"] for c in branched] == [candidates[i].payload["sum"] for i in (2, 2, 0, 1)]


def test_the_engine_conforms_to_the_contract_programs_rely_on() -> None:
    task = Task("t", {"clean": 1.0})
    # The toy adds floats a segment at a time, so a cut moves the last bit, and it reports in its read-out whether a
    # segment resumed, so a self-conditioning run differs from a whole one: the checks run to a tolerance, without it.
    one = check_engine(lambda: _engine(self_conditions=False), task, rtol=1e-5)
    assert {"cut_anywhere", "branch_replay", "replay"} <= set(one)
    assert not {"rows_honored", "select_semantics"} & set(one), "one member per state is not batched"
    rows = ROWS_CAPABILITIES
    batched = check_engine(
        lambda: DesignEngine(_RowsModel(members=3), capabilities=rows, self_conditions=False), task, rtol=1e-5
    )
    assert {"rows_honored", "select_semantics", "readout"} <= set(batched)


def test_a_model_that_holds_one_member_per_state_never_sees_the_row_count() -> None:
    engine = _engine()
    prepared = engine.prepare({"clean": 1.0})
    state = engine.init_state(prepared, InitMode("noise"), NULL_CONTEXT)
    assert [c.candidate_id for c in engine.readout(prepared, state)] == ["0"]
    for mode in (InitMode("noise", rows=1), InitMode("corrupt", t=0.5, rows=1)):
        assert engine.init_state(prepared, mode, NULL_CONTEXT).value["a"].shape[0] == 1
    with pytest.raises(TypeError, match="rows"):
        engine.init_state(prepared, InitMode("noise", rows=2), NULL_CONTEXT)


def test_batched_corrupt_init_expands_clean_state_to_requested_rows() -> None:
    import dataclasses

    engine = DesignEngine(_RowsModel(members=1), capabilities=dataclasses.replace(ROWS_CAPABILITIES, partial=True))
    prepared = engine.prepare({"clean": 2.0})
    state = engine.init_state(
        prepared,
        InitMode("corrupt", t=partial_t_for_fraction(STEPS, 0.5), rows=3),
        NULL_CONTEXT,
    )
    assert state.step == 5
    for name in MODALITIES:
        assert state.value[name].shape[0] == 3
        assert torch.allclose(state.value[name], torch.full((3, 4, 3), 1.0))


def test_design_engine_dump_and_load_state_round_trips_bioir_and_upstream_formats() -> None:
    engine = _engine()
    prepared = engine.prepare({"clean": 1.0})
    state = engine.advance(
        prepared, engine.init_state(prepared, InitMode("noise"), NULL_CONTEXT), Segment(0, 4), NULL_CONTEXT
    )

    dumped = engine.dump_state(state)
    assert dumped["format"] == "bionemo_ir.design_state.v1"
    assert dumped["step"] == 4
    reloaded = engine.load_state(dumped)
    assert isinstance(reloaded, DesignState)
    assert reloaded.step == 4
    for name in MODALITIES:
        assert torch.equal(reloaded.value[name], state.value[name])
        assert torch.equal(reloaded.clean_prediction[name], state.clean_prediction[name])
    assert reloaded.extras == state.extras

    # Upstream RFD4 format: {"step": int, "x": {mode: tensor}} without clean_prediction.
    upstream_payload = {"step": 6, "x": {name: torch.ones(1, 4, 3) * 2.0 for name in MODALITIES}}
    from_upstream = engine.load_state(upstream_payload)
    assert from_upstream.step == 6
    assert from_upstream.clean_prediction is None
    assert torch.equal(from_upstream.value["a"], torch.full((1, 4, 3), 2.0))

    with pytest.raises(ValueError, match="non-negative integer"):
        engine.load_state({"step": -1, "x": {"a": torch.zeros(1)}})
    with pytest.raises(ValueError, match="non-negative integer"):
        engine.load_state({"step": True, "x": {"a": torch.zeros(1)}})
    with pytest.raises(ValueError, match="non-finite"):
        engine.load_state({"step": 2, "x": {"a": torch.tensor([float("nan")])}})


def test_a_single_row_corrupt_init_is_forwarded_to_the_encoder() -> None:
    import dataclasses

    seen: list[int | None] = []

    class _Encoder(_RowsModel):
        def encode_state(self, batch: Mapping[str, Any], generator: Any = None, rows: int | None = None) -> Any:
            seen.append(rows)
            return super().encode_state(batch, generator)

    engine = DesignEngine(_Encoder(members=3), capabilities=dataclasses.replace(ROWS_CAPABILITIES, partial=True))
    prepared = engine.prepare({"clean": 2.0})
    engine.init_state(prepared, InitMode("corrupt", t=partial_t_for_fraction(STEPS, 0.5), rows=1), NULL_CONTEXT)

    assert seen == [1]
