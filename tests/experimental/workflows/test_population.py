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

"""``PopulationSearch`` on the toy engine: the draw order, the ids and tags, the two upstream rules of the ``difference``
score, validation, keyed replay and the result. The bitwise gates against upstream's FK steering, beam search and SMC run on
real models and live with those models' ports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import pytest
import torch

from bionemo_ir.experimental.workflows import (
    CandidateSet,
    CapabilityError,
    HeadScorer,
    InitMode,
    Parents,
    Plan,
    PopulationSearch,
    PopulationSearchSpec,
    RngPlan,
    RoundsSpec,
    ScoreResult,
    Segment,
    Task,
    TopKSelector,
    build_workflow,
    check_capabilities,
)
from bionemo_ir.experimental.workflows.programs.specs import MultinomialSpec, StratifiedSpec, TopKSpec
from tests.experimental.workflows.toy_adapter import toy_config
from tests.experimental.workflows.toy_engines import ToyBatchedEngine

STEPS = 6


class AxisEngine(ToyBatchedEngine):
    """The toy walk that also publishes a named axis on its plan, as BioEmu publishes its diffusion time."""

    def plan(self, task: Task) -> Plan:
        del task
        axis = tuple(1.0 - i / self.num_steps for i in range(self.num_steps + 1))
        return Plan(num_steps=self.num_steps, data={"noise": axis})


class Recorder(HeadScorer):
    """A head scorer that keeps every list of values it returned: one entry per scoring call."""

    def __init__(self) -> None:
        super().__init__("score", name="r.score")
        self.calls: list[list[float]] = []

    def score(self, candidates: Sequence[Any]) -> ScoreResult:
        result = super().score(candidates)
        self.calls.append([metrics["r.score"] for metrics in result.metrics])
        return result


class Pick:
    """Keeps the given rows (an index into the evaluated rows), forgetting their weights."""

    def __init__(self, *indices: int) -> None:
        self.indices = indices

    def select(self, scores: Sequence[float], weights: Sequence[float] | None, ctx: Any) -> Parents:
        del scores, weights, ctx
        return Parents(indices=list(self.indices))


class Identity:
    """Keeps every row. With ``equal_weights`` it says they are equally weighted again, so the log weights restart."""

    def __init__(self, equal_weights: bool) -> None:
        self.equal_weights = equal_weights

    def select(self, scores: Sequence[float], weights: Sequence[float] | None, ctx: Any) -> Parents:
        del weights, ctx
        return Parents(indices=list(range(len(scores))), weights=None if self.equal_weights else [1.0] * len(scores))


class Recording:
    """Wraps a selector and keeps what each decision saw and chose, in float32 as the program computed it."""

    def __init__(self, inner: Any) -> None:
        self.inner, self.calls = inner, []

    def select(self, scores: Sequence[float], weights: Sequence[float] | None, ctx: Any) -> Parents:
        parents = self.inner.select(scores, weights, ctx)
        seen = torch.tensor(list(scores), dtype=torch.float32)
        self.calls.append({"scores": seen, "indices": list(parents.indices), **parents.info})
        return parents


def _task(rows: int = 2) -> Task:
    return Task("t", {"members": rows})


def test_the_calls_follow_advance_then_lookahead_then_select() -> None:
    engine = ToyBatchedEngine(num_steps=STEPS)
    program = PopulationSearch(TopKSelector(2), "r.score", steps=[2, 4, 6], rows=2, n_branch=2)
    program.run([_task()], engine, {"r": Recorder()}, RngPlan.for_seed(3, "compat"))
    # decision 0: branched advance, rollout to the end; decision 1 likewise; the decision at the plan's end rolls nothing out
    assert engine.calls.advance == [(0, 2), (2, 6), (2, 4), (4, 6), (4, 6)] and engine.calls.init == 1


def test_a_compat_run_equals_the_documented_sequence_of_engine_calls() -> None:
    engine = ToyBatchedEngine(num_steps=STEPS)
    program = PopulationSearch(TopKSelector(2), "r.score", steps=[3, 6], rows=2, n_branch=2)
    [result] = program.run([_task()], engine, {"r": Recorder()}, RngPlan.for_seed(3, "compat"))
    # the same run by hand, in the documented order, on one shared context
    ctx, prepared = RngPlan.for_seed(3, "compat").shared, engine.prepare({"members": 2})
    state = engine.init_state(prepared, InitMode("noise", rows=2), ctx)
    for start, end in ((0, 3), (3, 6)):
        state = state.select([0, 0, 1, 1])
        state = engine.advance(prepared, state, Segment(start, end), ctx)
        rolled = state if end == STEPS else engine.advance(prepared, state, Segment(end, STEPS), ctx)
        scores = [c.metrics["score"] for c in engine.readout(prepared, rolled)]
        state = state.select(TopKSelector(2).select(scores, None, ctx).indices)
    expected = [c.payload["x"] for c in engine.readout(prepared, state)]
    finals = [c.payload["x"] for c in result.candidates if c.provenance["sample_type"] == "final"]
    assert all(torch.equal(a, b) for a, b in zip(finals, expected, strict=True)) and len(finals) == 2


def test_ids_tags_and_parents_follow_the_lineage() -> None:
    program = PopulationSearch(Pick(3, 1), "r.score", steps=[2, 4], rows=2, n_branch=2, keep_lookahead=True, tag="fk")
    [result] = program.run([_task()], ToyBatchedEngine(num_steps=4), {"r": Recorder()}, RngPlan.keyed(1))
    finals = [c for c in result.candidates if c.provenance["sample_type"] == "final"]
    # decision 0 keeps branched rows 3 and 1 (parent 1 branch 1, parent 0 branch 1); decision 1 keeps rows 3 and 1 of its own
    assert [c.candidate_id for c in finals] == ["t_final_0", "t_final_1"]
    assert [c.provenance["parent"] for c in finals] == [3, 1]
    assert [c.provenance["tag"] for c in finals] == ["fk_orig0_bm0-s0to2br1-s2to4br1", "fk_orig0_bm1-s0to2br1-s2to4br1"]
    lookahead = [c for c in result.candidates if c.provenance["sample_type"] == "lookahead"]
    assert [c.provenance["tag"] for c in lookahead[:4]] == [
        f"fk_orig0_bm{b}-s0to2br{j}" for b in (0, 1) for j in (0, 1)
    ]
    assert lookahead[0].candidate_id == "t_c0r_0_lookahead" and result.considered == 8


def test_intermediates_and_the_reward_threshold_shape_what_comes_back() -> None:
    def run(**options: Any) -> list[Any]:
        program = PopulationSearch(Pick(0, 1), "r.score", steps=[2, 4], rows=2, n_branch=2, **options)
        [result] = program.run([_task()], ToyBatchedEngine(num_steps=4), {"r": Recorder()}, RngPlan.keyed(1))
        return list(result.candidates)

    def kind(candidates: list[Any], sample_type: str) -> list[Any]:
        return [c for c in candidates if c.provenance["sample_type"] == sample_type]

    candidates = run(save_intermediates=True, keep_lookahead=True)
    intermediates = kind(candidates, "intermediate")
    assert [c.candidate_id for c in intermediates] == [f"t_c0i_{row}" for row in range(4)]
    assert all(c.provenance["checkpoint"] == 0 and c.provenance["step"] == 2 for c in intermediates)
    assert len(kind(candidates, "lookahead")) == 8, "every evaluated row of both decisions"
    assert not kind(run(keep_lookahead=True, reward_threshold=float("inf")), "lookahead"), "none beats the threshold"
    assert not kind(run(), "intermediate") and not kind(run(), "lookahead"), "off unless asked for"


def test_a_single_row_keeps_upstreams_names() -> None:
    program = PopulationSearch(Pick(1), "r.score", steps=[2, 4], rows=1, n_branch=2)
    [result] = program.run([_task(1)], ToyBatchedEngine(num_steps=4), {"r": Recorder()}, RngPlan.keyed(1))
    assert result.candidates[0].candidate_id == "t_final"
    assert result.candidates[0].provenance["tag"] == "beam_orig0-s0to2br1-s2to4br1"


def _smc(selector: Any, window: tuple[float, float], scorer: Recorder) -> tuple[Recording, CandidateSet]:
    """Clean-prediction SMC with the weights difference, deciding on the engine's ``noise`` axis."""
    recording = Recording(selector)
    program = PopulationSearch(recording, "r.score", window=window, axis="noise", lookahead="clean", score="difference")
    [result] = program.run([_task(4)], AxisEngine(num_steps=STEPS), {"r": scorer}, RngPlan.keyed(5))
    return recording, result


def test_the_reward_difference_telescopes_inside_a_window_and_is_the_full_reward_after_a_gap() -> None:
    scorer = Recorder()
    selector, result = _smc(Identity(equal_weights=False), (5 / 6, 3 / 6), scorer)
    # noise axis 1, 5/6, 4/6, 3/6, 2/6, 1/6, 0: the window [3/6, 5/6] holds steps 1, 2, 3; the plan's end (6) is the last decision
    assert [t["step"] for t in result.info["trail"]] == [1, 2, 3, 6]
    r = [torch.tensor(v, dtype=torch.float32) for v in scorer.calls[:4]]
    expected = [
        r[0],
        r[0] + r[1] - r[0],
        r[0] + r[1] - r[0] + r[2] - r[1],
        r[0] + r[1] - r[0] + r[2] - r[1] + r[3] - 0.0,
    ]
    for seen, want in zip(selector.calls, expected, strict=True):
        assert torch.equal(seen["scores"], want)  # the association is upstream's: (log_w + reward) - previous


def test_a_selector_that_says_equal_weights_restarts_the_log_weights_even_when_it_moves_nothing() -> None:
    carried, restarted = Recorder(), Recorder()
    kept, _ = _smc(Identity(equal_weights=False), (1.0, 0.0), carried)
    reset, _ = _smc(Identity(equal_weights=True), (1.0, 0.0), restarted)
    assert carried.calls[:-1] == restarted.calls[:-1]  # same states, same rewards: only the weights differ
    r = [torch.tensor(v, dtype=torch.float32) for v in restarted.calls]
    for k in range(1, len(reset.calls)):
        assert torch.equal(reset.calls[k]["scores"], r[k] - r[k - 1])
        assert not torch.equal(kept.calls[k]["scores"], reset.calls[k]["scores"])


def test_the_stratified_resampler_inside_the_program_forces_the_last_decision() -> None:
    selector = StratifiedSpec(group_size=2, ess_threshold=0.0)
    spec = PopulationSearchSpec(
        selector=selector, metric="r.score", window=(1.0, 0.0), axis="noise", lookahead="clean", score="difference"
    )
    [result] = spec.build().run([_task(4)], AxisEngine(num_steps=STEPS), {"r": Recorder()}, RngPlan.keyed(2))
    trail = result.info["trail"]
    assert [t["moved"] for t in trail[:-1]] == [False] * (len(trail) - 1)  # a threshold of 0 never resamples ...
    assert all("ess" in t for t in trail) and len(result.candidates) == 4  # ... except at the plan's end (forced)
    assert trail[-1]["step"] == STEPS


def test_validation_names_the_mistake() -> None:
    base = {"selector": TopKSelector(2), "metric": "m"}
    engine = ToyBatchedEngine(num_steps=4)
    with pytest.raises(ValueError, match="exactly one of steps and window"):
        PopulationSearch(**base)
    with pytest.raises(ValueError, match="branching needs rows"):
        PopulationSearch(**base, steps=[2], n_branch=2)
    with pytest.raises(ValueError, match="a window needs an axis"):
        PopulationSearch(**base, window=(1.0, 0.0))
    with pytest.raises(ValueError, match="Steering time window invalid"):
        PopulationSearch(**base, window=(0.2, 0.5))
    with pytest.raises(ValueError, match="the last decision step .* is beyond the plan's end"):
        PopulationSearch(**base, steps=[2, 6], rows=2).run([_task()], engine, {"r": Recorder()}, RngPlan.keyed(1))
    with pytest.raises(ValueError, match=r"Plan.data\['noise'\]"):
        PopulationSearch(**base, window=(1.0, 0.0), axis="noise").run([_task()], engine, {}, RngPlan.keyed(1))
    with pytest.raises(ValueError, match="r.missing"):
        program = PopulationSearch(Identity(False), "r.missing", steps=[4], rows=2, score="difference")
        program.run([_task()], engine, {"r": Recorder()}, RngPlan.keyed(1))


def test_the_plan_end_is_a_decision_even_when_the_steps_stop_short() -> None:
    def run(steps: list[int]) -> tuple[list[Any], list[int]]:
        engine = ToyBatchedEngine(num_steps=STEPS)
        program = PopulationSearch(TopKSelector(2), "r.score", steps=steps, rows=2, n_branch=2)
        [result] = program.run([_task()], engine, {"r": Recorder()}, RngPlan.for_seed(3, "compat"))
        return [c.candidate_id for c in result.candidates], [t["step"] for t in result.info["trail"]]

    explicit, appended = run([2, 4, STEPS]), run([2, 4])
    assert appended == explicit and appended[1] == [2, 4, STEPS], "the end is added, not assumed away"
    assert run([STEPS])[1] == [STEPS] and run([2])[1] == [2, STEPS]


def test_the_capabilities_follow_the_lookahead() -> None:
    rollout = PopulationSearch(TopKSelector(2), "m", steps=[2], rows=2)
    clean = PopulationSearch(TopKSelector(2), "m", steps=[2], rows=2, lookahead="clean")
    no_aux = replace(ToyBatchedEngine().capabilities, carries_aux_state=False)
    check_capabilities(no_aux, rollout)
    with pytest.raises(CapabilityError, match="carries_aux_state"):
        check_capabilities(no_aux, clean)
    with pytest.raises(CapabilityError, match="batched"):
        check_capabilities(replace(no_aux, batched=False), rollout)


def test_a_keyed_run_depends_on_its_keys_only() -> None:
    program = PopulationSearch(TopKSelector(2), "r.score", steps=[2, 4], rows=2, n_branch=2)

    def run(order: Sequence[str]) -> dict[str, list[list[float]]]:
        tasks = [Task(name, {"members": 2}) for name in order]
        sets = program.run(tasks, ToyBatchedEngine(num_steps=4), {"r": Recorder()}, RngPlan.keyed(9))
        return {s.task_id: [c.payload["x"].tolist() for c in s.candidates] for s in sets}

    assert run(["a", "b"]) == run(["b", "a"])


def test_the_spec_round_trips_nests_and_validates_when_it_is_built() -> None:
    for spec in (
        PopulationSearchSpec(selector=TopKSpec(), metric="m", steps=[2, 4], rows=2, n_branch=2),
        PopulationSearchSpec(selector=MultinomialSpec(temperature=0.1), metric="m", steps=[2, 4], rows=2, n_branch=2),
        PopulationSearchSpec(
            selector=StratifiedSpec(group_size=5),
            metric="m",
            window=(0.1, 0.0),
            axis="diffusion_time",
            lookahead="clean",
            score="difference",
        ),
    ):
        assert PopulationSearchSpec.model_validate_json(spec.model_dump_json()) == spec
        nested = RoundsSpec.model_validate({"kind": "rounds", "program": spec.model_dump(), "max_rounds": 1})
        assert nested.program == spec
    with pytest.raises(ValueError, match="so give rows"):
        PopulationSearchSpec(selector=TopKSpec(), metric="m", steps=[2])


@pytest.mark.parametrize(
    ("selector", "tag"),
    [
        ({"kind": "top_k"}, "beam"),
        ({"kind": "multinomial", "temperature": 0.5}, "fk"),
        ({"kind": "stratified", "group_size": 2}, "smc"),
    ],
)
def test_each_selector_names_the_algorithm_it_stands_for(selector: Mapping[str, Any], tag: str) -> None:
    spec = PopulationSearchSpec(selector=selector, metric="m", steps=[2], rows=2)
    assert spec.build().tag == tag


# What a workflow run returns ------------------------------------------------------------------------


@pytest.mark.usefixtures("toy_adapter")
def test_the_trail_of_a_search_reaches_the_candidate_set_of_a_workflow_run() -> None:
    program = {
        "kind": "population_search",
        "selector": {"kind": "stratified", "group_size": 2, "ess_threshold": 1.0},
        "metric": "score",
        "steps": [2, 4],
        "rows": 4,
    }
    with build_workflow(toy_config(program)) as workflow:
        [result] = workflow.run([{"input_id": "r", "members": 1}])
    assert result.error is None and len(result.candidates) == 4
    assert [(t["step"], sorted(t)) for t in result.info["trail"]] == [
        (2, ["ess", "moved", "step"]),
        (4, ["ess", "moved", "step"]),
    ]
    assert all(c.provenance["tag"].startswith("smc_orig0") for c in result.candidates)


def test_clean_lookahead_evaluates_final_state_at_plan_end() -> None:
    seen_what: list[str] = []

    class _TrackingEngine(ToyBatchedEngine):
        def readout(self, prepared: Any, state: Any, what: str = "final") -> list[Any]:
            seen_what.append(what)
            return super().readout(prepared, state, what=what)

    program = PopulationSearch(TopKSelector(2), "r.score", steps=[2, 4], rows=2, lookahead="clean")
    program.run([_task()], _TrackingEngine(num_steps=4), {"r": Recorder()}, RngPlan.keyed(1))
    assert seen_what == ["clean", "final", "final"], "step 2 uses clean; step 4 (plan end) evaluates the state itself"


def test_difference_score_expands_weights_and_previous_reward_when_branching() -> None:
    scorer = Recorder()
    selector = Recording(Pick(1, 3))
    program = PopulationSearch(
        selector, "r.score", steps=[1, 2, 3], rows=2, n_branch=2, lookahead="clean", score="difference"
    )
    [result] = program.run([_task()], ToyBatchedEngine(num_steps=3), {"r": scorer}, RngPlan.keyed(4))
    assert len(result.candidates) == 2
    # Step 0 has 4 rewards r0; Pick(1, 3) keeps indices [1, 3] and resets log_w=0.
    # Step 1 branches each survivor twice, so previous expands to [r0[1], r0[1], r0[3], r0[3]].
    r0 = torch.tensor(scorer.calls[0], dtype=torch.float32)
    r1 = torch.tensor(scorer.calls[1], dtype=torch.float32)
    assert torch.equal(selector.calls[1]["scores"], r1 - r0[torch.tensor([1, 1, 3, 3])])

    # When weights are carried (non-None), running log_w also expands along the branch index.
    class _WeightedPick:
        def select(self, scores: Sequence[float], weights: Sequence[float] | None, ctx: Any) -> Parents:
            del scores, weights, ctx
            return Parents(indices=[1, 3], weights=[0.5, 0.5])

    weighted_scorer = Recorder()
    weighted_selector = Recording(_WeightedPick())
    weighted_prog = PopulationSearch(
        weighted_selector, "r.score", steps=[1, 3], rows=2, n_branch=2, lookahead="clean", score="difference"
    )
    weighted_prog.run([_task()], ToyBatchedEngine(num_steps=3), {"r": weighted_scorer}, RngPlan.keyed(4))
    w0 = torch.tensor(weighted_scorer.calls[0], dtype=torch.float32)
    w1 = torch.tensor(weighted_scorer.calls[1], dtype=torch.float32)
    # Gap between step 1 and step 3 -> previous is 0.0, log_w expands from [w0[1], w0[3]] to [w0[1], w0[1], w0[3], w0[3]].
    assert torch.equal(weighted_selector.calls[1]["scores"], w0[torch.tensor([1, 1, 3, 3])] + w1)


def test_multinomial_rejects_non_finite_temperature() -> None:
    from pydantic import ValidationError

    from bionemo_ir.experimental.workflows.programs.selectors import MultinomialSelector

    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite"):
            MultinomialSelector(2, bad)
        with pytest.raises(ValidationError):
            MultinomialSpec(temperature=bad)
