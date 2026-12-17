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
"""``Partial`` and ``BeamSearch`` against the toy engines, on CPU."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Protocol

import numpy as np
import pytest
import torch

from bionemo_ir._torch.sampling.contracts import SamplingContext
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
    SEARCH_REWARD_KEY,
    BeamCheckpoint,
    BeamSearch,
    BeamSearchSpec,
    CallableOracleProvider,
    Candidate,
    Capabilities,
    CapabilityError,
    OracleScorer,
    Partial,
    Plan,
    ResourceProfile,
    RewardTerm,
    RngPlan,
    ScoreResult,
    Segment,
    SinglePass,
    Task,
    ThresholdSpec,
    WorkflowConfig,
    check_capabilities,
    check_steps,
)
from tests.experimental.workflows.toy_engines import ToyEuclideanEngine, ToyManifoldEngine, ToyPhaseSpaceEngine

SEARCH_ENGINES = [
    pytest.param(ToyEuclideanEngine, id="euclidean"),
    pytest.param(ToyManifoldEngine, id="manifold"),
    pytest.param(ToyPhaseSpaceEngine, id="phase_space"),
]
PARTIAL_ENGINES = [
    pytest.param(ToyEuclideanEngine, id="euclidean"),
    pytest.param(ToyPhaseSpaceEngine, id="phase_space"),
]
ToyEngine = ToyEuclideanEngine | ToyManifoldEngine | ToyPhaseSpaceEngine


class _EngineFactory(Protocol):
    """Builds a toy engine; the tests choose the plan length."""

    def __call__(self, num_steps: int = 4) -> ToyEngine: ...


def _compat(seed: int = 0) -> RngPlan:
    return RngPlan.compat(SamplingContext.create(torch.device("cpu"), seed=seed))


class _Recorder:
    """Records every candidate it scores, in call order, and adds no metric."""

    name = "recorder"

    def __init__(self, *, tag: str = "rec", val_offset: float = 0.0) -> None:
        self.calls: list[list[Candidate]] = []
        self.tag = tag
        self.val_offset = val_offset

    def score(self, candidates: Sequence[Candidate]) -> ScoreResult:
        self.calls.append(list(candidates))
        return ScoreResult(
            metrics=[
                {self.tag: float(c.metrics.get("score", 0.0)) + self.val_offset, "idx": float(i)}
                for i, c in enumerate(candidates)
            ]
        )


def _dummy_resolved() -> ResolvedStructure:
    encoded = EncodedStructure(
        coordinates=torch.zeros((1, 1, 3)).numpy(),
        atom_mask=torch.ones((1, 1), dtype=torch.bool).numpy(),
        residue_type_indices=torch.zeros(1, dtype=torch.long).numpy(),
        atom_type_indices=torch.zeros((1, 1), dtype=torch.long).numpy(),
        source_token_indices=torch.zeros(1, dtype=torch.long).numpy(),
    )
    return ResolvedStructure(
        encoded=encoded,
        residues=(ResidueIdentity(0, ResTypes.A, "A", PolymerType.PROTEIN),),
        atoms=((AtomIdentity(0, AtomTypes.CA, "C"),),),
    )


def test_plan_step_at_maps_time_to_the_nearest_step() -> None:
    assert [Plan(num_steps=10).step_at(t) for t in (0.0, 0.5, 1.0, 0.34)] == [0, 5, 10, 3]
    uneven = Plan(num_steps=3, data={"times": [0.0, 0.1, 0.5, 1.0]})
    assert [uneven.step_at(t) for t in (0.05, 0.12, 0.7, 0.9)] == [0, 1, 2, 3]
    sliced = uneven.slice(Segment(1, 3))
    assert sliced.num_steps == 2 and sliced.data["times"] == (0.1, 0.5, 1.0)
    assert sliced.step_at(0.5) == 1
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        Plan(num_steps=4).step_at(1.5)
    with pytest.raises(ValueError, match="non-negative"):
        Plan(num_steps=-1)
    with pytest.raises(ValueError, match="entries"):
        Plan(num_steps=3, data={"times": [0.0, 1.0]})
    with pytest.raises(ValueError, match="non-decreasing"):
        Plan(num_steps=2, data={"times": [0.0, 0.8, 0.5]})
    with pytest.raises(ValueError, match="finite"):
        Plan(num_steps=2, data={"times": [0.0, float("nan"), 1.0]})


# Partial ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("make_engine", PARTIAL_ENGINES)
def test_partial_runs_the_tail_of_the_plan_for_every_member(make_engine: _EngineFactory) -> None:
    engine = make_engine(num_steps=10)
    [result] = Partial(t=0.3, members=3).run([Task("t", {"members": 1})], engine, {}, RngPlan.keyed(1))

    assert engine.calls.advance == [(3, 10)] * 3
    assert [c.candidate_id for c in result.candidates] == ["t_0", "t_1", "t_2"]
    assert {(c.provenance["t"], c.provenance["start_step"]) for c in result.candidates} == {(0.3, 3)}


def test_partial_at_t_one_keeps_the_input() -> None:
    [result] = Partial(t=1.0).run([Task("t", {"members": 1})], ToyEuclideanEngine(), {}, RngPlan.keyed(1))
    assert torch.equal(result.candidates[0].payload, torch.zeros(3)), "the toy input is the origin"


def test_partial_snaps_corruption_time_to_start_step() -> None:
    [result] = Partial(t=0.9).run([Task("t", {"members": 1})], ToyEuclideanEngine(num_steps=4), {}, RngPlan.keyed(1))
    assert torch.equal(result.candidates[0].payload, torch.zeros(3)), "step 4 == t=1.0 leaves zero noise"


def test_partial_batches_scoring_across_tasks() -> None:
    recorder = _Recorder()
    tasks = [Task("t0", {"members": 1}), Task("t1", {"members": 1})]
    sets = Partial(t=0.5, members=2).run(tasks, ToyEuclideanEngine(num_steps=4), {"r": recorder}, RngPlan.keyed(1))
    assert len(recorder.calls) == 1 and len(recorder.calls[0]) == 4
    assert [s.task_id for s in sets] == ["t0", "t1"]


def test_partial_needs_a_partial_engine_and_context_rng_for_several_members() -> None:
    with pytest.raises(CapabilityError, match="partial"):
        check_capabilities(ToyManifoldEngine(), Partial(t=0.5))
    assert Partial(t=0.5).requires.context_rng is False and Partial(t=0.5, members=2).requires.context_rng
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        Partial(t=-0.1)


# BeamSearch ------------------------------------------------------------------------------------


@pytest.mark.parametrize("make_engine", SEARCH_ENGINES)
def test_beam_search_explicit_end_checkpoint_makes_analytic_calls(make_engine: _EngineFactory) -> None:
    engine = make_engine(num_steps=4)
    program = BeamSearch(checkpoints=[2, 4], beam_width=2, n_branch=3, metric="score", lookahead=True)
    [result] = program.run([Task("t", {"members": 1})], engine, {}, RngPlan.keyed(0))

    branches = [(0, 2)] * 6 + [(2, 4)] * 6
    rollouts = [(2, 4)] * 6
    assert sorted(engine.calls.advance) == sorted(branches + rollouts)
    assert engine.calls.init == 2 and engine.calls.readout == 12
    assert result.considered == 12 and len(result) == 2


@pytest.mark.parametrize("make_engine", SEARCH_ENGINES)
@pytest.mark.parametrize("lookahead", [True, False], ids=["lookahead", "clean"])
def test_beam_search_omitted_end_checkpoint_finishes_survivors_once(
    make_engine: _EngineFactory, lookahead: bool
) -> None:
    """Omitting the final step completes survivors unbranched without a final search.reward."""
    engine = make_engine(num_steps=4)
    recorder = _Recorder()
    program = BeamSearch(checkpoints=[2], beam_width=2, n_branch=3, metric="score", lookahead=lookahead)
    [result] = program.run([Task("t", {"members": 1})], engine, {"r": recorder}, RngPlan.keyed(0))

    branches = [(0, 2)] * 6
    rollouts = [(2, 4)] * 6 if lookahead else []
    completions = [(2, 4)] * 2
    assert sorted(engine.calls.advance) == sorted(branches + rollouts + completions)
    assert engine.calls.init == 2 and engine.calls.readout == 8
    assert result.considered == 8 and len(result) == 2
    assert len(recorder.calls) == 2 and [len(call) for call in recorder.calls] == [6, 2]
    assert all(SEARCH_REWARD_KEY not in c.metrics for c in result.candidates)
    assert all(c.provenance["checkpoint"] == "final" for c in result.candidates)


@pytest.mark.parametrize("make_engine", SEARCH_ENGINES)
def test_beam_search_keeps_the_best_children_with_lineage_ids(make_engine: _EngineFactory) -> None:
    recorder = _Recorder()
    program = BeamSearch(checkpoints=[1, 2, 3, 4], beam_width=2, n_branch=2, metric="score")
    [result] = program.run([Task("t", {"members": 1})], make_engine(num_steps=4), {"r": recorder}, RngPlan.keyed(3))

    last_children = recorder.calls[-1]
    best = sorted((c.metrics["score"] for c in last_children), reverse=True)[:2]
    assert [c.metrics["score"] for c in result.candidates] == best, "best first, from the last checkpoint"
    assert all(re.fullmatch(r"t_[01](_[0-3]_[01]){4}", c.candidate_id) for c in result.candidates)
    assert all(c.task_id == "t" for c in result.candidates)


@pytest.mark.parametrize("make_engine", SEARCH_ENGINES)
def test_a_one_wide_one_branch_beam_equals_a_single_pass_in_compat_mode(make_engine: _EngineFactory) -> None:
    task = Task("t", {"members": 1})
    [beam] = BeamSearch(checkpoints=[4], beam_width=1, n_branch=1, metric="score").run(
        [task], make_engine(num_steps=4), {}, _compat(8)
    )
    [single] = SinglePass().run([task], make_engine(num_steps=4), {}, _compat(8))
    assert torch.equal(beam.candidates[0].payload, single.candidates[0].payload)


@pytest.mark.parametrize("make_engine", SEARCH_ENGINES)
def test_keyed_beam_search_does_not_depend_on_task_order(make_engine: _EngineFactory) -> None:
    program = BeamSearch(checkpoints=[2, 4], beam_width=2, n_branch=2, metric="score")
    a, b = Task("a", {"members": 1}), Task("b", {"members": 1})
    ab = program.run([a, b], make_engine(num_steps=4), {}, RngPlan.keyed(5))
    ba = program.run([b, a], make_engine(num_steps=4), {}, RngPlan.keyed(5))
    for x, y in ((ab[0], ba[1]), (ab[1], ba[0])):
        assert [c.candidate_id for c in x.candidates] == [c.candidate_id for c in y.candidates]
        assert all(torch.equal(p.payload, q.payload) for p, q in zip(x.candidates, y.candidates, strict=True))


def test_per_checkpoint_rewards_clip_normalize_weight_n_branch_and_scorer_selection() -> None:
    """Self-contained checkpoint settings: n_branch override, explicit scorers, clip/normalize/weight."""
    s_early = _Recorder(tag="a", val_offset=10.0)
    s_late = _Recorder(tag="b", val_offset=1.0)
    program = BeamSearch(
        checkpoints={
            1: BeamCheckpoint(
                n_branch=4,
                scorer_names=("early",),
                rewards={"a": RewardTerm(weight=2.0, clip={"min": 0.0, "max": 5.0}, normalize_by=5.0)},
                lookahead=False,
            ),
            4: BeamCheckpoint(
                scorer_names=("late",),
                rewards={"b": RewardTerm(weight=-1.0), "a": RewardTerm(weight=0.0)},
                lookahead=True,
            ),
        },
        beam_width=1,
        n_branch=2,
    )
    [result] = program.run(
        [Task("t", {"members": 1})], ToyEuclideanEngine(num_steps=4), {"early": s_early, "late": s_late}, _compat(2)
    )

    # Step 1 branched 1 * 4 = 4 children with only `early` scorer; step 4 branched 1 * 2 = 2 children with only `late`.
    assert [len(call) for call in s_early.calls] == [4]
    assert [len(call) for call in s_late.calls] == [2]
    assert len(result.candidates) == 1
    kept = result.candidates[0]
    # `b` is kept unclipped/unnegated while `search.reward = -b`.
    assert kept.metrics[SEARCH_REWARD_KEY] == pytest.approx(-kept.metrics["b"])
    assert kept.metrics["score"] == pytest.approx(kept.metrics["b"] - 1.0)


def test_empty_rewards_keep_the_first_branch_of_each_parent() -> None:
    program = BeamSearch(
        checkpoints={2: BeamCheckpoint()},
        beam_width=2,
        n_branch=2,
        save_rollouts=True,
    )
    [result] = program.run([Task("t", {"members": 1})], ToyEuclideanEngine(num_steps=4), {}, _compat(1))
    # The two survivors complete unbranched. All four rollouts retain distinct IDs.
    assert [c.candidate_id for c in result.candidates[:2]] == ["t_0_0_0", "t_1_0_0"]
    assert len(result.candidates) == 6
    assert len({c.candidate_id for c in result.candidates}) == 6


def test_ties_at_the_beam_cutoff_prefer_lower_branch_then_parent_rank() -> None:
    """Scorers see parent order while ties follow the upstream branch order."""

    class TiedScorer:
        name = "tied"

        def score(self, candidates: Sequence[Candidate]) -> ScoreResult:
            scores = [[0.0, 2.0, 3.0], [2.0, 0.0, 0.0]]
            return ScoreResult(
                metrics=[{"value": scores[c.provenance["parent_rank"]][c.provenance["branch"]]} for c in candidates]
            )

    program = BeamSearch([4], beam_width=2, n_branch=3, metric="value", save_rollouts=True)
    [result] = program.run(
        [Task("t", {"members": 1})], ToyEuclideanEngine(num_steps=4), {"s": TiedScorer()}, _compat(1)
    )

    assert [c.candidate_id for c in result.candidates[:2]] == ["t_0_0_2", "t_1_0_0"]
    assert [c.metrics[SEARCH_REWARD_KEY] for c in result.candidates[:2]] == [3.0, 2.0]
    assert len({c.candidate_id for c in result.candidates}) == len(result.candidates) == 6


def test_continuation_criteria_keeps_beam_when_any_survivor_passes_and_stops_when_all_fail() -> None:
    """Stopping happens only when every selected survivor fails; stopped tasks keep saved rollouts."""

    class _ThresholdScorer:
        name = "s"

        def __init__(self, scores: list[float], keys: list[float]) -> None:
            self.scores = scores
            self.keys = keys

        def score(self, candidates: Sequence[Candidate]) -> ScoreResult:
            return ScoreResult(
                metrics=[
                    {"val": self.scores[i], "k1": self.keys[i], "k2": self.keys[i] - 1.0}
                    for i in range(len(candidates))
                ]
            )

    # 2 survivors * 2 branches = 4 candidates. Top 2 by val are idx 0 (val=10, k1=5) and idx 1 (val=8, k1=1).
    # Criterion requires min_of=[k1, k2] >= 3.5 -> idx 0 passes (min(5,4)=4>=3.5), idx 1 fails -> whole beam continues.
    passing_scorer = _ThresholdScorer(scores=[10.0, 8.0, 1.0, 0.5], keys=[5.0, 1.0, 9.0, 9.0])
    prog_cont = BeamSearch(
        checkpoints={
            2: BeamCheckpoint(
                scorer_names=("s",),
                rewards={"val": RewardTerm(weight=1.0)},
                continuation_criteria={"gate": ThresholdSpec(min_of=("k1", "k2"), min=3.5)},
            )
        },
        beam_width=2,
        n_branch=2,
    )
    [cont_res] = prog_cont.run(
        [Task("t", {"members": 1})], ToyEuclideanEngine(num_steps=4), {"s": passing_scorer}, _compat(3)
    )
    assert len(cont_res.candidates) == 2

    # When idx 2/3 pass gate (k1=9) but LOSE selection (val=1, 0.5), both selected candidates fail -> task stops early.
    stopping_scorer = _ThresholdScorer(scores=[10.0, 8.0, 1.0, 0.5], keys=[2.0, 1.0, 9.0, 9.0])
    prog_stop = BeamSearch(
        checkpoints={
            2: BeamCheckpoint(
                scorer_names=("s",),
                rewards={"val": RewardTerm(weight=1.0)},
                continuation_criteria={"gate": ThresholdSpec(min_of=("k1", "k2"), min=3.5)},
            )
        },
        beam_width=2,
        n_branch=2,
        save_rollouts=True,
        save_criteria={"val": ThresholdSpec(min=7.5)},
    )
    [stop_res] = prog_stop.run(
        [Task("t", {"members": 1})], ToyEuclideanEngine(num_steps=4), {"s": stopping_scorer}, _compat(3)
    )
    # Stopped early (no final completion advances!), yet keeps the 2 saved step-2 rollouts with val >= 7.5.
    assert [c.metrics["val"] for c in stop_res.candidates] == [10.0, 8.0]
    assert all(c.provenance["rollout"] is True for c in stop_res.candidates)


def test_save_rollouts_deduplicates_final_beam_and_skips_clean_predictions() -> None:
    prog = BeamSearch(
        checkpoints={
            1: BeamCheckpoint(lookahead=False, rewards={"score": RewardTerm(weight=1.0)}),
            2: BeamCheckpoint(lookahead=True, rewards={"score": RewardTerm(weight=1.0)}),
            4: BeamCheckpoint(lookahead=True, rewards={"score": RewardTerm(weight=1.0)}),
        },
        beam_width=1,
        n_branch=2,
        save_rollouts=True,
    )
    [res] = prog.run([Task("t", {"members": 1})], ToyEuclideanEngine(num_steps=4), {}, _compat(4))
    # Final beam = 1 survivor from step 4 (`final`). Step 1 was clean (`lookahead=False`, never saved).
    # Step 2 had 2 rollouts (both saved). Step 4 had 2 candidates (1 survivor in final beam, 1 non-survivor saved).
    assert len(res.candidates) == 1 + 2 + 1
    assert "rollout" not in res.candidates[0].provenance
    assert all(c.provenance.get("rollout") is True for c in res.candidates[1:])
    assert all(not c.provenance.get("is_clean_prediction") for c in res.candidates)


def test_the_steps_a_program_acts_at_are_checked_in_one_place() -> None:
    assert check_steps((1, 4, 9), name="checkpoints", minimum=1) == [1, 4, 9]
    assert check_steps([0, 3], name="steps", minimum=0) == [0, 3]
    for bad in ([], [0, 2], [2, 2], [3, 2], [1.0], [True, 3], ["2"]):
        with pytest.raises(ValueError, match=r"checkpoints must be positive integers and strictly increasing, got"):
            check_steps(bad, name="checkpoints", minimum=1)
    with pytest.raises(ValueError, match=r"steps must be non-negative integers and strictly increasing, got \[-1\]"):
        check_steps([-1], name="steps", minimum=0)
    # the spec layer builds the program, so a bad list is refused in the same words there
    for bad in ([2, 2], [0, 2], []):
        with pytest.raises(ValueError, match="strictly increasing"):
            BeamSearchSpec(checkpoints=bad, beam_width=1, n_branch=1, metric="m")


def test_beam_search_validates_upstream_search_invariants() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        BeamSearch(checkpoints=[2, 2], beam_width=1, n_branch=1, metric="score")
    with pytest.raises(ValueError, match="strictly increasing"):
        BeamSearch(checkpoints=[0, 2], beam_width=1, n_branch=1, metric="score")
    with pytest.raises(ValueError, match="at least 1"):
        BeamSearch(checkpoints=[2], beam_width=0, n_branch=1, metric="score")
    with pytest.raises(ValueError, match="save_criteria requires save_rollouts"):
        BeamSearch(checkpoints=[2], beam_width=1, n_branch=1, metric="score", save_criteria={"score": {"min": 0.0}})
    with pytest.raises(ValueError, match="beyond the plan"):
        BeamSearch(checkpoints=[9], beam_width=1, n_branch=1, metric="score").run(
            [Task("t", {"members": 1})], ToyEuclideanEngine(num_steps=4), {}, RngPlan.keyed(0)
        )
    with pytest.raises(ValueError, match="schedule end cannot use clean prediction"):
        BeamSearch(checkpoints={4: BeamCheckpoint(lookahead=False, rewards={})}, beam_width=1, n_branch=1).run(
            [Task("t", {"members": 1})], ToyEuclideanEngine(num_steps=4), {}, RngPlan.keyed(0)
        )
    with pytest.raises(ValueError, match="continuation_criteria must target checkpoints before the schedule end"):
        BeamSearch(
            checkpoints={4: BeamCheckpoint(rewards={}, continuation_criteria={"score": {"min": 0.0}})},
            beam_width=1,
            n_branch=1,
        ).run([Task("t", {"members": 1})], ToyEuclideanEngine(num_steps=4), {}, RngPlan.keyed(0))
    oracle = OracleScorer(
        "o",
        CallableOracleProvider(
            "toy", lambda rs: [OracleResponse(r.request_id, OracleStatus.OK, {"x": 1.0}) for r in rs]
        ),
        lambda c: OracleRequest(c.candidate_id, _dummy_resolved()),
        resources=ResourceProfile(external_process=True),
    )
    with pytest.raises(ValueError, match="external/oracle scorers"):
        BeamSearch(
            checkpoints={2: BeamCheckpoint(lookahead=False, scorer_names=("o",), rewards={})},
            beam_width=1,
            n_branch=1,
        ).run([Task("t", {"members": 1})], ToyEuclideanEngine(num_steps=4), {"o": oracle}, RngPlan.keyed(0))
    with pytest.raises(ValueError, match="No finite rewards"):
        BeamSearch(checkpoints=[2], beam_width=1, n_branch=1, metric="missing_key").run(
            [Task("t", {"members": 1})], ToyEuclideanEngine(num_steps=4), {}, RngPlan.keyed(0)
        )
    with pytest.raises(ValueError, match="one candidate per state"):
        BeamSearch(checkpoints=[4], beam_width=1, n_branch=1, metric="score").run(
            [Task("t", {"members": 2})], ToyEuclideanEngine(num_steps=4), {}, RngPlan.keyed(0)
        )
    with pytest.raises(CapabilityError, match="segmentable, branchable"):
        check_capabilities(ToyEuclideanEngine(segmentable=False), BeamSearch([2], 1, 1, "score"))
    no_aux = Capabilities(segmentable=True, branchable=True, context_rng=True, carries_aux_state=False)
    check_capabilities(no_aux, BeamSearch([2], 1, 1, "score", lookahead=True))
    with pytest.raises(CapabilityError, match="carries_aux_state"):
        check_capabilities(no_aux, BeamSearch([2], 1, 1, "score", lookahead=False))


def test_beam_search_spec_round_trips_rich_checkpoint_config_through_json() -> None:
    cfg = WorkflowConfig(
        adapter="design",
        engine={"model_source": "rfproteina"},
        scorers={
            "design": {"kind": "metrics", "provider": "design"},
            "oracle": {"kind": "head", "source": "sc_backbone_rmsd"},
        },
        program={
            "kind": "beam_search",
            "beam_width": 2,
            "n_branch": 2,
            "save_rollouts": True,
            "save_criteria": {"search.reward": {"min": 0.5}},
            "checkpoints": {
                "20": {
                    "n_branch": 4,
                    "scorer_names": ["design"],
                    "use_clean_prediction": True,
                    "rewards": {"design.helix_fraction": {"weight": 1.0, "clip": {"max": 0.8}, "normalize_by": 0.8}},
                    "continuation_criteria": {"design.helix_fraction": {"min": 0.1}},
                },
                "60": {
                    "scorer_names": ["oracle"],
                    "rewards": {"oracle.sc_backbone_rmsd": {"weight": -1.0}},
                },
            },
        },
    )
    reloaded = WorkflowConfig.model_validate_json(cfg.model_dump_json())
    assert reloaded.program == cfg.program
    built = reloaded.program.build()
    assert isinstance(built, BeamSearch)
    assert built.checkpoints[20].lookahead is False
    assert built.checkpoints[20].n_branch == 4
    assert built.checkpoints[60].lookahead is True


@pytest.mark.parametrize("partial_t", [np.float32(0.5), np.int64(0), torch.tensor(0.25)])
def test_beam_search_accepts_any_real_partial_t(partial_t) -> None:
    beam = BeamSearch(checkpoints=[4], beam_width=1, n_branch=1, metric="payload.score", partial_t=partial_t)
    assert beam.partial_t == float(partial_t)


def test_beam_search_supports_partial_t_save_states_and_resume(tmp_path) -> None:
    from bionemo_ir.experimental.workflows.tasks.design.engine import DesignEngine

    class _CountingDesignModel:
        def plan_steps(self) -> int:
            return 6

        def schedule(self) -> dict[str, torch.Tensor]:
            return {"bb_ca": torch.linspace(0.0, 1.0, 7), "local_latents": torch.linspace(0.0, 1.0, 7)}

        def encode_state(self, batch, generator):
            del batch, generator
            return {"bb_ca": torch.ones(1, 2, 3), "local_latents": torch.ones(1, 2, 4)}

        def sample_reference(self, batch, generator):
            del batch
            return {
                "bb_ca": torch.randn(1, 2, 3, generator=generator),
                "local_latents": torch.randn(1, 2, 4, generator=generator),
            }

        def corrupt(self, batch, clean, step, schedule, generator):
            del batch, generator
            scale = float(schedule["bb_ca"][step])
            return {k: v * scale for k, v in clean.items()}

        def advance(self, batch, state, segment, schedule, generator, clean_prediction):
            del batch, schedule, clean_prediction
            start, end = segment
            step_delta = float(end - start)
            jitter = float(torch.randn(1, generator=generator).item()) if generator is not None else 0.0
            moved = {k: v + step_delta + 0.01 * jitter for k, v in state.items()}
            clean = {k: v + 10.0 for k, v in moved.items()}
            return moved, clean, {"last_step": end}

        def decode(self, batch, state, extras):
            del batch, extras
            return {"score": float(state["bb_ca"].mean().item())}

    class _ScorePayload:
        name = "payload"

        def score(self, candidates):
            return ScoreResult(metrics=[{"payload.score": float(c.payload["score"])} for c in candidates])

    engine = DesignEngine(_CountingDesignModel())
    task = Task("task/1", {"clean": 1.0})

    # 1. Partial-t start at step 3 (halfway of 6 steps), saving checkpoint states at step 4.
    save_dir = tmp_path / "states"
    prog_partial = BeamSearch(
        checkpoints=[4, 6],
        beam_width=2,
        n_branch=2,
        metric="payload.score",
        partial_t=0.5,
        save_states_dir=save_dir,
    )
    assert prog_partial.requires.partial is True
    [res] = prog_partial.run([task], engine, {"payload": _ScorePayload()}, RngPlan.keyed(seed=7))
    assert len(res.candidates) == 2
    saved = res.info.get("saved_states", {})
    assert list(saved) == [4]
    assert len(saved[4]) == 2
    for path_str in saved[4]:
        p = tmp_path / "states" / path_str.split("/")[-1]
        assert p.is_file()
        payload = torch.load(p, map_location="cpu", weights_only=True)
        assert payload["format"] == "bionemo_ir.design_state.v1"
        assert payload["step"] == 4

    # 2. Resume from a saved step-4 checkpoint state; step-2 and step-4 checkpoints are skipped cleanly.
    prog_resume = BeamSearch(
        checkpoints=[2, 4, 6],
        beam_width=1,
        n_branch=2,
        metric="payload.score",
        resume_from=saved[4][0],
    )
    [resumed] = prog_resume.run([task], engine, {"payload": _ScorePayload()}, RngPlan.keyed(seed=11))
    assert len(resumed.candidates) == 1
    assert resumed.candidates[0].provenance["step"] == 6

    # 3. Resume also accepts upstream {"step": int, "x": {mode: tensor}} checkpoints.
    upstream_ckpt = tmp_path / "upstream_step3.pt"
    torch.save(
        {"step": 3, "x": {"bb_ca": torch.full((1, 2, 3), 2.5), "local_latents": torch.zeros(1, 2, 4)}},
        upstream_ckpt,
    )
    prog_upstream = BeamSearch(
        checkpoints=[3, 5, 6],
        beam_width=1,
        n_branch=1,
        metric="payload.score",
        resume_from=upstream_ckpt,
    )
    [res_up] = prog_upstream.run([task], engine, {"payload": _ScorePayload()}, RngPlan.keyed(seed=13))
    assert res_up.candidates[0].provenance["step"] == 6

    # 4. Validation: partial_t bounds, mutual exclusivity with resume_from, and checkpoints <= partial start.
    with pytest.raises(ValueError, match=r"\[0, 1\)"):
        BeamSearch(checkpoints=[4], beam_width=1, n_branch=1, metric="payload.score", partial_t=1.0)
    with pytest.raises(ValueError, match="mutually exclusive"):
        BeamSearch(
            checkpoints=[4],
            beam_width=1,
            n_branch=1,
            metric="payload.score",
            partial_t=0.5,
            resume_from=saved[4][0],
        )
    with pytest.raises(ValueError, match="not strictly greater than partial start step"):
        BeamSearch(checkpoints=[2, 4], beam_width=1, n_branch=1, metric="payload.score", partial_t=0.5).run(
            [task], engine, {"payload": _ScorePayload()}, RngPlan.keyed(seed=1)
        )

    # 5. BeamSearchSpec JSON round-trip preserves partial_t / save_states_dir / resume_from.
    spec = BeamSearchSpec(
        checkpoints=[4, 6],
        beam_width=2,
        n_branch=2,
        metric="payload.score",
        partial_t=0.5,
        save_states_dir=str(save_dir),
    )
    reloaded = BeamSearchSpec.model_validate_json(spec.model_dump_json())
    assert reloaded.partial_t == 0.5
    assert reloaded.save_states_dir == str(save_dir)
    assert reloaded.build().partial_t == 0.5


def _handover_engine(seeds: list[int] | None = None, *, inputs: list[tuple[int, torch.Tensor]] | None = None):
    """A six-step design engine whose state moves by the step count, so a resume is checkable by arithmetic."""
    from bionemo_ir.experimental.workflows.tasks.design.engine import DesignEngine

    class _Model:
        def plan_steps(self) -> int:
            return 6

        def schedule(self) -> dict[str, torch.Tensor]:
            return {"bb_ca": torch.linspace(0.0, 1.0, 7)}

        def encode_state(self, batch, generator):
            del batch, generator
            return {"bb_ca": torch.ones(1, 2, 3)}

        def sample_reference(self, batch, generator):
            del batch
            return {"bb_ca": torch.randn(1, 2, 3, generator=generator)}

        def corrupt(self, batch, clean, step, schedule, generator):
            del batch, generator, schedule, step
            return dict(clean)

        def advance(self, batch, state, segment, schedule, generator, clean_prediction):
            del batch, schedule
            start, end = segment
            if inputs is not None:
                inputs.append((start, state["bb_ca"].clone()))
            if start:
                assert clean_prediction is not None
                assert torch.all(clean_prediction["bb_ca"] == start)
            if seeds is not None:
                seeds.append(generator.initial_seed())
            jitter = float(torch.randn(1, generator=generator).item()) if generator is not None else 0.0
            moved = {k: v + float(end - start) + 0.01 * jitter for k, v in state.items()}
            # The clean prediction carries the step it was made at, so a resume that drops it is visible.
            clean = {k: torch.full_like(v, float(end)) for k, v in moved.items()}
            return moved, clean, {"last_step": end}

        def decode(self, batch, state, extras):
            del batch, extras
            return {"score": float(state["bb_ca"].mean().item())}

    class _Score:
        name = "payload"

        def score(self, candidates):
            return ScoreResult(metrics=[{"payload.score": float(c.payload["score"])} for c in candidates])

    return DesignEngine(_Model()), {"payload": _Score()}


def test_beam_search_exports_every_child_unpruned_and_resumes_a_chosen_beam(tmp_path: Path) -> None:
    engine, scorers = _handover_engine()
    task = Task("task/1", {"clean": 1.0})
    states = tmp_path / "states"

    # Export: stop at the first checkpoint, keep all beam_width x n_branch children, save each one's state.
    export = BeamSearch(
        checkpoints=[2, 4, 6],
        beam_width=2,
        n_branch=2,
        metric="payload.score",
        save_states_dir=states,
        export_children=True,
    )
    [exported] = export.run([task], engine, scorers, RngPlan.keyed(seed=3))
    assert len(exported.candidates) == 4
    assert exported.info["exported_states"]["step"] == 2
    paths = exported.info["exported_states"]["paths"]
    assert len(paths) == 4
    assert "saved_states" not in exported.info
    payloads = [torch.load(path, map_location="cpu", weights_only=True) for path in paths]
    assert {payload["step"] for payload in payloads} == {2}
    assert all(payload["clean_prediction"] is not None for payload in payloads)
    # The state is the child's own, so the four are distinct (each drew its own jitter).
    means = [float(payload["value"]["bb_ca"].mean()) for payload in payloads]
    assert len(set(means)) == 4

    # Resume a chosen beam of two distinct states: slots 0 and 1 start where the caller said, not where one clone says.
    chosen = [paths[3], paths[1]]
    resume = BeamSearch(
        checkpoints=[2, 4, 6],
        beam_width=2,
        n_branch=1,
        metric="payload.score",
        resume_from=chosen,
    )
    inputs: list[tuple[int, torch.Tensor]] = []
    resume_engine, _ = _handover_engine(inputs=inputs)
    [resumed] = resume.run([task], resume_engine, scorers, RngPlan.keyed(seed=4))
    assert resumed.info["start_step"] == 2
    assert resumed.info["resumed_from"] == [str(path) for path in chosen]
    assert len(resumed.candidates) == 2
    # Check the selected states before either slot draws fresh jitter.
    first_inputs = [state for start, state in inputs if start == resumed.info["start_step"]]
    for state, index in zip(first_inputs, (3, 1), strict=True):
        assert torch.equal(state, payloads[index]["value"]["bb_ca"])

    finals = sorted(c.metrics["payload.score"] for c in resumed.candidates)
    expected = sorted([means[3] + 4.0, means[1] + 4.0])
    assert finals == pytest.approx(expected, abs=0.1)
    assert abs(finals[0] - finals[1]) > 1e-3

    # One path keeps its old meaning: cloned into every slot.
    single = BeamSearch(checkpoints=[4, 6], beam_width=2, n_branch=1, metric="payload.score", resume_from=paths[0])
    [cloned] = single.run([task], engine, scorers, RngPlan.keyed(seed=5))
    assert len(cloned.candidates) == 2


def test_search_preserves_branch_seeds_and_resumes_at_the_saved_step(tmp_path: Path) -> None:
    """A batch-capable engine still gets distinct per-child streams, even after resume."""
    from bionemo_ir.experimental.workflows.rng import derive_search_seed

    seeds: list[int] = []
    engine, scorers = _handover_engine(seeds)
    engine.capabilities = replace(engine.capabilities, batched=True)
    rng = RngPlan.for_seed(11, "rfd4", steps=(0, 2, 4, 6))
    task = Task("t", {"clean": 1.0})
    path = None
    for start in (0, 2):
        search = BeamSearch(
            checkpoints=[2, 4, 6],
            beam_width=1,
            n_branch=2,
            metric="payload.score",
            export_children=True,
            save_states_dir=tmp_path,
            resume_from=path,
        )
        [result] = search.run([task], engine, scorers, rng)
        path = result.info["exported_states"]["paths"][0]
        assert seeds == [
            derive_search_seed(11, stream, 0, branch, boundary)
            for branch in (0, 1)
            for stream, boundary in ((1, start), (2, start + 2))
        ]
        seeds.clear()


@pytest.mark.parametrize("resume_from", ["", ["one.pt", ""]])
def test_empty_resume_paths_are_rejected(resume_from: str | list[str]) -> None:
    """Reject empty paths before pathlib converts them to the current directory."""
    with pytest.raises(ValueError, match="resume_from"):
        BeamSearchSpec(checkpoints=[2], beam_width=2, n_branch=1, metric="score", resume_from=resume_from)
    with pytest.raises(ValueError, match="resume_from"):
        BeamSearch(checkpoints=[2], beam_width=2, n_branch=1, metric="score", resume_from=resume_from)


def test_beam_search_handover_refuses_what_it_cannot_honour(tmp_path: Path) -> None:
    engine, scorers = _handover_engine()
    task = Task("task/1", {"clean": 1.0})
    with pytest.raises(ValueError, match="requires save_states_dir"):
        BeamSearch(checkpoints=[2, 6], beam_width=1, n_branch=1, metric="payload.score", export_children=True)
    with pytest.raises(ValueError, match="one per beam slot"):
        BeamSearch(
            checkpoints=[4, 6],
            beam_width=2,
            n_branch=1,
            metric="payload.score",
            resume_from=[tmp_path / "a.pt"],
        )
    # Nothing to continue when the first checkpoint is the plan's end.
    with pytest.raises(ValueError, match="before the plan's end"):
        BeamSearch(
            checkpoints=[6],
            beam_width=1,
            n_branch=1,
            metric="payload.score",
            save_states_dir=tmp_path,
            export_children=True,
        ).run([task], engine, scorers, RngPlan.keyed(seed=1))
    # States from different steps are not one beam.
    first = (
        BeamSearch(
            checkpoints=[2, 4, 6],
            beam_width=1,
            n_branch=1,
            metric="payload.score",
            save_states_dir=tmp_path,
            export_children=True,
        )
        .run([task], engine, scorers, RngPlan.keyed(seed=1))[0]
        .info["exported_states"]["paths"][0]
    )
    later = tmp_path / "later.pt"
    saved = torch.load(first, map_location="cpu", weights_only=True)
    torch.save({**saved, "step": 4}, later)
    with pytest.raises(ValueError, match="different steps"):
        BeamSearch(
            checkpoints=[4, 6], beam_width=2, n_branch=1, metric="payload.score", resume_from=[first, later]
        ).run([task], engine, scorers, RngPlan.keyed(seed=1))


def test_beam_search_spec_carries_export_and_per_slot_resume(tmp_path: Path) -> None:
    spec = BeamSearchSpec(
        checkpoints=[2, 6],
        beam_width=2,
        n_branch=2,
        metric="payload.score",
        save_states_dir=str(tmp_path),
        export_children=True,
    )
    assert BeamSearchSpec.model_validate_json(spec.model_dump_json()).build().export_children is True
    resume = BeamSearchSpec(
        checkpoints=[2, 6], beam_width=2, n_branch=1, metric="payload.score", resume_from=["a.pt", "b.pt"]
    )
    built = BeamSearchSpec.model_validate_json(resume.model_dump_json()).build()
    assert [path.name for path in built.resume_from] == ["a.pt", "b.pt"]
