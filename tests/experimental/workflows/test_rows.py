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

"""A state may hold several rows (members): the engine starts them, advances them together and reads one out per row."""

from __future__ import annotations

import pytest
import torch

from bionemo_ir.experimental.workflows import (
    BestOfN,
    Candidate,
    Capabilities,
    CapabilityError,
    InitMode,
    Program,
    RngPlan,
    Segment,
    SinglePass,
    Task,
    TopKSelector,
    check_capabilities,
    keep_best,
)
from tests.experimental.workflows.toy_engines import ToyBatchedEngine, ToyEuclideanEngine


def test_a_row_count_is_a_positive_integer_or_the_engines_to_choose() -> None:
    assert InitMode().rows is None, "left to the engine, which reads the ensemble size from its task"
    assert InitMode("noise", rows=4).rows == 4
    for bad in (0, -1, True):
        with pytest.raises(ValueError, match="rows must be a positive integer"):
            InitMode("noise", rows=bad)  # type: ignore[arg-type]


def test_batched_is_a_capability_a_program_can_require() -> None:
    class _NeedsRows(Program):
        requires = Capabilities(batched=True, context_rng=True)

        def run(self, tasks, engines, scorers, rng):  # type: ignore[no-untyped-def]
            raise NotImplementedError

    check_capabilities(ToyBatchedEngine(), _NeedsRows())
    with pytest.raises(CapabilityError, match="requires batched"):
        check_capabilities(ToyEuclideanEngine(), _NeedsRows())
    merged = Capabilities(batched=True).merged_with(Capabilities(partial=True))
    assert merged.batched and merged.partial


def test_a_program_that_drives_the_rows_branches_and_resamples_with_select() -> None:
    engine = ToyBatchedEngine(num_steps=4)
    task = Task("t", {"members": 1})
    prepared = engine.prepare(task.batch)
    ctx = RngPlan.keyed(3).context("t", 0)

    state = engine.init_state(prepared, InitMode("noise", rows=3), ctx)
    assert len(engine.readout(prepared, state)) == 3, "the program, not the task, set the row count"

    branched = state.select([0, 0, 1, 1, 2, 2])
    stepped = engine.advance(prepared, branched, Segment(0, 4), ctx)
    assert engine.calls.advance == [(0, 4)], "every row advances in one call"
    candidates = engine.readout(prepared, stepped)
    assert [c.candidate_id for c in candidates] == ["m0", "m1", "m2", "m3", "m4", "m5"]

    survivors = stepped.select([5, 5, 0])
    again = engine.readout(prepared, survivors)
    assert torch.equal(again[0].payload["x"], candidates[5].payload["x"])
    assert torch.equal(again[1].payload["x"], candidates[5].payload["x"]), "select allows duplicates"


def test_an_engine_without_rows_keeps_one_member_per_state() -> None:
    engine = ToyEuclideanEngine()
    assert not engine.capabilities.batched
    prepared = engine.prepare({"members": 1})
    state = engine.init_state(prepared, InitMode("noise"), RngPlan.keyed(0).context("t", 0))
    assert len(engine.readout(prepared, state)) == 1


def test_a_single_pass_returns_every_row_in_the_engines_order() -> None:
    engine = ToyBatchedEngine()
    [result] = SinglePass().run([Task("t", {"members": 4})], engine, {}, RngPlan.keyed(1))
    assert [c.candidate_id for c in result.candidates] == ["m0", "m1", "m2", "m3"]
    assert result.considered == 4


def test_a_single_pass_ranks_the_rows_best_first_and_keeps_the_best() -> None:
    engine = ToyBatchedEngine()
    task = Task("t", {"members": 5})
    [everything] = SinglePass().run([task], engine, {}, RngPlan.keyed(1))
    by_score = sorted(everything.candidates, key=lambda c: -c.metrics["score"])

    [ranked] = SinglePass(metric="score").run([task], engine, {}, RngPlan.keyed(1))
    assert [c.candidate_id for c in ranked.candidates] == [c.candidate_id for c in by_score]

    [kept] = SinglePass(metric="score", keep=2).run([task], engine, {}, RngPlan.keyed(1))
    assert [c.candidate_id for c in kept.candidates] == [c.candidate_id for c in by_score[:2]]
    assert kept.considered == 5, "the cut reports how many rows it looked at"


def test_candidates_that_tie_keep_the_engines_order() -> None:
    engine = ToyBatchedEngine()
    [result] = SinglePass(metric="absent", keep=2).run([Task("t", {"members": 3})], engine, {}, RngPlan.keyed(1))
    assert [c.candidate_id for c in result.candidates] == ["m0", "m1"]


def test_a_candidate_without_the_metric_ranks_after_every_candidate_that_has_it() -> None:
    candidates = [
        Candidate("none", payload={}),
        Candidate("low", payload={}, metrics={"score": -5.0}),
        Candidate("high", payload={}, metrics={"score": 1.0}),
    ]
    kept = keep_best(candidates, "score", TopKSelector(3), RngPlan.keyed(0).context("t"))
    assert [c.candidate_id for c in kept] == ["high", "low", "none"]


def test_ranking_rejects_a_keep_without_a_metric_and_a_bad_keep() -> None:
    with pytest.raises(ValueError, match="keep needs a metric"):
        SinglePass(keep=2)
    with pytest.raises(ValueError, match="keep must be a positive integer"):
        SinglePass(metric="score", keep=0)


def test_best_of_n_may_keep_more_than_it_draws_when_a_state_holds_rows() -> None:
    engine = ToyBatchedEngine()
    program = BestOfN(n=2, metric="score", selector=TopKSelector(3))
    [result] = program.run([Task("t", {"members": 2})], engine, {}, RngPlan.keyed(2))
    assert result.considered == 4 and len(result.candidates) == 3
    assert {c.candidate_id for c in result.candidates} <= {"t_0_0", "t_0_1", "t_1_0", "t_1_1"}, "rows suffix the id"


def test_keeping_more_than_n_needs_an_engine_with_rows() -> None:
    program = BestOfN(n=2, metric="score", selector=TopKSelector(3))
    assert program.requires.batched
    check_capabilities(ToyBatchedEngine(), program)
    with pytest.raises(CapabilityError, match="requires batched"):
        check_capabilities(ToyEuclideanEngine(), program)
    assert not BestOfN(n=2, metric="score", selector=TopKSelector(2)).requires.batched
