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
"""Engine kinds: every engine subclasses ``Engine``, and a scorer can run on a ``ScoreEngine``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest
import torch

from bionemo_ir.experimental.workflows import (
    NULL_CONTEXT,
    NULL_PLAN,
    SEED_PROVENANCE,
    BestOfN,
    Candidate,
    Cascade,
    CascadeStep,
    Engine,
    EngineScorer,
    GenerativeEngine,
    InitMode,
    RngPlan,
    ScoreEngine,
    Segment,
    SinglePass,
    Task,
    TopKSelector,
    is_null_context,
)
from tests.experimental.workflows.toy_engines import (
    ToyBatchedEngine,
    ToyEuclideanEngine,
    ToyManifoldEngine,
    ToyPhaseSpaceEngine,
)


class _Norm(ScoreEngine):
    """Scores a vector by its negative norm; counts its evaluations."""

    def __init__(self) -> None:
        self.evaluated = 0

    def prepare(self, batch: Mapping[str, Any]) -> Any:
        return torch.as_tensor(batch["x"], dtype=torch.float32)

    def evaluate(self, prepared: Any) -> Mapping[str, float]:
        self.evaluated += 1
        return {"neg_norm": -float(prepared.norm()), "dim": float(prepared.numel())}


def test_an_engine_must_implement_every_call() -> None:
    class _Partial(Engine):
        def plan(self, task: Task) -> Any:  # pragma: no cover - never instantiated
            return None

    with pytest.raises(TypeError, match="abstract"):
        _Partial()  # type: ignore[abstract]
    with pytest.raises(TypeError, match="evaluate"):
        ScoreEngine()  # type: ignore[abstract]


def test_the_toy_engines_are_generative_engines() -> None:
    for engine in (ToyEuclideanEngine(), ToyManifoldEngine(), ToyPhaseSpaceEngine()):
        assert isinstance(engine, GenerativeEngine) and isinstance(engine, Engine)


def test_a_score_engine_runs_its_evaluation_as_one_step() -> None:
    engine = _Norm()
    [result] = SinglePass().run([Task("t", {"x": [3.0, 4.0]})], engine, {}, NULL_PLAN)

    assert engine.plan(Task("t")).num_steps == 1 and engine.capabilities.missing_for(engine.capabilities) == []
    assert result.candidates[0].metrics == {"neg_norm": -5.0, "dim": 2.0}
    assert result.candidates[0].task_id == "t" and engine.evaluated == 1


def test_a_score_engine_checks_its_mode_segment_and_state() -> None:
    engine = _Norm()
    prepared = engine.prepare({"x": [1.0]})
    with pytest.raises(ValueError, match="as given"):
        engine.init_state(prepared, InitMode("corrupt", t=0.5), NULL_CONTEXT)
    state = engine.init_state(prepared, InitMode("noise"), NULL_CONTEXT)
    with pytest.raises(ValueError, match="before reading"):
        engine.readout(prepared, state)
    with pytest.raises(ValueError, match="one segment"):
        engine.advance(prepared, state, Segment(0, 2), NULL_CONTEXT)

    done = engine.advance(prepared, state, Segment(0, 1), NULL_CONTEXT)
    assert state.serialize() == b"" and done.serialize() != b""
    assert done.clone().serialize() == done.serialize() == done.select([0, 0]).serialize()
    with pytest.raises(ValueError, match="what='final'"):
        engine.readout(prepared, done, what="clean")


def test_score_state_serialize_includes_extras() -> None:
    class _WithExtras(ScoreEngine):
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def evaluate(self, prepared: Any) -> Mapping[str, float]:
            del prepared
            return {"score": 1.0}

        def evaluate_with_extras(self, prepared: Any) -> tuple[Mapping[str, float], Mapping[str, Any]]:
            return self.evaluate(prepared), {"tag": self.tag}

    first = _WithExtras("a")
    second = _WithExtras("b")
    s1 = first.advance({}, first.init_state({}, InitMode("noise"), NULL_CONTEXT), Segment(0, 1), NULL_CONTEXT)
    s2 = second.advance({}, second.init_state({}, InitMode("noise"), NULL_CONTEXT), Segment(0, 1), NULL_CONTEXT)
    assert s1.clone().serialize() == s1.serialize()
    assert s1.serialize() != s2.serialize()


def test_an_engine_scorer_prefixes_the_metrics_of_its_score_engine() -> None:
    engine = _Norm()
    scorer = EngineScorer("norm", engine, to_batch=lambda c: {"x": c.payload})

    result = scorer.score([Candidate("a", payload=[3.0, 4.0]), Candidate("b", payload=[0.0])])

    assert result.metrics == [{"norm.neg_norm": -5.0, "norm.dim": 2.0}, {"norm.neg_norm": 0.0, "norm.dim": 1.0}]
    assert scorer.score([]).metrics == [] and engine.evaluated == 2


class _Draws(ScoreEngine):
    """A score engine whose model draws from the process generators while it evaluates."""

    def evaluate(self, prepared: Any) -> Mapping[str, float]:
        del prepared
        return {"draw": float(torch.rand(()))}


def test_an_engine_scorer_keys_the_draws_of_an_evaluation_on_the_candidates_seed() -> None:
    scorer = EngineScorer("affinity", _Draws(), to_batch=lambda c: {})
    seeded = Candidate("a", payload={}, provenance={SEED_PROVENANCE: 5})

    def score(candidate: Candidate, process_seed: int) -> float:
        torch.manual_seed(process_seed)
        return scorer.score([candidate]).metrics[0]["affinity.draw"]

    assert score(seeded, 1) == score(seeded, 2), "the same candidate scores the same under any process seed"
    other_seed = Candidate("a", payload={}, provenance={SEED_PROVENANCE: 6})
    other_id = Candidate("b", payload={}, provenance={SEED_PROVENANCE: 5})
    assert score(other_seed, 1) != score(seeded, 1) and score(other_id, 1) != score(seeded, 1)
    unseeded = Candidate("a", payload={})
    assert score(unseeded, 1) != score(unseeded, 2), "without a seed the process randomness is left alone"


def test_a_scorer_inside_a_run_replays_the_candidate_it_scores() -> None:
    scorer = EngineScorer("affinity", _Draws(), to_batch=lambda c: {})
    program = BestOfN(3, "affinity.draw", TopKSelector(3))

    def metrics(process_seed: int) -> list[float]:
        torch.manual_seed(process_seed)
        task = Task("t", {"members": 1}, provenance={SEED_PROVENANCE: 5})
        [result] = program.run([task], ToyEuclideanEngine(), {"affinity": scorer}, RngPlan.keyed(5))
        return [c.metrics["affinity.draw"] for c in result.candidates]

    first = metrics(1)
    assert first == metrics(2) and len(set(first)) == 3, "each member draws its own values, whatever the process seed"


def test_a_cascade_step_scores_its_candidates_under_the_seed_of_the_request() -> None:
    scorer = EngineScorer("affinity", _Draws(), to_batch=lambda c: {})
    steps = [
        CascadeStep("fold", SinglePass()),
        CascadeStep("rank", BestOfN(2, "affinity.draw", TopKSelector(2)), scorer_names=("affinity",)),
    ]

    def metrics(process_seed: int) -> list[float]:
        torch.manual_seed(process_seed)
        task = Task("t", {"members": 1}, provenance={SEED_PROVENANCE: 5})
        [result] = Cascade(steps).run([task], ToyBatchedEngine(), {"affinity": scorer}, RngPlan.keyed(5))
        return [c.metrics["affinity.draw"] for c in result.candidates]

    assert metrics(1) == metrics(2)


def test_an_engine_scorer_hands_the_candidates_seed_to_the_featurizer_of_its_engine() -> None:
    class _Seen(ScoreEngine):
        def __init__(self) -> None:
            self.batches: list[Mapping[str, Any]] = []

        def prepare(self, batch: Mapping[str, Any]) -> Any:
            self.batches.append(batch)
            return batch

        def evaluate(self, prepared: Any) -> Mapping[str, float]:
            return {"ok": 1.0}

    engine = _Seen()
    scorer = EngineScorer("s", engine, to_batch=lambda c: {"x": 1})
    scorer.score([Candidate("a", payload={}, provenance={SEED_PROVENANCE: 9}), Candidate("b", payload={})])
    assert engine.batches == [{"x": 1, "random_seed": 9}, {"x": 1}], "a batch that names a seed keeps its own"


def test_an_engine_scorer_needs_a_score_engine_and_a_name() -> None:
    with pytest.raises(TypeError, match="ScoreEngine"):
        EngineScorer("x", ToyEuclideanEngine())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must not be empty"):
        EngineScorer("", _Norm())


def test_best_of_n_ranks_generated_members_with_a_score_engine() -> None:
    """A generative engine samples, a score engine ranks: the member nearest zero wins."""
    scorer = EngineScorer("norm", _Norm(), to_batch=lambda c: {"x": c.payload})
    [result] = BestOfN(n=5, metric="norm.neg_norm").run(
        [Task("t", {"members": 1})], ToyEuclideanEngine(), {"norm": scorer}, RngPlan.keyed(seed=3)
    )
    [kept] = result.candidates

    assert result.considered == 5
    assert kept.metrics["norm.neg_norm"] == pytest.approx(kept.metrics["score"])


def test_the_null_context_survives_pickling() -> None:
    import pickle

    assert is_null_context(NULL_CONTEXT) and is_null_context(pickle.loads(pickle.dumps(NULL_CONTEXT)))
    assert not is_null_context(RngPlan.keyed(0).context("t", 0))
