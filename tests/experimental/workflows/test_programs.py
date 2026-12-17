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
"""Conformance tests: every shipped program runs against every toy engine, on CPU."""

from __future__ import annotations

import ast
import inspect
from collections.abc import Mapping, Sequence
from pathlib import Path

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
    BestOfN,
    CallableOracleProvider,
    Candidate,
    CandidateSet,
    Capabilities,
    CapabilityError,
    Cascade,
    CascadeStep,
    CostModel,
    Engine,
    HeadScorer,
    InitMode,
    OracleScorer,
    Partial,
    Program,
    Rescore,
    ResourceProfile,
    RngPlan,
    Rounds,
    Scorer,
    ScoreResult,
    Segment,
    SinglePass,
    Task,
    TopKSelector,
    check_capabilities,
    programs,
)
from tests.experimental.workflows.toy_engines import ToyEuclideanEngine, ToyManifoldEngine, ToyPhaseSpaceEngine

ENGINES = [
    pytest.param(ToyEuclideanEngine, id="euclidean"),
    pytest.param(ToyManifoldEngine, id="manifold"),
    pytest.param(ToyPhaseSpaceEngine, id="phase_space"),
]


def _ctx(seed: int = 0) -> SamplingContext:
    return SamplingContext.create(torch.device("cpu"), seed=seed)


def _plan(seed: int = 0) -> RngPlan:
    """A compat plan: every draw from one context, in the program's documented order."""
    return RngPlan.compat(_ctx(seed))


@pytest.mark.parametrize("make_engine", ENGINES)
def test_single_pass_runs_one_full_segment(make_engine) -> None:
    engine = make_engine()
    [result] = SinglePass().run([Task("t0", {"members": 3})], engine, {}, _plan())

    assert engine.calls.advance == [(0, engine.num_steps)]
    assert engine.calls.prepare == 1 and engine.calls.readout == 1
    assert [c.candidate_id for c in result.candidates] == ["m0", "m1", "m2"]
    assert result.task_id == "t0" and result.considered == 3


@pytest.mark.parametrize("make_engine", ENGINES)
def test_single_pass_is_reproducible_for_one_seed(make_engine) -> None:
    first = SinglePass().run([Task("t", {"members": 2})], make_engine(), {}, _plan(7))[0]
    second = SinglePass().run([Task("t", {"members": 2})], make_engine(), {}, _plan(7))[0]
    other = SinglePass().run([Task("t", {"members": 2})], make_engine(), {}, _plan(8))[0]

    assert all(torch.equal(a.payload, b.payload) for a, b in zip(first.candidates, second.candidates, strict=True))
    assert not torch.equal(first.candidates[0].payload, other.candidates[0].payload)


@pytest.mark.parametrize("make_engine", ENGINES)
def test_best_of_n_keeps_the_highest_score(make_engine) -> None:
    engine = make_engine()
    [result] = BestOfN(n=5, metric="score").run([Task("t", {"members": 1})], engine, {}, _plan(3))

    assert result.considered == 5 and len(result) == 1
    assert len(engine.calls.advance) == 5, "N independent members, each in one segment"
    # Re-draw the same five members and check the kept one really is the maximum.
    all_scores = [
        c.metrics["score"]
        for c in BestOfN(n=5, metric="score", selector=TopKSelector(5))
        .run([Task("t", {"members": 1})], make_engine(), {}, _plan(3))[0]
        .candidates
    ]
    assert result.candidates[0].metrics["score"] == max(all_scores)
    assert all_scores == sorted(all_scores, reverse=True), "top-k returns best first"


@pytest.mark.parametrize("make_engine", ENGINES)
def test_best_of_n_ids_carry_the_member_for_lineage(make_engine) -> None:
    [result] = BestOfN(n=3, metric="score", selector=TopKSelector(3)).run(
        [Task("task7", {"members": 1})], make_engine(), {}, _plan()
    )
    assert sorted(c.candidate_id for c in result.candidates) == ["task7_0", "task7_1", "task7_2"]
    assert {c.provenance["member"] for c in result.candidates} == {0, 1, 2}


def test_best_of_n_scores_with_scorers_before_selecting() -> None:
    class Negate:
        name = "negated"

        def score(self, candidates: Sequence[Candidate]) -> ScoreResult:
            return ScoreResult(metrics=[{"negated": -c.metrics["score"]} for c in candidates])

    engine = ToyEuclideanEngine()
    [best_by_score] = BestOfN(n=4, metric="score").run([Task("t", {})], engine, {}, _plan(1))
    [best_by_negated] = BestOfN(n=4, metric="negated").run(
        [Task("t", {})], ToyEuclideanEngine(), {"n": Negate()}, _plan(1)
    )

    assert "negated" in best_by_negated.candidates[0].metrics
    assert best_by_negated.candidates[0].metrics["score"] <= best_by_score.candidates[0].metrics["score"]


def test_rescore_needs_no_engine_and_adds_metrics() -> None:
    candidates = [Candidate("a", metrics={"plddt": 0.9}), Candidate("b", metrics={"plddt": 0.4})]
    [result] = Rescore().run([Task("t", candidates=candidates)], None, {"h": HeadScorer("plddt", "conf")}, _plan())

    assert [c.metrics["conf"] for c in result.candidates] == [0.9, 0.4]
    assert candidates[0].metrics == {"plddt": 0.9}, "inputs are not modified"


def test_rescore_without_scorers_is_an_error() -> None:
    with pytest.raises(ValueError, match="at least one scorer"):
        Rescore().run([Task("t")], None, {}, _plan())


def test_scorer_returning_the_wrong_count_is_rejected() -> None:
    class Short:
        name = "short"

        def score(self, candidates: Sequence[Candidate]) -> ScoreResult:
            return ScoreResult(metrics=[{"x": 1.0}])

    with pytest.raises(ValueError, match="returned 1 results for 2 candidates"):
        Rescore().run([Task("t", candidates=[Candidate("a"), Candidate("b")])], None, {"s": Short()}, _plan())


class _Recorder:
    """A scorer that records the candidates it is given and adds no metric."""

    name = "recorder"

    def __init__(self) -> None:
        self.seen: list[Candidate] = []

    def score(self, candidates: Sequence[Candidate]) -> ScoreResult:
        self.seen.extend(candidates)
        return ScoreResult(metrics=[{} for _ in candidates])


@pytest.mark.parametrize("make_engine", ENGINES)
@pytest.mark.parametrize("program", [SinglePass(), BestOfN(n=3, metric="score")], ids=["single_pass", "best_of_n"])
def test_scorers_see_the_task_and_its_conditioning(make_engine, program) -> None:
    recorder = _Recorder()
    tasks = [
        Task("t0", {"members": 2}, conditioning={"target": "A"}),
        Task("t1", {"members": 2}, conditioning={"target": "B"}),
    ]
    sets = program.run(tasks, make_engine(), {"r": recorder}, _plan())

    assert {(c.task_id, c.conditioning["target"]) for c in recorder.seen} == {("t0", "A"), ("t1", "B")}
    for task, result in zip(tasks, sets, strict=True):
        assert all(c.task_id == task.task_id and c.conditioning == task.conditioning for c in result.candidates)


def test_rescore_keeps_the_task_a_candidate_already_names() -> None:
    carried = Candidate("a", metrics={"plddt": 0.9}, task_id="origin", conditioning={"target": "A"})
    carried_empty_cond = Candidate("c", metrics={"plddt": 0.5}, task_id="origin")
    fresh = Candidate("b", metrics={"plddt": 0.4})
    task = Task("rescore", candidates=[carried, carried_empty_cond, fresh], conditioning={"target": "B"})
    [result] = Rescore().run([task], None, {"h": HeadScorer("plddt")}, _plan())

    assert [(c.task_id, c.conditioning.get("target")) for c in result.candidates] == [
        ("origin", "A"),
        ("origin", None),
        ("rescore", "B"),
    ]


def test_programs_batch_scoring_across_tasks() -> None:
    class BatchCounter:
        name = "counter"

        def __init__(self) -> None:
            self.calls: list[int] = []

        def score(self, candidates: Sequence[Candidate]) -> ScoreResult:
            self.calls.append(len(candidates))
            return ScoreResult(metrics=[{"batch": float(i)} for i in range(len(candidates))])

    tasks = [Task("t0", {"members": 1}), Task("t1", {"members": 1}), Task("t2", {"members": 1})]
    for program, expected_len in [
        (SinglePass(), 3),
        (BestOfN(n=2, metric="score"), 6),
    ]:
        counter = BatchCounter()
        sets = program.run(tasks, ToyEuclideanEngine(), {"c": counter}, RngPlan.keyed(0))
        assert counter.calls == [expected_len]
        assert [s.task_id for s in sets] == ["t0", "t1", "t2"]

    rescore_counter = BatchCounter()
    rescore_tasks = [Task("t0", candidates=[Candidate("a")]), Task("t1", candidates=[Candidate("b"), Candidate("c")])]
    rescore_sets = Rescore().run(rescore_tasks, None, {"c": rescore_counter}, _plan())
    assert rescore_counter.calls == [3]
    assert [c.metrics["batch"] for c in rescore_sets[1].candidates] == [1.0, 2.0]


def test_head_scorer_rejects_empty_name() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        HeadScorer("plddt", "")


class _NeedsSearch(Program):
    """Stands in for a search program: it needs segments and branching."""

    requires = Capabilities(segmentable=True, branchable=True)

    def run(
        self, tasks: Sequence[Task], engine: Engine, scorers: Mapping[str, Scorer], rng: RngPlan
    ) -> list[CandidateSet]:  # pragma: no cover - never reached
        raise AssertionError


def test_every_program_inherits_the_abstract_base() -> None:
    exported = [getattr(programs, name) for name in programs.__all__]
    assert exported and all(issubclass(cls, Program) for cls in exported), exported
    assert all(not inspect.isabstract(cls) for cls in exported), "every shipped program implements run"

    class WithoutRun(Program):
        requires = Capabilities()

    assert inspect.isabstract(Program) and inspect.isabstract(WithoutRun), "run is abstract until implemented"


def test_best_of_n_refuses_an_engine_that_seeds_itself() -> None:
    engine = ToyEuclideanEngine()
    engine.capabilities = Capabilities(segmentable=True, branchable=True)
    with pytest.raises(CapabilityError, match="context_rng"):
        check_capabilities(engine, BestOfN(n=2, metric="score"))


def test_capability_check_refuses_a_monolithic_engine_for_search() -> None:
    monolithic = ToyEuclideanEngine(segmentable=False)
    with pytest.raises(CapabilityError, match="segmentable, branchable"):
        check_capabilities(monolithic, _NeedsSearch())


@pytest.mark.parametrize("make_engine", ENGINES)
def test_capability_check_accepts_segmentable_engines(make_engine) -> None:
    check_capabilities(make_engine(), _NeedsSearch())
    check_capabilities(ToyEuclideanEngine(segmentable=False), SinglePass())


@pytest.mark.parametrize("make_engine", ENGINES)
def test_resuming_a_segment_equals_one_uninterrupted_run(make_engine) -> None:
    engine = make_engine(num_steps=6)
    prepared = engine.prepare({"members": 2})

    whole_ctx = _ctx(5)
    whole = engine.advance(
        prepared, engine.init_state(prepared, InitMode("noise"), whole_ctx), Segment(0, 6), whole_ctx
    )

    split_ctx = _ctx(5)
    state = engine.init_state(prepared, InitMode("noise"), split_ctx)
    state = engine.advance(prepared, state, Segment(0, 2), split_ctx)
    state = engine.advance(prepared, state, Segment(2, 6), split_ctx)

    assert state.serialize() == whole.serialize()


@pytest.mark.parametrize("make_engine", ENGINES)
def test_branches_do_not_affect_each_other(make_engine) -> None:
    engine = make_engine()
    prepared = engine.prepare({"members": 1})
    ctx = _ctx(2)
    parent = engine.init_state(prepared, InitMode("noise"), ctx)
    frozen = parent.serialize()

    child_a = engine.advance(prepared, parent.clone(), Segment(0, 2), ctx)
    child_b = engine.advance(prepared, parent.clone(), Segment(0, 2), ctx)

    assert parent.serialize() == frozen, "advance must not modify its input"
    assert child_a.serialize() != child_b.serialize(), "branches drew different noise"
    assert parent.select([0, 0]).serialize() == parent.select([0]).serialize() * 2


def test_manifold_states_stay_on_the_manifold() -> None:
    engine = ToyManifoldEngine(num_steps=50)
    prepared = engine.prepare({"members": 4})
    ctx = _ctx(1)
    state = engine.advance(prepared, engine.init_state(prepared, InitMode("noise"), ctx), Segment(0, 50), ctx)

    assert state.angles.abs().max() <= torch.pi + 1e-6, "angles are wrapped to [-pi, pi)"


def test_top_k_breaks_ties_to_the_lower_index_and_ranks_non_finite_last() -> None:
    selector = TopKSelector(3)
    parents = selector.select([1.0, float("nan"), 1.0, float("-inf"), 2.0], None, _ctx())

    assert list(parents.indices) == [4, 0, 2]
    with pytest.raises(ValueError, match="at least 1"):
        TopKSelector(0)


def test_segment_validation() -> None:
    with pytest.raises(ValueError, match="invalid segment"):
        Segment(3, 2)


def _resolved_imports(source: str, package_parts: tuple[str, ...]) -> list[str]:
    names: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                if node.module:
                    names.append(node.module)
                    # ``from bionemo_ir import pipeline`` names the package through its parent.
                    names.extend(f"{node.module}.{alias.name}" for alias in node.names)
                continue
            up = node.level - 1
            if up > len(package_parts):
                continue
            anchor = package_parts[: len(package_parts) - up]
            if node.module:
                resolved = ".".join([*anchor, node.module])
                names.append(resolved)
                names.extend(f"{resolved}.{alias.name}" for alias in node.names)
            else:
                names.extend(".".join([*anchor, alias.name]) for alias in node.names)
    return names


def test_programs_import_no_model_code() -> None:
    """Programs sit above engines: a program that imported a model would tie policy to one model.

    Neither the runtime (``stage``, ``processor``, ``adapter``, ``config``, ``workflow``) nor a task
    package (``tasks``), which adapts registered models to the contracts, is part of the core, and
    the core imports neither.
    """
    root = Path(__file__).resolve().parents[3] / "bionemo_ir" / "experimental" / "workflows"
    forbidden = (
        "bionemo_ir.models",
        "bionemo_ir._torch.modules",
        "bionemo_ir.registry",
        "bionemo_ir.hubs",
        "bionemo_ir.experimental.workflows.stage",
        "bionemo_ir.experimental.workflows.processor",
        "bionemo_ir.experimental.workflows.adapter",
        "bionemo_ir.experimental.workflows.config",
        "bionemo_ir.experimental.workflows.workflow",
        "bionemo_ir.experimental.workflows.tasks",
    )
    outside_the_core = ("stage.py", "processor", "adapter.py", "config.py", "workflow.py", "tasks")
    sources = [path for path in sorted(root.rglob("*.py")) if path.relative_to(root).parts[0] not in outside_the_core]
    assert len(sources) >= 10, f"scanned only {len(sources)} files under {root}"
    offenders = []
    for path in sources:
        rel = path.relative_to(root)
        package_parts = ("bionemo_ir", "experimental", "workflows", *rel.parts[:-1])
        names = _resolved_imports(path.read_text(), package_parts)
        offenders += [f"{rel}: {n}" for n in names if n.startswith(forbidden)]
    assert not offenders, offenders
    assert "bionemo_ir.experimental.workflows.workflow" in _resolved_imports(
        "from .. import workflow", ("bionemo_ir", "experimental", "workflows", "programs")
    )
    assert "bionemo_ir.experimental.workflows.adapter" in _resolved_imports(
        "from .. import adapter", ("bionemo_ir", "experimental", "workflows", "programs")
    )
    assert "bionemo_ir.experimental.workflows.config" in _resolved_imports(
        "from ..config import WorkflowConfig", ("bionemo_ir", "experimental", "workflows", "programs")
    )
    parent_form = _resolved_imports("from bionemo_ir import registry", ("bionemo_ir", "experimental", "workflows"))
    assert "bionemo_ir.registry" in parent_form and any(n.startswith(forbidden) for n in parent_form)


# Scorer contracts, refined candidates, named engines, Cascade and Rounds -------------------------


def _resolved_structure() -> ResolvedStructure:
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


def test_scorer_cost_and_resource_hints() -> None:
    head = HeadScorer("score")
    assert head.cost == CostModel(relative_cost=0.0, batched=True)
    assert head.resources == ResourceProfile(num_gpus=0.0, num_cpus=1.0)
    custom_cost = CostModel(relative_cost=25.0, batched=True)
    custom_res = ResourceProfile(num_gpus=1.0, num_cpus=4.0, memory_gb=16.0, external_process=True)
    oracle = OracleScorer(
        "refold",
        CallableOracleProvider("p", lambda reqs: []),
        lambda c: OracleRequest(c.candidate_id, _resolved_structure()),
        cost=custom_cost,
        resources=custom_res,
    )
    assert oracle.cost == custom_cost and oracle.resources == custom_res
    with pytest.raises(ValueError, match="relative_cost"):
        CostModel(relative_cost=-1.0)
    with pytest.raises(ValueError, match="num_gpus"):
        ResourceProfile(num_gpus=float("nan"))


def test_oracle_scorer_can_return_refined_candidates() -> None:
    def cofold(reqs: Sequence[OracleRequest]) -> list[OracleResponse]:
        return [
            OracleResponse(
                r.request_id,
                OracleStatus.OK,
                metrics={"ptm": 0.9},
                output={"pose": f"refined_{r.request_id}"},
            )
            for r in reqs
        ]

    scorer = OracleScorer(
        "cofold",
        CallableOracleProvider("cofold", cofold),
        lambda c: OracleRequest(c.candidate_id, _resolved_structure()),
        refine=True,
    )
    [result] = Rescore().run(
        [
            Task(
                "t",
                candidates=[Candidate("c0", payload={"pose": "raw"}, metrics={"gen": 1.0})],
                conditioning={"k": "v"},
            )
        ],
        None,
        {"cofold": scorer},
        _plan(),
    )
    [kept] = result.candidates
    assert kept.payload == {"pose": "refined_c0"}
    assert kept.metrics == {"gen": 1.0, "cofold.ptm": 0.9}
    assert kept.provenance["cofold.oracle"] == "cofold"
    assert kept.task_id == "t" and kept.conditioning == {"k": "v"}


def test_named_engines_and_capability_checks() -> None:
    engines = {"gen": ToyEuclideanEngine(), "refine": ToyPhaseSpaceEngine()}
    [res] = SinglePass(engine_name="refine").run([Task("t", {"members": 1})], engines, {}, RngPlan.keyed(0))
    assert res.candidates[0].payload.numel() == 6

    check_capabilities(
        engines,
        Cascade([("gen", SinglePass(engine_name="gen")), ("ref", Partial(0.5, engine_name="refine"))]),
    )
    with pytest.raises(CapabilityError, match="requires engine 'missing'"):
        check_capabilities(engines, SinglePass(engine_name="missing"))
    with pytest.raises(CapabilityError, match="requires partial on engine 'refine'"):
        check_capabilities(
            {"gen": Capabilities(), "refine": Capabilities(partial=False)},
            Cascade([("gen", SinglePass(engine_name="gen")), ("ref", Partial(0.5, engine_name="refine"))]),
        )
    with pytest.raises(TypeError, match="per instance"):
        check_capabilities(ToyEuclideanEngine, SinglePass())


def test_cascade_funnel_threads_refined_candidates_across_named_engines() -> None:
    class _Relax:
        name = "relax"
        cost = CostModel(relative_cost=2.0, batched=True)
        resources = ResourceProfile()

        def score(self, candidates: Sequence[Candidate]) -> ScoreResult:
            return ScoreResult(
                metrics=[{"relax.energy": -float(c.payload.norm())} for c in candidates],
                candidates=[
                    Candidate(
                        candidate_id=c.candidate_id,
                        payload=c.payload * 0.5,
                        provenance={"relaxed": True},
                    )
                    for c in candidates
                ],
            )

    cascade = Cascade(
        [
            CascadeStep(
                "sample", BestOfN(n=3, metric="score", selector=TopKSelector(2)), engine="gen", scorer_names=()
            ),
            CascadeStep("relax", Rescore(), scorer_names=("relax",)),
            CascadeStep(
                "polish",
                SinglePass(),
                engine="polish",
                scorer_names=(),
                to_task=lambda c, origin: Task(
                    c.candidate_id, {"drift": 0.9, "members": 1}, conditioning=origin.conditioning
                ),
            ),
        ]
    )
    engines = {"gen": ToyEuclideanEngine(num_steps=2), "polish": ToyManifoldEngine(num_steps=2)}
    check_capabilities(engines, cascade)
    [result] = cascade.run(
        [Task("t0", {"drift": 0.2, "members": 1}, conditioning={"target": "A"})],
        engines,
        {"relax": _Relax()},
        RngPlan.keyed(7),
    )
    assert len(result.candidates) == 2
    assert result.considered == 3 + 2 + 2
    assert all(c.task_id == "t0" and c.conditioning == {"target": "A"} for c in result.candidates)
    assert all(
        c.provenance.get("relaxed") is True and "score" in c.metrics and "relax.energy" in c.metrics
        for c in result.candidates
    )


def test_cascade_preserves_engines_mapping_for_child_programs_with_engine_name() -> None:
    cascade = Cascade(
        [
            CascadeStep("first", SinglePass(engine_name="gen")),
            CascadeStep(
                "second",
                Rounds(SinglePass(engine_name="polish"), max_rounds=2, metric="score", keep=1),
                to_task=lambda c, origin: Task(
                    c.candidate_id, {"drift": 0.9, "members": 1}, conditioning=origin.conditioning
                ),
            ),
        ]
    )
    engines = {"gen": ToyEuclideanEngine(num_steps=2), "polish": ToyManifoldEngine(num_steps=2)}
    check_capabilities(engines, cascade)
    [result] = cascade.run([Task("t0", {"drift": 0.2, "members": 1})], engines, {}, RngPlan.keyed(11))
    assert len(result.candidates) == 1
    assert result.considered == 1 + 2

    override = Cascade([CascadeStep("step", SinglePass(engine_name="gen"), engine="polish")])
    check_capabilities({"polish": ToyManifoldEngine(num_steps=2)}, override)
    [overridden] = override.run(
        [Task("t1", {"drift": 0.2, "members": 1})],
        {"polish": ToyManifoldEngine(num_steps=2)},
        {},
        RngPlan.keyed(11),
    )
    assert len(overridden.candidates) == 1


def test_rounds_stops_early_and_isolates_keyed_tasks() -> None:
    engine = ToyEuclideanEngine(num_steps=4)
    # Require a finite threshold on score; tasks that pass early stop consuming rounds.
    program = Rounds(SinglePass(), max_rounds=5, metric="score", threshold=-1.5, min_accepted=1, keep=1)
    check_capabilities(Capabilities(context_rng=True), program)
    with pytest.raises(CapabilityError, match="context_rng"):
        check_capabilities(Capabilities(context_rng=False), program)

    t0, t1 = Task("t0", {"drift": 0.6, "members": 1}), Task("t1", {"drift": 0.6, "members": 1})
    both = program.run([t0, t1], engine, {}, RngPlan.keyed(12))
    alone = program.run([t1], ToyEuclideanEngine(num_steps=4), {}, RngPlan.keyed(12))

    assert len(both[0].candidates) == 1 and both[0].candidates[0].metrics["score"] >= -1.5
    assert torch.equal(both[1].candidates[0].payload, alone[0].candidates[0].payload)
    assert both[1].candidates[0].provenance["round"] == alone[0].candidates[0].provenance["round"]


def test_rounds_clears_stale_error_when_task_recovers_or_keeps_candidates() -> None:
    class _ScriptedProgram(Program):
        requires = Capabilities()

        def __init__(self, script: dict[str, list[CandidateSet]]) -> None:
            self._script = script
            self._calls: dict[str, int] = {}

        def run(
            self,
            tasks: Sequence[Task],
            engines: Engine | Mapping[str, Engine] | None,
            scorers: Mapping[str, Scorer],
            rng: RngPlan,
        ) -> list[CandidateSet]:
            out: list[CandidateSet] = []
            for task in tasks:
                idx = self._calls.get(task.task_id, 0)
                self._calls[task.task_id] = idx + 1
                out.append(self._script[task.task_id][idx])
            return out

    good = Candidate("c0", payload=torch.zeros(1), metrics={"score": 1.0})
    script = {
        "recover": [
            CandidateSet("recover", [], considered=1, error="transient error"),
            CandidateSet("recover", [good], considered=1, error=None),
        ],
        "keep_earlier": [
            CandidateSet("keep_earlier", [good], considered=1, error=None),
            CandidateSet("keep_earlier", [], considered=1, error="late round error"),
        ],
        "always_fail": [
            CandidateSet("always_fail", [], considered=1, error="first error"),
            CandidateSet("always_fail", [], considered=1, error="second error"),
        ],
    }
    program = Rounds(_ScriptedProgram(script), max_rounds=2)
    results = program.run(
        [Task("recover", {}), Task("keep_earlier", {}), Task("always_fail", {})],
        ToyEuclideanEngine(num_steps=1),
        {},
        RngPlan.keyed(3),
    )
    by_id = {cs.task_id: cs for cs in results}
    assert len(by_id["recover"].candidates) == 1 and by_id["recover"].error is None
    assert len(by_id["keep_earlier"].candidates) == 1 and by_id["keep_earlier"].error is None
    assert by_id["always_fail"].candidates == [] and by_id["always_fail"].error == "second error"


def test_single_pass_rows_draw_one_state_of_that_many_rows() -> None:
    from tests.experimental.workflows.toy_engines import ToyBatchedEngine

    engine = ToyBatchedEngine()
    [result] = SinglePass(rows=3).run([Task("t0", {"members": 1})], engine, {}, _plan(5))

    assert engine.calls.advance == [(0, engine.num_steps)]
    assert len(result.candidates) == 3
    assert SinglePass(rows=3).requires.batched and not SinglePass().requires.batched


def test_partial_rows_and_single_pass_rows_are_validated() -> None:
    from bionemo_ir.experimental.workflows import PartialSpec, SinglePassSpec

    for bad in (0, -1):
        with pytest.raises(ValueError, match="rows"):
            SinglePass(rows=bad)
        with pytest.raises(ValueError, match="rows"):
            Partial(0.5, rows=bad)
    assert SinglePassSpec(rows=4).build().rows == 4
    assert PartialSpec(t=0.5, rows=2).build().rows == 2
    assert Partial(0.5, rows=2).requires.batched
