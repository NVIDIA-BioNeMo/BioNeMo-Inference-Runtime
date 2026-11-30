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

"""What a workflow hands back: every candidate, how many were considered, and the conditioning they carry.

These tests run on the base :class:`ProcessorAdapter`, which owns the row layout of a candidate set, so a new
adapter inherits the behavior instead of re-packing the row. The cascade and scorer tests below pin two other
places where a result could lose or overwrite what a caller needed.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from bionemo_ir.data.schemas import MetricsRequest, MetricsResponse, ProviderStatus
from bionemo_ir.experimental.workflows import (
    CANDIDATES_COLUMN,
    CONDITIONING_COLUMN,
    CONSIDERED_COLUMN,
    RNG_MODE_PROVENANCE,
    SEED_PROVENANCE,
    BestOfN,
    Candidate,
    CandidateSet,
    Cascade,
    CascadeStep,
    HeadScorer,
    MetricsScorer,
    RngPlan,
    ScoreResult,
    SinglePass,
    Task,
    WorkflowConfig,
    WorkflowScorer,
    apply_scorers,
    build_workflow,
    default_metrics_request,
    program_kinds,
)
from bionemo_ir.experimental.workflows.programs import cascade as cascade_module
from bionemo_ir.experimental.workflows.programs import specs as specs_module
from bionemo_ir.experimental.workflows.providers import CallableMetricsProvider
from bionemo_ir.experimental.workflows.stage import StatefulStageUDF
from tests.experimental.workflows.toy_adapter import ToyRowsAdapter, toy_config
from tests.experimental.workflows.toy_engines import ToyBatchedEngine

pytestmark = pytest.mark.usefixtures("toy_adapter")


def _run(program: dict[str, Any], request: dict[str, Any], seeds: Sequence[int | None] | None = None) -> CandidateSet:
    with build_workflow(toy_config(program)) as workflow:
        [result] = workflow.run([{"input_id": "r", **request}], random_seeds=seeds)
    assert result.error is None, result.error
    return result


# One workflow run ----------------------------------------------------------------------------------


def test_a_workflow_reports_how_many_candidates_the_program_considered() -> None:
    result = _run({"kind": "best_of_n", "n": 3, "metric": "score"}, {"members": 1})
    assert len(result.candidates) == 1
    assert result.considered == 3, "a kept candidate reports what the program looked at, not 1"


def test_every_row_of_a_state_comes_back_as_a_candidate_with_its_conditioning() -> None:
    result = _run({"kind": "single_pass"}, {"members": 3, "target": "chain A"})
    assert [c.candidate_id for c in result.candidates] == ["m0", "m1", "m2"]
    assert all(c.conditioning == {"target": "chain A"} for c in result.candidates)
    assert all(c.task_id == "r" for c in result.candidates)
    assert result.considered == 3


def test_one_candidate_keeps_its_conditioning_through_a_writer_that_does_not_know_it() -> None:
    result = _run({"kind": "single_pass"}, {"members": 1, "target": "chain A"})
    [only] = result.candidates
    assert only.conditioning == {"target": "chain A"}
    assert only.payload["written"] is True, "the writer ran, and wrote nothing of the bookkeeping"


def test_a_writer_that_returns_less_than_the_payload_loses_nothing_of_a_lone_candidate() -> None:
    kept = Candidate("a", payload={"x": torch.ones(2), "extra": 1}, task_id="t")
    row = ToyRowsAdapter().to_row({}, CandidateSet("t", [kept]), elapsed=1.0)
    written = {"written": True, "x": "rewritten", CANDIDATES_COLUMN: row[CANDIDATES_COLUMN], CONSIDERED_COLUMN: 1}
    [only] = ToyRowsAdapter().from_row(written, "t").candidates
    assert only.payload["written"] is True and only.payload["x"] == "rewritten", "what the writer added or changed"
    assert only.payload["extra"] == 1, "what it left out stays"


def test_a_single_candidate_payload_is_free_of_the_columns_that_describe_the_set() -> None:
    result = _run({"kind": "best_of_n", "n": 2, "metric": "score"}, {"members": 1, "target": "chain A"})
    [only] = result.candidates
    assert CONSIDERED_COLUMN not in only.payload and CONDITIONING_COLUMN not in only.payload


def test_a_ranked_cut_reports_what_it_looked_at() -> None:
    result = _run({"kind": "single_pass", "metric": "score", "keep": 2}, {"members": 5})
    assert len(result.candidates) == 2 and result.considered == 5
    assert result.candidates[0].metrics["score"] >= result.candidates[1].metrics["score"]


# Where a candidate's randomness came from ------------------------------------------------------------


def test_every_kept_candidate_records_the_seed_and_the_draw_mode_of_its_run() -> None:
    seeded = _run({"kind": "best_of_n", "n": 2, "metric": "score"}, {"members": 1, "seed": 7})
    [only] = seeded.candidates
    assert only.provenance[SEED_PROVENANCE] == 7 and only.provenance[RNG_MODE_PROVENANCE] == "keyed"
    assert only.provenance["member"] in (0, 1), "what the program recorded stays"

    single = _run({"kind": "single_pass"}, {"members": 2})
    assert all(isinstance(c.provenance[SEED_PROVENANCE], int) for c in single.candidates)


@pytest.mark.parametrize(
    ("request_seed", "caller_seed", "expected"),
    [
        (None, None, 99),
        (None, 5, 5),
        (7, None, 7),
        (np.int64(7), None, 7),
        (7, 5, 5),
    ],
    ids=[
        "the-pin",
        "the-caller-over-the-pin",
        "the-request-over-the-pin",
        "a-numpy-integer",
        "the-caller-over-the-request",
    ],
)
def test_a_request_runs_under_the_callers_seed_then_its_own_then_the_one_its_configuration_pins(
    monkeypatch: pytest.MonkeyPatch, request_seed: Any, caller_seed: int | None, expected: int
) -> None:
    monkeypatch.setattr(ToyRowsAdapter, "configured_seed", lambda self, config: 99)
    request = {"members": 1} if request_seed is None else {"members": 1, "seed": request_seed}

    seed = _run({"kind": "single_pass"}, request, [caller_seed]).candidates[0].provenance[SEED_PROVENANCE]

    assert seed == expected and type(seed) is int


def test_a_request_seed_that_is_not_an_integer_is_refused_and_an_array_of_seeds_is_a_list_of_seeds() -> None:
    with pytest.raises(ValueError, match="seed must be an integer"):
        _run({"kind": "single_pass"}, {"seed": "7"})
    seed = _run({"kind": "single_pass"}, {"members": 1}, np.array([5])).candidates[0].provenance[SEED_PROVENANCE]
    assert seed == 5 and type(seed) is int


def test_an_unseeded_request_draws_a_seed_records_it_and_replays_under_it() -> None:
    program = {"kind": "best_of_n", "n": 3, "metric": "score", "keep": 3}
    first = _run(program, {"members": 1})
    seed = first.candidates[0].provenance[SEED_PROVENANCE]
    assert isinstance(seed, int) and seed != 0
    assert {c.provenance[SEED_PROVENANCE] for c in first.candidates} == {seed}, "one seed for the whole request"

    again = _run(program, {"members": 1, "seed": seed})
    assert [c.candidate_id for c in again.candidates] == [c.candidate_id for c in first.candidates]
    assert all(
        torch.equal(a.payload["x"], b.payload["x"]) for a, b in zip(first.candidates, again.candidates, strict=True)
    )

    other = _run(program, {"members": 1})
    assert other.candidates[0].provenance[SEED_PROVENANCE] != seed, "the next unseeded request draws its own"


# The base row layout ---------------------------------------------------------------------------------


def _candidate(candidate_id: str, **kwargs: Any) -> Candidate:
    return Candidate(candidate_id, payload={"x": torch.zeros(1)}, task_id="t", **kwargs)


def test_the_row_of_one_candidate_lists_it_and_shows_its_payload() -> None:
    adapter = ToyRowsAdapter()
    result = CandidateSet("t", [_candidate("a", conditioning={"k": 1}, provenance={"seed": 3})], considered=4)
    row = adapter.to_row({}, result, elapsed=2.0)
    assert set(row) >= {"x", CONSIDERED_COLUMN, CONDITIONING_COLUMN, CANDIDATES_COLUMN, "time_taken", "stage_timing_s"}
    assert row[CONSIDERED_COLUMN] == 4 and row[CONDITIONING_COLUMN] == {"k": 1}
    [entry] = row[CANDIDATES_COLUMN]
    assert (entry["candidate_id"], entry["provenance"], entry["conditioning"]) == ("a", {"seed": 3}, {"k": 1})
    assert row["stage_timing_s"] == {"ProgramStage": 2.0}


def test_a_row_unpacks_to_the_candidates_it_lists() -> None:
    adapter = ToyRowsAdapter()
    result = CandidateSet(
        "t",
        [_candidate("a", metrics={"score": 1.0}, provenance={"member": 0}), _candidate("b", conditioning={"k": 2})],
    )
    row = adapter.to_row({}, result, elapsed=1.0)
    first, second = adapter.unpack_candidates(row, "t") or []
    assert (first.candidate_id, first.metrics, first.provenance, first.task_id) == (
        "a",
        {"score": 1.0},
        {"member": 0},
        "t",
    )
    assert second.conditioning == {"k": 2}
    assert adapter.unpack_candidates({"x": 1}, "t") is None, "a flat row lists no candidates"
    assert [c.candidate_id for c in adapter.to_task(row).candidates] == ["a", "b"], "a Rescore finds them on its task"
    assert adapter.to_task({"x": 1}).candidates == ()


def test_the_row_of_several_candidates_lists_each_one() -> None:
    adapter = ToyRowsAdapter()
    result = CandidateSet(
        "t",
        [
            _candidate("a", metrics={"score": 1.0}, provenance={"member": 0}),
            _candidate("b", metrics={"score": 2.0}, conditioning={"k": 2}),
        ],
        considered=5,
    )
    row = adapter.to_row({}, result, elapsed=1.0)
    first, second = row[CANDIDATES_COLUMN]
    assert (first["candidate_id"], first["metrics"], first["provenance"]) == ("a", {"score": 1.0}, {"member": 0})
    assert second["conditioning"] == {"k": 2}
    assert torch.equal(row["x"], first["payload"]["x"]), "the row shows the first candidate's payload"
    assert row[CONSIDERED_COLUMN] == 5


def test_the_row_of_no_candidate_is_an_empty_list() -> None:
    row = ToyRowsAdapter().to_row({}, CandidateSet("t", [], considered=3), elapsed=1.0)
    assert row[CANDIDATES_COLUMN] == [] and row[CONSIDERED_COLUMN] == 3


def test_a_candidate_that_is_not_a_mapping_cannot_be_packed() -> None:
    result = CandidateSet("t", [Candidate("a", payload=3), Candidate("b", payload=4)])
    with pytest.raises(ValueError, match="needs a mapping payload"):
        ToyRowsAdapter().to_row({}, result, elapsed=1.0)


# Plugins -------------------------------------------------------------------------------------------

_PLUGIN = "tests.experimental.workflows.plugin_stub"


def _forget_plugin() -> None:
    """Make the plugin module, and what it registers, unknown again, as in a fresh worker."""
    sys.modules.pop(_PLUGIN, None)
    specs_module._SPECS.pop("stub_plugin", None)


@pytest.fixture
def plugin_unloaded(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The plugin module not yet imported and the registry free of what it registers, now and after the test."""
    monkeypatch.setattr(specs_module, "_SPECS", dict(specs_module._SPECS))
    _forget_plugin()
    yield
    _forget_plugin()


def test_a_configuration_imports_its_plugins_before_it_resolves_names(plugin_unloaded: None) -> None:
    assert "stub_plugin" not in program_kinds()
    config = toy_config({"kind": "stub_plugin", "times": 2}, plugins=[_PLUGIN])
    assert type(config.program).__name__ == "StubSpec" and config.plugins == (_PLUGIN,)
    assert WorkflowConfig.model_validate_json(config.model_dump_json()).program == config.program


def test_a_plugin_that_cannot_be_imported_names_the_module() -> None:
    with pytest.raises(ModuleNotFoundError, match="no_such_plugin_module"):
        toy_config(plugins=["no_such_plugin_module"])
    with pytest.raises(ValidationError, match="plugins must be a list of module names"):
        toy_config(plugins=_PLUGIN)


def test_every_stage_of_a_workflow_imports_the_plugins_before_it_builds(plugin_unloaded: None) -> None:
    config = toy_config(plugins=[_PLUGIN])
    with build_workflow(config) as workflow:
        stages = list(workflow.as_processor().stages.values())
        assert len(stages) >= 3
        assert all(stage.fn_constructor_kwargs["plugins"] == (_PLUGIN,) for stage in stages), "prep, model and post"

    _forget_plugin()
    assert "stub_plugin" not in program_kinds()
    StatefulStageUDF(plugins=(_PLUGIN,))  # a worker constructs its UDF with the plugins of the configuration
    assert "stub_plugin" in program_kinds(), "a worker registers what the driver did before it builds an engine"


# Cascade --------------------------------------------------------------------------------------------


@pytest.fixture
def warned(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    messages: list[str] = []
    monkeypatch.setattr(cascade_module.logger, "warning", messages.append)
    return messages


def _two_steps(second: Any, **step: Any) -> Cascade:
    return Cascade([CascadeStep("first", SinglePass()), CascadeStep("second", second, **step)])


def _run_cascade(cascade: Cascade, members: int) -> CandidateSet:
    [result] = cascade.run([Task("t", {"members": members})], ToyBatchedEngine(), {}, RngPlan.keyed(0))
    return result


def test_the_children_of_a_single_pass_step_are_named_after_their_parents() -> None:
    result = _run_cascade(_two_steps(SinglePass()), members=2)
    ids = [c.candidate_id for c in result.candidates]
    assert ids == ["m0_m0", "m1_m0"], "both children are 'm0' to their engine; the parent tells them apart"


def test_a_child_already_named_after_its_task_keeps_its_id() -> None:
    result = _run_cascade(_two_steps(BestOfN(n=2, metric="score")), members=2)
    ids = [c.candidate_id for c in result.candidates]
    assert [i.rsplit("_", 1)[0] for i in ids] == ["m0", "m1"], "named after the task once, not twice"


def test_a_prefix_keeps_a_later_steps_metric_from_replacing_an_earlier_one(warned: list[str]) -> None:
    result = _run_cascade(_two_steps(SinglePass(), metric_prefix="refine"), members=1)
    [only] = result.candidates
    assert {"score", "refine.score"} <= set(only.metrics)
    assert not warned


def test_a_replaced_metric_is_logged_once_per_step(warned: list[str]) -> None:
    result = _run_cascade(_two_steps(SinglePass()), members=2)
    assert all("score" in c.metrics for c in result.candidates)
    assert len(warned) == 1, "two children replace the same metric; the step says so once"
    assert "replaced metrics ['score']" in warned[0] and "metric_prefix" in warned[0]


class _CountedHead(HeadScorer):
    """A head scorer that counts the batches it scores."""

    def __init__(self, source: str, name: str) -> None:
        super().__init__(source, name=name)
        self.batches = 0

    def score(self, candidates: Sequence[Candidate]) -> ScoreResult:
        self.batches += 1
        return super().score(candidates)


def test_a_step_applies_the_scorers_it_names_and_no_others() -> None:
    cheap, costly = _CountedHead("score", "cheap"), _CountedHead("score", "costly")
    cascade = Cascade(
        [
            CascadeStep("first", SinglePass(), scorer_names=("cheap",)),
            CascadeStep("second", SinglePass(), scorer_names=("costly",)),
            CascadeStep("third", SinglePass()),
        ]
    )
    [result] = cascade.run(
        [Task("t", {"members": 1})], ToyBatchedEngine(), {"cheap": cheap, "costly": costly}, RngPlan.keyed(0)
    )
    assert (cheap.batches, costly.batches) == (1, 1), "the third step names nothing, so it scores nothing"
    assert {"cheap", "costly"} <= set(result.candidates[0].metrics)


def test_a_step_that_names_an_unknown_scorer_or_ranks_by_one_it_does_not_apply_is_refused() -> None:
    scorers = {"m": {"kind": "head", "source": "score"}}

    def config(step: dict[str, Any]) -> WorkflowConfig:
        return toy_config(
            {"kind": "cascade", "steps": [{"name": "a", "program": {"kind": "single_pass"}}, step]}, scorers=scorers
        )

    ranking = {"kind": "best_of_n", "n": 2, "metric": "m.score"}
    with pytest.raises(ValidationError, match=r"ranks by 'm.score' but does not apply scorer 'm'"):
        config({"name": "b", "program": ranking})
    with pytest.raises(ValidationError, match=r"unknown scorer\(s\) \['zzz'\]"):
        config({"name": "b", "program": ranking, "scorer_names": ["zzz"]})
    assert config({"name": "b", "program": ranking, "scorer_names": ["m"]}).program.steps[1].scorer_names == ("m",)


# Scorers ----------------------------------------------------------------------------------------------


def _provider(responses: dict[str, tuple[ProviderStatus, str | None]]) -> CallableMetricsProvider:
    def run(request: MetricsRequest) -> MetricsResponse:
        status, error = responses.get(request.request_id, (ProviderStatus.OK, None))
        metrics = {"energy": 1.0} if status is ProviderStatus.OK else {}
        return MetricsResponse(request.request_id, status, metrics=metrics, error=error)

    return CallableMetricsProvider.per_request("fake", run)


def test_a_candidate_a_provider_could_not_score_says_why() -> None:
    provider = _provider(
        {"t_b": (ProviderStatus.FAILED, "relaxation did not converge"), "t_c": (ProviderStatus.SKIPPED, None)}
    )
    scorer = MetricsScorer("relax", provider, default_metrics_request)
    candidates = [Candidate(name, payload={"x": 1}, task_id="t") for name in ("a", "b", "c")]
    scored = apply_scorers(candidates, {"relax": scorer})
    a, b, c = scored
    assert a.metrics == {"relax.energy": 1.0} and "relax.status" not in a.provenance
    assert b.metrics == {} and b.provenance == {"relax.status": "failed", "relax.error": "relaxation did not converge"}
    assert c.provenance == {"relax.status": "skipped"}


def test_a_candidate_whose_nested_workflow_failed_says_why() -> None:
    with build_workflow(toy_config({"kind": "single_pass"})) as workflow:
        scorer = WorkflowScorer("nested", workflow, lambda c: {"input_id": c.candidate_id, **c.payload})
        good = Candidate("good", payload={"members": 1}, task_id="t")
        bad = Candidate("bad", payload={"drift": "not a number"}, task_id="t")
        result = scorer.score([good, bad])
        assert result.metrics[0] and not result.metrics[1]
        assert result.provenance is not None and result.provenance[0] == {}
        assert (
            result.provenance[1]["nested.status"] == "failed" and "not a number" in result.provenance[1]["nested.error"]
        )
        assert scorer.score([good]).provenance is None, "nothing failed, so there is nothing to record"


def test_a_nested_workflow_runs_each_request_under_the_seed_of_its_candidate() -> None:
    with build_workflow(toy_config({"kind": "single_pass"})) as workflow:
        scorer = WorkflowScorer("nested", workflow, lambda c: {"input_id": c.candidate_id, "members": 1})

        def score(seed: int | None, candidate_id: str = "a") -> float:
            provenance = {} if seed is None else {SEED_PROVENANCE: seed}
            candidate = Candidate(candidate_id, payload={}, provenance=provenance, task_id="t")
            return scorer.score([candidate]).metrics[0]["nested.score"]

        assert score(5) == score(5), "the same seed replays the refold"
        assert score(5) != score(6)


def test_a_score_result_can_carry_a_provenance_entry_per_candidate() -> None:
    assert ScoreResult(metrics=[{}, {}], provenance=[{"a": 1}, {}]).provenance == [{"a": 1}, {}]
    with pytest.raises(ValueError, match="provenance .* must match metrics"):
        ScoreResult(metrics=[{}], provenance=[{}, {}])


def test_a_workflow_config_without_plugins_has_none() -> None:
    assert toy_config().plugins == ()


def test_non_iterable_plugins_raise_validation_error() -> None:
    for bad in (123, 0, False, {"a": "b"}):
        with pytest.raises(ValidationError, match="plugins must be a list of module names"):
            toy_config(plugins=bad)


def test_bool_and_float_caller_seeds_are_refused() -> None:
    for bad in (True, False, 3.7):
        with pytest.raises(ValueError, match="seed must be an integer"):
            _run({"kind": "single_pass"}, {"members": 1}, [bad])


def test_beam_search_scorer_validation_runs_with_empty_scorers_and_inside_rounds_or_cascade() -> None:
    beam = {
        "kind": "beam_search",
        "beam_width": 2,
        "n_branch": 2,
        "checkpoints": {1: {"scorer_names": ["missing"]}},
        "metric": "score",
    }
    with pytest.raises(ValidationError, match="unknown scorers: \\['missing'\\]"):
        toy_config(beam, scorers={})
    with pytest.raises(ValidationError, match="unknown scorers: \\['missing'\\]"):
        toy_config(
            {"kind": "rounds", "max_rounds": 2, "program": beam}, scorers={"real": {"kind": "head", "source": "score"}}
        )
    with pytest.raises(ValidationError, match="unknown scorers: \\['missing'\\]"):
        toy_config(
            {
                "kind": "cascade",
                "steps": [
                    {"name": "a", "program": {"kind": "single_pass"}},
                    {"name": "b", "program": beam},
                ],
            },
            scorers={"real": {"kind": "head", "source": "score"}},
        )


def test_multi_engine_build_uses_each_familys_stages_and_aggregates_resources() -> None:
    cfg = WorkflowConfig(
        adapter="toy_rows",
        engines={
            "second": {"family": "scoring", "model_source": "boltz-2-affinity"},
            "first": {"family": "toy_rows", "model_source": "toy"},
        },
        program={
            "kind": "cascade",
            "steps": [
                {"name": "a", "engine": "first", "program": {"kind": "single_pass"}},
                {"name": "b", "engine": "second", "program": {"kind": "single_pass"}},
            ],
        },
    )
    with build_workflow(cfg) as workflow:
        stage = workflow.as_processor().get_stage_by_name("ProgramStage")
        assert stage.fn_constructor_kwargs["adapter"].name == "toy_rows"
        assert stage.map_batches_kwargs == ({"num_gpus": 1.0} if torch.cuda.is_available() else {})


def test_workflow_scorer_refine_namespaces_nested_provenance_without_clobbering_outer() -> None:
    with build_workflow(toy_config({"kind": "single_pass"})) as workflow:
        scorer = WorkflowScorer("nested", workflow, lambda c: {"input_id": c.candidate_id, "members": 1}, refine=True)
        orig = Candidate("orig_0", payload={}, provenance={"member": 0, "seed": 42, "rng_mode": "compat"})
        result = scorer.score([orig])
        assert result.candidates is not None
        prov = result.candidates[0].provenance
        assert prov["member"] == 0 and prov["seed"] == 42 and prov["rng_mode"] == "compat"
        assert prov["nested.seed"] == 42 and prov["nested.rng_mode"] == "keyed"


def test_engine_scorer_fills_candidate_seed_when_payload_carries_none() -> None:
    from bionemo_ir.experimental.workflows import Capabilities, EngineScorer, ScoreEngine

    seen: list[dict[str, Any]] = []

    class _Score(ScoreEngine):
        capabilities = Capabilities()

        def prepare(self, batch: dict[str, Any]) -> dict[str, Any]:
            seen.append(dict(batch))
            return batch

        def evaluate(self, prepared: Any) -> dict[str, float]:
            del prepared
            return {"s": 1.0}

    scorer = EngineScorer("es", _Score())
    scorer.score([Candidate("c0", payload={"random_seed": None}, provenance={SEED_PROVENANCE: 77})])
    assert seen == [{"random_seed": 77}]
