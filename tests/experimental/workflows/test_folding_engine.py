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
"""``FoldingEngine`` is an ``Engine``: a single pass returns exactly what ``execute`` returns."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from bionemo_ir.experimental.workflows import (
    NULL_CONTEXT,
    NULL_PLAN,
    BestOfN,
    CandidateSet,
    Capabilities,
    CapabilityError,
    Engine,
    InitMode,
    Program,
    RngPlan,
    Scorer,
    Segment,
    SinglePass,
    Task,
    TopKSelector,
    check_capabilities,
)
from bionemo_ir.experimental.workflows.tasks.folding import FoldingEngine, confidence_metrics
from bionemo_ir.experimental.workflows.tasks.folding.extras import extras_json, output_extras, scalar_extras


class _Seeded:
    """A model class whose ``forward`` takes a sampling seed."""

    def forward(self, batch: dict, sampling_seed: int | None = None) -> dict:  # pragma: no cover - never called
        raise AssertionError


class _Deterministic:
    """A model class whose ``forward`` takes no sampling seed, like AlphaFold-2."""

    def forward(self, batch: dict) -> dict:  # pragma: no cover - never called
        raise AssertionError


def _engine(
    execute: Callable[[dict], Any], model_cls: type = _Seeded, runtime_args: dict | None = None
) -> FoldingEngine:
    """A FoldingEngine whose ``execute`` is ``execute``; nothing loads."""
    engine = FoldingEngine.__new__(FoldingEngine)
    engine.model_cls = model_cls
    engine.runtime_args = runtime_args or {}
    engine.config = SimpleNamespace(all_samples=False)
    engine.execute = execute  # type: ignore[method-assign]
    return engine


def _run(engine: FoldingEngine, row: dict) -> CandidateSet:
    [result] = SinglePass().run([Task(task_id="r0", batch=row)], engine, {}, NULL_PLAN)
    return result


def test_the_folding_engine_is_an_engine() -> None:
    assert issubclass(FoldingEngine, Engine)


def test_single_pass_returns_the_engine_output_object_unchanged() -> None:
    output = {"scores": "{}", "output_path": "x.cif"}
    calls: list[dict] = []
    row = {"__record_id": "rec-7", "feats": 1}

    result = _run(_engine(lambda batch: calls.append(batch) or output), row)

    assert calls == [row]
    assert result.candidates[0].payload is output, "no copy, no wrapping"
    assert result.candidates[0].candidate_id == "rec-7"
    assert len(result) == 1


def test_engine_errors_propagate_without_wrapping() -> None:
    def boom(batch: dict) -> dict:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        _run(_engine(boom), {})


def test_the_folding_engine_declares_no_segments_and_refuses_search() -> None:
    engine = _engine(dict)
    assert engine.capabilities == Capabilities(context_rng=True)

    class Search(Program):
        requires = Capabilities(segmentable=True, branchable=True)

        def run(
            self, tasks: Sequence[Task], engine: Engine, scorers: Mapping[str, Scorer], rng: RngPlan
        ) -> list[CandidateSet]:  # pragma: no cover - never reached
            raise AssertionError

    with pytest.raises(CapabilityError, match="segmentable, branchable"):
        check_capabilities(engine, Search())


def test_best_of_n_needs_a_model_that_takes_an_unpinned_sampling_seed() -> None:
    with pytest.raises(CapabilityError, match="context_rng"):
        check_capabilities(_engine(dict, _Deterministic), BestOfN(n=4, metric="ptm"))
    with pytest.raises(CapabilityError, match="context_rng"):
        check_capabilities(_engine(dict, runtime_args={"sampling_seed": 7}), BestOfN(n=4, metric="ptm"))
    check_capabilities(_engine(dict), BestOfN(n=4, metric="ptm"))


def test_capabilities_follow_the_registered_forward_signature() -> None:
    assert FoldingEngine.capabilities_for("boltz-2").context_rng, "diffusion models take a sampling seed"
    assert not FoldingEngine.capabilities_for("alphafold2_1").context_rng, "AlphaFold-2 is deterministic"
    assert not FoldingEngine.capabilities_for("boltz-2", {"sampling_seed": 7}).context_rng, "a pinned seed repeats"


class _Folding:
    """Stands in for ``execute``: records each batch, and its pTM depends on the sampling seed."""

    def __init__(self) -> None:
        self.batches: list[dict] = []

    def __call__(self, batch: dict) -> dict:
        self.batches.append(batch)
        seed = batch.get("__sampling_seed", 0)
        return {"ptm": (seed % 97) / 97, "iptm": None, "max_pae": 3.0, "plddt": np.array([50.0, 70.0])}


def test_a_single_pass_keeps_the_request_seed() -> None:
    folding = _Folding()
    row = {"__record_id": "r", "__sampling_seed": 5, "feats": 1}
    _run(_engine(folding), row)
    assert folding.batches == [row], "under the null context the row reaches the model unchanged"


def test_best_of_n_gives_each_member_its_own_reproducible_seed() -> None:
    row = {"__record_id": "r", "__sampling_seed": 5}

    def run() -> tuple[list[int], CandidateSet]:
        folding = _Folding()
        [result] = BestOfN(n=3, metric="ptm").run([Task("r", row)], _engine(folding), {}, RngPlan.keyed(5))
        return [b["__sampling_seed"] for b in folding.batches], result

    seeds, result = run()
    assert len(set(seeds)) == 3 and 5 not in seeds
    assert run()[0] == seeds, "members are reproducible for the same request seed"
    best = max(seeds, key=lambda seed: (seed % 97) / 97)
    assert result.candidates[0].provenance["sampling_seed"] == best and result.considered == 3


def test_readout_exposes_the_scalar_confidences() -> None:
    output = {
        "ptm": 0.8,
        "iptm": float("nan"),
        "max_pae": 12.5,
        "plddt": np.array([60.0, 80.0]),
        "pae": np.zeros((2, 2)),
    }
    assert confidence_metrics(output) == {"ptm": 0.8, "max_pae": 12.5, "plddt_mean": 70.0}
    assert confidence_metrics({"plddt": []}) == {}
    assert confidence_metrics(None) == {}


# An engine that keeps every sample of one forward ----------------------------------------------------


def _samples_engine(ptms: Sequence[float]) -> FoldingEngine:
    """An engine whose forward yields one output per entry of ``ptms``, as a postprocessor's ``samples`` lists them."""
    engine = _engine(dict)
    engine.config.all_samples = True
    engine.execute_samples = lambda batch: [  # type: ignore[method-assign]
        {"ptm": ptm, "plddt": np.array([50.0, 70.0]), "rank": rank} for rank, ptm in enumerate(ptms)
    ]
    return engine


def test_an_engine_that_keeps_every_sample_reads_each_out_as_a_candidate_of_its_own() -> None:
    engine = _samples_engine([0.9, 0.4, 0.7])
    state = engine.init_state({}, InitMode(), RngPlan.keyed(3).context("r", 0))
    state = engine.advance({}, state, Segment(0, 1), NULL_CONTEXT)

    first, second, third = engine.readout({"__record_id": "rec"}, state)

    assert [c.candidate_id for c in (first, second, third)] == ["rec_0", "rec_1", "rec_2"]
    assert [c.payload["rank"] for c in (first, second, third)] == [0, 1, 2], "the order is the postprocessor's"
    assert [c.metrics["ptm"] for c in (first, second, third)] == [0.9, 0.4, 0.7]
    assert [c.provenance["sample_rank"] for c in (first, second, third)] == [0, 1, 2]
    assert all(c.provenance["sampling_seed"] == state.seed for c in (first, second, third))


def test_a_forward_with_one_sample_keeps_the_plain_id() -> None:
    engine = _samples_engine([0.9])
    state = engine.advance({}, engine.init_state({}, InitMode(), NULL_CONTEXT), Segment(0, 1), NULL_CONTEXT)

    [only] = engine.readout({"__record_id": "rec"}, state)

    assert only.candidate_id == "rec" and only.provenance == {"sample_rank": 0}


def test_a_program_ranks_and_keeps_the_samples_of_one_forward() -> None:
    engine = _samples_engine([0.9, 0.4, 0.7])
    task = Task("rec", {"__record_id": "rec"})

    [everything] = SinglePass().run([task], engine, {}, NULL_PLAN)
    [best_two] = SinglePass(metric="ptm", keep=2).run([task], engine, {}, NULL_PLAN)
    [ranked] = SinglePass(metric="plddt_mean", keep=3).run([task], engine, {}, NULL_PLAN)

    assert [c.candidate_id for c in everything.candidates] == ["rec_0", "rec_1", "rec_2"] and everything.considered == 3
    assert [c.candidate_id for c in best_two.candidates] == ["rec_0", "rec_2"] and best_two.considered == 3
    assert [c.candidate_id for c in ranked.candidates] == ["rec_0", "rec_1", "rec_2"], "equal scores keep their order"


def test_independent_forwards_each_keep_their_samples_when_best_of_n_ranks_them() -> None:
    engine = _samples_engine([0.9, 0.4])
    program = BestOfN(n=2, metric="ptm", selector=TopKSelector(2))

    [result] = program.run([Task("rec", {"__record_id": "rec"})], engine, {}, RngPlan.keyed(7))

    assert result.considered == 4, "two forwards of two samples"
    assert [c.candidate_id for c in result.candidates] == ["rec_0_0", "rec_1_0"], "the best sample of each forward"
    assert {c.provenance["member"] for c in result.candidates} == {0, 1}


def test_the_state_of_several_samples_selects_serializes_and_clones() -> None:
    engine = _samples_engine([0.9, 0.4, 0.7])
    state = engine.advance({}, engine.init_state({}, InitMode(), NULL_CONTEXT), Segment(0, 1), NULL_CONTEXT)

    picked = state.select([2, 0])

    assert [sample["rank"] for sample in picked.output] == [2, 0] and len(state.output) == 3
    assert state.clone().serialize() == state.serialize() != picked.serialize()
    assert [c.candidate_id for c in engine.readout({"__record_id": "r"}, picked)] == ["r_0", "r_1"]


def test_the_engine_validates_init_mode_what_and_record_id() -> None:
    engine = _engine(dict)
    with pytest.raises(ValueError, match="InitMode\\('noise'\\)"):
        engine.init_state({}, InitMode("corrupt", t=0.5), NULL_CONTEXT)
    state = engine.init_state({}, InitMode("noise"), NULL_CONTEXT)
    with pytest.raises(ValueError, match="what='final'"):
        engine.readout({}, state, what="clean")
    [candidate] = engine.readout({"__record_id": None, "__idx_in_batch": 3}, state)
    assert candidate.candidate_id == "3"


def test_a_second_segment_is_rejected() -> None:
    engine = _engine(dict)
    with pytest.raises(ValueError, match="one segment"):
        engine.advance({}, engine.init_state({}, InitMode(), NULL_CONTEXT), Segment(0, 2), NULL_CONTEXT)


def test_states_serialize_their_seed_and_output() -> None:
    engine = _engine(lambda batch: {"ptm": float(batch["value"])})
    seeded = engine.init_state({}, InitMode(), RngPlan.keyed(0).context("r", 0))
    first, second = (engine.advance({"value": v}, seeded, Segment(0, 1), NULL_CONTEXT) for v in (1, 2))
    request_seeded = engine.init_state({}, InitMode(), NULL_CONTEXT)
    folded = engine.advance({"value": 1}, request_seeded, Segment(0, 1), NULL_CONTEXT)

    assert request_seeded.serialize() == b"", "no seed and no output: nothing to identify yet"
    assert first.serialize() != second.serialize(), "same seed, different outputs"
    assert seeded.serialize() not in (b"", first.serialize()), "a seeded state differs before and after advance"
    assert folded.serialize() != b"", "a state that keeps the request seed is identified by its output"


# Extras of the output ----------------------------------------------------------------------------


_OUTPUT_WITH_EXTRAS = {
    "ptm": 0.8,
    "plddt": np.array([60.0, 80.0]),
    "gpde": 7.5,
    "ranking_score": np.float32(0.75),
    "not_a_number": float("nan"),
    "flag": True,
    "table": np.zeros((2, 2)),
    "model_inference_time": 1.5,
}


def test_the_extras_of_an_output_are_its_keys_beyond_the_structure_fields() -> None:
    assert set(output_extras(_OUTPUT_WITH_EXTRAS)) == {"gpde", "ranking_score", "not_a_number", "flag", "table"}
    assert scalar_extras(_OUTPUT_WITH_EXTRAS) == {"gpde": 7.5, "ranking_score": 0.75}
    assert output_extras(None) == {} and scalar_extras([1.0]) == {}


@pytest.mark.parametrize("keep_extras", [False, True])
def test_readout_reports_scalar_extras_as_metrics_only_when_the_engine_keeps_them(keep_extras: bool) -> None:
    engine = _engine(lambda batch: dict(_OUTPUT_WITH_EXTRAS))
    engine.config = SimpleNamespace(all_samples=False, keep_extras=keep_extras)

    [candidate] = _run(engine, {"__record_id": "r"}).candidates

    expected = {"ptm": 0.8, "plddt_mean": 70.0}
    assert candidate.metrics == ({**expected, "gpde": 7.5, "ranking_score": 0.75} if keep_extras else expected)
    assert candidate.payload["table"].shape == (2, 2), "the payload is the output, extras included, either way"


def test_a_confidence_wins_a_name_that_an_extra_shares() -> None:
    engine = _engine(lambda batch: {"ptm": 0.8, "plddt_mean": 3.0, "plddt": np.array([10.0, 30.0])})
    engine.config = SimpleNamespace(all_samples=False, keep_extras=True)

    [candidate] = _run(engine, {"__record_id": "r"}).candidates

    assert candidate.metrics == {"ptm": 0.8, "plddt_mean": 20.0}


def test_matrix_extras_round_trip_finite_and_nonfinite_values() -> None:
    import json

    matrix = np.array([[0.123456789, -0.0, 1e-19], [np.nan, np.inf, -np.inf]], dtype=np.float32)
    encoded = extras_json({"custom_matrix": matrix, "chain": {"0": 0.25}})
    assert encoded is not None
    decoded = json.loads(encoded)
    np.testing.assert_array_equal(decoded["custom_matrix"], matrix.astype(np.float64))
    assert np.signbit(decoded["custom_matrix"][0][1])
    assert decoded["chain"] == {"0": 0.25}


def test_extras_json_handles_non_dict_mappings() -> None:
    import json
    from types import MappingProxyType

    encoded = extras_json({"ptm": 0.8, "nested": MappingProxyType({"a": 1})})
    assert encoded is not None and json.loads(encoded) == {"nested": {"a": 1}}


@pytest.mark.parametrize("model", ["openfold3", "boltz-1", "boltz-2", "protenix-v2", "opendde"])
def test_a_folding_engine_spec_hands_the_ranking_to_the_postprocessor(model: str) -> None:
    from bionemo_ir.configs.base import EngineConfig
    from bionemo_ir.experimental.workflows.tasks.folding import FoldingEngineSpec
    from bionemo_ir.registry import get_postprocessor

    spec = FoldingEngineSpec(
        model_source=model,
        compact_confidence=False,
        all_samples=True,
        keep_extras=True,
        engine_kwargs={"postprocessor_config": {"ranking": "af3"}},
    )
    kwargs = spec.folding_engine_kwargs()
    config = EngineConfig(name=model, model=None, postprocessor=kwargs["postprocessor_config"])

    processor = get_postprocessor(model)
    with pytest.raises(ValueError, match="ranking"):
        processor({"ranking": "unknown"})
    assert processor(config.postprocessor).config.ranking == "af3"
    assert kwargs["all_samples"] and kwargs["keep_extras"]
