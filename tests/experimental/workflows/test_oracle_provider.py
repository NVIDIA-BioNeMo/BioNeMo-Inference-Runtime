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
"""Oracle providers: the validated batch contract, and ``OracleScorer``, which makes any provider a scorer."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest
import torch

from bionemo_ir.data.resolvers import OracleResolutionError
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
    OracleProvider,
    OracleScorer,
    RngPlan,
    Task,
)
from tests.experimental.workflows.toy_engines import ToyEuclideanEngine


def _structure() -> ResolvedStructure:
    """One alanine with one CA atom; the toy providers read their input from the request metadata."""
    encoded = EncodedStructure(
        coordinates=np.zeros((1, 1, 3)),
        atom_mask=np.ones((1, 1), dtype=bool),
        residue_type_indices=np.zeros(1, dtype=int),
        atom_type_indices=np.zeros((1, 1), dtype=int),
        source_token_indices=np.zeros(1, dtype=int),
    )
    residues = (ResidueIdentity(0, ResTypes.A, "A", PolymerType.PROTEIN),)
    return ResolvedStructure(encoded=encoded, residues=residues, atoms=((AtomIdentity(0, AtomTypes.CA, "C"),),))


def _request(candidate: Candidate) -> OracleRequest:
    return OracleRequest(candidate.candidate_id, _structure(), metadata={"x": candidate.payload})


def test_the_provider_base_validates_and_reorders_user_responses() -> None:
    requests = [OracleRequest("first", _structure()), OracleRequest("second", _structure())]
    provider = CallableOracleProvider(
        "custom",
        lambda rows: [
            OracleResponse(rows[1].request_id, OracleStatus.OK, {"custom.score": 2.0}),
            OracleResponse(rows[0].request_id, OracleStatus.OK, {"custom.score": 1.0}),
        ],
    )
    responses = provider.evaluate(requests)
    assert isinstance(provider, OracleProvider)
    assert [response.request_id for response in responses] == ["first", "second"]

    invalid = CallableOracleProvider("invalid", lambda rows: [OracleResponse(rows[0].request_id, OracleStatus.OK)])
    with pytest.raises(ValueError, match="missing=.*second"):
        invalid.evaluate(requests)
    with pytest.raises(ValueError, match="name"):
        CallableOracleProvider("", lambda rows: []).evaluate(requests)


def test_an_oracle_scorer_reports_the_finite_numeric_metrics_of_ok_responses() -> None:
    statuses = {"ok": OracleStatus.OK, "failed": OracleStatus.FAILED, "timeout": OracleStatus.TIMEOUT}

    def oracle(requests: Sequence[OracleRequest]) -> list[OracleResponse]:
        metrics = {"score": 2, "half": np.float32(0.5), "nan": float("nan"), "flag": True}
        return [OracleResponse(r.request_id, statuses[r.request_id], metrics) for r in requests]

    scorer = OracleScorer("o", CallableOracleProvider("toy", oracle), _request)
    result = scorer.score([Candidate("ok"), Candidate("failed"), Candidate("timeout")])

    assert result.metrics == [{"o.score": 2.0, "o.half": 0.5}, {}, {}]
    assert scorer.score([]).metrics == []


def test_an_oracle_scorer_keeps_candidates_a_resolver_cannot_represent_from_the_provider() -> None:
    seen: list[str] = []

    def oracle(requests: Sequence[OracleRequest]) -> list[OracleResponse]:
        seen.extend(r.request_id for r in requests)
        return [OracleResponse(r.request_id, OracleStatus.OK, {"score": 1.0}) for r in requests]

    def to_request(candidate: Candidate) -> OracleRequest:
        if candidate.candidate_id == "ligand":
            raise OracleResolutionError("no residue identity for source index 21")
        return _request(candidate)

    scorer = OracleScorer("o", CallableOracleProvider("toy", oracle), to_request)
    result = scorer.score([Candidate("a"), Candidate("ligand"), Candidate("b")])

    assert result.metrics == [{"o.score": 1.0}, {}, {"o.score": 1.0}]
    assert seen == ["a", "b"]


def test_an_oracle_scorer_needs_a_provider_and_a_name() -> None:
    with pytest.raises(TypeError, match="OracleProvider"):
        OracleScorer("o", lambda requests: [], _request)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must not be empty"):
        OracleScorer("", CallableOracleProvider("toy", lambda requests: []), _request)


def test_best_of_n_ranks_generated_members_with_an_oracle() -> None:
    """A generative engine samples, an oracle ranks: the toy oracle scores each member's distance to zero."""

    def neg_norm(requests: Sequence[OracleRequest]) -> list[OracleResponse]:
        return [
            OracleResponse(
                r.request_id, OracleStatus.OK, {"neg_norm": -float(torch.linalg.vector_norm(r.metadata["x"]))}
            )
            for r in requests
        ]

    scorer = OracleScorer("oracle", CallableOracleProvider("norm", neg_norm), _request)
    [result] = BestOfN(n=5, metric="oracle.neg_norm").run(
        [Task("t", {"members": 1})], ToyEuclideanEngine(), {"oracle": scorer}, RngPlan.keyed(seed=3)
    )
    [kept] = result.candidates

    assert result.considered == 5
    assert kept.metrics["oracle.neg_norm"] == pytest.approx(kept.metrics["score"])
