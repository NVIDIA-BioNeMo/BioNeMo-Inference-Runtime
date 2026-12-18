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
"""``WorkflowOracle``: oracle requests in, one explicit status per request out. CPU only, no weights."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal
from unittest.mock import MagicMock

import numpy as np
import pytest

from bionemo_ir.data.parsers.annotated_structure import read_annotated_structure
from bionemo_ir.data.resolvers import OracleResolutionError, annotated_structure_to_resolved
from bionemo_ir.data.schemas import (
    AtomIdentity,
    AtomTypes,
    EncodedStructure,
    InputRequest,
    OracleRequest,
    OracleStatus,
    Polymer,
    PolymerType,
    ResidueIdentity,
    ResolvedStructure,
    ResTypes,
)
from bionemo_ir.data.schemas.design import AnnotatedStructure
from bionemo_ir.experimental.workflows import (
    Candidate,
    CandidateSet,
    EngineSpec,
    ExecutionSpec,
    OracleScorer,
    Workflow,
    WorkflowConfig,
)
from bionemo_ir.experimental.workflows.tasks.folding import (
    FoldingAdapter,
    FoldingEngineSpec,
    WorkflowOracle,
    complex_request,
    protein_request,
)
from bionemo_ir.experimental.workflows.tasks.folding import oracle as oracle_module


def _structure(
    sequence: str, chains: list[int] | None = None, polymer: PolymerType = PolymerType.PROTEIN, coded: bool = True
) -> ResolvedStructure:
    """A CA-only structure; only the residue identities and chain indices matter to the oracle."""
    count = len(sequence)
    encoded = EncodedStructure(
        coordinates=np.zeros((count, 1, 3)),
        atom_mask=np.ones((count, 1), dtype=bool),
        residue_type_indices=np.arange(count),
        atom_type_indices=np.zeros((count, 1), dtype=int),
        source_token_indices=np.arange(count),
        chain_indices=None if chains is None else np.array(chains),
    )
    residues = tuple(
        ResidueIdentity(index, ResTypes.A, code if coded else None, polymer) for index, code in enumerate(sequence)
    )
    atoms = tuple((AtomIdentity(0, AtomTypes.CA, "C"),) for _ in range(count))
    return ResolvedStructure(encoded=encoded, residues=residues, atoms=atoms)


def _config(
    backend: Literal["pipelined", "inline", "ray"] = "pipelined", should_continue_on_error: bool = False
) -> WorkflowConfig:
    execution = ExecutionSpec(backend=backend, should_continue_on_error=should_continue_on_error)
    return WorkflowConfig(engine=EngineSpec(model_source="boltz-2"), execution=execution)


class _Rows:
    """Stands in for a processor: returns prepared rows by record id and records what it was given."""

    def __init__(self, outputs: dict[str, dict]) -> None:
        self.outputs = outputs
        self.seen: list[dict] = []

    def __call__(self, rows: list[dict]) -> list[dict]:
        self.seen = rows
        return [self.outputs[row["__record_id"]] for row in rows]


def _shared(outputs: dict[str, dict]) -> tuple[Workflow, _Rows]:
    processor = _Rows(outputs)
    return Workflow(_config(backend="inline", should_continue_on_error=True), FoldingAdapter(), processor), processor


def test_protein_request_builds_one_chain_per_source_chain() -> None:
    request = OracleRequest("design_0", _structure("MKVLA", chains=[3, 3, 1, 1, 1]))
    built = protein_request(request)

    assert built["input_id"] == "design_0"
    assert [(p["chain_id"], p["sequence"]) for p in built["polymers"]] == [("A", "MK"), ("B", "VLA")]
    assert built["polymers"][0]["msas"][0]["content"] == ">query\nMK\n"
    assert protein_request(request, query_msa=False)["polymers"][0]["msas"] in (None, [])


def test_protein_request_keeps_a_supplied_input_request() -> None:
    polymers = [Polymer(chain_id="A", sequence="MKV")]
    request = OracleRequest("r", _structure("MKV"), input_request=InputRequest(input_id="other", polymers=polymers))
    built = protein_request(request)
    assert built["input_id"] == "r" and built["polymers"] is polymers


def test_responses_carry_status_metrics_and_artifacts_in_request_order() -> None:
    workflow, _ = _shared(
        {
            "ok": {
                "__record_id": "ok",
                "scores": json.dumps({"ptm": 0.7, "plddt": [80.0]}),
                "output_paths": json.dumps({"cif": "/out/ok.cif", "pdb": None}),
            },
            "bad": {"__record_id": "bad", "__inference_error__": {"error_msg": "RuntimeError: boom"}},
        }
    )
    oracle = WorkflowOracle(workflow)
    ok, bad = oracle.evaluate([OracleRequest("ok", _structure("MKV")), OracleRequest("bad", _structure("MKV"))])

    assert (ok.request_id, ok.status, dict(ok.metrics)) == (
        "ok",
        OracleStatus.OK,
        {"ptm": 0.7, "plddt_mean": 80.0, "plddt_max": 80.0},
    )
    assert dict(ok.artifacts) == {"cif": "/out/ok.cif"} and ok.output["__record_id"] == "ok"
    assert (bad.status, bad.error) == (OracleStatus.FAILED, "RuntimeError: boom")
    assert oracle.name == "bioir:boltz-2"


def test_an_oracle_scorer_refolds_a_programs_candidates_through_the_workflow() -> None:
    workflow, processor = _shared(
        {
            "design_0": {"__record_id": "design_0", "scores": json.dumps({"ptm": 0.7, "plddt": [80.0]})},
            "design_1": {"__record_id": "design_1", "__inference_error__": {"error_msg": "RuntimeError: boom"}},
        }
    )
    scorer = OracleScorer("refold", WorkflowOracle(workflow), lambda c: OracleRequest(c.candidate_id, c.payload))

    result = scorer.score(
        [Candidate("design_0", payload=_structure("MKV")), Candidate("design_1", payload=_structure("MK"))]
    )

    assert result.metrics == [{"refold.ptm": 0.7, "refold.plddt_mean": 80.0, "refold.plddt_max": 80.0}, {}]
    assert [row["record"]["polymers"][0]["sequence"] for row in processor.seen] == ["MKV", "MK"]


def test_inputs_the_builder_cannot_fold_are_unsupported() -> None:
    workflow, processor = _shared({"p": {"__record_id": "p", "scores": "{}"}})
    empty, empty_input, dna, uncoded, protein = WorkflowOracle(workflow).evaluate(
        [
            OracleRequest("e", _structure("")),
            OracleRequest("ei", _structure("MKV"), input_request=InputRequest(input_id="x", polymers=[])),
            OracleRequest("d", _structure("ACG", polymer=PolymerType.DNA)),
            OracleRequest("u", _structure("MKV", coded=False)),
            OracleRequest("p", _structure("MKV")),
        ]
    )
    assert empty.status is OracleStatus.UNSUPPORTED and "at least one residue" in empty.error
    assert empty_input.status is OracleStatus.UNSUPPORTED and "at least one polymer" in empty_input.error
    assert dna.status is OracleStatus.UNSUPPORTED and "protein chains only, got dna" in dna.error
    assert uncoded.status is OracleStatus.UNSUPPORTED and "one_letter_code" in uncoded.error
    assert protein.status is OracleStatus.OK
    assert [row["__record_id"] for row in processor.seen] == ["p"], "unsupported requests never reach the workflow"


def test_oracle_does_not_build_workflow_when_all_requests_are_unsupported(monkeypatch: pytest.MonkeyPatch) -> None:
    build = MagicMock()
    monkeypatch.setattr(oracle_module, "build_workflow", build)
    oracle = WorkflowOracle(_config(backend="inline"))
    [resp] = oracle.evaluate([OracleRequest("d", _structure("ACG", polymer=PolymerType.DNA))])
    assert resp.status is OracleStatus.UNSUPPORTED
    build.assert_not_called()


def test_the_request_id_names_the_pipeline_row() -> None:
    workflow, processor = _shared({"r1": {"__record_id": "r1", "scores": "{}"}})

    def to_input(request: OracleRequest) -> InputRequest:
        return InputRequest(input_id="ignored", polymers=[Polymer(chain_id="A", sequence="MKV")])

    [response] = WorkflowOracle(workflow, to_input=to_input).evaluate([OracleRequest("r1", _structure("MKV"))])
    assert response.status is OracleStatus.OK and processor.seen[0]["__record_id"] == "r1"


def test_a_request_is_refolded_under_the_seed_of_its_candidate() -> None:
    workflow, processor = _shared({"a": {"__record_id": "a"}, "b": {"__record_id": "b"}})
    seeded, unseeded = OracleRequest("a", _structure("MKV"), seed=17), OracleRequest("b", _structure("MKV"))
    WorkflowOracle(workflow).evaluate([seeded, unseeded])
    seeds = {row["__record_id"]: row["random_seed"] for row in processor.seen}
    assert seeds["a"] == 17 and isinstance(seeds["b"], int), "an unseeded request is given a fresh seed"


def test_a_shared_workflow_must_continue_on_error_and_run_in_process() -> None:
    with pytest.raises(ValueError, match="should_continue_on_error"):
        WorkflowOracle(Workflow(_config(backend="inline"), FoldingAdapter(), _Rows({})))
    with pytest.raises(ValueError, match="inline"):
        WorkflowOracle(_config(backend="ray"))


def test_an_owned_workflow_is_built_once_continues_on_error_and_is_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    built = MagicMock(spec=Workflow)
    built.run.side_effect = lambda requests, random_seeds=None: [
        CandidateSet(r["input_id"], [], error="boom") for r in requests
    ]
    build = MagicMock(return_value=built)
    monkeypatch.setattr(oracle_module, "build_workflow", build)

    with WorkflowOracle(_config(backend="inline")) as oracle:
        oracle.evaluate([OracleRequest("a", _structure("MKV"))])
        oracle.evaluate([OracleRequest("b", _structure("MKV"))])

    [config] = build.call_args.args
    assert build.call_count == 1 and config.execution.should_continue_on_error
    built.close.assert_called_once_with()


def test_opendde_owned_workflow_enables_keep_extras_by_default_and_respects_opt_out() -> None:
    exec_inline = ExecutionSpec(backend="inline")

    auto_folding = WorkflowOracle(
        WorkflowConfig(engine=FoldingEngineSpec(model_source="opendde"), execution=exec_inline)
    )
    assert isinstance(auto_folding._config.engine, FoldingEngineSpec)
    assert auto_folding._config.engine.keep_extras is True

    auto_generic = WorkflowOracle(WorkflowConfig(engine=EngineSpec(model_source="opendde"), execution=exec_inline))
    assert isinstance(auto_generic._config.engine, FoldingEngineSpec)
    assert auto_generic._config.engine.keep_extras is True

    opted_out = WorkflowOracle(
        WorkflowConfig(engine=FoldingEngineSpec(model_source="opendde", keep_extras=False), execution=exec_inline)
    )
    assert isinstance(opted_out._config.engine, FoldingEngineSpec)
    assert opted_out._config.engine.keep_extras is False

    boltz = WorkflowOracle(WorkflowConfig(engine=FoldingEngineSpec(model_source="boltz-2"), execution=exec_inline))
    assert isinstance(boltz._config.engine, FoldingEngineSpec)
    assert boltz._config.engine.keep_extras is False


def test_annotated_structure_to_resolved_and_complex_request_handle_ligands_dna_and_rna() -> None:
    data_dir = Path(__file__).resolve().parents[2] / "experimental" / "design" / "data"

    # Protein + CCD ligand (SAM)
    sam_struct = read_annotated_structure(data_dir / "sm_binder_sam_generated.cif.zst")
    sam_resolved = annotated_structure_to_resolved(sam_struct)
    assert {r.polymer_type for r in sam_resolved.residues} == {PolymerType.PROTEIN, PolymerType.CCD_LIGAND}
    sam_req = complex_request(OracleRequest("sam", sam_resolved))
    assert [(p["polymer_type"], p["chain_id"]) for p in sam_req["polymers"]] == [
        ("protein", "A"),
        ("ccd_ligand", "B"),
    ]
    assert sam_req["polymers"][1]["sequence"] == "SAM"
    assert sam_req["polymers"][0]["msas"][0]["content"].startswith(">query\n")
    with pytest.raises(ValueError, match="complex_request"):
        protein_request(OracleRequest("sam", sam_resolved))

    # DNA + protein
    dna_struct = read_annotated_structure(data_dir / "dna_7m5w_structure_context_generated.cif.zst")
    dna_resolved = annotated_structure_to_resolved(dna_struct)
    dna_req = complex_request(OracleRequest("dna", dna_resolved))
    assert [p["polymer_type"] for p in dna_req["polymers"]] == ["dna", "dna", "protein"]
    assert set(dna_req["polymers"][0]["sequence"]) <= set("ACGT")

    # Protein + multiple hetero cofactors (FAD, DAL, PER)
    enz_struct = read_annotated_structure(data_dir / "mcsa37_m0110_generated.cif.zst")
    enz_req = complex_request(OracleRequest("enz", annotated_structure_to_resolved(enz_struct)))
    lig_seqs = {p["sequence"] for p in enz_req["polymers"] if p["polymer_type"] == "ccd_ligand"}
    assert lig_seqs == {"FAD", "DAL", "PER"}

    # Canonical RNA chain
    rna = AnnotatedStructure(
        chain_id=np.array(["A", "A", "A", "A"], dtype=str),
        res_id=np.array([1, 2, 3, 4], dtype=np.int64),
        ins_code=np.array(["", "", "", ""], dtype=str),
        res_name=np.array(["A", "U", "G", "C"], dtype=str),
        atom_name=np.array(["P", "P", "P", "P"], dtype=str),
        element=np.array(["P", "P", "P", "P"], dtype=str),
        coord=np.arange(12, dtype=np.float64).reshape(4, 3),
        hetero=np.zeros(4, dtype=bool),
        occupancy=np.ones(4, dtype=np.float64),
        b_factor=np.zeros(4, dtype=np.float64),
    )
    rna_req = complex_request(OracleRequest("rna", annotated_structure_to_resolved(rna)))
    assert [(p["polymer_type"], p["sequence"]) for p in rna_req["polymers"]] == [("rna", "AUGC")]

    # Masked non-hetero token still fails canonical resolution
    masked = AnnotatedStructure(
        chain_id=np.array(["A"], dtype=str),
        res_id=np.array([1], dtype=np.int64),
        ins_code=np.array([""], dtype=str),
        res_name=np.array(["<M>"], dtype=str),
        atom_name=np.array(["CA"], dtype=str),
        element=np.array(["C"], dtype=str),
        coord=np.zeros((1, 3), dtype=np.float64),
        hetero=np.zeros(1, dtype=bool),
        occupancy=np.ones(1, dtype=np.float64),
        b_factor=np.zeros(1, dtype=np.float64),
    )
    with pytest.raises(OracleResolutionError, match="unsupported residue"):
        annotated_structure_to_resolved(masked)
