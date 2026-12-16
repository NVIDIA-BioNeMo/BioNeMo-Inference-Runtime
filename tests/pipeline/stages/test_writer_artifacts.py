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
"""The folding writer's optional PAE, PDE and confidence-summary files."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from bionemo_ir.experimental.workflows.tasks.folding.stages.configs import WriterStageConfig
from bionemo_ir.experimental.workflows.tasks.folding.stages.writer_stage import WriterUDF
from tests.common.test_utils.synthetic_folding_outputs import multi_polymer_folding, of3_mappings

_RANKED_NAMES = {
    "request_subdir": True,
    "structure": "{input_id}_model_{rank}",
    "scores": None,
    "confidence": "confidence_{stem}",
    "pae": "pae_{stem}",
    "pde": "pde_{stem}",
}


def _write(output_path: Path | None, row: dict[str, Any], **options: Any) -> dict[str, Any]:
    res_types, atom_types = of3_mappings()
    writer = WriterUDF(
        compute_by_rows=True,
        drop_keys=[],
        expected_input_keys=[],
        update_row=False,
        mappings={"res_type_mapping": res_types, "atom_type_mapping": atom_types},
        format=options.pop("format", "cif"),
        output_path=None if output_path is None else str(output_path),
        **options,
    )
    return asyncio.run(writer.udf_for_item(row))


def _row() -> dict[str, Any]:
    n = len(multi_polymer_folding()["residue_indices"])
    rng = np.random.default_rng(0)
    return {
        **multi_polymer_folding(),
        "ptm": 0.8,
        "iptm": 0.6,
        "confidence_score": 0.7,
        "complex_plddt": float("nan"),
        "pae": rng.random((n, n)).astype(np.float32),
        "pde": rng.random((n, n)).astype(np.float32),
        "chains_ptm": {"0": 0.9, "1": 0.5},
        "pair_chains_iptm": {"0": {"0": 0.9, "1": 0.4}, "1": {"0": 0.4, "1": 0.5}},
        "__record_id": "req",
        "__idx_in_batch": 0,
    }


def test_nothing_extra_is_written_by_default(tmp_path: Path) -> None:
    out = _write(tmp_path, _row())
    assert "artifact_paths" not in out
    assert sorted(p.name for p in tmp_path.iterdir()) == ["req.cif", "req_scores.json"]


def test_pae_pde_and_summary_are_written_when_asked(tmp_path: Path) -> None:
    row = _row()
    row.update(gpde=3.5, random_seed=42, stage_timing_s={"forward": 1.0}, model_inference_time=1.0)
    out = _write(tmp_path, row, write_full_pae=True, write_full_pde=True, write_confidence_summary=True)
    paths = json.loads(out["artifact_paths"])
    assert set(paths) == {"pae", "pde", "confidence"}
    assert np.array_equal(np.load(paths["pae"])["pae"], row["pae"])
    assert np.array_equal(np.load(paths["pde"])["pde"], row["pde"])
    assert np.load(paths["pae"])["pae"].dtype == np.float32
    summary = json.loads(Path(paths["confidence"]).read_text())
    # Include finite scalar scores and both chain tables.
    assert summary == {
        "confidence_score": 0.7,
        "gpde": 3.5,
        "ptm": 0.8,
        "iptm": 0.6,
        "chains_ptm": {"0": 0.9, "1": 0.5},
        "pair_chains_iptm": row["pair_chains_iptm"],
    }


def test_a_matrix_the_model_did_not_return_is_skipped(tmp_path: Path) -> None:
    row = _row()
    del row["pde"]
    out = _write(tmp_path, row, write_full_pae=True, write_full_pde=True)
    assert set(json.loads(out["artifact_paths"])) == {"pae"}


def test_no_output_directory_writes_nothing(tmp_path: Path) -> None:
    out = _write(None, _row(), write_full_pae=True, write_confidence_summary=True)
    assert "artifact_paths" not in out


def _atom_lines(cif: str) -> list[list[str]]:
    return [line.split() for line in cif.splitlines() if line.startswith(("ATOM", "HETATM"))]


def _rank_row() -> dict[str, Any]:
    """A row whose model order of atoms is the reverse of the slot order within each residue."""
    row = _row()
    mask = np.asarray(row["atom_mask"])
    row["atom_token_rank"] = np.where(mask > 0.5, mask.shape[1] - np.arange(mask.shape[1])[None, :], 0).astype(np.int64)
    return row


def test_ranked_names_can_skip_the_scores_file_and_keep_inline_scores(tmp_path: Path) -> None:
    out = _write(
        tmp_path,
        _row(),
        file_names=_RANKED_NAMES,
        write_full_pae=True,
        write_full_pde=True,
        write_confidence_summary=True,
    )
    assert sorted(p.name for p in (tmp_path / "req").iterdir()) == [
        "confidence_req_model_0.json",
        "pae_req_model_0.npz",
        "pde_req_model_0.npz",
        "req_model_0.cif",
    ]
    assert out["output_path"].endswith("req/req_model_0.cif")
    assert json.loads(out["scores"])["ptm"] == 0.8
    assert json.loads((tmp_path / "req/confidence_req_model_0.json").read_text())["iptm"] == 0.6


def test_custom_names_and_confidence_fields_are_independent(tmp_path: Path) -> None:
    source = _row()
    source["table"] = {"A": {"B": np.float32(0.25), "C": np.inf}, "D": {}}
    row = {
        "__record_id": "req",
        "__candidates__": [{"candidate_id": "best", "payload": source, "metrics": {"reward": 2.5, "ptm": 0.1}}],
    }
    out = _write(
        tmp_path,
        row,
        format=["pdb", "cif"],
        file_names={"structure": "{input_id}-{candidate_id}", "scores": "raw_{stem}", "confidence": "{stem}_quality"},
        write_confidence_summary=True,
        confidence_fields={"reward": "score", "ptm": "pTM", "table": "pairs", "complex_plddt": "bad", "absent": "x"},
    )
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "raw_req-best.json",
        "req-best.cif",
        "req-best.pdb",
        "req-best_quality.json",
    ]
    assert (tmp_path / "raw_req-best.json").read_text() == out["scores"]
    assert json.loads((tmp_path / "req-best_quality.json").read_text()) == {
        "score": 2.5,
        "pTM": 0.8,
        "pairs": {"A": {"B": 0.25}},
    }
    assert json.loads(out["scores"])["iptm"] == 0.6


@pytest.mark.parametrize(
    "names",
    [
        {"structure": "../{input_id}"},
        {"scores": "/tmp/scores"},
        {"pae": r"..\{stem}"},
        {"pde": "{unknown}"},
        {"confidence": "{input_id}"},
        {"structure": "{rank.__class__}"},
        {"structure": "{input_id[0]}"},
        {"structure": "{rank:999999}"},
        {"structure": "{"},
        {"structure": "sample_{rank}"},
        {"confidence": "summary"},
        {"scores": ""},
    ],
)
def test_invalid_templates_fail_during_configuration(names: dict[str, str]) -> None:
    with pytest.raises(ValidationError, match="file_names"):
        WriterStageConfig(file_names=names)


@pytest.mark.parametrize("fields", [[""], ["ptm", "ptm"], {"ptm": "x", "iptm": "x"}, {"ptm": ""}])
def test_invalid_confidence_fields_fail_during_configuration(fields: list[str] | dict[str, str]) -> None:
    with pytest.raises(ValidationError, match="confidence_fields"):
        WriterStageConfig(confidence_fields=fields)


@pytest.mark.parametrize("names", [{"structure": "{input_id}"}, {"scores": "{stem}_confidence"}, {"pde": "{stem}_pae"}])
def test_templates_cannot_overwrite_another_candidate_or_artifact(tmp_path: Path, names: dict[str, str]) -> None:
    row = _row()
    row["__candidates__"] = [
        {"candidate_id": key, "payload": _row(), "metrics": {}, "provenance": {}} for key in ("a", "b")
    ]
    with pytest.raises(ValueError, match="Duplicate output path"):
        _write(tmp_path, row, file_names=names, write_confidence_summary=True, write_full_pae=True, write_full_pde=True)
    assert not list(tmp_path.iterdir())


def test_a_cif_can_list_the_atoms_of_a_residue_in_the_models_order(tmp_path: Path) -> None:
    slot = _write(tmp_path / "slot", _rank_row(), cif_atom_order="slot")
    token = _write(tmp_path / "token", _rank_row(), cif_atom_order="token")
    a, b = _atom_lines(slot["output_raw"]), _atom_lines(token["output_raw"])
    key = lambda r: (r[9], r[7], r[3])  # noqa: E731 - chain, residue, atom name
    assert sorted(map(key, a)) == sorted(map(key, b))  # the same atoms
    assert list(map(key, a)) != list(map(key, b))  # in another order
    first = [r[3] for r in a if r[9] == a[0][9] and r[7] == a[0][7]]
    assert [r[3] for r in b if r[9] == a[0][9] and r[7] == a[0][7]] == first[::-1]


def test_slot_order_is_the_default_and_needs_no_rank(tmp_path: Path) -> None:
    row = _row()
    assert (
        _write(tmp_path / "a", row)["output_raw"] == _write(tmp_path / "b", row, cif_atom_order="token")["output_raw"]
    )


@pytest.mark.parametrize(("index", "code"), [(1, "SEP"), (2, "PSU"), (5, "5CM")])
def test_a_modified_residue_keeps_its_ccd_code_in_the_cif(tmp_path: Path, index: int, code: str) -> None:
    row = _row()
    row["residue_names"][index] = code
    # Boltz uses the protein unknown token even for a modified nucleotide.
    row["residue_types"][index] = 20
    cif = _write(tmp_path, row)["output_raw"]
    assert code in {r[5] for r in _atom_lines(cif)}
    assert f"({code})" in cif


def test_cif_order_does_not_change_pdb_bytes(tmp_path: Path) -> None:
    row = _rank_row()
    for order in ("slot", "token"):
        _write(tmp_path / order, row, format=["cif", "pdb"], cif_atom_order=order)
    assert (tmp_path / "slot/req.pdb").read_bytes() == (tmp_path / "token/req.pdb").read_bytes()
    assert (tmp_path / "slot/req.cif").read_bytes() != (tmp_path / "token/req.cif").read_bytes()


@pytest.mark.parametrize(("names", "name"), [({}, "b_pde.npz"), (_RANKED_NAMES, "pde_req_model_1.npz")])
def test_check_all_artifact_paths_before_writing_any_candidate(
    tmp_path: Path, names: dict[str, object], name: str
) -> None:
    folder = tmp_path / "req"
    folder.mkdir()
    outside = tmp_path / "other.npz"
    (folder / name).symlink_to(outside)
    row = _row()
    row["__candidates__"] = [
        {"candidate_id": key, "payload": _row(), "metrics": {}, "provenance": {}} for key in ("a", "b")
    ]
    with pytest.raises(ValueError, match="escapes output directory"):
        _write(tmp_path, row, file_names=names, write_full_pde=True)
    assert not outside.exists()
    assert list(folder.iterdir()) == [folder / name]


def test_only_saved_matrices_are_omitted_from_inline_output(tmp_path: Path) -> None:
    source = _row()
    row = {**source, "__candidates__": [{"payload": source, "metrics": {"custom_metric": 2.5}}]}
    out = _write(
        tmp_path,
        row,
        confidence_fields=["ptm", "chains_ptm"],
        write_full_pae=True,
        write_confidence_summary=True,
        inline_pair_matrices=False,
        extras=True,
    )
    paths = json.loads(out["artifact_paths"])
    assert set(paths) == {"pae", "confidence"}
    assert json.loads(out["scores"])["pae"] is None
    assert json.loads(out["__extras__"])["pde"] == source["pde"].tolist()
    assert json.loads(Path(paths["confidence"]).read_text()) == {"ptm": 0.8, "chains_ptm": source["chains_ptm"]}
    assert (tmp_path / "req_scores.json").read_text() == out["scores"]
    assert source["pae"] is not None
