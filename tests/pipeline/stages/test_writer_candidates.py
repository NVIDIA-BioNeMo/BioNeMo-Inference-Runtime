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

"""The stock folding writer on a row that lists several kept candidates.

A program stage lists every candidate it kept in ``__candidates__`` and promotes the first payload to the top level
of the row. The writer writes each one, so these tests pin the layout on disk (a lone candidate keeps today's names,
several go under a directory of their request), what the flat row keeps for Arrow, and that each candidate's files are
the ones a lone write of the same payload produces.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest

from bionemo_ir.experimental.workflows.tasks.folding.stages.writer_stage import WriterUDF
from tests.common.test_utils.basic import files_under
from tests.common.test_utils.synthetic_folding_outputs import multi_polymer_folding, of3_mappings

_SUFFIXES = (".cif", ".pdb", "_scores.json")
_SEED_COLUMNS = {"random_seed": 5, "rng_mode": "keyed", "sampling_seed": 11}


def _writer(output_path: Path | None) -> WriterUDF:
    res_types, atom_types = of3_mappings()
    return WriterUDF(
        compute_by_rows=True,
        drop_keys=[],
        expected_input_keys=[],
        update_row=False,
        mappings={"res_type_mapping": res_types, "atom_type_mapping": atom_types},
        format=["cif", "pdb"],
        output_path=None if output_path is None else str(output_path),
    )


def _write(output_path: Path | None, row: dict[str, Any]) -> dict[str, Any]:
    """Return what the writer makes of ``row``."""
    return asyncio.run(_writer(output_path).udf_for_item(row))


def _write_in_a_stage(output_path: Path | None, row: dict[str, Any]) -> dict[str, Any]:
    """Return the row the stage outputs, with the columns it carries on from its input."""

    async def run() -> list[dict[str, Any]]:
        return [out async for out in _writer(output_path).udf_for_rows([row])]

    [out] = asyncio.run(run())
    return out


def _payload(ptm: float) -> dict[str, Any]:
    """A folding output that differs from another by its score, so each candidate has files of its own."""
    return {**multi_polymer_folding(), "ptm": ptm}


def _entry(candidate_id: str, ptm: float, **provenance: Any) -> dict[str, Any]:
    return {"candidate_id": candidate_id, "payload": _payload(ptm), "metrics": {"ptm": ptm}, "provenance": provenance}


def _row(*entries: dict[str, Any], record_id: str = "req", **columns: Any) -> dict[str, Any]:
    """The row a program stage hands the writer: the first payload on top, every kept candidate listed."""
    return {
        **entries[0]["payload"],
        "__candidates__": list(entries),
        "__record_id": record_id,
        "__idx_in_batch": 0,
        **columns,
    }


def _three() -> dict[str, Any]:
    return _row(
        _entry("req_2", 0.9, seed=5, rng_mode="keyed", sampling_seed=11, member=2),
        _entry("req_0", 0.6, seed=5, rng_mode="keyed", sampling_seed=12, member=0),
        _entry("req_1", 0.3, seed=5, rng_mode="keyed", sampling_seed=13, member=1),
    )


def test_one_kept_candidate_is_named_after_its_request_whatever_its_own_id(tmp_path: Path) -> None:
    result = _write(tmp_path, _row(_entry("req_2", 0.9, seed=5, member=2)))

    assert files_under(tmp_path) == sorted(f"req{suffix}" for suffix in _SUFFIXES)
    assert result["output_path"] == str(tmp_path / "req.cif") and "__candidates__" not in result


def test_a_row_that_lists_no_candidates_is_written_as_it_always_was(tmp_path: Path) -> None:
    result = _write(tmp_path, {**_payload(0.5), "__record_id": "req", "__idx_in_batch": 0})

    assert files_under(tmp_path) == sorted(f"req{suffix}" for suffix in _SUFFIXES)
    assert set(result) == {"output_path", "output_paths", "format", "output_raw", "scores", "__record_id"}


def test_each_of_several_kept_candidates_is_written_as_a_lone_write_of_its_payload_would(tmp_path: Path) -> None:
    row = _three()
    _write(tmp_path / "several", row)
    for entry in row["__candidates__"]:
        _write(tmp_path / "lone", {**entry["payload"], "__record_id": entry["candidate_id"], "__idx_in_batch": 0})

    assert files_under(tmp_path / "several") == sorted(
        f"req/req_{member}{suffix}" for member in range(3) for suffix in _SUFFIXES
    ), "a directory of the request, one file set per candidate"
    for entry in row["__candidates__"]:
        for suffix in _SUFFIXES:
            name = f"{entry['candidate_id']}{suffix}"
            assert (tmp_path / "several" / "req" / name).read_bytes() == (tmp_path / "lone" / name).read_bytes(), name


def test_the_row_of_several_keeps_the_first_candidates_columns_on_top(tmp_path: Path) -> None:
    row = _three()
    row.update({"time_taken": 2.5, "model_inference_time": 1.5})
    result = _write(tmp_path / "several", row)
    lone = _write(
        tmp_path / "lone", {**row["__candidates__"][0]["payload"], "__record_id": "req_2", "__idx_in_batch": 0}
    )

    first = json.loads(result["__candidates__"])[0]["payload"]
    assert {key: result[key] for key in first} == first
    assert result["output_path"] == str(tmp_path / "several" / "req" / "req_2.cif")
    assert result["scores"] == lone["scores"] and result["output_raw"] == lone["output_raw"]
    assert result["__record_id"] == "req" and result["time_taken"] == 2.5 and result["model_inference_time"] == 1.5


def test_the_candidate_list_of_a_row_is_a_json_string_with_each_candidates_columns(tmp_path: Path) -> None:
    result = _write(tmp_path, _three())

    assert isinstance(result["__candidates__"], str)
    entries = json.loads(result["__candidates__"])
    assert [entry["candidate_id"] for entry in entries] == ["req_2", "req_0", "req_1"], "best first, as listed"
    assert [entry["provenance"]["sampling_seed"] for entry in entries] == [11, 12, 13]
    for entry in entries:
        assert set(entry["payload"]) == {
            "output_path",
            "output_paths",
            "format",
            "output_raw",
            "scores",
            "__program_metrics__",
        }
        assert json.loads(entry["payload"]["output_paths"])["cif"] == entry["payload"]["output_path"]


def test_a_row_without_a_directory_still_lists_what_it_wrote() -> None:
    entries = json.loads(_write(None, _three())["__candidates__"])

    assert [entry["payload"]["output_path"] for entry in entries] == [None, None, None]
    assert all(entry["payload"]["output_raw"] for entry in entries), "the structure text is still returned"


def test_two_candidates_of_one_request_cannot_share_a_name(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="repeated one"):
        _write(tmp_path, _row(_entry("a", 0.9), _entry("a", 0.6)))
    assert files_under(tmp_path) == [], "nothing is written before the names are checked"


def test_a_candidate_id_cannot_place_a_file_outside_the_output_directory(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="escapes output directory"):
        _write(tmp_path / "out", _row(_entry("../../escape", 0.9), _entry("fine", 0.6)))
    assert not (tmp_path / "escape.cif").exists()

    with pytest.raises(ValueError, match="escapes output directory"):
        _write(tmp_path / "out", _row(_entry("ok", 0.9), _entry("../sibling", 0.6)))
    assert files_under(tmp_path) == [], "neither a sibling escape nor earlier candidates are written"


def test_one_kept_candidate_preserves_extra_provenance_without_touching_bare_rows(tmp_path: Path) -> None:
    row = _row(
        _entry("req_2", 0.9, seed=5, rng_mode="keyed", sampling_seed=11, member=2, **{"oracle.status": "failed"})
    )
    out = _write_in_a_stage(tmp_path / "one", row)
    assert json.loads(out["__provenance__"]) == {"member": 2, "oracle.status": "failed"}

    several = _write_in_a_stage(tmp_path / "several", {**_three(), **_SEED_COLUMNS})
    table = pa.table(_writer(None)._flatten_rows_to_output([out, several]))
    assert table.schema.field("__provenance__").type == pa.string()
    assert table.column("__provenance__").to_pylist()[1] is None


def test_the_stage_carries_the_considered_count_the_metrics_and_the_seed_columns_of_the_row(tmp_path: Path) -> None:
    columns = {**_SEED_COLUMNS, "__considered__": 3, "__program_metrics__": json.dumps({"ptm": 0.9})}
    for name, row in (("lone", _row(_entry("req", 0.9), **columns)), ("several", {**_three(), **columns})):
        out = _write_in_a_stage(tmp_path / name, row)
        assert {key: out[key] for key in columns} == columns, name
    bare = _write_in_a_stage(tmp_path / "bare", {**_payload(0.5), "__record_id": "req", "__idx_in_batch": 0})
    assert not {*_SEED_COLUMNS, "__program_metrics__"} & set(bare), "a row without them gets none"


def test_a_batch_of_rows_that_kept_one_and_several_is_one_arrow_table(tmp_path: Path) -> None:
    lone = _write_in_a_stage(tmp_path / "lone", _row(_entry("a", 0.9), record_id="one", **_SEED_COLUMNS))
    several = _write_in_a_stage(tmp_path / "several", {**_three(), **_SEED_COLUMNS})

    table = pa.table(_writer(None)._flatten_rows_to_output([lone, several]))
    assert table.schema.field("__candidates__").type == pa.string()
    assert table.column("__candidates__").to_pylist()[0] is None, "a lone row has no list"
    assert table.schema.field("random_seed").type == pa.int64()
    assert table.schema.field("rng_mode").type == pa.string()
