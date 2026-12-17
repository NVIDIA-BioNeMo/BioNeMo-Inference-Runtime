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
"""The annotated-structure reader and the realization of expandable segments, checked against the upstream arrays.

Three kinds of reference stand behind these tests. The ``*_realized_arrays.npz`` files hold the upstream ``AtomArray``
right after its realization step, so ``realize_segments`` is compared with them column by column and value by value. The
``*_input_arrays.npz`` files hold the array after the whole upstream pipeline; they differ from the realized ones only
by what later steps do, and one test states each difference. ``range_lengths.json`` holds the lengths upstream draws for a
range segment.
"""

from __future__ import annotations

import asyncio
import dataclasses
import gzip
import json
from pathlib import Path
from typing import Literal
from unittest.mock import Mock, call

import numpy as np
import pyarrow as pa
import pytest

from bionemo_ir.data.columns import NUMPY_STREAM_COLUMN, RANDOM_SEED_COLUMN
from bionemo_ir.data.parsers.annotated_structure import (
    MASKED,
    read_annotated_structure,
    realize_segments,
    unconditional_structure,
)
from bionemo_ir.data.schemas import AnnotatedStructure, DesignRequest
from bionemo_ir.experimental.workflows.tasks.design.stages.reader_stage import DesignReaderUDF
from tests.experimental.design.fixtures import DATA

# Typed fields of the structure and the upstream category that holds each.
_TYPED = ("chain_id", "res_id", "ins_code", "res_name", "atom_name", "element", "hetero", "occupancy", "b_factor")

# Frozen before the first comparison: every annotation column a realized structure holds is either compared with
# the upstream array of the same name (``_COMPARED``, with ``_RENAMED`` for the two names upstream spells differently),
# or is a column of the file that upstream drops at load or renumbers (``_FILE_ONLY``), checked by its own rule below.
_RENAMED = {"pdbx_formal_charge": "charge"}
_FILE_ONLY = frozenset({"auth_comp_id", "auth_asym_id", "auth_atom_id", "pdbx_PDB_model_num", "atom_array_index", "id"})
_RENUMBERED = frozenset({"auth_seq_id"})

# Columns that the realized structure of each input holds beyond the file-only ones, and that upstream also holds.
_UNCONDITIONAL_COMPARED = frozenset(
    {
        "label_alt_id",
        "label_entity_id",
        "pdbx_formal_charge",
        "annotation_expsegmin_1_residue",
        "annotation_expsegmax_1_residue",
        "condition_sequence_1_residue",
        "condition_index_1_residue",
        "annotation_src-component_1_atom",
        "annotation_src-component_1_residue",
        "condition_hbond_1_atom",
        "condition_index-group_1_token",
        "condition_coordinate_1_atom",
    }
)
_PARTIAL_COMPARED = frozenset(
    {
        "label_alt_id",
        "label_entity_id",
        "pdbx_formal_charge",
        "annotation_expsegmin_1_residue",
        "annotation_expsegmax_1_residue",
        "atomize",
        "condition_sequence_1_residue",
        "condition_index_1_residue",
        "annotation_src-coordinate-conditioned-region_1_atom",
        "annotation_src-component_1_residue",
        "annotation_src-index-group_1_atom",
        "is_unindexed_insertion",
        "condition_hbond_1_atom",
        "condition_index-group_1_token",
        "condition_CoordinateGroup_1_atom",
        "condition_coordinate_1_atom",
        "condition_InternalCoordinate_1_atom",
    }
)

# name, input file, columns compared, columns the file holds that upstream drops or renumbers.
_CASES = {
    "unconditional": ("unconditional_spec", _UNCONDITIONAL_COMPARED, _FILE_ONLY | _RENUMBERED),
    "unconditional_n37": ("unconditional_n37_spec", _UNCONDITIONAL_COMPARED, _FILE_ONLY | _RENUMBERED),
    "partial": ("partial_input", _PARTIAL_COMPARED, _FILE_ONLY | _RENUMBERED),
    # A plain mmCIF has no annotation columns, so the realized structure holds only what the file does.
    "partial_all20": (
        "partial_all20_input",
        frozenset({"label_alt_id", "label_entity_id", "pdbx_formal_charge", "annotation_src-component_1_residue"}),
        (_FILE_ONLY - {"atom_array_index"}) | _RENUMBERED,
    ),
}


def _equal(actual: np.ndarray, expected: np.ndarray) -> bool:
    """Whether two arrays have one shape and the same values, NaN equal to NaN."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape:
        return False
    if actual.dtype.kind == "f" or expected.dtype.kind == "f":
        return bool(np.array_equal(actual.astype(np.float64), expected.astype(np.float64), equal_nan=True))
    return bool(np.array_equal(actual, expected))


def _read(name: str) -> AnnotatedStructure:
    return read_annotated_structure(DATA / f"{name}.cif.zst")


def _plain_text(name: str) -> str:
    with pa.input_stream(pa.py_buffer((DATA / f"{name}.cif.zst").read_bytes()), compression="zstd") as stream:
        return stream.read().decode()


# --------------------------------------------------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------------------------------------------------


def test_the_benchmark_spec_reads_as_one_segment_atom() -> None:
    structure = _read("unconditional_spec")
    assert structure.n_atoms == 1
    assert structure.chain_id.tolist() == ["A"]
    assert structure.res_id.tolist() == [1]
    assert structure.res_name.tolist() == ["100-100"]
    assert structure.atom_name.tolist() == ["UNK"]
    assert structure.element.tolist() == ["X"]
    assert structure.hetero.tolist() == [True]
    assert structure.ins_code.tolist() == [""]
    assert structure.occupancy.tolist() == [0.0]
    assert np.isnan(structure.b_factor).all() and np.isnan(structure.coord).all()
    assert structure.coord.dtype == np.float32 and structure.coord.shape == (1, 3)
    assert structure.source.endswith("unconditional_spec.cif.zst")


def test_values_are_typed_the_way_the_file_states_them() -> None:
    """A column of True and False is bool, integers int64, numbers float64, and the rest text with . and ? as written."""
    annotations = _read("unconditional_spec").annotations
    assert annotations["condition_index_1_residue"].dtype == bool
    assert annotations["annotation_expsegmin_1_residue"].dtype == np.int64
    assert annotations["annotation_expsegmin_1_residue"].tolist() == [100]
    assert annotations["condition_sequence_1_residue"].tolist() == [MASKED]
    # A column whose every entry is ``.`` keeps the marker, as the standard annotation reads it.
    assert annotations["annotation_src-component_1_atom"].tolist() == ["."]
    assert annotations["label_alt_id"].tolist() == ["."]
    # ``?`` in the formal-charge column means no charge.
    assert annotations["pdbx_formal_charge"].dtype == np.int64
    assert annotations["pdbx_formal_charge"].tolist() == [0]


def test_a_multi_component_category_lands_in_annotations_as_an_array() -> None:
    spec = _read("unconditional_spec")
    assert "condition_coordinate_1_atom" not in spec.categories
    assert spec.annotations["condition_coordinate_1_atom"].shape == (1, 3)
    assert np.isnan(spec.annotations["condition_coordinate_1_atom"]).all()
    partial = _read("partial_input")
    for name in ("condition_coordinate_1_atom", "condition_InternalCoordinate_1_atom"):
        assert partial.annotations[name].shape == (848, 3)
        assert partial.annotations[name].dtype == np.float64
        assert name not in partial.categories


def test_other_categories_keep_their_text_without_the_underscore() -> None:
    partial = _read("partial_input")
    assert "atom_site" not in partial.categories
    assert set(partial.categories) == {
        "entry",
        "entity",
        "entity_poly",
        "entity_poly_seq",
        "chem_comp",
        "chem_comp_bond",
        "chem_comp_atom",
    }
    poly = partial.categories["entity_poly"]
    # Quotes and the delimiters of a text field are removed; the line break inside the field stays.
    assert poly["pdbx_seq_one_letter_code"][0].startswith("LEEEVEELEEE")
    assert "\n" in poly["pdbx_seq_one_letter_code"][0]
    assert poly["pdbx_target_identifier"] == ["?"]
    assert partial.categories["entity"]["pdbx_description"] == ["."]
    assert partial.categories["chem_comp"]["type"][0] == "L-PEPTIDE LINKING"
    assert len(partial.categories["entity_poly_seq"]["mon_id"]) == 100
    assert len(partial.categories["chem_comp_atom"]["atom_id"]) == len(partial.categories["chem_comp_atom"]["comp_id"])


def test_the_reader_reproduces_every_upstream_array_of_the_partial_input() -> None:
    """Each typed field and column of the file equals the array upstream holds right after parsing and realizing it."""
    structure = _read("partial_input")
    upstream = np.load(DATA / "partial_realized_arrays.npz")
    for field in _TYPED:
        assert _equal(getattr(structure, field), upstream[f"ann/{field}"]), field
    assert _equal(structure.coord, upstream["coord"])
    # The reader leaves the source labels as the file states them; upstream relabels them before it realizes.
    reread = realize_segments(structure)
    for name in sorted(_PARTIAL_COMPARED):
        assert _equal(reread.annotations[name], upstream[f"ann/{_RENAMED.get(name, name)}"]), name


@pytest.mark.parametrize("form", ["path", "plain path", "gzip path", "text", "bytes", "gzip bytes", "zstd bytes"])
def test_every_source_form_reads_the_same_structure(form: str, tmp_path: Path) -> None:
    expected = _read("partial_input")
    text = _plain_text("partial_input")
    zst_bytes = (DATA / "partial_input.cif.zst").read_bytes()
    plain = tmp_path / "in.cif"
    plain.write_text(text)
    compressed = tmp_path / "in.cif.gz"
    compressed.write_bytes(gzip.compress(text.encode()))
    sources = {
        "path": DATA / "partial_input.cif.zst",
        "plain path": plain,
        "gzip path": compressed,
        "text": text,
        "bytes": text.encode(),
        "gzip bytes": gzip.compress(text.encode()),
        "zstd bytes": zst_bytes,
    }
    structure = read_annotated_structure(sources[form])
    for field in _TYPED:
        assert _equal(getattr(structure, field), getattr(expected, field)), field
    assert _equal(structure.coord, expected.coord)
    assert structure.annotations.keys() == expected.annotations.keys()
    assert all(_equal(value, expected.annotations[name]) for name, value in structure.annotations.items())
    assert structure.categories == expected.categories


def test_a_path_in_a_string_is_read_as_a_path() -> None:
    structure = read_annotated_structure(str(DATA / "unconditional_spec.cif.zst"))
    assert structure.n_atoms == 1


_TYPING_CIF = """\
data_typing
loop_
_atom_site.group_PDB
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.pdbx_formal_charge
_atom_site.flag
_atom_site.count
_atom_site.score
_atom_site.gappy_score
_atom_site.label_text
_atom_site.quoted_number
_atom_site.only_markers
_atom_site.count_with_marker
ATOM C CA ALA A 1 0.0 1.5 -2.25 1.0 ? +1 True 3 1e-2 ? hello '12' . 7
ATOM N N ALA A 1 1 2 3 0.5 33.1 ? False -4 nan 1.5 "two words" '3' ? ?
"""


def test_the_value_typing_rules_on_a_small_file() -> None:
    structure = read_annotated_structure(_TYPING_CIF)
    a = structure.annotations
    assert a["flag"].dtype == bool and a["flag"].tolist() == [True, False]
    assert a["count"].dtype == np.int64 and a["count"].tolist() == [3, -4]
    assert a["score"].dtype == np.float64 and a["score"][0] == 0.01 and np.isnan(a["score"][1])
    assert a["gappy_score"].dtype == np.float64 and np.isnan(a["gappy_score"][0]) and a["gappy_score"][1] == 1.5
    assert a["label_text"].tolist() == ["hello", "two words"]
    # A quoted token is text even when it looks like a number.
    assert a["quoted_number"].tolist() == ["12", "3"]
    assert a["only_markers"].tolist() == [".", "?"]
    # An integer column with a marker has no integer for the marker, so it reads as float.
    assert (
        a["count_with_marker"].dtype == np.float64
        and a["count_with_marker"][0] == 7
        and np.isnan(a["count_with_marker"][1])
    )
    assert a["pdbx_formal_charge"].dtype == np.int64 and a["pdbx_formal_charge"].tolist() == [1, 0]
    # No ``pdbx_PDB_ins_code`` column: empty codes. No ``group_PDB`` hetero flag beyond the record name.
    assert structure.ins_code.tolist() == ["", ""]
    assert structure.hetero.tolist() == [False, False]
    assert structure.occupancy.tolist() == [1.0, 0.5]
    assert structure.b_factor[1] == 33.1
    assert structure.coord.tolist() == [[0.0, 1.5, -2.25], [1.0, 2.0, 3.0]]
    assert structure.source == "<text>"


def test_missing_label_columns_fall_back_to_the_author_columns() -> None:
    text = """\
data_author
loop_
_atom_site.type_symbol
_atom_site.auth_atom_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
C CA GLY B 17 1 2 3
"""
    structure = read_annotated_structure(text)
    assert structure.chain_id.tolist() == ["B"] and structure.res_id.tolist() == [17]
    assert structure.res_name.tolist() == ["GLY"] and structure.atom_name.tolist() == ["CA"]
    # A column that supplied a typed field is not repeated in the annotations.
    assert not any(name.startswith("auth_") for name in structure.annotations)
    assert structure.occupancy.tolist() == [1.0] and np.isnan(structure.b_factor).all()


def test_a_category_that_is_not_a_per_atom_annotation_stays_a_category() -> None:
    text = (
        _TYPING_CIF
        + "loop_\n_condition_distance_2_atom.idx0\n_condition_distance_2_atom.idx1\n_condition_distance_2_atom.val0\n0 1 4.5\n"
    )
    structure = read_annotated_structure(text)
    assert structure.categories["condition_distance_2_atom"] == {"idx0": ["0"], "idx1": ["1"], "val0": ["4.5"]}
    assert "condition_distance_2_atom" not in structure.annotations


def test_a_multi_component_category_that_covers_some_atoms_fills_the_rest_with_nan() -> None:
    text = (
        _TYPING_CIF
        + "loop_\n_condition_coordinate_1_atom.idx0\n_condition_coordinate_1_atom.val0\n_condition_coordinate_1_atom.val1\n1 7.0 8.0\n"
    )
    array = read_annotated_structure(text).annotations["condition_coordinate_1_atom"]
    assert array.shape == (2, 2) and np.isnan(array[0]).all() and array[1].tolist() == [7.0, 8.0]


@pytest.mark.parametrize(
    "category",
    [
        "condition_coordinate_1_atom",
        "condition_InternalCoordinate_1_atom",
        "condition_ChainCentroid_1_chain",
        "condition_ChainCentroid_1_atom",
    ],
)
def test_sparse_coordinate_columns_accept_integer_tokens(category: str) -> None:
    """An integer spelling still leaves unlisted rows with floating-point NaNs."""
    columns = "".join(f"_{category}.{field}\n" for field in ("idx0", "val0", "val1", "val2"))
    text = _TYPING_CIF + f"loop_\n{columns}0 0 0 0\n"
    coords = read_annotated_structure(text).annotations[category]
    np.testing.assert_equal(coords, [[0.0] * 3, [np.nan] * 3])


def _sparse(category: str, rows: str) -> np.ndarray:
    """Read the one-atom-of-two category ``category`` that lists ``rows`` of ``idx0 val0`` and return its column."""
    text = _TYPING_CIF + f"loop_\n_{category}.idx0\n_{category}.val0\n{rows}"
    return read_annotated_structure(text).annotations[category]


@pytest.mark.parametrize(
    ("category", "listed", "expected"),
    [
        ("condition_rasa-binned_1_atom", "1 2\n", [0, 2]),
        ("condition_secondary-structure_1_residue", "0 3\n", [3, 0]),
        ("annotation_src-index-group_1_atom", "0 4\n", [4, -1]),
        ("condition_CoordinateGroup_1_atom", "1 0\n", [-1, 0]),
        ("atomize", "1 True\n", [False, True]),
        ("is_unindexed_insertion", "0 True\n", [True, False]),
        ("condition_hotspot_1_atom", "1 True\n", [False, True]),
        ("condition_n-terminus_1_residue", "0 False\n", [False, True]),
        ("mask_sequence_1_residue", "0 True\n", [True, False]),
    ],
)
def test_a_sparse_category_of_integers_or_booleans_fills_the_rest_with_the_default_of_its_annotation(
    category: str, listed: str, expected: list[int | bool]
) -> None:
    column = _sparse(category, listed)
    assert column.shape == (2,)
    assert column.tolist() == expected


@pytest.mark.parametrize("category", ["atomize", "is_unindexed_insertion", "mask_sequence_1_residue"])
def test_a_boolean_category_marks_an_atom_only_with_the_word_true(category: str) -> None:
    """Upstream compares the text of a value with ``True``, so a ``1`` marks nothing, and the inputs are served so."""
    assert _sparse(category, "0 1\n").tolist() == [False, False]
    assert _sparse(category, "0 True\n1 False\n").tolist() == [True, False]


def test_a_category_of_one_value_column_is_one_value_per_atom_and_of_several_is_a_matrix() -> None:
    assert _sparse("condition_rasa-binned_1_atom", "0 2\n1 3\n").shape == (2,)
    text = _TYPING_CIF + "loop_\n_cc.idx0\n_cc.val0\n_cc.val1\n0 1.5 2.5\n"
    assert read_annotated_structure(text).annotations["cc"].shape == (2, 2)


def test_a_sparse_integer_category_without_a_known_default_raises() -> None:
    with pytest.raises(ValueError, match="_condition_unheard_1_atom covers 1 of 2 atoms and is not a float column"):
        _sparse("condition_unheard_1_atom", "0 1\n")


@pytest.mark.parametrize(
    ("tail", "message"),
    [
        ("loop_\n_cc.idx0\n_cc.val0\n0 1\n0 2\n", "distinct atom indices"),
        ("loop_\n_cc.idx0\n_cc.val0\n5 1\n", "distinct atom indices"),
        ("loop_\n_cc.idx0\n_cc.val0\n_cc.val2\n0 1 2\n", "in order"),
        ("loop_\n_cc.idx0\n_cc.val0\n1 abc\n", "not a float column"),
    ],
)
def test_a_malformed_multi_component_category_raises(tail: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        read_annotated_structure(_TYPING_CIF + tail)


def _table(**columns: list[str]) -> str:
    """Return a one-loop mmCIF whose ``_atom_site`` columns are the given ones, one row per entry."""
    header = "\n".join(f"_atom_site.{name}" for name in columns)
    rows = "\n".join(" ".join(row) for row in zip(*columns.values(), strict=True))
    return f"data_t\nloop_\n{header}\n{rows}\n"


_ATOM = {
    "type_symbol": ["C"],
    "label_atom_id": ["CA"],
    "label_comp_id": ["ALA"],
    "label_asym_id": ["A"],
    "label_seq_id": ["1"],
    "Cartn_x": ["0.0"],
    "Cartn_y": ["0.0"],
    "Cartn_z": ["0.0"],
}


def _atom(**changes: list[str]) -> str:
    return _table(**{**_ATOM, **changes})


def _atom_without(name: str) -> str:
    return _table(**{key: value for key, value in _ATOM.items() if key != name})


@pytest.mark.parametrize(
    ("text", "error", "message"),
    [
        ("data_x\n_cell.length_a 1.0\n", ValueError, "no _atom_site atoms"),
        ("data_x\n_a.b 1\ndata_y\n_a.b 2\n", ValueError, "one data block"),
        ("data_x\n_a.b 'unterminated\n", ValueError, "not a valid mmCIF"),
        (_atom(Cartn_z=["abc"]), ValueError, "Cartn_z.*not a number"),
        (_atom(label_seq_id=["one"]), ValueError, "residue numbers must be integers"),
        (_atom(pdbx_formal_charge=["x"]), ValueError, "pdbx_formal_charge"),
        (_atom_without("Cartn_y"), ValueError, "Cartn_y is missing"),
        (_atom_without("type_symbol"), ValueError, "type_symbol is missing"),
        (_atom_without("label_atom_id"), ValueError, "label_atom_id or _atom_site.auth_atom_id is missing"),
        (
            _table(**{key: value * 2 for key, value in _ATOM.items()}, pdbx_PDB_model_num=["1", "2"]),
            NotImplementedError,
            "2 models",
        ),
    ],
)
def test_malformed_files_raise_with_a_reason(text: str, error: type[Exception], message: str) -> None:
    with pytest.raises(error, match=message):
        read_annotated_structure(text)


def test_a_single_model_file_with_a_model_number_reads() -> None:
    assert read_annotated_structure(_atom(pdbx_PDB_model_num=["1"])).annotations["pdbx_PDB_model_num"].tolist() == [1]


def test_an_atom_without_a_label_sequence_number_takes_the_author_number() -> None:
    """A water has no ``label_seq_id``, so a file with one reads and the featurizer rejects the residue."""
    text = _atom(
        group_PDB=["ATOM", "HETATM"],
        type_symbol=["C", "O"],
        label_atom_id=["CA", "O"],
        label_comp_id=["ALA", "HOH"],
        label_asym_id=["A", "A"],
        label_seq_id=["1", "."],
        auth_seq_id=["10", "301"],
        Cartn_x=["0.0", "1.0"],
        Cartn_y=["0.0", "1.0"],
        Cartn_z=["0.0", "1.0"],
    )
    structure = read_annotated_structure(text)
    assert structure.res_id.tolist() == [1, 301]
    assert structure.hetero.tolist() == [False, True]
    assert structure.annotations["auth_seq_id"].tolist() == [10, 301]
    with pytest.raises(ValueError, match="residue numbers must be integers"):
        read_annotated_structure(_atom(label_seq_id=["."]))


def test_a_missing_file_and_a_binary_cif_raise(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_annotated_structure(tmp_path / "absent.cif")
    with pytest.raises(ValueError, match="binary CIF"):
        read_annotated_structure(tmp_path / "x.bcif")


# --------------------------------------------------------------------------------------------------------------------
# The structure a request for N residues stands for
# --------------------------------------------------------------------------------------------------------------------


def _same_structure(left: AnnotatedStructure, right: AnnotatedStructure, *, categories: set[str]) -> None:
    for field in _TYPED:
        assert _equal(getattr(left, field), getattr(right, field)), field
    assert _equal(left.coord, right.coord)
    assert left.annotations.keys() == right.annotations.keys()
    for name in left.annotations:
        assert _equal(left.annotations[name], right.annotations[name]), name
    assert {name: left.categories[name] for name in categories} == {name: right.categories[name] for name in categories}


def test_the_request_for_a_length_is_the_benchmark_spec_of_that_length() -> None:
    spec = _read("unconditional_spec")
    built = unconditional_structure(100)
    # The file also names itself (``entry``: id, author, date, time) and carries one category of benchmark bookkeeping.
    # Neither describes the structure, so a request has neither.
    only_in_file = set(spec.categories) - set(built.categories)
    assert "entry" in only_in_file and len(only_in_file) == 2
    (bookkeeping,) = only_in_file - {"entry"}
    assert spec.categories[bookkeeping] == {"sampled_contig": ["100-100"]}
    assert set(built.categories) == {"entity", "entity_poly", "entity_poly_seq", "chem_comp", "chem_comp_atom"}
    _same_structure(spec, built, categories=set(built.categories))


@pytest.mark.parametrize("length", [1, 37, 300])
def test_the_request_for_another_length_changes_only_the_length(length: int) -> None:
    built = unconditional_structure(length)
    assert built.res_name.tolist() == [f"{length}-{length}"]
    assert built.annotations["annotation_expsegmin_1_residue"].tolist() == [length]
    assert built.annotations["annotation_expsegmax_1_residue"].tolist() == [length]
    assert built.categories["entity_poly_seq"]["mon_id"] == [f"{length}-{length}"]
    assert built.categories["chem_comp"]["id"] == [f"{length}-{length}"]
    assert realize_segments(built).n_atoms == length


def test_the_request_for_37_residues_is_the_spec_file_of_37_residues() -> None:
    _same_structure(
        _read("unconditional_n37_spec"),
        unconditional_structure(37),
        categories=set(unconditional_structure(37).categories),
    )


def test_a_request_for_no_residue_raises() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        unconditional_structure(0)


# --------------------------------------------------------------------------------------------------------------------
# Realization
# --------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("case", list(_CASES))
def test_realization_equals_the_upstream_realized_array(case: str) -> None:
    """Every typed field and every claimed column equals the upstream array right after its realization step."""
    name, compared, file_only = _CASES[case]
    realized = realize_segments(_read(name))
    upstream = np.load(DATA / f"{case}_realized_arrays.npz")
    # Upstream blanks every insertion code while it loads a file; the structure keeps what the file states.
    typed = [field for field in _TYPED if field != "ins_code"]
    for field in typed:
        assert _equal(getattr(realized, field), upstream[f"ann/{field}"]), field
    assert (upstream["ann/ins_code"] == "").all()
    assert (realized.ins_code == "").all() == (case != "partial_all20")
    # Placeholder coordinates are NaN right after realization, and a real atom keeps its file coordinate.
    assert _equal(realized.coord, upstream["coord"])
    assert set(realized.annotations) == compared | file_only
    for column in sorted(compared):
        assert _equal(realized.annotations[column], upstream[f"ann/{_RENAMED.get(column, column)}"]), column


@pytest.mark.parametrize("case", ["unconditional", "partial"])
def test_realization_equals_the_final_upstream_array_but_for_what_later_steps_do(case: str) -> None:
    """The array after the whole upstream pipeline differs from the realized one in the coordinates of placeholders.

    ``FeaturizeExpandedSegments`` sets them to zero. Every other claimed column, and every typed field, is unchanged.
    """
    name, compared, _ = _CASES[case]
    realized = realize_segments(_read(name))
    final = np.load(DATA / f"{case}_input_arrays.npz")
    for field in _TYPED:
        assert _equal(getattr(realized, field), final[f"ann/{field}"]), field
    expanded = realized.annotations["annotation_expsegmin_1_residue"] != -1
    assert _equal(np.where(expanded[:, None], 0.0, realized.coord), final["coord"])
    for column in sorted(compared):
        assert _equal(realized.annotations[column], final[f"ann/{_RENAMED.get(column, column)}"]), column


@pytest.mark.parametrize("case", ["unconditional", "unconditional_n37"])
def test_a_placeholder_follows_the_rules_the_docstring_states(case: str) -> None:
    name, _, _ = _CASES[case]
    spec = _read(name)
    n = int(spec.annotations["annotation_expsegmax_1_residue"][0])
    realized = realize_segments(spec)
    assert realized.n_atoms == n
    assert realized.res_name.tolist() == [MASKED] * n and realized.element.tolist() == ["X"] * n
    assert realized.res_id.tolist() == list(range(1, n + 1))
    assert realized.atom_name.tolist() == ["UNK"] * n and np.isnan(realized.coord).all()
    # Columns that count with the atoms.
    assert realized.annotations["id"].tolist() == list(range(1, n + 1))
    assert realized.annotations["atom_array_index"].tolist() == list(range(n))
    assert realized.annotations["auth_seq_id"].tolist() == list(range(1, n + 1))
    assert (realized.annotations["annotation_src-component_1_residue"] == f"{n}-{n}").all()
    assert (realized.annotations["annotation_src-component_1_atom"] == f"{n}-{n}").all()
    # The categories that list the segment as a residue no longer describe the structure. The chemistry of a
    # component, which is what a ligand's atoms, bonds and component type come from, stays.
    assert set(realized.categories) == {
        "entry",
        "entity",
        *(set(spec.categories) - {"entry", "entity", "entity_poly", "entity_poly_seq"}),
    }
    assert set(spec.categories) & {"chem_comp", "chem_comp_atom", "chem_comp_bond"} <= set(realized.categories)


def test_a_structure_without_a_segment_comes_back_with_its_source_labels_only() -> None:
    structure = _read("partial_input")
    realized = realize_segments(structure)
    changed = {
        name for name in structure.annotations if not _equal(structure.annotations[name], realized.annotations[name])
    }
    assert changed == {"annotation_src-component_1_residue"}
    assert realized.annotations["annotation_src-component_1_residue"][:10].tolist() == ["A1"] * 8 + ["A2"] * 2
    assert realized.categories == structure.categories
    assert _equal(realized.coord, structure.coord) and _equal(realized.res_id, structure.res_id)
    # The input is not modified.
    assert structure.annotations["annotation_src-component_1_residue"][0] == "100-100"


def test_a_fixed_length_draws_nothing() -> None:
    rng = np.random.default_rng(3)
    before = rng.bit_generator.state
    assert realize_segments(unconditional_structure(25), rng).n_atoms == 25
    assert rng.bit_generator.state == before


def test_a_range_draws_the_length_upstream_draws_from_the_same_generator() -> None:
    """Upstream draws ``rng.integers(min, max + 1)`` and realization takes it from an explicit generator.

    Six seeds, from ``range_lengths.json`` that the upstream realization produced for a ``50-150`` segment.
    """
    reference = json.loads((DATA / "range_lengths.json").read_text())
    spec = read_annotated_structure(
        _plain_text("unconditional_spec")
        .replace("100-100", "50-150")
        .replace("expsegmin_1_residue    100", "expsegmin_1_residue    50")
        .replace("expsegmax_1_residue    100", "expsegmax_1_residue    150")
    )
    assert spec.res_name.tolist() == ["50-150"]
    for seed, length in reference["explicit_generator"].items():
        assert realize_segments(spec, np.random.default_rng(int(seed))).n_atoms == length, seed
    # With no generator, upstream seeds one from the legacy global stream: ``np.random.seed(s)``, then
    # ``default_rng(np.random.randint(0, 2**32))``. The same value from a ``RandomState`` gives the same generator.
    for seed, length in reference["legacy_global_seed"].items():
        rng = np.random.default_rng(np.random.RandomState(int(seed)).randint(0, 2**32))
        assert realize_segments(spec, rng).n_atoms == length, seed
    segment_atoms = realize_segments(spec, np.random.default_rng(0))
    assert segment_atoms.res_name.tolist() == [MASKED] * len(segment_atoms.res_name)
    assert (segment_atoms.annotations["annotation_src-component_1_residue"] == "50-150").all()


def test_a_range_without_a_generator_raises() -> None:
    structure = read_annotated_structure(
        _plain_text("unconditional_spec")
        .replace("100-100", "50-150")
        .replace("expsegmin_1_residue    100", "expsegmin_1_residue    50")
        .replace("expsegmax_1_residue    100", "expsegmax_1_residue    150")
    )
    with pytest.raises(ValueError, match="pass a numpy.random.Generator"):
        realize_segments(structure)


def _with_segment(low: int, high: int) -> AnnotatedStructure:
    structure = unconditional_structure(10)
    annotations = {**structure.annotations}
    annotations["annotation_expsegmin_1_residue"] = np.array([low])
    annotations["annotation_expsegmax_1_residue"] = np.array([high])
    return dataclasses.replace(structure, annotations=annotations)


@pytest.mark.parametrize(("low", "high"), [(7, 3), (5, 0)])
def test_a_reversed_segment_raises(low: int, high: int) -> None:
    with pytest.raises(ValueError, match="0 <= min <= max"):
        realize_segments(_with_segment(low, high), np.random.default_rng(0))


def test_a_segment_of_no_residue_leaves_the_structure() -> None:
    """A segment can stand for no residue at all, and upstream then drops its atom and renumbers the chain.

    The ``motif_indexed`` inputs ask for this with a ``0-38`` segment. Upstream's ``RealizeExpandableSegments`` on
    ``motif_scaffolding/motif_indexed/7MRX_AA_60.cif.zst`` with ``numpy.random.default_rng(27)``, whose first segment
    draws zero, gives the 206 atoms this rule gives, every typed field equal. The structure below pins the rule on a
    fixture of this directory: both ``10-10`` segments of the motif input are set to ``0-0``, so both go.
    """
    structure = _read("motif_internal_coords_1qjg")
    annotations = {**structure.annotations}
    emptied = structure.annotations["annotation_expsegmin_1_residue"] == 10
    for column in ("annotation_expsegmin_1_residue", "annotation_expsegmax_1_residue"):
        annotations[column] = np.where(emptied, 0, structure.annotations[column])
    realized = realize_segments(dataclasses.replace(structure, annotations=annotations))
    runs = [("ASN", 8), (MASKED, 15), ("TYR", 12), (MASKED, 15), ("ASP", 8)]
    assert realized.n_atoms == 58
    assert realized.res_name.tolist() == [name for name, atoms in runs for _ in range(atoms)]
    # The chain starts at the number the first, now absent, segment held, and stays consecutive.
    assert realized.res_id.tolist() == [0] * 8 + list(range(1, 16)) + [16] * 12 + list(range(17, 32)) + [32] * 8


def test_several_segments_beside_explicit_residues_realize_as_upstream_numbers_them() -> None:
    """Four segments between three motif residues of one chain, the layout upstream realizes for this input.

    ``motif_internal_coords_1qjg.cif.zst`` is the benchmark input of ``motif_indexed_internal_coords/1QJG_AA``
    (``PROVENANCE.md``, section "Conditioned inputs"), whose segment lengths are pinned. The residue numbers and source
    labels below are the ones upstream's ``RealizeExpandableSegments`` writes for it: each segment takes its own number
    and the numbers above it, and the motif residues after it move up by the same amount.
    """
    realized = realize_segments(_read("motif_internal_coords_1qjg"))
    runs = [("<M>", 10, "10-10"), ("ASN", 8, "A1"), ("<M>", 15, "15-15"), ("TYR", 12, "A3")]
    runs += [("<M>", 15, "15-15"), ("ASP", 8, "A5"), ("<M>", 10, "10-10")]
    assert realized.n_atoms == sum(atoms for _, atoms, _ in runs) == 78
    assert realized.res_name.tolist() == [name for name, atoms, _ in runs for _ in range(atoms)]
    assert realized.annotations["annotation_src-component_1_residue"].tolist() == [
        label for _, atoms, label in runs for _ in range(atoms)
    ]
    # Residue numbers: one per placeholder, one per motif residue, consecutive from the first segment's own number 0.
    expected_res_id: list[int] = []
    number = 0
    for name, atoms, _ in runs:
        if name == MASKED:  # one atom per placeholder residue
            expected_res_id += list(range(number, number + atoms))
            number += atoms
        else:  # one residue of several atoms
            expected_res_id += [number] * atoms
            number += 1
    assert realized.res_id.tolist() == expected_res_id
    # A placeholder is the unknown element with no coordinate; the motif residues keep theirs.
    placeholder = realized.res_name == MASKED
    assert (realized.element[placeholder] == "X").all() and np.isnan(realized.coord[placeholder]).all()
    assert np.isfinite(realized.coord[~placeholder]).all()
    # The columns that count with the atoms stay distinct, and no explicit atom loses the identifier the file gave it.
    assert realized.annotations["atom_array_index"].tolist() == list(range(78))
    assert len(set(realized.annotations["id"].tolist())) == 78
    original = _read("motif_internal_coords_1qjg")
    explicit = original.annotations["annotation_expsegmin_1_residue"] == -1
    assert realized.annotations["id"][~placeholder].tolist() == original.annotations["id"][explicit].tolist()


def test_a_segment_of_one_chain_does_not_renumber_another_chain() -> None:
    """``ppi_bb_only_trka`` is a 50-residue binder segment on chain A beside a real 101-residue chain B."""
    realized = realize_segments(_read("ppi_bb_only_trka"))
    binder, target = realized.chain_id == "A", realized.chain_id == "B"
    assert realized.res_id[binder].tolist() == list(range(1, 51))
    assert (realized.res_name[binder] == MASKED).all()
    # Chain B follows chain A in the file and keeps the residue numbers the file states.
    assert realized.res_id[target].tolist() == _read("ppi_bb_only_trka").res_id[1:].tolist()


def test_a_segment_that_is_not_a_residue_of_its_own_raises() -> None:
    """A segment stands for a whole residue, so it cannot share one with explicit atoms."""
    residue = _read("partial_input")
    annotations = {**residue.annotations}
    low = np.full(residue.n_atoms, -1, dtype=np.int64)
    low[0] = 5
    annotations["annotation_expsegmin_1_residue"] = low
    annotations["annotation_expsegmax_1_residue"] = low.copy()
    with pytest.raises(ValueError, match="one atom standing alone as its residue"):
        realize_segments(dataclasses.replace(residue, annotations=annotations))


def test_unpaired_or_non_integer_segment_columns_raise() -> None:
    structure = unconditional_structure(10)
    only_min = {
        name: value for name, value in structure.annotations.items() if name != "annotation_expsegmax_1_residue"
    }
    with pytest.raises(ValueError, match="must come together"):
        realize_segments(dataclasses.replace(structure, annotations=only_min))
    floats = {**structure.annotations, "annotation_expsegmin_1_residue": np.array([10.0])}
    with pytest.raises(ValueError, match="integer columns"):
        realize_segments(dataclasses.replace(structure, annotations=floats))
    disagreeing = {**structure.annotations, "annotation_expsegmax_1_residue": np.array([-1])}
    with pytest.raises(ValueError, match="same atoms"):
        realize_segments(dataclasses.replace(structure, annotations=disagreeing))


_LEGACY_CIF = """\
data_legacy
loop_
_atom_site.group_PDB
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.mask_coordinate_1_atom
_atom_site.mask_sequence_1_residue
_atom_site.mask_index_1_residue
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
ATOM C CA ALA A 1 True True True 1.0 2.0 3.0
ATOM C CA GLY A 2 False False False 4.0 5.0 6.0
"""


def test_the_legacy_mask_columns_state_their_conditions() -> None:
    annotations = read_annotated_structure(_LEGACY_CIF).annotations

    assert annotations["condition_sequence_1_residue"].tolist() == ["ALA", MASKED]
    assert annotations["condition_index_1_residue"].tolist() == [True, False]
    coordinate = annotations["condition_coordinate_1_atom"]
    assert coordinate[0].tolist() == [1.0, 2.0, 3.0] and np.isnan(coordinate[1]).all()


def test_legacy_coordinate_targets_have_the_same_precision_as_the_atoms() -> None:
    structure = read_annotated_structure(_LEGACY_CIF.replace("1.0 2.0 3.0", "1.234 2.345 3.456"))
    np.testing.assert_array_equal(structure.annotations["condition_coordinate_1_atom"][0], structure.coord[0])


def test_a_legacy_mask_that_applies_to_no_atom_states_nothing() -> None:
    text = _LEGACY_CIF.replace("True True True 1.0", "False False True 1.0")

    annotations = read_annotated_structure(text).annotations

    assert "condition_coordinate_1_atom" not in annotations
    assert "condition_sequence_1_residue" not in annotations
    assert "condition_index_1_residue" in annotations


def test_a_fully_indexed_legacy_input_preserves_the_explicit_condition() -> None:
    """An all-true index mask still supplies an output column in the upstream export."""
    text = _LEGACY_CIF.replace("False False False 4.0", "False False True 4.0")
    annotations = read_annotated_structure(text).annotations
    assert annotations["condition_index_1_residue"].tolist() == [True, True]


def test_a_condition_stated_under_its_new_name_is_not_replaced() -> None:
    text = _LEGACY_CIF.replace(
        "_atom_site.mask_sequence_1_residue",
        "_atom_site.mask_sequence_1_residue\n_atom_site.condition_sequence_1_residue",
    )
    text = text.replace("A 1 True True True", "A 1 True False ALA True").replace(
        "A 2 False False False", "A 2 False True <M> False"
    )

    annotations = read_annotated_structure(text).annotations

    assert annotations["condition_sequence_1_residue"].tolist() == ["ALA", "<M>"]


def _segments(*bounds: tuple[int, int]) -> AnnotatedStructure:
    rows = "".join(
        f"HETATM X UNK . {low}-{high} A 0 {i} . {i} {low}-{high} A UNK nan 0.0 ? . {low} {high} nan nan nan 1 {i + 1}\n"
        for i, (low, high) in enumerate(bounds)
    )
    header = "\n".join(
        f"_atom_site.{c}"
        for c in (
            "group_PDB type_symbol label_atom_id label_alt_id label_comp_id label_asym_id label_entity_id label_seq_id "
            "pdbx_PDB_ins_code auth_seq_id auth_comp_id auth_asym_id auth_atom_id B_iso_or_equiv occupancy "
            "pdbx_formal_charge annotation_src-component_1_atom annotation_expsegmin_1_residue "
            "annotation_expsegmax_1_residue Cartn_x Cartn_y Cartn_z pdbx_PDB_model_num id"
        ).split()
    )
    return read_annotated_structure(f"data_s\nloop_\n{header}\n{rows}")


@pytest.mark.parametrize("draw_fixed", [False, True])
def test_fixed_segments_draw_only_when_requested(draw_fixed: bool) -> None:
    """A one-choice NumPy draw may leave generator state unchanged, so check the calls themselves."""
    generator = Mock(wraps=np.random.default_rng(3), spec=np.random.Generator)
    actual = realize_segments(_segments((5, 5), (10, 30)), generator, draw_fixed=draw_fixed)
    expected = np.random.default_rng(3)
    if draw_fixed:
        expected.integers(5, 6)
    assert actual.n_atoms == 5 + int(expected.integers(10, 31))
    assert generator.integers.call_args_list == ([call(5, 6)] if draw_fixed else []) + [call(10, 31)]


def test_a_legacy_flag_mask_is_the_condition_itself() -> None:
    text = """\
data_legacy
loop_
_atom_site.group_PDB
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.mask_hotspot_1_atom
_atom_site.mask_pistack_1_atom
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
ATOM C CA ALA A 1 True False 1.0 2.0 3.0
ATOM C CA GLY A 2 False False 4.0 5.0 6.0
"""

    annotations = read_annotated_structure(text).annotations

    assert annotations["condition_hotspot_1_atom"].tolist() == [True, False]
    assert "condition_pistack_1_atom" not in annotations


def _context_of(name: str, segment_seed: Literal["generator", "upstream"], seed: int = 123) -> dict:
    """Run the reader on a benchmark input and return the context its featurizer was called with."""
    seen: dict = {}

    def featurizer(structure: AnnotatedStructure, example_id: str, *, context: dict) -> dict:
        seen.update(context)
        return {"features": {}}

    request = DesignRequest(input_id="x", structure_path=str(DATA / f"{name}.cif.zst"))
    udf = DesignReaderUDF(featurizer=featurizer, segment_seed=segment_seed)
    asyncio.run(udf.udf_for_item({"record": request, RANDOM_SEED_COLUMN: seed}))
    return seen


def test_the_upstream_reader_leaves_the_stream_where_the_realization_does() -> None:
    """With a segment, upstream's realization takes one integer from the stream; with none, it takes nothing."""
    with_segment = _context_of("mcsa37_m0096", "upstream")
    without = _context_of("de_novo_9cc6", "upstream")

    fresh = np.random.RandomState(123)
    one_drawn = np.random.RandomState(123)
    one_drawn.randint(0, 2**32)
    assert with_segment[NUMPY_STREAM_COLUMN].randint(0, 2**32) == one_drawn.randint(0, 2**32)
    assert without[NUMPY_STREAM_COLUMN].randint(0, 2**32) == fresh.randint(0, 2**32)
    assert with_segment[RANDOM_SEED_COLUMN] == 123


def test_the_generator_reader_hands_over_no_stream() -> None:
    assert NUMPY_STREAM_COLUMN not in _context_of("mcsa37_m0096", "generator")
