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
"""The annotated mmCIF writer, against the files the upstream design code wrote.

Each design is rebuilt from the recorded decoder output of an upstream run (or from a synthetic decoded sample the
upstream export turned into a file; see ``data/PROVENANCE.md``), restored onto the realized input, and written. The
text must equal the upstream file, with the ``_entry`` stamp passed in, and its parse with ``gemmi`` must agree category
by category and column by column, which is the structure-level equivalence the design task needs. Nothing is
relaxed: every value is compared as the text the file holds.
"""

from __future__ import annotations

import dataclasses
import gzip
from pathlib import Path

import gemmi
import numpy as np
import pyarrow as pa
import pytest

from bionemo_ir.data.parsers.annotated_structure import read_annotated_structure
from bionemo_ir.data.schemas import AnnotatedStructure
from bionemo_ir.data.schemas.amino_acid_components import STANDARD_AMINO_ACIDS, standard_component
from bionemo_ir.data.writers.design_cif import design_cif_text, legacy_design_annotations, write_design_cif
from bionemo_ir.models.rfproteina.components.restore import decode_to_atoms, restore_structure
from tests.experimental.design.fixtures import DATA, call, load_batch, load_trace, load_tree
from tests.experimental.design.test_restore import (
    RESTORE_CASES,
    RUNS,
    case_inputs,
    parsed_categories,
    read_zst,
    realized_structure,
    with_annotation,
    with_field,
)

#: The stamp the upstream export of every ``restore_cases`` entry carries.
CASE_STAMP = {"entry_id": "design", "date": "2000-01-01", "time": "00:00:00"}


def stamp_of(text: str) -> dict[str, str]:
    """Return the ``_entry`` values of a file, as the keyword arguments that reproduce them."""
    entry = parsed_categories(text)["entry"]
    return {
        "entry_id": entry["id"][0],
        "author": entry["author"][0],
        "date": entry["date"][0],
        "time": entry["time"][0],
    }


def assert_same_structure(actual: str, expected: str) -> None:
    """Compare two files category by category and column by column, in order, value for value."""
    got, want = parsed_categories(actual), parsed_categories(expected)
    assert list(got) == list(want), "the categories differ"
    for category, columns in want.items():
        assert list(got[category]) == list(columns), f"the columns of _{category} differ"
        for column, values in columns.items():
            assert got[category][column] == values, f"_{category}.{column} differs"


def designed_run(run: str) -> AnnotatedStructure:
    trace, batch = load_trace(run), load_batch(run)
    decoded = decode_to_atoms(
        call(trace, "decode_sample")["result"], batch, call(trace, "sample_formatting")["sequence_logits"]
    )
    return restore_structure(decoded, batch, realized_structure(run))


def designed_case(name: str) -> AnnotatedStructure:
    case = load_tree(DATA / "restore_cases.npz")["cases"][name]
    structure, features = case_inputs(case)
    return restore_structure(case["decoded"], features, structure)


@pytest.fixture(scope="module")
def lysine() -> AnnotatedStructure:
    """A designed chain of one residue: small, with every kind of column."""
    return designed_case("len1_lys")


# ---------------------------------------------------------------------------------------------------------------------
# Equivalence with the upstream files
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("run", RUNS)
def test_the_writer_reproduces_the_generated_design_of_each_run(run: str) -> None:
    expected = read_zst(DATA / f"{run}_generated.cif.zst")
    actual = design_cif_text(designed_run(run), **stamp_of(expected))
    assert_same_structure(actual, expected)
    assert actual == expected


@pytest.mark.parametrize("name", RESTORE_CASES)
def test_the_writer_reproduces_the_upstream_export_of_each_case(name: str) -> None:
    expected = read_zst(DATA / f"restore_{name}.cif.zst")
    actual = design_cif_text(designed_case(name), **CASE_STAMP)
    assert_same_structure(actual, expected)
    assert actual == expected


def test_the_files_hold_the_categories_the_task_compares() -> None:
    """The comparison above must cover the categories the design task needs, or it proves less than it says."""
    categories = parsed_categories(read_zst(DATA / "unconditional_generated.cif.zst"))
    assert list(categories) == [
        "entry",
        "entity",
        "entity_poly",
        "entity_poly_seq",
        "chem_comp",
        "chem_comp_bond",
        "atom_site",
        "condition_coordinate_1_atom",
        "condition_InternalCoordinate_1_atom",
        "chem_comp_atom",
    ]
    assert len(categories["atom_site"]) == 34
    assert set(categories["atom_site"]["label_comp_id"]) == set(categories["chem_comp"]["id"])


def test_the_writer_reproduces_the_signed_zero_and_the_three_decimals_of_a_coordinate() -> None:
    """The synthetic sample puts values on two alpha carbons that three decimals turn into a signed zero and a trim."""
    expected = read_zst(DATA / "restore_unc_all20.cif.zst")
    carbons = [i for i, name in enumerate(parsed_categories(expected)["atom_site"]["label_atom_id"]) if name == "CA"][
        :2
    ]
    site = parsed_categories(expected)["atom_site"]
    assert [site[axis][carbons[0]] for axis in ("Cartn_x", "Cartn_y", "Cartn_z")] == ["-0.0", "0.0", "2.0"]
    assert [site[axis][carbons[1]] for axis in ("Cartn_x", "Cartn_y", "Cartn_z")] == ["12.0", "-7.5", "100.124"]
    mine = parsed_categories(design_cif_text(designed_case("unc_all20"), **CASE_STAMP))["atom_site"]
    for axis in ("Cartn_x", "Cartn_y", "Cartn_z"):
        assert [mine[axis][i] for i in carbons] == [site[axis][i] for i in carbons]


def test_double_precision_coordinates_print_as_single_precision_ones(lysine: AnnotatedStructure) -> None:
    rounded = np.round(lysine.coord, 3)
    wide = with_field(lysine, coord=rounded.astype(np.float64))
    narrow = with_field(lysine, coord=rounded)
    assert design_cif_text(wide) == design_cif_text(narrow)


# ---------------------------------------------------------------------------------------------------------------------
# The components the writer draws on
# ---------------------------------------------------------------------------------------------------------------------


def test_every_standard_amino_acid_has_a_component_with_a_backbone() -> None:
    assert len(STANDARD_AMINO_ACIDS) == 20
    for name in STANDARD_AMINO_ACIDS:
        component = standard_component(name)
        atoms = {atom.name for atom in component.atoms}
        assert {"N", "CA", "C", "O", "OXT"} <= atoms
        assert all(b.atom_1 in atoms and b.atom_2 in atoms for b in component.bonds)
        assert len(component.bonds) == len({(b.atom_1, b.atom_2) for b in component.bonds})
        assert component.chem_type == ("PEPTIDE LINKING" if name == "GLY" else "L-PEPTIDE LINKING")


def test_a_residue_outside_the_twenty_has_no_component() -> None:
    with pytest.raises(ValueError, match="twenty standard amino acids"):
        standard_component("UNK")


# ---------------------------------------------------------------------------------------------------------------------
# The entry, the file and its compression
# ---------------------------------------------------------------------------------------------------------------------


def test_the_entry_carries_a_stamp_only_when_given(lysine: AnnotatedStructure) -> None:
    plain = parsed_categories(design_cif_text(lysine))["entry"]
    assert plain == {"id": ["design"], "author": ["unknown_user"]}
    assert design_cif_text(lysine) == design_cif_text(lysine)
    stamped = parsed_categories(
        design_cif_text(lysine, entry_id="x", author="Ada Lovelace", date="2026-11-17", time="01:02:03")
    )
    assert stamped["entry"] == {"id": ["x"], "author": ["Ada Lovelace"], "date": ["2026-11-17"], "time": ["01:02:03"]}


def test_entity_categories_and_legacy_annotations_are_independent(
    lysine: AnnotatedStructure,
) -> None:
    categories = parsed_categories(design_cif_text(legacy_design_annotations(lysine), include_entities=False))
    assert not {"entity", "entity_poly", "entity_poly_seq"} & set(categories)
    assert "annotation_src-component_1_atom" in categories["atom_site"]
    assert "annotation_src-component_1_residue" not in categories["atom_site"]
    assert "entity" in parsed_categories(design_cif_text(legacy_design_annotations(lysine)))
    assert (
        "annotation_src-component_1_residue"
        in parsed_categories(design_cif_text(lysine, include_entities=False))["atom_site"]
    )


def test_legacy_writer_settings_still_select_both_options() -> None:
    from bionemo_ir.experimental.workflows.tasks.design import DesignWriterStageConfig

    assert DesignWriterStageConfig(layout="rfd4_nim") == DesignWriterStageConfig(
        include_entities=False, legacy_annotations=True
    )
    assert DesignWriterStageConfig(layout="bioir") == DesignWriterStageConfig()


def test_legacy_annotations_keep_explicit_entity_ids(lysine: AnnotatedStructure) -> None:
    reference = with_annotation(lysine, "b_factor_absent", np.ones(lysine.n_atoms, dtype=bool))
    ids = np.full(lysine.n_atoms, 7)
    structure = with_annotation(lysine, "label_entity_id", ids)
    assert np.array_equal(legacy_design_annotations(structure, reference).annotations["label_entity_id"], ids)


def test_a_legacy_input_gets_its_default_conditions_written_out(lysine: AnnotatedStructure) -> None:
    n = lysine.n_atoms
    legacy = dataclasses.replace(
        lysine,
        annotations={
            **lysine.annotations,
            "mask_index_1_residue": np.full(n, True),
            "mask_coordinate_1_atom": np.full(n, False),
        },
    )
    sequence = "condition_sequence_1_residue"
    plain = {
        k: v
        for k, v in lysine.annotations.items()
        if k not in ("condition_index_1_residue", "condition_coordinate_1_atom")
    }
    stated = {**plain, sequence: np.full(n, "<M>")}
    structure = dataclasses.replace(lysine, annotations=stated)

    written = legacy_design_annotations(structure, legacy)
    names = list(written.annotations)

    assert names[names.index(sequence) + 1] == "condition_index_1_residue"
    assert bool(written.annotations["condition_index_1_residue"].all())
    assert np.isnan(written.annotations["condition_coordinate_1_atom"]).all()
    # An input without the legacy masks states nothing extra.
    assert "condition_index_1_residue" not in legacy_design_annotations(structure, lysine).annotations
    assert "condition_coordinate_1_atom" not in legacy_design_annotations(structure, lysine).annotations


def test_legacy_source_label_requires_a_retained_atom(lysine: AnnotatedStructure) -> None:
    key = "annotation_src-component_1_residue"
    legacy = "annotation_src-component_1_atom"
    labelled = with_annotation(lysine, key, np.full(lysine.n_atoms, "A1"))
    names = np.full(lysine.n_atoms, "NEW")
    replaced = dataclasses.replace(labelled, atom_name=names)
    assert set(legacy_design_annotations(replaced, labelled).annotations[legacy]) == {"."}

    names[0] = lysine.atom_name[0]
    assert set(legacy_design_annotations(replaced, labelled).annotations[legacy]) == {"A1"}
    assert set(replaced.annotations[key]) == {"A1"}


def test_a_realized_segment_label_reads_as_the_inputs_dot_with_legacy_annotations(lysine: AnnotatedStructure) -> None:
    labels = np.array(["250-250"] * lysine.n_atoms)
    labelled = dataclasses.replace(
        lysine, annotations={**lysine.annotations, "annotation_src-component_1_residue": labels}
    )
    kept = dataclasses.replace(
        labelled,
        annotations={**labelled.annotations, "annotation_src-component_1_residue": np.array(["A17"] * lysine.n_atoms)},
    )

    assert set(legacy_design_annotations(labelled).annotations["annotation_src-component_1_atom"]) == {"."}
    assert set(legacy_design_annotations(kept).annotations["annotation_src-component_1_atom"]) == {"A17"}


@pytest.mark.parametrize("entry_id", ["", "two words", "tab\tbed"])
def test_the_entry_id_must_be_a_usable_block_name(lysine: AnnotatedStructure, entry_id: str) -> None:
    with pytest.raises(ValueError, match="entry_id"):
        design_cif_text(lysine, entry_id=entry_id)


def _decompress_zstd(data: bytes) -> bytes:
    with pa.input_stream(pa.py_buffer(data), compression="zstd") as stream:
        return stream.read()


@pytest.mark.parametrize(
    ("suffix", "expect"),
    [
        (".cif", lambda data: data),
        (".cif.zst", _decompress_zstd),
        (".cif.gz", gzip.decompress),
    ],
)
def test_write_design_cif_writes_plain_and_compressed_files(
    tmp_path: Path, lysine: AnnotatedStructure, suffix: str, expect
) -> None:
    target = tmp_path / "nested" / "dir" / f"design_7{suffix}"
    written = write_design_cif(lysine, target, date="2026-11-17", time="01:02:03")
    assert written == target
    text = expect(target.read_bytes()).decode()
    assert text == design_cif_text(lysine, entry_id="design_7.cif", date="2026-11-17", time="01:02:03")
    assert parsed_categories(text)["entry"]["id"] == ["design_7.cif"]
    assert [p.name for p in target.parent.iterdir()] == [target.name]  # no staged file is left behind


def test_write_design_cif_keeps_the_compressed_suffix_and_writes_the_same_bytes_twice(
    tmp_path: Path, lysine: AnnotatedStructure
) -> None:
    target = write_design_cif(lysine, tmp_path / "a.cif.zst")
    assert target.name == "a.cif.zst"
    assert target.read_bytes()[:4] == b"\x28\xb5\x2f\xfd"  # the zstd frame magic, not text
    again = write_design_cif(lysine, tmp_path / "b.cif.zst", entry_id="a.cif")
    assert again.read_bytes() == target.read_bytes()
    zipped = write_design_cif(lysine, tmp_path / "a.cif.gz")
    assert zipped.read_bytes() == write_design_cif(lysine, tmp_path / "b.cif.gz", entry_id="a.cif").read_bytes()


def test_write_design_cif_overwrites_an_existing_file(tmp_path: Path, lysine: AnnotatedStructure) -> None:
    target = tmp_path / "d.cif"
    target.write_text("old")
    write_design_cif(lysine, target, entry_id="fresh")
    assert target.read_text().startswith("data_fresh\n")


@pytest.mark.parametrize("name", ["design.pdb", "design.zst", "design", "design.cif.bz2", "design.gz"])
def test_write_design_cif_refuses_other_file_types(tmp_path: Path, lysine: AnnotatedStructure, name: str) -> None:
    with pytest.raises(ValueError, match=r"\.cif"):
        write_design_cif(lysine, tmp_path / name)
    assert list(tmp_path.iterdir()) == []


def test_a_failed_write_leaves_neither_the_target_nor_a_staged_file(
    tmp_path: Path, lysine: AnnotatedStructure, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(self: Path, target: Path) -> Path:
        raise OSError("disk full")

    monkeypatch.setattr(Path, "replace", refuse)
    with pytest.raises(OSError, match="disk full"):
        write_design_cif(lysine, tmp_path / "d.cif")
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------------------------------------------------
# What the writer refuses
# ---------------------------------------------------------------------------------------------------------------------


def test_the_writer_gives_each_chain_of_one_entity_its_own_strand() -> None:
    """Two chains of the same entity share one ``_entity_poly`` row, which lists both in ``pdbx_strand_id``."""
    structure = designed_case("part_same")
    chains = structure.chain_id.astype("<U2")
    chains[structure.res_id > 50] = "B"
    categories = parsed_categories(design_cif_text(with_field(structure, chain_id=chains)))
    assert categories["entity"]["id"] == ["0"]
    assert categories["entity_poly"]["pdbx_strand_id"] == ["A,B"]
    assert set(categories["atom_site"]["label_asym_id"]) == {"A", "B"}
    # The sequence and the residue numbers are the first chain's, which is upstream's representative.
    seq_id, asym_id = categories["atom_site"]["label_seq_id"], categories["atom_site"]["label_asym_id"]
    numbers = list(dict.fromkeys(n for n, chain in zip(seq_id, asym_id, strict=True) if chain == "A"))
    assert categories["entity_poly_seq"]["num"] == numbers
    assert set(categories["entity_poly_seq"]["entity_id"]) == {"0"}


@pytest.mark.parametrize("name", ["<M>", "100-100"])
def test_the_writer_refuses_a_residue_whose_chemistry_it_cannot_read(lysine: AnnotatedStructure, name: str) -> None:
    """A designable position and an unrealized segment are names of the request, not residues of any dictionary.

    A residue the dictionary does name, such as the modified ``MSE`` or the nucleotide ``DA``, is written from it;
    ``test_the_writer_writes_a_residue_the_dictionary_names`` pins that.
    """
    with pytest.raises(NotImplementedError, match="none of the three names"):
        design_cif_text(with_field(lysine, res_name=np.full(lysine.n_atoms, name)))


@pytest.mark.parametrize(
    ("name", "letter", "canonical", "standard"), [("MSE", "X", "M", "yes"), ("DA", "A", "A", "no")]
)
def test_the_writer_writes_a_residue_the_dictionary_names(
    lysine: AnnotatedStructure, name: str, letter: str, canonical: str, standard: str
) -> None:
    """A modified amino acid and a nucleotide are written from the dictionary, with the sequence they spell.

    A deoxyadenosine is one of the standard monomers of a nucleic-acid chain, so it spells ``A`` in both sequences
    and the entity says ``nstd_monomer no``. A selenomethionine is not one of the twenty: it spells ``X``, its
    canonical sequence spells the ``MET`` the dictionary calls its parent, and the entity says ``yes``.
    """
    kind = "polypeptide(L)" if name == "MSE" else "polyribonucleotide"
    atoms = {"MSE": ("N", "CA", "C"), "DA": ("P", "C1'", "N9")}[name]
    structure = with_annotation(
        with_field(
            lysine,
            res_name=np.full(lysine.n_atoms, name),
            atom_name=np.array([atoms[index % len(atoms)] for index in range(lysine.n_atoms)]),
        ),
        "chain_type",
        np.full(lysine.n_atoms, kind),
    )
    categories = parsed_categories(design_cif_text(structure))
    assert categories["entity_poly"]["type"] == [kind]
    assert categories["entity_poly"]["nstd_monomer"] == [standard]
    assert categories["entity_poly"]["pdbx_seq_one_letter_code"] == [letter]
    assert categories["entity_poly"]["pdbx_seq_one_letter_code_can"] == [canonical]
    assert categories["chem_comp"]["id"] == [name]
    assert len(categories["chem_comp_atom"]["atom_id"]) > len(atoms), "every atom the dictionary states"


def test_the_writer_writes_one_row_per_entity_in_sorted_order() -> None:
    """Each entity gets its own ``_entity`` and ``_entity_poly`` row, and its own sequence, as upstream does."""
    structure = designed_case("part_same")
    chains = structure.chain_id.astype("<U2")
    chains[structure.res_id > 50] = "B"
    entities = np.where(structure.res_id > 50, "9", "0")
    structure = with_annotation(with_field(structure, chain_id=chains), "label_entity_id", entities)
    categories = parsed_categories(design_cif_text(structure))
    assert categories["entity"]["id"] == ["0", "9"]
    assert categories["entity_poly"]["pdbx_strand_id"] == ["A", "B"]
    assert set(categories["entity_poly_seq"]["entity_id"]) == {"0", "9"}
    sequences = categories["entity_poly"]["pdbx_seq_one_letter_code"]
    assert len(sequences[0]) + len(sequences[1]) == len(set(zip(structure.chain_id, structure.res_id, strict=True)))


def test_the_writer_refuses_a_structure_without_atoms() -> None:
    empty = AnnotatedStructure(
        chain_id=np.array([], dtype="<U1"),
        res_id=np.array([], dtype=np.int64),
        ins_code=np.array([], dtype="<U1"),
        res_name=np.array([], dtype="<U3"),
        atom_name=np.array([], dtype="<U4"),
        element=np.array([], dtype="<U2"),
        coord=np.zeros((0, 3), dtype=np.float32),
        hetero=np.array([], dtype=bool),
        occupancy=np.array([], dtype=np.float64),
        b_factor=np.array([], dtype=np.float64),
    )
    with pytest.raises(ValueError, match="without atoms"):
        design_cif_text(empty)


def test_the_writer_refuses_columns_it_cannot_print(lysine: AnnotatedStructure) -> None:
    with pytest.raises(ValueError, match="Python objects"):
        design_cif_text(with_annotation(lysine, "note", np.array([{"a": 1}] * lysine.n_atoms, dtype=object)))
    with pytest.raises(ValueError, match="at most two dimensions"):
        design_cif_text(with_annotation(lysine, "cube", np.zeros((lysine.n_atoms, 2, 2))))


# ---------------------------------------------------------------------------------------------------------------------
# Columns, categories and quoting beyond what the upstream runs hold
# ---------------------------------------------------------------------------------------------------------------------


def test_the_scalar_annotations_follow_the_structure_order_and_the_others_get_their_own_category(
    lysine: AnnotatedStructure,
) -> None:
    extra = with_annotation(
        with_annotation(lysine, "zz_flag", np.ones(lysine.n_atoms, dtype=bool)),
        "aa_score",
        np.arange(lysine.n_atoms) / 4,
    )
    categories = parsed_categories(design_cif_text(extra))
    columns = list(categories["atom_site"])
    assert columns.index("zz_flag") < columns.index("atom_array_index")
    assert columns.index("aa_score") == columns.index("zz_flag") + 1  # the structure's order, not the alphabet's
    assert categories["atom_site"]["zz_flag"] == ["True"] * lysine.n_atoms
    assert categories["atom_site"]["aa_score"][:3] == ["0.0", "0.25", "0.5"]
    wide = with_annotation(lysine, "tensor", np.arange(lysine.n_atoms * 2, dtype=np.float64).reshape(lysine.n_atoms, 2))
    category = parsed_categories(design_cif_text(wide))["tensor"]
    assert list(category) == ["idx0", "val0", "val1"]
    assert category["idx0"] == [str(i) for i in range(lysine.n_atoms)]
    assert category["val1"][:2] == ["1.0", "3.0"]


def test_a_standard_column_the_structure_supplies_replaces_the_derived_one(lysine: AnnotatedStructure) -> None:
    count = lysine.n_atoms
    given = {
        "label_alt_id": np.array(["A"] * count),
        "auth_seq_id": np.full(count, 42),
        "auth_comp_id": np.full(count, "XXX"),
        "auth_asym_id": np.full(count, "Z"),
        "auth_atom_id": np.array([f"Q{i}" for i in range(count)]),
        "atom_array_index": np.arange(count) + 100,
        "pdbx_PDB_model_num": np.full(count, 3),
        "pdbx_formal_charge": np.array(["+1"] * count),
        "label_entity_id": np.full(count, 5),
    }
    structure = lysine
    for name, values in given.items():
        structure = with_annotation(structure, name, values)
    site = parsed_categories(design_cif_text(structure))["atom_site"]
    for name, values in given.items():
        assert site[name] == values.astype(str).tolist(), name
    columns = list(site)
    assert columns[:13] == [
        "group_PDB",
        "type_symbol",
        "label_atom_id",
        "label_alt_id",
        "label_comp_id",
        "label_asym_id",
        "label_entity_id",
        "label_seq_id",
        "pdbx_PDB_ins_code",
        "auth_seq_id",
        "auth_comp_id",
        "auth_asym_id",
        "auth_atom_id",
    ]
    assert columns[-3:] == ["Cartn_z", "pdbx_PDB_model_num", "id"]
    assert site["id"] == [str(i) for i in range(1, count + 1)]
    entity = parsed_categories(design_cif_text(structure))["entity"]
    assert entity["id"] == ["5"]


def test_without_label_entity_id_the_entity_is_the_first(lysine: AnnotatedStructure) -> None:
    annotations = {k: v for k, v in lysine.annotations.items() if k != "label_entity_id"}
    bare = AnnotatedStructure(
        **{
            f: getattr(lysine, f)
            for f in ("chain_id", "res_id", "ins_code", "res_name", "atom_name", "element", "coord")
        },
        hetero=lysine.hetero,
        occupancy=lysine.occupancy,
        b_factor=lysine.b_factor,
        annotations=annotations,
    )
    categories = parsed_categories(design_cif_text(bare))
    assert categories["entity"]["id"] == ["1"] and set(categories["atom_site"]["label_entity_id"]) == {"1"}
    assert categories["entity_poly"]["entity_id"] == ["1"]


def test_integer_formal_charges_print_as_no_charge_or_a_signed_number(lysine: AnnotatedStructure) -> None:
    charges = np.array([0, 1, -1, 2, -2, 0, 0, 1, 0, 0])
    site = parsed_categories(design_cif_text(with_annotation(lysine, "pdbx_formal_charge", charges)))["atom_site"]
    assert site["pdbx_formal_charge"] == ["?", "+1", "-1", "+2", "-2", "?", "?", "+1", "?", "?"]
    as_text = np.array(["?", "+1", "-1", "+2", "-2", "?", "?", "+1", "?", "?"])
    assert design_cif_text(with_annotation(lysine, "pdbx_formal_charge", as_text)) == design_cif_text(
        with_annotation(lysine, "pdbx_formal_charge", charges)
    )


def test_atom_ids_replace_the_count_and_sit_after_the_author_atom_name(lysine: AnnotatedStructure) -> None:
    ids = np.arange(lysine.n_atoms) * 2
    site = parsed_categories(design_cif_text(with_annotation(lysine, "atom_id", ids)))["atom_site"]
    columns = list(site)
    assert columns[columns.index("auth_atom_id") + 1] == "id" and columns[-1] == "pdbx_PDB_model_num"
    assert site["id"] == ids.astype(str).tolist()
    assert "atom_id" not in site


def test_chem_comp_types_follow_the_annotation_of_each_names_first_residue() -> None:
    structure = designed_case("part_mutate")
    types = structure.annotations["chem_comp_type"].copy()
    glycine = np.flatnonzero(structure.res_name == "GLY")[0]
    types[glycine] = "SOMETHING ELSE"
    text = design_cif_text(with_annotation(structure, "chem_comp_type", types))
    assert (
        dict(zip(*(parsed_categories(text)["chem_comp"][k] for k in ("id", "type")), strict=True))["GLY"]
        == "SOMETHING ELSE"
    )
    assert "chem_comp_type" not in parsed_categories(text)["atom_site"]
    without = AnnotatedStructure(
        **{
            f: getattr(structure, f)
            for f in ("chain_id", "res_id", "ins_code", "res_name", "atom_name", "element", "coord")
        },
        hetero=structure.hetero,
        occupancy=structure.occupancy,
        b_factor=structure.b_factor,
        annotations={k: v for k, v in structure.annotations.items() if k != "chem_comp_type"},
    )
    typed = parsed_categories(design_cif_text(without))["chem_comp"]
    assert dict(zip(typed["id"], typed["type"], strict=True))["GLY"] == "PEPTIDE LINKING"


def test_a_loop_value_that_holds_a_line_break_becomes_a_text_field(lysine: AnnotatedStructure) -> None:
    """The wrapped sequence of an ``_entity_poly`` of several entities is such a value, so a loop has to carry one."""
    values = np.array([f"line one {i}\nline two" for i in range(lysine.n_atoms)])
    text = design_cif_text(with_annotation(lysine, "note", values))
    assert parsed_categories(text)["atom_site"]["note"] == values.tolist()
    assert "\n;line one 0\nline two\n;\n" in text


def test_categories_the_structure_carries_are_written_verbatim_before_the_annotations(
    lysine: AnnotatedStructure,
) -> None:
    custom = AnnotatedStructure(
        **{
            f: getattr(lysine, f)
            for f in ("chain_id", "res_id", "ins_code", "res_name", "atom_name", "element", "coord")
        },
        hetero=lysine.hetero,
        occupancy=lysine.occupancy,
        b_factor=lysine.b_factor,
        annotations=dict(lysine.annotations),
        categories={
            "_my_notes.": {"_my_notes.text": ["a b", "_c", "it's"], "n": ["1", "2", "3"]},
            "entity": {"id": ["ignored"]},
            "chem_comp_atom": {"comp_id": ["ignored"]},
        },
    )
    categories = parsed_categories(design_cif_text(custom))
    assert categories["my_notes"] == {"text": ["a b", "_c", "it's"], "n": ["1", "2", "3"]}
    names = list(categories)
    assert names[names.index("atom_site") + 1] == "my_notes"
    assert names[-1] == "chem_comp_atom"
    assert categories["entity"]["id"] == ["0"] and categories["chem_comp_atom"]["comp_id"][0] == "LYS"
    assert "ignored" not in design_cif_text(custom)


def test_values_that_need_quoting_read_back_unchanged(lysine: AnnotatedStructure) -> None:
    values = ["plain", "two words", "_leading", "it's", 'say "hi"', "", "tab\there", "#hash", "a;b", "'q'", "x'y\"z"]
    column = np.array([values[i % len(values)] for i in range(lysine.n_atoms)])
    # A value with both quote kinds has no one-line form, so it prints as a text field like a multi-line one.
    text = design_cif_text(with_annotation(lysine, "note", column))
    assert parsed_categories(text)["atom_site"]["note"] == column.tolist()
    assert gemmi.cif.read_string(text).sole_block().name == "design"


@pytest.mark.parametrize("include_entities", [True, False])
def test_reread_file_keeps_an_absent_b_factor_column_absent(include_entities: bool) -> None:
    text = read_zst(DATA / "mcsa37_m0110_generated.cif.zst")
    structure = read_annotated_structure(text)
    written = design_cif_text(structure, include_entities=include_entities)

    assert parsed_categories(written)["atom_site"] == parsed_categories(text)["atom_site"]


def test_reread_file_can_gain_explicit_b_factors() -> None:
    structure = read_annotated_structure(DATA / "mcsa37_m0110_generated.cif.zst")
    values = structure.b_factor.copy()
    values[0] = 0.0
    written = design_cif_text(dataclasses.replace(structure, b_factor=values))

    site = parsed_categories(written)["atom_site"]
    assert "b_factor_absent" not in site
    assert site["B_iso_or_equiv"] == values.astype(str).tolist()


def test_a_file_without_a_b_factor_column_has_none_written_with_legacy_annotations(lysine: AnnotatedStructure) -> None:
    absent = np.ones(lysine.n_atoms, dtype=bool)
    reference = dataclasses.replace(lysine, annotations={**lysine.annotations, "b_factor_absent": absent})

    kept = parsed_categories(design_cif_text(legacy_design_annotations(lysine, lysine), include_entities=False))
    dropped = parsed_categories(design_cif_text(legacy_design_annotations(lysine, reference), include_entities=False))

    assert "B_iso_or_equiv" in kept["atom_site"]
    assert "B_iso_or_equiv" not in dropped["atom_site"]


def test_the_legacy_index_condition_is_written_without_a_sequence_condition(lysine: AnnotatedStructure) -> None:
    n = lysine.n_atoms
    legacy = dataclasses.replace(lysine, annotations={**lysine.annotations, "mask_index_1_residue": np.full(n, True)})
    plain = {k: v for k, v in lysine.annotations.items() if k not in ("condition_index_1_residue",)}
    structure = dataclasses.replace(lysine, annotations=plain)

    written = legacy_design_annotations(structure, legacy)

    assert bool(written.annotations["condition_index_1_residue"].all())
