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
"""Restore on real RFD4 benchmark inputs, against the structure the upstream export makes of the same design.

``test_restore.py`` covers the decode policy and the restore of the two upstream runs and of eleven synthetic decoded
samples. This file does the output side of what ``test_features_conditioned.py`` does for the input side: it takes a
scored benchmark input, stands a design in for the model, and compares the restored structure with the one upstream's
own export produces from the very same decoded atoms.

The stand-in design is ``data/make_decoded_samples.py``: every token keeps the atoms the input gave it, every token
whose residue the input leaves open decodes to glycine, and the coordinates are the input's own. Both sides start
from that one decoded sample, so what the comparison measures is the restore step and nothing before it.

**Some of these tests fail today, and that is the point**, as in ``test_features_conditioned.py``. ``CASES[name]``
records the first capability each case still waits on, and reads ``none`` where the case passes.

The references come from the upstream design code (``PROVENANCE.md``, section "Restore on benchmark inputs").
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from bionemo_ir.data.parsers.annotated_structure import AnnotatedStructure, read_annotated_structure, realize_segments
from bionemo_ir.data.writers.design_cif import design_cif_text
from bionemo_ir.models.rfproteina.components.features import featurize
from bionemo_ir.models.rfproteina.components.restore import restore_structure
from tests.experimental.design.data.make_decoded_samples import decoded_sample
from tests.experimental.design.fixtures import DATA
from tests.experimental.design.test_restore import read_zst

ATOL = 1e-6
RTOL = 1e-6
#: The typed fields of a structure. ``chain_id`` is compared by the partition it induces: upstream renames the chains
#: to its own ``chain_iid``, which is a random permutation, so only which atoms share a chain is defined.
TYPED = ("res_id", "ins_code", "res_name", "atom_name", "element", "hetero", "occupancy", "b_factor")
#: Where the one column restore renames sits in the upstream array.
UPSTREAM_NAME = {"pdbx_formal_charge": "charge"}
#: Columns of the upstream array that restore does not write, and need not: the residue-level alias of the source
#: component, which the writer takes from the residue-level column.
NOT_WRITTEN = frozenset({"annotation_src-component_1_atom"})
#: Upstream removes these from both sides before it joins the unindexed region on (its
#: ``_INSERTION_MAPPING_IGNORED_ANNOTATIONS``), so an input with an unindexed token has no upstream value for them at
#: all. Restore keeps them, because the writer reads them; an extra column is not a different value.
JOIN_DROPPED = frozenset({"atom_id", "b_factor", "coord_to_be_noised", "original_global_index"})

#: Restore's own marker for a design the join left without B factors. It is no column of upstream's array: it says
#: that upstream's array has none, and the writer reads it rather than printing it.
INTERNAL_COLUMNS = frozenset({"b_factor_dropped"})


@dataclass(frozen=True)
class Case:
    """One benchmark input, what its restore exercises, and the capability it still waits on."""

    source: str  # benchmark subset and file, in the RFD4-Proteina data/benchmarks tree
    reason: str  # the first capability the case still waits on, or "none: <what it pins>" where it passes


CASES: dict[str, Case] = {
    "de_novo_9cc6": Case(
        "structure_prediction/de_novo_proteins/9CC6",
        "none: two chains, no condition, and no atom numbers of its own, which pins how the atoms are numbered",
    ),
    "ppi_bb_only_bbf14": Case(
        "ppi/ppi_bb_only/13_BBF14, every expandable segment pinned to its lower bound",
        "none: a binder segment beside a real target chain whose coordinates the input fixes",
    ),
    "ppi_bb_only_trka": Case(
        "ppi/ppi_bb_only/33_TrkA, every expandable segment pinned to its lower bound",
        "none: hotspots on the target chain, a per-atom condition restore has no rule for and carries",
    ),
    "monomer_ig_monomer_short": Case(
        "monomer_ig/monomer-short",
        "none: a CATH label on every residue, a per-residue condition restore carries",
    ),
    "motif_indexed_1qjg": Case(
        "motif_scaffolding/motif_indexed/1QJG_AA, every expandable segment pinned to its lower bound",
        "none: three motif residues whose coordinates the input fixes, in coordinate group 0, around four segments",
    ),
    "motif_unindexed_1bcf": Case(
        "motif_scaffolding/motif_unindexed/1BCF_AA, every expandable segment pinned to its lower bound",
        "none: an unindexed motif whose coordinates the input fixes, which the design does not contain",
    ),
    "motif_internal_coords_1qjg": Case(
        "motif_scaffolding/motif_indexed_internal_coords/1QJG_AA, every expandable segment pinned to its lower bound",
        "none: a motif the input places inside its own coordinate group rather than absolutely",
    ),
    "mcsa37_no_ligand_m0110": Case(
        "mcsa/mcsa_37_no_ligand/M0110_1c0p, every expandable segment pinned to its lower bound",
        "none: an unindexed motif of several residues with no coordinate condition on it",
    ),
    "mcsa37_m0110": Case(
        "mcsa/mcsa_37/M0110_1c0p, every expandable segment pinned to its lower bound",
        "none: three ligand chains bonded to one another, beside an unindexed motif",
    ),
    "sm_binder_sam": Case(
        "small_molecule_binder/sm_binder/SAM, every expandable segment pinned to its lower bound",
        "none: a ligand of 27 atoms beside a binder the design writes from end to end",
    ),
    "centroid_heme_b": Case(
        "centroid_conditioning/heme_b_single_chain_annotated",
        "none: a ligand the request draws rather than names, and a centroid for each chain",
    ),
    "mcsa37_m0717": Case(
        "mcsa/mcsa_37/M0717_1x7d, every expandable segment pinned to its lower bound",
        "none: a free ornithine, a residue the vocabulary names and the twenty do not, on a chain of its own",
    ),
    "pseudoknot_w05": Case(
        "pseudoknot/W05, every expandable segment pinned to its lower bound",
        "none: an RNA chain, whose tokens are nucleotides and whose kind the design keeps",
    ),
}

#: Upstream keeps the kind of a chain as the id of its ``ChainType`` enum; restore keeps the mmCIF spelling of the
#: same fact, which is what ``_entity_poly.type`` states.
CHAIN_TYPE_NAMES = {3: "polydeoxyribonucleotide", 6: "polypeptide(L)", 7: "polyribonucleotide", 8: "non-polymer"}


def realized(name: str) -> AnnotatedStructure:
    return realize_segments(read_annotated_structure(DATA / f"{name}.cif.zst"), rng=np.random.default_rng(0))


def upstream_structure(name: str) -> dict[str, np.ndarray]:
    """Return the restored array upstream produced, as ``coord`` and one entry per annotation."""
    with np.load(DATA / f"{name}_restored.npz") as dump:
        return {key.removeprefix("ann/"): dump[key] for key in dump.files}


def restored(name: str) -> AnnotatedStructure:
    """Restore the stand-in design of ``name`` with BioIR."""
    structure = realized(name)
    features = featurize(structure, centering="residue_weighted")
    return restore_structure(decoded_sample(features), features, structure)


def difference(actual: np.ndarray, expected: np.ndarray) -> str | None:
    """Return why two columns differ, or ``None``. Floats use the frozen tolerance, with NaN equal to NaN."""
    if actual.shape != expected.shape:
        return f"shape {actual.shape} != {expected.shape}"
    if actual.dtype.kind == "f" or expected.dtype.kind == "f":
        actual, expected = actual.astype(np.float64), expected.astype(np.float64)
        if not np.array_equal(np.isnan(actual), np.isnan(expected)):
            return "NaN positions differ"
        actual, expected = np.nan_to_num(actual), np.nan_to_num(expected)
        off = np.abs(actual - expected) > ATOL + RTOL * np.abs(expected)
        return f"{int(off.sum())} values, largest {np.abs(actual - expected).max():.3g}" if off.any() else None
    if actual.dtype.kind in "US" or expected.dtype.kind in "US":
        actual, expected = actual.astype(str), expected.astype(str)
    return None if np.array_equal(actual, expected) else f"{int((actual != expected).sum())} values"


def partition(values: np.ndarray) -> np.ndarray:
    return np.unique(values.astype(str), return_inverse=True)[1]


def _params() -> list:
    return [
        pytest.param(
            name, marks=[pytest.mark.xfail(reason=case.reason, strict=True)] if case.reason[:4] != "none" else []
        )
        for name, case in CASES.items()
    ]


@pytest.mark.parametrize("name", _params())
def test_the_restored_structure_is_the_upstream_one(name: str) -> None:
    """Every atom, every typed field and every column restore writes equals upstream's restored structure.

    A column upstream writes that restore does not is a failure too, unless ``NOT_WRITTEN`` names it. That is the
    half of the comparison a key-by-key check of restore's own output would miss.
    """
    expected, actual = upstream_structure(name), restored(name)
    assert actual.n_atoms == len(expected["coord"]), "the design has a different number of atoms"
    failures = []
    for field in ("coord", *TYPED):
        if field in JOIN_DROPPED and field not in expected:
            continue
        detail = difference(getattr(actual, field), expected[field])
        if detail:
            failures.append(f"{field}: {detail}")
    if not np.array_equal(partition(actual.chain_id), partition(expected["chain_id"])):
        failures.append("chain_id: a different partition of the atoms into chains")
    for column, values in sorted(actual.annotations.items()):
        key = UPSTREAM_NAME.get(column, column)
        if key not in expected:
            if column not in JOIN_DROPPED and column not in INTERNAL_COLUMNS:
                failures.append(f"{column}: upstream writes no such column")
            continue
        if column == "chain_type":
            spelled = np.array([CHAIN_TYPE_NAMES.get(int(kind), str(kind)) for kind in expected[key].tolist()])
            if not np.array_equal(values.astype(str), spelled):
                failures.append("chain_type: a different kind of chain")
            continue
        detail = difference(values, expected[key])
        if detail:
            failures.append(f"{column}: {detail}")
    written = set(actual.annotations) | {UPSTREAM_NAME.get(c, c) for c in actual.annotations}
    for column in sorted(expected):
        if column.startswith(("condition_", "annotation_")) and column not in written | NOT_WRITTEN:
            failures.append(f"{column}: upstream writes it, restore does not")
    assert not failures, f"[{name}] " + "\n".join(failures)


def test_a_fixed_coordinate_reaches_the_design_in_the_frame_of_the_batch() -> None:
    """The coordinate condition of the output is the batch's, not the input file's, and names its source region.

    Restore reads the condition from the batch because the batch states it in the frame the centring left the
    coordinates in, which is the frame the decoded coordinates are in. An atom that carries one also names the
    component it came from in ``annotation_src-coordinate-conditioned-region_1_atom``, which is how a later run tells
    the motif from what was designed around it.
    """
    structure = realized("motif_indexed_1qjg")
    features = featurize(structure)
    design = restore_structure(decoded_sample(features), features, structure)
    fixed = np.isfinite(design.annotations["condition_coordinate_1_atom"]).all(axis=-1)
    assert int(fixed.sum()) == 28
    # The design keeps those atoms where the request puts them, so the condition equals the coordinate itself.
    np.testing.assert_allclose(
        design.annotations["condition_coordinate_1_atom"][fixed], design.coord[fixed], atol=1e-5, rtol=1e-5
    )
    assert (design.annotations["condition_CoordinateGroup_1_atom"][fixed] == 0).all()
    assert (design.annotations["condition_CoordinateGroup_1_atom"][~fixed] == -1).all()
    region = design.annotations["annotation_src-coordinate-conditioned-region_1_atom"]
    assert set(region[fixed].tolist()) == {"A1", "A3", "A5"}
    assert set(region[~fixed].tolist()) == {"."}


def test_a_design_that_drops_a_fixed_atom_is_rejected() -> None:
    """A design without an atom whose coordinate the request fixes has lost the motif, so restore refuses it.

    Upstream raises the same way, in ``copy_generated_coordinates_to_input``: the inventory it was handed cannot hold
    the motif that was asked for.
    """
    structure = realized("motif_indexed_1qjg")
    features = featurize(structure)
    decoded = decoded_sample(features)
    fixed = np.isfinite(features["condition_coordinate_1_atom"][0].numpy()).all(axis=-1)
    token, slot = (int(index) for index in np.argwhere(fixed)[0])
    decoded["atom_mask"][0, token, slot] = False
    with pytest.raises(ValueError, match="drops 1 atoms whose coordinates the input fixes"):
        restore_structure(decoded, features, structure)


def test_a_condition_restore_has_no_rule_for_keeps_the_values_the_input_states() -> None:
    """The hotspots of a real `ppi` input and the CATH label of a real `monomer_ig` one survive the design.

    Both are compared against upstream's restored structure by the case above. This states what they mean: a hotspot
    is per atom, a CATH label per residue, and the design states them exactly as the request did.
    """
    design = restored("ppi_bb_only_trka")
    hotspot = design.annotations["condition_hotspot_1_atom"]
    assert hotspot.dtype == bool and int(hotspot.sum()) == 8
    # Every hotspot is on the target chain, which the request fixes; none is on the binder it designs.
    designed = design.annotations["condition_sequence_1_residue"] == "<M>"
    assert not hotspot[designed].any()

    labelled = restored("monomer_ig_monomer_short")
    assert set(labelled.annotations["condition_cath-label_1_residue"].tolist()) == {"2.60.40.x"}


def test_the_sequence_probabilities_follow_the_sequence_condition() -> None:
    """The output carries the 28 probability columns when the input fixes a residue, and none when it does not.

    Each is the one-hot of the residue a fixed token holds and NaN on a token the design is free to name, which is
    what the batch states and what upstream's own pipeline derives.
    """
    design = restored("motif_indexed_1qjg")
    columns = sorted(c for c in design.annotations if c.startswith("condition_sequence-probability-"))
    assert len(columns) == 28
    probabilities = np.stack([design.annotations[column] for column in columns], axis=-1)
    fixed = design.annotations["condition_sequence_1_residue"] != "<M>"
    assert np.isnan(probabilities[~fixed]).all()
    np.testing.assert_array_equal(probabilities[fixed].sum(axis=-1), np.ones(int(fixed.sum()), dtype=np.float32))
    # The unconditioned benchmark input fixes nothing, so upstream writes no probability column and neither does this.
    unconditioned = restored("unconditional_spec")
    assert not [c for c in unconditioned.annotations if c.startswith("condition_sequence-probability-")]


def test_the_writer_reproduces_the_upstream_file_of_a_design_of_several_chains() -> None:
    """The file of a benchmark design, byte for byte.

    ``de_novo_9cc6`` is the writer's multi-chain case: two chains in two entities, so ``_entity``, ``_entity_poly``
    and ``_entity_poly_seq`` are loops rather than single rows, and the wrapped sequence of a row becomes a text
    field inside the loop. Its input also states a crystal cell, which travels with the design.
    """
    expected = read_zst(DATA / "de_novo_9cc6_generated.cif.zst")
    actual = design_cif_text(
        restored("de_novo_9cc6"), entry_id="design", author="unknown_user", date="2000-01-01", time="00:00:00"
    )
    assert actual == expected


def test_the_writer_reproduces_the_upstream_file_of_a_design_that_holds_a_ligand() -> None:
    """The file of a design with a ligand in it, byte for byte.

    ``sm_binder_sam`` is the writer's ligand case: the ``SAM`` chain is a non-polymer entity, which states its row in
    ``_entity`` and no ``_entity_poly`` row of its own, and its atoms and bonds are printed from the dictionary
    beside the twenty amino acids.
    """
    expected = read_zst(DATA / "sm_binder_sam_generated.cif.zst")
    actual = design_cif_text(
        restored("sm_binder_sam"), entry_id="design", author="ntdo", date="2000-01-01", time="00:00:00"
    )
    assert actual == expected


def test_the_writer_reproduces_the_upstream_file_of_a_design_of_rna() -> None:
    """The file of a design whose chain is RNA, byte for byte.

    The chain keeps the kind the request gave it however its tokens decode, so ``_entity_poly`` states
    ``polyribonucleotide`` and spells a residue outside the nucleotides ``N`` rather than ``X``. The stand-in design
    decodes every free token to glycine, which is such a residue.
    """
    expected = read_zst(DATA / "pseudoknot_w05_generated.cif.zst")
    actual = design_cif_text(
        restored("pseudoknot_w05"), entry_id="design", author="ntdo", date="2000-01-01", time="00:00:00"
    )
    assert actual == expected


def test_the_writer_reproduces_the_upstream_file_of_a_design_with_a_modified_amino_acid() -> None:
    """The file of a design that holds a methylated lysine, byte for byte.

    ``de_novo_9dcz`` fixes ``MLY`` at 24 positions of two chains. Three things follow: the entity states
    ``nstd_monomer yes``, its two sequences spell the residue ``X`` and its canonical parent ``K``, and every
    backbone bond at it is written out as a ``_struct_conn`` row, because the chemistry of a standard residue states
    only the bonds between standard residues.
    """
    design = restored("de_novo_9dcz")
    assert int((design.res_name == "MLY").sum()) > 0
    links = design.categories["struct_conn"]
    assert set(links["conn_type_id"]) == {"covale"}
    assert {*links["ptnr1_label_comp_id"], *links["ptnr2_label_comp_id"]} == {"MLY", "GLY"}
    assert set(links["ptnr1_label_atom_id"]) == {"C"} and set(links["ptnr2_label_atom_id"]) == {"N"}
    expected = read_zst(DATA / "de_novo_9dcz_generated.cif.zst")
    actual = design_cif_text(design, entry_id="design", author="ntdo", date="2000-01-01", time="00:00:00")
    assert actual == expected


def test_a_ligand_keeps_its_atoms_and_takes_only_the_design_coordinates() -> None:
    """Each atom of a ligand is a token of its own, and the design states where it goes and nothing else.

    The decoder builds no residue for such a token, so the atom keeps the name, the element and the annotations its
    input gave it; only its coordinate is the design's. Its ``atomize`` column says so, its sequence condition names
    the component rather than the mask residue, and its component type is the one the dictionary or the input states.
    """
    design = restored("mcsa37_m0110")
    atomized = design.annotations["atomize"]
    assert int(atomized.sum()) == 61, "the three ligand chains of the input"
    assert set(design.res_name[atomized].tolist()) == {"FAD", "PER", "DAL"}
    assert set(design.res_name[~atomized].tolist()) == {"GLY"}, "the stand-in design makes every free residue GLY"
    # A ligand token is sequence-conditioned on its own component, whatever the input says, as the batch is.
    sequence = design.annotations["condition_sequence_1_residue"]
    assert set(sequence[atomized].tolist()) == {"FAD", "PER", "DAL"}
    assert set(sequence[~atomized].tolist()) == {"<M>"}
    types = design.annotations["chem_comp_type"]
    assert dict(zip(design.res_name[atomized].tolist(), types[atomized].tolist(), strict=True)) == {
        "FAD": "NON-POLYMER",
        "PER": "NON-POLYMER",
        "DAL": "D-PEPTIDE LINKING",
    }
    # The links the input states between its ligands travel with the design; the one restating a peptide bond does
    # not, because the chemistry of a component already states it.
    links = design.categories["struct_conn"]
    assert links["id"] == ["1", "2"]
    assert links["ptnr1_label_comp_id"] == ["PER", "DAL"] and links["ptnr2_label_comp_id"] == ["FAD", "PER"]


def test_a_ligand_the_request_draws_is_written_from_the_rows_the_input_states() -> None:
    """A component no dictionary names has its chemistry in the input file, and the design states it back.

    ``centroid_heme_b`` draws its ligand as SMILES, so the request calls it ``L;G`` and states its own
    ``chem_comp_atom`` and ``chem_comp_bond`` rows. Upstream registers those rows while it reads the file and prints
    them back; restore carries them, so the design's file holds the same chemistry.
    """
    design = restored("centroid_heme_b")
    assert set(design.res_name[design.annotations["atomize"]].tolist()) == {"L;G"}
    assert set(design.categories["chem_comp_atom"]["comp_id"]) == {"L;G"}
    assert set(design.categories["chem_comp_bond"]["comp_id"]) == {"L;G"}
    text = design_cif_text(design)
    assert (
        text.count("\nL;G ")
        == len(design.categories["chem_comp_atom"]["comp_id"]) + len(design.categories["chem_comp_bond"]["comp_id"]) + 1
    ), "one _chem_comp row, one _chem_comp_atom row per atom and one _chem_comp_bond row per bond"


def test_a_motif_placed_inside_its_group_is_fitted_onto_the_design() -> None:
    """An internal coordinate names a seat in a group, so the whole group is fitted onto the design at once.

    The design's own coordinates are untouched; the fit lands in the staged coordinates, which is where upstream's
    per-coordinate-group RMSD metrics read it.
    """
    design = restored("motif_internal_coords_1qjg")
    stated = np.isfinite(design.annotations["condition_InternalCoordinate_1_atom"]).all(axis=-1)
    assert int(stated.sum()) > 0
    groups = design.annotations["condition_CoordinateGroup_1_atom"]
    assert (groups[stated] > 0).all(), "an internal coordinate sits in a group of its own, never the absolute one"
    assert np.isnan(design.annotations["condition_coordinate_1_atom"][stated]).all()
    staged = design.annotations["annotation_coords-with-insertion_1_atom"]
    assert not np.allclose(staged[stated], design.coord[stated])
    assert np.allclose(staged[~stated], design.coord[~stated], equal_nan=True)
    assert set(design.annotations["annotation_src-coordinate-conditioned-region_1_atom"][stated]) != {"."}
