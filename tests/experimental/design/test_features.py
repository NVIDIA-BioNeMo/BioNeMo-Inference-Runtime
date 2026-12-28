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
"""Level 1: the featurizer reproduces every key of the upstream model batch, for each input the upstream pipeline ran.

The batches were collated by the upstream data pipeline from the same inputs (``PROVENANCE.md``). ``featurize`` builds
its batch from the structure and the residue vocabulary alone. One table classifies every key; one test per input
compares all of them under the tolerances frozen below and prints one line per key, which ``pytest -s`` shows.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

from bionemo_ir.data.parsers.annotated_structure import (
    read_annotated_structure,
    realize_segments,
    unconditional_structure,
)
from bionemo_ir.data.schemas import AnnotatedStructure
from bionemo_ir.models.rfproteina import validate_conditions
from bionemo_ir.models.rfproteina.components.features import _vocabulary, batch_identity, featurize
from tests.experimental.design.fixtures import DATA, load_batch, load_tree

# Frozen before the first comparison. Integer, bool and text keys compare exactly; a float key must satisfy
# ``|actual - expected| <= ATOL + RTOL * |expected|`` with NaN equal to NaN. Mirrored in NOTES.md.
ATOL = 1e-6
RTOL = 1e-6

_DETERMINISTIC = "DETERMINISTIC"
_STOCHASTIC = "STOCHASTIC"

_CHAIN_PERMUTATION = "upstream draws a random permutation of the chains; only the partition it induces is defined"
_DEFAULT = "no condition is stated, so every entry holds its default"
_PROTEIN = "protein tokens are not atomized, so no stereocentre is encoded"
_NO_NUCLEIC = "nucleic-acid secondary structure does not apply to a protein"

# key -> (determinism, group, reason). The 28 sequence-probability keys are added by ``_table``.
_KEYS: dict[str, tuple[str, str, str]] = {
    "example_id": (_DETERMINISTIC, "request", "name of the request: the stem of the input file"),
    "task": (_DETERMINISTIC, "request", "name of the request, as example_id"),
    "dataset_name": (_DETERMINISTIC, "request", "dataset label; a file input has none, so upstream writes unknown"),
    "padding_mask": (_DETERMINISTIC, "mask", "a batch of one sample has no padding"),
    "residue_type": (_DETERMINISTIC, "sequence", "vocabulary class of each residue name; <M> for a placeholder"),
    "condition_sequence_1_residue": (_DETERMINISTIC, "sequence", "the mask class everywhere: no sequence is fixed"),
    "supports_local_latent": (_DETERMINISTIC, "sequence", "every residue and placeholder is in the latent alphabet"),
    "token_type": (_DETERMINISTIC, "sequence", "protein, for the 20 amino acids and for a placeholder"),
    "tok_idx": (_DETERMINISTIC, "index", "token number: one token per residue"),
    "chain_iid": (_STOCHASTIC, "index", _CHAIN_PERMUTATION),
    "molecule_iid": (_STOCHASTIC, "index", _CHAIN_PERMUTATION),
    "molecule_entity_id": (
        _DETERMINISTIC,
        "index",
        "chains of one sequence share an entity; a masked chain is its own",
    ),
    "condition_index-group_1_token": (_DETERMINISTIC, "index", "one index group per chain; or the file's value"),
    "insertion_source_idx": (_DETERMINISTIC, "index", "no token is unindexed, so none has a source"),
    "coords": (_DETERMINISTIC, "geometry", "centred coordinates in atom37 slots; zero for a placeholder"),
    "centroid_of_atoms_without_coordinate_conditioning": (_DETERMINISTIC, "geometry", "mean of the centred atoms"),
    "is_resolved_mask": (_DETERMINISTIC, "geometry", "every atom of the token has occupancy above 0 and a coordinate"),
    "atom37_mask": (_DETERMINISTIC, "atom37", "slots the residue's atoms occupy, by residue and atom name"),
    "ground_truth_element": (_DETERMINISTIC, "atom37", "atomic number per slot, from the element column"),
    "charge": (_DETERMINISTIC, "atom37", "formal charge per slot, from the file"),
    "element": (_DETERMINISTIC, "atom37", "-1 everywhere: only a sequence-conditioned token exposes its elements"),
    "incident_bond_type_counts": (_DETERMINISTIC, "bonds", "bonds on each slot by type, from the dictionary and links"),
    "bond_mask": (_DETERMINISTIC, "bonds", "empty: the backbone linkage is blanked, and nothing else is bonded"),
    "bond_order": (_DETERMINISTIC, "bonds", "empty, as bond_mask"),
    "is_aromatic": (_DETERMINISTIC, "bonds", "empty, as bond_mask"),
    "token_bond_path_length": (_DETERMINISTIC, "bonds", "distance along the chain, capped by the cutoff"),
    "canonical_polymer_ordering": (_DETERMINISTIC, "bonds", "+1 downstream and -1 upstream of each backbone link"),
    "chirality": (_DETERMINISTIC, "protein constant", _PROTEIN),
    "chiral_frame_atoms": (_DETERMINISTIC, "protein constant", _PROTEIN),
    "chiral_slot_owner": (_DETERMINISTIC, "protein constant", _PROTEIN),
    "tetrahedral_vertices": (_DETERMINISTIC, "protein constant", _PROTEIN),
    "na_ss_pair": (_DETERMINISTIC, "protein constant", _NO_NUCLEIC),
    "na_ss_pair_mask": (_DETERMINISTIC, "protein constant", _NO_NUCLEIC),
    "na_ss_state": (_DETERMINISTIC, "protein constant", _NO_NUCLEIC),
    "na_ss_state_mask": (_DETERMINISTIC, "protein constant", _NO_NUCLEIC),
    "is_in_context_conditioning": (_DETERMINISTIC, "default", "no token is an in-context copy"),
    "loss_weight": (_DETERMINISTIC, "default", "one: no loss weighting at inference"),
    "coord_cond_mask": (_DETERMINISTIC, "default", "no coordinate is conditioned"),
    "condition_secondary-structure_1_residue": (_DETERMINISTIC, "default", _DEFAULT),
    "condition_cath-label_1_residue": (_DETERMINISTIC, "default", "the null label maps to -1 in every class"),
    "condition_ChainCentroid_1_chain": (_DETERMINISTIC, "default", _DEFAULT),
    "condition_coordinate_1_atom": (_DETERMINISTIC, "default", _DEFAULT),
    "condition_InternalCoordinate_1_atom": (_DETERMINISTIC, "default", _DEFAULT),
    "condition_index_1_residue": (_DETERMINISTIC, "default", _DEFAULT),
    "condition_CoordinateGroup_1_atom": (_DETERMINISTIC, "default", _DEFAULT),
    "condition_hotspot_1_atom": (_DETERMINISTIC, "default", _DEFAULT),
    "condition_rasa-binned_1_atom": (_DETERMINISTIC, "default", _DEFAULT),
    "condition_hbond_1_atom": (_DETERMINISTIC, "default", _DEFAULT),
    "condition_pistack_1_atom": (_DETERMINISTIC, "default", _DEFAULT),
    "condition_pication_1_atom": (_DETERMINISTIC, "default", _DEFAULT),
    "condition_saltbridge_1_atom": (_DETERMINISTIC, "default", _DEFAULT),
    "condition_hydrophobic_1_atom": (_DETERMINISTIC, "default", _DEFAULT),
    "condition_metal-coord_1_atom": (_DETERMINISTIC, "default", _DEFAULT),
}
_PROBABILITY_PREFIX = "condition_sequence-probability-"
_PROBABILITY_RESIDUES = (
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL A C G U DA DC DG DT".split()
)
_TEXT_KEYS = ("example_id", "task", "dataset_name")

# case -> input file. Each has a batch that the upstream data pipeline collated from that input.
_INPUTS = {
    "unconditional": "unconditional_spec",
    "partial": "partial_input",
    "partial_all20": "partial_all20_input",
    "unconditional_n37": "unconditional_n37_spec",
    "unconditional_n1": "unconditional_n1_spec",
}


def _table() -> dict[str, tuple[str, str, str]]:
    table = dict(_KEYS)
    for name in _PROBABILITY_RESIDUES:
        table[f"{_PROBABILITY_PREFIX}{name}_1_residue"] = (_DETERMINISTIC, "default", "NaN: no probability is stated")
    return table


def _realized(name: str) -> AnnotatedStructure:
    return realize_segments(read_annotated_structure(DATA / f"{name}.cif.zst"))


def _compare(actual: torch.Tensor, expected: torch.Tensor) -> tuple[bool, str]:
    """Return whether a tensor equals the reference under the frozen tolerances, and its maximum difference."""
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False, f"{tuple(actual.shape)} {actual.dtype} != {tuple(expected.shape)} {expected.dtype}"
    if actual.dtype.is_floating_point:
        if not torch.equal(torch.isnan(actual), torch.isnan(expected)):
            return False, "NaN positions differ"
        finite = ~torch.isnan(expected)
        difference = (actual.double() - expected.double()).abs()[finite]
        largest = float(difference.max()) if difference.numel() else 0.0
        ok = torch.allclose(actual.double(), expected.double(), atol=ATOL, rtol=RTOL, equal_nan=True)
        return ok, f"max_diff={largest:.3g}"
    if actual.dtype == torch.bool:
        count = int((actual != expected).sum())
        return count == 0, f"mismatches={count}"
    difference = (actual.long() - expected.long()).abs()
    largest = int(difference.max()) if difference.numel() else 0
    return largest == 0, f"max_diff={largest}"


def test_the_table_classifies_exactly_the_keys_of_every_upstream_batch() -> None:
    table = _table()
    assert len(table) == 81
    for case in _INPUTS:
        assert set(load_batch(case)) == set(table), case
    assert all(determinism in {_DETERMINISTIC, _STOCHASTIC} for determinism, _, _ in table.values())
    assert all(reason for _, _, reason in table.values())


@pytest.mark.parametrize("case", list(_INPUTS))
def test_every_key_equals_the_upstream_batch(case: str) -> None:
    reference = load_batch(case)
    batch = featurize(_realized(_INPUTS[case]), centering="residue_weighted")
    table = _table()
    assert set(batch) == set(table) - set(_TEXT_KEYS)
    failures = []
    lines = []
    for key in sorted(batch):
        ok, detail = _compare(batch[key], reference[key])
        determinism, group, _ = table[key]
        line = f"{key:58s} {determinism:13s} {group:16s} {'PASS' if ok else 'FAIL'}  {detail}"
        lines.append(line)
        if not ok:
            failures.append(line)
    identity = batch_identity(reference["example_id"][0])
    for key in _TEXT_KEYS:
        ok = identity[key] == reference[key]
        line = f"{key:58s} {_DETERMINISTIC:13s} {'request':16s} {'PASS' if ok else 'FAIL'}  {identity[key]!r}"
        lines.append(line)
        if not ok:
            failures.append(line)
    print(f"\n[{case}] {len(lines)} keys, {len(failures)} failures")
    print("\n".join(lines))
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize("case", list(_INPUTS))
def test_the_batch_has_a_leading_dimension_of_one_and_one_token_per_residue(case: str) -> None:
    structure = _realized(_INPUTS[case])
    batch = featurize(structure)
    n = batch["padding_mask"].shape[1]
    # A placeholder is a residue of one atom, so atoms and residues coincide for it; a real chain counts residues.
    expected = structure.n_atoms if (structure.res_name == "<M>").all() else len(set(structure.res_id.tolist()))
    assert n == expected
    assert batch["padding_mask"].shape == (1, n) and bool(batch["padding_mask"].all())
    for key, value in batch.items():
        assert value.shape[0] == 1, key
        if key != "centroid_of_atoms_without_coordinate_conditioning":
            assert value.shape[1] == n, key
    assert batch["coords"].shape == (1, n, 37, 3) and batch["token_bond_path_length"].shape == (1, n, n)


def test_the_path_cutoff_is_a_parameter_that_the_upstream_cutoff_confirms() -> None:
    """The reference holds the batch for the released cutoff, 64, and for 10; ``None`` reports every distance."""
    structure = _realized("partial_all20_input")
    assert _compare_all(
        featurize(structure, path_length_cutoff=10, centering="residue_weighted"),
        load_tree(DATA / "partial_all20_cutoff10_batch.npz"),
    )
    # Forty residues are within 64, so no cap and the released-cutoff batch are the same.
    assert _compare_all(
        featurize(structure, path_length_cutoff=None, centering="residue_weighted"), load_batch("partial_all20")
    )
    long = featurize(_realized("unconditional_spec"), path_length_cutoff=None)
    assert int(long["token_bond_path_length"].max()) == 99


def _compare_all(batch: dict[str, torch.Tensor], reference: dict) -> bool:
    return all(_compare(batch[key], reference[key])[0] for key in batch) and set(batch) <= set(reference)


def test_the_batch_identity_names_the_request() -> None:
    assert batch_identity("run-3") == {"example_id": ["run-3"], "task": ["run-3"], "dataset_name": ["unknown"]}


# --------------------------------------------------------------------------------------------------------------------
# What the featurizer rejects
# --------------------------------------------------------------------------------------------------------------------


def _select(structure: AnnotatedStructure, keep: np.ndarray) -> AnnotatedStructure:
    """Return the atoms of ``structure`` where ``keep`` is true."""
    return dataclasses.replace(
        structure,
        chain_id=structure.chain_id[keep],
        res_id=structure.res_id[keep],
        ins_code=structure.ins_code[keep],
        res_name=structure.res_name[keep],
        atom_name=structure.atom_name[keep],
        element=structure.element[keep],
        coord=structure.coord[keep],
        hetero=structure.hetero[keep],
        occupancy=structure.occupancy[keep],
        b_factor=structure.b_factor[keep],
        annotations={name: value[keep] for name, value in structure.annotations.items()},
    )


def _with(structure: AnnotatedStructure, **fields: object) -> AnnotatedStructure:
    return dataclasses.replace(structure, **fields)


def _annotated(structure: AnnotatedStructure, name: str, value: np.ndarray) -> AnnotatedStructure:
    return _with(structure, annotations={**structure.annotations, name: value})


def _set_atom(structure: AnnotatedStructure, field: str, residue: int, atom: str, value: object) -> AnnotatedStructure:
    """Return ``structure`` with one atom's ``field`` replaced; the atom is found by residue number and name."""
    index = int(np.flatnonzero((structure.res_id == residue) & (structure.atom_name == atom))[0])
    array = getattr(structure, field).copy()
    if array.dtype.kind == "U":
        array = array.astype(f"<U{max(array.dtype.itemsize // 4, len(str(value)))}")
    array[index] = value
    return _with(structure, **{field: array})


def _atoms_of(structure: AnnotatedStructure, residue: int, *names: str) -> np.ndarray:
    return (structure.res_id == residue) & np.isin(structure.atom_name, names)


@pytest.fixture(scope="module")
def protein() -> AnnotatedStructure:
    return _realized("partial_all20_input")


def test_unsupported_residues_are_named(protein: AnnotatedStructure) -> None:
    # A residue the vocabulary names but does not lay out as one of the twenty keeps its own atom37 layout.
    for name in ("UNK", "NAG"):
        renamed = np.where(protein.res_id == 3, name, protein.res_name)
        with pytest.raises(NotImplementedError, match=f"residue '{name}' is a class of the vocabulary"):
            featurize(_with(protein, res_name=renamed))
    # A modified amino acid keeps a layout of its own, and only the atoms that layout names.
    with pytest.raises(ValueError, match="atoms cannot be represented in atom37: SEP"):
        featurize(_with(protein, res_name=np.where(protein.res_id == 3, "SEP", protein.res_name)))
    # Every other residue is a ligand, and reaches the model as its atoms and the bonds its input states.
    for name in ("ATP", "MSE"):
        renamed = np.where(protein.res_id == 3, name, protein.res_name)
        with pytest.raises(NotImplementedError, match=f"no chem_comp_bond row for the .* atoms of '{name}'"):
            featurize(_with(protein, res_name=renamed))


@pytest.fixture
def rna() -> AnnotatedStructure:
    """A 90-residue RNA pseudoknot, base-pair conditioned, the one scored input family with nucleic acids."""
    return _realized("pseudoknot_w05")


def test_an_rna_chain_is_read_in_its_own_alphabet(rna: AnnotatedStructure) -> None:
    """A nucleic acid is a token like a protein residue, in the RNA alphabet and linked by its phosphodiester bond."""
    batch = featurize(rna)
    assert batch["token_type"][0].tolist() == [1] * 90
    assert batch["residue_type"][0].unique().tolist() == [_vocabulary().index["A"]]
    # Slot 1 holds the reference atom of the residue, which for RNA is C1'; the backbone link runs O3' to P.
    assert bool(batch["atom37_mask"][0][:, _vocabulary().slots[("A", "C1'")]].all())
    ordering = batch["canonical_polymer_ordering"][0]
    assert int(ordering[1][0]) == 1 and int(ordering[0][1]) == -1
    without_link_atom = _select(rna, ~((rna.res_id == 30) & (rna.atom_name == "P")))
    with pytest.raises(ValueError, match="lacks the backbone atom O3' or P"):
        featurize(without_link_atom)


def test_a_base_pair_condition_states_the_pairs_and_the_loops(rna: AnnotatedStructure) -> None:
    """``condition_basepair_2_residue`` names two residues the design holds paired; a loop states its whole row."""
    batch = featurize(rna)
    pair, mask = batch["na_ss_pair"][0], batch["na_ss_pair_mask"][0]
    state, state_mask = batch["na_ss_state"][0], batch["na_ss_state_mask"][0]
    assert pair.shape == (90, 90) and pair.dtype == torch.int16
    # The input pairs 74 residues and holds the rest to be unpaired loops.
    assert int(pair.sum()) == 74
    loops = state == 2
    assert torch.equal(state_mask, state != 0)
    assert bool(mask[loops].all()) and bool(mask[:, loops].all())
    assert int(mask.sum()) == 74 + int(loops.sum()) * 180 - int(loops.sum()) ** 2
    # A pair whose two atoms are not both the first atom of their token is not a pair of tokens, as upstream reads it.
    inner = {"idx0": ["1"], "idx1": ["14"], "val0": ["1"]}
    moved = _with(rna, categories={**rna.categories, "condition_basepair_2_residue": inner})
    assert int(featurize(moved)["na_ss_pair"][0].sum()) == 0


def test_a_nucleic_secondary_structure_state_outside_its_values_is_rejected(rna: AnnotatedStructure) -> None:
    column = "condition_na-ss-state_1_residue"
    with pytest.raises(ValueError, match=rf"{column} holds \[3\], outside its values"):
        featurize(_annotated(rna, column, np.full(rna.n_atoms, 3)))


def test_a_second_chain_is_its_own_molecule(protein: AnnotatedStructure) -> None:
    """Splitting one chain in two keeps every token, and gives the second chain its own ids and nothing joining it.

    The two halves hold different sequences, so each is an entity of its own even before the masked sequence of each
    takes a private one. Upstream draws the chain and molecule ids at random, so only their partition is checked;
    these are the values this module assigns.
    """
    batch = featurize(_with(protein, chain_id=np.where(protein.res_id > 20, "B", protein.chain_id)))
    one = featurize(protein)
    assert torch.equal(batch["residue_type"], one["residue_type"])
    assert torch.equal(batch["tok_idx"], one["tok_idx"])
    split = [0] * 20 + [1] * 20
    for key in ("chain_iid", "molecule_iid", "condition_index-group_1_token"):
        assert batch[key][0].tolist() == split, key
        assert one[key][0].tolist() == [0] * 40, key
    assert batch["molecule_entity_id"][0].tolist() == [2] * 20 + [3] * 20
    # Nothing crosses the boundary: the peptide bond, its ordering and the bond path are all gone.
    assert int(one["token_bond_path_length"][0][19][20]) == 1
    assert int(batch["token_bond_path_length"][0][19][20]) == 0
    assert int(one["canonical_polymer_ordering"][0][19][20]) == -1
    assert int(batch["canonical_polymer_ordering"][0][19][20]) == 0


def test_two_chains_of_one_sequence_share_an_entity(protein: AnnotatedStructure) -> None:
    """A chain is a copy of another when it holds the same residues, and only while the input fixes both sequences."""
    half = np.flatnonzero(protein.res_id <= 20)
    both = _select(protein, np.concatenate([half, half]))
    doubled = _with(both, chain_id=np.array(["A"] * len(half) + ["B"] * len(half)))
    fixed = _annotated(doubled, "condition_sequence_1_residue", doubled.res_name)
    assert len(set(featurize(fixed)["molecule_entity_id"][0].tolist())) == 1
    # Mask one chain and it can no longer be a copy, so it leaves the entity it shared.
    masked = np.where(doubled.chain_id == "B", "<M>", doubled.res_name).astype("<U3")
    entities = featurize(_annotated(doubled, "condition_sequence_1_residue", masked))["molecule_entity_id"][0]
    assert len(set(entities.tolist())) == 2


def test_a_chain_is_numbered_by_its_identifier_not_by_its_place_in_the_file(protein: AnnotatedStructure) -> None:
    """The tokens keep file order, as upstream leaves them, while the index group and the entity sort by identifier."""
    batch = featurize(_with(protein, chain_id=np.where(protein.res_id > 20, "A", "B")))
    in_order = featurize(_with(protein, chain_id=np.where(protein.res_id > 20, "B", "A")))
    assert torch.equal(batch["residue_type"], in_order["residue_type"])
    # Chain B is listed first and sorts second, so it takes the second index group and the second entity.
    assert batch["condition_index-group_1_token"][0].tolist() == [1] * 20 + [0] * 20
    assert batch["molecule_entity_id"][0].tolist() == [3] * 20 + [2] * 20
    assert in_order["molecule_entity_id"][0].tolist() == [2] * 20 + [3] * 20


def test_interleaved_chains_are_rejected(protein: AnnotatedStructure) -> None:
    """The module reads the atoms of a residue as adjacent, which interleaving two chains breaks."""
    with pytest.raises(NotImplementedError, match="are not contiguous"):
        featurize(_with(protein, chain_id=np.where(protein.res_id % 2 == 0, "B", "A")))


def test_a_gap_in_the_residue_numbers_is_kept(protein: AnnotatedStructure) -> None:
    """A residue number may rise by more than one. The two sides are not bonded, and the gap counts in the path.

    The all-atom motif inputs are discontiguous by design: a motif states a few residues of a native structure and
    the numbers they carry there. Upstream builds no peptide bond across such a gap and lets the bond-path feature
    count the residues the gap stands for, which is what a kept gap means everywhere else in this module.
    """
    batch = featurize(_select(protein, protein.res_id != 20))
    whole = featurize(protein)
    path = batch["token_bond_path_length"][0]
    assert path.shape == (39, 39)
    # Residues 19 and 21 are the 19th and 20th tokens and are two apart, not one.
    assert int(path[18][19]) == 2
    assert int(whole["token_bond_path_length"][0][18][19]) == 1
    # No bond and no polymer ordering joins them, and the C of residue 19 lost the peptide bond it had.
    ordering = batch["canonical_polymer_ordering"][0]
    assert int(ordering[18][19]) == 0 and int(whole["canonical_polymer_ordering"][0][18][19]) == -1
    counts = batch["incident_bond_type_counts"][0]
    assert int(counts[18].sum()) == int(whole["incident_bond_type_counts"][0][18].sum()) - 1


def test_a_chain_break_is_rejected(protein: AnnotatedStructure) -> None:
    without_link_atom = _select(protein, ~_atoms_of(protein, 30, "N"))
    with pytest.raises(ValueError, match="lacks the backbone atom C or N"):
        featurize(without_link_atom)
    decreasing = _with(protein, res_id=protein.res_id[::-1].copy())
    with pytest.raises(ValueError, match="must not decrease"):
        featurize(decreasing)


def test_a_residue_without_its_reference_atom_is_rejected(protein: AnnotatedStructure) -> None:
    with pytest.raises(ValueError, match="reference atom CA"):
        featurize(_select(protein, ~_atoms_of(protein, 10, "CA")))


def test_an_unindexed_residue_without_its_reference_atom_is_built(protein: AnnotatedStructure) -> None:
    """Upstream asks for the reference atom of the indexed residues only, so an unindexed motif may be a few atoms."""
    stripped = _select(protein, ~_atoms_of(protein, 10, "CA"))
    with pytest.raises(ValueError, match="reference atom CA"):
        featurize(stripped)
    is_motif = np.isin(np.arange(stripped.n_atoms), np.flatnonzero(stripped.res_id == 10))
    batch = featurize(_annotated(stripped, "condition_index_1_residue", ~is_motif))
    assert int(batch["is_in_context_conditioning"].sum()) == 1
    # The residue keeps the atoms it states and holds nothing in slot 1.
    last = int(batch["padding_mask"][0].sum()) - 1
    assert not batch["atom37_mask"][0, last, 1]
    assert int(batch["atom37_mask"][0, last].sum()) == int(is_motif.sum())


def test_sparse_neighbors_keep_their_offset_without_a_backbone_link(protein: AnnotatedStructure) -> None:
    """Two adjacent unindexed tokens may each specify just one side-chain atom."""
    piece = np.isin(protein.res_id, [1, 2])
    sparse = _select(protein, ~piece | (protein.atom_name == "CB"))
    batch = featurize(_annotated(sparse, "condition_index_1_residue", ~np.isin(sparse.res_id, [1, 2])))

    assert int(batch["is_in_context_conditioning"].sum()) == 2
    assert batch["token_bond_path_length"][0, -2, -1] == 1
    assert batch["canonical_polymer_ordering"][0, -2, -1] == 0
    assert not batch["incident_bond_type_counts"][0, -2:].any()


def test_numeric_charges_override_the_cif_column(protein: AnnotatedStructure) -> None:
    """Features and restoration read explicit numeric charges first."""
    structure = _annotated(protein, "pdbx_formal_charge", np.full(protein.n_atoms, "?"))
    assert not featurize(structure)["charge"].any()
    structure = _annotated(structure, "charge", np.ones(protein.n_atoms, dtype=np.int64))
    batch = featurize(structure)
    assert (batch["charge"][batch["atom37_mask"]] == 1).all()


def test_an_unindexed_insertion_flag_is_read_and_dropped_and_an_atomize_flag_must_be_a_flag(
    protein: AnnotatedStructure,
) -> None:
    flags = np.zeros(protein.n_atoms, dtype=bool)
    flags[3] = True
    plain = featurize(protein)
    flagged = featurize(_annotated(protein, "is_unindexed_insertion", flags))
    assert all(_compare(flagged[key], plain[key])[0] for key in plain)
    assert featurize(_annotated(protein, "atomize", np.zeros(protein.n_atoms, dtype=np.int64)))["padding_mask"].all()
    for column in (np.full(protein.n_atoms, 2), np.zeros(protein.n_atoms, dtype=np.float64)):
        with pytest.raises(ValueError, match="atomize must be one flag per atom"):
            featurize(_annotated(protein, "atomize", column))


def test_atoms_the_residue_does_not_have_are_rejected(protein: AnnotatedStructure) -> None:
    with pytest.raises(ValueError, match="atom37: ALA:XYZ"):
        featurize(_set_atom(protein, "atom_name", 1, "CB", "XYZ"))
    with pytest.raises(ValueError, match="two atoms with the same name"):
        featurize(_set_atom(protein, "atom_name", 1, "CB", "CA"))
    with pytest.raises(ValueError, match="element 'XX' names no element"):
        featurize(_set_atom(protein, "element", 1, "CB", "XX"))
    with pytest.raises(ValueError, match="more than one residue name"):
        featurize(_with(protein, res_name=np.where(_atoms_of(protein, 4, "CA"), "GLY", protein.res_name)))


def test_an_atom_the_structure_never_resolved_keeps_its_nan(protein: AnnotatedStructure) -> None:
    """A real atom without a coordinate reaches the batch as a NaN in its own slot, as upstream's does.

    Upstream keeps such an atom: the slot stays inside ``atom37_mask``, the coordinate stays NaN, the token is marked
    unresolved, and the atom leaves the mean the coordinates are centred on. The four `ppi_*` benchmark inputs with
    unresolved side chains pin all four facts; this test states them on one atom of the fixture.
    """
    residue, atom = 7, "CB"
    index = int(np.flatnonzero(_atoms_of(protein, residue, atom))[0])
    unresolved = _set_atom(protein, "coord", residue, atom, np.nan)
    batch, reference = featurize(unresolved), featurize(protein)
    starts = np.flatnonzero(np.concatenate([[True], protein.res_id[1:] != protein.res_id[:-1]]))
    token = int(np.flatnonzero(protein.res_id[starts] == residue)[0])
    slot = int(_vocabulary().slots[(str(protein.res_name[index]), atom)])

    assert bool(batch["atom37_mask"][0, token, slot])
    assert bool(torch.isnan(batch["coords"][0, token, slot]).all())
    assert not bool(batch["is_resolved_mask"][0, token])
    assert bool(reference["is_resolved_mask"][0, token])
    # That token is the only one the missing coordinate marks unresolved, and its slot the only NaN.
    changed = batch["is_resolved_mask"] != reference["is_resolved_mask"]
    assert changed.sum() == 1 and bool(changed[0, token])
    assert int(torch.isnan(batch["coords"]).any(dim=-1).sum()) == 1
    # The centre drops the atom rather than becoming NaN, so every other coordinate stays finite and near its own.
    moved = (batch["coords"] - reference["coords"])[~torch.isnan(batch["coords"])]
    assert bool(torch.isfinite(moved).all())


def test_a_one_residue_chain_keeps_its_terminal_oxygen(protein: AnnotatedStructure) -> None:
    """A chain of one residue is a free amino acid, and upstream leaves its OXT alone.

    Only a chain of more than one residue loses the oxygen, because only there is it the end of a polymer. The
    upstream batch of `mcsa_37/M0717_1X7D`, a free ornithine beside a protein chain, pins this.
    """
    alone = featurize(_select(protein, protein.res_id == 40))
    assert int(alone["padding_mask"].shape[1]) == 1
    oxt = int(_vocabulary().slots[("ALA", "OXT")])
    assert bool(alone["atom37_mask"][0, 0, oxt])
    assert int(alone["ground_truth_element"][0, 0, oxt]) == 8
    # The same residue inside the chain loses it, because there the oxygen is the end of a polymer.
    assert not bool(featurize(protein)["atom37_mask"][0, 39, oxt])


def test_an_empty_structure_is_rejected(protein: AnnotatedStructure) -> None:
    with pytest.raises(ValueError, match="no atoms"):
        featurize(_select(protein, np.zeros(protein.n_atoms, dtype=bool)))
    hydrogens_only = _with(protein, element=np.full(protein.n_atoms, "H"))
    with pytest.raises(ValueError, match="no atoms remain"):
        featurize(hydrogens_only)


def test_segments_are_rejected_unless_realized() -> None:
    with pytest.raises(ValueError, match="not realized"):
        featurize(unconditional_structure(10))


def test_a_placeholder_must_come_from_a_realized_segment(protein: AnnotatedStructure) -> None:
    """Placeholders stand beside explicit residues, but only the ones realization made."""
    mixed = _with(protein, res_name=np.where(protein.res_id == 1, "<M>", protein.res_name))
    with pytest.raises(ValueError, match="placeholder atom named UNK"):
        featurize(mixed)
    with pytest.raises(ValueError, match="placeholder atom named UNK"):
        featurize(_with(protein, res_name=np.full(protein.n_atoms, "<M>")))


#: Each interaction condition, the largest value it may take, and whether the file states it as a flag.
_INTERACTION_COLUMNS = [
    ("condition_hbond_1_atom", 3, False),
    ("condition_pistack_1_atom", 1, True),
    ("condition_pication_1_atom", 3, False),
    ("condition_saltbridge_1_atom", 2, False),
    ("condition_hydrophobic_1_atom", 1, True),
    ("condition_metal-coord_1_atom", 2, False),
]


@pytest.mark.parametrize(("column", "largest", "is_flag"), _INTERACTION_COLUMNS)
def test_an_interaction_condition_lands_in_the_atom37_slot_of_its_atom(
    protein: AnnotatedStructure, column: str, largest: int, is_flag: bool
) -> None:
    """An interaction condition names the part an atom plays in a contact, and travels atom by atom like a hotspot."""
    stated = np.where(_atoms_of(protein, 4, "CA"), largest, 0) + np.where(_atoms_of(protein, 7, "N"), 1, 0)
    batch = featurize(_annotated(protein, column, stated.astype(bool) if is_flag else stated))
    value = batch[column][0]
    slots = _vocabulary().slots
    assert value.dtype == (torch.bool if is_flag else torch.int16)
    assert int(value[3][slots[protein.res_name[protein.res_id == 4][0], "CA"]]) == largest
    assert int(value[6][slots[protein.res_name[protein.res_id == 7][0], "N"]]) == 1
    assert int((value != 0).sum()) == 2
    assert not featurize(protein)[column][0].any()


@pytest.mark.parametrize(("column", "largest", "is_flag"), _INTERACTION_COLUMNS)
def test_an_interaction_condition_outside_its_values_is_rejected(
    protein: AnnotatedStructure, column: str, largest: int, is_flag: bool
) -> None:
    """The model reads the value as a class of its own, so one the condition does not define raises."""
    if is_flag:
        pytest.skip(f"{column} is a flag, which no value can leave")
    with pytest.raises(ValueError, match=rf"{column} holds \[{largest + 1}\], outside its values"):
        featurize(_annotated(protein, column, np.where(_atoms_of(protein, 4, "CA"), largest + 1, 0)))


@pytest.mark.parametrize(("column", "largest", "is_flag"), _INTERACTION_COLUMNS)
def test_an_interaction_condition_on_an_atom_without_an_atom37_slot_is_rejected(
    column: str, largest: int, is_flag: bool
) -> None:
    """A placeholder has no slot, so a condition set on it would be dropped without a sign."""
    structure = _realized("unconditional_spec")
    stated = np.zeros(structure.n_atoms, dtype=bool if is_flag else np.int64)
    stated[2] = True if is_flag else largest
    with pytest.raises(NotImplementedError, match=f"{column} is set on 1 atoms with no atom37 slot"):
        featurize(_annotated(structure, column, stated))


def test_a_secondary_structure_state_reaches_its_token(protein: AnnotatedStructure) -> None:
    """The state is one per residue -- none, helix, sheet, loop or not a protein -- and the token keeps it."""
    column = "condition_secondary-structure_1_residue"
    stated = np.where(protein.res_id == 4, 1, 0) + np.where(protein.res_id == 7, 4, 0)
    state = featurize(_annotated(protein, column, stated))[column][0]
    assert state.dtype == torch.int16 and state.shape == (40,)
    assert state.tolist() == [0, 0, 0, 1, 0, 0, 4] + [0] * 33
    assert not featurize(protein)[column][0].any()
    # The state belongs to a residue, so its atoms have to agree on it, and it is one of the five.
    uneven = np.where(_atoms_of(protein, 3, "CA"), 1, 0)
    with pytest.raises(ValueError, match=f"{column} differs between the atoms of one residue"):
        featurize(_annotated(protein, column, uneven))
    with pytest.raises(ValueError, match=rf"{column} holds \[5\], outside its values"):
        featurize(_annotated(protein, column, np.where(protein.res_id == 4, 5, 0)))


@pytest.mark.parametrize("column", ["condition_ChainCentroid_1_chain", "condition_ChainCentroid_1_atom"])
def test_a_chain_centroid_is_read_under_either_name_and_is_all_or_nothing(
    protein: AnnotatedStructure, column: str
) -> None:
    """The condition states where a chain's centroid should end up, under the new key name or the old one."""
    target = np.array([10.0, -4.0, 2.0])
    annotated = _annotated(protein, column, np.broadcast_to(target, (protein.n_atoms, 3)).copy())
    batch = featurize(annotated)
    validate_conditions(batch)
    centroid = batch["condition_ChainCentroid_1_chain"][0]
    assert centroid.shape == (40, 3) and centroid.dtype == torch.float32
    # Default atom_mean centering shifts the target by the same coordinate frame origin as the coordinates.
    alpha = int(np.flatnonzero(protein.atom_name == "CA")[0])
    coord_origin = protein.coord[alpha] - batch["coords"][0, 0, 1].numpy().astype(np.float64)
    assert torch.allclose(centroid, torch.as_tensor(target - coord_origin, dtype=torch.float32), atol=1e-4)
    # residue_weighted centering puts the weighted mean of the targets at the origin, so one target becomes zero.
    rw_centroid = featurize(annotated, centering="residue_weighted")["condition_ChainCentroid_1_chain"][0]
    assert torch.allclose(rw_centroid, torch.zeros(1), atol=1e-5)
    assert bool(torch.isnan(featurize(protein)["condition_ChainCentroid_1_chain"]).all())
    # Upstream holds the condition to every atom of every chain or none.
    partial = np.full((protein.n_atoms, 3), np.nan)
    partial[_atoms_of(protein, 1, "CA")] = target
    with pytest.raises(ValueError, match="upstream holds it to every atom of every chain or none"):
        featurize(_annotated(protein, column, partial))


def test_an_absolute_coordinate_condition_lands_in_its_slot_and_moves_the_centre(
    protein: AnnotatedStructure,
) -> None:
    """``condition_coordinate_1_atom`` fixes an atom where the input puts it, in the frame the structure is centred on.

    The frame is the one thing the condition shares with the structure, so centring moves onto the conditioned atoms:
    their mean becomes the origin, and the centroid feature reports where the rest of the structure sits around them.
    """
    fixed = protein.res_id == 4
    absolute = np.where(fixed[:, None], protein.coord, np.nan)
    batch = featurize(_annotated(protein, "condition_coordinate_1_atom", absolute))
    slots = batch["atom37_mask"][0][3]  # residue 4 is the fourth token
    condition = batch["condition_coordinate_1_atom"][0]
    expected = torch.zeros_like(batch["atom37_mask"][0])
    expected[3] = slots
    assert torch.equal(~torch.isnan(condition).all(dim=-1), expected)
    # Group 0 is derived for exactly those atoms, and the token carries the coordinate-condition flag.
    assert torch.equal(batch["condition_CoordinateGroup_1_atom"][0] == 0, ~torch.isnan(condition).all(dim=-1))
    assert batch["coord_cond_mask"][0].tolist() == [False, False, False, True] + [False] * 36
    # The condition equals the coordinates the batch holds, and those atoms are centred on the origin.
    assert torch.allclose(condition[3][slots], batch["coords"][0][3][slots], atol=1e-4)
    assert torch.allclose(condition[3][slots].mean(dim=0), torch.zeros(3), atol=1e-3)
    assert not torch.allclose(batch["centroid_of_atoms_without_coordinate_conditioning"][0], torch.zeros(3), atol=1e-3)


def test_a_coordinate_group_of_zero_must_name_the_absolute_condition(protein: AnnotatedStructure) -> None:
    """Group 0 means "absolute", so a file that states it where no coordinate is fixed describes two different things."""
    group = np.where(protein.res_id == 4, 0, -1)
    with pytest.raises(ValueError, match="group 0 is the absolute condition"):
        featurize(_annotated(protein, "condition_CoordinateGroup_1_atom", group))


def test_an_absolute_coordinate_condition_must_be_whole(protein: AnnotatedStructure) -> None:
    """One axis of an atom alone is neither set nor unset, so it is rejected rather than read as either."""
    absolute = np.full((protein.n_atoms, 3), np.nan)
    absolute[np.flatnonzero(protein.res_id == 4)[0], 0] = 1.0
    with pytest.raises(ValueError, match="finite on all three axes"):
        featurize(_annotated(protein, "condition_coordinate_1_atom", absolute))


def test_sequence_probability_conditions_round_trip_and_validate(protein: AnnotatedStructure) -> None:
    ala_col = "condition_sequence-probability-ALA_1_residue"
    gly_col = "condition_sequence-probability-GLY_1_residue"
    res1 = protein.res_id == 1
    res2 = protein.res_id == 2

    def _prob(mask: np.ndarray | None = None, value: float = 0.0) -> np.ndarray:
        col = np.full(protein.n_atoms, np.nan, dtype=np.float32)
        if mask is not None:
            col[mask] = value
        return col

    # Unset (all NaN) passes and leaves NaN on unconditioned residues.
    batch_unset = featurize(_annotated(protein, ala_col, _prob()))
    assert batch_unset["padding_mask"].shape[1] == 40
    assert torch.isnan(batch_unset[ala_col][0]).all()

    # Soft probabilities on unconditioned residue 1 are preserved verbatim in float32.
    soft = _with(protein, annotations={**protein.annotations, ala_col: _prob(res1, 0.7), gly_col: _prob(res1, 0.3)})
    batch_soft = featurize(soft)
    assert float(batch_soft[ala_col][0, 0]) == pytest.approx(0.7)
    assert float(batch_soft[gly_col][0, 0]) == pytest.approx(0.3)
    assert torch.isnan(batch_soft[ala_col][0, 1])

    # Sequence-conditioned residue 2 canonicalizes to one-hot and accepts agreeing probabilities.
    res2_name = str(protein.res_name[np.flatnonzero(res2)[0]])
    res2_col = f"condition_sequence-probability-{res2_name}_1_residue"
    seq_cond = np.where(res2, res2_name, "<M>")
    agreed = _with(
        protein,
        annotations={**protein.annotations, "condition_sequence_1_residue": seq_cond, res2_col: _prob(res2, 1.0)},
    )
    batch_agreed = featurize(agreed)
    assert float(batch_agreed[res2_col][0, 1]) == 1.0

    # Conflicting probability on a fixed residue raises ValueError.
    conflicted = _with(
        protein,
        annotations={**protein.annotations, "condition_sequence_1_residue": seq_cond, res2_col: _prob(res2, 0.5)},
    )
    with pytest.raises(ValueError, match="conflicts with condition_sequence_1_residue"):
        featurize(conflicted)

    # Out-of-range and intra-residue inconsistent probabilities raise ValueError.
    with pytest.raises(ValueError, match=r"in \[0, 1\]"):
        featurize(_annotated(protein, ala_col, _prob(res1, 1.2)))

    inconsistent = _prob()
    res1_idx = np.flatnonzero(res1)
    inconsistent[res1_idx[0]] = 0.4
    inconsistent[res1_idx[1]] = 0.6
    with pytest.raises(ValueError, match="differs between the atoms of one residue"):
        featurize(_annotated(protein, ala_col, inconsistent))


def test_other_annotations_the_featurizer_does_not_cover_are_rejected(protein: AnnotatedStructure) -> None:
    flags = np.zeros(protein.n_atoms, dtype=bool)
    flags[3] = True
    with pytest.raises(NotImplementedError, match=r"atomize on \['ALA'\], residues of the vocabulary"):
        featurize(_annotated(protein, "atomize", flags))
    with pytest.raises(NotImplementedError, match="condition column 'condition_unheard_1_atom'"):
        featurize(_annotated(protein, "condition_unheard_1_atom", np.zeros(protein.n_atoms, dtype=np.int64)))
    altloc = np.full(protein.n_atoms, ".")
    altloc[7] = "B"
    with pytest.raises(NotImplementedError, match="alternate locations"):
        featurize(_annotated(protein, "label_alt_id", altloc))
    with pytest.raises(NotImplementedError, match="struct_conn lacks"):
        featurize(_with(protein, categories={"struct_conn": {"id": ["x"]}}))
    with pytest.raises(NotImplementedError, match="pair annotation 'condition_unheard_2_atom'"):
        featurize(_with(protein, categories={"condition_unheard_2_atom": {"idx0": ["0"]}}))
    # The pair distance of atomworks reaches no feature of this model, so it is dropped as upstream drops it.
    pair = {"idx0": ["0"], "idx1": ["1"], "val0": ["4.5"]}
    assert featurize(_with(protein, categories={"condition_distance_2_atom": pair}))["padding_mask"].shape[1] == 40


def test_a_struct_conn_link_is_built_or_named(protein: AnnotatedStructure) -> None:
    """A link between two atoms the input states becomes a bond; one this module cannot place raises.

    A file may restate the peptide bonds, which the residue order already builds, and the motif inputs do. A link
    into a placeholder is such a restatement: the residue it names has no atoms of its own.
    """

    def link(**changes: str) -> AnnotatedStructure:
        row = {
            "conn_type_id": "covale",
            "ptnr1_label_asym_id": "A",
            "ptnr2_label_asym_id": "A",
            "ptnr1_label_seq_id": "1",
            "ptnr2_label_seq_id": "2",
            "ptnr1_label_atom_id": "C",
            "ptnr2_label_atom_id": "N",
        } | changes
        return _with(protein, categories={"struct_conn": {name: [value] for name, value in row.items()}})

    plain = featurize(protein)
    restated = featurize(link())
    assert torch.equal(restated["bond_mask"], plain["bond_mask"])
    assert torch.equal(restated["token_bond_path_length"], plain["token_bond_path_length"])
    # A link the chain does not already have joins the two tokens it names, which shortens the path between them.
    joined = featurize(link(ptnr1_label_atom_id="CB", ptnr2_label_seq_id="7", ptnr2_label_atom_id="CB"))
    assert bool(joined["bond_mask"][0, 0, 6]) and not bool(plain["bond_mask"][0, 0, 6])
    assert int(joined["token_bond_path_length"][0, 0, 6]) == 1
    assert int(plain["token_bond_path_length"][0, 0, 6]) == 6
    with pytest.raises(NotImplementedError, match="states a disulf link"):
        featurize(link(conn_type_id="disulf"))
    with pytest.raises(NotImplementedError, match="does not both state"):
        featurize(link(ptnr1_label_atom_id="SG"))
    with pytest.raises(NotImplementedError, match="does not both state"):
        featurize(link(ptnr2_label_asym_id="B"))


def test_a_fixed_residue_is_read_from_the_sequence_condition(protein: AnnotatedStructure) -> None:
    """``condition_sequence_1_residue`` fixes a residue, and only a fixed token exposes its elements."""
    column = "condition_sequence_1_residue"
    stated = np.where(protein.res_id <= 2, protein.res_name, "<M>").astype("<U3")
    batch = featurize(_annotated(protein, column, stated))
    vocabulary = _vocabulary()
    fixed = torch.tensor([True, True] + [False] * 38)
    assert (batch[column][0] != vocabulary.index["<M>"]).tolist() == fixed.tolist()
    assert torch.equal(batch[column][0][fixed], batch["residue_type"][0][fixed])
    # A probability is the one-hot of the residue where it is fixed, and NaN where it is not.
    first = batch[f"condition_sequence-probability-{protein.res_name[0]}_1_residue"][0]
    assert float(first[0]) == 1.0 and bool(torch.isnan(first[2]))
    assert float(batch["condition_sequence-probability-TRP_1_residue"][0][1]) == 0.0
    # Elements are exposed for a fixed token only, and the ground truth holds them for every token.
    assert (batch["element"][0] >= 0).any(dim=1).tolist() == fixed.tolist()
    assert (batch["ground_truth_element"][0] > 0).any(dim=1).all()
    assert int(batch["molecule_entity_id"][0][0]) == 1
    assert int(featurize(_annotated(protein, column, protein.res_name))["molecule_entity_id"][0][0]) == 0


def test_a_coordinate_group_and_an_internal_coordinate_land_in_their_atom37_slots(
    protein: AnnotatedStructure,
) -> None:
    """Both columns are per-atom and the batch holds them by atom37 slot, so they travel atom by atom."""
    group = np.where(protein.res_id == 4, 7, -1)
    internal = np.where(protein.res_id[:, None] == 4, np.array([1.5, -2.5, 3.5]), np.nan)
    batch = featurize(
        _annotated(
            _annotated(protein, "condition_CoordinateGroup_1_atom", group),
            "condition_InternalCoordinate_1_atom",
            internal,
        )
    )
    slots = batch["atom37_mask"][0][3]  # residue 4 is the fourth token
    assert torch.equal(batch["condition_CoordinateGroup_1_atom"][0][3] == 7, slots)
    assert torch.equal(~torch.isnan(batch["condition_InternalCoordinate_1_atom"][0][3]).all(dim=-1), slots)
    assert torch.allclose(batch["condition_InternalCoordinate_1_atom"][0][3][slots][0], torch.tensor([1.5, -2.5, 3.5]))
    # No other token carries either condition.
    assert int((batch["condition_CoordinateGroup_1_atom"][0] >= 0).sum()) == int(slots.sum())
    assert int((~torch.isnan(batch["condition_InternalCoordinate_1_atom"][0]).all(dim=-1)).sum()) == int(slots.sum())


def test_a_hotspot_lands_in_the_atom37_slot_of_its_atom(protein: AnnotatedStructure) -> None:
    """A hotspot names the atoms of a target the binder has to touch, and travels atom by atom like a coordinate."""
    column = "condition_hotspot_1_atom"
    stated = _atoms_of(protein, 4, "CA", "CB") | _atoms_of(protein, 7, "N")
    batch = featurize(_annotated(protein, column, stated))
    hotspot = batch[column][0]
    slots = _vocabulary().slots
    name_of = {4: protein.res_name[protein.res_id == 4][0], 7: protein.res_name[protein.res_id == 7][0]}
    assert int(hotspot.sum()) == 3
    assert hotspot[3][slots[name_of[4], "CA"]] and hotspot[3][slots[name_of[4], "CB"]]
    assert hotspot[6][slots[name_of[7], "N"]]
    # Residues 4 and 7 are the fourth and seventh tokens; no other token carries a hotspot.
    assert int(hotspot[3].sum()) == 2 and int(hotspot[6].sum()) == 1
    assert not featurize(protein)[column][0].any()


def test_a_cath_label_becomes_the_three_class_ids_of_its_levels(protein: AnnotatedStructure) -> None:
    """A CATH code reaches the model as class, architecture and topology ids: its place in each level's table."""
    column = "condition_cath-label_1_residue"
    stated = np.full(protein.n_atoms, "2.60.40.10")
    label = featurize(_annotated(protein, column, stated))[column][0]
    assert label.shape == (40, 3)
    assert label.unique(dim=0).tolist() == [[1, 22, 608]]
    # A level the request leaves open names no code of its table, so it reaches the model as no conditioning.
    partial = featurize(_annotated(protein, column, np.full(protein.n_atoms, "2.60.x.x")))[column][0]
    assert partial.unique(dim=0).tolist() == [[1, 22, -1]]
    null = featurize(_annotated(protein, column, np.full(protein.n_atoms, "x.x.x.x")))[column][0]
    assert null.unique(dim=0).tolist() == [[-1, -1, -1]]
    assert torch.equal(null, featurize(protein)[column][0])
    # An unseen code is the null of its level too, as upstream reads it.
    unseen = featurize(_annotated(protein, column, np.full(protein.n_atoms, "9.99.99.99")))[column][0]
    assert unseen.unique(dim=0).tolist() == [[-1, -1, -1]]
    # The label belongs to a residue, so its atoms have to agree on it.
    uneven = np.where(_atoms_of(protein, 3, "CA"), "1.10.8.10", "x.x.x.x")
    with pytest.raises(ValueError, match=f"{column} differs between the atoms of one residue"):
        featurize(_annotated(protein, column, uneven))


def test_a_rasa_bin_lands_in_the_atom37_slot_of_its_atom(protein: AnnotatedStructure) -> None:
    """RASA bins how exposed to solvent an atom is, and travels atom by atom like a hotspot."""
    column = "condition_rasa-binned_1_atom"
    stated = np.where(_atoms_of(protein, 4, "CA"), 1, 0) + np.where(_atoms_of(protein, 7, "N"), 3, 0)
    batch = featurize(_annotated(protein, column, stated))
    rasa = batch[column][0]
    slots = _vocabulary().slots
    assert rasa.dtype == torch.int16
    assert int(rasa[3][slots[protein.res_name[protein.res_id == 4][0], "CA"]]) == 1
    assert int(rasa[6][slots[protein.res_name[protein.res_id == 7][0], "N"]]) == 3
    assert int((rasa != 0).sum()) == 2
    assert not featurize(protein)[column][0].any()
    # The model reads the bin as a number, so a value that is not one of the four bins raises.
    with pytest.raises(ValueError, match="condition_rasa-binned_1_atom holds \\[7\\], outside its values"):
        featurize(_annotated(protein, column, np.where(_atoms_of(protein, 4, "CA"), 7, 0)))


def test_a_condition_on_an_atom_without_an_atom37_slot_is_rejected() -> None:
    """A placeholder has no slot, so a per-atom condition set on it would be dropped without a sign."""
    structure = _realized("unconditional_spec")
    group = np.full(structure.n_atoms, -1)
    group[2] = 7
    with pytest.raises(NotImplementedError, match="CoordinateGroup_1_atom is set on 1 atoms with no atom37 slot"):
        featurize(_annotated(structure, "condition_CoordinateGroup_1_atom", group))
    absolute = np.full((structure.n_atoms, 3), np.nan)
    absolute[2] = [1.0, 2.0, 3.0]
    with pytest.raises(NotImplementedError, match="condition_coordinate_1_atom is set on 1 atoms with no atom37 slot"):
        featurize(_annotated(structure, "condition_coordinate_1_atom", absolute))
    hotspot = np.zeros(structure.n_atoms, dtype=bool)
    hotspot[2] = True
    with pytest.raises(NotImplementedError, match="condition_hotspot_1_atom is set on 1 atoms with no atom37 slot"):
        featurize(_annotated(structure, "condition_hotspot_1_atom", hotspot))
    rasa = np.zeros(structure.n_atoms, dtype=np.int64)
    rasa[2] = 1
    with pytest.raises(NotImplementedError, match="condition_rasa-binned_1_atom is set on 1 atoms with no atom37"):
        featurize(_annotated(structure, "condition_rasa-binned_1_atom", rasa))


def test_a_sequence_condition_that_renames_a_residue_is_rejected(protein: AnnotatedStructure) -> None:
    column = "condition_sequence_1_residue"
    renamed = np.where(protein.res_id == 3, "TRP", "<M>").astype("<U3")
    with pytest.raises(NotImplementedError, match="a condition that renames a residue"):
        featurize(_annotated(protein, column, renamed))
    uneven = np.where(_atoms_of(protein, 3, "CA"), protein.res_name[protein.res_id == 3][0], "<M>").astype("<U3")
    with pytest.raises(ValueError, match="differs between the atoms of one residue"):
        featurize(_annotated(protein, column, uneven))


def test_a_chem_comp_bond_table_must_agree_with_the_dictionary() -> None:
    """The partial input states its bonds, and they equal the dictionary's, which ``featurize`` uses."""
    structure = _realized("partial_input")
    table = {name: list(values) for name, values in structure.categories["chem_comp_bond"].items()}
    heavy = [
        i
        for i, (residue, first, second) in enumerate(
            zip(table["comp_id"], table["atom_id_1"], table["atom_id_2"], strict=True)
        )
        if residue == "ALA" and not first.startswith("H") and not second.startswith("H")
    ]
    changed = {name: list(values) for name, values in table.items()}
    changed["value_order"][heavy[0]] = "DOUB"
    with pytest.raises(NotImplementedError, match="redefines the bonds of ALA"):
        featurize(_with(structure, categories={**structure.categories, "chem_comp_bond": changed}))
    # A bond of a hydrogen, or a residue the structure does not hold, does not matter.
    extra = {name: [*values, *values[:1]] for name, values in table.items()}
    extra["comp_id"][-1] = "XYZ"
    assert featurize(_with(structure, categories={**structure.categories, "chem_comp_bond": extra}))[
        "tok_idx"
    ].shape == (1, 100)
    missing = {name: values for name, values in table.items() if name != "pdbx_aromatic_flag"}
    with pytest.raises(NotImplementedError, match="chem_comp_bond lacks"):
        featurize(_with(structure, categories={**structure.categories, "chem_comp_bond": missing}))


def test_a_bond_to_an_atom_the_structure_lacks_is_not_a_disagreement() -> None:
    """A chain states no OXT but its last residue, so the dictionary's C-OXT bond cannot be a difference.

    The `de_novo_proteins` and `motif_data_aa` inputs carry such a table. Before this rule they all stopped here, and
    the bond the check missed is one `featurize` drops anyway, because it drops OXT from a chain of more than one
    residue.
    """
    structure = _realized("partial_input")
    table = {name: list(values) for name, values in structure.categories["chem_comp_bond"].items()}
    kept = [
        i
        for i, (first, second) in enumerate(zip(table["atom_id_1"], table["atom_id_2"], strict=True))
        if "OXT" not in (first, second)
    ]
    assert len(kept) < len(table["comp_id"])  # the input does state the C-OXT bonds
    without_oxt = {name: [values[i] for i in kept] for name, values in table.items()}
    assert "OXT" not in structure.atom_name
    assert featurize(_with(structure, categories={**structure.categories, "chem_comp_bond": without_oxt}))[
        "tok_idx"
    ].shape == (1, 100)


def test_index_groups_travel_as_the_file_states_them(protein: AnnotatedStructure) -> None:
    """A group collects the residues whose offsets from one another the input states; the batch repeats them."""
    groups = np.zeros(protein.n_atoms, dtype=np.int64)
    assert featurize(_annotated(protein, "condition_index-group_1_token", groups + 3))[
        "condition_index-group_1_token"
    ].tolist() == [[3] * 40]
    groups[protein.res_id >= 39] = 1
    assert featurize(_annotated(protein, "condition_index-group_1_token", groups))[
        "condition_index-group_1_token"
    ].tolist() == [[0] * 38 + [1, 1]]
    uneven = np.where(_atoms_of(protein, 4, "CA"), 1, 0)
    with pytest.raises(ValueError, match="differs between the atoms of one residue"):
        featurize(_annotated(protein, "condition_index-group_1_token", uneven))


def test_a_file_without_charge_or_occupancy_columns_defaults_them() -> None:
    """A structure that states no charge takes its components' charges, and one that states no occupancy is resolved."""
    structure = _realized("partial_all20_input")
    annotations = {name: value for name, value in structure.annotations.items() if name != "pdbx_formal_charge"}
    batch = featurize(_with(structure, annotations=annotations))
    # The upstream pipeline reads the charges of a standard residue off its component when the file states none: the
    # NZ of a lysine and the NH2 of an arginine carry +1.
    assert int(batch["charge"].sum()) > 0 and int(batch["charge"].min()) >= 0
    assert bool(batch["is_resolved_mask"].sum() == 39)


def _unindexed(structure: AnnotatedStructure, residues: np.ndarray) -> AnnotatedStructure:
    """Return ``structure`` with ``condition_index_1_residue`` False on the given residue numbers."""
    return _annotated(structure, "condition_index_1_residue", ~np.isin(structure.res_id, residues))


def _reordered_residues(structure: AnnotatedStructure, order: np.ndarray) -> AnnotatedStructure:
    """Return ``structure`` with its residues in the given order and renumbered from zero, atoms kept together."""
    starts = np.flatnonzero(np.concatenate([[True], structure.res_id[1:] != structure.res_id[:-1]]))
    stops = np.append(starts[1:], structure.n_atoms)
    atoms = np.concatenate([np.arange(starts[r], stops[r]) for r in order])
    res_id = np.repeat(np.arange(len(order)), (stops - starts)[order])
    fields = {name: getattr(structure, name)[atoms] for name in ("res_name", "atom_name", "coord", "occupancy")}
    fields["element"] = structure.element[atoms]
    fields["chain_id"] = structure.chain_id[atoms]
    fields["annotations"] = {name: value[atoms] for name, value in structure.annotations.items()}
    return _with(structure, res_id=res_id, **fields)


def test_an_unindexed_residue_leaves_the_chain_and_returns_as_conditioning(protein: AnnotatedStructure) -> None:
    """An unindexed residue says what to build, not where. It cannot stay in the chain whose order states a place."""
    batch = featurize(_unindexed(protein, np.array([39, 40])))
    in_context = batch["is_in_context_conditioning"][0]
    assert in_context.tolist() == [False] * 38 + [True, True]
    # The two residues are the last of the chain, so they come back in the same order, each one still itself.
    assert batch["residue_type"][0].tolist() == featurize(protein)["residue_type"][0].tolist()
    # The model designs the chain and reads the rest: a token of conditioning carries no latent and no index.
    assert torch.equal(batch["supports_local_latent"][0], ~in_context)
    index = batch["condition_index_1_residue"][0]
    assert torch.equal(index[in_context], ~batch["atom37_mask"][0][in_context])
    assert bool(index[~in_context].all())
    # Conditioning is no longer part of the chain: the last chain residue and the first of the piece are unlinked.
    assert int(batch["token_bond_path_length"][0][37, 38]) == 0
    assert int(batch["canonical_polymer_ordering"][0][38, 37]) == 0
    assert int(batch["token_bond_path_length"][0][38, 39]) == 1


def test_a_kept_gap_leaves_the_missing_residues_in_the_bond_path(protein: AnnotatedStructure) -> None:
    """Cutting a motif out of a chain the input gave leaves a gap, and the design keeps the residues it stood for."""
    batch = featurize(_unindexed(protein, np.array([11, 12, 13])))
    assert batch["is_in_context_conditioning"][0].tolist() == [False] * 37 + [True] * 3
    # Residues 10 and 14 are now neighbours in the batch, but three residues apart in the chain.
    assert int(batch["token_bond_path_length"][0][9, 10]) == 4
    assert int(batch["canonical_polymer_ordering"][0][10, 9]) == 0
    assert int(batch["token_bond_path_length"][0][8, 9]) == 1


def test_a_gap_beside_a_segment_closes(protein: AnnotatedStructure) -> None:
    """A segment can grow, so a gap next to one was never a distance the input asked for: the chain closes over it."""
    structure = _realized("motif_unindexed_1bcf")
    placeholders = np.flatnonzero(structure.res_name[np.unique(structure.res_id, return_index=True)[1]] == "<M>")
    motif = np.setdiff1d(np.arange(len(np.unique(structure.res_id))), placeholders)
    moved = _reordered_residues(structure, np.concatenate([placeholders[:48], motif, placeholders[48:]]))
    batch = featurize(moved)
    # The motif is in-context again, and the two placeholders it sat between are bonded neighbours of the chain.
    assert batch["is_in_context_conditioning"][0].tolist() == [False] * 96 + [True] * 32
    assert int(batch["token_bond_path_length"][0][47, 48]) == 1
    assert int(batch["canonical_polymer_ordering"][0][48, 47]) == 1


def test_an_index_group_is_wholly_indexed_or_wholly_not(protein: AnnotatedStructure) -> None:
    """A group states offsets within itself, which means nothing across the line the index condition draws."""
    structure = _unindexed(protein, np.array([39, 40]))
    with pytest.raises(ValueError, match="holds both indexed and unindexed residues"):
        featurize(_annotated(structure, "condition_index-group_1_token", np.zeros(structure.n_atoms, dtype=np.int64)))
    uneven = np.where(_atoms_of(protein, 40, "CA"), True, ~np.isin(protein.res_id, [39, 40]))
    with pytest.raises(ValueError, match="differs between the atoms of one residue"):
        featurize(_annotated(protein, "condition_index_1_residue", uneven))


def test_a_request_that_designs_nothing_is_rejected(protein: AnnotatedStructure) -> None:
    """Every residue unindexed leaves the model a chain of no tokens, which is not a design request."""
    with pytest.raises(NotImplementedError, match="designs nothing"):
        featurize(_annotated(protein, "condition_index_1_residue", np.zeros(protein.n_atoms, dtype=bool)))


def test_the_pieces_of_an_unindexed_motif_follow_the_index_groups(protein: AnnotatedStructure) -> None:
    """One piece per index group, in group order, each renumbered past the chain so that no two are neighbours."""
    structure = _unindexed(protein, np.array([11, 12, 39, 40]))
    groups = np.where(np.isin(structure.res_id, [11, 12]), 2, np.where(np.isin(structure.res_id, [39, 40]), 1, 0))
    batch = featurize(_annotated(structure, "condition_index-group_1_token", groups))
    # Group 1 comes before group 2, whatever the order of the residues in the file.
    assert batch["condition_index-group_1_token"][0].tolist() == [0] * 36 + [1, 1, 2, 2]
    assert [int(batch["token_bond_path_length"][0][i, i + 1]) for i in (35, 36, 37, 38)] == [0, 1, 0, 1]


def test_frontend_condition_schema_is_accepted_by_numerical_boundary(protein: AnnotatedStructure) -> None:
    batch = featurize(protein)
    validate_conditions(batch)
