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
"""Level 1 for conditioned inputs: what the featurizer must produce for real RFD4 benchmark inputs.

``test_features.py`` holds one test per unconditioned input. This file does the same for the inputs of the RFD4
benchmark that carry conditions: segments beside explicit residues, ligands, hotspots, index groups, interchain
interactions, absolute and internal coordinates, unindexed motifs, several chains, a CATH label, a discontiguous
all-atom motif and RNA base pairs.

Two cases, ``all20_rasa_hotspot`` and ``de_novo_9cc5_centroid``, are not benchmark inputs but synthetic probes:
every benchmark input with a RASA or a chain-centroid condition also holds a ligand, so no real input can pin those
two conditions yet. Their batches come from the same upstream pipeline as the others.

**Some of these tests fail today, and that is the point.** They state what the featurizer has to produce for the
inputs the RFD4 accuracy suite scores; the file goes green when it produces all of them. ``CASES[name].reason``
records the first capability each case still waits on, so a failure here can be told apart from a regression
elsewhere, and reads ``none`` where the case passes.

The batches come from the upstream data pipeline (``PROVENANCE.md``, section "Conditioned inputs"). The table of keys
and the comparison are the ones of ``test_features.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

from bionemo_ir.data.parsers.annotated_structure import read_annotated_structure, realize_segments
from bionemo_ir.models.rfproteina.components.features import batch_identity, featurize
from tests.experimental.design.fixtures import DATA, load_batch
from tests.experimental.design.test_features import _STOCHASTIC, _TEXT_KEYS, _compare, _table

_REALIZE = "realize_segments"
_FEATURIZE = "featurize"


@dataclass(frozen=True)
class Case:
    """One benchmark input, how far BioIR gets on it today, and the conditions its upstream batch holds."""

    source: str  # benchmark subset and file, in the RFD4-Proteina data/benchmarks tree
    stage: str  # the last stage the input reaches: _REALIZE when it has segments to realize, else _FEATURIZE
    reason: str  # the first capability the case still waits on, or "none" where it passes
    modes: frozenset[str]  # conditioning keys that differ from the unconditioned default in the upstream batch


_SEQUENCE_PROBABILITY = "condition_sequence-probability-*"
_SEQUENCE_FIXED = {"condition_sequence_1_residue", _SEQUENCE_PROBABILITY}

CASES: dict[str, Case] = {
    "mcsa37_m0096": Case(
        "mcsa/mcsa_37/M0096_1chm",
        _REALIZE,
        "none: a 180-residue segment beside three fixed residues and a ligand of nine atomized tokens",
        frozenset(
            {
                *_SEQUENCE_FIXED,
                "condition_coordinate_1_atom",
                "condition_CoordinateGroup_1_atom",
                "condition_index-group_1_token",
                "condition_index_1_residue",
                "coord_cond_mask",
                "is_in_context_conditioning",
            }
        ),
    ),
    "mcsa37_fixed_ligand_m0096": Case(
        "mcsa/mcsa_37_fixed_ligand/M0096_1chm",
        _REALIZE,
        "none: the same protein and ligand as mcsa37_m0096, with the ligand's coordinates fixed too",
        frozenset(
            {
                *_SEQUENCE_FIXED,
                "condition_coordinate_1_atom",
                "condition_CoordinateGroup_1_atom",
                "condition_index-group_1_token",
                "condition_index_1_residue",
                "coord_cond_mask",
                "is_in_context_conditioning",
            }
        ),
    ),
    "ppi_bb_only_trka": Case(
        "ppi/ppi_bb_only/33_TrkA",
        _REALIZE,
        "none: a 50-residue binder segment beside a 101-residue target chain with hotspots on it",
        frozenset(
            {
                *_SEQUENCE_FIXED,
                "condition_coordinate_1_atom",
                "condition_CoordinateGroup_1_atom",
                "condition_hotspot_1_atom",
                "condition_index-group_1_token",
                "coord_cond_mask",
            }
        ),
    ),
    "ppi_bb_only_bbf14": Case(
        "ppi/ppi_bb_only/13_BBF14, every expandable segment pinned to its lower bound",
        _REALIZE,
        "none: a 70-residue binder segment beside a 111-residue target chain, the two-chain case with no hotspot",
        frozenset(
            {
                *_SEQUENCE_FIXED,
                "condition_coordinate_1_atom",
                "condition_CoordinateGroup_1_atom",
                "condition_index-group_1_token",
                "coord_cond_mask",
            }
        ),
    ),
    "sm_binder_sam": Case(
        "small_molecule_binder/sm_binder/SAM",
        _REALIZE,
        "none: a 150-residue segment beside SAM, whose tokens carry four stereogenic centres",
        frozenset({*_SEQUENCE_FIXED, "condition_index-group_1_token"}),
    ),
    "interchain_sam_hbond": Case(
        "adherence/interchain_interaction_conditioning/sam_hbond_donor_acceptor",
        _REALIZE,
        "none: a hydrogen-bond condition, donor and acceptor, on the atoms of a SAM ligand",
        frozenset({*_SEQUENCE_FIXED, "condition_hbond_1_atom", "condition_index-group_1_token"}),
    ),
    "motif_internal_coords_1qjg": Case(
        "motif_scaffolding/motif_indexed_internal_coords/1QJG_AA",
        _REALIZE,
        "none: four segments between three indexed motif residues, conditioned by internal coordinates",
        frozenset({*_SEQUENCE_FIXED, "condition_InternalCoordinate_1_atom", "condition_CoordinateGroup_1_atom"}),
    ),
    "motif_indexed_1qjg": Case(
        "motif_scaffolding/motif_indexed/1QJG_AA, every expandable segment pinned to its lower bound",
        _FEATURIZE,
        "none: three motif residues held by absolute coordinates",
        frozenset(
            {
                *_SEQUENCE_FIXED,
                "condition_coordinate_1_atom",
                "condition_CoordinateGroup_1_atom",
                "coord_cond_mask",
            }
        ),
    ),
    "motif_unindexed_1bcf": Case(
        "motif_scaffolding/motif_unindexed/1BCF_AA, every expandable segment pinned to its lower bound",
        _FEATURIZE,
        "none: one segment with four unindexed motif chunks after it",
        frozenset(
            {
                *_SEQUENCE_FIXED,
                "condition_coordinate_1_atom",
                "condition_CoordinateGroup_1_atom",
                "condition_index-group_1_token",
                "condition_index_1_residue",
                "coord_cond_mask",
                "is_in_context_conditioning",
            }
        ),
    ),
    "de_novo_9cc5_centroid": Case(
        "synthetic: structure_prediction/de_novo_proteins/9CC5 with a chain-centroid condition on both chains",
        _FEATURIZE,
        "none: the only pinned input with a chain-centroid condition that holds no ligand",
        frozenset({"condition_ChainCentroid_1_chain", "condition_index-group_1_token"}),
    ),
    "mcsa37_m0110": Case(
        "mcsa/mcsa_37/M0110_1C0P",
        _REALIZE,
        "none: three ligands bonded to one another by struct_conn, which makes them one molecule",
        frozenset(
            {
                *_SEQUENCE_FIXED,
                "condition_coordinate_1_atom",
                "condition_CoordinateGroup_1_atom",
                "condition_index-group_1_token",
                "condition_index_1_residue",
                "coord_cond_mask",
                "is_in_context_conditioning",
            }
        ),
    ),
    "centroid_heme_b": Case(
        "centroid_conditioning/heme_b_single_chain_annotated",
        _REALIZE,
        "none: a segment beside two ligands, one of them a haem whose iron coordinates four nitrogens",
        frozenset({"condition_ChainCentroid_1_chain", *_SEQUENCE_FIXED, "condition_index-group_1_token"}),
    ),
    "all20_rasa_hotspot": Case(
        "synthetic: partial_all20_input with a RASA bin and a hotspot written onto its atoms",
        _FEATURIZE,
        "none: the only pinned input with a RASA condition that holds no ligand",
        frozenset({"condition_rasa-binned_1_atom", "condition_hotspot_1_atom"}),
    ),
    "monomer_ig_monomer_short": Case(
        "monomer_ig/monomer-short",
        _REALIZE,
        "none: one segment of 100 residues with the CATH label of an immunoglobulin fold on every residue",
        frozenset({"condition_cath-label_1_residue"}),
    ),
    "motif_data_aa_1bcf_aa": Case(
        "motif_scaffolding/motif_data_aa/1bcf_aa",
        _FEATURIZE,
        "none: four runs of eight motif residues, discontiguous by design, with no condition at all",
        frozenset(),
    ),
    "pseudoknot_w05": Case(
        "rna/pseudoknot/W05",
        _FEATURIZE,
        "none: a 90-residue RNA pseudoknot held by base pairs and unpaired loops",
        frozenset({"na_ss_pair_mask", "na_ss_state_mask"}),
    ),
    "de_novo_9dd4": Case(
        "structure_prediction/de_novo_proteins/9DD4",
        _FEATURIZE,
        "none: one chain, one molecule and no atomized token",
        frozenset(),
    ),
}

_ACTIVE_ELSEWHERE = ("coord_cond_mask", "is_in_context_conditioning", "na_ss_pair_mask", "na_ss_state_mask")


def _params(stage: str | None = None) -> list:
    """Every case, or only those that stop at ``stage``.

    Some of these cases fail today and are meant to. They are the specification
    of the conditioning the RFD4 accuracy suite needs, not a progress tracker:
    the file is green when the featurizer reads every one of these inputs, and
    red until then. ``CASES[name].reason`` records the capability each one still
    waits on, so a failure can be told from a regression.
    """
    return [pytest.param(name, id=name) for name in CASES if stage is None or CASES[name].stage == stage]


def _compare_partition(actual: torch.Tensor, expected: torch.Tensor) -> tuple[bool, str]:
    """Return whether two id tensors group their entries the same way, whatever the id values are."""
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False, f"{tuple(actual.shape)} {actual.dtype} != {tuple(expected.shape)} {expected.dtype}"
    pairs = torch.unique(torch.stack([actual.flatten().long(), expected.flatten().long()]), dim=1).shape[1]
    groups = (torch.unique(actual).numel(), torch.unique(expected).numel())
    return pairs == groups[0] == groups[1], f"groups={groups[0]} vs {groups[1]}, pairs={pairs}"


def _realized(name: str):
    return realize_segments(read_annotated_structure(DATA / f"{name}.cif.zst"))


def _active_keys(batch: dict) -> frozenset[str]:
    """Return the conditioning keys of a batch with an entry that differs from the unconditioned default."""
    default = load_batch("unconditional")
    keys = set()
    for key, value in batch.items():
        if not (key.startswith("condition_") or key in _ACTIVE_ELSEWHERE):
            continue
        base = default[key].flatten()[0]
        differs = ~torch.isnan(value) if torch.isnan(base) else (value != base) | torch.isnan(value)
        if bool(differs.any()):
            keys.add(_SEQUENCE_PROBABILITY if key.startswith("condition_sequence-probability-") else key)
    return frozenset(keys)


@pytest.mark.parametrize("name", list(CASES))
def test_the_upstream_batch_holds_the_conditions_the_input_claims(name: str) -> None:
    """The fixture is not an unconditioned batch in disguise: its conditioning keys are the ones frozen above."""
    batch = load_batch(name)
    assert set(batch) == set(_table()), name
    assert _active_keys(batch) == CASES[name].modes


@pytest.mark.parametrize("name", _params(_REALIZE))
def test_realizing_the_segments_gives_the_upstream_placeholder_count(name: str) -> None:
    """Reading and realizing succeed, and the pinned segment lengths give as many placeholders as upstream."""
    mask_class = load_batch("unconditional")["residue_type"][0, 0]
    expected = int((load_batch(name)["residue_type"] == mask_class).sum())
    assert int((_realized(name).res_name == "<M>").sum()) == expected


@pytest.mark.parametrize("name", _params())
def test_every_key_equals_the_upstream_batch(name: str) -> None:
    """Every key equals the upstream batch, except that a STOCHASTIC key is compared by the partition it induces.

    ``chain_iid`` and ``molecule_iid`` are the only STOCHASTIC keys. Upstream numbers the chains with
    ``np.random.permutation`` on the global NumPy stream, at a point that depends on every draw made before it. A
    single chain has only the identity, so the unconditioned inputs match exactly. With several chains the ids are a
    real draw that no reimplementation can reproduce. What is fixed is which atoms share an id, so that is what is
    compared. Every other key is compared exactly.
    """
    reference = load_batch(name)
    batch = featurize(_realized(name))
    table = _table()
    assert set(batch) == set(table) - set(_TEXT_KEYS)
    failures = []
    lines = []
    for key in sorted(batch):
        determinism, group, _ = table[key]
        compare = _compare_partition if determinism == _STOCHASTIC else _compare
        ok, detail = compare(batch[key], reference[key])
        line = f"{key:58s} {determinism:13s} {group:16s} {'PASS' if ok else 'FAIL'}  {detail}"
        lines.append(line)
        if not ok:
            failures.append(line)
    identity = batch_identity(reference["example_id"][0])
    for key in _TEXT_KEYS:
        if identity[key] != reference[key]:
            failures.append(f"{key}: {identity[key]!r} != {reference[key]!r}")
    print(f"\n[{name}] {len(lines)} keys, {len(failures)} failures")
    print("\n".join(lines))
    assert not failures, "\n".join(failures)


def test_a_ligand_reaches_the_model_one_atom_at_a_time() -> None:
    """Every atom of a ligand is a token of its own, of the atomized class, holding its atom in slot 1.

    The nine heavy atoms of the `CMS` ligand of `mcsa37_m0096` are nine tokens. The upstream batch pins every value
    checked here; this test states what the values mean.
    """
    batch = featurize(_realized("mcsa37_m0096"))
    atomized = batch["token_type"][0] == 3
    assert int(atomized.sum()) == 9
    assert torch.equal(batch["residue_type"][0][atomized], torch.full((9,), 32))
    # The identity of a ligand token is fixed whether or not the input conditions it, so its element is exposed.
    assert torch.equal(batch["condition_sequence_1_residue"][0][atomized], torch.full((9,), 32, dtype=torch.int64))
    assert not batch["supports_local_latent"][0][atomized].any()
    slots = batch["atom37_mask"][0][atomized]
    assert torch.equal(slots.nonzero()[:, 1], torch.ones(9, dtype=torch.int64))
    assert batch["element"][0][atomized][slots].tolist() == [6, 6, 6, 6, 7, 7, 8, 8, 8]
    # The eight bonds the input's chem_comp_bond rows state between those atoms, each as a pair of the bond map.
    assert int(batch["bond_mask"][0][atomized][:, atomized].sum()) == 16
    assert int(batch["bond_order"][0][atomized][:, atomized].sum()) == 2 * (6 * 1 + 2 * 2)
    assert not batch["is_aromatic"][0].any()
    # Nothing joins the ligand to the protein: it is a chain, a molecule and an index group of its own.
    assert int(batch["bond_mask"][0][atomized][:, ~atomized].sum()) == 0
    assert len(set(batch["chain_iid"][0][atomized].tolist())) == 1
    assert not set(batch["chain_iid"][0][atomized].tolist()) & set(batch["chain_iid"][0][~atomized].tolist())


def test_a_bond_to_a_metal_is_a_coordination_bond() -> None:
    """The haem iron of `centroid_heme_b` coordinates the four nitrogens of its ring, whatever the input calls them.

    Upstream retypes every bond an atom of a metal takes part in while it reads the file, so these four bonds reach
    the model as coordination bonds, bond order 4, rather than as the single bonds the component states.
    """
    batch = featurize(_realized("centroid_heme_b"))
    counts = batch["incident_bond_type_counts"][0]
    coordination = counts[..., 8].sum(dim=-1)
    assert int(coordination.sum()) == 8  # four bonds, counted at both ends
    iron = int(coordination.argmax())
    assert int(coordination[iron]) == 4
    assert sorted(batch["bond_order"][0][iron].tolist())[-4:] == [4, 4, 4, 4]
