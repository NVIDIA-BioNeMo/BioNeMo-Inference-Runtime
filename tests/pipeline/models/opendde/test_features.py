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

"""OpenDDE structural-token and mask features on a hand-built complex (no CCD or checkpoint)."""

import biotite.structure as struc
import numpy as np
import pytest
import torch

from bionemo_ir.models.opendde.components.feature_generators import (
    MaskFeatureGenerator,
    StructuralTokenFeatureGenerator,
    polymer_neighbours,
)
from bionemo_ir.models.opendde.components.tokenizer import structural_tokens
from bionemo_ir.models.protenix.components.feature_generators import token_frame_atoms

_RESIDUES = [
    ("A", 0, "ALA", 1, ["N", "CA", "C", "O", "CB"]),
    ("A", 0, "GLY", 2, ["N", "CA", "C", "O"]),
    ("A", 0, "SER", 3, ["N", "CA", "C", "O", "CB", "OG", "OXT"]),
    ("B", 1, "DA", 1, "P OP1 OP2 O5' C5' C4' O4' C3' O3' C2' C1' N9 C8 N7 C5 C6 N6 N1 C2 N3 C4".split()),
    ("C", 3, "NAG", 1, ["C1", "C2", "O5"]),
]


def _complex() -> dict:
    rng = np.random.default_rng(0)
    atoms, tokens = [], []
    for chain, kind, name, res_id, names in _RESIDUES:
        start = len(atoms)
        for atom_name in names:
            atom = struc.Atom(rng.normal(size=3) * 3, chain_id=chain, res_id=res_id, res_name=name, atom_name=atom_name)
            atom.element = atom_name[0]
            atoms.append(atom)
        indices = list(range(start, len(atoms)))
        if kind == 3:
            tokens += [{"atoms": [i], "center": i, "standard": False} for i in indices]
        else:
            centre = indices[names.index("CA" if kind == 0 else "C1'")]
            tokens.append({"atoms": indices, "center": centre, "standard": True})
    array = struc.array(atoms)
    chain_of = {"A": 0, "B": 1, "C": 2}
    kinds = {"A": 0, "B": 1, "C": 3}
    array.set_annotation("mol_type", np.array([kinds[c] for c in array.chain_id]))
    array.set_annotation("asym", np.array([chain_of[c] for c in array.chain_id]))
    owner = np.zeros(len(array), dtype=np.int64)
    for t, token in enumerate(tokens):
        owner[token["atoms"]] = t
    array.set_annotation("atom_to_token", owner)
    starts = struc.get_residue_starts(array, add_exclusive_stop=True)
    array.set_annotation("ref_space_uid", np.repeat(np.arange(len(starts) - 1), np.diff(starts)))
    array.set_annotation("ref_mask", np.ones(len(array), dtype=np.int64))
    name_index = {
        (r, n): i for i, (r, n) in enumerate(zip(array.res_id + 10 * array.asym, array.atom_name, strict=True))
    }
    bonds = [[name_index[(1, "C")], name_index[(2, "N")]], [name_index[(2, "C")], name_index[(3, "N")]]]
    bonds += [[name_index[(21, "C1")], name_index[(21, "C2")]], [name_index[(21, "C2")], name_index[(21, "O5")]]]
    array.bonds = struc.BondList(len(array), np.array(bonds))
    return {"atoms": array, "tokens": tokens}


@pytest.fixture
def structure() -> dict:
    structure = _complex()
    structure["structural_tokens"] = structural_tokens(structure["atoms"], structure["tokens"])
    return structure


def test_structural_tokens_split_residues_into_backbone_and_side_groups(structure: dict) -> None:
    atoms, sub = structure["atoms"], structure["structural_tokens"]
    roles = [t["role"] for t in sub]
    # ALA bb+sc, GLY one bb, SER bb+sc, DA bb+base, three ligand atoms.
    assert roles == [1, 2, 1, 1, 2, 3, 4, 0, 0, 0]
    assert [t["parent"] for t in sub] == [0, 0, 1, 2, 2, 3, 3, 4, 5, 6]
    assert [t["twin"] for t in sub] == [1, 0, -1, 4, 3, 6, 5, -1, -1, -1]
    assert [atoms.atom_name[t["center"]] for t in sub] == ["CA", "CB", "CA", "CA", "CB", "C4'", "N9", "C1", "C2", "O5"]
    assert atoms.atom_name[sub[3]["atoms"]].tolist() == ["N", "CA", "C", "O", "OXT"]
    assert sorted(i for t in sub for i in t["atoms"]) == list(range(len(atoms)))


def test_structural_features_inherit_backbone_frames(structure: dict) -> None:
    atoms = structure["atoms"]
    context = {"_row": {"structure": structure}}
    features = StructuralTokenFeatureGenerator()({"ref_pos": torch.as_tensor(atoms.coord)}, context)
    has_frame, frame = token_frame_atoms(atoms, structure["tokens"], atoms.coord)
    parent = features["parent_residue_idx"]
    # Every polymer sub-token takes its residue's backbone frame; a ligand atom token keeps its own.
    torch.testing.assert_close(features["structural_has_frame"], has_frame[parent])
    torch.testing.assert_close(features["structural_frame_atom_index"], frame[parent])
    assert atoms.atom_name[frame[0].numpy()].tolist() == ["N", "CA", "C"]
    assert atoms.atom_name[frame[3].numpy()].tolist() == ["C1'", "C3'", "C4'"]
    assert features["prev_parent_residue_idx"].tolist() == [-1, -1, 0, 1, 1, -1, -1, -1, -1, -1]
    assert features["next_parent_residue_idx"].tolist() == [1, 1, 2, -1, -1, -1, -1, -1, -1, -1]
    assert features["structural_polymer_type"].tolist() == [1, 1, 1, 1, 1, 2, 2, 0, 0, 0]
    assert features["structural_seq_pos"].tolist() == [1, 1, 2, 3, 3, 1, 1, 1, 1, 1]
    slot = features["atom_to_structural_tokatom_idx"]
    assert slot[:5].tolist() == [0, 1, 2, 3, 0]  # ALA: N CA C O | CB
    assert features["structural_pae_rep_atom_mask"].sum() == len(structure["structural_tokens"])
    for name, value in features.items():
        assert value.dtype == torch.int64, name


def test_polymer_neighbours_fall_back_to_adjacent_residues(structure: dict) -> None:
    atoms = structure["atoms"]
    atoms.bonds = struc.BondList(len(atoms))
    previous, following = polymer_neighbours(atoms, structure["tokens"])
    assert previous.tolist()[:4] == [-1, 0, 1, -1]
    assert following.tolist()[:4] == [1, 2, -1, -1]


def test_masks_follow_chain_types_and_representative_atoms(structure: dict) -> None:
    atoms, tokens = structure["atoms"], structure["tokens"]
    features = MaskFeatureGenerator()({}, {"_row": {"structure": structure}})
    assert features["is_protein"].sum() == 16
    assert features["is_dna"].sum() == 21
    assert features["is_ligand"].tolist()[-3:] == [1, 1, 1]
    assert features["modified_res_mask"].sum() == 0
    assert features["pae_rep_atom_mask"].nonzero().flatten().tolist() == [t["center"] for t in tokens]
    assert atoms.atom_name[features["plddt_m_rep_atom_mask"].numpy().astype(bool)].tolist() == ["CA"] * 3 + ["C1'"]
    assert features["resolution"].tolist() == [-1.0]


def test_masks_mark_modified_residues_and_break_chain_kind_ties() -> None:
    """Modified polymer residues (SEP) set ``modified_res_mask``; tied chain kinds pick the lexically last kind."""
    atoms = struc.array(
        [
            struc.Atom([0.0, 0.0, 0.0], chain_id="D", res_id=1, res_name="SEP", atom_name="CA", element="C"),
            struc.Atom([1.0, 0.0, 0.0], chain_id="D", res_id=1, res_name="SEP", atom_name="P", element="P"),
            struc.Atom([2.0, 0.0, 0.0], chain_id="E", res_id=1, res_name="DA", atom_name="C1'", element="C"),
            struc.Atom([3.0, 0.0, 0.0], chain_id="E", res_id=2, res_name="ALA", atom_name="CA", element="C"),
        ]
    )
    atoms.set_annotation("mol_type", np.array([0, 0, 1, 0]))
    tokens = [
        {"atoms": [0, 1], "center": 0, "standard": False},
        {"atoms": [2], "center": 2, "standard": True},
        {"atoms": [3], "center": 3, "standard": True},
    ]
    features = MaskFeatureGenerator()({}, {"_row": {"structure": {"atoms": atoms, "tokens": tokens}}})
    assert features["modified_res_mask"].tolist() == [1, 1, 0, 0]
    # Chain E has 1 dna atom and 1 protein atom; "protein" > "dna" lexically.
    assert features["is_protein"].tolist() == [1, 1, 1, 1]
    assert features["is_dna"].tolist() == [0, 0, 0, 0]


def test_reference_feature_generator_computes_frames_once(structure: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    """OpenDDE's ``ReferenceFeatureGenerator`` runs ``token_frame_atoms`` once for both ``has_frame`` and frames."""
    from types import SimpleNamespace

    from bionemo_ir.models.opendde.components.feature_generators import ReferenceFeatureGenerator
    from bionemo_ir.models.protenix.components import feature_generators as protenix_fg

    atoms = structure["atoms"]
    atoms.set_annotation("ref_pos", atoms.coord.astype(np.float32))
    atoms.set_annotation("ref_charge", np.zeros(len(atoms), dtype=np.int64))
    calls = 0
    original = protenix_fg.token_frame_atoms

    def counted(
        atoms_arg: struc.AtomArray, tokens_arg: list[dict], positions_arg: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal calls
        calls += 1
        return original(atoms_arg, tokens_arg, positions_arg)

    monkeypatch.setattr(protenix_fg, "token_frame_atoms", counted)
    context = {"_row": {"structure": structure}, "_rng": SimpleNamespace(numpy=np.random.default_rng(0))}
    features = ReferenceFeatureGenerator()({}, context)
    assert calls == 1
    assert features["has_frame"].shape == (len(structure["tokens"]),)
    assert features["frame_atom_index"].shape == (len(structure["tokens"]), 3)


def test_input_request_and_parser_distance_constraint_and_nucleic_x() -> None:
    """``InputRequest``, ``InputParsed``, ``ParserUDF``, and ``Polymer`` preserve ``distance_constraint`` and RNA/DNA X."""
    from bionemo_ir.data.schemas import InputRequest, Polymer, PolymerType
    from bionemo_ir.data.schemas.basic import InputParsed
    from bionemo_ir.experimental.workflows.tasks.folding.stages.parser_stage import FileContentCache, ParserUDF

    rna = Polymer(polymer_type=PolymerType.RNA, chain_id="R", sequence="AXN")
    dna = Polymer(polymer_type=PolymerType.DNA, chain_id="D", sequence="TXN")
    assert rna["sequence"] == "ANN"
    assert dna["sequence"] == "TNN"

    req_plain = InputRequest(input_id="plain", polymers=[Polymer(polymer_type="protein", chain_id="A", sequence="AC")])
    assert "distance_constraint" not in req_plain
    parsed_plain = InputParsed(input_id="plain", polymers=[])
    assert "distance_constraint" not in parsed_plain

    dc = {
        "pair": [
            {"left": [{"entity": 1, "positions": np.array([1, 2])}], "right": [{"entity": 2}], "max_distance": 8.0}
        ]
    }
    req_dc = InputRequest(
        input_id="with_dc",
        polymers=[
            Polymer(polymer_type="protein", chain_id="A", sequence="ACDE"),
            Polymer(polymer_type="protein", chain_id="B", sequence="FG"),
        ],
        distance_constraint=dc,
    )
    assert req_dc["distance_constraint"] is dc

    parser = ParserUDF()
    parsed = parser._parse_input_request(req_dc, FileContentCache())
    assert parsed["distance_constraint"]["pair"][0]["left"][0]["positions"] == [1, 2]
    parsed_no_dc = parser._parse_input_request(req_plain, FileContentCache())
    assert "distance_constraint" not in parsed_no_dc


def test_distance_constraint_feature_generator_with_11_entities_and_arrow_nones() -> None:
    """``DistanceConstraintFeatureGenerator`` uses 1-based input entity order (>=10 entities) and handles Arrow Nones."""
    from bionemo_ir._torch.modules.opendde import MAX_DISTANCE_ANGSTROM
    from bionemo_ir.models.opendde.components.feature_generators import DistanceConstraintFeatureGenerator

    # 11 entities (entity 10 has 2 copies) to catch lexicographic entity sorting bugs ("10" < "2").
    atoms_list: list[struc.Atom] = []
    tokens: list[dict] = []
    input_entity: list[int] = []
    copy_id: list[int] = []
    for ent in range(1, 12):
        n_copies = 2 if ent == 10 else 1
        for cp in range(1, n_copies + 1):
            for res_id in (1, 2):
                idx = len(atoms_list)
                atoms_list.append(
                    struc.Atom([0.0, 0.0, 0.0], chain_id=f"C{ent}_{cp}", res_id=res_id, res_name="ALA", atom_name="CA")
                )
                tokens.append({"atoms": [idx], "center": idx, "standard": True})
                input_entity.append(ent)
                copy_id.append(cp)

    atoms = struc.array(atoms_list)
    atoms.set_annotation("input_entity", np.asarray(input_entity, dtype=np.int64))
    atoms.set_annotation("copy_id", np.asarray(copy_id, dtype=np.int64))
    atoms.set_annotation("atom_to_token", np.arange(len(tokens), dtype=np.int64))

    gen = DistanceConstraintFeatureGenerator()
    # Omitted when no distance_constraint is attached.
    assert gen({}, {"_row": {"structure": {"atoms": atoms, "tokens": tokens}}}) == {}

    spec = {
        "pair": [
            {
                "left": [{"entity": "2", "copy": None, "positions": [2]}],
                "right": [{"entity": 10, "copy": 2, "positions": [1]}],
                "min_distance": None,
                "max_distance": 12.0,
            }
        ],
        "site": [
            {
                "source": [{"entity": 11, "copy": None, "positions": None}],
                "site": [{"entity": 1, "positions": [1, 2]}],
                "max_distance": 8.0,
            }
        ],
    }
    out = gen({}, {"_row": {"structure": {"atoms": atoms, "tokens": tokens, "distance_constraint": spec}}})
    dc = out["distance_constraint"]
    assert dc.shape == (len(tokens), len(tokens), 5)
    # Entity 2 pos 2 -> token 3; entity 10 copy 2 pos 1 -> entities 1..9 (18 tokens) + ent 10 copy 1 (2 tokens) = 20.
    assert dc[3, 20, 0].item() == 1.0
    assert dc[20, 3, 0].item() == 1.0
    assert dc[3, 20, 1].item() == 0.0
    assert dc[3, 20, 2].item() == pytest.approx(12.0 / MAX_DISTANCE_ANGSTROM)
    # Entity 11 -> tokens 22, 23; entity 1 -> tokens 0, 1.
    for src in (22, 23):
        for dst in (0, 1):
            assert dc[src, dst, 3].item() == 1.0
            assert dc[src, dst, 4].item() == pytest.approx(8.0 / MAX_DISTANCE_ANGSTROM)
            assert dc[dst, src, 3].item() == 0.0

    # Invalid selectors.
    for bad_spec in (
        {"unknown": []},
        {"pair": None, "site": None},
        {"pair": [{"left": [{"entity": True}], "right": [{"entity": 1}], "max_distance": 8.0}]},
        {"pair": [{"left": [{"entity": 99}], "right": [{"entity": 1}], "max_distance": 8.0}]},
        {"pair": [{"left": [{"entity": 1, "positions": [1.5]}], "right": [{"entity": 2}], "max_distance": 8.0}]},
        {"site": [{"source": [{"entity": 1}], "site": [{"entity": 2}], "max_distance": float("inf")}]},
    ):
        with pytest.raises(ValueError):
            gen({}, {"_row": {"structure": {"atoms": atoms, "tokens": tokens, "distance_constraint": bad_spec}}})


def test_sanitize_unknown_residue_atoms_and_distogram_rep_atom_mask() -> None:
    """Unknown polymer residues (UNK/N/DN) shrink to generic backbones; ligand UNK stays untouched."""
    from bionemo_ir.models.opendde.components.design import GENERIC_BACKBONE_REFERENCE, sanitize_unknown_residue_atoms
    from bionemo_ir.models.opendde.components.feature_generators import BondFeatureGenerator

    rna_names = ["OP3", "P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'"]
    dna_names = [n for n in rna_names if n != "O2'"]
    spec_residues = [
        ("A", 0, "UNK", 1, ["N", "CA", "C", "O", "CB", "CG"]),
        ("A", 0, "UNK", 2, ["N", "CA", "C", "O", "CB", "CG", "OXT"]),
        ("B", 2, "N", 1, rna_names),
        ("B", 2, "N", 2, rna_names[1:]),
        ("C", 1, "DN", 1, dna_names),
        ("D", 3, "UNK", 1, ["C1", "C2"]),  # ligand UNK must remain untouched
    ]
    atom_objs: list[struc.Atom] = []
    tokens: list[dict] = []
    mol_types: list[int] = []
    for chain, mtype, rname, rid, names in spec_residues:
        start = len(atom_objs)
        for aname in names:
            atom_objs.append(
                struc.Atom(
                    [1.0, 2.0, 3.0], chain_id=chain, res_id=rid, res_name=rname, atom_name=aname, element=aname[0]
                )
            )
            mol_types.append(mtype)
        idxs = list(range(start, len(atom_objs)))
        if mtype == 3:
            tokens.extend([{"atoms": [i], "center": i, "standard": False} for i in idxs])
        else:
            rep = "CA" if mtype == 0 else "C1'"
            tokens.append({"atoms": idxs, "center": idxs[names.index(rep)], "standard": True})

    atoms = struc.array(atom_objs)
    atoms.set_annotation("mol_type", np.asarray(mol_types, dtype=np.int64))
    atoms.set_annotation("asym", np.array([0] * 13 + [1] * 25 + [2] * 12 + [3] * 2, dtype=np.int64))
    atoms.set_annotation("canonical", atoms.res_name.copy())
    atoms.set_annotation("ref_pos", np.zeros((len(atoms), 3), dtype=np.float32))
    atoms.set_annotation("ref_mask", np.zeros(len(atoms), dtype=np.int64))
    atoms.set_annotation("ref_charge", np.ones(len(atoms), dtype=np.int64))
    atoms.set_annotation("local_atom", np.zeros(len(atoms), dtype=np.int64))
    # Inter-residue C-N bond on protein (idx 2 -> idx 6) and O3'-P bond on RNA (idx 22 -> idx 26).
    bonds = np.array([[2, 6, 1], [22, 26, 1]], dtype=np.uint32)
    atoms.bonds = struc.BondList(len(atoms), bonds)

    s_atoms, s_tokens = sanitize_unknown_residue_atoms(atoms, tokens)
    # 2x4 protein + 2x12 RNA + 1x11 DNA + 2 ligand = 45 atoms.
    assert len(s_atoms) == 45
    assert s_atoms.atom_name[:4].tolist() == ["N", "CA", "C", "O"]
    assert s_atoms.atom_name[4:8].tolist() == ["N", "CA", "C", "O"]
    np.testing.assert_allclose(s_atoms.ref_pos[:4], GENERIC_BACKBONE_REFERENCE)
    assert s_atoms.ref_mask[:8].tolist() == [1] * 8
    assert s_atoms.ref_charge[:8].tolist() == [0] * 8
    assert s_atoms.local_atom[:4].tolist() == [0, 1, 2, 3]
    # Ligand UNK kept intact with its original 2 atoms.
    assert s_atoms.atom_name[-2:].tolist() == ["C1", "C2"]
    assert s_atoms.ref_charge[-2:].tolist() == [1, 1]
    # Inter-residue C-N bond remapped to (2, 4) and RNA O3'-P bond remapped to (16, 20).
    remapped = {tuple(sorted((int(a), int(b)))) for a, b, _ in s_atoms.bonds.as_array()}
    assert (2, 4) in remapped
    assert (16, 20) in remapped

    # Structural tokens: protein UNK -> single protein_bb (1), RNA N -> single rna_bb (5), DNA DN -> single dna_bb (3).
    sub = structural_tokens(s_atoms, s_tokens)
    assert [t["role"] for t in sub] == [1, 1, 5, 5, 3, 0, 0]

    # BondFeatureGenerator anchors distogram_rep_atom_mask on CA / C1' for UNK/N/DN.
    bond_feats = BondFeatureGenerator()({}, {"_row": {"structure": {"atoms": s_atoms, "tokens": s_tokens}}})
    dist_rep = bond_feats["distogram_rep_atom_mask"]
    assert dist_rep.sum().item() == len(s_tokens)
    for token in s_tokens[:5]:
        assert dist_rep[token["center"]].item() == 1
        assert sum(int(dist_rep[i].item()) for i in token["atoms"]) == 1


def test_masked_external_feature_sanitizer_and_template_slots() -> None:
    """``MaskedExternalFeatureSanitizer`` clears MSA/template identity at masked tokens and updates template slots."""
    from bionemo_ir.data.features.template_transfer import TEMPLATE_TRANSFER_COLUMN
    from bionemo_ir.models.opendde.components.feature_generators import MaskedExternalFeatureSanitizer
    from bionemo_ir.models.protenix.const import RESTYPES

    # 3 tokens: 0 = antigen ALA (kept), 1 = binder protein UNK (masked), 2 = RNA N (masked).
    atoms = struc.array(
        [
            struc.Atom([0.0, 0.0, 0.0], chain_id="A", res_id=1, res_name="ALA", atom_name="CA", element="C"),
            struc.Atom([1.0, 0.0, 0.0], chain_id="B", res_id=1, res_name="UNK", atom_name="CA", element="C"),
            struc.Atom([2.0, 0.0, 0.0], chain_id="C", res_id=1, res_name="N", atom_name="C1'", element="C"),
        ]
    )
    atoms.set_annotation("mol_type", np.array([0, 0, 2], dtype=np.int64))
    tokens = [
        {"atoms": [0], "center": 0, "standard": True},
        {"atoms": [1], "center": 1, "standard": True},
        {"atoms": [2], "center": 2, "standard": True},
    ]
    batch = {
        "msa": torch.tensor([[0, 5, 21], [1, 6, 22], [2, 7, 23]], dtype=torch.long),
        "msa_mask": torch.ones(3, 3, dtype=torch.bool),
        "profile": torch.full((3, 32), 0.25, dtype=torch.float32),
        "has_deletion": torch.ones(3, 3, dtype=torch.float32),
        "deletion_value": torch.ones(3, 3, dtype=torch.float32),
        "deletion_mean": torch.ones(3, dtype=torch.float32),
        "template_aatype": torch.tensor([[0, 3, 21], [1, 4, 22]], dtype=torch.long),
        "template_pseudo_beta_mask": torch.ones(2, 3, 3, dtype=torch.float32),
        "template_backbone_frame_mask": torch.ones(2, 3, 3, dtype=torch.float32),
        "template_distogram": torch.ones(2, 3, 3, 39, dtype=torch.float32),
        "template_unit_vector": torch.ones(2, 3, 3, 3, dtype=torch.float32),
    }
    # Zero out slot 1 on antigen cell (0, 0) so after sanitization slot 0 is active and slot 1 becomes empty.
    batch["template_pseudo_beta_mask"][1, 0, 0] = 0.0
    batch["template_backbone_frame_mask"][1, 0, 0] = 0.0
    batch["template_distogram"][1, 0, 0] = 0.0
    batch["template_unit_vector"][1, 0, 0] = 0.0

    context: dict = {"_row": {"structure": {"atoms": atoms, "tokens": tokens}}}
    out = MaskedExternalFeatureSanitizer()(batch, context)

    # Antigen column 0 untouched.
    assert out["msa"][:, 0].tolist() == [0, 1, 2]
    assert out["deletion_mean"][0].item() == 1.0
    # Masked protein UNK (col 1): row 0 = UNK (20), rows 1: = gap (31).
    assert out["msa"][:, 1].tolist() == [RESTYPES["UNK"], RESTYPES["-"], RESTYPES["-"]]
    # Masked RNA N (col 2): row 0 = N (25), rows 1: = gap (31).
    assert out["msa"][:, 2].tolist() == [RESTYPES["N"], RESTYPES["-"], RESTYPES["-"]]
    assert out["profile"][1, RESTYPES["UNK"]].item() == pytest.approx(1.0 / 3.0)
    assert out["profile"][1, RESTYPES["-"]].item() == pytest.approx(2.0 / 3.0)
    assert out["profile"][2, RESTYPES["N"]].item() == pytest.approx(1.0 / 3.0)
    assert out["has_deletion"][:, 1:].sum().item() == 0.0
    assert out["deletion_value"][:, 1:].sum().item() == 0.0
    assert out["deletion_mean"][1:].sum().item() == 0.0
    # Template aatype: protein masked col 1 -> UNK (20); RNA col 2 untouched; antigen col 0 untouched.
    assert out["template_aatype"][:, 0].tolist() == [0, 1]
    assert out["template_aatype"][:, 1].tolist() == [RESTYPES["UNK"], RESTYPES["UNK"]]
    assert out["template_aatype"][:, 2].tolist() == [21, 22]
    # Template pair masks/distogram/unit_vector zeroed on both rows and cols for masked indices {1, 2}.
    for name in (
        "template_pseudo_beta_mask",
        "template_backbone_frame_mask",
        "template_distogram",
        "template_unit_vector",
    ):
        assert out[name][:, 1:, ...].sum().item() == 0.0
        assert out[name][:, :, 1:, ...].sum().item() == 0.0
        assert out[name][0, 0, 0].sum().item() > 0.0
        recorded_tensor, active_slots = context[TEMPLATE_TRANSFER_COLUMN][name]
        assert recorded_tensor is out[name]
        assert active_slots == (0,)

    # Weighted msa_mask (row 2 masked out on col 1) preserves weighted profile ratios.
    batch_weighted = {
        **batch,
        "msa_mask": torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 0.0, 1.0]], dtype=torch.float32),
    }
    out_weighted = MaskedExternalFeatureSanitizer()(batch_weighted, context)
    assert out_weighted["profile"][1, RESTYPES["UNK"]].item() == pytest.approx(0.5)
    assert out_weighted["profile"][1, RESTYPES["-"]].item() == pytest.approx(0.5)
    assert out_weighted["profile"][2, RESTYPES["N"]].item() == pytest.approx(1.0 / 3.0)
    assert out_weighted["profile"][2, RESTYPES["-"]].item() == pytest.approx(2.0 / 3.0)


def test_hetero_peptide_linking_ligand_unk_keeps_ligand_identity() -> None:
    """Declared CCD ligand UNK (``mol_type=protein``, ``hetero=True``) is never sanitized or masked as polymer."""
    from bionemo_ir.models.opendde.components.design import masked_polymer_tokens, sanitize_unknown_residue_atoms
    from bionemo_ir.models.opendde.components.feature_generators import BondFeatureGenerator

    # Chain A: protein polymer UNK (hetero=False) with sidechain CB.
    # Chain B: declared peptide-linking CCD ligand UNK (mol_type=0/protein, hetero=True) with N, CA, C, O, CB.
    atom_objs = [
        *[
            struc.Atom(
                [0.0, 0.0, 0.0], chain_id="A", res_id=1, res_name="UNK", atom_name=aname, element=aname[0], hetero=False
            )
            for aname in ("N", "CA", "C", "O", "CB")
        ],
        *[
            struc.Atom(
                [1.0, 0.0, 0.0], chain_id="B", res_id=1, res_name="UNK", atom_name=aname, element=aname[0], hetero=True
            )
            for aname in ("N", "CA", "C", "O", "CB")
        ],
    ]
    atoms = struc.array(atom_objs)
    atoms.set_annotation("mol_type", np.zeros(len(atoms), dtype=np.int64))
    atoms.set_annotation("asym", np.array([0] * 5 + [1] * 5, dtype=np.int64))
    atoms.set_annotation("canonical", atoms.res_name.copy())
    atoms.set_annotation("ref_pos", np.zeros((len(atoms), 3), dtype=np.float32))
    atoms.set_annotation("ref_mask", np.zeros(len(atoms), dtype=np.int64))
    atoms.set_annotation("ref_charge", np.ones(len(atoms), dtype=np.int64))
    atoms.set_annotation("local_atom", np.zeros(len(atoms), dtype=np.int64))
    atoms.bonds = struc.BondList(len(atoms))
    tokens = [
        {"atoms": [0, 1, 2, 3, 4], "center": 1, "standard": True},
        {"atoms": [5, 6, 7, 8, 9], "center": 6, "standard": True},
    ]

    s_atoms, s_tokens = sanitize_unknown_residue_atoms(atoms, tokens)
    # Polymer UNK shrunk from 5 -> 4 atoms; hetero ligand UNK kept all 5 atoms and hetero=True.
    assert len(s_atoms) == 9
    assert s_atoms.atom_name[:4].tolist() == ["N", "CA", "C", "O"]
    assert s_atoms.hetero[:4].tolist() == [False] * 4
    assert s_atoms.atom_name[4:].tolist() == ["N", "CA", "C", "O", "CB"]
    assert s_atoms.hetero[4:].tolist() == [True] * 5
    assert s_atoms.ref_charge[4:].tolist() == [1] * 5

    # Only the non-hetero polymer UNK token is marked masked.
    masked, _ = masked_polymer_tokens(s_atoms, s_tokens)
    assert masked.tolist() == [True, False]

    # BondFeatureGenerator anchors polymer UNK on CA while leaving hetero ligand UNK on CB (Protenix default).
    bond_feats = BondFeatureGenerator()({}, {"_row": {"structure": {"atoms": s_atoms, "tokens": s_tokens}}})
    dist_rep = bond_feats["distogram_rep_atom_mask"]
    assert dist_rep[s_tokens[0]["atoms"]].tolist() == [0, 1, 0, 0]  # polymer UNK -> CA
    assert dist_rep[s_tokens[1]["atoms"]].tolist() == [0, 0, 0, 0, 1]  # hetero UNK -> CB untouched


def test_opendde_context_generator_rejects_missing_chain_id() -> None:
    """``OpenDDEContextGenerator`` rejects polymers with ``chain_id=None`` or empty chain IDs with ``ValueError``."""
    from bionemo_ir.models.opendde.components.tokenizer import OpenDDEContextGenerator

    gen = OpenDDEContextGenerator()
    for bad_chain_id in (None, "", [], ["A", ""]):
        with pytest.raises(ValueError, match="chain_id"):
            gen({"polymers": [{"polymer_type": "protein", "sequence": "AC", "chain_id": bad_chain_id}]})
