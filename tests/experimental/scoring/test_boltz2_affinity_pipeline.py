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
"""CPU unit tests for the Boltz-2 Affinity data pipeline components."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
from rdkit import Chem

from bionemo_ir.data.schemas import FoldingOutput, ScoringRequest
from bionemo_ir.models.boltz2.components.structure import build_structure_from_input
from bionemo_ir.models.boltz2_affinity.components.cropper import AffinityCropper
from bionemo_ir.models.boltz2_affinity.components.feature_context import Boltz2AffinityContextGenerator
from bionemo_ir.models.boltz2_affinity.components.featurizer import Boltz2AffinityFeaturizer
from bionemo_ir.models.boltz2_affinity.components.ligand import (
    compute_affinity_mw,
    standardize_smiles,
    validate_affinity_ligand_mol,
)
from bionemo_ir.models.boltz2_affinity.components.structure import extract_coords_and_parsed_from_structure_source
from bionemo_ir.models.boltz2_affinity.components.tokenizer_logic import tokenize_affinity_structure
from bionemo_ir.models.boltz2_affinity.const import (
    bond_type_ids,
    contact_conditioning_info,
    method_types_ids,
    ref_atoms,
)


def _make_named_conformer_mol(name: str, atom_names: list[str]) -> Chem.Mol:
    rw = Chem.RWMol()
    for i, aname in enumerate(atom_names):
        sym = "N" if aname.startswith("N") else "O" if aname.startswith("O") else "C"
        idx = rw.AddAtom(Chem.Atom(sym))
        rw.GetAtomWithIdx(idx).SetProp("name", aname)
        if i > 0:
            rw.AddBond(i - 1, i, Chem.BondType.SINGLE)
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    conf = Chem.Conformer(len(atom_names))
    for i in range(len(atom_names)):
        conf.SetAtomPosition(i, (float(i), 0.1 * i, 0.0))
    conf.SetProp("name", "Ideal")
    mol.AddConformer(conf, assignId=True)
    return mol


@pytest.fixture
def mini_ccd_and_mols(tmp_path: Path) -> tuple[Path, Path]:
    Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)
    mol_dir = tmp_path / "mols"
    mol_dir.mkdir()
    ccd: dict[str, Chem.Mol] = {}

    from bionemo_ir.models.boltz2_affinity.const import canonical_tokens

    for tok in canonical_tokens:
        atom_names = ref_atoms.get(tok, ["N", "CA", "C", "O"])
        mol = _make_named_conformer_mol(tok, atom_names)
        ccd[tok] = mol
        with open(mol_dir / f"{tok}.pkl", "wb") as f:
            pickle.dump(mol, f)

    # Custom CCD ligand component ("LIG")
    lig = _make_named_conformer_mol("LIG", ["C1", "C2", "O1", "N1"])
    ccd["LIG"] = lig
    with open(mol_dir / "LIG.pkl", "wb") as f:
        pickle.dump(lig, f)

    # Extra minimal nucleotide stubs for canonical_tokens lookup safety
    ccd_path = tmp_path / "ccd.pkl"
    with open(ccd_path, "wb") as f:
        pickle.dump(ccd, f)
    return ccd_path, mol_dir


def test_ligand_helpers_standardize_validate_and_mw(monkeypatch: pytest.MonkeyPatch) -> None:
    from bionemo_ir.models.boltz2_affinity.components import ligand as ligand_mod

    canonical = standardize_smiles("C(C(=O)O)N.[Na+]")
    assert "." not in canonical
    mol = Chem.MolFromSmiles(canonical)
    assert validate_affinity_ligand_mol(mol, label="gly") == 5
    assert 74.0 < compute_affinity_mw(mol) < 76.0

    # >56 atoms logs a warning; >128 atoms raises ValueError
    warnings: list[str] = []
    monkeypatch.setattr(ligand_mod.logger, "warning", lambda msg, *a, **kw: warnings.append(str(msg)))
    big_57 = Chem.MolFromSmiles("C" * 57)
    assert validate_affinity_ligand_mol(big_57, label="big57") == 57
    assert any("affinity output might be inaccurate" in w for w in warnings)

    too_big = Chem.MolFromSmiles("C" * 129)
    with pytest.raises(ValueError, match="128 atoms"):
        validate_affinity_ligand_mol(too_big, label="huge")


def test_affinity_cropper_selects_pocket_around_ligand(mini_ccd_and_mols: tuple[Path, Path]) -> None:
    ccd_path, _ = mini_ccd_and_mols
    with open(ccd_path, "rb") as f:
        ccd = pickle.load(f)

    # 300-residue protein + 4-atom CCD ligand placed near residue indices 150..160
    polymers = [
        {"polymer_type": "protein", "chain_id": ["A"], "sequence": "A" * 300},
        {"polymer_type": "ccd_ligand", "chain_id": ["B"], "sequence": "LIG"},
    ]
    structure, _, _ = build_structure_from_input({"polymers": polymers}, ccd)

    # Position chain A linearly along X (spacing 3.8 A) and place ligand near residue 155
    for res in structure.residues[:300]:
        x = float(res.res_idx) * 3.8
        for ai in range(res.atom_idx, res.atom_idx + res.atom_num):
            xyz = (x, 0.0, 0.0)
            structure.atoms[ai].coords = xyz
            structure.atoms[ai].is_present = True
            structure.coords[ai, :] = xyz
    lig_chain = structure.chains[1]
    for ai in range(lig_chain.atom_idx, lig_chain.atom_idx + lig_chain.atom_num):
        xyz = (155.0 * 3.8, 4.0, 0.0)
        structure.atoms[ai].coords = xyz
        structure.atoms[ai].is_present = True
        structure.coords[ai, :] = xyz

    tokens, bonds = tokenize_affinity_structure(structure, affinity_chain_id=lig_chain.asym_id)
    assert len(tokens) == 304
    assert sum(1 for t in tokens if t.affinity_mask) == 4

    cropped_tokens, cropped_bonds = AffinityCropper(neighborhood_size=10, max_tokens_protein=200).crop(
        tokens, bonds, max_tokens=256, max_atoms=2048
    )
    prot_cropped = [t for t in cropped_tokens if t.asym_id == 0]
    lig_cropped = [t for t in cropped_tokens if t.asym_id == 1]
    assert len(lig_cropped) == 4
    assert 0 < len(prot_cropped) <= 200
    assert len(cropped_tokens) <= 256
    # Nearest residues around 155 must be included while distant ends (0, 299) are dropped
    kept_res_idxs = {t.res_idx for t in prot_cropped}
    assert 155 in kept_res_idxs
    assert 0 not in kept_res_idxs and 299 not in kept_res_idxs
    assert all(
        b.token_1 in {t.token_idx for t in cropped_tokens} and b.token_2 in {t.token_idx for t in cropped_tokens}
        for b in cropped_bonds
    )


def test_cropped_msa_atom_and_token_featurization(mini_ccd_and_mols: tuple[Path, Path]) -> None:
    ccd_path, mol_dir = mini_ccd_and_mols
    a3m = ">query\n" + "A" * 240 + "\n>hit1\n" + ("G" * 120 + "A" * 120) + "\n>hit2\n" + ("V" * 240) + "\n"
    featurizer = Boltz2AffinityFeaturizer(
        metadata={"ccd_path": str(ccd_path), "mol_dir": str(mol_dir)},
        crop=True,
        max_tokens_protein=60,
        max_tokens=80,
    )

    # Supply FoldingOutput placing residue 120 closest to ligand B
    n_rows = 240 + 4
    atom_pos = np.zeros((n_rows, 37, 3), dtype=np.float32)
    atom_mask = np.zeros((n_rows, 37), dtype=np.float32)
    res_indices = np.array([*(i + 1 for i in range(240)), 1, 1, 1, 1], dtype=np.int64)
    chain_indices = np.array([*(0 for _ in range(240)), 1, 1, 1, 1], dtype=np.int64)
    res_names = [*("ALA" for _ in range(240)), "LIG", "LIG", "LIG", "LIG"]
    atom_names = np.full((n_rows, 37), "", dtype=object)
    for i in range(240):
        atom_pos[i, :5, 0] = float(i) * 4.0
        atom_mask[i, :5] = 1.0
        atom_names[i, :5] = ["N", "CA", "C", "O", "CB"]
    for j, lname in enumerate(["C1", "C2", "O1", "N1"]):
        atom_pos[240 + j, 0] = [120.0 * 4.0, 3.0 + j * 0.5, 0.0]
        atom_mask[240 + j, 0] = 1.0
        atom_names[240 + j, 0] = lname

    fo = FoldingOutput(
        atom_positions=atom_pos,
        residue_types=np.zeros(n_rows, dtype=np.int64),
        atom_mask=atom_mask,
        residue_indices=res_indices,
        chain_indices=chain_indices,
        residue_names=res_names,
        atom_names=atom_names,
    )

    req = ScoringRequest(
        input_id="cropped_msa_test",
        polymers=[
            {"polymer_type": "protein", "chain_id": ["A"], "sequence": "A" * 240, "msas": [{"content": a3m}]},
            {"polymer_type": "ccd_ligand", "chain_id": ["B"], "sequence": "LIG"},
        ],
        structure=fo,
        options={"binder": "B"},
    )
    feats = featurizer(req, context={"random_seed": 17})

    n_tok = int(feats["token_index"].shape[1])
    n_atoms = int(feats["atom_pad_mask"].shape[1])
    assert n_tok <= 80
    assert int(feats["affinity_token_mask"].sum().item()) == 4
    assert torch.all(feats["method_feature"] == method_types_ids["other"])
    # Cropped MSA retains all 3 alignment rows (query + hit1 + hit2) rather than dropping to 1!
    assert feats["msa"].shape == (1, 3, n_tok)
    assert feats["profile_affinity"].shape == (1, n_tok, feats["res_type"].shape[-1])
    # Single-sequence profile_affinity stays pure query (no hit1/hit2 contamination)
    assert not torch.equal(feats["profile"][0], feats["profile_affinity"][0])
    # Frame indices stay within cropped atom bounds
    assert int(feats["frames_idx"].max().item()) < n_atoms
    assert float(feats["affinity_mw"].reshape(-1)[0]) > 0.0


def test_gemmi_cif_extraction_and_binder_validation(tmp_path: Path, mini_ccd_and_mols: tuple[Path, Path]) -> None:
    ccd_path, mol_dir = mini_ccd_and_mols
    ctx_gen = Boltz2AffinityContextGenerator(metadata={"ccd_path": str(ccd_path), "mol_dir": str(mol_dir)})

    # Invalid multi-copy binder rejected
    with pytest.raises(ValueError, match="multiple copies"):
        ctx_gen(
            {
                "input_id": "dup",
                "polymers": [
                    {"polymer_type": "protein", "chain_id": ["A"], "sequence": "AAAA"},
                    {"polymer_type": "ccd_ligand", "chain_id": ["B", "C"], "sequence": "LIG"},
                ],
                "affinity_binder": "B",
            }
        )

    # Non-ligand binder rejected
    with pytest.raises(ValueError, match="requires a ligand"):
        ctx_gen(
            {
                "input_id": "prot_binder",
                "polymers": [
                    {"polymer_type": "protein", "chain_id": ["A"], "sequence": "AAAA"},
                    {"polymer_type": "ccd_ligand", "chain_id": ["B"], "sequence": "LIG"},
                ],
                "affinity_binder": "A",
            }
        )

    # Missing binder among multiple ligands raises ValueError
    with pytest.raises(ValueError, match="Multiple ligand chains"):
        ctx_gen(
            {
                "input_id": "ambig",
                "polymers": [
                    {"polymer_type": "protein", "chain_id": ["A"], "sequence": "AAAA"},
                    {"polymer_type": "ccd_ligand", "chain_id": ["B"], "sequence": "LIG"},
                    {"polymer_type": "smiles_ligand", "chain_id": ["C"], "sequence": "CCO"},
                ],
            }
        )


_PDB_SHARED_CHAIN = (
    "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N\n"
    "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00           C\n"
    "ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00  0.00           C\n"
    "ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00  0.00           O\n"
    "ATOM      5  CB  ALA A   1       1.986  -0.760  -1.210  1.00  0.00           C\n"
    "ATOM      6  N   ALA A   2       3.320   1.520   0.000  1.00  0.00           N\n"
    "ATOM      7  CA  ALA A   2       3.950   2.830   0.000  1.00  0.00           C\n"
    "ATOM      8  C   ALA A   2       5.450   2.750   0.000  1.00  0.00           C\n"
    "ATOM      9  O   ALA A   2       6.050   1.680   0.000  1.00  0.00           O\n"
    "ATOM     10  CB  ALA A   2       3.500   3.650  -1.200  1.00  0.00           C\n"
    "HETATM   11  C1  LIG A 101       8.000   1.000   0.000  1.00  0.00           C\n"
    "HETATM   12  C2  LIG A 101       9.400   1.000   0.000  1.00  0.00           C\n"
    "HETATM   13  O1  LIG A 101      10.100   2.100   0.000  1.00  0.00           O\n"
    "HETATM   14  N1  LIG A 101      10.800   0.500   0.000  1.00  0.00           N\n"
    "END\n"
)

_MMCIF_SHARED_AUTH_CHAIN = """# comment before data block
data_shared
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM   1 N N  . ALA A 1 1 ? 0.0  0.0  0.0 1.0 0.0 1   A 1
ATOM   2 C CA . ALA A 1 1 ? 1.5  0.0  0.0 1.0 0.0 1   A 1
ATOM   3 C C  . ALA A 1 1 ? 2.0  1.4  0.0 1.0 0.0 1   A 1
ATOM   4 O O  . ALA A 1 1 ? 1.2  2.4  0.0 1.0 0.0 1   A 1
ATOM   5 C CB . ALA A 1 1 ? 2.0 -0.8 -1.2 1.0 0.0 1   A 1
HETATM 6 C C1 . LIG B 2 . ? 5.0  1.0  0.0 1.0 0.0 101 A 1
HETATM 7 C C2 . LIG B 2 . ? 6.4  1.0  0.0 1.0 0.0 101 A 1
HETATM 8 O O1 . LIG B 2 . ? 7.1  2.1  0.0 1.0 0.0 101 A 1
HETATM 9 N N1 . LIG B 2 . ? 7.8  0.5  0.0 1.0 0.0 101 A 1
"""


def test_structure_path_enforces_input_root_and_structure_text_is_text_only(
    tmp_path: Path,
    mini_ccd_and_mols: tuple[Path, Path],
) -> None:
    ccd_path, mol_dir = mini_ccd_and_mols
    allowed_dir = tmp_path / "allowed"
    outside_dir = tmp_path / "outside"
    allowed_dir.mkdir()
    outside_dir.mkdir()

    inside_pdb = allowed_dir / "complex.pdb"
    outside_pdb = outside_dir / "secret.pdb"
    inside_pdb.write_text(_PDB_SHARED_CHAIN)
    outside_pdb.write_text(_PDB_SHARED_CHAIN)

    featurizer = Boltz2AffinityFeaturizer(
        metadata={"ccd_path": str(ccd_path), "mol_dir": str(mol_dir)},
        input_root=allowed_dir,
    )

    # Path inside input_root succeeds and extracts both protein and same-chain ligand.
    feats = featurizer(ScoringRequest(input_id="inside", structure_path=str(inside_pdb)))
    assert int(feats["affinity_token_mask"].sum().item()) == 4

    # Path outside input_root is rejected when inferring polymers from structure_path.
    with pytest.raises(ValueError, match="outside allowed root"):
        featurizer(ScoringRequest(input_id="escape_extract", structure_path=str(outside_pdb)))

    # Path outside input_root is also rejected when polymers are already supplied (coords-only branch).
    with pytest.raises(ValueError, match="outside allowed root"):
        featurizer(
            ScoringRequest(
                input_id="escape_coords",
                polymers=[
                    {"polymer_type": "protein", "chain_id": ["A"], "sequence": "A"},
                    {"polymer_type": "ccd_ligand", "chain_id": ["B"], "sequence": "LIG"},
                ],
                structure_path=str(outside_pdb),
            )
        )

    # structure_text must never open a filesystem path via gemmi.read_structure(text).
    with pytest.raises(ValueError, match="mmCIF or PDB text"):
        extract_coords_and_parsed_from_structure_source(str(outside_pdb))

    with pytest.raises(ValueError, match="mmCIF or PDB text"):
        featurizer(ScoringRequest(input_id="text_path_bypass", structure_text=str(outside_pdb)))

    with pytest.raises(ValueError, match="mmCIF or PDB text"):
        featurizer(
            ScoringRequest(
                input_id="text_path_coords_bypass",
                polymers=[
                    {"polymer_type": "protein", "chain_id": ["A"], "sequence": "A"},
                    {"polymer_type": "ccd_ligand", "chain_id": ["B"], "sequence": "LIG"},
                ],
                structure_text=str(outside_pdb),
            )
        )


def test_extract_ligands_sharing_polymer_chain_under_own_chain_ids(
    mini_ccd_and_mols: tuple[Path, Path],
) -> None:
    ccd_path, mol_dir = mini_ccd_and_mols

    # 1. mmCIF where protein (label_asym_id=A) and ligand (label_asym_id=B) share auth_asym_id=A.
    parsed_cif, coords_cif = extract_coords_and_parsed_from_structure_source(_MMCIF_SHARED_AUTH_CHAIN)
    assert [(p["polymer_type"], p["chain_id"], p["sequence"]) for p in parsed_cif["polymers"]] == [
        ("protein", ["A"], "A"),
        ("ccd_ligand", ["B"], "LIG"),
    ]
    assert coords_cif[("B", 1, "C1")] == (5.0, 1.0, 0.0)
    assert coords_cif[(1, 1, "C1")] == (5.0, 1.0, 0.0)

    featurizer = Boltz2AffinityFeaturizer(metadata={"ccd_path": str(ccd_path), "mol_dir": str(mol_dir)})
    feats_cif = featurizer(
        ScoringRequest(input_id="shared_cif", structure_text=_MMCIF_SHARED_AUTH_CHAIN, options={"binder": "B"})
    )
    assert int(feats_cif["affinity_token_mask"].sum().item()) == 4

    # 2. PDB where protein and two ligands all share chain A: each ligand gets its own unique chain ID.
    pdb_two_ligs = (
        _PDB_SHARED_CHAIN.replace("END\n", "")
        + "HETATM   15  C1  LIG A 102      13.000   1.000   0.000  1.00  0.00           C\nEND\n"
    )
    parsed_pdb, coords_pdb = extract_coords_and_parsed_from_structure_source(pdb_two_ligs)
    assert len(parsed_pdb["polymers"]) == 3
    chain_ids = [p["chain_id"][0] for p in parsed_pdb["polymers"]]
    assert len(set(chain_ids)) == 3
    assert chain_ids[0] == "A"
    assert [p["polymer_type"] for p in parsed_pdb["polymers"]] == ["protein", "ccd_ligand", "ccd_ligand"]
    assert all(p["sequence"] == "LIG" for p in parsed_pdb["polymers"][1:])
    assert coords_pdb[(chain_ids[1], 1, "C1")] == (8.0, 1.0, 0.0)
    assert coords_pdb[(chain_ids[2], 1, "C1")] == (13.0, 1.0, 0.0)


def test_cropper_retains_ligand_without_overlaid_coordinates(
    mini_ccd_and_mols: tuple[Path, Path],
) -> None:
    ccd_path, mol_dir = mini_ccd_and_mols
    with open(ccd_path, "rb") as f:
        ccd = pickle.load(f)

    polymers = [
        {"polymer_type": "protein", "chain_id": ["A"], "sequence": "A" * 300},
        {"polymer_type": "ccd_ligand", "chain_id": ["B"], "sequence": "LIG"},
    ]
    structure, _, _ = build_structure_from_input({"polymers": polymers}, ccd)
    # Leave all coordinates at default (0, 0, 0) as when no 3D structure was overlaid.
    tokens, bonds = tokenize_affinity_structure(structure, affinity_chain_id=1)
    assert len(tokens) == 304

    cropped_tokens, _ = AffinityCropper(neighborhood_size=10, max_tokens_protein=200).crop(
        tokens, bonds, max_tokens=256, max_atoms=2048
    )
    lig_cropped = [t for t in cropped_tokens if t.affinity_mask]
    prot_cropped = [t for t in cropped_tokens if not t.affinity_mask]
    assert len(lig_cropped) == 4
    assert 0 < len(prot_cropped) <= 200
    assert len(cropped_tokens) <= 256

    # Budget too small for the ligand itself raises instead of silently dropping the binder.
    with pytest.raises(ValueError, match="affinity ligand tokens"):
        AffinityCropper(neighborhood_size=10, max_tokens_protein=200).crop(tokens, bonds, max_tokens=2, max_atoms=2048)

    # End-to-end featurizer with crop=True and no structure coordinates still retains the ligand.
    featurizer = Boltz2AffinityFeaturizer(
        metadata={"ccd_path": str(ccd_path), "mol_dir": str(mol_dir)},
        crop=True,
        max_tokens_protein=60,
        max_tokens=80,
    )
    feats = featurizer(
        ScoringRequest(
            input_id="no_coords_long_prot",
            polymers=[
                {"polymer_type": "protein", "chain_id": ["A"], "sequence": "A" * 300},
                {"polymer_type": "ccd_ligand", "chain_id": ["B"], "sequence": "LIG"},
            ],
        )
    )
    assert int(feats["token_index"].shape[1]) <= 80
    assert int(feats["affinity_token_mask"].sum().item()) == 4


def test_ccd_ligand_uses_mol_dir_aromatic_bonds_not_ccd_pkl(mini_ccd_and_mols: tuple[Path, Path]) -> None:
    """CCD ligands are parsed from ``mol_dir`` (aromatic bonds), not from the kekulized ``ccd.pkl``."""
    ccd_path, mol_dir = mini_ccd_and_mols
    Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)
    benzene = Chem.MolFromSmiles("c1ccccc1")  # aromatic bonds, as in the shipped mols/ store
    kekulized = Chem.Mol(benzene)
    Chem.Kekulize(kekulized, clearAromaticFlags=True)  # single/double bonds, as in ccd.pkl
    for mol in (benzene, kekulized):
        for i, atom in enumerate(mol.GetAtoms()):
            atom.SetProp("name", f"C{i + 1}")
        conf = Chem.Conformer(mol.GetNumAtoms())
        for i in range(mol.GetNumAtoms()):
            conf.SetAtomPosition(i, (float(i), 0.0, 0.0))
        conf.SetProp("name", "Ideal")
        mol.AddConformer(conf, assignId=True)
    with open(mol_dir / "BNZ.pkl", "wb") as f:
        pickle.dump(benzene, f)
    with open(ccd_path, "rb") as f:
        ccd = pickle.load(f)
    ccd["BNZ"] = kekulized
    with open(ccd_path, "wb") as f:
        pickle.dump(ccd, f)

    ctx_gen = Boltz2AffinityContextGenerator(metadata={"ccd_path": str(ccd_path), "mol_dir": str(mol_dir)}, crop=False)
    ctx = ctx_gen(
        {
            "input_id": "bnz",
            "polymers": [
                {"polymer_type": "protein", "chain_id": ["A"], "sequence": "AAAA"},
                {"polymer_type": "ccd_ligand", "chain_id": ["B"], "sequence": "BNZ"},
            ],
            "affinity_binder": "B",
        }
    )
    bond_types = {int(b["type"]) for b in ctx["structure"]["bonds"] if int(b["type"]) != bond_type_ids["COVALENT"]}
    assert bond_type_ids["AROMATIC"] in bond_types


@pytest.mark.parametrize(
    ("smiles", "expected"),
    [
        # OSS reads ``MolWt`` off the SMILES ligand right after ``RemoveHs(sanitize=False)``: heavy atoms only (benzene
        # is 6 x 12.011, not the 78.114 of C6H6), plus the one hydrogen a stereo centre keeps (L-alanine, 83.046).
        ("c1ccccc1", 72.066),
        ("C[C@H](N)C(=O)O", 83.046),
    ],
)
def test_affinity_mw_of_a_smiles_ligand_is_the_oss_value(
    mini_ccd_and_mols: tuple[Path, Path], smiles: str, expected: float
) -> None:
    ccd_path, mol_dir = mini_ccd_and_mols
    ctx_gen = Boltz2AffinityContextGenerator(metadata={"ccd_path": str(ccd_path), "mol_dir": str(mol_dir)}, crop=False)
    ctx = ctx_gen(
        {
            "input_id": "smi",
            "polymers": [
                {"polymer_type": "protein", "chain_id": ["A"], "sequence": "AAAA"},
                {"polymer_type": "smiles_ligand", "chain_id": ["B"], "sequence": smiles},
            ],
            "affinity_binder": "B",
        }
    )
    assert ctx["affinity_mw"] == pytest.approx(expected, abs=1e-3)


def test_affinity_mw_of_a_ccd_ligand_is_the_weight_of_its_mol_dir_molecule(
    mini_ccd_and_mols: tuple[Path, Path],
) -> None:
    ccd_path, mol_dir = mini_ccd_and_mols
    with open(mol_dir / "LIG.pkl", "rb") as f:
        expected = compute_affinity_mw(pickle.load(f))
    ctx_gen = Boltz2AffinityContextGenerator(metadata={"ccd_path": str(ccd_path), "mol_dir": str(mol_dir)}, crop=False)
    ctx = ctx_gen(
        {
            "input_id": "ccd",
            "polymers": [
                {"polymer_type": "protein", "chain_id": ["A"], "sequence": "AAAA"},
                {"polymer_type": "ccd_ligand", "chain_id": ["B"], "sequence": "LIG"},
            ],
            "affinity_binder": "B",
        }
    )
    assert ctx["affinity_mw"] == pytest.approx(expected, abs=1e-3)


def test_affinity_context_applies_pocket_and_bond_constraints(mini_ccd_and_mols: tuple[Path, Path]) -> None:
    """The affinity trunk is conditioned on the request's constraints, as OSS Boltz-2 does."""
    from bionemo_ir.data.schemas import BondConstraint, PocketConstraint
    from bionemo_ir.models.boltz2_affinity.components.featurizer import process_affinity_token_features
    from bionemo_ir.models.boltz2_affinity.const import Structure as AffinityStructure
    from bionemo_ir.models.boltz2_affinity.const import Token as AffinityToken
    from bionemo_ir.models.boltz2_affinity.const import TokenBond as AffinityTokenBond

    ccd_path, mol_dir = mini_ccd_and_mols
    ctx_gen = Boltz2AffinityContextGenerator(metadata={"ccd_path": str(ccd_path), "mol_dir": str(mol_dir)}, crop=False)
    ctx = ctx_gen(
        {
            "input_id": "con",
            "polymers": [
                {"polymer_type": "protein", "chain_id": ["A"], "sequence": "AAAA"},
                {"polymer_type": "ccd_ligand", "chain_id": ["B"], "sequence": "LIG"},
            ],
            "affinity_binder": "B",
            "constraints": [
                dict(PocketConstraint("B", [["A", 2]], force=True)),
                dict(BondConstraint(["A", 1, "N"], ["B", 1, "C1"])),
            ],
        }
    )
    options = ctx["inference_options"]
    assert options["pocket_constraints"][0]["force"] is False  # the affinity run never steers
    tokens = [AffinityToken.from_dict(t) for t in ctx["tokens"]]
    bonds = [AffinityTokenBond.from_dict(b) for b in ctx["token_bonds"]]
    feats = process_affinity_token_features(
        tokens,
        bonds,
        AffinityStructure.from_dict(ctx["structure"]),
        pocket_constraints=options["pocket_constraints"],
    )
    assert (feats["contact_conditioning"].argmax(-1) == contact_conditioning_info["BINDER>POCKET"]).any()
    assert any(int(b["type"]) == bond_type_ids["COVALENT"] for b in ctx["structure"]["bonds"])


def test_scoring_request_constraints_reach_the_affinity_parsed_input() -> None:
    from bionemo_ir.data.schemas import PocketConstraint
    from bionemo_ir.models.boltz2_affinity.components.featurizer import _normalize_to_parsed

    request = ScoringRequest(
        input_id="r",
        polymers=[
            {
                "polymer_type": "protein",
                "chain_id": ["A"],
                "sequence": "AAAS",
                "modifications": [{"ccd": "SEP", "position": 4}],
                "cyclic": True,
            },
            {"polymer_type": "smiles_ligand", "chain_id": ["B"], "sequence": "CCO"},
        ],
        constraints=[dict(PocketConstraint("B", [["A", 2]]))],
        options={"binder": "B"},
    )
    parsed = _normalize_to_parsed(request)
    assert parsed["constraints"][0]["binder"] == "B"
    assert parsed["polymers"][0]["modifications"] == [{"ccd": "SEP", "position": 4}]
    assert parsed["polymers"][0]["cyclic"] is True


def test_parsed_request_keeps_and_merges_top_level_constraints() -> None:
    from bionemo_ir.data.schemas import ContactConstraint, PocketConstraint
    from bionemo_ir.models.boltz2_affinity.components.featurizer import _normalize_to_parsed

    polymers = [{"polymer_type": "protein", "chain_id": ["A"], "sequence": "AAAS"}]
    pocket = dict(PocketConstraint("B", [["A", 2]]))
    contact = dict(ContactConstraint(["A", 1], ["A", 3]))
    parsed = _normalize_to_parsed(
        {"parsed": {"polymers": polymers, "constraints": [pocket]}, "constraints": [contact, pocket]}
    )
    assert [c["constraint_type"] for c in parsed["constraints"]] == ["pocket", "contact"]
    # Only top-level constraints: they still reach a request that already carries ``parsed``.
    parsed = _normalize_to_parsed({"parsed": {"polymers": polymers}, "constraints": [pocket]})
    assert [c["constraint_type"] for c in parsed["constraints"]] == ["pocket"]


def test_affinity_crop_that_drops_a_constraint_site_is_rejected(mini_ccd_and_mols: tuple[Path, Path]) -> None:
    from bionemo_ir.data.schemas import PocketConstraint

    ccd_path, mol_dir = mini_ccd_and_mols
    ctx_gen = Boltz2AffinityContextGenerator(
        metadata={"ccd_path": str(ccd_path), "mol_dir": str(mol_dir)}, crop=True, max_tokens=4
    )
    request = {
        "input_id": "crop",
        "polymers": [
            {"polymer_type": "protein", "chain_id": ["A"], "sequence": "AAAA"},
            {"polymer_type": "ccd_ligand", "chain_id": ["B"], "sequence": "LIG"},
        ],
        "affinity_binder": "B",
        "constraints": [dict(PocketConstraint("B", [["A", 2]]))],
    }
    with pytest.raises(ValueError, match="dropped pocket constraint sites"):
        ctx_gen(request)


def test_affinity_crop_checks_both_endpoints_of_every_requested_bond(mini_ccd_and_mols: tuple[Path, Path]) -> None:
    """A bond-only request must retain every requested bond even when the crop drops other atoms."""
    from bionemo_ir.data.schemas import BondConstraint

    ccd_path, mol_dir = mini_ccd_and_mols
    ctx_gen = Boltz2AffinityContextGenerator(ccd_path=ccd_path, mol_dir=mol_dir, max_tokens=8)
    # The crop keeps the four tokens of A and the four ligand atoms of B, dropping chain C.
    request = {
        "polymers": [
            {"polymer_type": "protein", "chain_id": ["A"], "sequence": "AAAA"},
            {"polymer_type": "protein", "chain_id": ["C"], "sequence": "AAAA"},
            {"polymer_type": "ccd_ligand", "chain_id": ["B"], "sequence": "LIG"},
        ],
        "affinity_binder": "B",
    }
    retained = BondConstraint(["A", 2, "CA"], ["B", "C1"])
    ctx = ctx_gen({**request, "constraints": [retained]})
    assert any(b["type"] == bond_type_ids["COVALENT"] + 1 for b in ctx["token_bonds"])

    for atom1, atom2 in [(["C", 1, "N"], ["B", "C2"]), (["B", "C2"], ["C", 1, "N"])]:
        with pytest.raises(ValueError, match="dropped bond constraint"):
            ctx_gen({**request, "constraints": [retained, BondConstraint(atom1, atom2)]})


def test_affinity_crop_that_drops_the_pocket_binder_chain_is_rejected(mini_ccd_and_mols: tuple[Path, Path]) -> None:
    from bionemo_ir.data.schemas import PocketConstraint

    ccd_path, mol_dir = mini_ccd_and_mols
    ctx_gen = Boltz2AffinityContextGenerator(
        metadata={"ccd_path": str(ccd_path), "mol_dir": str(mol_dir)}, crop=True, max_tokens=8
    )
    request = {
        "input_id": "binder",
        "polymers": [
            {"polymer_type": "protein", "chain_id": ["A"], "sequence": "AAAA"},
            {"polymer_type": "protein", "chain_id": ["C"], "sequence": "AAAA"},
            {"polymer_type": "ccd_ligand", "chain_id": ["B"], "sequence": "LIG"},
        ],
        "affinity_binder": "B",
        # The pocket sits on chain A, which the crop keeps, but its binder, chain C, does not fit.
        "constraints": [dict(PocketConstraint("C", [["A", 2]]))],
    }
    with pytest.raises(ValueError, match="dropped the pocket binder chain"):
        ctx_gen(request)
