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
"""CCD ligands come from ``mol_dir`` for Boltz-2 and from ``ccd.pkl`` for Boltz-1."""

from __future__ import annotations

import pickle
from pathlib import Path

import pytest
from rdkit import Chem

from bionemo_ir.models.boltz1.components.feature_context import Boltz1ContextGenerator
from bionemo_ir.models.boltz2.components import feature_context
from bionemo_ir.models.boltz2.components.feature_context import Boltz2ContextGenerator
from bionemo_ir.models.boltz2.const import bond_type_ids

_PARSED = {"polymers": [{"polymer_type": "ccd_ligand", "chain_id": ["B"], "sequence": "BNZ"}]}


def _named_mol(mol: Chem.Mol) -> Chem.Mol:
    for i, atom in enumerate(mol.GetAtoms()):
        atom.SetProp("name", f"C{i + 1}")
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(i, (float(i), 0.0, 0.0))
    conf.SetProp("name", "Ideal")
    mol.AddConformer(conf, assignId=True)
    return mol


@pytest.fixture
def stores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Benzene in both stores: aromatic in ``mol_dir``, kekulized in ``ccd.pkl``."""
    monkeypatch.setattr(feature_context, "canonical_tokens", ())
    Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)
    aromatic = _named_mol(Chem.MolFromSmiles("c1ccccc1"))
    kekulized = Chem.Mol(aromatic)
    Chem.Kekulize(kekulized, clearAromaticFlags=True)
    mol_dir = tmp_path / "mols"
    mol_dir.mkdir()
    with open(mol_dir / "BNZ.pkl", "wb") as f:
        pickle.dump(aromatic, f)
    ccd_path = tmp_path / "ccd.pkl"
    with open(ccd_path, "wb") as f:
        pickle.dump({"BNZ": kekulized}, f)
    return ccd_path, mol_dir


def _bond_types(generator: Boltz2ContextGenerator) -> set[int]:
    structure = generator(_PARSED)["structure"]
    return {int(b["type"]) for b in structure["bonds"]}


def test_boltz2_loads_ccd_ligand_from_mol_dir(stores: tuple[Path, Path]) -> None:
    ccd_path, mol_dir = stores
    bond_types = _bond_types(Boltz2ContextGenerator(ccd_path=ccd_path, mol_dir=mol_dir))
    assert bond_types == {bond_type_ids["AROMATIC"]}


def test_boltz1_keeps_ccd_ligand_from_ccd_pkl(stores: tuple[Path, Path]) -> None:
    ccd_path, mol_dir = stores
    bond_types = _bond_types(Boltz1ContextGenerator(ccd_path=ccd_path, mol_dir=mol_dir))
    assert bond_type_ids["AROMATIC"] not in bond_types
    assert bond_types <= {bond_type_ids["SINGLE"], bond_type_ids["DOUBLE"]}


def test_ligand_codes_absent_from_mol_dir_are_left_to_ccd_pkl(stores: tuple[Path, Path]) -> None:
    ccd_path, mol_dir = stores
    parsed = {"polymers": [{"polymer_type": "ccd_ligand", "chain_id": ["B"], "sequence": "BNZ_ZZZ"}]}
    loaded = Boltz2ContextGenerator(ccd_path=ccd_path, mol_dir=mol_dir)._load_ccd_ligands(parsed)
    assert set(loaded) == {"BNZ"}


def test_boltz2_falls_back_to_ccd_pkl_when_ligand_absent_from_mol_dir(stores: tuple[Path, Path]) -> None:
    ccd_path, mol_dir = stores
    (mol_dir / "BNZ.pkl").unlink()
    context = Boltz2ContextGenerator(ccd_path=ccd_path, mol_dir=mol_dir)(_PARSED)
    bond_types = {int(b["type"]) for b in context["structure"]["bonds"]}
    assert bond_types == {bond_type_ids["SINGLE"], bond_type_ids["DOUBLE"]}
    assert "BNZ" in context["molecules"]
