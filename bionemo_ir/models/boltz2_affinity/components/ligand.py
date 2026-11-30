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
"""Ligand standardization, validation, and molecular-weight helpers for Boltz-2 Affinity."""

from __future__ import annotations

from bionemo_ir._extras import pipeline_extra
from bionemo_ir.logger import logger

with pipeline_extra():
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.rdMolDescriptors import CalcNumHeavyAtoms

MAX_AFFINITY_LIGAND_ATOMS = 128
WARN_AFFINITY_LIGAND_ATOMS = 56


def standardize_smiles(smiles: str) -> str:
    """Standardize an affinity ligand SMILES string with RDKit.

    Sanitizes the molecule, selects the largest fragment via
    ``LargestFragmentChooser``, and applies ``Cleanup``.
    """
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        raise ValueError(f"Failed to parse affinity ligand SMILES: {smiles!r}")

    Chem.SanitizeMol(mol)
    chooser = rdMolStandardize.LargestFragmentChooser()
    mol = chooser.choose(mol)
    mol = rdMolStandardize.Cleanup(mol)

    canonical = Chem.MolToSmiles(mol)
    if Chem.MolFromSmiles(canonical) is None:
        raise ValueError(f"Affinity ligand molecule is invalid after standardization: {smiles!r}")
    return canonical


def validate_affinity_ligand_mol(mol: Chem.Mol, label: str = "ligand") -> int:
    """Validate heavy-atom count for the affinity module (<=128 atoms; warns >56)."""
    n_heavy = int(CalcNumHeavyAtoms(mol))
    if n_heavy > MAX_AFFINITY_LIGAND_ATOMS:
        raise ValueError(
            f"The ligand {label!r} for affinity has {n_heavy} heavy atoms; ligands with more than "
            f"{MAX_AFFINITY_LIGAND_ATOMS} atoms are not supported in the affinity prediction module."
        )
    if n_heavy > WARN_AFFINITY_LIGAND_ATOMS:
        logger.warning(
            f"Affinity ligand {label!r} has {n_heavy} heavy atoms (>{WARN_AFFINITY_LIGAND_ATOMS} training max); "
            "affinity output might be inaccurate."
        )
    return n_heavy


def compute_affinity_mw(mol: Chem.Mol) -> float:
    """Return molecular weight in Daltons (matching ``AllChem.Descriptors.MolWt``)."""
    return float(Descriptors.MolWt(mol))
