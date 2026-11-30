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
"""Boltz-2 Affinity ContextGenerator.

Builds a validated affinity complex :class:`Structure`, standardizes the binder ligand SMILES,
computes ``affinity_mw``, overlays optional 3D coordinates, tokenizes with ``affinity_mask=True``
on the binder ligand, and runs :class:`AffinityCropper` around the ligand's pocket.
"""

from __future__ import annotations

from collections import ChainMap
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

from bionemo_ir._extras import pipeline_extra
from bionemo_ir.data.path import resolve_input_path
from bionemo_ir.data.schemas.basic import InputParsed
from bionemo_ir.data.utils import load_component_mol
from bionemo_ir.experimental.workflows.components import ContextGeneratorBase
from bionemo_ir.logger import logger
from bionemo_ir.models.boltz2.components.feature_context import Boltz2ContextGenerator, _load_ccd
from bionemo_ir.models.boltz2.components.structure import build_structure_from_input
from bionemo_ir.models.boltz2_affinity.const import Token, canonical_tokens

from .cropper import AffinityCropper
from .ligand import compute_affinity_mw, standardize_smiles, validate_affinity_ligand_mol
from .structure import (
    extract_coords_and_parsed_from_structure_source,
    extract_coords_from_folding_output,
    input_parsed_from_folding_output,
    overlay_structure_coordinates,
)
from .tokenizer_logic import tokenize_affinity_structure

with pipeline_extra():
    from rdkit import Chem

_LIGAND_TYPES = {"ccd_ligand", "smiles_ligand"}


def _chain_ids_of(poly: Mapping[str, Any]) -> list[str]:
    raw = poly.get("chain_id")
    if raw is None:
        return ["A"]
    if isinstance(raw, str):
        return [raw]
    return list(raw)


def _resolve_affinity_binder(polymers: list[dict[str, Any]], binder: str | None) -> str:
    """Resolve and validate the single binder ligand chain id."""
    ligand_chains: list[tuple[str, dict[str, Any]]] = []
    chain_to_poly: dict[str, dict[str, Any]] = {}
    for poly in polymers:
        for cid in _chain_ids_of(poly):
            chain_to_poly[cid] = poly
            if (poly.get("polymer_type") or "protein").lower() in _LIGAND_TYPES:
                ligand_chains.append((cid, poly))

    if binder is None:
        if len(ligand_chains) == 1:
            binder = ligand_chains[0][0]
        elif not ligand_chains:
            raise ValueError("Affinity prediction requires a ligand polymer ('ccd_ligand' or 'smiles_ligand')")
        else:
            raise ValueError(
                f"Multiple ligand chains found ({[cid for cid, _ in ligand_chains]}); "
                "specify 'affinity_binder' explicitly"
            )

    if binder not in chain_to_poly:
        raise ValueError(f"Could not find affinity_binder {binder!r} in input polymers")

    binder_poly = chain_to_poly[binder]
    ptype = (binder_poly.get("polymer_type") or "protein").lower()
    if ptype not in _LIGAND_TYPES:
        raise ValueError(f"Chain {binder!r} has polymer_type={ptype!r}; affinity requires a ligand chain")

    cids = _chain_ids_of(binder_poly)
    if len(cids) > 1:
        raise ValueError(f"Cannot compute affinity for a ligand with multiple copies ({cids})")

    seq = binder_poly.get("sequence") or ""
    if ptype == "ccd_ligand" and "_" in seq:
        raise ValueError(f"Cannot compute affinity for multi-residue CCD ligand {seq!r}")
    return binder


def _remap_cropped_constraints(
    constraints: dict[str, list[dict]],
    old_atom_to_cropped: dict[int, int],
) -> dict[str, list[dict]]:
    """Remap global constraint atom indices onto the cropped atom order."""
    remapped: dict[str, list[dict]] = {}
    for key, entries in constraints.items():
        kept: list[dict] = []
        for entry in entries:
            idxs = entry["atom_idxs"]
            if all(i in old_atom_to_cropped for i in idxs):
                updated = dict(entry)
                updated["atom_idxs"] = tuple(old_atom_to_cropped[i] for i in idxs)
                kept.append(updated)
        remapped[key] = kept
    return remapped


def _cropped_atom_index_map(tokens: list[Token]) -> dict[int, int]:
    mapping: dict[int, int] = {}
    cursor = 0
    for token in tokens:
        for old_idx in range(token.atom_idx, token.atom_idx + token.atom_num):
            mapping[old_idx] = cursor
            cursor += 1
    return mapping


class Boltz2AffinityContextGenerator(ContextGeneratorBase):
    """Context generator for Boltz-2 Affinity prediction and scoring."""

    def __init__(
        self,
        config: Any | None = None,
        metadata: dict[str, Any] | None = None,
        ccd_path: str | Path | None = None,
        mol_dir: str | Path | None = None,
        crop: bool = True,
        neighborhood_size: int = 10,
        max_tokens_protein: int = 200,
        max_tokens: int = 256,
        max_atoms: int = 2048,
        input_root: str | Path | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(config)
        meta = metadata or {}
        ccd = ccd_path or meta.get("ccd_path")
        mol = mol_dir or meta.get("mol_dir")
        root = input_root if input_root is not None else meta.get("input_root")
        self._ccd_path = Path(ccd) if ccd else None
        self._mol_dir = Path(mol) if mol else None
        self._input_root = None if root is None else Path(root).expanduser().resolve()
        self._crop = bool(crop)
        self._cropper = AffinityCropper(
            neighborhood_size=neighborhood_size,
            max_tokens_protein=max_tokens_protein,
        )
        self._max_tokens = max_tokens
        self._max_atoms = max_atoms
        self._required_kwargs = ["parsed"]
        self._ccd: dict[str, Any] | None = None
        self._helper = Boltz2ContextGenerator(
            config=config,
            metadata=metadata,
            ccd_path=self._ccd_path,
            mol_dir=self._mol_dir,
        )

    @property
    def required_kwargs(self) -> list[str]:
        return self._required_kwargs

    @required_kwargs.setter
    def required_kwargs(self, value: list[str]) -> None:
        self._required_kwargs = value

    def prepare(self) -> None:
        if self._ccd_path is not None:
            self._get_ccd()

    def _get_ccd(self) -> dict[str, Any]:
        if self._ccd is None:
            self._ccd = _load_ccd(self._ccd_path)
        return self._ccd

    def __call__(self, parsed: InputParsed | Mapping[str, Any]) -> dict[str, Any]:
        if self._ccd_path is None or not self._ccd_path.exists():
            raise ValueError("ccd_path must be set and exist")
        if self._mol_dir is None or not self._mol_dir.is_dir():
            raise ValueError("mol_dir must be set and exist")

        coord_map: dict[tuple[str | int, int, str], tuple[float, float, float]] = dict(
            parsed.get("_coords_overlay") or {}
        )
        working = deepcopy(dict(parsed))
        binder = working.get("affinity_binder")

        if not working.get("polymers"):
            if working.get("structure_path") is not None:
                resolved_path = resolve_input_path(Path(working["structure_path"]).expanduser(), self._input_root)
                extracted, extracted_coords = extract_coords_and_parsed_from_structure_source(
                    resolved_path,
                    input_id=str(working.get("input_id") or "scoring"),
                    affinity_binder=binder,
                )
                working["polymers"] = extracted["polymers"]
                coord_map = {**extracted_coords, **coord_map}
            elif working.get("structure_text") is not None:
                extracted, extracted_coords = extract_coords_and_parsed_from_structure_source(
                    str(working["structure_text"]),
                    input_id=str(working.get("input_id") or "scoring"),
                    affinity_binder=binder,
                )
                working["polymers"] = extracted["polymers"]
                coord_map = {**extracted_coords, **coord_map}
            elif working.get("structure") is not None:
                extracted, extracted_coords = input_parsed_from_folding_output(
                    working["structure"],
                    input_id=str(working.get("input_id") or "scoring"),
                    affinity_binder=binder,
                )
                working["polymers"] = extracted["polymers"]
                coord_map = {**extracted_coords, **coord_map}
        elif not coord_map:
            if working.get("structure") is not None:
                coord_map = extract_coords_from_folding_output(working["structure"])
            elif working.get("structure_path") is not None:
                resolved_path = resolve_input_path(Path(working["structure_path"]).expanduser(), self._input_root)
                _, coord_map = extract_coords_and_parsed_from_structure_source(resolved_path)
            elif working.get("structure_text") is not None:
                _, coord_map = extract_coords_and_parsed_from_structure_source(str(working["structure_text"]))

        polymers = list(working.get("polymers") or [])
        if not polymers:
            raise ValueError("No polymers in affinity input")

        binder_chain_name = _resolve_affinity_binder(polymers, binder)

        # Standardize SMILES on the affinity binder ligand before building Structure.
        for poly in polymers:
            if binder_chain_name in _chain_ids_of(poly):
                ptype = (poly.get("polymer_type") or "protein").lower()
                if ptype == "smiles_ligand":
                    poly["sequence"] = standardize_smiles(str(poly.get("sequence") or ""))

        # CCD ligands come from ``mol_dir`` (aromatic bond types, no explicit H), as in OSS Boltz-2.
        # ``ccd.pkl`` holds kekulized mols with H; featurizing those shifts the affinity value.
        ligand_mols: dict[str, Chem.Mol] = {}
        for poly in polymers:
            if (poly.get("polymer_type") or "").lower() == "ccd_ligand":
                for code in str(poly.get("sequence") or "").split("_"):
                    mol = load_component_mol(self._mol_dir, code) if code else None
                    if mol is not None:
                        ligand_mols[code] = mol
        ccd = ChainMap(ligand_mols, self._get_ccd())
        structure, extra_mols, constraints = build_structure_from_input({"polymers": polymers}, ccd)

        # Overlay real 3D coordinates (when present) prior to tokenization + AffinityCropper.
        overlay_count = overlay_structure_coordinates(structure, coord_map) if coord_map else 0

        affinity_chain = next((c for c in structure.chains if c.name == binder_chain_name), None)
        if affinity_chain is None:
            raise ValueError(f"Resolved binder chain {binder_chain_name!r} missing from built Structure")

        # Validate ligand size and compute affinity_mw from the binder RDKit molecule.
        affinity_poly = next(poly for poly in polymers if binder_chain_name in _chain_ids_of(poly))
        affinity_ptype = (affinity_poly.get("polymer_type") or "").lower()
        if affinity_ptype == "smiles_ligand":
            lig_res = structure.residues[affinity_chain.res_idx]
            binder_mol = extra_mols[lig_res.name]
            mw_mol = binder_mol
        else:
            code = str(affinity_poly["sequence"])
            ref_mol = ccd.get(code)
            if ref_mol is None:
                raise ValueError(f"CCD missing affinity ligand component: {code!r}")
            binder_mol = Chem.RemoveHs(ref_mol, sanitize=False)
            mw_mol = ref_mol
        validate_affinity_ligand_mol(binder_mol, label=binder_chain_name)
        affinity_mw = compute_affinity_mw(mw_mol)

        tokens, token_bonds = tokenize_affinity_structure(structure, affinity_chain.asym_id)
        if self._crop:
            if len(tokens) > self._max_tokens and overlay_count == 0:
                logger.warning(
                    f"AffinityCropper received {len(tokens)} tokens (> {self._max_tokens}) without 3D "
                    "coordinates; cropping falls back to structure order rather than spatial pocket distances."
                )
            tokens, token_bonds = self._cropper.crop(
                tokens,
                token_bonds,
                max_tokens=self._max_tokens,
                max_atoms=self._max_atoms,
            )
            old_atom_to_cropped = _cropped_atom_index_map(tokens)
            constraints = _remap_cropped_constraints(constraints, old_atom_to_cropped)

        # Load RDKit molecules only for residues surviving cropping + canonical amino acids/nucleotides.
        mol_names = set(canonical_tokens)
        extra_names = set(extra_mols.keys())
        for t in tokens:
            if t.res_name not in extra_names:
                mol_names.add(t.res_name)
        self._helper._ccd = ccd
        molecules_bin = self._helper._get_molecules(mol_names)
        missing = [n for n in mol_names if n not in molecules_bin]
        if missing:
            raise ValueError(f"Missing molecules in mol_dir: {missing}")
        for name, mol in extra_mols.items():
            molecules_bin[name] = mol.ToBinary(Chem.PropertyPickleOptions.AllProps)

        msa_per_chain = []
        paired_msa_per_chain = []
        for poly in sorted(polymers, key=lambda p: p.get("_entity_id", 0)):
            chain_ids = _chain_ids_of(poly)
            ptype = (poly.get("polymer_type") or "protein").lower()
            if ptype == "protein":
                msa_entry = self._helper._load_msa_entry(poly.get("msas"))
                paired_entry = self._helper._load_msa_entry(poly.get("paired_msas"))
            else:
                msa_entry = None
                paired_entry = None
            for _ in chain_ids:
                msa_per_chain.append(msa_entry)
                paired_msa_per_chain.append(paired_entry)
        if not msa_per_chain:
            msa_per_chain = [None]
            paired_msa_per_chain = [None]

        return {
            "structure": structure.to_dict(),
            "tokens": [t.to_dict() for t in tokens],
            "token_bonds": [tb.to_dict() for tb in token_bonds],
            "molecules": molecules_bin,
            "msa_parsed_per_chain": msa_per_chain,
            "paired_msa_per_chain": paired_msa_per_chain,
            "residue_constraints": constraints,
            "affinity_mw": float(affinity_mw),
            "affinity_binder": binder_chain_name,
            "affinity_chain_asym_id": int(affinity_chain.asym_id),
        }
