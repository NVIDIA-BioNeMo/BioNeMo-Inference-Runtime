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
from bionemo_ir.logger import logger
from bionemo_ir.models.boltz2.components.constraints import apply_bond_constraints, resolve_contact_options, token_site
from bionemo_ir.models.boltz2.components.feature_context import Boltz2ContextGenerator
from bionemo_ir.models.boltz2.components.structure import AFFINITY_MW_PROP, build_structure_from_input
from bionemo_ir.models.boltz2_affinity.const import Token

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


def _check_constraint_sites_survive(tokens: list[Token], inference_options: dict[str, list[dict]]) -> None:
    """Reject a request whose pocket or contact site the crop dropped, rather than run it unconstrained."""
    kept = {token_site(t) for t in tokens}
    kept_chains = {t.asym_id for t in tokens}
    for pocket in inference_options.get("pocket_constraints", ()):
        if int(pocket["binder"]) not in kept_chains:
            raise ValueError(
                f"the affinity crop dropped the pocket binder chain {pocket['binder']}; raise max_tokens or max_atoms"
            )
        lost = [tuple(site) for site in pocket["contacts"] if tuple(site) not in kept]
        if lost:
            raise ValueError(f"the affinity crop dropped pocket constraint sites {lost}; raise max_tokens or max_atoms")
    for contact in inference_options.get("contact_constraints", ()):
        lost = [tuple(contact[k]) for k in ("token1", "token2") if tuple(contact[k]) not in kept]
        if lost:
            raise ValueError(
                f"the affinity crop dropped contact constraint sites {lost}; raise max_tokens or max_atoms"
            )


def _cropped_atom_index_map(tokens: list[Token]) -> dict[int, int]:
    mapping: dict[int, int] = {}
    cursor = 0
    for token in tokens:
        for old_idx in range(token.atom_idx, token.atom_idx + token.atom_num):
            mapping[old_idx] = cursor
            cursor += 1
    return mapping


class Boltz2AffinityContextGenerator(Boltz2ContextGenerator):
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
        # Affinity uses the full alignment independently of the folding depth limit.
        meta = dict(metadata or {})
        meta.pop("max_msa_seqs", None)
        super().__init__(config=config, metadata=meta, ccd_path=ccd_path, mol_dir=mol_dir)
        root = input_root if input_root is not None else meta.get("input_root")
        self._input_root = None if root is None else Path(root).expanduser().resolve()
        self._crop = bool(crop)
        self._cropper = AffinityCropper(
            neighborhood_size=neighborhood_size,
            max_tokens_protein=max_tokens_protein,
        )
        self._max_tokens = max_tokens
        self._max_atoms = max_atoms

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

        affinity_poly = next(poly for poly in polymers if binder_chain_name in _chain_ids_of(poly))
        is_smiles = affinity_poly["polymer_type"].lower() == "smiles_ligand"
        ccd = ChainMap(self._load_ccd_ligands(working), self._get_ccd())
        if is_smiles:
            affinity_poly["sequence"] = standardize_smiles(str(affinity_poly.get("sequence") or ""))
        else:
            code = str(affinity_poly["sequence"])
            ref_mol = ccd.get(code)
            if ref_mol is None:
                raise ValueError(f"CCD missing affinity ligand component: {code!r}")
            # Structure building can change implicit hydrogens. Read the binder weight first.
            affinity_mw = compute_affinity_mw(ref_mol)
            binder_mol = Chem.RemoveHs(ref_mol, sanitize=False)

        structure, extra_mols, constraints = build_structure_from_input(
            {"polymers": polymers},
            ccd,
            drop_leaving_atoms=self._drop_leaving_atoms,
        )
        # Request constraints condition the affinity trunk as they do the structure's (OSS keeps them in the record).
        first_requested_bond = len(structure.bonds)
        apply_bond_constraints(structure, working.get("constraints"))
        inference_options = resolve_contact_options(structure, working.get("constraints"))
        # The affinity run never steers, and a forced pair would name atoms by their uncropped index.
        for option in (
            *inference_options.get("pocket_constraints", ()),
            *inference_options.get("contact_constraints", ()),
        ):
            option["force"] = False

        # Overlay real 3D coordinates (when present) prior to tokenization + AffinityCropper.
        overlay_count = overlay_structure_coordinates(structure, coord_map) if coord_map else 0

        affinity_chain = next((c for c in structure.chains if c.name == binder_chain_name), None)
        if affinity_chain is None:
            raise ValueError(f"Resolved binder chain {binder_chain_name!r} missing from built Structure")

        if is_smiles:
            lig_res = structure.residues[affinity_chain.res_idx]
            binder_mol = extra_mols[lig_res.name]
            affinity_mw = binder_mol.GetDoubleProp(AFFINITY_MW_PROP)
        validate_affinity_ligand_mol(binder_mol, label=binder_chain_name)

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
            if inference_options:
                _check_constraint_sites_survive(tokens, inference_options)
            old_atom_to_cropped = _cropped_atom_index_map(tokens)
            for bond in structure.bonds[first_requested_bond:]:
                for atom_idx in (bond.atom_1, bond.atom_2):
                    if atom_idx not in old_atom_to_cropped:
                        raise ValueError(
                            f"The affinity crop dropped bond constraint atom {atom_idx}. Raise max_tokens or max_atoms."
                        )
            constraints = _remap_cropped_constraints(constraints, old_atom_to_cropped)

        molecules_bin = self._token_molecules(tokens, extra_mols)
        msa_per_chain, paired_msa_per_chain = self._chain_msas(polymers)

        row_options = {"inference_options": inference_options} if inference_options else {}
        return {
            **row_options,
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
