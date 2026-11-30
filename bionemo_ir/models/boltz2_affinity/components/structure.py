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
"""Coordinate overlay and structure extraction helpers for Boltz-2 Affinity."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from bionemo_ir._extras import pipeline_extra
from bionemo_ir.data.schemas.basic import (
    MOL_TYPE_DNA,
    MOL_TYPE_LIGAND,
    MOL_TYPE_RNA,
    FoldingOutput,
    InputParsed,
    PolymerParsed,
)
from bionemo_ir.models.boltz2_affinity.const import (
    Structure,
    canonical_tokens,
    dna_letter_to_token,
    prot_letter_to_token,
    rna_letter_to_token,
)

with pipeline_extra():
    import gemmi

_AA_THREE_TO_ONE = {three: one for one, three in prot_letter_to_token.items() if len(one) == 1 and three != "-"}
_AA_THREE_TO_ONE["UNK"] = "X"
_RNA_TO_ONE = {three: one for one, three in rna_letter_to_token.items()}
_DNA_TO_ONE = {three: one for one, three in dna_letter_to_token.items()}
_CANONICAL_SET = set(canonical_tokens)


def extract_coords_from_folding_output(
    output: FoldingOutput | Mapping[str, Any],
) -> dict[tuple[str | int, int, str], tuple[float, float, float]]:
    """Extract ``(chain_idx_str, res_idx_1based, atom_name) -> (x, y, z)`` from a ``FoldingOutput``."""
    atom_pos = np.asarray(output["atom_positions"], dtype=np.float32)
    atom_mask = np.asarray(output["atom_mask"], dtype=np.float32)
    res_indices = np.asarray(output["residue_indices"], dtype=np.int64)
    chain_indices = (
        np.asarray(output["chain_indices"], dtype=np.int64)
        if output.get("chain_indices") is not None
        else np.zeros(len(res_indices), dtype=np.int64)
    )
    atom_names = output.get("atom_names")

    if atom_names is None:
        from bionemo_ir.data.schemas.basic import AtomTypes

        slot_names = np.array([a.name for a in AtomTypes.all_types()], dtype=object)
    else:
        slot_names = np.asarray(atom_names, dtype=object)

    coord_map: dict[tuple[str | int, int, str], tuple[float, float, float]] = {}
    n_rows, n_slots = atom_pos.shape[:2]
    for r in range(n_rows):
        cid = int(chain_indices[r])
        res_id = int(res_indices[r])
        for s in range(n_slots):
            if atom_mask[r, s] <= 0.5:
                continue
            xyz = atom_pos[r, s]
            if not np.isfinite(xyz).all():
                continue
            name = str(slot_names[r, s] if slot_names.ndim == 2 else slot_names[s]).strip()
            if not name:
                continue
            coord_map[(cid, res_id, name)] = (float(xyz[0]), float(xyz[1]), float(xyz[2]))
    return coord_map


def _load_gemmi_structure(source: str | Path) -> gemmi.Structure:
    if isinstance(source, Path):
        return gemmi.read_structure(str(source))
    text = str(source)
    first_content = next(
        (line.lstrip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")),
        "",
    )
    if first_content.startswith(("data_", "_")):
        doc = gemmi.cif.read_string(text)
        return gemmi.make_structure_from_block(doc.sole_block())
    if "ATOM  " in text or "HETATM" in text:
        st = gemmi.read_pdb_string(text)
        if len(st) > 0:
            return st
    raise ValueError("structure_text must be valid mmCIF or PDB text")


def _allocate_ligand_chain_id(
    chain_name: str,
    res: gemmi.Residue,
    *,
    has_polymer: bool,
    single_ligand: bool,
    used_chain_ids: set[str],
) -> str:
    if not has_polymer and single_ligand and chain_name not in used_chain_ids:
        return chain_name
    if res.subchain and res.subchain not in used_chain_ids:
        return res.subchain
    base = f"{chain_name}_{res.name}_{res.seqid.num}"
    candidate = base
    suffix = 2
    while candidate in used_chain_ids:
        candidate = f"{base}_{suffix}"
        suffix += 1
    return candidate


def extract_coords_and_parsed_from_structure_source(
    source: str | Path,
    *,
    input_id: str = "scoring",
    affinity_binder: str | None = None,
) -> tuple[InputParsed, dict[tuple[str | int, int, str], tuple[float, float, float]]]:
    """Parse polymers, ligands, and 3D coordinates from a PDB or mmCIF file/text via ``gemmi``."""
    st = _load_gemmi_structure(source)
    if not len(st):
        raise ValueError(f"Structure has no models: {source!r}")
    st.setup_entities()
    model = st[0]
    polymers: list[PolymerParsed] = []
    coord_map: dict[tuple[str | int, int, str], tuple[float, float, float]] = {}
    used_chain_ids: set[str] = {chain.name for chain in model if len(chain.get_polymer()) > 0}

    for chain in model:
        poly = chain.get_polymer()
        has_polymer = len(poly) > 0
        if has_polymer:
            ptype_enum = poly.check_polymer_type()
            if ptype_enum in (gemmi.PolymerType.PeptideL, gemmi.PolymerType.PeptideD):
                ptype = "protein"
                seq = "".join(_AA_THREE_TO_ONE.get(r.name, "X") for r in poly)
            elif ptype_enum == gemmi.PolymerType.Rna:
                ptype = "rna"
                seq = "".join(_RNA_TO_ONE.get(r.name, "N") for r in poly)
            elif ptype_enum == gemmi.PolymerType.Dna:
                ptype = "dna"
                seq = "".join(_DNA_TO_ONE.get(r.name, "N") for r in poly)
            else:
                ptype = "protein"
                seq = "".join(_AA_THREE_TO_ONE.get(r.name, "X") for r in poly)
            asym_idx = len(polymers)
            polymers.append(PolymerParsed(polymer_type=ptype, chain_id=[chain.name], sequence=seq))
            for pos_1, res in enumerate(poly, start=1):
                for atom in res:
                    if atom.is_hydrogen():
                        continue
                    xyz = (float(atom.pos.x), float(atom.pos.y), float(atom.pos.z))
                    coord_map[(chain.name, pos_1, atom.name)] = xyz
                    coord_map[(asym_idx, pos_1, atom.name)] = xyz

        ligands = [res for res in chain.get_ligands() if res.name not in ("HOH", "WAT", "DOD")]
        for res in ligands:
            lig_chain_id = _allocate_ligand_chain_id(
                chain.name,
                res,
                has_polymer=has_polymer,
                single_ligand=len(ligands) == 1,
                used_chain_ids=used_chain_ids,
            )
            used_chain_ids.add(lig_chain_id)
            asym_idx = len(polymers)
            polymers.append(PolymerParsed(polymer_type="ccd_ligand", chain_id=[lig_chain_id], sequence=res.name))
            for atom in res:
                if atom.is_hydrogen():
                    continue
                xyz = (float(atom.pos.x), float(atom.pos.y), float(atom.pos.z))
                coord_map[(lig_chain_id, 1, atom.name)] = xyz
                coord_map[(asym_idx, 1, atom.name)] = xyz

    parsed = InputParsed(input_id=input_id, polymers=polymers)
    if affinity_binder is not None:
        parsed["affinity_binder"] = affinity_binder
    return parsed, coord_map


def input_parsed_from_folding_output(
    output: FoldingOutput | Mapping[str, Any],
    *,
    input_id: str = "scoring",
    affinity_binder: str | None = None,
) -> tuple[InputParsed, dict[tuple[str | int, int, str], tuple[float, float, float]]]:
    """Reconstruct ``InputParsed`` and 3D coordinates directly from a ``FoldingOutput``."""
    coord_map = extract_coords_from_folding_output(output)
    res_names = list(output.get("residue_names") or [])
    res_indices = np.asarray(output["residue_indices"], dtype=np.int64)
    chain_indices = (
        np.asarray(output["chain_indices"], dtype=np.int64)
        if output.get("chain_indices") is not None
        else np.zeros(len(res_indices), dtype=np.int64)
    )
    mol_types = output.get("mol_types")

    polymers: list[PolymerParsed] = []
    seen_chains: list[int] = []
    by_chain: dict[int, list[tuple[int, str, int | None]]] = {}
    for idx in range(len(res_indices)):
        cid = int(chain_indices[idx])
        if cid not in by_chain:
            seen_chains.append(cid)
            by_chain[cid] = []
        rname = res_names[idx] if idx < len(res_names) else "UNK"
        mtype = int(mol_types[idx]) if mol_types is not None else None
        by_chain[cid].append((int(res_indices[idx]), rname, mtype))

    for cid in seen_chains:
        entries = by_chain[cid]
        # Group rows sharing residue_index (ligand per-atom tokens share res_idx=1).
        unique_res: list[tuple[int, str, int | None]] = []
        seen_rids: set[int] = set()
        for rid, rname, mtype in entries:
            if rid not in seen_rids:
                seen_rids.add(rid)
                unique_res.append((rid, rname, mtype))
        first_mtype = unique_res[0][2]
        chain_name = str(cid)
        if first_mtype == MOL_TYPE_LIGAND or (
            first_mtype is None
            and unique_res[0][1] not in _CANONICAL_SET
            and unique_res[0][1] not in _RNA_TO_ONE
            and unique_res[0][1] not in _DNA_TO_ONE
        ):
            codes = "_".join(rname for _, rname, _ in unique_res)
            polymers.append(PolymerParsed(polymer_type="ccd_ligand", chain_id=[chain_name], sequence=codes))
        elif first_mtype == MOL_TYPE_RNA:
            seq = "".join(_RNA_TO_ONE.get(rname, "N") for _, rname, _ in unique_res)
            polymers.append(PolymerParsed(polymer_type="rna", chain_id=[chain_name], sequence=seq))
        elif first_mtype == MOL_TYPE_DNA:
            seq = "".join(_DNA_TO_ONE.get(rname, "N") for _, rname, _ in unique_res)
            polymers.append(PolymerParsed(polymer_type="dna", chain_id=[chain_name], sequence=seq))
        else:
            seq = "".join(_AA_THREE_TO_ONE.get(rname, "X") for _, rname, _ in unique_res)
            polymers.append(PolymerParsed(polymer_type="protein", chain_id=[chain_name], sequence=seq))

    parsed = InputParsed(input_id=input_id, polymers=polymers)
    if affinity_binder is not None:
        parsed["affinity_binder"] = affinity_binder
    return parsed, coord_map


def overlay_structure_coordinates(
    structure: Structure,
    coord_map: Mapping[tuple[str | int, int, str], tuple[float, float, float]],
) -> int:
    """Apply 3D atom coordinates from ``coord_map`` onto ``structure`` in-place.

    Returns the number of atoms updated with finite coordinates.
    """
    if not coord_map:
        return 0
    updated = 0
    for chain in structure.chains:
        res_start = chain.res_idx
        res_end = res_start + chain.res_num
        for res in structure.residues[res_start:res_end]:
            res_1based = res.res_idx + 1
            for global_atom_idx in range(res.atom_idx, res.atom_idx + res.atom_num):
                atom = structure.atoms[global_atom_idx]
                xyz = coord_map.get((chain.name, res_1based, atom.name))
                if xyz is None:
                    xyz = coord_map.get((chain.asym_id, res_1based, atom.name))
                if xyz is not None:
                    atom.coords = xyz
                    atom.is_present = True
                    structure.coords[global_atom_idx, :] = xyz
                    updated += 1
    return updated
