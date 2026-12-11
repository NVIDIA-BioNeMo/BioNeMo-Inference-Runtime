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

"""Tokenize a :class:`Structure` into :class:`Token`/:class:`TokenBond` lists.

Polymer chains (protein/RNA/DNA) yield one token per residue. Non-polymer
(ligand) chains yield one token per atom — mirroring the OSS Boltz2
``tokenize_structure``. Inter-residue connectivity is left to the model;
intra-residue bonds (only present for ligand residues) become token-level
bonds via the ``atom_to_token`` mapping.
"""

from __future__ import annotations

import math

from bionemo_ir.models.boltz2.const import Structure, Token, TokenBond, chain_type_ids, unk_token_ids


def compute_frame(
    n: tuple[float, float, float],
    ca: tuple[float, float, float],
    c: tuple[float, float, float],
) -> tuple[tuple[tuple[float, float, float], ...], tuple[float, float, float]]:
    """Compute backbone frame from N, CA, C. Returns (3x3 rotation as 3 tuples, translation)."""
    ax, ay, az = float(ca[0]), float(ca[1]), float(ca[2])
    v1x, v1y, v1z = float(c[0]) - ax, float(c[1]) - ay, float(c[2]) - az
    v2x, v2y, v2z = float(n[0]) - ax, float(n[1]) - ay, float(n[2]) - az

    inv_n1 = 1.0 / (math.sqrt(v1x * v1x + v1y * v1y + v1z * v1z) + 1e-10)
    e1x, e1y, e1z = v1x * inv_n1, v1y * inv_n1, v1z * inv_n1

    dot = e1x * v2x + e1y * v2y + e1z * v2z
    u2x, u2y, u2z = v2x - e1x * dot, v2y - e1y * dot, v2z - e1z * dot
    inv_n2 = 1.0 / (math.sqrt(u2x * u2x + u2y * u2y + u2z * u2z) + 1e-10)
    e2x, e2y, e2z = u2x * inv_n2, u2y * inv_n2, u2z * inv_n2

    e3x = e1y * e2z - e1z * e2y
    e3y = e1z * e2x - e1x * e2z
    e3z = e1x * e2y - e1y * e2x

    rot_tuples = (
        (e1x, e2x, e3x),
        (e1y, e2y, e3y),
        (e1z, e2z, e3z),
    )
    return rot_tuples, (ax, ay, az)


_IDENTITY_ROT: tuple[tuple[float, float, float], ...] = (
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
)
_ZERO_T = (0.0, 0.0, 0.0)


def _get_unk_token_id(mol_type: int) -> int:
    """Return the UNK token id appropriate for a chain mol_type."""
    if mol_type == chain_type_ids["DNA"]:
        return unk_token_ids["DNA"]
    if mol_type == chain_type_ids["RNA"]:
        return unk_token_ids["RNA"]
    return unk_token_ids["PROTEIN"]


def tokenize_structure(struct: Structure, affinity_chain_id: int | None = None) -> tuple[list[Token], list[TokenBond]]:
    """Tokenize a Structure into list of Token and list of TokenBond.

    Polymer (PROTEIN/RNA/DNA) chains produce one token per residue. Non-polymer
    chains produce one token per atom (matches OSS Boltz2).
    """
    tokens: list[Token] = []
    token_bonds: list[TokenBond] = []
    atom_to_token: dict[int, int] = {}
    token_idx = 0
    coords = struct.coords
    offset = 0

    chains = [c for c, m in zip(struct.chains, struct.mask, strict=False) if m]
    for chain in chains:
        res_start = chain.res_idx
        res_end = chain.res_idx + chain.res_num
        is_protein = chain.mol_type == chain_type_ids["PROTEIN"]
        is_nonpolymer = chain.mol_type == chain_type_ids["NONPOLYMER"]
        affinity_mask = affinity_chain_id is not None and int(chain.asym_id) == int(affinity_chain_id)

        for res in struct.residues[res_start:res_end]:
            atom_start = res.atom_idx
            atom_end = res.atom_idx + res.atom_num

            if is_nonpolymer:
                # Non-polymer (ligand): one token per atom.
                unk_id = unk_token_ids["PROTEIN"]
                for i in range(atom_start, atom_end):
                    atom = struct.atoms[i]
                    atom_pos = (
                        float(coords[offset + i, 0]),
                        float(coords[offset + i, 1]),
                        float(coords[offset + i, 2]),
                    )
                    is_present = bool(res.is_present and atom.is_present)
                    token = Token(
                        token_idx=token_idx,
                        atom_idx=i,
                        atom_num=1,
                        res_idx=res.res_idx,
                        res_type=unk_id,
                        res_name=res.name,
                        sym_id=chain.sym_id,
                        asym_id=chain.asym_id,
                        entity_id=chain.entity_id,
                        mol_type=chain.mol_type,
                        center_idx=i,
                        disto_idx=i,
                        center_coords=atom_pos,
                        disto_coords=atom_pos,
                        resolved_mask=is_present,
                        disto_mask=is_present,
                        modified=False,
                        frame_rot=_IDENTITY_ROT,
                        frame_t=_ZERO_T,
                        frame_mask=False,
                        cyclic_period=chain.cyclic_period,
                        affinity_mask=affinity_mask,
                    )
                    tokens.append(token)
                    atom_to_token[i] = token_idx
                    token_idx += 1
                continue

            if res.is_standard:
                center_coords = (
                    float(coords[offset + res.atom_center, 0]),
                    float(coords[offset + res.atom_center, 1]),
                    float(coords[offset + res.atom_center, 2]),
                )
                disto_coords = (
                    float(coords[offset + res.atom_disto, 0]),
                    float(coords[offset + res.atom_disto, 1]),
                    float(coords[offset + res.atom_disto, 2]),
                )
                is_present = res.is_present
                is_disto_present = res.is_present

                frame_rot: tuple[tuple[float, float, float], ...] = _IDENTITY_ROT
                frame_t = _ZERO_T
                frame_mask = False

                if is_protein and res.atom_num >= 3:
                    a0 = struct.atoms[res.atom_idx]
                    a1 = struct.atoms[res.atom_idx + 1]
                    a2 = struct.atoms[res.atom_idx + 2]
                    frame_mask = bool(a1.is_present and a2.is_present and a0.is_present)
                    if frame_mask:
                        frame_rot, frame_t = compute_frame(a0.conformer, a1.conformer, a2.conformer)
                        frame_t = (float(frame_t[0]), float(frame_t[1]), float(frame_t[2]))

                token = Token(
                    token_idx=token_idx,
                    atom_idx=res.atom_idx,
                    atom_num=res.atom_num,
                    res_idx=res.res_idx,
                    res_type=res.res_type,
                    res_name=res.name,
                    sym_id=chain.sym_id,
                    asym_id=chain.asym_id,
                    entity_id=chain.entity_id,
                    mol_type=chain.mol_type,
                    center_idx=res.atom_center,
                    disto_idx=res.atom_disto,
                    center_coords=center_coords,
                    disto_coords=disto_coords,
                    resolved_mask=is_present,
                    disto_mask=is_disto_present,
                    modified=False,
                    frame_rot=frame_rot,
                    frame_t=frame_t,
                    frame_mask=frame_mask,
                    cyclic_period=chain.cyclic_period,
                    affinity_mask=affinity_mask,
                )
                tokens.append(token)
                for i in range(atom_start, atom_end):
                    atom_to_token[i] = token_idx
                token_idx += 1
            else:
                # Modified polymer residue: per-residue token with mol_type-aware UNK.
                unk_id = _get_unk_token_id(chain.mol_type)
                center_coords = (
                    float(coords[offset + res.atom_center, 0]),
                    float(coords[offset + res.atom_center, 1]),
                    float(coords[offset + res.atom_center, 2]),
                )
                disto_coords = (
                    float(coords[offset + res.atom_disto, 0]),
                    float(coords[offset + res.atom_disto, 1]),
                    float(coords[offset + res.atom_disto, 2]),
                )
                token = Token(
                    token_idx=token_idx,
                    atom_idx=res.atom_idx,
                    atom_num=res.atom_num,
                    res_idx=res.res_idx,
                    res_type=unk_id,
                    res_name=res.name,
                    sym_id=chain.sym_id,
                    asym_id=chain.asym_id,
                    entity_id=chain.entity_id,
                    mol_type=chain.mol_type,
                    center_idx=res.atom_center,
                    disto_idx=res.atom_disto,
                    center_coords=center_coords,
                    disto_coords=disto_coords,
                    resolved_mask=res.is_present,
                    disto_mask=res.is_present,
                    modified=True,
                    frame_rot=_IDENTITY_ROT,
                    frame_t=_ZERO_T,
                    frame_mask=False,
                    cyclic_period=chain.cyclic_period,
                    affinity_mask=affinity_mask,
                )
                tokens.append(token)
                for i in range(atom_start, atom_end):
                    atom_to_token[i] = token_idx
                token_idx += 1

    for bond in struct.bonds:
        if bond.atom_1 not in atom_to_token or bond.atom_2 not in atom_to_token:
            continue
        t1 = atom_to_token[bond.atom_1]
        t2 = atom_to_token[bond.atom_2]
        token_bonds.append(TokenBond(token_1=t1, token_2=t2, type=bond.type + 1))

    return tokens, token_bonds
