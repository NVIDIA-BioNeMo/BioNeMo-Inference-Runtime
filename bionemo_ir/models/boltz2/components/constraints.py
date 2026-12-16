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
"""Boltz-2 pocket, contact and bond constraints: resolve request constraints against a built :class:`Structure`.

Follows OSS Boltz-2 ``parse_boltz_schema`` and ``process_token_features``:

- A **bond** constraint becomes one ``COVALENT`` entry of ``Structure.bonds``. Tokenization then sets the
  ``token_bonds`` and ``type_bonds`` features, and the chain-connection potential features see it.
- A **pocket** or **contact** constraint becomes an inference option. A site is ``(asym_id, residue_index)`` for a
  polymer (zero-based, within the chain) and ``(asym_id, atom_index)`` for a ligand (the global atom index, since a
  ligand atom is a token). The featurizer turns the options into ``contact_conditioning`` and ``contact_threshold``,
  and, with ``force``, into the contact potential features.
"""

from __future__ import annotations

from typing import Any

from bionemo_ir.models.boltz2.const import Bond, Chain, Structure, Token, bond_type_ids, chain_type_ids

__all__ = ["Site", "apply_bond_constraints", "resolve_contact_options", "resolve_site", "token_site"]

# A site: [asym_id, zero-based residue index within the chain | global atom index of a ligand atom].
Site = tuple[int, int]


def token_site(token: Token) -> Site:
    """Identify a polymer residue or a ligand atom within its chain."""
    index = token.atom_idx if token.mol_type == chain_type_ids["NONPOLYMER"] else token.res_idx
    return token.asym_id, index


def _chain_by_name(structure: Structure, name: str) -> Chain:
    for chain in structure.chains:
        if chain.name == name:
            return chain
    raise ValueError(f"constraint names chain {name!r}, which is not in the structure")


def _describe(site: dict[str, Any]) -> str:
    parts = [str(site["chain_id"])]
    parts += [str(site[k]) for k in ("residue_index", "atom_name") if k in site]
    return "/".join(parts)


def _ligand_atom_index(structure: Structure, chain: Chain, atom_name: str, site: dict[str, Any]) -> int:
    """Global index of the ligand atom ``atom_name`` of ``chain`` (first match, as OSS ``atom_idx_map`` keeps the last
    only for a repeated name, which a CCD component does not have)."""
    residues = structure.residues[chain.res_idx : chain.res_idx + chain.res_num]
    residue_index = site.get("residue_index", 1)
    if not 1 <= residue_index <= len(residues):
        raise ValueError(f"constraint site {_describe(site)}: residue_index {residue_index} not in 1..{len(residues)}")
    res = residues[residue_index - 1]
    for i in range(res.atom_idx, res.atom_idx + res.atom_num):
        if structure.atoms[i].name == atom_name:
            return i
    raise ValueError(f"constraint site {_describe(site)}: atom {atom_name!r} not found in {res.name!r}")


def resolve_site(structure: Structure, site: dict[str, Any]) -> Site:
    """Resolve a pocket or contact site against the input structure.

    Args:
        structure: Structure before tokenization.
        site: Chain ID and either a one-based residue index or a ligand atom name.

    Returns:
        Chain ID (asym_id) and the zero-based residue index in the chain or global ligand atom index.
    """
    chain = _chain_by_name(structure, site["chain_id"])
    if chain.mol_type == chain_type_ids["NONPOLYMER"]:
        if "atom_name" not in site:
            raise ValueError(f"constraint site {_describe(site)}: a ligand site needs an 'atom_name'")
        return int(chain.asym_id), _ligand_atom_index(structure, chain, site["atom_name"], site)
    if "residue_index" not in site:
        raise ValueError(f"constraint site {_describe(site)}: a polymer site needs a 'residue_index'")
    residue_index = int(site["residue_index"])
    if not 1 <= residue_index <= chain.res_num:
        raise ValueError(f"constraint site {_describe(site)}: residue_index not in 1..{chain.res_num}")
    return int(chain.asym_id), residue_index - 1


def _resolve_bond_atom(structure: Structure, site: dict[str, Any]) -> tuple[int, int, int]:
    """Resolve a bond atom to ``(asym_id, global residue index, global atom index)``."""
    chain = _chain_by_name(structure, site["chain_id"])
    if "residue_index" not in site and chain.mol_type != chain_type_ids["NONPOLYMER"]:
        raise ValueError(f"bond constraint atom {_describe(site)}: a polymer atom needs a 'residue_index'")
    residue_index = int(site.get("residue_index", 1))
    if not 1 <= residue_index <= chain.res_num:
        raise ValueError(f"bond constraint atom {_describe(site)}: residue_index not in 1..{chain.res_num}")
    res_global = chain.res_idx + residue_index - 1
    res = structure.residues[res_global]
    for i in range(res.atom_idx, res.atom_idx + res.atom_num):
        if structure.atoms[i].name == site["atom_name"]:
            return int(chain.asym_id), res_global, i
    raise ValueError(f"bond constraint atom {_describe(site)}: atom {site['atom_name']!r} not found in {res.name!r}")


def apply_bond_constraints(structure: Structure, constraints: list[dict[str, Any]] | None) -> int:
    """Append the requested covalent bonds before tokenization.

    Args:
        structure: Structure whose bonds are updated in place.
        constraints: Normalized request constraints, or None. Only bond constraints apply.

    Returns:
        Number of bonds added.
    """
    added = 0
    for constraint in constraints or []:
        if constraint["constraint_type"] != "bond":
            continue
        c1, r1, a1 = _resolve_bond_atom(structure, constraint["atom1"])
        c2, r2, a2 = _resolve_bond_atom(structure, constraint["atom2"])
        if a1 == a2:
            raise ValueError(f"bond constraint joins atom {_describe(constraint['atom1'])} to itself")
        structure.bonds.append(
            Bond(chain_1=c1, chain_2=c2, res_1=r1, res_2=r2, atom_1=a1, atom_2=a2, type=bond_type_ids["COVALENT"])
        )
        added += 1
    return added


def resolve_contact_options(structure: Structure, constraints: list[dict[str, Any]] | None) -> dict[str, list[dict]]:
    """Resolve pocket and contact constraints to the ``inference_options`` the token featurizer reads.

    Args:
        structure: Structure used to resolve the binder and contact sites.
        constraints: Normalized request constraints, or None.

    Returns:
        A dictionary with entries for the requested ``pocket_constraints`` and ``contact_constraints``,
        or an empty dictionary if neither applies. Sites use ``[asym_id, index]`` lists for Arrow round trips.
    """
    pockets: list[dict] = []
    contacts: list[dict] = []
    for constraint in constraints or []:
        kind = constraint["constraint_type"]
        if kind == "pocket":
            binder = _chain_by_name(structure, constraint["binder"])
            sites = [resolve_site(structure, s) for s in constraint["contacts"]]
            pockets.append(
                {
                    "binder": int(binder.asym_id),
                    "contacts": [list(site) for site in sites],
                    "max_distance": float(constraint["max_distance"]),
                    "force": bool(constraint["force"]),
                }
            )
        elif kind == "contact":
            contacts.append(
                {
                    "token1": list(resolve_site(structure, constraint["token1"])),
                    "token2": list(resolve_site(structure, constraint["token2"])),
                    "max_distance": float(constraint["max_distance"]),
                    "force": bool(constraint["force"]),
                }
            )
    options: dict[str, list[dict]] = {}
    if pockets:
        options["pocket_constraints"] = pockets
    if contacts:
        options["contact_constraints"] = contacts
    return options
