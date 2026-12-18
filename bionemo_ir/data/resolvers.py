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
"""Injectable residue- and atom-index resolution for oracle requests."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from bionemo_ir.data.schemas import (
    AtomIdentity,
    AtomType,
    AtomTypes,
    EncodedStructure,
    InputRequest,
    MSARecord,
    Polymer,
    PolymerType,
    ResidueIdentity,
    ResolvedStructure,
    ResType,
    ResTypes,
)
from bionemo_ir.data.schemas.amino_acid_components import ONE_LETTER
from bionemo_ir.data.schemas.design import residue_starts

ResidueResolverFn = Callable[[EncodedStructure, int], ResidueIdentity]
AtomResolverFn = Callable[[EncodedStructure, int, int, ResidueIdentity], AtomIdentity]
ResidueMappingKey = int | tuple[int, int]
AtomMappingKey = int | tuple[str, int]


class OracleResolutionError(ValueError):
    """A source index cannot be represented in a canonical oracle request."""


class ResidueTypeResolver(Protocol):
    """Resolve one source residue-type index at a token position."""

    def resolve_residue(self, structure: EncodedStructure, token_index: int) -> ResidueIdentity:
        """Return the canonical residue identity for ``token_index``."""


class AtomTypeResolver(Protocol):
    """Resolve one occupied source atom index at a token and slot."""

    def resolve_atom(
        self,
        structure: EncodedStructure,
        token_index: int,
        atom_slot: int,
        residue: ResidueIdentity,
    ) -> AtomIdentity:
        """Return the canonical atom identity for an occupied atom slot."""


@dataclass(frozen=True)
class CallableResidueTypeResolver:
    """Adapt a user function to :class:`ResidueTypeResolver`."""

    function: ResidueResolverFn

    def resolve_residue(self, structure: EncodedStructure, token_index: int) -> ResidueIdentity:
        """Delegate residue resolution to the configured function."""
        identity = self.function(structure, token_index)
        if not isinstance(identity, ResidueIdentity):
            raise TypeError(f"residue resolver must return ResidueIdentity, got {type(identity).__name__}")
        return identity


@dataclass(frozen=True)
class CallableAtomTypeResolver:
    """Adapt a user function to :class:`AtomTypeResolver`."""

    function: AtomResolverFn

    def resolve_atom(
        self,
        structure: EncodedStructure,
        token_index: int,
        atom_slot: int,
        residue: ResidueIdentity,
    ) -> AtomIdentity:
        """Delegate atom resolution to the configured function."""
        identity = self.function(structure, token_index, atom_slot, residue)
        if not isinstance(identity, AtomIdentity):
            raise TypeError(f"atom resolver must return AtomIdentity, got {type(identity).__name__}")
        return identity


class MappingResidueTypeResolver:
    """Resolve residues from integer or ``(token_type, residue_type)`` keys.

    A token-type-qualified entry wins over the plain residue index. This lets
    callers represent vocabularies that reuse an integer index across protein,
    RNA, DNA, or ligand token kinds.
    """

    def __init__(self, mapping: Mapping[ResidueMappingKey, ResidueIdentity]) -> None:
        self._mapping = dict(mapping)

    def resolve_residue(self, structure: EncodedStructure, token_index: int) -> ResidueIdentity:
        """Resolve one source index or raise :class:`OracleResolutionError`."""
        source_index = int(structure.residue_type_indices[token_index])
        token_type = None if structure.token_type_indices is None else int(structure.token_type_indices[token_index])
        qualified_key = None if token_type is None else (token_type, source_index)
        if qualified_key is not None and qualified_key in self._mapping:
            return self._mapping[qualified_key]
        if source_index in self._mapping:
            return self._mapping[source_index]
        raise OracleResolutionError(
            f"no residue identity for source index {source_index}"
            + ("" if token_type is None else f" and token type {token_type}")
        )


class MappingAtomTypeResolver:
    """Resolve atoms from integer or ``(component_id, atom_type)`` keys."""

    def __init__(self, mapping: Mapping[AtomMappingKey, AtomIdentity]) -> None:
        self._mapping = dict(mapping)

    def resolve_atom(
        self,
        structure: EncodedStructure,
        token_index: int,
        atom_slot: int,
        residue: ResidueIdentity,
    ) -> AtomIdentity:
        """Resolve one occupied source atom index."""
        source_index = int(structure.atom_type_indices[token_index, atom_slot])
        qualified_key = (residue.component_id, source_index)
        if qualified_key in self._mapping:
            return self._mapping[qualified_key]
        if source_index in self._mapping:
            return self._mapping[source_index]
        raise OracleResolutionError(
            f"no atom identity for source index {source_index} in residue {residue.component_id}"
        )


def resolve_structure(
    structure: EncodedStructure,
    residue_type_resolver: ResidueTypeResolver,
    atom_type_resolver: AtomTypeResolver,
) -> ResolvedStructure:
    """Resolve every included residue and occupied atom in ``structure``.

    Args:
        structure: Source-model arrays with coordinates in ångströms.
        residue_type_resolver: User-supplied residue vocabulary resolver.
        atom_type_resolver: User-supplied atom vocabulary resolver.

    Returns:
        A shape-aligned structure with canonical identities.
    """
    residues: list[ResidueIdentity] = []
    atoms: list[tuple[AtomIdentity | None, ...]] = []
    occupied = structure.atom_mask.astype(bool, copy=False)
    for token_index in range(structure.coordinates.shape[0]):
        residue = residue_type_resolver.resolve_residue(structure, token_index)
        if not isinstance(residue, ResidueIdentity):
            raise TypeError(f"residue resolver must return ResidueIdentity, got {type(residue).__name__}")
        residues.append(residue)
        atom_row: list[AtomIdentity | None] = []
        for atom_slot in range(structure.coordinates.shape[1]):
            if not occupied[token_index, atom_slot]:
                atom_row.append(None)
                continue
            atom = atom_type_resolver.resolve_atom(structure, token_index, atom_slot, residue)
            if not isinstance(atom, AtomIdentity):
                raise TypeError(f"atom resolver must return AtomIdentity, got {type(atom).__name__}")
            atom_row.append(atom)
        atoms.append(tuple(atom_row))
    return ResolvedStructure(encoded=structure, residues=tuple(residues), atoms=tuple(atoms))


_RNA_RESIDUES: dict[str, tuple[ResType, str]] = {
    "A": (ResTypes.RA, "A"),
    "C": (ResTypes.RC, "C"),
    "G": (ResTypes.RG, "G"),
    "U": (ResTypes.RU, "U"),
}
_DNA_RESIDUES: dict[str, tuple[ResType, str]] = {
    "DA": (ResTypes.DA, "A"),
    "DC": (ResTypes.DC, "C"),
    "DG": (ResTypes.DG, "G"),
    "DT": (ResTypes.DT, "T"),
}
_CCD_CODE_RE = re.compile(r"^[A-Z0-9]{1,5}$")


def annotated_structure_to_resolved(structure: Any) -> ResolvedStructure:
    """Convert an :class:`AnnotatedStructure` or Biotite ``AtomArray`` into a :class:`ResolvedStructure`.

    Supports standard protein residues, canonical RNA/DNA nucleotides, and ``hetero=True``
    CCD ligand residues. Protein-only structures keep the canonical 37-slot atom layout;
    complexes with larger ligands or nucleotides expand the slot count as needed.

    Raises:
        OracleResolutionError: If the structure is empty or contains unsupported/masked residues.
    """
    n_atoms = int(structure.coord.shape[0])
    if n_atoms == 0:
        raise OracleResolutionError("structure contains no atoms")

    chain_col = np.asarray(structure.chain_id, dtype=str)
    res_id_col = np.asarray(structure.res_id, dtype=np.int64)
    ins_col = np.asarray(structure.ins_code, dtype=str)
    res_name_col = np.asarray(structure.res_name, dtype=str)
    atom_name_col = np.asarray(structure.atom_name, dtype=str)
    element_col = np.asarray(structure.element, dtype=str)
    coord_col = np.asarray(structure.coord, dtype=np.float64)
    raw_hetero = getattr(structure, "hetero", None)
    hetero_col = np.zeros(n_atoms, dtype=bool) if raw_hetero is None else np.asarray(raw_hetero, dtype=bool)

    starts = residue_starts(chain_col, res_id_col, ins_col, res_name_col)
    stops = np.append(starts[1:], n_atoms)

    n_res = len(starts)
    all_atom_types = AtomTypes.all_types()
    protein_atom_types = all_atom_types[:37]
    protein_slot_by_name = {atom.name: idx for idx, atom in enumerate(protein_atom_types)}
    all_atom_idx_by_name = {atom.name: idx for idx, atom in enumerate(all_atom_types)}
    res_order = [*ResTypes.basic_20_residue_types(), ResTypes.X]
    res_idx_by_code = {rt.name: idx for idx, rt in enumerate(res_order)}

    residue_type_indices = np.zeros(n_res, dtype=np.int64)
    chain_indices = np.zeros(n_res, dtype=np.int64)
    chain_to_idx: dict[str, int] = {}
    residues: list[ResidueIdentity] = []
    # Per-residue list of (slot, atom_type_idx, AtomType, element, xyz)
    per_res_atoms: list[list[tuple[int, int, AtomType, str, np.ndarray]]] = []
    n_slots = 37

    for r_i, (start, stop) in enumerate(zip(starts.tolist(), stops.tolist(), strict=True)):
        res_name = str(res_name_col[start]).strip()
        is_hetero = bool(hetero_col[start])
        if not is_hetero and res_name in ONE_LETTER:
            code = ONE_LETTER[res_name]
            rt = ResTypes.from_string(code)
            if rt is None:
                raise OracleResolutionError(f"residue {res_name!r} ({code!r}) is not in ResTypes")
            polymer_type = PolymerType.PROTEIN
            one_letter: str | None = rt.name
            src_res_idx = res_idx_by_code.get(rt.name, 20)
        elif not is_hetero and res_name in _RNA_RESIDUES:
            rt, one_letter = _RNA_RESIDUES[res_name]
            polymer_type = PolymerType.RNA
            src_res_idx = 20
        elif not is_hetero and res_name in _DNA_RESIDUES:
            rt, one_letter = _DNA_RESIDUES[res_name]
            polymer_type = PolymerType.DNA
            src_res_idx = 20
        elif is_hetero and _CCD_CODE_RE.match(res_name):
            rt = ResType(name=res_name, canonical_name=res_name)
            polymer_type = PolymerType.CCD_LIGAND
            one_letter = None
            src_res_idx = 20
        else:
            raise OracleResolutionError(f"unsupported residue {res_name!r} for canonical oracle resolution")

        chain_name = str(chain_col[start])
        c_idx = chain_to_idx.setdefault(chain_name, len(chain_to_idx))
        chain_indices[r_i] = c_idx
        residue_type_indices[r_i] = src_res_idx
        residues.append(ResidueIdentity(src_res_idx, rt, one_letter, polymer_type))

        entries: list[tuple[int, int, AtomType, str, np.ndarray]] = []
        if polymer_type is PolymerType.PROTEIN:
            for a_i in range(start, stop):
                aname = str(atom_name_col[a_i])
                slot = protein_slot_by_name.get(aname)
                if slot is None:
                    continue
                atype = AtomTypes.from_string(aname)
                if atype is None:
                    continue
                xyz = coord_col[a_i]
                if not np.isfinite(xyz).all():
                    continue
                entries.append((slot, slot, atype, str(element_col[a_i]) or aname[0], xyz))
        else:
            next_slot = 0
            for a_i in range(start, stop):
                aname = str(atom_name_col[a_i]).strip()
                if not aname:
                    continue
                xyz = coord_col[a_i]
                if not np.isfinite(xyz).all():
                    continue
                atype = AtomTypes.from_string(aname) or AtomType(name=aname)
                atom_idx = all_atom_idx_by_name.get(aname, next_slot)
                entries.append((next_slot, atom_idx, atype, str(element_col[a_i]) or aname[0], xyz))
                next_slot += 1
            if next_slot > n_slots:
                n_slots = next_slot
        per_res_atoms.append(entries)

    coordinates = np.zeros((n_res, n_slots, 3), dtype=np.float64)
    atom_mask = np.zeros((n_res, n_slots), dtype=bool)
    atom_type_indices = np.zeros((n_res, n_slots), dtype=np.int64)
    atoms_resolved: list[tuple[AtomIdentity | None, ...]] = []
    for r_i, entries in enumerate(per_res_atoms):
        atom_row: list[AtomIdentity | None] = [None] * n_slots
        for slot, atom_idx, atype, elem, xyz in entries:
            coordinates[r_i, slot] = xyz
            atom_mask[r_i, slot] = True
            atom_type_indices[r_i, slot] = atom_idx
            atom_row[slot] = AtomIdentity(atom_idx, atype, elem)
        atoms_resolved.append(tuple(atom_row))

    encoded = EncodedStructure(
        coordinates=coordinates,
        atom_mask=atom_mask,
        residue_type_indices=residue_type_indices,
        atom_type_indices=atom_type_indices,
        source_token_indices=np.arange(n_res, dtype=np.int64),
        chain_indices=chain_indices,
    )
    return ResolvedStructure(encoded=encoded, residues=tuple(residues), atoms=tuple(atoms_resolved))


def _chain_letter(pos: int) -> str:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return letters[pos] if pos < len(letters) else f"{letters[pos % len(letters)]}{pos}"


def resolved_structure_to_input_request(
    request_id: str,
    structure: ResolvedStructure,
    *,
    query_msa: bool = True,
) -> InputRequest:
    """Build a protein :class:`InputRequest` with one :class:`Polymer` per chain."""
    residues = structure.residues
    if not residues:
        raise ValueError("structure must contain at least one residue")
    unsupported = sorted({r.polymer_type.value for r in residues if r.polymer_type not in (None, PolymerType.PROTEIN)})
    if unsupported:
        raise ValueError(
            f"the default request builder folds protein chains only, got {', '.join(unsupported)}; "
            "pass to_input=complex_request to fold multi-entity complexes"
        )
    sequence = structure.sequence
    chain_indices = structure.encoded.chain_indices
    labels = [0] * len(residues) if chain_indices is None else [int(c) for c in chain_indices]
    by_chain: dict[int, list[str]] = {}
    for code, label in zip(sequence, labels, strict=True):
        by_chain.setdefault(label, []).append(code)
    polymers = []
    for pos, codes in enumerate(by_chain.values()):
        chain_seq = "".join(codes)
        chain_id = _chain_letter(pos)
        msas = [MSARecord(content=f">query\n{chain_seq}\n")] if query_msa else None
        polymers.append(Polymer(polymer_type="protein", chain_id=chain_id, sequence=chain_seq, msas=msas))
    return InputRequest(input_id=request_id, polymers=polymers)


def resolved_structure_to_complex_input_request(
    request_id: str,
    structure: ResolvedStructure,
    *,
    query_msa: bool = True,
) -> InputRequest:
    """Build a multi-entity :class:`InputRequest` supporting protein, RNA, DNA, and CCD ligand chains."""
    residues = structure.residues
    if not residues:
        raise ValueError("structure must contain at least one residue")
    allowed = {None, PolymerType.PROTEIN, PolymerType.RNA, PolymerType.DNA, PolymerType.CCD_LIGAND}
    unsupported = sorted({r.polymer_type.value for r in residues if r.polymer_type not in allowed})
    if unsupported:
        raise ValueError(f"complex request builder does not support {', '.join(unsupported)}")

    chain_indices = structure.encoded.chain_indices
    labels = [0] * len(residues) if chain_indices is None else [int(c) for c in chain_indices]
    by_entity: dict[tuple[int, PolymerType], list[ResidueIdentity]] = {}
    for residue, label in zip(residues, labels, strict=True):
        ptype = PolymerType.PROTEIN if residue.polymer_type is None else residue.polymer_type
        by_entity.setdefault((label, ptype), []).append(residue)

    polymers: list[Polymer] = []
    for pos, ((_, ptype), group) in enumerate(by_entity.items()):
        chain_id = _chain_letter(pos)
        if ptype is PolymerType.CCD_LIGAND:
            ccd_codes = [r.residue_type.canonical_name for r in group]
            polymers.append(Polymer(polymer_type="ccd_ligand", chain_id=chain_id, sequence="_".join(ccd_codes)))
        else:
            missing = [idx for idx, r in enumerate(group) if r.one_letter_code is None]
            if missing:
                raise ValueError(
                    f"chain {chain_id} ({ptype.value}) has residues at positions {missing} without one_letter_code"
                )
            chain_seq = "".join(r.one_letter_code for r in group if r.one_letter_code is not None)
            if ptype is PolymerType.PROTEIN:
                msas = [MSARecord(content=f">query\n{chain_seq}\n")] if query_msa else None
                polymers.append(Polymer(polymer_type="protein", chain_id=chain_id, sequence=chain_seq, msas=msas))
            else:
                polymers.append(Polymer(polymer_type=ptype.value, chain_id=chain_id, sequence=chain_seq))
    return InputRequest(input_id=request_id, polymers=polymers)


__all__ = [
    "AtomTypeResolver",
    "CallableAtomTypeResolver",
    "CallableResidueTypeResolver",
    "MappingAtomTypeResolver",
    "MappingResidueTypeResolver",
    "OracleResolutionError",
    "ResidueTypeResolver",
    "annotated_structure_to_resolved",
    "resolve_structure",
    "resolved_structure_to_complex_input_request",
    "resolved_structure_to_input_request",
]
