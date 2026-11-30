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

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from bionemo_ir.data.schemas import (
    AtomIdentity,
    AtomTypes,
    EncodedStructure,
    InputRequest,
    MSARecord,
    Polymer,
    PolymerType,
    ResidueIdentity,
    ResolvedStructure,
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


def annotated_structure_to_resolved(structure: Any) -> ResolvedStructure:
    """Convert an :class:`AnnotatedStructure` or Biotite ``AtomArray`` into a :class:`ResolvedStructure`.

    Raises:
        OracleResolutionError: If the structure is empty or contains non-standard residues lacking
            canonical one-letter codes.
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

    starts = residue_starts(chain_col, res_id_col, ins_col, res_name_col)
    stops = np.append(starts[1:], n_atoms)

    n_res = len(starts)
    protein_atom_types = AtomTypes.all_types()[:37]
    slot_by_name = {atom.name: idx for idx, atom in enumerate(protein_atom_types)}
    res_order = [*ResTypes.basic_20_residue_types(), ResTypes.X]
    res_idx_by_code = {rt.name: idx for idx, rt in enumerate(res_order)}

    coordinates = np.zeros((n_res, 37, 3), dtype=np.float64)
    atom_mask = np.zeros((n_res, 37), dtype=bool)
    residue_type_indices = np.zeros(n_res, dtype=np.int64)
    atom_type_indices = np.zeros((n_res, 37), dtype=np.int64)
    chain_indices = np.zeros(n_res, dtype=np.int64)

    chain_to_idx: dict[str, int] = {}
    residues: list[ResidueIdentity] = []
    atoms_resolved: list[tuple[AtomIdentity | None, ...]] = []

    for r_i, (start, stop) in enumerate(zip(starts.tolist(), stops.tolist(), strict=True)):
        res_name = str(res_name_col[start])
        code = ONE_LETTER.get(res_name)
        if code is None:
            raise OracleResolutionError(f"unsupported residue {res_name!r} for canonical oracle resolution")
        rt = ResTypes.from_string(code)
        if rt is None:
            raise OracleResolutionError(f"residue {res_name!r} ({code!r}) is not in ResTypes")
        chain_name = str(chain_col[start])
        c_idx = chain_to_idx.setdefault(chain_name, len(chain_to_idx))
        chain_indices[r_i] = c_idx
        src_res_idx = res_idx_by_code.get(rt.name, 20)
        residue_type_indices[r_i] = src_res_idx
        residues.append(ResidueIdentity(src_res_idx, rt, rt.name, PolymerType.PROTEIN))

        atom_row: list[AtomIdentity | None] = [None] * 37
        for a_i in range(start, stop):
            aname = str(atom_name_col[a_i])
            slot = slot_by_name.get(aname)
            if slot is None:
                continue
            atype = AtomTypes.from_string(aname)
            if atype is None:
                continue
            xyz = coord_col[a_i]
            if not np.isfinite(xyz).all():
                continue
            coordinates[r_i, slot] = xyz
            atom_mask[r_i, slot] = True
            atom_type_indices[r_i, slot] = slot
            atom_row[slot] = AtomIdentity(slot, atype, str(element_col[a_i]) or aname[0])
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
        raise ValueError(f"the default request builder folds protein chains only, got {', '.join(unsupported)}")
    sequence = structure.sequence
    chain_indices = structure.encoded.chain_indices
    labels = [0] * len(residues) if chain_indices is None else [int(c) for c in chain_indices]
    by_chain: dict[int, list[str]] = {}
    for code, label in zip(sequence, labels, strict=True):
        by_chain.setdefault(label, []).append(code)
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    polymers = []
    for pos, codes in enumerate(by_chain.values()):
        chain_seq = "".join(codes)
        chain_id = letters[pos] if pos < len(letters) else f"{letters[pos % len(letters)]}{pos}"
        msas = [MSARecord(content=f">query\n{chain_seq}\n")] if query_msa else None
        polymers.append(Polymer(polymer_type="protein", chain_id=chain_id, sequence=chain_seq, msas=msas))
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
    "resolved_structure_to_input_request",
]
