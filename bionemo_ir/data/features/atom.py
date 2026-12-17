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
"""Atom-name codecs and flat-output layout conversion for data pipelines."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import cache, lru_cache
from typing import NamedTuple

import numpy as np
import torch

from bionemo_ir._extras import pipeline_extra
from bionemo_ir.data.schemas.basic import AtomTypes
from bionemo_ir.logger import logger

# Uppercase element symbols in atomic number order, available without importing RDKit.
_ELEMENT_SYMBOLS = (
    "H HE LI BE B C N O F NE NA MG AL SI P S CL AR K CA SC TI V CR MN FE CO "
    "NI CU ZN GA GE AS SE BR KR RB SR Y ZR NB MO TC RU RH PD AG CD IN SN SB TE I XE "
    "CS BA LA CE PR ND PM SM EU GD TB DY HO ER TM YB LU HF TA W RE OS IR PT AU HG TL "
    "PB BI PO AT RN FR RA AC TH PA U NP PU AM CM BK CF ES FM MD NO LR RF DB SG BH HS "
    "MT DS RG CN NH FL MC LV TS OG"
).split()
ATOMIC_NUMBER = {symbol: number for number, symbol in enumerate(_ELEMENT_SYMBOLS, start=1)}

NUM_ATOM_NAME_CHARS = 4
NUM_ATOM_NAME_CHAR_CLASSES = 64
ATOM_NAME_CHAR_OFFSET = 32
ATOM_NAME_TO_FOLDING_INDEX: dict[str, int] = {
    atom_type.name: index for index, atom_type in enumerate(AtomTypes.all_types())
}
NUM_FOLDING_ATOM_TYPES = len(ATOM_NAME_TO_FOLDING_INDEX)
_NUMPY_ONE_HOT_DTYPES = {torch.int32: np.int32, torch.int64: np.int64}


def encode_atom_name_chars(
    atom_name: str,
    *,
    strip: bool = False,
) -> list[int]:
    """Encode an atom name as four ``ord(character) - 32`` values."""
    name = str(atom_name)
    if strip:
        name = name.strip()
    padded = name.ljust(NUM_ATOM_NAME_CHARS)[:NUM_ATOM_NAME_CHARS]
    codes = [ord(character) - ATOM_NAME_CHAR_OFFSET for character in padded]
    if any(code < 0 or code >= NUM_ATOM_NAME_CHAR_CLASSES for code in codes):
        raise ValueError(f"atom name {atom_name!r} contains unsupported characters")
    return codes


def one_hot_host(
    indices: Sequence[int] | np.ndarray, num_classes: int, dtype: torch.dtype = torch.int32
) -> torch.Tensor:
    """One-hot encode ``indices`` into a contiguous CPU ``[*indices.shape, num_classes]`` tensor.

    NumPy writes the final int32 or int64 directly; ``F.one_hot`` allocates an
    int64 intermediate and dispatches CPU workers even for small host features.
    """
    if dtype not in _NUMPY_ONE_HOT_DTYPES:
        raise ValueError("one-hot dtype must be int32 or int64")
    codes = np.asarray(indices, dtype=np.intp)
    if codes.size == 0:
        # torch.from_numpy gives an empty array zero strides; keep the contiguous ones.
        return torch.empty((*codes.shape, num_classes), dtype=dtype)
    encoded = np.zeros((codes.size, num_classes), dtype=_NUMPY_ONE_HOT_DTYPES[dtype])
    encoded[np.arange(codes.size), codes.reshape(-1)] = 1
    return torch.from_numpy(encoded).view(*codes.shape, num_classes)


def encode_atom_name_chars_one_hot(
    atom_names: Sequence[str],
    *,
    strip: bool = False,
    dtype: torch.dtype = torch.int32,
) -> torch.Tensor:
    """One-hot encode atom names to ``[N_atom, 4, 64]`` CPU integers.

    Args:
        atom_names: Atom names, padded or truncated to four characters.
        strip: Strip surrounding whitespace before padding.
        dtype: Output integer type, either int32 or int64.
    """

    @cache
    def encode(name: str) -> list[int]:
        return encode_atom_name_chars(name, strip=strip)

    codes = [encode(name) for name in atom_names]
    return one_hot_host(
        np.asarray(codes, dtype=np.intp).reshape(len(codes), NUM_ATOM_NAME_CHARS), NUM_ATOM_NAME_CHAR_CLASSES, dtype
    )


def decode_atom_name_chars(
    encoded: torch.Tensor | np.ndarray | None,
    atom_mask: torch.Tensor | np.ndarray,
) -> np.ndarray:
    """Decode padded integer or one-hot atom-name characters into a string array.

    Args:
        encoded: Character codes shaped ``[N_atom, 4]`` or their one-hot
            ``[N_atom, 4, C]``.
        atom_mask: Atom presence shaped ``[N_atom]``; absent atoms decode to ``""``.
    """
    mask = to_numpy(atom_mask).astype(bool, copy=False)
    if mask.ndim != 1:
        raise ValueError(f"atom_mask must have shape [N_atom], got {mask.shape}")
    if encoded is None:
        return np.zeros(mask.shape, dtype=f"<U{NUM_ATOM_NAME_CHARS}")

    chars = one_hot_indices(encoded) if np.ndim(encoded) == 3 else to_numpy(encoded)
    if chars.shape != (mask.shape[0], NUM_ATOM_NAME_CHARS):
        raise ValueError(f"encoded atom names must have shape [N_atom, 4] or [N_atom, 4, C], got {chars.shape}")

    # Zero terminates the entire remaining name.
    present = np.logical_and.accumulate(chars != 0, axis=-1) & mask[:, None]
    codepoints = np.where(present, chars + ATOM_NAME_CHAR_OFFSET, 0).astype(np.uint32, order="C")
    names = codepoints.view(f"U{NUM_ATOM_NAME_CHARS}").reshape(-1)
    # Codes 1-63 map to "!"-"_", which contain no whitespace to strip.
    if chars.size and (chars.min() < 0 or chars.max() >= NUM_ATOM_NAME_CHAR_CLASSES):
        names = np.asarray([name.strip() for name in names.tolist()], dtype=names.dtype)
    return names


def decode_element_symbols(
    encoded: torch.Tensor | np.ndarray | None,
    atom_mask: torch.Tensor | np.ndarray,
    *,
    index_offset: int = 0,
) -> np.ndarray:
    """Decode a per-atom element one-hot into title-case element symbols.

    Producers one-hot the element by atomic number but disagree on the origin:
    Boltz2 indexes by atomic number directly (``index_offset=0``), OpenFold3 by
    atomic number minus one (``index_offset=1``). Unknown or out-of-table
    indices decode to ``""`` so callers fall back to their own heuristic.

    Args:
        encoded: Element indices shaped ``[N_atom]`` or their one-hot ``[N_atom, C]``.
        atom_mask: Atom presence shaped ``[N_atom]``; absent atoms decode to ``""``.
        index_offset: Atomic number of index zero.
    """
    mask = to_numpy(atom_mask).astype(bool, copy=False)
    if mask.ndim != 1:
        raise ValueError(f"atom_mask must have shape [N_atom], got {mask.shape}")
    symbols = np.zeros(mask.shape, dtype="<U2")
    if encoded is None:
        return symbols

    if np.ndim(encoded) == 2:
        # An all-zero row has no class, though its argmax reads as index 0.
        indices = np.where(_has_class(encoded), one_hot_indices(encoded), -1)
    else:
        indices = to_numpy(encoded)
    if indices.shape != (mask.shape[0],):
        raise ValueError(f"encoded elements must have shape [N_atom] or [N_atom, C], got {indices.shape}")

    numbers = indices + index_offset
    valid = mask & (indices >= 0) & (numbers >= 1) & (numbers <= 118)
    symbols[valid] = _periodic_symbols()[numbers[valid]]
    return symbols


def one_hot_indices(encoded: torch.Tensor | np.ndarray) -> np.ndarray:
    """Index of the first maximum along the last axis, as a host array.

    Device tensors reduce in place so only the indices cross to the host;
    host arrays reduce in NumPy, which outpaces a single-threaded Torch argmax.

    Args:
        encoded: One-hot or score array; the last axis holds the classes.
    """
    if isinstance(encoded, torch.Tensor) and (encoded.device.type != "cpu" or encoded.dtype == torch.bfloat16):
        return encoded.argmax(dim=-1).cpu().numpy()
    return to_numpy(encoded).argmax(axis=-1)


def _has_class(encoded: torch.Tensor | np.ndarray) -> np.ndarray:
    """Whether each row along the last axis has any nonzero entry."""
    if isinstance(encoded, torch.Tensor):
        return encoded.any(dim=-1).cpu().numpy()
    return np.asarray(encoded).any(axis=-1)


@cache
def _periodic_symbols() -> np.ndarray:
    with pipeline_extra():
        from rdkit.Chem import GetPeriodicTable

    table = GetPeriodicTable()
    return np.asarray([""] + [table.GetElementSymbol(number) for number in range(1, 119)], dtype="<U2")


class ScatteredAtoms(NamedTuple):
    """Dense ``FoldingOutput`` atom layout produced by the shared scatter.

    Attributes:
        positions: ``(num_tokens, num_atom_types, 3)`` float32 coordinates.
        mask: ``(num_tokens, num_atom_types)`` float32 occupancy, 1.0 where an
            atom was placed.
        names: ``(num_tokens, num_atom_types)`` the *source* atom name for each
            placed slot. For atoms whose name is in ``atom_name_to_index`` this
            equals the slot's canonical name; for atoms placed in an overflow
            slot it is the producer's name (e.g. a SMILES ``"C24"``), which the
            canonical slot name would otherwise misreport.
        elements: ``(num_tokens, num_atom_types)`` element symbols, empty
            strings when the producer did not supply ``atom_elements``.
    """

    positions: np.ndarray
    mask: np.ndarray
    names: np.ndarray
    elements: np.ndarray


class FoldingAtomLayout(NamedTuple):
    """Atom placement shared by diffusion samples of one structure."""

    num_atoms: int
    rows: np.ndarray
    slots: np.ndarray
    indices: np.ndarray
    mask: np.ndarray
    names: np.ndarray
    elements: np.ndarray

    def positions(self, positions: torch.Tensor | np.ndarray) -> np.ndarray:
        """Place one sample's flat coordinates in the assigned slots."""
        flat = to_numpy(positions)
        if flat.shape != (self.num_atoms, 3):
            raise ValueError(f"positions must have shape {(self.num_atoms, 3)}, got {flat.shape}")
        result = np.zeros((*self.mask.shape, 3), dtype=np.float32)
        result[self.rows, self.slots] = flat[self.indices]
        return result

    def atom_token_rank(self) -> np.ndarray:
        """Return the source atom index of each occupied slot."""
        rank = np.zeros(self.mask.shape, dtype=np.int64)
        rank[self.rows, self.slots] = self.indices
        return rank


def scatter_flat_atoms_to_folding_layout(
    positions: torch.Tensor | np.ndarray,
    atom_to_token_index: torch.Tensor | np.ndarray,
    atom_names: Sequence[str] | np.ndarray,
    atom_mask: torch.Tensor | np.ndarray,
    num_tokens: int,
    *,
    atom_name_to_index: Mapping[str, int] = ATOM_NAME_TO_FOLDING_INDEX,
    atom_elements: Sequence[str] | np.ndarray | None = None,
) -> ScatteredAtoms:
    """Scatter flat atom rows into the canonical ``FoldingOutput`` layout.

    Atoms whose name is in ``atom_name_to_index`` keep their canonical slot, so
    the protein/nucleic layout is unchanged. Any other name — a ligand atom
    named by the SMILES builder (``"C24"``), a metal, a halogen — is placed in
    the first free slot of its token's row and its real name is carried out in
    ``ScatteredAtoms.names`` for the writers to emit.

    This fallback exists because ``AtomTypes`` is a fixed vocabulary while
    SMILES atom names are not: they are ``SYMBOL + canonical_rank``, ranked
    over the hydrogen-added molecule, so even a 15-heavy-atom ligand routinely
    produces names past the end of the vocabulary. Dropping them silently
    emitted protein-only structures for successful ligand requests.

    Args:
        positions: Flat atom coordinates shaped ``[N_atom, 3]``.
        atom_to_token_index: Owning token per atom shaped ``[N_atom]``.
        atom_names: Name per atom; selects the canonical slot.
        atom_mask: Atom presence shaped ``[N_atom]``.
        num_tokens: Rows in the output layout.
        atom_name_to_index: Canonical slot per atom name; its largest
            index sets the row width.
        atom_elements: Element symbol per atom, carried to the writers.

    Raises:
        ValueError: if an atom cannot be placed because its token's row is
            already full. That is unrepresentable in this layout, and losing
            the atom quietly is exactly the failure this function must avoid.
    """
    layout = folding_atom_layout(
        atom_to_token_index,
        atom_names,
        atom_mask,
        num_tokens,
        atom_name_to_index=atom_name_to_index,
        atom_elements=atom_elements,
    )
    return ScatteredAtoms(layout.positions(positions), layout.mask, layout.names, layout.elements)


def folding_atom_layout(
    atom_to_token_index: torch.Tensor | np.ndarray,
    atom_names: Sequence[str] | np.ndarray,
    atom_mask: torch.Tensor | np.ndarray,
    num_tokens: int,
    *,
    atom_name_to_index: Mapping[str, int] = ATOM_NAME_TO_FOLDING_INDEX,
    atom_elements: Sequence[str] | np.ndarray | None = None,
) -> FoldingAtomLayout:
    """Assign canonical and overflow slots once for all samples with the same atom topology.

    Arguments follow :func:`scatter_flat_atoms_to_folding_layout` except for the per-sample coordinates.
    """
    ownership = to_numpy(atom_to_token_index)
    active = to_numpy(atom_mask).astype(bool, copy=False)
    num_atoms = active.shape[0]
    if ownership.shape != (num_atoms,):
        raise ValueError(f"atom_to_token_index must have shape {(num_atoms,)}, got {ownership.shape}")
    if len(atom_names) != num_atoms:
        raise ValueError(f"atom_names must contain {num_atoms} entries, got {len(atom_names)}")
    if atom_elements is not None and len(atom_elements) != num_atoms:
        raise ValueError(f"atom_elements must contain {num_atoms} entries, got {len(atom_elements)}")

    num_atom_types = max(atom_name_to_index.values(), default=-1) + 1
    output_mask = np.zeros((num_tokens, num_atom_types), dtype=np.float32)
    output_names = np.zeros((num_tokens, num_atom_types), dtype=f"<U{NUM_ATOM_NAME_CHARS}")
    output_elements = np.zeros((num_tokens, num_atom_types), dtype="<U2")

    active_indices = np.flatnonzero(active)
    token_of = ownership[active_indices].astype(np.int64, copy=False)
    name_array = np.asarray(atom_names)
    element_array = None if atom_elements is None else np.asarray(atom_elements, dtype="<U2")
    slot_of = _lookup_slots(name_array[active_indices], atom_name_to_index)
    in_range = (token_of >= 0) & (token_of < num_tokens)

    # Pass 1 — canonical slots. Done first so that an overflow atom can never
    # squat on a slot a named atom in the same row still needs.
    canonical = in_range & (slot_of >= 0)
    output_mask[token_of[canonical], slot_of[canonical]] = 1.0

    # Pass 2 — the k-th overflow atom of a row, in atom order, takes the row's
    # k-th slot left free by pass 1.
    overflow = in_range & (slot_of < 0)
    if overflow.any():
        source, rows = active_indices[overflow], token_of[overflow]
        order = np.argsort(rows, kind="stable")
        sorted_rows = rows[order]
        sorted_rank = np.arange(order.shape[0]) - np.searchsorted(sorted_rows, sorted_rows)
        rank = np.empty_like(order)
        rank[order] = sorted_rank
        row_ids = sorted_rows[sorted_rank == 0]
        row_of = np.searchsorted(row_ids, rows)
        free_rows, free_columns = np.nonzero(output_mask[row_ids] == 0.0)
        free_count = np.bincount(free_rows, minlength=row_ids.shape[0])
        full = np.flatnonzero(rank >= free_count[row_of])
        if full.shape[0]:
            atom_index, token_index = int(source[full[0]]), int(rows[full[0]])
            raise ValueError(
                f"atom {str(name_array[atom_index])!r} cannot be placed: token {token_index} already "
                f"holds {num_atom_types} atoms, the width of the FoldingOutput layout"
            )
        slot_of[overflow] = free_columns[np.cumsum(free_count)[row_of] - free_count[row_of] + rank]
        output_mask[rows, slot_of[overflow]] = 1.0

    out_of_range = int((~in_range).sum())
    if out_of_range:
        logger.warning(
            "scatter_flat_atoms_to_folding_layout: %d active atom(s) reference a token index "
            "outside [0, %d) and were not placed.",
            out_of_range,
            num_tokens,
        )

        active_indices, token_of, slot_of = active_indices[in_range], token_of[in_range], slot_of[in_range]

    output_names[token_of, slot_of] = name_array[active_indices]
    if element_array is not None:
        output_elements[token_of, slot_of] = element_array[active_indices]
    return FoldingAtomLayout(num_atoms, token_of, slot_of, active_indices, output_mask, output_names, output_elements)


def _lookup_slots(names: np.ndarray, atom_name_to_index: Mapping[str, int]) -> np.ndarray:
    """Slot of each name in ``atom_name_to_index``, or -1 when absent."""
    keys, slots = _sorted_vocabulary(tuple(atom_name_to_index.items()))
    if names.dtype.kind != "U" or keys.dtype.kind != "U":
        return np.fromiter((atom_name_to_index.get(name, -1) for name in names.tolist()), np.int64, names.shape[0])
    position = np.minimum(np.searchsorted(keys, names), keys.shape[0] - 1)
    return np.where(keys[position] == names, slots[position], -1)


@lru_cache(maxsize=8)
def _sorted_vocabulary(items: tuple[tuple[str, int], ...]) -> tuple[np.ndarray, np.ndarray]:
    """Names sorted for ``np.searchsorted`` and their slots."""
    keys = np.asarray([name for name, _ in items])
    order = np.argsort(keys)
    return keys[order], np.fromiter((slot for _, slot in items), np.int64, len(items))[order]


def to_numpy(value: torch.Tensor | np.ndarray) -> np.ndarray:
    """Convert inference outputs to NumPy, including bfloat16.

    Args:
        value: Tensor on any device, or an array-like.
    """
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        if value.dtype == torch.bfloat16:
            value = value.float()
        return value.numpy()
    return np.asarray(value)
