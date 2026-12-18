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
"""Binder backbone design sanitization for unknown polymer residues (``UNK`` / ``N`` / ``DN``).

Mirrors upstream ``opendde/data/design/{target_schema.py,model_view.py}`` (v2.0.0):
- Reduces masked polymer residues to generic backbone atoms and idealized reference geometry
  before structural-token expansion.
- Clears MSA and template identity at masked token positions after external feature assembly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TypedDict

import numpy as np
import torch

from bionemo_ir._extras import pipeline_extra
from bionemo_ir.models.protenix.const import MOL_TYPES, RES_ATOMS_DICT, RESTYPES

with pipeline_extra():
    import biotite.structure as struc

BACKBONE_ATOM_NAMES = ("N", "CA", "C", "O")
BACKBONE_ELEMENTS = ("N", "C", "C", "O")
BACKBONE_TOKATOM_INDICES = (0, 1, 2, 3)

# Fixed, centred, non-collinear idealized peptide-backbone reference.
_GENERIC_BACKBONE_REFERENCE = np.asarray(
    [
        [-1.458, 0.000, 0.000],
        [0.000, 0.000, 0.000],
        [0.551, 1.424, 0.000],
        [0.014, 2.501, 0.000],
    ],
    dtype=np.float32,
)
GENERIC_BACKBONE_REFERENCE = _GENERIC_BACKBONE_REFERENCE - _GENERIC_BACKBONE_REFERENCE.mean(axis=0)

# Centred CCD ideal coordinates (components.cif, data_N / data_DN), in atom-name order.
_RNA_BACKBONE_NAMES = (
    "P",
    "OP1",
    "OP2",
    "O5'",
    "C5'",
    "C4'",
    "O4'",
    "C3'",
    "O3'",
    "C2'",
    "O2'",
    "C1'",
)
_DNA_BACKBONE_NAMES = tuple(name for name in _RNA_BACKBONE_NAMES if name != "O2'")
_RNA_BACKBONE_REFERENCE = np.asarray(
    [
        [3.474, -0.068, 0.000],
        [3.591, -0.575, 1.385],
        [3.916, 1.480, -0.044],
        [1.948, -0.205, -0.494],
        [0.846, 0.357, 0.220],
        [-0.456, 0.043, -0.521],
        [-0.708, -1.371, -0.488],
        [-1.639, 0.735, 0.183],
        [-2.288, 1.645, -0.708],
        [-2.591, -0.427, 0.558],
        [-3.954, -0.067, 0.326],
        [-2.139, -1.543, -0.418],
    ],
    dtype=np.float32,
)
_DNA_BACKBONE_REFERENCE = np.asarray(
    [
        [3.087, -0.053, -0.045],
        [3.231, -0.634, 1.309],
        [3.505, 1.501, -0.009],
        [1.557, -0.187, -0.527],
        [0.455, 0.317, 0.231],
        [-0.851, 0.023, -0.510],
        [-1.078, -1.390, -0.553],
        [-2.036, 0.665, 0.243],
        [-2.436, 1.885, -0.383],
        [-3.141, -0.418, 0.101],
        [-2.291, -1.713, 0.146],
    ],
    dtype=np.float32,
)

GAP_TOKEN_ID = RESTYPES["-"]
UNK_PROTEIN_TOKEN_ID = RESTYPES["UNK"]


@dataclass(frozen=True)
class LocalBackboneSpec:
    """Backbone atoms kept for an unknown residue of one polymer ``mol_type``."""

    res_name: str
    atom_names: tuple[str, ...]
    elements: tuple[str, ...]
    tokatom_idx: tuple[int, ...]
    reference: np.ndarray
    rep_name: str


def _nucleic_spec(res_name: str, atom_names: tuple[str, ...], reference: np.ndarray) -> LocalBackboneSpec:
    return LocalBackboneSpec(
        res_name=res_name,
        atom_names=atom_names,
        elements=tuple(name[0] for name in atom_names),
        tokatom_idx=tuple(RES_ATOMS_DICT[res_name][name] for name in atom_names),
        reference=reference,
        rep_name="C1'",
    )


LOCAL_BACKBONE_SPEC: dict[int, LocalBackboneSpec] = {
    MOL_TYPES["protein"]: LocalBackboneSpec(
        res_name="UNK",
        atom_names=BACKBONE_ATOM_NAMES,
        elements=BACKBONE_ELEMENTS,
        tokatom_idx=BACKBONE_TOKATOM_INDICES,
        reference=GENERIC_BACKBONE_REFERENCE,
        rep_name="CA",
    ),
    MOL_TYPES["rna"]: _nucleic_spec("N", _RNA_BACKBONE_NAMES, _RNA_BACKBONE_REFERENCE),
    MOL_TYPES["dna"]: _nucleic_spec("DN", _DNA_BACKBONE_NAMES, _DNA_BACKBONE_REFERENCE),
}

_UNKNOWN_RES_BY_PAIR: dict[tuple[int, str], LocalBackboneSpec] = {
    (mol_type, spec.res_name): spec for mol_type, spec in LOCAL_BACKBONE_SPEC.items()
}


class ResidueToken(TypedDict):
    """One residue token record produced by ``ProtenixContextGenerator``."""

    atoms: list[int]
    center: int
    standard: bool


def is_unknown_polymer_residue(mol_type: int, res_name: str) -> bool:
    """Return whether ``(mol_type, res_name)`` is a designable unknown polymer residue.

    Args:
        mol_type: Model molecule-type ID from ``MOL_TYPES`` (e.g. protein, RNA, DNA).
        res_name: Three- or two-letter residue name (e.g. ``"UNK"``, ``"N"``, ``"DN"``).

    Returns:
        ``True`` if ``(mol_type, res_name)`` matches a designable unknown polymer residue.
    """
    return (int(mol_type), str(res_name)) in _UNKNOWN_RES_BY_PAIR


def _named_atom_indices(
    atoms: struc.AtomArray,
    atom_indices: np.ndarray,
    spec: LocalBackboneSpec,
    label: str,
) -> list[int]:
    """Return the spec atoms of one residue in spec order, matched by atom name."""
    atom_names = atoms.atom_name[atom_indices].astype(str)
    named_indices: list[int] = []
    for atom_name in spec.atom_names:
        matching = atom_indices[atom_names == atom_name]
        if matching.size != 1:
            raise ValueError(f"{label} must contain exactly one {atom_name} atom.")
        named_indices.append(int(matching[0]))
    return named_indices


def _sanitize_backbone_residue(
    atoms: struc.AtomArray,
    model_atom_indices: list[int],
    spec: LocalBackboneSpec,
) -> None:
    """Overwrite residue identity and idealized reference annotations for one sanitized residue."""
    categories = set(atoms.get_annotation_categories())
    atoms.res_name[model_atom_indices] = spec.res_name
    if "canonical" in categories:
        atoms.canonical[model_atom_indices] = spec.res_name
    atoms.element[model_atom_indices] = np.asarray(spec.elements)
    atoms.hetero[model_atom_indices] = False
    if "ref_pos" in categories:
        atoms.ref_pos[model_atom_indices] = spec.reference
    if "ref_mask" in categories:
        atoms.ref_mask[model_atom_indices] = 1
    if "ref_charge" in categories:
        atoms.ref_charge[model_atom_indices] = 0
    if "local_atom" in categories:
        atoms.local_atom[model_atom_indices] = np.asarray(spec.tokatom_idx, dtype=np.int64)


def sanitize_unknown_residue_atoms(
    atoms: struc.AtomArray,
    tokens: list[ResidueToken],
) -> tuple[struc.AtomArray, list[ResidueToken]]:
    """Reduce unknown polymer residues (``UNK`` / ``N`` / ``DN``) to generic backbone atoms.

    Declared ligand residues (``atoms.hetero == True``, including peptide-linking CCD ligands such
    as ``UNK`` / ``UNL``) are never touched. Inter-residue backbone bonds are preserved and remapped
    by Biotite slicing; ``tokens``, ``atom_to_token``, and ``ref_space_uid`` are rebuilt to match
    the sliced ``AtomArray``.

    Args:
        atoms: Residue-tokenized structure ``AtomArray``.
        tokens: Residue token dicts ``{"atoms": list[int], "center": int, "standard": bool}``.

    Returns:
        Tuple ``(atoms, tokens)`` with unknown polymer residues reduced to backbone atoms.
    """
    res_starts = struc.get_residue_starts(atoms, add_exclusive_stop=True)
    order: list[int] = []
    sanitized: list[tuple[list[int], LocalBackboneSpec]] = []
    sanitized_atom_sets: dict[int, LocalBackboneSpec] = {}
    for start, stop in zip(res_starts[:-1], res_starts[1:], strict=True):
        atom_indices = np.arange(start, stop, dtype=np.int64)
        mol_type = int(atoms.mol_type[start])
        res_name = str(atoms.res_name[start])
        spec = None if bool(atoms.hetero[start]) else _UNKNOWN_RES_BY_PAIR.get((mol_type, res_name))
        if spec is None:
            order.extend(atom_indices.tolist())
            continue
        named = _named_atom_indices(
            atoms,
            atom_indices,
            spec,
            f"Residue {atoms.res_id[start]} ({res_name})",
        )
        new_indices = list(range(len(order), len(order) + len(named)))
        sanitized.append((new_indices, spec))
        for new_idx in new_indices:
            sanitized_atom_sets[new_idx] = spec
        order.extend(named)

    if not sanitized:
        return atoms, tokens

    order_array = np.asarray(order, dtype=np.int64)
    old_to_new = np.full(len(atoms), -1, dtype=np.int64)
    old_to_new[order_array] = np.arange(len(order_array), dtype=np.int64)

    atoms = atoms[order_array]
    for model_indices, spec in sanitized:
        _sanitize_backbone_residue(atoms, model_indices, spec)

    new_tokens: list[ResidueToken] = []
    atom_to_token = np.full(len(atoms), -1, dtype=np.int64)
    for token in tokens:
        kept = [int(old_to_new[i]) for i in token["atoms"] if old_to_new[i] >= 0]
        if not kept:
            raise ValueError("Sanitizing unknown residues removed every atom of a token.")
        spec = sanitized_atom_sets.get(kept[0])
        if spec is not None:
            names = [str(atoms.atom_name[i]) for i in kept]
            center = kept[names.index(spec.rep_name)]
        else:
            mapped_center = int(old_to_new[token["center"]])
            if mapped_center < 0:
                raise ValueError("Sanitizing unknown residues removed a token centre atom.")
            center = mapped_center
        token_idx = len(new_tokens)
        new_tokens.append({"atoms": kept, "center": center, "standard": token["standard"]})
        atom_to_token[kept] = token_idx

    new_starts = struc.get_residue_starts(atoms, add_exclusive_stop=True)
    ref_space_uid = np.repeat(np.arange(len(new_starts) - 1, dtype=np.int64), np.diff(new_starts))
    atoms.set_annotation("atom_to_token", atom_to_token)
    atoms.set_annotation("ref_space_uid", ref_space_uid)
    return atoms, new_tokens


def masked_polymer_tokens(atoms: struc.AtomArray, tokens: Sequence[ResidueToken]) -> tuple[torch.Tensor, torch.Tensor]:
    """Identify unknown polymer tokens (``UNK`` / ``N`` / ``DN``) and their vocabulary IDs.

    Args:
        atoms: Structure ``AtomArray``.
        tokens: Residue token list.

    Returns:
        Tuple ``(masked_mask, unknown_token_id)``, both 1D tensors of length ``len(tokens)``.
    """
    n_token = len(tokens)
    masked = torch.zeros(n_token, dtype=torch.bool)
    unknown_id = torch.zeros(n_token, dtype=torch.long)
    for idx, token in enumerate(tokens):
        center = token["center"]
        mol_type = int(atoms.mol_type[center])
        res_name = str(atoms.res_name[center])
        if not bool(atoms.hetero[center]) and is_unknown_polymer_residue(mol_type, res_name):
            masked[idx] = True
            unknown_id[idx] = RESTYPES[res_name]
    return masked, unknown_id


_MSA_DELETION_COL_KEYS: tuple[str, ...] = ("has_deletion", "deletion_value")
_TEMPLATE_RESTYPE_KEYS: tuple[str, ...] = ("template_restype", "template_aatype")
_TEMPLATE_TOKEN_ZERO_KEYS: tuple[str, ...] = (
    "template_all_atom_mask",
    "template_all_atom_positions",
    "template_atom_mask",
    "template_atom_positions",
)
_TEMPLATE_PAIR_ZERO_KEYS: tuple[str, ...] = (
    "template_pseudo_beta_mask",
    "template_backbone_frame_mask",
    "template_distogram",
    "template_unit_vector",
)


def _weighted_masked_profile(
    unknown_ids: torch.Tensor,
    weights: torch.Tensor,
    num_classes: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Compute weighted residue-class frequencies for sanitized masked MSA columns without one-hot expansion."""
    # Row 0 holds ``unknown_ids``; all remaining MSA rows hold ``GAP_TOKEN_ID``.
    n_masked = int(unknown_ids.numel())
    query_weight = weights[0]
    gap_weight = weights[1:].sum(dim=0) if weights.shape[0] > 1 else torch.zeros_like(query_weight)
    denom = (query_weight + gap_weight).clamp_min(1.0)
    rows = torch.zeros((n_masked, num_classes), dtype=torch.float32, device=weights.device)
    col_idx = torch.arange(n_masked, device=weights.device)
    rows[col_idx, unknown_ids.long()] = query_weight / denom
    rows[:, GAP_TOKEN_ID] += gap_weight / denom
    return rows.to(dtype=dtype)


def _mask_leading_axis_1(tensor: torch.Tensor, token_mask: torch.Tensor, fill_value: int | bool) -> torch.Tensor:
    """Return a copy of ``tensor`` with entries along axis 1 selected by ``token_mask`` set to ``fill_value``."""
    view_shape = (1, token_mask.numel(), *([1] * (tensor.ndim - 2)))
    return tensor.masked_fill(token_mask.reshape(view_shape), fill_value)


def _mask_template_pair(tensor: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
    """Return a copy of ``tensor`` with masked template-pair rows and columns zeroed along axes (1, 2)."""
    n_token = pair_mask.shape[0]
    view_shape = (1, n_token, n_token, *([1] * (tensor.ndim - 3)))
    return tensor.masked_fill(pair_mask.reshape(view_shape), 0)


def sanitize_masked_external_features(
    features: Mapping[str, torch.Tensor],
    masked_token_mask: torch.Tensor,
    unknown_token_id: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Clear MSA and template identity at unknown polymer residue positions.

    Args:
        features: Feature dictionary containing ``msa``, ``profile``, optional deletion and
            template tensors.
        masked_token_mask: 1D boolean tensor of shape ``[N_token]`` selecting masked tokens.
        unknown_token_id: 1D integer tensor of shape ``[N_token]`` giving the unknown restype
            ID at masked positions (``UNK=20``, ``N=25``, ``DN=30``).

    Returns:
        Dictionary of updated feature tensors to merge back into the batch.
    """
    token_mask = masked_token_mask.bool()
    if token_mask.ndim != 1:
        raise ValueError("masked token mask must be one-dimensional")
    n_token = token_mask.numel()
    if not token_mask.any():
        raise ValueError("masked token mask requires at least one masked token")

    msa = features["msa"]
    if msa.ndim != 2 or msa.shape[1] != n_token:
        raise ValueError("MSA does not match the model token space")
    profile = features["profile"]
    num_classes = GAP_TOKEN_ID + 1
    if tuple(profile.shape) != (n_token, num_classes):
        raise ValueError("profile does not match the model token space")

    msa_mask = features.get("msa_mask")
    if msa_mask is None:
        msa_weights = torch.ones_like(msa, dtype=torch.float32)
    else:
        if msa_mask.shape != msa.shape:
            raise ValueError("msa_mask must match msa")
        msa_weights = msa_mask.to(dtype=torch.float32)

    updated: dict[str, torch.Tensor] = {}

    sanitized_msa = _mask_leading_axis_1(msa, token_mask, GAP_TOKEN_ID)
    if sanitized_msa.shape[0] > 0:
        sanitized_msa[0, token_mask] = unknown_token_id[token_mask].to(sanitized_msa.dtype)
    updated["msa"] = sanitized_msa

    sanitized_profile = profile.clone()
    if sanitized_msa.shape[0] > 0:
        sanitized_profile[token_mask] = _weighted_masked_profile(
            unknown_token_id[token_mask],
            msa_weights[:, token_mask],
            num_classes=num_classes,
            dtype=profile.dtype,
        )
    else:
        sanitized_profile[token_mask] = 0
    updated["profile"] = sanitized_profile

    for name in _MSA_DELETION_COL_KEYS:
        if (value := features.get(name)) is not None:
            updated[name] = _mask_leading_axis_1(value, token_mask, 0)
    if (deletion_mean := features.get("deletion_mean")) is not None:
        updated["deletion_mean"] = deletion_mean.masked_fill(token_mask, 0)

    protein_mask = token_mask & (unknown_token_id == UNK_PROTEIN_TOKEN_ID)
    for name in _TEMPLATE_RESTYPE_KEYS:
        if (value := features.get(name)) is not None:
            updated[name] = _mask_leading_axis_1(value, protein_mask, UNK_PROTEIN_TOKEN_ID)
    for name in _TEMPLATE_TOKEN_ZERO_KEYS:
        if (value := features.get(name)) is not None:
            updated[name] = _mask_leading_axis_1(value, token_mask, 0)

    pair_mask = token_mask[:, None] | token_mask[None, :]
    for name in _TEMPLATE_PAIR_ZERO_KEYS:
        if (value := features.get(name)) is not None:
            updated[name] = _mask_template_pair(value, pair_mask)
    if (template_token_mask := features.get("template_token_mask")) is not None:
        updated["template_token_mask"] = _mask_leading_axis_1(template_token_mask, token_mask, False)

    return updated
