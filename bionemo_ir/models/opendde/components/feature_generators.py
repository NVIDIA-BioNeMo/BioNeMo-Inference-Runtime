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

"""OpenDDE features beyond Protenix: frame atoms, masks, structural tokens, distance constraints, and design sanitization.

Each feature follows OpenDDE 2.0.0 ``opendde/data/`` (Apache-2.0).
"""

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence

import numpy as np
import numpy.typing as npt
import torch

from bionemo_ir._extras import pipeline_extra
from bionemo_ir._torch.modules.opendde.distance_constraint import build_distance_constraint_tensor
from bionemo_ir.data.features.template_transfer import record_template_slots
from bionemo_ir.experimental.workflows.components import FeatureGeneratorBase
from bionemo_ir.models.opendde.components.design import (
    is_unknown_polymer_residue,
    masked_polymer_tokens,
    sanitize_masked_external_features,
)
from bionemo_ir.models.opendde.const import BACKBONE_ROLES, CHILD_ROLES
from bionemo_ir.models.protenix.components import feature_generators as protenix
from bionemo_ir.models.protenix.components.feature_generators import structure_context, token_frame_atoms
from bionemo_ir.models.protenix.components.msa import MsaFeatureGenerator as ProtenixMsaFeatureGenerator
from bionemo_ir.models.protenix.const import MOL_TYPES, RESTYPES

with pipeline_extra():
    import biotite.structure as struc

_KIND_NAMES = {MOL_TYPES["protein"]: "protein", MOL_TYPES["dna"]: "dna", MOL_TYPES["rna"]: "rna"}
_POLYMER_TYPE = {MOL_TYPES["protein"]: 1, MOL_TYPES["dna"]: 2, MOL_TYPES["rna"]: 3}
_DIGIT_RE = re.compile(r"^[0-9]+$")
_TEMPLATE_SPARSE_KEYS = (
    "template_distogram",
    "template_pseudo_beta_mask",
    "template_unit_vector",
    "template_backbone_frame_mask",
)


def _long(values: npt.ArrayLike) -> torch.Tensor:
    return torch.as_tensor(np.asarray(values, dtype=np.int64))


class BondFeatureGenerator(protenix.BondFeatureGenerator):
    """Protenix bond/distogram-rep features with unknown polymer residues anchored on their centre atom."""

    def __call__(self, batch: dict, context: dict) -> dict:
        features = super().__call__(batch, context)
        structure = structure_context(context)
        atoms, tokens = structure["atoms"], structure["tokens"]
        distogram = features["distogram_rep_atom_mask"]
        for token in tokens:
            center = token["center"]
            if not bool(atoms.hetero[center]) and is_unknown_polymer_residue(
                int(atoms.mol_type[center]), str(atoms.res_name[center])
            ):
                distogram[token["atoms"]] = 0
                distogram[center] = 1
        return features


class ReferenceFeatureGenerator(protenix.ReferenceFeatureGenerator):
    """Protenix reference features plus each token's frame atoms."""

    include_frame_atoms: bool = True


class MaskFeatureGenerator(FeatureGeneratorBase):
    """Chain molecule types, modified residues, representative atoms and resolution."""

    def __call__(self, batch: dict, context: dict) -> dict:
        structure = structure_context(context)
        atoms, tokens = structure["atoms"], structure["tokens"]
        kinds = np.array([_KIND_NAMES.get(int(k), "ligand") for k in atoms.mol_type])
        # Each atom takes its chain's most frequent type; a tie goes to the name that sorts last.
        chain_kind = np.empty(len(atoms), dtype=kinds.dtype)
        starts = struc.get_chain_starts(atoms, add_exclusive_stop=True)
        for start, stop in zip(starts[:-1], starts[1:], strict=True):
            counts = sorted(sorted(Counter(kinds[start:stop]).items()), key=lambda item: item[1])
            chain_kind[start:stop] = counts[-1][0]
        standard = np.isin(atoms.res_name, [name for name in RESTYPES if name != "-"])
        centres = np.zeros(len(atoms), dtype=np.int64)
        centres[[t["center"] for t in tokens]] = 1
        plddt = np.zeros(len(atoms), dtype=np.int64)
        plddt[[t["center"] for t in tokens if t["standard"]]] = 1
        features = {f"is_{kind}": _long(chain_kind == kind) for kind in ("ligand", "dna", "rna", "protein")}
        features |= {
            "modified_res_mask": _long(~standard & (atoms.mol_type != MOL_TYPES["ccd_ligand"])),
            "pae_rep_atom_mask": torch.from_numpy(centres),
            "plddt_m_rep_atom_mask": torch.from_numpy(plddt),
            # Inference inputs carry no experimental resolution.
            "resolution": torch.tensor([-1.0]),
        }
        return features


def polymer_neighbours(atoms: struc.AtomArray, tokens: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Previous and next residue token of each residue token along its polymer chain, ``-1`` at chain ends.

    Inter-residue backbone bonds (C-N, O3'-P) define the edges; adjacent ``res_id`` of one chain fills a missing one.
    """
    n = len(tokens)
    previous, following = np.full(n, -1, dtype=np.int64), np.full(n, -1, dtype=np.int64)
    owner = np.asarray(atoms.atom_to_token, dtype=np.int64)
    centres = np.array([t["center"] for t in tokens], dtype=np.int64)
    polymer = np.array(
        [t["standard"] and int(atoms.mol_type[c]) in _KIND_NAMES for t, c in zip(tokens, centres, strict=True)]
    )
    edges = set()
    if atoms.bonds is not None:
        for left, right in atoms.bonds.as_array()[:, :2].astype(np.int64):
            a, b = owner[left], owner[right]
            if a == b or not (polymer[a] and polymer[b]):
                continue
            if atoms.asym[left] != atoms.asym[right] or atoms.mol_type[left] != atoms.mol_type[right]:
                continue
            pair = {str(atoms.atom_name[left]), str(atoms.atom_name[right])}
            if atoms.mol_type[left] == MOL_TYPES["protein"]:
                backbone = pair == {"C", "N"}
            else:
                backbone = "P" in pair and bool(pair & {"O3'", "O3*", "O3T"})
            if not backbone:
                continue
            first, second = min(a, b), max(a, b)
            following[first], previous[second] = second, first
            edges.add((int(first), int(second)))
    for i in range(n - 1):
        j, ci, cj = i + 1, centres[i], centres[i + 1]
        if (i, j) in edges or following[i] >= 0 or previous[j] >= 0:
            continue
        if (
            polymer[i]
            and polymer[j]
            and atoms.asym[ci] == atoms.asym[cj]
            and atoms.mol_type[ci] == atoms.mol_type[cj]
            and atoms.res_id[cj] - atoms.res_id[ci] == 1
        ):
            following[i], previous[j] = j, i
    return previous, following


class StructuralTokenFeatureGenerator(FeatureGeneratorBase):
    """Map residue tokens and atoms onto the structural tokens of the post-trunk branch.

    Frames come from the same reference conformer as the residue tokens; a side-chain or base token takes its
    backbone twin's frame.
    """

    def __call__(self, batch: dict, context: dict) -> dict:
        structure = structure_context(context)
        atoms, tokens, sub = structure["atoms"], structure["tokens"], structure["structural_tokens"]
        has_frame, frame = token_frame_atoms(atoms, sub, batch["ref_pos"].numpy())
        role = _long([t["role"] for t in sub])
        parent = _long([t["parent"] for t in sub])
        backbone = {int(p): i for i, (r, p) in enumerate(zip(role, parent, strict=True)) if int(r) in BACKBONE_ROLES}
        for i, (r, p) in enumerate(zip(role.tolist(), parent.tolist(), strict=True)):
            if r in CHILD_ROLES:
                twin = backbone.get(p)
                has_frame[i] = has_frame[twin] if twin is not None else 0
                frame[i] = frame[twin] if twin is not None else -1
        to_token = np.full(len(atoms), -1, dtype=np.int64)
        to_slot = np.full(len(atoms), -1, dtype=np.int64)
        representative = np.zeros(len(atoms), dtype=np.int64)
        for i, token in enumerate(sub):
            to_token[token["atoms"]] = i
            to_slot[token["atoms"]] = np.arange(len(token["atoms"]))
            representative[token["center"]] = 1
        if (to_token < 0).any():
            raise ValueError("OpenDDE structural tokens do not cover every atom")
        previous, following = polymer_neighbours(atoms, tokens)
        centres = np.array([t["center"] for t in sub], dtype=np.int64)
        kinds = atoms.mol_type[centres]
        return {
            "structural_token_index": torch.arange(len(sub)),
            "residue_token_group_id": parent.clone(),
            "subtoken_role": role,
            "subtoken_role_id": role.clone(),
            "twin_token_idx": _long([t["twin"] for t in sub]),
            "parent_residue_idx": parent,
            "atom_to_structural_token_idx": torch.from_numpy(to_token),
            "atom_to_structural_tokatom_idx": torch.from_numpy(to_slot),
            "structural_distogram_rep_atom_mask": torch.from_numpy(representative),
            "structural_pae_rep_atom_mask": torch.from_numpy(representative.copy()),
            "structural_has_frame": has_frame,
            "structural_frame_atom_index": frame,
            "prev_parent_residue_idx": torch.from_numpy(previous[parent.numpy()]),
            "next_parent_residue_idx": torch.from_numpy(following[parent.numpy()]),
            "structural_is_polymer": _long([int(k) in _POLYMER_TYPE for k in kinds]),
            "structural_polymer_type": _long([_POLYMER_TYPE.get(int(k), 0) for k in kinds]),
            "structural_seq_pos": _long(atoms.res_id[centres]),
        }


class MsaFeatureGenerator(ProtenixMsaFeatureGenerator):
    """Protenix MSA features with the release's all-ones ``msa_mask``."""

    def __call__(self, batch: dict, context: dict) -> dict:
        features = super().__call__(batch, context)
        features["msa_mask"] = torch.ones_like(features["msa"], dtype=torch.bool)
        return features


def _strict_int(value: object, label: str) -> int:
    """Validate an integer (or digit string), rejecting booleans and floats."""
    if isinstance(value, bool):
        raise ValueError(f"{label} must be an integer, got the boolean {value!r}.")
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, str) and _DIGIT_RE.fullmatch(value.strip()):
        return int(value.strip())
    raise ValueError(f"{label} must be an integer (or a string of digits), got {value!r}.")


def _strict_number(value: object, label: str) -> float:
    """Validate a finite numeric bound, rejecting booleans, strings, NaN, and infinities."""
    if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
        raise ValueError(f"{label} must be a finite number, got {value!r}.")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{label} must be a finite number, got {value!r}.")
    return numeric


def _distance_constraint_tokens(
    atoms: struc.AtomArray,
    atom_to_token: np.ndarray,
    selectors: object,
    label: str,
) -> list[int]:
    """Resolve a list of ``{"entity", "copy"?, "positions"?}`` selectors to sorted unique token indices."""
    if isinstance(selectors, str | bytes) or not isinstance(selectors, Sequence) or not selectors:
        raise ValueError(f"{label} must be a non-empty list of selectors.")
    categories = set(atoms.get_annotation_categories())
    if "input_entity" not in categories or "copy_id" not in categories:
        raise ValueError("OpenDDE atoms require 'input_entity' and 'copy_id' annotations for distance constraints.")
    input_entity = np.asarray(atoms.input_entity, dtype=np.int64)
    copy_id = np.asarray(atoms.copy_id, dtype=np.int64)
    tokens: set[int] = set()
    for selector in selectors:
        if not isinstance(selector, Mapping) or "entity" not in selector:
            raise ValueError(f"{label} selectors need an 'entity'.")
        mask = input_entity == _strict_int(selector["entity"], f"{label}.entity")
        if selector.get("copy") is not None:
            mask = mask & (copy_id == _strict_int(selector["copy"], f"{label}.copy"))
        if selector.get("positions") is not None:
            raw_positions = selector["positions"]
            if isinstance(raw_positions, str | bytes) or not isinstance(raw_positions, Sequence):
                raise ValueError(f"{label}.positions must be a list of integers.")
            positions = [_strict_int(position, f"{label}.positions") for position in raw_positions]
            mask = mask & np.isin(atoms.res_id, positions)
        hit = np.unique(atom_to_token[mask])
        if hit.size == 0:
            raise ValueError(f"{label}: selector {selector} matches no residue.")
        tokens.update(int(token) for token in hit)
    return sorted(tokens)


class DistanceConstraintFeatureGenerator(FeatureGeneratorBase):
    """Resolve request-level ``distance_constraint`` specs into a flat ``[N_token, N_token, 5]`` float32 tensor.

    Emits nothing when no ``distance_constraint`` is attached to the request so standard folding
    carries zero extra memory or compute overhead.
    """

    def __call__(self, batch: dict, context: dict) -> dict:
        structure = structure_context(context)
        spec = structure.get("distance_constraint")
        if spec is None:
            return {}
        if not isinstance(spec, Mapping) or set(spec) - {"pair", "site"}:
            raise ValueError("distance_constraint must be an object with the keys pair and/or site.")
        active_keys = {key for key, value in spec.items() if value is not None}
        if not active_keys:
            raise ValueError("distance_constraint must be an object with the keys pair and/or site.")

        atoms, tokens = structure["atoms"], structure["tokens"]
        atom_to_token = np.asarray(atoms.atom_to_token, dtype=np.int64)
        pair_constraints: list[tuple[list[int], list[int], float, float]] = []
        site_constraints: list[tuple[list[int], list[int], float]] = []

        raw_pair = spec.get("pair")
        if raw_pair is not None:
            if isinstance(raw_pair, str | bytes) or not isinstance(raw_pair, Sequence):
                raise ValueError("distance_constraint.pair must be a list.")
            for index, entry in enumerate(raw_pair):
                label = f"distance_constraint.pair[{index}]"
                if not isinstance(entry, Mapping):
                    raise ValueError(f"{label} must be an object.")
                raw_min = entry.get("min_distance")
                min_distance = 0.0 if raw_min is None else _strict_number(raw_min, f"{label}.min_distance")
                max_distance = _strict_number(entry.get("max_distance"), f"{label}.max_distance")
                pair_constraints.append(
                    (
                        _distance_constraint_tokens(atoms, atom_to_token, entry.get("left"), f"{label}.left"),
                        _distance_constraint_tokens(atoms, atom_to_token, entry.get("right"), f"{label}.right"),
                        min_distance,
                        max_distance,
                    )
                )

        raw_site = spec.get("site")
        if raw_site is not None:
            if isinstance(raw_site, str | bytes) or not isinstance(raw_site, Sequence):
                raise ValueError("distance_constraint.site must be a list.")
            for index, entry in enumerate(raw_site):
                label = f"distance_constraint.site[{index}]"
                if not isinstance(entry, Mapping):
                    raise ValueError(f"{label} must be an object.")
                max_distance = _strict_number(entry.get("max_distance"), f"{label}.max_distance")
                site_constraints.append(
                    (
                        _distance_constraint_tokens(atoms, atom_to_token, entry.get("source"), f"{label}.source"),
                        _distance_constraint_tokens(atoms, atom_to_token, entry.get("site"), f"{label}.site"),
                        max_distance,
                    )
                )

        return {
            "distance_constraint": build_distance_constraint_tensor(
                len(tokens),
                pair_constraints=pair_constraints,
                site_constraints=site_constraints,
            )
        }


class MaskedExternalFeatureSanitizer(FeatureGeneratorBase):
    """Sanitize MSA and template identity at unknown polymer positions (``UNK`` / ``N`` / ``DN``)."""

    def __call__(self, batch: dict, context: dict) -> dict:
        structure = structure_context(context)
        masked, unknown_id = masked_polymer_tokens(structure["atoms"], structure["tokens"])
        if not masked.any():
            return {}
        updated = sanitize_masked_external_features(batch, masked, unknown_id)
        for name in _TEMPLATE_SPARSE_KEYS:
            tensor = updated.get(name)
            if isinstance(tensor, torch.Tensor) and tensor.ndim >= 1:
                active = tuple(int(slot) for slot in range(tensor.shape[0]) if bool(tensor[slot].any()))
                record_template_slots(context, name, tensor, active)
        return updated
