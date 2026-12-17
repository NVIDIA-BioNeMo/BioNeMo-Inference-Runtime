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
"""Condition annotations and adherence measurements shared by design models."""

from __future__ import annotations

import re

import numpy as np

from bionemo_ir._extras import pipeline_extra
from bionemo_ir.data.parsers.annotated_structure import MASKED
from bionemo_ir.data.schemas.design import AnnotatedStructure, numeric_annotation, residue_starts

with pipeline_extra():
    from biotite.structure import AtomArray


def coordinate_conditioned_mask(structure: AnnotatedStructure, *, absolute_only: bool = False) -> np.ndarray:
    """Return atoms with coordinate conditions, optionally restricted to absolute positions."""
    pinned = np.zeros(structure.n_atoms, dtype=bool)
    coords_cond = numeric_annotation(structure.annotations.get("condition_coordinate_1_atom"), missing=np.nan)
    if coords_cond is not None and coords_cond.shape[0] == structure.n_atoms:
        finite = np.isfinite(coords_cond)
        if coords_cond.ndim == 2:
            finite = finite.any(axis=-1) if absolute_only else finite.all(axis=-1)
        pinned |= finite
    if absolute_only:
        return pinned
    group_cond = numeric_annotation(structure.annotations.get("condition_CoordinateGroup_1_atom"), missing=-1)
    if group_cond is not None and group_cond.shape == (structure.n_atoms,):
        pinned |= group_cond >= 0
    return pinned


def sequence_conditioned_mask(structure: AnnotatedStructure) -> np.ndarray:
    """Boolean mask of atoms whose residue sequence is fixed by annotations."""
    seq_cond = structure.annotations.get("condition_sequence_1_residue")
    if seq_cond is None or seq_cond.shape[0] != structure.n_atoms:
        return np.zeros(structure.n_atoms, dtype=bool)
    values = np.asarray(seq_cond, dtype=str)
    return (values != MASKED) & (values != "") & (values != "?") & (values != ".")


_PROBABILITY_COLUMN = re.compile(r"condition_sequence-probability-(?P<token>.+)_1_residue")


def annotation_view(structure: AnnotatedStructure | AtomArray) -> AnnotatedStructure:
    """Expose the condition columns without reconstructing or modifying the caller's bond graph."""
    if isinstance(structure, AnnotatedStructure):
        return structure
    columns = structure.get_annotation_categories()
    n = structure.array_length()
    return AnnotatedStructure(
        chain_id=structure.chain_id,
        res_id=structure.res_id,
        ins_code=structure.ins_code,
        res_name=structure.res_name,
        atom_name=structure.atom_name,
        element=structure.element,
        coord=structure.coord,
        hetero=structure.hetero,
        occupancy=structure.occupancy if "occupancy" in columns else np.ones(n),
        b_factor=structure.b_factor if "b_factor" in columns else np.full(n, np.nan),
        annotations={name: structure.get_annotation(name) for name in columns if name.startswith("condition_")},
    )


def sequence_metrics(structure: AnnotatedStructure) -> dict[str, float]:
    """Count violations of fixed residues and exact zero or one probability conditions.

    Both comparisons use the first atom of each residue. Omit ratios with no conditions.
    """
    starts = residue_starts(structure.chain_id, structure.res_id, structure.ins_code, structure.res_name)
    generated = np.asarray(structure.res_name, dtype=str)[starts]
    fixed = sequence_conditioned_mask(structure)[starts]
    out = {"sequence_adherence.n_violations": 0.0}
    if fixed.any():
        target = np.asarray(structure.annotations["condition_sequence_1_residue"], dtype=str)[starts][fixed]
        violations = int((target != generated[fixed]).sum())
        out["sequence_adherence.n_violations"] = float(violations)
        out["sequence_adherence.sequence_adherence"] = 1.0 - violations / len(target)

    # Zero forbids the residue type, one requires it and NaN leaves it unconstrained.
    counts = {"zero": [0, 0], "one": [0, 0]}  # conditions, violations
    for name, column in structure.annotations.items():
        match = _PROBABILITY_COLUMN.fullmatch(name)
        if match is None or column.shape != (structure.n_atoms,):
            continue
        probabilities = numeric_annotation(column, missing=np.nan)
        if probabilities is None:
            continue
        values = probabilities[starts]
        matches = generated == match["token"]
        zero, one = values == 0.0, values == 1.0
        counts["zero"][0] += int(zero.sum())
        counts["zero"][1] += int((zero & matches).sum())
        counts["one"][0] += int(one.sum())
        counts["one"][1] += int((one & ~matches).sum())
    for name, (conditions, violations) in counts.items():
        out[f"sequence_probability_adherence.n_{name}_conditions"] = float(conditions)
        out[f"sequence_probability_adherence.n_{name}_violations"] = float(violations)
        if conditions:
            out[f"sequence_probability_adherence.{name}_adherence"] = 1.0 - violations / conditions
    return out


_HOTSPOT, _CENTROID, _CENTROID_PER_ATOM = (
    "condition_hotspot_1_atom",
    "condition_ChainCentroid_1_chain",
    "condition_ChainCentroid_1_atom",
)
#: Distance within which a binder atom obeys a hotspot, in ångströms.
_HOTSPOT_DISTANCE = 4.5


def hotspot_obedience(structure: AnnotatedStructure) -> dict[str, float]:
    """Return the share of hotspot atoms with a binder atom within 4.5 A.

    A hotspot belongs to a target chain. The binder includes every atom outside that chain whose coordinate the
    request does not fix. Reports nothing when the structure states no hotspot.
    """
    stated = numeric_annotation(structure.annotations.get(_HOTSPOT), missing=0)
    if stated is None or stated.ndim != 1:
        return {}
    hotspot = stated != 0
    if not hotspot.any():
        return {}
    chains = np.asarray(structure.chain_id, dtype=str)
    fixed = coordinate_conditioned_mask(structure)
    obeyed = 0
    for chain in np.unique(chains[hotspot]):
        own = chains == chain
        sources = structure.coord[hotspot & own]
        binder = structure.coord[~own & ~fixed]
        if len(binder) == 0 or len(sources) == 0:
            continue
        distances = np.linalg.norm(sources[:, None, :] - binder[None, :, :], axis=-1)
        obeyed += int((np.nan_to_num(distances, nan=np.inf) < _HOTSPOT_DISTANCE).any(axis=1).sum())
    return {"hotspot_obedience.hotspot_obedience": obeyed / int(hotspot.sum())}


def centroid_error(structure: AnnotatedStructure) -> dict[str, float]:
    """Return the mean distance between the centroid of each centroid-conditioned generated chain and its target.

    Chains whose coordinates the request fixes are left out, since they match their own condition. Reports nothing when
    no generated chain states a centroid.
    """
    target = numeric_annotation(
        structure.annotations.get(_CENTROID, structure.annotations.get(_CENTROID_PER_ATOM)), missing=np.nan
    )
    if target is None or target.ndim != 2 or target.shape[1] != 3:
        return {}
    stated = np.isfinite(target).all(axis=1) & ~coordinate_conditioned_mask(structure)
    chains = np.asarray(structure.chain_id, dtype=str)
    distances = []
    for chain in np.unique(chains[stated]):
        own = chains == chain
        centroid = np.nanmean(structure.coord[own], axis=0)
        distances.append(float(np.linalg.norm(centroid - target[own & stated][0])))
    if not distances:
        return {}
    return {"centroid_conditioning_adherence.centroid_conditioning_mae": float(np.mean(distances))}
