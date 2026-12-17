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
"""Optional AtomWorks measurements on Biotite atom arrays.

Interchain contacts use AtomWorks' PLIP model, which protonates the structure with RDKit.
The functions omit unavailable measurements when AtomWorks is absent.
"""

from __future__ import annotations

import importlib.util
import logging

import numpy as np

from bionemo_ir._extras import pipeline_extra
from bionemo_ir.data.schemas.design import numeric_annotation, residue_starts

with pipeline_extra():
    from biotite.structure import AtomArray

_logger = logging.getLogger(__name__)

_PREFIX = "interchain_interactions."
#: Annotation of each interaction type that the structure carries, and the enum values that state a condition.
_HBOND, _PISTACK, _PICATION = "condition_hbond_1_atom", "condition_pistack_1_atom", "condition_pication_1_atom"
_SALT, _HYDROPHOBIC, _METAL = (
    "condition_saltbridge_1_atom",
    "condition_hydrophobic_1_atom",
    "condition_metal-coord_1_atom",
)
_HB_BOTH, _PICATION_BOTH = 3, 3


def atomworks_available() -> bool:
    """Return whether AtomWorks, which the interaction metrics need, can be imported."""
    return importlib.util.find_spec("atomworks") is not None


def _atomworks_array(structure: AtomArray) -> AtomArray:
    """Return the structure as the AtomWorks array the annotator reads: bonds, charges, chain ids and conditions."""
    from atomworks.io.utils.atom_array_plus import as_atom_array_plus

    array = structure.copy()
    count = array.array_length()
    names = set(array.get_annotation_categories())
    if "charge" not in names:
        charges = array.get_annotation("_formal_charge") if "_formal_charge" in names else np.zeros(count, dtype=int)
        array.set_annotation("charge", charges)
    array.set_annotation("chain_iid", np.array([f"{chain}_1" for chain in array.chain_id]))
    array.set_annotation("pn_unit_iid", array.chain_iid)
    array.set_annotation("atomic_number", np.zeros(count, dtype=int))
    return as_atom_array_plus(array)


def _numbers(structure: AtomArray, name: str) -> np.ndarray | None:
    """Read numeric conditions, including text columns from Biotite's CIF extra fields."""
    value = structure.get_annotation(name) if name in structure.get_annotation_categories() else None
    return numeric_annotation(value, missing=0) if value is not None and value.ndim == 1 else None


def _chain_ids(annotated: AtomArray) -> np.ndarray:
    names = annotated.get_annotation_categories()
    return annotated.get_annotation("chain_iid") if "chain_iid" in names else annotated.chain_id


def _pairs(annotated: AtomArray, name: str) -> np.ndarray | None:
    if name not in annotated.get_annotation_2d_categories():
        return None
    return annotated.get_annotation_2d(name).pairs


def _atom_count(annotated: AtomArray, coi: np.ndarray, name: str) -> float | None:
    if name not in annotated.get_annotation_categories():
        return None
    return float((annotated.get_annotation(name)[coi] != 0).sum())


def _pair_count(annotated: AtomArray, coi: np.ndarray, name: str) -> float | None:
    pairs = _pairs(annotated, name)
    if pairs is None:
        return None
    if len(pairs) == 0:
        return 0.0
    return float((np.isin(pairs[:, 0], coi) | np.isin(pairs[:, 1], coi)).sum())


def _residue_keys(annotated: AtomArray) -> list[tuple]:
    """Return each atom's chain, residue number, insertion code and residue name."""
    chains, numbers = _chain_ids(annotated), annotated.res_id
    codes = annotated.ins_code if "ins_code" in annotated.get_annotation_categories() else [""] * len(numbers)
    return list(zip(chains, numbers, codes, annotated.res_name, strict=True))


def _residue_count(annotated: AtomArray, coi: np.ndarray, name: str) -> float | None:
    if name not in annotated.get_annotation_categories():
        return None
    active = coi[annotated.get_annotation(name)[coi] != 0]
    residues = _residue_keys(annotated)
    return float(len({residues[i] for i in active}))


def _residue_pair_count(annotated: AtomArray, coi: np.ndarray, name: str) -> float | None:
    pairs = _pairs(annotated, name)
    if pairs is None:
        return None
    residues = _residue_keys(annotated)
    inside = {residues[i] for i in coi}
    unique: set[tuple] = set()
    for first, second in pairs:
        a, b = residues[first], residues[second]
        if a in inside or b in inside:
            unique.add((min(a, b), max(a, b)))
    return float(len(unique))


def _adherence(conditioned: np.ndarray, reproduced: np.ndarray) -> float | None:
    return float(reproduced[conditioned].mean()) if conditioned.any() else None


def interchain_interaction_metrics(structure: AtomArray, *, chain: str) -> dict[str, float]:
    """Return the ``interchain_interactions.*`` metrics of ``structure``, or nothing without AtomWorks.

    Per interaction type (hydrogen bond, pi-stack, pi-cation, salt bridge, hydrophobic, metal coordination) it reports
    the atoms or residues of the chain of interest in interchain contacts, the pairs those contacts make, and, when
    the structure states a condition of that type, the fraction of the conditioned atoms that made the contact. A
    value that does not exist, such as an adherence with no condition, is left out.

    Args:
        structure: Design with chain identifiers, coordinates and optional interaction conditions.
        chain: Chain identifier for the per-chain counts.
    """
    if not atomworks_available():
        return {}
    from atomworks.ml.transforms.interactions import AnnotateInteractions

    scoring = _atomworks_array(structure)
    # AtomWorks transfers results by chain, number and atom name, ignoring insertion codes.
    # Use consecutive numbers on the private copy and report the original identities below.
    original_ids = scoring.res_id.copy()
    starts = residue_starts(scoring.chain_id, scoring.res_id, scoring.ins_code, scoring.res_name)
    scoring.res_id = np.repeat(np.arange(1, len(starts) + 1), np.diff(np.append(starts, len(original_ids))))
    for name in (
        "condition_coordinate_1_atom",
        "condition_CoordinateGroup_1_atom",
        "condition_InternalCoordinate_1_atom",
    ):
        if name in scoring.get_annotation_categories():
            scoring.del_annotation(name)
    annotator = AnnotateInteractions(inter_chain_only=True, silence_rdkit_warnings=True, hbond_model="plip")
    try:
        annotated = annotator.forward({"atom_array": scoring})["atom_array"]
    except Exception:
        _logger.warning("AnnotateInteractions failed; the interchain interaction metrics are left out", exc_info=True)
        return {}
    annotated.res_id = original_ids
    coi = np.flatnonzero(np.asarray(_chain_ids(annotated)) == f"{chain}_1")
    categories = set(annotated.get_annotation_categories())
    out: dict[str, float | None] = {}

    def role(name: str) -> np.ndarray | None:
        return annotated.get_annotation(name) if name in categories else None

    hbond, hb_role = _numbers(structure, _HBOND), role("interaction_hbond_role")
    if hbond is not None and hb_role is not None and (hbond != 0).any():
        stated = hbond != 0
        both, generated_both = hbond[stated] == _HB_BOTH, hb_role[stated] == _HB_BOTH
        donor, acceptor = (hbond[stated] == 1) | both, (hbond[stated] == 2) | both
        made_donor, made_acceptor = (hb_role[stated] == 1) | generated_both, (hb_role[stated] == 2) | generated_both
        if donor.any():
            out["hbond_donor_conditioning_adherence"] = float((donor & made_donor).sum() / donor.sum())
        if acceptor.any():
            out["hbond_acceptor_conditioning_adherence"] = float((acceptor & made_acceptor).sum() / acceptor.sum())
        if both.any():
            out["hbond_simultaneous_donor_acceptor_conditioning_adherence"] = float(
                (both & generated_both).sum() / both.sum()
            )
    out["hbond_atom_count_coi"] = _atom_count(annotated, coi, "interaction_hbond_role")
    out["hbond_atom_pair_count_coi"] = _pair_count(annotated, coi, "interaction_hbond")

    pistack, is_pistack = _numbers(structure, _PISTACK), role("interaction_pistacking")
    if pistack is not None and is_pistack is not None and (pistack != 0).any():
        out["pistack_conditioning_adherence"] = _adherence(pistack != 0, is_pistack != 0)
    out["pistack_residue_count_coi"] = _residue_count(annotated, coi, "interaction_pistacking")
    out["pistack_residue_pair_count_coi"] = _residue_pair_count(annotated, coi, "interaction_pistacking")

    pication, pi_role = _numbers(structure, _PICATION), role("interaction_pication_role")
    if pication is not None and pi_role is not None and (pication != 0).any():
        stated = pication != 0
        both, generated_both = pication[stated] == _PICATION_BOTH, pi_role[stated] == _PICATION_BOTH
        aromatic, cation = (pication[stated] == 1) | both, (pication[stated] == 2) | both
        made_aromatic, made_cation = (pi_role[stated] == 1) | generated_both, (pi_role[stated] == 2) | generated_both
        if aromatic.any():
            out["pication_aromatic_conditioning_adherence"] = float((aromatic & made_aromatic).sum() / aromatic.sum())
        if cation.any():
            out["pication_cation_conditioning_adherence"] = float((cation & made_cation).sum() / cation.sum())
    out["pication_residue_count_coi"] = _residue_count(annotated, coi, "interaction_pication_role")
    out["pication_residue_pair_count_coi"] = _residue_pair_count(annotated, coi, "interaction_pication")

    salt, charged = _numbers(structure, _SALT), role("interaction_charged_role")
    if salt is not None and charged is not None and (salt != 0).any():
        out["saltbridge_conditioning_adherence"] = _adherence(salt != 0, charged == salt)
    out["saltbridge_residue_count_coi"] = _residue_count(annotated, coi, "interaction_charged_role")
    out["saltbridge_residue_pair_count_coi"] = _residue_pair_count(annotated, coi, "interaction_saltbridge")

    hydrophobic, is_hydrophobic = _numbers(structure, _HYDROPHOBIC), role("interaction_hydrophobic")
    if hydrophobic is not None and is_hydrophobic is not None and (hydrophobic != 0).any():
        out["hydrophobic_conditioning_adherence"] = _adherence(hydrophobic != 0, is_hydrophobic != 0)
    out["hydrophobic_atom_count_coi"] = _atom_count(annotated, coi, "interaction_hydrophobic")
    out["hydrophobic_atom_pair_count_coi"] = _pair_count(annotated, coi, "interaction_hydrophobic")

    metal, metal_role = _numbers(structure, _METAL), role("interaction_metal_role")
    if metal is not None and metal_role is not None and (metal != 0).any():
        out["metal_coord_conditioning_adherence"] = _adherence(metal != 0, metal_role == metal)
    out["metal_coord_atom_count_coi"] = _atom_count(annotated, coi, "interaction_metal_role")
    out["metal_coord_atom_pair_count_coi"] = _pair_count(annotated, coi, "interaction_metal")
    return {f"{_PREFIX}{key}": value for key, value in out.items() if value is not None and np.isfinite(value)}


_RASA = "condition_rasa-binned_1_atom"
#: Bin edges of the relative accessibility the conditioning was trained with: buried below 0.02, exposed above 0.1.
_RASA_EDGES = (0.0, 0.02, float(np.nextafter(0.1, np.inf)))
_RASA_POINTS = 100


def rasa_adherence_metrics(structure: AtomArray) -> dict[str, float]:
    """Return ``rasa_adherence.{buried,intermediate,exposed}_conditioning_adherence``.

    Each is the fraction of the atoms conditioned to that bin whose accessibility, measured on the design with
    the Shrake-Rupley algorithm over the element radii, falls in it. A bin no atom is conditioned to is left out.
    Accepts numbers and numeric strings. Empty strings and CIF missing markers are unconditioned.
    Reports nothing without AtomWorks, without a RASA condition or with a malformed column.

    Args:
        structure: Design with coordinates and per-atom accessibility conditions.
    """
    conditioned = _numbers(structure, _RASA)
    if conditioned is None or not atomworks_available() or not (conditioned > 0).any():
        return {}
    from atomworks.ml.transforms.sasa import calculate_atomwise_rasa

    rasa = calculate_atomwise_rasa(structure, 1.4, "element", _RASA_POINTS)
    rasa = np.rint(np.asarray(rasa, dtype=float) * _RASA_POINTS) / _RASA_POINTS
    bins = np.digitize(rasa, _RASA_EDGES, right=False)
    generated = np.where(np.isnan(rasa), 0, bins)
    out = {}
    for value, name in ((1, "buried"), (2, "intermediate"), (3, "exposed")):
        expected = conditioned == value
        if expected.any():
            out[f"rasa_adherence.{name}_conditioning_adherence"] = float((generated[expected] == value).mean())
    return out


__all__ = ["atomworks_available", "interchain_interaction_metrics", "rasa_adherence_metrics"]
