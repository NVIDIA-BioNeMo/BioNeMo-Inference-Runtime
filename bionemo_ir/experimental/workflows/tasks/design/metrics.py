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
"""Model-agnostic structural, C-alpha geometry, motif, interaction, and refolding metrics."""

from __future__ import annotations

import io
import itertools
import json
import math
import threading
import weakref
from collections.abc import Mapping, Sequence
from functools import cache
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

import numpy as np

from bionemo_ir._extras import pipeline_extra
from bionemo_ir.data.parsers.annotated_structure import MASKED
from bionemo_ir.data.schemas import MetricsRequest, MetricsResponse, OracleResponse, ProviderStatus
from bionemo_ir.data.schemas.amino_acid_components import (
    STANDARD_AMINO_ACIDS,
    dictionary_component,
    standard_component,
)
from bionemo_ir.data.schemas.design import AnnotatedStructure, numeric_annotation, residue_starts
from bionemo_ir.experimental.workflows.candidates import Candidate
from bionemo_ir.experimental.workflows.providers import MetricsProvider, register_metrics_provider
from bionemo_ir.experimental.workflows.tasks.design import condition_metrics

with pipeline_extra():
    from biotite.structure import (
        AtomArray,
        BondList,
        BondType,
        CellList,
        annotate_sse,
        connect_via_distances,
        connect_via_residue_names,
        filter_amino_acids,
        rmsd,
        superimpose,
    )
    from biotite.structure.io import pdb, pdbx
    from scipy.spatial import cKDTree
    from scipy.spatial.distance import cdist

_CHNO = frozenset({"C", "H", "N", "O"})
_CHNOPS = frozenset({"C", "H", "N", "O", "P", "S"})
_BACKBONE_ATOMS = frozenset({"N", "CA", "C", "O"})
_BOND_THRESHOLD_CHNO = 1.8
_BOND_THRESHOLD_CHNOPS = 2.4
_BOND_THRESHOLD_OTHER = 3.6
_CA_BOND_MIN = 3.5
_CA_BOND_MAX = 4.1
_CA_CLASH_THRESHOLD = 3.0

_STANDARD_AA_SET = frozenset(STANDARD_AMINO_ACIDS)
_STANDARD_RNA = frozenset({"A", "C", "G", "U"})
_STANDARD_DNA = frozenset({"DA", "DC", "DG", "DT"})
_ALL_STANDARD_RESIDUES = _STANDARD_AA_SET | _STANDARD_RNA | _STANDARD_DNA
_METAL_ELEMENTS = frozenset(
    {
        "LI",
        "BE",
        "NA",
        "MG",
        "AL",
        "K",
        "CA",
        "SC",
        "TI",
        "V",
        "CR",
        "MN",
        "FE",
        "CO",
        "NI",
        "CU",
        "ZN",
        "GA",
        "RB",
        "SR",
        "Y",
        "ZR",
        "NB",
        "MO",
        "RU",
        "RH",
        "PD",
        "AG",
        "CD",
        "IN",
        "SN",
        "CS",
        "BA",
        "LA",
        "CE",
        "PR",
        "ND",
        "SM",
        "EU",
        "GD",
        "TB",
        "DY",
        "HO",
        "ER",
        "TM",
        "YB",
        "LU",
        "HF",
        "TA",
        "W",
        "RE",
        "OS",
        "IR",
        "PT",
        "AU",
        "HG",
        "TL",
        "PB",
        "BI",
        "U",
    }
)
_DONOR_ATOMS_AA: frozenset[tuple[str, str]] = frozenset(
    {
        ("*", "N"),
        ("SER", "OG"),
        ("THR", "OG1"),
        ("TYR", "OH"),
        ("ASN", "ND2"),
        ("GLN", "NE2"),
        ("LYS", "NZ"),
        ("ARG", "NH1"),
        ("ARG", "NH2"),
        ("ARG", "NE"),
        ("HIS", "ND1"),
        ("HIS", "NE2"),
        ("TRP", "NE1"),
        ("CYS", "SG"),
    }
)
_ACCEPTOR_ATOMS_AA: frozenset[tuple[str, str]] = frozenset(
    {
        ("*", "O"),
        ("*", "OXT"),
        ("SER", "OG"),
        ("THR", "OG1"),
        ("TYR", "OH"),
        ("ASN", "OD1"),
        ("GLN", "OE1"),
        ("ASP", "OD1"),
        ("ASP", "OD2"),
        ("GLU", "OE1"),
        ("GLU", "OE2"),
        ("HIS", "ND1"),
        ("HIS", "NE2"),
        ("MET", "SD"),
    }
)
_POSITIVE_CHARGED_AA: frozenset[tuple[str, str]] = frozenset(
    {
        ("ARG", "CZ"),
        ("ARG", "NH1"),
        ("ARG", "NH2"),
        ("ARG", "NE"),
        ("LYS", "NZ"),
        ("HIS", "CE1"),
        ("HIS", "ND1"),
        ("HIS", "NE2"),
    }
)
_NEGATIVE_CHARGED_AA: frozenset[tuple[str, str]] = frozenset(
    {
        ("ASP", "CG"),
        ("ASP", "OD1"),
        ("ASP", "OD2"),
        ("GLU", "CD"),
        ("GLU", "OE1"),
        ("GLU", "OE2"),
    }
)
_SP2_NH2_DONORS: frozenset[tuple[str, str]] = frozenset(
    {
        ("ASN", "ND2"),
        ("GLN", "NE2"),
        ("ARG", "NH1"),
        ("ARG", "NH2"),
        ("A", "N6"),
        ("DA", "N6"),
        ("G", "N2"),
        ("DG", "N2"),
        ("C", "N4"),
        ("DC", "N4"),
    }
)


def _build_na_interaction_tables() -> tuple[
    frozenset[tuple[str, str]], frozenset[tuple[str, str]], frozenset[tuple[str, str]]
]:
    donor: set[tuple[str, str]] = set(_DONOR_ATOMS_AA)
    acceptor: set[tuple[str, str]] = set(_ACCEPTOR_ATOMS_AA)
    negative: set[tuple[str, str]] = set(_NEGATIVE_CHARGED_AA)
    base_acceptors = {
        "A": ("N1", "N3", "N7"),
        "G": ("N3", "N7", "O6"),
        "C": ("N3", "O2"),
        "T": ("O2", "O4"),
        "U": ("O2", "O4"),
    }
    base_donors = {
        "A": ("N6",),
        "G": ("N1", "N2"),
        "C": ("N4",),
        "T": ("N3",),
        "U": ("N3",),
    }
    for na_res in (*_STANDARD_DNA, *_STANDARD_RNA):
        base = na_res.removeprefix("D")
        acceptor.update((na_res, atom) for atom in base_acceptors[base])
        acceptor.update((na_res, atom) for atom in ("OP1", "OP2", "O3'", "O5'", "O4'", "O2'"))
        negative.update(((na_res, "OP1"), (na_res, "OP2")))
        donor.update((na_res, atom) for atom in base_donors[base])
        if na_res in _STANDARD_RNA:
            donor.add((na_res, "O2'"))
    return frozenset(donor), frozenset(acceptor), frozenset(negative)


_DONOR_ATOMS, _ACCEPTOR_ATOMS, _NEGATIVE_CHARGED = _build_na_interaction_tables()
_CONTACT_DIST_MAX = 4.5
_HBOND_DIST_MIN = 0.5
_HBOND_DIST_MAX = 4.1
_HBOND_DON_ANGLE_MIN = 100.0
_HYDROPHOBIC_DIST_MAX = 4.0
_SALTBRIDGE_DIST_MAX = 5.5
_DONOR_H_LENGTH: Mapping[str, float] = {"O": 0.98, "S": 1.34}
_BOND_ORDER_MAP: Mapping[int, float] = {
    int(BondType.DOUBLE): 2.0,
    int(BondType.TRIPLE): 3.0,
    int(BondType.AROMATIC_SINGLE): 1.5,
    int(BondType.AROMATIC_DOUBLE): 1.5,
}
_ZERO_INTERCHAIN_METRICS: Mapping[str, float] = {
    "interchain_contact_count": 0.0,
    "interchain_hbond_count": 0.0,
    "interchain_hydrophobic_count": 0.0,
    "hbond_atom_count_coi": 0.0,
    "hbond_atom_pair_count_coi": 0.0,
    "hydrophobic_atom_count_coi": 0.0,
    "hydrophobic_atom_pair_count_coi": 0.0,
}


def _has_multiple_chains(chain_id: np.ndarray) -> bool:
    return len(chain_id) >= 2 and not bool((chain_id == chain_id[0]).all())


def _superimpose_transform(fixed: np.ndarray, mobile: np.ndarray) -> Any:
    """Return the Kabsch transformation aligning ``mobile`` onto ``fixed`` across biotite 1.x and 2.x."""
    result = superimpose(fixed, mobile)
    return result[1] if isinstance(result, tuple) else result


def _superimposed(fixed: np.ndarray, mobile: np.ndarray) -> np.ndarray:
    """``mobile`` rotated and translated onto ``fixed``.

    ``biotite.structure.superimpose`` returns ``(fitted, transformation)``
    before biotite 2, and the transformation alone from 2.0 on, leaving the
    caller to apply it. This project accepts ``biotite>=1.6.0,<3``, so both
    shapes reach here.
    """
    result = superimpose(fixed, mobile)
    if isinstance(result, tuple):
        return result[0]
    return result.apply(mobile)


def _atom_array_residue_starts(array: AtomArray) -> np.ndarray:
    return residue_starts(array.chain_id, array.res_id, array.ins_code, array.res_name)


def _bond_type_code(order: str, aromatic: bool) -> int:
    key = order.strip().upper()
    if aromatic:
        if key in ("DOUB", "DOUBLE", "2"):
            return int(BondType.AROMATIC_DOUBLE)
        return int(BondType.AROMATIC_SINGLE)
    if key in ("DOUB", "DOUBLE", "2"):
        return int(BondType.DOUBLE)
    if key in ("TRIP", "TRIPLE", "3"):
        return int(BondType.TRIPLE)
    if key in ("AROM", "AROMATIC"):
        return int(BondType.AROMATIC_SINGLE)
    return int(BondType.SINGLE)


def _cif_component_bonds(structure: AnnotatedStructure) -> dict[str, list[tuple[str, str, int]]]:
    """Read per-component intra-residue bonds from ``chem_comp_bond`` when present."""
    category = structure.categories.get("chem_comp_bond")
    if not category:
        return {}
    comp_ids = category.get("comp_id")
    atom_1 = category.get("atom_id_1")
    atom_2 = category.get("atom_id_2")
    if comp_ids is None or atom_1 is None or atom_2 is None:
        return {}
    orders = category.get("value_order")
    aromatics = category.get("pdbx_aromatic_flag")
    grouped: dict[str, list[tuple[str, str, int]]] = {}
    for idx in range(len(comp_ids)):
        comp = str(comp_ids[idx])
        order = str(orders[idx]) if orders is not None else "SING"
        arom = str(aromatics[idx]).strip().upper() == "Y" if aromatics is not None else False
        grouped.setdefault(comp, []).append((str(atom_1[idx]), str(atom_2[idx]), _bond_type_code(order, arom)))
    return grouped


def _struct_conn_bonds(
    structure: AnnotatedStructure,
    atom_lookup: Mapping[tuple[str, str, str], int],
    single_residue_lookup: Mapping[tuple[str, str], int],
) -> list[tuple[int, int, int]]:
    """Resolve covalent ``struct_conn`` links to atom index pairs."""
    category = structure.categories.get("struct_conn")
    if not category:
        return []
    required = (
        "conn_type_id",
        "ptnr1_label_asym_id",
        "ptnr1_label_seq_id",
        "ptnr1_label_atom_id",
        "ptnr2_label_asym_id",
        "ptnr2_label_seq_id",
        "ptnr2_label_atom_id",
    )
    if any(col not in category for col in required):
        return []
    auth_seq_1 = category.get("ptnr1_auth_seq_id")
    auth_seq_2 = category.get("ptnr2_auth_seq_id")

    def resolve(asym: str, label_seq: str, auth_seq: str | None, atom: str) -> int | None:
        if label_seq not in (".", "?", ""):
            hit = atom_lookup.get((asym, label_seq, atom))
            if hit is not None:
                return hit
        if auth_seq is not None and auth_seq not in (".", "?", ""):
            hit = atom_lookup.get((asym, auth_seq, atom))
            if hit is not None:
                return hit
        return single_residue_lookup.get((asym, atom))

    out: list[tuple[int, int, int]] = []
    n_rows = len(category["conn_type_id"])
    for idx in range(n_rows):
        kind = str(category["conn_type_id"][idx]).strip().lower()
        if kind not in ("covale", "disulf"):
            continue
        first = resolve(
            str(category["ptnr1_label_asym_id"][idx]),
            str(category["ptnr1_label_seq_id"][idx]),
            str(auth_seq_1[idx]) if auth_seq_1 is not None else None,
            str(category["ptnr1_label_atom_id"][idx]),
        )
        second = resolve(
            str(category["ptnr2_label_asym_id"][idx]),
            str(category["ptnr2_label_seq_id"][idx]),
            str(auth_seq_2[idx]) if auth_seq_2 is not None else None,
            str(category["ptnr2_label_atom_id"][idx]),
        )
        if first is not None and second is not None and first != second:
            a1, a2 = (first, second) if first < second else (second, first)
            out.append((a1, a2, int(BondType.SINGLE)))
    return out


@cache
def _component_bond_specs(res_name: str) -> tuple[tuple[str, str, int], ...]:
    """Return cached ``(atom_1, atom_2, bond_type)`` tuples for a standard or CCD residue."""
    component = standard_component(res_name) if res_name in _STANDARD_AA_SET else dictionary_component(res_name)
    if component is None:
        return ()
    return tuple((bond.atom_1, bond.atom_2, _bond_type_code(bond.order, bond.aromatic)) for bond in component.bonds)


def _infer_distance_bonds(sub: AtomArray, *, offset: int = 0) -> np.ndarray:
    """Infer distance-based bonds over finite atoms of ``sub``, returning ``[K, 3]`` uint32 rows."""
    finite = np.isfinite(sub.coord).all(axis=-1)
    if int(finite.sum()) < 2:
        return np.empty((0, 3), dtype=np.uint32)
    finite_idx = np.flatnonzero(finite) + offset
    inferred = connect_via_distances(sub[finite]).as_array()
    if len(inferred) == 0:
        return np.empty((0, 3), dtype=np.uint32)
    return np.column_stack([finite_idx[inferred[:, 0]], finite_idx[inferred[:, 1]], inferred[:, 2]]).astype(np.uint32)


def _protein_annotation(name: str, values: np.ndarray) -> np.ndarray:
    """Read a protein flag, an mmCIF polymer type, or the corresponding AtomWorks ChainType."""
    if name == "is_protein":
        if values.dtype.kind == "b":
            return values
        return np.isin(np.char.lower(values.astype(str)), ("true", "1"))
    # AtomWorks enumerates cyclic pseudo-peptide, D-polypeptide and L-polypeptide as 0, 5 and 6.
    return np.isin(values.astype(str), ("cyclic-pseudo-peptide", "polypeptide(D)", "polypeptide(L)", "0", "5", "6"))


def to_atom_array(structure: AnnotatedStructure, *, include_bonds: bool = True) -> AtomArray:
    """Convert an :class:`AnnotatedStructure` to a Biotite ``AtomArray``, optionally with covalent bonds."""
    n_atoms = structure.n_atoms
    array = AtomArray(n_atoms)
    array.chain_id = np.asarray(structure.chain_id, dtype=str)
    array.res_id = np.asarray(structure.res_id, dtype=np.int64)
    array.ins_code = np.asarray(structure.ins_code, dtype=str)
    array.res_name = np.asarray(structure.res_name, dtype=str)
    array.atom_name = np.asarray(structure.atom_name, dtype=str)
    array.element = np.asarray(structure.element, dtype=str)
    array.coord = np.asarray(structure.coord, dtype=np.float32)
    array.hetero = np.asarray(structure.hetero, dtype=bool)
    array.set_annotation("_is_crd_conditioned", condition_metrics.coordinate_conditioned_mask(structure))
    array.set_annotation(
        "_is_absolute_crd_conditioned", condition_metrics.coordinate_conditioned_mask(structure, absolute_only=True)
    )
    for name in ("is_protein", "chain_type"):
        if name in structure.annotations:
            array.set_annotation("is_protein", _protein_annotation(name, structure.annotations[name]))
            break
    array.set_annotation("_is_seq_conditioned", condition_metrics.sequence_conditioned_mask(structure))
    array.set_annotation("_formal_charge", structure.formal_charges())
    if not include_bonds:
        return array

    starts = _atom_array_residue_starts(array)
    stops = np.append(starts[1:], n_atoms)
    atom_names = array.atom_name.tolist()
    res_names = array.res_name.tolist()
    chain_ids = array.chain_id.tolist()
    res_ids = array.res_id.tolist()
    cif_bonds = _cif_component_bonds(structure)
    has_struct_conn = bool(structure.categories.get("struct_conn"))
    bond_map: dict[tuple[int, int], int] = {}
    atom_lookup: dict[tuple[str, str, str], int] = {}
    chain_residue_counts: dict[str, int] = {}
    chain_atoms: dict[str, dict[str, int]] = {}

    def add_bond(first: int, second: int, bond_type: int) -> None:
        if first == second:
            return
        pair = (first, second) if first < second else (second, first)
        prev = bond_map.get(pair)
        if prev is None or bond_type > prev:
            bond_map[pair] = bond_type

    prev_map: dict[str, int] | None = None
    prev_chain: str | None = None
    prev_res_id: int | None = None
    for start, stop in zip(starts.tolist(), stops.tolist(), strict=True):
        atom_map = {atom_names[idx]: idx for idx in range(start, stop)}
        res_name = res_names[start]
        chain = chain_ids[start]
        res_id = res_ids[start]
        if has_struct_conn:
            res_id_str = str(res_id)
            chain_residue_counts[chain] = chain_residue_counts.get(chain, 0) + 1
            if chain_residue_counts[chain] == 1:
                chain_atoms[chain] = atom_map
            for name, idx in atom_map.items():
                atom_lookup[(chain, res_id_str, name)] = idx

        specs = (
            cif_bonds[res_name]
            if res_name not in _STANDARD_AA_SET and res_name in cif_bonds
            else _component_bond_specs(res_name)
        )
        added_intra = False
        for a1_name, a2_name, btype in specs:
            if a1_name in atom_map and a2_name in atom_map:
                add_bond(atom_map[a1_name], atom_map[a2_name], btype)
                added_intra = True

        if not added_intra and stop - start > 1:
            for a1, a2, btype in _infer_distance_bonds(array[start:stop], offset=start).tolist():
                add_bond(a1, a2, btype)

        if prev_map is not None and prev_chain == chain and prev_res_id is not None and res_id == prev_res_id + 1:
            if "C" in prev_map and "N" in atom_map:
                add_bond(prev_map["C"], atom_map["N"], int(BondType.SINGLE))
            if "O3'" in prev_map and "P" in atom_map:
                add_bond(prev_map["O3'"], atom_map["P"], int(BondType.SINGLE))
        prev_map = atom_map
        prev_chain = chain
        prev_res_id = res_id

    if has_struct_conn:
        single_residue_lookup = {
            (chain, name): idx
            for chain, count in chain_residue_counts.items()
            if count == 1
            for name, idx in chain_atoms[chain].items()
        }
        for a1, a2, btype in _struct_conn_bonds(structure, atom_lookup, single_residue_lookup):
            add_bond(a1, a2, btype)

    bond_rows = [(a1, a2, btype) for (a1, a2), btype in sorted(bond_map.items())]
    array.bonds = BondList(n_atoms, np.asarray(bond_rows, dtype=np.uint32) if bond_rows else None)
    return array


def _as_atom_array(structure: AnnotatedStructure | AtomArray, *, include_bonds: bool = True) -> AtomArray:
    return structure if isinstance(structure, AtomArray) else to_atom_array(structure, include_bonds=include_bonds)


def compute_ca_geometry_metrics(
    structure: AnnotatedStructure | AtomArray | np.ndarray,
    *,
    chain_id: np.ndarray | None = None,
    res_id: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute C-alpha bond spacing, radius of gyration, and non-adjacent clash metrics.

    Accepts an :class:`AnnotatedStructure`, a Biotite :class:`AtomArray`, or raw ``[N, 3]`` C-alpha
    coordinates in ångströms.
    """
    if isinstance(structure, np.ndarray):
        coords = np.asarray(structure, dtype=np.float64)
        if coords.ndim != 2 or coords.shape[1] != 3:
            raise ValueError(f"C-alpha coordinates must have shape [N, 3], got {tuple(coords.shape)}")
        n_ca = len(coords)
        chains = np.full(n_ca, "A", dtype=str) if chain_id is None else np.asarray(chain_id, dtype=str)
        res_ids = np.arange(1, n_ca + 1, dtype=np.int64) if res_id is None else np.asarray(res_id, dtype=np.int64)
    else:
        ca_mask = np.asarray(structure.atom_name == "CA", dtype=bool)
        if np.any(np.asarray(structure.hetero, dtype=bool)):
            ca_mask &= ~np.asarray(structure.hetero, dtype=bool)
        coords = np.asarray(structure.coord[ca_mask], dtype=np.float64)
        res_ids = np.asarray(structure.res_id[ca_mask], dtype=np.int64)
        chains = np.asarray(structure.chain_id[ca_mask], dtype=str)
        n_ca = len(coords)

    finite = np.isfinite(coords).all(axis=-1) if n_ca else np.zeros(0, dtype=bool)
    coords = coords[finite]
    res_ids = res_ids[finite]
    chains = chains[finite]
    n_valid = len(coords)
    if n_valid == 0:
        return {"ca_count": float(n_ca)}

    metrics: dict[str, float] = {"ca_count": float(n_valid)}
    centered = coords - coords.mean(axis=0, keepdims=True)
    metrics["ca_rg"] = float(np.sqrt(np.mean(np.sum(centered**2, axis=-1))))

    adjacent = (chains[1:] == chains[:-1]) & (res_ids[1:] == res_ids[:-1] + 1)
    if adjacent.any():
        dists = np.linalg.norm(coords[1:] - coords[:-1], axis=-1)[adjacent]
        metrics["ca_bond_length_mean"] = float(np.mean(dists))
        metrics["ca_bond_length_std"] = float(np.std(dists))
        metrics["ca_bond_length_min"] = float(np.min(dists))
        metrics["ca_bond_length_max"] = float(np.max(dists))
        outliers = (dists < _CA_BOND_MIN) | (dists > _CA_BOND_MAX)
        metrics["ca_bond_outlier_frac"] = float(np.mean(outliers))

    if n_valid >= 3:
        pair_dists = cdist(coords, coords)
        same_chain = chains[:, None] == chains[None, :]
        seq_sep = np.abs(res_ids[:, None] - res_ids[None, :])
        non_adjacent = (~same_chain) | (seq_sep > 1)
        np.fill_diagonal(non_adjacent, False)
        clashing_per_ca = np.any((pair_dists < _CA_CLASH_THRESHOLD) & non_adjacent, axis=1)
        metrics["ca_clash_frac"] = float(np.mean(clashing_per_ca))
        valid_dists = pair_dists[non_adjacent]
        if valid_dists.size > 0:
            metrics["ca_min_nonneighbor_dist"] = float(np.min(valid_dists))
    return metrics


def _bond_length_metrics(atom_array: AtomArray) -> dict[str, float]:
    if atom_array.bonds is None:
        return {}
    bonds = atom_array.bonds.as_array()
    if len(bonds) == 0:
        return {}
    a1, a2 = bonds[:, 0], bonds[:, 1]
    coords = atom_array.coord
    dists = np.linalg.norm(coords[a1] - coords[a2], axis=1)
    has_nan = np.any(np.isnan(coords[a1]), axis=1) | np.any(np.isnan(coords[a2]), axis=1)
    elems1 = atom_array.element[a1]
    elems2 = atom_array.element[a2]
    thresholds = np.full(len(bonds), _BOND_THRESHOLD_OTHER, dtype=np.float64)
    in_chnops = np.array(
        [(str(e1) in _CHNOPS and str(e2) in _CHNOPS) for e1, e2 in zip(elems1, elems2, strict=True)], dtype=bool
    )
    in_chno = np.array(
        [(str(e1) in _CHNO and str(e2) in _CHNO) for e1, e2 in zip(elems1, elems2, strict=True)], dtype=bool
    )
    thresholds[in_chnops] = _BOND_THRESHOLD_CHNOPS
    thresholds[in_chno] = _BOND_THRESHOLD_CHNO
    bad = (dists > thresholds) & ~has_nan

    same_chain = atom_array.chain_id[a1] == atom_array.chain_id[a2]
    same_res = (
        same_chain
        & (atom_array.res_id[a1] == atom_array.res_id[a2])
        & (atom_array.ins_code[a1] == atom_array.ins_code[a2])
        & (atom_array.res_name[a1] == atom_array.res_name[a2])
    )
    between_within = ~same_res & same_chain
    between_chain = ~same_chain

    out = {"bond_length.frac_unreasonable": float(np.mean(bad))}
    if same_res.any():
        out["bond_length.frac_unreasonable.within_residue"] = float(np.mean(bad[same_res]))
    if between_within.any():
        out["bond_length.frac_unreasonable.between_residue.within_chain"] = float(np.mean(bad[between_within]))
    if between_chain.any():
        out["bond_length.frac_unreasonable.between_chain"] = float(np.mean(bad[between_chain]))
    return out


def _clash_metrics(atom_array: AtomArray, threshold: float = 1.5) -> dict[str, float]:
    n_total = atom_array.array_length()
    if n_total == 0:
        return {}
    finite_mask = np.isfinite(atom_array.coord).all(axis=-1)
    if not finite_mask.all():
        atom_array = atom_array[finite_mask]
    n_atoms = atom_array.array_length()
    if n_atoms < 2:
        return {}

    bonded_keys = np.empty(0, dtype=np.intp)
    if atom_array.bonds is not None:
        bonds = atom_array.bonds.as_array()
        if len(bonds) > 0:
            b1 = np.minimum(bonds[:, 0], bonds[:, 1]).astype(np.intp)
            b2 = np.maximum(bonds[:, 0], bonds[:, 1]).astype(np.intp)
            bonded_keys = b1 * n_atoms + b2

    neighbors = CellList(atom_array, cell_size=threshold).get_atoms(atom_array.coord, radius=threshold)
    n, max_k = neighbors.shape
    i_rep = np.repeat(np.arange(n), max_k)
    j_flat = neighbors.ravel()
    valid = (j_flat >= 0) & (i_rep < j_flat)
    i_idx, j_idx = i_rep[valid], j_flat[valid]

    # Only two absolute positions fix a pair's separation. An internal group can move relative to another.
    columns = atom_array.get_annotation_categories()
    if "_is_absolute_crd_conditioned" in columns:
        is_crd = atom_array.get_annotation("_is_absolute_crd_conditioned")
    elif "condition_coordinate_1_atom" in columns:
        is_crd = condition_metrics.coordinate_conditioned_mask(
            condition_metrics.annotation_view(atom_array), absolute_only=True
        )
    elif "_is_crd_conditioned" in columns:
        is_crd = atom_array.get_annotation("_is_crd_conditioned")
    else:
        is_crd = np.zeros(n_atoms, dtype=bool)
    keep = ~np.isin(i_idx * n_atoms + j_idx, bonded_keys) & ~(is_crd[i_idx] & is_crd[j_idx])
    i_idx, j_idx = i_idx[keep], j_idx[keep]
    pair_dists = (
        np.linalg.norm(atom_array.coord[i_idx] - atom_array.coord[j_idx], axis=-1) if len(i_idx) else np.empty(0)
    )
    is_poly_i = ~atom_array.hetero[i_idx]
    is_poly_j = ~atom_array.hetero[j_idx]
    both_poly = is_poly_i & is_poly_j
    both_ligand = ~is_poly_i & ~is_poly_j
    same_chain = atom_array.chain_id[i_idx] == atom_array.chain_id[j_idx]
    same_res = (
        same_chain
        & (atom_array.res_id[i_idx] == atom_array.res_id[j_idx])
        & (atom_array.ins_code[i_idx] == atom_array.ins_code[j_idx])
        & (atom_array.res_name[i_idx] == atom_array.res_name[j_idx])
    )

    def _frac(mask: np.ndarray) -> float:
        min_d = np.full(n_atoms, np.inf)
        if mask.any():
            np.minimum.at(min_d, i_idx[mask], pair_dists[mask])
            np.minimum.at(min_d, j_idx[mask], pair_dists[mask])
        return float((min_d < threshold).sum()) / n_atoms

    key = f"{threshold:.1f}".replace(".", "p") + "A"
    out = {
        f"frac_atoms_clashing_{key}": _frac(np.ones(len(i_idx), dtype=bool)),
        f"frac_atoms_clashing_intra_residue_polymer_{key}": _frac(same_res & both_poly),
        f"frac_atoms_clashing_inter_residue_polymer_polymer_{key}": _frac(~same_res & both_poly),
        f"frac_atoms_clashing_intra_residue_ligand_{key}": _frac(same_res & both_ligand),
        f"frac_atoms_clashing_inter_residue_polymer_ligand_{key}": _frac(~same_res & (is_poly_i ^ is_poly_j)),
        f"frac_atoms_clashing_inter_residue_ligand_ligand_{key}": _frac(~same_res & both_ligand),
    }
    if _has_multiple_chains(atom_array.chain_id):
        out[f"frac_atoms_clashing_inter_chain_{key}"] = _frac(~same_chain)
    return out


def _angle_deg(v1: np.ndarray, v2: np.ndarray) -> float:
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-8 or n2 < 1e-8:
        return 0.0
    cos_val = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_val)))


def _chain_of_interest(atom_array: AtomArray) -> str:
    """Identify the primary designed chain using upstream's COI heuristic."""
    chain_ids = np.asarray(atom_array.chain_id, dtype=str)
    unique_chains = sorted(set(chain_ids.tolist()))
    if len(unique_chains) == 1:
        return unique_chains[0]
    protein_chains = [
        cid
        for cid in unique_chains
        if np.all(
            (~atom_array.hetero[chain_ids == cid])
            & np.isin(np.asarray(atom_array.res_name[chain_ids == cid], dtype=str), list(_STANDARD_AA_SET))
        )
    ]
    candidates = protein_chains if protein_chains else unique_chains
    if len(candidates) == 1:
        return candidates[0]
    cats = set(atom_array.get_annotation_categories())
    annotated = None
    for annotation, sources, derive in (
        ("_is_seq_conditioned", ("condition_sequence_1_residue",), condition_metrics.sequence_conditioned_mask),
        (
            "_is_crd_conditioned",
            ("condition_coordinate_1_atom", "condition_CoordinateGroup_1_atom"),
            condition_metrics.coordinate_conditioned_mask,
        ),
    ):
        if annotation in cats:
            cond = np.asarray(atom_array.get_annotation(annotation), dtype=bool)
        elif not cats.isdisjoint(sources):
            # Native arrays can expose only the public conditions. Leave their annotations and bonds intact.
            if annotated is None:
                annotated = condition_metrics.annotation_view(atom_array)
            cond = derive(annotated)
        else:
            continue
        frac = {cid: float(cond[chain_ids == cid].mean()) for cid in candidates}
        lowest = min(frac.values())
        candidates = [cid for cid in candidates if frac[cid] == lowest]
        if len(candidates) == 1:
            return candidates[0]
    return candidates[0]


def _ensure_bonds(atom_array: AtomArray) -> BondList:
    """Return existing bonds on ``atom_array`` or infer them for externally constructed arrays."""
    if atom_array.bonds is not None and len(atom_array.bonds.as_array()) > 0:
        return atom_array.bonds
    try:
        bonds = connect_via_residue_names(atom_array)
        if len(bonds.as_array()) > 0:
            return bonds
    except (KeyError, ValueError):
        # Biotite raises KeyError/ValueError on unknown residues or malformed annotations; fall back to distance bonds.
        pass
    inferred = _infer_distance_bonds(atom_array)
    return BondList(atom_array.array_length(), inferred if len(inferred) > 0 else None)


def _ideal_donor_h_geometry(
    d_idx: int,
    res_name: str,
    atom_name: str,
    element: str,
    coords: np.ndarray,
    adj: dict[int, list[int]],
    elements: np.ndarray,
    bond_orders: dict[tuple[int, int], float],
    formal_charge: int,
) -> tuple[Literal["fixed", "cone", "isotropic"], list[np.ndarray], int]:
    """Return ``(mode, fixed_h_coords_or_axis, max_hbonds)`` for a heavy-atom H-bond donor.

    Modes:
        ``"fixed"``: explicit or planar-sp2 H coordinates; each H donates at most one H-bond.
        ``"cone"``: rotatable tetrahedral donor around ``base -> donor`` axis; ``fixed_h_coords_or_axis``
            holds ``[base_coord]``.
        ``"isotropic"``: isolated heavy atom (no heavy neighbor).
    """
    explicit_h = [p for p in adj.get(d_idx, []) if elements[p] == "H"]
    if explicit_h:
        return "fixed", [coords[h] for h in explicit_h], len(explicit_h)

    heavy_nbrs = [p for p in adj.get(d_idx, []) if elements[p] != "H"]
    d_coord = coords[d_idx]
    h_len = _DONOR_H_LENGTH.get(element, 1.01)

    if len(heavy_nbrs) == 0:
        return "isotropic", [], 2

    if len(heavy_nbrs) == 2:
        # Trigonal planar NH (backbone amide N, TRP NE1, HIS ND1/NE2, ARG NE, G N1, U/DT N3, ring NH).
        if element == "O":
            return "fixed", [], 0
        v1 = coords[heavy_nbrs[0]] - d_coord
        v2 = coords[heavy_nbrs[1]] - d_coord
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if n1 < 1e-6 or n2 < 1e-6:
            return "isotropic", [], 1
        bisec = -(v1 / n1 + v2 / n2)
        bnorm = float(np.linalg.norm(bisec))
        if bnorm < 1e-6:
            return "isotropic", [], 1
        return "fixed", [d_coord + h_len * (bisec / bnorm)], 1

    if len(heavy_nbrs) >= 3:
        # PRO N (bonded to prev C, CA, CD), tertiary/quaternary amines: no H unless charged sp3 N+H.
        if element == "N" and formal_charge > 0 and len(heavy_nbrs) == 3:
            vecs = []
            for p in heavy_nbrs:
                v = coords[p] - d_coord
                vn = float(np.linalg.norm(v))
                if vn > 1e-6:
                    vecs.append(v / vn)
            if len(vecs) == 3:
                out_dir = -(vecs[0] + vecs[1] + vecs[2])
                onorm = float(np.linalg.norm(out_dir))
                if onorm > 1e-6:
                    return "fixed", [d_coord + h_len * (out_dir / onorm)], 1
        return "fixed", [], 0

    # Single heavy neighbor n1.
    n1_idx = heavy_nbrs[0]
    n1_coord = coords[n1_idx]
    n1_heavy = [p for p in adj.get(n1_idx, []) if p != d_idx and elements[p] != "H"]
    is_sp2_nh2 = (res_name, atom_name) in _SP2_NH2_DONORS
    if not is_sp2_nh2 and element == "N" and res_name not in _ALL_STANDARD_RESIDUES:
        # Check if attached to an sp2 carbon (double/aromatic bond on n1).
        has_pi = any(bond_orders.get((min(n1_idx, p), max(n1_idx, p)), 1.0) >= 1.5 for p in n1_heavy)
        is_sp2_nh2 = has_pi and bool(n1_heavy)

    if is_sp2_nh2:
        axis = n1_coord - d_coord
        anorm = float(np.linalg.norm(axis))
        if anorm > 1e-6 and n1_heavy:
            u = axis / anorm
            ref = coords[n1_heavy[0]] - n1_coord
            perp = ref - float(np.dot(ref, u)) * u
            pnorm = float(np.linalg.norm(perp))
            if pnorm > 1e-6:
                v = perp / pnorm
                cos120, sin120 = -0.5, math.sqrt(3.0) / 2.0
                h1 = d_coord + h_len * (cos120 * u + sin120 * v)
                h2 = d_coord + h_len * (cos120 * u - sin120 * v)
                return "fixed", [h1, h2], 2
        return "cone", [n1_coord], 2

    if element in ("O", "S"):
        max_h = 1
    elif (res_name, atom_name) == ("LYS", "NZ") or (atom_name == "N" and res_name in _STANDARD_AA_SET):
        max_h = 3
    else:
        bond_sum = bond_orders.get((min(d_idx, n1_idx), max(d_idx, n1_idx)), 1.0)
        valence = 3.0 + max(0, formal_charge)
        max_h = max(1, int(round(valence - bond_sum)))
    return "cone", [n1_coord], max_h


def _best_cone_dha_angle(
    base_coord: np.ndarray, donor_coord: np.ndarray, acceptor_coord: np.ndarray, h_len: float
) -> float:
    """Maximum achievable D-H...A angle (deg) over a tetrahedral donor H rotated around ``base -> donor``."""
    u = base_coord - donor_coord
    un = float(np.linalg.norm(u))
    da = acceptor_coord - donor_coord
    dan = float(np.linalg.norm(da))
    if un < 1e-6 or dan < 1e-6:
        return 0.0
    u = u / un
    # Project acceptor direction into plane perpendicular to u to pick optimal azimuth.
    perp = da - float(np.dot(da, u)) * u
    pn = float(np.linalg.norm(perp))
    cos_tet = math.cos(math.radians(109.5))
    sin_tet = math.sin(math.radians(109.5))
    if pn < 1e-6:
        # Acceptor is collinear with base-donor axis; pick any orthogonal direction.
        trial = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        perp = trial - float(np.dot(trial, u)) * u
        pn = float(np.linalg.norm(perp))
    h_dir = cos_tet * u + sin_tet * (perp / pn)
    h_coord = donor_coord + h_len * h_dir
    return _angle_deg(donor_coord - h_coord, acceptor_coord - h_coord)


def _classify_interface_atoms(
    atom_indices: Sequence[int],
    elements: np.ndarray,
    res_names: np.ndarray,
    atom_names: np.ndarray,
    adj: dict[int, list[int]],
    bond_orders: dict[tuple[int, int], float],
    charges: np.ndarray,
) -> tuple[set[int], set[int], set[int], set[int], set[int]]:
    """Classify PLIP interaction roles (donor, acceptor, hydrophobic, cation, anion) for interface atoms."""
    hbd: set[int] = set()
    hba: set[int] = set()
    hydrophobic: set[int] = set()
    cation: set[int] = set()
    anion: set[int] = set()
    for idx in atom_indices:
        el = str(elements[idx])
        if el == "H" or el in _METAL_ELEMENTS:
            continue
        rn, an = str(res_names[idx]), str(atom_names[idx])
        nbrs_i = adj.get(idx, [])
        heavy_nbrs_i = [p for p in nbrs_i if elements[p] != "H"]

        # Hydrophobic carbon (PLIP): C with >= 1 bond and only C/H neighbors, excluding charged AA carbons.
        if (
            el == "C"
            and nbrs_i
            and (rn, an) not in _POSITIVE_CHARGED_AA
            and (rn, an) not in _NEGATIVE_CHARGED_AA
            and all(elements[p] in ("C", "H") for p in nbrs_i)
        ):
            hydrophobic.add(idx)

        if (rn, an) in _POSITIVE_CHARGED_AA or (rn not in _ALL_STANDARD_RESIDUES and charges[idx] > 0):
            cation.add(idx)
        if (rn, an) in _NEGATIVE_CHARGED or (rn not in _ALL_STANDARD_RESIDUES and charges[idx] < 0):
            anion.add(idx)

        if rn in _ALL_STANDARD_RESIDUES:
            if (rn, an) in _ACCEPTOR_ATOMS or ("*", an) in _ACCEPTOR_ATOMS:
                hba.add(idx)
            if (rn, an) in _DONOR_ATOMS or ("*", an) in _DONOR_ATOMS:
                # Proline backbone N inside a chain has 3 heavy neighbors and no amide H.
                if not (rn == "PRO" and an == "N" and len(heavy_nbrs_i) >= 3):
                    hbd.add(idx)
        else:
            # Non-standard residue (ligand / NCAA): infer donor/acceptor roles from valence and bonds.
            bond_sum = sum(bond_orders.get((min(idx, p), max(idx, p)), 1.0) for p in heavy_nbrs_i)
            explicit_h_count = len(nbrs_i) - len(heavy_nbrs_i)
            if el in ("N", "O", "S") and not (el == "N" and len(heavy_nbrs_i) >= 4):
                hba.add(idx)
            if el in ("N", "O") and (
                explicit_h_count > 0
                or (el == "O" and bond_sum < 1.9)
                or (el == "N" and bond_sum < (2.9 + max(0, int(charges[idx]))))
            ):
                hbd.add(idx)
    return hbd, hba, hydrophobic, cation, anion


def _interchain_hbonds(
    donor_candidates: Mapping[int, list[tuple[int, float]]],
    coords: np.ndarray,
    elements: np.ndarray,
    res_names: np.ndarray,
    atom_names: np.ndarray,
    adj: dict[int, list[int]],
    bond_orders: dict[tuple[int, int], float],
    charges: np.ndarray,
) -> list[tuple[int, int]]:
    """Filter candidate interchain donor-acceptor pairs by PLIP H-bond geometry and one-H-one-bond refinement."""
    hbond_pairs: list[tuple[int, int]] = []
    for d_atom in sorted(donor_candidates):
        acceptors = sorted(donor_candidates[d_atom], key=lambda item: item[0])
        d_el = str(elements[d_atom])
        h_len = _DONOR_H_LENGTH.get(d_el, 1.01)
        mode, h_geom, max_h = _ideal_donor_h_geometry(
            d_atom,
            str(res_names[d_atom]),
            str(atom_names[d_atom]),
            d_el,
            coords,
            adj,
            elements,
            bond_orders,
            int(charges[d_atom]),
        )
        if max_h <= 0:
            continue
        if mode == "fixed":
            best_per_h: dict[int, tuple[float, int]] = {}
            for a_atom, _ in acceptors:
                for h_slot, h_coord in enumerate(h_geom):
                    ang = _angle_deg(coords[d_atom] - h_coord, coords[a_atom] - h_coord)
                    if ang >= _HBOND_DON_ANGLE_MIN and (h_slot not in best_per_h or ang > best_per_h[h_slot][0]):
                        best_per_h[h_slot] = (ang, a_atom)
            hbond_pairs.extend((d_atom, a_atom) for _, a_atom in best_per_h.values())
        elif mode == "cone":
            base_coord = h_geom[0]
            scored_acc = [
                (ang, a_atom)
                for a_atom, _ in acceptors
                if (ang := _best_cone_dha_angle(base_coord, coords[d_atom], coords[a_atom], h_len))
                >= _HBOND_DON_ANGLE_MIN
            ]
            scored_acc.sort(key=lambda item: item[0], reverse=True)
            hbond_pairs.extend((d_atom, a_atom) for _, a_atom in scored_acc[:max_h])
        else:
            scored_iso = sorted((dist, a_atom) for a_atom, dist in acceptors)
            hbond_pairs.extend((d_atom, a_atom) for _, a_atom in scored_iso[:max_h])
    return list(dict.fromkeys((min(d, a), max(d, a)) for d, a in hbond_pairs))


def _coi_counts(pairs: Sequence[tuple[int, int]], coi_set: set[int]) -> tuple[float, float]:
    coi_pairs = [(a, b) for a, b in pairs if a in coi_set or b in coi_set]
    coi_atoms = {atom for pair in coi_pairs for atom in pair if atom in coi_set}
    return float(len(coi_atoms)), float(len(coi_pairs))


def _interchain_interaction_metrics(atom_array: AtomArray) -> dict[str, float]:
    """Compute PLIP-aligned interchain contacts, H-bonds, hydrophobic pairs, and COI counts."""
    if not _has_multiple_chains(atom_array.chain_id):
        return {}
    finite = np.isfinite(atom_array.coord).all(axis=-1)
    if int(finite.sum()) < 2:
        return {}
    work = atom_array if finite.all() else atom_array[finite]
    if not _has_multiple_chains(work.chain_id):
        return {}

    n_atoms = work.array_length()
    coords = np.asarray(work.coord, dtype=np.float64)
    elements = np.char.upper(np.char.strip(np.asarray(work.element, dtype=str)))
    chain_ids = np.asarray(work.chain_id, dtype=str)

    # One spatial query at the largest interaction cutoff (salt bridge 5.5 A) feeds every interchain metric.
    heavy_idx = np.flatnonzero(elements != "H")
    if len(heavy_idx) < 2 or not _has_multiple_chains(chain_ids[heavy_idx]):
        return dict(_ZERO_INTERCHAIN_METRICS)
    raw_pairs = cKDTree(coords[heavy_idx]).query_pairs(_SALTBRIDGE_DIST_MAX + 1e-6, output_type="ndarray")
    if len(raw_pairs) == 0:
        return dict(_ZERO_INTERCHAIN_METRICS)
    ai = heavy_idx[raw_pairs[:, 0]]
    aj = heavy_idx[raw_pairs[:, 1]]
    cross = chain_ids[ai] != chain_ids[aj]
    if not cross.any():
        return dict(_ZERO_INTERCHAIN_METRICS)
    ai, aj = ai[cross], aj[cross]
    pair_dists = np.linalg.norm(coords[ai] - coords[aj], axis=-1)
    within_sb = pair_dists <= _SALTBRIDGE_DIST_MAX
    if not within_sb.any():
        return dict(_ZERO_INTERCHAIN_METRICS)
    ai, aj, pair_dists = ai[within_sb], aj[within_sb], pair_dists[within_sb]
    contact_count = float(np.count_nonzero(pair_dists <= _CONTACT_DIST_MAX))

    adj: dict[int, list[int]] = {}
    bond_orders: dict[tuple[int, int], float] = {}
    for a, b, btype in _ensure_bonds(work).as_array().tolist():
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
        bond_orders[(a, b) if a < b else (b, a)] = _BOND_ORDER_MAP.get(btype, 1.0)

    res_names = np.char.strip(np.asarray(work.res_name, dtype=str))
    atom_names = np.char.strip(np.asarray(work.atom_name, dtype=str))
    charges = (
        np.asarray(work.get_annotation("_formal_charge"), dtype=np.int64)
        if "_formal_charge" in work.get_annotation_categories()
        else np.zeros(n_atoms, dtype=np.int64)
    )
    interface_atoms = np.unique(np.concatenate([ai, aj])).tolist()
    hbd, hba, hydrophobic, cation, anion = _classify_interface_atoms(
        interface_atoms, elements, res_names, atom_names, adj, bond_orders, charges
    )

    ai_list = ai.tolist()
    aj_list = aj.tolist()
    dist_list = pair_dists.tolist()

    # Interchain salt-bridge atoms (PLIP excludes overlapping salt bridges from H-bonds).
    sb_atoms: set[int] = set()
    if cation and anion:
        for a, b in zip(ai_list, aj_list, strict=True):
            if (a in cation and b in anion) or (b in cation and a in anion):
                sb_atoms.add(a)
                sb_atoms.add(b)

    # Candidate interchain donor -> [(acceptor, dist)] pairs in [0.5, 4.1] A, excluding salt-bridge overlap.
    donor_candidates: dict[int, list[tuple[int, float]]] = {}
    if hbd and hba:
        for a, b, dist in zip(ai_list, aj_list, dist_list, strict=True):
            if not (_HBOND_DIST_MIN <= dist <= _HBOND_DIST_MAX):
                continue
            if a in sb_atoms and b in sb_atoms:
                continue
            if a in hbd and b in hba:
                donor_candidates.setdefault(a, []).append((b, dist))
            if b in hbd and a in hba:
                donor_candidates.setdefault(b, []).append((a, dist))
    unique_hbonds = _interchain_hbonds(
        donor_candidates, coords, elements, res_names, atom_names, adj, bond_orders, charges
    )

    # Interchain hydrophobic contacts (PLIP: <= 4.0 A, closest contact per residue pair).
    hydrophobic_pairs: list[tuple[int, int]] = []
    if len(hydrophobic) >= 2:
        res_starts = _atom_array_residue_starts(work)
        res_stops = np.append(res_starts[1:], n_atoms)
        res_idx = np.repeat(np.arange(len(res_starts), dtype=np.int32), res_stops - res_starts)
        best_hp_by_res: dict[tuple[int, int], tuple[float, int, int]] = {}
        for a, b, dist in zip(ai_list, aj_list, dist_list, strict=True):
            if not (0.0 < dist <= _HYDROPHOBIC_DIST_MAX) or a not in hydrophobic or b not in hydrophobic:
                continue
            ra, rb = int(res_idx[a]), int(res_idx[b])
            rkey = (ra, rb) if ra < rb else (rb, ra)
            candidate = (dist, a, b)
            if rkey not in best_hp_by_res or candidate < best_hp_by_res[rkey]:
                best_hp_by_res[rkey] = candidate
        hydrophobic_pairs = [(a, b) for _, a, b in best_hp_by_res.values()]

    coi_set = set(np.flatnonzero(chain_ids == _chain_of_interest(work)).tolist())
    hb_coi_atoms, hb_coi_pairs = _coi_counts(unique_hbonds, coi_set)
    hp_coi_atoms, hp_coi_pairs = _coi_counts(hydrophobic_pairs, coi_set)
    return {
        "interchain_contact_count": contact_count,
        "interchain_hbond_count": float(len(unique_hbonds)),
        "interchain_hydrophobic_count": float(len(hydrophobic_pairs)),
        "hbond_atom_count_coi": hb_coi_atoms,
        "hbond_atom_pair_count_coi": hb_coi_pairs,
        "hydrophobic_atom_count_coi": hp_coi_atoms,
        "hydrophobic_atom_pair_count_coi": hp_coi_pairs,
    }


def _sse_symbols(atom_array: AtomArray) -> np.ndarray:
    """Return the P-SEA symbol of each residue: ``a``, ``b`` or ``c``, and ``""`` for a residue that is no peptide.

    Biotite 1.x returns these symbols. Biotite 2.x returns ``PSeaElement`` integers instead, which never equal a
    symbol, so every helix would read as a loop.
    """
    codes = annotate_sse(atom_array)
    if np.issubdtype(codes.dtype, np.integer):
        from biotite.structure import PSeaElement

        return np.asarray(PSeaElement.to_symbols(codes), dtype="U1")
    return codes


def _sse_metrics(atom_array: AtomArray) -> dict[str, float]:
    try:
        codes = _sse_symbols(atom_array)
    except Exception:
        return {}
    valid = codes[codes != ""]
    if len(valid) == 0:
        return {}
    n_valid = len(valid)
    elements = sum(1 for _ in itertools.groupby(valid))
    return {
        "helix_fraction": float(np.sum(valid == "a") / n_valid),
        "sheet_fraction": float(np.sum(valid == "b") / n_valid),
        "loop_fraction": float(np.sum(valid == "c") / n_valid),
        "num_ss_elements": float(elements),
    }


_SSE_KEYS = ("helix_fraction", "sheet_fraction", "loop_fraction", "num_ss_elements")


def _chain_of_interest_sse(
    structure: AnnotatedStructure | AtomArray, measured: Mapping[str, float] | None
) -> dict[str, float]:
    """Reuse whole-structure secondary structure for single chains."""
    chains = structure.chain_id
    multiple = len(chains) > 0 and np.any(chains != chains[0])
    if multiple or measured is None:
        atoms = _as_atom_array(structure, include_bonds=False)
        measured = _sse_metrics(atoms[chains == _chain_of_interest(atoms)] if multiple else atoms)
    return {f"sse_distribution.{key}_coi": measured[key] for key in _SSE_KEYS if key in measured}


_SECONDARY_STRUCTURE = "condition_secondary-structure_1_residue"
#: The state of the secondary-structure condition that each P-SEA symbol stands for: helix, sheet and loop.
_SSE_STATES = {"a": 1, "b": 2, "c": 3}


def _sse_accuracy(structure: AnnotatedStructure, atom_array: AtomArray) -> dict[str, float]:
    """Return how often the design has the secondary structure its secondary-structure condition states.

    The comparison is per atom, over the atoms whose condition is set and whose residue P-SEA assigns a state: the
    overall share that agrees, the share of each state's atoms that kept the state, and how many atoms were compared.
    A recall of a state that no compared atom asks for has no value and is left out. Reports nothing when the
    structure states no secondary-structure condition.
    """
    wanted = numeric_annotation(structure.annotations.get(_SECONDARY_STRUCTURE), missing=0)
    if wanted is None or wanted.shape != (atom_array.array_length(),):
        return {}
    conditioned = wanted != 0
    if not conditioned.any():
        return {}
    try:
        symbols = _sse_symbols(atom_array)
        starts = _atom_array_residue_starts(atom_array)
        per_atom = np.repeat(symbols, np.diff(np.r_[starts, atom_array.array_length()]))
    except Exception:
        return {}
    valid = conditioned & (per_atom != "")
    if not valid.any():
        return {}
    got = np.array([_SSE_STATES.get(symbol, 0) for symbol in per_atom[valid]])
    wanted = wanted[valid]
    out = {
        "sse_accuracy.overall_accuracy": float((got == wanted).mean()),
        "sse_accuracy.n_conditioned_atoms": float(valid.sum()),
    }
    for name, state in (("helix", 1), ("sheet", 2), ("loop", 3)):
        asked = wanted == state
        if asked.any():
            out[f"sse_accuracy.{name}_recall"] = float((got[asked] == state).mean())
    return out


def _protruding_helix(
    atom_array: AtomArray,
    *,
    min_helix_residues: int = 30,
    min_helix_span: float = 35.0,
    min_unpacked_residues: int = 15,
    packing_distance: float = 10.0,
    sequence_neighbor_exclusion: int = 5,
) -> float:
    protein_ca = (~atom_array.hetero) & (atom_array.atom_name == "CA")
    ca = atom_array[protein_ca]
    if len(ca) < min_helix_residues or not np.isfinite(ca.coord).all():
        return 0.0
    all_idx = np.arange(len(ca))
    for chain_id in np.unique(ca.chain_id):
        chain_idx = all_idx[ca.chain_id == chain_id]
        chain = ca[chain_idx]
        try:
            helical = _sse_symbols(chain) == "a"
        except Exception:
            continue
        breaks = np.flatnonzero((helical[1:] != helical[:-1]) | (np.diff(chain.res_id) != 1)) + 1
        for start, stop in pairwise(np.r_[0, breaks, len(chain)]):
            if not helical[start] or stop - start < min_helix_residues:
                continue
            helix_idx = chain_idx[start:stop]
            helix = ca[helix_idx]
            if np.linalg.norm(helix.coord[-1] - helix.coord[0]) < min_helix_span:
                continue
            outside = np.ones(len(ca), dtype=bool)
            outside[helix_idx] = False
            out_idx = all_idx[outside]
            dists = cdist(helix.coord, ca.coord[out_idx])
            neighbors = (ca.chain_id[out_idx][None, :] == chain_id) & (
                np.abs(helix.res_id[:, None].astype(np.int64) - ca.res_id[out_idx][None, :])
                <= sequence_neighbor_exclusion
            )
            packed = np.any((dists <= packing_distance) & ~neighbors, axis=1)
            unpacked_bounds = np.r_[-1, np.flatnonzero(packed), len(helix)]
            if np.any(np.diff(unpacked_bounds) - 1 >= min_unpacked_residues):
                return 1.0
    return 0.0


def _composition_metrics(atom_array: AtomArray) -> dict[str, float]:
    starts = _atom_array_residue_starts(atom_array)
    if len(starts) == 0:
        return {}
    names = atom_array.res_name[starts].astype(str)
    standard = names[np.isin(names, list(STANDARD_AMINO_ACIDS))]
    out: dict[str, float] = {
        "n_residues": float(len(names)),
        "n_standard_residues": float(len(standard)),
        "n_unknown_residues": float(np.sum(names == "UNK")),
    }
    if len(standard) > 0:
        out["ala_fraction"] = float(np.mean(standard == "ALA"))
        out["val_fraction"] = float(np.mean(standard == "VAL"))
        out["gly_fraction"] = float(np.mean(standard == "GLY"))
    return out


def _protein_mask(atom_array: AtomArray) -> np.ndarray:
    """Match the reference's chain-level protein selection, including modified residues on those chains."""
    columns = atom_array.get_annotation_categories()
    for name in ("is_protein", "chain_type"):
        if name in columns:
            return _protein_annotation(name, atom_array.get_annotation(name))
    protein_chains = np.unique(atom_array.chain_id[filter_amino_acids(atom_array)])
    return np.isin(atom_array.chain_id, protein_chains)


def _common_atom_coords(
    structure: AtomArray,
    out_starts: np.ndarray,
    out_stops: np.ndarray,
    reference: AtomArray,
    ref_starts: np.ndarray,
    ref_stops: np.ndarray,
    residue_indices: np.ndarray,
    *,
    atom_filter: frozenset[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Collect corresponding finite atom coordinate pairs across selected residue indices."""
    p_coords, r_coords, _ = _common_atom_coords_with_groups(
        structure,
        out_starts,
        out_stops,
        reference,
        ref_starts,
        ref_stops,
        residue_indices,
        atom_filter=atom_filter,
    )
    return p_coords, r_coords


def _common_atom_coords_with_groups(
    structure: AtomArray,
    out_starts: np.ndarray,
    out_stops: np.ndarray,
    reference: AtomArray,
    ref_starts: np.ndarray,
    ref_stops: np.ndarray,
    residue_indices: np.ndarray,
    *,
    atom_filter: frozenset[str] | None = None,
    group_annotation: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Collect corresponding finite atom coordinate pairs (and optional coordinate-group ids)."""
    p_coords: list[np.ndarray] = []
    r_coords: list[np.ndarray] = []
    groups: list[int] = []
    for res_i in residue_indices.tolist():
        o_map = {
            str(structure.atom_name[idx]): structure.coord[idx]
            for idx in range(out_starts[res_i], out_stops[res_i])
            if np.isfinite(structure.coord[idx]).all()
            and (atom_filter is None or str(structure.atom_name[idx]) in atom_filter)
        }
        r_map = {
            str(reference.atom_name[idx]): (reference.coord[idx], idx)
            for idx in range(ref_starts[res_i], ref_stops[res_i])
            if np.isfinite(reference.coord[idx]).all()
            and (atom_filter is None or str(reference.atom_name[idx]) in atom_filter)
        }
        for name in sorted(o_map.keys() & r_map.keys()):
            p_coords.append(o_map[name])
            r_coord, r_idx = r_map[name]
            r_coords.append(r_coord)
            if group_annotation is not None:
                groups.append(int(group_annotation[r_idx]))
    if not p_coords:
        empty = np.zeros((0, 3), dtype=np.float64)
        return empty, empty, (np.zeros(0, dtype=np.int64) if group_annotation is not None else None)
    return (
        np.asarray(p_coords, dtype=np.float64),
        np.asarray(r_coords, dtype=np.float64),
        np.asarray(groups, dtype=np.int64) if group_annotation is not None else None,
    )


def _grouped_kabsch_rmsd(
    p_xyz: np.ndarray,
    r_xyz: np.ndarray,
    groups: np.ndarray | None = None,
) -> float | None:
    """Compute Kabsch RMSD, subdivided per non-negative ``condition_CoordinateGroup_1_atom`` when present.

    Matches upstream ``RFD4-Proteina`` (``gt_structure_comparison.py``): each non-negative coordinate group
    defines its own rigid-body frame whose placement relative to other groups is unspecified, so groups with
    fewer than three matched atoms are skipped and ``None`` is returned (with no whole-set fallback across
    independent frames) when no group reaches three atoms.
    """
    if groups is not None:
        unique_groups = np.unique(groups[groups >= 0])
        if len(unique_groups) >= 1:
            weighted_sq = 0.0
            total_atoms = 0
            for g in unique_groups.tolist():
                mask = groups == g
                n_g = int(mask.sum())
                if n_g >= 3:
                    aligned = _superimposed(r_xyz[mask], p_xyz[mask])
                    r_g = float(rmsd(r_xyz[mask], aligned))
                    weighted_sq += (r_g**2) * n_g
                    total_atoms += n_g
            return math.sqrt(weighted_sq / total_atoms) if total_atoms > 0 else None
    if len(p_xyz) < 3:
        return None
    aligned = _superimposed(r_xyz, p_xyz)
    return float(rmsd(r_xyz, aligned))


def _motif_rmsd_metrics(
    structure: AtomArray,
    out_starts: np.ndarray,
    out_stops: np.ndarray,
    reference: AtomArray,
    ref_starts: np.ndarray,
    ref_stops: np.ndarray,
) -> dict[str, float]:
    """Compute Kabsch-aligned motif CA, backbone, and all-atom RMSDs on conditioned motif residues."""
    if len(ref_starts) != len(out_starts):
        return {}
    ref_res_names = reference.res_name[ref_starts].astype(str)
    fixed_residues: list[int] = []
    for r_idx in range(len(ref_starts)):
        if ref_res_names[r_idx] == MASKED:
            continue
        r_slice = slice(ref_starts[r_idx], ref_stops[r_idx])
        if np.isfinite(reference.coord[r_slice]).all(axis=-1).any():
            fixed_residues.append(r_idx)
    if not fixed_residues:
        return {}
    fixed_arr = np.asarray(fixed_residues, dtype=np.int64)
    ref_cats = set(reference.get_annotation_categories())
    group_col = (
        np.asarray(reference.get_annotation("condition_CoordinateGroup_1_atom"), dtype=np.int64)
        if "condition_CoordinateGroup_1_atom" in ref_cats
        else None
    )
    out: dict[str, float] = {}
    for key, atom_filter in (
        ("motif_ca_rmsd", frozenset({"CA"})),
        ("motif_backbone_rmsd", _BACKBONE_ATOMS),
        ("motif_allatom_rmsd", None),
    ):
        p_xyz, r_xyz, groups = _common_atom_coords_with_groups(
            structure,
            out_starts,
            out_stops,
            reference,
            ref_starts,
            ref_stops,
            fixed_arr,
            atom_filter=atom_filter,
            group_annotation=group_col,
        )
        val = _grouped_kabsch_rmsd(p_xyz, r_xyz, groups)
        if val is not None:
            out[key] = val
    return out


def _aligned_ca_rmsd(fixed: np.ndarray, mobile: np.ndarray) -> float:
    """Preserve the reference's float32 Kabsch reduction and translation order across Biotite versions."""
    # Biotite 2 uses a matrix product for the covariance and fuses the two translations.
    # Both reorder operations enough to change the result on nearly identical coordinates.
    origin = fixed.mean(axis=0)
    centered = mobile - mobile.mean(axis=0)
    covariance = np.sum((fixed - origin)[:, :, None] * centered[:, None, :], axis=0)
    left, _, right = np.linalg.svd(covariance)
    if np.linalg.det(left) * np.linalg.det(right) < 0:
        left[:, -1] *= -1
    aligned = ((left @ right) @ centered.T).T + origin
    return float(rmsd(fixed, aligned))


def _reference_comparison_metrics(
    structure: AtomArray,
    reference: AtomArray,
) -> dict[str, float]:
    ref_starts = _atom_array_residue_starts(reference)
    out_starts = _atom_array_residue_starts(structure)
    if len(ref_starts) == 0 or len(out_starts) == 0:
        return {}

    ref_stops = np.append(ref_starts[1:], reference.array_length())
    out_stops = np.append(out_starts[1:], structure.array_length())
    has_masked = bool(np.any(reference.res_name[ref_starts] == MASKED))

    out: dict[str, float] = {}
    if has_masked:
        out.update(_motif_rmsd_metrics(structure, out_starts, out_stops, reference, ref_starts, ref_stops))
        return out

    pred_protein = _protein_mask(structure)
    ref_protein = _protein_mask(reference)
    pred_names = structure.res_name[out_starts[pred_protein[out_starts]]]
    ref_names = reference.res_name[ref_starts[ref_protein[ref_starts]]]
    if len(pred_names) == len(ref_names) and len(pred_names) > 0:
        out["sequence_identity_to_input"] = float(np.mean(pred_names == ref_names))

    p_coords = structure.coord[pred_protein & (structure.atom_name == "CA")]
    r_coords = reference.coord[ref_protein & (reference.atom_name == "CA")]
    if len(p_coords) == len(r_coords) and len(p_coords) > 0:
        valid = np.isfinite(p_coords).all(axis=-1) & np.isfinite(r_coords).all(axis=-1)
        if valid.sum() >= 3:
            out["ca_rmsd_to_input"] = _aligned_ca_rmsd(r_coords[valid], p_coords[valid])
    return out


#: Keep each cache large enough for a scorer and the result adapter to share a full batch.
_MEASURED_CAPACITY = 1024


class _MeasuredStructures:
    """Metrics of the designs this process has already measured, found again by their structures' identity.

    A scorer and the result adapter can request different subsets of a design's metrics. The key
    (structure, None) holds only structural metrics. Each (structure, reference) key holds only
    that comparison. Weak references check identity without keeping the inputs alive.
    """

    def __init__(self, capacity: int) -> None:
        self._capacity = capacity
        self._lock = threading.Lock()
        self._entries: dict[tuple[int, int | None], tuple[Any, Any, dict[str, float]]] = {}

    @staticmethod
    def _key(structure: AnnotatedStructure, reference: AnnotatedStructure | None) -> tuple[int, int | None]:
        return id(structure), None if reference is None else id(reference)

    def get(self, structure: AnnotatedStructure, reference: AnnotatedStructure | None) -> dict[str, float] | None:
        """Return a copy of the metrics measured for exactly this structure and reference, or ``None``."""
        with self._lock:
            entry = self._entries.get(self._key(structure, reference))
        if entry is None:
            return None
        held_structure, held_reference, metrics = entry
        if held_structure() is not structure or (None if held_reference is None else held_reference()) is not reference:
            return None
        return dict(metrics)

    def put(
        self, structure: AnnotatedStructure, reference: AnnotatedStructure | None, metrics: Mapping[str, float]
    ) -> None:
        """Remember ``metrics``, dropping the oldest entries beyond the capacity."""
        entry = (weakref.ref(structure), None if reference is None else weakref.ref(reference), dict(metrics))
        with self._lock:
            self._entries[self._key(structure, reference)] = entry
            while len(self._entries) > self._capacity:
                del self._entries[next(iter(self._entries))]


# Comparisons should never evict the more expensive structural measurements.
_MEASURED = _MeasuredStructures(_MEASURED_CAPACITY)
_COMPARISONS = _MeasuredStructures(_MEASURED_CAPACITY)


def compute_design_metrics(
    structure: AnnotatedStructure | AtomArray,
    reference: AnnotatedStructure | AtomArray | None = None,
) -> dict[str, float]:
    """Compute physical, secondary-structure, composition, interaction, C-alpha, and reference metrics.

    Accepts any :class:`AnnotatedStructure` or Biotite :class:`AtomArray` regardless of which
    design model produced it (all-atom, latent-flow, or C-alpha-only; single or multi-chain).
    When ``reference`` holds resolved explicit residues (as in partial redesign), computes
    ``sequence_identity_to_input`` and Kabsch-aligned ``ca_rmsd_to_input``; when ``reference``
    carries conditioned motif residues alongside masked scaffold positions, computes
    ``motif_ca_rmsd``, ``motif_backbone_rmsd``, and ``motif_allatom_rmsd``.

    Reuse structural metrics for the same :class:`AnnotatedStructure` even when the scorer and
    result adapter request different references. Comparisons are specific to both input objects.
    The result is always a new dict. A mutable Biotite :class:`AtomArray` is measured every time.
    """
    metrics = _MEASURED.get(structure, None) if isinstance(structure, AnnotatedStructure) else None
    atoms = None
    if metrics is None:
        atoms = _as_atom_array(structure)
        metrics = _measure(atoms)
        if isinstance(structure, AnnotatedStructure):
            _MEASURED.put(structure, None, metrics)
    if reference is not None:
        metrics.update(_compare_to_reference(structure, reference, atoms=atoms))
    return metrics


def _compare_to_reference(
    structure: AnnotatedStructure | AtomArray,
    reference: AnnotatedStructure | AtomArray,
    *,
    atoms: AtomArray | None = None,
) -> dict[str, float]:
    """Reuse the structural pass's array when available. Comparisons alone need no bonds."""
    remember = isinstance(structure, AnnotatedStructure) and isinstance(reference, AnnotatedStructure)
    if remember:
        known = _COMPARISONS.get(structure, reference)
        if known is not None:
            return known
    if atoms is None:
        atoms = _as_atom_array(structure, include_bonds=False)
    has_masked = bool(np.any(np.asarray(reference.res_name) == MASKED))
    raw = _reference_comparison_metrics(
        atoms, _with_condition_annotations(reference, use_conditioned_coords=has_masked)
    )
    metrics = {key: value for key, value in raw.items() if math.isfinite(value)}
    if remember:
        _COMPARISONS.put(structure, reference, metrics)
    return metrics


def _measure(atom_array: AtomArray) -> dict[str, float]:
    raw: dict[str, float] = {}
    raw.update(compute_ca_geometry_metrics(atom_array))
    raw.update(_bond_length_metrics(atom_array))
    raw.update(_clash_metrics(atom_array, threshold=1.5))
    raw.update(_interchain_interaction_metrics(atom_array))
    raw.update(_sse_metrics(atom_array))
    raw["protruding_helix.present"] = _protruding_helix(atom_array)
    raw.update(_composition_metrics(atom_array))
    return {k: float(v) for k, v in raw.items() if isinstance(v, int | float) and math.isfinite(float(v))}


def _load_structure(source: str | Path, fmt: str) -> AtomArray:
    """Read a structure from mmCIF or PDB, given either the text itself or a path to it."""
    handle: Any = str(source) if isinstance(source, Path) else io.StringIO(source)
    if fmt == "pdb":
        return pdb.PDBFile.read(handle).get_structure(model=1)
    return pdbx.get_structure(pdbx.CIFFile.read(handle), model=1, use_author_fields=False)


def _load_refolded_atom_array(response: OracleResponse) -> AtomArray | None:
    if isinstance(response.output, Mapping) and response.output.get("output_raw"):
        fmt = str(response.output.get("format") or "cif")
        return _load_structure(str(response.output["output_raw"]), fmt)
    for fmt in ("cif", "pdb"):
        path = response.artifacts.get(fmt)
        if path and Path(path).is_file():
            return _load_structure(Path(path), fmt)
    return None


def _with_condition_annotations(
    structure: AnnotatedStructure | AtomArray,
    *,
    use_conditioned_coords: bool = False,
) -> AtomArray:
    """Convert ``structure`` to an ``AtomArray``, preserving 1D conditioning annotations.

    When ``use_conditioned_coords`` is True, replace placeholder coordinates on atoms carrying finite
    ``condition_coordinate_1_atom`` or ``condition_InternalCoordinate_1_atom`` targets so motif RMSD
    compares against the stated motif geometry rather than zero-filled input placeholders.
    """
    atoms = _as_atom_array(structure, include_bonds=False)
    if isinstance(structure, AnnotatedStructure):
        for name, value in structure.annotations.items():
            if (
                name.startswith("condition_") or name in ("_is_seq_conditioned", "_is_crd_conditioned")
            ) and value.ndim == 1:
                atoms.set_annotation(name, value)
        if use_conditioned_coords:
            coords = None
            for key in ("condition_InternalCoordinate_1_atom", "condition_coordinate_1_atom"):
                target = structure.annotations.get(key)
                if target is None or target.ndim != 2 or target.shape != (structure.n_atoms, 3):
                    continue
                target_f = np.asarray(target, dtype=np.float32)
                finite = np.isfinite(target_f).all(axis=-1)
                if finite.any():
                    if coords is None:
                        coords = atoms.coord.copy()
                    coords[finite] = target_f[finite]
            if coords is not None:
                atoms.coord = coords
    return atoms


def _kabsch_subset_rmsds(
    des_arr: AtomArray,
    des_starts: np.ndarray,
    des_stops: np.ndarray,
    ref_arr: AtomArray,
    ref_starts: np.ndarray,
    ref_stops: np.ndarray,
    indices: np.ndarray,
    ca_key: str,
    bb_key: str,
    *,
    group_annotation: np.ndarray | None = None,
) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, atom_filter in ((ca_key, frozenset({"CA"})), (bb_key, _BACKBONE_ATOMS)):
        # Swap des/ref when group_annotation lives on des_arr so group IDs align with des_arr atom indices.
        r_xyz, d_xyz, groups = _common_atom_coords_with_groups(
            ref_arr,
            ref_starts,
            ref_stops,
            des_arr,
            des_starts,
            des_stops,
            indices,
            atom_filter=atom_filter,
            group_annotation=group_annotation,
        )
        val = _grouped_kabsch_rmsd(d_xyz, r_xyz, groups)
        if val is not None:
            out[key] = val
    return out


def _coordinate_conditioned_atom_mask(atoms: AtomArray) -> np.ndarray | None:
    cats = set(atoms.get_annotation_categories())
    if "_is_crd_conditioned" in cats:
        return np.asarray(atoms.get_annotation("_is_crd_conditioned"), dtype=bool)
    if not cats.isdisjoint({"condition_coordinate_1_atom", "condition_CoordinateGroup_1_atom"}):
        return np.asarray(
            condition_metrics.coordinate_conditioned_mask(condition_metrics.annotation_view(atoms)),
            dtype=bool,
        )
    return None


def _refolded_token_chains(refolded: AtomArray, n_tokens: int) -> np.ndarray | None:
    """Map PAE token indices to chain IDs (1 token/polymer residue + 1 token/heavy ligand atom)."""
    starts = _atom_array_residue_starts(refolded)
    if len(starts) == 0:
        return None
    stops = np.append(starts[1:], refolded.array_length())
    chain_col = np.asarray(refolded.chain_id, dtype=str)
    hetero_col = np.asarray(refolded.hetero, dtype=bool)
    elem_col = np.asarray(refolded.element, dtype=str)

    all_atom_tokens: list[str] = []
    for start, stop in zip(starts.tolist(), stops.tolist(), strict=True):
        if not hetero_col[start]:
            all_atom_tokens.append(str(chain_col[start]))
        else:
            for a_i in range(start, stop):
                if str(elem_col[a_i]).strip().upper() != "H":
                    all_atom_tokens.append(str(chain_col[a_i]))
    if len(all_atom_tokens) == n_tokens:
        return np.asarray(all_atom_tokens, dtype=str)
    if len(starts) == n_tokens:
        return chain_col[starts]
    return None


def _interface_pae_metrics(refolded: AtomArray, scores: Mapping[str, Any] | None) -> dict[str, float]:
    """Compute mean and minimum inter-chain PAE (``ipae``, ``min_ipae``) for multi-chain refolds."""
    if not _has_multiple_chains(np.asarray(refolded.chain_id, dtype=str)):
        return {}
    if not isinstance(scores, Mapping) or scores.get("pae") is None:
        return {}
    pae = np.asarray(scores["pae"], dtype=np.float64)
    if pae.ndim != 2 or pae.shape[0] != pae.shape[1] or pae.shape[0] < 2:
        return {}
    token_chains = _refolded_token_chains(refolded, pae.shape[0])
    if token_chains is None or not _has_multiple_chains(token_chains):
        return {}
    inter_mask = token_chains[:, None] != token_chains[None, :]
    vals = pae[inter_mask]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return {}
    return {
        "ipae": float(np.mean(vals)),
        "min_ipae": float(np.min(vals)),
    }


def compute_refolding_metrics(
    designed: AnnotatedStructure | AtomArray,
    refolded: AnnotatedStructure | AtomArray,
) -> dict[str, float]:
    """Compute self-consistency CA/backbone RMSDs between designed and refolded structures.

    In addition to whole-complex ``sc_ca_rmsd`` and ``sc_backbone_rmsd``, reports:
    - ``sc_binder_ca_rmsd`` / ``sc_binder_backbone_rmsd`` and
      ``sc_target_aligned_binder_ca_rmsd`` / ``sc_target_aligned_binder_backbone_rmsd`` for
      multi-chain protein complexes (using the designed chain of interest as binder).
    - ``sc_motif_ca_rmsd`` / ``sc_motif_backbone_rmsd`` when a proper subset of residues on the
      designed chain carries coordinate conditioning (motif scaffolding).
    """
    des_arr = _with_condition_annotations(designed)
    ref_arr = _as_atom_array(refolded, include_bonds=False)
    des_starts = _atom_array_residue_starts(des_arr)
    ref_starts = _atom_array_residue_starts(ref_arr)
    if len(des_starts) != len(ref_starts):
        # Complexes with small-molecule ligands can differ in hetero residue tokenization between
        # design and refold; fall back to aligning non-hetero polymer residues.
        des_poly = des_arr[~np.asarray(des_arr.hetero, dtype=bool)]
        ref_poly = ref_arr[~np.asarray(ref_arr.hetero, dtype=bool)]
        des_starts = _atom_array_residue_starts(des_poly)
        ref_starts = _atom_array_residue_starts(ref_poly)
        if len(des_starts) == 0 or len(des_starts) != len(ref_starts):
            return {}
        des_arr, ref_arr = des_poly, ref_poly
    if len(des_starts) == 0:
        return {}

    des_stops = np.append(des_starts[1:], des_arr.array_length())
    ref_stops = np.append(ref_starts[1:], ref_arr.array_length())
    indices = np.arange(len(des_starts), dtype=np.int64)
    out = _kabsch_subset_rmsds(
        des_arr,
        des_starts,
        des_stops,
        ref_arr,
        ref_starts,
        ref_stops,
        indices,
        "sc_ca_rmsd",
        "sc_backbone_rmsd",
    )

    des_res_chains = np.asarray(des_arr.chain_id[des_starts], dtype=str)
    des_res_names = np.asarray(des_arr.res_name[des_starts], dtype=str)
    des_res_hetero = np.asarray(des_arr.hetero[des_starts], dtype=bool)
    protein_mask = (~des_res_hetero) & np.isin(des_res_names, list(_STANDARD_AA_SET))
    protein_chains = sorted(set(des_res_chains[protein_mask].tolist()))

    coi = _chain_of_interest(des_arr) if protein_chains else None
    if len(protein_chains) >= 2 and coi is not None:
        binder_indices = np.flatnonzero(protein_mask & (des_res_chains == coi))
        target_indices = np.flatnonzero(protein_mask & (des_res_chains != coi))
        if len(binder_indices) > 0:
            out.update(
                _kabsch_subset_rmsds(
                    des_arr,
                    des_starts,
                    des_stops,
                    ref_arr,
                    ref_starts,
                    ref_stops,
                    binder_indices,
                    "sc_binder_ca_rmsd",
                    "sc_binder_backbone_rmsd",
                )
            )
        if len(binder_indices) > 0 and len(target_indices) > 0:
            for key, atom_filter in (
                ("sc_target_aligned_binder_ca_rmsd", frozenset({"CA"})),
                ("sc_target_aligned_binder_backbone_rmsd", _BACKBONE_ATOMS),
            ):
                d_tgt, r_tgt = _common_atom_coords(
                    des_arr,
                    des_starts,
                    des_stops,
                    ref_arr,
                    ref_starts,
                    ref_stops,
                    target_indices,
                    atom_filter=atom_filter,
                )
                d_bnd, r_bnd = _common_atom_coords(
                    des_arr,
                    des_starts,
                    des_stops,
                    ref_arr,
                    ref_starts,
                    ref_stops,
                    binder_indices,
                    atom_filter=atom_filter,
                )
                if len(d_tgt) >= 3 and len(d_bnd) >= 1:
                    tf = _superimpose_transform(r_tgt, d_tgt)
                    out[key] = float(rmsd(r_bnd, tf.apply(d_bnd)))

    if coi is not None:
        crd_cond = _coordinate_conditioned_atom_mask(des_arr)
        if crd_cond is not None and crd_cond.any():
            coi_protein = protein_mask & (des_res_chains == coi)
            res_crd_cond = np.array(
                [bool(crd_cond[s:e].any()) for s, e in zip(des_starts.tolist(), des_stops.tolist(), strict=True)],
                dtype=bool,
            )
            motif_on_coi = coi_protein & res_crd_cond
            n_motif = int(motif_on_coi.sum())
            if 0 < n_motif < int(coi_protein.sum()):
                des_cats = set(des_arr.get_annotation_categories())
                motif_groups = (
                    np.asarray(des_arr.get_annotation("condition_CoordinateGroup_1_atom"), dtype=np.int64)
                    if "condition_CoordinateGroup_1_atom" in des_cats
                    else None
                )
                out.update(
                    _kabsch_subset_rmsds(
                        des_arr,
                        des_starts,
                        des_stops,
                        ref_arr,
                        ref_starts,
                        ref_stops,
                        np.flatnonzero(motif_on_coi),
                        "sc_motif_ca_rmsd",
                        "sc_motif_backbone_rmsd",
                        group_annotation=motif_groups,
                    )
                )

    return out


def design_refolding_metrics(candidate: Candidate, response: OracleResponse) -> dict[str, float]:
    """Callback for :class:`OracleScorer` extracting normalized pLDDT, interface PAE, and self-consistency RMSDs."""
    extra: dict[str, float] = {}
    parsed_scores: Mapping[str, Any] | None = None

    def _scores() -> Mapping[str, Any] | None:
        nonlocal parsed_scores
        if parsed_scores is not None:
            return parsed_scores
        raw_scores = response.output.get("scores") if isinstance(response.output, Mapping) else None
        loaded = json.loads(raw_scores) if isinstance(raw_scores, str) else raw_scores
        if isinstance(loaded, Mapping):
            parsed_scores = loaded
        return parsed_scores

    plddt_mean = response.metrics.get("plddt_mean")
    if isinstance(plddt_mean, int | float) and not isinstance(plddt_mean, bool) and math.isfinite(float(plddt_mean)):
        # The largest per-residue value says which scale the oracle reports on. The folding scores reader
        # publishes it from the parse it already does, so the full score blob (a PAE matrix among it) is not
        # parsed again per candidate; an older response without it is parsed here.
        largest = response.metrics.get("plddt_max")
        if largest is None:
            scores = _scores()
            if scores is not None and isinstance(scores.get("plddt"), list | np.ndarray):
                plddt_arr = np.asarray(scores["plddt"], dtype=np.float64)
                if plddt_arr.size > 0:
                    largest = float(np.nanmax(plddt_arr))
        scale = 100.0 if largest is not None and math.isfinite(largest) and largest <= 1.05 else 1.0
        extra["plddt_0_100"] = float(plddt_mean) * scale

    refolded = _load_refolded_atom_array(response)
    if refolded is not None:
        if "ipae" not in response.metrics and _has_multiple_chains(np.asarray(refolded.chain_id, dtype=str)):
            extra.update(_interface_pae_metrics(refolded, _scores()))
        payload = candidate.payload
        designed = payload.get("structure") if isinstance(payload, Mapping) else payload
        if isinstance(designed, AnnotatedStructure | AtomArray):
            extra.update(compute_refolding_metrics(designed, refolded))
    return extra


_DEFAULT_FAMILIES = frozenset({"structure", "reference"})
_CONDITION_FAMILIES = frozenset({"sequence", "secondary_structure", "hotspot", "centroid"})
_ATOMWORKS_FAMILIES = frozenset({"interchain_interactions", "rasa"})
_FAMILIES = _DEFAULT_FAMILIES | _CONDITION_FAMILIES | _ATOMWORKS_FAMILIES | {"local"}


def _atomworks_metrics(structure: AnnotatedStructure | AtomArray, families: frozenset[str]) -> dict[str, float]:
    """Adapt the design once for the requested optional AtomWorks measurements."""
    from bionemo_ir.data.tools import atomworks_metrics

    if not atomworks_metrics.atomworks_available():
        return {}
    interactions = "interchain_interactions" in families
    atoms = _as_atom_array(structure, include_bonds=interactions)
    if isinstance(structure, AnnotatedStructure):
        for name, value in structure.annotations.items():
            if name.startswith("condition_") and value.ndim == 1:
                atoms.set_annotation(name, value)
    out: dict[str, float] = {}
    if interactions:
        out.update(atomworks_metrics.interchain_interaction_metrics(atoms, chain=_chain_of_interest(atoms)))
    if "rasa" in families:
        out.update(atomworks_metrics.rasa_adherence_metrics(atoms))
    return out


@register_metrics_provider("design")
class DesignMetricsProvider(MetricsProvider):
    """Measure selected design metric families for any model through the workflow provider API."""

    name = "design"

    def __init__(
        self,
        *,
        families: Sequence[str] | None = None,
        structure_metric_names: Mapping[str, str] | None = None,
    ) -> None:
        """Configure the measurements shared by every request.

        Args:
            families: Select structure and reference by default. Other choices are sequence,
                secondary_structure, hotspot, centroid, interchain_interactions, rasa and local.
                An empty sequence selects no measurements.
            structure_metric_names: Optional mapping from structural and reference metric keys to
                output names. When supplied, only mapped keys from these families are published.
        """
        self.families = _DEFAULT_FAMILIES if families is None else frozenset(families)
        if unknown := self.families - _FAMILIES:
            raise ValueError(f"unknown design metric families {sorted(unknown)}")
        self._allow_ca_only = "structure" in self.families and self.families <= _DEFAULT_FAMILIES
        self.structure_metric_names = None if structure_metric_names is None else dict(structure_metric_names)

    def _publish_structure(self, measured: dict[str, float]) -> dict[str, float]:
        if self.structure_metric_names is None:
            return measured
        return {name: measured[key] for key, name in self.structure_metric_names.items() if key in measured}

    def measure(
        self,
        structure: AnnotatedStructure | AtomArray,
        reference: AnnotatedStructure | AtomArray | None = None,
        *,
        local: Mapping[str, float] | None = None,
    ) -> dict[str, float]:
        """Measure one design using the same selection as a workflow request.

        Args:
            structure: Design to measure.
            reference: Optional input structure for comparisons.
            local: Metrics already computed by the model. Finite values take precedence when selected.

        Returns:
            Selected measurements with unavailable values omitted.
        """
        families = self.families
        measured = None
        if "structure" in families:
            measured = compute_design_metrics(structure, reference if "reference" in families else None)
            out = self._publish_structure(measured)
        elif "reference" in families and reference is not None:
            out = self._publish_structure(_compare_to_reference(structure, reference))
        else:
            out = {}

        if not families.isdisjoint(_CONDITION_FAMILIES):
            annotated = condition_metrics.annotation_view(structure)
            if "secondary_structure" in families:
                out.update(_chain_of_interest_sse(structure, measured))
                if _SECONDARY_STRUCTURE in annotated.annotations:
                    out.update(_sse_accuracy(annotated, _as_atom_array(structure, include_bonds=False)))
            if "sequence" in families:
                out.update(condition_metrics.sequence_metrics(annotated))
            if "hotspot" in families:
                out.update(condition_metrics.hotspot_obedience(annotated))
            if "centroid" in families:
                out.update(condition_metrics.centroid_error(annotated))
        if not families.isdisjoint(_ATOMWORKS_FAMILIES):
            out.update(_atomworks_metrics(structure, families))
        if "local" in families and local:
            out.update((key, float(value)) for key, value in local.items() if math.isfinite(value))
        return out

    def run(self, requests: Sequence[MetricsRequest]) -> list[MetricsResponse]:
        """Compute metrics in request order, accepting C-alpha traces for structural metrics."""
        responses: list[MetricsResponse] = []
        for request in requests:
            structure = request.structure
            if isinstance(structure, AnnotatedStructure | AtomArray):
                reference = request.reference
                local = request.metadata.get("local_metrics") if isinstance(request.metadata, Mapping) else None
                metrics = self.measure(
                    structure,
                    reference if isinstance(reference, AnnotatedStructure | AtomArray) else None,
                    local=local if isinstance(local, Mapping) else None,
                )
            elif request.coords_ca is not None and self._allow_ca_only:
                metrics = self._publish_structure(compute_ca_geometry_metrics(request.coords_ca))
            else:
                required = (
                    "structure (AnnotatedStructure or AtomArray) or coords_ca"
                    if self._allow_ca_only
                    else "an AnnotatedStructure or AtomArray structure"
                )
                error = f"{type(self).__name__} requires {required}"
                responses.append(MetricsResponse(request.request_id, ProviderStatus.UNSUPPORTED, error=error))
                continue
            responses.append(MetricsResponse(request.request_id, ProviderStatus.OK, metrics=metrics))
        return responses


__all__ = [
    "DesignMetricsProvider",
    "compute_ca_geometry_metrics",
    "compute_design_metrics",
    "compute_refolding_metrics",
    "design_refolding_metrics",
    "to_atom_array",
]
