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
"""Crop-aware and affinity-aware feature computation for Boltz-2 Affinity (no OSS imports)."""

from __future__ import annotations

import math as _math
from collections.abc import Mapping
from copy import deepcopy
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn.functional import one_hot

from bionemo_ir._torch.utils import pad_dim
from bionemo_ir.data.columns import CONDITIONING_COLUMN, RANDOM_SEED_COLUMN
from bionemo_ir.data.features.msa import msa_profile
from bionemo_ir.data.features.rng import _feature_rng, _python_rng, coerce_seed
from bionemo_ir.data.parsers.a3m import parse_a3m_content
from bionemo_ir.data.path import resolve_input_path
from bionemo_ir.data.schemas.basic import (
    FoldingOutput,
    InputParsed,
    MSAParsed,
    Polymer,
    PolymerParsed,
    PolymerType,
    normalize_constraints,
)
from bionemo_ir.data.schemas.scoring import ScoringRequest
from bionemo_ir.hubs.metadata import load_metadata as hubs_load_metadata
from bionemo_ir.hubs.support_matrix import ScoringSupportMatrix as ScoreSupMat
from bionemo_ir.models.boltz2.components.featurizer import (
    AtomNameChars,
    _center_random_augmentation,
    _compute_collinear_mask,
    _frame_resolved_mask_oss,
    _msa_from_parsed,
    load_dummy_templates_features,
    process_chain_feature_constraints,
    process_contact_feature_constraints,
    process_ensemble_features,
    process_residue_constraint_features,
    process_token_features,
)
from bionemo_ir.models.boltz2_affinity.const import (
    Structure,
    Token,
    TokenBond,
    chain_type_ids,
    nucleic_backbone_atom_index,
    num_elements,
    num_tokens,
    prot_letter_to_token,
    protein_backbone_atom_index,
    ref_atoms,
    token_ids,
)


def process_affinity_token_features(
    tokens: list[Token],
    token_bonds: list[TokenBond],
    structure: Structure,
    override_method: str | None = "other",
    max_tokens: int | None = None,
    pocket_constraints: list[dict] | None = None,
    contact_constraints: list[dict] | None = None,
) -> dict[str, torch.Tensor]:
    """Build token features for affinity with default ``override_method='other'``."""
    return process_token_features(
        tokens,
        token_bonds,
        structure,
        override_method=override_method,
        max_tokens=max_tokens,
        pocket_constraints=pocket_constraints,
        contact_constraints=contact_constraints,
    )


def _fill_nonpolymer_frames_cropped(
    tokens: list[Token],
    structure: Structure,
    coord_data: np.ndarray,
    resolved_flat: list[bool],
    old_atom_to_cropped: dict[int, int],
    frame_data_arr: np.ndarray,
    resolved_frame_data: list[bool],
) -> None:
    """Compute nearest-neighbor frames for ``NONPOLYMER`` chains using cropped atom indices."""
    asym_id_token = np.array([t.asym_id for t in tokens], dtype=np.int64)
    coords_flat = coord_data[0]
    for chain in structure.chains:
        if chain.mol_type != chain_type_ids["NONPOLYMER"]:
            continue
        chain_tokens = asym_id_token == chain.asym_id
        n_tok = int(chain_tokens.sum())
        if n_tok < 3:
            continue
        chain_token_idxs = np.where(chain_tokens)[0]
        atom_idxs = np.array([old_atom_to_cropped[tokens[i].atom_idx] for i in chain_token_idxs], dtype=np.int64)
        chain_coords = coords_flat[atom_idxs]
        resolved = np.array([resolved_flat[int(ai)] for ai in atom_idxs], dtype=np.float32)
        diff = chain_coords[:, None, :] - chain_coords[None, :, :]
        dist = np.sqrt((diff**2).sum(axis=-1))
        resolved_pair = 1.0 - (resolved[None, :] * resolved[:, None])
        resolved_pair[resolved_pair == 1.0] = _math.inf
        order = np.argsort(dist + resolved_pair, axis=1)
        frame_local = np.stack([order[:, 1], order[:, 0], order[:, 2]], axis=1)
        frame_abs = atom_idxs[frame_local]
        frame_data_arr[chain_token_idxs] = frame_abs
        for local_pos, ti in enumerate(chain_token_idxs):
            triplet = frame_abs[local_pos]
            resolved_frame_data[ti] = bool(
                resolved_flat[int(triplet[0])] and resolved_flat[int(triplet[1])] and resolved_flat[int(triplet[2])]
            )


def process_affinity_atom_features(
    structure: Structure,
    tokens: list[Token],
    molecules: dict[str, Any],
    ensemble_ref_idxs: torch.Tensor,
    atoms_per_window_queries: int = 32,
    max_atoms: int | None = None,
    max_tokens: int | None = None,
) -> dict[str, torch.Tensor]:
    """Build atom-level features from a possibly cropped ``tokens`` list and ``structure``."""
    from bionemo_ir.models.boltz2_affinity.const import chirality_type_ids, unk_chirality_type

    unk_chirality = chirality_type_ids[unk_chirality_type]
    n_tokens = len(tokens)
    ensemble_atom_starts = [int(structure.ensemble[int(e)]["atom_coord_idx"]) for e in ensemble_ref_idxs]
    atom_to_token: list[int] = []
    token_to_rep_atom: list[int] = []
    ref_space_uid: list[int] = []
    atom_name_list: list[AtomNameChars] = []
    atom_element_list: list[int] = []
    atom_charge_list: list[float] = []
    atom_conformer_list: list[tuple[float, float, float]] = []
    atom_chirality_list: list[int] = []
    atom_bfactor_list: list[float] = []
    atom_plddt_list: list[float] = []
    resolved_flat: list[bool] = []
    backbone_feat_index: list[int] = []
    frame_data: list[list[int]] = []
    resolved_frame_data: list[bool] = []
    coord_data_list: list[np.ndarray] = []
    disto_coords_list: list[np.ndarray] = []
    old_atom_to_cropped: dict[int, int] = {}
    atom_idx = 0
    chain_res_ids: dict[tuple[int, int], int] = {}
    res_index_to_conf_id: dict[tuple[int, int], int] = {}

    for token_id, token in enumerate(tokens):
        chain_idx, res_id = token.asym_id, token.res_idx
        key = (chain_idx, res_id)
        if key not in chain_res_ids:
            chain_res_ids[key] = len(chain_res_ids)
        new_idx = chain_res_ids[key]

        mol = molecules.get(token.res_name)
        if mol is None:
            raise ValueError(f"Missing molecule for residue: {token.res_name}")
        atom_name_to_ref = {a.GetProp("name"): a for a in mol.GetAtoms()}
        conf_ids = [int(c.GetId()) for c in mol.GetConformers()]
        if key not in res_index_to_conf_id:
            res_index_to_conf_id[key] = int(_python_rng().choice(conf_ids)) if conf_ids else 0
        conformer = mol.GetConformer(res_index_to_conf_id[key])

        start = token.atom_idx
        end = token.atom_idx + token.atom_num
        token_atoms = structure.atoms[start:end]

        for local_i, a in enumerate(token_atoms):
            old_atom_to_cropped[start + local_i] = atom_idx + local_i
            resolved_flat.append(bool(a.is_present))
            atom_name_list.append(AtomNameChars.from_str(a.name))
            ref_atom = atom_name_to_ref.get(a.name)
            if ref_atom is not None:
                atom_element_list.append(ref_atom.GetAtomicNum())
                atom_charge_list.append(ref_atom.GetFormalCharge())
                pos = conformer.GetAtomPosition(ref_atom.GetIdx())
                atom_conformer_list.append((pos.x, pos.y, pos.z))
                atom_chirality_list.append(chirality_type_ids.get(str(ref_atom.GetChiralTag()), unk_chirality))
            else:
                atom_element_list.append(a.element)
                atom_charge_list.append(a.charge)
                atom_conformer_list.append(a.conformer)
                atom_chirality_list.append(a.chirality)

        ref_space_uid.extend([new_idx] * token.atom_num)
        atom_to_token.extend([token_id] * token.atom_num)
        atom_bfactor_list.extend(structure.bfactor[start:end].tolist())
        atom_plddt_list.extend(structure.plddt[start:end].tolist())

        token_to_rep_atom.append(atom_idx + token.disto_idx - start)
        chain = structure.chains[token.asym_id]

        if chain.mol_type == chain_type_ids["PROTEIN"]:
            for a in token_atoms:
                bi = protein_backbone_atom_index.get(a.name, -1) + 1 if a.name in protein_backbone_atom_index else 0
                backbone_feat_index.append(bi)
        elif chain.mol_type in (chain_type_ids["DNA"], chain_type_ids["RNA"]):
            for a in token_atoms:
                bi = (
                    nucleic_backbone_atom_index.get(a.name, -1) + 1 + len(protein_backbone_atom_index)
                    if a.name in nucleic_backbone_atom_index
                    else 0
                )
                backbone_feat_index.append(bi)
        else:
            backbone_feat_index.extend([0] * token.atom_num)

        token_coords = np.array(
            [structure.coords[ea_start + start : ea_start + end] for ea_start in ensemble_atom_starts],
            dtype=np.float32,
        )
        coord_data_list.append(token_coords)
        disto_coords_list.append(
            np.array(
                [structure.coords[ea_start + token.disto_idx] for ea_start in ensemble_atom_starts],
                dtype=np.float32,
            )
        )

        center_local = max(0, token.center_idx - start)
        if token.atom_num >= 3 and token.res_name in ref_atoms and ref_atoms[token.res_name][:3] == ["N", "CA", "C"]:
            frame_data.append([atom_idx, atom_idx + 1, atom_idx + 2])
        elif (
            token.atom_num >= 3
            and token.res_name in ref_atoms
            and chain.mol_type in (chain_type_ids["DNA"], chain_type_ids["RNA"])
        ):
            try:
                ref = ref_atoms[token.res_name]
                idx_c1 = ref.index("C1'")
                idx_c3 = ref.index("C3'")
                idx_c4 = ref.index("C4'")
                frame_data.append([atom_idx + idx_c1, atom_idx + idx_c3, atom_idx + idx_c4])
            except ValueError:
                c_pos = atom_idx + center_local
                frame_data.append([c_pos, c_pos, c_pos])
        else:
            c_pos = atom_idx + center_local
            frame_data.append([c_pos, c_pos, c_pos])

        resolved_frame_data.append(
            _frame_resolved_mask_oss(token_atoms, chain.mol_type, token.res_name, token.atom_num, token.res_type)
        )
        atom_idx += token.atom_num

    coord_data = np.concatenate(coord_data_list, axis=1)
    frame_data_arr = np.array(frame_data, dtype=np.int64)
    _fill_nonpolymer_frames_cropped(
        tokens=tokens,
        structure=structure,
        coord_data=coord_data,
        resolved_flat=resolved_flat,
        old_atom_to_cropped=old_atom_to_cropped,
        frame_data_arr=frame_data_arr,
        resolved_frame_data=resolved_frame_data,
    )

    frames_expanded = coord_data[0][frame_data_arr]
    v1 = frames_expanded[:, 1] - frames_expanded[:, 0]
    v2 = frames_expanded[:, 1] - frames_expanded[:, 2]
    mask_collinear = _compute_collinear_mask(v1, v2)
    resolved_frame_data_np = np.array([float(x) for x in resolved_frame_data], dtype=np.float32) * mask_collinear

    disto_coords_ensemble = torch.from_numpy(np.stack(disto_coords_list, axis=0)).float().permute(1, 0, 2)
    resolved_mask = torch.tensor(resolved_flat, dtype=torch.float32)
    pad_mask = torch.ones(atom_idx, dtype=torch.float32)
    atom_to_token_t = torch.tensor(atom_to_token, dtype=torch.long)
    token_to_rep_atom_t = torch.tensor(token_to_rep_atom, dtype=torch.long)
    bfactor = torch.tensor(atom_bfactor_list, dtype=torch.float32)
    plddt = torch.tensor(atom_plddt_list, dtype=torch.float32)

    ref_pos = torch.from_numpy(np.array(atom_conformer_list, dtype=np.float32)).float()
    ref_atom_name_chars = torch.from_numpy(np.array(atom_name_list, dtype=np.int32)).long()
    ref_element = torch.from_numpy(np.array(atom_element_list, dtype=np.int64)).long()
    ref_charge = torch.from_numpy(np.array(atom_charge_list, dtype=np.float32)).float()
    ref_chirality = torch.from_numpy(np.array(atom_chirality_list, dtype=np.int64)).long()
    ref_space_uid_arr = np.array(ref_space_uid, dtype=np.int64)
    ref_space_uid_t = torch.from_numpy(ref_space_uid_arr).long()
    coords = torch.from_numpy(coord_data).float()

    order = np.argsort(ref_space_uid_arr, kind="stable")
    boundaries = np.flatnonzero(np.diff(ref_space_uid_arr[order])) + 1
    for group in np.split(order, boundaries):
        if group.size and ref_space_uid_arr[group[0]] >= 0:
            included = torch.from_numpy(group)
            if resolved_mask[included].any():
                ref_pos[included] = _center_random_augmentation(
                    ref_pos[included].unsqueeze(0),
                    resolved_mask[included].unsqueeze(0),
                    s_trans=1.0,
                    augmentation=True,
                    centering=True,
                )[0]

    center = (coords * resolved_mask[None, :, None]).sum(dim=1)
    center = center / resolved_mask.sum().clamp(min=1)
    coords = coords - center[:, None]

    backbone_feat_index_t = one_hot(
        torch.from_numpy(np.array(backbone_feat_index, dtype=np.int64)).long(),
        num_classes=1 + len(protein_backbone_atom_index) + len(nucleic_backbone_atom_index),
    )
    ref_atom_name_chars = one_hot(ref_atom_name_chars, num_classes=64)
    ref_element = one_hot(ref_element, num_classes=num_elements)
    atom_to_token_t = one_hot(atom_to_token_t, num_classes=n_tokens)
    token_to_rep_atom_t = one_hot(token_to_rep_atom_t, num_classes=atom_idx)

    pad_len_atom = ((atom_idx - 1) // atoms_per_window_queries + 1) * atoms_per_window_queries - atom_idx
    if max_atoms is not None:
        pad_len_atom = max_atoms - atom_idx
    if pad_len_atom > 0:
        pad_mask = pad_dim(pad_mask, 0, pad_len_atom)
        ref_pos = pad_dim(ref_pos, 0, pad_len_atom)
        resolved_mask = pad_dim(resolved_mask, 0, pad_len_atom)
        ref_atom_name_chars = pad_dim(ref_atom_name_chars, 0, pad_len_atom)
        ref_element = pad_dim(ref_element, 0, pad_len_atom)
        ref_charge = pad_dim(ref_charge, 0, pad_len_atom)
        ref_chirality = pad_dim(ref_chirality, 0, pad_len_atom)
        backbone_feat_index_t = pad_dim(backbone_feat_index_t, 0, pad_len_atom)
        ref_space_uid_t = pad_dim(ref_space_uid_t, 0, pad_len_atom)
        coords = pad_dim(coords, 1, pad_len_atom)
        atom_to_token_t = pad_dim(atom_to_token_t, 0, pad_len_atom)
        token_to_rep_atom_t = pad_dim(token_to_rep_atom_t, 1, pad_len_atom)
        bfactor = pad_dim(bfactor, 0, pad_len_atom)
        plddt = pad_dim(plddt, 0, pad_len_atom)
        atom_idx += pad_len_atom

    frames_idx = torch.from_numpy(frame_data_arr).long().unsqueeze(0)
    frame_resolved_mask = torch.from_numpy(resolved_frame_data_np).float().unsqueeze(0)
    if max_tokens is not None and n_tokens < max_tokens:
        pl = max_tokens - n_tokens
        disto_coords_ensemble = pad_dim(disto_coords_ensemble, 1, pl)
        frames_idx = pad_dim(frames_idx, 1, pl)
        frame_resolved_mask = pad_dim(frame_resolved_mask, 1, pl)

    return {
        "ref_pos": ref_pos,
        "atom_resolved_mask": resolved_mask,
        "ref_atom_name_chars": ref_atom_name_chars,
        "ref_element": ref_element,
        "ref_charge": ref_charge,
        "ref_chirality": ref_chirality,
        "atom_backbone_feat": backbone_feat_index_t,
        "ref_space_uid": ref_space_uid_t,
        "coords": coords,
        "atom_pad_mask": pad_mask,
        "atom_to_token": atom_to_token_t,
        "token_to_rep_atom": token_to_rep_atom_t,
        "disto_coords_ensemble": disto_coords_ensemble,
        "bfactor": bfactor,
        "plddt": plddt,
        "frames_idx": frames_idx,
        "frame_resolved_mask": frame_resolved_mask,
    }


def process_affinity_msa_features(
    tokens: list[Token],
    structure: Structure,
    msa_parsed_per_chain: list[Any | None] | None = None,
    paired_msa_per_chain: list[Any | None] | None = None,
    max_seqs: int = 16384,
    max_paired: int = 8192,
    max_tokens: int | None = None,
    pad_to_max_seqs: bool = False,
    affinity: bool = False,
) -> dict[str, torch.Tensor]:
    """Build crop-aware MSA feature tensors, or ``profile_affinity`` / ``deletion_mean_affinity``."""
    num_tokens_out = len(tokens)
    if affinity:
        max_seqs = 1
        max_paired = 1

    surviving_asym_ids: list[int] = []
    tokens_by_asym: dict[int, list[Token]] = {}
    for t in tokens:
        if t.asym_id not in tokens_by_asym:
            surviving_asym_ids.append(t.asym_id)
            tokens_by_asym[t.asym_id] = []
        tokens_by_asym[t.asym_id].append(t)

    chain_query_res: dict[int, list[int]] = {}
    for chain in structure.chains:
        c_res = structure.residues[chain.res_idx : chain.res_idx + chain.res_num]
        chain_query_res[chain.asym_id] = [r.res_type for r in c_res]

    if msa_parsed_per_chain is None or (hasattr(msa_parsed_per_chain, "__len__") and len(msa_parsed_per_chain) == 0):
        default_q = [t.res_type for t in tokens] if num_tokens_out > 0 else None
        msa, deletion, paired, _ = _msa_from_parsed(None, num_tokens_out, prot_letter_to_token, default_query=default_q)
    else:
        chain_visited: dict[int, set[str]] = {aid: set() for aid in surviving_asym_ids}
        paired_parts_msa: dict[int, torch.Tensor] = {}
        paired_parts_del: dict[int, torch.Tensor] = {}
        n_taxonomy_pairs = 0
        if not affinity and paired_msa_per_chain is not None and len(paired_msa_per_chain) > 0:
            for aid in surviving_asym_ids:
                L_chain = len(chain_query_res[aid])
                pp = paired_msa_per_chain[aid] if aid < len(paired_msa_per_chain) else None
                pm, pd, _, _ = _msa_from_parsed(
                    pp,
                    L_chain,
                    prot_letter_to_token,
                    default_query=chain_query_res[aid],
                    visited=chain_visited[aid],
                )
                paired_parts_msa[aid] = pm
                paired_parts_del[aid] = pd
            n_taxonomy_pairs = max((pm.shape[0] - 1 for pm in paired_parts_msa.values()), default=0)

        parts_msa: dict[int, torch.Tensor] = {}
        parts_del: dict[int, torch.Tensor] = {}
        for aid in surviving_asym_ids:
            L_chain = len(chain_query_res[aid])
            mp = None if affinity else (msa_parsed_per_chain[aid] if aid < len(msa_parsed_per_chain) else None)
            n_paired_body = (paired_parts_msa[aid].shape[0] - 1) if aid in paired_parts_msa else 0
            limit = 0 if affinity else max(max_seqs - 1 - n_paired_body, 0)
            m, d, _, _ = _msa_from_parsed(
                mp,
                L_chain,
                prot_letter_to_token,
                default_query=chain_query_res[aid],
                visited=chain_visited[aid],
                limit=limit,
            )
            parts_msa[aid] = m
            parts_del[aid] = d

        has_query_self_pair = not affinity and n_taxonomy_pairs > 0 and min(max_paired, max_seqs) > 1
        paired_header_rows = 1 + int(has_query_self_pair)
        n_taxonomy_pairs = (
            0
            if affinity
            else min(
                n_taxonomy_pairs,
                max(max_paired - paired_header_rows, 0),
                max(max_seqs - paired_header_rows, 0),
            )
        )

        body_msa: dict[int, torch.Tensor] = {}
        body_del: dict[int, torch.Tensor] = {}
        for aid in surviving_asym_ids:
            parts = []
            parts_d = []
            if aid in paired_parts_msa and paired_parts_msa[aid].shape[0] > 1:
                parts.append(paired_parts_msa[aid][1:])
                parts_d.append(paired_parts_del[aid][1:])
            if parts_msa[aid].shape[0] > 1:
                parts.append(parts_msa[aid][1:])
                parts_d.append(parts_del[aid][1:])
            if parts:
                body_msa[aid] = torch.cat(parts, dim=0)
                body_del[aid] = torch.cat(parts_d, dim=0)
            else:
                L_chain = len(chain_query_res[aid])
                body_msa[aid] = torch.zeros((0, L_chain), dtype=torch.long)
                body_del[aid] = torch.zeros((0, L_chain), dtype=torch.float32)

        max_non_query = max((b.shape[0] for b in body_msa.values()), default=0)
        n_header = 1 + (1 if has_query_self_pair else 0) + n_taxonomy_pairs
        max_unpaired = max(max_seqs - n_header, 0)
        max_non_query = min(max_non_query, max_unpaired)
        total_rows = n_header + max_non_query

        gap_id = token_ids["-"]
        msa = torch.full((total_rows, num_tokens_out), gap_id, dtype=torch.long)
        deletion = torch.zeros(total_rows, num_tokens_out, dtype=torch.float32)
        paired = torch.zeros(total_rows, num_tokens_out, dtype=torch.float32)

        chain_has_msa = {
            aid: (
                aid < len(msa_parsed_per_chain)
                and msa_parsed_per_chain[aid] is not None
                and bool(msa_parsed_per_chain[aid].get("raw"))
            )
            or (
                paired_msa_per_chain is not None
                and aid < len(paired_msa_per_chain)
                and paired_msa_per_chain[aid] is not None
                and bool(paired_msa_per_chain[aid].get("raw"))
            )
            for aid in surviving_asym_ids
        }

        col = 0
        for aid in surviving_asym_ids:
            c_tokens = tokens_by_asym[aid]
            L_tok = len(c_tokens)
            res_idx_sel = torch.tensor([t.res_idx for t in c_tokens], dtype=torch.long)

            msa[0, col : col + L_tok] = parts_msa[aid][0, res_idx_sel]
            deletion[0, col : col + L_tok] = parts_del[aid][0, res_idx_sel]
            paired[0, col : col + L_tok] = 1.0

            r_off = 1
            if has_query_self_pair:
                if chain_has_msa[aid]:
                    msa[r_off, col : col + L_tok] = parts_msa[aid][0, res_idx_sel]
                    deletion[r_off, col : col + L_tok] = parts_del[aid][0, res_idx_sel]
                    paired[r_off, col : col + L_tok] = 1.0
                r_off += 1

            if aid in paired_parts_msa:
                pm = paired_parts_msa[aid]
                pd = paired_parts_del[aid]
                n_avail = pm.shape[0] - 1
                for j in range(n_taxonomy_pairs):
                    if j < n_avail:
                        msa[r_off + j, col : col + L_tok] = pm[1 + j, res_idx_sel]
                        deletion[r_off + j, col : col + L_tok] = pd[1 + j, res_idx_sel]
                        paired[r_off + j, col : col + L_tok] = 1.0
            r_off += n_taxonomy_pairs

            n_body = min(body_msa[aid].shape[0], max_non_query)
            if n_body > 0:
                msa[r_off : r_off + n_body, col : col + L_tok] = body_msa[aid][:n_body, res_idx_sel]
                deletion[r_off : r_off + n_body, col : col + L_tok] = body_del[aid][:n_body, res_idx_sel]
            col += L_tok

    msa_mask = torch.ones_like(msa, dtype=torch.float32)
    profile = msa_profile(msa, num_tokens)
    has_deletion = deletion > 0
    deletion_val = np.pi / 2 * np.arctan(deletion.numpy() / 3)
    deletion_val = torch.from_numpy(deletion_val.astype(np.float32))
    deletion_mean = deletion_val.mean(dim=0)

    if pad_to_max_seqs and msa.shape[0] < max_seqs:
        pl = max_seqs - msa.shape[0]
        msa = pad_dim(msa, 0, pl, token_ids["-"])
        paired = pad_dim(paired, 0, pl)
        msa_mask = pad_dim(msa_mask, 0, pl)
        has_deletion = pad_dim(has_deletion.float(), 0, pl).bool()
        deletion_val = pad_dim(deletion_val, 0, pl)
        deletion_mean = pad_dim(deletion_mean.unsqueeze(0), 0, pl).squeeze(0)
    if max_tokens is not None and num_tokens_out < max_tokens:
        pl = max_tokens - num_tokens_out
        msa = pad_dim(msa, 1, pl, token_ids["-"])
        paired = pad_dim(paired, 1, pl)
        msa_mask = pad_dim(msa_mask, 1, pl)
        has_deletion = pad_dim(has_deletion.float(), 1, pl).bool()
        deletion_val = pad_dim(deletion_val, 1, pl)
        profile = pad_dim(profile, 0, pl)
        deletion_mean = pad_dim(deletion_mean, 0, pl)

    if affinity:
        return {
            "deletion_mean_affinity": deletion_mean,
            "profile_affinity": profile,
        }
    return {
        "msa": msa,
        "msa_paired": paired,
        "deletion_value": deletion_val,
        "has_deletion": has_deletion,
        "deletion_mean": deletion_mean,
        "profile": profile,
        "msa_mask": msa_mask,
    }


_PASSTHROUGH_KEYS = ("atom_to_token", "affinity_token_mask", "token_pad_mask")


def _parse_msa_entry(msa_data: Any, input_root: Path | None = None) -> MSAParsed:
    if isinstance(msa_data, Mapping) and ("sequences" in msa_data or "raw" in msa_data):
        return MSAParsed(
            sequences=list(msa_data.get("sequences") or []),
            raw=list(msa_data.get("raw") or []),
            descriptions=msa_data.get("descriptions"),
            comments=msa_data.get("comments"),
        )
    content = msa_data.get("content") if isinstance(msa_data, Mapping) else None
    if content is None and isinstance(msa_data, Mapping) and msa_data.get("path") is not None:
        resolved = resolve_input_path(str(msa_data["path"]), input_root)
        content = Path(resolved).read_text()
    if content is None:
        raise ValueError("MSA entry must provide 'content', 'path', or parsed 'sequences'/'raw'")
    fmt = msa_data.get("format", "a3m") if isinstance(msa_data, Mapping) else "a3m"
    if fmt != "a3m":
        raise ValueError(f"Unsupported MSA format {fmt!r}; only 'a3m' is supported")
    return parse_a3m_content(StringIO(content))


def _coerce_polymer_parsed(poly: Mapping[str, Any], input_root: Path | None = None) -> PolymerParsed:
    normalized = Polymer(**dict(poly))
    ptype = PolymerType(normalized["polymer_type"])
    msas_raw = normalized.get("msas")
    msas_parsed = None
    if msas_raw:
        msas_parsed = [_parse_msa_entry(m, input_root=input_root) for m in msas_raw]
        for msa in msas_parsed:
            for row_idx, seq in enumerate(msa.get("raw") or [], start=1):
                Polymer.validate_msa_row(ptype, normalized.get("chain_id"), row_idx, seq)
    paired_raw = normalized.get("paired_msas")
    paired_parsed = None
    if paired_raw:
        paired_parsed = [_parse_msa_entry(m, input_root=input_root) for m in paired_raw]
        for msa in paired_parsed:
            for row_idx, seq in enumerate(msa.get("raw") or [], start=1):
                Polymer.validate_msa_row(ptype, normalized.get("chain_id"), row_idx, seq)
    return PolymerParsed(
        polymer_type=normalized["polymer_type"],
        chain_id=normalized.get("chain_id"),
        sequence=normalized.get("sequence"),
        msas=msas_parsed,
        paired_msas=paired_parsed,
        templates=normalized.get("templates"),
        modifications=normalized.get("modifications"),
        cyclic=bool(normalized.get("cyclic")),
    )


def _normalize_to_parsed(
    item: Any,
    *,
    default_affinity_binder: str | None = None,
    input_root: Path | None = None,
) -> dict[str, Any]:
    """Convert any supported request / candidate / folding output into an affinity-ready ``parsed`` dict."""
    from .structure import extract_coords_from_folding_output

    if isinstance(item, ScoringRequest):
        raw = item.model_dump()
    elif isinstance(item, FoldingOutput):
        raw = {"structure": item}
    elif isinstance(item, Mapping):
        raw = dict(item)
    else:
        raise TypeError(f"Boltz2AffinityFeaturizer cannot featurize item of type {type(item).__name__}")

    # Merge any conditioning carried from upstream stages (e.g. Cascade / EngineScorer).
    conditioning = raw.get(CONDITIONING_COLUMN) or raw.get("conditioning")
    if isinstance(conditioning, Mapping):
        for key in ("parsed", "record", "affinity_binder", "options"):
            if key not in raw and key in conditioning:
                raw[key] = conditioning[key]

    # Detect FoldingOutput passed directly as the mapping payload from an upstream folding step.
    structure = raw.get("structure")
    if structure is None and "atom_positions" in raw and "atom_mask" in raw and "residue_indices" in raw:
        structure = raw

    options = raw.get("options") if isinstance(raw.get("options"), Mapping) else {}
    binder = (
        raw.get("affinity_binder") or options.get("binder") or options.get("affinity_binder") or default_affinity_binder
    )

    rec = raw.get("record")
    source = rec if isinstance(rec, Mapping) else raw
    request_constraints = normalize_constraints(source.get("constraints") or raw.get("constraints"))
    if isinstance(raw.get("parsed"), Mapping):
        parsed = deepcopy(dict(raw["parsed"]))
        # Keep the constraints ``parsed`` already carries and add the request's own.
        merged = list(normalize_constraints(parsed.get("constraints")) or [])
        merged += [c for c in request_constraints or [] if c not in merged]
        parsed["constraints"] = merged or None
    else:
        if binder is None:
            rec_opts = source.get("options") if isinstance(source.get("options"), Mapping) else {}
            binder = source.get("affinity_binder") or rec_opts.get("binder") or rec_opts.get("affinity_binder")
        polymers_in = source.get("polymers")
        polymers_parsed = (
            [_coerce_polymer_parsed(p, input_root=input_root) for p in polymers_in] if polymers_in is not None else None
        )
        parsed = dict(
            InputParsed(
                input_id=str(source.get("input_id") or raw.get("example_id") or "scoring"),
                polymers=polymers_parsed,
                # The request's pocket, contact and bond constraints condition the affinity trunk too.
                constraints=request_constraints,
            )
        )

    if binder is not None:
        parsed["affinity_binder"] = str(binder)
    if structure is not None:
        parsed["structure"] = structure
        if "atom_positions" in structure and "atom_mask" in structure:
            parsed["_coords_overlay"] = extract_coords_from_folding_output(structure)
    for path_key in ("structure_path", "structure_text"):
        val = raw.get(path_key)
        if val is None and isinstance(raw.get("record"), Mapping):
            val = raw["record"].get(path_key)
        if val is not None:
            parsed[path_key] = val
    return parsed


class Boltz2AffinityFeaturizer:
    """Callable featurizer wiring Boltz-2 Affinity :class:`Tokenizer` and :class:`FeatureFactory`."""

    def __init__(
        self,
        *,
        metadata: dict[str, Any] | None = None,
        crop: bool = True,
        neighborhood_size: int = 10,
        max_tokens_protein: int = 200,
        max_tokens: int = 256,
        max_atoms: int = 2048,
        affinity_binder: str | None = None,
        input_root: str | Path | None = None,
    ) -> None:
        from .feature_context import Boltz2AffinityContextGenerator
        from .feature_factory import FeatureFactory
        from .tokenizer import Tokenizer

        resolved_meta = metadata if metadata is not None else hubs_load_metadata(ScoreSupMat.Boltz2Affinity)
        self.metadata = dict(resolved_meta)
        self.crop = crop
        self.default_affinity_binder = affinity_binder
        self.input_root = None if input_root is None else Path(input_root).expanduser().resolve()

        self.tokenizer = Tokenizer()
        self.feature_factory = FeatureFactory()
        self.context_gen = Boltz2AffinityContextGenerator(
            metadata=self.metadata,
            crop=crop,
            neighborhood_size=neighborhood_size,
            max_tokens_protein=max_tokens_protein,
            max_tokens=max_tokens,
            max_atoms=max_atoms,
            input_root=self.input_root,
        )
        self.feature_gens = [spec.functor(**spec.kwargs) for spec in self.feature_factory.feature_generator_specs]
        self.collators = [spec.functor(**spec.kwargs) for spec in self.feature_factory.feature_collator_specs]

    def __call__(
        self,
        item: Any,
        example_id: str | None = None,
        *,
        context: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if isinstance(item, Mapping) and all(k in item for k in _PASSTHROUGH_KEYS):
            return dict(item)

        seed = None
        if context is not None and context.get(RANDOM_SEED_COLUMN) is not None:
            seed = context[RANDOM_SEED_COLUMN]
        elif isinstance(item, Mapping) and item.get(RANDOM_SEED_COLUMN) is not None:
            seed = item[RANDOM_SEED_COLUMN]

        parsed = _normalize_to_parsed(
            item,
            default_affinity_binder=self.default_affinity_binder,
            input_root=self.input_root,
        )
        if example_id and not parsed.get("input_id"):
            parsed["input_id"] = example_id

        init_ctx: dict[str, Any] = {}
        if seed is not None:
            init_ctx[RANDOM_SEED_COLUMN] = coerce_seed(seed)
        if self.feature_factory.pre_init is not None:
            init_ctx = self.feature_factory.pre_init(context=init_ctx)

        with _feature_rng(init_ctx.get("_rng")):
            row = self.context_gen(parsed=parsed)
            merged_feats: dict[str, Any] = {}
            feat_ctx = {**init_ctx, "_row": row}
            for gen in self.feature_gens:
                if gen.is_enabled():
                    merged_feats = self.feature_factory.features_merger_func(
                        contexts=merged_feats,
                        features={gen.name: gen(merged_feats, feat_ctx)},
                    )
            for collator in self.collators:
                if collator.is_enabled():
                    merged_feats = collator(merged_feats, feat_ctx)

        if RANDOM_SEED_COLUMN in init_ctx:
            merged_feats[RANDOM_SEED_COLUMN] = init_ctx[RANDOM_SEED_COLUMN]
        return merged_feats


__all__ = [
    "Boltz2AffinityFeaturizer",
    "load_dummy_templates_features",
    "process_affinity_atom_features",
    "process_affinity_msa_features",
    "process_affinity_token_features",
    "process_chain_feature_constraints",
    "process_contact_feature_constraints",
    "process_ensemble_features",
    "process_residue_constraint_features",
]
