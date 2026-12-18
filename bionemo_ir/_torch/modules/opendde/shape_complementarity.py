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
"""OpenDDE shape complementarity (``opendde/model/shape_complementarity.py``), inference path.

A parameter-free score of how well cross-chain protein interfaces face each other: each token's surface normal is
the gradient of its own chain's Gaussian atom density at the token center; a cross-chain token pair scores
``facing * opposite * gap * anti_clash``, pooled per token by a distance softmax over its partners. The token
pairs run in chunks of ``pair_chunk_size`` rows as the original does, so the pair sums and the running top-k
reduce in its order. The original's gradient checkpointing (training only) is left out.
"""

from __future__ import annotations

from typing import Any

import torch

# ``opendde/data/tokenizer.py`` STRUCTURAL_TOKEN_ROLES.
STRUCTURAL_TOKEN_ROLES = {
    "atom": 0,
    "protein_bb": 1,
    "protein_sc": 2,
    "dna_bb": 3,
    "dna_base": 4,
    "rna_bb": 5,
    "rna_base": 6,
}
_PAIR_TOPK = 32


def _to_bool_mask(mask: torch.Tensor | None, n_atom: int, device: torch.device) -> torch.Tensor:
    if mask is None:
        return torch.ones(n_atom, dtype=torch.bool, device=device)
    return mask.to(device=device, dtype=torch.bool)


def _token_sum(values: torch.Tensor, atom_to_token_idx: torch.Tensor, n_token: int) -> torch.Tensor:
    """Per-token sum of ``[..., N_atom, *]`` values over the atom axis (``scatter(reduce="sum")``)."""
    dim = values.ndim - 1 if values.ndim == atom_to_token_idx.ndim else values.ndim - 2
    shape = list(values.shape)
    shape[dim] = n_token
    return values.new_zeros(shape).index_add_(dim, atom_to_token_idx, values)


def _select_rep_atoms(
    feats: dict[str, Any], atom_to_token_idx: torch.Tensor, n_token: int, is_structural: bool
) -> torch.Tensor:
    """Representative atom indices in token order for the first valid rep-atom mask."""
    keys = (
        ("structural_distogram_rep_atom_mask", "distogram_rep_atom_mask")
        if is_structural
        else ("distogram_rep_atom_mask", "structural_distogram_rep_atom_mask")
    )
    expected = torch.arange(n_token, device=atom_to_token_idx.device)
    checked = []
    for key in keys:
        if key not in feats:
            continue
        mask = feats[key].to(device=atom_to_token_idx.device).bool()
        checked.append(key)
        if mask.ndim != 1 or mask.shape[0] != atom_to_token_idx.shape[0]:
            continue
        rep_atom = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if rep_atom.numel() != n_token:
            continue
        sorted_tokens, order = torch.sort(atom_to_token_idx.index_select(0, rep_atom))
        if torch.equal(sorted_tokens, expected):
            return rep_atom.index_select(0, order)
    raise ValueError(
        f"Could not resolve representative atom mask for shape complementarity with n_token={n_token}; "
        f"checked={checked}"
    )


def _residue_protein_token_mask(feats: dict[str, Any], atom_to_token_idx: torch.Tensor, n_token: int) -> torch.Tensor:
    """Protein tokens with more than one atom and no ligand / nucleic atom."""
    if "is_protein_token" in feats and feats["is_protein_token"].shape[0] == n_token:
        return feats["is_protein_token"].to(device=atom_to_token_idx.device, dtype=torch.bool)

    def token_any(name: str) -> torch.Tensor:
        flag = feats[name].to(device=atom_to_token_idx.device, dtype=torch.float32)
        return _token_sum(flag, atom_to_token_idx, n_token) > 0.5

    atom_count = _token_sum(torch.ones_like(atom_to_token_idx, dtype=torch.float32), atom_to_token_idx, n_token)
    return (
        token_any("is_protein")
        & ~token_any("is_ligand")
        & ~token_any("is_dna")
        & ~token_any("is_rna")
        & (atom_count > 1)
    )


def _masked_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int, eps: float) -> torch.Tensor:
    masked = torch.where(mask, logits, torch.full_like(logits, torch.finfo(logits.dtype).min))
    peak = masked.amax(dim=dim, keepdim=True)
    peak = torch.where(mask.any(dim=dim, keepdim=True), peak, torch.zeros_like(peak))
    exp = torch.where(mask, torch.exp(masked - peak), torch.zeros_like(logits))
    denom = exp.sum(dim=dim, keepdim=True).clamp_min(eps)
    return torch.where(mask, exp / denom, torch.zeros_like(logits))


@torch.no_grad()
def compute_shape_complementarity_fields(
    coordinate: torch.Tensor,
    feats: dict[str, Any],
    atom_mask: torch.Tensor | None = None,
    density_sigma: float = 1.5,
    interface_cutoff: float = 12.0,
    gap_mean: float = 4.0,
    gap_scale: float = 2.0,
    clash_distance: float = 2.0,
    clash_scale: float = 0.5,
    pool_temperature: float = 25.0,
    normal_strength_min: float = 1e-3,
    pair_chunk_size: int | None = 128,
    eps: float = 1e-6,
) -> dict[str, torch.Tensor]:
    """Shape complementarity of ``coordinate`` ``[..., N_atom, 3]`` on the token space of ``feats`` (unbatched).

    Returns ``shape_comp_token`` / ``shape_comp_token_mask`` ``[..., N_token]`` and ``shape_comp_global``,
    ``shape_comp_pair_mean``, ``shape_comp_pair_topk_mean``, ``shape_comp_valid_pair_frac`` ``[...]``.
    """
    if coordinate.ndim < 2 or coordinate.shape[-1] != 3:
        raise ValueError(f"coordinate must have shape [..., N_atom, 3]; got {tuple(coordinate.shape)}")
    device = coordinate.device
    n_token = int(feats["token_index"].shape[-1])
    atom_to_token_idx = feats["atom_to_token_idx"].to(device=device, dtype=torch.long)
    if int(atom_to_token_idx.max()) + 1 != n_token:
        raise ValueError(f"atom_to_token_idx does not match active token space: n_token={n_token}")
    token_asym_id = feats["asym_id"].to(device=device, dtype=torch.long)
    role_id = feats.get("subtoken_role_id")
    is_structural = role_id is not None and role_id.ndim == 1 and role_id.shape[0] == n_token
    rep_atom = _select_rep_atoms(feats, atom_to_token_idx, n_token, is_structural)
    if is_structural:
        role_id = role_id.to(device=device, dtype=torch.long)
        if "structural_is_protein_token" in feats and feats["structural_is_protein_token"].shape[0] == n_token:
            is_protein_token = feats["structural_is_protein_token"].to(device=device, dtype=torch.bool)
        else:
            is_protein_token = (role_id == STRUCTURAL_TOKEN_ROLES["protein_bb"]) | (
                role_id == STRUCTURAL_TOKEN_ROLES["protein_sc"]
            )
    else:
        is_protein_token = _residue_protein_token_mask(feats, atom_to_token_idx, n_token)

    coord = coordinate.float()
    prefix_ndim = coord.ndim - 2
    prefix_shape = coord.shape[:-2]
    atom_mask = _to_bool_mask(atom_mask, coord.shape[-2], device)
    atom_mask_float = atom_mask.to(coord.dtype)

    # Representative atoms in token order.
    rep_center = coord.index_select(-2, rep_atom)
    rep_valid = atom_mask.index_select(0, rep_atom)
    if is_structural:
        # Protein side-chain tokens sit at the mean of their supervised atoms.
        supervised_count = _token_sum(atom_mask_float, atom_to_token_idx, n_token)
        supervised_center = _token_sum(
            coord * atom_mask_float.unsqueeze(-1), atom_to_token_idx, n_token
        ) / supervised_count.clamp_min(1.0).unsqueeze(-1)
        sidechain = role_id == STRUCTURAL_TOKEN_ROLES["protein_sc"]
        token_center = torch.where(sidechain.reshape((1,) * prefix_ndim + (n_token, 1)), supervised_center, rep_center)
        center_valid = torch.where(sidechain, supervised_count > 0, rep_valid)
    else:
        token_center = rep_center
        center_valid = rep_valid

    chunk = n_token if pair_chunk_size is None or int(pair_chunk_size) <= 0 else min(int(pair_chunk_size), n_token)
    atom_asym_id = token_asym_id.index_select(0, atom_to_token_idx)
    same_chain_atom = (token_asym_id[:, None] == atom_asym_id[None, :]) & atom_mask[None, :]

    # Surface normals: the gradient of the token's own-chain Gaussian atom density.
    two_var = 2.0 * density_sigma * density_sigma
    gradients = []
    for start in range(0, n_token, chunk):
        center = token_center[..., start : start + chunk, :]
        delta = center.unsqueeze(-2) - coord.unsqueeze(-3)
        weight = torch.exp(-torch.sum(delta * delta, dim=-1) / two_var)
        weight = weight * same_chain_atom[start : start + chunk].reshape(
            (1,) * prefix_ndim + (center.shape[-2], coord.shape[-2])
        ).to(coord.dtype)
        gradients.append((weight.unsqueeze(-1) * delta).sum(dim=-2) / (density_sigma * density_sigma))
    gradient = torch.cat(gradients, dim=-2)
    normal_strength = torch.linalg.vector_norm(gradient, dim=-1)
    token_normal = gradient / normal_strength.clamp_min(eps).unsqueeze(-1)
    token_valid = (center_valid & is_protein_token).reshape((1,) * prefix_ndim + (n_token,)) & (
        normal_strength > normal_strength_min
    )

    flat_prefix = 1
    for size in prefix_shape:
        flat_prefix *= int(size)
    pair_count = coord.new_zeros(prefix_shape)
    pair_sum = coord.new_zeros(prefix_shape)
    topk_values = coord.new_full((flat_prefix, _PAIR_TOPK), -torch.inf)
    token_scores, token_masks = [], []
    for start in range(0, n_token, chunk):
        end = min(start + chunk, n_token)
        rows = end - start
        center = token_center[..., start:end, :]
        normal_i = token_normal[..., start:end, :].unsqueeze(-2)
        delta = token_center.unsqueeze(-3) - center.unsqueeze(-2)
        dist = torch.linalg.vector_norm(delta, dim=-1)
        unit = delta / dist.clamp_min(eps).unsqueeze(-1)
        normal_j = token_normal.unsqueeze(-3)
        facing = torch.relu(torch.sum(normal_i * unit, dim=-1)) * torch.relu(torch.sum(normal_j * (-unit), dim=-1))
        opposite = 0.5 * (1.0 - torch.sum(normal_i * normal_j, dim=-1))
        gap = torch.exp(-(((dist - gap_mean) / gap_scale) ** 2))
        anti_clash = 1.0 - torch.sigmoid((clash_distance - dist) / clash_scale)
        cross_chain = token_asym_id[start:end, None] != token_asym_id[None, :]
        pair_mask = (
            token_valid[..., start:end].unsqueeze(-1)
            & token_valid.unsqueeze(-2)
            & cross_chain.reshape((1,) * prefix_ndim + (rows, n_token))
            & (dist <= interface_cutoff)
        )
        pair_score = torch.where(pair_mask, facing * opposite * gap * anti_clash, torch.zeros_like(dist))

        weight = _masked_softmax(-(dist * dist) / pool_temperature, pair_mask, dim=-1, eps=eps)
        token_mask = pair_mask.any(dim=-1)
        token_score = torch.sum(weight * pair_score, dim=-1)
        token_scores.append(torch.where(token_mask, token_score, torch.zeros_like(token_score)))
        token_masks.append(token_mask)

        pair_mask_float = pair_mask.to(coord.dtype)
        pair_sum = pair_sum + (pair_score * pair_mask_float).sum(dim=(-2, -1))
        pair_count = pair_count + pair_mask_float.sum(dim=(-2, -1))
        flat_score = pair_score.reshape(flat_prefix, rows * n_token)
        flat_mask = pair_mask.reshape(flat_prefix, rows * n_token)
        masked_score = torch.where(flat_mask, flat_score, -torch.inf)
        chunk_topk = torch.topk(masked_score, k=min(_PAIR_TOPK, masked_score.shape[-1]), dim=-1).values
        topk_values = torch.topk(torch.cat([topk_values, chunk_topk], dim=-1), k=_PAIR_TOPK, dim=-1).values

    token_score = torch.cat(token_scores, dim=-1)
    token_mask = torch.cat(token_masks, dim=-1)
    global_score = torch.sum(token_score, dim=-1) / token_mask.to(coord.dtype).sum(dim=-1).clamp_min(1.0)
    global_score = torch.where(token_mask.any(dim=-1), global_score, torch.zeros_like(global_score))
    pair_mean = torch.where(pair_count > 0, pair_sum / pair_count.clamp_min(1.0), torch.zeros_like(pair_sum))
    finite = torch.isfinite(topk_values)
    pair_topk_mean = torch.where(
        finite.any(dim=-1),
        torch.where(finite, topk_values, torch.zeros_like(topk_values)).sum(dim=-1)
        / finite.to(coord.dtype).sum(dim=-1).clamp_min(1.0),
        torch.zeros(flat_prefix, dtype=coord.dtype, device=coord.device),
    ).reshape(prefix_shape)
    return {
        "shape_comp_token": token_score,
        "shape_comp_token_mask": token_mask,
        "shape_comp_global": global_score,
        "shape_comp_pair_mean": pair_mean,
        "shape_comp_pair_topk_mean": pair_topk_mean,
        "shape_comp_valid_pair_frac": pair_count / float(max(n_token * n_token, 1)),
        "normal_strength": normal_strength,
    }


def shape_comp_pred_outputs(shape_comp: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The prediction keys of ``build_shape_comp_pred_outputs`` (without the debug pair map)."""
    return {
        "shape_comp_token_pred": shape_comp["shape_comp_token"],
        "shape_comp_global_pred": shape_comp["shape_comp_global"],
        "shape_comp_token_mask": shape_comp["shape_comp_token_mask"],
        "shape_comp_pair_mean_pred": shape_comp["shape_comp_pair_mean"],
        "shape_comp_pair_topk_mean_pred": shape_comp["shape_comp_pair_topk_mean"],
        "shape_comp_valid_pair_frac_pred": shape_comp["shape_comp_valid_pair_frac"],
    }
