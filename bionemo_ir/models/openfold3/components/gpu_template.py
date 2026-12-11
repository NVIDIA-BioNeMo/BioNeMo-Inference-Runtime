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
"""On-device OpenFold3 template distogram & unit-vector materialization.

Replaces the 1.2 GB CPU ``template_distogram`` (``[T, N, N, 39]``) and
``template_unit_vector`` (``[T, N, N, 3]``) wire tensors with compact 250 KB
precursor coordinates (``template_pseudo_beta_coords`` ``[T, N, 3]`` and
``template_backbone_frame_coords`` ``[T, N, 3, 3]``), expanding them once on
the model's device inside ``OpenFold3.feature_extraction()`` before the recycle
loop (and releasing them before diffusion).
"""

from __future__ import annotations

import os
from typing import Any

import torch

from bionemo_ir.models.openfold3.const import (
    TEMPLATE_DISTOGRAM_INF_VALUE,
    TEMPLATE_DISTOGRAM_MAX_BIN,
    TEMPLATE_DISTOGRAM_MIN_BIN,
    TEMPLATE_DISTOGRAM_N_BINS,
)

TEMPLATE_PB_COORDS_KEY = "template_pseudo_beta_coords"
TEMPLATE_BB_COORDS_KEY = "template_backbone_frame_coords"

_ENV_VAR = "BIOIR_OF3_GPU_TEMPLATE"
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})


def gpu_template_enabled() -> bool:
    """Return True when OpenFold3 compact GPU template materialization is enabled (default: True)."""
    raw = os.environ.get(_ENV_VAR)
    if raw is None:
        return True
    return raw.strip().lower() not in _FALSE_VALUES


def _rot3_from_two_vectors_gpu(e0: torch.Tensor, e1: torch.Tensor) -> torch.Tensor:
    eps = 1e-12
    x = e0 / e0.norm(dim=-1, keepdim=True).clamp_min(eps)
    dot = (e1 * x).sum(dim=-1, keepdim=True)
    y = e1 - dot * x
    y = y / y.norm(dim=-1, keepdim=True).clamp_min(eps)
    z = torch.cross(x, y, dim=-1)
    return torch.stack([x, y, z], dim=-1)


def materialize_of3_template_pair_features(
    batch: dict[str, Any],
    *,
    min_bin: float = TEMPLATE_DISTOGRAM_MIN_BIN,
    max_bin: float = TEMPLATE_DISTOGRAM_MAX_BIN,
    n_bins: int = TEMPLATE_DISTOGRAM_N_BINS,
    inf_value: float = TEMPLATE_DISTOGRAM_INF_VALUE,
) -> dict[str, Any]:
    """Compute ``template_distogram`` and ``template_unit_vector`` on ``batch``'s device.

    Accepts either batched ``[B, T, N, ...]`` or unbatched ``[T, N, ...]`` tensors.
    Returns a shallow copy of ``batch`` carrying ``template_distogram`` and
    ``template_unit_vector`` (and dropping the compact precursor keys so downstream
    CUDA graphs see the exact canonical key set).
    """
    if "template_distogram" in batch and "template_unit_vector" in batch:
        return batch
    if TEMPLATE_PB_COORDS_KEY not in batch or TEMPLATE_BB_COORDS_KEY not in batch:
        return batch

    pb_coords: torch.Tensor = batch[TEMPLATE_PB_COORDS_KEY]
    bb_coords: torch.Tensor = batch[TEMPLATE_BB_COORDS_KEY]
    pb_mask: torch.Tensor = batch["template_pseudo_beta_mask"]
    bb_mask: torch.Tensor = batch["template_backbone_frame_mask"]
    asym_id: torch.Tensor = batch["asym_id"]

    unbatched = pb_coords.ndim == 3
    if unbatched:
        pb_coords = pb_coords.unsqueeze(0)
        bb_coords = bb_coords.unsqueeze(0)
        pb_mask = pb_mask.unsqueeze(0)
        bb_mask = bb_mask.unsqueeze(0)
        asym_id = asym_id.unsqueeze(0)

    B, T, N, _ = pb_coords.shape
    device = pb_coords.device

    with torch.no_grad():
        # Inter/intra-chain pair mask [B, 1, N, N, 1]
        mc_pair = (asym_id[:, :, None] == asym_id[:, None, :]).to(dtype=torch.float32)[:, None, :, :, None]

        # 1. Template distogram [B, T, N, N, n_bins]
        has_pb = bool(pb_mask.any().item())
        if not has_pb:
            distogram = torch.zeros((B, T, N, N, n_bins), dtype=torch.float32, device=device)
        else:
            # Match CPU float64 bin edges and exact strict inequalities (lower < d2 < upper).
            lower = torch.linspace(min_bin, max_bin, n_bins, dtype=torch.float64, device=device) ** 2
            upper = torch.cat([lower[1:], torch.tensor([inf_value], dtype=torch.float64, device=device)])
            distogram = torch.zeros((B, T, N, N, n_bins), dtype=torch.float32, device=device)
            # Compute per active (b, t) slot to keep peak scratch memory tiny and skip empty slots.
            for b in range(B):
                pair_b = mc_pair[b, 0, :, :, 0]  # [N, N]
                for t in range(T):
                    m_bt = pb_mask[b, t]
                    if not bool(m_bt.any().item()):
                        continue
                    c = pb_coords[b, t].to(dtype=torch.float64)  # [N, 3]
                    diff = c[:, None, :] - c[None, :, :]  # [N, N, 3]
                    d2 = (diff * diff).sum(dim=-1)  # [N, N]
                    idx = torch.searchsorted(lower, d2, right=False) - 1
                    valid = (idx >= 0) & (d2 < upper[idx.clamp(0, n_bins - 1)])
                    valid = valid & (m_bt[:, None] != 0) & (m_bt[None, :] != 0) & (pair_b != 0)
                    slot_out = distogram[b, t]
                    slot_out.scatter_(
                        -1,
                        idx.clamp(0, n_bins - 1).unsqueeze(-1),
                        valid.to(dtype=torch.float32).unsqueeze(-1),
                    )

        # 2. Template unit vector [B, T, N, N, 3]
        has_bb = bool(bb_mask.any().item())
        if not has_bb:
            unit_vector = torch.zeros((B, T, N, N, 3), dtype=torch.float32, device=device)
        else:
            unit_vector = torch.zeros((B, T, N, N, 3), dtype=torch.float32, device=device)
            for b in range(B):
                pair_b = mc_pair[b, 0]  # [N, N, 1]
                for t in range(T):
                    m_bt = bb_mask[b, t]
                    if not bool(m_bt.any().item()):
                        continue
                    c = torch.nan_to_num(bb_coords[b, t].to(dtype=torch.float32), nan=0.0)  # [N, 3, 3]
                    n_xyz = c[:, 0, :]
                    ca_xyz = c[:, 1, :]
                    c_xyz = c[:, 2, :]
                    rot = _rot3_from_two_vectors_gpu(c_xyz - ca_xyz, n_xyz - ca_xyz)  # [N, 3, 3]
                    diff = ca_xyz[None, :, :] - ca_xyz[:, None, :]  # [N_i, N_j, 3]
                    local = torch.einsum("nij,nmj->nmi", rot.transpose(-1, -2), diff)
                    uv = local / local.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                    mask_ij = (m_bt[:, None] * m_bt[None, :]).unsqueeze(-1) * pair_b
                    unit_vector[b, t] = uv * mask_ij

    if unbatched:
        distogram = distogram.squeeze(0)
        unit_vector = unit_vector.squeeze(0)

    out = {k: v for k, v in batch.items() if k not in (TEMPLATE_PB_COORDS_KEY, TEMPLATE_BB_COORDS_KEY)}
    out["template_distogram"] = distogram
    out["template_unit_vector"] = unit_vector
    return out
