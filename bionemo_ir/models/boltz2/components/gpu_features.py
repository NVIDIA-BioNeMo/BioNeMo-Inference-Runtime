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
"""Compact CPU wire representation & on-device GPU expansion for Boltz-2 dense masks.

Replaces the ~575 MB of dense ``int64`` one-hot tensors built on CPU (for a
1,734-token / 13,472-atom complex) with compact integer index tensors (~18 MB
total, ~30x smaller across Ray/host RAM windows), expanding them once on the
model's device at the entry of ``Boltz2.forward()``.
"""

from __future__ import annotations

import os
from typing import Any

import torch
from torch.nn.functional import one_hot

from bionemo_ir.models.boltz2.const import (
    contact_conditioning_info,
    nucleic_backbone_atom_index,
    num_elements,
    protein_backbone_atom_index,
)

ATOM_TO_TOKEN_IDX_KEY = "atom_to_token_idx"
TOKEN_TO_REP_ATOM_IDX_KEY = "token_to_rep_atom_idx"
CONTACT_CONDITIONING_IDX_KEY = "contact_conditioning_idx"
REF_ATOM_NAME_CHARS_IDX_KEY = "ref_atom_name_chars_idx"
REF_ELEMENT_IDX_KEY = "ref_element_idx"
ATOM_BACKBONE_FEAT_IDX_KEY = "atom_backbone_feat_idx"

COMPACT_BOLTZ2_KEYS = frozenset(
    {
        ATOM_TO_TOKEN_IDX_KEY,
        TOKEN_TO_REP_ATOM_IDX_KEY,
        CONTACT_CONDITIONING_IDX_KEY,
        REF_ATOM_NAME_CHARS_IDX_KEY,
        REF_ELEMENT_IDX_KEY,
        ATOM_BACKBONE_FEAT_IDX_KEY,
    }
)

_NUM_BACKBONE_CLASSES = 1 + len(protein_backbone_atom_index) + len(nucleic_backbone_atom_index)
_NUM_CONTACT_CLASSES = len(contact_conditioning_info)

_ENV_VAR = "BIOIR_BOLTZ2_GPU_COMPACT"
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})


def boltz2_gpu_compact_enabled() -> bool:
    """Return True when Boltz-2 compact GPU wire encoding is enabled (default: True)."""
    raw = os.environ.get(_ENV_VAR)
    if raw is None:
        return True
    return raw.strip().lower() not in _FALSE_VALUES


_COMPACT_DTYPE_TARGETS: tuple[tuple[str, torch.dtype], ...] = (
    ("type_bonds", torch.int64),
    ("msa", torch.int64),
    ("msa_paired", torch.float32),
    ("msa_mask", torch.float32),
)


def _expand_one_hot(
    out: dict[str, Any],
    idx_key: str,
    target_key: str,
    num_classes: int,
    mask: torch.Tensor | None,
    *,
    clamp_min: int | None = None,
) -> None:
    if idx_key not in out or target_key in out:
        return
    idx = out.pop(idx_key)
    if clamp_min is not None:
        idx = idx.clamp(min=clamp_min)
    oh = one_hot(idx.to(torch.int64), num_classes=num_classes)
    if mask is not None:
        oh = oh * mask
    out[target_key] = oh


def expand_boltz2_compact_features(feed_dict: dict[str, Any]) -> dict[str, Any]:
    """Expand compact Boltz-2 index tensors into canonical ``int64`` one-hots on device.

    Works identically for both ``B = 1`` and ``B > 1`` batched ``feed_dict``s.
    Zero-padded atoms/tokens (from ``pad_dim`` or ``Boltz2BatchAdapter``) are
    masked via ``atom_pad_mask`` and ``token_pad_mask`` so expanded rows match
    the dense CPU path bit-for-bit.
    """
    needs_expand = any(k in feed_dict for k in COMPACT_BOLTZ2_KEYS) or any(
        isinstance(feed_dict.get(key), torch.Tensor) and feed_dict[key].dtype != target_dtype
        for key, target_dtype in _COMPACT_DTYPE_TARGETS
    )
    if not needs_expand:
        return feed_dict

    out = dict(feed_dict)
    atom_pad = out.get("atom_pad_mask")
    token_pad = out.get("token_pad_mask")

    with torch.no_grad():
        atom_mask_l = (atom_pad > 0).to(torch.int64) if isinstance(atom_pad, torch.Tensor) else None
        tok_mask_l = (token_pad > 0).to(torch.int64) if isinstance(token_pad, torch.Tensor) else None
        atom_mask_1 = None if atom_mask_l is None else atom_mask_l.unsqueeze(-1)
        tok_mask_1 = None if tok_mask_l is None else tok_mask_l.unsqueeze(-1)
        pair_mask = None if tok_mask_l is None else (tok_mask_l.unsqueeze(-1) * tok_mask_l.unsqueeze(-2)).unsqueeze(-1)

        if ATOM_TO_TOKEN_IDX_KEY in out and "atom_to_token" not in out:
            _expand_one_hot(
                out, ATOM_TO_TOKEN_IDX_KEY, "atom_to_token", int(token_pad.shape[-1]), atom_mask_1, clamp_min=0
            )
        if TOKEN_TO_REP_ATOM_IDX_KEY in out and "token_to_rep_atom" not in out:
            _expand_one_hot(
                out, TOKEN_TO_REP_ATOM_IDX_KEY, "token_to_rep_atom", int(atom_pad.shape[-1]), tok_mask_1, clamp_min=0
            )
        _expand_one_hot(out, CONTACT_CONDITIONING_IDX_KEY, "contact_conditioning", _NUM_CONTACT_CLASSES, pair_mask)
        _expand_one_hot(
            out,
            REF_ATOM_NAME_CHARS_IDX_KEY,
            "ref_atom_name_chars",
            64,
            None if atom_mask_1 is None else atom_mask_1.unsqueeze(-1),
        )
        _expand_one_hot(out, REF_ELEMENT_IDX_KEY, "ref_element", num_elements, atom_mask_1)
        _expand_one_hot(out, ATOM_BACKBONE_FEAT_IDX_KEY, "atom_backbone_feat", _NUM_BACKBONE_CLASSES, atom_mask_1)

        for key, target_dtype in _COMPACT_DTYPE_TARGETS:
            tensor = out.get(key)
            if isinstance(tensor, torch.Tensor) and tensor.dtype != target_dtype:
                out[key] = tensor.to(target_dtype)

    return out
