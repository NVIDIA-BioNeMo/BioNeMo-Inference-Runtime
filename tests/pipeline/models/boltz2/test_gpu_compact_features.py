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
"""Bit-exact parity tests for Boltz-2 compact GPU wire representation (B=1 & B>1 + PostProcessor)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from bionemo_ir.models.boltz2.components.gpu_features import expand_boltz2_compact_features
from bionemo_ir.models.boltz2.components.postprocessor import PostProcessor
from bionemo_ir.models.boltz2.const import (
    contact_conditioning_info,
    nucleic_backbone_atom_index,
    num_elements,
    protein_backbone_atom_index,
)


def _make_pair(n_tokens: int, n_atoms: int, pad_atoms: int, seed: int) -> tuple[dict, dict]:
    rng = np.random.default_rng(seed)
    n_pad = n_atoms + pad_atoms
    n_bb = 1 + len(protein_backbone_atom_index) + len(nucleic_backbone_atom_index)

    a2t_idx = torch.zeros((1, n_pad), dtype=torch.int32)
    a2t_idx[0, :n_atoms] = torch.from_numpy(rng.integers(0, n_tokens, size=n_atoms, dtype=np.int32))
    t2r_idx = torch.from_numpy(rng.integers(0, n_atoms, size=(1, n_tokens), dtype=np.int32))
    cc_idx = torch.full((1, n_tokens, n_tokens), contact_conditioning_info["UNSPECIFIED"], dtype=torch.uint8)
    name_idx = torch.zeros((1, n_pad, 4), dtype=torch.uint8)
    name_idx[0, :n_atoms] = torch.tensor([ord("C") - 32, ord("A") - 32, 0, 0], dtype=torch.uint8)
    elem_idx = torch.zeros((1, n_pad), dtype=torch.uint8)
    elem_idx[0, :n_atoms] = 6  # Carbon
    bb_idx = torch.zeros((1, n_pad), dtype=torch.uint8)
    bb_idx[0, :n_atoms] = torch.from_numpy(rng.integers(0, n_bb, size=n_atoms, dtype=np.uint8))

    atom_pad = torch.zeros((1, n_pad), dtype=torch.float32)
    atom_pad[0, :n_atoms] = 1.0
    tok_pad = torch.ones((1, n_tokens), dtype=torch.float32)
    type_bonds_u8 = torch.zeros((1, n_tokens, n_tokens), dtype=torch.uint8)
    msa_u8 = torch.from_numpy(rng.integers(0, 32, size=(1, 8, n_tokens), dtype=np.uint8))

    shared = {
        "atom_pad_mask": atom_pad,
        "token_pad_mask": tok_pad,
        "res_type": torch.nn.functional.one_hot(torch.full((1, n_tokens), 2, dtype=torch.long), num_classes=33),
        "residue_index": torch.arange(n_tokens, dtype=torch.long).unsqueeze(0),
        "asym_id": torch.zeros((1, n_tokens), dtype=torch.long),
        "mol_type": torch.zeros((1, n_tokens), dtype=torch.long),
        "cyclic_period": torch.zeros((1, n_tokens), dtype=torch.long),
        "has_templates": torch.tensor(False),
    }

    compact = {
        **shared,
        "atom_to_token_idx": a2t_idx,
        "token_to_rep_atom_idx": t2r_idx,
        "contact_conditioning_idx": cc_idx,
        "ref_atom_name_chars_idx": name_idx,
        "ref_element_idx": elem_idx,
        "atom_backbone_feat_idx": bb_idx,
        "type_bonds": type_bonds_u8,
        "msa": msa_u8,
    }

    # Dense reference matching CPU featurizer.py
    a2t_dense = torch.zeros((1, n_pad, n_tokens), dtype=torch.long)
    a2t_dense[0, torch.arange(n_atoms), a2t_idx[0, :n_atoms].long()] = 1
    t2r_dense = torch.nn.functional.one_hot(t2r_idx.long(), num_classes=n_pad)
    cc_dense = torch.nn.functional.one_hot(cc_idx.long(), num_classes=len(contact_conditioning_info))
    name_dense = torch.zeros((1, n_pad, 4, 64), dtype=torch.long)
    name_dense[0, :n_atoms] = torch.nn.functional.one_hot(name_idx[0, :n_atoms].long(), num_classes=64)
    elem_dense = torch.zeros((1, n_pad, num_elements), dtype=torch.long)
    elem_dense[0, :n_atoms] = torch.nn.functional.one_hot(elem_idx[0, :n_atoms].long(), num_classes=num_elements)
    bb_dense = torch.zeros((1, n_pad, n_bb), dtype=torch.long)
    bb_dense[0, :n_atoms] = torch.nn.functional.one_hot(bb_idx[0, :n_atoms].long(), num_classes=n_bb)

    dense = {
        **shared,
        "atom_to_token": a2t_dense,
        "token_to_rep_atom": t2r_dense,
        "contact_conditioning": cc_dense,
        "ref_atom_name_chars": name_dense,
        "ref_element": elem_dense,
        "atom_backbone_feat": bb_dense,
        "type_bonds": type_bonds_u8.long(),
        "msa": msa_u8.long(),
    }
    return compact, dense


def test_boltz2_compact_expansion_is_bit_exact_on_device() -> None:
    compact, dense = _make_pair(n_tokens=48, n_atoms=340, pad_atoms=12, seed=7)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    expanded = expand_boltz2_compact_features({k: v.to(device) for k, v in compact.items()})

    for key in (
        "atom_to_token",
        "token_to_rep_atom",
        "contact_conditioning",
        "ref_atom_name_chars",
        "ref_element",
        "atom_backbone_feat",
        "type_bonds",
        "msa",
    ):
        assert key in expanded
        assert expanded[key].device.type == device.type
        assert expanded[key].dtype == dense[key].dtype
        assert torch.equal(expanded[key].cpu(), dense[key]), f"Mismatch on {key}"


def _pad_and_stack(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    target = tuple(max(sa, sb) for sa, sb in zip(a.shape, b.shape, strict=True))

    def _pad_one(t: torch.Tensor) -> torch.Tensor:
        pads: list[int] = []
        for cur, tgt in zip(reversed(t.shape), reversed(target), strict=True):
            pads.extend([0, tgt - cur])
        return F.pad(t, pads, value=0)

    return torch.cat([_pad_one(a), _pad_one(b)], dim=0)


def test_boltz2_compact_works_with_b_gt_1_and_postprocessor() -> None:
    c1, d1 = _make_pair(n_tokens=30, n_atoms=220, pad_atoms=4, seed=1)
    c2, d2 = _make_pair(n_tokens=40, n_atoms=300, pad_atoms=20, seed=2)
    batched_compact = {k: _pad_and_stack(c1[k], c2[k]) for k in c1 if k != "has_templates"}
    batched_dense = {k: _pad_and_stack(d1[k], d2[k]) for k in d1 if k != "has_templates"}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    expanded = expand_boltz2_compact_features({k: v.to(device) for k, v in batched_compact.items()})
    for key in (
        "atom_to_token",
        "token_to_rep_atom",
        "contact_conditioning",
        "ref_atom_name_chars",
        "ref_element",
        "atom_backbone_feat",
        "type_bonds",
        "msa",
    ):
        assert torch.equal(expanded[key].cpu(), batched_dense[key]), f"B=2 mismatch on {key}"

    # PostProcessor must accept compact batch directly without dense one-hots.
    n_pad = c1["atom_pad_mask"].shape[-1]
    fake_out = {
        "coords": torch.zeros((1, 1, n_pad, 3)),
        "masks": c1["atom_pad_mask"].clone(),
        "token_masks": c1["token_pad_mask"].clone(),
        "plddt": torch.full((1, 1, 30), 0.9),
        "ptm": torch.tensor([[0.85]]),
        "iptm": torch.tensor([[0.0]]),
        "confidence_score": torch.tensor([[0.9]]),
    }
    pp_compact = PostProcessor()(c1, fake_out)
    pp_dense = PostProcessor()(d1, fake_out)
    np.testing.assert_array_equal(pp_compact["atom_positions"], pp_dense["atom_positions"])
    np.testing.assert_array_equal(pp_compact["atom_mask"], pp_dense["atom_mask"])
    np.testing.assert_array_equal(pp_compact["residue_types"], pp_dense["residue_types"])
