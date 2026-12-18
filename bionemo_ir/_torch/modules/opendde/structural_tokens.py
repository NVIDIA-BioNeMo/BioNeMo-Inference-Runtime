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
"""OpenDDE structural-token expander (``opendde/model/modules/structural_tokens.py``).

Each structural token (protein backbone / side chain, nucleic backbone / base,
ligand atom) takes its parent residue's ``s_inputs``, ``s`` and ``z``, plus
role embeddings, a single-path MLP, one ``c_z -> c_z`` projection per
``(role_i, role_j)`` (``pair_projection_mode="full"``), boolean pair embeddings
and a scalar attention bias for the refiner and the diffusion transformer.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from bionemo_ir._torch.layers.linear import Linear

# ``opendde/data/tokenizer.py`` STRUCTURAL_TOKEN_ROLES.
ROLE_ATOM, ROLE_PROTEIN_BB, ROLE_PROTEIN_SC, ROLE_DNA_BB, ROLE_DNA_BASE, ROLE_RNA_BB, ROLE_RNA_BASE = range(7)
N_ROLES = 7
# Role-pair types: (bb, bb) 0, (bb, sc) 1, (sc, bb) 2, (sc, sc) 3, (bb, base) 4, (base, bb) 5, (base, base) 6, other 7.
N_ROLE_PAIR_TYPES = 8
# The structural pair is built in row chunks above this many structural tokens (``_expand_pair``).
_PAIR_CHUNK_MIN = 1024
_PAIR_CHUNK_ROWS = 128


class OpenDDEStructuralTokenExpander(nn.Module):
    """Residue-token ``(s_inputs, s, z)`` -> structural-token ``(s_inputs, s, z, attn_bias)``.

    Matches the original's bf16-autocast numerics: the pair and single paths run
    in the trunk's dtype, ``s_inputs`` in its own (fp32); embeddings and bias
    scalars are kept fp32 and cast where they are added.
    """

    def __init__(
        self,
        c_s: int,
        c_z: int,
        c_s_inputs: int,
        dtype: torch.dtype = torch.bfloat16,
        eps: float = 1e-5,
        skip_create_weights: bool = False,
    ) -> None:
        super().__init__()
        self.c_s, self.c_z, self.c_s_inputs = c_s, c_z, c_s_inputs
        self.dtype = dtype
        self.single_split_mlp = nn.Sequential(
            nn.LayerNorm(c_s, eps=eps, dtype=dtype),
            Linear(c_s, 2 * c_s, bias=False, dtype=dtype, skip_create_weights=skip_create_weights),
            nn.SiLU(),
            Linear(2 * c_s, c_s, bias=False, dtype=dtype, skip_create_weights=skip_create_weights),
        )
        self.single_input_role_embedding = nn.Embedding(N_ROLES, c_s_inputs)
        self.single_role_embedding = nn.Embedding(N_ROLES, c_s)
        # ``pair_block_proj.{role_i * N_ROLES + role_j}.weight`` stacked: ``[N_ROLES**2, c_z (out), c_z (in)]``.
        self.pair_block_proj = nn.Parameter(torch.zeros(N_ROLES * N_ROLES, c_z, c_z, dtype=dtype))
        self.same_parent_embedding = nn.Embedding(2, c_z)
        self.same_residue_twin_embedding = nn.Embedding(2, c_z)
        self.prev_bb_chain_embedding = nn.Embedding(2, c_z)
        self.next_bb_chain_embedding = nn.Embedding(2, c_z)
        self.role_pair_type_embedding = nn.Embedding(N_ROLE_PAIR_TYPES, c_z)
        self.attn_bias_same_parent = nn.Parameter(torch.zeros(()))
        self.attn_bias_same_residue_twin = nn.Parameter(torch.zeros(()))
        self.attn_bias_prev_bb_chain = nn.Parameter(torch.zeros(()))
        self.attn_bias_next_bb_chain = nn.Parameter(torch.zeros(()))
        self.attn_bias_role_pair_type = nn.Parameter(torch.zeros(N_ROLE_PAIR_TYPES))

    @staticmethod
    def _pair_features(
        role: torch.Tensor, parent: torch.Tensor, asym_id: torch.Tensor, prev: torch.Tensor, next_: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Boolean pair features and role-pair type of one sample's structural tokens (``[N, N]``)."""
        is_bb = (role == ROLE_PROTEIN_BB) | (role == ROLE_DNA_BB) | (role == ROLE_RNA_BB)
        is_sc = role == ROLE_PROTEIN_SC
        is_base = (role == ROLE_DNA_BASE) | (role == ROLE_RNA_BASE)
        same_parent = parent[:, None] == parent[None, :]
        bb_pair = is_bb[:, None] & is_bb[None, :] & (asym_id[:, None] == asym_id[None, :])
        side = is_sc | is_base
        role_pair_type = torch.full(same_parent.shape, 7, dtype=torch.long, device=role.device)
        for value, (row, col) in enumerate(
            ((is_bb, is_bb), (is_bb, is_sc), (is_sc, is_bb), (is_sc, is_sc), (is_bb, is_base), (is_base, is_bb))
        ):
            role_pair_type[row[:, None] & col[None, :]] = value
        role_pair_type[is_base[:, None] & is_base[None, :]] = 6
        return {
            "same_parent": same_parent,
            "same_residue_twin": same_parent & ((is_bb[:, None] & side[None, :]) | (side[:, None] & is_bb[None, :])),
            "prev_bb_chain": bb_pair & (prev[:, None] == parent[None, :]),
            "next_bb_chain": bb_pair & (next_[:, None] == parent[None, :]),
            "role_pair_type": role_pair_type,
        }

    def _expand_pair(
        self,
        z_res: torch.Tensor,
        role: torch.Tensor,
        parent: torch.Tensor,
        feats: dict,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """One sample's structural pair: parent pair + role-pair projection + pair embeddings.

        Above ``_PAIR_CHUNK_MIN`` structural tokens the rows are built ``_PAIR_CHUNK_ROWS`` at a time into the
        output (each element is the same ``z_parent + delta + bias`` as one whole pass), so no full-size
        ``z``-dtype temporary is held besides the output, which is written in ``out_dtype`` (default ``z_res``'s).
        """
        n = parent.shape[0]
        dtype = z_res.dtype
        device = z_res.device
        out = z_res.new_empty((n, n, z_res.shape[-1]), dtype=out_dtype or dtype)
        # Compute all 1D role index masks on CPU once to avoid per-chunk nonzero() GPU->CPU syncs.
        role_cpu = role.detach().cpu()
        present = torch.unique(role_cpu).tolist()
        index = {r: (role_cpu == r).nonzero(as_tuple=False).squeeze(-1).to(device=device) for r in present}
        weights = {
            (role_i, role_j): self.pair_block_proj[role_i * N_ROLES + role_j].to(dtype).t()
            for role_i in present
            for role_j in present
        }
        chunk = n if n <= _PAIR_CHUNK_MIN else _PAIR_CHUNK_ROWS
        for start in range(0, n, chunk):
            rows = slice(start, min(start + chunk, n))
            # z_parent + delta, with delta's one role-pair projection per element added in place.
            z = z_res.index_select(0, parent[rows]).index_select(1, parent)
            role_rows_cpu = role_cpu[rows]
            for role_i in present:
                row_index_cpu = (role_rows_cpu == role_i).nonzero(as_tuple=False).squeeze(-1)
                if row_index_cpu.numel() == 0:
                    continue
                row_index = row_index_cpu.to(device=device)
                block_rows = z.index_select(0, row_index)
                for role_j in present:
                    block = block_rows.index_select(1, index[role_j])
                    z[row_index[:, None], index[role_j][None, :]] += block @ weights[role_i, role_j]
                del block_rows
            bias = self.same_parent_embedding(feats["same_parent"][rows].long()).to(dtype)
            for name in ("same_residue_twin", "prev_bb_chain", "next_bb_chain"):
                bias = bias + getattr(self, f"{name}_embedding")(feats[name][rows].long()).to(dtype)
            bias = bias + self.role_pair_type_embedding(feats["role_pair_type"][rows]).to(dtype)
            out[rows] = z.add_(bias)
            del z, bias
        return out

    def _attention_bias(self, feats: dict, dtype: torch.dtype) -> torch.Tensor:
        return (
            self.attn_bias_same_parent.to(dtype) * feats["same_parent"].to(dtype)
            + self.attn_bias_same_residue_twin.to(dtype) * feats["same_residue_twin"].to(dtype)
            + self.attn_bias_prev_bb_chain.to(dtype) * feats["prev_bb_chain"].to(dtype)
            + self.attn_bias_next_bb_chain.to(dtype) * feats["next_bb_chain"].to(dtype)
            + self.attn_bias_role_pair_type[feats["role_pair_type"]].to(dtype)
        )

    def forward(
        self,
        input_feature_dict: dict[str, Any],
        s_inputs: torch.Tensor,
        s: torch.Tensor,
        z: torch.Tensor,
        z_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Expand residue tokens to structural tokens.

        Args:
            input_feature_dict: residue-level ``asym_id`` ``[B, N_res]`` and structural
                ``parent_residue_idx`` / ``subtoken_role_id`` / ``prev_parent_residue_idx`` /
                ``next_parent_residue_idx`` ``[B, N_struct]``
            s_inputs: ``[B, N_res, c_s_inputs]``
            s: ``[B, N_res, c_s]``
            z: ``[B, N_res, N_res, c_z]``
            z_dtype: the structural ``z``'s dtype, cast as each row chunk is written (default ``z``'s)

        Returns:
            ``s_inputs`` ``[B, N_struct, c_s_inputs]``, ``s`` ``[B, N_struct, c_s]``,
            ``z`` ``[B, N_struct, N_struct, c_z]`` and the attention bias ``[B, N_struct, N_struct]``
            (``z``'s dtype).
        """
        parent = input_feature_dict["parent_residue_idx"].long()
        role = input_feature_dict["subtoken_role_id"].long()
        no_link = parent.new_full(parent.shape, -1)
        prev = input_feature_dict.get("prev_parent_residue_idx", no_link).long()
        next_ = input_feature_dict.get("next_parent_residue_idx", no_link).long()
        asym_id = input_feature_dict["asym_id"].long().gather(-1, parent)

        s_inputs_out = torch.gather(s_inputs, 1, parent[..., None].expand(-1, -1, s_inputs.shape[-1]))
        s_inputs_out = s_inputs_out + self.single_input_role_embedding(role).to(s_inputs.dtype)
        s_parent = torch.gather(s, 1, parent[..., None].expand(-1, -1, s.shape[-1]))
        s_out = s_parent + self.single_split_mlp(s_parent.to(self.dtype)).to(s.dtype)
        s_out = s_out + self.single_role_embedding(role).to(s.dtype)

        z_out, bias_out = [], []
        for b in range(parent.shape[0]):
            feats = self._pair_features(role[b], parent[b], asym_id[b], prev[b], next_[b])
            z_out.append(self._expand_pair(z[b], role[b], parent[b], feats, out_dtype=z_dtype))
            bias_out.append(self._attention_bias(feats, z.dtype))
            del feats
        z_out = z_out[0].unsqueeze(0) if len(z_out) == 1 else torch.stack(z_out)
        return s_inputs_out, s_out, z_out, torch.stack(bias_out)
