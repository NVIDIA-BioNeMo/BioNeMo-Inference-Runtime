# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import torch
import torch.nn as nn

from bionemo_ir._torch.attention_backend import AttentionMetadata
from bionemo_ir._torch.attention_backend.utils import PrecomputedPairMasks, precompute_pair_masks
from bionemo_ir._torch.layers.attention import MSAColumnGlobalAttention
from bionemo_ir._torch.layers.transformers.evoformer import EvoformerBlock
from bionemo_ir._torch.layers.transformers.evoformer import EvoformerStack as _EvoformerStack
from bionemo_ir._torch.layers.triangle_nodes import TriangleMultiplicationMetadata, precompute_trimul_metadata
from bionemo_ir._torch.utils import recursive_calling_load_weights
from bionemo_ir.configs import BaseConfig


class EvoformerStack(_EvoformerStack):
    """Overriding the forward method to support batch dimension. OF2 may pass tensors without batch dimension."""

    def forward(
        self,
        m: torch.Tensor,
        z: torch.Tensor,
        msa_mask: torch.Tensor,
        pair_mask: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # cast the tensors to the correct dtype
        m = m.to(dtype=self.config.torch_dtype)
        z = z.to(dtype=self.config.torch_dtype)
        msa_mask = msa_mask.to(dtype=self.config.torch_dtype)
        pair_mask = pair_mask.to(dtype=self.config.torch_dtype)

        n_dims = m.ndim
        if n_dims == 3:
            m = m.unsqueeze(0)
            z = z.unsqueeze(0)
            msa_mask = msa_mask.unsqueeze(0)
            pair_mask = pair_mask.unsqueeze(0)

        m, z, s = super().forward(m, z, msa_mask, pair_mask, attn_metadata)
        if n_dims == 3:
            m = m.squeeze(0)
            z = z.squeeze(0)
            s = s.squeeze(0)
        return m, z, s


class ExtraMSABlock(EvoformerBlock):
    def __init__(
        self,
        *,
        local_layer_idx: int,
        c_m: int,
        c_z: int,
        c_hidden_msa_att: int,
        c_hidden_opm: int,
        c_hidden_mul: int,
        c_hidden_pair_att: int,
        no_heads_msa: int,
        no_heads_pair: int,
        transition_n: int,
        opm_first: bool,
        support_batch: bool = True,
        triangle_attn_backend: str = "VANILLA",
        dtype: torch.dtype = None,
        eps: float = 1e-5,
        inf: float = 1e9,
        skip_create_weights: bool = False,
        trimul_high_precision: bool = False,
        **kwargs,
    ):
        super().__init__(
            local_layer_idx=local_layer_idx,
            c_m=c_m,
            c_z=c_z,
            c_hidden_msa_att=c_hidden_msa_att,
            c_hidden_opm=c_hidden_opm,
            c_hidden_mul=c_hidden_mul,
            c_hidden_pair_att=c_hidden_pair_att,
            no_heads_msa=no_heads_msa,
            no_heads_pair=no_heads_pair,
            transition_n=transition_n,
            opm_first=opm_first,
            support_batch=support_batch,
            no_column_attention=True,
            triangle_attn_backend=triangle_attn_backend,
            dtype=dtype,
            eps=eps,
            inf=inf,
            skip_create_weights=skip_create_weights,
            trimul_high_precision=trimul_high_precision,
        )
        self.msa_att_col = MSAColumnGlobalAttention(
            local_layer_idx=local_layer_idx,
            c_in=c_m,
            c_hidden=c_hidden_msa_att,
            no_heads=no_heads_msa,
            attn_bias_flags={
                "q": False,
                "k": False,
                "v": False,
                "g": True,
                "o": True,
            },
            eps=eps,
            inf=inf,
            dtype=dtype,
            skip_create_weights=skip_create_weights,
        )

    def _compute_opm(
        self, m: torch.Tensor, z: torch.Tensor, msa_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        opm = self.outer_product_mean(m, mask=msa_mask)
        z = z + opm
        return m, z

    def forward(
        self,
        m: torch.Tensor | None,
        z: torch.Tensor,
        msa_mask: torch.Tensor | None,
        pair_mask: torch.Tensor,
        trimul_metadata: TriangleMultiplicationMetadata,
        attn_metadata: AttentionMetadata | None = None,
        precomputed_masks: PrecomputedPairMasks | None = None,
        skip_msa_side: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """
        Args:
            m:
                [*, N_seq, N_res, C_m] MSA embedding, or None when every
                extra-MSA entry is masked. The MSA then reaches ``z`` only
                through the outer product mean's constant all-masked output.
            z:
                [*, N_res, N_res, C_z] pair embedding
            msa_mask:
                [*, N_seq, N_res] MSA mask, or None with ``m``
            pair_mask:
                [*, N_res, N_res] pair mask
            precomputed_masks:
                Optional precomputed mask biases for triangle attention.
            skip_msa_side:
                When True (last multimer block with ``opm_first=True``), skip the
                dead MSA attention and transition ops whose output ``m`` is discarded.
        """
        if m is None:
            z = z + self.outer_product_mean.all_masked_output(z)
        else:
            if self.opm_first:
                m, z = self._compute_opm(m, z, msa_mask)
            if not (skip_msa_side and self.opm_first):
                m = self.msa_att_row(m, z, mask=msa_mask, attn_metadata=attn_metadata, residual=True)
                m = m + self.msa_att_col(m, mask=msa_mask)
                m = self.msa_transition(m, mask=msa_mask, residual=True)

            if not self.opm_first:
                m, z = self._compute_opm(m, z, msa_mask)
        z = self.tri_mul_out(z, mask=pair_mask, trimul_metadata=trimul_metadata, residual=True)
        z = self.tri_mul_in(z, mask=pair_mask, trimul_metadata=trimul_metadata, residual=True)

        if precomputed_masks is not None:
            z = self.tri_attn_start(
                z, mask_bias=precomputed_masks.mask_bias, attn_metadata=attn_metadata, residual=True
            )
            z = self.tri_attn_end(
                z, mask_bias=precomputed_masks.mask_bias_transposed, attn_metadata=attn_metadata, residual=True
            )
        else:
            z = self.tri_attn_start(z, mask=pair_mask, attn_metadata=attn_metadata, residual=True)
            z = self.tri_attn_end(z, mask=pair_mask, attn_metadata=attn_metadata, residual=True)

        z = self.pair_transition(z, mask=pair_mask, residual=True)

        return m, z


class ExtraMSAStack(nn.Module):
    def __init__(self, config: BaseConfig) -> None:
        """
        OpenFold2 ExtraMSAModule
        TODO: add support for subsampling, chunking
        Args:
            config: bionemo_ir.models.openfold2.config.ExtraMSAStackConfig
                The configuration of the extra msa stack module.
        """
        super().__init__()
        self.config = config
        self.blocks = nn.ModuleList()
        self.num_blocks = config.no_blocks
        for i in range(self.num_blocks):
            self.blocks.append(
                ExtraMSABlock(
                    local_layer_idx=i,
                    c_m=config.c_m,
                    c_z=config.c_z,
                    c_hidden_msa_att=config.c_hidden_msa_att,
                    c_hidden_opm=config.c_hidden_opm,
                    c_hidden_mul=config.c_hidden_mul,
                    c_hidden_pair_att=config.c_hidden_pair_att,
                    no_heads_msa=config.no_heads_msa,
                    no_heads_pair=config.no_heads_pair,
                    transition_n=config.transition_n,
                    opm_first=config.opm_first,
                    support_batch=config.support_batch,
                    triangle_attn_backend=config.triangle_attention_backend,
                    dtype=config.torch_dtype,
                    eps=config.norm_epsilon,
                    inf=config.mask_inf,
                    skip_create_weights=config.skip_create_weights,
                    trimul_high_precision=config.trimul_high_precision,
                )
            )
        self.pair_mask_left_aligned = self.blocks[0].pair_mask_left_aligned

    def load_weights(self, weights: dict):
        loaded_weight = recursive_calling_load_weights(self, weights)
        # Every entry of ``weights`` must have been consumed.
        not_loaded_weights = set(weights.keys()) - loaded_weight
        if not_loaded_weights:
            raise ValueError(f"The following weights are not loaded: {not_loaded_weights}")

    def forward(
        self,
        m: torch.Tensor | None,
        z: torch.Tensor,
        msa_mask: torch.Tensor | None,
        pair_mask: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        """
        Args:
            m:
                [*, N_seq, N_res, C_m] MSA embedding, or None when every
                extra-MSA entry is masked; the blocks then skip the MSA ops.
            z:
                [*, N_res, N_res, C_z] pair embedding
            msa_mask:
                [*, N_seq, N_res] MSA mask, or None with ``m``
            pair_mask:
                [*, N_res, N_res] pair mask
            attn_metadata:
                Attention metadata
        """
        # Expand the batch dimensions if needed
        n_dims = z.ndim
        if n_dims == 3:
            z = z.unsqueeze(0)
            pair_mask = pair_mask.unsqueeze(0)
            if m is not None:
                m = m.unsqueeze(0)
                msa_mask = msa_mask.unsqueeze(0)

        z = z.to(dtype=self.config.torch_dtype)
        pair_mask = pair_mask.to(dtype=self.config.torch_dtype)
        if m is not None:
            m = m.to(dtype=self.config.torch_dtype)
            msa_mask = msa_mask.to(dtype=self.config.torch_dtype)

        precomputed = precompute_pair_masks(
            self.blocks[0].triangle_attn_backend,
            pair_mask,
            inf=self.blocks[0].inf,
            dtype=self.blocks[0].dtype,
        )
        trimul_metadata = precompute_trimul_metadata(
            z,
            precomputed.mask_bias if precomputed.mask_bias.dtype == torch.int32 else None,
            precomputed.mask_bias_transposed if precomputed.mask_bias_transposed.dtype == torch.int32 else None,
            enabled=self.pair_mask_left_aligned,
        )

        last_idx = len(self.blocks) - 1
        for idx, block in enumerate(self.blocks):
            m, z = block(
                m,
                z,
                msa_mask,
                pair_mask,
                trimul_metadata,
                attn_metadata,
                precomputed_masks=precomputed,
                skip_msa_side=(idx == last_idx and block.opm_first),
            )
        if n_dims == 3:
            z = z.squeeze(0)
        return z
