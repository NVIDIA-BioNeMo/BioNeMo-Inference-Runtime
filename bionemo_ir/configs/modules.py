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
from pydantic import field_serializer, model_validator

from bionemo_ir.utils import torch_dtype_to_str

from .base import BaseConfig


class PairformerConfig(BaseConfig):
    token_s: int | None = None
    token_z: int = None
    pairwise_head_width: int = None
    pairwise_num_heads: int = None
    num_blocks: int = None
    num_heads: int = None
    no_update_s: bool = False
    no_update_z: bool = False
    s_path_dtype: str | torch.dtype | None = None
    post_layer_norm: bool | None = False
    triangle_attn_cueq_fallback_threshold: int = 0
    trimul_high_precision: bool = False
    trimul_mean_normalization: bool = False
    attention_initial_norm: bool | None = True
    version: str = "v1"
    # OpenFold-3 v0.5.0 builds the ending node's triangle bias from the
    # transposed pair representation; AlphaFold-2, Boltz and Protenix do not.
    tri_attn_transposed_bias: bool = False
    # Pair-transition hidden width over ``token_z`` (OpenDDE's structural-token refiner uses 2).
    pair_transition_factor: int = 4
    # Pad s/z/mask token dims to a multiple of 8 once before the owning
    # trunk's recycling/layer loop (bionemo_ir._torch.layers.token_padding).
    # TriangleMultiplicationNode's fused residual epilogue
    # (triangle_nodes.can_fuse_residual) requires 8-aligned pair dims; real
    # sequence lengths essentially never are, so every trimul layer in every
    # block otherwise falls back to an unfused, much slower residual add.
    enable_token_pad: bool = True

    @field_serializer("s_path_dtype")
    @classmethod
    def _serialize_s_path_dtype(cls, v):
        if isinstance(v, torch.dtype):
            return torch_dtype_to_str(v)
        return v

    def set_dtype(self, value: str | torch.dtype) -> None:
        super().set_dtype(value)
        if self.s_path_dtype is None:
            self.s_path_dtype = self.torch_dtype

    @model_validator(mode="after")
    def fill_s_path_dtype(self) -> "PairformerConfig":
        if self.s_path_dtype is None:
            self.s_path_dtype = self.torch_dtype
        return self


class DiffusionTransformerConfig(BaseConfig):
    num_blocks: int = None
    num_heads: int = None
    dim: int = None
    dim_single_cond: int = None
    dim_pairwise: int | None = None
    expansion_factor: int = None
    multiplicity: int | None = 1
    attention_initial_norm: bool | None = None
    post_layer_norm: bool | None = None
    conditioned_transition_using_silu: bool | None = None
    bias_proj: bool | None = None
    # When True, load_weights expects a single "layer_norm_z" weight entry
    # (matching the reference where one LayerNorm is shared across all blocks)
    # and broadcasts it to every block's proj_z.0.  Other modules that use
    # independent per-block LayerNorms should leave this False (default).
    shared_pair_norm: bool = False
    attn_output_gate: bool = True
    transition_expansion_factor: int = 2
    precompute_bias: bool = True


class EvoformerStackConfig(BaseConfig):
    c_m: int = None
    c_z: int = None
    c_s: int = None
    c_hidden_msa_att: int = None
    c_hidden_opm: int = None
    c_hidden_mul: int = None
    c_hidden_pair_att: int = None
    no_heads_msa: int = None
    no_heads_pair: int = None
    transition_n: int = None
    no_blocks: int = None
    no_column_attention: bool = False
    opm_first: bool = False
    n_seq: int = 516
    trimul_high_precision: bool = False
    tri_attn_transposed_bias: bool = False


class MSAModuleStackConfig(EvoformerStackConfig):
    """AlphaFold 3 MSA module stack, shared by OpenFold3 and Protenix."""

    c_m: int = 64
    c_z: int = 128
    c_hidden_msa_att: int = 8
    c_hidden_opm: int = 32
    c_hidden_mul: int = 128
    c_hidden_pair_att: int = 32
    transition_type: str = "swiglu"
    transition_n: int = 4
    no_blocks: int = 4
    no_heads_msa: int = 8
    no_heads_pair: int = 4
    opm_first: bool = True
    last_block: bool = False
    inf: float = 1e9
    support_batch: bool = True
    msa_att_row_chunk_size: int = 4
    trimul_high_precision: bool = False
