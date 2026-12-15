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

"""Convert OpenFold2 and AlphaFold2 checkpoints to BioIR weights.

AlphaFold2 monomer JAX archives first map to an OpenFold state dict so
both formats use the same PyTorch weight converters.
"""

from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import torch

from bionemo_ir._torch.layers.triangle_nodes import split_pair_bias_proj
from bionemo_ir.configs import BaseConfig
from bionemo_ir.hubs import load_weights
from bionemo_ir.utils import str_dtype_to_torch


def get_trimul_torch_weights(state_dict: dict, prefix: str, bioir_prefix: str, dtype: str = "float32"):
    str_dtype_to_torch(dtype)

    is_fused = f"{prefix}.linear_ab_p.weight" in state_dict
    if not is_fused:
        p_in_0_weight = state_dict[f"{prefix}.linear_a_p.weight"]
        p_in_0_bias = state_dict[f"{prefix}.linear_a_p.bias"]
        p_in_1_weight = state_dict[f"{prefix}.linear_b_p.weight"]
        p_in_1_bias = state_dict[f"{prefix}.linear_b_p.bias"]
        g_in_0_weight = state_dict[f"{prefix}.linear_a_g.weight"]
        g_in_0_bias = state_dict[f"{prefix}.linear_a_g.bias"]
        g_in_1_weight = state_dict[f"{prefix}.linear_b_g.weight"]
        g_in_1_bias = state_dict[f"{prefix}.linear_b_g.bias"]
    else:
        linear_ab_p_weight = state_dict[f"{prefix}.linear_ab_p.weight"]
        linear_ab_p_bias = state_dict[f"{prefix}.linear_ab_p.bias"]
        p_in_0_weight, p_in_1_weight = linear_ab_p_weight.chunk(2, dim=0)
        p_in_0_bias, p_in_1_bias = linear_ab_p_bias.chunk(2, dim=0)
        linear_ab_g_weight = state_dict[f"{prefix}.linear_ab_g.weight"]
        linear_ab_g_bias = state_dict[f"{prefix}.linear_ab_g.bias"]
        g_in_0_weight, g_in_1_weight = linear_ab_g_weight.chunk(2, dim=0)
        g_in_0_bias, g_in_1_bias = linear_ab_g_bias.chunk(2, dim=0)

    ret = {}
    ret[f"{bioir_prefix}.norm_in"] = [
        {
            "weight": state_dict[f"{prefix}.layer_norm_in.weight"],
            "bias": state_dict[f"{prefix}.layer_norm_in.bias"],
        }
    ]

    ret[f"{bioir_prefix}.p_in"] = [
        {
            "weight": p_in_0_weight,
            "bias": p_in_0_bias,
        },
        {
            "weight": p_in_1_weight,
            "bias": p_in_1_bias,
        },
    ]

    ret[f"{bioir_prefix}.g_in"] = [
        {
            "weight": g_in_0_weight,
            "bias": g_in_0_bias,
        },
        {
            "weight": g_in_1_weight,
            "bias": g_in_1_bias,
        },
    ]

    ret[f"{bioir_prefix}.p_out"] = [
        {
            "weight": state_dict[f"{prefix}.linear_z.weight"],
            "bias": state_dict[f"{prefix}.linear_z.bias"],
        }
    ]
    ret[f"{bioir_prefix}.g_out"] = [
        {
            "weight": state_dict[f"{prefix}.linear_g.weight"],
            "bias": state_dict[f"{prefix}.linear_g.bias"],
        }
    ]

    ret[f"{bioir_prefix}.norm_out"] = [
        {
            "weight": state_dict[f"{prefix}.layer_norm_out.weight"],
            "bias": state_dict[f"{prefix}.layer_norm_out.bias"],
        }
    ]

    return ret


def get_triattn_torch_weights(state_dict: dict, prefix: str, bioir_prefix: str, dtype: str = "float32"):
    str_dtype_to_torch(dtype)
    ret = {}
    ret[f"{bioir_prefix}.layer_norm"] = [
        {
            "weight": state_dict[f"{prefix}.layer_norm.weight"],
            "bias": state_dict[f"{prefix}.layer_norm.bias"],
        }
    ]
    ret[f"{bioir_prefix}.mha.in_proj"] = [
        {"weight": state_dict[f"{prefix}.mha.linear_q.weight"], "bias": None},
        {"weight": state_dict[f"{prefix}.mha.linear_k.weight"], "bias": None},
        {"weight": state_dict[f"{prefix}.mha.linear_v.weight"], "bias": None},
        {"weight": state_dict[f"{prefix}.mha.linear_g.weight"], "bias": state_dict[f"{prefix}.mha.linear_g.bias"]},
        {"weight": state_dict[f"{prefix}.linear.weight"], "bias": None},
    ]
    ret[f"{bioir_prefix}.mha.o_proj"] = [
        {
            "weight": state_dict[f"{prefix}.mha.linear_o.weight"],
            "bias": state_dict[f"{prefix}.mha.linear_o.bias"],
        }
    ]
    return ret


def convert_hf_evoformer_torch(
    config: BaseConfig, local_checkpoint: str = None, model_name: str = "openfold2_ptm_1", weights: dict = None
):
    """
    Convert a pairformer model from a Hugging Face checkpoint to a PyTorch model weights.
    Args:
        module: The module to load the weights into.
        checkpoint_dir: The directory to load the checkpoint from.
        weights: The weights to load into the module.
        model_name: The name of the model to load the weights from.
    """
    if weights is None:
        state_dict = load_weights(name=model_name, cache_path=local_checkpoint)
    else:
        state_dict = weights

    prefix = "evoformer."

    module_state_dict = {}

    for k, v in state_dict.items():
        if k.startswith(prefix):
            module_state_dict[k.replace(prefix, "").replace("core.", "").replace("pair_stack.", "")] = v
    bioir_state_dict = {}
    bioir_state_dict["linear"] = [
        {
            "weight": module_state_dict["linear.weight"],
            "bias": module_state_dict["linear.bias"],
        }
    ]

    for i in range(config.no_blocks):
        # Update weights for msa_att_row
        bioir_state_dict[f"blocks.{i}.msa_att_row.layer_norm_m"] = [
            {
                "weight": module_state_dict[f"blocks.{i}.msa_att_row.layer_norm_m.weight"],
                "bias": module_state_dict[f"blocks.{i}.msa_att_row.layer_norm_m.bias"],
            }
        ]
        bioir_state_dict[f"blocks.{i}.msa_att_row.proj_z_norm"] = [
            {
                "weight": module_state_dict[f"blocks.{i}.msa_att_row.layer_norm_z.weight"],
                "bias": module_state_dict[f"blocks.{i}.msa_att_row.layer_norm_z.bias"],
            }
        ]
        bioir_state_dict[f"blocks.{i}.msa_att_row.proj_z"] = [
            {"weight": module_state_dict[f"blocks.{i}.msa_att_row.linear_z.weight"], "bias": None}
        ]
        bioir_state_dict[f"blocks.{i}.msa_att_row.mha.in_proj"] = [
            {"weight": module_state_dict[f"blocks.{i}.msa_att_row.mha.linear_q.weight"], "bias": None},
            {"weight": module_state_dict[f"blocks.{i}.msa_att_row.mha.linear_k.weight"], "bias": None},
            {"weight": module_state_dict[f"blocks.{i}.msa_att_row.mha.linear_v.weight"], "bias": None},
            {
                "weight": module_state_dict[f"blocks.{i}.msa_att_row.mha.linear_g.weight"],
                "bias": module_state_dict[f"blocks.{i}.msa_att_row.mha.linear_g.bias"],
            },
        ]
        bioir_state_dict[f"blocks.{i}.msa_att_row.mha.o_proj"] = [
            {
                "weight": module_state_dict[f"blocks.{i}.msa_att_row.mha.linear_o.weight"],
                "bias": module_state_dict[f"blocks.{i}.msa_att_row.mha.linear_o.bias"],
            }
        ]

        # Update weights for msa_att_col
        bioir_state_dict[f"blocks.{i}.msa_att_col.layer_norm_m"] = [
            {
                "weight": module_state_dict[f"blocks.{i}.msa_att_col._msa_att.layer_norm_m.weight"],
                "bias": module_state_dict[f"blocks.{i}.msa_att_col._msa_att.layer_norm_m.bias"],
            }
        ]
        bioir_state_dict[f"blocks.{i}.msa_att_col.mha.in_proj"] = [
            {"weight": module_state_dict[f"blocks.{i}.msa_att_col._msa_att.mha.linear_q.weight"], "bias": None},
            {"weight": module_state_dict[f"blocks.{i}.msa_att_col._msa_att.mha.linear_k.weight"], "bias": None},
            {"weight": module_state_dict[f"blocks.{i}.msa_att_col._msa_att.mha.linear_v.weight"], "bias": None},
            {
                "weight": module_state_dict[f"blocks.{i}.msa_att_col._msa_att.mha.linear_g.weight"],
                "bias": module_state_dict[f"blocks.{i}.msa_att_col._msa_att.mha.linear_g.bias"],
            },
        ]
        bioir_state_dict[f"blocks.{i}.msa_att_col.mha.o_proj"] = [
            {
                "weight": module_state_dict[f"blocks.{i}.msa_att_col._msa_att.mha.linear_o.weight"],
                "bias": module_state_dict[f"blocks.{i}.msa_att_col._msa_att.mha.linear_o.bias"],
            }
        ]

        # Update weights for msa_transition
        bioir_state_dict[f"blocks.{i}.msa_transition.layer_norm"] = [
            {
                "weight": module_state_dict[f"blocks.{i}.msa_transition.layer_norm.weight"],
                "bias": module_state_dict[f"blocks.{i}.msa_transition.layer_norm.bias"],
            }
        ]
        bioir_state_dict[f"blocks.{i}.msa_transition.linear_1"] = [
            {
                "weight": module_state_dict[f"blocks.{i}.msa_transition.linear_1.weight"],
                "bias": module_state_dict[f"blocks.{i}.msa_transition.linear_1.bias"],
            }
        ]
        bioir_state_dict[f"blocks.{i}.msa_transition.linear_2"] = [
            {
                "weight": module_state_dict[f"blocks.{i}.msa_transition.linear_2.weight"],
                "bias": module_state_dict[f"blocks.{i}.msa_transition.linear_2.bias"],
            }
        ]

        # Update weights for outer_product_mean
        bioir_state_dict[f"blocks.{i}.outer_product_mean.norm"] = [
            {
                "weight": module_state_dict[f"blocks.{i}.outer_product_mean.layer_norm.weight"],
                "bias": module_state_dict[f"blocks.{i}.outer_product_mean.layer_norm.bias"],
            }
        ]
        bioir_state_dict[f"blocks.{i}.outer_product_mean.fused_proj_a_b"] = [
            {
                "weight": module_state_dict[f"blocks.{i}.outer_product_mean.linear_1.weight"],
                "bias": module_state_dict[f"blocks.{i}.outer_product_mean.linear_1.bias"],
            },
            {
                "weight": module_state_dict[f"blocks.{i}.outer_product_mean.linear_2.weight"],
                "bias": module_state_dict[f"blocks.{i}.outer_product_mean.linear_2.bias"],
            },
        ]
        bioir_state_dict[f"blocks.{i}.outer_product_mean.proj_o"] = [
            {
                "weight": module_state_dict[f"blocks.{i}.outer_product_mean.linear_out.weight"],
                "bias": module_state_dict[f"blocks.{i}.outer_product_mean.linear_out.bias"],
            }
        ]

        # Update weights for tri_mul_out, tri_mul_in
        for name in ["tri_mul_out", "tri_mul_in"]:
            bioir_prefix = f"blocks.{i}.{name}"
            original_prefix = f"blocks.{i}.{name}"
            bioir_state_dict.update(
                get_trimul_torch_weights(module_state_dict, original_prefix, bioir_prefix, dtype=config.dtype)
            )

        # weight for tri_attn_start and tri_attn_end
        for name in ["start", "end"]:
            bioir_prefix = f"blocks.{i}.tri_attn_{name}"
            original_prefix = f"blocks.{i}.tri_att_{name}"
            bioir_state_dict.update(
                get_triattn_torch_weights(module_state_dict, original_prefix, bioir_prefix, dtype=config.dtype)
            )

        # weight for pair_transition
        bioir_state_dict[f"blocks.{i}.pair_transition.layer_norm"] = [
            {
                "weight": module_state_dict[f"blocks.{i}.pair_transition.layer_norm.weight"],
                "bias": module_state_dict[f"blocks.{i}.pair_transition.layer_norm.bias"],
            }
        ]
        bioir_state_dict[f"blocks.{i}.pair_transition.linear_1"] = [
            {
                "weight": module_state_dict[f"blocks.{i}.pair_transition.linear_1.weight"],
                "bias": module_state_dict[f"blocks.{i}.pair_transition.linear_1.bias"],
            }
        ]
        bioir_state_dict[f"blocks.{i}.pair_transition.linear_2"] = [
            {
                "weight": module_state_dict[f"blocks.{i}.pair_transition.linear_2.weight"],
                "bias": module_state_dict[f"blocks.{i}.pair_transition.linear_2.bias"],
            }
        ]
    return split_pair_bias_proj(bioir_state_dict)


def convert_hf_extra_msa_stack_torch(
    config: BaseConfig, local_checkpoint: str = None, model_name: str = "openfold2_ptm_1", weights: dict = None
):
    """
    Convert a extra msa stack model from a Hugging Face checkpoint to a PyTorch model weights.
    """
    if weights is None:
        state_dict = load_weights(name=model_name, cache_path=local_checkpoint)
    else:
        state_dict = weights

    prefix = "extra_msa_stack."

    module_state_dict = {}

    for k, v in state_dict.items():
        if k.startswith(prefix):
            module_state_dict[k.replace(prefix, "").replace("core.", "").replace("pair_stack.", "")] = v
    bioir_state_dict = {}
    for i in range(config.no_blocks):
        # Update weights for msa_att_row
        bioir_state_dict[f"blocks.{i}.msa_att_row.layer_norm_m"] = [
            {
                "weight": module_state_dict[f"blocks.{i}.msa_att_row.layer_norm_m.weight"],
                "bias": module_state_dict[f"blocks.{i}.msa_att_row.layer_norm_m.bias"],
            }
        ]
        bioir_state_dict[f"blocks.{i}.msa_att_row.proj_z_norm"] = [
            {
                "weight": module_state_dict[f"blocks.{i}.msa_att_row.layer_norm_z.weight"],
                "bias": module_state_dict[f"blocks.{i}.msa_att_row.layer_norm_z.bias"],
            }
        ]
        bioir_state_dict[f"blocks.{i}.msa_att_row.proj_z"] = [
            {"weight": module_state_dict[f"blocks.{i}.msa_att_row.linear_z.weight"], "bias": None}
        ]
        bioir_state_dict[f"blocks.{i}.msa_att_row.mha.in_proj"] = [
            {"weight": module_state_dict[f"blocks.{i}.msa_att_row.mha.linear_q.weight"], "bias": None},
            {"weight": module_state_dict[f"blocks.{i}.msa_att_row.mha.linear_k.weight"], "bias": None},
            {"weight": module_state_dict[f"blocks.{i}.msa_att_row.mha.linear_v.weight"], "bias": None},
            {
                "weight": module_state_dict[f"blocks.{i}.msa_att_row.mha.linear_g.weight"],
                "bias": module_state_dict[f"blocks.{i}.msa_att_row.mha.linear_g.bias"],
            },
        ]
        bioir_state_dict[f"blocks.{i}.msa_att_row.mha.o_proj"] = [
            {
                "weight": module_state_dict[f"blocks.{i}.msa_att_row.mha.linear_o.weight"],
                "bias": module_state_dict[f"blocks.{i}.msa_att_row.mha.linear_o.bias"],
            }
        ]

        # Update weights for msa_att_col
        bioir_state_dict[f"blocks.{i}.msa_att_col.layer_norm_m"] = [
            {
                "weight": module_state_dict[f"blocks.{i}.msa_att_col.layer_norm_m.weight"],
                "bias": module_state_dict[f"blocks.{i}.msa_att_col.layer_norm_m.bias"],
            }
        ]
        bioir_state_dict[f"blocks.{i}.msa_att_col.global_attention.proj_q"] = [
            {"weight": module_state_dict[f"blocks.{i}.msa_att_col.global_attention.linear_q.weight"], "bias": None}
        ]
        bioir_state_dict[f"blocks.{i}.msa_att_col.global_attention.fused_proj_kv"] = [
            {"weight": module_state_dict[f"blocks.{i}.msa_att_col.global_attention.linear_k.weight"], "bias": None},
            {"weight": module_state_dict[f"blocks.{i}.msa_att_col.global_attention.linear_v.weight"], "bias": None},
        ]
        bioir_state_dict[f"blocks.{i}.msa_att_col.global_attention.proj_o"] = [
            {
                "weight": module_state_dict[f"blocks.{i}.msa_att_col.global_attention.linear_o.weight"],
                "bias": module_state_dict[f"blocks.{i}.msa_att_col.global_attention.linear_o.bias"],
            }
        ]
        bioir_state_dict[f"blocks.{i}.msa_att_col.global_attention.proj_g"] = [
            {
                "weight": module_state_dict[f"blocks.{i}.msa_att_col.global_attention.linear_g.weight"],
                "bias": module_state_dict[f"blocks.{i}.msa_att_col.global_attention.linear_g.bias"],
            }
        ]

        # Update weights for msa_transition
        bioir_state_dict[f"blocks.{i}.msa_transition.layer_norm"] = [
            {
                "weight": module_state_dict[f"blocks.{i}.msa_transition.layer_norm.weight"],
                "bias": module_state_dict[f"blocks.{i}.msa_transition.layer_norm.bias"],
            }
        ]
        bioir_state_dict[f"blocks.{i}.msa_transition.linear_1"] = [
            {
                "weight": module_state_dict[f"blocks.{i}.msa_transition.linear_1.weight"],
                "bias": module_state_dict[f"blocks.{i}.msa_transition.linear_1.bias"],
            }
        ]
        bioir_state_dict[f"blocks.{i}.msa_transition.linear_2"] = [
            {
                "weight": module_state_dict[f"blocks.{i}.msa_transition.linear_2.weight"],
                "bias": module_state_dict[f"blocks.{i}.msa_transition.linear_2.bias"],
            }
        ]

        # Update weights for outer_product_mean
        bioir_state_dict[f"blocks.{i}.outer_product_mean.norm"] = [
            {
                "weight": module_state_dict[f"blocks.{i}.outer_product_mean.layer_norm.weight"],
                "bias": module_state_dict[f"blocks.{i}.outer_product_mean.layer_norm.bias"],
            }
        ]
        bioir_state_dict[f"blocks.{i}.outer_product_mean.fused_proj_a_b"] = [
            {
                "weight": module_state_dict[f"blocks.{i}.outer_product_mean.linear_1.weight"],
                "bias": module_state_dict[f"blocks.{i}.outer_product_mean.linear_1.bias"],
            },
            {
                "weight": module_state_dict[f"blocks.{i}.outer_product_mean.linear_2.weight"],
                "bias": module_state_dict[f"blocks.{i}.outer_product_mean.linear_2.bias"],
            },
        ]
        bioir_state_dict[f"blocks.{i}.outer_product_mean.proj_o"] = [
            {
                "weight": module_state_dict[f"blocks.{i}.outer_product_mean.linear_out.weight"],
                "bias": module_state_dict[f"blocks.{i}.outer_product_mean.linear_out.bias"],
            }
        ]

        # Update weights for tri_mul_out, tri_mul_in
        for name in ["tri_mul_out", "tri_mul_in"]:
            bioir_prefix = f"blocks.{i}.{name}"
            original_prefix = f"blocks.{i}.{name}"
            bioir_state_dict.update(
                get_trimul_torch_weights(module_state_dict, original_prefix, bioir_prefix, dtype=config.dtype)
            )

        # weight for tri_attn_start and tri_attn_end
        for name in ["start", "end"]:
            bioir_prefix = f"blocks.{i}.tri_attn_{name}"
            original_prefix = f"blocks.{i}.tri_att_{name}"
            bioir_state_dict.update(
                get_triattn_torch_weights(module_state_dict, original_prefix, bioir_prefix, dtype=config.dtype)
            )

        # weight for pair_transition
        bioir_state_dict[f"blocks.{i}.pair_transition.layer_norm"] = [
            {
                "weight": module_state_dict[f"blocks.{i}.pair_transition.layer_norm.weight"],
                "bias": module_state_dict[f"blocks.{i}.pair_transition.layer_norm.bias"],
            }
        ]
        bioir_state_dict[f"blocks.{i}.pair_transition.linear_1"] = [
            {
                "weight": module_state_dict[f"blocks.{i}.pair_transition.linear_1.weight"],
                "bias": module_state_dict[f"blocks.{i}.pair_transition.linear_1.bias"],
            }
        ]
        bioir_state_dict[f"blocks.{i}.pair_transition.linear_2"] = [
            {
                "weight": module_state_dict[f"blocks.{i}.pair_transition.linear_2.weight"],
                "bias": module_state_dict[f"blocks.{i}.pair_transition.linear_2.bias"],
            }
        ]
    return split_pair_bias_proj(bioir_state_dict)


def convert_hf_input_embedder_torch(
    config: BaseConfig, local_checkpoint: str = None, model_name: str = "openfold2_ptm_1", weights: dict = None
):
    """
    Convert a input embedder model from a Hugging Face checkpoint to a PyTorch model weights.
    """
    if weights is None:
        state_dict = load_weights(name=model_name, cache_path=local_checkpoint)
    else:
        state_dict = weights

    prefix = "input_embedder."

    module_state_dict = {}

    for k, v in state_dict.items():
        if k.startswith(prefix):
            module_state_dict[k.replace(prefix, "")] = v

    bioir_state_dict = {}
    bioir_state_dict["fused_linear_tf_z"] = [
        {
            "weight": module_state_dict["linear_tf_z_i.weight"],
            "bias": module_state_dict["linear_tf_z_i.bias"],
        },
        {
            "weight": module_state_dict["linear_tf_z_j.weight"],
            "bias": module_state_dict["linear_tf_z_j.bias"],
        },
    ]
    bioir_state_dict["linear_tf_m"] = [
        {
            "weight": module_state_dict["linear_tf_m.weight"],
            "bias": module_state_dict["linear_tf_m.bias"],
        }
    ]
    bioir_state_dict["linear_msa_m"] = [
        {
            "weight": module_state_dict["linear_msa_m.weight"],
            "bias": module_state_dict["linear_msa_m.bias"],
        }
    ]
    bioir_state_dict["linear_relpos"] = [
        {
            "weight": module_state_dict["linear_relpos.weight"],
            "bias": module_state_dict["linear_relpos.bias"],
        }
    ]
    return bioir_state_dict


def convert_hf_recycling_embedder_torch(
    config: BaseConfig, local_checkpoint: str = None, model_name: str = "openfold2_ptm_1", weights: dict = None
):
    """
    Convert a recycling embedder model from a Hugging Face checkpoint to a PyTorch model weights.
    """
    if weights is None:
        state_dict = load_weights(name=model_name, cache_path=local_checkpoint)
    else:
        state_dict = weights

    prefix = "recycling_embedder."
    module_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith(prefix):
            module_state_dict[k.replace(prefix, "")] = v

    bioir_state_dict = {}
    bioir_state_dict["linear"] = [
        {
            "weight": module_state_dict["linear.weight"],
            "bias": module_state_dict["linear.bias"],
        }
    ]
    bioir_state_dict["layer_norm_m"] = [
        {
            "weight": module_state_dict["layer_norm_m.weight"],
            "bias": module_state_dict["layer_norm_m.bias"],
        }
    ]
    bioir_state_dict["layer_norm_z"] = [
        {
            "weight": module_state_dict["layer_norm_z.weight"],
            "bias": module_state_dict["layer_norm_z.bias"],
        }
    ]
    return bioir_state_dict


def convert_hf_extra_msa_embedder_torch(
    config: BaseConfig, local_checkpoint: str = None, model_name: str = "openfold2_ptm_1", weights: dict = None
):
    """
    Convert a extra msa embedder model from a Hugging Face checkpoint to a PyTorch model weights.
    """
    if weights is None:
        state_dict = load_weights(name=model_name, cache_path=local_checkpoint)
    else:
        state_dict = weights

    prefix = "extra_msa_embedder."
    module_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith(prefix):
            module_state_dict[k.replace(prefix, "")] = v

    bioir_state_dict = {}
    bioir_state_dict["linear"] = [
        {
            "weight": module_state_dict["linear.weight"],
            "bias": module_state_dict["linear.bias"],
        }
    ]
    return bioir_state_dict


def convert_hf_template_embedder_torch(
    config: BaseConfig, local_checkpoint: str = None, model_name: str = "openfold2_ptm_1", weights: dict = None
):
    """
    Convert a template embedder model from a Hugging Face checkpoint to a PyTorch model weights.
    """
    if weights is None:
        state_dict = load_weights(name=model_name, cache_path=local_checkpoint)
    else:
        state_dict = weights
    module_state_dict = {}
    for k, v in state_dict.items():
        if "template" in k:
            module_state_dict[k.replace("template_embedder.", "")] = v

    bioir_state_dict = {}
    # Weight for template single embedder
    prefix = "template_angle_embedder"
    if f"{prefix}.linear_1.weight" not in module_state_dict:
        prefix = "template_single_embedder"
    bioir_state_dict["template_single_embedder.linear_1"] = [
        {
            "weight": module_state_dict[f"{prefix}.linear_1.weight"],
            "bias": module_state_dict[f"{prefix}.linear_1.bias"],
        }
    ]
    bioir_state_dict["template_single_embedder.linear_2"] = [
        {
            "weight": module_state_dict[f"{prefix}.linear_2.weight"],
            "bias": module_state_dict[f"{prefix}.linear_2.bias"],
        }
    ]

    # Weight for template pair embedder
    prefix = "template_pair_embedder"
    bioir_state_dict[f"{prefix}.linear"] = [
        {
            "weight": module_state_dict[f"{prefix}.linear.weight"],
            "bias": module_state_dict[f"{prefix}.linear.bias"],
        }
    ]

    # Weight for template pair stack
    prefix = "template_pair_stack"
    no_blocks = config.template_pair_stack.no_blocks
    for i in range(no_blocks):
        # Update weights for tri_mul_out, tri_mul_in
        # TODO: Refactor this to use a single function for loading trimul and triattn weights
        for name in ["tri_mul_out", "tri_mul_in"]:
            bioir_prefix = f"{prefix}.blocks.{i}.{name}"
            original_prefix = f"{prefix}.blocks.{i}.{name}"
            bioir_state_dict.update(
                get_trimul_torch_weights(module_state_dict, original_prefix, bioir_prefix, dtype=config.dtype)
            )

        # weight for tri_attn_start and tri_attn_end
        for name in ["start", "end"]:
            bioir_prefix = f"{prefix}.blocks.{i}.tri_attn_{name}"
            original_prefix = f"{prefix}.blocks.{i}.tri_att_{name}"
            bioir_state_dict.update(
                get_triattn_torch_weights(module_state_dict, original_prefix, bioir_prefix, dtype=config.dtype)
            )

        # weight for pair_transition
        bioir_state_dict[f"{prefix}.blocks.{i}.pair_transition.layer_norm"] = [
            {
                "weight": module_state_dict[f"{prefix}.blocks.{i}.pair_transition.layer_norm.weight"],
                "bias": module_state_dict[f"{prefix}.blocks.{i}.pair_transition.layer_norm.bias"],
            }
        ]
        bioir_state_dict[f"{prefix}.blocks.{i}.pair_transition.linear_1"] = [
            {
                "weight": module_state_dict[f"{prefix}.blocks.{i}.pair_transition.linear_1.weight"],
                "bias": module_state_dict[f"{prefix}.blocks.{i}.pair_transition.linear_1.bias"],
            }
        ]
        bioir_state_dict[f"{prefix}.blocks.{i}.pair_transition.linear_2"] = [
            {
                "weight": module_state_dict[f"{prefix}.blocks.{i}.pair_transition.linear_2.weight"],
                "bias": module_state_dict[f"{prefix}.blocks.{i}.pair_transition.linear_2.bias"],
            }
        ]
    bioir_state_dict[f"{prefix}.layer_norm"] = [
        {
            "weight": module_state_dict[f"{prefix}.layer_norm.weight"],
            "bias": module_state_dict[f"{prefix}.layer_norm.bias"],
        }
    ]

    # Weight for template pointwise attention
    prefix = "template_pointwise_att"
    bioir_state_dict[f"{prefix}.mha.q_proj"] = [
        {"weight": module_state_dict[f"{prefix}.mha.linear_q.weight"], "bias": None}
    ]
    bioir_state_dict[f"{prefix}.mha.kv_proj"] = [
        {"weight": module_state_dict[f"{prefix}.mha.linear_k.weight"], "bias": None},
        {"weight": module_state_dict[f"{prefix}.mha.linear_v.weight"], "bias": None},
    ]
    bioir_state_dict[f"{prefix}.mha.o_proj"] = [
        {
            "weight": module_state_dict[f"{prefix}.mha.linear_o.weight"],
            "bias": module_state_dict[f"{prefix}.mha.linear_o.bias"],
        }
    ]

    return split_pair_bias_proj(bioir_state_dict)


def convert_hf_template_embedder_multimer_torch(
    config: BaseConfig, local_checkpoint: str = None, model_name: str = "alphafold2_multimer_1", weights: dict = None
):

    if weights is None:
        state_dict = load_weights(name=model_name, cache_path=local_checkpoint)
    else:
        state_dict = weights

    module_state_dict = {}
    for k, v in state_dict.items():
        if "template" in k:
            module_state_dict[k.replace("template_embedder.", "")] = v

    bioir_state_dict = {}
    # Weight for template single embedder
    prefix = "template_single_embedder"
    bioir_state_dict["template_single_embedder.template_single_embedder"] = [
        {
            "weight": module_state_dict[f"{prefix}.template_single_embedder.weight"],
            "bias": module_state_dict[f"{prefix}.template_single_embedder.bias"],
        }
    ]
    bioir_state_dict["template_single_embedder.template_projector"] = [
        {
            "weight": module_state_dict[f"{prefix}.template_projector.weight"],
            "bias": module_state_dict[f"{prefix}.template_projector.bias"],
        }
    ]
    # Weight for template pair embedder
    prefix = "template_pair_embedder"
    sub_names = [
        "dgram_linear",
        "aatype_linear_1",
        "aatype_linear_2",
        "query_embedding_layer_norm",
        "query_embedding_linear",
        "pseudo_beta_mask_linear",
        "x_linear",
        "y_linear",
        "z_linear",
        "backbone_mask_linear",
    ]
    for name in sub_names:
        bioir_state_dict[f"{prefix}.{name}"] = [
            {
                "weight": module_state_dict[f"{prefix}.{name}.weight"],
                "bias": module_state_dict[f"{prefix}.{name}.bias"],
            }
        ]
    # Weight for template pair stack
    prefix = "template_pair_stack"
    no_blocks = config.template_pair_stack.no_blocks
    for i in range(no_blocks):
        # Update weights for tri_mul_out, tri_mul_in
        # TODO: Refactor this to use a single function for loading trimul and triattn weights
        for name in ["tri_mul_out", "tri_mul_in"]:
            bioir_prefix = f"{prefix}.blocks.{i}.{name}"
            original_prefix = f"{prefix}.blocks.{i}.{name}"
            bioir_state_dict.update(
                get_trimul_torch_weights(module_state_dict, original_prefix, bioir_prefix, dtype=config.dtype)
            )

        # weight for tri_attn_start and tri_attn_end
        for name in ["start", "end"]:
            bioir_prefix = f"{prefix}.blocks.{i}.tri_attn_{name}"
            original_prefix = f"{prefix}.blocks.{i}.tri_att_{name}"
            bioir_state_dict.update(
                get_triattn_torch_weights(module_state_dict, original_prefix, bioir_prefix, dtype=config.dtype)
            )
        # weight for pair_transition
        bioir_state_dict[f"{prefix}.blocks.{i}.pair_transition.layer_norm"] = [
            {
                "weight": module_state_dict[f"{prefix}.blocks.{i}.pair_transition.layer_norm.weight"],
                "bias": module_state_dict[f"{prefix}.blocks.{i}.pair_transition.layer_norm.bias"],
            }
        ]
        bioir_state_dict[f"{prefix}.blocks.{i}.pair_transition.linear_1"] = [
            {
                "weight": module_state_dict[f"{prefix}.blocks.{i}.pair_transition.linear_1.weight"],
                "bias": module_state_dict[f"{prefix}.blocks.{i}.pair_transition.linear_1.bias"],
            }
        ]
        bioir_state_dict[f"{prefix}.blocks.{i}.pair_transition.linear_2"] = [
            {
                "weight": module_state_dict[f"{prefix}.blocks.{i}.pair_transition.linear_2.weight"],
                "bias": module_state_dict[f"{prefix}.blocks.{i}.pair_transition.linear_2.bias"],
            }
        ]
    bioir_state_dict[f"{prefix}.layer_norm"] = [
        {
            "weight": module_state_dict[f"{prefix}.layer_norm.weight"],
            "bias": module_state_dict[f"{prefix}.layer_norm.bias"],
        }
    ]

    bioir_state_dict["linear_t"] = [
        {
            "weight": module_state_dict["linear_t.weight"],
            "bias": module_state_dict["linear_t.bias"],
        }
    ]

    return split_pair_bias_proj(bioir_state_dict)


def convert_hf_confidence_module_torch(
    config: BaseConfig, local_checkpoint: str = None, model_name: str = "openfold2_ptm_1", weights: dict = None
):
    if weights is None:
        state_dict = load_weights(name=model_name, cache_path=local_checkpoint)
    else:
        state_dict = weights
    prefix = "aux_heads."
    bioir_state_dict = {}
    bioir_state_dict["plddt.linear_1"] = [
        {
            "weight": state_dict[f"{prefix}plddt.linear_1.weight"],
            "bias": state_dict[f"{prefix}plddt.linear_1.bias"],
        }
    ]
    bioir_state_dict["plddt.linear_2"] = [
        {
            "weight": state_dict[f"{prefix}plddt.linear_2.weight"],
            "bias": state_dict[f"{prefix}plddt.linear_2.bias"],
        }
    ]
    bioir_state_dict["plddt.linear_3"] = [
        {
            "weight": state_dict[f"{prefix}plddt.linear_3.weight"],
            "bias": state_dict[f"{prefix}plddt.linear_3.bias"],
        }
    ]
    bioir_state_dict["plddt.layer_norm"] = [
        {
            "weight": state_dict[f"{prefix}plddt.layer_norm.weight"],
            "bias": state_dict[f"{prefix}plddt.layer_norm.bias"],
        }
    ]

    bioir_state_dict["distogram.linear"] = [
        {
            "weight": state_dict[f"{prefix}distogram.linear.weight"],
            "bias": state_dict[f"{prefix}distogram.linear.bias"],
        }
    ]

    bioir_state_dict["masked_msa.linear"] = [
        {
            "weight": state_dict[f"{prefix}masked_msa.linear.weight"],
            "bias": state_dict[f"{prefix}masked_msa.linear.bias"],
        }
    ]

    bioir_state_dict["experimentally_resolved.linear"] = [
        {
            "weight": state_dict[f"{prefix}experimentally_resolved.linear.weight"],
            "bias": state_dict[f"{prefix}experimentally_resolved.linear.bias"],
        }
    ]

    if config.tm.enabled:
        bioir_state_dict["tm.linear"] = [
            {
                "weight": state_dict[f"{prefix}tm.linear.weight"],
                "bias": state_dict[f"{prefix}tm.linear.bias"],
            }
        ]

    return bioir_state_dict


def get_point_projection_torch_weights(state_dict: dict, prefix: str) -> list[dict]:
    """Weights for one IPA ``PointProjection``, from either checkpoint layout.

    AlphaFold2-converted checkpoints nest the projection under ``.linear``, the
    way ``PointProjection`` holds it; OpenFold-trained ones store it flat. The
    tensors are identical either way, so only the source name differs.

    Args:
        state_dict: Source checkpoint tensors.
        prefix: Projection path, e.g. ``structure_module.ipa.linear_q_points``.
    """
    src = f"{prefix}.linear" if f"{prefix}.linear.weight" in state_dict else prefix
    return [
        {
            "weight": state_dict[f"{src}.weight"],
            "bias": state_dict[f"{src}.bias"],
        }
    ]


def convert_hf_structure_module_torch(
    config: BaseConfig, local_checkpoint: str = None, model_name: str = "openfold2_ptm_1", weights: dict = None
):
    """
    Convert a structure module model from a Hugging Face checkpoint to a PyTorch model weights.
    """
    if weights is None:
        state_dict = load_weights(name=model_name, cache_path=local_checkpoint)
    else:
        state_dict = weights

    bioir_state_dict = {}
    layer_path = "structure_module."
    bioir_state_dict["layer_norm_s"] = [
        {
            "weight": state_dict[f"{layer_path}layer_norm_s.weight"],
            "bias": state_dict[f"{layer_path}layer_norm_s.bias"],
        }
    ]
    bioir_state_dict["layer_norm_z"] = [
        {
            "weight": state_dict[f"{layer_path}layer_norm_z.weight"],
            "bias": state_dict[f"{layer_path}layer_norm_z.bias"],
        }
    ]
    bioir_state_dict["linear_in"] = [
        {
            "weight": state_dict[f"{layer_path}linear_in.weight"],
            "bias": state_dict[f"{layer_path}linear_in.bias"],
        }
    ]

    bioir_state_dict["ipa.linear_q"] = [
        {
            "weight": state_dict[f"{layer_path}ipa.linear_q.weight"],
            "bias": state_dict.get(f"{layer_path}ipa.linear_q.bias", None),
        }
    ]

    bioir_state_dict["ipa.linear_q_points.linear"] = get_point_projection_torch_weights(
        state_dict, f"{layer_path}ipa.linear_q_points"
    )

    if not config.is_multimer:
        bioir_state_dict["ipa.linear_kv"] = [
            {
                "weight": state_dict[f"{layer_path}ipa.linear_kv.weight"],
                "bias": state_dict[f"{layer_path}ipa.linear_kv.bias"],
            }
        ]
        bioir_state_dict["ipa.linear_kv_points.linear"] = get_point_projection_torch_weights(
            state_dict, f"{layer_path}ipa.linear_kv_points"
        )
    else:
        bioir_state_dict["ipa.linear_k"] = [
            {
                "weight": state_dict[f"{layer_path}ipa.linear_k.weight"],
                "bias": state_dict.get(f"{layer_path}ipa.linear_k.bias", None),
            }
        ]
        bioir_state_dict["ipa.linear_v"] = [
            {
                "weight": state_dict[f"{layer_path}ipa.linear_v.weight"],
                "bias": state_dict.get(f"{layer_path}ipa.linear_v.bias", None),
            }
        ]

        bioir_state_dict["ipa.linear_k_points.linear"] = get_point_projection_torch_weights(
            state_dict, f"{layer_path}ipa.linear_k_points"
        )
        bioir_state_dict["ipa.linear_v_points.linear"] = get_point_projection_torch_weights(
            state_dict, f"{layer_path}ipa.linear_v_points"
        )

    bioir_state_dict["ipa.linear_b"] = [
        {
            "weight": state_dict[f"{layer_path}ipa.linear_b.weight"],
            "bias": state_dict[f"{layer_path}ipa.linear_b.bias"],
        }
    ]
    bioir_state_dict["ipa.linear_out"] = [
        {
            "weight": state_dict[f"{layer_path}ipa.linear_out.weight"],
            "bias": state_dict[f"{layer_path}ipa.linear_out.bias"],
        }
    ]

    bioir_state_dict["layer_norm_ipa"] = [
        {
            "weight": state_dict[f"{layer_path}layer_norm_ipa.weight"],
            "bias": state_dict[f"{layer_path}layer_norm_ipa.bias"],
        }
    ]

    for transition_layer in range(config.no_transition_layers):
        bioir_state_dict[f"transition.layers.{transition_layer}.linear_1"] = [
            {
                "weight": state_dict[f"{layer_path}transition.layers.{transition_layer}.linear_1.weight"],
                "bias": state_dict[f"{layer_path}transition.layers.{transition_layer}.linear_1.bias"],
            }
        ]
        bioir_state_dict[f"transition.layers.{transition_layer}.linear_2"] = [
            {
                "weight": state_dict[f"{layer_path}transition.layers.{transition_layer}.linear_2.weight"],
                "bias": state_dict[f"{layer_path}transition.layers.{transition_layer}.linear_2.bias"],
            }
        ]
        bioir_state_dict[f"transition.layers.{transition_layer}.linear_3"] = [
            {
                "weight": state_dict[f"{layer_path}transition.layers.{transition_layer}.linear_3.weight"],
                "bias": state_dict[f"{layer_path}transition.layers.{transition_layer}.linear_3.bias"],
            }
        ]
    bioir_state_dict["transition.layer_norm"] = [
        {
            "weight": state_dict[f"{layer_path}transition.layer_norm.weight"],
            "bias": state_dict[f"{layer_path}transition.layer_norm.bias"],
        }
    ]

    bioir_state_dict["bb_update.linear"] = [
        {
            "weight": state_dict[f"{layer_path}bb_update.linear.weight"],
            "bias": state_dict[f"{layer_path}bb_update.linear.bias"],
        }
    ]

    bioir_state_dict["angle_resnet.linear_in"] = [
        {
            "weight": state_dict[f"{layer_path}angle_resnet.linear_in.weight"],
            "bias": state_dict[f"{layer_path}angle_resnet.linear_in.bias"],
        }
    ]
    bioir_state_dict["angle_resnet.linear_initial"] = [
        {
            "weight": state_dict[f"{layer_path}angle_resnet.linear_initial.weight"],
            "bias": state_dict[f"{layer_path}angle_resnet.linear_initial.bias"],
        }
    ]
    for block_layer in range(config.no_resnet_blocks):
        bioir_state_dict[f"angle_resnet.layers.{block_layer}.linear_1"] = [
            {
                "weight": state_dict[f"{layer_path}angle_resnet.layers.{block_layer}.linear_1.weight"],
                "bias": state_dict[f"{layer_path}angle_resnet.layers.{block_layer}.linear_1.bias"],
            }
        ]
        bioir_state_dict[f"angle_resnet.layers.{block_layer}.linear_2"] = [
            {
                "weight": state_dict[f"{layer_path}angle_resnet.layers.{block_layer}.linear_2.weight"],
                "bias": state_dict[f"{layer_path}angle_resnet.layers.{block_layer}.linear_2.bias"],
            }
        ]
    bioir_state_dict["angle_resnet.linear_out"] = [
        {
            "weight": state_dict[f"{layer_path}angle_resnet.linear_out.weight"],
            "bias": state_dict[f"{layer_path}angle_resnet.linear_out.bias"],
        }
    ]

    bioir_state_dict["ipa.head_weights"] = state_dict[f"{layer_path}ipa.head_weights"]

    return bioir_state_dict


# AlphaFold2 monomer JAX archives
#
# The mappings follow OpenFold's import_jax_weights_ (Apache-2.0, AlQuraishi
# Laboratory and DeepMind Technologies). Each stacked JAX array has a leading
# block axis that maps to individual OpenFold parameters under blocks.{i}.
_NPZ_PREFIX = "alphafold/alphafold_iteration/"

_Archive = Mapping[str, np.ndarray]
_Transform = Callable[[torch.Tensor], torch.Tensor]


def _linear(w: torch.Tensor) -> torch.Tensor:
    """Map rank-2 ``[in, out]`` to ``[out, in]`` or rank-1 ``[out]`` to ``[out, 1]``.

    The reader supplies CPU ``float32`` weights.
    """
    return w.unsqueeze(-1) if w.ndim == 1 else w.transpose(-1, -2)


def _linear_mha(w: torch.Tensor) -> torch.Tensor:
    """Map the reader's CPU ``float32`` weights from ``[in, heads, channels]`` to ``[heads * channels, in]``."""
    return w.reshape(*w.shape[:-2], -1).transpose(-1, -2)


def _linear_mha_out(w: torch.Tensor) -> torch.Tensor:
    """Map the reader's CPU ``float32`` weights from ``[heads, channels, out]`` to ``[out, heads * channels]``."""
    return w.reshape(*w.shape[:-3], -1, w.shape[-1]).transpose(-1, -2)


def _bias_mha(w: torch.Tensor) -> torch.Tensor:
    """Flatten the reader's CPU ``float32`` bias from ``[heads, channels]`` to ``[heads * channels]``."""
    return w.reshape(*w.shape[:-2], -1)


def _identity(w: torch.Tensor) -> torch.Tensor:
    """Preserve the shape and axis order of the reader's CPU ``float32`` tensor of any rank."""
    return w


# A rule maps one JAX leaf to one PyTorch parameter:
# (JAX path below the iteration prefix, PyTorch name, transform).
_Rule = tuple[str, str, _Transform]


def _linear_rules(jax: str, torch_name: str) -> list[_Rule]:
    return [
        (f"{jax}//weights", f"{torch_name}.weight", _linear),
        (f"{jax}//bias", f"{torch_name}.bias", _identity),
    ]


def _layer_norm_rules(jax: str, torch_name: str) -> list[_Rule]:
    return [
        (f"{jax}//scale", f"{torch_name}.weight", _identity),
        (f"{jax}//offset", f"{torch_name}.bias", _identity),
    ]


def _attention_rules(
    jax: str, torch_name: str, *, gated: bool = True, kv_transform: _Transform = _linear_mha
) -> list[_Rule]:
    rules: list[_Rule] = [
        (f"{jax}//query_w", f"{torch_name}.linear_q.weight", _linear_mha),
        (f"{jax}//key_w", f"{torch_name}.linear_k.weight", kv_transform),
        (f"{jax}//value_w", f"{torch_name}.linear_v.weight", kv_transform),
        (f"{jax}//output_w", f"{torch_name}.linear_o.weight", _linear_mha_out),
        (f"{jax}//output_b", f"{torch_name}.linear_o.bias", _identity),
    ]
    if gated:
        rules += [
            (f"{jax}//gating_w", f"{torch_name}.linear_g.weight", _linear_mha),
            (f"{jax}//gating_b", f"{torch_name}.linear_g.bias", _bias_mha),
        ]
    return rules


def _tri_att_rules(jax: str, t: str) -> list[_Rule]:
    return [
        *_layer_norm_rules(f"{jax}/query_norm", f"{t}.layer_norm"),
        (f"{jax}//feat_2d_weights", f"{t}.linear.weight", _linear),
        *_attention_rules(f"{jax}/attention", f"{t}.mha"),
    ]


def _tri_mul_rules(jax: str, t: str, outgoing: bool) -> list[_Rule]:
    # AlphaFold swaps the pseudocode's a and b between outgoing and incoming.
    left, right = ("a", "b") if outgoing else ("b", "a")
    return [
        *_layer_norm_rules(f"{jax}/layer_norm_input", f"{t}.layer_norm_in"),
        *_linear_rules(f"{jax}/left_projection", f"{t}.linear_{left}_p"),
        *_linear_rules(f"{jax}/right_projection", f"{t}.linear_{right}_p"),
        *_linear_rules(f"{jax}/left_gate", f"{t}.linear_{left}_g"),
        *_linear_rules(f"{jax}/right_gate", f"{t}.linear_{right}_g"),
        *_layer_norm_rules(f"{jax}/center_layer_norm", f"{t}.layer_norm_out"),
        *_linear_rules(f"{jax}/output_projection", f"{t}.linear_z"),
        *_linear_rules(f"{jax}/gating_linear", f"{t}.linear_g"),
    ]


def _transition_rules(jax: str, t: str) -> list[_Rule]:
    return [
        *_layer_norm_rules(f"{jax}/input_layer_norm", f"{t}.layer_norm"),
        *_linear_rules(f"{jax}/transition1", f"{t}.linear_1"),
        *_linear_rules(f"{jax}/transition2", f"{t}.linear_2"),
    ]


def _evoformer_block_rules(is_extra_msa: bool) -> list[_Rule]:
    """Rules relative to one block; the JAX side is the stacked ``*_iteration``."""
    row = "msa_row_attention_with_pair_bias"
    rules: list[_Rule] = [
        *_layer_norm_rules(f"{row}/query_norm", "msa_att_row.layer_norm_m"),
        *_attention_rules(f"{row}/attention", "msa_att_row.mha"),
        *_layer_norm_rules(f"{row}/feat_2d_norm", "msa_att_row.layer_norm_z"),
        (f"{row}//feat_2d_weights", "msa_att_row.linear_z.weight", _linear),
    ]
    if is_extra_msa:
        col = "msa_column_global_attention"
        rules += [
            *_layer_norm_rules(f"{col}/query_norm", "msa_att_col.layer_norm_m"),
            # Global attention shares one key and one value head.
            *_attention_rules(f"{col}/attention", "msa_att_col.global_attention", kv_transform=_linear),
        ]
    else:
        col = "msa_column_attention"
        rules += [
            *_layer_norm_rules(f"{col}/query_norm", "msa_att_col._msa_att.layer_norm_m"),
            *_attention_rules(f"{col}/attention", "msa_att_col._msa_att.mha"),
        ]
    rules += [
        *_transition_rules("msa_transition", "msa_transition"),
        *_layer_norm_rules("outer_product_mean/layer_norm_input", "outer_product_mean.layer_norm"),
        *_linear_rules("outer_product_mean/left_projection", "outer_product_mean.linear_1"),
        *_linear_rules("outer_product_mean/right_projection", "outer_product_mean.linear_2"),
        # [c, c, out] -> [out, c * c]
        ("outer_product_mean//output_w", "outer_product_mean.linear_out.weight", _linear_mha_out),
        ("outer_product_mean//output_b", "outer_product_mean.linear_out.bias", _identity),
        *_pair_stack_rules("pair_stack."),
    ]
    return rules


def _pair_stack_rules(prefix: str = "") -> list[_Rule]:
    """The template and Evoformer blocks use the same pair operations."""
    return [
        *_tri_att_rules("triangle_attention_starting_node", f"{prefix}tri_att_start"),
        *_tri_att_rules("triangle_attention_ending_node", f"{prefix}tri_att_end"),
        *_tri_mul_rules("triangle_multiplication_outgoing", f"{prefix}tri_mul_out", outgoing=True),
        *_tri_mul_rules("triangle_multiplication_incoming", f"{prefix}tri_mul_in", outgoing=False),
        *_transition_rules("pair_transition", f"{prefix}pair_transition"),
    ]


def _fold_iteration_rules() -> list[_Rule]:
    f = "structure_module/fold_iteration"
    t = "structure_module"
    return [
        *_linear_rules(f"{f}/invariant_point_attention/q_scalar", f"{t}.ipa.linear_q"),
        *_linear_rules(f"{f}/invariant_point_attention/kv_scalar", f"{t}.ipa.linear_kv"),
        *_linear_rules(f"{f}/invariant_point_attention/q_point_local", f"{t}.ipa.linear_q_points.linear"),
        *_linear_rules(f"{f}/invariant_point_attention/kv_point_local", f"{t}.ipa.linear_kv_points.linear"),
        (f"{f}/invariant_point_attention//trainable_point_weights", f"{t}.ipa.head_weights", _identity),
        *_linear_rules(f"{f}/invariant_point_attention/attention_2d", f"{t}.ipa.linear_b"),
        *_linear_rules(f"{f}/invariant_point_attention/output_projection", f"{t}.ipa.linear_out"),
        *_layer_norm_rules(f"{f}/attention_layer_norm", f"{t}.layer_norm_ipa"),
        *_linear_rules(f"{f}/transition", f"{t}.transition.layers.0.linear_1"),
        *_linear_rules(f"{f}/transition_1", f"{t}.transition.layers.0.linear_2"),
        *_linear_rules(f"{f}/transition_2", f"{t}.transition.layers.0.linear_3"),
        *_layer_norm_rules(f"{f}/transition_layer_norm", f"{t}.transition.layer_norm"),
        *_linear_rules(f"{f}/affine_update", f"{t}.bb_update.linear"),
        *_linear_rules(f"{f}/rigid_sidechain/input_projection", f"{t}.angle_resnet.linear_in"),
        *_linear_rules(f"{f}/rigid_sidechain/input_projection_1", f"{t}.angle_resnet.linear_initial"),
        *_linear_rules(f"{f}/rigid_sidechain/resblock1", f"{t}.angle_resnet.layers.0.linear_1"),
        *_linear_rules(f"{f}/rigid_sidechain/resblock2", f"{t}.angle_resnet.layers.0.linear_2"),
        *_linear_rules(f"{f}/rigid_sidechain/resblock1_1", f"{t}.angle_resnet.layers.1.linear_1"),
        *_linear_rules(f"{f}/rigid_sidechain/resblock2_1", f"{t}.angle_resnet.layers.1.linear_2"),
        *_linear_rules(f"{f}/rigid_sidechain/unnormalized_angles", f"{t}.angle_resnet.linear_out"),
    ]


def _single_rules() -> list[_Rule]:
    """Parameters that are not stacked and always present."""
    e = "evoformer"
    return [
        *_linear_rules(f"{e}/preprocess_1d", "input_embedder.linear_tf_m"),
        *_linear_rules(f"{e}/preprocess_msa", "input_embedder.linear_msa_m"),
        *_linear_rules(f"{e}/left_single", "input_embedder.linear_tf_z_i"),
        *_linear_rules(f"{e}/right_single", "input_embedder.linear_tf_z_j"),
        *_linear_rules(f"{e}/prev_pos_linear", "recycling_embedder.linear"),
        *_layer_norm_rules(f"{e}/prev_msa_first_row_norm", "recycling_embedder.layer_norm_m"),
        *_layer_norm_rules(f"{e}/prev_pair_norm", "recycling_embedder.layer_norm_z"),
        *_linear_rules(f"{e}/pair_activiations", "input_embedder.linear_relpos"),
        *_linear_rules(f"{e}/extra_msa_activations", "extra_msa_embedder.linear"),
        *_linear_rules(f"{e}/single_activations", "evoformer.linear"),
        *_layer_norm_rules("structure_module/single_layer_norm", "structure_module.layer_norm_s"),
        *_linear_rules("structure_module/initial_projection", "structure_module.linear_in"),
        *_layer_norm_rules("structure_module/pair_layer_norm", "structure_module.layer_norm_z"),
        *_fold_iteration_rules(),
        *_layer_norm_rules("predicted_lddt_head/input_layer_norm", "aux_heads.plddt.layer_norm"),
        *_linear_rules("predicted_lddt_head/act_0", "aux_heads.plddt.linear_1"),
        *_linear_rules("predicted_lddt_head/act_1", "aux_heads.plddt.linear_2"),
        *_linear_rules("predicted_lddt_head/logits", "aux_heads.plddt.linear_3"),
        *_linear_rules("distogram_head/half_logits", "aux_heads.distogram.linear"),
        *_linear_rules("experimentally_resolved_head/logits", "aux_heads.experimentally_resolved.linear"),
        *_linear_rules("masked_msa_head/logits", "aux_heads.masked_msa.linear"),
    ]


def _template_rules() -> list[_Rule]:
    """Template embedder parameters, not stacked. Present in model 1 and 2 only."""
    e = "evoformer/template_embedding/single_template_embedding"
    return [
        *_linear_rules(f"{e}/embedding2d", "template_embedder.template_pair_embedder.linear"),
        *_layer_norm_rules(f"{e}/output_layer_norm", "template_embedder.template_pair_stack.layer_norm"),
        *_attention_rules(
            "evoformer/template_embedding/attention",
            "template_embedder.template_pointwise_att.mha",
            gated=False,
        ),
        *_linear_rules("evoformer/template_single_embedding", "template_embedder.template_single_embedder.linear_1"),
        *_linear_rules("evoformer/template_projection", "template_embedder.template_single_embedder.linear_2"),
    ]


def _tm_rules() -> list[_Rule]:
    return _linear_rules("predicted_aligned_error_head/logits", "aux_heads.tm.linear")


def _jax_key(path: str) -> str:
    return _NPZ_PREFIX + path


def _read(data: _Archive, path: str, unused: set[str]) -> torch.Tensor:
    key = _jax_key(path)
    unused.remove(key)
    return torch.as_tensor(data[key], dtype=torch.float32, device="cpu")


def _emit_single(data: _Archive, rules: list[_Rule], out: dict[str, torch.Tensor], unused: set[str]) -> None:
    for path, name, transform in rules:
        out[name] = transform(_read(data, path, unused)).contiguous()


def _emit_stacked(
    data: _Archive,
    jax_prefix: str,
    torch_prefix: str,
    rules: list[_Rule],
    out: dict[str, torch.Tensor],
    unused: set[str],
) -> None:
    """Split each stacked array along axis 0 into ``{torch_prefix}.{i}.{name}``."""
    n_blocks = None
    for path, name, transform in rules:
        full = f"{jax_prefix}/{path}"
        stacked = _read(data, full, unused)
        if stacked.ndim == 0:
            raise ValueError(f"{full}: missing leading block axis")
        if n_blocks is None:
            n_blocks = stacked.shape[0]
        elif stacked.shape[0] != n_blocks:
            raise ValueError(f"{full}: {stacked.shape[0]} blocks, expected {n_blocks}")
        for i, w in enumerate(torch.unbind(stacked, 0)):
            out[f"{torch_prefix}.{i}.{name}"] = transform(w).contiguous()


def load_alphafold2_jax_params(path: str | Path) -> dict[str, torch.Tensor]:
    """Load an AlphaFold2 monomer ``.npz`` into an OpenFold-named state dict.

    The archive determines whether to load templates (sets 1 and 2) and the pTM head.

    Args:
        path: Path to a monomer parameter archive.

    Returns:
        Contiguous CPU float32 tensors with OpenFold parameter names.

    Raises:
        ValueError: The file is not a monomer NPZ archive, a parameter is unknown, or a stack
            lacks a block axis or has inconsistent block counts.
        KeyError: A required parameter is missing.
    """
    path = Path(path)
    if "multimer" in path.name:
        raise ValueError(f"{path.name}: AlphaFold2 multimer parameters are not supported by this reader")
    out: dict[str, torch.Tensor] = {}
    archive = np.load(path, allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError(f"{path.name}: expected an NPZ archive")
    with archive as data:
        unused = set(data.files)
        _emit_single(data, _single_rules(), out, unused)
        _emit_stacked(
            data, "evoformer/extra_msa_stack", "extra_msa_stack.blocks", _evoformer_block_rules(True), out, unused
        )
        _emit_stacked(
            data, "evoformer/evoformer_iteration", "evoformer.blocks", _evoformer_block_rules(False), out, unused
        )
        if any(k.startswith(_jax_key("evoformer/template_embedding/")) for k in unused):
            _emit_single(data, _template_rules(), out, unused)
            _emit_stacked(
                data,
                "evoformer/template_embedding/single_template_embedding/template_pair_stack/__layer_stack_no_state",
                "template_embedder.template_pair_stack.blocks",
                _pair_stack_rules(),
                out,
                unused,
            )
        if any(k.startswith(_jax_key("predicted_aligned_error_head/")) for k in unused):
            _emit_single(data, _tm_rules(), out, unused)
    if unused:
        raise ValueError(f"{path.name}: unrecognised AlphaFold2 parameters, e.g. {sorted(unused)[:3]}")
    return out
