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
"""Checkpoint conversion helpers for Boltz-2 Affinity modules."""

from bionemo_ir._torch.layers.triangle_nodes import split_pair_bias_proj
from bionemo_ir.configs import BaseConfig
from bionemo_ir.hubs import load_weights
from bionemo_ir.hubs.support_matrix import ScoringSupportMatrix as ScoreSupMat


def convert_hf_affinity_module_torch(
    config: BaseConfig = None,
    local_checkpoint: str = None,
    model_name: str = ScoreSupMat.Boltz2Affinity,
    weights: dict = None,
    affinity_module_name: str = "affinity_module1",
    **kwargs,
):
    """Load an affinity module's weights from a PyTorch checkpoint."""
    del config, kwargs
    if weights is None:
        state_dict = load_weights(name=model_name, cache_path=local_checkpoint)
    else:
        state_dict = weights

    prefix = f"{affinity_module_name}."
    all_keys = len([k for k in state_dict.keys() if k.startswith(f"{prefix}pairformer_stack.layers")])
    keys_layer_0 = len([k for k in state_dict.keys() if k.startswith(f"{prefix}pairformer_stack.layers.0.")])
    pairformer_num_blocks = all_keys // keys_layer_0

    module_state_dict = {k.replace(prefix, ""): v for k, v in state_dict.items() if k.startswith(prefix)}

    bioir_state_dict = {}
    bioir_state_dict["dist_bin_pairwise_embed"] = [{"weight": module_state_dict["dist_bin_pairwise_embed.weight"]}]
    bioir_state_dict["fused_s_to_z"] = [
        {"weight": module_state_dict["s_to_z_prod_in1.weight"]},
        {"weight": module_state_dict["s_to_z_prod_in2.weight"]},
    ]
    bioir_state_dict["z_norm"] = [
        {"weight": module_state_dict["z_norm.weight"], "bias": module_state_dict["z_norm.bias"]}
    ]
    bioir_state_dict["z_linear"] = [{"weight": module_state_dict["z_linear.weight"]}]

    all_keys = len([k for k in state_dict.keys() if k.startswith(f"{prefix}pairwise_conditioner.transitions")])
    keys_layer_0 = len([k for k in state_dict.keys() if k.startswith(f"{prefix}pairwise_conditioner.transitions.0.")])
    num_transitions = all_keys // keys_layer_0
    bioir_state_dict["pairwise_conditioner.init_proj_norm"] = [
        {
            "weight": module_state_dict["pairwise_conditioner.dim_pairwise_init_proj.0.weight"],
            "bias": module_state_dict["pairwise_conditioner.dim_pairwise_init_proj.0.bias"],
        }
    ]
    bioir_state_dict["pairwise_conditioner.init_proj_linear"] = [
        {"weight": module_state_dict["pairwise_conditioner.dim_pairwise_init_proj.1.weight"]}
    ]
    for i in range(num_transitions):
        bioir_state_dict[f"pairwise_conditioner.transitions.{i}.norm"] = [
            {
                "weight": module_state_dict[f"pairwise_conditioner.transitions.{i}.norm.weight"],
                "bias": module_state_dict[f"pairwise_conditioner.transitions.{i}.norm.bias"],
            }
        ]
        bioir_state_dict[f"pairwise_conditioner.transitions.{i}.fused_fc2_fc1"] = [
            {"weight": module_state_dict[f"pairwise_conditioner.transitions.{i}.fc2.weight"]},
            {"weight": module_state_dict[f"pairwise_conditioner.transitions.{i}.fc1.weight"]},
        ]
        bioir_state_dict[f"pairwise_conditioner.transitions.{i}.fc3"] = [
            {"weight": module_state_dict[f"pairwise_conditioner.transitions.{i}.fc3.weight"]}
        ]

    for i in range(pairformer_num_blocks):
        for name in ["tri_mul_out", "tri_mul_in"]:
            bioir_state_dict[f"pairformer_stack.layers.{i}.{name}.norm_in"] = [
                {
                    "weight": module_state_dict[f"pairformer_stack.layers.{i}.{name}.norm_in.weight"],
                    "bias": module_state_dict[f"pairformer_stack.layers.{i}.{name}.norm_in.bias"],
                }
            ]
            w = module_state_dict[f"pairformer_stack.layers.{i}.{name}.p_in.weight"]
            p_in_0_weight, p_in_1_weight = w.chunk(2, dim=0)
            bioir_state_dict[f"pairformer_stack.layers.{i}.{name}.p_in"] = [
                {"weight": p_in_0_weight},
                {"weight": p_in_1_weight},
            ]
            w = module_state_dict[f"pairformer_stack.layers.{i}.{name}.g_in.weight"]
            g_in_0_weight, g_in_1_weight = w.chunk(2, dim=0)
            bioir_state_dict[f"pairformer_stack.layers.{i}.{name}.g_in"] = [
                {"weight": g_in_0_weight},
                {"weight": g_in_1_weight},
            ]
            bioir_state_dict[f"pairformer_stack.layers.{i}.{name}.norm_out"] = [
                {
                    "weight": module_state_dict[f"pairformer_stack.layers.{i}.{name}.norm_out.weight"],
                    "bias": module_state_dict[f"pairformer_stack.layers.{i}.{name}.norm_out.bias"],
                }
            ]
            bioir_state_dict[f"pairformer_stack.layers.{i}.{name}.p_out"] = [
                {"weight": module_state_dict[f"pairformer_stack.layers.{i}.{name}.p_out.weight"]}
            ]
            bioir_state_dict[f"pairformer_stack.layers.{i}.{name}.g_out"] = [
                {"weight": module_state_dict[f"pairformer_stack.layers.{i}.{name}.g_out.weight"]}
            ]

        for name in ["start", "end"]:
            bioir_state_dict[f"pairformer_stack.layers.{i}.tri_attn_{name}.layer_norm"] = [
                {
                    "weight": module_state_dict[f"pairformer_stack.layers.{i}.tri_att_{name}.layer_norm.weight"],
                    "bias": module_state_dict[f"pairformer_stack.layers.{i}.tri_att_{name}.layer_norm.bias"],
                }
            ]
            bioir_state_dict[f"pairformer_stack.layers.{i}.tri_attn_{name}.mha.in_proj"] = [
                {"weight": module_state_dict[f"pairformer_stack.layers.{i}.tri_att_{name}.mha.linear_q.weight"]},
                {"weight": module_state_dict[f"pairformer_stack.layers.{i}.tri_att_{name}.mha.linear_k.weight"]},
                {"weight": module_state_dict[f"pairformer_stack.layers.{i}.tri_att_{name}.mha.linear_v.weight"]},
                {"weight": module_state_dict[f"pairformer_stack.layers.{i}.tri_att_{name}.mha.linear_g.weight"]},
                {"weight": module_state_dict[f"pairformer_stack.layers.{i}.tri_att_{name}.linear.weight"]},
            ]
            bioir_state_dict[f"pairformer_stack.layers.{i}.tri_attn_{name}.mha.o_proj"] = [
                {"weight": module_state_dict[f"pairformer_stack.layers.{i}.tri_att_{name}.mha.linear_o.weight"]}
            ]

        for name in ["z"]:
            bioir_state_dict[f"pairformer_stack.layers.{i}.transition_{name}.norm"] = [
                {
                    "weight": module_state_dict[f"pairformer_stack.layers.{i}.transition_{name}.norm.weight"],
                    "bias": module_state_dict[f"pairformer_stack.layers.{i}.transition_{name}.norm.bias"],
                }
            ]
            bioir_state_dict[f"pairformer_stack.layers.{i}.transition_{name}.fused_fc2_fc1"] = [
                {"weight": module_state_dict[f"pairformer_stack.layers.{i}.transition_{name}.fc2.weight"]},
                {"weight": module_state_dict[f"pairformer_stack.layers.{i}.transition_{name}.fc1.weight"]},
            ]
            bioir_state_dict[f"pairformer_stack.layers.{i}.transition_{name}.fc3"] = [
                {"weight": module_state_dict[f"pairformer_stack.layers.{i}.transition_{name}.fc3.weight"]}
            ]

    bioir_state_dict["affinity_heads.affinity_out_mlp_linear_0"] = [
        {
            "weight": module_state_dict["affinity_heads.affinity_out_mlp.0.weight"],
            "bias": module_state_dict["affinity_heads.affinity_out_mlp.0.bias"],
        }
    ]
    bioir_state_dict["affinity_heads.affinity_out_mlp_linear_1"] = [
        {
            "weight": module_state_dict["affinity_heads.affinity_out_mlp.2.weight"],
            "bias": module_state_dict["affinity_heads.affinity_out_mlp.2.bias"],
        }
    ]
    bioir_state_dict["affinity_heads.to_affinity_pred_value_0"] = [
        {
            "weight": module_state_dict["affinity_heads.to_affinity_pred_value.0.weight"],
            "bias": module_state_dict["affinity_heads.to_affinity_pred_value.0.bias"],
        }
    ]
    bioir_state_dict["affinity_heads.to_affinity_pred_value_1"] = [
        {
            "weight": module_state_dict["affinity_heads.to_affinity_pred_value.2.weight"],
            "bias": module_state_dict["affinity_heads.to_affinity_pred_value.2.bias"],
        }
    ]
    bioir_state_dict["affinity_heads.to_affinity_pred_value_2"] = [
        {
            "weight": module_state_dict["affinity_heads.to_affinity_pred_value.4.weight"],
            "bias": module_state_dict["affinity_heads.to_affinity_pred_value.4.bias"],
        }
    ]
    bioir_state_dict["affinity_heads.to_affinity_pred_score_0"] = [
        {
            "weight": module_state_dict["affinity_heads.to_affinity_pred_score.0.weight"],
            "bias": module_state_dict["affinity_heads.to_affinity_pred_score.0.bias"],
        }
    ]
    bioir_state_dict["affinity_heads.to_affinity_pred_score_1"] = [
        {
            "weight": module_state_dict["affinity_heads.to_affinity_pred_score.2.weight"],
            "bias": module_state_dict["affinity_heads.to_affinity_pred_score.2.bias"],
        }
    ]
    bioir_state_dict["affinity_heads.to_affinity_pred_score_2"] = [
        {
            "weight": module_state_dict["affinity_heads.to_affinity_pred_score.4.weight"],
            "bias": module_state_dict["affinity_heads.to_affinity_pred_score.4.bias"],
        }
    ]
    bioir_state_dict["affinity_heads.to_affinity_logits_binary"] = [
        {
            "weight": module_state_dict["affinity_heads.to_affinity_logits_binary.weight"],
            "bias": module_state_dict["affinity_heads.to_affinity_logits_binary.bias"],
        }
    ]
    return split_pair_bias_proj(bioir_state_dict)
