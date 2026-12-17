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
"""Boltz-2 Affinity model module."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from bionemo_ir._torch.layers.normalization import replace_with_fused_layernorm
from bionemo_ir._torch.modules.boltz.affinity import (
    AffinityModule,
    compute_distogram,
    create_cross_pair_mask,
    get_best_coords,
)
from bionemo_ir._torch.modules.boltz.physical.steering import BoltzSteeringParams
from bionemo_ir.hubs import load_weights as load_weights_from_hubs
from bionemo_ir.hubs.local import load_local_weights
from bionemo_ir.hubs.support_matrix import ScoringSupportMatrix as ScoreSupMat
from bionemo_ir.logger import logger
from bionemo_ir.models.boltz2.modeling import Boltz2
from bionemo_ir.models.optimize_module_setter import OptimizedModuleSetterMixin
from bionemo_ir.runtime.threading import clamped_torch_threads

from .config import PRETRAINED_CONFIG_REGISTRY, Boltz2AffinityConfig
from .convert import convert_hf_affinity_module_torch

_MW_CORRECTION_COEF = 1.03525938
_MW_CORRECTION_EXPONENT = 0.3
_MW_CORRECTION_MW_COEF = -0.59992683
_MW_CORRECTION_BIAS = 2.83288489


class Boltz2Affinity(Boltz2, OptimizedModuleSetterMixin):
    def __init__(
        self,
        config: Boltz2AffinityConfig | None = None,
        model_name: str | None = None,
        include_load_weights: bool = True,
        checkpoint_path: str | Path | None = None,
    ):
        if config is None:
            config = Boltz2Affinity.get_pretrained_config()

        super().__init__(config=config, include_load_weights=False)

        self.model_name = model_name or ScoreSupMat.Boltz2Affinity
        self.config = config
        self.affinity_module1 = AffinityModule(self.config.affinity.module1)
        self.affinity_module2 = AffinityModule(self.config.affinity.module2)

        boundaries = torch.linspace(
            2, self.config.affinity.module1.max_dist, self.config.affinity.module1.num_dist_bins - 1
        )
        self.register_buffer("boundaries_1", boundaries)
        boundaries = torch.linspace(
            2, self.config.affinity.module2.max_dist, self.config.affinity.module2.num_dist_bins - 1
        )
        self.register_buffer("boundaries_2", boundaries)

        if include_load_weights:
            if checkpoint_path is not None:
                weights = load_local_weights(self.model_name, cache_path=checkpoint_path)
                self.load_weights(weights)
            else:
                self.load_weights()
        # ``Boltz2.__init__`` rewrote the base model before these affinity
        # modules existed, so apply the idempotent rewrite once more.
        replace_with_fused_layernorm(self)

    @staticmethod
    def get_pretrained_config(model_name: str = ScoreSupMat.Boltz2Affinity) -> Boltz2AffinityConfig:
        config_class = PRETRAINED_CONFIG_REGISTRY.get(model_name)
        if config_class is None:
            raise ValueError(f"Boltz2Affinity pretrained config not found for model name: {model_name}")
        config = Boltz2._configure_pretrained_config(config_class())
        # Affinity cross_pair_mask is bipartite, not left-aligned; CuTeDSL rejects it.
        tri_backend = "CUEQUIV"
        for affinity_module_config in (config.affinity.module1, config.affinity.module2):
            affinity_module_config.set_dtype(torch.bfloat16)
            affinity_module_config.set_triangle_attention_backend(tri_backend)
        return config

    def load_weights(self, weights: dict | None = None) -> None:
        if weights is None:
            weights = load_weights_from_hubs(name=self.model_name)
        super().load_weights(weights)
        self.load_affinity_weights(weights)

    @clamped_torch_threads()
    def load_affinity_weights(self, weights: dict | None = None) -> None:
        if weights is None:
            logger.info("Input weights is None, try to load weights from hubs")
            weights = load_weights_from_hubs(name=self.model_name)
        affinity_weights_1 = convert_hf_affinity_module_torch(
            config=self.config.affinity.module1,
            weights=weights,
            model_name=self.model_name,
            affinity_module_name="affinity_module1",
        )
        affinity_weights_2 = convert_hf_affinity_module_torch(
            config=self.config.affinity.module2,
            weights=weights,
            model_name=self.model_name,
            affinity_module_name="affinity_module2",
        )
        self.affinity_module1.load_weights(affinity_weights_1)
        self.affinity_module2.load_weights(affinity_weights_2)

    def forward(
        self,
        feed_dict: dict[str, torch.Tensor],
        recycling_steps: int = 3,
        num_sampling_steps: int | None = 200,
        diffusion_samples: int = 1,
        max_parallel_samples: int | None = None,
        steering_args: BoltzSteeringParams | None = None,
        sampling_seed: int | None = None,
        affinity_mw_correction: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        """Predict the affinity of the binder ligand of ``feed_dict``.

        Args:
            affinity_mw_correction: Add the molecular-weight correction to ``affinity_pred_value`` (OSS
                ``--affinity_mw_correction``). ``None`` takes ``config.affinity_mw_correction``. Set per request
                through ``runtime_args`` to switch it without rebuilding the model. ``True`` needs ``affinity_mw`` in
                ``feed_dict``, which the affinity featurizer computes from the ligand.
        """
        if steering_args is not None:
            steering_args.physical_guidance_update = False
            steering_args.contact_guidance_update = False

        boltz2_output_dictionary, affinity_output_dictionary = super().forward(
            feed_dict=feed_dict,
            recycling_steps=recycling_steps,
            num_sampling_steps=num_sampling_steps,
            diffusion_samples=diffusion_samples,
            max_parallel_samples=max_parallel_samples,
            steering_args=steering_args,
            affinity=True,
            sampling_seed=sampling_seed,
        )

        s_inputs_affinity = self.input_embedder(
            **self.get_module_feed_dict(feed_dict, "input_embedder_affinity"),
            attn_metadata=affinity_output_dictionary["attention_metadata"],
        )

        # Get the best coordinates to get the affinity prediction.
        best_coords = get_best_coords(boltz2_output_dictionary["coords"], boltz2_output_dictionary["iptm"])

        cross_pair_mask_0, cross_pair_mask_1 = create_cross_pair_mask(
            feed_dict["token_pad_mask"],
            feed_dict["mol_type"],
            feed_dict["affinity_token_mask"],
            include_mask_for_head=True,
        )

        affinity_dtype = self.config.affinity.module1.torch_dtype
        assert self.config.affinity.module2.torch_dtype == affinity_dtype, (
            "Boltz2Affinity expects affinity.module1 and affinity.module2 to "
            "share the same dtype; got "
            f"{affinity_dtype} vs {self.config.affinity.module2.torch_dtype}."
        )
        cross_pair_mask_0 = cross_pair_mask_0.to(affinity_dtype)
        cross_pair_mask_1 = cross_pair_mask_1.to(affinity_dtype)
        z_affinity = affinity_output_dictionary["z"].to(affinity_dtype) * cross_pair_mask_0.unsqueeze(-1)
        s_inputs_affinity = s_inputs_affinity.to(affinity_dtype)

        affinity_probabilities = []
        affinity_pred_values = []
        affinity_embeddings = []
        for boundaries, affinity_module in zip(
            [self.boundaries_1, self.boundaries_2],
            [self.affinity_module1, self.affinity_module2],
            strict=True,
        ):
            distogram = compute_distogram(best_coords, boundaries, feed_dict["token_to_rep_atom"])

            pred_value, logits_binary, affinity_embedding = affinity_module(
                s=s_inputs_affinity,
                z=z_affinity,
                distogram=distogram,
                cross_pair_mask_0=cross_pair_mask_0,
                cross_pair_mask_1=cross_pair_mask_1,
                attn_metadatas={},
            )

            affinity_pred_values.append(pred_value)
            affinity_probabilities.append(F.sigmoid(logits_binary))
            affinity_embeddings.append(affinity_embedding)

        affinity_pred_value = torch.concat(affinity_pred_values).mean()
        affinity_probability_binary = torch.concat(affinity_probabilities).mean()
        apply_mw_correction = (
            bool(getattr(self.config, "affinity_mw_correction", False))
            if affinity_mw_correction is None
            else bool(affinity_mw_correction)
        )
        if apply_mw_correction and "affinity_mw" not in feed_dict:
            if affinity_mw_correction:
                raise ValueError("affinity_mw_correction needs 'affinity_mw' in the features; none was computed")
            apply_mw_correction = False
        if apply_mw_correction:
            raw_mw = feed_dict["affinity_mw"]
            if isinstance(raw_mw, torch.Tensor):
                mw_tensor = raw_mw.reshape(-1)[0].to(device=affinity_pred_value.device, dtype=affinity_pred_value.dtype)
            else:
                mw_tensor = torch.as_tensor(
                    raw_mw, device=affinity_pred_value.device, dtype=affinity_pred_value.dtype
                ).reshape(-1)[0]
            affinity_pred_value = (
                _MW_CORRECTION_COEF * affinity_pred_value
                + _MW_CORRECTION_MW_COEF * (mw_tensor**_MW_CORRECTION_EXPONENT)
                + _MW_CORRECTION_BIAS
            )

        affinity_embedding_1 = affinity_embeddings[0]
        affinity_embedding_2 = affinity_embeddings[1]
        boltz2_output_dictionary.update(
            {
                "affinity_pred_value": affinity_pred_value,
                "affinity_probability_binary": affinity_probability_binary,
                "affinity_pred_value1": affinity_pred_values[0].reshape(()),
                "affinity_probability_binary1": affinity_probabilities[0].reshape(()),
                "affinity_pred_value2": affinity_pred_values[1].reshape(()),
                "affinity_probability_binary2": affinity_probabilities[1].reshape(()),
                "affinity_embedding": (affinity_embedding_1 + affinity_embedding_2) / 2,
                "affinity_embedding1": affinity_embedding_1,
                "affinity_embedding2": affinity_embedding_2,
            }
        )

        return boltz2_output_dictionary
