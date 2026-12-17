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
"""The Protenix factory: its network class and its data pipeline components, by model name.

``bionemo_ir.registry`` registers it; the components and the network load only when asked for.
"""

from __future__ import annotations

from typing import Any

from bionemo_ir import _type_hints
from bionemo_ir.experimental.workflows.components import (
    FeatureFactoryBase,
    ModelComponentsFactory,
    PostProcessorBase,
    TokenizerBase,
)
from bionemo_ir.hubs import FoldingSupportMatrix as SupMat

# Batch keys the postprocessor needs after a consuming forward.
INPUT_FEATURES = (
    "atom_mask",
    "token_mask",
    "atom_to_token_idx",
    "ref_atom_name_chars",
    "ref_element",
    "restype",
    "residue_index",
    "asym_id",
    "token_resnames",
    "token_mol_types",
)


class ProtenixFactory(ModelComponentsFactory):
    confidence_config_path = ()

    @classmethod
    def get_default_runtime_args(cls) -> dict[str, Any]:
        # Release defaults: model.N_cycle=10 (nine recycles), N_step=200, N_sample=5.
        return {
            "recycling_steps": 9,
            "num_sampling_steps": 200,
            "diffusion_samples": 5,
            "consume_input_features": True,
            "keep_input_features": INPUT_FEATURES,
        }

    @classmethod
    def validate_runtime_args(cls, runtime_args: dict[str, Any]) -> None:
        # The writer requires per-atom confidence.
        if not runtime_args.get("return_full_data", True):
            raise ValueError("The Protenix pipeline requires return_full_data=True for structure confidence")
        kept = set(runtime_args.get("keep_input_features", ()))
        if runtime_args.get("consume_input_features") and not kept.issuperset(INPUT_FEATURES):
            raise ValueError("consume_input_features must keep the Protenix postprocessor inputs")

    @classmethod
    def get_model_class(cls) -> type[_type_hints.Module]:
        from bionemo_ir.models.protenix import Protenix

        return Protenix

    @classmethod
    def get_tokenizer(cls) -> TokenizerBase:
        from bionemo_ir.models.protenix.components.tokenizer import Tokenizer

        return Tokenizer()

    @classmethod
    def get_feature_factory(cls) -> FeatureFactoryBase:
        from bionemo_ir.models.protenix.components.feature_factory import FeatureFactory

        return FeatureFactory()

    @classmethod
    def get_postprocessor(cls) -> type[PostProcessorBase]:
        from bionemo_ir.models.protenix.components.postprocessor import PostProcessor

        return PostProcessor

    @classmethod
    def get_supported_model_names(cls) -> list[str]:
        return [SupMat.ProtenixV2]
