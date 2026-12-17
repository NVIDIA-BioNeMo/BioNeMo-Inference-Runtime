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
"""The OpenFold-3 factory: its network class and its data pipeline components, by model name.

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


class OpenFold3Factory(ModelComponentsFactory):
    confidence_config_path = ("auxiliary_heads_config",)

    @classmethod
    def compact_confidence_config(cls, config: _type_hints.BaseConfig) -> _type_hints.BaseConfig:
        """Retain batched confidence when the caller disables per-sample execution."""
        if not config.auxiliary_heads_config.memory_efficient_mode:
            return config
        return super().compact_confidence_config(config)

    @classmethod
    def get_default_runtime_args(cls) -> dict[str, Any]:
        # Boltz-style kwarg names so the generic ``FoldingEngine`` can forward
        # the same ``runtime_args`` dict to either model. Mapping to OF3
        # internals (see ``OpenFold3.forward``):
        #   recycling_steps    → num_cycles = recycling_steps + 1
        #   num_sampling_steps → no_rollout_steps   (diffusion rollout length)
        #   diffusion_samples  → no_rollout_samples (parallel rollout samples)
        return {
            "recycling_steps": 3,
            "num_sampling_steps": 200,
            "diffusion_samples": 1,
        }

    @classmethod
    def get_model_class(cls) -> type[_type_hints.Module]:
        from bionemo_ir.models.openfold3 import OpenFold3

        return OpenFold3

    @classmethod
    def get_tokenizer(cls) -> TokenizerBase:
        from bionemo_ir.models.openfold3.components.tokenizer import Tokenizer

        return Tokenizer()

    @classmethod
    def get_feature_factory(cls) -> FeatureFactoryBase:
        from bionemo_ir.models.openfold3.components.feature_factory import FeatureFactory

        return FeatureFactory()

    @classmethod
    def get_postprocessor(cls) -> type[PostProcessorBase]:
        from bionemo_ir.models.openfold3.components.postprocessor import PostProcessor

        return PostProcessor

    @classmethod
    def get_supported_model_names(cls) -> list[str]:
        return [SupMat.OpenFold3]
