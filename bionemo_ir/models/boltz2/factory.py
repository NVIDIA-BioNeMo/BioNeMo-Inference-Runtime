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
"""The Boltz-2 factory: its network class and its data pipeline components, by model name.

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


class Boltz2Factory(ModelComponentsFactory):
    confidence_config_path = ("confidence_module", "confidence_heads")

    @classmethod
    def get_default_runtime_args(cls) -> dict[str, Any]:
        return {
            "recycling_steps": 3,
            "num_sampling_steps": 200,
            "diffusion_samples": 1,
        }

    @classmethod
    def get_model_class(cls) -> type[_type_hints.Module]:
        from bionemo_ir.models.boltz2 import Boltz2

        return Boltz2

    @classmethod
    def get_tokenizer(cls) -> TokenizerBase:
        from bionemo_ir.models.boltz2.components.tokenizer import Tokenizer

        return Tokenizer()

    @classmethod
    def get_feature_factory(cls) -> FeatureFactoryBase:
        from bionemo_ir.models.boltz2.components.feature_factory import FeatureFactory

        return FeatureFactory()

    @classmethod
    def get_postprocessor(cls) -> type[PostProcessorBase]:
        from bionemo_ir.models.boltz2.components.postprocessor import PostProcessor

        return PostProcessor

    @classmethod
    def get_supported_model_names(cls) -> list[str]:
        return [SupMat.Boltz2]


def __getattr__(name: str) -> Any:
    if name == "Boltz2AffinityFactory":
        from bionemo_ir.models.boltz2_affinity.factory import Boltz2AffinityFactory

        return Boltz2AffinityFactory
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
