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
"""The OpenFold-2 and AlphaFold-2 factory: its network class and its data pipeline components, by model name.

``bionemo_ir.registry`` registers it; the components and the network load only when asked for.
"""

from collections.abc import Mapping
from typing import Any

import torch.nn as nn

from bionemo_ir.configs.base import BaseConfig
from bionemo_ir.experimental.workflows.components import (
    FeatureFactoryBase,
    ModelComponentsFactory,
    PostProcessorBase,
    TokenizerBase,
)
from bionemo_ir.hubs import FoldingSupportMatrix as SupMat


class OpenFold2Factory(ModelComponentsFactory):
    confidence_config_path = ("confidence_module",)

    @classmethod
    def featurization_config(cls, config: BaseConfig, runtime_args: Mapping[str, Any]) -> BaseConfig:
        """Cap the recycling iterations the features hold at ``recycling_steps - 1`` when that is given.

        Raises:
            ValueError: ``recycling_steps`` is not a positive integer.
        """
        steps = runtime_args.get("recycling_steps")
        if steps is None:
            return config
        if not isinstance(steps, int) or isinstance(steps, bool):
            raise ValueError("OpenFold2 recycling_steps must be an integer")
        if steps < 1:
            raise ValueError("OpenFold2 recycling_steps must be positive")
        return config.model_copy(update={"max_recycling_iters": min(config.max_recycling_iters, steps - 1)})

    @classmethod
    def get_model_class(cls) -> type[nn.Module]:
        from bionemo_ir.models.openfold2 import OpenFold2

        return OpenFold2

    @classmethod
    def get_tokenizer(cls) -> "TokenizerBase":
        from bionemo_ir.models.openfold2.components.tokenizer import Tokenizer

        return Tokenizer()

    @classmethod
    def get_feature_factory(cls) -> "FeatureFactoryBase":
        from bionemo_ir.models.openfold2.components.feature_factory import FeatureFactory

        return FeatureFactory()

    @classmethod
    def get_postprocessor(cls) -> type["PostProcessorBase"]:
        from bionemo_ir.models.openfold2.components.postprocessor import PostProcessor

        return PostProcessor

    @classmethod
    def get_supported_model_names(cls) -> list[str]:
        return [
            SupMat.OpenFold2_FT2,
            SupMat.OpenFold2_FT3,
            SupMat.OpenFold2_FT4,
            SupMat.OpenFold2_FT5,
            SupMat.OpenFold2_NoTempl1,
            SupMat.OpenFold2_NoTempl2,
            SupMat.OpenFold2_NoTempl_PTM1,
            SupMat.OpenFold2_PTM1,
            SupMat.OpenFold2_PTM2,
            SupMat.AlphaFold2_1,
            SupMat.AlphaFold2_2,
            SupMat.AlphaFold2_3,
            SupMat.AlphaFold2_4,
            SupMat.AlphaFold2_5,
        ]


class OpenFold2MultimerFactory(OpenFold2Factory):
    @classmethod
    def get_model_class(cls) -> type[nn.Module]:
        from bionemo_ir.models.openfold2 import OpenFold2

        return OpenFold2

    @classmethod
    def get_tokenizer(cls) -> "TokenizerBase":
        from bionemo_ir.models.openfold2.components.tokenizer import MultimerTokenizer

        return MultimerTokenizer()

    @classmethod
    def get_feature_factory(cls) -> "FeatureFactoryBase":
        from bionemo_ir.models.openfold2.components.feature_factory import MultimerFeatureFactory

        return MultimerFeatureFactory()

    @classmethod
    def get_postprocessor(cls) -> type["PostProcessorBase"]:
        from bionemo_ir.models.openfold2.components.postprocessor import PostProcessor

        return PostProcessor

    @classmethod
    def get_supported_model_names(cls) -> list[str]:
        return [
            SupMat.AlphaFold2_Multimer_1,
            SupMat.AlphaFold2_Multimer_2,
            SupMat.AlphaFold2_Multimer_3,
            SupMat.AlphaFold2_Multimer_4,
            SupMat.AlphaFold2_Multimer_5,
        ]
