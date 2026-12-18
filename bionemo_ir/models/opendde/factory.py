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
"""The OpenDDE factory: its network class and its data pipeline components.

``bionemo_ir.registry`` registers it; the components and the network load only when asked for.
"""

from __future__ import annotations

from bionemo_ir import _type_hints
from bionemo_ir.experimental.workflows.components import FeatureFactoryBase, PostProcessorBase, TokenizerBase
from bionemo_ir.hubs import FoldingSupportMatrix as SupMat
from bionemo_ir.models.protenix.factory import ProtenixFactory


class OpenDDEFactory(ProtenixFactory):
    vocabulary_family = SupMat.ProtenixV2

    @classmethod
    def get_model_class(cls) -> type[_type_hints.Module]:
        """Return the ``OpenDDE`` model class (does not instantiate the network)."""
        from bionemo_ir.models.opendde import OpenDDE

        return OpenDDE

    @classmethod
    def get_tokenizer(cls) -> TokenizerBase:
        """Construct and return a new OpenDDE ``Tokenizer`` instance."""
        from bionemo_ir.models.opendde.components.tokenizer import Tokenizer

        return Tokenizer()

    @classmethod
    def get_feature_factory(cls) -> FeatureFactoryBase:
        """Construct and return a new OpenDDE ``FeatureFactory`` instance."""
        from bionemo_ir.models.opendde.components.feature_factory import FeatureFactory

        return FeatureFactory()

    @classmethod
    def get_postprocessor(cls) -> type[PostProcessorBase]:
        """Return the OpenDDE ``PostProcessor`` class."""
        from bionemo_ir.models.opendde.components.postprocessor import PostProcessor

        return PostProcessor

    @classmethod
    def get_supported_model_names(cls) -> list[str]:
        """Return the list of registered model identifiers handled by this factory."""
        return [SupMat.OpenDDE]
