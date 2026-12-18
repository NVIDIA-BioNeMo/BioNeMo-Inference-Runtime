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

"""Declare OpenDDE feature processing: the Protenix v2 residue features and the structural-token features."""

from collections.abc import Callable

from bionemo_ir.data.features.rng import _initialize_request_rng as pre_init
from bionemo_ir.experimental.workflows.components import (
    FeatureCollatorSpec,
    FeatureFactoryBase,
    FeatureGeneratorSpec,
    default_context_and_feature_merger,
)
from bionemo_ir.models.protenix.components.feature_collators import ProtenixFeatureCollator
from bionemo_ir.models.protenix.components.feature_generators import TokenFeatureGenerator
from bionemo_ir.models.protenix.components.templates import TemplateFeatureGenerator

from .feature_generators import (
    BondFeatureGenerator,
    DistanceConstraintFeatureGenerator,
    MaskedExternalFeatureSanitizer,
    MaskFeatureGenerator,
    MsaFeatureGenerator,
    ReferenceFeatureGenerator,
    StructuralTokenFeatureGenerator,
)


class FeatureFactory(FeatureFactoryBase):
    pre_init: Callable = pre_init
    feature_generator_specs: list[FeatureGeneratorSpec] = [
        FeatureGeneratorSpec(name="tokens", functor=TokenFeatureGenerator),
        FeatureGeneratorSpec(name="bonds", functor=BondFeatureGenerator),
        FeatureGeneratorSpec(name="reference", functor=ReferenceFeatureGenerator),
        # After tokens: the chain-majority is_ligand replaces the per-atom one.
        FeatureGeneratorSpec(name="masks", functor=MaskFeatureGenerator),
        FeatureGeneratorSpec(name="structural", functor=StructuralTokenFeatureGenerator),
        FeatureGeneratorSpec(name="distance_constraint", functor=DistanceConstraintFeatureGenerator),
        FeatureGeneratorSpec(name="msa", functor=MsaFeatureGenerator),
        FeatureGeneratorSpec(name="templates", functor=TemplateFeatureGenerator),
        FeatureGeneratorSpec(name="design_sanitize", functor=MaskedExternalFeatureSanitizer),
    ]
    features_merger_func: Callable = default_context_and_feature_merger
    feature_collator_specs: list[FeatureCollatorSpec] = [
        FeatureCollatorSpec(name="batch", functor=ProtenixFeatureCollator)
    ]
