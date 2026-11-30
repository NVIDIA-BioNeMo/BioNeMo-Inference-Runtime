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
"""Boltz-2 Affinity feature factory."""

from __future__ import annotations

from collections.abc import Callable

from bionemo_ir.experimental.workflows.components import (
    FeatureCollatorSpec,
    FeatureFactoryBase,
    FeatureGeneratorSpec,
    default_context_and_feature_merger,
)
from bionemo_ir.models.boltz2.components.feature_factory import pre_init

from .feature_collators import Boltz2AffinityFinalFeatureCollator
from .feature_generators import (
    Boltz2AffinityAtomFeatureGenerator,
    Boltz2AffinityMsaFeatureGenerator,
    Boltz2AffinityMwFeatureGenerator,
    Boltz2AffinityProfileFeatureGenerator,
    Boltz2AffinityTemplateFeatureGenerator,
    Boltz2AffinityTokenFeatureGenerator,
    Boltz2ChainConstraintFeatureGenerator,
    Boltz2ContactConstraintFeatureGenerator,
    Boltz2EnsembleFeatureGenerator,
    Boltz2ResidueConstraintFeatureGenerator,
)


class FeatureFactory(FeatureFactoryBase):
    pre_init: Callable = pre_init
    feature_generator_specs: list[FeatureGeneratorSpec] = [
        FeatureGeneratorSpec(name="token", functor=Boltz2AffinityTokenFeatureGenerator, kwargs={}),
        FeatureGeneratorSpec(name="ensemble", functor=Boltz2EnsembleFeatureGenerator, kwargs={}),
        FeatureGeneratorSpec(name="atom", functor=Boltz2AffinityAtomFeatureGenerator, kwargs={}),
        FeatureGeneratorSpec(name="msa", functor=Boltz2AffinityMsaFeatureGenerator, kwargs={}),
        FeatureGeneratorSpec(name="affinity_profile", functor=Boltz2AffinityProfileFeatureGenerator, kwargs={}),
        FeatureGeneratorSpec(name="template", functor=Boltz2AffinityTemplateFeatureGenerator, kwargs={}),
        FeatureGeneratorSpec(name="affinity_mw", functor=Boltz2AffinityMwFeatureGenerator, kwargs={}),
        FeatureGeneratorSpec(
            name="residue_constraint",
            functor=Boltz2ResidueConstraintFeatureGenerator,
            kwargs={},
        ),
        FeatureGeneratorSpec(
            name="chain_constraint",
            functor=Boltz2ChainConstraintFeatureGenerator,
            kwargs={},
        ),
        FeatureGeneratorSpec(
            name="contact_constraint",
            functor=Boltz2ContactConstraintFeatureGenerator,
            kwargs={},
        ),
    ]
    features_merger_func: Callable = default_context_and_feature_merger
    feature_collator_specs: list[FeatureCollatorSpec] = [
        FeatureCollatorSpec(
            name="boltz2_affinity_final_feature_collator",
            functor=Boltz2AffinityFinalFeatureCollator,
            kwargs={},
        ),
    ]
