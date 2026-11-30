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

import pytest

from bionemo_ir.hubs import FoldingSupportMatrix as SupMat
from bionemo_ir.hubs import GenerativeSupportMatrix as GenSupMat
from bionemo_ir.hubs import ScoringSupportMatrix as ScoreSupMat
from bionemo_ir.registry import (
    GenerativeRegistry,
    ModelComponentsFactory,
    ModelRegistry,
    ScoringRegistry,
    get_model_class,
    register_all_factories,
)

_REGISTRIES = (ModelRegistry, GenerativeRegistry, ScoringRegistry)


class MockModel:
    """Mock model class for testing."""


class TestModelRegistry:
    """Test suite for MODEL_REGISTRY functionality."""

    @pytest.fixture(autouse=True)
    def setup_and_teardown(self, monkeypatch: pytest.MonkeyPatch):
        """Isolate all registries for each test."""
        for registry in _REGISTRIES:
            monkeypatch.setattr(registry, "_factories", {})

    def test_register_and_retrieve_model(self):
        """Test basic model registration and retrieval."""

        class MockFactory:
            @classmethod
            def get_model_class(cls):
                return MockModel

        ModelRegistry.register("test_model", MockFactory)

        assert "test_model" in ModelRegistry._factories
        retrieved_class = get_model_class("test_model")
        assert retrieved_class == MockModel
        assert ModelRegistry.get_engine_class("test_model") is None
        assert ModelRegistry.get_default_runtime_args("test_model") == {}

    def test_get_model_class_raises_error_for_nonexistent_model(self):
        """Test that retrieving a non-existing model raises ValueError."""
        with pytest.raises(ValueError, match="Model nonexistent_model not registered"):
            get_model_class("nonexistent_model")

    def test_register_default_models(self):
        """Test that register_all_factories populates registry correctly."""
        register_all_factories()

        # Verify expected models are registered in their support category registries
        expected_models = [
            SupMat.Boltz1,
            SupMat.Boltz2,
            SupMat.OpenFold2_FT2,
            SupMat.AlphaFold2_1,
        ]

        for model_name in expected_models:
            assert model_name in ModelRegistry._factories

        assert GenSupMat.RFProteina in GenerativeRegistry._factories
        assert GenSupMat.RFProteina not in ModelRegistry._factories
        assert not SupMat.is_supported(GenSupMat.RFProteina)

        assert ScoreSupMat.Boltz2Affinity in ScoringRegistry._factories
        assert ScoreSupMat.Boltz2Affinity not in ModelRegistry._factories
        assert not SupMat.is_supported(ScoreSupMat.Boltz2Affinity)

    def test_all_registered_factories_subclass_model_components_factory(self):
        """Every built-in model factory shares the ModelComponentsFactory base class."""
        register_all_factories()

        for registry in _REGISTRIES:
            assert registry._factories, registry.__name__
            for model_name, factory in registry._factories.items():
                assert issubclass(factory, ModelComponentsFactory), (registry.__name__, model_name, factory)
                assert registry.get_engine_class(model_name) is factory.get_engine_class()
                assert registry.get_default_runtime_args(model_name) == factory.get_default_runtime_args()

    def test_default_models_have_correct_types(self):
        """Test that default models are registered with correct class types."""
        register_all_factories()

        from bionemo_ir.models.boltz1 import Boltz1
        from bionemo_ir.models.boltz2 import Boltz2
        from bionemo_ir.models.boltz2_affinity import Boltz2Affinity
        from bionemo_ir.models.openfold2 import OpenFold2
        from bionemo_ir.models.rfproteina import RFProteina

        assert get_model_class(SupMat.Boltz1) == Boltz1
        assert get_model_class(SupMat.Boltz2) == Boltz2
        assert GenerativeRegistry.get_model_class(GenSupMat.RFProteina) == RFProteina
        assert ScoringRegistry.get_model_class(ScoreSupMat.Boltz2Affinity) == Boltz2Affinity
        assert get_model_class(SupMat.OpenFold2_FT2) == OpenFold2
        assert get_model_class(SupMat.AlphaFold2_1) == OpenFold2

    def test_registered_models_scope_their_construction(self):
        """Registered engines rely on the mixin to scope compilers and TriMul folds to construction."""
        from bionemo_ir.models.optimize_module_setter import OptimizedModuleSetterMixin

        register_all_factories()

        for registry in _REGISTRIES:
            assert registry._factories, registry.__name__
            for model_name in registry._factories:
                model_class = registry.get_model_class(model_name)
                assert issubclass(model_class, OptimizedModuleSetterMixin), model_name
                # The constructor that runs must be the mixin's wrapper, not one inherited from outside the mixin.
                assert getattr(model_class.__init__, "_bioir_scoped", False), model_name
