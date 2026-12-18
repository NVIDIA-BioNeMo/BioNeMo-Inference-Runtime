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
"""The model registry: model names to the factories that build their network and data pipeline.

Importing this module registers each model package's built-in factories.
Importing a factory loads no network.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar, Protocol

from bionemo_ir import _type_hints
from bionemo_ir._extras import pipeline_extra
from bionemo_ir.experimental.workflows.components import (
    FeatureFactoryBase,
    ModelComponentsFactory,
    PostProcessorBase,
    TokenizerBase,
)
from bionemo_ir.hubs import FoldingSupportMatrix as SupMat
from bionemo_ir.logger import logger
from bionemo_ir.models.boltz1.factory import Boltz1Factory
from bionemo_ir.models.boltz2.factory import Boltz2Factory
from bionemo_ir.models.boltz2_affinity.factory import Boltz2AffinityFactory
from bionemo_ir.models.opendde.factory import OpenDDEFactory
from bionemo_ir.models.openfold2.factory import OpenFold2Factory, OpenFold2MultimerFactory
from bionemo_ir.models.openfold3.factory import OpenFold3Factory
from bionemo_ir.models.protenix.factory import ProtenixFactory
from bionemo_ir.models.rfproteina.factory import RFProteinaFactory

# The factories, and ``SupMat``, keep their old import path, ``bionemo_ir.registry``.
__all__ = [
    "SupMat",
    "Boltz1Factory",
    "Boltz2AffinityFactory",
    "Boltz2Factory",
    "GenerativeRegistry",
    "ModelComponentsFactory",
    "ModelRegistry",
    "OpenDDEFactory",
    "OpenFold2Factory",
    "OpenFold2MultimerFactory",
    "OpenFold3Factory",
    "ProtenixFactory",
    "RFProteinaFactory",
    "ScoringRegistry",
    "get_default_runtime_args",
    "get_engine_class",
    "get_feature_factory",
    "get_model_class",
    "get_postprocessor",
    "get_tokenizer",
    "load_metadata",
    "register_all_factories",
]


class _NamedFactory(Protocol):
    @classmethod
    def get_supported_model_names(cls) -> list[str]: ...


class _FactoryRegistry:
    """Shared base for model-factory registries; each subclass keeps its own ``_factories`` table."""

    _factories: ClassVar[dict[str, type[Any]]]
    _factory_label: ClassVar[str] = "Factory"
    _model_label: ClassVar[str] = "Model"
    _quote_model_name: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        cls._factories = {}

    @classmethod
    def get_models(cls) -> list[str]:
        return sorted(cls._factories)

    @classmethod
    def register(cls, model_name: str, factory: type[Any]) -> None:
        if model_name in cls._factories and cls._factories[model_name] is not factory:
            logger.warning(f"{cls._factory_label} for model {model_name} already registered, overriding")
        cls._factories[model_name] = factory

    @classmethod
    def register_factory(cls, factory: type[_NamedFactory]) -> None:
        for model_name in factory.get_supported_model_names():
            cls.register(model_name, factory)

    @classmethod
    def get_factory(cls, model_name: str) -> type[Any]:
        if model_name not in cls._factories:
            name = repr(model_name) if cls._quote_model_name else model_name
            raise ValueError(f"{cls._model_label} {name} not registered. Available models: {sorted(cls._factories)}")
        return cls._factories[model_name]

    @classmethod
    def get_model_class(cls, model_name: str) -> type[_type_hints.Module]:
        return cls.get_factory(model_name).get_model_class()

    @classmethod
    def get_engine_class(cls, model_name: str) -> type | None:
        hook = getattr(cls.get_factory(model_name), "get_engine_class", None)
        return hook() if callable(hook) else None

    @classmethod
    def get_default_runtime_args(cls, model_name: str) -> dict[str, Any]:
        hook = getattr(cls.get_factory(model_name), "get_default_runtime_args", None)
        return hook() if callable(hook) else {}

    @classmethod
    def load_metadata(
        cls,
        model_name: str,
        cache_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        from bionemo_ir.hubs.metadata import load_metadata

        return load_metadata(model_name, cache_dir)


class ModelRegistry(_FactoryRegistry):
    _factories: ClassVar[dict[str, type[ModelComponentsFactory]]]

    @classmethod
    def get_factory(cls, model_name: str) -> type[ModelComponentsFactory]:
        return super().get_factory(model_name)

    @classmethod
    def get_tokenizer(cls, model_name: str) -> TokenizerBase:
        with pipeline_extra():
            return cls.get_factory(model_name).get_tokenizer()

    @classmethod
    def get_feature_factory(cls, model_name: str) -> FeatureFactoryBase:
        with pipeline_extra():
            return cls.get_factory(model_name).get_feature_factory()

    @classmethod
    def get_postprocessor(cls, model_name: str) -> type[PostProcessorBase]:
        with pipeline_extra():
            return cls.get_factory(model_name).get_postprocessor()


class GenerativeRegistry(_FactoryRegistry):
    """Registry of generative design model factories, kept separate from folding ``ModelRegistry``."""

    _factory_label = "Generative factory"
    _model_label = "Generative model"
    _quote_model_name = True


class ScoringRegistry(_FactoryRegistry):
    """Registry of forward-scoring model factories, kept separate from folding ``ModelRegistry``."""

    _factory_label = "Scoring factory"
    _model_label = "Scoring model"
    _quote_model_name = True


def register_all_factories():
    factories = [
        OpenFold2Factory,
        OpenFold2MultimerFactory,
        Boltz1Factory,
        Boltz2Factory,
        OpenFold3Factory,
        ProtenixFactory,
        OpenDDEFactory,
    ]
    for factory in factories:
        ModelRegistry.register_factory(factory)
    generative_factories = [RFProteinaFactory]
    for factory in generative_factories:
        GenerativeRegistry.register_factory(factory)
    scoring_factories = [Boltz2AffinityFactory]
    for factory in scoring_factories:
        ScoringRegistry.register_factory(factory)

    logger.info(
        f"Registered {len(factories)} model factories, "
        f"{len(generative_factories)} generative factories, "
        f"and {len(scoring_factories)} scoring factories"
    )


def get_model_class(model_name: str) -> type[_type_hints.Module]:
    return ModelRegistry.get_model_class(model_name)


def get_tokenizer(model_name: str) -> TokenizerBase:
    return ModelRegistry.get_tokenizer(model_name)


def get_feature_factory(model_name: str) -> FeatureFactoryBase:
    return ModelRegistry.get_feature_factory(model_name)


def get_postprocessor(model_name: str) -> type[PostProcessorBase]:
    return ModelRegistry.get_postprocessor(model_name)


def get_engine_class(model_name: str) -> type | None:
    return ModelRegistry.get_engine_class(model_name)


def get_default_runtime_args(model_name: str) -> dict[str, Any]:
    return ModelRegistry.get_default_runtime_args(model_name)


def load_metadata(
    model_name: str,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    return ModelRegistry.load_metadata(model_name, cache_dir)


register_all_factories()
