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
"""Contracts of a model's data pipeline, for any task: what each model's ``components`` implements.

A model turns an input record into tensors with a tokenizer (context generators, a context merger
and transforms) and a feature factory (feature generators, a merger and collators), and turns the
network's output into the task's output with a postprocessor. A :class:`ModelComponentsFactory`
names the network class and these components for the model names it serves. The stages of a task
call these base classes only, so every model plugs in the same way, whatever its engine kind.

This module imports no model code. The model packages in :mod:`bionemo_ir.models` implement it.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar

import numpy as np
from pydantic import BaseModel, Field

from bionemo_ir import _type_hints

# Feature preprocessing pipeline stages:
# 1. Tokenizer:
#   - Context Generator: Generates context tensors from input data.
#   - Context Merger: Merges context tensors from multiple sources.
#   - Context Transform: Normalizes and transforms context tensors.
#     Ideally, it shouldn't add new tensors but optional by user intention.
# 2. Feature Generator:
#   - Feature Generator: Generates feature tensors based on context tensors.
#     The output of this stage is a dictionary of tensors (context tensors + generated tensors).
#     The reason why we need to separate the stage because it can run in parallel.
#   - Context and Feature Merger: Merges context tensors and generated feature tensors from multiple generators
#   - Feature Collator: Collates feature tensors to produce the final feature set.
#     Conceptually, this step can add new features, remove features, or modify the features.


class FeatureGeneratorBase(ABC):
    """Turns the context of one input record into feature tensors."""

    def __init__(
        self, config: _type_hints.BaseConfig | None = None, metadata: dict[str, Any] | None = None, **kwargs: Any
    ):
        self.config = config
        self._name = kwargs.get("name", self.__class__.__name__)
        self.metadata = metadata

    @property
    def name(self) -> str:
        return self._name

    @name.setter
    def name(self, name: str):
        self._name = name

    @abstractmethod
    def __call__(self, batch: dict[str, _type_hints.Tensor], context: dict[str, Any]) -> dict[str, _type_hints.Tensor]:
        """
        Apply the transform to the batch.
        """
        return batch

    def is_enabled(self) -> bool:
        """
        Check if the transform is enabled.
        """
        return True


class FeatureCollatorBase(FeatureGeneratorBase):
    pass


class FeatureGeneratorSpec(BaseModel):
    name: str | None = Field(description="The name of the feature generator/collator.", default="generator")
    functor: type[FeatureGeneratorBase] = Field(description="The feature generator/collator function.")
    kwargs: dict[str, Any] | None = Field(
        default_factory=dict, description="The kwargs for the feature generator/collator."
    )


class FeatureCollatorSpec(FeatureGeneratorSpec):
    pass


class FeatureFactoryBase(BaseModel):
    """Workflow: pre_init -> feature_generator -> features_merger -> feature_collator
    pre_init: Setup some params for feature generator and collator.
    feature_generator: Generate the feature tensors.
    features_merger: Merge the feature tensors.
    feature_collator: Collate the feature tensors.
    """

    pre_init: Callable = Field(
        default_factory=lambda: None, description="The function to call before the feature generator is called."
    )
    feature_generator_specs: list[FeatureGeneratorSpec] = Field(
        description="The dictionary of feature generator specs."
    )
    features_merger_func: Callable = Field(description="The function to merge the feature tensors.")
    feature_collator_specs: list[FeatureCollatorSpec] = Field(description="The dictionary of feature collator specs.")


class ContextGeneratorBase(ABC):
    """Builds part of the context of one input record: the tensors the feature generators read."""

    def __init__(self, config: _type_hints.BaseConfig | None = None, metadata: dict[str, Any] | None = None):
        self.config = config
        self.metadata = metadata
        self._required_kwargs = []

    @abstractmethod
    def __call__(self) -> dict[str, _type_hints.Tensor]:
        """Return this generator's context for the input record, passed as keyword arguments."""
        return {}

    @property
    def required_kwargs(self) -> list[str]:
        return self._required_kwargs

    @required_kwargs.setter
    def required_kwargs(self, required_kwargs: list[str]):
        self._required_kwargs = required_kwargs

    def prepare(self) -> None:
        """Load lazily initialised resources before the first request."""
        return None


class ContextGeneratorSpec(BaseModel):
    """Names a context generator and the input-record fields it needs.

    A folding model, for example, has one for its polymers, one for their MSAs and one for their
    templates.
    """

    name: str = Field(description="The name of the context generator.")
    generator: type[ContextGeneratorBase] = Field(description="The generator function for the context generator.")
    required_kwargs: list[str] = Field(description="The required kwargs for the context generator.")


def dict_context_merger(
    contexts: list[dict[str, _type_hints.Tensor]] | dict[str, dict[str, _type_hints.Tensor]],
) -> dict[str, _type_hints.Tensor]:
    """
    Merge a dictionary of context tensors into a single dictionary of context tensors.
    WARNING: This function is not key-conflict safe.
    """
    ret = {}
    if isinstance(contexts, list):
        values = contexts
    elif isinstance(contexts, dict):
        values = contexts.values()
    else:
        raise ValueError(f"Invalid type of contexts: {type(contexts)}")
    for context in values:
        ret.update(context)

    return ret


def default_context_and_feature_merger(
    contexts: dict[str, _type_hints.Tensor], features: dict[str, dict[str, _type_hints.Tensor]]
) -> dict[str, _type_hints.Tensor]:
    """
    Merge the context tensors and generated feature tensors from multiple generators.
    """
    merged = contexts
    merged.update(dict_context_merger(features))
    return merged


class TransformBase(ABC):
    """
    Abstract base class for transform functions.
    """

    def __init__(self, config: _type_hints.BaseConfig | None = None, **kwargs: Any):
        self.config = config

    @abstractmethod
    def __call__(self, batch: dict[str, _type_hints.Tensor]) -> dict[str, _type_hints.Tensor]:
        """
        Apply the transform to the batch.
        """
        return batch

    def is_enabled(self) -> bool:
        """
        Check if the transform is enabled.
        """
        return True


class TransformSpec(BaseModel):
    name: str | None = Field(description="The name of the transform.", default="transform")
    transform: type[TransformBase] = Field(description="The transform function to apply to the batch.")
    kwargs: dict[str, Any] | None = Field(default_factory=dict, description="The kwargs for the transform.")


class TokenizerBase(BaseModel):
    """A model's tokenizer: context generators, then the merger of their contexts, then transforms."""

    context_generator_specs: OrderedDict[str, ContextGeneratorSpec] = Field(
        description="The dictionary of context generator specs."
    )
    context_merger_func: Callable = Field(description="The function to merge the context tensors.")
    transform_specs: list[TransformSpec] = Field(
        description="The list of transform specs to apply to the final context tensors."
    )


class PostProcessorBase:
    """Turns the network's output into the task's output, such as a structure for folding."""

    def __init__(self, config: BaseModel | None = None, **kwargs: Any):
        self.config = config

    @abstractmethod
    def __call__(
        self, batch: dict[str, _type_hints.Tensor], output: dict[str, _type_hints.Tensor]
    ) -> dict[str, _type_hints.Tensor]:
        """Return the task output for ``output``, the network's output on ``batch``."""
        return output

    def samples(self, batch: dict[str, _type_hints.Tensor], output: dict[str, _type_hints.Tensor]) -> list[Any]:
        """Return the task output of every sample the network computed, best first.

        ``samples(batch, output)[0]`` equals ``self(batch, output)``, and each later entry is the task output of
        another sample, in order of the model's own score. A model whose forward has no sample axis keeps this
        default, a list of that one output.

        Args:
            batch: The features the network ran on.
            output: The network's output on ``batch``.
        """
        return [self(batch, output)]

    @staticmethod
    def rank_samples(best: int, scores: Sequence[float]) -> list[int]:
        """Order the sample indices of :meth:`samples`: ``best`` first, then the others by score, highest first.

        Ties go to the lower index and NaN scores come after the finite ones. ``best`` leads whatever its own score
        is, so ``samples(...)[0]`` equals ``self(...)`` even when the sample the model selects has a NaN score.

        Args:
            best: Index of the sample that ``__call__`` selects.
            scores: One score per sample, higher is better.
        """

        def key(index: int) -> tuple[bool, float, int]:
            nan = math.isnan(scores[index])
            return nan, 0.0 if nan else -float(scores[index]), index

        return [best, *sorted((index for index in range(len(scores)) if index != best), key=key)]


def numpy_to_dict(data: Any) -> Any:
    """Recursively convert numpy arrays and structured data to Python dicts/lists."""
    if isinstance(data, np.ndarray):
        # 0-D arrays: convert to a Python scalar first
        if data.ndim == 0:
            return numpy_to_dict(data.item())
        # N-D arrays: convert to nested lists and recurse
        return [numpy_to_dict(item) for item in data.tolist()]
    elif isinstance(data, dict):
        # Recursively process dictionary values
        return {key: numpy_to_dict(value) for key, value in data.items()}
    elif isinstance(data, (list, tuple)):
        # Recursively process list/tuple items
        return [numpy_to_dict(item) for item in data]
    else:
        # Return primitive types as-is
        return data


class ModelComponentsFactory(ABC):
    """What a model package provides to a workflow: its network class and its data pipeline.

    Each model package defines its factories in ``factory.py``, and ``bionemo_ir.registry``
    registers them under the model names they serve across ``ModelRegistry``, ``ScoringRegistry``,
    and ``GenerativeRegistry``.

    Folding (and multi-stage scoring) factories implement the multi-stage pipeline methods
    (:meth:`get_tokenizer`, :meth:`get_feature_factory`, :meth:`get_postprocessor`). Task-adapter
    factories that prepare features in one callable (such as generative design) implement
    task hooks (``get_featurizer``, ``build_postprocessor``, ``create_model``, ``capabilities``,
    ``validate_args``) instead and leave the multi-stage methods unimplemented.

    Attributes:
        confidence_config_path: Optional. Attribute path, from the model config, to the config of
            heads whose output the pipeline can reduce, such as a folding model's confidence heads;
            ``None``, the default, leaves the config unchanged.
        vocabulary_family: Optional. The name of the shipped model whose residue and atom vocabulary this model
            shares, for a derived model (a fine-tune, a retrained variant) whose own name says nothing about its
            family. ``None``, the default, looks the vocabulary up under the model's own name.
    """

    confidence_config_path: ClassVar[tuple[str, ...] | None] = None
    vocabulary_family: ClassVar[str | None] = None

    @classmethod
    def compact_confidence_config(cls, config: _type_hints.BaseConfig) -> _type_hints.BaseConfig:
        """Copy a model config and enable its reduced confidence contract."""
        if cls.confidence_config_path is None:
            return config
        result = config.model_copy(deep=True)
        heads = result
        for name in cls.confidence_config_path:
            heads = getattr(heads, name)
        heads.compact_output = True
        return result

    @classmethod
    def featurization_config(
        cls, config: _type_hints.BaseConfig, runtime_args: Mapping[str, Any]
    ) -> _type_hints.BaseConfig:
        """Return the model config the data pipeline featurizes for, given the model's runtime arguments.

        Most models featurize the same way whatever they run with, so the default returns ``config``.
        A model whose features depend on a runtime argument returns an adjusted copy and leaves
        ``config`` unchanged.

        Raises:
            ValueError: A runtime argument the features depend on is invalid.
        """
        del runtime_args
        return config

    @classmethod
    @abstractmethod
    def get_model_class(cls) -> type[_type_hints.Module]:
        raise NotImplementedError(f"{cls.__name__} must implement get_model_class")

    @classmethod
    def get_tokenizer(cls) -> TokenizerBase:
        raise NotImplementedError(f"{cls.__name__} does not provide a tokenizer")

    @classmethod
    def get_feature_factory(cls) -> FeatureFactoryBase:
        raise NotImplementedError(f"{cls.__name__} does not provide a feature factory")

    @classmethod
    def get_postprocessor(cls) -> type[PostProcessorBase]:
        raise NotImplementedError(f"{cls.__name__} does not provide a postprocessor class")

    @classmethod
    def get_engine_class(cls) -> type | None:
        """Return the engine class that runs this model, or ``None`` for the task's own.

        A model whose engine differs from the task's, such as a folding model that reads out every sample, names a
        subclass of the task's engine here, and the adapter builds it with the task engine's constructor arguments.
        """
        return None

    @classmethod
    def get_default_runtime_args(cls) -> dict[str, Any]:
        return {}

    @classmethod
    def validate_args(
        cls,
        engine_kwargs: Mapping[str, Any] | None = None,
        runtime_args: Mapping[str, Any] | None = None,
    ) -> None:
        """Reject engine or runtime arguments the pipeline cannot serve; raise ``ValueError``."""
        del engine_kwargs, runtime_args

    @classmethod
    def validate_runtime_args(cls, runtime_args: Mapping[str, Any]) -> None:
        """Reject runtime arguments the pipeline cannot serve; raise ``ValueError``."""
        cls.validate_args(runtime_args=runtime_args)

    @classmethod
    def get_supported_model_names(cls) -> list[str]:
        return []
