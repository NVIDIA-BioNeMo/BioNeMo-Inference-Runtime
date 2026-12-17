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
"""Factory for Boltz-2 Affinity: model class and pipeline components."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from bionemo_ir import _type_hints
from bionemo_ir.experimental.workflows.components import (
    FeatureFactoryBase,
    ModelComponentsFactory,
    PostProcessorBase,
    TokenizerBase,
)
from bionemo_ir.hubs.support_matrix import ScoringSupportMatrix as ScoreSupMat

if TYPE_CHECKING:
    from bionemo_ir.models.boltz2_affinity.components.featurizer import Boltz2AffinityFeaturizer

_ALLOWED_ENGINE_KWARGS = frozenset(
    {
        "config",
        "checkpoint_path",
        "metadata",
        "crop",
        "neighborhood_size",
        "max_tokens_protein",
        "max_tokens",
        "max_atoms",
        "affinity_binder",
        "affinity_mw_correction",
        "accelerated",
        "model",
        "model_factory",
        "featurizer",
        "input_root",
    }
)


class Boltz2AffinityFactory(ModelComponentsFactory):
    """Registered scoring factory for ``boltz-2-affinity``."""

    confidence_config_path = ("confidence_module", "confidence_heads")

    @classmethod
    def get_default_runtime_args(cls) -> dict[str, Any]:
        return {
            "recycling_steps": 5,
            "num_sampling_steps": 200,
            "diffusion_samples": 3,
            "max_parallel_samples": 1,
        }

    @classmethod
    def get_model_class(cls) -> type[_type_hints.Module]:
        from bionemo_ir.models.boltz2_affinity import Boltz2Affinity

        return Boltz2Affinity

    @classmethod
    def get_tokenizer(cls) -> TokenizerBase:
        from bionemo_ir.models.boltz2_affinity.components.tokenizer import Tokenizer

        return Tokenizer()

    @classmethod
    def get_feature_factory(cls) -> FeatureFactoryBase:
        from bionemo_ir.models.boltz2_affinity.components.feature_factory import FeatureFactory

        return FeatureFactory()

    @classmethod
    def get_postprocessor(cls) -> type[PostProcessorBase]:
        from bionemo_ir.models.boltz2_affinity.components.postprocessor import PostProcessor

        return PostProcessor

    @classmethod
    def get_supported_model_names(cls) -> list[str]:
        return [ScoreSupMat.Boltz2Affinity]

    @classmethod
    def capabilities(
        cls,
        engine_kwargs: Mapping[str, Any] | None = None,
        runtime_args: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        del engine_kwargs, runtime_args
        return {
            "segmentable": False,
            "branchable": False,
            "partial": False,
            "carries_aux_state": False,
            "context_rng": False,
            "state_kind": "euclidean",
        }

    @classmethod
    def validate_args(
        cls,
        engine_kwargs: Mapping[str, Any] | None = None,
        runtime_args: Mapping[str, Any] | None = None,
    ) -> None:
        extra = dict(engine_kwargs or {})
        unknown = sorted(set(extra) - _ALLOWED_ENGINE_KWARGS)
        if unknown:
            raise ValueError(f"Unknown Boltz2Affinity engine_kwargs: {unknown}")
        rt = dict(runtime_args or {})
        if "recycling_steps" in rt and int(rt["recycling_steps"]) < 0:
            raise ValueError(f"recycling_steps must be >= 0, got {rt['recycling_steps']}")
        if "num_sampling_steps" in rt and rt["num_sampling_steps"] is not None and int(rt["num_sampling_steps"]) < 1:
            raise ValueError(f"num_sampling_steps must be >= 1, got {rt['num_sampling_steps']}")
        if "diffusion_samples" in rt and int(rt["diffusion_samples"]) < 1:
            raise ValueError(f"diffusion_samples must be >= 1, got {rt['diffusion_samples']}")

    @classmethod
    def get_featurizer(
        cls,
        engine_kwargs: Mapping[str, Any] | None = None,
        runtime_args: Mapping[str, Any] | None = None,
    ) -> Boltz2AffinityFeaturizer:
        del runtime_args
        from bionemo_ir.models.boltz2_affinity.components.featurizer import Boltz2AffinityFeaturizer

        extra = dict(engine_kwargs or {})
        if extra.get("featurizer") is not None:
            return extra["featurizer"]
        return Boltz2AffinityFeaturizer(
            metadata=extra.get("metadata"),
            crop=bool(extra.get("crop", True)),
            neighborhood_size=int(extra.get("neighborhood_size", 10)),
            max_tokens_protein=int(extra.get("max_tokens_protein", 200)),
            max_tokens=int(extra.get("max_tokens", 256)),
            max_atoms=int(extra.get("max_atoms", 2048)),
            affinity_binder=extra.get("affinity_binder"),
            input_root=extra.get("input_root"),
        )

    @classmethod
    def create_model(
        cls,
        *,
        engine_kwargs: Mapping[str, Any] | None = None,
        device: Any | None = None,
        model_source: str | None = None,
    ) -> _type_hints.Module:
        """Instantiate :class:`Boltz2Affinity` on ``device`` ready for inference."""
        import torch

        del model_source  # this factory serves one model name

        from bionemo_ir.models.boltz2_affinity.modeling import Boltz2Affinity

        extra = dict(engine_kwargs or {})
        cfg = extra.get("config")
        if cfg is None:
            cfg = Boltz2Affinity.get_pretrained_config(ScoreSupMat.Boltz2Affinity)
        mw_correction = extra.get("affinity_mw_correction")
        if mw_correction is not None:
            cfg = cfg.model_copy(update={"affinity_mw_correction": bool(mw_correction)})

        model = Boltz2Affinity(
            config=cfg,
            model_name=ScoreSupMat.Boltz2Affinity,
            include_load_weights=True,
            checkpoint_path=extra.get("checkpoint_path"),
        )
        target_device = (
            torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        model.to(target_device)
        model.eval()
        accelerated = extra.get("accelerated")
        if accelerated is not None:
            optimized = model.optimize(accelerated)
            model = optimized[0] if isinstance(optimized, tuple) else optimized
        return model
