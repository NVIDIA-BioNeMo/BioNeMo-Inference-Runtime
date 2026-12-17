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
"""The RFProteína factory: lazy construction of its capabilities, model, featurizer and postprocessor.

``bionemo_ir.registry`` registers it; networks and weights load only when a worker builds a model.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from bionemo_ir import _type_hints
from bionemo_ir.data.columns import NUMPY_STREAM_COLUMN
from bionemo_ir.experimental.workflows.components import ModelComponentsFactory
from bionemo_ir.hubs.support_matrix import GenerativeSupportMatrix as GenSupMat

if TYPE_CHECKING:
    from bionemo_ir.data.schemas.design import AnnotatedStructure

_CHECKPOINT_ONLY_ENGINE_KWARG_KEYS = frozenset(
    {
        "checkpoint_path",
        "autoencoder_checkpoint_path",
        "use_rslora",
        "noise_align_chirality",
        "noise_align_chirality_translate",
        "reference_by_mode",
        "reference_config",
        "use_checkpoint_config",
        "permutation_stream",
    }
)
_ENGINE_KWARG_KEYS = (
    frozenset(
        {
            "bundle_path",
            "attention_backend",
            "enable_fp8",
            "cuda_graphs",
            "max_graphs",
            "max_tokens",
            "lora_alpha",
            "model",
            "model_factory",
            "featurizer",
            "postprocessor",
            "self_conditions",
        }
    )
    | _CHECKPOINT_ONLY_ENGINE_KWARG_KEYS
)
_SAMPLER_KEYS = (
    "nsteps",
    "bb_ca",
    "local_latents",
    "recycle",
    "condition_decoder_on_sequence_prediction",
    "inverse_folding",
    "partial",
)
_RUNTIME_ARG_KEYS = frozenset((*_SAMPLER_KEYS, "condition_on_sequence", "path_length_cutoff", "centering"))

#: Bond-path cutoff of the released model, used when no bundle states one.
_RELEASED_PATH_LENGTH_CUTOFF = 64


class _FeaturizeCallable:
    """Pickleable CPU featurizer bound to a path-length cutoff; loads no network."""

    def __init__(self, path_length_cutoff: int | None = 64, centering: str = "residue_weighted") -> None:
        self.path_length_cutoff = path_length_cutoff
        self.centering = centering

    def __call__(
        self, structure: AnnotatedStructure, example_id: str, *, context: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        from bionemo_ir.models.rfproteina.components.features import ATOM_MEAN, batch_identity, featurize_with_center

        # Upstream's chain and molecule numbers are draws from the stream the reader leaves, when it leaves one.
        stream = None if context is None else context.get(NUMPY_STREAM_COLUMN)
        features, center = featurize_with_center(
            structure, path_length_cutoff=self.path_length_cutoff, stream=stream, centering=self.centering
        )
        return {
            "structure": structure,
            "features": features,
            **({"coordinate_center": center} if self.centering == ATOM_MEAN else {}),
            "example_id": example_id,
            **batch_identity(example_id),
        }


class RFProteinaFactory(ModelComponentsFactory):
    """Factory creating :class:`RFProteina` instances, featurizers, and postprocessors."""

    @classmethod
    def get_supported_model_names(cls) -> list[str]:
        return [GenSupMat.RFProteina]

    @classmethod
    def get_model_class(cls) -> type[_type_hints.Module]:
        from bionemo_ir.models.rfproteina import RFProteina

        return RFProteina

    @classmethod
    def capabilities(
        cls,
        engine_kwargs: Mapping[str, Any] | None = None,
        runtime_args: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return capability flags consumed by the design adapter without importing experimental contracts."""
        del runtime_args
        return {
            "segmentable": True,
            "branchable": True,
            "partial": True,
            "batched": True,
            "carries_aux_state": bool((engine_kwargs or {}).get("self_conditions", True)),
            "context_rng": True,
            "state_kind": "product",
        }

    @classmethod
    def get_default_runtime_args(cls) -> dict[str, Any]:
        # path_length_cutoff is left out: a bundle states its own, and only an explicit value overrides it.
        return {
            "nsteps": 60,
            "recycle": "medium/front_loaded",
            "condition_decoder_on_sequence_prediction": True,
        }

    @classmethod
    def _path_length_cutoff(
        cls,
        engine_kwargs: Mapping[str, Any] | None,
        runtime_args: Mapping[str, Any] | None,
    ) -> int | None:
        """Return the bond-path cutoff the featurizer and the model must agree on.

        An explicit runtime argument wins. Otherwise a bundle states the cutoff it was trained with, which the
        featurizer has to use as well, and a plain checkpoint falls back to the released value.
        """
        explicit = (runtime_args or {}).get("path_length_cutoff")
        if explicit is not None:
            return int(explicit)
        bundle_path = (engine_kwargs or {}).get("bundle_path")
        if bundle_path is None:
            return _RELEASED_PATH_LENGTH_CUTOFF
        from bionemo_ir.models.rfproteina.modeling import bundle_path_length_cutoff

        return bundle_path_length_cutoff(bundle_path)

    @classmethod
    def validate_args(
        cls,
        engine_kwargs: Mapping[str, Any] | None = None,
        runtime_args: Mapping[str, Any] | None = None,
    ) -> None:
        if engine_kwargs:
            unknown_ek = sorted(set(engine_kwargs) - _ENGINE_KWARG_KEYS)
            if unknown_ek:
                raise ValueError(f"unsupported RFProteína engine_kwargs: {unknown_ek}")
            if engine_kwargs.get("bundle_path") is not None:
                bundle_conflicts = sorted(
                    key for key in _CHECKPOINT_ONLY_ENGINE_KWARG_KEYS if engine_kwargs.get(key) is not None
                )
                if bundle_conflicts:
                    raise ValueError(
                        f"RFProteína bundle_path cannot be combined with checkpoint-only engine_kwargs: {bundle_conflicts}"
                    )
        if runtime_args:
            unknown_ra = sorted(set(runtime_args) - _RUNTIME_ARG_KEYS)
            if unknown_ra:
                raise ValueError(f"unsupported RFProteína runtime_args: {unknown_ra}")
            cutoff = runtime_args.get("path_length_cutoff")
            if cutoff is not None and (isinstance(cutoff, bool) or not isinstance(cutoff, int) or cutoff < 1):
                raise ValueError(f"path_length_cutoff must be a positive integer or None, got {cutoff!r}")
            centering = runtime_args.get("centering")
            if centering is not None:
                from bionemo_ir.models.rfproteina.components.features import CENTERINGS

                if centering not in CENTERINGS:
                    raise ValueError(f"centering must be one of {CENTERINGS}, got {centering!r}")
            sampler_dict = {key: runtime_args[key] for key in _SAMPLER_KEYS if key in runtime_args}
            if sampler_dict:
                from bionemo_ir.models.rfproteina.components.sampler import SamplerSpec

                SamplerSpec.model_validate(sampler_dict)

    @classmethod
    def get_featurizer(
        cls,
        engine_kwargs: Mapping[str, Any] | None = None,
        runtime_args: Mapping[str, Any] | None = None,
    ) -> Callable[..., Mapping[str, Any]]:
        ek = dict(engine_kwargs or {})
        if ek.get("featurizer") is not None:
            return ek["featurizer"]
        return _FeaturizeCallable(
            path_length_cutoff=cls._path_length_cutoff(engine_kwargs, runtime_args),
            # ``validate_args`` reads a stated ``None`` as "not stated", so the default has to answer for it
            # here too: ``.get(key, default)`` hands back the ``None`` the caller wrote, not the default.
            centering=(runtime_args or {}).get("centering") or "residue_weighted",
        )

    @classmethod
    def build_postprocessor(
        cls,
        engine_kwargs: Mapping[str, Any] | None = None,
        runtime_args: Mapping[str, Any] | None = None,
    ) -> Any:
        """Return a configured postprocessor instance.

        It is named apart from ``get_postprocessor``, which returns an unconfigured class across the folding and
        scoring factories, because a design postprocessor needs the sampler settings the run was configured with.
        """
        from bionemo_ir.models.rfproteina.components.restore import RFProteinaPostProcessor
        from bionemo_ir.models.rfproteina.components.sampler import SamplerSpec

        ek = dict(engine_kwargs or {})
        if ek.get("postprocessor") is not None:
            return ek["postprocessor"]
        ra = {**cls.get_default_runtime_args(), **(runtime_args or {})}
        sampler_dict = {key: ra[key] for key in _SAMPLER_KEYS if key in ra}
        spec = SamplerSpec.model_validate(sampler_dict) if sampler_dict else SamplerSpec()
        cond_seq = ra.get("condition_on_sequence")
        return RFProteinaPostProcessor(
            condition_on_sequence=spec.condition_decoder_on_sequence_prediction if cond_seq is None else bool(cond_seq),
        )

    @classmethod
    def create_model(
        cls,
        *,
        engine_kwargs: Mapping[str, Any] | None = None,
        runtime_args: Mapping[str, Any] | None = None,
        device: str | None = None,
        model_source: str | None = None,
    ) -> Any:
        from bionemo_ir.models.rfproteina.components.sampler import SamplerSpec
        from bionemo_ir.models.rfproteina.modeling import RFProteina

        del model_source  # this factory serves one model name

        ek = dict(engine_kwargs or {})
        ra = {**cls.get_default_runtime_args(), **(runtime_args or {})}
        sampler_dict = {key: ra[key] for key in _SAMPLER_KEYS if key in ra}
        spec = SamplerSpec.model_validate(sampler_dict) if sampler_dict else SamplerSpec()
        cutoff = cls._path_length_cutoff(ek, ra)
        common = {
            "sampler": spec,
            "device": device,
            "attention_backend": ek.get("attention_backend"),
            "enable_fp8": ek.get("enable_fp8", False),
            "cuda_graphs": bool(ek.get("cuda_graphs", True)),
            "max_graphs": int(ek.get("max_graphs", 2)),
            "max_tokens": ek.get("max_tokens"),
            "path_length_cutoff": cutoff,
        }
        if "lora_alpha" in ek:
            # Left out when the caller gave none, so a checkpoint can state its own adapter scale.
            common["lora_alpha"] = ek["lora_alpha"]
        if ek.get("bundle_path") is not None:
            return RFProteina.from_bundle(ek["bundle_path"], **common)
        if "use_rslora" in ek:
            common["use_rslora"] = ek["use_rslora"]
        return RFProteina.from_checkpoints(
            ek.get("checkpoint_path"),
            ek.get("autoencoder_checkpoint_path"),
            noise_align_chirality=ek.get("noise_align_chirality"),
            noise_align_chirality_translate=ek.get("noise_align_chirality_translate"),
            reference_by_mode=ek.get("reference_by_mode"),
            reference_config=ek.get("reference_config"),
            # A served checkpoint states its own adapter scale, noise laws and network settings; the engine
            # reads them unless the caller opts out or supplies its own.
            use_checkpoint_config=bool(ek.get("use_checkpoint_config", True)),
            permutation_stream=str(ek.get("permutation_stream", "context")),
            **common,
        )
