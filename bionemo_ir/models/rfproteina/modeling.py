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

from __future__ import annotations

import contextlib
import json
import os
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
from safetensors.torch import load as load_safetensors_bytes
from safetensors.torch import load_file

from bionemo_ir._torch.attention_backend import auto_select_pairwise_attention_backend
from bionemo_ir._torch.attention_backend.interface import AttentionMetadata
from bionemo_ir._torch.graph_optimization.cuda_graph.runtime import (
    CUDAGraphOptimizationTracker,
    CUDAGraphPreparationState,
)
from bionemo_ir._torch.layers.normalization import replace_with_fused_layernorm, replace_with_fused_rmsnorm
from bionemo_ir._torch.layers.transformers.local_latents_decoder import LEGACY_RESIDUE_TYPES, RFProteinaLatentDecoder
from bionemo_ir._torch.layers.transformers.local_latents_encoder import RFProteinaLatentEncoder
from bionemo_ir._torch.layers.transformers.local_latents_transformer import LocalLatentsTransformer, TrunkMasks
from bionemo_ir._torch.layers.triangle_nodes import defer_kf_folds
from bionemo_ir._torch.modules.rfproteina import condition_names as conditions
from bionemo_ir._torch.modules.rfproteina.atom_utils import finite_atom_mask
from bionemo_ir._torch.modules.rfproteina.contracts import (
    RFProteinaCleanStateEncoding,
    RFProteinaConversionReport,
    RFProteinaDecodedOutput,
    RFProteinaPredictFn,
    RFProteinaPrediction,
    RFProteinaRepresentations,
    RFProteinaSimulationOutput,
    RFProteinaState,
)
from bionemo_ir._torch.modules.rfproteina.flow_matcher import PRODUCT_SPACE_MODALITIES
from bionemo_ir._torch.modules.rfproteina.groups import extract_groups
from bionemo_ir._torch.modules.rfproteina.representation_builder import (
    ATOM37_SIZE,
    ATOMIZED_TOKEN_TYPE,
    DNA_TOKEN_TYPE,
    RNA_TOKEN_TYPE,
    RFProteinaRepresentationBuilder,
    StaticTrackParts,
)
from bionemo_ir._torch.modules.rfproteina.simulator import RFProteinaProductSpaceSimulator
from bionemo_ir._torch.sampling.contracts import SamplingContext
from bionemo_ir._torch.sampling.flow_matching import FlowMatchingSchedule
from bionemo_ir._torch.sampling.random import use_permutation_generator
from bionemo_ir.configs import AcceleratedConfig, BackendType, BaseConfig
from bionemo_ir.hubs import resolve_rfproteina_autoencoder_checkpoint, resolve_rfproteina_checkpoint
from bionemo_ir.hubs.support_matrix import GenerativeSupportMatrix as SupMat
from bionemo_ir.models.rfproteina.components.restore import expand_batch_features, leading_batch_size
from bionemo_ir.models.rfproteina.components.sampler import (
    MODALITIES,
    SamplerSpec,
    Schedule,
    build_schedule,
    recycle_depths,
    simulation_config_from_sampler,
    start_times,
)
from bionemo_ir.models.rfproteina.config import (
    PRETRAINED_CONFIG_REGISTRY,
    RFProteinaConfig,
    RFProteinaSimulationConfig,
    trunk_graph_config,
)
from bionemo_ir.models.rfproteina.convert import (
    RELEASED_LORA_ALPHA,
    load_rfproteina_checkpoint_state,
    load_rfproteina_decoder_checkpoint,
    load_rfproteina_encoder_checkpoint,
    load_rfproteina_representation_builder_checkpoint,
    load_rfproteina_trunk_checkpoint,
    merge_rfproteina_lora,
    read_rfproteina_checkpoint,
    reject_unused_source,
    rfproteina_decoder_config_from_weights,
    rfproteina_encoder_config_from_checkpoint,
    rfproteina_encoder_config_from_weights,
    rfproteina_lora_options,
    rfproteina_reference_laws,
    rfproteina_representation_config_from_weights,
    rfproteina_trunk_config_from_weights,
    validate_reference_config,
)
from bionemo_ir.runtime.buffers import PreallocatedBuffers
from bionemo_ir.runtime.threading import clamped_torch_threads
from bionemo_ir.utils import str_dtype_to_torch

from ..optimize_module_setter import OptimizedModuleSetterMixin

MODEL_NAME = "RFProteína"

#: Tokens whose backbone the flow generates, ``[B, N]``. A token outside it only conditions: the trunk
#: attends to it, but it holds zero state, takes no step and takes no part in centering.
FLOW_BACKBONE_MASK = "flow_backbone_mask"
_MASK_CLASS_INDEX = 0
_UNIFIED_BASE_RESIDUE_TYPES = 33
_DEFAULT_BUNDLE_ENV = "RFPROTEINA_BUNDLE"
_BUNDLE_MODEL_TYPE = "rfd4_proteina"
_UNSET_LORA_ALPHA: Any = object()  # "no lora_alpha given": the checkpoint's recorded scale, else the released one
_BUNDLE_FORMAT_VERSION = 1


def _resolve_target_device(device: torch.device | str | None) -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu") if device is None else torch.device(device)


def _resolve_bundle_directory(bundle_path: str | Path) -> Path:
    directory = Path(bundle_path).expanduser()
    if directory.is_dir():
        return directory
    if isinstance(bundle_path, Path) or str(bundle_path).startswith(("/", ".", "~")):
        raise FileNotFoundError(f"RFProteína bundle directory does not exist: {bundle_path}")
    from huggingface_hub import snapshot_download

    downloaded = snapshot_download(
        repo_id=str(bundle_path),
        allow_patterns=["config.json", "model.safetensors"],
        local_files_only=bool(os.getenv("HF_HUB_OFFLINE")),
    )
    return Path(downloaded)


def bundle_path_length_cutoff(bundle_path: str | Path, default: int = 64) -> int:
    """Return the bond-path cutoff a bundle was built with, reading its config and no weights.

    The featurizer runs on CPU, before any weights load, and has to cut bond paths exactly where the bundle
    did, so it reads the same value from the same place.

    Args:
        bundle_path: Bundle directory or Hugging Face repository.
        default: Value for a bundle that states none.

    Returns:
        The cutoff, in bonds.
    """
    cfg_file = _resolve_bundle_directory(bundle_path) / "config.json"
    if not cfg_file.is_file():
        raise FileNotFoundError(f"{cfg_file} is missing: not an RFProteína bundle")
    cutoffs = json.loads(cfg_file.read_text()).get("config", {}).get("path_length_search_cutoffs")
    return int(cutoffs[0]) if cutoffs else default


def _same_device(lhs: torch.device, rhs: torch.device) -> bool:
    if lhs.type != rhs.type:
        return False
    return lhs.index is None or rhs.index is None or lhs.index == rhs.index


def _device_generator(generator: torch.Generator | None, device: torch.device) -> torch.Generator | None:
    if generator is None or _same_device(generator.device, device):
        return generator
    # A keyed plan may default to CPU; derive a deterministic generator on the model's device.
    seed = int(torch.randint(0, 2**63 - 1, (), device=generator.device, generator=generator).item())
    derived = torch.Generator(device=device)
    derived.manual_seed(seed)
    return derived


_DECODE_BATCH_KEYS = frozenset(
    {
        "padding_mask",
        "is_in_context_conditioning",
        "supports_local_latent",
        "coord_cond_mask",
        "token_type",
        "can_be_encoded",
        "ae_attention_mask",
        FLOW_BACKBONE_MASK,
        conditions.SEQUENCE,
    }
)


def _compute_masks(features: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    padding = features["padding_mask"].to(torch.bool)
    in_ctx = features.get("is_in_context_conditioning")
    if in_ctx is not None:
        in_ctx = in_ctx.to(device=padding.device, dtype=torch.bool)
        bb_mask = padding & ~in_ctx
    else:
        bb_mask = padding
    supports_latent = features.get("supports_local_latent")
    if supports_latent is not None:
        emit = bb_mask & supports_latent.to(device=padding.device, dtype=torch.bool)
    else:
        emit = bb_mask
    coord_cond = features.get("coord_cond_mask")
    if coord_cond is not None:
        coord_cond = coord_cond.to(device=padding.device, dtype=torch.bool)
    return bb_mask, emit, coord_cond


def _normalize_token_mask(name: str, value: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
    """Convert a model-boundary token mask to bool and clear padding."""
    if value.shape != padding_mask.shape:
        raise ValueError(f"{name} must have shape {tuple(padding_mask.shape)}, got {tuple(value.shape)}")
    return value.to(device=padding_mask.device, dtype=torch.bool) & padding_mask


def _resolve_rollout_mask(
    static_features: Mapping[str, torch.Tensor] | None, padding_mask: torch.Tensor
) -> torch.Tensor:
    """Tokens a rollout generates: every real token unless the features name a narrower set.

    An unindexed motif residue is a real token the trunk attends to and not one the flow moves. The
    checkpoint was trained with such tokens held out of the flow, so a rollout that lets them evolve
    hands the trunk coordinates it never saw. The sampler takes this mask where it takes the padding
    mask; the velocity network still sees every token.
    """
    if static_features is None or FLOW_BACKBONE_MASK not in static_features:
        return padding_mask
    return _normalize_token_mask(FLOW_BACKBONE_MASK, static_features[FLOW_BACKBONE_MASK], padding_mask)


def _first_feature(
    static_features: Mapping[str, torch.Tensor], device: torch.device, *names: str
) -> torch.Tensor | None:
    """The first of ``names`` the batch carries, on ``device``, or ``None``.

    The encoder of a checkpoint trained with per-atom chemistry reads each atom's element, charge and incident
    bond types. Upstream's batch names the element ``ground_truth_element``, which is the structure's own and so
    the one an encoder is given.
    """
    for name in names:
        value = static_features.get(name)
        if value is not None:
            return value.to(device=device)
    return None


def _drop_undecodable_tokens(
    can_be_encoded: torch.Tensor,
    token_type: torch.Tensor,
    padding_mask: torch.Tensor,
    decoder_num_residue_types: int,
) -> torch.Tensor:
    """Remove from ``can_be_encoded`` the tokens the decoder cannot emit.

    Atomized tokens never decode. A decoder with the 20 protein classes cannot name an RNA or DNA residue
    either. The narrowing is out of place: a bool mask is its own ``.to(torch.bool)``, so ``&=`` would write
    through to the caller's tensor.
    """
    if token_type.shape != padding_mask.shape:
        raise ValueError(f"token_type must have shape {tuple(padding_mask.shape)}, got {tuple(token_type.shape)}")
    token_type = token_type.to(device=padding_mask.device)
    can_be_encoded = can_be_encoded & (token_type != ATOMIZED_TOKEN_TYPE)
    if decoder_num_residue_types == LEGACY_RESIDUE_TYPES:
        can_be_encoded = can_be_encoded & (token_type != RNA_TOKEN_TYPE) & (token_type != DNA_TOKEN_TYPE)
    return can_be_encoded


def _resolve_ae_attention_mask(
    static_features: Mapping[str, torch.Tensor],
    padding_mask: torch.Tensor,
    attention_mask: torch.Tensor | None,
) -> torch.Tensor | None:
    """Resolve the autoencoder attention mask (``P & ~C``) when present in features or arguments."""
    if attention_mask is not None:
        return _normalize_token_mask("attention_mask", attention_mask, padding_mask)
    if "ae_attention_mask" in static_features:
        return _normalize_token_mask("ae_attention_mask", static_features["ae_attention_mask"], padding_mask)
    if "is_in_context_conditioning" in static_features:
        in_ctx = _normalize_token_mask(
            "is_in_context_conditioning", static_features["is_in_context_conditioning"], padding_mask
        )
        return padding_mask & ~in_ctx
    return None


def _resolve_runtime_masks(
    static_features: Mapping[str, torch.Tensor],
    padding_mask: torch.Tensor,
    can_be_encoded: torch.Tensor | None,
    coordinate_condition_mask: torch.Tensor | None,
    decoder_num_residue_types: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Resolve sampler masks from an already-tensorized feature batch."""
    padding_mask = padding_mask.to(torch.bool)
    if can_be_encoded is not None:
        can_be_encoded = _normalize_token_mask("can_be_encoded", can_be_encoded, padding_mask)
    elif "can_be_encoded" in static_features:
        can_be_encoded = _normalize_token_mask("can_be_encoded", static_features["can_be_encoded"], padding_mask)
    else:
        can_be_encoded = padding_mask.clone()
        if "is_in_context_conditioning" in static_features:
            in_ctx = _normalize_token_mask(
                "is_in_context_conditioning", static_features["is_in_context_conditioning"], padding_mask
            )
            can_be_encoded = can_be_encoded & ~in_ctx
        if "supports_local_latent" in static_features:
            can_be_encoded = can_be_encoded & _normalize_token_mask(
                "supports_local_latent", static_features["supports_local_latent"], padding_mask
            )
    has_known_index = static_features.get("has_known_index")
    if has_known_index is None and conditions.INDEX_MASK in static_features:
        index_mask = static_features[conditions.INDEX_MASK]
        atom37_mask = static_features.get("atom37_mask")
        if index_mask.ndim == 3:
            if atom37_mask is None or atom37_mask.shape != index_mask.shape:
                raise ValueError(f"atom37_mask must match {conditions.INDEX_MASK} shape {tuple(index_mask.shape)}")
            has_known_index = (index_mask.to(torch.bool) | ~atom37_mask.to(torch.bool)).all(dim=-1)
        else:
            has_known_index = index_mask
    if has_known_index is not None:
        can_be_encoded = can_be_encoded & _normalize_token_mask(
            "has_known_index",
            has_known_index,
            padding_mask,
        )
    if FLOW_BACKBONE_MASK in static_features:
        # Local latents are emitted only where the backbone is.
        can_be_encoded = can_be_encoded & _normalize_token_mask(
            FLOW_BACKBONE_MASK, static_features[FLOW_BACKBONE_MASK], padding_mask
        )
    token_type = static_features.get("token_type")
    if token_type is not None:
        can_be_encoded = _drop_undecodable_tokens(can_be_encoded, token_type, padding_mask, decoder_num_residue_types)

    if coordinate_condition_mask is None:
        coordinate_condition_mask = static_features.get("coord_cond_mask")
    if coordinate_condition_mask is None:
        atom_mask = static_features.get(conditions.COORDINATE_MASK)
        if atom_mask is not None:
            expected = (*padding_mask.shape, ATOM37_SIZE)
            if atom_mask.shape != expected:
                raise ValueError(
                    f"{conditions.COORDINATE_MASK} must have shape {expected}, got {tuple(atom_mask.shape)}"
                )
            coordinate_condition_mask = atom_mask.to(torch.bool).any(dim=-1)
    if coordinate_condition_mask is None:
        coordinates = static_features.get(conditions.COORDINATE)
        if coordinates is not None:
            expected = (*padding_mask.shape, ATOM37_SIZE, 3)
            if coordinates.shape != expected:
                raise ValueError(f"{conditions.COORDINATE} must have shape {expected}, got {tuple(coordinates.shape)}")
            coordinate_condition_mask = finite_atom_mask(coordinates).any(dim=-1)
    if coordinate_condition_mask is not None:
        coordinate_condition_mask = _normalize_token_mask(
            "coordinate_condition_mask",
            coordinate_condition_mask,
            padding_mask,
        )
    return can_be_encoded, coordinate_condition_mask


_ParameterWeightState = tuple[int, int, int, tuple[int, ...], tuple[int, ...], torch.dtype]


@dataclass
class RFProteinaPreparedBatch:
    """Static inputs and precomputed tracks shared across denoising steps of one batch.

    Built once by :meth:`RFProteina.prepare_step_batch` and passed directly to
    :meth:`RFProteina.predict_step` or :meth:`RFProteina.partial_simulation` so
    callers running inside ``torch.inference_mode()`` can reuse static single
    and pair tracks across an entire trajectory without version-counter cache
    bypasses. Treat the underlying feature tensors as read-only for the life of
    the prepared batch, and rebuild it after any weight reload or device/dtype
    transfer.
    """

    features: Mapping[str, torch.Tensor]
    padding_mask: torch.Tensor
    emit_masks: dict[str, torch.Tensor]
    parts: StaticTrackParts | None = None
    masks: TrunkMasks | None = None
    coordinate_condition_mask: torch.Tensor | None = None
    builder_id: int | None = None
    weights_generation: int | None = None
    weights_state: tuple[_ParameterWeightState, ...] | None = None


_PredictionBatch = RFProteinaPreparedBatch


def _bump_representation_weights_generation(module: nn.Module, *_args: object) -> None:
    """Picklable ``load_state_dict`` pre-hook advancing a builder's weight generation."""
    module._weights_generation = getattr(module, "_weights_generation", 0) + 1


def _invalidate_prepared_tracks_before_load(module: nn.Module, *_args: object) -> None:
    """Picklable ``load_state_dict`` pre-hook clearing cached prepared tracks on ``RFProteina``."""
    module._invalidate_prepared_tracks()  # type: ignore[operator]


class RFProteina(nn.Module, OptimizedModuleSetterMixin):
    """RFProteína encoder, velocity network, numerical integrator and decoder."""

    # Only the velocity trunk is graph-optimized. It runs once per sampling
    # step with stable shapes; the one-shot decoder is intentionally excluded.
    # The trunk's repeated computation is one recycle step, not the whole
    # forward, so a shape captures once instead of once per recycle depth.
    GRAPH_REGIONS = {"velocity_model": "velocity_model.trunk_graph"}

    #: Fixed tensor condition keys, including their explicit masks.
    condition_names: frozenset[str] = conditions.CONDITION_NAMES

    #: Per-sample relabeling, excluding padding: random in train, sorted and RNG-free in eval.
    coordinate_group_semantics_version: int = 1

    @property
    def schema_condition_names(self) -> frozenset[str]:
        """Condition keys and metadata for this checkpoint's representation schema."""
        return conditions.condition_names_for_schema(self.config.representation.input_schema)

    #: Where training-mode coordinate-group permutations come from (eval draws none): ``context`` uses the rollout
    #: stream, so each one moves the noise that follows; ``separate`` gives them a stream of their own, seeded with the
    #: rollout's seed, which is what a service does that draws them from the process-wide generator.
    permutation_stream: Literal["context", "separate"] = "context"

    @classmethod
    @defer_kf_folds()
    @clamped_torch_threads()
    def from_reference_state_dicts(
        cls,
        flow_state: Mapping[str, torch.Tensor],
        autoencoder_state: Mapping[str, torch.Tensor],
        *,
        simulation_config: RFProteinaSimulationConfig,
        device: torch.device | str | None = None,
        attention_backend: str | None = None,
        enable_fp8: bool = False,
        noise_align_chirality: bool = True,
        noise_align_chirality_translate: bool = False,
        lora_alpha: float | None = RELEASED_LORA_ALPHA,
        heads: torch.nn.Module | None = None,
        reference_config: Mapping | None = None,
    ) -> RFProteina:
        """Build a model from weights a host already holds, inferring every width.

        An embedding application that has loaded and selected its own weights —
        applying an EMA, say — can hand them straight over instead of naming a
        file the model would reopen. Both autoencoder halves load, so redesign
        and inverse folding need no second pass.

        Args:
            flow_state: Released score-network weights under the ``nn.`` prefix.
            heads: Caller-owned PyTorch readouts; ``requires_pair`` declares pair use.
                ``forward(single, pair, padding_mask, emit_masks)`` returns the prediction mapping. A rollout
                passes the masks it integrates with: ``bb_ca`` holds the generated tokens and ``local_latents``
                the tokens whose latents it emits. The engine loads their weights under ``nn.heads.`` in the
                trunk dtype.
            reference_config: Training network settings for feature-order and semantic compatibility checks.
                When supplied, this config also determines chirality alignment instead of the defaults below.
            autoencoder_state: Released autoencoder weights under the
                ``encoder.`` / ``decoder.`` prefixes.
            simulation_config: Numerical step and reference-distribution parameters
                from the host's own sampler configuration. Required: see
                :class:`RFProteinaSimulationConfig` for why its defaults are no fallback.
            device: Where to place the built model.
            attention_backend: Pairwise attention backend for the trunk and,
                when it has a pair track, the autoencoder. ``None`` selects the
                best one available for the execution dtype.
            enable_fp8: Allow FP8 operands for supported TriMul and PairTransition contractions in the trunk
                (Hopper SM90, Blackwell SM100/SM103/SM120, and Rubin SM107).
            noise_align_chirality: Whether the network was trained with its
                chirality vectors rotated onto the noisy state, a checkpoint's
                ``nn.noise_align_chirality``. Defaults to ``True`` for the
                released vocab-147 checkpoint. The weights do not record it;
                pass the training setting explicitly for other checkpoints.
            noise_align_chirality_translate: Likewise for
                ``nn.noise_align_chirality_translate``. Defaults to ``False``
                for the released vocab-147 checkpoint.
            lora_alpha: ``lora_alpha`` used to fold PEFT adapters that
                ``flow_state`` still carries, as the released vocab-147 flow
                checkpoint does. The default is that release's value; a vocab-33
                checkpoint has no adapters, so it is unused. ``None`` refuses
                adapters instead of assuming a scale.

        Returns:
            A model whose four conversion reports cover the given weights.
        """
        flow = load_rfproteina_checkpoint_state(flow_state)
        if lora_alpha is not None:
            flow = merge_rfproteina_lora(flow, lora_alpha=lora_alpha)
        autoencoder = load_rfproteina_checkpoint_state(autoencoder_state)
        target_device = None if device is None else torch.device(device)
        if attention_backend is not None:
            pair_backend = attention_backend
        elif target_device is not None and target_device.type != "cuda":
            pair_backend = "SDPA"
        else:
            pair_backend = auto_select_pairwise_attention_backend(torch.bfloat16)
        config = cls._config_from_state_dicts(
            flow,
            autoencoder,
            simulation_config=simulation_config,
            pair_backend=pair_backend,
            enable_fp8=enable_fp8,
            noise_align_chirality=noise_align_chirality,
            noise_align_chirality_translate=noise_align_chirality_translate,
            reference_config=reference_config,
            include_encoder=True,
        )
        model = cls(config, heads=heads)
        model.load_weights(flow, lora_alpha=None)
        del flow
        model.load_decoder_weights(autoencoder)
        model.load_encoder_weights(autoencoder)
        del autoencoder
        model.eval()
        return model if target_device is None else model.to(target_device)

    @classmethod
    def _config_from_state_dicts(
        cls,
        flow: Mapping[str, torch.Tensor],
        autoencoder: Mapping[str, torch.Tensor],
        *,
        simulation_config: RFProteinaSimulationConfig,
        pair_backend: str,
        enable_fp8: bool,
        noise_align_chirality: bool | None,
        noise_align_chirality_translate: bool | None,
        reference_config: Mapping[str, Any] | None,
        include_encoder: bool,
    ) -> RFProteinaConfig:
        reference = cls._default_mixed_precision_config(pair_backend=pair_backend)
        decoder = rfproteina_decoder_config_from_weights(
            autoencoder,
            dtype=reference.decoder.dtype,
            transformer_dtype=reference.decoder.transformer_dtype,
            pairwise_attention_backend="SDPA",
        )
        if decoder.use_pair_bias:
            decoder.set_pairwise_attention_backend(pair_backend)
        trunk = rfproteina_trunk_config_from_weights(
            flow,
            latent_dim=decoder.latent_dim,
            dtype=reference.trunk.dtype,
            pairwise_attention_backend=pair_backend,
        )
        if reference_config is not None:
            align_chirality = bool(reference_config.get("noise_align_chirality", False))
            align_translate = bool(reference_config.get("noise_align_chirality_translate", False))
        else:
            align_chirality = (
                (decoder.num_residue_types > _UNIFIED_BASE_RESIDUE_TYPES)
                if noise_align_chirality is None
                else bool(noise_align_chirality)
            )
            align_translate = bool(noise_align_chirality_translate)
        encoder = (
            rfproteina_encoder_config_from_weights(
                autoencoder,
                dtype=decoder.dtype,
                transformer_dtype=decoder.transformer_dtype,
                pairwise_attention_backend=decoder.pairwise_attention_backend,
            )
            if include_encoder
            else None
        )
        config = RFProteinaConfig(
            dtype=trunk.dtype,
            enable_fp8=enable_fp8,
            trunk=trunk,
            representation=rfproteina_representation_config_from_weights(
                flow,
                latent_dim=trunk.latent_dim,
                dtype=reference.representation.dtype,
                projection_dtype=reference.representation.projection_dtype,
                pair_adaln_dtype=reference.representation.pair_adaln_dtype,
                noise_align_chirality=align_chirality,
                noise_align_chirality_translate=align_translate,
            ),
            decoder=decoder,
            encoder=encoder,
            simulation=simulation_config,
        )
        if reference_config is not None:
            validate_reference_config(reference_config, config.trunk, config.representation)
        return config

    def configure_graphs(
        self,
        *,
        capacity: int = 1,
        verify_capture: bool = False,
        max_tokens: int | None = None,
    ) -> None:
        """Replay the velocity trunk's recycle step from exact-shape CUDA graphs.

        The step is what repeats, so each distinct ``(batch, tokens)`` the
        rollout visits takes one cache slot whatever recycle depths its
        schedule uses, and capturing it records one trunk pass. Size
        ``capacity`` for the shapes a request will run: too small and the
        cache evicts and recaptures instead of replaying.

        Args:
            capacity: Input shapes this trunk retains. Pair-dependent heads need two graphs
                per shape; other heads need one. Each graph holds its own static buffers.
            verify_capture: Compare the first replay against eager output.
            max_tokens: Refuse to capture past this token count, running eager
                there instead. ``None`` keeps the trunk's declared limit.
        """
        if capacity < 1:
            raise ValueError(f"CUDA graph capacity must be positive, got {capacity}")
        # Release the previous policy's graphs: they replay the buffers they captured.
        self.reset_graphs()
        config = trunk_graph_config() if max_tokens is None else trunk_graph_config(max_tokens)
        pair_heads = self.velocity_model.heads is not None and self.velocity_model.heads.requires_pair
        config.num_graphs_max_for_this_module = capacity * (2 if pair_heads else 1)
        config.verify_capture = verify_capture
        self.optimize(
            {
                "velocity_model": AcceleratedConfig(
                    backend=BackendType.TORCH,
                    default=BaseConfig(graph_optimization_config=config),
                )
            }
        )

    def _graph_tracker(self) -> CUDAGraphOptimizationTracker | None:
        """The trunk step's tracker, which exists once the region has captured."""
        return self.velocity_model.trunk_graph.tracker

    def graph_status(self) -> dict[str, int | bool]:
        """Report the velocity trunk's graph cache occupancy.

        ``fallback`` counts keys that failed capture and are pinned to eager;
        it stays non-zero until :meth:`reset_graphs`.
        """
        region = self.velocity_model.trunk_graph
        tracker = self._graph_tracker()
        if tracker is None:
            capacity = 0
            if region.enabled and region.policy is not None:
                capacity = region.policy.num_graphs_max_for_this_module
            return {
                "enabled": region.enabled,
                "capacity": capacity,
                "active": 0,
                "captured": 0,
                "verified": 0,
                "fallback": 0,
            }
        states = tracker.graph_state_by_key.values()
        captured = sum(
            state.preparation_state
            in (CUDAGraphPreparationState.GRAPH_CAPTURED, CUDAGraphPreparationState.GRAPH_VERIFIED)
            for state in states
        )
        verified = sum(state.preparation_state == CUDAGraphPreparationState.GRAPH_VERIFIED for state in states)
        return {
            "enabled": True,
            "capacity": tracker.graph_optimization_config.num_graphs_max_for_this_module,
            "active": len(tracker.graph_state_by_key),
            "captured": captured,
            "verified": verified,
            "fallback": sum(tracker.fallback_to_eager_by_key.values()),
        }

    def _invalidate_prepared_tracks(self) -> None:
        self._representation_weights_generation = getattr(self, "_representation_weights_generation", 0) + 1
        self._predict_step_cache.clear()

    def _current_representation_weights_generation(self) -> int:
        builder = getattr(self, "representation_builder", None)
        builder_gen = 0 if builder is None else getattr(builder, "_weights_generation", 0)
        return getattr(self, "_representation_weights_generation", 0) + builder_gen

    def _representation_weight_state(self) -> tuple[_ParameterWeightState, ...] | None:
        builder = getattr(self, "representation_builder", None)
        if builder is None:
            return ()
        try:
            return tuple(
                (id(param), param.data_ptr(), param._version, tuple(param.shape), tuple(param.stride()), param.dtype)
                for param in builder.parameters()
            )
        except RuntimeError:
            return None

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> RFProteina:
        self._invalidate_prepared_tracks()
        return super()._apply(fn, recurse=recurse)

    @staticmethod
    def _resolve_state_dtype(state_dtype: str) -> torch.dtype:
        try:
            resolved = str_dtype_to_torch(state_dtype)
        except AssertionError as exc:
            raise ValueError(f"Unsupported state_dtype: {state_dtype!r}") from exc
        if not isinstance(resolved, torch.dtype):
            raise ValueError(f"Unsupported state_dtype: {state_dtype!r}")
        return resolved

    def update_simulation_config(self, simulation_config: RFProteinaSimulationConfig) -> None:
        """Replace the numerical integrator configuration without reloading model weights.

        Updates ``self.config.simulation``, ``self.state_dtype``, and ``self.simulator``
        in place while preserving loaded weights and captured velocity-trunk CUDA graphs.

        Args:
            simulation_config: Replacement simulation configuration whose ``state_dtype``
                and integrator settings replace the current runtime simulator.
        """
        if not isinstance(simulation_config, RFProteinaSimulationConfig):
            raise TypeError(
                f"simulation_config must be RFProteinaSimulationConfig, got {type(simulation_config).__name__}"
            )
        state_dtype = self._resolve_state_dtype(simulation_config.state_dtype)
        simulator = RFProteinaProductSpaceSimulator(
            simulation_config,
            latent_dim=self.config.trunk.latent_dim,
        )
        if state_dtype != self.state_dtype:
            self._predict_step_cache.clear()
        self.config = self.config.model_copy(update={"simulation": simulation_config})
        self.state_dtype = state_dtype
        self.simulator = simulator

    def reset_graphs(self) -> None:
        """Release captured graphs and cached step inputs, then restore the eager trunk.

        Call this before the weights, shapes, or sampling policy change: a
        retained graph replays the buffers and kernels it captured, not the
        new ones.
        """
        region = self.velocity_model.trunk_graph
        region.reset()
        region.enabled = False
        region.policy = None
        self._predict_step_cache.clear()

    @staticmethod
    def _default_mixed_precision_config(
        model_name: str = SupMat.RFProteina,
        *,
        pair_backend: str,
    ) -> RFProteinaConfig:
        config_class = PRETRAINED_CONFIG_REGISTRY.get(model_name)
        if config_class is None:
            raise ValueError(f"RFProteína pretrained config not found for model name: {model_name}")
        # Passing the dtype in lets the config propagate it to the trunk.
        config = config_class(dtype="bfloat16")
        # The mixed-precision boundary: the velocity, decoder, and lazy encoder
        # transformer stacks, feature projections and terminal pair AdaLN run in BF16.
        # Geometry, embeddings, feature norms and autoencoder output heads stay FP32. The lazy
        # encoder inherits the decoder precision/backend in load_encoder_weights.
        config.representation.projection_dtype = "bfloat16"
        config.representation.pair_adaln_dtype = "bfloat16"
        config.decoder.set_dtype(torch.float32)
        config.decoder.transformer_dtype = "bfloat16"
        config.trunk.set_pairwise_attention_backend(pair_backend)
        # CuTeDSL's pairwise kernel requires a pair bias. The unified AE has
        # no pair track, so its mask-only attention remains on SDPA.
        if config.decoder.use_pair_bias:
            config.decoder.set_pairwise_attention_backend(pair_backend)
        return config

    @classmethod
    def get_pretrained_config(cls, model_name: str = SupMat.RFProteina) -> RFProteinaConfig:
        """Create the optimized default inference configuration.

        The architecture is the latest released checkpoint's. Older ones need
        :func:`~...convert.rfproteina_trunk_config_from_checkpoint`.
        """
        pair_backend = auto_select_pairwise_attention_backend(torch.bfloat16)
        return cls._default_mixed_precision_config(model_name, pair_backend=pair_backend)

    def __init__(
        self,
        config: RFProteinaConfig | None = None,
        checkpoint_path: str | Path | None = None,
        include_load_weights: bool = False,
        autoencoder_checkpoint_path: str | Path | None = None,
        lora_alpha: float | None = RELEASED_LORA_ALPHA,
        heads: torch.nn.Module | None = None,
        *,
        sampler: SamplerSpec | None = None,
        path_length_cutoff: int | None = 64,
    ) -> None:
        super().__init__()
        self.model_name = MODEL_NAME
        self._sampler: SamplerSpec | None = sampler
        self._schedule: tuple[Schedule, tuple[int, ...]] | None = None
        self._predict_step_cache: OrderedDict[frozenset[tuple[str, int, int]], _PredictionBatch] = OrderedDict()
        self._representation_weights_generation = 0
        self.path_length_cutoff: int | None = path_length_cutoff
        self.config = config or self.get_pretrained_config()
        resolved_checkpoint = resolve_rfproteina_checkpoint(
            checkpoint_path if checkpoint_path is not None else self.config.checkpoint_path
        )
        resolved_autoencoder_checkpoint = resolve_rfproteina_autoencoder_checkpoint(
            autoencoder_checkpoint_path
            if autoencoder_checkpoint_path is not None
            else self.config.autoencoder_checkpoint_path
        )
        self._autoencoder_checkpoint_path = resolved_autoencoder_checkpoint

        if include_load_weights and resolved_checkpoint is None:
            raise ValueError("RFProteína checkpoint path is required when include_load_weights=True")
        if include_load_weights and resolved_autoencoder_checkpoint is None:
            raise ValueError("RFProteína autoencoder checkpoint path is required when include_load_weights=True")

        # Unlike the trunk/representation widths, which the config settles,
        # this one means two incompatible checkpoints rather than a config that
        # needs normalizing, so it stays an error.
        if self.config.trunk.latent_dim != self.config.decoder.latent_dim:
            raise ValueError(
                "RFProteína trunk and decoder latent dimensions must match, "
                f"got {self.config.trunk.latent_dim} and "
                f"{self.config.decoder.latent_dim}"
            )
        self.dtype = self.config.trunk.torch_dtype
        self.state_dtype = self._resolve_state_dtype(self.config.simulation.state_dtype)
        self.representation_builder = RFProteinaRepresentationBuilder(self.config.representation, self.config.trunk)
        self.representation_builder.register_load_state_dict_pre_hook(_bump_representation_weights_generation)
        self.register_load_state_dict_pre_hook(_invalidate_prepared_tracks_before_load)
        self.velocity_model = LocalLatentsTransformer(self.config.trunk, heads=heads, enable_fp8=self.config.enable_fp8)
        self.decoder = RFProteinaLatentDecoder(self.config.decoder)
        self.encoder = None if self.config.encoder is None else RFProteinaLatentEncoder(self.config.encoder)
        self.simulator = RFProteinaProductSpaceSimulator(
            self.config.simulation,
            latent_dim=self.config.trunk.latent_dim,
        )
        self.conversion_report: RFProteinaConversionReport | None = None
        self.representation_conversion_report: RFProteinaConversionReport | None = None
        self.decoder_conversion_report: RFProteinaConversionReport | None = None
        self.encoder_conversion_report: RFProteinaConversionReport | None = None

        if include_load_weights:
            self.load_weights(resolved_checkpoint, lora_alpha=lora_alpha)
            self.load_decoder_weights(resolved_autoencoder_checkpoint)
            if self.encoder is not None:
                self.load_encoder_weights(resolved_autoencoder_checkpoint)

        for module in (self.velocity_model, self.representation_builder, self.decoder, self.encoder):
            if module is not None:
                replace_with_fused_layernorm(module)
                replace_with_fused_rmsnorm(module)

    @clamped_torch_threads()
    def load_weights(
        self,
        checkpoint_path: str | Path | Mapping[str, torch.Tensor],
        lora_alpha: float | None = RELEASED_LORA_ALPHA,
    ) -> RFProteinaConversionReport:
        """Load the released score network and representation-builder weights.

        The trunk goes first because its loader validates the architecture
        against the checkpoint before touching tensors. Both modules are sized
        from ``config.trunk``, so leading with it turns a config/checkpoint
        mismatch into one message naming the offending field instead of a wall
        of per-tensor size errors from the builder.

        Args:
            checkpoint_path: Released score-network checkpoint path or in-memory state dict.
            lora_alpha: ``lora_alpha`` used to fold PEFT adapters the checkpoint
                still carries, as the released vocab-147 flow checkpoint does.
                The default is that release's value; a checkpoint without
                adapters ignores it. ``None`` refuses adapters instead of
                assuming a scale.
        """
        self.conversion_report = load_rfproteina_trunk_checkpoint(
            self.velocity_model,
            checkpoint_path,
            strict=True,
            lora_alpha=lora_alpha,
        )
        self.representation_conversion_report = load_rfproteina_representation_builder_checkpoint(
            self.representation_builder,
            checkpoint_path,
            strict=True,
            lora_alpha=lora_alpha,
        )
        reject_unused_source(self.conversion_report, self.representation_conversion_report, component="score network")
        self._invalidate_prepared_tracks()
        return self.conversion_report

    def load_decoder_weights(
        self, checkpoint_path: str | Path | Mapping[str, torch.Tensor]
    ) -> RFProteinaConversionReport:
        """Load the released partial-autoencoder decoder weights."""
        self.decoder_conversion_report = load_rfproteina_decoder_checkpoint(
            self.decoder,
            checkpoint_path,
            strict=True,
        )
        reject_unused_source(self.decoder_conversion_report, component="decoder")
        return self.decoder_conversion_report

    def load_encoder_weights(
        self, checkpoint_path: str | Path | Mapping[str, torch.Tensor]
    ) -> RFProteinaConversionReport:
        """Build when needed and strictly load the autoencoder encoder."""
        if isinstance(checkpoint_path, str | Path):
            self._autoencoder_checkpoint_path = checkpoint_path
        if self.encoder is None:
            encoder_config = rfproteina_encoder_config_from_checkpoint(
                checkpoint_path,
                dtype=self.config.decoder.dtype,
                transformer_dtype=self.config.decoder.transformer_dtype,
                pairwise_attention_backend=(self.config.decoder.pairwise_attention_backend),
            )
            if encoder_config.latent_dim != self.config.trunk.latent_dim:
                raise ValueError(
                    "RFProteína encoder and trunk latent dimensions must "
                    f"match, got {encoder_config.latent_dim} and "
                    f"{self.config.trunk.latent_dim}"
                )
            self.config.encoder = encoder_config
            self.encoder = RFProteinaLatentEncoder(encoder_config)
        self.encoder_conversion_report = load_rfproteina_encoder_checkpoint(
            self.encoder,
            checkpoint_path,
            strict=True,
        )
        reject_unused_source(self.encoder_conversion_report, component="encoder")
        # ``encoder`` may be constructed lazily after ``__init__`` performed
        # the model-wide rewrite.
        replace_with_fused_layernorm(self.encoder)
        replace_with_fused_rmsnorm(self.encoder)
        return self.encoder_conversion_report

    def _ensure_encoder(self, device: torch.device) -> RFProteinaLatentEncoder:
        """Lazily load the encoder so full generation pays no memory cost."""
        if self.encoder is None:
            if self._autoencoder_checkpoint_path is None:
                raise ValueError("an RFProteína autoencoder checkpoint is required to encode an existing structure")
            self.load_encoder_weights(self._autoencoder_checkpoint_path)
        if self.encoder.latent_dim != self.config.trunk.latent_dim:
            raise ValueError(
                "RFProteína encoder and trunk latent dimensions must match, "
                f"got {self.encoder.latent_dim} and "
                f"{self.config.trunk.latent_dim}"
            )
        self.encoder.to(device=device)
        self.encoder.eval()
        return self.encoder

    @torch.no_grad()
    def encode(
        self,
        static_features: Mapping[str, torch.Tensor],
        coordinates: torch.Tensor | None = None,
        atom_mask: torch.Tensor | None = None,
        residue_type: torch.Tensor | None = None,
        can_be_encoded: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
        sample_latent: bool = True,
        attention_mask: torch.Tensor | None = None,
    ) -> RFProteinaCleanStateEncoding:
        """Encode an existing atom37 protein into a clean product-space state.

        Coordinates use model units (nanometres). ``coordinates`` may be
        omitted when ``static_features`` carries ``coords_nm``.
        """
        conditions.validate_conditions(static_features)
        if "padding_mask" not in static_features:
            raise ValueError("static_features must carry 'padding_mask' for encoding")
        if coordinates is None:
            coordinates = static_features.get("coords_nm")
        if coordinates is None:
            raise ValueError("coordinates in nanometres are required (argument or static_features['coords_nm'])")
        if atom_mask is None:
            atom_mask = static_features.get("atom37_mask")
        if atom_mask is None:
            raise ValueError("atom_mask or static_features['atom37_mask'] is required for encoding")

        padding_mask = static_features["padding_mask"].to(device=coordinates.device, dtype=torch.bool)
        can_be_encoded, _ = _resolve_runtime_masks(
            static_features,
            padding_mask,
            can_be_encoded,
            coordinate_condition_mask=None,
            decoder_num_residue_types=self.decoder.num_residue_types,
        )
        encoder = self._ensure_encoder(coordinates.device)
        if residue_type is None:
            residue_type = static_features.get("residue_type")
        if residue_type is None and encoder.config.input_schema != "unified":
            raise ValueError("residue_type or static_features['residue_type'] is required for encoding")

        encoder_attention_mask = None
        if encoder.config.input_schema == "unified":
            encoder_attention_mask = _resolve_ae_attention_mask(static_features, padding_mask, attention_mask)
            if encoder_attention_mask is None:
                encoder_attention_mask = padding_mask
            can_be_encoded = can_be_encoded & encoder_attention_mask

        encoder_residue_type = None if residue_type is None else residue_type.to(device=coordinates.device)
        if encoder_residue_type is not None and encoder.num_residue_types == LEGACY_RESIDUE_TYPES:
            # Model inputs use the pipeline's unified residue space
            # (<M>=0, ALA=1, ..., TYR=20), while the released protein-only
            # autoencoder was trained on ALA=0, ..., TYR=19.
            encoder_residue_type = torch.where(
                can_be_encoded,
                encoder_residue_type - 1,
                torch.zeros_like(encoder_residue_type),
            )
        output = encoder(
            coordinates=coordinates.to(dtype=encoder.dtype),
            atom_mask=atom_mask.to(device=coordinates.device),
            residue_type=encoder_residue_type,
            mask=padding_mask,
            can_be_encoded=can_be_encoded,
            attention_mask=encoder_attention_mask,
            token_type=(
                None
                if "token_type" not in static_features
                else static_features["token_type"].to(device=coordinates.device)
            ),
            token_index=(
                None
                if (
                    "within_index_group_res_idx" not in static_features or conditions.INDEX_GROUP not in static_features
                )
                else static_features["within_index_group_res_idx"].to(device=coordinates.device)
            ),
            residue_index=(
                None
                if "residue_pdb_idx" not in static_features
                else static_features["residue_pdb_idx"].to(device=coordinates.device)
            ),
            chain_breaks=(
                None
                if "chain_breaks_per_residue" not in static_features
                else static_features["chain_breaks_per_residue"].to(device=coordinates.device)
            ),
            chain_iid=(
                None
                if "chain_iid" not in static_features
                else static_features["chain_iid"].to(device=coordinates.device)
            ),
            atom37_element=_first_feature(
                static_features, coordinates.device, "atom37_element", "ground_truth_element"
            ),
            atom37_charge=_first_feature(static_features, coordinates.device, "atom37_charge", "charge"),
            incident_bond_type_counts=_first_feature(static_features, coordinates.device, "incident_bond_type_counts"),
            generator=generator,
            sample=sample_latent,
        )
        clean_state = {
            "bb_ca": torch.where(padding_mask.unsqueeze(-1), coordinates[:, :, 1].to(self.state_dtype), 0.0),
            "local_latents": output["z_latent"].to(self.state_dtype),
        }
        return RFProteinaCleanStateEncoding(
            clean_state=clean_state,
            mean=output["mean"],
            log_scale=output["log_scale"],
            encoding_mask=output["encoding_mask"],
        )

    def forward(
        self,
        representations: RFProteinaRepresentations,
        padding_mask: torch.Tensor,
        metadata: AttentionMetadata | None = None,
        buffers: PreallocatedBuffers | None = None,
        recycle_depth: int = 1,
        pair_in_buffers: bool = False,
        masks: TrunkMasks | None = None,
        emit_masks: dict[str, torch.Tensor] | None = None,
        *,
        compute_insertion_logits: bool = True,
    ) -> dict[str, dict[str, torch.Tensor]]:
        """Run one velocity-network evaluation.

        The sampler calls this once per step. It is public so a harness can
        compare a single denoiser evaluation without driving a whole rollout.

        Args:
            representations: Trunk inputs, ``single`` ``[B, N, token_dim]``,
                ``pair`` ``[B, N, N, pair_dim]``, and ``condition``
                ``[B, N, condition_dim]``.
            padding_mask: ``[B, N]`` mask of real tokens.
            pair_in_buffers: The pair is the trunk's first initial-pair buffer, and both buffers already hold it;
                see ``LocalLatentsTransformer.initial_pair_buffers``.
            masks: The trunk's ``prepare_masks`` of ``padding_mask``, which a rollout builds once.
            compute_insertion_logits: Whether to evaluate the ``[B, N, N]`` insertion head when enabled.
                Ignored when caller-supplied ``heads`` replace the built-in readouts.

        Returns:
            Per-modality velocities, ``bb_ca.v`` ``[B, N, 3]`` and
            ``local_latents.v`` ``[B, N, latent_dim]``, plus
            ``insertion.logits`` ``[B, N, N]`` when the trunk has an insertion
            head and ``compute_insertion_logits`` is true.
        """
        condition = representations.condition
        if condition.ndim == 3 and recycle_depth <= 1 and self.config.representation.recycle_feature is not None:
            # A lone pass uses the same captured condition transitions as longer runs of this checkpoint.
            condition = condition.unsqueeze(0)
        return self.velocity_model(
            representations.single,
            representations.pair,
            condition,
            padding_mask,
            metadata=metadata,
            buffers=buffers,
            recycle_depth=recycle_depth,
            pair_in_buffers=pair_in_buffers,
            masks=masks,
            emit_masks=emit_masks,
            compute_insertion_logits=compute_insertion_logits,
        )

    def _make_predict_fn(
        self,
        *,
        static_features: Mapping[str, torch.Tensor],
        padding_mask: torch.Tensor,
        emit_masks: dict[str, torch.Tensor],
    ) -> RFProteinaPredictFn:
        """Bind static representations and velocity evaluation for integration.

        ``emit_masks`` are the masks the sampler integrates with, which the readout receives as given.
        """
        return partial(self._predict, _PredictionBatch(static_features, padding_mask, emit_masks))

    def _predict(
        self,
        batch: _PredictionBatch,
        state: RFProteinaState,
        times: dict[str, torch.Tensor],
        self_conditioning: RFProteinaState,
        self_conditioning_active: bool,
        recycle_depth: int,
        *,
        compute_insertion_logits: bool = True,
    ) -> RFProteinaPrediction:
        """Evaluate a single step, preparing static tracks on first use."""
        padding_mask = batch.padding_mask
        if batch.masks is None:
            batch.masks = self.velocity_model.prepare_masks(padding_mask)
        if batch.parts is None:
            batch.parts = self.representation_builder.prepare(batch.features, padding_mask)
            batch.builder_id = id(self.representation_builder)
            batch.weights_generation = self._current_representation_weights_generation()
            batch.weights_state = self._representation_weight_state()
        # The builder writes directly to the trunk's captured inputs when the dtypes match.
        pair_out = None
        if self.representation_builder.output_dtype == self.representation_builder.pair_adaln_dtype:
            pair_out = self.velocity_model.initial_pair_buffers(*padding_mask.shape, padding_mask.device)
        representations = self.representation_builder(
            static_features=batch.features,
            state=state,
            times=times,
            self_conditioning=self_conditioning,
            self_conditioning_active=self_conditioning_active,
            padding_mask=padding_mask,
            parts=batch.parts,
            recycle_depth=recycle_depth,
            pair_out=pair_out,
        )
        return self(
            representations,
            padding_mask,
            recycle_depth=recycle_depth,
            pair_in_buffers=pair_out is not None,
            masks=batch.masks,
            emit_masks=batch.emit_masks,
            compute_insertion_logits=compute_insertion_logits,
        )

    def _step_batch(self, batch: Mapping[str, torch.Tensor]) -> _PredictionBatch:
        """Keep two versioned batches warm. Inference tensors have no version counter."""
        cache = self._predict_step_cache
        key = None
        weights_state = self._representation_weight_state()
        if weights_state is not None and not any(value.is_inference() for value in batch.values()):
            key = frozenset((name, id(value), value._version) for name, value in batch.items())
            if key in cache:
                cached = cache[key]
                if cached.parts is None or (
                    cached.weights_generation == self._current_representation_weights_generation()
                    and cached.weights_state is not None
                    and cached.weights_state == weights_state
                ):
                    cache.move_to_end(key)
                    return cached
                del cache[key]

        padding_mask = batch["padding_mask"].bool()
        rollout_mask = _resolve_rollout_mask(batch, padding_mask)
        can_be_encoded, _ = _resolve_runtime_masks(batch, padding_mask, None, None, self.decoder.num_residue_types)
        # Snapshot the mapping, not the tensors. This pins their identities even if the caller reuses its dict.
        prepared = _PredictionBatch(dict(batch), padding_mask, {"bb_ca": rollout_mask, "local_latents": can_be_encoded})
        if key is not None:
            cache[key] = prepared
            if len(cache) > 2:
                cache.popitem(last=False)
        return prepared

    def _validate_prepared_batch(self, prepared: RFProteinaPreparedBatch) -> RFProteinaPreparedBatch:
        device = self.device
        if not _same_device(prepared.padding_mask.device, device):
            raise ValueError(
                f"RFProteinaPreparedBatch is on {prepared.padding_mask.device}, expected model device {device}"
            )
        if prepared.parts is not None:
            if prepared.parts.valid.dtype != self.representation_builder.projection_dtype:
                raise ValueError(
                    f"RFProteinaPreparedBatch has dtype {prepared.parts.valid.dtype}, "
                    f"expected representation projection dtype {self.representation_builder.projection_dtype}"
                )
            if prepared.builder_id is not None and prepared.builder_id != id(self.representation_builder):
                raise ValueError(
                    "RFProteinaPreparedBatch was prepared for a different model; call prepare_step_batch() again"
                )
            if (
                prepared.weights_generation is not None
                and prepared.weights_generation != self._current_representation_weights_generation()
            ):
                raise ValueError(
                    "RFProteinaPreparedBatch predates a representation_builder weight or device/dtype change; "
                    "call prepare_step_batch() again"
                )
            current_state = self._representation_weight_state()
            if current_state is None or prepared.weights_state != current_state:
                raise ValueError(
                    "RFProteinaPreparedBatch predates a representation_builder parameter update or lacks "
                    "versioned parameter state; call prepare_step_batch() again"
                )
        return prepared

    @torch.no_grad()
    def prepare_step_batch(self, batch: Mapping[str, torch.Tensor]) -> RFProteinaPreparedBatch:
        """Precompute static single/pair tracks and trunk masks for reuse across steps.

        Use this before a trajectory executed under ``torch.inference_mode()``, where
        inference tensors lack version counters and would otherwise bypass
        :meth:`predict_step`'s implicit LRU cache on every step. Treat the tensors
        in ``batch`` as read-only while reusing the returned object.

        Args:
            batch: Tensor-only features on the model device, including ``padding_mask`` ``[B, N]``.

        Returns:
            A reusable :class:`RFProteinaPreparedBatch` accepted by :meth:`predict_step`
            and :meth:`partial_simulation`.
        """
        for name, value in batch.items():
            if not torch.is_tensor(value):
                raise TypeError(f"batch[{name!r}] must be a torch.Tensor, got {type(value).__name__}")
        weights_state = self._representation_weight_state()
        if weights_state is None:
            raise RuntimeError(
                "prepare_step_batch() requires versioned representation_builder parameters; "
                "construct RFProteina outside torch.inference_mode()"
            )
        conditions.validate_conditions(batch)
        if not _same_device(batch["padding_mask"].device, self.device):
            raise ValueError(
                f"batch['padding_mask'] is on {batch['padding_mask'].device}, expected model device {self.device}"
            )
        # Materialize normal tensors even when called inside torch.inference_mode() so the
        # prepared batch remains safe if later replayed or cloned under torch.no_grad().
        with torch.inference_mode(False), torch.no_grad():
            features = {name: (value.clone() if value.is_inference() else value) for name, value in batch.items()}
            padding_mask = features["padding_mask"].to(torch.bool)
            rollout_mask = _resolve_rollout_mask(features, padding_mask)
            can_be_encoded, coordinate_condition_mask = _resolve_runtime_masks(
                features, padding_mask, None, None, self.decoder.num_residue_types
            )
            with torch.autocast(device_type=padding_mask.device.type, enabled=False):
                masks = self.velocity_model.prepare_masks(padding_mask)
                parts = self.representation_builder.prepare(features, padding_mask)
        return RFProteinaPreparedBatch(
            features=features,
            padding_mask=padding_mask,
            emit_masks={"bb_ca": rollout_mask, "local_latents": can_be_encoded},
            parts=parts,
            masks=masks,
            coordinate_condition_mask=coordinate_condition_mask,
            builder_id=id(self.representation_builder),
            weights_generation=self._current_representation_weights_generation(),
            weights_state=weights_state,
        )

    @torch.no_grad()
    def predict_step(
        self,
        batch: Mapping[str, torch.Tensor] | RFProteinaPreparedBatch,
        x: RFProteinaState,
        t: Mapping[str, torch.Tensor],
        *,
        self_conditioning: RFProteinaState | None = None,
        recycle_depth: int = 1,
        context: SamplingContext | None = None,
        seed: int | None = None,
        compute_insertion_logits: bool = True,
    ) -> RFProteinaPrediction:
        """Evaluate the denoiser without integrating or mutating the caller's state.

        Passing a :class:`RFProteinaPreparedBatch` from :meth:`prepare_step_batch` reuses
        precomputed static tracks across calls, including inside ``torch.inference_mode()``.
        For a raw tensor mapping, reuse the same tensors across calls to cache static tracks
        for up to two batches; replacement or a versioned in-place edit causes a miss, and
        inference tensors bypass that implicit cache. Device or dtype transfers and
        :meth:`reset_graphs` release cached tensors.

        Args:
            batch: Tensor-only features on the model device (including ``padding_mask`` ``[B, N]``),
                or a prebuilt :class:`RFProteinaPreparedBatch` from :meth:`prepare_step_batch`.
                Use :meth:`prepare_batch` once for a workflow batch with metadata.
            x: Noisy ``bb_ca`` ``[B, N, 3]`` in nm and ``local_latents`` ``[B, N, latent_dim]``.
            t: Scalar or ``[B]`` flow time for each modality.
            self_conditioning: Previous clean state in the same layout as ``x``, when available.
            recycle_depth: Trunk depth for this evaluation, as in :meth:`partial_simulation`.
            context: Caller-owned random stream. Takes precedence over ``seed``.
            seed: Seed for an isolated stream when ``context`` is absent.
            compute_insertion_logits: Whether to evaluate the ``[B, N, N]`` insertion head when enabled.
                Ignored when caller-supplied ``heads`` replace the built-in readouts.

        Returns:
            Per-modality velocities under ``"v"`` and optional readout logits.
        """
        if recycle_depth < 0:
            raise ValueError(f"recycle_depth must be non-negative, got {recycle_depth}")
        if isinstance(batch, RFProteinaPreparedBatch):
            prepared = self._validate_prepared_batch(batch)
            padding_mask = prepared.padding_mask
        else:
            for name, value in batch.items():
                if not torch.is_tensor(value):
                    raise TypeError(f"batch[{name!r}] must be a torch.Tensor, got {type(value).__name__}")
            conditions.validate_conditions(batch)
            padding_mask = batch["padding_mask"]
            prepared = None
        batch_size = padding_mask.shape[0]
        device = padding_mask.device
        state = self._step_state(x, "x", device)
        times: dict[str, torch.Tensor] = {}
        for mode in PRODUCT_SPACE_MODALITIES:
            if mode not in t:
                raise ValueError(f"t must provide modality {mode!r}")
            time = t[mode].to(device=device, dtype=self.state_dtype)
            if time.ndim == 0:
                time = time.expand(batch_size)
            elif time.shape != (batch_size,):
                raise ValueError(f"t[{mode!r}] must have shape ({batch_size},), got {tuple(time.shape)}")
            times[mode] = time
        clean: RFProteinaState = {}
        if self_conditioning is not None:
            clean = self._step_state(self_conditioning, "self_conditioning", device)
        elif self.config.representation.input_schema == "legacy_self_conditioned":
            clean = {mode: torch.zeros_like(value) for mode, value in state.items()}
        with (
            torch.autocast(device_type=device.type, enabled=False),
            SamplingContext.resolve(device, context=context, seed=seed),
        ):
            step_batch = prepared if prepared is not None else self._step_batch(batch)
            return self._predict(
                step_batch,
                state,
                times,
                clean,
                self_conditioning is not None,
                recycle_depth,
                compute_insertion_logits=compute_insertion_logits,
            )

    def _step_state(self, state: Mapping[str, torch.Tensor], name: str, device: torch.device) -> RFProteinaState:
        for mode in PRODUCT_SPACE_MODALITIES:
            if mode not in state:
                raise ValueError(f"{name} must provide modality {mode!r}")
        return {mode: state[mode].to(device=device, dtype=self.state_dtype) for mode in PRODUCT_SPACE_MODALITIES}

    @torch.no_grad()
    def partial_simulation(
        self,
        batch: Mapping[str, torch.Tensor] | RFProteinaPreparedBatch,
        x: RFProteinaState,
        *,
        start_step: int = 0,
        end_step: int | None = None,
        initial_clean: RFProteinaState | None = None,
        carry_self_condition: bool = True,
        ts: Mapping[str, torch.Tensor],
        gt: Mapping[str, torch.Tensor],
        recycle_depths: Sequence[int],
        context: SamplingContext | None = None,
        seed: int | None = None,
        target_backbone: torch.Tensor | None = None,
        save_trajectory_every: int = 0,
    ) -> RFProteinaSimulationOutput:
        """Advance tensor state over absolute schedule intervals ``[start_step, end_step)``.

        The caller owns branching, scoring, selection, stopping, and persistence.
        Inputs are not modified. Reuse ``context`` across intervals to continue
        the same random stream; pass the previous ``clean_prediction`` to carry
        self-conditioning. Set ``carry_self_condition=False`` to restart it.

        Args:
            batch: Model inputs (including boolean ``padding_mask`` ``[B, N]``) or a
                prebuilt :class:`RFProteinaPreparedBatch` from :meth:`prepare_step_batch`.
                Conditioning tokens remain visible to the trunk.
            x: ``bb_ca`` ``[B, N, 3]`` in nanometres and ``local_latents``
                ``[B, N, latent_dim]`` at ``start_step``.
            start_step: Inclusive index into the full schedule.
            end_step: Exclusive index into the full schedule.
            initial_clean: Previous clean prediction, required when resuming
                with self-conditioning.
            carry_self_condition: Continue self-conditioning across the boundary.
            ts: Full per-modality time grids, with one more value than steps.
            gt: Per-modality noise rates, one per interval.
            recycle_depths: Explicit depths for every interval of the full schedule.
            context: Caller-owned random stream; takes precedence over ``seed``.
            seed: Seed for an independent stream when ``context`` is absent.
            target_backbone: Fixed clean backbone for inverse folding, in nm.
            save_trajectory_every: Snapshot interval, or zero to disable.

        Returns:
            State and clean prediction at the interval end, logits, and snapshots.
        """
        if isinstance(batch, RFProteinaPreparedBatch):
            prepared = self._validate_prepared_batch(batch)
            features = prepared.features
            rollout_mask = prepared.emit_masks["bb_ca"]
            can_be_encoded = prepared.emit_masks["local_latents"]
            coordinate_condition_mask = prepared.coordinate_condition_mask
            predict: RFProteinaPredictFn = partial(self._predict, prepared)
        else:
            conditions.validate_conditions(batch)
            features = batch
            padding_mask = batch["padding_mask"].to(torch.bool)
            rollout_mask = _resolve_rollout_mask(batch, padding_mask)
            can_be_encoded, coordinate_condition_mask = _resolve_runtime_masks(
                batch, padding_mask, None, None, self.decoder.num_residue_types
            )
            predict = self._make_predict_fn(
                static_features=batch,
                padding_mask=padding_mask,
                emit_masks={"bb_ca": rollout_mask, "local_latents": can_be_encoded},
            )
        return self.simulator.partial_simulation(
            predict=predict,
            padding_mask=rollout_mask,
            dtype=self.state_dtype,
            start_step=start_step,
            end_step=end_step,
            initial_state=x,
            initial_clean=initial_clean,
            carry_self_condition=carry_self_condition,
            can_be_encoded=can_be_encoded,
            coordinate_condition_mask=coordinate_condition_mask,
            groups=extract_groups(features) if self.simulator.group_keys else None,
            schedules={mode: FlowMatchingSchedule(times=times, noise_rate=gt[mode]) for mode, times in ts.items()},
            recycle_depths=recycle_depths,
            target_backbone=target_backbone,
            save_trajectory_every=save_trajectory_every,
            context=context,
            seed=seed,
        )

    @torch.no_grad()
    def decode(
        self,
        state: RFProteinaState,
        padding_mask: torch.Tensor,
        token_type: torch.Tensor | None = None,
        can_be_encoded: torch.Tensor | None = None,
        conditional_residue_type: torch.Tensor | None = None,
        conditional_residue_mask: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> RFProteinaDecodedOutput:
        """Return numerical decoder predictions in the original token layout.

        State holds ``bb_ca`` [B, N, 3] in nm and ``local_latents``
        [B, N, latent_dim]. Masks and residue conditions have shape [B, N].
        Sequence conditions are network inputs, not output overrides.
        Coordinates are [B, N, 37, 3] in nm; sequence and optional atom-presence
        logits are returned without atom selection or coordinate restoration.
        Undecoded tokens have zero coordinates, residue ID -1 and presence -inf.
        When ``attention_mask`` is supplied, decoder attention runs over
        ``attention_mask`` while outputs are emitted on ``can_be_encoded & attention_mask``.
        """
        padding_mask = padding_mask.to(device=state["bb_ca"].device, dtype=torch.bool)
        explicit_emit = can_be_encoded is not None
        if can_be_encoded is None:
            can_be_encoded = padding_mask
        else:
            can_be_encoded = _normalize_token_mask("can_be_encoded", can_be_encoded, padding_mask)
        if token_type is not None:
            can_be_encoded = _drop_undecodable_tokens(
                can_be_encoded, token_type, padding_mask, self.decoder.num_residue_types
            )
            token_type = token_type.to(device=padding_mask.device)
        if attention_mask is not None:
            decoder_mask = _normalize_token_mask("attention_mask", attention_mask, padding_mask)
            can_be_encoded = can_be_encoded & decoder_mask
            if self.config.decoder.input_schema != "unified":
                decoder_mask = can_be_encoded
        elif not explicit_emit and self.config.decoder.input_schema == "unified":
            decoder_mask = padding_mask
        else:
            decoder_mask = can_be_encoded
        if (conditional_residue_type is None) != (conditional_residue_mask is None):
            raise ValueError("conditional_residue_type and conditional_residue_mask must be supplied together")
        if conditional_residue_type is not None:
            assert conditional_residue_mask is not None
            if (
                conditional_residue_type.shape != padding_mask.shape
                or conditional_residue_mask.shape != padding_mask.shape
            ):
                raise ValueError("conditional residue tensors must have the same shape as padding_mask")
            conditional_residue_type = conditional_residue_type.to(device=padding_mask.device)
            conditional_residue_mask = (
                conditional_residue_mask.to(device=padding_mask.device, dtype=torch.bool) & decoder_mask
            )
        # Legacy checkpoints previously compacted emitted tokens before decoding; cumulative
        # 1-based positions preserve those compacted sequence separations in one batched call.
        token_index = (
            can_be_encoded.to(torch.long).cumsum(dim=-1) if self.config.decoder.input_schema != "unified" else None
        )
        decoded = self.decoder(
            backbone_ca=state["bb_ca"],
            local_latents=state["local_latents"],
            mask=decoder_mask,
            token_index=token_index,
            token_type=token_type,
            conditional_residue_type=conditional_residue_type,
            conditional_residue_mask=conditional_residue_mask,
            emit_mask=can_be_encoded,
        )
        if "atom_presence_logits" in decoded:
            decoded["atom_presence_logits"] = decoded["atom_presence_logits"].masked_fill(
                ~can_be_encoded.unsqueeze(-1), -torch.inf
            )
        decoded["coords"] = decoded["coords"].masked_fill(~can_be_encoded[..., None, None], 0)
        decoded["sequence_logits"] = decoded["sequence_logits"].masked_fill(~can_be_encoded.unsqueeze(-1), 0)
        decoded["residue_type"] = decoded["residue_type"].masked_fill(~can_be_encoded, -1)
        return decoded

    @property
    def sampler(self) -> SamplerSpec:
        """Sampler schedule and recycle preset used when running directly under workflows/programs."""
        if self._sampler is None:
            self._sampler = SamplerSpec()
        return self._sampler

    @sampler.setter
    def sampler(self, value: SamplerSpec) -> None:
        self._sampler = value
        self._schedule = None

    @property
    def device(self) -> torch.device:
        """Device holding this model's parameters."""
        return next(self.parameters()).device

    @classmethod
    @clamped_torch_threads()
    def from_bundle(
        cls,
        bundle_path: str | Path | None = None,
        *,
        sampler: SamplerSpec | None = None,
        device: torch.device | str | None = None,
        attention_backend: str | None = None,
        enable_fp8: bool = False,
        lora_alpha: float | None = RELEASED_LORA_ALPHA,
        cuda_graphs: bool = True,
        max_graphs: int = 2,
        max_tokens: int | None = None,
        path_length_cutoff: int | None = None,
    ) -> RFProteina:
        """Construct an :class:`RFProteina` model from an exported bundle (``config.json`` + ``model.safetensors``).

        Set ``enable_fp8=True`` to allow FP8 operands for supported TriMul and PairTransition contractions
        in the trunk (Hopper SM90, Blackwell SM100/SM103/SM120, and Rubin SM107).
        """
        resolved = bundle_path or os.getenv(_DEFAULT_BUNDLE_ENV)
        if not resolved:
            raise ValueError(f"bundle_path or {_DEFAULT_BUNDLE_ENV} must be set to load an RFProteína bundle")
        directory = _resolve_bundle_directory(resolved)
        cfg_file = directory / "config.json"
        weights_file = directory / "model.safetensors"
        if not cfg_file.is_file() or not weights_file.is_file():
            raise FileNotFoundError(
                f"{directory} is not an RFProteína bundle: expected config.json and model.safetensors"
            )
        payload = json.loads(cfg_file.read_text())
        if payload.get("model_type") != _BUNDLE_MODEL_TYPE or payload.get("format_version") != _BUNDLE_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported RFProteína bundle {payload.get('model_type')!r} v{payload.get('format_version')!r}"
            )
        bundle_cfg = payload["config"]
        spec = sampler or SamplerSpec()
        sim_cfg = simulation_config_from_sampler(spec, bundle_cfg.get("product_flowmatcher"))
        target_device = _resolve_target_device(device)
        from bionemo_ir.hubs.local import host_allows_checkpoint_mmap

        if host_allows_checkpoint_mmap():
            raw = load_file(weights_file)
        else:
            raw = load_safetensors_bytes(weights_file.read_bytes())
        flow_state = {k: v for k, v in raw.items() if k.startswith("nn.")}
        ae_state = {k.removeprefix("autoencoder."): v for k, v in raw.items() if k.startswith("autoencoder.")}
        if not flow_state or not ae_state:
            raise ValueError(f"{weights_file} must hold both 'nn.*' and 'autoencoder.*' tensors")

        model = cls.from_reference_state_dicts(
            flow_state,
            ae_state,
            simulation_config=sim_cfg,
            device=target_device,
            attention_backend=attention_backend,
            enable_fp8=enable_fp8,
            lora_alpha=lora_alpha,
            reference_config=bundle_cfg.get("nn"),
        )
        cutoffs = bundle_cfg.get("path_length_search_cutoffs") or [64]
        model.sampler = spec
        model.path_length_cutoff = int(cutoffs[0]) if path_length_cutoff is None else path_length_cutoff
        return model._finalize_inference(
            target_device, cuda_graphs=cuda_graphs, max_graphs=max_graphs, max_tokens=max_tokens
        )

    def _finalize_inference(
        self,
        device: torch.device,
        *,
        cuda_graphs: bool,
        max_graphs: int,
        max_tokens: int | None,
    ) -> RFProteina:
        ctx = torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()
        with ctx:
            model = self.to(device)
            model.eval()
            if cuda_graphs and device.type == "cuda":
                model.configure_graphs(capacity=max_graphs, verify_capture=False, max_tokens=max_tokens)
        return model

    @classmethod
    @clamped_torch_threads()
    def from_checkpoints(
        cls,
        checkpoint_path: str | Path | None = None,
        autoencoder_checkpoint_path: str | Path | None = None,
        *,
        sampler: SamplerSpec | None = None,
        device: torch.device | str | None = None,
        attention_backend: str | None = None,
        enable_fp8: bool = False,
        lora_alpha: float | None = _UNSET_LORA_ALPHA,
        use_rslora: bool | None = None,
        cuda_graphs: bool = True,
        max_graphs: int = 2,
        max_tokens: int | None = None,
        path_length_cutoff: int | None = 64,
        noise_align_chirality: bool | None = None,
        noise_align_chirality_translate: bool | None = None,
        reference_by_mode: Mapping[str, Mapping[str, Any]] | None = None,
        reference_config: Mapping[str, Any] | None = None,
        use_checkpoint_config: bool = False,
        permutation_stream: Literal["context", "separate"] = "context",
    ) -> RFProteina:
        """Construct an :class:`RFProteina` model from native LDM and autoencoder checkpoints.

        Derives trunk, representation, and decoder architectures from the checkpoint tensors,
        folding PEFT LoRA adapters when ``lora_alpha`` is set. The autoencoder encoder stays
        unloaded until :meth:`encode` is called.

        Args:
            checkpoint_path: Path to the released score-network checkpoint, or ``None`` to use
                the configured default path.
            autoencoder_checkpoint_path: Path to the released autoencoder checkpoint, or ``None``
                to use the configured default path.
            sampler: Sampler schedule and step configuration; defaults to :class:`SamplerSpec`.
            device: Target device for the model.
            attention_backend: Optional pairwise attention backend override.
            enable_fp8: Allow FP8 operands for supported TriMul and PairTransition contractions in the trunk
                (Hopper SM90, Blackwell SM100/SM103/SM120, and Rubin SM107).
            lora_alpha: Adapter scaling factor used to merge PEFT LoRA tensors. ``None`` refuses
                unmerged adapters. When omitted, ``use_checkpoint_config`` applies the recorded scale and
                otherwise the released one; an explicit value always wins.
            use_rslora: Override rank-stabilised scaling. By default use the recorded setting
                with the checkpoint's scale, otherwise use standard scaling.
            cuda_graphs: Whether to capture CUDA graphs when ``device`` is CUDA.
            max_graphs: Maximum number of captured graph buckets.
            max_tokens: Longest sequence length eligible for CUDA graph capture.
            path_length_cutoff: Maximum bond-path distance kept in static features.
            noise_align_chirality: Whether chirality vectors rotate onto the noisy frame. Defaults
                to ``True`` for vocab-147 checkpoints and ``False`` otherwise when ``reference_config``
                is not supplied.
            noise_align_chirality_translate: Whether chirality vectors also translate to the noisy
                frame. Defaults to ``False`` when ``reference_config`` is not supplied.
            reference_by_mode: Optional per-modality reference-distribution settings (keys
                ``"bb_ca"`` and ``"local_latents"``) passed to :func:`simulation_config_from_sampler`.
            reference_config: Optional training network settings (e.g. ``cfg_exp["nn"]``) used to
                check feature semantics and determine chirality alignment; cannot be combined with
                explicit ``noise_align_chirality`` or ``noise_align_chirality_translate``.
            use_checkpoint_config: Take what the flow checkpoint recorded about its own training instead of
                assuming it: the adapter's ``lora_alpha`` and rank scaling (``lora``), the reference-noise laws
                (``product_flowmatcher``) and the network settings (``nn``). Each applies only where the caller
                passed nothing for it, and a checkpoint that records none leaves the arguments as they are.
            permutation_stream: In training mode, ``context`` draws coordinate-group permutations from the rollout
                stream; ``separate`` gives them a stream seeded with the rollout's seed. Evaluation uses canonical
                labels without drawing permutations (see :attr:`permutation_stream`).
        """
        if permutation_stream not in ("context", "separate"):
            raise ValueError(f"permutation_stream must be 'context' or 'separate', got {permutation_stream!r}")
        if reference_config is not None and (
            noise_align_chirality is not None or noise_align_chirality_translate is not None
        ):
            raise ValueError("pass either reference_config or explicit noise_align_chirality* overrides, not both")
        resolved_checkpoint = resolve_rfproteina_checkpoint(checkpoint_path)
        resolved_autoencoder = resolve_rfproteina_autoencoder_checkpoint(autoencoder_checkpoint_path)
        if resolved_checkpoint is None:
            raise ValueError("RFProteína checkpoint path is required")
        if resolved_autoencoder is None:
            raise ValueError("RFProteína autoencoder checkpoint path is required")

        if use_checkpoint_config:
            recorded = read_rfproteina_checkpoint(resolved_checkpoint)
            flow = recorded.state
            if lora_alpha is not None:
                # An explicit scale replaces missing metadata, but the adapter type still needs validation.
                lora = rfproteina_lora_options(
                    recorded.config,
                    str(resolved_checkpoint),
                    alpha_override=None if lora_alpha is _UNSET_LORA_ALPHA else lora_alpha,
                )
                if lora is not None and lora_alpha is _UNSET_LORA_ALPHA:
                    lora_alpha = lora["lora_alpha"]
                    if use_rslora is None:
                        use_rslora = lora["use_rslora"]
            if reference_by_mode is None:
                reference_by_mode = rfproteina_reference_laws(recorded.config) or None
            nn_config = recorded.config.get("nn")
            if reference_config is None and isinstance(nn_config, Mapping):
                reference_config = dict(nn_config)
                if noise_align_chirality is not None:
                    reference_config["noise_align_chirality"] = noise_align_chirality
                if noise_align_chirality_translate is not None:
                    reference_config["noise_align_chirality_translate"] = noise_align_chirality_translate
        else:
            flow = load_rfproteina_checkpoint_state(resolved_checkpoint)
        if lora_alpha is _UNSET_LORA_ALPHA:
            lora_alpha = RELEASED_LORA_ALPHA
        if lora_alpha is not None:
            flow = merge_rfproteina_lora(flow, lora_alpha=lora_alpha, use_rslora=bool(use_rslora))
        autoencoder = load_rfproteina_checkpoint_state(resolved_autoencoder)

        target_device = _resolve_target_device(device)
        if attention_backend is not None:
            pair_backend = attention_backend
        elif target_device.type == "cuda":
            pair_backend = auto_select_pairwise_attention_backend(torch.bfloat16)
        else:
            pair_backend = "SDPA"

        spec = sampler or SamplerSpec()
        cfg = cls._config_from_state_dicts(
            flow,
            autoencoder,
            simulation_config=simulation_config_from_sampler(spec, reference_by_mode),
            pair_backend=pair_backend,
            enable_fp8=enable_fp8,
            noise_align_chirality=noise_align_chirality,
            noise_align_chirality_translate=noise_align_chirality_translate,
            reference_config=reference_config,
            include_encoder=False,
        )
        if not cfg.trunk.use_sequence_readout and spec.condition_decoder_on_sequence_prediction:
            spec = spec.model_copy(update={"condition_decoder_on_sequence_prediction": False})

        model = cls(
            config=cfg,
            include_load_weights=False,
            autoencoder_checkpoint_path=resolved_autoencoder,
            sampler=spec,
            path_length_cutoff=path_length_cutoff,
        )
        model.load_weights(flow, lora_alpha=None)
        del flow
        model.load_decoder_weights(autoencoder)
        del autoencoder
        model.permutation_stream = permutation_stream
        return model._finalize_inference(
            target_device, cuda_graphs=cuda_graphs, max_graphs=max_graphs, max_tokens=max_tokens
        )

    @staticmethod
    def _target_backbone(
        features: Mapping[str, torch.Tensor],
        rollout_mask: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Extract the masked target backbone ``[B, N, 3]`` in nm for inverse folding."""
        coords_nm = features.get("coords_nm")
        if coords_nm is None:
            raise ValueError("inverse_folding requires input coordinates ('coords' or 'coords_nm') in batch")
        backbone = coords_nm[:, :, 1].to(device=rollout_mask.device, dtype=dtype)
        # Expanded batch-1 inputs share row 0; only scan every row when rows are distinct.
        check_bb = backbone[:1] if backbone.stride(0) == 0 else backbone
        check_mask = rollout_mask[:1] if rollout_mask.stride(0) == 0 else rollout_mask
        if check_bb.shape[0] != check_mask.shape[0]:
            check_bb, check_mask = backbone, rollout_mask
        finite = torch.isfinite(check_bb).all(dim=-1)
        if not bool((finite | ~check_mask).all()):
            raise ValueError("inverse_folding requires finite backbone coordinates on every generated token")
        return torch.where(rollout_mask.unsqueeze(-1), backbone, torch.zeros_like(backbone))

    @torch.no_grad()
    def prepare_batch(self, batch: Mapping[str, Any], *, batch_size: int | None = None) -> dict[str, torch.Tensor]:
        """Prepare a workflow batch for the tensor-only numerical APIs.

        Args:
            batch: Flat features or a workflow mapping with a ``features`` entry. Conditions
                must already be tensors. Other non-tensor metadata stays with the caller.
            batch_size: Optional number of rows to expand a single input to.

        Returns:
            Features and derived masks on the model device. Reuse this mapping across
            :meth:`predict_step` calls. Prepare it again if the source features change.
        """
        return self._prepare_batch(batch, batch_size=batch_size)

    def _prepare_batch(
        self,
        batch: Mapping[str, Any],
        *,
        batch_size: int | None = None,
        keys: Iterable[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        raw = batch["features"] if "features" in batch else batch
        conditions.validate_conditions(raw)
        dev = self.device
        selected = raw.items() if keys is None else ((key, raw[key]) for key in keys if key in raw)
        features: dict[str, torch.Tensor] = {}
        for key, value in selected:
            if not torch.is_tensor(value):
                continue
            if value.ndim > 0 and value.shape[0] > 1 and value.stride(0) == 0:
                features[key] = value[:1].to(dev).expand(value.shape)
            else:
                features[key] = value.to(dev)
        if keys is None and "coords_nm" not in features and "coords" in features:
            features["coords_nm"] = features["coords"] / 10.0
        bb_mask, emit, _ = _compute_masks(features)
        if "token_type" in features:
            emit = _drop_undecodable_tokens(
                emit, features["token_type"], features["padding_mask"].to(torch.bool), self.decoder.num_residue_types
            )
        features.setdefault("can_be_encoded", emit)
        features.setdefault("ae_attention_mask", bb_mask)
        features.setdefault("flow_backbone_mask", bb_mask)
        if batch_size is not None:
            features = expand_batch_features(features, batch_size)
        # Fused CuTeDSL kernels require contiguous token masks; keep large >=3D pair/atom37 tensors zero-copy.
        for key, value in features.items():
            if value.ndim <= 2 and not value.is_contiguous():
                features[key] = value.contiguous()
        return features

    def plan_steps(self) -> int:
        """Return the denoising steps of a full workflow rollout."""
        return self.sampler.nsteps

    def schedule(self) -> tuple[Schedule, tuple[int, ...]]:
        """Return ``(Schedule, recycle_depths)`` for the model's sampler specification.

        A run integrates one schedule, so it is built on first use and kept until :attr:`sampler` is replaced.
        """
        if self._schedule is None:
            spec = self.sampler
            self._schedule = (build_schedule(spec), recycle_depths(spec, spec.nsteps))
        return self._schedule

    @torch.no_grad()
    def encode_state(
        self,
        batch: Mapping[str, Any],
        generator: torch.Generator | None = None,
        rows: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Encode an input feature batch into a clean product-space state.

        ``rows`` encodes the input once per row in one draw, which a service that runs its replicates in one batch
        needs: each row then holds its own sampled latent, where copying one encoding would hold the same in all.
        """
        features = self.prepare_batch(batch, batch_size=rows)
        dev = self.device
        dev_gen = _device_generator(generator, dev)
        with torch.autocast(device_type=dev.type, enabled=False):
            return dict(self.encode(features, generator=dev_gen).clean_state)

    @torch.no_grad()
    def sample_reference(
        self,
        batch: Mapping[str, Any],
        generator: torch.Generator | None = None,
        rows: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Sample an initial noisy product-space state, optionally across ``rows`` batched members."""
        features = self.prepare_batch(batch, batch_size=rows)
        bb_mask, emit, coord_cond = _compute_masks(features)
        fm = self.simulator.flow_matcher
        groups = extract_groups(features) if fm.group_keys else None
        dev_gen = _device_generator(generator, self.device)
        # sample_noise places the draw itself from the padding mask's device.
        state = fm.sample_noise(
            features["padding_mask"].to(torch.bool),
            dtype=self.state_dtype,
            generator=dev_gen,
            coordinate_condition_mask=coord_cond,
            groups=groups,
            emit_masks={"bb_ca": bb_mask, "local_latents": emit},
        )
        if self.sampler.inverse_folding:
            target_bb = self._target_backbone(features, bb_mask, self.state_dtype)
            t0 = self.schedule()[0].times["bb_ca"][0].to(device=self.device, dtype=self.state_dtype)
            state["bb_ca"] = fm.sample_noised_backbone(
                target_bb,
                t0.expand(bb_mask.shape[0]),
                bb_mask,
                generator=dev_gen,
                coordinate_condition_mask=coord_cond,
                groups=groups,
            )
        return state

    @torch.no_grad()
    def corrupt(
        self,
        batch: Mapping[str, Any],
        clean: Mapping[str, torch.Tensor],
        step: int,
        schedule: tuple[Schedule, tuple[int, ...]] | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Corrupt ``clean`` state to the time ``schedule`` holds at ``step``."""
        sched, _ = schedule if schedule is not None else self.schedule()
        batch_size = int(clean["bb_ca"].shape[0])
        features = self.prepare_batch(batch, batch_size=batch_size)
        bb_mask, emit, coord_cond = _compute_masks(features)
        fm = self.simulator.flow_matcher
        groups = extract_groups(features) if fm.group_keys else None
        dev = self.device
        dev_gen = _device_generator(generator, dev)
        t_by_mode = start_times(sched, step)
        clean_dev = {mode: clean[mode].to(device=dev, dtype=self.state_dtype) for mode in PRODUCT_SPACE_MODALITIES}
        return fm.corrupt(
            clean_dev,
            t_by_mode,
            features["padding_mask"].to(torch.bool),
            dtype=self.state_dtype,
            generator=dev_gen,
            coordinate_condition_mask=coord_cond,
            groups=groups,
            emit_masks={"bb_ca": bb_mask, "local_latents": emit},
        )

    def _permutation_generator(self, rollout: torch.Generator | None, device: torch.device) -> torch.Generator | None:
        """Return the stream of the permutations of the run whose stream is ``rollout``, or ``None`` for its own.

        With ``permutation_stream == "separate"`` a run gets one generator seeded with the rollout's seed, kept for as long
        as the rollout stream lives, so its segments continue the same permutation stream.
        """
        if self.permutation_stream != "separate" or rollout is None:
            return None
        streams = self.__dict__.get("_permutation_streams")
        if streams is None:
            streams = self.__dict__["_permutation_streams"] = weakref.WeakKeyDictionary()
        stream = streams.get(rollout)
        if stream is None or not _same_device(stream.device, device):
            stream = torch.Generator(device=device)
            stream.manual_seed(rollout.initial_seed())
            streams[rollout] = stream
        return stream

    @torch.no_grad()
    def advance(
        self,
        batch: Mapping[str, Any],
        state: Mapping[str, torch.Tensor],
        segment: tuple[int, int],
        schedule: tuple[Schedule, tuple[int, ...]] | None = None,
        generator: torch.Generator | None = None,
        clean_prediction: Mapping[str, torch.Tensor] | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor] | None, Mapping[str, Any]]:
        """Advance ``state`` over ``segment`` using :meth:`partial_simulation`."""
        sched, depths = schedule if schedule is not None else self.schedule()
        batch_size = int(state["bb_ca"].shape[0])
        features = self.prepare_batch(batch, batch_size=batch_size)
        start, end = segment
        dev = self.device
        state_dev = self._step_state(state, "state", dev)
        carry = clean_prediction is not None and self.config.simulation.self_condition
        clean_dev = self._step_state(clean_prediction, "clean_prediction", dev) if carry else None
        dev_gen = _device_generator(generator, dev)
        ctx = None if dev_gen is None else SamplingContext(generator=dev_gen, seed=dev_gen.initial_seed())
        target_backbone = None
        if self.sampler.inverse_folding:
            target_backbone = self._target_backbone(features, features["flow_backbone_mask"], self.state_dtype)
        with (
            torch.autocast(device_type=dev.type, enabled=False),
            # The device generator may be recreated for each segment. The caller owns the stream identity.
            use_permutation_generator(self._permutation_generator(generator, dev)),
        ):
            output = self.partial_simulation(
                features,
                state_dev,
                start_step=start,
                end_step=end,
                initial_clean=clean_dev,
                carry_self_condition=carry,
                ts={mode: sched.times[mode].to(dev) for mode in MODALITIES},
                gt={mode: sched.noise_rate[mode].to(dev) for mode in MODALITIES},
                recycle_depths=depths,
                context=ctx,
                target_backbone=target_backbone,
            )
        extras = {
            "sequence_logits": (
                None if output.trunk_sequence_logits is None else output.trunk_sequence_logits.detach().cpu()
            ),
            "insertion_logits": None if output.insertion_logits is None else output.insertion_logits.detach().cpu(),
        }
        return output.state, output.clean_prediction, extras

    @torch.no_grad()
    def decode_batch(
        self, raw_features: Mapping[str, Any], state: Mapping[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Run :meth:`decode` on a feature mapping and normalize outputs onto CPU."""
        batch_size = int(state["bb_ca"].shape[0])
        features = self._prepare_batch(raw_features, batch_size=batch_size, keys=_DECODE_BATCH_KEYS)
        padding_mask = features["padding_mask"].to(torch.bool)
        ae_attention = _normalize_token_mask("ae_attention_mask", features["ae_attention_mask"], padding_mask)
        emit = _normalize_token_mask("can_be_encoded", features["can_be_encoded"], padding_mask) & ae_attention
        if "token_type" in features:
            emit = _drop_undecodable_tokens(emit, features["token_type"], padding_mask, self.decoder.num_residue_types)
        dev = self.device
        state_dev = {mode: state[mode].to(device=dev, dtype=self.state_dtype) for mode in PRODUCT_SPACE_MODALITIES}
        cond_seq = features.get(conditions.SEQUENCE)
        cond_mask = None if cond_seq is None else (cond_seq != _MASK_CLASS_INDEX) & ae_attention
        with torch.autocast(device_type=dev.type, enabled=False):
            decoded = self.decode(
                state_dev,
                features["padding_mask"],
                token_type=features.get("token_type"),
                can_be_encoded=emit,
                conditional_residue_type=cond_seq,
                conditional_residue_mask=cond_mask,
                attention_mask=ae_attention,
            )
        if "atom_presence_logits" not in decoded:
            raise RuntimeError("RFProteina.decode() must emit atom_presence_logits for design decoding")
        types = decoded["residue_type"]
        if decoded["sequence_logits"].shape[-1] == 20:
            types = torch.where(types >= 0, types + 1, types)
        return {
            "coors_nm": decoded["coords"].detach().cpu().float(),
            "emit_mask": emit.detach().cpu().bool(),
            "aatype_max": types.detach().cpu().long(),
            "atom_presence_logits": decoded["atom_presence_logits"].detach().cpu(),
        }

    def split_rows(self, decoded: Mapping[str, Any], prepared: Any = None) -> list[dict[str, Any]]:
        """Split a batched decoded payload into one owning payload dict per row."""
        del prepared
        if "_batched_rows" in decoded:
            return [dict(row) for row in decoded["_batched_rows"]]
        if "structure" in decoded:
            return [dict(decoded)]
        batch_size = leading_batch_size(decoded)
        return [
            {
                key: (
                    value[row : row + 1].clone()
                    if torch.is_tensor(value) and value.ndim > 0 and value.shape[0] == batch_size
                    else (value.clone() if torch.is_tensor(value) else value)
                )
                for key, value in decoded.items()
            }
            for row in range(batch_size)
        ]
