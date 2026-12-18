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
"""OpenDDE 2.0.0 model.

The residue-token trunk, input embedder, distance-constraint embedder, and
heads are protenix-v2's at OpenDDE's widths (:mod:`.config`), so the model
reuses :class:`Protenix`. After the trunk, the structural-token expander and
refiner turn the residue ``(s_inputs, s, z)`` into structural tokens, on which
the diffusion module runs (with the expander's attention bias); the distogram
and confidence heads stay on residue tokens (``pair_output_space="residue"``).
Its output is protenix's, plus OpenDDE's shape complementarity scores of every
sample on the residue tokens (``run_post_confidence_outputs_stage``).
"""

from __future__ import annotations

import gc
from collections.abc import Callable, Collection
from typing import Any

import torch

from bionemo_ir._torch.attention_backend import AttentionMetadata
from bionemo_ir._torch.graph_optimization.graph_policy import _release_unused_graphs
from bionemo_ir._torch.layers.normalization import replace_with_fused_layernorm
from bionemo_ir._torch.layers.token_padding import pad_trunk_tokens, unpad_trunk_tokens
from bionemo_ir._torch.layers.transformers.pairformer import PairformerModule
from bionemo_ir._torch.layers.triangle_nodes import set_trimul_token_padding
from bionemo_ir._torch.modules.opendde import (
    OpenDDEConfidenceSummary,
    OpenDDEStructuralTokenExpander,
    compute_shape_complementarity_fields,
    shape_comp_pred_outputs,
)
from bionemo_ir._torch.modules.protenix._common import DIFFUSION_CONSUMED_FEATURES
from bionemo_ir._torch.utils import ChunkPolicy
from bionemo_ir.configs import BaseConfig, TrunkPadSpec
from bionemo_ir.hubs import load_weights as load_weights_from_hubs
from bionemo_ir.models.protenix.convert import (
    convert_pairformer_stack_torch,
    drop_zero_update_nodes,
    zero_update_nodes,
)
from bionemo_ir.models.protenix.modeling import (
    Protenix,
    _configure_inference_precision,
    _truncate_zero_update_nodes,
)
from bionemo_ir.runtime.threading import clamped_torch_threads

from .config import MODEL_NAME, PRETRAINED_CONFIG_REGISTRY
from .convert import convert_structural_token_expander_torch

# Residue-level token features the structural branch gathers by parent (``opendde.py``
# ``expand_to_structural_tokens``); protenix drops them once ``relp`` is built.
_PARENT_GATHERED = ("asym_id", "residue_index", "entity_id", "sym_id")
# Per-structural-token replacements of residue-level features.
_STRUCTURAL_RENAMES = {
    "atom_to_token_idx": "atom_to_structural_token_idx",
    "atom_to_tokatom_idx": "atom_to_structural_tokatom_idx",
    "has_frame": "structural_has_frame",
    "frame_atom_index": "structural_frame_atom_index",
    "pae_rep_atom_mask": "structural_pae_rep_atom_mask",
    "distogram_rep_atom_mask": "structural_distogram_rep_atom_mask",
}
# Residue-level features shape complementarity reads (``resolve_shape_comp_token_features``).
_SHAPE_COMP_TOKEN_KEYS = ("token_index", "asym_id", "is_protein_token", "token_mask")
_SHAPE_COMP_ATOM_KEYS = (
    "atom_to_token_idx",
    "distogram_rep_atom_mask",
    "is_protein",
    "is_ligand",
    "is_dna",
    "is_rna",
    "ref_mask",
    "atom_mask",
)
_SHAPE_COMP_FEATURES = _SHAPE_COMP_TOKEN_KEYS + _SHAPE_COMP_ATOM_KEYS

# The refiner's pair ops (triangle attention, pair transition) are row-chunked above this many structural tokens.
_REFINER_CHUNK_MIN = 663
_REFINER_CHUNK_BUDGET = 450_000_000
# Tensors padded to a multiple of 8 tokens around ``structural_token_refiner`` (parity with trunk / confidence).
_REFINER_PAD_SPEC = TrunkPadSpec(
    single_channel=("s",),
    pair_channel=("z",),
    single_last=("mask",),
    pair_last=("pair_mask", "extra_attn_bias"),
)


def _refiner_chunk_rows(num_tokens: int) -> int:
    """OpenDDE v2.0.0's dynamic pairformer chunk size at ``num_tokens`` (``config/model_base.py``).

    Tiers match OSS v2.0.0 for 16 pair heads at ``c_z=512`` (512 to 948, 256 to 1341, 128 to 1896,
    64 to 2560, 32 above) and stay within ``450_000_000 // N^2`` (power-of-two floor, minimum 1)
    above 2560 tokens.
    """
    if num_tokens <= 948:
        return 512
    if num_tokens <= 1341:
        return 256
    if num_tokens <= 1896:
        return 128
    if num_tokens <= 2560:
        return 64
    max_rows = _REFINER_CHUNK_BUDGET // (num_tokens * num_tokens)
    if max_rows >= 32:
        return 32
    return 1 << (max_rows.bit_length() - 1) if max_rows >= 1 else 1


class _TrackedWeights(dict[str, torch.Tensor]):
    """A checkpoint state dict that records which keys the converters read."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.read: set[str] = set()

    def __getitem__(self, key: str) -> torch.Tensor:
        self.read.add(key)
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        if key in self:
            self.read.add(key)
        return super().get(key, default)


class OpenDDE(Protenix):
    """OpenDDE 2.0.0: protenix-v2 residue trunk at ``c_s=c_z=512`` plus structural-token diffusion."""

    _TRIM_ATOM_KEYS: tuple[str, ...] = Protenix._TRIM_ATOM_KEYS + (
        "atom_to_structural_token_idx",
        "atom_to_structural_tokatom_idx",
        "structural_distogram_rep_atom_mask",
        "structural_pae_rep_atom_mask",
    )

    def __init__(
        self, config: BaseConfig | None = None, model_name: str | None = None, include_load_weights: bool = True
    ) -> None:
        """Initialize an OpenDDE 2.0.0 model instance.

        Args:
            config: Optional :class:`OpenDDEConfig` override; uses the pretrained config when ``None``.
            model_name: Registered model name used for config and checkpoint lookup (defaults to ``"opendde"``).
            include_load_weights: When True, immediately load pretrained weights from the configured hub/path.
        """
        super().__init__(config, model_name or MODEL_NAME, include_load_weights=False)
        self.structural_token_expander = OpenDDEStructuralTokenExpander(
            c_s=self.config.c_s,
            c_z=self.config.c_z,
            c_s_inputs=self.config.c_s_inputs,
            dtype=self.config.trunk_config.pairformer_config.torch_dtype,
            skip_create_weights=self.config.skip_create_weights,
        )
        self.structural_token_refiner = PairformerModule(self.config.structural_refiner_config)
        set_trimul_token_padding(self.structural_token_refiner, self.config.structural_refiner_config.enable_token_pad)
        self.confidence_summary = OpenDDEConfidenceSummary(self.config.confidence_summary_config)
        if include_load_weights:
            self.load_weights()
        replace_with_fused_layernorm(self.structural_token_expander)
        replace_with_fused_layernorm(self.structural_token_refiner)

    @classmethod
    def get_pretrained_config(cls, model_name: str = MODEL_NAME) -> BaseConfig:
        config_class = PRETRAINED_CONFIG_REGISTRY.get(model_name)
        if config_class is None:
            raise ValueError(f"OpenDDE pretrained config not found for model name: {model_name}")
        config = _configure_inference_precision(config_class())
        # The refiner runs like the trunk's pairformer: bf16 with the auto-selected backends.
        trunk_pf, refiner = config.trunk_config.pairformer_config, config.structural_refiner_config
        refiner.set_dtype("bfloat16")
        refiner.set_triangle_attention_backend(trunk_pf.triangle_attention_backend)
        refiner.set_pairwise_attention_backend(trunk_pf.pairwise_attention_backend)
        return config

    @clamped_torch_threads()
    def load_weights(self, weights: dict | None = None) -> None:
        """Load an OpenDDE checkpoint; every tensor must be read.

        Without ``weights``: resolves via :func:`bionemo_ir.hubs.load_weights` (``OPENDDE_CKPT`` or a
        checkpoint staged under ``opendde/``).
        """
        if weights is None:
            weights = load_weights_from_hubs(name=self.model_name)
        if not weights:
            raise ValueError(f"No OpenDDE checkpoint for {self.model_name!r}: set OPENDDE_CKPT")
        weights = _TrackedWeights(weights)
        super().load_weights(weights)
        self.structural_token_expander.load_state_dict(
            convert_structural_token_expander_torch(weights, dtype=self.structural_token_expander.dtype), strict=True
        )
        weights.read.update(key for key in weights if key.startswith("structural_token_expander."))
        refiner_dead: dict[int, frozenset[str]] = {}
        if getattr(self.config, "skip_zero_update_nodes", True) and hasattr(self.structural_token_refiner, "layers"):
            refiner_dead = zero_update_nodes(
                weights, "structural_token_refiner", len(self.structural_token_refiner.layers)
            )
            if refiner_dead:
                truncated = _truncate_zero_update_nodes(self.structural_token_refiner, refiner_dead)
                if hasattr(self, "_truncated_nodes"):
                    self._truncated_nodes += truncated
                else:
                    self._truncated_nodes = truncated
        refiner_state = convert_pairformer_stack_torch(
            self.config.structural_refiner_config, weights, prefix="structural_token_refiner"
        )
        if refiner_dead:
            refiner_state = drop_zero_update_nodes(refiner_state, "", refiner_dead)
        self.structural_token_refiner.load_state_dict(refiner_state, strict=True)
        # The confidence head's distance bins are frozen parameters in the checkpoint; BioIR builds them from its
        # config, so they are checked rather than loaded.
        ch = self.config.confidence_head_config
        lower = torch.arange(ch.distance_bin_start, ch.distance_bin_end, ch.distance_bin_step)
        upper = torch.cat([lower[1:], lower.new_tensor([1e6])])
        for name, expected in (("lower_bins", lower), ("upper_bins", upper)):
            key = f"confidence_head.{name}"
            if key in weights:
                stored = weights[key]
                expected_in_dtype = expected.to(dtype=stored.dtype).float()
                if stored.shape != expected.shape or not torch.allclose(stored.float().cpu(), expected_in_dtype):
                    raise ValueError(f"{key} does not match the confidence head config's distance bins")
        unused = sorted(set(weights) - weights.read)
        if unused:
            raise ValueError(f"OpenDDE checkpoint tensors not converted: {unused}")

    def _ensure_relp(self, batch: dict[str, torch.Tensor], drop_features: Callable[..., None]) -> None:
        # OpenDDE uses residue-level relative positions only once in ``_init_pair_state`` (diffusion runs on
        # structural tokens), so skip materializing dense ``[B, N_res, N_res, 139]`` fp32 ``relp``. Keeping
        # the 1D residue index tensors intact lets ``_relative_position_encoding`` take the zero-one-hot path
        # and avoids holding an unused dense ``relp`` across all trunk recycles.
        return

    def structural_features(self, batch: dict[str, Any]) -> dict[str, Any]:
        """The diffusion module's feature dict on structural tokens (``expand_to_structural_tokens``).

        Leaves ``relp`` unmaterialized so ``structural_token_refiner`` and ``compress_z_trunk`` run without
        holding a dense ``[B, N_struct, N_struct, 139]`` fp32 tensor; ``ProtenixDiffusionConditioning.prepare_pair``
        projects the 1D structural indices via its fused Triton ``relpe`` kernel directly.
        """
        parent = batch["parent_residue_idx"].long()
        features = {**batch}
        # Never leak residue-sized masks or precomputed residue relp into structural-token diffusion.
        features.pop("pair_mask", None)
        features.pop("relp", None)
        if "token_mask" in batch:
            struct_mask = batch["token_mask"].gather(-1, parent)
            features["token_mask"] = struct_mask
            features["pair_mask"] = struct_mask[..., :, None] * struct_mask[..., None, :]
        for name, structural in _STRUCTURAL_RENAMES.items():
            if structural in batch:
                features[name] = batch[structural].long()
        gathered = {
            name: (batch[f"residue_level_{name}"] if f"residue_level_{name}" in batch else batch[name])
            .long()
            .gather(-1, parent)
            for name in _PARENT_GATHERED
        }
        features.update(gathered)
        features["token_index"] = batch["structural_token_index"].long()
        return features

    def expand_to_structural_tokens(
        self, batch: dict[str, Any], s_inputs: torch.Tensor, s: torch.Tensor, z: torch.Tensor
    ) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor]:
        """Structural-token features and ``(s_inputs, s, z)`` after the expander and the refiner."""
        residue_asym_id = batch["residue_level_asym_id"] if "residue_level_asym_id" in batch else batch["asym_id"]
        expander_inputs = {**batch, "asym_id": residue_asym_id}
        dtype = self.config.structural_refiner_config.torch_dtype
        # The structural z is written in the refiner's dtype as it is built (the same cast, without an fp32 copy).
        s_inputs, s, z, attn_bias = self.structural_token_expander(expander_inputs, s_inputs, s, z, z_dtype=dtype)
        features = self.structural_features(batch)
        features["structural_pair_attn_bias"] = attn_bias
        s, z = s.to(dtype), z.to(dtype)
        token_mask = features.get("token_mask")
        if token_mask is None:
            token_mask = s.new_ones(s.shape[:-1])
        else:
            token_mask = token_mask.to(s.dtype)
        pair_mask = features.get("pair_mask")
        if pair_mask is None:
            pair_mask = z.new_ones(z.shape[:-1])
        else:
            pair_mask = pair_mask.to(z.dtype)
        n_true = s.shape[-2]
        refiner_attn_bias = attn_bias
        if getattr(self.config.structural_refiner_config, "enable_token_pad", False):
            padded, _, n_true = pad_trunk_tokens(
                {
                    "s": s,
                    "z": z,
                    "mask": token_mask,
                    "pair_mask": pair_mask,
                    "extra_attn_bias": attn_bias,
                },
                n_true,
                _REFINER_PAD_SPEC,
            )
            s = padded["s"]
            z = padded["z"]
            token_mask = padded["mask"]
            pair_mask = padded["pair_mask"]
            refiner_attn_bias = padded["extra_attn_bias"]
        self._set_refiner_chunking(z.shape[-2])
        # ``z`` is owned here, so the refiner updates it in place.
        s, z = self.structural_token_refiner(
            s, z, token_mask, pair_mask, extra_attn_bias=refiner_attn_bias, inplace_safe=True
        )
        if s.shape[-2] != n_true:
            s, z = unpad_trunk_tokens(s, z, n_true=n_true, kinds=("single", "pair"))
        return features, s_inputs, s, z

    def _set_refiner_chunking(self, num_tokens: int) -> None:
        """Row-chunk the refiner's triangle attention and pair transition like OpenDDE's pairformer.

        BioIR's default thresholds suit ``c_z=128``; at ``c_z=512`` on structural tokens an unchunked pair op holds
        several ``[N_struct, N_struct, >=512]`` temporaries. Rows are independent in both ops.
        """
        policy = ChunkPolicy(chunk_size=_refiner_chunk_rows(num_tokens), min_size=_REFINER_CHUNK_MIN, dim=1)
        for layer in self.structural_token_refiner.layers:
            layer.tri_attn_start.mha.chunk_policy = policy
            layer.tri_attn_end.mha.chunk_policy = policy
            layer.transition_z.auto_chunk_policy = policy

    def sample_diffusion(
        self,
        batch: dict[str, torch.Tensor],
        s_inputs: torch.Tensor,
        s_trunk: torch.Tensor,
        z_trunk: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
        num_sampling_steps: int | None = None,
        diffusion_samples: int = 1,
        consume_input_features: bool = False,
        sampling_seed: int | None = None,
    ) -> torch.Tensor:
        """EDM sampling on structural tokens.

        When ``consume_input_features`` is true, drops any caller-supplied residue ``relp`` before expanding
        structural tokens and transfers ownership of diffusion-consumed atom tensors to the structural feature dict.
        """
        if consume_input_features:
            batch.pop("relp", None)
        features, s_inputs, s_trunk, z_trunk = self.expand_to_structural_tokens(batch, s_inputs, s_trunk, z_trunk)
        if consume_input_features:
            for name in DIFFUSION_CONSUMED_FEATURES:
                batch.pop(name, None)
        # The conditioning's first step (fp32 LayerNorm + c_z 512 -> 256) runs here in row chunks, so the sampler's
        # fp32 copy of the structural pair is 256 wide; the refiner's bf16 output is freed.
        conditioning = self.diffusion_sampler.diffusion_module.diffusion_conditioning
        z_trunk = conditioning.compress_z_trunk(z_trunk)
        return super().sample_diffusion(
            features,
            s_inputs,
            s_trunk,
            z_trunk,
            attn_metadata=attn_metadata,
            num_sampling_steps=num_sampling_steps,
            diffusion_samples=diffusion_samples,
            consume_input_features=consume_input_features,
            sampling_seed=sampling_seed,
        )

    @staticmethod
    def _active_extent(mask: torch.Tensor) -> int:
        """Last occupied index + 1 along the trailing axis, matching ``_trim_empty_atom_tail``."""
        full = mask.shape[-1]
        if full == 0 or bool(mask[..., -1].any()):
            return full
        occupied = mask.bool().nonzero(as_tuple=False)
        return int(occupied[-1, -1]) + 1 if occupied.numel() else full

    @staticmethod
    def _trim_shape_comp_feats(feats: dict[str, Any], num_atoms: int | None = None) -> dict[str, Any]:
        """Trim padded residue-level shape complementarity features on token and atom axes independently.

        Token keys trim to the active ``token_mask`` extent when present; atom keys trim to ``num_atoms``
        (``coordinate.shape[-2]`` from ``forward``) or the active ``atom_mask`` extent so ``atom_mask``-only
        trailing padding without ``token_mask`` stays aligned with ``_trim_empty_atom_tail``.
        """
        n_tok: int | None = None
        if "token_mask" in feats:
            extent = OpenDDE._active_extent(feats["token_mask"])
            if extent < feats["token_mask"].shape[-1]:
                n_tok = extent
        n_atom: int | None = num_atoms
        if n_atom is None and "atom_mask" in feats:
            extent = OpenDDE._active_extent(feats["atom_mask"])
            if extent < feats["atom_mask"].shape[-1]:
                n_atom = extent
        elif n_atom is not None and not any(
            feats[name].shape[-1] > n_atom for name in _SHAPE_COMP_ATOM_KEYS if name in feats
        ):
            n_atom = None
        if n_tok is None and n_atom is None:
            return feats
        trimmed = dict(feats)
        if n_tok is not None:
            for name in _SHAPE_COMP_TOKEN_KEYS:
                if name in trimmed and trimmed[name].shape[-1] > n_tok:
                    trimmed[name] = trimmed[name][..., :n_tok]
        if n_atom is not None:
            for name in _SHAPE_COMP_ATOM_KEYS:
                if name in trimmed and trimmed[name].shape[-1] > n_atom:
                    trimmed[name] = trimmed[name][..., :n_atom]
        return trimmed

    def shape_complementarity(self, feats: dict[str, Any], coordinate: torch.Tensor) -> dict[str, torch.Tensor]:
        """OpenDDE's ``shape_comp_*`` predictions of ``coordinate`` ``[N_sample, N_atom, 3]`` on residue tokens.

        ``feats`` is the unbatched residue-level feature dict; inference has no label, so the atom mask is
        ``ref_mask`` intersected with ``atom_mask`` when present (``get_shape_comp_atom_mask``).
        """
        sc = self.config.shape_complementarity_config
        ref_mask = feats.get("ref_mask")
        phys_mask = feats.get("atom_mask")
        if ref_mask is None:
            atom_mask = phys_mask
        elif phys_mask is None:
            atom_mask = ref_mask
        else:
            atom_mask = ref_mask.bool() & phys_mask.to(device=ref_mask.device, dtype=torch.bool)
        fields = compute_shape_complementarity_fields(coordinate, feats, atom_mask=atom_mask, **sc.field_kwargs())
        # The residue branch (``pair_output_space="residue"``) has no ``residue_level_token_index``.
        uses_structural = torch.zeros(1, dtype=torch.long, device=coordinate.device)
        return {"shape_comp_uses_structural_tokens": uses_structural, **shape_comp_pred_outputs(fields)}

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        recycling_steps: int = 9,
        num_sampling_steps: int | None = 200,
        diffusion_samples: int = 1,
        compact_output: bool | None = None,
        return_full_data: bool = True,
        consume_input_features: bool = False,
        sampling_seed: int | None = None,
        keep_input_features: Collection[str] = (),
    ) -> dict[str, Any]:
        """:meth:`Protenix.forward`, plus the ``shape_comp_*`` scores when the output has a summary.

        Defaults ``recycling_steps=9`` (``N_cycle=10``) to match upstream OpenDDE v2.0.0.
        ``summary_confidence`` holds OpenDDE's 16 scores per sample; the top-ranked sample is the one with the
        highest ``ranking_score`` (:meth:`OpenDDEConfidenceSummary.ranking`).
        """
        sc = self.config.shape_complementarity_config
        unbatched = batch["ref_pos"].ndim == 2
        if not unbatched and batch["ref_pos"].shape[0] != 1:
            raise NotImplementedError(
                f"OpenDDE runs one structure per call, got a batch of {batch['ref_pos'].shape[0]}"
            )
        # Protenix.forward may consume the batch: keep the residue-level features shape complementarity reads.
        feats = {name: batch[name] if unbatched else batch[name][0] for name in _SHAPE_COMP_FEATURES if name in batch}
        if "token_index" not in feats and "asym_id" in feats:
            feats["token_index"] = torch.arange(feats["asym_id"].shape[-1], device=feats["asym_id"].device)
        failed = True
        try:
            out = super().forward(
                batch,
                recycling_steps=recycling_steps,
                num_sampling_steps=num_sampling_steps,
                diffusion_samples=diffusion_samples,
                compact_output=compact_output,
                return_full_data=return_full_data,
                consume_input_features=consume_input_features,
                sampling_seed=sampling_seed,
                keep_input_features=keep_input_features,
            )
            if sc.enabled and "summary_confidence" in out:
                coordinate = out["coordinate"]
                coordinate = coordinate if coordinate.ndim == 3 else coordinate[0]
                out.update(
                    self.shape_complementarity(
                        self._trim_shape_comp_feats(feats, num_atoms=coordinate.shape[-2]), coordinate
                    )
                )
            failed = False
        finally:
            del feats
            if failed:
                # A failed sample (an OOM) must not leave its graphs and activations to the next one.
                self._release_graphs(None)
                gc.collect()
                if torch.cuda.is_available() and not torch.cuda.is_current_stream_capturing():
                    torch.cuda.empty_cache()
        return out

    def _graph_regions(self) -> tuple:
        return (self.trunk.graph, self.diffusion_sampler.graph, self.confidence_head.pairformer_graph)

    def _release_graphs_for_batch(self, batch: dict[str, torch.Tensor]) -> None:
        num_tokens = (
            batch["asym_id"].shape[-1] if "asym_id" in batch else None,
            batch["parent_residue_idx"].shape[-1] if "parent_residue_idx" in batch else None,
        )
        self._release_graphs(num_tokens)

    def _release_graphs(self, num_tokens: tuple[int | None, int | None] | None) -> None:
        """Release the CUDA graphs a sample of ``(N_residue, N_struct)`` tokens cannot use (all with ``None``).

        Protenix keys its release on residue tokens; here the diffusion module runs on structural tokens, so its
        graphs are released above their structural token limit while each region's LRU and memory budget manage
        multi-shape caching on in-range calls.
        """
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return
        if num_tokens is not None:
            n_res, n_struct = num_tokens
            if n_res is not None:
                _release_unused_graphs((self.trunk.graph, self.confidence_head.pairformer_graph), num_tokens=n_res)
            if n_struct is not None:
                _release_unused_graphs((self.diffusion_sampler.graph,), num_tokens=n_struct)
            return
        for region in self._graph_regions():
            region.reset()
