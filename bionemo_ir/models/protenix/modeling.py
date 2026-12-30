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
"""ProtenixV2 model.

Wires input embedder, RPE, constraint embedder, recycling trunk, diffusion +
EDM sampling, distogram / confidence heads, and confidence summary. Building
OSS-facing ``FoldingOutput`` is deferred to the Protenix data pipeline.
"""

from collections.abc import Collection
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

# isort: off
from bionemo_ir.runtime.threading import clamped_torch_threads
from bionemo_ir._torch.attention_backend import (
    AttentionMetadata,
    auto_select_pairwise_attention_backend,
    auto_select_triangle_attention_backend,
)
from bionemo_ir._torch.graph_optimization.cuda_graph.runtime import SharedGraphPool, eager_graphs
from bionemo_ir._torch.graph_optimization.graph_policy import _release_unused_graphs
from bionemo_ir._torch.layers.linear import Linear
from bionemo_ir._torch.layers.normalization import replace_with_fused_layernorm
from bionemo_ir._torch.layers.position_encoders import RelativePositionEncoder
from bionemo_ir._torch.layers.sequence_local_atom import build_local_attn_metadata
from bionemo_ir._torch.modules.protenix import (
    ProtenixConfidenceHead,
    ProtenixConfidenceSummary,
    ProtenixConstraintEmbedder,
    ProtenixDiffusionModule,
    ProtenixDistogramHead,
    ProtenixDiffusionSampler,
    ProtenixInputFeatureEmbedder,
    ProtenixTemplateEmbedder,
    ProtenixTrunk,
)
from bionemo_ir.configs import BaseConfig
from bionemo_ir._torch.modules.protenix.atom_attention import atom_windows
from bionemo_ir._torch.sampling.frame_reuse import require_forced_reuse
from bionemo_ir.hubs import FoldingSupportMatrix as SupMat
from bionemo_ir.hubs import load_weights as load_weights_from_hubs

from ..optimize_module_setter import OptimizedModuleSetterMixin
from .config import PRETRAINED_CONFIG_REGISTRY
from .convert import (
    convert_confidence_head_torch,
    drop_zero_update_nodes,
    zero_update_nodes,
    convert_constraint_embedder_torch,
    convert_diffusion_module_torch,
    convert_distogram_head_torch,
    convert_hf_input_embedder_torch,
    convert_input_projections_torch,
    convert_relative_position_encoding_torch,
    convert_trunk_torch,
)
# isort: on


class _ZeroUpdate(nn.Module):
    """A truncated attention node of a pairformer layer: its update is zero."""

    def forward(self, s: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        return s.new_zeros(())


class _Passthrough(nn.Module):
    """A truncated residual node of a pairformer layer: ``x + 0``. With ``copy``, a new tensor, so a later
    in-place node of the layer never writes the caller's tensor."""

    def __init__(self, copy: bool = False) -> None:
        super().__init__()
        self.copy = copy

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        return x.clone() if self.copy else x


# PairformerLayerV1's pair-path nodes in call order; the last one updates ``z`` in place.
_PAIR_NODES = ("tri_mul_out", "tri_mul_in", "tri_attn_start", "tri_attn_end", "transition_z")


def _truncate_zero_update_nodes(
    stack: nn.Module, dead: dict[int, frozenset[str]]
) -> list[tuple[nn.Module, str, object]]:
    """Replace the ``dead`` nodes of ``stack``'s layers by parameter-free stubs; return what to restore."""
    replaced: list[tuple[nn.Module, str, object]] = []
    for index, nodes in dead.items():
        layer = stack.layers[index]
        replaced += [(layer, name, getattr(layer, name)) for name in sorted(nodes)]
        if {"attention", "transition_s"} <= nodes:
            replaced.append((layer, "no_update_s", layer.no_update_s))
            layer.no_update_s = True
        if "attention" in nodes:
            layer.attention = _ZeroUpdate()
        if "transition_s" in nodes:
            layer.transition_s = _Passthrough()
        # The pair transition updates ``z`` in place: when no live node before it built a new ``z``, the first
        # stub copies, as the first node did. A layer without live pair nodes also returns a new tensor.
        first_live = next((name for name in _PAIR_NODES if name not in nodes), None)
        for name in _PAIR_NODES:
            if name in nodes:
                setattr(layer, name, _Passthrough(copy=name == "tri_mul_out" and first_live in ("transition_z", None)))
    return replaced


def _restore(replaced: list[tuple[nn.Module, str, object]]) -> None:
    for owner, name, value in reversed(replaced):
        setattr(owner, name, value)


def _unbatch(x: torch.Tensor, ndim: int) -> torch.Tensor:
    """Drop leading batch dim when present (OSS unbatched layout, B=1)."""
    return x[0] if x.dim() > ndim else x


def _batch_features(features: dict[str, Any]) -> dict[str, Any]:
    """Add the singleton batch dimension to OSS features."""
    return {
        name: value.unsqueeze(0)
        if isinstance(value, torch.Tensor)
        else _batch_features(value)
        if isinstance(value, dict) and name != "pad_info"
        else value
        for name, value in features.items()
    }


_PROTENIX_TRIM_ATOM_KEYS = (
    "atom_mask",
    "atom_to_token_idx",
    "atom_to_tokatom_idx",
    "distogram_rep_atom_mask",
    "is_ligand",
    "ref_pos",
    "ref_space_uid",
    "ref_charge",
    "ref_mask",
    "ref_element",
    "ref_atom_name_chars",
)


def _trim_empty_atom_tail(
    batch: dict[str, Any],
    queries: int,
    keys: int,
    atom_keys: Collection[str] = _PROTENIX_TRIM_ATOM_KEYS,
) -> int:
    """Remove a batch-wide empty tail before atom GEMMs. Its length can change their rounding.

    Keep the full common extent up to the last occupied atom across all requests.
    Per-item masks still apply inside this extent. Return the number of removed slots.
    """
    mask = batch.get("atom_mask")
    if mask is None or mask.shape[1] == 0 or bool(mask[:, -1].any()):
        return 0
    occupied = mask.any(0).nonzero().flatten()
    if not occupied.numel():
        return 0
    extent = int(occupied[-1]) + 1
    for name in atom_keys:
        if name in batch:
            batch[name] = batch[name][:, :extent].contiguous()
    blocks = -(-extent // queries)
    for name in ("d_lm", "v_lm"):
        if name in batch:
            batch[name] = batch[name][:, :blocks].contiguous()
    if "pad_info" in batch:
        info = batch["pad_info"]
        batch["pad_info"] = {
            **info,
            "q_pad": blocks * queries - extent,
            "k_pad_right": blocks * queries + (keys - queries) // 2 - extent,
            "mask_trunked": info["mask_trunked"][..., :blocks, :, :].contiguous(),
        }
    return mask.shape[1] - extent


def _configure_inference_precision(config: BaseConfig) -> BaseConfig:
    """Set trunk / diffusion / confidence backends and dtypes for inference."""
    tri_backend = auto_select_triangle_attention_backend(torch.bfloat16)
    pair_backend = auto_select_pairwise_attention_backend(torch.bfloat16)
    config.trunk_config.set_triangle_attention_backend(tri_backend)
    config.trunk_config.set_pairwise_attention_backend(pair_backend)

    dm = config.diffusion_module_config
    dm.token_transformer_config.set_dtype("bfloat16")
    dm.token_transformer_config.set_pairwise_attention_backend(pair_backend)
    # The atom encoder and decoder stay fp32 around bf16 atom transformers, and
    # keep SDPA (windowed layout incompatible with CuTeDSL).
    for atom_config in (dm.atom_encoder_config, dm.atom_decoder_config):
        atom_config.set_dtype("float32")
        atom_config.atom_transformer_dtype = "bfloat16"
        atom_config.set_pairwise_attention_backend("SDPA")

    ch_pf = config.confidence_head_config.pairformer_config
    ch_pf.set_dtype("bfloat16")
    ch_pf.set_triangle_attention_backend(tri_backend)
    ch_pf.set_pairwise_attention_backend(pair_backend)
    return config


class Protenix(nn.Module, OptimizedModuleSetterMixin):
    """ProtenixV2 model — input embedder + trunk + diffusion + heads."""

    _TRIM_ATOM_KEYS: tuple[str, ...] = _PROTENIX_TRIM_ATOM_KEYS

    GRAPH_REGIONS = {
        "trunk": "trunk.graph",
        "diffusion_module": "diffusion_sampler.graph",
        "confidence_pairformer": "confidence_head.pairformer_graph",
    }

    def __init__(
        self, config: BaseConfig = None, model_name: str | None = None, include_load_weights: bool = True
    ) -> None:
        super().__init__()
        self.model_name = model_name or SupMat.ProtenixV2
        self.config = config or self.get_pretrained_config(self.model_name)
        self.dtype = self.config.torch_dtype
        self.n_queries = self.config.n_queries
        self.n_keys = self.config.n_keys

        self.input_embedder = ProtenixInputFeatureEmbedder(self.config.input_embedder_config)
        rpe_config = self.config.relative_position_encoding_config
        self.relative_position_encoding = RelativePositionEncoder(
            token_z=rpe_config.c_z,
            r_max=rpe_config.r_max,
            s_max=rpe_config.s_max,
            fix_sym_check=rpe_config.fix_sym_check,
            cyclic_pos_enc=rpe_config.cyclic_pos_enc,
            dtype=self.dtype,
            skip_create_weights=self.config.skip_create_weights,
        )
        self.constraint_embedder = ProtenixConstraintEmbedder(self.config.constraint_embedder_config)

        # Single / pair initialization projections (AF3 Alg. 1 lines 2-6).
        c_s, c_z, c_s_inputs = (self.config.c_s, self.config.c_z, self.config.c_s_inputs)
        self.linear_no_bias_sinit = self._proj(c_s_inputs, c_s)
        self.linear_no_bias_zinit1 = self._proj(c_s, c_z)
        self.linear_no_bias_zinit2 = self._proj(c_s, c_z)
        self.linear_no_bias_token_bond = self._proj(1, c_z)

        self.trunk = ProtenixTrunk(self.config.trunk_config)

        sd = self.config.edm_sampling_config
        self.diffusion_sampler = ProtenixDiffusionSampler(
            ProtenixDiffusionModule(self.config.diffusion_module_config),
            gamma0=sd.gamma0,
            gamma_min=sd.gamma_min,
            noise_scale=sd.noise_scale_lambda,
            step_scale=sd.step_scale_eta,
            s_max=sd.s_max,
            s_min=sd.s_min,
            rho=sd.rho,
            n_step=sd.n_step,
            use_cache=sd.enable_diffusion_shared_vars_cache,
            frame_reuse_period=sd.frame_reuse_period,
            sampler_schedule=sd.sampler_schedule,
        )

        # Distogram head runs in fp32 (OSS disables autocast).
        dh = self.config.distogram_head_config
        self.distogram_head = ProtenixDistogramHead(
            c_z=dh.c_z, no_bins=dh.no_bins, dtype=dh.torch_dtype, skip_create_weights=self.config.skip_create_weights
        )

        self.confidence_head = ProtenixConfidenceHead(self.config.confidence_head_config)
        self.confidence_summary = ProtenixConfidenceSummary(self.config.confidence_summary_config)

        # Trunk, diffusion, and confidence run sequentially; share one CUDA graph pool.
        shared_pool = SharedGraphPool()
        self.trunk.graph.set_shared_graph_pool(shared_pool)
        self.diffusion_sampler.graph.set_shared_graph_pool(shared_pool)
        self.confidence_head.pairformer_graph.set_shared_graph_pool(shared_pool)

        if include_load_weights:
            self.load_weights()
        replace_with_fused_layernorm(self)

    def _proj(self, c_in: int, c_out: int):
        return Linear(c_in, c_out, bias=False, dtype=self.dtype, skip_create_weights=self.config.skip_create_weights)

    @classmethod
    def get_pretrained_config(cls, model_name: str = SupMat.ProtenixV2) -> BaseConfig:
        """Return the release architecture with BioIR inference precision.

        Args:
            model_name: Registered Protenix model name.

        Raises:
            ValueError: ``model_name`` has no registered config.
        """
        config_class = PRETRAINED_CONFIG_REGISTRY.get(model_name)
        if config_class is None:
            raise ValueError(f"Protenix pretrained config not found for model name: {model_name}")
        return _configure_inference_precision(config_class())

    def generate_attn_metadata(self, batch: dict[str, torch.Tensor]) -> AttentionMetadata:
        """Build atom-attention metadata (query→keys gather).

        Windows atoms into ``K = ceil(N_atom / n_queries)`` blocks of size
        ``W=n_queries`` with key span ``H=n_keys`` — matching ``p_lm`` /
        ``d_lm`` (unlike OpenFold3, which appends a trailing block when
        ``N_atom`` is an exact multiple of ``n_queries``).
        """
        return build_local_attn_metadata(self.n_queries, self.n_keys, bias_cache={})

    def _apply(self, fn, recurse: bool = True):
        # Truncated nodes are kept outside the module tree for a reload; move and cast them with the model.
        for _, _, value in getattr(self, "_truncated_nodes", []):
            if isinstance(value, nn.Module):
                value._apply(fn, recurse)
        return super()._apply(fn, recurse)

    @clamped_torch_threads()
    def load_weights(self, weights: dict = None) -> None:
        """Load ported-module weights from a protenix-v2 checkpoint (or hub)."""
        if weights is None:
            weights = load_weights_from_hubs(name=self.model_name)

        # Pairformer nodes whose checkpoint parameters are all ~0 are truncated: stubs replace them and their
        # weights are not converted (convert.zero_update_nodes). A reload restores them first.
        _restore(getattr(self, "_truncated_nodes", []))
        self._truncated_nodes: list[tuple[nn.Module, str, object]] = []
        dead = {}
        if getattr(self.config, "skip_zero_update_nodes", True):
            for owner, prefix in (
                (self.trunk, "pairformer_stack"),
                (self.confidence_head, "confidence_head.pairformer_stack"),
            ):
                stack = owner.pairformer_stack
                dead[id(owner)] = zero_update_nodes(weights, prefix, len(stack.layers))
                self._truncated_nodes += _truncate_zero_update_nodes(stack, dead[id(owner)])

        def _strict(module: nn.Module, state: dict) -> None:
            if dead.get(id(module)):
                state = drop_zero_update_nodes(state, "pairformer_stack", dead[id(module)])
            module.load_state_dict(state, strict=True)

        _strict(
            self.input_embedder,
            convert_hf_input_embedder_torch(self.config.input_embedder_config, weights, prefix="input_embedder"),
        )
        _strict(
            self.relative_position_encoding,
            convert_relative_position_encoding_torch(
                self.config.relative_position_encoding_config, weights, prefix="relative_position_encoding"
            ),
        )
        _strict(
            self.constraint_embedder,
            convert_constraint_embedder_torch(
                self.config.constraint_embedder_config, weights, prefix="constraint_embedder"
            ),
        )
        for name, weight in convert_input_projections_torch(self.config, weights).items():
            getattr(self, name).load_state_dict({"weight": weight})
        _strict(self.trunk, convert_trunk_torch(self.config.trunk_config, weights))
        _strict(
            self.diffusion_sampler.diffusion_module,
            convert_diffusion_module_torch(self.config.diffusion_module_config, weights, prefix="diffusion_module"),
        )
        _strict(
            self.distogram_head,
            convert_distogram_head_torch(self.config.distogram_head_config, weights, prefix="distogram_head"),
        )
        _strict(
            self.confidence_head,
            convert_confidence_head_torch(self.config.confidence_head_config, weights, prefix="confidence_head"),
        )
        # Loading the denoiser does not reach its sampler's region; drop graphs over the old weights.
        self.diffusion_sampler.graph.reset()

    def _relative_position_encoding(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Project precomputed or generated ``relp`` into pair channels."""
        relp = batch.get("relp")
        if relp is None:
            # Fast path: fuse generate_relp + linear into a single kernel pass.
            return self.relative_position_encoding(
                asym_id=batch["asym_id"],
                residue_index=batch["residue_index"],
                entity_id=batch["entity_id"],
                token_index=batch["token_index"],
                sym_id=batch["sym_id"],
            )
        return self.relative_position_encoding(relp=relp)

    def _ensure_relp(self, batch: dict[str, torch.Tensor], drop_features) -> None:
        """Generate ``relp`` if missing; drop residue/entity/token/sym indices."""
        if "relp" not in batch:
            batch["relp"] = self.relative_position_encoding.generate_relp(
                asym_id=batch["asym_id"],
                residue_index=batch["residue_index"],
                entity_id=batch["entity_id"],
                token_index=batch["token_index"],
                sym_id=batch["sym_id"],
            )
        # relp now owns all downstream relative-position information.
        drop_features("residue_index", "entity_id", "token_index", "sym_id")

    def _init_pair_state(
        self, s_inputs: torch.Tensor, batch: dict[str, torch.Tensor], drop_features
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """AF3 Alg. 1 single/pair init with in-place RPE/token_bond/constraint."""
        s_init = self.linear_no_bias_sinit(s_inputs)
        pair_state_dtype = self.trunk.pair_state_dtype
        z_init = self.linear_no_bias_zinit1(s_init).unsqueeze(-2) + self.linear_no_bias_zinit2(s_init).unsqueeze(-3)
        # Freshly owned z_init: accumulate pair contributions in place in fp32
        # to avoid retaining old + contribution + new pair-sized tensors.
        z_init.add_(self._relative_position_encoding(batch))
        token_bonds = batch.get("token_bonds")
        if token_bonds is not None:
            z_init.add_(self.linear_no_bias_token_bond(token_bonds.unsqueeze(-1).to(self.dtype)))
        del token_bonds
        constraint_feature = batch.get("constraint_feature")
        if constraint_feature is None and batch.get("distance_constraint") is not None:
            constraint_feature = {"distance": batch["distance_constraint"]}
        if constraint_feature is not None:
            z_constraint = self.constraint_embedder(constraint_feature)
            if z_constraint is not None:
                z_init.add_(z_constraint)
            del z_constraint
        drop_features("token_bonds", "constraint_feature", "distance_constraint")
        z_init = z_init.to(pair_state_dtype)
        return s_init, z_init

    def _streaming_confidence(
        self,
        batch: dict[str, torch.Tensor],
        out: dict[str, Any],
        held: dict[str, torch.Tensor],
        coordinate: torch.Tensor,
        num_cycles: int,
        compact_output: bool,
        return_full_data: bool,
    ) -> None:
        """RAII confidence: one sample at a time so N_sample logit stacks never all resident.

        ``held`` owns ``s_inputs`` / ``s`` / ``z`` / ``distogram_logits``. When
        ``compact_output``, each entry is popped as soon as its last consumer
        has run, so the tensor is freed at the earliest possible point.
        """
        if coordinate.ndim == 4 and coordinate.shape[0] > 1:
            batch_size = int(coordinate.shape[0])
            batch_outputs: list[dict[str, Any]] = []
            for b in range(batch_size):
                item_batch = {
                    k: (v[b : b + 1] if torch.is_tensor(v) and v.ndim >= 1 and v.shape[0] == batch_size else v)
                    for k, v in batch.items()
                }
                item_held = {
                    k: (v[b : b + 1] if torch.is_tensor(v) and v.ndim >= 1 and v.shape[0] == batch_size else v)
                    for k, v in held.items()
                }
                item_coord = coordinate[b : b + 1]
                item_out: dict[str, Any] = {}
                self._streaming_confidence(
                    item_batch,
                    item_out,
                    item_held,
                    item_coord,
                    self.trunk.recycle_stop_pass,
                    compact_output,
                    return_full_data,
                )
                batch_outputs.append(item_out)
            if compact_output:
                held.pop("s_inputs", None)
                held.pop("s", None)
                held.pop("z", None)
            batch.clear()
            out["batch_outputs"] = batch_outputs
            return

        # The summary and clash code take one unpadded prefix per request.
        if "token_mask" in batch and "atom_mask" in batch:
            full_tok, full_atom = batch["token_mask"].shape[-1], batch["atom_mask"].shape[-1]
            n_tok, n_atom = (
                int(x) for x in torch.stack((batch["token_mask"].sum(), batch["atom_mask"].sum())).tolist()
            )
            if n_tok < full_tok or n_atom < full_atom:
                batch = self._trim_confidence_batch(batch, n_tok, n_atom, full_tok, full_atom)
                held = self._trim_confidence_held(held, n_tok, full_tok)
                coordinate = coordinate[..., :n_atom, :]
        head, summ = self.confidence_head, self.confidence_summary
        contact_probs = None
        if not compact_output:
            contact_probs = summ.contact_probs(_unbatch(held["distogram_logits"], 3))

        asym_id = _unbatch(batch["asym_id"], 1).long()
        atom_to_token_idx = _unbatch(batch["atom_to_token_idx"], 1).long()
        is_polymer = 1 - _unbatch(batch["is_ligand"], 1)
        has_frame = _unbatch(batch["has_frame"], 1)
        token_is_ligand = summ.token_is_ligand(asym_id, atom_to_token_idx, is_polymer)
        # The chain bookkeeping is the same for every sample: one host round trip.
        chain_index = summ.chain_index(asym_id, has_frame, token_is_ligand, atom_to_token_idx, is_polymer)
        ctx = head.prepare(batch, held["s_inputs"], held["s"], held["z"], pair_mask=batch.get("pair_mask"))
        if compact_output:
            held.pop("s_inputs", None)
            held.pop("s", None)
            held.pop("z", None)

        # Remaining confidence inputs held by locals / ctx. Clearing the
        # working feature shell releases one-shot caller tensors when
        # consume_input_features is enabled.
        batch.clear()
        coordinate_ub = _unbatch(coordinate, 3)  # [N_sample, N_atom, 3]

        summary_list = []
        full_list = [] if return_full_data else None
        for i in range(coordinate_ub.shape[0]):
            with eager_graphs(coordinate_ub.shape[0] == 1):
                plddt_i, pae_i, pde_i, _resolved_i = head.per_sample_logits(
                    ctx, coordinate[..., i, :, :], compact_output=compact_output
                )
            summary_i, full_i = summ.summary_one_sample(
                contact_probs,
                _unbatch(plddt_i, 2),
                _unbatch(pae_i, 3),
                _unbatch(pde_i, 3) if pde_i is not None else None,
                coordinate_ub[i],
                asym_id,
                has_frame,
                atom_to_token_idx,
                is_polymer,
                token_is_ligand,
                num_cycles,
                return_full_data=return_full_data,
                chain_index=chain_index,
                compact_output=compact_output,
            )
            summary_list.append(summary_i)
            if full_list is not None:
                full_list.append(full_i)
            # Do not carry one sample's [N,N,b] logits into the next invocation.
            del plddt_i, pae_i, pde_i, _resolved_i, full_i
        del ctx

        out["coordinate"] = coordinate_ub
        out["summary_confidence"] = summary_list
        if not compact_output:
            out["contact_probs"] = contact_probs
        if full_list is not None:
            out["full_data"] = full_list

    @staticmethod
    def _trim_confidence_batch(
        item_batch: dict[str, Any],
        n_tok: int,
        n_atom: int,
        full_tok: int,
        full_atom: int,
    ) -> dict[str, Any]:
        """Trim trailing padded token/atom positions on a single sliced item before confidence summary."""
        token_1d = {"asym_id", "entity_id", "sym_id", "token_index", "residue_index", "has_frame", "token_mask"}
        atom_1d = {"atom_mask", "atom_to_token_idx", "atom_to_tokatom_idx", "distogram_rep_atom_mask", "is_ligand"}
        trimmed: dict[str, Any] = {}
        for k, v in item_batch.items():
            if not torch.is_tensor(v):
                trimmed[k] = v
                continue
            if k in token_1d and v.ndim == 2 and v.shape[-1] == full_tok:
                trimmed[k] = v[:, :n_tok]
            elif k in atom_1d and v.ndim == 2 and v.shape[-1] == full_atom:
                trimmed[k] = v[:, :n_atom]
            elif k == "pair_mask" and v.ndim == 3 and v.shape[-1] == full_tok and v.shape[-2] == full_tok:
                trimmed[k] = v[:, :n_tok, :n_tok]
            else:
                trimmed[k] = v
        return trimmed

    @staticmethod
    def _trim_confidence_held(held: dict[str, torch.Tensor], n_tok: int, full_tok: int) -> dict[str, torch.Tensor]:
        trimmed: dict[str, torch.Tensor] = {}
        for k, v in held.items():
            if v.ndim == 3 and v.shape[1] == full_tok:
                trimmed[k] = v[:, :n_tok, :]
            elif v.ndim == 4 and v.shape[1] == full_tok and v.shape[2] == full_tok:
                trimmed[k] = v[:, :n_tok, :n_tok, :]
            else:
                trimmed[k] = v
        return trimmed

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
        """Run EDM sampling (AF3 Alg. 18); trunk embeddings cast to fp32.

        Args:
            s_inputs: ``[B, N_token, c_s_inputs]``
            s_trunk: ``[B, N_token, c_s]``
            z_trunk: ``[B, N_token, N_token, c_z]``
            diffusion_samples: sample count ``N_sample`` / ``S``

        Returns:
            ``[B, diffusion_samples, N_atom, 3]`` predicted coordinates
        """
        return self.diffusion_sampler.sample_coords(
            batch,
            s_inputs.float(),
            s_trunk.float(),
            z_trunk.float(),
            num_sampling_steps=num_sampling_steps,
            N_sample=diffusion_samples,
            attn_metadata=attn_metadata,
            drop_consumed_relp=True,
            drop_consumed_features=consume_input_features,
            seed=sampling_seed,
        )

    def _release_graphs_for_batch(self, batch: dict[str, torch.Tensor]) -> None:
        if "asym_id" in batch:
            _release_unused_graphs(
                (self.trunk.graph, self.diffusion_sampler.graph, self.confidence_head.pairformer_graph),
                num_tokens=batch["asym_id"].shape[-1],
            )

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        recycling_steps: int = 3,
        num_sampling_steps: int | None = 25,
        diffusion_samples: int = 1,
        compact_output: bool | None = None,
        return_full_data: bool = True,
        consume_input_features: bool = False,
        sampling_seed: int | None = None,
        keep_input_features: Collection[str] = (),
    ) -> dict[str, Any]:
        """Trunk + diffusion + optional confidence (Boltz-style runtime args).

        ``recycling_steps`` → ``num_cycles = recycling_steps + 1``. Destructive
        ``consume_input_features`` pops tensors after final use and clears
        ``batch`` before return, except ``keep_input_features``; default
        preserves the caller's dict via a shallow shell copy.

        Args:
            batch: feature dict. Typical token/atom keys include
                ``restype`` / ``profile`` / ``deletion_mean``
                ``[..., N_token, *]``, ``msa`` ``[..., N_msa, N_token]``,
                ``ref_pos`` ``[..., N_atom, 3]``, ``atom_to_token_idx``
                ``[..., N_atom]``, ``d_lm`` / ``v_lm`` / ``pad_info``
                (windowed ``K×W×H``), ``relp`` or RPE index fields, and
                optional template / confidence masks.
                Unbatched OSS features are accepted. Missing atom windows
                are built from ``ref_pos`` and ``ref_space_uid``.
            recycling_steps: trunk recycle count (cycles = this + 1)
            num_sampling_steps: EDM steps (``None`` → config default)
            diffusion_samples: ``N_sample`` / ``S``
            compact_output: Keep pipeline outputs; skip unused heads and chain metrics.
            return_full_data: include per-sample ``full_data`` when summarizing
            keep_input_features: ``batch`` keys a consuming call leaves in place,
                such as the caller's postprocessing inputs

        Returns:
            Full mode (``compact_output=False``)::

                s_inputs ``[B, N_token, c_s_inputs]``,
                s ``[B, N_token, c_s]``,
                z ``[B, N_token, N_token, c_z]``,
                coordinate ``[B, N_sample, N_atom, 3]``,
                distogram_logits ``[B, N_token, N_token, no_bins]``

            Compact / summary path: ``coordinate`` is unbatched to
            ``[N_sample, N_atom, 3]``; adds ``summary_confidence`` (list of
            per-sample dicts) and optionally ``full_data``. Compact summaries
            retain pTM, ipTM, clashes, and ranking; full data retains pLDDT
            and PAE. Full mode also returns ``contact_probs``.
            Confidence-only (no summary masks): also ``plddt_logits`` /
            ``pae_logits`` / ``pde_logits`` / ``resolved_logits``.
        """
        # A forced frame reuse period rejects a step count it was not evaluated with before the trunk runs.
        require_forced_reuse(
            self.diffusion_sampler.frame_reuse_period, num_sampling_steps or self.diffusion_sampler.n_step
        )
        if compact_output is None:
            compact_output = self.config.compact_output
        num_cycles = recycling_steps + 1
        self._release_graphs_for_batch(batch)

        # Precompute relp once (shared by trunk RPE and diffusion conditioning).
        # Destructive mode takes ownership; otherwise shallow-copy the shell.
        batch = batch if consume_input_features else {**batch}
        kept = {name: batch[name] for name in keep_input_features if name in batch} if consume_input_features else {}
        if batch["ref_pos"].ndim == 2:
            batch.update(_batch_features(batch))
        atom_tail = _trim_empty_atom_tail(batch, self.n_queries, self.n_keys, atom_keys=self._TRIM_ATOM_KEYS)
        ProtenixTemplateEmbedder.drop_trailing_empty_slots(batch, owned=consume_input_features)
        attn_metadata = self.generate_attn_metadata(batch)
        if not all(name in batch for name in ("d_lm", "v_lm", "pad_info")):
            windows = atom_windows(
                batch["ref_pos"],
                batch["ref_space_uid"],
                attn_metadata,
                self.n_queries,
                self.n_keys,
                batch.get("atom_mask"),
            )
            for name, value in windows.items():
                batch.setdefault(name, value)

        def _drop_features(*names: str) -> None:
            for name in names:
                batch.pop(name, None)

        self._ensure_relp(batch, _drop_features)

        s_inputs = self.input_embedder(batch, attn_metadata=attn_metadata)
        _drop_features("restype", "profile", "deletion_mean", "esm_token_embedding")

        s_init, z_init = self._init_pair_state(s_inputs, batch, _drop_features)

        generator = None if sampling_seed is None else torch.Generator().manual_seed(sampling_seed)
        row_generator = (
            None if sampling_seed is None else torch.Generator(device=s_inputs.device).manual_seed(sampling_seed)
        )
        token_mask = batch.get("token_mask")
        pair_mask = batch.get("pair_mask")
        if token_mask is not None and pair_mask is None:
            pair_mask = token_mask[:, :, None] * token_mask[:, None, :]
        # Recycle early stop needs the real distogram head + its bin range; pass
        # them only when enabled so the disabled path stays the fixed loop.
        stop_enabled = self.config.trunk_config.recycle_early_stop_tolerance > 0
        s, z = self.trunk(
            batch,
            s_inputs,
            s_init,
            z_init,
            pair_mask=pair_mask,
            token_mask=token_mask,
            num_cycles=num_cycles,
            generator=generator,
            row_generator=row_generator,
            distogram_head=self.distogram_head if stop_enabled else None,
            distogram_bins=tuple(self.config.confidence_summary_config.distogram_bins) if stop_enabled else None,
        )
        del s_init, z_init
        _drop_features(
            "msa",
            "msa_mask",
            "has_deletion",
            "deletion_value",
            "template_distogram",
            "template_pseudo_beta_mask",
            "template_aatype",
            "template_unit_vector",
            "template_backbone_frame_mask",
        )

        distogram_logits = None if compact_output else self.distogram_head(z)

        coordinate = self.sample_diffusion(
            batch,
            s_inputs,
            s,
            z,
            attn_metadata=attn_metadata,
            num_sampling_steps=num_sampling_steps,
            diffusion_samples=diffusion_samples,
            consume_input_features=consume_input_features,
            sampling_seed=sampling_seed,
        )
        del attn_metadata
        _drop_features(
            "relp",
            "ref_pos",
            "ref_charge",
            "ref_mask",
            "ref_atom_name_chars",
            "ref_element",
            "d_lm",
            "v_lm",
            "pad_info",
        )

        if compact_output:
            out = {"coordinate": coordinate}
        else:
            out = {
                "s_inputs": s_inputs,
                "s": s,
                "z": z,
                "coordinate": coordinate,
                "distogram_logits": distogram_logits,
            }

        have_conf = "distogram_rep_atom_mask" in batch and "atom_to_tokatom_idx" in batch
        have_summary = have_conf and "has_frame" in batch and "is_ligand" in batch
        if have_summary:
            held = {
                "s_inputs": s_inputs,
                "s": s,
                "z": z,
            }
            if not compact_output:
                held["distogram_logits"] = distogram_logits
            if compact_output:
                del s_inputs, s, z, distogram_logits
            self._streaming_confidence(
                batch, out, held, coordinate, self.trunk.recycle_stop_pass, compact_output, return_full_data
            )
        elif have_conf and not compact_output:
            out.update(self.confidence_head(batch, s_inputs, s, z, coordinate, pair_mask=batch.get("pair_mask")))
        if atom_tail and (not have_summary or coordinate.shape[0] > 1):
            # Dense returns retain the caller's physical axis. Summaries carry native per-item axes.
            for name in ("coordinate", "plddt_logits", "resolved_logits"):
                if name in out:
                    out[name] = F.pad(out[name], (0, 0, 0, atom_tail))
        batch.clear()
        batch.update(kept)
        return out
