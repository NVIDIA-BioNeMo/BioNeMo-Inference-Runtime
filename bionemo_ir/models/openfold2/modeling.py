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
import importlib
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from bionemo_ir.logger import logger
from bionemo_ir.runtime.threading import clamped_torch_threads

# isort: off
import bionemo_ir.models.openfold2.const as residue_constants
from bionemo_ir._torch.graph_optimization import GraphRegion
from bionemo_ir._torch.graph_optimization.cuda_graph.runtime import SharedGraphPool, current_graph_stream_slot
from bionemo_ir._torch.graph_optimization.graph_policy import _release_unused_graphs
from bionemo_ir._torch.attention_backend import auto_select_triangle_attention_backend, get_attention_backend
from bionemo_ir._torch.layers.normalization import replace_with_fused_layernorm
from bionemo_ir._torch.layers.token_padding import pad_trunk_tokens, unpad_trunk_tokens
from bionemo_ir._torch.layers.triangle_nodes import set_trimul_token_padding
from bionemo_ir._torch.modules.openfold2.confidence import AuxiliaryHeads
from bionemo_ir._torch.modules.openfold2.embedders import (
    ExtraMSAEmbedder,
    InputEmbedder,
    InputEmbedderMultimer,
    RecyclingEmbedder,
    TemplateEmbedder,
    TemplateEmbedderMultimer,
)
from bionemo_ir._torch.modules.openfold2.structure import StructureModule
from bionemo_ir._torch.modules.openfold2.trunk import EvoformerStack, ExtraMSAStack
from bionemo_ir._torch.modules.openfold2.utils.feats import (
    atom14_to_atom37,
    build_extra_msa_feat,
    build_extra_msa_feat_multimer,
    pseudo_beta_fn,
)
from bionemo_ir._torch.utils import masked_mean, tensor_tree_map
from bionemo_ir.configs import BaseConfig
from bionemo_ir.hubs import FoldingSupportMatrix as SupMat
from bionemo_ir.hubs import load_weights as load_weights_from_hubs

from ..optimize_module_setter import OptimizedModuleSetterMixin
from .config import PRETRAINED_CONFIG_REGISTRY
from .convert import (
    convert_hf_confidence_module_torch,
    convert_hf_evoformer_torch,
    convert_hf_extra_msa_embedder_torch,
    convert_hf_extra_msa_stack_torch,
    convert_hf_input_embedder_torch,
    convert_hf_recycling_embedder_torch,
    convert_hf_structure_module_torch,
    convert_hf_template_embedder_multimer_torch,
    convert_hf_template_embedder_torch,
)


def _compact_msa_features(feats: dict[str, torch.Tensor], *, template_msa_rows: int = 0) -> dict[str, torch.Tensor]:
    """Trim unsupported cluster rows before entering the trunk graph.

    Keep the prefix through the last supported row across the batch, rounded
    to 16 rows so nearby depths share a graph. Internal holes stay in place.
    Template rows are appended by the trunk after this prefix.
    """
    mask = feats["msa_mask"]
    n_rows = mask.shape[-2]
    # An all-masked softmax with a finite mask bias can depend on its length.
    # Retain the original path if an active residue has no supported key.
    supported = mask.bool()
    empty_column = (feats["seq_mask"].bool() & ~supported.any(dim=-2)).any()
    row_support = supported.any(dim=-1).reshape(-1, n_rows).any(dim=0)
    indices = torch.arange(1, n_rows + 1, device=mask.device)
    last_row = int(torch.where(empty_column, n_rows, torch.where(row_support, indices, 0).amax()).item())
    # Length-mask backends select a prefix of keys in column attention. Keep
    # enough original cluster rows for that prefix even when template keys
    # follow the cluster padding; moving them into it would change the path.
    n_compact = min(n_rows, max(16, (last_row + template_msa_rows + 15) // 16 * 16))
    if n_compact == n_rows:
        return feats
    return {
        **feats,
        "msa_feat": feats["msa_feat"][..., :n_compact, :, :].contiguous(),
        "msa_mask": mask[..., :n_compact, :].contiguous(),
    }


_EXTRA_MSA_ROW_KEYS = (
    "extra_msa",
    "extra_msa_mask",
    "extra_has_deletion",
    "extra_deletion_value",
    "extra_deletion_matrix",
)


_EXTRA_MSA_BUCKETS = (16, 32, 64, 128, 256, 512, 1024, 1536, 2048, 2560, 3072, 4096, 5120)
_STRUCTURE_OUTPUT_KEYS = ("frames", "sidechain_frames", "unnormalized_angles", "angles", "positions", "single")


def _compact_extra_msa_features(feats: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Trim trailing all-masked extra-MSA rows before entering the trunk graph.

    Keeps the prefix through the last supported extra-MSA row across the batch,
    snapped to coarse bucket sizes so heterogeneous targets reuse cached CUDA
    graphs. Internal holes stay in place; if any active residue column has no
    supported extra-MSA key, retains the full extent so the finite-bias
    all-masked softmax matches identically.
    """
    mask = feats.get("extra_msa_mask")
    if mask is None:
        return feats
    n_rows = mask.shape[-2]
    if n_rows <= 16:
        return feats
    supported = mask.bool()
    empty_column = (feats["seq_mask"].bool() & ~supported.any(dim=-2)).any()
    row_support = supported.any(dim=-1).reshape(-1, n_rows).any(dim=0)
    indices = torch.arange(1, n_rows + 1, device=mask.device)
    last_row = int(torch.where(empty_column, n_rows, torch.where(row_support, indices, 0).amax()).item())
    if last_row == 0:
        return feats
    n_compact = next((b for b in _EXTRA_MSA_BUCKETS if last_row <= b), n_rows)
    n_compact = min(n_rows, n_compact)
    if n_compact == n_rows:
        return feats
    compacted = dict(feats)
    for key in _EXTRA_MSA_ROW_KEYS:
        tensor = feats.get(key)
        if tensor is not None and tensor.ndim >= 2 and tensor.shape[-2] == n_rows:
            compacted[key] = tensor[..., :n_compact, :].contiguous()
    return compacted


def _pad_of2_cycle_tensor(tensor: torch.Tensor, target_shape: tuple[int, ...]) -> torch.Tensor:
    if tuple(tensor.shape) == target_shape:
        return tensor
    pads: list[int] = []
    for cur, tgt in zip(reversed(tensor.shape), reversed(target_shape), strict=True):
        pads.extend([0, tgt - cur])
    return F.pad(tensor, pads, value=0)


# Residue-dim axes for unbatched single-cycle OpenFold2 tensors materialized per cycle.
_OF2_CYCLE_RES_AXES: dict[str, tuple[int, ...]] = {
    "aatype": (0,),
    "all_atom_mask": (0,),
    "all_atom_positions": (0,),
    "asym_id": (0,),
    "atom14_alt_gt_exists": (0,),
    "atom14_alt_gt_positions": (0,),
    "atom14_atom_exists": (0,),
    "atom14_atom_is_ambiguous": (0,),
    "atom14_gt_exists": (0,),
    "atom14_gt_positions": (0,),
    "atom37_atom_exists": (0,),
    "backbone_rigid_mask": (0,),
    "backbone_rigid_tensor": (0,),
    "bert_mask": (1,),
    "between_segment_residues": (0,),
    "chi_angles_sin_cos": (0,),
    "chi_mask": (0,),
    "entity_id": (0,),
    "extra_deletion_matrix": (1,),
    "extra_deletion_value": (1,),
    "extra_has_deletion": (1,),
    "extra_msa": (1,),
    "extra_msa_mask": (1,),
    "msa_feat": (1,),
    "msa_mask": (1,),
    "pseudo_beta": (0,),
    "pseudo_beta_mask": (0,),
    "residue_index": (0,),
    "residx_atom14_to_atom37": (0,),
    "residx_atom37_to_atom14": (0,),
    "rigidgroups_alt_gt_frames": (0,),
    "rigidgroups_group_exists": (0,),
    "rigidgroups_group_is_ambiguous": (0,),
    "rigidgroups_gt_exists": (0,),
    "rigidgroups_gt_frames": (0,),
    "seq_mask": (0,),
    "sym_id": (0,),
    "target_feat": (0,),
    "template_aatype": (1,),
    "template_all_atom_mask": (1,),
    "template_all_atom_positions": (1,),
    "template_alt_torsion_angles_sin_cos": (1,),
    "template_pseudo_beta": (1,),
    "template_pseudo_beta_mask": (1,),
    "template_torsion_angles_mask": (1,),
    "template_torsion_angles_sin_cos": (1,),
    "true_msa": (1,),
}


def _stack_of2_cycle_batches(
    item_batches: list[dict[str, torch.Tensor]],
    *,
    target_tokens: int,
) -> dict[str, torch.Tensor]:
    """Pad and stack ``B`` unbatched per-cycle OpenFold2 dicts into one ``[B, ...]`` batch."""
    common_keys = set(item_batches[0].keys())
    for item in item_batches[1:]:
        common_keys &= set(item.keys())
    stacked: dict[str, torch.Tensor] = {}
    for key in sorted(common_keys):
        vals = [item[key] for item in item_batches]
        if not all(isinstance(v, torch.Tensor) for v in vals):
            continue
        first = vals[0]
        if first.ndim == 0:
            stacked[key] = torch.stack(vals, dim=0)
            continue
        target_dims = [max(int(v.shape[d]) for v in vals) for d in range(first.ndim)]
        for ax in _OF2_CYCLE_RES_AXES.get(key, ()):
            if ax < len(target_dims):
                target_dims[ax] = max(target_dims[ax], target_tokens)
        target_shape = tuple(target_dims)
        padded = [_pad_of2_cycle_tensor(v, target_shape) for v in vals]
        stacked[key] = torch.stack(padded, dim=0).contiguous()
    return stacked


def _template_msa_row_count(feats: dict[str, torch.Tensor], *, is_multimer: bool) -> int | None:
    """Resolve a safe template prefix outside capture without trimming pair features."""
    if is_multimer:
        atom_mask = feats.get("template_all_atom_mask")
        # The multimer computes its chi mask inside the template embedder.
        # A row without any atoms cannot contribute a supported chi angle.
        mask = atom_mask.bool().any(dim=-1) if atom_mask is not None else None
    else:
        torsion_mask = feats.get("template_torsion_angles_mask")
        mask = torsion_mask[..., 2] if torsion_mask is not None else None
    if mask is None:
        return None
    msa_mask = feats.get("msa_mask")
    seq_mask = feats.get("seq_mask")
    if msa_mask is not None and seq_mask is not None:
        if bool((seq_mask.bool() & ~msa_mask.bool().any(dim=-2)).any().item()):
            return None
    n_rows = mask.shape[-2]
    if n_rows == 0:
        return 0
    row_support = mask.bool().any(dim=-1).reshape(-1, n_rows).any(dim=0)
    indices = torch.arange(1, n_rows + 1, device=mask.device)
    return int(torch.where(row_support, indices, 0).amax().item())


class OpenFold2(nn.Module, OptimizedModuleSetterMixin):
    GRAPH_REGIONS = {"trunk": "trunk_graph", "structure": "structure_graph"}

    def __init__(self, config: BaseConfig = None, include_load_weights: bool = True, model_name: str | None = None):
        super().__init__()
        self.model_name = model_name or SupMat.OpenFold2_PTM1
        self.config = config or self.get_pretrained_config(self.model_name)
        self.is_multimer = self.config.is_multimer

        if self.is_multimer:
            self.input_embedder = InputEmbedderMultimer(self.config.input_embedder)
        else:
            self.input_embedder = InputEmbedder(self.config.input_embedder)

        self.recycling_embedder = RecyclingEmbedder(self.config.recycling_embedder)

        self.extra_msa_embedder = None
        self.extra_msa_stack = None
        if self.config.enable_extra_msa:
            self.extra_msa_fn = build_extra_msa_feat
            if self.is_multimer:
                self.extra_msa_fn = build_extra_msa_feat_multimer
            self.extra_msa_embedder = ExtraMSAEmbedder(self.config.extra_msa_embedder)
            self.extra_msa_stack = ExtraMSAStack(self.config.trunk.extra_msa_stack)
        self.template_embedder = None
        if self.config.enable_template:
            if self.is_multimer:
                self.template_embedder = TemplateEmbedderMultimer(self.config.template_embedder)
            else:
                self.template_embedder = TemplateEmbedder(self.config.template_embedder)
        self.evoformer = EvoformerStack(self.config.trunk.evoformer_stack)
        self.enable_token_pad = self.config.trunk.enable_token_pad
        # The trunk pads the tokens for these stacks; the templates run unpadded.
        for stack in (self.extra_msa_stack, self.evoformer):
            if stack is not None:
                set_trimul_token_padding(stack, self.enable_token_pad)
        self.structure_module = StructureModule(self.config.structure_module)
        self.aux_heads = AuxiliaryHeads(self.config.confidence_module)
        self.trunk_graph = GraphRegion(self, "_recycle_step", self.config.trunk.graph_optimization_config)
        self.structure_graph = GraphRegion(
            self, "_structure_step", self.config.structure_module.graph_optimization_config
        )
        shared_pool = SharedGraphPool()
        self.trunk_graph.set_shared_graph_pool(shared_pool)
        self.structure_graph.set_shared_graph_pool(shared_pool)

        if include_load_weights:
            self.load_weights()
        replace_with_fused_layernorm(self)

    @clamped_torch_threads()
    def load_weights(self, weights: dict = None):
        if weights is None:
            logger.info("Input weights is None, try to load weights from hubs")
            weights = load_weights_from_hubs(name=self.model_name)

        input_embedder_weights = convert_hf_input_embedder_torch(
            config=self.config.input_embedder, weights=weights, model_name=self.model_name
        )
        self.input_embedder.load_weights(input_embedder_weights)

        recycling_embedder_weights = convert_hf_recycling_embedder_torch(
            config=self.config.recycling_embedder, weights=weights, model_name=self.model_name
        )
        self.recycling_embedder.load_weights(recycling_embedder_weights)

        if self.config.enable_extra_msa:
            extra_msa_embedder_weights = convert_hf_extra_msa_embedder_torch(
                config=self.config.extra_msa_embedder, weights=weights, model_name=self.model_name
            )
            self.extra_msa_embedder.load_weights(extra_msa_embedder_weights)
            extra_msa_stack_weights = convert_hf_extra_msa_stack_torch(
                config=self.config.trunk.extra_msa_stack, weights=weights, model_name=self.model_name
            )
            self.extra_msa_stack.load_weights(extra_msa_stack_weights)

        if self.config.enable_template:
            if self.is_multimer:
                template_embedder_weights = convert_hf_template_embedder_multimer_torch(
                    config=self.config.template_embedder, weights=weights, model_name=self.model_name
                )
            else:
                template_embedder_weights = convert_hf_template_embedder_torch(
                    config=self.config.template_embedder, weights=weights, model_name=self.model_name
                )
            self.template_embedder.load_weights(template_embedder_weights)

        evoformer_weights = convert_hf_evoformer_torch(
            config=self.config.trunk.evoformer_stack, weights=weights, model_name=self.model_name
        )
        self.evoformer.load_weights(evoformer_weights)

        structure_module_weights = convert_hf_structure_module_torch(
            self.config.structure_module, weights=weights, model_name=self.model_name
        )

        self.structure_module.load_weights(structure_module_weights)

        aux_heads_weights = convert_hf_confidence_module_torch(
            self.config.confidence_module, weights=weights, model_name=self.model_name
        )
        self.aux_heads.load_weights(aux_heads_weights)
        # The component loaders above do not reach these regions; drop graphs over the old weights.
        self.trunk_graph.reset()
        self.structure_graph.reset()

    @staticmethod
    def get_pretrained_config(model_name: str = SupMat.OpenFold2_PTM1) -> BaseConfig:
        config_class = PRETRAINED_CONFIG_REGISTRY.get(model_name)
        if config_class is None:
            raise ValueError(f"OpenFold2 pretrained config not found for model name: {model_name}")
        config = config_class()
        tri_backend = auto_select_triangle_attention_backend(torch.bfloat16)
        config.trunk.set_triangle_attention_backend(tri_backend)
        if config.enable_extra_msa:
            config.trunk.extra_msa_stack.set_dtype(torch.bfloat16)
        if config.enable_template:
            if not config.is_multimer:
                config.template_embedder.template_pointwise_attention.set_dtype(torch.bfloat16)
                config.template_embedder.template_pointwise_attention.set_triangle_attention_backend(tri_backend)
            config.template_embedder.template_pair_stack.set_dtype(torch.bfloat16)
            config.template_embedder.template_pair_stack.set_triangle_attention_backend(tri_backend)
        config.trunk.evoformer_stack.set_dtype(torch.bfloat16)
        return config

    def get_current_batch(self, feed_dict: dict[str, torch.Tensor], cycle_no: int = 0) -> dict[str, torch.Tensor]:
        fetch_current_batch = lambda t: t[..., cycle_no]
        ret = tensor_tree_map(fetch_current_batch, feed_dict)
        return ret

    def get_module_feed_dict(self, feed_dict: dict[str, torch.Tensor], module_name: str) -> dict[str, Any]:
        if module_name == "input_embedder":
            ret = {
                "target_feat": feed_dict["target_feat"],
                "residue_index": feed_dict["residue_index"],
                "msa_feat": feed_dict["msa_feat"],
            }
            if self.is_multimer:
                ret.update(
                    {
                        "asym_id": feed_dict["asym_id"],
                        "entity_id": feed_dict["entity_id"],
                        "sym_id": feed_dict["sym_id"],
                    }
                )
            return ret
        elif module_name == "extra_msa_feat":
            ret = {
                "extra_msa": feed_dict["extra_msa"],
            }
            if not self.is_multimer:
                ret.update(
                    {
                        "extra_has_deletion": feed_dict["extra_has_deletion"],
                        "extra_deletion_value": feed_dict["extra_deletion_value"],
                    }
                )
            else:
                ret.update(
                    {
                        "extra_deletion_matrix": feed_dict["extra_deletion_matrix"],
                    }
                )
            return ret
        else:
            raise ValueError(f"Module name {module_name} not supported")

    def embed_templates(
        self,
        feats: dict[str, torch.Tensor],
        z: torch.Tensor,
        pair_mask: torch.Tensor,
        templ_dim: int,
        is_template_present: bool | None = None,
        template_mask_any: bool = True,
    ) -> dict[str, torch.Tensor]:

        skip_template_pair_stack = self.config.skip_template_pair_stack
        if is_template_present is None and "is_template_present" in feats:
            val = feats["is_template_present"]
            # Tensor may be 0-D or [B] depending on executor (Ray batches);
            # ``not tensor`` raises on multi-element tensors. Reduce to bool:
            # any sample with a template ⇒ cannot skip.
            if torch.is_tensor(val):
                is_template_present = bool(val.any().item()) if val.numel() else False
            else:
                is_template_present = bool(val)
        elif is_template_present is None:
            is_template_present = True
        if not is_template_present:
            # Force to skip the template pair stack for multimer if no template is present.
            skip_template_pair_stack = True

        template_feats = {k: v for k, v in feats.items() if k.startswith("template_")}
        logger.debug(f"skip_template_pair_stack: {skip_template_pair_stack}, is_multimer: {self.is_multimer}")
        if self.is_multimer:
            asym_id = feats["asym_id"]
            multichain_mask_2d = asym_id[..., None] == asym_id[..., None, :]
            template_embeds = self.template_embedder(
                template_feats,
                z,
                pair_mask,
                templ_dim,
                multichain_mask_2d=multichain_mask_2d,
                skip_template_pair_stack=skip_template_pair_stack,
            )
            feats["template_torsion_angles_mask"] = template_embeds["template_mask"]
        else:
            template_embeds = self.template_embedder(
                template_feats,
                z,
                pair_mask,
                templ_dim,
                skip_template_pair_stack=skip_template_pair_stack,
                template_mask_any=template_mask_any,
                cached_template_pair_stack=feats.get("_cached_template_pair_stack"),
                cached_template_single=feats.get("_cached_template_single"),
            )
        return template_embeds

    def template_mask_any(self, feats: dict[str, torch.Tensor]) -> bool:
        """Whether any monomer ``template_mask`` entry is set; one host read.

        ``is_template_present`` derives from resolved template atoms and can
        be false while ``template_mask`` is set, so it cannot certify a zero
        pair embedding.
        """
        if not self.config.enable_template or self.is_multimer or "template_mask" not in feats:
            return True
        return bool(feats["template_mask"].any())

    def tolerance_reached(self, prev_pos, next_pos, mask, eps=1e-8) -> bool:
        """
        Early stopping criteria based on criteria used in
        AF2Complex: https://www.nature.com/articles/s41467-022-29394-2
        Args:
          prev_pos: Previous atom positions in atom37/14 representation
          next_pos: Current atom positions in atom37/14 representation
          mask: 1-D sequence mask
          eps: Epsilon used in square root calculation
        Returns:
          Whether to stop recycling early based on the desired tolerance.
        """

        def distances(points):
            """Compute all pairwise distances for a set of points."""
            d = points[..., None, :] - points[..., None, :, :]
            return torch.sqrt(torch.sum(d**2, dim=-1))

        if self.config.recycle_early_stop_tolerance < 0:
            return False

        if prev_pos.ndim == 4:
            return all(
                self.tolerance_reached(prev_pos[b], next_pos[b], mask[b], eps=eps) for b in range(prev_pos.shape[0])
            )

        ca_idx = residue_constants.atom_order["CA"]
        sq_diff = (distances(prev_pos[..., ca_idx, :]) - distances(next_pos[..., ca_idx, :])) ** 2
        mask = mask[..., None] * mask[..., None, :]
        sq_diff = masked_mean(mask=mask, value=sq_diff, dim=list(range(len(mask.shape))))
        diff = torch.sqrt(sq_diff + eps).item()
        return diff <= self.config.recycle_early_stop_tolerance

    def _recycle_step(
        self,
        feats: dict[str, torch.Tensor],
        m_1_prev: torch.Tensor,
        z_prev: torch.Tensor,
        x_prev: torch.Tensor,
        seq_mask: torch.Tensor,
        template_present: bool,
        template_mask_any: bool = True,
        template_msa_rows: int | None = None,
        extra_msa_present: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the recycle trunk; structure generation and host checks stay outside.

        ``template_mask_any=False`` asserts that every ``template_mask`` entry
        is 0, so the monomer template pair embedding is omitted.
        ``extra_msa_present=False`` asserts that every ``extra_msa_mask`` entry
        is 0, so the extra-MSA stack runs its pair ops only.
        """
        # Resolve the template flag before capture and keep template mutations local.
        feats = dict(feats)
        # Prep some features
        batch_dims = feats["target_feat"].shape[:-2]
        no_batch_dims = len(batch_dims)
        pair_mask = seq_mask[..., None] * seq_mask[..., None, :]
        msa_mask = feats["msa_mask"]

        m, z = self.input_embedder(**self.get_module_feed_dict(feats, "input_embedder"))

        pseudo_beta_x_prev = pseudo_beta_fn(feats["aatype"], x_prev, None).to(z)

        m_1_prev_emb, z_prev_emb = self.recycling_embedder(m_1_prev, z_prev, pseudo_beta_x_prev)

        # [*, S_c, N, C_m]
        m[..., 0, :, :] += m_1_prev_emb

        # [*, N, N, C_z]
        z = z + z_prev_emb

        if self.config.enable_template:
            template_embeds = self.embed_templates(
                feats,
                z,
                pair_mask.to(z),
                no_batch_dims,
                is_template_present=template_present,
                template_mask_any=template_mask_any,
            )
            # Absent when every template is masked: the embedding would be exactly zero.
            template_pair_embedding = template_embeds.pop("template_pair_embedding", None)
            if template_pair_embedding is not None:
                z = z + template_pair_embedding

            if "template_single_embedding" in template_embeds and template_msa_rows != 0:
                # [*, S = S_c + S_t, N, C_m]
                template_m = template_embeds["template_single_embedding"][..., :template_msa_rows, :, :]
                m = torch.cat([m, template_m], dim=-3)
                if not self.config.is_multimer:
                    torsion_angles_mask = feats["template_torsion_angles_mask"]
                    template_mask = torsion_angles_mask[..., 2]
                else:
                    template_mask = template_embeds["template_mask"]
                msa_mask = torch.cat([msa_mask, template_mask[..., :template_msa_rows, :]], dim=-2)

        n_true = seq_mask.shape[-1]
        trunk_feats = feats
        if self.enable_token_pad:
            padded, trunk_feats, n_true = pad_trunk_tokens(
                {"m": m, "z": z, "msa_mask": msa_mask, "pair_mask": pair_mask},
                n_true,
                self.config.trunk.token_pad_spec,
                feats,
            )
            m, z, msa_mask, pair_mask = padded["m"], padded["z"], padded["msa_mask"], padded["pair_mask"]

        if self.config.enable_extra_msa:
            a = extra_msa_mask = None
            if extra_msa_present:
                extra_msa_feat = self.extra_msa_fn(**self.get_module_feed_dict(trunk_feats, "extra_msa_feat")).to(
                    self.config.extra_msa_embedder.torch_dtype
                )
                a = self.extra_msa_embedder(extra_msa_feat)
                extra_msa_mask = trunk_feats["extra_msa_mask"].to(m)

            triangle_metadata_cls = get_attention_backend(
                self.config.trunk.extra_msa_stack.triangle_attention_backend
            ).Metadata

            z = self.extra_msa_stack(
                a,
                z,
                msa_mask=extra_msa_mask,
                pair_mask=pair_mask.to(m),
                attn_metadata=triangle_metadata_cls(),
            )

        triangle_metadata_cls = get_attention_backend(
            self.config.trunk.evoformer_stack.triangle_attention_backend
        ).Metadata
        m, z, s = self.evoformer(
            m=m,
            z=z,
            msa_mask=msa_mask.to(m),
            pair_mask=pair_mask.to(m),
            attn_metadata=triangle_metadata_cls(),
        )
        m, z, s = unpad_trunk_tokens(m, z, s, n_true=n_true, kinds=("single_channel", "pair_channel", "single_channel"))

        return m, z, s

    def _structure_step(
        self,
        s: torch.Tensor,
        z: torch.Tensor,
        aatype: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Run the structure module and return its tensor outputs as a tuple for CUDA-graph capture."""
        out = self.structure_module(s, z, aatype, mask=mask)
        return tuple(out[k] for k in _STRUCTURE_OUTPUT_KEYS)

    def iteration(
        self, feats: dict[str, torch.Tensor], prevs: list[torch.Tensor], extra_msa_present: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one trunk and structure iteration with caller-owned recycle state."""
        m_1_prev, z_prev, x_prev = reversed([prevs.pop() for _ in range(3)])
        template_present = feats.get("is_template_present", True)
        if torch.is_tensor(template_present):
            template_present = bool(template_present.any().item()) if template_present.numel() else False
        else:
            template_present = bool(template_present)
        template_mask_any = self.template_mask_any(feats)
        # Pipeline timings and record metadata vary per request but are not
        # trunk inputs. Preserve tensor order and exclude those host values.
        trunk_feats = {key: value for key, value in feats.items() if torch.is_tensor(value)}
        # Resolve support outside capture. Tensor shapes include the row bucket
        # in the graph key, and replay copies new masks even within one bucket.
        template_msa_rows = _template_msa_row_count(trunk_feats, is_multimer=self.is_multimer)
        trunk_feats = _compact_msa_features(trunk_feats, template_msa_rows=template_msa_rows or 0)
        if extra_msa_present and getattr(self.config, "enable_extra_msa", False):
            trunk_feats = _compact_extra_msa_features(trunk_feats)
        else:
            # The pair-only extra-MSA path never reads these rows. Leaving them in
            # the graph input would allocate and refresh a full static copy.
            trunk_feats = {key: value for key, value in trunk_feats.items() if key not in _EXTRA_MSA_ROW_KEYS}
        m, z, s = self.trunk_graph(
            feats=trunk_feats,
            m_1_prev=m_1_prev.contiguous(),
            z_prev=z_prev.contiguous(),
            x_prev=x_prev.contiguous(),
            seq_mask=feats["seq_mask"],
            template_present=template_present,
            template_mask_any=template_mask_any,
            template_msa_rows=template_msa_rows,
            extra_msa_present=extra_msa_present,
        )

        structure_graph = getattr(self, "structure_graph", None)
        if structure_graph is not None:
            struct_tensors = structure_graph(
                s=s.contiguous(),
                z=z.contiguous(),
                aatype=feats["aatype"].contiguous(),
                mask=feats["seq_mask"].to(dtype=s.dtype).contiguous(),
            )
            structure_output = dict(zip(_STRUCTURE_OUTPUT_KEYS, struct_tensors, strict=True))
        else:
            structure_output = self.structure_module(s, z, feats["aatype"], mask=feats["seq_mask"].to(dtype=s.dtype))

        structure_output["pair"] = z

        structure_output["final_atom_positions"] = atom14_to_atom37(structure_output["positions"][-1], feats)
        structure_output["final_atom_mask"] = feats["atom37_atom_exists"]
        structure_output["final_affine_tensor"] = structure_output["frames"][-1]

        early_stop = False
        if self.is_multimer:
            early_stop = self.tolerance_reached(x_prev, structure_output["final_atom_positions"], feats["seq_mask"])

        m_1_prev = m[..., 0, :, :]
        z_prev = z
        x_prev = structure_output["final_atom_positions"]
        n_seq = feats["msa_feat"].shape[-3]
        n_compact = trunk_feats["msa_feat"].shape[-3]
        # Template rows follow the compact clusters, so exclude them before
        # restoring the public cluster shape consumed by the auxiliary head.
        msa = m[..., :n_compact, :, :]
        structure_output["msa"] = F.pad(msa, (0, 0, 0, 0, 0, n_seq - n_compact)) if n_compact < n_seq else msa

        return structure_output, m_1_prev, z_prev, x_prev, early_stop

    def forward(self, feed_dict: dict[str, torch.Tensor], recycling_steps: int = None) -> dict[str, torch.Tensor]:
        """Forward pass for the OpenFold2 model"""
        device = next(self.parameters()).device
        is_batched_lazy = "of2_batched_items" in feed_dict
        is_lazy_recycle = (not is_batched_lazy) and ("of2_num_recycles" in feed_dict)
        if is_batched_lazy:
            batched_items = feed_dict["of2_batched_items"]
            batch_dims = (len(batched_items),)
            n_res = int(
                feed_dict.get(
                    "of2_target_tokens",
                    max(int(item["aatype"].shape[-1]) for item in batched_items),
                )
            )
            num_iters = min(int(item["of2_num_recycles"].item()) for item in batched_items)
        elif is_lazy_recycle:
            batch_dims = feed_dict["aatype"].shape[:-1]
            n_res = feed_dict["aatype"].shape[-1]
            num_iters = int(feed_dict["of2_num_recycles"].item())
        else:
            batch_dims = feed_dict["target_feat"].shape[:-3]
            n_res = feed_dict["target_feat"].shape[-3]
            num_iters = feed_dict["aatype"].shape[-1]
        if recycling_steps is not None:
            num_iters = min(num_iters, recycling_steps)

        if current_graph_stream_slot() == 0:
            regions = [self.trunk_graph]
            structure_graph = getattr(self, "structure_graph", None)
            if structure_graph is not None:
                regions.append(structure_graph)
            _release_unused_graphs(regions, num_tokens=n_res)

        # Match the trunk output dtype (bf16) from cycle 0 onward so cycle 0 shares the exact
        # same CUDA graph signature as recycles 1..N (zeros are bit-identical across fp32/bf16).
        trunk_cfg = getattr(self.config, "trunk", None)
        evo_cfg = getattr(trunk_cfg, "evoformer_stack", None)
        recycle_dtype = getattr(evo_cfg, "torch_dtype", self.config.input_embedder.torch_dtype)
        struct_cfg = getattr(self.config, "structure_module", None)
        struct_dtype = getattr(struct_cfg, "torch_dtype", self.config.input_embedder.torch_dtype)
        # [*, N_res, C_m]
        m_1_prev = torch.zeros(
            (*batch_dims, n_res, self.config.input_embedder.c_m),
            device=device,
            dtype=recycle_dtype,
        )

        # [*, N_res, N_res, C_z]
        z_prev = torch.zeros(
            (*batch_dims, n_res, n_res, self.config.input_embedder.c_z),
            device=device,
            dtype=recycle_dtype,
        )

        # [*, N_res, 3]
        x_prev = torch.zeros(
            (*batch_dims, n_res, residue_constants.atom_type_num, 3),
            device=device,
            dtype=struct_dtype,
        )

        batched_featurizers = None
        cycle_featurizer = None
        if is_batched_lazy:
            ff_mod = importlib.import_module("bionemo_ir.models.openfold2.components.feature_factory")
            gr_mod = importlib.import_module("bionemo_ir.models.openfold2.components.gpu_recycle")
            batched_featurizers = [
                gr_mod.OpenFold2CycleFeaturizer(
                    self.config,
                    item_dict,
                    device=device,
                    monomer_keys=ff_mod._MONOMER_FEATURE_KEYS,
                    multimer_keys=ff_mod._MULTIMER_FEATURE_KEYS,
                )
                for item_dict in feed_dict["of2_batched_items"]
            ]
            extra_msa_present = None
        elif is_lazy_recycle:
            ff_mod = importlib.import_module("bionemo_ir.models.openfold2.components.feature_factory")
            gr_mod = importlib.import_module("bionemo_ir.models.openfold2.components.gpu_recycle")
            cycle_featurizer = gr_mod.OpenFold2CycleFeaturizer(
                self.config,
                feed_dict,
                device=device,
                monomer_keys=ff_mod._MONOMER_FEATURE_KEYS,
                multimer_keys=ff_mod._MULTIMER_FEATURE_KEYS,
            )
            extra_msa_present = None
        else:
            # One host read for every cycle: whether any extra-MSA entry is unmasked.
            extra_msa_present = [True] * num_iters
            if self.config.enable_extra_msa:
                extra_msa_mask = feed_dict["extra_msa_mask"]
                extra_msa_present = extra_msa_mask.reshape(-1, extra_msa_mask.shape[-1]).any(dim=0).tolist()

        # Monomer template pair-stack and torsion-angle embeddings are recycle-invariant
        # (independent of recycled z); precompute them once on cycle 0 and reuse across cycles.
        cached_template_pair_stack: torch.Tensor | None = None
        cached_template_single: torch.Tensor | None = None
        cache_monomer_templates = (
            not self.is_multimer and self.config.enable_template and num_iters > 1 and not torch.is_grad_enabled()
        )

        prevs = [m_1_prev, z_prev, x_prev]
        num_recycles = 0
        model_prediction = {}
        batch: dict[str, torch.Tensor] = {}
        for cycle_no in range(num_iters):
            if batched_featurizers is not None or cycle_featurizer is not None:
                batch = (
                    _stack_of2_cycle_batches([f.next_cycle() for f in batched_featurizers], target_tokens=n_res)
                    if batched_featurizers is not None
                    else cycle_featurizer.next_cycle()
                )
                cycle_extra_present = (
                    bool(batch["extra_msa_mask"].any().item())
                    if (self.config.enable_extra_msa and "extra_msa_mask" in batch)
                    else True
                )
            else:
                batch = self.get_current_batch(feed_dict, cycle_no)
                cycle_extra_present = extra_msa_present[cycle_no]

            if cache_monomer_templates and "template_aatype" in batch and "template_mask" in batch:
                if cycle_no == 0:
                    t_present = batch.get("is_template_present", True)
                    if torch.is_tensor(t_present):
                        t_present = bool(t_present.any().item()) if t_present.numel() else False
                    else:
                        t_present = bool(t_present)
                    skip_tps = self.config.skip_template_pair_stack or (not t_present)
                    template_feats = {k: v for k, v in batch.items() if k.startswith("template_")}
                    if self.template_mask_any(batch):
                        seq_mask = batch["seq_mask"]
                        pair_mask = (seq_mask[..., None] * seq_mask[..., None, :]).to(
                            dtype=self.config.input_embedder.torch_dtype
                        )
                        templ_dim = len(batch["target_feat"].shape[:-2])
                        cached_template_pair_stack = self.template_embedder.embed_pair_stack(
                            template_feats,
                            pair_mask,
                            templ_dim,
                            skip_tps,
                            target_dtype=self.config.input_embedder.torch_dtype,
                        )
                    if self.template_embedder.config.embed_angles:
                        cached_template_single = self.template_embedder.embed_single(template_feats)
                if cached_template_pair_stack is not None or cached_template_single is not None:
                    batch = dict(batch)
                    if cached_template_pair_stack is not None:
                        batch["_cached_template_pair_stack"] = cached_template_pair_stack
                    if cached_template_single is not None:
                        batch["_cached_template_single"] = cached_template_single

            structure_output, m_1_prev, z_prev, x_prev, early_stop = self.iteration(
                batch, prevs, extra_msa_present=cycle_extra_present
            )
            prevs = [m_1_prev, z_prev, x_prev]
            num_recycles += 1
            if early_stop:
                break
        model_prediction["num_recycles"] = torch.tensor(num_recycles, device=device)
        model_prediction.update(structure_output)

        if "asym_id" in batch:
            model_prediction["asym_id"] = batch["asym_id"]

        aux_inputs = {**model_prediction, "seq_mask": batch["seq_mask"]} if "seq_mask" in batch else model_prediction
        model_prediction.update(self.aux_heads(aux_inputs))

        return model_prediction
