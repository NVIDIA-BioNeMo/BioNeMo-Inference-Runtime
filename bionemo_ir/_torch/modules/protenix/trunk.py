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
"""Protenix recycling trunk (template embedder + MSA module + pairformer)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from bionemo_ir._torch.attention_backend import AttentionMetadata
from bionemo_ir._torch.attention_backend.utils import PrecomputedPairMasks, precompute_pair_masks
from bionemo_ir._torch.graph_optimization.region import GraphRegion
from bionemo_ir._torch.layers.linear import Linear
from bionemo_ir._torch.layers.token_padding import pad_trunk_tokens, unpad_trunk_tokens
from bionemo_ir._torch.layers.transformers.msa_module import MSAModuleStack
from bionemo_ir._torch.layers.transformers.pairformer import PairformerModule
from bionemo_ir._torch.layers.triangle_nodes import set_trimul_token_padding
from bionemo_ir._torch.modules.protenix.summary import logits_to_score
from bionemo_ir._torch.modules.protenix.template import ProtenixTemplateEmbedder
from bionemo_ir.configs import BaseConfig
from bionemo_ir.utils import str_dtype_to_torch

# The gap's index in the MSA's restype encoding.
MSA_GAP_INDEX = 31


class ProtenixMSAModule(nn.Module):
    """Protenix MSA module (AF3 Algorithm 8).

    Feature embedding (one-hot MSA + deletion -> ``linear_no_bias_m``, plus
    ``linear_no_bias_s``) then shared :class:`MSAModuleStack`. With
    ``sample_rows``, each call keeps a random subset of MSA rows, as the
    release does at inference.
    """

    # OSS Algorithm 8 raw MSA feature widths (concat order feeds linear_no_bias_m).
    input_feature: dict[str, int] = {
        "msa": 32,
        "has_deletion": 1,
        "deletion_value": 1,
    }

    def __init__(self, config: BaseConfig) -> None:
        super().__init__()
        self.config = config
        self.n_blocks = config.no_blocks
        self.c_m = config.c_m
        self.dtype = config.torch_dtype

        self.linear_no_bias_m = Linear(
            config.msa_input_dim, self.c_m, bias=False, dtype=self.dtype, skip_create_weights=config.skip_create_weights
        )
        self.linear_no_bias_s = Linear(
            config.c_s_inputs, self.c_m, bias=False, dtype=self.dtype, skip_create_weights=config.skip_create_weights
        )
        self.msa_stack = MSAModuleStack(config)

    @staticmethod
    def _valid_rows(features: dict[str, Any]) -> list[torch.Tensor] | None:
        mask = features.get("msa_mask")
        if mask is None:
            return None
        return [item.any(dim=-1).nonzero().flatten() for item in mask.bool()]

    def _sample_rows(
        self,
        input_feature_dict: dict[str, Any],
        generator: torch.Generator | None,
        row_generator: torch.Generator | None = None,
        *,
        valid_rows: list[torch.Tensor] | None = None,
        item_generators: list[tuple[torch.Generator | None, torch.Generator | None]] | None = None,
        n_tokens: int | None = None,
        token_mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Keep the first ``k ~ U[1, N_msa]`` rows of a random permutation, capped at ``sample_cutoff``.

        Mirrors the release's ``sample_msa_feature_dict_random_without_replacement``
        with the ``random`` strategy and a lower bound of one row. Every call gathers
        ``min(N_msa, sample_cutoff)`` rows and masks those past ``k`` in
        ``msa_row_mask``, so the depth stays fixed and a captured recycle replays.

        With ``sample_valid_first`` (OpenDDE's ``subsample_msa_feature_dict_valid_first``)
        every gathered row is kept: a random permutation, rows with any valid
        ``msa_mask`` entry ahead of the others, cut at ``sample_cutoff``. When
        ``msa_mask`` is absent or all true (across active unpadded columns), a
        row is valid if any active unpadded token is not a gap.
        """
        msa = input_feature_dict["msa"]
        names = list(self.input_feature)
        if "msa_mask" in input_feature_dict:
            names.append("msa_mask")

        if self.config.sample_valid_first:
            n = msa.shape[-2]
            depth = min(n, self.config.sample_cutoff)
            device = msa.device
            mask_tensor = input_feature_dict.get("msa_mask")
            # Ignore trailing 8-alignment and caller token_mask padding when deciding row validity:
            # padding fills msa with 0 (not MSA_GAP_INDEX) and msa_mask with False.
            msa_true = msa if n_tokens is None else msa[..., :n_tokens]
            mask_true = (
                None if mask_tensor is None else (mask_tensor if n_tokens is None else mask_tensor[..., :n_tokens])
            )
            active_cols = None
            if token_mask is not None:
                active_cols = (token_mask if n_tokens is None else token_mask[..., :n_tokens]).to(
                    device=device, dtype=torch.bool
                )
            if msa.ndim == 2 or msa.shape[0] == 1:
                rows_rng = generator if device.type == "cpu" and row_generator is None else row_generator
                rows = torch.randperm(n, device=device, generator=rows_rng)
                non_gap = (msa_true != MSA_GAP_INDEX).reshape(-1, n, msa_true.shape[-1])
                cols = None if active_cols is None else active_cols.reshape(-1, 1, msa_true.shape[-1])
                if cols is not None:
                    non_gap = non_gap & cols
                valid = non_gap.any(-1).any(0)
                if mask_true is not None:
                    # An all-true mask on active columns says nothing, so gap-only rows stay invalid; no host sync.
                    mask_bool = mask_true.reshape(-1, n, mask_true.shape[-1]).bool()
                    all_true = mask_bool.all() if cols is None else (mask_bool | ~cols).all()
                    any_true = (mask_bool if cols is None else (mask_bool & cols)).any(-1).any(0)
                    valid = torch.where(all_true, valid, any_true)
                rows = rows[torch.argsort((~valid[rows]).to(torch.int8), stable=True)][:depth]
                sampled = {name: input_feature_dict[name].index_select(-2, rows) for name in names}
                row_mask = torch.ones(depth, dtype=torch.bool, device=device)
                return {**input_feature_dict, **sampled, "msa_row_mask": row_mask}

            selections = []
            for i in range(msa.shape[0]):
                counts_rng, rows_rng = (generator, row_generator) if item_generators is None else item_generators[i]
                if device.type == "cpu" and rows_rng is None:
                    rows_rng = counts_rng
                rows = torch.randperm(n, device=device, generator=rows_rng)
                cols_i = None if active_cols is None else active_cols[i].unsqueeze(0)
                non_gap_i = msa_true[i] != MSA_GAP_INDEX
                if cols_i is not None:
                    non_gap_i = non_gap_i & cols_i
                valid_i = non_gap_i.any(-1)
                if mask_true is not None:
                    mask_i = mask_true[i].bool()
                    all_true_i = mask_i.all() if cols_i is None else (mask_i | ~cols_i).all()
                    any_true_i = (mask_i if cols_i is None else (mask_i & cols_i)).any(-1)
                    valid_i = torch.where(all_true_i, valid_i, any_true_i)
                selections.append(rows[torch.argsort((~valid_i[rows]).to(torch.int8), stable=True)][:depth])
            rows_batch = torch.stack(selections)
            sampled = {
                name: input_feature_dict[name].gather(1, rows_batch[..., None].expand(-1, -1, msa.shape[-1]))
                for name in names
            }
            row_mask = torch.ones((msa.shape[0], depth), dtype=torch.bool, device=device)
            return {**input_feature_dict, **sampled, "msa_row_mask": row_mask}

        if valid_rows is None:
            valid_rows = self._valid_rows(input_feature_dict)

        def sample(n: int, counts_rng: torch.Generator | None, rows_rng: torch.Generator | None):
            if msa.device.type == "cpu" and rows_rng is None:
                rows_rng = counts_rng
            count = int(torch.randint(min(1, n), n + 1, (1,), generator=counts_rng))
            rows = torch.randperm(n, device=msa.device, generator=rows_rng)[: self.config.sample_cutoff]
            return rows, torch.arange(rows.numel(), device=msa.device) < count

        if valid_rows is None:
            rows, mask = sample(msa.shape[-2], generator, row_generator)
            sampled = {name: input_feature_dict[name].index_select(-2, rows) for name in names}
            return {**input_feature_dict, **sampled, "msa_row_mask": mask}

        depth = min(msa.shape[1], max(1, min(max(v.numel() for v in valid_rows), self.config.sample_cutoff)))
        selections, masks = [], []
        for i, valid in enumerate(valid_rows):
            rngs = (generator, row_generator) if item_generators is None else item_generators[i]
            perm, keep = sample(valid.numel(), *rngs)
            # For rectangular batches, repeat a real row in filler slots and mask it out.
            rows = valid[perm]
            if rows.numel() < depth:
                filler = rows[:1] if rows.numel() else rows.new_zeros(1)
                rows = torch.cat((rows, filler.expand(depth - rows.numel())))
            selections.append(rows)
            masks.append(F.pad(keep, (0, depth - perm.numel())))
        rows = torch.stack(selections)
        sampled = {
            name: input_feature_dict[name].gather(1, rows[..., None].expand(-1, -1, msa.shape[-1])) for name in names
        }
        for i, valid in enumerate(valid_rows):
            if not valid.numel():
                for value in sampled.values():
                    value[i].zero_()
        return {**input_feature_dict, **sampled, "msa_row_mask": masks[0] if len(masks) == 1 else torch.stack(masks)}

    def _embed_msa(self, input_feature_dict: dict[str, Any], s_inputs: torch.Tensor) -> torch.Tensor:
        """Build the MSA embedding ``m`` ``[B, N_msa, N_token, c_m]``."""
        msa = input_feature_dict["msa"].long()
        target_shape = msa.shape
        linear = self.linear_no_bias_m
        weight = linear.weight

        # one_hot(msa, 32) @ W == embedding(msa, W.T). Accumulate deletion
        # columns directly — avoids int64 one-hot and concat bf16 [B,S,N,34].
        symbol_cols = self.input_feature["msa"]
        m = F.embedding(msa, weight[:, :symbol_cols].t())
        for offset, name in enumerate(("has_deletion", "deletion_value")):
            feature = input_feature_dict[name].reshape(*target_shape, self.input_feature[name]).to(weight.dtype)
            m.addcmul_(feature, weight[:, symbol_cols + offset])

        m.add_(self.linear_no_bias_s(s_inputs.to(self.dtype)).unsqueeze(1))
        return m

    def build_pair_masks(self, pair_mask: torch.Tensor) -> PrecomputedPairMasks | None:
        """Precompute pair-stack triangle-attention mask bias (reuse every cycle)."""
        if self.n_blocks < 1:
            return None
        block = self.msa_stack.blocks[0]
        return precompute_pair_masks(
            block.triangle_attn_backend, pair_mask.to(self.dtype), inf=block.inf, dtype=block.dtype
        )

    def forward(
        self,
        input_feature_dict: dict[str, Any],
        z: torch.Tensor,
        s_inputs: torch.Tensor,
        pair_mask: torch.Tensor | None = None,
        msa_mask: torch.Tensor | None = None,
        attn_metadata: AttentionMetadata | None = None,
        precomputed_masks: PrecomputedPairMasks | None = None,
        generator: torch.Generator | None = None,
        row_generator: torch.Generator | None = None,
        sample_rows: bool = True,
    ) -> torch.Tensor:
        """Update pair ``z`` via MSA feature embed + :class:`MSAModuleStack`.

        Args:
            input_feature_dict: ``msa`` ``[B, N_msa, N_token]``,
                ``has_deletion`` / ``deletion_value`` ``[B, N_msa, N_token]``
            z: ``[B, N_token, N_token, c_z]``
            s_inputs: ``[B, N_token, c_s_inputs]``
            generator: CPU generator for MSA row sampling; ``None`` uses the global RNG.
            row_generator: Feature-device generator for the row permutation.
            sample_rows: Sample rows unless the caller already sampled them.

        Returns:
            ``[B, N_token, N_token, c_z]`` updated pair (unchanged if no MSA)
        """
        if self.n_blocks < 1 or "msa" not in input_feature_dict:
            return z

        if self.config.sample_rows and sample_rows:
            if msa_mask is not None:
                input_feature_dict = {**input_feature_dict, "msa_mask": msa_mask}
            input_feature_dict = self._sample_rows(input_feature_dict, generator, row_generator)
        msa_mask = input_feature_dict.get("msa_mask", msa_mask)
        m = self._embed_msa(input_feature_dict, s_inputs)
        if msa_mask is None:
            msa_mask = m.new_ones(m.shape[:-1])
        else:
            msa_mask = msa_mask.to(m.dtype)
        row_mask = input_feature_dict.get("msa_row_mask")
        if row_mask is not None:
            # OPM excludes unsampled rows.
            msa_mask = msa_mask * row_mask.to(msa_mask.dtype).unsqueeze(-1)
        if pair_mask is None:
            pair_mask = z.new_ones(z.shape[:-1])
        out = self.msa_stack(m, z, msa_mask, pair_mask, attn_metadata, precomputed_masks=precomputed_masks)
        return out.to(z.dtype)


class ProtenixTrunk(nn.Module):
    """Protenix recycling trunk (OSS ``Protenix`` Lines 7-13).

    Each cycle: re-project recycled ``z``, optional template, MSA, project
    recycled ``s``, pairformer. Owns template embedder, MSA module, pairformer.
    """

    def __init__(self, config: BaseConfig) -> None:
        super().__init__()
        self.config = config
        self.n_cycle = config.n_cycle
        # AF2Complex-style recycle early stop: tolerance is read live from
        # ``config.recycle_early_stop_tolerance`` in forward (0 disables), so a
        # caller can toggle arms on one built model. ``recycle_stop_pass``
        # records the cycles the last forward actually ran (engagement evidence).
        self.recycle_stop_pass: int | None = None
        # Gate template in the recycling loop (OSS default inference uses
        # use_template=false). Module + weights still built/loaded.
        self.use_template = getattr(config, "use_template", False)
        c_s, c_z = config.c_s, config.c_z
        dtype = config.torch_dtype
        self.dtype = dtype
        self.pair_state_dtype = str_dtype_to_torch(config.pair_state_dtype)

        self.template_embedder = ProtenixTemplateEmbedder(config.template_embedder_config)
        self.msa_module = ProtenixMSAModule(config.msa_module_config)
        self.pairformer_stack = PairformerModule(config.pairformer_config)
        self.pairformer_dtype = config.pairformer_config.torch_dtype
        self.enable_token_pad = config.pairformer_config.enable_token_pad
        self.token_pad_spec = config.token_pad_spec

        self.layernorm_z_cycle = nn.LayerNorm(c_z, eps=config.norm_epsilon, dtype=dtype)
        self.linear_no_bias_z_cycle = Linear(
            c_z, c_z, bias=False, dtype=dtype, skip_create_weights=config.skip_create_weights
        )
        self.layernorm_s = nn.LayerNorm(c_s, eps=config.norm_epsilon, dtype=dtype)
        self.linear_no_bias_s = Linear(
            c_s, c_s, bias=False, dtype=dtype, skip_create_weights=config.skip_create_weights
        )
        # forward() pads the tokens before any stack runs.
        set_trimul_token_padding(self, self.enable_token_pad)
        self.graph = GraphRegion(self, "_recycle_step", config.graph_optimization_config)

    @staticmethod
    def _recycle_movement(expected: torch.Tensor, prev_expected: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
        """Per-item masked RMS movement of the distogram's expected distances.

        Returns a ``[B]`` tensor: each batch item is judged on its own
        movement, so a converged structure cannot hide an unconverged one in
        a batched forward (a batch-scalar average would stop every item once
        the average converges). ``pair_mask`` ``[B, N, N]`` weights each pair
        once and excludes padded pairs; with every pair valid this reduces to
        the plain RMS movement over all pairs.
        """
        mask = pair_mask.to(expected.dtype)
        sq_diff = (expected - prev_expected).square() * mask
        return torch.sqrt(sq_diff.sum(dim=(-2, -1)) / mask.sum(dim=(-2, -1)).clamp(min=1.0))

    def forward(
        self,
        input_feature_dict: dict[str, Any],
        s_inputs: torch.Tensor,
        s_init: torch.Tensor,
        z_init: torch.Tensor,
        pair_mask: torch.Tensor | None = None,
        token_mask: torch.Tensor | None = None,
        attn_metadata: AttentionMetadata | None = None,
        num_cycles: int | None = None,
        generator: torch.Generator | None = None,
        row_generator: torch.Generator | None = None,
        distogram_head: nn.Module | None = None,
        distogram_bins: tuple[float, float, int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run ``n_cycle`` recycling iterations; return trunk ``(s, z)``.

        Args:
            s_inputs: ``[B, N_token, c_s_inputs]``
            s_init: ``[B, N_token, c_s]``
            z_init: ``[B, N_token, N_token, c_z]``
            num_cycles: override ``config.n_cycle`` when set
            generator: CPU generator for per-cycle MSA row sampling
            row_generator: Feature-device generator for row permutations.
            distogram_head: the model's distogram head; required for recycle
                early stop (``config.recycle_early_stop_tolerance > 0``). The
                caller passes it only when early stop is enabled, so the
                disabled path stays exactly the fixed ``n_cycle`` loop.
            distogram_bins: ``(min_bin, max_bin, no_bins)`` of the distogram
                head (the confidence summary's ``distogram_bins``).

        Returns:
            ``s`` ``[B, N_token, c_s]``, ``z`` ``[B, N_token, N_token, c_z]``
        """
        # Persistent pair state in configured storage dtype (fp32 default;
        # bf16 opt-in). Recycling/template projections stay in self.dtype.
        z_init = z_init.to(self.pair_state_dtype)
        if pair_mask is None:
            pair_mask = z_init.new_ones(z_init.shape[:-1])
        if token_mask is None:
            token_mask = s_init.new_ones(s_init.shape[:-1])

        n_true = z_init.shape[1]
        if self.enable_token_pad:
            padded, input_feature_dict, n_true = pad_trunk_tokens(
                {
                    "s_inputs": s_inputs,
                    "s_init": s_init,
                    "z_init": z_init,
                    "pair_mask": pair_mask,
                    "token_mask": token_mask,
                },
                n_true,
                self.token_pad_spec,
                input_feature_dict,
            )
            s_inputs, s_init, z_init, pair_mask, token_mask = (
                padded["s_inputs"],
                padded["s_init"],
                padded["z_init"],
                padded["pair_mask"],
                padded["token_mask"],
            )
        z = torch.zeros_like(z_init)
        s = torch.zeros_like(s_init)

        msa_precomputed = self.msa_module.build_pair_masks(pair_mask)
        use_template = (
            self.use_template and self.template_embedder.n_blocks > 0 and "template_aatype" in input_feature_dict
        )
        # Template features do not change across cycles, so find the duplicates once.
        template_representatives = (
            self.template_embedder.template_representatives(input_feature_dict) if use_template else None
        )

        msa_mask_tensors = (
            (msa_precomputed.pair_mask, msa_precomputed.mask_bias, msa_precomputed.mask_bias_transposed)
            if msa_precomputed is not None
            else None
        )
        cycle_features = {
            name: value
            for name, value in input_feature_dict.items()
            if name in ("msa", "msa_mask", "has_deletion", "deletion_value", "asym_id") or name.startswith("template_")
        }

        n_cycle = self.n_cycle if num_cycles is None else num_cycles
        valid_rows = None if self.msa_module.config.sample_valid_first else self.msa_module._valid_rows(cycle_features)
        if valid_rows is not None:
            n_items = len(valid_rows)
        elif self.msa_module.config.sample_valid_first and "msa" in cycle_features and cycle_features["msa"].ndim == 3:
            n_items = cycle_features["msa"].shape[0]
        else:
            n_items = 0
        item_generators = None
        if n_items > 1:
            # Each request follows its standalone RNG stream across recycle cycles.
            item_generators = [
                (
                    generator.clone_state() if generator is not None else None,
                    row_generator.clone_state() if row_generator is not None else None,
                )
                for _ in range(n_items)
            ]
        prev_expected = None
        cycles_run = n_cycle
        stop_tolerance = self.config.recycle_early_stop_tolerance
        stop_enabled = stop_tolerance > 0 and distogram_head is not None and distogram_bins is not None
        for cycle in range(n_cycle):
            sampled_features = cycle_features
            if self.msa_module.n_blocks > 0 and self.msa_module.config.sample_rows and "msa" in cycle_features:
                # CPU sampling must stay outside graph capture.
                sampled_features = self.msa_module._sample_rows(
                    cycle_features,
                    generator,
                    row_generator,
                    valid_rows=valid_rows,
                    item_generators=item_generators,
                    n_tokens=n_true,
                    token_mask=token_mask,
                )
            s, z = self.graph(
                s=s,
                z=z,
                s_init=s_init,
                z_init=z_init,
                s_inputs=s_inputs,
                input_feature_dict=sampled_features,
                pair_mask=pair_mask,
                token_mask=token_mask,
                attn_metadata=attn_metadata,
                msa_mask_tensors=msa_mask_tensors,
                template_representatives=template_representatives,
            )
            if stop_enabled and cycle + 1 < n_cycle:
                # AF2Complex-style early stop (openfold2 ``tolerance_reached``
                # dialect): stop when two consecutive cycles move the
                # distogram's expected pair distances by at most the tolerance.
                # Runs outside the captured region; ``logits_to_score`` reads
                # the cached device bin centers. The last cycle is skipped:
                # its metric could only confirm a stop that is the natural
                # loop end anyway.
                expected = logits_to_score(distogram_head(z), *distogram_bins)
                if prev_expected is not None:
                    movement = self._recycle_movement(expected, prev_expected, pair_mask)
                    if bool((movement <= stop_tolerance).all()):
                        cycles_run = cycle + 1
                        break
                prev_expected = expected
        self.recycle_stop_pass = cycles_run
        s, z = unpad_trunk_tokens(s, z, n_true=n_true)
        return s, z

    def _recycle_step(
        self,
        *,
        s: torch.Tensor,
        z: torch.Tensor,
        s_init: torch.Tensor,
        z_init: torch.Tensor,
        s_inputs: torch.Tensor,
        input_feature_dict: dict[str, torch.Tensor],
        pair_mask: torch.Tensor,
        token_mask: torch.Tensor,
        attn_metadata: AttentionMetadata | None,
        msa_mask_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
        template_representatives: list[int] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run a recycle using tensor-only precomputed masks that replay refreshes."""
        precomputed = PrecomputedPairMasks(*msa_mask_tensors) if msa_mask_tensors is not None else None
        z = self.linear_no_bias_z_cycle(self.layernorm_z_cycle(z.to(self.dtype)))
        z.add_(z_init)
        if template_representatives is not None:
            z.add_(self.template_embedder(input_feature_dict, z, pair_mask, template_representatives))
        z = self.msa_module(
            input_feature_dict,
            z.to(self.pair_state_dtype),
            s_inputs,
            pair_mask=pair_mask,
            attn_metadata=attn_metadata,
            precomputed_masks=precomputed,
            sample_rows=False,
        )
        s = self.linear_no_bias_s(self.layernorm_s(s))
        s.add_(s_init)
        s_pf, z_pf = self.pairformer_stack(
            s.to(self.pairformer_dtype), z.to(self.pairformer_dtype), token_mask, pair_mask
        )
        return s_pf.to(self.dtype), z_pf.to(self.pair_state_dtype)
