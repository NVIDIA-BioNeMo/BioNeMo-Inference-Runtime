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

"""Protenix atom attention encoder / decoder (AF3 Algorithms 5 / 6)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from bionemo_ir._torch.attention_backend import AttentionMetadata
from bionemo_ir._torch.layers.linear import Linear, WeightMode, WeightsLoadingConfig
from bionemo_ir._torch.layers.sequence_local_atom import (
    IndexedReduction,
    aggregate_indexed_atom_features,
    gather_token_features_to_atoms,
    prepare_indexed_reduction,
    to_blocks,
)
from bionemo_ir._torch.layers.transformers.diffusion_transformer import ProtenixDiffusionTransformer
from bionemo_ir.configs import BaseConfig
from bionemo_ir.dsl_kernels.triton.atom_gather_kernel import reduce_atom_slots


def atom_windows(
    position: torch.Tensor,
    uid: torch.Tensor,
    metadata: AttentionMetadata,
    queries: int,
    keys: int,
    atom_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor | dict[str, torch.Tensor | int]]:
    """Window reference positions and conformer groups for atom attention.

    Matches the release ``update_input_feature_dict``: ``ceil(N / queries)``
    query blocks, each with a ``keys``-wide window centered on it, zero-padded.

    Args:
        position: ``[B, N_atom, 3]`` reference conformer positions.
        uid: ``[B, N_atom]`` reference conformer group ids.
        metadata: Sequence-local attention metadata providing ``query_to_keys``.
        queries: Query window size ``W``.
        keys: Key window size ``H``.
        atom_mask: Physical atom validity per item, independent of reference validity.

    Returns:
        ``d_lm`` ``[B, K, W, H, 3]``, ``v_lm`` ``[B, K, W, H, 1]`` and ``pad_info``
        with ``mask_trunked`` ``[B, K, W, H]`` for per-item masks or ``[K, W, H]`` for a shared grid.
    """
    n = position.shape[-2]
    blocks = -(-n // queries)
    # One gather moves positions, group ids (exact below 2**24) and validity together.
    physical = torch.ones_like(uid) if atom_mask is None else atom_mask
    packed = torch.cat([position.float(), uid[..., None].float(), physical[..., None].float()], dim=-1)
    query = to_blocks(packed, blocks, queries)
    key = metadata.query_to_keys(query)
    pair_mask = (query[..., :, None, 4] > 0) & (key[..., None, :, 4] > 0)
    same_uid = query[..., :, None, 3] == key[..., None, :, 3]
    if atom_mask is not None:
        same_uid = same_uid & pair_mask
    return {
        "d_lm": query[..., :, None, :3] - key[..., None, :, :3],
        "v_lm": same_uid.unsqueeze(-1),
        "pad_info": {
            "mask_trunked": pair_mask if atom_mask is not None else pair_mask[0],
            "q_pad": blocks * queries - n,
            "k_pad_left": (keys - queries) // 2,
            "k_pad_right": blocks * queries + (keys - queries) // 2 - n,
        },
    }


def _broadcast_token_to_atom(x_token: torch.Tensor, atom_to_token_idx: torch.Tensor) -> torch.Tensor:
    """Gather per-token features to per-atom (OSS ``broadcast_token_to_atom``)."""
    return gather_token_features_to_atoms(x_token, atom_to_token_idx)


def _aggregate_atom_to_token(
    x_atom: torch.Tensor,
    atom_to_token_idx: torch.Tensor,
    n_token: int,
    reduction: IndexedReduction | None = None,
    atom_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean per-atom features into tokens (OSS ``aggregate_atom_to_token``).

    Prepared slots run the ordered slot kernel for CUDA FP32 inference; other
    inputs use scatter.
    """
    if reduction is None or not x_atom.is_cuda or x_atom.dtype != torch.float32:
        return aggregate_indexed_atom_features(
            x_atom, atom_to_token_idx, n_token, atom_mask=atom_mask, count_mask=atom_mask, deterministic=False
        )
    indices, valid, counts = reduction
    # The kernel reads [B, S, N_atom, C]; samples arrive folded into the batch axis.
    features = x_atom.reshape(indices.shape[0], -1, *x_atom.shape[-2:])
    tokens = reduce_atom_slots(features, indices, valid, counts, n_token, eps=0.0)
    return tokens.reshape(*x_atom.shape[:-2], n_token, x_atom.shape[-1])


def _broadcast_token_pair_to_blocks(
    z_token: torch.Tensor, atom_to_token_idx: torch.Tensor, K: int, W: int, attn_metadata: AttentionMetadata
) -> torch.Tensor:
    """Broadcast token-pair ``z`` to windowed atom-pair blocks ``[B, K, W, H, d]``.

    Query/key token indices use the same windowing as atom features (``to_blocks``
    + ``query_to_keys``). Out-of-range maps to token 0 (masked downstream).
    """
    B = z_token.shape[0]
    # Feed *fp32* token indices into query_to_keys: bf16 cannot represent
    # integer indices exactly above 256, so for N_token > 256 they round and
    # produce out-of-bounds gathers.
    q_blocked = to_blocks(atom_to_token_idx.unsqueeze(-1).to(torch.float32), K, W)  # [B, K, W, 1]
    q_tok = q_blocked.squeeze(-1).long()  # [B, K, W]
    k_tok = attn_metadata.query_to_keys(q_blocked).squeeze(-1).long()  # [B,K,H]
    batch_idx = torch.arange(B, device=z_token.device).view(B, 1, 1, 1)
    return z_token[
        batch_idx,
        q_tok.unsqueeze(-1),  # [B, K, W, 1]
        k_tok.unsqueeze(-2),
    ]  # [B, K, 1, H]


def _expand_bs(x: torch.Tensor, B: int, S: int) -> torch.Tensor:
    """Expand ``[B, ...]`` over samples and fold to ``[B*S, ...]``."""
    return x.unsqueeze(1).expand(B, S, *x.shape[1:]).reshape(B * S, *x.shape[1:])


def _fold_bs(x: torch.Tensor, B: int, S: int) -> torch.Tensor:
    """Fold leading ``[B, S, ...]`` into ``[B*S, ...]``."""
    return x.reshape(B * S, *x.shape[2:])


def _takes_prepared_conditioning(
    prepared_pair_biases: list[torch.Tensor] | None, prepared_conditioning: list[tuple[torch.Tensor, ...]] | None
) -> bool:
    """Whether the atom transformer takes the prepared conditioning instead of conditioning on ``c``: it needs the
    prepared biases, and under CUDA autocast the layers' own projections choose their dtype."""
    return (
        prepared_pair_biases is not None and prepared_conditioning is not None and not torch.is_autocast_enabled("cuda")
    )


def _run_atom_transformer(
    transformer: ProtenixDiffusionTransformer,
    out_dtype: torch.dtype,
    q: torch.Tensor,
    c: torch.Tensor,
    p: torch.Tensor,
    mask: torch.Tensor,
    n_queries: int,
    n_keys: int,
    attn_metadata: AttentionMetadata,
    prepared_pair_biases: list[torch.Tensor] | None = None,
    prepared_conditioning: list[tuple[torch.Tensor, ...]] | None = None,
) -> torch.Tensor:
    """Run the atom transformer in its own dtype and return ``q`` in ``out_dtype``.

    The transformer may run in bf16 inside an fp32 encoder or decoder. Prepared
    biases replace ``p`` and carry the key mask, so both then stay unused; with
    them, prepared conditioning of ``c`` replaces ``c``, except under CUDA
    autocast, where the layers' own projections choose their dtype.
    """
    dtype = transformer.dtype
    prepared = prepared_pair_biases is not None
    conditioned = _takes_prepared_conditioning(prepared_pair_biases, prepared_conditioning)
    q = transformer(
        q.to(dtype),
        None if conditioned else c.to(dtype),
        p if prepared else p.to(dtype),
        None if prepared else mask.to(dtype),
        n_queries,
        n_keys,
        attn_metadata,
        prepared_pair_biases=prepared_pair_biases,
        prepared_conditioning=prepared_conditioning if conditioned else None,
    )
    return q.to(out_dtype)


class ProtenixAtomAttentionEncoder(nn.Module):
    """Protenix AF3 Algorithm 5 atom attention encoder.

    Reference-conformer embedding + shared :class:`ProtenixDiffusionTransformer`.
    With ``has_coords``, also conditions on trunk ``s`` / ``z`` and noisy
    coords ``r_l`` (``N_sample`` folded into batch). ``prepare_coords_cache`` /
    ``run_coords_cached`` split the sample-invariant base from the per-step
    coord path; ``prepare_reduction`` builds the token slots they share.
    """

    def __init__(self, config: BaseConfig) -> None:
        super().__init__()
        dtype = config.torch_dtype
        skip = config.skip_create_weights
        c_atom = config.c_atom
        c_atompair = config.c_atompair
        c_token = config.c_token
        self.has_coords = config.has_coords
        self.dtype = dtype
        self.c_atom = c_atom
        self.c_atompair = c_atompair
        self.c_token = c_token
        self.n_queries = config.n_queries
        self.n_keys = config.n_keys

        self.input_feature = {"ref_mask": 1, "ref_element": 128, "ref_atom_name_chars": 4 * 64}

        self.linear_no_bias_ref = Linear(
            3 + 1 + sum(self.input_feature.values()),
            c_atom,
            bias=False,
            dtype=dtype,
            skip_create_weights=skip,
            weights_loading_config=WeightsLoadingConfig(weight_mode=WeightMode.FUSED_ALL_LINEAR_LAST_DIM),
        )
        self.linear_no_bias_pair = Linear(
            3 + 1 + 1,
            c_atompair,
            bias=False,
            dtype=dtype,
            skip_create_weights=skip,
            weights_loading_config=WeightsLoadingConfig(weight_mode=WeightMode.FUSED_ALL_LINEAR_LAST_DIM),
        )
        self.linear_no_bias_cl = Linear(c_atom, c_atompair, bias=False, dtype=dtype, skip_create_weights=skip)
        self.linear_no_bias_cm = Linear(c_atom, c_atompair, bias=False, dtype=dtype, skip_create_weights=skip)
        if self.has_coords:
            # Diffusion conditioning (OSS create_offset=False -> scale-only LN;
            # s/z projections are zero-init, r is the noisy-coord projection).
            eps = config.norm_epsilon
            self.layernorm_s = nn.LayerNorm(config.c_s, bias=False, eps=eps, dtype=dtype)
            self.linear_no_bias_s = Linear(config.c_s, c_atom, bias=False, dtype=dtype, skip_create_weights=skip)
            self.layernorm_z = nn.LayerNorm(config.c_z, bias=False, eps=eps, dtype=dtype)
            self.linear_no_bias_z = Linear(config.c_z, c_atompair, bias=False, dtype=dtype, skip_create_weights=skip)
            self.linear_no_bias_r = Linear(3, c_atom, bias=False, dtype=dtype, skip_create_weights=skip)
        self.small_mlp = nn.Sequential(
            nn.ReLU(),
            Linear(c_atompair, c_atompair, bias=False, dtype=dtype, skip_create_weights=skip),
            nn.ReLU(),
            Linear(c_atompair, c_atompair, bias=False, dtype=dtype, skip_create_weights=skip),
            nn.ReLU(),
            Linear(c_atompair, c_atompair, bias=False, dtype=dtype, skip_create_weights=skip),
        )
        # ``model_copy`` skips re-validation, which would reject int fields
        # that are left as ``None`` in the source config.
        atc = config.atom_transformer_config.model_copy(
            update={"dtype": config.atom_transformer_dtype or config.dtype, "skip_create_weights": skip}
        )
        self.atom_transformer = ProtenixDiffusionTransformer(atc)
        self.atom_transformer.enable_window_attention(self.n_queries, self.n_keys)
        self.linear_no_bias_q = Linear(c_atom, c_token, bias=False, dtype=dtype, skip_create_weights=skip)

    def prepare_reduction(
        self, atom_to_token_idx: torch.Tensor, n_token: int, atom_mask: torch.Tensor | None = None
    ) -> IndexedReduction | None:
        """Prepare the token slots of the atom-to-token mean, outside graph capture.

        Args:
            atom_to_token_idx: Token owner of each atom, ``[B, N_atom]``.
            n_token: Output token count, including empty tokens.

        Returns:
            Slots reusable across samples and diffusion steps, or ``None`` when
            the encoder is not FP32 or the layout needs scatter.
        """
        if self.dtype != torch.float32:
            return None
        return prepare_indexed_reduction(atom_to_token_idx, n_token, atom_mask)

    def prepare_cache(
        self,
        ref_pos: torch.Tensor,
        ref_charge: torch.Tensor,
        ref_mask: torch.Tensor,
        ref_element: torch.Tensor,
        ref_atom_name_chars: torch.Tensor,
        atom_to_token_idx: torch.Tensor,
        d_lm: torch.Tensor,
        v_lm: torch.Tensor,
        pad_info: dict,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_shape = ref_pos.shape[:-2]
        n_atom = ref_pos.shape[-2]
        ref_features = torch.cat(
            [
                ref_pos,
                torch.arcsinh(ref_charge).reshape(*batch_shape, n_atom, 1),
                ref_mask.reshape(*batch_shape, n_atom, 1),
                ref_element.reshape(*batch_shape, n_atom, 128),
                ref_atom_name_chars.reshape(*batch_shape, n_atom, 4 * 64),
            ],
            dim=-1,
        ).to(self.dtype)
        c_l = self.linear_no_bias_ref(ref_features)
        c_l = c_l * ref_mask.reshape(*batch_shape, n_atom, 1)

        v_lm_f = v_lm.to(dtype=c_l.dtype)
        masked_v = v_lm_f * pad_info["mask_trunked"].unsqueeze(-1)
        pair_features = torch.cat(
            [
                d_lm * masked_v,
                v_lm_f / (1 + (d_lm**2).sum(dim=-1, keepdim=True)),
                v_lm_f,
            ],
            dim=-1,
        )
        p_lm = self.linear_no_bias_pair(pair_features)
        return p_lm, c_l

    def forward(
        self,
        atom_to_token_idx: torch.Tensor,
        ref_pos: torch.Tensor,
        ref_charge: torch.Tensor,
        ref_mask: torch.Tensor,
        ref_atom_name_chars: torch.Tensor,
        ref_element: torch.Tensor,
        d_lm: torch.Tensor,
        v_lm: torch.Tensor,
        pad_info: dict,
        r_l: torch.Tensor | None = None,
        s: torch.Tensor | None = None,
        z: torch.Tensor | None = None,
        attn_metadata: AttentionMetadata | None = None,
        reduction: IndexedReduction | None = None,
        atom_mask: torch.Tensor | None = None,
        n_token: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed reference-conformer atom features → ``(a, q_l, c_l, p_lm)``.

        Args:
            atom_to_token_idx: ``[B, N_atom]``
            ref_pos: ``[B, N_atom, 3]``
            ref_charge / ref_mask: ``[B, N_atom]``
            ref_atom_name_chars: ``[B, N_atom, 4, 64]`` (or flat ``4*64``)
            ref_element: ``[B, N_atom, 128]``
            d_lm: ``[B, K, W, H, 3]`` windowed ref displacements
            v_lm: ``[B, K, W, H, 1]`` valid-pair mask in windows
            pad_info: dict with ``mask_trunked`` ``[B, K, W, H]``
            r_l: ``[B, S, N_atom, 3]`` noisy coords when ``has_coords``
            s: ``[B, S, N_token, c_s]`` trunk single when ``has_coords``
            z: ``[B, S, N_token, N_token, c_z]`` pair when ``has_coords``
            attn_metadata: Optional prebuilt atom-window metadata.
            reduction: Slots from :meth:`prepare_reduction`. Without them the
                coordinate path uses scatter; the reference-only path prepares
                its own.

        Returns:
            Without coords: ``a`` ``[B, N_token, c_token]``,
            ``q_l`` / ``c_l`` ``[B, N_atom, c_atom]``,
            ``p_lm`` ``[B, K, W, H, c_atompair]``.
            With ``has_coords``: same ranks with leading ``[B, S, ...]``.
        """
        if atom_mask is None:
            atom_mask = torch.ones_like(ref_mask)
        atom_to_token_idx = atom_to_token_idx.masked_fill(~atom_mask.bool(), 0)
        d = self.dtype
        ref_pos, ref_charge, ref_mask = ref_pos.to(d), ref_charge.to(d), ref_mask.to(d)
        ref_element = ref_element.to(d)
        ref_atom_name_chars = ref_atom_name_chars.to(d)
        d_lm = d_lm.to(d)
        if r_l is not None:
            r_l = r_l.to(d)
        if s is not None:
            s = s.to(d)
        if z is not None:
            z = z.to(d)

        p_lm, c_l = self.prepare_cache(
            ref_pos, ref_charge, ref_mask, ref_element, ref_atom_name_chars, atom_to_token_idx, d_lm, v_lm, pad_info
        )

        K = p_lm.shape[1]
        if attn_metadata is None:
            attn_metadata = self.atom_transformer.build_attn_metadata(K, self.n_queries, self.n_keys, c_l.device)

        if self.has_coords:
            return self._forward_coords(atom_to_token_idx, p_lm, c_l, r_l, s, z, K, attn_metadata, reduction, atom_mask)

        q_l = c_l
        if n_token is None:
            n_token = int(atom_to_token_idx.max().item()) + 1
        c_l_q = to_blocks(c_l, K, self.n_queries)
        c_l_k = attn_metadata.query_to_keys(c_l_q)
        p_lm = p_lm + self.linear_no_bias_cl(F.relu(c_l_q[..., None, :]))
        p_lm = p_lm + self.linear_no_bias_cm(F.relu(c_l_k[..., None, :, :]))
        p_lm = p_lm + self.small_mlp(p_lm)

        q_l = _run_atom_transformer(
            self.atom_transformer, self.dtype, q_l, c_l, p_lm, atom_mask, self.n_queries, self.n_keys, attn_metadata
        )

        if reduction is None:
            reduction = self.prepare_reduction(atom_to_token_idx, n_token, atom_mask)
        a = _aggregate_atom_to_token(
            F.relu(self.linear_no_bias_q(q_l)), atom_to_token_idx, n_token, reduction, atom_mask
        )
        return a, q_l, c_l, p_lm

    def _prepare_coords(
        self,
        atom_to_token_idx: torch.Tensor,
        p_lm: torch.Tensor,
        c_l: torch.Tensor,
        s: torch.Tensor,
        z: torch.Tensor,
        K: int,
        attn_metadata: AttentionMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Step-invariant diffusion conditioning of the reference-conformer base.

        Broadcasts trunk ``s`` / ``z`` over ``S`` (folded into batch). Cacheable
        across the sampling loop (independent of noisy coords ``r_l``).
        """
        W = self.n_queries
        B, S = s.shape[0], s.shape[1]
        a2t = _expand_bs(atom_to_token_idx, B, S)

        z_proj = _fold_bs(self.linear_no_bias_z(self.layernorm_z(z)), B, S)
        z_block = _broadcast_token_pair_to_blocks(z_proj, a2t, K, W, attn_metadata)
        p_lm = _expand_bs(p_lm, B, S) + z_block

        s_proj = _fold_bs(self.linear_no_bias_s(self.layernorm_s(s)), B, S)
        c_l = _expand_bs(c_l, B, S)
        c_l = c_l + _broadcast_token_to_atom(s_proj, a2t)

        c_l_q = to_blocks(c_l, K, W)
        c_l_k = attn_metadata.query_to_keys(c_l_q)
        p_lm = p_lm + self.linear_no_bias_cl(F.relu(c_l_q[..., None, :]))
        p_lm = p_lm + self.linear_no_bias_cm(F.relu(c_l_k[..., None, :, :]))
        p_lm = p_lm + self.small_mlp(p_lm)
        return c_l, p_lm, a2t

    def _run_coords(
        self,
        a2t: torch.Tensor,
        c_l: torch.Tensor,
        p_lm: torch.Tensor,
        r_l: torch.Tensor,
        n_token: int,
        attn_metadata: AttentionMetadata,
        *,
        atom_mask: torch.Tensor | None = None,
        reduction: IndexedReduction | None = None,
        prepared_pair_biases: list[torch.Tensor] | None = None,
        prepared_conditioning: list[tuple[torch.Tensor, ...]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Noisy-coord-dependent path on pre-conditioned ``c_l`` / ``p_lm``."""
        W, H = self.n_queries, self.n_keys
        BS = c_l.shape[0]
        q_l = c_l + self.linear_no_bias_r(r_l.reshape(BS, *r_l.shape[2:]))
        if atom_mask is None:
            atom_mask = c_l.new_ones(BS, c_l.shape[-2])
        q_l = _run_atom_transformer(
            self.atom_transformer,
            self.dtype,
            q_l,
            c_l,
            p_lm,
            atom_mask,
            W,
            H,
            attn_metadata,
            prepared_pair_biases,
            prepared_conditioning,
        )
        a = _aggregate_atom_to_token(F.relu(self.linear_no_bias_q(q_l)), a2t, n_token, reduction, atom_mask)
        return a, q_l

    def _forward_coords(
        self,
        atom_to_token_idx: torch.Tensor,
        p_lm: torch.Tensor,
        c_l: torch.Tensor,
        r_l: torch.Tensor,
        s: torch.Tensor,
        z: torch.Tensor,
        K: int,
        attn_metadata: AttentionMetadata,
        reduction: IndexedReduction | None,
        atom_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Coordinate-conditioned (``has_coords``) encoder path -> ``[B, S, ...]``."""
        B, S, n_token = s.shape[0], s.shape[1], s.shape[-2]
        c_l, p_lm, a2t = self._prepare_coords(atom_to_token_idx, p_lm, c_l, s, z, K, attn_metadata)
        a, q_l = self._run_coords(
            a2t, c_l, p_lm, r_l, n_token, attn_metadata, reduction=reduction, atom_mask=_expand_bs(atom_mask, B, S)
        )
        return (
            a.reshape(B, S, n_token, -1),
            q_l.reshape(B, S, q_l.shape[-2], -1),
            c_l.reshape(B, S, c_l.shape[-2], -1),
            p_lm.reshape(B, S, *p_lm.shape[1:]),
        )

    def prepare_coords_cache(
        self,
        atom_to_token_idx: torch.Tensor,
        ref_pos: torch.Tensor,
        ref_charge: torch.Tensor,
        ref_mask: torch.Tensor,
        ref_atom_name_chars: torch.Tensor,
        ref_element: torch.Tensor,
        d_lm: torch.Tensor,
        v_lm: torch.Tensor,
        pad_info: dict,
        s: torch.Tensor,
        z: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
        atom_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, AttentionMetadata]:
        """Sample-independent ``c_l`` / ``p_lm`` for the cached diffusion path.

        Folds with ``S=1`` so returned tensors hold one copy; ``run_coords_cached``
        broadcasts over samples.

        Args:
            s: ``[B, N_token, c_s]`` (unsqueezed to ``S=1`` internally)
            z: ``[B, N_token, N_token, c_z]``
            Other ref / window args: same shapes as :meth:`forward`

        Returns:
            ``c_l`` ``[B, N_atom, c_atom]``,
            ``p_lm`` ``[B, K, W, H, c_atompair]``,
            ``attn_metadata``
        """
        d = self.dtype
        ref_pos, ref_charge, ref_mask = ref_pos.to(d), ref_charge.to(d), ref_mask.to(d)
        ref_element = ref_element.to(d)
        ref_atom_name_chars = ref_atom_name_chars.to(d)
        d_lm = d_lm.to(d)
        if atom_mask is not None:
            atom_to_token_idx = atom_to_token_idx.masked_fill(~atom_mask.bool(), 0)
        s, z = s.to(d).unsqueeze(1), z.to(d).unsqueeze(1)
        p_lm, c_l = self.prepare_cache(
            ref_pos, ref_charge, ref_mask, ref_element, ref_atom_name_chars, atom_to_token_idx, d_lm, v_lm, pad_info
        )
        K = p_lm.shape[1]
        if attn_metadata is None:
            attn_metadata = self.atom_transformer.build_attn_metadata(K, self.n_queries, self.n_keys, c_l.device)
        c_l, p_lm, _ = self._prepare_coords(atom_to_token_idx, p_lm, c_l, s, z, K, attn_metadata)
        return c_l, p_lm, attn_metadata

    def prepare_pair_biases(
        self,
        p_lm: torch.Tensor,
        num_atoms: int,
        attn_metadata: AttentionMetadata,
        atom_mask: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        """Project the cached ``p_lm`` and its key mask into every atom-transformer layer's bias once per rollout.

        Args:
            p_lm: ``[B, K, W, H, c_atompair]`` from :meth:`prepare_coords_cache`
            num_atoms: Physical size of the batched atom axis.
            atom_mask: Per-item validity within this axis.
            attn_metadata: Metadata whose ``query_to_keys`` gathers the key windows.

        Returns:
            One bias per layer with the local path's singleton sample axis, for
            :meth:`run_coords_cached`.
        """
        mask = p_lm.new_ones(p_lm.shape[0], num_atoms) if atom_mask is None else atom_mask
        return self.atom_transformer.prepare_pair_biases(p_lm.unsqueeze(1), mask, attn_metadata)

    def run_coords_cached(
        self,
        atom_to_token_idx: torch.Tensor,
        c_l: torch.Tensor,
        p_lm: torch.Tensor,
        r_l: torch.Tensor,
        n_token: int,
        attn_metadata: AttentionMetadata,
        *,
        atom_mask: torch.Tensor | None = None,
        reduction: IndexedReduction | None = None,
        prepared_pair_biases: list[torch.Tensor] | None = None,
        prepared_conditioning: list[tuple[torch.Tensor, ...]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per-step coord path from cached sample-independent ``c_l`` / ``p_lm``.

        Args:
            atom_to_token_idx: ``[B, N_atom]``
            c_l: ``[B, N_atom, c_atom]`` from :meth:`prepare_coords_cache`
            p_lm: ``[B, K, W, H, c_atompair]``
            r_l: ``[B, S, N_atom, 3]``
            n_token: token count
            reduction: Slots from :meth:`prepare_reduction`, shared across
                samples; scatter without them.
            prepared_pair_biases: Biases from :meth:`prepare_pair_biases`, shared
                across samples.
            prepared_conditioning: :meth:`prepare_conditioning` of ``c_l``, shared
                across samples; used with ``prepared_pair_biases``.

        Returns:
            ``a`` ``[B, S, N_token, c_token]``,
            ``q_l`` / ``c_l`` ``[B, S, N_atom, c_atom]``,
            ``p_lm`` ``[B, S, K, W, H, c_atompair]`` (a broadcast view with prepared biases)
        """
        B, S = r_l.shape[0], r_l.shape[1]
        r_l = r_l.to(self.dtype)
        c_l = _expand_bs(c_l, B, S)
        if atom_mask is not None:
            atom_to_token_idx = atom_to_token_idx.masked_fill(~atom_mask.bool(), 0)
        a2t = _expand_bs(atom_to_token_idx, B, S)
        if prepared_pair_biases is not None:
            # Prepared biases replace p_lm, which then only gives the window count; the samples share them.
            p_lm_run = p_lm
            p_lm = p_lm.unsqueeze(1).expand(B, S, *p_lm.shape[1:])
        else:
            p_lm_run = _expand_bs(p_lm, B, S)
            p_lm = p_lm_run.reshape(B, S, *p_lm_run.shape[1:])
        a, q_l = self._run_coords(
            a2t,
            c_l,
            p_lm_run,
            r_l,
            n_token,
            attn_metadata,
            reduction=reduction,
            atom_mask=None if atom_mask is None else _expand_bs(atom_mask, B, S),
            prepared_pair_biases=prepared_pair_biases,
            prepared_conditioning=prepared_conditioning,
        )
        return (
            a.reshape(B, S, n_token, -1),
            q_l.reshape(B, S, q_l.shape[-2], -1),
            c_l.reshape(B, S, c_l.shape[-2], -1),
            p_lm,
        )

    def prepare_conditioning(
        self, c_l: torch.Tensor, num_blocks: int, attn_metadata: AttentionMetadata
    ) -> list[tuple[torch.Tensor, ...]] | None:
        """The atom transformer's conditioning of the cached ``c_l``, once per rollout.

        Args:
            c_l: ``[B, N_atom, c_atom]`` from :meth:`prepare_coords_cache`
            num_blocks: Window count ``K``.
            attn_metadata: Metadata whose ``query_to_keys`` gathers the key windows.
        """
        return self.atom_transformer.prepare_local_conditioning(c_l, self.n_queries, num_blocks, attn_metadata)


class ProtenixAtomAttentionDecoder(nn.Module):
    """Protenix AF3 Algorithm 6 atom attention decoder.

    Broadcasts token single ``a`` back to atoms, adds encoder skip ``q_skip``,
    runs the local-windowed atom DiT, projects to a per-atom coordinate update.
    Caller folds ``N_sample`` into ``B``.
    """

    def __init__(self, config: BaseConfig) -> None:
        super().__init__()
        dtype = config.torch_dtype
        skip = config.skip_create_weights
        c_atom = config.c_atom
        self.dtype = dtype
        self.c_atom = c_atom
        self.n_queries = config.n_queries
        self.n_keys = config.n_keys

        self.linear_no_bias_a = Linear(config.c_token, c_atom, bias=False, dtype=dtype, skip_create_weights=skip)
        atc = config.atom_transformer_config.model_copy(
            update={"dtype": config.atom_transformer_dtype or config.dtype, "skip_create_weights": skip}
        )
        self.atom_transformer = ProtenixDiffusionTransformer(atc)
        self.atom_transformer.enable_window_attention(self.n_queries, self.n_keys)
        # OSS layernorm_q is create_offset=False -> scale-only.
        self.layernorm_q = nn.LayerNorm(c_atom, bias=False, eps=config.norm_epsilon, dtype=dtype)
        self.linear_no_bias_out = Linear(c_atom, 3, bias=False, dtype=dtype, skip_create_weights=skip)

    def prepare_conditioning(
        self, c_skip: torch.Tensor, num_blocks: int, attn_metadata: AttentionMetadata
    ) -> list[tuple[torch.Tensor, ...]] | None:
        """The atom transformer's conditioning of a step-invariant ``c_skip``, once per rollout.

        Args:
            c_skip: ``[B, N_atom, c_atom]``, the cached encoder ``c_l``
            num_blocks: Window count ``K``.
            attn_metadata: Metadata whose ``query_to_keys`` gathers the key windows.
        """
        return self.atom_transformer.prepare_local_conditioning(
            c_skip.to(self.dtype), self.n_queries, num_blocks, attn_metadata
        )

    def prepare_pair_biases(
        self,
        p_lm: torch.Tensor,
        num_atoms: int,
        attn_metadata: AttentionMetadata,
        atom_mask: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        """Project a step-invariant ``p_lm`` and its key mask into every atom-transformer layer's bias once per rollout.

        Args:
            p_lm: ``[B, K, W, H, c_atompair]``, the cached encoder pair
            num_atoms: Physical size of the batched atom axis.
            atom_mask: Per-item validity within this axis.
            attn_metadata: Metadata whose ``query_to_keys`` gathers the key windows.

        Returns:
            One bias per layer with the local path's singleton sample axis, for
            :meth:`forward`.
        """
        mask = p_lm.new_ones(p_lm.shape[0], num_atoms) if atom_mask is None else atom_mask
        return self.atom_transformer.prepare_pair_biases(p_lm.unsqueeze(1), mask, attn_metadata)

    def forward(
        self,
        atom_to_token_idx: torch.Tensor,
        a: torch.Tensor,
        q_skip: torch.Tensor,
        c_skip: torch.Tensor,
        p_skip: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
        prepared_pair_biases: list[torch.Tensor] | None = None,
        prepared_conditioning: list[tuple[torch.Tensor, ...]] | None = None,
        atom_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode per-token features to a per-atom coordinate update.

        Args:
            atom_to_token_idx: ``[B, N_atom]`` (``N_sample`` already folded into ``B``)
            a: ``[B, N_token, c_token]`` token single after DiT
            q_skip: ``[B, N_atom, c_atom]`` encoder skip
            c_skip: ``[B, N_atom, c_atom]``
            p_skip: ``[B, K, W, H, c_atompair]``
            attn_metadata: Optional prebuilt atom-window metadata.
            prepared_pair_biases: Biases from :meth:`prepare_pair_biases` for the
                ``p_skip`` every folded sample shares; skips its projection.
            prepared_conditioning: :meth:`prepare_conditioning` of the ``c_skip`` every
                folded sample shares; with ``prepared_pair_biases`` it replaces ``c_skip``.

        Returns:
            ``[B, N_atom, 3]`` per-atom coordinate update
        """
        d = self.dtype
        a, q_skip = a.to(d), q_skip.to(d)
        c_skip = None if _takes_prepared_conditioning(prepared_pair_biases, prepared_conditioning) else c_skip.to(d)
        p_skip = p_skip.to(d)
        if atom_mask is not None:
            atom_to_token_idx = atom_to_token_idx.masked_fill(~atom_mask.bool(), 0)
        q = _broadcast_token_to_atom(self.linear_no_bias_a(a), atom_to_token_idx) + q_skip

        K = p_skip.shape[1]
        if attn_metadata is None:
            attn_metadata = self.atom_transformer.build_attn_metadata(K, self.n_queries, self.n_keys, q.device)
        if atom_mask is None:
            atom_mask = q.new_ones(*q.shape[:-1])
        q = _run_atom_transformer(
            self.atom_transformer,
            self.dtype,
            q,
            c_skip,
            p_skip,
            atom_mask,
            self.n_queries,
            self.n_keys,
            attn_metadata,
            prepared_pair_biases,
            prepared_conditioning,
        )

        return self.linear_no_bias_out(self.layernorm_q(q))
