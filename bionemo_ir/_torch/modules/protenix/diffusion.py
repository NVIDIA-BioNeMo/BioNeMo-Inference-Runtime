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
"""Protenix diffusion conditioning (AF3 Algorithm 21) and EDM sampler."""

from __future__ import annotations

import logging
from typing import Any, Literal

import torch
import torch.nn as nn

from bionemo_ir._torch.attention_backend import AttentionMetadata
from bionemo_ir._torch.graph_optimization.region import GraphRegion
from bionemo_ir._torch.layers.linear import Linear
from bionemo_ir._torch.layers.position_encoders import FourierEmbedding, RelativePositionEncoder
from bionemo_ir._torch.layers.transformers.diffusion_transformer import ProtenixDiffusionTransformer
from bionemo_ir._torch.layers.transition import Transition
from bionemo_ir._torch.modules.protenix._common import DIFFUSION_CONSUMED_FEATURES, atom_encoder_kwargs
from bionemo_ir._torch.modules.protenix.atom_attention import (
    ProtenixAtomAttentionDecoder,
    ProtenixAtomAttentionEncoder,
)
from bionemo_ir._torch.sampling.contracts import SamplingContext
from bionemo_ir._torch.sampling.edm import (
    AF3EDMIntegrator,
    BlitzEDMIntegrator,
    BlitzEDMIntegratorConfig,
    BlitzScheduleConfig,
    EDMIntegratorConfig,
    EDMRolloutPlan,
    EDMScheduleConfig,
)
from bionemo_ir._torch.sampling.frame_reuse import (
    FRAME_REUSE_AUTO,
    FrameReuseEDMIntegrator,
    FrameReusePeriod,
    wrap_for_frame_reuse,
)
from bionemo_ir._torch.sampling.runner import GenerativeRunner
from bionemo_ir._torch.utils import CHUNK_REGISTRY, DIFFUSION_PAIR_TRANSITION
from bionemo_ir.configs import BaseConfig
from bionemo_ir.utils import str_dtype_to_torch

logger = logging.getLogger(__name__)


class ProtenixDiffusionConditioning(nn.Module):
    """AF3 Algorithm 21 diffusion conditioning (Protenix variant).

    Pair path fuses ``z_trunk`` with a fresh RPE (own ``relpe`` weights) via
    fp32 projection + two SwiGLU transitions, then casts to ``z_pair_dtype``.
    Single path fuses ``s_trunk`` / ``s_inputs`` with a Fourier noise embedding.
    """

    def __init__(self, config: BaseConfig) -> None:
        super().__init__()
        dtype = config.torch_dtype
        skip = config.skip_create_weights
        eps = config.norm_epsilon
        c_s = config.c_s
        c_z = config.c_z
        c_s_inputs = config.c_s_inputs
        c_noise = config.c_noise_embedding
        self.sigma_data = config.sigma_data
        self.z_pair_dtype = str_dtype_to_torch(config.z_pair_dtype)

        # Pair path: shared RPE (relpe) has its own weights, distinct from the
        # trunk's top-level RPE. Protenix options: fix_sym_check / no cyclic.
        rc = config.relpe_config
        self.relpe = RelativePositionEncoder(
            token_z=rc.c_z,
            r_max=rc.r_max,
            s_max=rc.s_max,
            fix_sym_check=rc.fix_sym_check,
            cyclic_pos_enc=rc.cyclic_pos_enc,
            dtype=dtype,
            skip_create_weights=skip,
        )
        # OpenDDE conditions on a narrower pair than its trunk's: z_trunk is first compressed to c_z.
        self.c_z_trunk = config.c_z_trunk
        if self.c_z_trunk is not None:
            self.layernorm_z_trunk = nn.LayerNorm(self.c_z_trunk, bias=False, eps=eps, dtype=dtype)
            self.linear_no_bias_z_trunk = Linear(self.c_z_trunk, c_z, bias=False, dtype=dtype, skip_create_weights=skip)
        self.layernorm_z = nn.LayerNorm(2 * c_z, bias=False, eps=eps, dtype=dtype)
        self.linear_no_bias_z = Linear(2 * c_z, c_z, bias=False, dtype=dtype, skip_create_weights=skip)
        self.transition_z = nn.ModuleList(
            [
                Transition(
                    dim=c_z,
                    hidden=2 * c_z,
                    eps=eps,
                    dtype=self.z_pair_dtype,
                    skip_create_weights=skip,
                    auto_chunk_policy=CHUNK_REGISTRY.get(DIFFUSION_PAIR_TRANSITION),
                )
                for _ in range(2)
            ]
        )

        # Single path.
        self.layernorm_s = nn.LayerNorm(c_s + c_s_inputs, bias=False, eps=eps, dtype=dtype)
        self.linear_no_bias_s = Linear(c_s + c_s_inputs, c_s, bias=False, dtype=dtype, skip_create_weights=skip)
        self.fourier_embedding = FourierEmbedding(c_noise, dtype=dtype)
        self.layernorm_n = nn.LayerNorm(c_noise, bias=False, eps=eps, dtype=dtype)
        self.linear_no_bias_n = Linear(c_noise, c_s, bias=False, dtype=dtype, skip_create_weights=skip)
        self.transition_s = nn.ModuleList(
            [Transition(dim=c_s, hidden=2 * c_s, eps=eps, dtype=dtype, skip_create_weights=skip) for _ in range(2)]
        )

    def forward(
        self,
        t_hat_noise_level: torch.Tensor,
        relp: torch.Tensor | None,
        s_inputs: torch.Tensor,
        s_trunk: torch.Tensor,
        z_trunk: torch.Tensor,
        relp_features: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Condition single/pair trunk embeddings on noise (AF3 Alg. 21).

        Args:
            t_hat_noise_level: ``[B, S]`` or ``[B, 1]`` for shared sample noise
            relp: precomputed relative-position features for ``relpe``, or ``None`` when ``relp_features`` is given
            s_inputs: ``[B, N_token, c_s_inputs]``
            s_trunk: ``[B, N_token, c_s]``
            z_trunk: ``[B, N_token, N_token, c_z]``
            relp_features: optional 1D token index dict for fused ``relpe`` without materializing ``relp``

        Returns:
            ``s`` ``[B, S, N_token, c_s]`` or ``[B, 1, N_token, c_s]`` for singleton noise, ``z`` ``[B, N_token, N_token, c_z]``
        """
        pair_z = self.prepare_pair(relp, z_trunk, relp_features=relp_features)
        single_s = self.forward_single(t_hat_noise_level, s_inputs, s_trunk)
        return single_s, pair_z

    def _joint_layernorm_linear_z(self, z, relpe):
        """Fused LN+Linear over concat(z, relpe) without materializing the concat."""
        if z.shape != relpe.shape:
            raise ValueError(f"shape mismatch: {z.shape} vs {relpe.shape}")
        var_z, mean_z = torch.var_mean(z, dim=-1, correction=0, keepdim=True)
        var_r, mean_r = torch.var_mean(relpe, dim=-1, correction=0, keepdim=True)

        delta = mean_z - mean_r
        mean = (mean_z + mean_r) * 0.5
        rstd = var_z.add_(var_r).mul_(0.5)
        rstd.addcmul_(delta, delta, value=0.25)
        rstd.add_(self.layernorm_z.eps).rsqrt_()

        linear = self.linear_no_bias_z
        weight = linear.weight * self.layernorm_z.weight.unsqueeze(0)
        weight_z, weight_r = weight.chunk(2, dim=-1)

        output = linear.apply_linear(z, weight_z, None)
        output.add_(linear.apply_linear(relpe, weight_r, None))
        output.addcmul_(mean, weight.sum(-1), value=-1.0)
        output.mul_(rstd)
        return output

    def compress_z_trunk(self, z_trunk: torch.Tensor, chunk_min: int = 1024, chunk_rows: int = 128) -> torch.Tensor:
        """OpenDDE's ``c_z_trunk -> c_z`` trunk-pair compression, in fp32.

        Above ``chunk_min`` tokens it runs ``chunk_rows`` pair rows at a time (LayerNorm and Linear act per
        element row), so a ``[B, N, N, c_z_trunk]`` fp32 copy or LayerNorm output is never held.

        Args:
            z_trunk: Trunk pair representation ``[B, N, N, c_z_trunk]``.
            chunk_min: Token-count threshold above which the chunked path runs.
            chunk_rows: Number of pair rows processed per chunk on the chunked path.
        """
        rows = z_trunk.shape[-3]
        if rows <= chunk_min:
            return self.linear_no_bias_z_trunk(self.layernorm_z_trunk(z_trunk.float()))
        out = None
        for start in range(0, rows, chunk_rows):
            chunk = z_trunk[..., start : start + chunk_rows, :, :].float()
            chunk = self.linear_no_bias_z_trunk(self.layernorm_z_trunk(chunk))
            if out is None:
                out = chunk.new_empty((*z_trunk.shape[:-1], chunk.shape[-1]))
            out[..., start : start + chunk_rows, :, :] = chunk
        return out

    def prepare_pair(
        self,
        relp: torch.Tensor | None,
        z_trunk: torch.Tensor,
        relp_features: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Pair conditioning (noise-independent; cacheable across the EDM loop).

        Args:
            relp: precomputed relative-position features for ``relpe``, or ``None`` when ``relp_features`` is given
            z_trunk: ``[B, N_token, N_token, c_z]``; with ``c_z_trunk``, the trunk pair or its
                :meth:`compress_z_trunk`
            relp_features: optional 1D token index dict (``asym_id``, ``residue_index``, ``entity_id``,
                ``token_index``, ``sym_id``) for fused ``relpe`` without materializing ``relp``

        Returns:
            ``[B, N_token, N_token, c_z]`` conditioned pair (``z_pair_dtype``)
        """
        if self.c_z_trunk is not None and z_trunk.shape[-1] == self.c_z_trunk:
            z_trunk = self.compress_z_trunk(z_trunk)
        if relp is not None:
            relpe_z = self.relpe(relp=relp)
        elif relp_features is not None:
            relpe_z = self.relpe(
                asym_id=relp_features["asym_id"],
                residue_index=relp_features["residue_index"],
                entity_id=relp_features["entity_id"],
                token_index=relp_features["token_index"],
                sym_id=relp_features["sym_id"],
            )
        else:
            raise ValueError("prepare_pair requires either relp or relp_features")
        pair_z = self._joint_layernorm_linear_z(z_trunk, relpe_z).to(self.z_pair_dtype)
        # The FP32 relative-position pair is dead once projected; keeping it
        # alive through the transitions' hidden activations raises the peak.
        del relpe_z
        # ``pair_z`` is the fresh projection output, so update it in place.
        for layer in self.transition_z:
            pair_z = layer(pair_z, residual=True, inplace=True)
        return pair_z

    def prepare_single(self, s_inputs: torch.Tensor, s_trunk: torch.Tensor) -> torch.Tensor:
        """Project noise-independent single inputs once per diffusion rollout.

        Args:
            s_inputs: ``[B, N_token, c_s_inputs]``
            s_trunk: ``[B, N_token, c_s]``

        Returns:
            ``[B, N_token, c_s]`` base conditioning, before adding noise.
        """
        single_s = torch.cat([s_trunk, s_inputs], dim=-1)
        return self.linear_no_bias_s(self.layernorm_s(single_s))

    def forward_single(
        self,
        t_hat_noise_level: torch.Tensor,
        s_inputs: torch.Tensor,
        s_trunk: torch.Tensor,
        prepared_single: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Single conditioning (noise-dependent; recomputed each diffusion step).

        Args:
            t_hat_noise_level: ``[B, S]`` or ``[B, 1]`` for shared sample noise
            s_inputs: ``[B, N_token, c_s_inputs]``
            s_trunk: ``[B, N_token, c_s]``
            prepared_single: :meth:`prepare_single` for the same trunk and inputs, if cached.

        Returns:
            ``[B, S, N_token, c_s]`` or ``[B, 1, N_token, c_s]`` for singleton noise
        """
        # Keep support for callers that expand shared noise over S. The sampler
        # uses [B, 1], whose singleton survives CUDA-graph input cloning.
        t = t_hat_noise_level
        if t.dim() >= 1 and t.shape[-1] > 1 and t.stride(-1) == 0:
            single_s = self.forward_single(t[..., :1], s_inputs, s_trunk, prepared_single=prepared_single)
            return single_s.expand(*t.shape, *single_s.shape[-2:])
        single_s = self.prepare_single(s_inputs, s_trunk) if prepared_single is None else prepared_single
        noise_n = self.fourier_embedding(torch.log(t / self.sigma_data) / 4).to(single_s.dtype)
        single_s = single_s.unsqueeze(-3) + self.linear_no_bias_n(self.layernorm_n(noise_n)).unsqueeze(-2)
        # ``single_s`` is a fresh broadcast sum, so update it in place.
        for layer in self.transition_s:
            single_s = layer(single_s, residual=True, inplace=True)
        return single_s


class ProtenixDiffusionModule(nn.Module):
    """AF3 Algorithm 20 diffusion module (Protenix): one EDM denoise step.

    Atom decoder stays fp32 for e2e accuracy; token transformer may run bf16.
    ``N_sample`` is folded into batch for the token transformer / decoder.
    """

    def __init__(self, config: BaseConfig) -> None:
        super().__init__()
        self.config = config
        dtype = config.torch_dtype
        skip = config.skip_create_weights
        eps = config.norm_epsilon
        c_s, c_token = config.c_s, config.c_token
        self.dtype = dtype
        self.sigma_data = config.sigma_data
        self.n_queries = config.n_queries
        self.n_keys = config.n_keys

        self.diffusion_conditioning = ProtenixDiffusionConditioning(config.diffusion_conditioning_config)
        self.atom_attention_encoder = ProtenixAtomAttentionEncoder(config.atom_encoder_config)
        # Alg. 20 line 4: LayerNorm(c_s, create_offset=False) -> scale-only.
        self.layernorm_s = nn.LayerNorm(c_s, bias=False, eps=eps, dtype=dtype)
        self.linear_no_bias_s = Linear(c_s, c_token, bias=False, dtype=dtype, skip_create_weights=skip)
        # Token transformer keeps its own dtype (bf16 + auto pairwise backend
        # while the rest stays fp32); only skip is propagated.
        ttc = config.token_transformer_config.model_copy(update={"skip_create_weights": skip})
        self.diffusion_transformer = ProtenixDiffusionTransformer(ttc)
        self._token_dtype = ttc.torch_dtype
        self.layernorm_a = nn.LayerNorm(c_token, bias=False, eps=eps, dtype=dtype)
        self.atom_attention_decoder = ProtenixAtomAttentionDecoder(config.atom_decoder_config)

    def prepare_cache(
        self,
        input_feature_dict: dict[str, Any],
        s_inputs: torch.Tensor,
        s_trunk: torch.Tensor,
        z_trunk: torch.Tensor | None,
        attn_metadata: AttentionMetadata | None = None,
        pair_z: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Precompute step-invariant shared vars (pair_z + atom encoder base).

        Args:
            s_inputs: ``[B, N_token, c_s_inputs]``
            s_trunk: ``[B, N_token, c_s]``
            z_trunk: ``[B, N_token, N_token, c_z]`` (unused when ``pair_z`` is given)
            pair_z: optional already conditioned pair ``[B, N_token, N_token, c_z]``

        Returns:
            Cache dict with ``pair_z`` ``[B, N_token, N_token, c_z]``,
            ``atom_c_l`` ``[B, N_atom, c_atom]``,
            ``atom_p_lm`` ``[B, K, W, H, c_atompair]``,
            ``atom_encoder_pair_biases`` / ``atom_decoder_pair_biases``
            (sample-independent atom-transformer projections of ``atom_p_lm``),
            ``token_pair_biases`` (the token transformer's projections of
            ``pair_z``, when it can prepare them), ``attn_metadata``,
            ``single_s`` (noise-independent single projection), ``n_token``,
            and ``atom_reduction`` (token slots, or ``None`` for
            scatter).
        """
        if pair_z is None:
            pair_z = self.diffusion_conditioning.prepare_pair(
                input_feature_dict.get("relp"), z_trunk, relp_features=input_feature_dict
            )
        atom_c_l, atom_p_lm, attn_metadata = self.atom_attention_encoder.prepare_coords_cache(
            **atom_encoder_kwargs(input_feature_dict), s=s_trunk, z=pair_z, attn_metadata=attn_metadata
        )
        # Both also add their atom windows' fixed key mask once.
        n_atom = atom_c_l.shape[-2]
        num_blocks = atom_p_lm.shape[1]
        cache = {
            "pair_z": pair_z,
            "single_s": self.diffusion_conditioning.prepare_single(s_inputs, s_trunk),
            "atom_c_l": atom_c_l,
            "atom_p_lm": atom_p_lm,
            "atom_encoder_pair_biases": self.atom_attention_encoder.prepare_pair_biases(
                atom_p_lm, n_atom, attn_metadata, input_feature_dict.get("atom_mask")
            ),
            # The cached path decodes with the same step-invariant p_lm as its skip.
            "atom_decoder_pair_biases": self.atom_attention_decoder.prepare_pair_biases(
                atom_p_lm, n_atom, attn_metadata, input_feature_dict.get("atom_mask")
            ),
            "attn_metadata": attn_metadata,
            "n_token": s_trunk.shape[-2],
            "atom_reduction": self.atom_attention_encoder.prepare_reduction(
                input_feature_dict["atom_to_token_idx"], s_trunk.shape[-2], input_feature_dict.get("atom_mask")
            ),
        }
        # Both atom transformers condition on the step-invariant c_l: project it once per rollout,
        # one row per batch item, which the item's samples share.
        cache["atom_encoder_conditioning"] = self.atom_attention_encoder.prepare_conditioning(
            atom_c_l, num_blocks, attn_metadata
        )
        cache["atom_decoder_conditioning"] = self.atom_attention_decoder.prepare_conditioning(
            atom_c_l, num_blocks, attn_metadata
        )
        # A wrapped or engine-backed token transformer keeps its own bias path.
        if isinstance(self.diffusion_transformer, ProtenixDiffusionTransformer):
            cache["token_pair_biases"] = self.diffusion_transformer.prepare_pair_biases(
                pair_z,
                pair_mask=input_feature_dict.get("pair_mask"),
                extra_bias=input_feature_dict.get("structural_pair_attn_bias"),
            )
            # Read from the live parameters each rollout, as the pair-bias mega weight is.
            weights = self.diffusion_transformer.conditioning_weights()
            if weights is not None:
                cache["token_conditioning_weights"] = weights
        return cache

    def f_forward(
        self,
        r_noisy: torch.Tensor,
        t_hat_noise_level: torch.Tensor,
        input_feature_dict: dict[str, Any],
        s_inputs: torch.Tensor,
        s_trunk: torch.Tensor,
        z_trunk: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
        cache: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        """Raw denoiser ``F_theta``: scaled noisy coords → coordinate update.

        Args:
            r_noisy: ``[B, S, N_atom, 3]`` EDM-scaled noisy coordinates
            t_hat_noise_level: ``[B, S]`` or ``[B, 1]`` for shared sample noise
            s_inputs: ``[B, N_token, c_s_inputs]``
            s_trunk: ``[B, N_token, c_s]``
            z_trunk: ``[B, N_token, N_token, c_z]`` (unused when ``cache`` set)
            cache: optional :meth:`prepare_cache` dict

        Returns:
            ``[B, S, N_atom, 3]`` coordinate update ``r_update``
        """
        B, S = r_noisy.shape[0], r_noisy.shape[1]
        n_atom = r_noisy.shape[-2]

        if cache is not None:
            attn_metadata = cache["attn_metadata"]
            n_token = cache["n_token"]
            z_pair = cache.get("pair_z")
            s_single = self.diffusion_conditioning.forward_single(
                t_hat_noise_level, s_inputs, s_trunk, prepared_single=cache.get("single_s")
            )
            a_token, q_skip, c_skip, p_skip = self.atom_attention_encoder.run_coords_cached(
                input_feature_dict["atom_to_token_idx"],
                cache["atom_c_l"],
                cache["atom_p_lm"],
                r_noisy,
                n_token,
                attn_metadata,
                reduction=cache.get("atom_reduction"),
                atom_mask=input_feature_dict.get("atom_mask"),
                prepared_pair_biases=cache.get("atom_encoder_pair_biases"),
                prepared_conditioning=cache.get("atom_encoder_conditioning"),
            )
        else:
            if attn_metadata is None:
                K = (n_atom + self.n_queries - 1) // self.n_queries
                attn_metadata = self.atom_attention_encoder.atom_transformer.build_attn_metadata(
                    K, self.n_queries, self.n_keys, r_noisy.device
                )

            s_single, z_pair = self.diffusion_conditioning(
                t_hat_noise_level,
                input_feature_dict.get("relp"),
                s_inputs,
                s_trunk,
                z_trunk,
                relp_features=input_feature_dict,
            )

            s_trunk_s = s_trunk.unsqueeze(1).expand(B, S, *s_trunk.shape[1:])
            z_pair_s = z_pair.unsqueeze(1).expand(B, S, *z_pair.shape[1:])
            a_token, q_skip, c_skip, p_skip = self.atom_attention_encoder(
                **atom_encoder_kwargs(input_feature_dict),
                r_l=r_noisy,
                s=s_trunk_s,
                z=z_pair_s,
                attn_metadata=attn_metadata,
                reduction=input_feature_dict.get("atom_reduction"),
            )
            n_token = a_token.shape[-2]

        # Alg. 20 line 4: add the conditioned single, then the token transformer.
        a_token = a_token.to(self.dtype)
        a_token = a_token + self.linear_no_bias_s(self.layernorm_s(s_single))

        # The pair bias has one copy per item. Keep the sample axis visible to
        # backends that broadcast it across samples.
        BS = B * S
        a_bs = a_token.reshape(BS, n_token, -1).to(self._token_dtype)
        # Shared noise keeps conditioning at [B, 1, N, C] through its projection.
        shared = s_single.shape[1] == 1 or s_single.stride(1) == 0
        if shared and isinstance(self.diffusion_transformer, ProtenixDiffusionTransformer):
            # One noise level for every sample: one row set, broadcast over the samples.
            s_bs = s_single[:, 0].to(self._token_dtype)
            if B > 1 and S > 1:
                a_bs = a_bs.view(B, S, n_token, -1)
                s_bs = s_bs.unsqueeze(1)
        elif B > 1 and S > 1 and isinstance(self.diffusion_transformer, ProtenixDiffusionTransformer):
            a_bs = a_bs.view(B, S, n_token, -1)
            s_bs = s_single.to(self._token_dtype)
        else:
            # External transformers retain their flat input contract.
            s_bs = s_single.expand(B, S, n_token, -1).reshape(BS, n_token, -1).to(self._token_dtype).contiguous()
        token_kwargs = {}
        if cache is not None and "token_pair_biases" in cache:
            token_kwargs["prepared_pair_biases"] = cache["token_pair_biases"]
        elif input_feature_dict.get("pair_mask") is not None and isinstance(
            self.diffusion_transformer, ProtenixDiffusionTransformer
        ):
            token_kwargs["prepared_pair_biases"] = self.diffusion_transformer.prepare_pair_biases(
                z_pair,
                pair_mask=input_feature_dict["pair_mask"],
                extra_bias=input_feature_dict.get("structural_pair_attn_bias"),
            )
        elif input_feature_dict.get("structural_pair_attn_bias") is not None:
            # OpenDDE's structural-token bias, added to every token-attention pair bias.
            token_kwargs["extra_bias"] = input_feature_dict["structural_pair_attn_bias"]
        # Prepared biases replace the pair, which then skips its cast.
        z_token = z_pair if "prepared_pair_biases" in token_kwargs else z_pair.to(self._token_dtype)
        if cache is not None and "token_conditioning_weights" in cache:
            token_kwargs["prepared_conditioning_weights"] = cache["token_conditioning_weights"]
        token_mask = input_feature_dict.get("token_mask")
        if token_mask is None:
            token_mask = a_bs.new_ones(B, n_token)
        a_bs = self.diffusion_transformer(a_bs, s_bs, z_token, token_mask, **token_kwargs)
        a_bs = self.layernorm_a(a_bs.reshape(BS, n_token, -1).to(self.dtype))

        a2t_bs = input_feature_dict["atom_to_token_idx"].unsqueeze(1).expand(B, S, -1).reshape(BS, -1)
        decoder_biases = None if cache is None else cache.get("atom_decoder_pair_biases")
        atom_mask = input_feature_dict.get("atom_mask")
        r_update = self.atom_attention_decoder(
            a2t_bs,
            a_bs,
            q_skip.reshape(BS, q_skip.shape[-2], -1),
            c_skip.reshape(BS, c_skip.shape[-2], -1),
            # Prepared biases replace the skip pair, which then only gives the window count.
            p_skip[:, 0] if decoder_biases is not None else p_skip.reshape(BS, *p_skip.shape[2:]),
            attn_metadata=attn_metadata,
            atom_mask=None if atom_mask is None else atom_mask[:, None].expand(B, S, -1).reshape(BS, -1),
            prepared_pair_biases=decoder_biases,
            prepared_conditioning=None if cache is None else cache.get("atom_decoder_conditioning"),
        )
        return r_update.reshape(B, S, n_atom, 3)

    def forward(
        self,
        x_noisy: torch.Tensor,
        t_hat_noise_level: torch.Tensor,
        input_feature_dict: dict[str, Any],
        s_inputs: torch.Tensor,
        s_trunk: torch.Tensor,
        z_trunk: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
        cache: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        """One EDM denoise step: ``x_noisy``, noise level → ``x_denoised``.

        Args:
            x_noisy: ``[B, S, N_atom, 3]``
            t_hat_noise_level: ``[B, S]`` or ``[B, 1]`` for shared sample noise
            s_inputs: ``[B, N_token, c_s_inputs]``
            s_trunk: ``[B, N_token, c_s]``
            z_trunk: ``[B, N_token, N_token, c_z]``
            cache: optional :meth:`prepare_cache` dict

        Returns:
            ``[B, S, N_atom, 3]`` denoised coordinates
        """
        r_noisy = x_noisy / torch.sqrt(self.sigma_data**2 + t_hat_noise_level**2)[..., None, None]
        r_update = self.f_forward(
            r_noisy, t_hat_noise_level, input_feature_dict, s_inputs, s_trunk, z_trunk, attn_metadata, cache
        )
        s_ratio = (t_hat_noise_level / self.sigma_data)[..., None, None].to(r_update.dtype)
        x_denoised = (
            1 / (1 + s_ratio**2) * x_noisy + t_hat_noise_level[..., None, None] / torch.sqrt(1 + s_ratio**2) * r_update
        ).to(r_update.dtype)
        return x_denoised


class ProtenixDiffusionSampler(nn.Module):
    """Protenix denoiser adapter composed with the shared AF3 EDM runtime."""

    def __init__(
        self,
        diffusion_module: nn.Module,
        *,
        gamma0: float = 0.8,
        gamma_min: float = 1.0,
        noise_scale: float = 1.003,
        step_scale: float = 1.5,
        s_max: float = 160.0,
        s_min: float = 4e-4,
        rho: float = 7.0,
        n_step: int = 200,
        use_cache: bool = False,
        frame_reuse_period: FrameReusePeriod = FRAME_REUSE_AUTO,
        sampler_schedule: Literal["karras", "blitz"] = "karras",
    ) -> None:
        if sampler_schedule not in ("karras", "blitz"):
            raise ValueError(f"sampler_schedule must be 'karras' or 'blitz'; got {sampler_schedule!r}")
        super().__init__()
        self.diffusion_module = diffusion_module
        self.graph = GraphRegion(self, "diffusion_module", diffusion_module.config.graph_optimization_config)
        # The integrator config's class selects the state update: Blitz's exponential
        # form under "blitz", the checkpoint's Euler otherwise.
        self.sampler_schedule = sampler_schedule
        integrator_cls, integrator_config_cls = (
            (BlitzEDMIntegrator, BlitzEDMIntegratorConfig)
            if sampler_schedule == "blitz"
            else (AF3EDMIntegrator, EDMIntegratorConfig)
        )
        self.integrator = integrator_cls(
            integrator_config_cls(gamma0=gamma0, gamma_min=gamma_min, noise_scale=noise_scale, step_scale=step_scale)
        )
        self.runner = GenerativeRunner()
        self.s_max = s_max
        self.s_min = s_min
        self.rho = rho
        self.n_step = n_step
        # OSS enable_diffusion_shared_vars_cache: precompute step-invariant
        # conditioning / reference base once per rollout.
        self.use_cache = use_cache
        # Approximation: in the churn-free tail, evaluate the denoiser every ``frame_reuse_period``
        # steps and map the previous prediction through each step's augmentation in between
        # (0: off; "auto": on for the evaluated step counts).
        self.frame_reuse_period = frame_reuse_period

    def denoise(
        self,
        x_noisy: torch.Tensor,
        sigma_hat: torch.Tensor,
        *,
        batch_shape: tuple[int, ...],
        n_sample: int,
        input_feature_dict: dict[str, Any],
        s_inputs: torch.Tensor,
        s_trunk: torch.Tensor,
        z_trunk: torch.Tensor | None,
        attn_metadata: AttentionMetadata | None,
        cache: dict[str, Any] | None,
    ) -> torch.Tensor:
        # A singleton sample axis survives both dtype conversion and graph cloning.
        # Coordinate scaling broadcasts it over samples; conditioning runs once.
        t_hat = sigma_hat.reshape((1,) * (len(batch_shape) + 1)).expand(*batch_shape, 1).to(x_noisy.dtype)
        return self.graph(
            x_noisy=x_noisy,
            t_hat_noise_level=t_hat,
            input_feature_dict=input_feature_dict,
            s_inputs=s_inputs,
            s_trunk=s_trunk,
            z_trunk=z_trunk,
            attn_metadata=attn_metadata,
            cache=cache,
        )

    def noise_schedule(
        self, n_step: int | None = None, device: torch.device | None = None, dtype: torch.dtype = torch.float32
    ) -> torch.Tensor:
        """AF3 inference noise schedule (``[n_step + 1]``, final step -> 0).

        Under the "blitz" sampler schedule the same endpoints are spaced evenly
        in log sigma instead of Karras's rho discretisation.
        """
        if self.sampler_schedule == "blitz":
            return BlitzScheduleConfig(
                sigma_data=self.diffusion_module.sigma_data, s_max=self.s_max, s_min=self.s_min, final="zero"
            ).build(num_steps=n_step or self.n_step, device=device, dtype=dtype)
        return EDMScheduleConfig(
            sigma_data=self.diffusion_module.sigma_data,
            s_max=self.s_max,
            s_min=self.s_min,
            rho=self.rho,
            final="zero",
        ).build(num_steps=n_step or self.n_step, device=device, dtype=dtype)

    def sample_coords(
        self,
        input_feature_dict: dict[str, Any],
        s_inputs: torch.Tensor,
        s_trunk: torch.Tensor,
        z_trunk: torch.Tensor,
        *,
        num_sampling_steps: int | None = None,
        N_sample: int = 1,
        attn_metadata: AttentionMetadata | None = None,
        atom_mask: torch.Tensor | None = None,
        drop_consumed_relp: bool = False,
        drop_consumed_features: bool = False,
        seed: int | None = None,
    ) -> torch.Tensor:
        """Build the AF3 schedule and run the shared EDM integrator.

        ``drop_consumed_relp`` / ``drop_consumed_features`` free ~9 GB ``relp``
        (and ref/window tensors) once pair conditioning / prepare_cache no
        longer need them — only safe when the caller owns the feature dict.

        Args:
            s_inputs: ``[*batch, N_token, c_s_inputs]``
            s_trunk: ``[*batch, N_token, c_s]``
            z_trunk: ``[*batch, N_token, N_token, c_z]``
            N_sample: diffusion sample count ``S``

        Returns:
            ``[*batch, N_sample, N_atom, 3]`` predicted coordinates
        """
        N_atom = input_feature_dict["atom_to_token_idx"].size(-1)
        batch_shape = s_inputs.shape[:-2]
        device, dtype = s_inputs.device, s_inputs.dtype
        if atom_mask is None:
            atom_mask = input_feature_dict.get("ref_mask")
            physical = input_feature_dict.get("atom_mask")
            if physical is not None:
                atom_mask = physical if atom_mask is None else atom_mask * physical
        mask = None if atom_mask is None else atom_mask.unsqueeze(-2).to(dtype)
        schedule = self.noise_schedule(num_sampling_steps, device, torch.float32)
        sampling_features = input_feature_dict
        if not self.use_cache:
            extra: dict[str, Any] = {}
            reduction = self.diffusion_module.atom_attention_encoder.prepare_reduction(
                input_feature_dict["atom_to_token_idx"], s_trunk.shape[-2], input_feature_dict.get("atom_mask")
            )
            if reduction is not None:
                extra["atom_reduction"] = reduction
            if "relp" not in input_feature_dict:
                extra["relp"] = self.diffusion_module.diffusion_conditioning.relpe.generate_relp(
                    asym_id=input_feature_dict["asym_id"],
                    residue_index=input_feature_dict["residue_index"],
                    entity_id=input_feature_dict["entity_id"],
                    token_index=input_feature_dict["token_index"],
                    sym_id=input_feature_dict["sym_id"],
                )
            if extra:
                sampling_features = {**input_feature_dict, **extra}
        cache = None
        if self.use_cache:
            cache = self.diffusion_module.prepare_cache(input_feature_dict, s_inputs, s_trunk, z_trunk, attn_metadata)
            attn_metadata = cache["attn_metadata"]
            # Once token_pair_biases are precomputed, pair_z is never read during denoising;
            # drop it before the 200-step loop so it is neither held live nor cloned into the graph.
            if "token_pair_biases" in cache and "pair_z" in cache:
                cache = {k: v for k, v in cache.items() if k != "pair_z"}
            # relp is dead once prepare_cache has consumed it; drop before the
            # loop so its memory frees across every denoise step.
            if drop_consumed_features:
                for name in DIFFUSION_CONSUMED_FEATURES:
                    input_feature_dict.pop(name, None)
                if "token_pair_biases" in cache:
                    input_feature_dict.pop("structural_pair_attn_bias", None)
            elif drop_consumed_relp:
                input_feature_dict.pop("relp", None)
        # Cached denoising never reads z_trunk; passing None avoids cloning [B, N, N, c_z] into the CUDA graph.
        step_z_trunk = None if cache is not None else z_trunk
        item_streams = ()
        physical = input_feature_dict.get("atom_mask")
        if seed is not None and physical is not None and len(batch_shape) == 1:
            # Draw quaternion, translation and atom noise in the same order and shapes as B=1.
            # Use the last physical slot so an internal hole never truncates later atoms.
            slots = torch.arange(1, N_atom + 1, device=device)
            lengths = (slots * physical.bool()).amax(-1).tolist()
            if len(lengths) > 1 or lengths[0] < N_atom:
                item_streams = tuple((n, torch.Generator(device=device).manual_seed(seed)) for n in lengths)
        plan = EDMRolloutPlan(
            schedule=schedule,
            coords_shape=(*batch_shape, N_sample, N_atom, 3),
            device=device,
            dtype=dtype,
            atom_mask=mask,
            item_streams=item_streams,
            integrator_config=self.integrator.config,
        )

        def evaluate(x_noisy: torch.Tensor, sigma_hat: torch.Tensor) -> torch.Tensor:
            return self.denoise(
                x_noisy,
                sigma_hat,
                batch_shape=batch_shape,
                n_sample=N_sample,
                input_feature_dict=sampling_features,
                s_inputs=s_inputs,
                s_trunk=s_trunk,
                z_trunk=step_z_trunk,
                attn_metadata=attn_metadata,
                cache=cache,
            )

        integrator, predict = wrap_for_frame_reuse(
            self.integrator, self.frame_reuse_period, plan, evaluate, training=self.training
        )
        with SamplingContext.graph_safe(device, seed) as context:
            coords = self.runner.run(integrator, plan, predict, context).final_state
        if isinstance(integrator, FrameReuseEDMIntegrator):
            logger.debug("Frame reuse rollout: %s", integrator.receipt)
        # Uncached rollout reads relp every step — free only after the loop.
        if not self.use_cache:
            if drop_consumed_features:
                for name in DIFFUSION_CONSUMED_FEATURES:
                    input_feature_dict.pop(name, None)
            elif drop_consumed_relp:
                input_feature_dict.pop("relp", None)
        return coords
