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
"""OpenDDE model configuration.

OpenDDE 2.0.0 is a protenix-v2 fork: the residue trunk is protenix-v2 at
``c_s=512`` and ``c_z=512`` (``config/model_registry.py`` ``opendde_v2``), the
distogram has 96 bins, ``constraint_embedder`` projects canonical 5-channel
distance constraints into the pair representation, and the diffusion module
conditions on a 256-channel pair compressed from the trunk's 512. After the
trunk, the structural-token expander and a 4-block pairformer refiner map
residue tokens to structural tokens for diffusion.
"""

from dataclasses import replace

from pydantic import Field

from bionemo_ir._torch.graph_optimization.config import CUDAGraphOptimizationConfig
from bionemo_ir.configs import BaseConfig, PairformerConfig
from bionemo_ir.hubs import FoldingSupportMatrix as SupMat
from bionemo_ir.models.protenix.config import (
    ConfidenceHeadConfig,
    ConfidenceSummaryConfig,
    ConstraintEmbedderConfig,
    DiffusionAtomAttentionEncoderConfig,
    DiffusionConditioningConfig,
    DiffusionModuleConfig,
    DistogramHeadConfig,
    EDMSamplingConfig,
    ProtenixConfig,
    ProtenixMSAModuleConfig,
    RelativePositionEncodingConfig,
    TemplateEmbedderConfig,
    TrunkConfig,
)


class _Default:
    """OpenDDE v2.0.0 dimensions that differ from protenix-v2."""

    c_s: int = 512  # protenix-v2: 384
    c_z: int = 512  # protenix-v2: 256
    pairwise_head_width: int = 32
    pairformer_n_blocks: int = 48
    pairformer_n_heads: int = 16
    confidence_n_blocks: int = 4
    distogram_bins: int = 96  # protenix-v2: 64
    # Structural-token refiner (``structural_refiner``): 4 blocks, 8 heads, pair transition x2.
    refiner_n_blocks: int = 4
    refiner_n_heads: int = 8
    refiner_pair_transition_factor: int = 2
    # Diffusion pair width (``c_z_pair_diffusion``); the trunk's 512 is compressed to it.
    c_z_pair_diffusion: int = 256
    distance_constraint_channels: int = 5
    # CUDA-graph token caps scaled for OpenDDE v2's wider residue pair channel (c_z=512 trunk/confidence)
    # so static graph pools do not crowd out the eager structural-token refiner on 80 GiB GPUs.
    # Diffusion runs at c_z=256 (matching protenix-v2) and inherits ``diffusion_graph_max_tokens()`` (2048 on >=64 GiB).
    trunk_graph_max_tokens: int = 512
    confidence_graph_max_tokens: int = 512


def _cap_graph_tokens(
    graph_cfg: CUDAGraphOptimizationConfig | None, max_tokens: int
) -> CUDAGraphOptimizationConfig | None:
    """Return a copy of ``graph_cfg`` whose ``num_tokens`` acceptance cap is at most ``max_tokens``."""
    if graph_cfg is None:
        return None
    routing = graph_cfg.input_routing_config
    dims = [
        replace(d, dim_len_max=min(d.dim_len_max, max_tokens))
        if d.name == "num_tokens" and d.dim_len_max is not None
        else d
        for d in routing.input_acceptance_dims
    ]
    return graph_cfg.model_copy(
        update={"input_routing_config": routing.model_copy(update={"input_acceptance_dims": dims})}
    )


def _pairformer_config(
    num_blocks: int, num_heads: int = _Default.pairformer_n_heads, pair_transition_factor: int = 4
) -> PairformerConfig:
    """Protenix-v2 pairformer (``hidden_scale_up``: pair heads ``c_z // 32``) at OpenDDE's ``c_s``/``c_z``."""
    return PairformerConfig(
        token_s=_Default.c_s,
        token_z=_Default.c_z,
        num_blocks=num_blocks,
        num_heads=num_heads,
        pairwise_head_width=_Default.pairwise_head_width,
        pairwise_num_heads=_Default.c_z // _Default.pairwise_head_width,
        no_update_s=False,
        attention_initial_norm=True,
        pair_transition_factor=pair_transition_factor,
        version="v1",
        dtype="bfloat16",
    )


def _diffusion_module_config() -> DiffusionModuleConfig:
    """Protenix-v2 diffusion module at ``c_s=512`` on a 256-channel pair (trunk ``z`` compressed 512 -> 256)."""
    c_s = _Default.c_s
    c_z = _Default.c_z_pair_diffusion
    base = DiffusionModuleConfig()
    return DiffusionModuleConfig(
        graph_optimization_config=base.graph_optimization_config,
        c_s=c_s,
        c_z=c_z,
        diffusion_conditioning_config=DiffusionConditioningConfig(
            c_s=c_s, c_z=c_z, c_z_trunk=_Default.c_z, relpe_config=RelativePositionEncodingConfig(c_z=c_z)
        ),
        atom_encoder_config=DiffusionAtomAttentionEncoderConfig(c_s=c_s, c_z=c_z),
        token_transformer_config=base.token_transformer_config.model_copy(
            update={"dim_single_cond": c_s, "dim_pairwise": c_z}
        ),
    )


def _trunk_config() -> TrunkConfig:
    base = TrunkConfig()
    return TrunkConfig(
        graph_optimization_config=_cap_graph_tokens(base.graph_optimization_config, _Default.trunk_graph_max_tokens),
        c_s=_Default.c_s,
        c_z=_Default.c_z,
        template_embedder_config=TemplateEmbedderConfig(c_z=_Default.c_z),
        msa_module_config=ProtenixMSAModuleConfig(
            c_z=_Default.c_z,
            c_hidden_mul=_Default.c_z,
            no_heads_pair=_Default.c_z // _Default.pairwise_head_width,
            # Boltz-style MSABlock: the MSA stack (all blocks, the last too) runs before the OPM.
            opm_first=False,
            # ``subsample_msa_feature_dict_valid_first(num_msa=msa_depth)`` on every recycle: all rows when the
            # pool has at most ``msa_depth``=1280 (in a shuffled order z does not depend on), else 1280 random ones.
            sample_rows=True,
            sample_cutoff=1280,
            sample_valid_first=True,
        ),
        pairformer_config=_pairformer_config(_Default.pairformer_n_blocks),
    )


class ShapeComplementarityConfig(BaseConfig):
    """``confidence.shape_comp`` and ``confidence.weight.alpha_shape_comp`` (``config/model_base.py``)."""

    alpha_shape_comp: float = 3e-2
    # The ranking weights only gate whether the scores are computed (``_should_compute_shape_comp``).
    pair_weight: float = 0.4
    token_weight: float = 1.0
    global_weight: float = 0.4
    density_sigma: float = 1.5
    interface_cutoff: float = 16.0
    gap_mean: float = 6.0
    gap_scale: float = 3.0
    clash_distance: float = 2.0
    clash_scale: float = 0.5
    pool_temperature: float = 16.0
    normal_strength_min: float = 1e-4
    pair_chunk_size: int | None = 128
    eps: float = 1e-6

    @property
    def enabled(self) -> bool:
        return any(self.alpha_shape_comp * w > 0 for w in (self.pair_weight, self.token_weight, self.global_weight))

    def field_kwargs(self) -> dict:
        """The keyword arguments of ``compute_shape_complementarity_fields``."""
        names = (
            "density_sigma",
            "interface_cutoff",
            "gap_mean",
            "gap_scale",
            "clash_distance",
            "clash_scale",
            "pool_temperature",
            "normal_strength_min",
            "pair_chunk_size",
            "eps",
        )
        return {name: getattr(self, name) for name in names}


def _confidence_head_config() -> ConfidenceHeadConfig:
    return ConfidenceHeadConfig(
        graph_optimization_config=_cap_graph_tokens(
            ConfidenceHeadConfig().graph_optimization_config, _Default.confidence_graph_max_tokens
        ),
        c_s=_Default.c_s,
        c_z=_Default.c_z,
        pairformer_config=_pairformer_config(_Default.confidence_n_blocks),
    )


class OpenDDEConfig(ProtenixConfig):
    """Top-level OpenDDE 2.0.0 model config."""

    c_s: int = _Default.c_s
    c_z: int = _Default.c_z
    relative_position_encoding_config: BaseConfig = Field(
        default_factory=lambda: RelativePositionEncodingConfig(c_z=_Default.c_z)
    )
    constraint_embedder_config: BaseConfig = Field(
        default_factory=lambda: ConstraintEmbedderConfig(
            c_constraint_z=_Default.c_z,
            distance_enable=True,
            distance_c_z_input=_Default.distance_constraint_channels,
        )
    )
    trunk_config: BaseConfig = Field(default_factory=_trunk_config)
    structural_refiner_config: BaseConfig = Field(
        default_factory=lambda: _pairformer_config(
            _Default.refiner_n_blocks, _Default.refiner_n_heads, _Default.refiner_pair_transition_factor
        )
    )
    diffusion_module_config: BaseConfig = Field(default_factory=_diffusion_module_config)
    edm_sampling_config: BaseConfig = Field(default_factory=EDMSamplingConfig)
    distogram_head_config: BaseConfig = Field(
        default_factory=lambda: DistogramHeadConfig(c_z=_Default.c_z, no_bins=_Default.distogram_bins)
    )
    confidence_head_config: BaseConfig = Field(default_factory=_confidence_head_config)
    # Contact probabilities from the 96-bin distogram (0.25 Å bins over 2-26 Å): the original's contact_probs sum
    # the first 24 bins (centers below 8 Å; on its own 7r6r logits relL2 5e-8), which 2.25-25.75 Å (23) does not.
    confidence_summary_config: BaseConfig = Field(
        default_factory=lambda: ConfidenceSummaryConfig(distogram_bins=(2.0, 26.0, _Default.distogram_bins))
    )
    shape_complementarity_config: BaseConfig = Field(default_factory=ShapeComplementarityConfig)


MODEL_NAME = SupMat.OpenDDE

PRETRAINED_CONFIG_REGISTRY = {MODEL_NAME: OpenDDEConfig}
