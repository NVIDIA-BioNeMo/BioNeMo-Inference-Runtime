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
"""Protenix model configuration.

Defaults track the ``protenix-v2`` checkpoint (ByteDance OSS
``configs_base.py`` + ``configs_model_type.py`` overrides).
"""

from typing import Literal

from pydantic import ConfigDict, Field, ValidationInfo, field_validator

from bionemo_ir._torch.graph_optimization.config import CUDAGraphOptimizationConfig, NamedDimTies
from bionemo_ir._torch.graph_optimization.graph_policy import (
    diffusion_graph_max_tokens,
    exact_graph_config,
    pairformer_graph_config,
    trunk_graph_config,
)
from bionemo_ir._torch.modules.protenix._common import DENOISER_FEATURE_KEYS
from bionemo_ir._torch.sampling.frame_reuse import FrameReuseSetting, require_forced_reuse
from bionemo_ir.configs import (
    BaseConfig,
    DiffusionTransformerConfig,
    FeatureDictPadSpec,
    MSAModuleStackConfig,
    PairformerConfig,
    TrunkPadSpec,
)
from bionemo_ir.hubs import FoldingSupportMatrix as SupMat


def _diffusion_graph_config() -> CUDAGraphOptimizationConfig:
    return exact_graph_config(
        named_dims=(
            NamedDimTies(
                name="num_tokens",
                input_dims=(("s_inputs", (-2,)), ("s_trunk", (-2,))),
            ),
        ),
        max_tokens=diffusion_graph_max_tokens(),
        stable_kwargs=("input_feature_dict", "s_inputs", "s_trunk", "z_trunk", "cache"),
        feature_kwargs={"input_feature_dict": DENOISER_FEATURE_KEYS},
    )


class _Default:
    """protenix-v2 dimension defaults.

    Only ``c_z`` is raised (128 -> 256) vs the base config; input-embedder
    atom/token dims stay at base values.
    """

    c_s: int = 384
    c_z: int = 256  # protenix-v2: 128 -> 256
    c_token: int = 384
    c_atom: int = 128
    c_atompair: int = 16
    # InputFeatureEmbedder: c_token + restype(32) + profile(32) + deletion_mean(1)
    c_s_inputs: int = 449
    n_queries: int = 32
    n_keys: int = 128
    atom_n_blocks: int = 3
    atom_n_heads: int = 4
    r_max: int = 32
    s_max: int = 2
    # Diffusion token channel is wider than the embedder (768 vs 384); EDM data std
    diffusion_c_token: int = 768
    c_noise_embedding: int = 256
    sigma_data: float = 16.0
    # Template (hidden_scale_up): stack at c=64, heads = c // 32
    template_c: int = 64
    template_n_blocks: int = 2
    template_pairwise_head_width: int = 32
    template_num_intermediate_factor: int = 2
    max_atoms_per_token: int = 24  # DNA G = 23
    n_cycle: int = 10
    c_m: int = 128  # protenix-v2: 64 -> 128
    msa_n_blocks: int = 4
    pairformer_n_blocks: int = 48
    pairformer_n_heads: int = 16
    pairwise_head_width: int = 32


def _atom_transformer_config() -> DiffusionTransformerConfig:
    """Local-windowed atom DiT: chained KV AdaLN, AdaLN-zero gate, bias_proj.

    ``chain_kv_norm`` / ``pair_norm`` / ``initial_norm`` are extras on
    ``BaseConfig``. ``precompute_bias`` mega-GEMMs all layers' pair bias.
    """
    return DiffusionTransformerConfig(
        num_blocks=_Default.atom_n_blocks,
        num_heads=_Default.atom_n_heads,
        dim=_Default.c_atom,
        dim_single_cond=_Default.c_atom,
        dim_pairwise=_Default.c_atompair,
        bias_proj=True,
        pair_norm=True,
        post_layer_norm=False,
        initial_norm=False,
        attention_initial_norm=False,
        use_ada_layer_norm=True,
        use_separate_layer_norm=True,
        chain_kv_norm=True,
        attn_output_gate=True,
        conditioned_transition_using_silu=True,
        transition_expansion_factor=2,
        # Mega-GEMM: one GEMM for all layers' pair bias (folds per-layer LN gamma).
        precompute_bias=True,
        pairwise_attention_backend="SDPA",
        version="v2",
    )


class InputFeatureEmbedderConfig(BaseConfig):
    """``protenix-v2`` input embedder (no coords, ESM off). Output width ``c_s_inputs``."""

    c_token: int = _Default.c_token
    c_atom: int = _Default.c_atom
    c_atompair: int = _Default.c_atompair
    c_s_inputs: int = _Default.c_s_inputs
    n_queries: int = _Default.n_queries
    n_keys: int = _Default.n_keys
    has_coords: bool = False
    # protenix-v2 disables ESM; embedding_dim is the class fallback (esm2-3b).
    esm_enabled: bool = False
    esm_embedding_dim: int = 2560
    atom_transformer_config: DiffusionTransformerConfig = _atom_transformer_config()
    # The atom transformer's precision; ``None`` follows ``dtype``.
    atom_transformer_dtype: str | None = None


class RelativePositionEncodingConfig(BaseConfig):
    """RPE: ``fix_sym_check=True``, ``cyclic_pos_enc=False``; relp width ``4*r_max+2*s_max+7``."""

    r_max: int = _Default.r_max
    s_max: int = _Default.s_max
    c_z: int = _Default.c_z
    fix_sym_check: bool = True
    cyclic_pos_enc: bool = False


class TemplateEmbedderConfig(BaseConfig):
    """Template embedder with ``hidden_scale_up`` pair stack at ``c=64``."""

    c: int = _Default.template_c
    c_z: int = _Default.c_z
    n_blocks: int = _Default.template_n_blocks
    pairwise_head_width: int = _Default.template_pairwise_head_width
    pairwise_num_heads: int = _Default.template_c // _Default.template_pairwise_head_width
    num_intermediate_factor: int = _Default.template_num_intermediate_factor
    # Inner pair stack bf16; outer projections/LNs follow ``dtype``.
    pairformer_dtype: str = "bfloat16"
    # bf16 stack precision (not fp32 tri-mul accum) — matches trunk/MSA; fp32
    # would double tri-mul activation and block fused kernels.
    trimul_high_precision: bool = False


class ConstraintEmbedderConfig(BaseConfig):
    """Optional constraint pair embedders; all off in protenix-v2 (returns ``None``).

    Substructure embedder is not ported (raises if enabled).
    """

    c_constraint_z: int = _Default.c_z
    pocket_enable: bool = False
    pocket_c_z_input: int = 1
    contact_enable: bool = False
    contact_c_z_input: int = 2
    contact_atom_enable: bool = False
    contact_atom_c_z_input: int = 2
    distance_enable: bool = False
    distance_c_z_input: int = 5
    substructure_enable: bool = False


def _token_transformer_config() -> DiffusionTransformerConfig:
    """Global token DiT on ``c_token=768``, conditioned on trunk ``c_s``/``c_z``."""
    return DiffusionTransformerConfig(
        num_blocks=24,
        num_heads=16,
        dim=_Default.diffusion_c_token,
        dim_single_cond=_Default.c_s,
        dim_pairwise=_Default.c_z,
        bias_proj=True,
        pair_norm=True,
        initial_norm=True,
        attention_initial_norm=False,
        use_ada_layer_norm=True,
        use_separate_layer_norm=False,
        chain_kv_norm=False,
        attn_output_gate=True,
        conditioned_transition_using_silu=True,
        transition_expansion_factor=2,
        precompute_bias=True,
        pairwise_attention_backend="SDPA",
        version="v2",
    )


class DiffusionConditioningConfig(BaseConfig):
    """Diffusion conditioning. Pair path has its own ``relpe`` (separate from trunk RPE).

    OSS pair-conditioning / noise single path stay fp32; cached ``pair_z`` is
    ``z_pair_dtype``.
    """

    c_s: int = _Default.c_s
    c_z: int = _Default.c_z
    c_s_inputs: int = _Default.c_s_inputs
    c_noise_embedding: int = _Default.c_noise_embedding
    sigma_data: float = _Default.sigma_data
    relpe_config: BaseConfig = RelativePositionEncodingConfig()
    # When set, ``z_trunk`` enters at this width and is compressed to ``c_z`` before pair conditioning (OpenDDE).
    c_z_trunk: int | None = None
    # Pair-conditioning / noise single path stay fp32; store rollout-cached
    # ``pair_z`` in bf16 (consumed by bf16 transformers; fp32 would double resident mem).
    z_pair_dtype: str = "bfloat16"
    dtype: str = "float32"


class DiffusionAtomAttentionEncoderConfig(BaseConfig):
    """Coord-conditioned atom encoder (``has_coords=True``); fp32 (diffusion upcasts)."""

    c_token: int = _Default.diffusion_c_token
    c_atom: int = _Default.c_atom
    c_atompair: int = _Default.c_atompair
    c_s: int = _Default.c_s
    c_z: int = _Default.c_z
    n_queries: int = _Default.n_queries
    n_keys: int = _Default.n_keys
    has_coords: bool = True
    atom_transformer_config: DiffusionTransformerConfig = _atom_transformer_config()
    dtype: str = "float32"
    # The atom transformer's precision; ``None`` follows ``dtype``.
    atom_transformer_dtype: str | None = None


class AtomAttentionDecoderConfig(BaseConfig):
    """Atom decoder projecting token ``a`` to per-atom coord updates; fp32."""

    c_token: int = _Default.diffusion_c_token
    c_atom: int = _Default.c_atom
    c_atompair: int = _Default.c_atompair
    n_queries: int = _Default.n_queries
    n_keys: int = _Default.n_keys
    atom_transformer_config: DiffusionTransformerConfig = _atom_transformer_config()
    dtype: str = "float32"
    # The atom transformer's precision; ``None`` follows ``dtype``.
    atom_transformer_dtype: str | None = None


class EDMSamplingConfig(BaseConfig):
    """Diffusion sampling + noise schedule (OSS ``inference_noise_scheduler`` defaults).

    ``enable_diffusion_shared_vars_cache`` precomputes step-invariant shared vars
    once per rollout (numerically identical to the uncached path).
    """

    # Check assignments too: the documented way to change ``frame_reuse_period`` is to assign it.
    model_config = ConfigDict(validate_assignment=True)

    n_step: int = 25
    s_max: float = 160.0
    s_min: float = 4e-4
    rho: float = 7.0
    gamma0: float = 0.8
    gamma_min: float = 1.0
    noise_scale_lambda: float = 1.003
    step_scale_eta: float = 1.5
    sampler_schedule: Literal["karras", "blitz"] = Field(
        default="blitz",
        description=(
            "Blitz discretisation of the diffusion sampler (training-free; the denoiser is the checkpoint's"
            ' own). "blitz" (default) keeps the same noise endpoints and churn but spaces the levels evenly'
            " in log sigma and takes the exponential update x' = r^S x + (1 - r^S) D with r = sigma_next /"
            " sigma_hat, which stays stable at the large steps a reduced n_step affords."
            ' "karras" is the checkpoint\'s rho-discretized noise schedule with the Euler update.'
        ),
    )
    enable_diffusion_shared_vars_cache: bool = True
    frame_reuse_period: FrameReuseSetting = Field(
        default="auto",
        description=(
            "Approximation: in the churn-free tail of the rollout, run the denoiser every this many steps and map the"
            ' previous prediction through each step\'s augmentation in between. "auto" (default) uses period 4 when'
            " the rollout has 100, 150, 200 or 400 steps and runs exact otherwise; 0 is always exact; 4 forces reuse"
            " and rejects other step counts."
        ),
    )

    # Field validators, not a model validator: a rejected assignment then leaves the config unchanged.
    @field_validator("n_step")
    @classmethod
    def _n_step_fits_a_forced_frame_reuse_period(cls, n_step: int, info: ValidationInfo) -> int:
        # On construction the period comes later and checks n_step itself; on assignment it is in ``info.data``.
        require_forced_reuse(info.data.get("frame_reuse_period", 0), n_step)
        return n_step

    @field_validator("frame_reuse_period")
    @classmethod
    def _forced_frame_reuse_period_fits_n_step(cls, period: int | str, info: ValidationInfo) -> int | str:
        if "n_step" in info.data:
            require_forced_reuse(period, info.data["n_step"])
        return period


class DiffusionModuleConfig(BaseConfig):
    """Diffusion module; runs in fp32 (OSS upcasts token path / EDM math)."""

    graph_optimization_config: CUDAGraphOptimizationConfig | None = Field(
        default_factory=_diffusion_graph_config, description="CUDA-graph policy for one denoising step."
    )
    c_s: int = _Default.c_s
    c_z: int = _Default.c_z
    c_token: int = _Default.diffusion_c_token
    n_queries: int = _Default.n_queries
    n_keys: int = _Default.n_keys
    sigma_data: float = _Default.sigma_data
    diffusion_conditioning_config: BaseConfig = DiffusionConditioningConfig()
    atom_encoder_config: BaseConfig = DiffusionAtomAttentionEncoderConfig()
    token_transformer_config: DiffusionTransformerConfig = _token_transformer_config()
    atom_decoder_config: BaseConfig = AtomAttentionDecoderConfig()
    dtype: str = "float32"


class DistogramHeadConfig(BaseConfig):
    """Distogram head; fp32 (OSS disables autocast)."""

    c_z: int = _Default.c_z
    no_bins: int = 64
    dtype: str = "float32"


def _pairformer_config(num_blocks: int = _Default.pairformer_n_blocks) -> PairformerConfig:
    """Pairformer: ``version=v1`` + ``attention_initial_norm``; trunk + confidence head."""
    return PairformerConfig(
        token_s=_Default.c_s,
        token_z=_Default.c_z,
        num_blocks=num_blocks,
        num_heads=_Default.pairformer_n_heads,
        pairwise_head_width=_Default.pairwise_head_width,
        pairwise_num_heads=_Default.c_z // _Default.pairwise_head_width,
        no_update_s=False,
        attention_initial_norm=True,
        version="v1",
        dtype="bfloat16",
    )


class ConfidenceHeadConfig(BaseConfig):
    """Confidence head: projections/readouts fp32, inner pairformer bf16."""

    graph_optimization_config: CUDAGraphOptimizationConfig | None = Field(
        default_factory=pairformer_graph_config, description="CUDA-graph policy for the per-sample Pairformer stack."
    )
    c_s: int = _Default.c_s
    c_z: int = _Default.c_z
    c_s_inputs: int = _Default.c_s_inputs
    b_pae: int = 64
    b_pde: int = 64
    b_plddt: int = 50
    b_resolved: int = 2
    max_atoms_per_token: int = _Default.max_atoms_per_token
    distance_bin_start: float = 3.25
    distance_bin_end: float = 52.0
    distance_bin_step: float = 1.25
    pairformer_config: BaseConfig = _pairformer_config(num_blocks=4)
    dtype: str = "float32"
    # Tensors padded around the confidence pairformer.
    token_pad_spec: TrunkPadSpec = TrunkPadSpec(
        single_channel=("s",),
        pair_channel=("z",),
        single_last=("mask",),
        pair_last=("pair_mask",),
    )


class ProtenixMSAModuleConfig(MSAModuleStackConfig):
    """MSA module wrapping the shared ``MSAModuleStack``; embed uses ``c_s_inputs``/``msa_input_dim``."""

    c_m: int = _Default.c_m
    c_z: int = _Default.c_z
    # MSAStack default per-head width c=8 (OSS MSABlock does not pass c).
    c_hidden_msa_att: int = 8
    c_hidden_opm: int = 32
    c_hidden_mul: int = _Default.c_z
    c_hidden_pair_att: int = _Default.pairwise_head_width
    no_heads_msa: int = 8
    no_heads_pair: int = _Default.c_z // _Default.pairwise_head_width
    transition_n: int = 4
    no_blocks: int = _Default.msa_n_blocks
    opm_first: bool = True
    # OPM / PWA fall back to CHUNK_REGISTRY defaults. MSA Transition is row-chunked
    # via ``MSA_TRANSITION`` (OSS msa_chunk_size=2048) — needed for deep MSAs.
    opm_chunk_size: int = None
    opm_mask_chunk_size: int = None
    msa_att_row_chunk_size: int = None
    dtype: str = "bfloat16"
    c_s_inputs: int = _Default.c_s_inputs
    msa_input_dim: int = 34  # one-hot msa (32) + has_deletion (1) + deletion (1)
    sample_rows: bool = Field(default=True, description="Resample MSA rows on every inference recycle.")
    sample_cutoff: int = Field(default=16384, ge=1, description="Maximum sampled MSA rows.")
    sample_valid_first: bool = Field(
        default=False,
        description="Keep min(N_msa, sample_cutoff) rows, preferring rows with a valid msa_mask entry (OpenDDE).",
    )


class TrunkConfig(BaseConfig):
    """Recycling trunk (template + MSA + pairformer).

    ``use_template`` gates the embedder in the loop (OSS always runs it when
    ``n_blocks > 0``; the OSS flag only controls the featurizer).
    """

    graph_optimization_config: CUDAGraphOptimizationConfig | None = Field(
        default_factory=trunk_graph_config, description="CUDA-graph policy for one trunk recycle."
    )
    c_s: int = _Default.c_s
    c_z: int = _Default.c_z
    n_cycle: int = _Default.n_cycle
    recycle_early_stop_tolerance: float = Field(
        default=0.5,
        description=(
            "Recycle early stop (AF2Complex criterion, openfold2's"
            " ``recycle_early_stop_tolerance`` dialect): after each trunk cycle from the second one on, stop"
            " recycling when the masked RMSD movement of the distogram's expected pair distances between two"
            " consecutive cycles is at most this many Angstrom. 0 disables early stop and keeps the exact"
            " ``n_cycle`` loop."
        ),
    )
    # bf16 halves resident pair state but is opt-in: it drifts from fp32 over a
    # ten-cycle recycling run.
    pair_state_dtype: str = "float32"
    use_template: bool = True
    template_embedder_config: BaseConfig = TemplateEmbedderConfig()
    msa_module_config: BaseConfig = ProtenixMSAModuleConfig()
    pairformer_config: BaseConfig = _pairformer_config()
    # Tensors the trunk pads to a multiple of 8 tokens, MSA and template features included.
    token_pad_spec: TrunkPadSpec = TrunkPadSpec(
        single_channel=("s_inputs", "s_init"),
        pair_channel=("z_init",),
        single_last=("token_mask",),
        pair_last=("pair_mask",),
        feature_dict=FeatureDictPadSpec(
            single_last=("msa", "msa_mask", "has_deletion", "deletion_value", "asym_id", "template_aatype"),
            pair_last=("template_pseudo_beta_mask", "template_backbone_frame_mask"),
            pair_channel=("template_distogram", "template_unit_vector"),
        ),
    )


class ConfidenceSummaryConfig(BaseConfig):
    """Postprocess bin ranges and ``ranking_score`` weights."""

    plddt_bins: tuple = (0.0, 1.0, 50)
    pde_bins: tuple = (0.0, 32.0, 64)
    pae_bins: tuple = (0.0, 32.0, 64)
    distogram_bins: tuple = (2.3125, 21.6875, 64)
    contact_threshold: float = 8.0
    af3_clash_threshold: float = 1.1
    iptm_weight: float = 0.8
    ptm_weight: float = 0.2
    disorder_weight: float = 0.5
    clash_penalty: float = 100.0


class ProtenixConfig(BaseConfig):
    """Top-level protenix-v2 model config."""

    compact_output: bool = Field(
        default=False, description="Keep pipeline outputs; skip unused heads and chain metrics."
    )
    skip_zero_update_nodes: bool = Field(
        default=True,
        description=(
            "Truncate pairformer nodes whose checkpoint parameters are all below 1e-30 in magnitude; the model's"
            " state_dict then omits their parameters. Turn off to export a full state_dict."
        ),
    )
    use_msa: bool = Field(default=True, description="Use supplied alignments; otherwise use the query alone.")
    use_rna_msa: bool = Field(
        default=False, description="Use supplied RNA alignments, as the release does when enabled."
    )
    msa_pair_as_unpair: bool = Field(default=True, description="Include paired alignments in the unpaired pool.")
    max_msa_rows: int = Field(default=16384, ge=1, description="Maximum assembled alignment depth, including query.")
    max_paired_per_species: int = Field(default=600, ge=1, description="Maximum paired rows per species.")
    use_templates: bool = Field(default=True, description="Use caller-supplied protein CIF templates.")
    max_templates: int = Field(default=4, ge=1, description="Number of template slots, including masked padding.")
    c_s: int = _Default.c_s
    c_z: int = _Default.c_z
    c_s_inputs: int = _Default.c_s_inputs
    n_queries: int = _Default.n_queries
    n_keys: int = _Default.n_keys
    input_embedder_config: BaseConfig = InputFeatureEmbedderConfig()
    relative_position_encoding_config: BaseConfig = RelativePositionEncodingConfig()
    constraint_embedder_config: BaseConfig = ConstraintEmbedderConfig()
    trunk_config: BaseConfig = TrunkConfig()
    diffusion_module_config: BaseConfig = DiffusionModuleConfig()
    edm_sampling_config: BaseConfig = EDMSamplingConfig()
    distogram_head_config: BaseConfig = DistogramHeadConfig()
    confidence_head_config: BaseConfig = ConfidenceHeadConfig()
    confidence_summary_config: BaseConfig = ConfidenceSummaryConfig()


PRETRAINED_CONFIG_REGISTRY = {SupMat.ProtenixV2: ProtenixConfig}
