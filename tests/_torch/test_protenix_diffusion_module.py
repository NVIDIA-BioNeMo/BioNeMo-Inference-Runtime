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
"""OSS equivalence and integration tests for Protenix diffusion (AF3 Algorithm 20).

Real-checkpoint tests skip when the checkpoint is unavailable.
"""

import copy
import functools
import os
from dataclasses import dataclass

import pytest
import torch
import torch.nn.functional as F

import bionemo_ir._torch.graph_optimization.cuda_graph.runtime as graph_runtime
from bionemo_ir._torch.graph_optimization.config import CUDAGraphOptimizationConfig, GraphOptimizationMode
from bionemo_ir._torch.graph_optimization.cuda_graph.runtime import (
    CUDAGraphOptimizationTracker,
    CUDAGraphPreparationState,
)
from bionemo_ir._torch.graph_optimization.tensor_copy_utils import _tensor_leaves
from bionemo_ir._torch.layers.transformers.diffusion_transformer import ProtenixDiffusionTransformer
from bionemo_ir._torch.modules.protenix import ProtenixDiffusionModule, ProtenixDiffusionSampler
from bionemo_ir.configs import DiffusionTransformerConfig
from bionemo_ir.hubs import FoldingSupportMatrix as SupMat
from bionemo_ir.hubs import load_weights as load_weights_from_hubs
from bionemo_ir.models.protenix.config import (
    AtomAttentionDecoderConfig,
    DiffusionAtomAttentionEncoderConfig,
    DiffusionConditioningConfig,
    DiffusionModuleConfig,
    RelativePositionEncodingConfig,
)
from bionemo_ir.models.protenix.convert import convert_diffusion_module_torch
from bionemo_ir.utils import str_dtype_to_torch
from tests._torch import skip_if_cutedsl
from tests.common.test_utils.protenix.ref_layers_from_oss import (
    RefProtenixDiffusionModuleFromOSS,
    update_input_feature_dict,
)

# Load the checkpoint on one worker.
pytestmark = pytest.mark.xdist_group("protenix-diffusion-module")


@dataclass(kw_only=True, frozen=True)
class Scenario:
    n_atom: int = 40
    n_token: int = 10
    n_sample: int = 2
    c_token: int = 32
    c_atom: int = 128
    c_atompair: int = 16
    c_s: int = 32
    c_z: int = 16
    c_s_inputs: int = 16
    c_noise: int = 256  # OSS DiffusionModule hardcodes c_noise_embedding=256
    atom_n_blocks: int = 2
    atom_n_heads: int = 4
    token_n_blocks: int = 2
    token_n_heads: int = 4
    n_queries: int = 32
    n_keys: int = 128
    sigma_data: float = 16.0
    dtype: str = "float32"
    # Score-model components may override the outer dtype.
    token_dtype: str = None
    enc_dtype: str = None
    dec_dtype: str = None
    z_pair_dtype: str = "bfloat16"


def _rmse_ratio(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return (torch.sqrt(torch.mean((a - b) ** 2)) / (torch.sqrt(torch.mean(b**2)) + 1e-8)).item()


def _atom_tc(sc: Scenario, dtype: str) -> DiffusionTransformerConfig:
    return DiffusionTransformerConfig(
        num_blocks=sc.atom_n_blocks,
        num_heads=sc.atom_n_heads,
        dim=sc.c_atom,
        dim_single_cond=sc.c_atom,
        dim_pairwise=sc.c_atompair,
        bias_proj=True,
        pair_norm=True,
        initial_norm=False,
        attention_initial_norm=False,
        use_ada_layer_norm=True,
        use_separate_layer_norm=True,
        chain_kv_norm=True,
        attn_output_gate=True,
        conditioned_transition_using_silu=True,
        transition_expansion_factor=2,
        pairwise_attention_backend="SDPA",
        dtype=dtype,
    )


def _token_tc(
    sc: Scenario, dtype: str, backend: str = "SDPA", precompute_bias: bool = True
) -> DiffusionTransformerConfig:
    return DiffusionTransformerConfig(
        num_blocks=sc.token_n_blocks,
        num_heads=sc.token_n_heads,
        dim=sc.c_token,
        dim_single_cond=sc.c_s,
        dim_pairwise=sc.c_z,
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
        precompute_bias=precompute_bias,
        pairwise_attention_backend=backend,
        dtype=dtype,
    )


def _build_config(sc: Scenario) -> DiffusionModuleConfig:
    d = sc.dtype
    td = sc.token_dtype or sc.dtype
    ed = sc.enc_dtype or sc.dtype
    dd = sc.dec_dtype or sc.dtype
    return DiffusionModuleConfig(
        c_s=sc.c_s,
        c_z=sc.c_z,
        c_token=sc.c_token,
        n_queries=sc.n_queries,
        n_keys=sc.n_keys,
        sigma_data=sc.sigma_data,
        diffusion_conditioning_config=DiffusionConditioningConfig(
            c_s=sc.c_s,
            c_z=sc.c_z,
            c_s_inputs=sc.c_s_inputs,
            c_noise_embedding=sc.c_noise,
            relpe_config=RelativePositionEncodingConfig(c_z=sc.c_z),
            z_pair_dtype=sc.z_pair_dtype,
            dtype=d,
        ),
        atom_encoder_config=DiffusionAtomAttentionEncoderConfig(
            c_token=sc.c_token,
            c_atom=sc.c_atom,
            c_atompair=sc.c_atompair,
            c_s=sc.c_s,
            c_z=sc.c_z,
            n_queries=sc.n_queries,
            n_keys=sc.n_keys,
            atom_transformer_config=_atom_tc(sc, ed),
            dtype=ed,
        ),
        token_transformer_config=_token_tc(sc, td),
        atom_decoder_config=AtomAttentionDecoderConfig(
            c_token=sc.c_token,
            c_atom=sc.c_atom,
            c_atompair=sc.c_atompair,
            n_queries=sc.n_queries,
            n_keys=sc.n_keys,
            atom_transformer_config=_atom_tc(sc, dd),
            dtype=dd,
        ),
        dtype=d,
    )


def _make_features(device: torch.device, ref, sc: Scenario) -> dict:
    torch.manual_seed(11)
    n_atom, n_token = sc.n_atom, sc.n_token
    atom_to_token_idx = (torch.arange(n_atom, device=device) // (n_atom // n_token)).long()
    element_idx = torch.randint(0, 128, (n_atom,), device=device)
    name_chars_idx = torch.randint(0, 64, (n_atom, 4), device=device)
    feats = {
        "atom_to_token_idx": atom_to_token_idx,
        "ref_pos": torch.randn(n_atom, 3, device=device),
        "ref_charge": torch.zeros(n_atom, device=device),
        "ref_mask": torch.ones(n_atom, device=device),
        "ref_element": F.one_hot(element_idx, 128).float(),
        "ref_atom_name_chars": F.one_hot(name_chars_idx, 64).float(),
        "ref_space_uid": atom_to_token_idx.clone(),
    }
    feats = update_input_feature_dict(feats)
    tok = torch.arange(n_token, device=device)
    zero = torch.zeros(n_token, dtype=torch.long, device=device)
    feats["relp"] = ref.diffusion_conditioning.relpe.generate_relp(
        {
            "asym_id": zero,
            "residue_index": tok.long(),
            "entity_id": zero,
            "token_index": tok.long(),
            "sym_id": zero,
        }
    )["relp"].float()
    return feats


@pytest.mark.parametrize("backend", ["SDPA", "CuTeDSL"])
@pytest.mark.parametrize("precompute_bias", [False, True], ids=["per_layer_bias", "mega_bias"])
def test_token_transformer_broadcasts_sample_independent_pair(backend: str, precompute_bias: bool):
    """Match sample-independent pair broadcast to explicit ``B*S`` expansion."""
    skip_if_cutedsl(backend, "pairwise_attention")
    torch.manual_seed(123)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    sc = Scenario(c_token=128, c_s=128, c_z=16, token_n_blocks=2, token_n_heads=4, dtype="bfloat16")
    model = (
        ProtenixDiffusionTransformer(_token_tc(sc, "bfloat16", backend=backend, precompute_bias=precompute_bias))
        .to(device)
        .eval()
    )

    # Deterministic non-zero weights; preserve LayerNorm scales near one.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("weight") and "norm" in name:
                param.fill_(1)
            elif param.ndim > 1:
                param.normal_(mean=0.0, std=0.02)
            else:
                param.zero_()

    B, S, N = 1, 3, 40
    a = torch.randn(B, S, N, sc.c_token, device=device, dtype=dtype) * 0.1
    s = torch.randn(B, S, N, sc.c_s, device=device, dtype=dtype) * 0.1
    z = torch.randn(B, N, N, sc.c_z, device=device, dtype=dtype) * 0.1
    mask = torch.ones(B, N, device=device, dtype=dtype)

    with torch.inference_mode():
        broadcast = model(a.reshape(B * S, N, sc.c_token), s.reshape(B * S, N, sc.c_s), z, mask).reshape(
            B, S, N, sc.c_token
        )

        # Explicit baseline replicates pair inputs over samples.
        explicit = model(
            a.reshape(B * S, N, sc.c_token),
            s.reshape(B * S, N, sc.c_s),
            z.unsqueeze(1).expand(B, S, N, N, sc.c_z).reshape(B * S, N, N, sc.c_z).contiguous(),
            mask.unsqueeze(1).expand(B, S, N).reshape(B * S, N).contiguous(),
        ).reshape(B, S, N, sc.c_token)

    assert broadcast.shape == (B, S, N, sc.c_token)
    assert torch.isfinite(broadcast).all()
    r = _rmse_ratio(broadcast, explicit)
    tol = 1e-6 if precompute_bias else 2e-2
    assert r < tol, (
        f"{backend} pair-bias broadcast diverged from explicit expansion: "
        f"rmse={r:.3e} exceeds {tol:.0e}, "
        f"precompute_bias={precompute_bias}"
    )


# Full protenix-v2 diffusion dimensions.
_FULL = {
    "sigma_data": 16.0,
    "c_atom": 128,
    "c_atompair": 16,
    "c_token": 768,
    "c_s": 384,
    "c_z": 256,
    "c_s_inputs": 449,
    "atom_n_blocks": 3,
    "atom_n_heads": 4,
    "token_n_blocks": 24,
    "token_n_heads": 16,
}


@functools.lru_cache(maxsize=1)
def _diffusion_weights() -> dict:
    """Load protenix-v2 weights from the configured hub."""
    return load_weights_from_hubs(SupMat.ProtenixV2, local_files_only=False)


def _full_config(sc: Scenario) -> DiffusionModuleConfig:
    """Full protenix-v2 ``DiffusionModuleConfig`` with per-sub-module dtypes."""
    config = DiffusionModuleConfig(dtype=sc.dtype)
    config.diffusion_conditioning_config.set_dtype(sc.dtype)
    config.diffusion_conditioning_config.z_pair_dtype = sc.z_pair_dtype
    config.atom_encoder_config.set_dtype(sc.enc_dtype or sc.dtype)
    config.token_transformer_config.set_dtype(sc.token_dtype or sc.dtype)
    config.atom_decoder_config.set_dtype(sc.dec_dtype or sc.dtype)
    return config


@pytest.fixture(scope="module")
def real_case():
    """Build the full-size OSS reference case once."""
    os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    torch.manual_seed(42)
    try:
        weights = _diffusion_weights()
    except Exception as exc:  # offline / hub unreachable
        pytest.skip(f"protenix-v2 checkpoint unavailable: {exc}")
    device = torch.device("cuda")

    ref = RefProtenixDiffusionModuleFromOSS.build(**_FULL).to(device=device, dtype=torch.float32).eval()
    oss_w = {k[len("diffusion_module.") :]: v for k, v in weights.items() if k.startswith("diffusion_module.")}
    ref.load_state_dict(oss_w, strict=True)

    sc = Scenario()  # n_atom=40, n_token=10, n_sample=2
    feats = _make_features(device, ref, sc)
    x_noisy = torch.randn(sc.n_sample, sc.n_atom, 3, device=device)
    t = torch.rand(sc.n_sample, device=device) * 20.0 + 0.5
    s_inputs = torch.randn(sc.n_token, _FULL["c_s_inputs"], device=device)
    s_trunk = torch.randn(sc.n_token, _FULL["c_s"], device=device)
    z_trunk = torch.randn(sc.n_token, sc.n_token, _FULL["c_z"], device=device)
    with torch.inference_mode():
        exp = ref(
            x_noisy, t, feats, s_inputs, s_trunk, z_trunk, None, None, None
        )  # OSS: pair_z / p_lm / c_l = None -> computed fresh
    return {
        "weights": weights,
        "exp": exp,
        "feats": feats,
        "x_noisy": x_noisy,
        "t": t,
        "s_inputs": s_inputs,
        "s_trunk": s_trunk,
        "z_trunk": z_trunk,
        "device": device,
    }


def _real_bioir_module(sc: Scenario, real_case):
    """Build the ported module and batched inputs from ``real_case``."""
    device = real_case["device"]
    torch_dtype = str_dtype_to_torch(sc.dtype)
    config = _full_config(sc)
    model = ProtenixDiffusionModule(config).to(device).eval()
    converted = convert_diffusion_module_torch(config, real_case["weights"], prefix="diffusion_module")
    missing, unexpected = model.load_state_dict(converted, strict=False)
    assert not missing and not unexpected, (list(missing)[:5], list(unexpected)[:5])

    feats = real_case["feats"]

    def _bt(x):  # add batch dim, cast floats to the module dtype
        x = x.unsqueeze(0)
        return x.to(torch_dtype) if x.is_floating_point() else x

    batch = {
        k: _bt(feats[k])
        for k in (
            "atom_to_token_idx",
            "ref_pos",
            "ref_charge",
            "ref_mask",
            "ref_atom_name_chars",
            "ref_element",
            "d_lm",
            "v_lm",
            "relp",
        )
    }
    batch["pad_info"] = feats["pad_info"]  # unbatched (broadcasts)
    s_inputs = real_case["s_inputs"].unsqueeze(0).to(torch_dtype)
    s_trunk = real_case["s_trunk"].unsqueeze(0).to(torch_dtype)
    z_trunk = real_case["z_trunk"].unsqueeze(0).to(torch_dtype)
    return model, batch, s_inputs, s_trunk, z_trunk, torch_dtype


@pytest.mark.parametrize(
    "sc",
    [
        Scenario(dtype="float32", z_pair_dtype="float32"),
        Scenario(dtype="bfloat16"),
        Scenario(dtype="float32", token_dtype="bfloat16", enc_dtype="bfloat16", dec_dtype="bfloat16"),
    ],
    ids=["fp32", "bf16", "fp32_bf16_score"],
)
def test_protenix_diffusion_module(sc: Scenario, real_case):
    model, batch, s_inputs, s_trunk, z_trunk, torch_dtype = _real_bioir_module(sc, real_case)
    x_noisy = real_case["x_noisy"].unsqueeze(0).to(torch_dtype)
    t = real_case["t"].unsqueeze(0).to(torch_dtype)

    token_shapes = []

    def _capture_token_inputs(_module, args):
        token_shapes.append(tuple(tuple(x.shape) for x in args[:4]))

    handle = model.diffusion_transformer.register_forward_pre_hook(_capture_token_inputs)
    with torch.inference_mode():
        act = model(x_noisy, t, batch, s_inputs, s_trunk, z_trunk).squeeze(0)
    handle.remove()

    # Token inputs fold samples; pair inputs remain sample-independent.
    assert token_shapes == [
        (
            (Scenario().n_sample, Scenario().n_token, _FULL["c_token"]),
            (Scenario().n_sample, Scenario().n_token, _FULL["c_s"]),
            (1, Scenario().n_token, Scenario().n_token, _FULL["c_z"]),
            (1, Scenario().n_token),
        )
    ]

    assert torch.isfinite(act).all(), f"non-finite output ({sc.dtype})"
    r = _rmse_ratio(act, real_case["exp"])
    any_bf16 = "bfloat16" in (sc.dtype, sc.token_dtype, sc.enc_dtype, sc.dec_dtype, sc.z_pair_dtype)
    tol = 1.5e-1 if any_bf16 else 5e-3
    assert r < tol, f"x_denoised rmse_ratio={r:.3e} exceeds {tol:.0e} ({sc.dtype})"

    # Cached step-invariant work must reproduce the uncached step.
    with torch.inference_mode():
        cache = model.prepare_cache(batch, s_inputs, s_trunk, z_trunk)
        assert cache["pair_z"].dtype == str_dtype_to_torch(sc.z_pair_dtype)
        act_cached = model(x_noisy, t, batch, s_inputs, s_trunk, z_trunk, cache=cache).squeeze(0)
    assert torch.isfinite(act_cached).all(), f"non-finite cached ({sc.dtype})"
    rc = _rmse_ratio(act_cached, act)
    tol_c = 2e-2 if any_bf16 else 1e-4
    assert rc < tol_c, f"shared-vars cache diverged from uncached: rmse={rc:.3e} exceeds {tol_c:.0e} ({sc.dtype})"


def _sampler_inputs(device: torch.device, sc: Scenario, module):
    """Random reference features + trunk embeddings for the sampler rollout."""
    B, n_atom, n_token = 1, sc.n_atom, sc.n_token
    a2t = (torch.arange(n_atom, device=device) // (n_atom // n_token)).long()
    feats = {
        "atom_to_token_idx": a2t,
        "ref_pos": torch.randn(n_atom, 3, device=device),
        "ref_charge": torch.zeros(n_atom, device=device),
        "ref_mask": torch.ones(n_atom, device=device),
        "ref_element": F.one_hot(torch.randint(0, 128, (n_atom,), device=device), 128).float(),
        "ref_atom_name_chars": F.one_hot(torch.randint(0, 64, (n_atom, 4), device=device), 64).float(),
        "ref_space_uid": a2t.clone(),
    }
    feats = update_input_feature_dict(feats)
    batch = {
        k: feats[k].unsqueeze(0)
        for k in (
            "atom_to_token_idx",
            "ref_pos",
            "ref_charge",
            "ref_mask",
            "ref_atom_name_chars",
            "ref_element",
            "d_lm",
            "v_lm",
        )
    }
    batch["pad_info"] = feats["pad_info"]
    tok = torch.arange(n_token, device=device).unsqueeze(0)
    zero = torch.zeros(1, n_token, dtype=torch.long, device=device)
    batch["relp"] = module.diffusion_conditioning.relpe.generate_relp(
        asym_id=zero, residue_index=tok, entity_id=zero, token_index=tok, sym_id=zero
    )
    s_inputs = torch.randn(B, n_token, sc.c_s_inputs, device=device)
    s_trunk = torch.randn(B, n_token, sc.c_s, device=device)
    z_trunk = torch.randn(B, n_token, n_token, sc.c_z, device=device)
    return batch, s_inputs, s_trunk, z_trunk


@pytest.mark.parametrize("use_cache", [False, True])
def test_diffusion_ignores_masked_atom_values(use_cache: bool) -> None:
    from bionemo_ir._torch.layers.sequence_local_atom import build_local_attn_metadata
    from bionemo_ir._torch.modules.protenix.atom_attention import atom_windows

    torch.manual_seed(42)
    sc = Scenario(dtype="float32", z_pair_dtype="float32")
    model = ProtenixDiffusionModule(_build_config(sc)).cuda().eval()
    batch, s_inputs, s, z = _sampler_inputs(torch.device("cuda"), sc, model)
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(std=0.02)
    physical = torch.arange(sc.n_atom, device=s.device)[None, :] < sc.n_atom - 7
    batch["atom_mask"] = physical
    batch["ref_space_uid"] = batch["atom_to_token_idx"].clone()
    batch["ref_mask"][:, 0] = 0  # A physical atom without a reference position.
    batch["token_mask"] = torch.ones_like(s_inputs[..., 0])
    coords = torch.randn(1, 3, sc.n_atom, 3, device=s.device)
    level = coords.new_ones(1, 1)
    meta = build_local_attn_metadata(sc.n_queries, sc.n_keys)

    def run(features: dict, x: torch.Tensor) -> torch.Tensor:
        features = {
            **features,
            **atom_windows(features["ref_pos"], features["ref_space_uid"], meta, sc.n_queries, sc.n_keys, physical),
        }
        cache = model.prepare_cache(features, s_inputs, s, z) if use_cache else None
        return model(x, level, features, s_inputs, s, z, cache=cache)[..., physical[0], :]

    with torch.inference_mode():
        ref = run(batch, coords)
        changed = {
            **batch,
            "ref_pos": batch["ref_pos"].masked_fill(~physical[..., None], 19),
            "atom_to_token_idx": batch["atom_to_token_idx"].masked_fill(~physical, -7),
        }
        actual = run(changed, coords.masked_fill(~physical[:, None, :, None], -14))
    torch.testing.assert_close(actual, ref, atol=1e-5, rtol=1e-6)


@pytest.mark.parametrize("use_cache", [False, True])
def test_sampler_respects_seed(use_cache: bool) -> None:
    torch.manual_seed(0)
    device = torch.device("cuda")
    sc = Scenario(dtype="float32", z_pair_dtype="float32")
    module = ProtenixDiffusionModule(_build_config(sc)).to(device).eval()
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.normal_(mean=0.0, std=0.02)
    sampler = ProtenixDiffusionSampler(module, use_cache=use_cache).eval()
    batch, s_inputs, s_trunk, z_trunk = _sampler_inputs(device, sc, module)

    def roll(seed: int | None) -> torch.Tensor:
        with torch.inference_mode():
            return sampler.sample_coords(batch, s_inputs, s_trunk, z_trunk, num_sampling_steps=2, N_sample=2, seed=seed)

    torch.manual_seed(101)
    first = roll(None)
    advanced = torch.cuda.get_rng_state()
    second = roll(None)
    assert not torch.equal(first, second)
    torch.manual_seed(101)
    assert torch.equal(first, roll(None))
    assert torch.equal(advanced, torch.cuda.get_rng_state())
    state = torch.cuda.get_rng_state()
    explicit = roll(7)
    assert torch.equal(state, torch.cuda.get_rng_state())
    torch.manual_seed(202)
    assert torch.equal(explicit, roll(7))
    assert not torch.equal(explicit, roll(8))


@pytest.mark.parametrize("use_cache", [False, True])
def test_sample_diffusion_smoke(use_cache: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check EDM rollout shape and finiteness."""
    # Keep the random-weight smoke in full fp32.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Seed CPU + CUDA: sample()/randn are on GPU. Default Linear init is too
    # large for multi-step EDM (/sigma_hat) under xdist's varying CUDA RNG;
    # use the same small-init recipe as
    # test_token_transformer_broadcasts_sample_independent_pair. Real-checkpoint
    # tests cover numerical fidelity.
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    device = torch.device("cuda")
    sc = Scenario(dtype="float32", z_pair_dtype="float32")
    B, S, n_atom = 1, sc.n_sample, sc.n_atom

    module = ProtenixDiffusionModule(_build_config(sc)).to(device).eval()
    with torch.no_grad():
        for name, param in module.named_parameters():
            if name.endswith("weight") and "norm" in name:
                param.fill_(1)
            elif param.ndim > 1:
                param.normal_(mean=0.0, std=0.02)
            else:
                param.zero_()
    from bionemo_ir._torch.modules.protenix import atom_attention

    launches = []
    original_reduce = atom_attention.reduce_atom_slots

    def track_reduction(*args: object, **kwargs: object) -> torch.Tensor:
        launches.append(args[0].shape[:2])
        return original_reduce(*args, **kwargs)

    monkeypatch.setattr(atom_attention, "reduce_atom_slots", track_reduction)

    def track_prepared(transformer: torch.nn.Module) -> list[bool]:
        forward = transformer.forward
        prepared = []

        def tracked(*args: object, **kwargs: object) -> torch.Tensor:
            prepared.append(kwargs.get("prepared_pair_biases") is not None)
            return forward(*args, **kwargs)

        monkeypatch.setattr(transformer, "forward", tracked)
        return prepared

    decoder_prepared = track_prepared(module.atom_attention_decoder.atom_transformer)
    token_prepared = track_prepared(module.diffusion_transformer)
    sampler = ProtenixDiffusionSampler(module, use_cache=use_cache).to(device).eval()
    batch, s_inputs, s_trunk, z_trunk = _sampler_inputs(device, sc, module)
    s_inputs = s_inputs * 0.1
    s_trunk = s_trunk * 0.1
    z_trunk = z_trunk * 0.1

    with torch.inference_mode():
        x = sampler.sample_coords(batch, s_inputs, s_trunk, z_trunk, num_sampling_steps=4, N_sample=S)

    assert x.shape == (B, S, n_atom, 3)
    assert torch.isfinite(x).all()
    assert len(launches) >= 4
    assert all(shape == (B, S) for shape in launches)
    # Only the cached rollout decodes and runs the token transformer every step
    # from biases prepared once.
    for prepared in (decoder_prepared, token_prepared):
        assert len(prepared) >= 4
        assert prepared == [use_cache] * len(prepared)


def test_token_conditioning_matches_layers() -> None:
    """With fused LayerNorms (as the model installs them), the batched token conditioning matches
    every layer's own AdaLN projections and output-gate logits to bf16 rounding, the stack with it
    matches the per-layer stack, and the stacks follow an in-place weight update. The folded
    LayerNorm scale rounds with the weight instead of the activations, so the match is not exact."""
    from bionemo_ir._torch.layers.normalization import replace_with_fused_layernorm
    from bionemo_ir._torch.layers.transformers import diffusion_transformer as dt

    torch.manual_seed(0)
    device = torch.device("cuda")
    sc = Scenario()
    stack = ProtenixDiffusionTransformer(_token_tc(sc, "bfloat16")).to(device).eval()
    with torch.no_grad():
        for name, param in stack.named_parameters():
            param.normal_(mean=1.0 if name.endswith("s_norm.weight") else 0.0, std=0.05)
    replace_with_fused_layernorm(stack)
    n = 37
    s = (torch.randn(1, n, sc.c_s, device=device) * 2.0).to(torch.bfloat16)
    a = torch.randn(sc.n_sample, n, sc.c_token, device=device).to(torch.bfloat16)
    z = (torch.randn(1, n, n, sc.c_z, device=device) * 0.1).to(torch.bfloat16)
    mask = torch.ones(1, n, device=device, dtype=torch.bfloat16)

    def check_layers() -> None:
        conditioning = stack.prepare_token_conditioning(s)
        assert conditioning is not None, "the batched path did not engage"
        for layer, c in zip(stack.layers, conditioning, strict=True):
            for adaln, scale, shift in (
                (layer.adaln, c.attn_scale, c.attn_shift),
                (layer.transition.adaln, c.transition_scale, c.transition_shift),
            ):
                expected = adaln.fused_s_scale_s_bias(adaln.s_norm(s))
                assert _rmse_ratio(torch.cat([scale, shift], -1), expected) < 1e-2
            assert _rmse_ratio(c.attn_gate, layer.pair_bias_attn.output_projection(s)) < 1e-2

    with torch.inference_mode():
        check_layers()
        batched = stack(a, s, z, mask)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(dt.ProtenixDiffusionTransformer, "prepare_token_conditioning", lambda self, *args: None)
            per_layer = stack(a, s, z, mask)
        assert _rmse_ratio(batched, per_layer) < 1e-2
        # A .data update bumps no version counter; the stacks are read from the parameters per call.
        stack.layers[1].adaln.fused_s_scale_s_bias.weight.data.mul_(2.0)
        stack.layers[0].pair_bias_attn.output_projection.bias.data.add_(0.5)
        check_layers()


@pytest.mark.parametrize("backend", ["CuTeDSL", "SDPA"])
@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("use_cache", [False, True], ids=["uncached", "cached"])
@pytest.mark.parametrize(
    "sc",
    [
        Scenario(c_token=128, c_s=128, dtype="float32", z_pair_dtype="float32", token_dtype="bfloat16"),
        Scenario(
            c_token=128, c_s=128, dtype="float32", token_dtype="bfloat16", enc_dtype="bfloat16", dec_dtype="bfloat16"
        ),
    ],
    ids=["fp32_bf16_tokens", "fp32_bf16_score"],
)
def test_shared_noise_level_matches_per_sample_levels(
    sc: Scenario, use_cache: bool, batch_size: int, backend: str
) -> None:
    """A ``[B, 1]`` noise level (the sampler shares one level across its samples) denoises as that
    level expanded to ``[B, S]``, with and without the rollout cache and for a batch of two. The token
    transformer runs on both backends."""
    skip_if_cutedsl(backend, "pairwise_attention")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    device = torch.device("cuda")
    B, S = batch_size, 3
    config = _build_config(sc)
    config = config.model_copy(
        update={"token_transformer_config": _token_tc(sc, sc.token_dtype or sc.dtype, backend=backend)}
    )
    module = ProtenixDiffusionModule(config).to(device).eval()
    with torch.no_grad():
        for name, param in module.named_parameters():
            if name.endswith("weight") and "norm" in name:
                param.fill_(1)
            elif param.ndim > 1:
                param.normal_(mean=0.0, std=0.02)
            else:
                param.zero_()
    batch, s_inputs, s_trunk, z_trunk = _sampler_inputs(device, sc, module)
    if B > 1:
        batch = {k: v if k == "pad_info" else v.expand(B, *v.shape[1:]).contiguous() for k, v in batch.items()}
        s_inputs, s_trunk, z_trunk = (x.expand(B, *x.shape[1:]).contiguous() for x in (s_inputs, s_trunk, z_trunk))
    batch["token_mask"] = torch.ones_like(s_inputs[..., 0])
    batch["token_mask"][0, -1] = 0
    # Restrict an edge between two physical tokens independently of token padding.
    batch["pair_mask"] = torch.ones(B, sc.n_token, sc.n_token, dtype=torch.bool, device=device)
    batch["pair_mask"][0, 0, 1] = False
    # Different rows per batch element, so a broadcast across the batch would show.
    s_inputs = s_inputs * 0.1 * torch.arange(1, B + 1, device=device).view(B, 1, 1)
    s_trunk = s_trunk * 0.1
    z_trunk = z_trunk * 0.1
    x_noisy = torch.randn(B, S, sc.n_atom, 3, device=device) * 5.0
    level = torch.rand(B, 1, device=device) * 20.0 + 0.5

    with torch.inference_mode():
        cache = module.prepare_cache(batch, s_inputs, s_trunk, z_trunk) if use_cache else None
        # The per-sample levels first: the path every caller had before the shared level.
        per_sample = module(x_noisy, level.expand(B, S).contiguous(), batch, s_inputs, s_trunk, z_trunk, cache=cache)
        shapes = []

        def record_conditioning(_, args, kwargs):
            shapes.append(args[1].shape)
            for bias in kwargs["prepared_pair_biases"]:
                assert (bias[0, :, 0, 1] == torch.finfo(bias.dtype).min).all()
                assert (bias[0, :, 0, 0] > torch.finfo(bias.dtype).min).all()

        hook = module.diffusion_transformer.register_forward_pre_hook(record_conditioning, with_kwargs=True)
        try:
            shared = module(x_noisy, level, batch, s_inputs, s_trunk, z_trunk, cache=cache)
        finally:
            hook.remove()
        assert shapes[0].numel() == B * sc.n_token * s_trunk.shape[-1]

    assert shared.shape == per_sample.shape == (B, S, sc.n_atom, 3)
    assert torch.isfinite(shared).all()
    any_bf16 = "bfloat16" in (sc.enc_dtype, sc.dec_dtype)
    tol = 2e-2 if any_bf16 else 1e-2
    r = _rmse_ratio(shared, per_sample)
    assert r < tol, f"[B, 1] level diverged from [B, S]: rmse_ratio={r:.3e} exceeds {tol:.0e}"


@pytest.mark.parametrize(
    "sc",
    [
        Scenario(dtype="float32", z_pair_dtype="float32"),
        Scenario(dtype="float32", token_dtype="bfloat16", enc_dtype="bfloat16", dec_dtype="bfloat16"),
    ],
    ids=["fp32", "fp32_bf16_score"],
)
def test_sample_diffusion_shared_vars_cache(sc: Scenario, real_case):
    """Match cached and uncached EDM rollouts under identical noise."""
    torch.backends.cuda.matmul.allow_tf32 = False
    model, batch, s_inputs, s_trunk, z_trunk, _ = _real_bioir_module(sc, real_case)
    n_sample = Scenario().n_sample
    uncached = ProtenixDiffusionSampler(model, use_cache=False).eval()
    cached = ProtenixDiffusionSampler(model, use_cache=True).eval()
    assert not uncached.use_cache and cached.use_cache

    def _roll(sampler):
        with torch.inference_mode():
            return sampler.sample_coords(
                batch, s_inputs, s_trunk, z_trunk, num_sampling_steps=8, N_sample=n_sample, seed=1234
            )

    x_ref = _roll(uncached)
    x_cached = _roll(cached)
    assert x_cached.shape == (1, n_sample, real_case["x_noisy"].shape[-2], 3)
    assert torch.isfinite(x_cached).all()
    any_bf16 = "bfloat16" in (sc.dtype, sc.token_dtype, sc.enc_dtype, sc.dec_dtype, sc.z_pair_dtype)
    r = _rmse_ratio(x_cached, x_ref)
    tol = 5e-2 if any_bf16 else 1e-3
    assert r < tol, (
        f"cache changed the rollout ({sc.dtype}): rmse={r:.3e} max|Δ|={(x_cached - x_ref).abs().max().item():.3e}"
    )


def test_sample_coords_drop_consumed_features(real_case):
    """Drop cache-only inputs without changing the rollout."""
    torch.backends.cuda.matmul.allow_tf32 = False
    sc = Scenario(dtype="float32", z_pair_dtype="float32")
    model, batch, s_inputs, s_trunk, z_trunk, _ = _real_bioir_module(sc, real_case)
    n_sample = Scenario().n_sample
    sampler = ProtenixDiffusionSampler(model, use_cache=True).eval()
    consumed = {
        "relp",
        "ref_pos",
        "ref_charge",
        "ref_mask",
        "ref_atom_name_chars",
        "ref_element",
        "d_lm",
        "v_lm",
        "pad_info",
    }

    def _roll(drop):
        with torch.inference_mode():
            return sampler.sample_coords(
                batch,
                s_inputs,
                s_trunk,
                z_trunk,
                num_sampling_steps=8,
                N_sample=n_sample,
                drop_consumed_features=drop,
                seed=1234,
            )

    # Keep inputs for the following destructive run.
    assert consumed <= batch.keys()
    x_keep = _roll(False)
    assert consumed <= batch.keys()
    # Destructive mode pops cache-only inputs before denoising.
    x_drop = _roll(True)
    assert consumed.isdisjoint(batch)
    r = _rmse_ratio(x_drop, x_keep)
    assert r < 1e-4, (
        f"dropping relp changed the cached rollout: rmse={r:.3e} max|Δ|={(x_drop - x_keep).abs().max().item():.3e}"
    )


def test_token_transformer_cudagraph_parity(real_case):
    """Check CUDA-graph capture, replay, and rollout parity."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sc = Scenario(dtype="float32", token_dtype="bfloat16", enc_dtype="bfloat16", dec_dtype="bfloat16")
    model, batch, s_inputs, s_trunk, z_trunk, _ = _real_bioir_module(sc, real_case)
    # Keep the denoising-step region eager: the token transformer's own graph is under test.
    model.config.graph_optimization_config = None
    n_sample = Scenario().n_sample

    def _roll(m, steps=12):
        sampler = ProtenixDiffusionSampler(m, use_cache=True).eval()
        with torch.inference_mode():
            return sampler.sample_coords(
                batch, s_inputs, s_trunk, z_trunk, num_sampling_steps=steps, N_sample=n_sample, seed=1234
            )

    x_eager = _roll(model)

    eager_tt = model.diffusion_transformer
    tracker = CUDAGraphOptimizationTracker(
        config=CUDAGraphOptimizationConfig(
            graph_optimization_mode=GraphOptimizationMode.CUDA_GRAPH_VIA_TORCH,
            verify_capture=True,
            num_graphs_max_for_this_module=2,
        ),
        inner_module=eager_tt,
    )
    tracker.set_fallback_module(eager_tt)
    model.diffusion_transformer = tracker

    x_cg = _roll(model)

    # The fixed per-step shape must capture without eager fallback.
    states = [
        (s.preparation_state, tracker.fallback_to_eager_by_key.get(k, False))
        for k, s in tracker.graph_state_by_key.items()
    ]
    assert states and all(ps == CUDAGraphPreparationState.GRAPH_VERIFIED and not fb for ps, fb in states), (
        f"expected every captured key GRAPH_VERIFIED with no eager fallback, got {[(ps.name, fb) for ps, fb in states]}"
    )
    assert torch.isfinite(x_cg).all()
    # Tiny replay deltas amplify over the chaotic bf16 rollout; guard only
    # against gross divergence because verify_capture checks exact replay.
    r = _rmse_ratio(x_cg, x_eager)
    assert r < 1e-1, (
        f"cuda-graph token transformer diverged from eager: "
        f"rmse={r:.3e} "
        f"max|Δ|={(x_cg - x_eager).abs().max().item():.3e}"
    )


def test_diffusion_module_cudagraph_skips_stable_copies(real_case, monkeypatch):
    """Replaying without re-copying rollout-stable inputs leaves the rollout bitwise unchanged."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # FP32 atom encoder and decoder, as in inference: their atom-to-token mean then
    # runs the ordered slot kernel, so separate rollouts are bit-identical. A bf16
    # encoder falls back to atomic scatter, which is not reproducible run to run.
    sc = Scenario(dtype="float32", token_dtype="bfloat16")
    model, batch, s_inputs, s_trunk, z_trunk, _ = _real_bioir_module(sc, real_case)
    n_sample = Scenario().n_sample
    stable = model.config.graph_optimization_config.input_routing_config.stable_input_kwargs
    assert stable

    copied_bytes = []
    copy_tensors_into = graph_runtime._copy_tensors_into

    def counting(dest, src):
        copied_bytes.append(sum(leaf.numel() * leaf.element_size() for leaf in _tensor_leaves(src)))
        return copy_tensors_into(dest, src)

    monkeypatch.setattr(graph_runtime, "_copy_tensors_into", counting)

    def _roll(skip: bool):
        policy = copy.deepcopy(model.config.graph_optimization_config)
        policy.verify_capture = True
        if not skip:
            policy.input_routing_config.stable_input_kwargs = []
        sampler = ProtenixDiffusionSampler(model, use_cache=True).eval()
        sampler.graph.enable(policy)
        copied_bytes.clear()
        with torch.inference_mode():
            x = sampler.sample_coords(
                batch, s_inputs, s_trunk, z_trunk, num_sampling_steps=12, N_sample=n_sample, seed=1234
            )
        tracker = sampler.graph.tracker
        states = [
            (s.preparation_state, tracker.fallback_to_eager_by_key.get(k, False))
            for k, s in tracker.graph_state_by_key.items()
        ]
        assert states and all(ps == CUDAGraphPreparationState.GRAPH_VERIFIED and not fb for ps, fb in states)
        return x, sum(copied_bytes)

    x_copied, bytes_copied = _roll(skip=False)
    x_skipped, bytes_skipped = _roll(skip=True)
    assert torch.equal(x_skipped, x_copied)
    assert bytes_skipped < bytes_copied / 2


@pytest.mark.parametrize("use_cache", [False, True])
@pytest.mark.parametrize("token_dtype", ["float32", "bfloat16"])
def test_shared_noise_diffusion_cudagraph_parity(use_cache: bool, token_dtype: str) -> None:
    """Shared-noise denoising matches dense noise through capture and changed-input replay."""
    torch.manual_seed(7)
    device = torch.device("cuda")
    sc = Scenario(dtype="float32", token_dtype=token_dtype, z_pair_dtype="float32")
    module = ProtenixDiffusionModule(_build_config(sc)).to(device).eval()
    with torch.no_grad():
        for name, param in module.named_parameters():
            if name.endswith("weight") and "norm" in name:
                param.fill_(1)
            elif param.ndim > 1:
                param.normal_(std=0.02)
            else:
                param.zero_()
    batch, s_inputs, s_trunk, z_trunk = _sampler_inputs(device, sc, module)
    x_noisy = torch.randn(1, sc.n_sample, sc.n_atom, 3, device=device)
    noise_shapes = []
    token_layouts = []

    def record_noise(_module, args):
        noise_shapes.append(tuple(args[0].shape))

    def record_token(_module, args):
        token_layouts.append((tuple(args[1].shape), args[1].is_contiguous()))

    with torch.inference_mode():
        cache = module.prepare_cache(batch, s_inputs, s_trunk, z_trunk) if use_cache else None
        # Use the production region policy; compare replay with eager below.
        sampler = ProtenixDiffusionSampler(module).eval()
        kwargs = {
            "batch_shape": (1,),
            "n_sample": sc.n_sample,
            "input_feature_dict": batch,
            "s_inputs": s_inputs,
            "s_trunk": s_trunk,
            "z_trunk": z_trunk,
            "attn_metadata": None,
            "cache": cache,
        }
        noise_hook = module.diffusion_conditioning.fourier_embedding.register_forward_pre_hook(record_noise)
        token_hook = module.diffusion_transformer.register_forward_pre_hook(record_token)
        try:
            for _ in range(4):
                sampler.denoise(x_noisy, torch.tensor(1.5, device=device), **kwargs)
            tracker = sampler.graph.tracker
            assert tracker is not None
            states = list(tracker.graph_state_by_key.values())
            assert states and all(s.preparation_state is CUDAGraphPreparationState.GRAPH_CAPTURED for s in states)
            assert not any(tracker.fallback_to_eager_by_key.values())
            assert noise_shapes and set(noise_shapes) == {(1, 1)}
            # One conditioning row set reaches the token stack, which broadcasts it over the samples.
            assert token_layouts and all(shape == (1, sc.n_token, sc.c_s) and dense for shape, dense in token_layouts)
        finally:
            noise_hook.remove()
            token_hook.remove()
        for sigma in (0.5, 3.0):
            x_step = x_noisy + sigma * 0.01
            actual = sampler.denoise(x_step, torch.tensor(sigma, device=device), **kwargs)
            dense_t = torch.full((1, sc.n_sample), sigma, device=device)
            expected = module(x_step, dense_t, batch, s_inputs, s_trunk, z_trunk, cache=cache)
            torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("use_cache", [False, True])
def test_diffusion_graph_replays_across_request_metadata(use_cache: bool) -> None:
    """Same-shape requests that differ only in metadata replay the one captured step graph."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(7)
    device = torch.device("cuda")
    sc = Scenario(dtype="float32", z_pair_dtype="float32")
    module = ProtenixDiffusionModule(_build_config(sc)).to(device).eval()
    with torch.no_grad():
        for name, param in module.named_parameters():
            if name.endswith("weight") and "norm" in name:
                param.fill_(1)
            elif param.ndim > 1:
                param.normal_(std=0.02)
            else:
                param.zero_()
    batch, s_inputs, s_trunk, z_trunk = _sampler_inputs(device, sc, module)
    # What a pipeline row adds: a new record per seed, the row's batch index, and
    # per-token names that differ between same-shape mutants.
    requests = [
        {"__record_id": "7WR3_seed1", "__idx_in_batch": 0, "token_resnames": ["GLY"] * sc.n_token},
        {"__record_id": "7WR3_seed2", "__idx_in_batch": 1, "token_resnames": ["GLY"] * sc.n_token},
        {"__record_id": "7WR3_G5A", "__idx_in_batch": 0, "token_resnames": ["ALA"] * sc.n_token},
    ]
    sampler = ProtenixDiffusionSampler(module, use_cache=use_cache).eval()
    with torch.inference_mode():
        coords = [
            sampler.sample_coords(
                {**batch, **metadata}, s_inputs, s_trunk, z_trunk, num_sampling_steps=2, N_sample=sc.n_sample, seed=11
            )
            for metadata in requests
        ]
    counts = sampler.graph.tracker.execution_counts
    assert counts["capture"] == 1
    assert counts["eviction"] == 0
    assert all(torch.equal(coords[0], other) for other in coords[1:])


@pytest.mark.parametrize("token_dtype", ["float32", "bfloat16"])
def test_precomputed_single_diffusion_graph_replay(token_dtype: str) -> None:
    """Cache the single projection once, preserving graph replay and cache refresh parity."""
    torch.manual_seed(17)
    device = torch.device("cuda")
    sc = Scenario(dtype="float32", token_dtype=token_dtype, z_pair_dtype="float32")
    module = ProtenixDiffusionModule(_build_config(sc)).to(device).eval()
    with torch.no_grad():
        for name, param in module.named_parameters():
            if name.endswith("weight") and "norm" in name:
                param.fill_(1)
            elif param.ndim > 1:
                param.normal_(std=0.02)
            else:
                param.zero_()
    batch, s_inputs, s_trunk, z_trunk = _sampler_inputs(device, sc, module)
    x_noisy = torch.randn(1, sc.n_sample, sc.n_atom, 3, device=device)
    calls = []
    hook = module.diffusion_conditioning.linear_no_bias_s.register_forward_pre_hook(
        lambda _module, args: calls.append(args[0].shape)
    )
    try:
        with torch.inference_mode():
            cache = module.prepare_cache(batch, s_inputs, s_trunk, z_trunk)
            assert len(calls) == 1
            saved = cache["single_s"].clone()
            policy = copy.deepcopy(module.config.graph_optimization_config)
            policy.verify_capture = True
            sampler = ProtenixDiffusionSampler(module).eval()
            sampler.graph.enable(policy)
            kwargs = {
                "input_feature_dict": batch,
                "s_inputs": s_inputs,
                "s_trunk": s_trunk,
                "z_trunk": z_trunk,
                "cache": cache,
            }
            noise = torch.full((1, sc.n_sample), 1.5, device=device)
            for _ in range(4):
                sampler.graph(x_noisy=x_noisy, t_hat_noise_level=noise, **kwargs)
            tracker = sampler.graph.tracker
            assert tracker is not None
            states = list(tracker.graph_state_by_key.values())
            assert states and all(s.preparation_state is CUDAGraphPreparationState.GRAPH_VERIFIED for s in states)
            assert not any(tracker.fallback_to_eager_by_key.values())
            assert len(calls) == 1
            hook.remove()
            for sigma in (0.5, 3.0):
                noise = torch.full((1, sc.n_sample), sigma, device=device)
                actual = sampler.graph(x_noisy=x_noisy + sigma, t_hat_noise_level=noise, **kwargs)
                expected = module(x_noisy + sigma, noise, batch, s_inputs, s_trunk, z_trunk)
                torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)
                # A cache created before this change still uses the uncached single path.
                legacy_cache = {k: v for k, v in cache.items() if k != "single_s"}
                legacy = module(x_noisy + sigma, noise, batch, s_inputs, s_trunk, z_trunk, cache=legacy_cache)
                torch.testing.assert_close(actual, legacy, atol=2e-3, rtol=2e-3)
                assert torch.equal(cache["single_s"], saved)
            new_s_trunk = s_trunk + torch.randn_like(s_trunk) * 0.1
            new_cache = module.prepare_cache(batch, s_inputs, new_s_trunk, z_trunk)
            kwargs.update(s_trunk=new_s_trunk, cache=new_cache)
            actual = sampler.graph(x_noisy=x_noisy, t_hat_noise_level=noise, **kwargs)
            expected = module(x_noisy, noise, batch, s_inputs, new_s_trunk, z_trunk)
            torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)
            assert len(tracker.graph_state_by_key) == 1
    finally:
        hook.remove()


def test_zero_layer_token_stack_has_no_batched_conditioning() -> None:
    """A token stack without layers has nothing to stack: the batched conditioning declines."""
    sc = Scenario()
    stack = ProtenixDiffusionTransformer(_token_tc(sc, "bfloat16")).cuda().eval()
    stack.layers = torch.nn.ModuleList()
    with torch.inference_mode():
        assert stack.conditioning_weights() is None
        s = torch.randn(1, 5, sc.c_s, device="cuda").to(torch.bfloat16)
        assert stack.prepare_token_conditioning(s) is None


def test_token_conditioning_steps_aside_under_autocast() -> None:
    """Under autocast the layers' own Linears choose their output dtype: the batched conditioning declines."""
    from bionemo_ir._torch.layers.normalization import replace_with_fused_layernorm

    sc = Scenario()
    stack = ProtenixDiffusionTransformer(_token_tc(sc, "bfloat16")).cuda().eval()
    replace_with_fused_layernorm(stack)
    s = torch.randn(1, 5, sc.c_s, device="cuda").to(torch.bfloat16)
    with torch.inference_mode():
        assert stack.prepare_token_conditioning(s) is not None
        with torch.autocast("cuda", dtype=torch.float16):
            assert stack.prepare_token_conditioning(s) is None


def test_wrapped_token_transformer_gets_dense_conditioning() -> None:
    """Only the built-in token transformer takes one conditioning row set for a shared noise level."""
    torch.manual_seed(0)
    device = torch.device("cuda")
    sc = Scenario(dtype="float32", z_pair_dtype="float32")
    module = ProtenixDiffusionModule(_build_config(sc)).to(device).eval()
    with torch.no_grad():
        for name, param in module.named_parameters():
            if name.endswith("weight") and "norm" in name:
                param.fill_(1)
            elif param.ndim > 1:
                param.normal_(std=0.02)
            else:
                param.zero_()
    seen = []

    class Wrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, a, s, *args, **kwargs):
            seen.append(tuple(s.shape))
            return self.inner(a, s, *args, **kwargs)

    batch, s_inputs, s_trunk, z_trunk = _sampler_inputs(device, sc, module)
    x_noisy = torch.randn(1, sc.n_sample, sc.n_atom, 3, device=device)
    level = torch.full((1, 1), 1.5, device=device)
    with torch.inference_mode():
        module(x_noisy, level, batch, s_inputs, s_trunk, z_trunk)
        module.diffusion_transformer = Wrapper(module.diffusion_transformer)
        module(x_noisy, level, batch, s_inputs, s_trunk, z_trunk)
    assert seen == [(sc.n_sample, sc.n_token, sc.c_s)]
