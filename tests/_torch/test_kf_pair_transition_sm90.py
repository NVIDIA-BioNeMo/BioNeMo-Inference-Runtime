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
"""Tests for the SM90a E4M3 fused PairTransition + attention pair-bias kernel."""

from __future__ import annotations

import pickle

import pytest
import torch
import torch.nn as nn

from bionemo_ir._torch.custom_ops.kf_pair_transition_sm90 import (
    _activations_within_e4m3_range,
    invalidate_pair_transition_pack,
    is_kf_pair_transition_sm90_available,
    pack_pair_transition_weights,
    run_kf_pair_transition_bias,
)
from bionemo_ir._torch.layers.transition import PairTransition


def _sm90_available() -> bool:
    return torch.cuda.is_available() and is_kf_pair_transition_sm90_available(torch.device("cuda"))


requires_sm90 = pytest.mark.skipif(not _sm90_available(), reason="requires SM90 GPU with compiled _cutedsl_kernels")


def _reference_pair_transition_bias(
    z_in: torch.Tensor,
    transition: PairTransition,
    token_mask: torch.Tensor,
    fold0: torch.Tensor,
    fold1: torch.Tensor | None,
    *,
    padded_keys: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """PyTorch FP32/BF16 reference matching PairTransition + RMSNorm pair-bias + row_sumsq."""
    pair_mask = (token_mask.unsqueeze(-1) & token_mask.unsqueeze(-2)).unsqueeze(-1)
    normed = nn.functional.layer_norm(
        z_in.float(),
        (z_in.shape[-1],),
        transition.layer_norm.weight.float(),
        transition.layer_norm.bias.float(),
        eps=transition.layer_norm.eps,
    )
    hidden = nn.functional.relu(
        nn.functional.linear(normed, transition.linear_1.weight.float(), transition.linear_1.bias.float())
    )
    update = nn.functional.linear(hidden, transition.linear_2.weight.float(), transition.linear_2.bias.float()).to(
        torch.bfloat16
    )
    z_out = torch.where(pair_mask, (z_in + update).to(torch.bfloat16), torch.zeros_like(z_in))

    z_f = z_out.float()
    row_sumsq = (z_f * z_f).sum(dim=-1)
    rstd = torch.rsqrt(row_sumsq / float(z_in.shape[-1]) + 1e-5).unsqueeze(-1)
    z_rms = z_f * rstd

    def _project(fold: torch.Tensor) -> torch.Tensor:
        proj = nn.functional.linear(z_rms, fold.float()).to(torch.bfloat16)
        proj = torch.where(pair_mask, proj, torch.zeros_like(proj))
        out = proj.permute(0, 3, 1, 2).contiguous()
        if padded_keys > z_in.shape[1]:
            pad = torch.zeros(
                (z_in.shape[0], fold.shape[0], z_in.shape[1], padded_keys - z_in.shape[1]),
                device=z_in.device,
                dtype=torch.bfloat16,
            )
            out = torch.cat([out, pad], dim=-1)
        return out

    bout0 = _project(fold0)
    bout1 = _project(fold1) if fold1 is not None else None
    return z_out, bout0, bout1, row_sumsq


def test_gating_declines_cpu_and_incompatible_configs() -> None:
    assert not is_kf_pair_transition_sm90_available(torch.device("cpu"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bf16_only = PairTransition(c_z=384, n=2, eps=1e-5, dtype=torch.bfloat16, enable_fp8=False).to(device)
    assert pack_pair_transition_weights(bf16_only, device) is None

    wrong_width = PairTransition(c_z=128, n=2, eps=1e-5, dtype=torch.bfloat16, enable_fp8=True).to(device)
    assert pack_pair_transition_weights(wrong_width, device) is None

    wrong_eps = PairTransition(c_z=384, n=2, eps=1e-6, dtype=torch.bfloat16, enable_fp8=True).to(device)
    assert pack_pair_transition_weights(wrong_eps, device) is None


def _expected_b1_512_output(transition: PairTransition, z_in: torch.Tensor) -> float:
    """Exact expected output for zero-input ``b1[0]=512, w2[0,0]=1`` across fallback paths.

    SM90/SM100/SM103/SM107 equalized E4M3 ``transition_mlp_w_norm`` scales ``512 -> 400``, an exact tie between
    E4M3 bins ``384`` and ``416`` that rounds to even ``384`` (``384 * 512 / 400 = 491.52 -> 492.0`` in BF16).
    SM120 dynamic per-row E4M3 and all BF16/eager paths produce ``512.0``.
    """
    op = transition._w_norm_op
    if op is not None and op.runs_e4m3 and op.accepts(z_in, None) and op.backend.sm_version in (90, 100, 103, 107):
        return 492.0
    return 512.0


def test_e4m3_activation_range_guard_declines_clipping_weights() -> None:
    """Hidden pre-activations or LayerNorm outputs exceeding E4M3 dynamic range must be declined."""
    gamma = torch.ones(384, dtype=torch.float32)
    beta = torch.zeros(384, dtype=torch.float32)
    w1 = torch.zeros((768, 384), dtype=torch.bfloat16)
    b1 = torch.zeros(768, dtype=torch.bfloat16)
    w2 = torch.zeros((384, 768), dtype=torch.bfloat16)
    b2 = torch.zeros(384, dtype=torch.bfloat16)

    # Normal scale passes the bound.
    assert _activations_within_e4m3_range(gamma, beta, w1, b1, w2, b2)

    # Zero input, zero w1, b1[0] = 512, w2[0, 0] = 1 would silently clip 512 -> 448 in unit-scale E4M3.
    b1_large = b1.clone()
    b1_large[0] = 512.0
    w2_one = w2.clone()
    w2_one[0, 0] = 1.0
    assert not _activations_within_e4m3_range(gamma, beta, w1, b1_large, w2_one, b2)

    # Large LayerNorm shift that could clip normalized E4M3 activations is also declined.
    beta_large = beta.clone()
    beta_large[0] = 512.0
    assert not _activations_within_e4m3_range(gamma, beta_large, w1, b1, w2, b2)

    # Fallback PairTransition must match its selected path (492 for equalized E4M3, 512 otherwise), never 448 or 532.
    if torch.cuda.is_available():
        device = torch.device("cuda")
        transition = PairTransition(c_z=384, n=2, eps=1e-5, dtype=torch.bfloat16, enable_fp8=True).to(device).eval()
        with torch.no_grad():
            transition.layer_norm.weight.fill_(1.0)
            transition.layer_norm.bias.zero_()
            transition.linear_1.weight.zero_()
            transition.linear_1.bias.zero_()
            transition.linear_1.bias[0] = 512.0
            transition.linear_2.weight.zero_()
            transition.linear_2.weight[0, 0] = 1.0
            transition.linear_2.bias.zero_()
            z_in = torch.zeros((1, 4, 4, 384), device=device, dtype=torch.bfloat16)
            z_out = transition(z_in)
        assert z_out[0, 0, 0, 0].item() == pytest.approx(_expected_b1_512_output(transition, z_in), abs=1.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_pack_cache_lives_outside_module_state_for_pickling_and_post_load_weights() -> None:
    """Cached packs live in weak module-external storage so pickling and post_load_weights work cleanly."""
    import weakref

    from bionemo_ir._torch.custom_ops import kf_pair_transition_sm90 as sm90_mod
    from bionemo_ir._torch.layers.transformers.local_latents_transformer import LocalLatentsTransformer
    from bionemo_ir.models.rfproteina.config import RFProteinaTrunkConfig

    device = torch.device("cuda")
    cfg = RFProteinaTrunkConfig(
        token_dim=384,
        pair_dim=384,
        condition_dim=384,
        num_layers=2,
        num_heads=12,
        pair_update_every=1,
        pair_transition_expansion=2,
        pairwise_attention_backend="SDPA",
        enable_fp8=True,
        dtype="bfloat16",
    )
    trunk = LocalLatentsTransformer(cfg).to(device).eval()
    pu = trunk.pair_update_layers[0]
    assert pu is not None
    transition = pu.transition_out

    # Populate the cache with a pack holding unpicklable weakrefs, just like a fused SM90 pass.
    dummy = torch.empty(1, device=device)
    fake_pack = sm90_mod.PackedPairTransitionWeights(
        gamma=dummy,
        beta=dummy,
        w1_q=dummy,
        alpha1=1.0,
        b1=dummy,
        w2_q=dummy,
        alpha2=1.0,
        b2=dummy,
        device=device,
        weight_state=None,
        weight_refs=(weakref.ref(transition.linear_1.weight),),
    )
    sm90_mod._PACK_CACHE[transition] = fake_pack

    assert "_kf_sm90_ptb_pack" not in transition.__dict__
    restored_t = pickle.loads(pickle.dumps(transition))
    assert restored_t.c_z == transition.c_z
    pickle.loads(pickle.dumps(transition._load_state_dict_post_hooks))
    trunk_state = trunk.__getstate__()
    assert trunk_state["_sm90_ptb_captured"] == {}
    assert trunk_state["_shared_pair_bias_cache"] is None

    # post_load_weights must drop cached transition packs (even after .data edits that bypass _version).
    assert sm90_mod._PACK_CACHE.get(transition) is fake_pack
    trunk.post_load_weights()
    assert transition not in sm90_mod._PACK_CACHE

    # _apply must also drop cached transition packs.
    sm90_mod._PACK_CACHE[transition] = fake_pack
    trunk.to(dtype=torch.bfloat16)
    assert transition not in sm90_mod._PACK_CACHE


@requires_sm90
@pytest.mark.parametrize(
    ("batch", "tokens", "valid_tokens", "padded_keys", "bias_layers", "with_row_sumsq"),
    [
        (1, 32, 24, 32, 1, False),
        (1, 33, 29, 40, 2, True),
        (2, 128, 100, 128, 2, True),
        (1, 128, 96, 136, 2, False),
    ],
)
@torch.no_grad()
def test_sm90_pair_transition_bias_parity(
    batch: int,
    tokens: int,
    valid_tokens: int,
    padded_keys: int,
    bias_layers: int,
    with_row_sumsq: bool,
) -> None:
    device = torch.device("cuda")
    torch.manual_seed(42 + tokens + bias_layers)

    transition = PairTransition(c_z=384, n=2, eps=1e-5, dtype=torch.bfloat16, enable_fp8=True).to(device).eval()
    nn.init.normal_(transition.linear_1.weight, std=0.04)
    nn.init.normal_(transition.linear_1.bias, std=0.02)
    nn.init.normal_(transition.linear_2.weight, std=0.04)
    nn.init.normal_(transition.linear_2.bias, std=0.02)

    z_in = torch.randn((batch, tokens, tokens, 384), device=device, dtype=torch.bfloat16) * 0.5
    token_mask = torch.zeros((batch, tokens), device=device, dtype=torch.bool)
    token_mask[:, :valid_tokens] = True
    fold0 = torch.randn((12, 384), device=device, dtype=torch.bfloat16) * 0.1
    fold1 = torch.randn((12, 384), device=device, dtype=torch.bfloat16) * 0.1 if bias_layers == 2 else None

    packed = pack_pair_transition_weights(transition, device)
    assert packed is not None

    result = run_kf_pair_transition_bias(
        z_in,
        packed,
        token_mask,
        fold0,
        fold1,
        padded_keys=padded_keys,
        with_row_sumsq=with_row_sumsq,
    )
    assert result is not None
    z_out, bout0, bout1, row_sumsq = result

    ref_z, ref_b0, ref_b1, ref_rs = _reference_pair_transition_bias(
        z_in, transition, token_mask, fold0, fold1, padded_keys=padded_keys
    )

    assert torch.isfinite(z_out).all()
    assert torch.isfinite(bout0).all()
    cos_z = nn.functional.cosine_similarity(z_out.float().reshape(1, -1), ref_z.float().reshape(1, -1)).item()
    cos_b0 = nn.functional.cosine_similarity(bout0.float().reshape(1, -1), ref_b0.float().reshape(1, -1)).item()
    assert cos_z > 0.995, f"z_out cosine={cos_z}"
    assert cos_b0 > 0.995, f"bout0 cosine={cos_b0}"

    pair_invalid = ~(token_mask.unsqueeze(-1) & token_mask.unsqueeze(-2))
    assert (z_out[pair_invalid] == 0).all()
    assert (bout0[:, :, :, tokens:] == 0).all()
    if bias_layers == 2:
        assert bout1 is not None and ref_b1 is not None
        cos_b1 = nn.functional.cosine_similarity(bout1.float().reshape(1, -1), ref_b1.float().reshape(1, -1)).item()
        assert cos_b1 > 0.995, f"bout1 cosine={cos_b1}"
        assert (bout1[:, :, :, tokens:] == 0).all()
    else:
        assert bout1 is None

    if with_row_sumsq:
        assert row_sumsq is not None
        assert torch.isfinite(row_sumsq).all()
        assert (row_sumsq[pair_invalid] == 0).all()
        rel_rs = (row_sumsq - ref_rs).norm() / ref_rs.norm().clamp_min(1e-6)
        assert rel_rs.item() < 0.03, f"row_sumsq rel_l2={rel_rs.item()}"
    else:
        assert row_sumsq is None


@requires_sm90
@torch.no_grad()
def test_sm90_pack_invalidates_on_weight_edit() -> None:
    device = torch.device("cuda")
    torch.manual_seed(7)
    transition = PairTransition(c_z=384, n=2, eps=1e-5, dtype=torch.bfloat16, enable_fp8=True).to(device).eval()
    nn.init.normal_(transition.linear_1.weight, std=0.04)
    nn.init.normal_(transition.linear_2.weight, std=0.04)

    pack1 = pack_pair_transition_weights(transition, device)
    assert pack1 is not None
    pack1_again = pack_pair_transition_weights(transition, device)
    assert pack1_again is pack1

    transition.linear_1.weight.mul_(2.0)
    pack2 = pack_pair_transition_weights(transition, device)
    assert pack2 is not None
    assert pack2 is not pack1
    assert pack2.alpha1 == pytest.approx(pack1.alpha1 * 2.0, rel=1e-2)

    # Under CUDA graph capture, a stale pack after an in-place edit must be declined (not reused).
    transition.linear_1.weight.mul_(3.0)
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
        assert pack_pair_transition_weights(transition, device) is None

    # inference_mode parameters lack version counters and must never falsely hit a stale cache.
    with torch.inference_mode():
        inf_t = PairTransition(c_z=384, n=2, eps=1e-5, dtype=torch.bfloat16, enable_fp8=True).to(device).eval()
        nn.init.normal_(inf_t.linear_1.weight, std=0.04)
        nn.init.normal_(inf_t.linear_2.weight, std=0.04)
        inf_p1 = pack_pair_transition_weights(inf_t, device)
        assert inf_p1 is not None
        inf_t.linear_1.weight.mul_(4.0)
        inf_p2 = pack_pair_transition_weights(inf_t, device)
        assert inf_p2 is not None and inf_p2 is not inf_p1
        assert inf_p2.alpha1 == pytest.approx(inf_p1.alpha1 * 4.0, rel=1e-2)

    # Passing a CPU z_out must not dispatch GPU writes to host memory.
    z_in = torch.randn((1, 16, 16, 384), device=device, dtype=torch.bfloat16)
    fold0 = torch.randn((12, 384), device=device, dtype=torch.bfloat16)
    z_cpu = torch.empty((1, 16, 16, 384), device="cpu", dtype=torch.bfloat16)
    res_cpu = run_kf_pair_transition_bias(z_in, pack2, None, fold0, None, z_out=z_cpu)
    assert res_cpu is not None and res_cpu[0].device == z_in.device

    # Gradient-enabled calls decline cleanly.
    with torch.enable_grad():
        assert pack_pair_transition_weights(transition, device) is None
        assert run_kf_pair_transition_bias(z_in, pack2, None, fold0, None) is None


@requires_sm90
@torch.no_grad()
def test_sm90_captured_trunk_graph_invalidates_after_inplace_weight_edit() -> None:
    """In-place edits to pair-transition weights must invalidate captured trunk graphs and pin live packs."""
    from bionemo_ir._torch.graph_optimization.cuda_graph.runtime import eager_graphs
    from bionemo_ir._torch.layers.transformers.local_latents_transformer import LocalLatentsTransformer
    from bionemo_ir.models.rfproteina.config import RFProteinaTrunkConfig, trunk_graph_config
    from tests._torch import init_module_weights

    device = torch.device("cuda")
    torch.manual_seed(11)
    cfg = RFProteinaTrunkConfig(
        token_dim=384,
        pair_dim=384,
        condition_dim=384,
        num_layers=2,
        num_heads=12,
        pair_update_every=1,
        pair_transition_expansion=2,
        pairwise_attention_backend="SDPA",
        enable_fp8=True,
        dtype="bfloat16",
        graph_optimization_config=trunk_graph_config(max_tokens=64),
    )
    trunk = LocalLatentsTransformer(cfg).to(device).eval()
    init_module_weights(trunk, std=0.04)

    single = torch.randn((1, 16, 384), device=device, dtype=torch.bfloat16)
    pair = torch.randn((1, 16, 16, 384), device=device, dtype=torch.bfloat16)
    cond = torch.randn((1, 16, 384), device=device, dtype=torch.bfloat16)
    mask = torch.ones((1, 16), device=device, dtype=torch.bool)

    # Warm up and capture the trunk graph using the SM90a E4M3 fused path.
    out_before, pair_before = trunk.forward_features(single, pair, cond, mask)
    out_replay, _ = trunk.forward_features(single, pair, cond, mask)
    torch.testing.assert_close(out_replay, out_before, rtol=0, atol=0)
    assert trunk._sm90_ptb_captured

    pu = trunk.pair_update_layers[0]
    assert pu is not None
    captured_pack = trunk._sm90_ptb_captured[id(pu.transition_out)][1]

    # In-place weight edit followed by direct eager re-quantization must keep the captured pack pinned
    # until the trunk resets its graph, then recapture with updated weights on the next forward.
    pu.transition_out.linear_1.weight.mul_(4.0)
    pu.transition_out.linear_2.weight.mul_(4.0)
    new_pack = pack_pair_transition_weights(pu.transition_out, device)
    assert new_pack is not None and new_pack is not captured_pack
    assert trunk._sm90_ptb_captured[id(pu.transition_out)][1] is captured_pack

    with eager_graphs():
        eager_after, pair_after_eager = trunk.forward_features(single, pair, cond, mask)
    assert not trunk._sm90_ptb_captured
    assert (pair_after_eager - pair_before).abs().max().item() > 1e-1

    graphed_after, pair_after_graphed = trunk.forward_features(single, pair, cond, mask)
    torch.testing.assert_close(graphed_after, eager_after, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(pair_after_graphed, pair_after_eager, rtol=1e-2, atol=1e-2)

    # An unmanaged enclosing torch.cuda.graph must decline raw-pointer E4M3 packs so it never
    # reads freed or stale packed weights after subsequent eager calls, repacking, or weight edits.
    import gc

    trunk.trunk_graph.reset()
    with eager_graphs():
        trunk.forward_features(single, pair, cond, mask)
    assert not trunk._sm90_ptb_captured

    ext_masks = trunk.prepare_masks(mask)
    ext_s = torch.cuda.Stream()
    ext_s.wait_stream(torch.cuda.current_stream())
    ext_g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(ext_s), torch.cuda.graph(ext_g, stream=ext_s):
        ext_out, ext_pair = trunk.forward_features(single, pair, cond, mask, masks=ext_masks)
    torch.cuda.current_stream().wait_stream(ext_s)
    assert not trunk._sm90_ptb_captured

    ext_g.replay()
    ext_pair_before = ext_pair.clone()
    pu.transition_out.linear_1.weight.mul_(3.0)
    pu.transition_out.linear_2.weight.mul_(3.0)
    pack_pair_transition_weights(pu.transition_out, device)
    gc.collect()
    torch.cuda.empty_cache()

    ext_g.replay()
    assert torch.isfinite(ext_out).all() and torch.isfinite(ext_pair).all()
    assert (ext_pair - ext_pair_before).abs().max().item() > 1e-1


@requires_sm90
@torch.no_grad()
def test_sm90_pack_pickle_post_load_weights_and_clipping_guard() -> None:
    """Cover pickling after fused passes, out-of-band .data edits via post_load_weights, and >448 activation guard."""
    from bionemo_ir._torch.graph_optimization.cuda_graph.runtime import eager_graphs
    from bionemo_ir._torch.layers.transformers.local_latents_transformer import LocalLatentsTransformer
    from bionemo_ir.models.rfproteina.config import RFProteinaTrunkConfig
    from tests._torch import init_module_weights

    device = torch.device("cuda")
    torch.manual_seed(19)
    cfg = RFProteinaTrunkConfig(
        token_dim=384,
        pair_dim=384,
        condition_dim=384,
        num_layers=2,
        num_heads=12,
        pair_update_every=1,
        pair_transition_expansion=2,
        pairwise_attention_backend="SDPA",
        enable_fp8=True,
        dtype="bfloat16",
    )
    trunk = LocalLatentsTransformer(cfg).to(device).eval()
    init_module_weights(trunk, std=0.04)

    single = torch.randn((1, 16, 384), device=device, dtype=torch.bfloat16)
    pair = torch.randn((1, 16, 16, 384), device=device, dtype=torch.bfloat16)
    cond = torch.randn((1, 16, 384), device=device, dtype=torch.bfloat16)
    mask = torch.ones((1, 16), device=device, dtype=torch.bool)

    with eager_graphs():
        out_initial, pair_initial = trunk.forward_features(single, pair, cond, mask)

    pu = trunk.pair_update_layers[0]
    assert pu is not None
    pack_before = pack_pair_transition_weights(pu.transition_out, device)
    assert pack_before is not None

    # 1. Pickling the transition (and inspecting trunk.__getstate__) after a fused forward must succeed.
    assert "_kf_sm90_ptb_pack" not in pu.transition_out.__dict__
    restored_transition = pickle.loads(pickle.dumps(pu.transition_out))
    pickle.loads(pickle.dumps(pu.transition_out._load_state_dict_post_hooks))
    restored_pack = pack_pair_transition_weights(restored_transition, device)
    assert restored_pack is not None
    assert restored_pack.alpha1 == pytest.approx(pack_before.alpha1, rel=1e-4)
    trunk_state = trunk.__getstate__()
    assert trunk_state["_sm90_ptb_captured"] == {}
    assert trunk_state["_shared_pair_bias_cache"] is None
    assert torch.isfinite(out_initial).all() and torch.isfinite(pair_initial).all()

    # 2. Out-of-band .data mutation bypasses _version; post_load_weights must invalidate cached packs.
    pu.transition_out.linear_1.weight.data.mul_(3.0)
    assert pack_pair_transition_weights(pu.transition_out, device) is pack_before
    trunk.post_load_weights()
    pack_after = pack_pair_transition_weights(pu.transition_out, device)
    assert pack_after is not None and pack_after is not pack_before
    assert pack_after.alpha1 == pytest.approx(pack_before.alpha1 * 3.0, rel=1e-2)
    invalidate_pair_transition_pack(pu.transition_out)
    assert pack_pair_transition_weights(pu.transition_out, device) is not pack_after

    # 3. Cached BF16 pair-bias folds are reused across calls and invalidated on post_load_weights.
    _, bf16_1 = trunk._fold_shared_pair_bias_weights_and_bf16(want_bf16=True)
    _, bf16_2 = trunk._fold_shared_pair_bias_weights_and_bf16(want_bf16=True)
    assert bf16_1 and bf16_2 is bf16_1
    trunk.post_load_weights()
    _, bf16_3 = trunk._fold_shared_pair_bias_weights_and_bf16(want_bf16=True)
    assert bf16_3 is not bf16_1

    # 4. Large hidden pre-activation (b1[0] = 512, w2[0, 0] = 1, zero w1 and zero input) must not clip to 448.
    clip_t = PairTransition(c_z=384, n=2, eps=1e-5, dtype=torch.bfloat16, enable_fp8=True).to(device).eval()
    clip_t.layer_norm.weight.fill_(1.0)
    clip_t.layer_norm.bias.zero_()
    clip_t.linear_1.weight.zero_()
    clip_t.linear_1.bias.zero_()
    clip_t.linear_1.bias[0] = 512.0
    clip_t.linear_2.weight.zero_()
    clip_t.linear_2.weight[0, 0] = 1.0
    clip_t.linear_2.bias.zero_()
    assert pack_pair_transition_weights(clip_t, device) is None
    z_zero = torch.zeros((1, 16, 16, 384), device=device, dtype=torch.bfloat16)
    z_clip_out = clip_t(z_zero)
    assert z_clip_out[0, 0, 0, 0].item() == pytest.approx(_expected_b1_512_output(clip_t, z_zero), abs=1.0)
