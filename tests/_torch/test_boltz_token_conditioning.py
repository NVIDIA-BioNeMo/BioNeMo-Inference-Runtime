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

"""Boltz token conditioning projected for all layers at once."""

import pytest
import torch

from bionemo_ir._torch.attention_backend import AttentionMetadata
from bionemo_ir._torch.layers.normalization import replace_with_fused_layernorm
from bionemo_ir._torch.layers.transformers.diffusion_transformer import BoltzDiffusionTransformer
from bionemo_ir._torch.modules.boltz.structure import BoltzDiffusionSampler
from bionemo_ir.models.boltz2.config import Boltz2Config

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _stack(post_layer_norm: bool = False) -> BoltzDiffusionTransformer:
    config = Boltz2Config().structure_module.score_model.token_transformer.model_copy(
        update={
            "num_blocks": 2,
            "dtype": "bfloat16",
            "pairwise_attention_backend": "SDPA",
            "post_layer_norm": post_layer_norm,
        }
    )
    stack = BoltzDiffusionTransformer(config).cuda().eval()
    with torch.no_grad():
        for name, parameter in stack.named_parameters():
            parameter.normal_(mean=1.0 if name.endswith("s_norm.weight") else 0.0, std=0.02)
    replace_with_fused_layernorm(stack)
    return stack


def _rmse_ratio(actual: torch.Tensor, expected: torch.Tensor) -> float:
    expected = expected.float()
    return ((actual.float() - expected).pow(2).mean().sqrt() / expected.pow(2).mean().sqrt().clamp_min(1e-12)).item()


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("tokens", [29, 128])
@pytest.mark.parametrize("samples", [1, 5])
def test_boltz_token_conditioning_matches_layers(batch: int, tokens: int, samples: int) -> None:
    """The batched conditioning and the stack with it match the layers' own projections to bf16 rounding."""
    torch.manual_seed(42)
    stack = _stack()
    dtype, device = torch.bfloat16, torch.device("cuda")
    heads = stack.config.num_heads
    dim = stack.config.dim
    s = torch.randn(batch, 1, tokens, dim, dtype=dtype, device=device)
    a = torch.randn(batch, samples, tokens, dim, dtype=dtype, device=device)
    z = torch.randn(batch, 1, tokens, tokens, stack.num_blocks * heads, dtype=dtype, device=device) * 0.1
    mask = torch.ones(batch, 1, tokens, dtype=dtype, device=device)
    mask[..., -1] = 0

    def check_layers(weights: tuple[torch.Tensor, ...]) -> None:
        conditioning = stack.prepare_token_conditioning(s, weights)
        assert conditioning is not None, "the batched path did not engage"
        for layer, projected in zip(stack.layers, conditioning, strict=True):
            for adaln, scale, shift in (
                (layer.adaln, projected.attn_scale, projected.attn_shift),
                (layer.transition.adaln, projected.transition_scale, projected.transition_shift),
            ):
                assert _rmse_ratio(torch.cat((scale, shift), dim=-1), adaln.project_condition(s)) < 1e-2
            assert _rmse_ratio(projected.attn_gate, layer.pair_bias_attn.output_projection(s)) < 1e-2

    with torch.inference_mode():
        weights = stack.conditioning_weights()
        assert weights is not None
        check_layers(weights)
        biases = stack.prepare_pair_biases(z)
        actual = stack(
            a.clone(),
            s,
            mask=mask,
            attn_metadata=AttentionMetadata(),
            prepared_pair_biases=biases,
            prepared_conditioning_weights=weights,
        )
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(BoltzDiffusionTransformer, "prepare_token_conditioning", lambda self, *args: None)
            expected = stack(
                a.clone(),
                s,
                mask=mask,
                attn_metadata=AttentionMetadata(),
                prepared_pair_biases=biases,
            )
        assert _rmse_ratio(actual, expected) < 1e-2

        # The rollout cache reads the parameters again for each rollout.
        stack.layers[0].adaln.fused_s_scale_s_bias.bias.add_(0.5)
        stack.layers[1].pair_bias_attn.output_projection.weight.mul_(2.0)
        check_layers(stack.conditioning_weights())


def test_boltz_token_conditioning_with_post_norm_falls_back() -> None:
    """Layers with a post LayerNorm keep their own conditioning projections."""
    stack = _stack(post_layer_norm=True)
    with torch.inference_mode():
        assert stack.conditioning_weights() is None
        s = torch.randn(1, 1, 29, stack.config.dim, dtype=torch.bfloat16, device="cuda")
        assert stack.prepare_token_conditioning(s) is None


def test_boltz_token_conditioning_skips_prepared_transition_conds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Atom-path calls supplying ``prepared_transition_conds`` do not hijack via token conditioning."""
    stack = _stack()
    dtype, device = torch.bfloat16, torch.device("cuda")
    tokens, dim = 16, stack.config.dim
    s = torch.randn(1, 1, tokens, dim, dtype=dtype, device=device)
    a = torch.randn(1, 2, tokens, dim, dtype=dtype, device=device)
    z = torch.randn(1, 1, tokens, tokens, stack.num_blocks * stack.config.num_heads, dtype=dtype, device=device) * 0.1
    mask = torch.ones(1, 1, tokens, dtype=dtype, device=device)
    called = False

    def spy_prepare(self: BoltzDiffusionTransformer, *args, **kwargs):
        nonlocal called
        called = True
        return None

    monkeypatch.setattr(BoltzDiffusionTransformer, "prepare_token_conditioning", spy_prepare)
    with torch.inference_mode():
        biases = stack.prepare_pair_biases(z)
        stack(a, s, mask=mask, prepared_pair_biases=biases, prepared_transition_conds=[None] * stack.num_blocks)
    assert not called


def test_boltz_sampler_denoise_broadcasts_scalar_sigma() -> None:
    """Scalar ``sigma`` feeds ``times`` as ``(batch, 1)`` so conditioning broadcasts across samples."""
    recorded_times: list[tuple[int, ...]] = []

    class _DummyDenoiser(torch.nn.Module):
        def forward(self, *, r_noisy: torch.Tensor, times: torch.Tensor, **_kwargs):
            recorded_times.append(tuple(times.shape))
            return torch.zeros_like(r_noisy), None

    config = Boltz2Config().structure_module.model_copy(deep=True)
    config.score_model.graph_optimization_config = None
    sampler = BoltzDiffusionSampler(config, diffusion_module=_DummyDenoiser())

    device = torch.device("cuda")
    coords = torch.randn(2, 5, 16, 3, device=device)
    feats = {
        "atom_to_token": torch.zeros(2, 16, 4, device=device),
        "atom_pad_mask": torch.ones(2, 16, device=device),
        "token_pad_mask": torch.ones(2, 4, device=device),
    }
    with torch.inference_mode():
        denoised, _ = sampler.denoise(
            s_trunk=torch.zeros(2, 4, 8, device=device),
            s_inputs=torch.zeros(2, 4, 8, device=device),
            noised_atom_coords=coords,
            sigma=1.5,
            feature_dict=feats,
            network_condition_kwargs={},
            multiplicity=5,
        )
    assert recorded_times == [(2, 1)]
    assert denoised.shape == coords.shape
