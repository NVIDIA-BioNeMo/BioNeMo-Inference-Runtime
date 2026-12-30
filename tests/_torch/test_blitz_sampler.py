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
"""Tests for the Blitz diffusion sampler primitives (geometric schedule +
exponential update), shared by every EDM-based model."""

from __future__ import annotations

import pytest
import torch

from bionemo_ir._torch.sampling import (
    BlitzEDMIntegratorConfig,
    BlitzScheduleConfig,
    EDMIntegratorConfig,
    EDMScheduleConfig,
    create_edm_schedule,
    create_geometric_schedule,
    edm_exponential_update,
)

_SIGMA_DATA = 16.0
_S_MAX = 80.0
_S_MIN = 0.0004


def test_geometric_schedule_is_the_karras_rho_infinity_limit():
    """The geometric schedule shares the Karras schedule's endpoints and
    converges to it as rho -> infinity (float64, large-but-finite rho)."""
    num_points = 26
    geo = create_geometric_schedule(num_points, _SIGMA_DATA, _S_MAX, _S_MIN, dtype=torch.float64, final="keep")
    karras_inf = create_edm_schedule(
        num_points, _SIGMA_DATA, _S_MAX, _S_MIN, rho=1e6, dtype=torch.float64, final="keep"
    )
    torch.testing.assert_close(geo, karras_inf, rtol=1e-3, atol=1e-8)
    assert geo[0] == pytest.approx(_SIGMA_DATA * _S_MAX, rel=1e-9)
    assert geo[-1] == pytest.approx(_SIGMA_DATA * _S_MIN, rel=1e-9)
    # Constant log-ratio spacing between consecutive levels.
    ratios = (geo[1:] / geo[:-1]).log()
    torch.testing.assert_close(ratios, ratios[0].expand_as(ratios), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("final", ["keep", "zero", "append_zero"])
def test_geometric_schedule_follows_the_terminal_conventions(final):
    """``final`` behaves exactly as the Karras schedule's does: same shape and
    same levels (terminal zeros included) under the Blitz config's build."""
    num_steps = 25
    geo = BlitzScheduleConfig(sigma_data=_SIGMA_DATA, s_max=_S_MAX, s_min=_S_MIN, final=final).build(
        num_steps=num_steps, dtype=torch.float64
    )
    karras = EDMScheduleConfig(sigma_data=_SIGMA_DATA, s_max=_S_MAX, s_min=_S_MIN, rho=1e6, final=final).build(
        num_steps=num_steps, dtype=torch.float64
    )
    assert geo.shape == karras.shape
    if final in ("zero", "append_zero"):
        assert geo.shape[0] == num_steps + 1
        assert geo[-1] == 0
    else:
        assert geo[-1] == pytest.approx(_SIGMA_DATA * _S_MIN, rel=1e-9)
    torch.testing.assert_close(geo, karras, rtol=1e-3, atol=1e-8)


def test_exponential_update_matches_reference_and_terminal():
    """``x' = r^S x + (1 - r^S) D`` on both the fused-lerp float path and the
    tensor path, and ``sigma_next == 0`` returns ``D`` exactly."""
    torch.manual_seed(0)
    x = torch.randn(4, 3, 5, dtype=torch.float64)
    d = torch.randn(4, 3, 5, dtype=torch.float64)
    sigma_hat, sigma_next, step_scale = 2.0, 1.0, 1.5
    r = sigma_next / sigma_hat
    expected = r**step_scale * x + (1 - r**step_scale) * d
    # The fused-lerp float path rounds differently from the direct form; the
    # identity x' = lerp(x, D, 1 - r^S) is what the implementation ships.
    torch.testing.assert_close(
        edm_exponential_update(x, d, sigma_hat, sigma_next, step_scale), expected, rtol=1e-6, atol=1e-8
    )
    torch.testing.assert_close(
        edm_exponential_update(x, d, sigma_hat, sigma_next, step_scale),
        torch.lerp(x, d, 1 - r**step_scale),
        rtol=1e-12,
        atol=1e-12,
    )
    # Tensor path: precision follows the sigma tensors' dtype. float64 sigmas
    # reproduce the identity tightly; float32 sigmas (the production device
    # path) agree to float32 rounding.
    torch.testing.assert_close(
        edm_exponential_update(
            x,
            d,
            torch.tensor(sigma_hat, dtype=torch.float64),
            torch.tensor(sigma_next, dtype=torch.float64),
            step_scale,
        ),
        expected,
        rtol=1e-12,
        atol=1e-12,
    )
    torch.testing.assert_close(
        edm_exponential_update(x, d, torch.tensor(sigma_hat), torch.tensor(sigma_next), step_scale),
        expected,
        rtol=1e-5,
        atol=1e-7,
    )
    # Python-int noise levels are valid for the float annotations: int/int
    # division yields a float, so the update must not require Tensor.pow.
    torch.testing.assert_close(edm_exponential_update(x, d, 2, 1, step_scale), expected, rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(
        edm_exponential_update(x, d, 2, torch.tensor(1.0), step_scale), expected, rtol=1e-5, atol=1e-7
    )
    # Terminal: sigma_next == 0 -> r == 0 -> x' == D exactly.
    torch.testing.assert_close(edm_exponential_update(x, d, sigma_hat, 0.0, step_scale), d, rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        edm_exponential_update(x, d, torch.tensor(sigma_hat), torch.tensor(0.0), step_scale),
        d,
        rtol=0.0,
        atol=0.0,
    )


def test_frame_reuse_wrapper_keeps_the_parent_update():
    """``FrameReuseEDMIntegrator`` delegates the state update to the integrator
    it wraps: a wrapped Blitz parent keeps the exponential update, a wrapped
    Karras parent keeps Euler. With x=2, D=0, sigma_hat=2, sigma_next=1 and
    step_scale=1.5 the Blitz step is 0.707107 and the Euler step 0.5."""
    from types import SimpleNamespace

    from bionemo_ir._torch.sampling import AF3EDMIntegrator, BlitzEDMIntegrator, EDMDenoiseStep
    from bionemo_ir._torch.sampling.frame_reuse import FrameReuseEDMIntegrator

    step = EDMDenoiseStep(
        step_index=0,
        state=torch.tensor(2.0),
        sigma_last=torch.tensor(2.0),
        sigma_next=torch.tensor(1.0),
        sigma_hat=torch.tensor(2.0),
        noisy_state=torch.tensor(2.0),
        denoised_state=torch.tensor(0.0),
    )
    blitz_wrapped = FrameReuseEDMIntegrator(
        BlitzEDMIntegrator(BlitzEDMIntegratorConfig(step_scale=1.5)), SimpleNamespace()
    )
    karras_wrapped = FrameReuseEDMIntegrator(AF3EDMIntegrator(EDMIntegratorConfig(step_scale=1.5)), SimpleNamespace())
    torch.testing.assert_close(blitz_wrapped.complete_step(step), torch.tensor(0.5**1.5 * 2.0), rtol=1e-6, atol=0.0)
    torch.testing.assert_close(karras_wrapped.complete_step(step), torch.tensor(0.5), rtol=1e-6, atol=0.0)


def test_geometric_schedule_computes_in_float32_before_casting():
    """A float16 request still gets its interior levels: the progression is
    computed in float32 (where ``s_min / s_max`` survives the power) and only
    the result is cast."""
    blitz = BlitzScheduleConfig(sigma_data=16.0, s_max=160.0, s_min=1e-6, final="keep")
    half = blitz.build(num_steps=2, dtype=torch.float16)
    ref = blitz.build(num_steps=2, dtype=torch.float32)
    assert half.dtype == torch.float16
    assert half[1] > 0 and torch.isfinite(half).all()
    torch.testing.assert_close(half, ref.to(torch.float16), rtol=1e-2, atol=0.0)
    assert half[-1] == pytest.approx(ref[-1].item(), rel=1e-2)


def test_geometric_schedule_bfloat16_keeps_distinct_levels():
    """A long bfloat16 schedule keeps adjacent noise levels distinct: the index
    sequence is built in float32, so index rounding cannot merge levels that
    the float32 schedule separates."""
    blitz = BlitzScheduleConfig(sigma_data=16.0, s_max=160.0, s_min=1e-6, final="keep")
    bf16 = blitz.build(num_steps=399, dtype=torch.bfloat16)
    ref = blitz.build(num_steps=399, dtype=torch.float32)
    assert bf16.dtype == torch.bfloat16
    assert torch.isfinite(bf16).all()
    # 400 distinct float32 levels stay distinct after the cast: no two
    # adjacent levels collapse to the same bfloat16 value.
    assert (bf16[1:] != bf16[:-1]).all()
    torch.testing.assert_close(bf16, ref.to(torch.bfloat16), rtol=2e-2, atol=0.0)


def test_blitz_integrator_config_keeps_the_checkpoint_churn_dialect():
    """The Blitz integrator config only replaces the state update; its churn
    and noise fields match the checkpoint dialect's defaults exactly."""
    blitz = BlitzEDMIntegratorConfig()
    karras = EDMIntegratorConfig()
    assert isinstance(blitz, EDMIntegratorConfig)
    assert (blitz.gamma0, blitz.gamma_min, blitz.noise_scale, blitz.step_scale) == (
        karras.gamma0,
        karras.gamma_min,
        karras.noise_scale,
        karras.step_scale,
    )
