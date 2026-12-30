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
"""Tests for the opt-in Blitz diffusion sampler (geometric schedule +
exponential update) and its Boltz-2 wiring."""

from __future__ import annotations

import pytest
import torch
from pydantic import ValidationError

from bionemo_ir._torch.modules.boltz import structure as boltz_structure
from bionemo_ir._torch.sampling import (
    BlitzEDMIntegratorConfig,
    BlitzScheduleConfig,
    DenoiseHookPipeline,
    EDMIntegratorConfig,
    EDMScheduleConfig,
    create_edm_schedule,
    create_geometric_schedule,
    edm_exponential_update,
)
from bionemo_ir.models.boltz2.config import AtomDiffusionConfig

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


def test_boltz2_default_sampler_schedule_is_blitz_at_25_steps():
    """The Boltz-2 config defaults to the Blitz discretisation at 25 steps;
    the checkpoint's Karras/Euler path stays available as an explicit choice."""
    default = AtomDiffusionConfig()
    assert default.sampler_schedule == "blitz"
    assert default.num_sampling_steps == 25
    assert AtomDiffusionConfig(sampler_schedule="karras").sampler_schedule == "karras"
    with pytest.raises(ValidationError):
        AtomDiffusionConfig(sampler_schedule="nope")


def _bare_sampler(sampler_schedule: str):
    """A BoltzDiffusionSampler with only the attributes ``sample_schedule`` reads."""
    sampler = boltz_structure.BoltzDiffusionSampler.__new__(boltz_structure.BoltzDiffusionSampler)
    sampler.sampler_schedule = sampler_schedule
    sampler.sigma_data = 1.0
    sampler.sigma_max = 2.0
    sampler.sigma_min = 4e-4
    sampler.rho = 7.0
    return sampler


def test_sampler_selects_the_schedule_its_setting_names():
    """``sample_schedule`` builds the geometric schedule under ``blitz`` and
    the Karras schedule under ``karras`` - same endpoints, different spacing."""
    blitz = _bare_sampler("blitz").sample_schedule(num_sampling_steps=25)
    karras = _bare_sampler("karras").sample_schedule(num_sampling_steps=25)
    assert blitz.shape == karras.shape == (26,)
    torch.testing.assert_close(blitz[0], karras[0], rtol=1e-6, atol=0.0)
    assert blitz[-1] == 0 and karras[-1] == 0
    # Blitz: constant log-ratio spacing. Karras (rho = 7): not constant.
    blitz_ratios = (blitz[1:-1] / blitz[:-2]).log()
    torch.testing.assert_close(blitz_ratios, blitz_ratios[0].expand_as(blitz_ratios), rtol=1e-5, atol=1e-7)
    karras_ratios = (karras[1:-1] / karras[:-2]).log()
    assert (karras_ratios - karras_ratios[0]).abs().max() > 1e-3


def test_integrator_applies_the_update_its_config_names():
    """``BoltzEDMIntegrator._state_update`` dispatches by integrator config
    class: the Blitz exponential form under BlitzEDMIntegratorConfig, the
    checkpoint's Euler otherwise."""
    torch.manual_seed(0)
    x = torch.randn(4, 3, 5, dtype=torch.float64)
    d = torch.randn(4, 3, 5, dtype=torch.float64)
    pipeline = DenoiseHookPipeline((), ())
    blitz = boltz_structure.BoltzEDMIntegrator(BlitzEDMIntegratorConfig(step_scale=1.5), hook_pipeline=pipeline)
    r = 1.0 / 2.0
    torch.testing.assert_close(
        blitz._state_update(x, d, 2.0, 1.0),
        r**1.5 * x + (1 - r**1.5) * d,
        rtol=1e-12,
        atol=1e-12,
    )
    karras = boltz_structure.BoltzEDMIntegrator(EDMIntegratorConfig(step_scale=1.5), hook_pipeline=pipeline)
    torch.testing.assert_close(
        karras._state_update(x, d, 2.0, 1.0),
        x + 1.5 * (1.0 - 2.0) * (x - d) / 2.0,
        rtol=1e-12,
        atol=1e-12,
    )


def test_boltz1_config_has_no_sampler_schedule_field():
    """Boltz-1's config has no ``sampler_schedule`` field, so its sampler
    keeps the checkpoint's Karras/Euler path via the getattr fallback."""
    from bionemo_ir.models.boltz1.config import AtomDiffusionConfig as Boltz1AtomDiffusionConfig

    assert "sampler_schedule" not in Boltz1AtomDiffusionConfig.model_fields
