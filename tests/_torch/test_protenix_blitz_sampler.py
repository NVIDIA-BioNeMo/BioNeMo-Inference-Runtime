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
exponential update) and its Protenix wiring."""

from __future__ import annotations

import pytest
import torch
from pydantic import ValidationError

from bionemo_ir._torch.modules.protenix.diffusion import ProtenixDiffusionSampler
from bionemo_ir._torch.sampling import (
    AF3EDMIntegrator,
    BlitzEDMIntegrator,
    BlitzEDMIntegratorConfig,
    BlitzScheduleConfig,
    EDMIntegratorConfig,
    EDMScheduleConfig,
)
from bionemo_ir.models.protenix.config import EDMSamplingConfig


class _StubDiffusionModule(torch.nn.Module):
    """The attributes ``ProtenixDiffusionSampler`` touches at construction."""

    class _Config:
        graph_optimization_config = None

    def __init__(self):
        super().__init__()
        self.config = self._Config()
        self.sigma_data = 16.0


def test_protenix_default_sampler_schedule_is_blitz_at_25_steps():
    """The Protenix config defaults to the Blitz discretisation at 25 steps;
    the checkpoint's Karras/Euler path stays available as an explicit choice."""
    default = EDMSamplingConfig()
    assert default.sampler_schedule == "blitz"
    assert default.n_step == 25
    assert EDMSamplingConfig(sampler_schedule="karras").sampler_schedule == "karras"
    with pytest.raises(ValidationError):
        EDMSamplingConfig(sampler_schedule="nope")


def _sampler(sampler_schedule: str) -> ProtenixDiffusionSampler:
    return ProtenixDiffusionSampler(_StubDiffusionModule(), sampler_schedule=sampler_schedule)


def test_sampler_selects_the_schedule_its_setting_names():
    """``noise_schedule`` builds the geometric schedule under ``blitz`` and the
    Karras schedule under ``karras`` - same endpoints, different spacing."""
    blitz = _sampler("blitz").noise_schedule(n_step=25)
    karras = _sampler("karras").noise_schedule(n_step=25)
    assert blitz.shape == karras.shape == (26,)
    torch.testing.assert_close(blitz[0], karras[0], rtol=1e-6, atol=0.0)
    assert blitz[-1] == 0 and karras[-1] == 0
    # Blitz: constant log-ratio spacing. Karras (rho = 7): not constant.
    blitz_ratios = (blitz[1:-1] / blitz[:-2]).log()
    torch.testing.assert_close(blitz_ratios, blitz_ratios[0].expand_as(blitz_ratios), rtol=1e-5, atol=1e-7)
    karras_ratios = (karras[1:-1] / karras[:-2]).log()
    assert (karras_ratios - karras_ratios[0]).abs().max() > 1e-3
    # The blitz schedule matches the Blitz config's build with Protenix's
    # ``final="zero"`` terminal policy.
    expected = BlitzScheduleConfig(sigma_data=16.0, s_max=160.0, s_min=4e-4, final="zero").build(
        num_steps=25, dtype=blitz.dtype
    )
    torch.testing.assert_close(blitz, expected, rtol=1e-6, atol=1e-8)


def test_sampler_selects_the_integrator_its_setting_names():
    """The sampler's integrator pairs the Blitz exponential update with
    ``BlitzEDMIntegratorConfig`` and the checkpoint's Euler update with
    ``EDMIntegratorConfig``; both keep Protenix's churn dialect."""
    blitz = _sampler("blitz").integrator
    karras = _sampler("karras").integrator
    assert isinstance(blitz, BlitzEDMIntegrator) and isinstance(blitz.config, BlitzEDMIntegratorConfig)
    assert isinstance(karras, AF3EDMIntegrator) and isinstance(karras.config, EDMIntegratorConfig)
    assert not isinstance(karras, BlitzEDMIntegrator)
    assert (blitz.config.gamma0, blitz.config.gamma_min, blitz.config.noise_scale, blitz.config.step_scale) == (
        karras.config.gamma0,
        karras.config.gamma_min,
        karras.config.noise_scale,
        karras.config.step_scale,
    )
    # One completed step shows each integrator's own update. float32 sigma
    # tensors round like the production device path (rtol 1e-5).
    x = torch.randn(4, 3, 5, dtype=torch.float64)
    d = torch.randn(4, 3, 5, dtype=torch.float64)
    r = 1.0 / 2.0
    torch.testing.assert_close(
        blitz.complete_step(_step(x, d, 2.0, 1.0)),
        r**1.5 * x + (1 - r**1.5) * d,
        rtol=1e-5,
        atol=1e-7,
    )
    torch.testing.assert_close(
        karras.complete_step(_step(x, d, 2.0, 1.0)),
        x + 1.5 * (1.0 - 2.0) * (x - d) / 2.0,
        rtol=1e-5,
        atol=1e-7,
    )


def _step(x: torch.Tensor, d: torch.Tensor, sigma_hat: float, sigma_next: float):
    from bionemo_ir._torch.sampling.edm import EDMDenoiseStep

    return EDMDenoiseStep(
        step_index=0,
        state=x,
        sigma_last=torch.tensor(sigma_hat),
        sigma_next=torch.tensor(sigma_next),
        sigma_hat=torch.tensor(sigma_hat),
        noisy_state=x,
        denoised_state=d,
    )


def test_sampler_rejects_unknown_schedule():
    with pytest.raises(ValueError, match="sampler_schedule"):
        ProtenixDiffusionSampler(_StubDiffusionModule(), sampler_schedule="nope")


def test_karras_schedule_is_unchanged_by_the_field():
    """The default path builds exactly the schedule the checkpoint always used."""
    sampler = _sampler("karras")
    expected = EDMScheduleConfig(sigma_data=16.0, s_max=160.0, s_min=4e-4, rho=7.0, final="zero").build(
        num_steps=25, dtype=torch.float32
    )
    torch.testing.assert_close(sampler.noise_schedule(n_step=25), expected, rtol=1e-6, atol=1e-8)
