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
exponential update) and its OpenFold3 wiring."""

from __future__ import annotations

import pytest
import torch
from pydantic import ValidationError

from bionemo_ir._torch.modules.openfold3.diffusion_module import OpenFold3DiffusionSampler as OF3DiffusionSampler
from bionemo_ir._torch.sampling import (
    AF3EDMIntegrator,
    BlitzEDMIntegrator,
    BlitzEDMIntegratorConfig,
    BlitzScheduleConfig,
    EDMIntegratorConfig,
    EDMScheduleConfig,
)
from bionemo_ir.models.openfold3.config import EDMSamplingConfig


def test_openfold3_default_sampler_schedule_is_blitz():
    """The OpenFold3 config defaults to the Blitz discretisation; the
    checkpoint's Karras/Euler path stays available as an explicit choice."""
    default = EDMSamplingConfig()
    assert default.sampler_schedule == "blitz"
    assert EDMSamplingConfig(sampler_schedule="karras").sampler_schedule == "karras"
    with pytest.raises(ValidationError):
        EDMSamplingConfig(sampler_schedule="nope")


class _StubDiffusionModule(torch.nn.Module):
    """The attributes the OF3 sampler wrapper touches at construction."""

    class _Config:
        graph_optimization_config = None

    def __init__(self):
        super().__init__()
        self.config = self._Config()


def _sampler(sampler_schedule: str) -> OF3DiffusionSampler:
    return OF3DiffusionSampler(config=EDMSamplingConfig(sampler_schedule=sampler_schedule), diffusion_module=_StubDiffusionModule())  # fmt: skip


def test_sampler_selects_the_integrator_its_setting_names():
    """The sampler's integrator pairs the Blitz exponential update with
    ``BlitzEDMIntegratorConfig`` and the checkpoint's Euler update with
    ``EDMIntegratorConfig``; both keep the checkpoint's churn dialect."""
    blitz = _sampler("blitz")
    karras = _sampler("karras")
    assert isinstance(blitz.integrator, BlitzEDMIntegrator)
    assert isinstance(blitz.integrator.config, BlitzEDMIntegratorConfig)
    assert isinstance(karras.integrator, AF3EDMIntegrator)
    assert isinstance(karras.integrator.config, EDMIntegratorConfig)
    assert not isinstance(karras.integrator, BlitzEDMIntegrator)
    assert (blitz.integrator.config.gamma0, blitz.integrator.config.gamma_min) == (
        karras.integrator.config.gamma0,
        karras.integrator.config.gamma_min,
    )
    # One completed step shows each integrator's own update. float32 sigma
    # tensors round like the production device path (rtol 1e-5).
    x = torch.randn(4, 3, 5, dtype=torch.float64)
    d = torch.randn(4, 3, 5, dtype=torch.float64)
    r = 1.0 / 2.0
    torch.testing.assert_close(
        blitz.integrator.complete_step(_step(x, d, 2.0, 1.0)),
        r**1.5 * x + (1 - r**1.5) * d,
        rtol=1e-5,
        atol=1e-7,
    )
    torch.testing.assert_close(
        karras.integrator.complete_step(_step(x, d, 2.0, 1.0)),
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
    config = EDMSamplingConfig.model_construct(sampler_schedule="nope")
    with pytest.raises(ValueError, match="sampler_schedule"):
        OF3DiffusionSampler(config=config, diffusion_module=_StubDiffusionModule())


def test_blitz_schedule_matches_the_openfold3_endpoints():
    """The Blitz config with OpenFold3's ``final="keep"`` policy builds the
    geometric schedule over the checkpoint's own noise endpoints."""
    blitz = BlitzScheduleConfig(sigma_data=16, s_max=160.0, s_min=0.0004, final="keep").build(num_steps=200)
    karras = EDMScheduleConfig(sigma_data=16, s_max=160.0, s_min=0.0004, rho=7, final="keep").build(num_steps=200)
    assert blitz.shape == karras.shape == (201,)
    # float32 endpoints: the Karras interpolation rounds off the exact
    # ``sigma_data * s_min`` product the geometric progression hits.
    torch.testing.assert_close(blitz[0], karras[0], rtol=1e-5, atol=0.0)
    torch.testing.assert_close(blitz[-1], karras[-1], rtol=1e-5, atol=0.0)
    blitz_ratios = (blitz[1:] / blitz[:-1]).log()
    torch.testing.assert_close(blitz_ratios, blitz_ratios[0].expand_as(blitz_ratios), rtol=1e-5, atol=1e-7)
