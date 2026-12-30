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
"""Tests for the Blitz sampler wiring shared by the Boltz models, exercised
through Boltz-1's opt-in configuration."""

from __future__ import annotations

import pytest
import torch
from pydantic import ValidationError

from bionemo_ir._torch.modules.boltz import structure as boltz_structure
from bionemo_ir._torch.sampling import (
    BlitzEDMIntegratorConfig,
    DenoiseHookPipeline,
    EDMIntegratorConfig,
)
from bionemo_ir.models.boltz1.config import AtomDiffusionConfig


def test_boltz1_default_sampler_schedule_is_blitz_at_25_steps():
    """Boltz-1 defaults to the Blitz discretisation at 25 steps; the
    checkpoint's Karras/Euler path stays available as an explicit choice."""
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
    sampler.rho = 8
    return sampler


def test_sampler_selects_the_schedule_its_setting_names():
    """``sample_schedule`` builds the geometric schedule under ``blitz`` and
    the Karras schedule under ``karras`` - same endpoints, different spacing."""
    blitz = _bare_sampler("blitz").sample_schedule(num_sampling_steps=25)
    karras = _bare_sampler("karras").sample_schedule(num_sampling_steps=25)
    assert blitz.shape == karras.shape == (26,)
    torch.testing.assert_close(blitz[0], karras[0], rtol=1e-6, atol=0.0)
    assert blitz[-1] == 0 and karras[-1] == 0
    # Blitz: constant log-ratio spacing. Karras (rho = 8): not constant.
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
