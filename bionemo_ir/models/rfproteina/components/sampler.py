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
"""This model's sampler settings: the schedules, noise rates and recycle depths a run integrates with.

These values belong to this model, not to the design task. The model integrates two modalities, the backbone
(``bb_ca``) and the per-token latents (``local_latents``), each with its own time grid, noise rate and step
settings, and its trunk runs a configurable number of passes per step. The defaults are the released inference
settings. A partial run keeps the full plan and starts at a later step, so each modality starts at the time its
own grid holds at that step. The design task reads this through the model's factory and never names a modality.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import torch
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from bionemo_ir.models.rfproteina.config import RFProteinaModalitySimulationConfig, RFProteinaSimulationConfig

MODALITIES = ("bb_ca", "local_latents")

#: Recycle bands ``(steps, depth)`` of the released presets, by ``budget/shape`` name.
RECYCLE_PRESETS: dict[str, tuple[tuple[int, int], ...]] = {
    "low/flat": ((60, 2),),
    "low/front_loaded": ((10, 4), (10, 3), (10, 2), (30, 1)),
    "low/midpeak": ((10, 1), (5, 2), (5, 3), (10, 4), (5, 3), (5, 2), (20, 1)),
    "medium/flat": ((60, 3),),
    "medium/front_loaded": ((5, 6), (10, 5), (5, 4), (10, 3), (20, 2), (10, 1)),
    "medium/midpeak": ((5, 1), (5, 2), (5, 2), (5, 4), (10, 5), (5, 4), (5, 2), (5, 2), (15, 1)),
    "high/flat": ((60, 5),),
    "high/front_loaded": ((10, 9), (10, 8), (10, 5), (20, 3), (10, 2)),
    "high/midpeak": ((5, 1), (5, 2), (5, 3), (5, 5), (10, 6), (5, 5), (5, 3), (5, 2), (15, 1)),
}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ScheduleSpec(_Strict):
    """Time grid of one modality.

    Attributes:
        mode: ``uniform``, ``power`` (``t ** p``) or ``log``.
        p: Exponent or decade count of the mode.
        tail_steps: Final intervals sampled at ``tail_step_multiplier`` times the density; zero for none.
        tail_step_multiplier: Density factor of the tail, an integer of at least 2 when ``tail_steps`` is set.
    """

    mode: Literal["uniform", "power", "log"]
    p: float | None = None
    tail_steps: int = Field(default=0, ge=0)
    tail_step_multiplier: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def _check(self) -> ScheduleSpec:
        if self.mode != "uniform" and self.p is None:
            raise ValueError(f"the {self.mode} schedule needs p")
        # Both grids divide by p, the power one as the exponent 1 / p of its first point.
        if self.mode in ("log", "power") and self.p is not None and (not math.isfinite(self.p) or self.p <= 0):
            raise ValueError(f"the {self.mode} schedule needs finite p > 0, got {self.p}")
        if self.tail_steps and self.tail_step_multiplier < 2:
            raise ValueError("tail_step_multiplier must be an integer >= 2 when tail_steps is set")
        return self


class NoiseRateSpec(_Strict):
    """Noise injection rate ``g(t)`` of one modality.

    Attributes:
        mode: ``ode`` (zero), ``1/t``, ``tan`` or ``1-t/t``.
        p: Sharpness of a logit-space reshaping; 1 leaves the rate as is.
        clamp_val: Upper clamp of the rate; none for no clamp.
    """

    mode: Literal["ode", "1/t", "tan", "1-t/t"]
    p: float = 1.0
    clamp_val: float | None = None


class StepSpec(_Strict):
    """Step settings of one modality that the numerical model integrates with.

    Attributes:
        sampling_mode: ``vf`` (plain flow matching), ``sc`` (score) or ``vf_tsr`` (temporal score rescaling).
        sc_scale_noise: Variance multiplier of the injected noise.
        t_lim_ode: Deterministic TSR above this time.
        t_lim_ode_below: Deterministic TSR below this time.
        center_every_step: Whether to center the sample at every step.
        tsr_k: How low the temperature goes (higher is lower); only for ``vf_tsr``.
        tsr_sigma: How fast it gets there (higher is faster); only for ``vf_tsr``.
    """

    sampling_mode: Literal["vf", "sc", "vf_tsr"] = "vf_tsr"
    sc_scale_noise: float = 1.0
    t_lim_ode: float = 0.95
    t_lim_ode_below: float = 0.02
    center_every_step: bool = False
    # A ratio of zero divides the noise rate by zero; a negative one inverts the temperature it targets.
    tsr_k: float = Field(default=1.0, gt=0)
    tsr_sigma: float = 1.0


class ModalitySampler(_Strict):
    """Grid, noise rate and step settings of one modality."""

    schedule: ScheduleSpec
    gt: NoiseRateSpec
    step: StepSpec


def _backbone_sampler() -> ModalitySampler:
    return ModalitySampler(
        schedule=ScheduleSpec(mode="log", p=2.0, tail_steps=10, tail_step_multiplier=2),
        gt=NoiseRateSpec(mode="1/t"),
        step=StepSpec(tsr_k=16.0, tsr_sigma=3.0),
    )


def _latent_sampler() -> ModalitySampler:
    return ModalitySampler(
        schedule=ScheduleSpec(mode="power", p=2.0, tail_steps=10, tail_step_multiplier=2),
        gt=NoiseRateSpec(mode="tan"),
        step=StepSpec(tsr_k=4.0, tsr_sigma=12.0),
    )


class SamplerSpec(_Strict):
    """The released inference sampler: step count, both modalities, and the recycle schedule.

    Attributes:
        nsteps: Integration steps of a full run.
        bb_ca: Backbone settings.
        local_latents: Latent settings.
        recycle: A preset name from :data:`RECYCLE_PRESETS`, or explicit ``(steps, depth)`` bands whose steps add
            up to ``nsteps``. Depth ``d`` runs ``d`` trunk passes at each step of its band.
        condition_decoder_on_sequence_prediction: Let the decoder see the sequence the trunk predicted.
        inverse_folding: Keep the input backbone fixed via resampled forward marginals while designing sequence
            and sidechains.
    """

    nsteps: int = Field(default=60, ge=1)
    bb_ca: ModalitySampler = Field(default_factory=_backbone_sampler)
    local_latents: ModalitySampler = Field(default_factory=_latent_sampler)
    recycle: str | tuple[tuple[int, int], ...] = "medium/front_loaded"
    condition_decoder_on_sequence_prediction: bool = True
    inverse_folding: bool = Field(
        default=False,
        description="Keep the input backbone fixed via resampled forward marginals while designing sequence and sidechains.",
    )

    @field_validator("recycle")
    @classmethod
    def _check_recycle(cls, value: str | tuple[tuple[int, int], ...]) -> str | tuple[tuple[int, int], ...]:
        if isinstance(value, str):
            if value not in RECYCLE_PRESETS:
                raise ValueError(f"unknown recycle preset {value!r}; known: {sorted(RECYCLE_PRESETS)}")
            return value
        if any(width < 1 or depth < 0 for width, depth in value):
            raise ValueError("recycle bands need steps >= 1 and depth >= 0")
        return value

    @model_validator(mode="after")
    def _bands_cover_the_steps(self) -> SamplerSpec:
        bands = RECYCLE_PRESETS[self.recycle] if isinstance(self.recycle, str) else self.recycle
        if sum(width for width, _ in bands) != self.nsteps:
            raise ValueError(f"recycle bands cover {sum(w for w, _ in bands)} steps, expected nsteps={self.nsteps}")
        return self

    def modality(self, name: str) -> ModalitySampler:
        """Return the settings of ``bb_ca`` or ``local_latents``."""
        if name not in MODALITIES:
            raise KeyError(f"unknown modality {name!r}; known: {MODALITIES}")
        return getattr(self, name)


@dataclass(frozen=True)
class Schedule:
    """The time grids and noise rates of a run, one pair per modality.

    Attributes:
        times: ``[nsteps + 1]`` increasing times from near 0 to 1.
        noise_rate: ``[nsteps]`` noise rate at the start of each step.
    """

    times: dict[str, torch.Tensor]
    noise_rate: dict[str, torch.Tensor]

    @property
    def nsteps(self) -> int:
        """Return the number of steps."""
        return int(self.noise_rate[MODALITIES[0]].shape[0])


def tsr_ratio(t: torch.Tensor, k: float, sigma: float) -> torch.Tensor:
    """Return the temporal score-rescaling ratio at times ``t``."""
    snr = t**2 / (1 - t) ** 2
    return (snr * sigma**2 + 1) / (snr * sigma**2 / k + 1)


def _densified(grid: Callable[[int], torch.Tensor], nsteps: int, tail_steps: int, multiplier: int) -> torch.Tensor:
    """Sample the final ``tail_steps`` intervals at ``multiplier`` times the density, keeping ``nsteps`` intervals."""
    base_steps = nsteps - (multiplier - 1) * tail_steps
    if base_steps < tail_steps:
        raise ValueError("nsteps must be at least tail_steps * tail_step_multiplier")
    fine_steps = base_steps * multiplier
    tail_start = (base_steps - tail_steps) * multiplier
    indices = [*range(0, tail_start, multiplier), *range(tail_start, fine_steps + 1)]
    return grid(fine_steps)[torch.tensor(indices)]


def make_times(spec: ScheduleSpec, nsteps: int, *, tsr_safe: bool) -> torch.Tensor:
    """Return the ``[nsteps + 1]`` time grid of one modality.

    Args:
        spec: Grid settings.
        nsteps: Number of intervals.
        tsr_safe: Start at 1e-3 instead of 0, so a TSR ratio never evaluates at zero.
    """
    if nsteps < 1:
        raise ValueError(f"nsteps must be >= 1, got {nsteps}")
    eps = 1e-3 if tsr_safe else 1e-5

    def grid(steps: int) -> torch.Tensor:
        p = spec.p
        if spec.mode == "uniform":
            return torch.linspace(eps if tsr_safe else 0, 1, steps + 1)
        if spec.mode == "power":
            if tsr_safe:
                return torch.linspace(eps ** (1 / p), 1, steps + 1) ** p
            return torch.linspace(0, 1, steps + 1) ** p
        if tsr_safe:
            t = 1.0 - torch.logspace(-p, eps, steps + 1).flip(0)
            t = t - (torch.min(t) - eps)
        else:
            t = 1.0 - torch.logspace(-p, 0, steps + 1).flip(0)
            t = t - torch.min(t)
        t_max = torch.max(t)
        if not torch.isfinite(t_max) or t_max <= 0 or torch.any(t[:-1] >= t_max):
            raise ValueError(
                f"log schedule collapsed in float32 for p={p}, steps={steps}; "
                "every step time before the endpoint must stay strictly below the final value"
            )
        return t / t_max

    times = _densified(grid, nsteps, spec.tail_steps, spec.tail_step_multiplier) if spec.tail_steps else grid(nsteps)
    step_times = times[:-1]
    if not torch.all(torch.isfinite(times)) or torch.any(step_times >= 1.0):
        raise ValueError(
            f"{spec.mode} schedule (p={spec.p}, nsteps={nsteps}) produced non-finite or unit step times in float32"
        )
    if tsr_safe and torch.any(step_times <= 0.0):
        raise ValueError(
            f"{spec.mode} schedule (p={spec.p}, nsteps={nsteps}) underflowed to non-positive step times under tsr_safe"
        )
    return times


def make_noise_rate(times: torch.Tensor, spec: NoiseRateSpec) -> torch.Tensor:
    """Return ``g(t)`` at the start of each step, ``times`` being the ``[nsteps]`` grid without its last point."""
    if spec.mode == "ode":
        return torch.zeros_like(times)
    t = torch.clamp(times, 0, 1 - 1e-5)
    eps = 1e-2
    if spec.mode == "1-t/t":
        rate = (1.0 - t) / (t + eps)
    elif spec.mode == "tan":
        rate = (torch.pi / 2.0) * torch.sin((1.0 - t) * torch.pi / 2.0) / (torch.cos((1.0 - t) * torch.pi / 2.0) + eps)
    else:
        rate = 1.0 / (t + eps)
    if spec.p != 1.0:
        log_rate = torch.log(rate)
        mean = torch.mean(log_rate)
        normalized = torch.nn.functional.sigmoid(log_rate - mean) ** spec.p
        rate = torch.exp(torch.logit(normalized, eps=1e-6) + mean)
    return torch.clamp(rate, 0, spec.clamp_val)


def build_schedule(sampler: SamplerSpec, nsteps: int | None = None) -> Schedule:
    """Return the schedule of a run of ``nsteps`` steps (``sampler.nsteps`` by default).

    The noise rate of a ``vf_tsr`` modality is divided by the square of the TSR ratio, which keeps the Langevin
    drift and the noise at the temperature the update targets.
    """
    steps = sampler.nsteps if nsteps is None else nsteps
    times: dict[str, torch.Tensor] = {}
    noise: dict[str, torch.Tensor] = {}
    for name in MODALITIES:
        modality = sampler.modality(name)
        tsr = modality.step.sampling_mode == "vf_tsr"
        grid = make_times(modality.schedule, steps, tsr_safe=tsr)
        rate = make_noise_rate(grid[:-1], modality.gt)
        if tsr:
            rate = rate / tsr_ratio(grid[:-1], modality.step.tsr_k, modality.step.tsr_sigma) ** 2
        times[name], noise[name] = grid, rate
    return Schedule(times=times, noise_rate=noise)


def recycle_depths(sampler: SamplerSpec, nsteps: int | None = None) -> tuple[int, ...]:
    """Return the trunk passes of every step of a full run.

    Raises:
        ValueError: ``nsteps`` differs from the step count the bands cover.
    """
    bands = RECYCLE_PRESETS[sampler.recycle] if isinstance(sampler.recycle, str) else sampler.recycle
    depths = tuple(depth for width, depth in bands for _ in range(width))
    if nsteps is not None and len(depths) != nsteps:
        raise ValueError(f"the recycle schedule covers {len(depths)} steps, expected {nsteps}")
    return depths


def partial_start_step(nsteps: int, fraction_steps: float) -> int:
    """Return the step at which a partial run starts, so that ``round(fraction_steps * nsteps)`` steps remain.

    Args:
        nsteps: Steps of the full run.
        fraction_steps: Fraction of the steps to run, in ``(0, 1]``.

    Raises:
        ValueError: The fraction is outside ``(0, 1]`` or leaves no step to run.
    """
    if not 0.0 < fraction_steps <= 1.0:
        raise ValueError(f"fraction_steps must be in (0, 1], got {fraction_steps}")
    remaining = round(fraction_steps * nsteps)
    if remaining < 1:
        raise ValueError(f"fraction_steps={fraction_steps} with nsteps={nsteps} rounds to zero denoising steps")
    return nsteps - remaining


def start_times(schedule: Schedule, step: int) -> dict[str, float]:
    """Return each modality's time at ``step``, where a partial run starts.

    Raises:
        ValueError: ``step`` is outside the plan, or a time reaches 1, where the score conversion is undefined.
    """
    if not 0 <= step < schedule.nsteps:
        raise ValueError(f"start step must be in [0, {schedule.nsteps}), got {step}")
    result = {name: float(schedule.times[name][step]) for name in MODALITIES}
    reached = {name: t for name, t in result.items() if t >= 1.0}
    if reached:
        raise ValueError(f"a partial start time must be below 1 (the clean state), got {reached}")
    return result


def simulation_config_from_sampler(
    sampler: SamplerSpec,
    reference_by_mode: Mapping[str, Mapping[str, Any]] | None = None,
) -> RFProteinaSimulationConfig:
    """Build :class:`RFProteinaSimulationConfig` from a :class:`SamplerSpec` and reference settings."""
    modalities: dict[str, RFProteinaModalitySimulationConfig] = {}
    ref_map = reference_by_mode or {}
    for mode in MODALITIES:
        step_spec = sampler.modality(mode).step
        step_dict = {
            "sampling_mode": step_spec.sampling_mode,
            "sc_scale_noise": step_spec.sc_scale_noise,
            "t_lim_ode": step_spec.t_lim_ode,
            "t_lim_ode_below": step_spec.t_lim_ode_below,
            "center_every_step": step_spec.center_every_step,
            "tsr_k": step_spec.tsr_k,
            "tsr_sigma": step_spec.tsr_sigma,
            "tsr_scaled_score_drift": step_spec.sampling_mode == "vf_tsr",
        }
        if mode in ref_map:
            raw_ref = ref_map[mode]
            ref_dict = {
                key: raw_ref[key]
                for key in (
                    "zero_com_noise",
                    "stochastic_centering_mode",
                    "stochastic_centering_scale",
                    "stochastic_centering_scope",
                    "stochastic_centering_group_keys",
                )
                if key in raw_ref
            }
        elif mode == "bb_ca":
            ref_dict = {
                "zero_com_noise": True,
                "stochastic_centering_mode": "x_0",
                "stochastic_centering_scale": 0.2,
                "stochastic_centering_scope": "per_group",
                "stochastic_centering_group_keys": ("molecule_iid",),
            }
        else:
            ref_dict = {"zero_com_noise": False, "stochastic_centering_mode": "none"}
        modalities[mode] = RFProteinaModalitySimulationConfig(step=step_dict, reference=ref_dict)
    return RFProteinaSimulationConfig(**modalities)
