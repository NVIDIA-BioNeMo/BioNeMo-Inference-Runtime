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
    # How the TSR update drives its Langevin term. The released inference default drives it with the TSR-scaled
    # score, which divides the noise rate by the TSR ratio twice. A sampler that sets this off divides it once,
    # and may inject noise matched to the ratio-scaled score (``tsr_matched_noise``) or scale the score itself.
    tsr_scaled_score_drift: bool = True
    tsr_matched_noise: bool = False
    score_scale: float = 1.0

    @model_validator(mode="after")
    def _noise_laws_exclude_each_other(self) -> StepSpec:
        if self.tsr_scaled_score_drift and self.tsr_matched_noise:
            raise ValueError("tsr_matched_noise needs tsr_scaled_score_drift=False: the two noise laws are exclusive")
        return self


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


class PartialStartSpec(_Strict):
    """Explicit start times of a partial run, instead of a point on the full plan.

    The run integrates ``nsteps`` steps over ``[t, 1]`` of each modality, on a schedule laid out for that range,
    so a start time need not be a grid point of the full plan. Give both times, or one with ``couple`` to read the
    other modality at the same step of a dense reference schedule.

    Attributes:
        t_backbone: Start time of the backbone.
        t_latent: Start time of the per-token latents.
        couple: Derive the modality whose time is not given from the one that is.
    """

    t_backbone: float | None = Field(default=None, gt=0.0, lt=1.0)
    t_latent: float | None = Field(default=None, gt=0.0, lt=1.0)
    couple: bool = False

    @model_validator(mode="after")
    def _check(self) -> PartialStartSpec:
        given = (self.t_backbone is not None) + (self.t_latent is not None)
        if given == 0:
            raise ValueError("give t_backbone, t_latent or both")
        if given == 2 and self.couple:
            raise ValueError("couple derives the missing start time; give only one of t_backbone and t_latent")
        if given == 1 and not self.couple:
            raise ValueError("one start time needs couple=True to derive the other; otherwise give both")
        return self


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
        partial: Explicit start times of a partial run. The plan is then the ``nsteps`` steps from those times to
            the clean state, and a partial program starts at its first step (``t=0``).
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
    partial: PartialStartSpec | None = Field(
        default=None, description="Explicit start times of a partial run; the plan then covers [t, 1] per modality."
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
    def _partial_excludes_inverse_folding(self) -> SamplerSpec:
        if self.partial is not None and self.inverse_folding:
            raise ValueError("inverse_folding starts from full noise, so it cannot take explicit partial start times")
        return self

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
        corruption_times: The times a partial run corrupts its input to, when they are explicit start times. The
            grid of such a run starts at the first point of a schedule expanded to fit them, which lies near the start
            time and not on it, and the input is corrupted to the start time itself.
    """

    times: dict[str, torch.Tensor]
    noise_rate: dict[str, torch.Tensor]
    corruption_times: dict[str, float] | None = None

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


def make_times(spec: ScheduleSpec, nsteps: int, *, tsr_safe: bool, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return the ``[nsteps + 1]`` time grid of one modality.

    Args:
        spec: Grid settings.
        nsteps: Number of intervals.
        tsr_safe: Start at 1e-3 instead of 0, so a TSR ratio never evaluates at zero.
        dtype: Precision of the grid. Dense reference lookups use float64.
    """
    if nsteps < 1:
        raise ValueError(f"nsteps must be >= 1, got {nsteps}")
    eps = 1e-3 if tsr_safe else 1e-5

    def grid(steps: int) -> torch.Tensor:
        p = spec.p
        if spec.mode == "uniform":
            return torch.linspace(eps if tsr_safe else 0, 1, steps + 1, dtype=dtype)
        if spec.mode == "power":
            if tsr_safe:
                return torch.linspace(eps ** (1 / p), 1, steps + 1, dtype=dtype) ** p
            return torch.linspace(0, 1, steps + 1, dtype=dtype) ** p
        if tsr_safe:
            t = 1.0 - torch.logspace(-p, eps, steps + 1, dtype=dtype).flip(0)
            t = t - (torch.min(t) - eps)
        else:
            t = 1.0 - torch.logspace(-p, 0, steps + 1, dtype=dtype).flip(0)
            t = t - torch.min(t)
        t_max = torch.max(t)
        if not torch.isfinite(t_max) or t_max <= 0 or torch.any(t[:-1] >= t_max):
            raise ValueError(
                f"log schedule collapsed in {dtype} for p={p}, steps={steps}; "
                "every step time before the endpoint must stay strictly below the final value"
            )
        return t / t_max

    times = _densified(grid, nsteps, spec.tail_steps, spec.tail_step_multiplier) if spec.tail_steps else grid(nsteps)
    step_times = times[:-1]
    if not torch.all(torch.isfinite(times)) or torch.any(step_times >= 1.0):
        raise ValueError(
            f"{spec.mode} schedule (p={spec.p}, nsteps={nsteps}) produced non-finite or unit step times in {dtype}"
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


def _reference_grid(modality: ModalitySampler, steps: int) -> torch.Tensor:
    """Locate partial starts without rounding neighboring reference points to the endpoint."""
    return make_times(modality.schedule, steps, tsr_safe=modality.step.sampling_mode == "vf_tsr", dtype=torch.float64)


def _schedule_rates(modality: ModalitySampler, grid: torch.Tensor) -> torch.Tensor:
    rate = make_noise_rate(grid[:-1], modality.gt)
    if modality.step.sampling_mode == "vf_tsr":
        ratio = tsr_ratio(grid[:-1], modality.step.tsr_k, modality.step.tsr_sigma)
        rate = rate / (ratio**2 if modality.step.tsr_scaled_score_drift else ratio)
    return rate


def _modality_schedule(modality: ModalitySampler, steps: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return one modality's time grid and noise rate for a full run of ``steps`` steps."""
    grid = make_times(modality.schedule, steps, tsr_safe=modality.step.sampling_mode == "vf_tsr")
    return grid, _schedule_rates(modality, grid)


def _partial_modality_schedule(
    modality: ModalitySampler, start: float, steps: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the last ``steps`` intervals of a schedule laid out so that its tail starts at time ``start``.

    A dense reference grid says how much of the range lies above ``start``. The schedule is then expanded by the
    ratio that puts ``steps`` intervals over ``[start, 1]``, and its last ``steps`` intervals are kept, which also
    keeps the densified final intervals and the noise rates of the full schedule of that length. For a start
    inside the last reference interval, interpolate only the remaining fraction of that interval.
    """
    dense_steps = max(steps * 100, 1000)
    dense = _reference_grid(modality, dense_steps)
    if start > float(dense[-2]):
        # Interpolate the requested fraction of the last reference interval directly.
        # Expanding the whole schedule here can allocate millions of unused points.
        spec = modality.schedule

        def tail(count: int) -> torch.Tensor:
            return torch.linspace(start, 1.0, count + 1, dtype=torch.float64).float()

        grid = _densified(tail, steps, spec.tail_steps, spec.tail_step_multiplier) if spec.tail_steps else tail(steps)
        if not torch.all(grid[1:] > grid[:-1]):
            raise ValueError(f"partial schedule collapsed in float32 for start={start}, steps={steps}")
        return grid, _schedule_rates(modality, grid)
    above = dense >= start - 1e-6
    start_index = int(above.nonzero(as_tuple=True)[0][0]) if bool(above.any()) else dense_steps
    points_above = max(dense_steps - start_index, 1)
    grid, rate = _modality_schedule(modality, round(steps * dense_steps / points_above))
    return grid[-(steps + 1) :], rate[-steps:]


#: Steps of the dense reference schedule that couples one modality's start time to the other's.
_COUPLING_REFERENCE_STEPS = 10_000


def resolve_partial_times(sampler: SamplerSpec) -> dict[str, float]:
    """Return the start time of each modality for the explicit start times of ``sampler.partial``.

    With both times given they are used as they are. With one and ``couple``, the first step of a dense reference
    schedule at or above the given time is found on that modality, and every modality is read at that same step.

    Raises:
        ValueError: ``sampler`` has no explicit start times.
    """
    spec = sampler.partial
    if spec is None:
        raise ValueError("the sampler states no explicit partial start times")
    if spec.t_backbone is not None and spec.t_latent is not None:
        return {"bb_ca": spec.t_backbone, "local_latents": spec.t_latent}
    reference = {name: _reference_grid(sampler.modality(name), _COUPLING_REFERENCE_STEPS) for name in MODALITIES}
    name, value = ("bb_ca", spec.t_backbone) if spec.t_backbone is not None else ("local_latents", spec.t_latent)
    above = reference[name] >= value - 1e-6
    index = int(above.nonzero(as_tuple=True)[0][0]) if bool(above.any()) else _COUPLING_REFERENCE_STEPS
    times = {mode: float(grid[index]) for mode, grid in reference.items()}
    if value < 1.0 and any(time >= 1.0 for time in times.values()):
        # The dense grid ends at the clean state. A time short of it must not snap there, so the given modality keeps
        # its own time and the other reads the last interior step.
        last = min(index, _COUPLING_REFERENCE_STEPS - 1)
        times = {mode: float(grid[last]) for mode, grid in reference.items()}
        times[name] = value
    return times


def build_schedule(sampler: SamplerSpec, nsteps: int | None = None) -> Schedule:
    """Return the schedule of a run of ``nsteps`` steps (``sampler.nsteps`` by default).

    The noise rate of a ``vf_tsr`` modality is divided by the square of the TSR ratio, which keeps the Langevin
    drift and the noise at the temperature the update targets. A sampler with explicit partial start times lays each
    modality's grid out over ``[t, 1]`` instead of ``[0, 1]``.
    """
    steps = sampler.nsteps if nsteps is None else nsteps
    starts = None if sampler.partial is None else resolve_partial_times(sampler)
    times: dict[str, torch.Tensor] = {}
    noise: dict[str, torch.Tensor] = {}
    for name in MODALITIES:
        modality = sampler.modality(name)
        if starts is None:
            times[name], noise[name] = _modality_schedule(modality, steps)
        else:
            times[name], noise[name] = _partial_modality_schedule(modality, starts[name], steps)
    return Schedule(times=times, noise_rate=noise, corruption_times=starts)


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

    The first step of a run with explicit start times is corrupted to those times, not to its first grid point.

    Raises:
        ValueError: ``step`` is outside the plan, or a time reaches 1, where the score conversion is undefined.
    """
    if not 0 <= step < schedule.nsteps:
        raise ValueError(f"start step must be in [0, {schedule.nsteps}), got {step}")
    if schedule.corruption_times is not None and step == 0:
        result = dict(schedule.corruption_times)
    else:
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
            "tsr_scaled_score_drift": step_spec.sampling_mode == "vf_tsr" and step_spec.tsr_scaled_score_drift,
            "tsr_matched_noise": step_spec.tsr_matched_noise,
            "score_scale": step_spec.score_scale,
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
