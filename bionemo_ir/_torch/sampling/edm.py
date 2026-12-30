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
"""AF3-style EDM schedules and integration primitives.

This module is based on the stochastic sampler in Algorithm 2 of Karras et al.,
"Elucidating the Design Space of Diffusion-Based Generative Models" (2022):
https://arxiv.org/pdf/2206.00364.

For the paper's choice ``sigma(t) = t`` and ``s(t) = 1``, one interval is:

1. initialize ``x_0 ~ N(0, sigma_0**2 I)`` (Algorithm 2, line 2);
2. temporarily increase the noise level to
   ``sigma_hat = sigma_last * (1 + gamma)`` and inject churn noise
   (lines 4-6);
3. evaluate the denoiser ``D(x_noisy; sigma_hat)`` and form the ODE direction
   ``d = (x_noisy - D(x_noisy; sigma_hat)) / sigma_hat`` (line 7);
4. advance from ``sigma_hat`` to ``sigma_next`` with an Euler step (line 8).

``AF3EDMIntegrator`` implements these operations directly through the shared
template-method lifecycle.

This is the first-order AF3/Boltz variant, not an exact implementation of the
paper's full Algorithm 2. The second denoiser evaluation and Heun correction
from lines 9-11 are intentionally absent. ``gamma0``/``gamma_min`` implement
AF3-style churn gating instead of the paper's
``S_churn / N`` plus ``[S_min, S_max]`` rule, and ``step_scale`` can scale the
Euler update. Protein-specific rigid augmentation and hooks are also outside
Algorithm 2.

Two discretisations of the same sampler are implemented here. The Karras one
(``EDMScheduleConfig`` + ``EDMIntegratorConfig`` + ``AF3EDMIntegrator``) is the
checkpoint's own. The Blitz one (``BlitzScheduleConfig`` +
``BlitzEDMIntegratorConfig`` + ``BlitzEDMIntegrator``) trades them for
training-free alternatives from "Blitz: accelerating the diffusion modules of
AlphaFold3 and Boltz-2": noise levels evenly spaced in log sigma (the Karras
schedule's rho -> infinity limit, same endpoints) and the exponential update
``x' = r^S x + (1 - r^S) D`` with ``r = sigma_next / sigma_hat``. At a large
step the Euler coefficient on ``x`` goes negative (``r < 1/3`` at
``step_scale=1.5``) and the walk overshoots; the exponential form stays stable,
so far fewer steps are usable. Churn is kept.
"""

from __future__ import annotations

import math
from dataclasses import InitVar, dataclass, field
from functools import cached_property
from typing import Literal

import torch
import torch.nn.functional as F

from bionemo_ir._torch.layers.random_augmentation import RigidFrame, centre_random_augmentation_with_frame
from bionemo_ir._torch.sampling.contracts import (
    SamplingContext,
    SamplingIntegratorConfig,
    SamplingRolloutPlan,
    SamplingScheduleConfig,
)
from bionemo_ir._torch.sampling.denoise_integrator import DenoiseIntegratorTemplate
from bionemo_ir._torch.sampling.hooks import DenoiseHookPipeline
from bionemo_ir.dsl_kernels.triton.edm import churn_update, euler_update, supports_churn

EDMFinalMode = Literal["keep", "zero", "append_zero"]


@dataclass(frozen=True)
class EDMScheduleConfig(SamplingScheduleConfig[torch.Tensor]):
    """Parameters for the AF3 rho-discretized noise schedule.

    The interpolation has the shape of Eq. 5 in the EDM paper. TRT-BioNeMo
    additionally applies ``sigma_data`` as an overall scale and supports
    model-specific terminal policies.
    """

    sigma_data: float
    s_max: float
    s_min: float
    rho: float
    final: EDMFinalMode = "keep"

    def build(
        self,
        num_steps: int,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Build a schedule with exactly ``num_steps`` EDM intervals.

        ``device`` defaults to CPU when omitted.
        """
        num_points = num_steps if self.final == "append_zero" else num_steps + 1
        return create_edm_schedule(
            num_points=num_points,
            sigma_data=self.sigma_data,
            s_max=self.s_max,
            s_min=self.s_min,
            rho=self.rho,
            device=device,
            dtype=dtype,
            final=self.final,
        )


@dataclass(frozen=True)
class BlitzScheduleConfig(SamplingScheduleConfig[torch.Tensor]):
    """Parameters for the Blitz geometric noise schedule.

    The Blitz discretisation of the same schedule algorithm
    :class:`EDMScheduleConfig` builds: the noise levels are evenly spaced in
    log sigma between ``sigma_data * s_max`` and ``sigma_data * s_min`` (the
    Karras schedule's ``rho -> infinity`` limit, identical endpoints), and the
    same ``final`` terminal policies apply.
    """

    sigma_data: float
    s_max: float
    s_min: float
    final: EDMFinalMode = "keep"

    def build(
        self,
        num_steps: int,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Build a schedule with exactly ``num_steps`` EDM intervals.

        ``device`` defaults to CPU when omitted.
        """
        num_points = num_steps if self.final == "append_zero" else num_steps + 1
        return create_geometric_schedule(
            num_points=num_points,
            sigma_data=self.sigma_data,
            s_max=self.s_max,
            s_min=self.s_min,
            device=device,
            dtype=dtype,
            final=self.final,
        )


@dataclass(frozen=True)
class EDMIntegratorConfig(SamplingIntegratorConfig):
    """Parameters for the AF3 adaptation of EDM Algorithm 2.

    ``noise_scale`` corresponds to the paper's ``S_noise``. ``gamma0`` and
    ``gamma_min`` select AF3's churn amount and activation threshold.
    ``step_scale`` is an AF3 extension that scales Algorithm 2's Euler step.
    """

    gamma0: float = 0.8
    gamma_min: float = 1.0
    noise_scale: float = 1.003
    step_scale: float = 1.5

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        values = (self.gamma0, self.gamma_min, self.noise_scale, self.step_scale)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("EDM integrator parameters must be finite")
        if self.gamma0 < 0 or self.gamma_min < 0:
            raise ValueError("gamma0 and gamma_min must be nonnegative")
        if self.noise_scale < 0:
            raise ValueError("noise_scale must be nonnegative")
        if self.step_scale <= 0:
            raise ValueError("step_scale must be positive")

    def churn_rates(self, sigma_next: torch.Tensor) -> torch.Tensor:
        """Select churn rates for scalar or vector noise levels."""
        return torch.where(sigma_next > self.gamma_min, sigma_next.new_tensor(self.gamma0), sigma_next.new_zeros(()))


@dataclass(frozen=True)
class BlitzEDMIntegratorConfig(EDMIntegratorConfig):
    """Parameters for the Blitz adaptation of EDM Algorithm 2.

    The churn and noise fields are the checkpoint dialect's own (Boltz-2's
    ``gamma0`` / ``gamma_min`` / ``noise_scale``), exactly as
    :class:`EDMIntegratorConfig` reads them; Blitz only replaces the state
    update. An integrator selects :func:`edm_exponential_update` when the
    step's config is this class, and :func:`edm_euler_update` otherwise.
    """


@dataclass(frozen=True)
class _PreparedEDMLevels:
    config: EDMIntegratorConfig
    schedule: torch.Tensor
    gamma: torch.Tensor
    sigma_hat: torch.Tensor
    # Host copies of ``schedule`` / ``gamma``: the scalar steps read them
    # without a device synchronization.
    schedule_host: torch.Tensor
    gamma_host: torch.Tensor

    @cached_property
    def tensor_steps(self) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...]:
        return tuple(zip(self.schedule[:-1].unbind(), self.schedule[1:].unbind(), self.sigma_hat.unbind(), strict=True))

    @cached_property
    def scalar_steps(self) -> tuple[tuple[float, float, float], ...]:
        # Preserve Boltz's Python arithmetic after dtype rounding.
        values = torch.stack((self.schedule_host[:-1], self.schedule_host[1:], self.gamma_host), dim=-1).tolist()
        return tuple((last, next_, gamma) for last, next_, gamma in values)


@dataclass(frozen=True)
class EDMRolloutPlan(SamplingRolloutPlan[torch.Tensor]):
    """Resolved tensors and shapes for one EDM rollout.

    ``schedule[i]`` and ``schedule[i + 1]`` correspond to the paper's ``t_i``
    and ``t_{i+1}``. ``augment_coordinates`` enables a protein-specific rigid
    augmentation before churn; it is not part of EDM Algorithm 2.
    Prepared plans snapshot the input schedule. Treat plan tensors as read-only.
    A CPU ``schedule`` is validated on the host and moved to ``device`` without
    any device synchronization; a device schedule costs one read-back.
    """

    schedule: torch.Tensor
    coords_shape: tuple[int, ...]
    device: torch.device
    dtype: torch.dtype
    atom_mask: torch.Tensor | None = None
    augment_coordinates: bool = True
    integrator_config: InitVar[EDMIntegratorConfig | None] = None
    item_streams: tuple[tuple[int, torch.Generator], ...] = ()
    churn_levels: _PreparedEDMLevels | None = field(init=False, default=None, repr=False)

    def __post_init__(self, integrator_config: EDMIntegratorConfig | None) -> None:
        schedule = self.schedule
        if schedule.ndim != 1 or schedule.numel() < 2:
            raise ValueError("schedule must be one-dimensional with at least two points")
        schedule_host = schedule.detach().to("cpu", copy=True)
        if not bool(torch.isfinite(schedule_host).all()):
            raise ValueError("schedule must contain only finite values")
        if not bool((schedule_host >= 0).all()):
            raise ValueError("schedule must be nonnegative")
        if not bool((schedule_host[:-1] >= schedule_host[1:]).all()):
            raise ValueError("EDM schedule must be nonincreasing")
        if schedule.device != self.device:
            if schedule.device.type != "cpu":
                raise ValueError("schedule and rollout device must match")
            schedule = schedule.to(self.device)
            object.__setattr__(self, "schedule", schedule)
        if len(self.coords_shape) < 2 or self.coords_shape[-1] != 3:
            raise ValueError("coords_shape must end in [N_atom, 3]")
        if integrator_config is not None:
            schedule = schedule.clone()
            object.__setattr__(self, "schedule", schedule)
            gamma = integrator_config.churn_rates(schedule[1:])
            gamma_host = integrator_config.churn_rates(schedule_host[1:])
            levels = _PreparedEDMLevels(
                integrator_config, schedule, gamma, schedule[:-1] * (gamma + 1), schedule_host, gamma_host
            )
            object.__setattr__(self, "churn_levels", levels)

    def noise(self, generator: torch.Generator) -> torch.Tensor:
        """Draw on each seeded request's native atom axis before padding to the batch."""
        if not self.item_streams:
            return torch.randn(self.coords_shape, device=self.device, dtype=self.dtype, generator=generator)
        _, samples, atoms, _ = self.coords_shape
        return torch.cat(
            [
                F.pad(
                    torch.randn((1, samples, length, 3), device=self.device, dtype=self.dtype, generator=rng),
                    (0, 0, 0, atoms - length),
                )
                for length, rng in self.item_streams
            ]
        )

    def augment(self, state: torch.Tensor, generator: torch.Generator) -> tuple[torch.Tensor, RigidFrame]:
        """Draw each rigid transform on the stream that supplied the item's noise."""
        if not self.item_streams:
            return centre_random_augmentation_with_frame(state, self.atom_mask, generator=generator)
        frames, coords = [], []
        for i, (length, rng) in enumerate(self.item_streams):
            item_mask = None if self.atom_mask is None else self.atom_mask[i : i + 1, ..., :length]
            item, frame = centre_random_augmentation_with_frame(
                state[i : i + 1, ..., :length, :].contiguous(), item_mask, generator=rng
            )
            coords.append(F.pad(item, (0, 0, 0, state.shape[-2] - length)))
            frames.append(frame)
        return torch.cat(coords), RigidFrame(
            torch.cat([f.centre for f in frames]),
            torch.cat([f.rotation for f in frames]),
            torch.cat([f.translation for f in frames]),
            self.atom_mask,
        )

    @property
    def num_steps(self) -> int:
        return self.schedule.numel() - 1


@dataclass
class EDMDenoiseStep:
    """Resolved state surrounding Algorithm 2 lines 4-8 for one interval."""

    step_index: int
    state: torch.Tensor
    sigma_last: torch.Tensor
    sigma_next: torch.Tensor
    sigma_hat: torch.Tensor
    noisy_state: torch.Tensor
    denoised_state: torch.Tensor | None = None


def create_edm_schedule(
    num_points: int,
    sigma_data: float,
    s_max: float,
    s_min: float,
    rho: float,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
    final: EDMFinalMode = "keep",
) -> torch.Tensor:
    """Build the rho-discretized noise levels used by Algorithm 2.

    This follows the interpolation in EDM Eq. 5, with ``sigma_data`` as an
    additional scale. ``final`` controls whether the terminal zero from Eq. 5
    is kept, substituted, or appended for model-specific rollout conventions.
    ``device`` defaults to CPU when omitted.
    """
    if device is None:
        device = torch.device("cpu")
    min_points = 1 if final == "append_zero" else 2
    if num_points < min_points:
        raise ValueError(f"num_points must be at least {min_points}")
    if sigma_data <= 0 or s_max < 0 or s_min < 0 or rho <= 0:
        raise ValueError("sigma_data and rho must be positive; s_max and s_min nonnegative")
    if s_max < s_min:
        raise ValueError("s_max must be greater than or equal to s_min")

    if num_points == 1:
        t = torch.zeros(1, device=device, dtype=dtype)
    else:
        t = torch.arange(num_points, device=device, dtype=dtype) / (num_points - 1)
    sigmas = sigma_data * (s_max ** (1 / rho) + t * (s_min ** (1 / rho) - s_max ** (1 / rho))) ** rho
    if final == "zero":
        sigmas[-1] = 0
    elif final == "append_zero":
        sigmas = F.pad(sigmas, (0, 1), value=0.0)
    elif final != "keep":
        raise ValueError(f"Unknown final mode: {final!r}")
    return sigmas


def create_geometric_schedule(
    num_points: int,
    sigma_data: float,
    s_max: float,
    s_min: float,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
    final: EDMFinalMode = "keep",
) -> torch.Tensor:
    """Build the Blitz geometric noise levels: evenly spaced in log sigma.

    The Blitz discretisation of the schedule :func:`create_edm_schedule`
    builds — the Karras interpolation's ``rho -> infinity`` limit — so the
    endpoints ``sigma_data * s_max`` and ``sigma_data * s_min`` match exactly
    and every intermediate level sits at a constant log-ratio step. Blitz
    replaces the schedule to keep every step's ratio ``r`` comparable: at the
    few steps a fast rollout affords, the Karras schedule's dense tail spends
    its steps where the walk is already settled. ``final`` follows the same
    model-specific terminal conventions as :func:`create_edm_schedule`.
    ``device`` defaults to CPU when omitted. Unlike the Karras schedule, both
    endpoints must be positive: the levels are a geometric progression.
    """
    if device is None:
        device = torch.device("cpu")
    min_points = 1 if final == "append_zero" else 2
    if num_points < min_points:
        raise ValueError(f"num_points must be at least {min_points}")
    if sigma_data <= 0 or s_max <= 0 or s_min <= 0:
        raise ValueError("sigma_data, s_max and s_min must be positive for the geometric schedule")
    if s_max < s_min:
        raise ValueError("s_max must be greater than or equal to s_min")

    # Compute in at least float32: PyTorch routes scalar-base power through
    # tensor power in the operand dtype, so a float16 request would round
    # ``s_min / s_max`` to zero and collapse every interior level, and a
    # bfloat16 index sequence rounds adjacent indices together at long
    # schedules. Build the index and the progression in ``compute_dtype``;
    # the requested dtype only shapes the returned tensor.
    compute_dtype = dtype if dtype in (torch.float32, torch.float64) else torch.float32
    if num_points == 1:
        t = torch.zeros(1, device=device, dtype=compute_dtype)
    else:
        t = torch.arange(num_points, device=device, dtype=compute_dtype) / (num_points - 1)
    sigmas = sigma_data * s_max * (s_min / s_max) ** t
    if final == "zero":
        sigmas[-1] = 0
    elif final == "append_zero":
        sigmas = F.pad(sigmas, (0, 1), value=0.0)
    elif final != "keep":
        raise ValueError(f"Unknown final mode: {final!r}")
    return sigmas.to(dtype)


def edm_churn(
    state: torch.Tensor,
    sigma_last: torch.Tensor,
    sigma_hat: torch.Tensor,
    noise: torch.Tensor,
    noise_scale: float,
) -> torch.Tensor:
    """Apply EDM Algorithm 2 lines 4-6.

    ``noise`` is standard normal here; ``noise_scale`` supplies the paper's
    ``S_noise`` standard-deviation multiplier.
    """
    if supports_churn(state, noise, sigma_last, sigma_hat):
        return churn_update(state, noise, sigma_last, sigma_hat, noise_scale)
    variance = sigma_hat.square() - sigma_last.square()
    return state + noise_scale * torch.sqrt(variance) * noise


def edm_euler_update(
    x_noisy: torch.Tensor,
    x_denoised: torch.Tensor,
    sigma_hat: torch.Tensor,
    sigma_next: torch.Tensor,
    step_scale: float,
) -> torch.Tensor:
    """Apply the derivative and Euler update from Algorithm 2 lines 7-8.

    ``x_denoised`` is ``D_theta(x_noisy; sigma_hat)``. A ``step_scale`` of
    one reproduces the paper's first-order update; AF3 uses a configurable
    scale. This function does not apply Algorithm 2's Heun correction.
    """
    if isinstance(sigma_hat, float) and isinstance(sigma_next, float):
        # Python noise levels fold the whole update into one fused kernel:
        # x + c (x - D) == lerp(x, D, -c) with c = step_scale (s_next - s_hat) / s_hat.
        return torch.lerp(x_noisy, x_denoised, -step_scale * (sigma_next - sigma_hat) / sigma_hat)
    if (
        isinstance(sigma_hat, torch.Tensor)
        and isinstance(sigma_next, torch.Tensor)
        and supports_churn(x_noisy, x_denoised, sigma_hat, sigma_next)
    ):
        return euler_update(x_noisy, x_denoised, sigma_hat, sigma_next, step_scale)
    direction = (x_noisy - x_denoised) / sigma_hat
    return x_noisy + step_scale * (sigma_next - sigma_hat) * direction


def edm_exponential_update(
    x_noisy: torch.Tensor,
    x_denoised: torch.Tensor,
    sigma_hat: torch.Tensor | float,
    sigma_next: torch.Tensor | float,
    step_scale: float,
) -> torch.Tensor:
    """Apply the Blitz exponential update from ``sigma_hat`` to ``sigma_next``.

    The Blitz implementation of the update :func:`edm_euler_update` applies:
    with ``r = sigma_next / sigma_hat`` the step is
    ``x' = r^S x + (1 - r^S) D`` where ``D`` is
    ``D_theta(x_noisy; sigma_hat)`` and ``S`` is ``step_scale``. The Euler
    step ``x + S (r - 1) (x - D)`` puts a negative coefficient on ``x`` once
    ``r < 1 - 1/S`` (``r < 1/3`` at AF3's ``S = 1.5``), so a large step
    overshoots; the exponential form keeps that coefficient at ``r^S >= 0``
    and stays stable, which is what lets a geometric schedule run far fewer
    steps. ``sigma_next == 0`` gives ``r = 0`` and returns ``D`` exactly.
    """
    if isinstance(sigma_hat, float) and isinstance(sigma_next, float):
        # Python noise levels fold the whole update into one fused kernel:
        # r^S x + (1 - r^S) D == lerp(x, D, 1 - r^S) with r = sigma_next / sigma_hat.
        return torch.lerp(x_noisy, x_denoised, 1.0 - (sigma_next / sigma_hat) ** step_scale)
    r = sigma_next / sigma_hat
    # ``**`` (not ``Tensor.pow``) so Python-int noise levels work too: int/int
    # division yields a float, which has no ``.pow``.
    return torch.lerp(x_noisy, x_denoised, 1 - r**step_scale)


class AF3EDMIntegrator(
    DenoiseIntegratorTemplate[EDMRolloutPlan, torch.Tensor, EDMDenoiseStep, torch.Tensor, torch.Tensor, torch.Tensor]
):
    """Run the tensor AF3 first-order adaptation of EDM Algorithm 2."""

    def __init__(
        self,
        config: EDMIntegratorConfig,
        hook_pipeline: DenoiseHookPipeline[EDMDenoiseStep] | None = None,
    ) -> None:
        super().__init__(hook_pipeline)
        self.config = config

    def num_steps(self, plan: EDMRolloutPlan) -> int:
        return plan.num_steps

    def initialize(self, plan: EDMRolloutPlan, context: SamplingContext) -> torch.Tensor:
        # Algorithm 2, line 2: x_0 ~ N(0, sigma_0^2 I).
        noise = plan.noise(context.generator)
        return plan.schedule[0] * noise

    def augment_state(
        self, step_index: int, state: torch.Tensor, plan: EDMRolloutPlan, context: SamplingContext
    ) -> torch.Tensor:
        """Apply the step's rigid augmentation to the persistent coordinates."""
        return plan.augment(state, context.generator)[0]

    def prepare_denoise_step(
        self,
        step_index: int,
        state: torch.Tensor,
        plan: EDMRolloutPlan,
        context: SamplingContext,
    ) -> EDMDenoiseStep:
        if plan.augment_coordinates:
            state = self.augment_state(step_index, state, plan, context).to(plan.dtype)

        if plan.churn_levels is not None and plan.churn_levels.config == self.config:
            sigma_last, sigma_next, sigma_hat = plan.churn_levels.tensor_steps[step_index]
        else:
            sigma_last = plan.schedule[step_index]
            sigma_next = plan.schedule[step_index + 1]
            gamma = self.config.churn_rates(sigma_next)
            sigma_hat = sigma_last * (gamma + 1)
        # Algorithm 2, lines 4 and 6: sample and inject churn noise.
        noise = plan.noise(context.generator)
        x_noisy = edm_churn(state, sigma_last, sigma_hat, noise, self.config.noise_scale)
        return EDMDenoiseStep(
            step_index=step_index,
            state=state,
            sigma_last=sigma_last,
            sigma_next=sigma_next,
            sigma_hat=sigma_hat,
            noisy_state=x_noisy,
        )

    def denoiser_inputs(self, step: EDMDenoiseStep) -> tuple[torch.Tensor, torch.Tensor]:
        return step.noisy_state, step.sigma_hat

    def attach_prediction(self, step: EDMDenoiseStep, prediction: torch.Tensor) -> EDMDenoiseStep:
        step.denoised_state = prediction
        return step

    def complete_step(self, step: EDMDenoiseStep) -> torch.Tensor:
        if step.denoised_state is None:
            raise RuntimeError("EDM step is missing its denoised prediction")
        return edm_euler_update(
            step.noisy_state, step.denoised_state, step.sigma_hat, step.sigma_next, self.config.step_scale
        )


class BlitzEDMIntegrator(AF3EDMIntegrator):
    """Run the tensor AF3 first-order adaptation of EDM Algorithm 2 with Blitz's update.

    Identical lifecycle, churn and schedule handling to
    :class:`AF3EDMIntegrator`; only the state update is Blitz's exponential
    form. Pair it with :class:`BlitzScheduleConfig` for the full Blitz
    discretisation.
    """

    def complete_step(self, step: EDMDenoiseStep) -> torch.Tensor:
        if step.denoised_state is None:
            raise RuntimeError("EDM step is missing its denoised prediction")
        return edm_exponential_update(
            step.noisy_state, step.denoised_state, step.sigma_hat, step.sigma_next, self.config.step_scale
        )
