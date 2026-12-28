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

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from bionemo_ir._torch.sampling.flow_matching import velocity_to_clean_endpoint
from bionemo_ir._torch.sampling.random import randn

if TYPE_CHECKING:
    from bionemo_ir.models.rfproteina.config import RFProteinaVFStepConfig


def compute_tsr_ratio(t: torch.Tensor, k: float, sigma: float) -> torch.Tensor:
    """Compute the temporal score-rescaling ratio."""
    snr = t.square() / (1.0 - t).square()
    return (snr * sigma**2 + 1.0) / (snr * sigma**2 / k + 1.0)


def _tsr_ratio_scalar(t: float, k: float, sigma: float) -> float:
    one_minus_t = 1.0 - t
    snr_sigma2 = (t * t) / (one_minus_t * one_minus_t) * (sigma * sigma)
    return (snr_sigma2 + 1.0) / (snr_sigma2 / k + 1.0)


def _resolve_mask_value(
    mask: torch.Tensor,
    reference: torch.Tensor,
    mask_value: torch.Tensor | None,
) -> torch.Tensor:
    if mask_value is not None:
        if mask_value.dtype == reference.dtype and mask_value.device == reference.device:
            return mask_value
        return mask_value.to(device=reference.device, dtype=reference.dtype)
    return mask.unsqueeze(-1).to(device=reference.device, dtype=reference.dtype)


def _as_dtype(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return tensor if tensor.dtype == dtype else tensor.to(dtype)


def _result_dtype(state: torch.Tensor, velocity: torch.Tensor, *schedule_tensors: torch.Tensor) -> torch.dtype:
    """Match PyTorch's 0-D vs N-D promotion rules across state, velocity, and schedule tensors."""
    dtype = torch.result_type(state, velocity)
    for tensor in schedule_tensors:
        if tensor.ndim > 0:
            dtype = torch.promote_types(dtype, tensor.dtype)
    return dtype


def _vf_tsr_out_dtype(
    state: torch.Tensor,
    velocity: torch.Tensor,
    time: torch.Tensor,
    delta_time: torch.Tensor,
    noise_rate: torch.Tensor,
    *,
    is_ode: bool,
) -> torch.dtype:
    """Output dtype matching the tensor VF-TSR path's promotion across ``time``, ``delta_time``, and ``noise_rate``."""
    base = torch.promote_types(torch.result_type(state, velocity), time.dtype)
    if delta_time.ndim > 0:
        base = torch.promote_types(base, delta_time.dtype)
    if not is_ode and noise_rate.ndim > 0:
        base = torch.promote_types(base, noise_rate.dtype)
    return base


def velocity_to_clean(
    state: torch.Tensor,
    velocity: torch.Tensor,
    time: torch.Tensor,
    mask: torch.Tensor,
    *,
    time_value: float | None = None,
    mask_value: torch.Tensor | None = None,
    skip_mask: bool = False,
) -> torch.Tensor:
    """Recover the clean endpoint from RFProteína's velocity parameterization."""
    if time_value is None:
        clean = velocity_to_clean_endpoint(state, velocity, time)
    else:
        # The tensor path expands ``time`` via ``[..., None, None]``, so ``time`` always promotes.
        out_dtype = torch.promote_types(torch.result_type(state, velocity), time.dtype)
        clean = torch.add(_as_dtype(state, out_dtype), _as_dtype(velocity, out_dtype), alpha=1.0 - time_value)
    if skip_mask:
        return clean
    factor = _resolve_mask_value(mask, clean, mask_value)
    return clean * factor if clean.requires_grad else clean.mul_(factor)


def _velocity_to_score(state: torch.Tensor, velocity: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
    return (time[..., None, None] * velocity - state) / (1.0 - time)[..., None, None]


def _score_to_velocity(state: torch.Tensor, score: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
    time = time[..., None, None]
    return (state + (1.0 - time) * score) / time


def velocity_to_score(state: torch.Tensor, velocity: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
    """Convert velocity to the score of the linear interpolant."""
    if not torch.all(time < 1.0):
        raise ValueError("velocity_to_score requires time < 1")
    return _velocity_to_score(state, velocity, time)


def score_to_velocity(state: torch.Tensor, score: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
    """Convert a linear-interpolant score back to velocity."""
    if not torch.all(time > 0.0):
        raise ValueError("score_to_velocity requires time > 0")
    return _score_to_velocity(state, score, time)


def _masked_center(
    x: torch.Tensor,
    mask_value: torch.Tensor | None,
    inv_count: torch.Tensor | None = None,
    *,
    skip_mask: bool = False,
) -> torch.Tensor:
    """Center an already-masked tensor along the token axis."""
    inv_scale: torch.Tensor | float
    if mask_value is None:
        inv_scale = 1.0 / max(1, x.shape[-2])
    elif inv_count is not None and inv_count.dtype == x.dtype and inv_count.device == x.device:
        inv_scale = inv_count
    else:
        inv_scale = mask_value.sum(dim=-2, keepdim=True).clamp_min(1.0).reciprocal()
    mean = x.sum(dim=-2, keepdim=True)
    if x.requires_grad:
        centered = x - mean * inv_scale
        return centered if skip_mask or mask_value is None else centered * mask_value
    mean.mul_(inv_scale)
    x.sub_(mean)
    return x if skip_mask or mask_value is None else x.mul_(mask_value)


def velocity_flow_step(
    state: torch.Tensor,
    velocity: torch.Tensor,
    time: torch.Tensor,
    delta_time: torch.Tensor,
    noise_rate: torch.Tensor,
    mask: torch.Tensor,
    config: RFProteinaVFStepConfig,
    generator: torch.Generator | None = None,
    time_value: float | None = None,
    *,
    delta_time_value: float | None = None,
    noise_rate_value: float | None = None,
    mask_value: torch.Tensor | None = None,
    inv_count: torch.Tensor | None = None,
    skip_mask: bool = False,
) -> torch.Tensor:
    """Advance one modality by the released Euler or VF-TSR update.

    ``time_value``, ``delta_time_value``, and ``noise_rate_value`` are this
    step's schedule scalars as host floats. Every row shares one schedule step,
    so supplying them avoids device-to-host reads and collapses the VF-TSR
    score/velocity algebra into a single affine combination of ``state``,
    ``velocity``, and ``noise``.
    """
    mode = config.sampling_mode
    no_grad_inputs = not (state.requires_grad or velocity.requires_grad)
    same_shape = state.shape == velocity.shape
    if mode == "vf":
        if delta_time_value is not None:
            out_dtype = _result_dtype(state, velocity, delta_time)
            updated = torch.add(_as_dtype(state, out_dtype), _as_dtype(velocity, out_dtype), alpha=delta_time_value)
        else:
            updated = state + velocity * delta_time
    elif mode == "vf_tsr":
        if time_value is None:
            time_value = float(time.reshape(-1)[0])
        is_ode = time_value > config.t_lim_ode or time_value < config.t_lim_ode_below
        if time_value == 0.0:
            # At t = 0 the score-to-velocity conversion has a 0/0 removable singularity;
            # upstream RDNFlowMatcher emits a zero step before applying mask and centering.
            out_dtype = _vf_tsr_out_dtype(state, velocity, time, delta_time, noise_rate, is_ode=is_ode)
            updated = state + torch.zeros_like(velocity, dtype=out_dtype)
        elif not 0.0 < time_value < 1.0:
            raise ValueError(f"the VF-TSR update requires time in [0, 1), got {time_value}")
        elif delta_time_value is not None and noise_rate_value is not None:
            ratio = _tsr_ratio_scalar(time_value, config.tsr_k, config.tsr_sigma)
            out_dtype = _vf_tsr_out_dtype(state, velocity, time, delta_time, noise_rate, is_ode=is_ode)
            state_c = _as_dtype(state, out_dtype)
            velocity_c = _as_dtype(velocity, out_dtype)
            in_place_ok = no_grad_inputs and same_shape
            if is_ode:
                c_x = 1.0 + delta_time_value * (1.0 - ratio) / time_value
                c_v = delta_time_value * ratio
                updated = (
                    (state_c * c_x).add_(velocity_c, alpha=c_v)
                    if in_place_ok
                    else torch.add(state_c * c_x, velocity_c, alpha=c_v)
                )
            else:
                noise = randn(state.shape, dtype=state.dtype, device=state.device, generator=generator)
                # Matched noise tracks the score the TSR ratio already scaled, so the
                # injected noise follows the temperature instead of a fixed setting.
                sc_scale_noise = config.score_scale / ratio if config.tsr_matched_noise else config.sc_scale_noise
                drift_mult = ratio if config.tsr_scaled_score_drift else config.score_scale
                if noise_rate_value == 0.0:
                    std = 0.0
                else:
                    variance = 2.0 * noise_rate_value * sc_scale_noise * delta_time_value
                    std = float("nan") if variance < 0.0 else math.sqrt(variance)
                gd = noise_rate_value * drift_mult / (1.0 - time_value)
                c_x = 1.0 + delta_time_value * ((1.0 - ratio) / time_value - gd)
                c_v = delta_time_value * (ratio + gd * time_value)
                noise_c = _as_dtype(noise, out_dtype)
                if in_place_ok:
                    updated = (
                        (state_c * c_x).add_(velocity_c, alpha=c_v)
                        if std == 0.0
                        else noise_c.mul_(std).add_(state_c, alpha=c_x).add_(velocity_c, alpha=c_v)
                    )
                else:
                    updated = state_c * c_x + velocity_c * c_v + noise_c * std
        else:
            t = time[..., None, None]
            one_minus_t = 1.0 - t
            ratio = compute_tsr_ratio(time, config.tsr_k, config.tsr_sigma)[..., None, None]
            if is_ode:
                c_x = 1.0 + delta_time * (1.0 - ratio) / t
                c_v = delta_time * ratio
                updated = c_x * state + c_v * velocity
            else:
                noise = randn(state.shape, dtype=state.dtype, device=state.device, generator=generator)
                sc_scale_noise = config.score_scale / ratio if config.tsr_matched_noise else config.sc_scale_noise
                drift_mult = ratio if config.tsr_scaled_score_drift else config.score_scale
                variance = 2.0 * noise_rate * sc_scale_noise * delta_time
                std = torch.sqrt(variance.to(state.device, torch.float32)).to(state.dtype)
                if std.ndim < state.ndim:
                    std = std.reshape(*std.shape, *((1,) * (state.ndim - std.ndim)))
                gd = noise_rate * drift_mult / one_minus_t
                c_x = 1.0 + delta_time * ((1.0 - ratio) / t - gd)
                c_v = delta_time * (ratio + gd * t)
                updated = c_x * state + c_v * velocity + std * noise
    else:
        raise ValueError(f"Unsupported RFProteína sampling mode: {mode}")

    if skip_mask:
        factor = None
    else:
        factor = _resolve_mask_value(mask, updated, mask_value)
        updated = updated * factor if updated.requires_grad else updated.mul_(factor)
    if config.center_every_step:
        updated = _masked_center(updated, factor, inv_count, skip_mask=skip_mask)
    return updated
