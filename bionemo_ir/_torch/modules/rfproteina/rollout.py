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

"""RFProteína's concrete flow-matching integrator."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch

from bionemo_ir._torch.sampling.contracts import SamplingContext
from bionemo_ir._torch.sampling.flow_matching import (
    FlowMatchingIntegrator,
    FlowMatchingIntegratorConfig,
    FlowMatchingRolloutPlan,
    FlowMatchingState,
    FlowMatchingStep,
)

from .contracts import RFProteinaState, RFProteinaTrajectoryFrame
from .flow_matcher import RFProteinaProductSpaceFlowMatcher
from .vf_tsr import velocity_flow_step, velocity_to_clean

if TYPE_CHECKING:
    from bionemo_ir.models.rfproteina.config import RFProteinaSimulationConfig


class RFProteinaFlowMatchingIntegrator(FlowMatchingIntegrator):
    """Product-space VF-TSR rollout for the released RFProteína path.

    Reuses the default integrator's interval bookkeeping (times, deltas, noise
    rates, self-conditioning handoff) and replaces the parts that are
    model-specific:

    - clean endpoints are mask-aware;
    - the interval update is RFProteína's Euler or VF-TSR step rather than
      plain Euler, and latents are re-masked to the encodable residues;
    - the rollout records optional trajectory snapshots.
    """

    def __init__(
        self,
        config: RFProteinaSimulationConfig,
        initial_value: Mapping[str, torch.Tensor],
        padding_mask: torch.Tensor,
        can_be_encoded: torch.Tensor | None = None,
        save_trajectory_every: int = 0,
        target_backbone: torch.Tensor | None = None,
        flow_matcher: RFProteinaProductSpaceFlowMatcher | None = None,
        coordinate_condition_mask: torch.Tensor | None = None,
        groups: Mapping[str, torch.Tensor | None] | None = None,
        resume_state: FlowMatchingState | None = None,
        segment_start_step: int = 0,
        carry_self_condition: bool = False,
    ) -> None:
        super().__init__(
            FlowMatchingIntegratorConfig(self_condition=config.self_condition),
            initial_value=initial_value,
            segment_start_step=segment_start_step,
            carry_self_condition=carry_self_condition,
        )
        if target_backbone is not None and flow_matcher is None:
            raise ValueError("inverse folding requires the product-space flow matcher to resample the backbone")
        self.padding_mask = padding_mask
        self.can_be_encoded = can_be_encoded
        self.save_trajectory_every = save_trajectory_every
        state_dtype = next(iter(initial_value.values())).dtype
        state_device = padding_mask.device
        mask_bool = padding_mask.to(torch.bool)
        self._all_valid = bool(mask_bool.all())
        self._padding_mask_f = mask_bool.unsqueeze(-1).to(dtype=state_dtype)
        self._inv_token_count = self._padding_mask_f.sum(dim=-2, keepdim=True).clamp_min_(1.0).reciprocal_()
        if can_be_encoded is None:
            self._can_be_encoded_f: torch.Tensor | None = None
            self._latent_mask_f = self._padding_mask_f
            self._all_latents_valid = self._all_valid
        else:
            can_be_encoded_bool = can_be_encoded.to(device=state_device, dtype=torch.bool)
            self._all_latents_valid = self._all_valid and bool(can_be_encoded_bool.all())
            self._can_be_encoded_f = can_be_encoded_bool.to(dtype=state_dtype).unsqueeze(-1)
            self._latent_mask_f = self._padding_mask_f * self._can_be_encoded_f
        self._backbone_offset_partitions: tuple[torch.Tensor, ...] | None = None
        if target_backbone is None:
            self.target_backbone = None
        else:
            mask = mask_bool.to(device=target_backbone.device).unsqueeze(-1)
            self.target_backbone = torch.where(mask, target_backbone, torch.zeros_like(target_backbone))
            if flow_matcher is not None:
                raw_partitions = flow_matcher.resolve_offset_partitions(
                    "bb_ca", mask_bool, coordinate_condition_mask, groups
                )
                self._backbone_offset_partitions = tuple(
                    part.unsqueeze(-1).to(device=state_device, dtype=target_backbone.dtype) for part in raw_partitions
                )
        self.flow_matcher = flow_matcher
        self.coordinate_condition_mask = coordinate_condition_mask
        self.groups = groups
        self.modality_configs = {
            "bb_ca": config.bb_ca,
            "local_latents": config.local_latents,
        }
        self.trajectory: list[RFProteinaTrajectoryFrame] = []
        self.sequence_logits: torch.Tensor | None = None
        self._generator: torch.Generator | None = None
        self._num_steps = 0
        self._plan: FlowMatchingRolloutPlan | None = None
        self._resume_state = resume_state

    def initialize(self, plan: FlowMatchingRolloutPlan, context: SamplingContext) -> FlowMatchingState:
        # The stochastic VF-TSR update draws inside complete_step, which the
        # template calls without the context, so capture the generator here.
        self._generator = context.generator
        self._num_steps = plan.num_steps
        self._plan = plan
        if self._resume_state is not None:
            self._zero_clean = None
            return self._resume_state
        state = super().initialize(plan, context)
        if self.target_backbone is not None:
            bb_schedule = plan.schedule["bb_ca"]
            state.value["bb_ca"] = self._resample_backbone(
                bb_schedule.times[0],
                time_value=bb_schedule.host_times[0],
            )
        return state

    def _resample_backbone(self, time: torch.Tensor, *, time_value: float | None = None) -> torch.Tensor:
        """Draw the frozen target backbone from its forward marginal at ``time``."""
        if self.flow_matcher is None or self.target_backbone is None:
            raise RuntimeError("backbone resampling requires a flow matcher and target backbone")
        batch = self.target_backbone.shape[0]
        return self.flow_matcher.sample_noised_backbone(
            self.target_backbone,
            time.expand(batch) if time.ndim == 0 else time,
            self.padding_mask,
            generator=self._generator,
            coordinate_condition_mask=self.coordinate_condition_mask,
            groups=self.groups,
            time_value=time_value,
            offset_partitions=self._backbone_offset_partitions,
            mask_value=self._padding_mask_f,
        )

    def attach_prediction(self, step: FlowMatchingStep, prediction: Mapping[str, torch.Tensor]) -> FlowMatchingStep:
        step.velocity = {modality: prediction[modality] for modality in step.state}
        plan_schedule = None if self._plan is None else self._plan.schedule
        step.clean = {}
        for modality, velocity in step.velocity.items():
            schedule = None if plan_schedule is None else plan_schedule.get(modality)
            step.clean[modality] = velocity_to_clean(
                step.state[modality],
                velocity,
                step.time[modality],
                self.padding_mask,
                time_value=None if schedule is None else schedule.host_times[step.step_index],
                mask_value=self._padding_mask_f,
                skip_mask=self._all_valid,
            )
        return step

    def complete_step(self, step: FlowMatchingStep) -> FlowMatchingState:
        if not step.velocity:
            raise RuntimeError("flow-matching step is missing its velocity prediction")

        value: RFProteinaState = {}
        plan_schedule = None if self._plan is None else self._plan.schedule
        for modality, state in step.state.items():
            # VF-TSR computes scalar step coefficients from the schedule's host copies,
            # keeping the update free of device reads and intermediate [B, N, C] kernels.
            schedule = None if plan_schedule is None else plan_schedule.get(modality)
            step_config = self.modality_configs[modality].step
            is_latents = modality == "local_latents"
            skip_mask = self._all_latents_valid if is_latents else self._all_valid
            fuse_latent_mask = (
                is_latents
                and not skip_mask
                and self._can_be_encoded_f is not None
                and not step_config.center_every_step
            )
            value[modality] = velocity_flow_step(
                state,
                step.velocity[modality],
                step.time[modality],
                step.delta_time[modality],
                step.noise_rate[modality],
                self.padding_mask,
                step_config,
                generator=self._generator,
                time_value=None if schedule is None else schedule.host_times[step.step_index],
                delta_time_value=None if schedule is None else schedule.host_delta_times[step.step_index],
                noise_rate_value=None if schedule is None else schedule.host_noise_rates[step.step_index],
                mask_value=self._latent_mask_f if fuse_latent_mask else self._padding_mask_f,
                inv_count=self._inv_token_count,
                skip_mask=skip_mask,
            )
            if is_latents and not skip_mask and self._can_be_encoded_f is not None and not fuse_latent_mask:
                latents = value["local_latents"]
                factor = self._can_be_encoded_f
                if factor.dtype != latents.dtype or factor.device != latents.device:
                    factor = factor.to(device=latents.device, dtype=latents.dtype)
                value["local_latents"] = latents * factor if latents.requires_grad else latents.mul_(factor)

        clean = dict(step.clean)
        if self.target_backbone is not None:
            # Inverse folding: the network may not move the backbone. Self-cond
            # sees the clean target, and the state is redrawn from that target's
            # forward marginal (restored exactly on the last step).
            clean["bb_ca"] = self.target_backbone
            if step.step_index == self._num_steps - 1:
                value["bb_ca"] = self.target_backbone.clone()
            else:
                if self._plan is None:
                    raise RuntimeError("inverse folding requires the rollout plan to resample the next backbone")
                bb_schedule = self._plan.schedule["bb_ca"]
                next_index = step.step_index + 1
                value["bb_ca"] = self._resample_backbone(
                    bb_schedule.times[next_index],
                    time_value=bb_schedule.host_times[next_index],
                )

        self._record(step.step_index, value, clean)
        return FlowMatchingState(value=value, clean=clean)

    def _record(self, step_index: int, value: RFProteinaState, clean: RFProteinaState) -> None:
        """Snapshot the updated state on the requested stride and last step."""
        every = self.save_trajectory_every
        if every <= 0:
            return
        if step_index % every and step_index != self._num_steps - 1:
            return
        self.trajectory.append(
            {
                "x_t": {key: tensor.detach().clone() for key, tensor in value.items()},
                "x_1": {key: tensor.detach().clone() for key, tensor in clean.items()},
                "sequence_logits": None if self.sequence_logits is None else self.sequence_logits.detach().clone(),
            }
        )
