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

import dataclasses
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from pydantic import ValidationError

import bionemo_ir._torch.modules.rfproteina.representation_builder as representation_builder_module
from bionemo_ir._torch.graph_optimization.config import CUDAGraphOptimizationConfig, GraphOptimizationMode
from bionemo_ir._torch.graph_optimization.cuda_graph.runtime import (
    CUDAGraphOptimizationTracker,
    CUDAGraphPreparationState,
)
from bionemo_ir._torch.layers.triangle_nodes import TriangleMultiplicationNode
from bionemo_ir._torch.modules.rfproteina.contracts import RFProteinaSimulationOutput
from bionemo_ir._torch.modules.rfproteina.flow_matcher import RFProteinaProductSpaceFlowMatcher
from bionemo_ir._torch.modules.rfproteina.groups import GROUP_KEYS, extract_groups
from bionemo_ir._torch.modules.rfproteina.simulator import RFProteinaProductSpaceSimulator
from bionemo_ir._torch.modules.rfproteina.vf_tsr import velocity_flow_step, velocity_to_clean
from bionemo_ir._torch.sampling.contracts import SamplingContext
from bionemo_ir._torch.sampling.flow_matching import (
    FlowMatchingIntegrator,
    FlowMatchingIntegratorConfig,
    FlowMatchingRolloutPlan,
    FlowMatchingSchedule,
)
from bionemo_ir._torch.sampling.runner import GenerativeRunner, SamplingCancelled
from bionemo_ir.configs import BaseConfig
from bionemo_ir.hubs import resolve_rfproteina_autoencoder_checkpoint, resolve_rfproteina_checkpoint
from bionemo_ir.models.optimize_module_setter import AcceleratedConfig, BackendType
from examples.design.rfproteina import load_model
from tests._torch.rfproteina_utils import get_residue_atom_mask

# isort: off
from bionemo_ir._torch.modules.rfproteina.representation_builder import ATOMIZED_TOKEN_TYPE
from bionemo_ir.models.rfproteina.config import (
    RFProteinaDecoderConfig,
    RFProteinaEncoderConfig,
    RFProteinaReferenceConfig,
    RFProteinaRepresentationConfig,
    RFProteinaTrunkConfig,
)
from bionemo_ir.models.rfproteina import (
    RFProteina,
    RFProteinaConfig,
    RFProteinaSimulationConfig,
)
from bionemo_ir._torch.modules.rfproteina.contracts import RFProteinaRepresentations
from bionemo_ir.models.rfproteina.convert import (
    load_rfproteina_checkpoint_state,
)

# isort: on
from tests._torch import init_module_weights


def _run_model(model, mask, representation_builder=None, *, static_features=None, seed=0, num_steps=4):
    from contextlib import nullcontext

    features = {"padding_mask": mask} if static_features is None else static_features
    generated = mask & features.get("flow_backbone_mask", mask)
    grids = {
        "ts": {key: torch.linspace(0.1, 1.0, num_steps + 1, device=mask.device) for key in ("bb_ca", "local_latents")},
        "gt": {key: torch.zeros(num_steps, device=mask.device) for key in ("bb_ca", "local_latents")},
        "recycle_depths": [1] * num_steps,
    }

    def predict(state, times, clean, active, recycle_depth):
        return model(representation_builder(state, times, clean, active), mask, recycle_depth=recycle_depth)

    override = (
        nullcontext()
        if representation_builder is None
        else patch.object(model, "_make_predict_fn", return_value=predict)
    )
    with SamplingContext.resolve(mask.device, seed=seed) as context, override:
        state = RFProteinaProductSpaceFlowMatcher(model.config.simulation, model.config.trunk.latent_dim).sample_noise(
            generated, generator=context.generator
        )
        return model.partial_simulation(features, state, start_step=0, end_step=num_steps, context=context, **grids)


def _deterministic_simulation_config() -> RFProteinaSimulationConfig:
    config = RFProteinaSimulationConfig(self_condition=True)
    config.bb_ca.step.sampling_mode = "vf"
    config.local_latents.step.sampling_mode = "vf"
    config.bb_ca.reference.stochastic_centering_mode = "none"
    return config


def test_rfproteina_velocity_to_clean() -> None:
    state = torch.tensor([[[1.0, 2.0]]])
    velocity = torch.tensor([[[2.0, -2.0]]])
    time = torch.tensor([0.25])
    mask = torch.tensor([[True]])
    clean = velocity_to_clean(state, velocity, time, mask)
    torch.testing.assert_close(clean, torch.tensor([[[2.5, 0.5]]]))


def test_rfproteina_product_sampler_self_conditioning() -> None:
    config = _deterministic_simulation_config()
    sampler = RFProteinaProductSpaceSimulator(config, latent_dim=4)
    mask = torch.tensor([[True, True, False]], device="cuda")
    initial = {
        "bb_ca": torch.randn(1, 3, 3, device="cuda"),
        "local_latents": torch.randn(1, 3, 4, device="cuda"),
    }
    initial = {key: value * mask.unsqueeze(-1) for key, value in initial.items()}
    self_condition_flags: list[bool] = []

    def predict(state, times, self_conditioning, active, recycle_depth):
        del times, self_conditioning, recycle_depth
        self_condition_flags.append(active)
        return {
            "bb_ca": {"v": torch.zeros_like(state["bb_ca"])},
            "local_latents": {"v": torch.zeros_like(state["local_latents"])},
        }

    output = sampler.partial_simulation(
        predict,
        mask,
        torch.float32,
        initial_state=initial,
        schedules=_linear_plan(4, ("bb_ca", "local_latents")).schedule,
        recycle_depths=[1] * 4,
        carry_self_condition=False,
        save_trajectory_every=2,
    )
    torch.testing.assert_close(output.state["bb_ca"], initial["bb_ca"])
    torch.testing.assert_close(output.state["local_latents"], initial["local_latents"])
    assert self_condition_flags == [False, True, True, True]
    assert len(output.trajectory) == 3


def test_simulator_uses_the_callers_recycle_depths() -> None:
    simulator = RFProteinaProductSpaceSimulator(_deterministic_simulation_config(), latent_dim=4)
    mask = torch.ones(1, 2, device="cuda", dtype=torch.bool)
    state = {key: torch.zeros(1, 2, width, device="cuda") for key, width in (("bb_ca", 3), ("local_latents", 4))}
    depths = []

    def predict(state, times, clean, active, recycle_depth):
        depths.append(recycle_depth)
        return {key: {"v": torch.zeros_like(value)} for key, value in state.items()}

    simulator.partial_simulation(
        predict,
        mask,
        torch.float32,
        state,
        schedules=_linear_plan(4, ("bb_ca", "local_latents")).schedule,
        recycle_depths=[1, 2, 3, 3],
        carry_self_condition=False,
        seed=11,
    )
    assert depths == [1, 2, 3, 3]


def test_rfproteina_inverse_folding_resamples_backbone_and_restores_target() -> None:
    config = _deterministic_simulation_config()
    sampler = RFProteinaProductSpaceSimulator(config, latent_dim=4)
    mask = torch.tensor([[True, True, False]], device="cuda")
    target = torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [0.0, 0.0, 0.0]]], device="cuda")
    clean = {
        "bb_ca": target,
        "local_latents": torch.zeros(1, 3, 4, device="cuda"),
    }
    seen_self_cond: list[torch.Tensor] = []
    seen_state_backbone: list[torch.Tensor] = []

    def predict(state, times, self_conditioning, active, recycle_depth):
        del times, active, recycle_depth
        seen_self_cond.append(self_conditioning["bb_ca"].detach().clone())
        seen_state_backbone.append(state["bb_ca"].detach().clone())
        return {
            "bb_ca": {"v": torch.full_like(state["bb_ca"], 99.0)},
            "local_latents": {"v": torch.ones_like(state["local_latents"])},
        }

    output = sampler.partial_simulation(
        predict,
        mask,
        torch.float32,
        clean,
        schedules=_linear_plan(3, ("bb_ca", "local_latents")).schedule,
        recycle_depths=[1] * 3,
        carry_self_condition=False,
        target_backbone=target,
        seed=7,
    )
    torch.testing.assert_close(output.state["bb_ca"], target)
    assert not torch.equal(output.state["local_latents"], clean["local_latents"])
    assert len(seen_state_backbone) == 3
    # First step is a forward-marginal draw, not the model's previous backbone update.
    assert not torch.allclose(seen_state_backbone[0], torch.full_like(target, 99.0))
    torch.testing.assert_close(seen_self_cond[1], target)
    torch.testing.assert_close(seen_self_cond[2], target)


def _linear_plan(num_steps: int, modalities=("x",)) -> FlowMatchingRolloutPlan:
    times = torch.linspace(0.0, 1.0, num_steps + 1, device="cuda")
    return FlowMatchingRolloutPlan(
        schedule={key: FlowMatchingSchedule(times=times) for key in modalities},
        device=times.device,
        dtype=torch.float32,
    )


def test_flow_matching_integrator_integrates_constant_velocity() -> None:
    """The default integrator must reproduce the closed-form Euler trajectory.

    With a constant velocity the exact solution of ``dx/dt = v`` over ``[0, 1]``
    is ``x_0 + v``, which Euler reaches exactly regardless of step count.
    """
    start = torch.randn(2, 5, 3, device="cuda")
    velocity = torch.randn(2, 5, 3, device="cuda")
    plan = _linear_plan(num_steps=8)
    integrator = FlowMatchingIntegrator(
        config=FlowMatchingIntegratorConfig(),
        initial_value={"x": start},
    )

    result = GenerativeRunner().run(
        integrator,
        plan,
        lambda model_input, time: {"x": velocity},
        SamplingContext.create(torch.device("cuda"), seed=0),
    )

    assert result.num_steps == 8
    torch.testing.assert_close(result.final_state.value["x"], start + velocity)


def test_flow_matching_step_scale_and_self_conditioning() -> None:
    """``step_scale`` scales the update; self-conditioning lags by one step."""
    start = torch.zeros(1, 2, 3, device="cuda")
    velocity = torch.ones(1, 2, 3, device="cuda")
    plan = _linear_plan(num_steps=4)
    seen: list[tuple[bool, float]] = []

    def predict(model_input, time):
        seen.append((model_input.use_self_conditioning, model_input.self_conditioning["x"].abs().max().item()))
        return {"x": velocity}

    integrator = FlowMatchingIntegrator(
        config=FlowMatchingIntegratorConfig(step_scale=2.0, self_condition=True),
        initial_value={"x": start},
    )
    result = GenerativeRunner().run(integrator, plan, predict, SamplingContext.create(torch.device("cuda"), seed=0))

    torch.testing.assert_close(result.final_state.value["x"], 2.0 * velocity)
    assert [active for active, _ in seen] == [False, True, True, True]
    # The clean endpoint x_1 = x_t + (1 - t) v is zero-filled only before the
    # first prediction, so the very first call sees no self-conditioning.
    assert seen[0][1] == 0.0
    assert all(magnitude > 0.0 for _, magnitude in seen[1:])


def test_flow_matching_runner_honours_cancellation() -> None:
    plan = _linear_plan(num_steps=6)
    context = SamplingContext.create(torch.device("cuda"), seed=0)
    context.is_cancelled = lambda: context.step_index >= 2
    integrator = FlowMatchingIntegrator(
        config=FlowMatchingIntegratorConfig(),
        initial_value={"x": torch.zeros(1, 2, 3, device="cuda")},
    )

    with pytest.raises(SamplingCancelled):
        GenerativeRunner().run(
            integrator, plan, lambda model_input, time: {"x": torch.zeros(1, 2, 3, device="cuda")}, context
        )


@pytest.mark.parametrize("sampling_mode", ["vf", "vf_tsr"])
def test_rfproteina_sampler_matches_hand_rolled_loop(sampling_mode: str) -> None:
    """Driving the shared runner must reproduce RFProteína's original loop.

    The reference below is the loop the sampler used before it moved onto
    ``GenerativeRunner``. ``vf_tsr`` with a stochastic noise schedule also
    pins the order of the random draws, which the refactor could otherwise
    have permuted between modalities.
    """
    num_steps = 5
    config = RFProteinaSimulationConfig()
    for modality in (config.bb_ca, config.local_latents):
        modality.step.sampling_mode = sampling_mode

    latent_dim = 4
    mask = torch.tensor([[True] * 6 + [False] * 2], device="cuda")
    can_be_encoded = torch.tensor([[True] * 5 + [False] * 3], device="cuda")
    torch.manual_seed(7)
    velocities = [
        {
            "bb_ca": torch.randn(1, 8, 3, device="cuda"),
            "local_latents": torch.randn(1, 8, latent_dim, device="cuda"),
        }
        for _ in range(num_steps)
    ]

    def predict(state, times, self_conditioning, active, recycle_depth):
        del state, times, self_conditioning, active, recycle_depth
        step = predict.calls
        predict.calls += 1
        return {
            "bb_ca": {"v": velocities[step]["bb_ca"]},
            "local_latents": {"v": velocities[step]["local_latents"]},
        }

    predict.calls = 0

    sampler = RFProteinaProductSpaceSimulator(config, latent_dim=latent_dim)
    initial = {key: torch.zeros_like(value) for key, value in velocities[0].items()}
    schedules = {
        key: FlowMatchingSchedule(
            times=torch.linspace(0.1, 1.0, num_steps + 1, device="cuda"),
            noise_rate=torch.ones(num_steps, device="cuda"),
        )
        for key in initial
    }
    output = sampler.partial_simulation(
        predict,
        mask,
        torch.float32,
        initial,
        can_be_encoded=can_be_encoded,
        schedules=schedules,
        recycle_depths=[1] * num_steps,
        carry_self_condition=False,
        seed=1234,
        save_trajectory_every=2,
    )
    reference_generator = torch.Generator(device="cuda").manual_seed(1234)
    state = {key: value.clone() for key, value in initial.items()}
    modality_configs = {"bb_ca": config.bb_ca, "local_latents": config.local_latents}
    clean = {key: torch.zeros_like(value) for key, value in state.items()}
    trajectory_length = 0
    for step_index in range(num_steps):
        times = {modality: schedules[modality].times[step_index].expand(1) for modality in ("bb_ca", "local_latents")}
        next_state = {}
        for modality in ("bb_ca", "local_latents"):
            velocity = velocities[step_index][modality]
            clean[modality] = velocity_to_clean(state[modality], velocity, times[modality], mask)
            schedule = schedules[modality]
            next_state[modality] = velocity_flow_step(
                state[modality],
                velocity,
                times[modality],
                schedule.times[step_index + 1] - schedule.times[step_index],
                schedule.noise_rate[step_index],
                mask,
                modality_configs[modality].step,
                generator=reference_generator,
            )
        next_state["local_latents"] = next_state["local_latents"] * can_be_encoded.unsqueeze(-1).to(torch.float32)
        state = next_state
        if step_index % 2 == 0 or step_index == num_steps - 1:
            trajectory_length += 1

    for modality in ("bb_ca", "local_latents"):
        torch.testing.assert_close(output.state[modality], state[modality])
        torch.testing.assert_close(output.clean_prediction[modality], clean[modality])
    assert len(output.trajectory) == trajectory_length
    assert output.seed == 1234
    assert predict.calls == num_steps


def _centering_config(scope: str, group_keys: tuple[str, ...] = ()) -> RFProteinaSimulationConfig:
    config = RFProteinaSimulationConfig()
    reference = config.bb_ca.reference
    reference.stochastic_centering_scope = scope
    reference.stochastic_centering_group_keys = group_keys
    return config


def _draw_backbone(config: RFProteinaSimulationConfig, padding_mask, **kwargs):
    generator = torch.Generator(device="cuda")
    generator.manual_seed(5)
    matcher = RFProteinaProductSpaceFlowMatcher(config, latent_dim=4)
    return matcher.sample_noise(padding_mask, generator=generator, **kwargs)["bb_ca"]


def test_rfproteina_reference_scopes_differ_on_conditioned_tokens() -> None:
    """Only the ``all`` scope translates coordinate-conditioned tokens.

    Conditioned tokens are pinned to absolute coordinates, so moving them would
    break the very conditioning they carry. ``all`` is the exception that keeps
    the whole system rigid, which leaves those tokens where they started
    relative to the rest.
    """
    padding_mask = torch.ones(1, 8, dtype=torch.bool, device="cuda")
    coordinate_condition_mask = torch.tensor([[True] * 4 + [False] * 4], device="cuda")

    pinned = _draw_backbone(
        _centering_config("without_absolute_coords"), padding_mask, coordinate_condition_mask=coordinate_condition_mask
    )
    moved = _draw_backbone(_centering_config("all"), padding_mask, coordinate_condition_mask=coordinate_condition_mask)
    plain = _draw_backbone(_centering_config("without_absolute_coords"), padding_mask)

    # Offsetting everything is the same as having nothing to pin.
    torch.testing.assert_close(moved, plain)
    # The unconditioned tail sees the same offset either way; the conditioned
    # head only moves under ``all``.
    torch.testing.assert_close(pinned[:, 4:], moved[:, 4:])
    assert not torch.allclose(pinned[:, :4], moved[:, :4])


def test_rfproteina_per_group_centering_moves_groups_independently() -> None:
    """Each group gets its own translation, so chains move independently.

    Without this, every chain in a complex would share one offset and the model
    would never see two chains placed independently of one another.
    """
    padding_mask = torch.ones(1, 8, dtype=torch.bool, device="cuda")
    groups = {
        "chain_iid": torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]], device="cuda"),
    }
    grouped = _draw_backbone(_centering_config("per_group", ("chain_iid",)), padding_mask, groups=groups)
    shared = _draw_backbone(_centering_config("without_absolute_coords"), padding_mask)

    # Both draws consume the base noise and then one offset, so the first chain
    # lands exactly on the single-offset result and only the second diverges.
    torch.testing.assert_close(grouped[:, :4], shared[:, :4])
    difference = grouped[:, 4:] - shared[:, 4:]
    assert difference.abs().max() > 0
    # A translation, so every token in the chain shifts by the same vector.
    torch.testing.assert_close(difference, difference[:, :1].expand_as(difference))


def test_rfproteina_per_group_centering_requires_its_group_tensors() -> None:
    """A missing group tensor must name itself rather than silently no-op."""
    config = _centering_config("per_group", ("chain_iid",))
    padding_mask = torch.ones(1, 4, dtype=torch.bool, device="cuda")

    with pytest.raises(ValueError, match="chain_iid"):
        _draw_backbone(config, padding_mask, groups={"molecule_iid": None})


def test_rfproteina_per_group_scope_rejects_empty_group_keys() -> None:
    """Per-group centering without keys would silently degrade to one group."""
    with pytest.raises(ValidationError, match="per_group"):
        RFProteinaReferenceConfig(stochastic_centering_scope="per_group")


def test_rfproteina_reference_config_rejects_unknown_group_keys() -> None:
    with pytest.raises(ValidationError, match="entity_iid"):
        RFProteinaReferenceConfig(
            stochastic_centering_scope="per_group", stochastic_centering_group_keys=("entity_iid",)
        )


def test_rfproteina_extract_groups_reports_absent_tensors_as_none() -> None:
    """Absent keys stay in the mapping so a scope can report them by name."""
    coordinate_group = torch.full((1, 4, 37), -1, device="cuda")
    coordinate_group[:, :2, 3] = 2
    groups = extract_groups(
        {
            "condition_CoordinateGroup_1_atom": coordinate_group,
            "molecule_iid": torch.zeros(1, 4, dtype=torch.long, device="cuda"),
        }
    )

    assert set(groups) == set(GROUP_KEYS)
    assert groups["chain_iid"] is None
    # A token takes the highest coordinate group any of its atoms carries.
    torch.testing.assert_close(groups["coord_group"], torch.tensor([[2, 2, -1, -1]], device="cuda"))


def test_simulator_seed_is_reproducible_and_reported() -> None:
    config = RFProteinaSimulationConfig()
    simulator = RFProteinaProductSpaceSimulator(config, latent_dim=4)
    mask = torch.ones(1, 6, dtype=torch.bool, device="cuda")
    state = {key: torch.ones(1, 6, width, device="cuda") for key, width in (("bb_ca", 3), ("local_latents", 4))}

    def predict(state, times, clean, active, recycle_depth):
        return {key: {"v": torch.zeros_like(value)} for key, value in state.items()}

    schedules = {
        key: FlowMatchingSchedule(
            times=torch.linspace(0.1, 1.0, 4, device="cuda"), noise_rate=torch.ones(3, device="cuda")
        )
        for key in state
    }

    def run(seed):
        return simulator.partial_simulation(
            predict,
            mask,
            torch.float32,
            state,
            schedules=schedules,
            recycle_depths=[1] * 3,
            carry_self_condition=False,
            seed=seed,
        )

    first, second, other = run(99), run(99), run(100)
    assert first.seed == 99
    for key in state:
        torch.testing.assert_close(first.state[key], second.state[key])
        assert not torch.allclose(first.state[key], other.state[key])


def _small_trunk_config() -> RFProteinaTrunkConfig:
    return RFProteinaTrunkConfig(
        token_dim=32,
        pair_dim=16,
        condition_dim=8,
        latent_dim=4,
        num_layers=2,
        num_heads=4,
        trimul_hidden_dim=8,
        pair_write="sum",
        recycle_enabled=False,
        dtype="float32",
        pairwise_attention_backend="SDPA",
    )


def _small_decoder_config(**updates) -> RFProteinaDecoderConfig:
    values = {
        "token_dim": 32,
        "pair_dim": 16,
        "condition_dim": 8,
        "latent_dim": 4,
        "num_layers": 2,
        "num_heads": 4,
        "input_schema": "legacy",
        "num_residue_types": 20,
        "sequence_separation_bins": 127,
        "use_pair_bias": True,
        "dtype": "float32",
        "pairwise_attention_backend": "SDPA",
    }
    values.update(updates)
    return RFProteinaDecoderConfig(**values)


def _small_model() -> RFProteina:
    """The small float32 model with the deterministic simulation config that most model-level tests build."""
    return RFProteina(
        RFProteinaConfig(
            dtype="float32",
            trunk=_small_trunk_config(),
            decoder=_small_decoder_config(),
            simulation=_deterministic_simulation_config(),
        )
    )


def _small_encoder_config(**updates) -> RFProteinaEncoderConfig:
    values = {
        "token_dim": 32,
        "pair_dim": 16,
        "condition_dim": 8,
        "latent_dim": 4,
        "num_layers": 2,
        "num_heads": 4,
        "input_schema": "legacy",
        "num_residue_types": 20,
        "sequence_separation_bins": 127,
        "use_pair_bias": True,
        "dtype": "float32",
        "transformer_dtype": "float32",
        "pairwise_attention_backend": "SDPA",
        "precompute_bias": True,
    }
    values.update(updates)
    return RFProteinaEncoderConfig(**values)


def _native_static_features(mask: torch.Tensor) -> dict[str, torch.Tensor]:
    batch, tokens = mask.shape
    device = mask.device
    return {
        "padding_mask": mask,
        "token_type": torch.zeros(batch, tokens, dtype=torch.long, device=device),
        "atom37_mask": mask.unsqueeze(-1).expand(-1, -1, 37),
        "condition_CoordinateGroup_1_atom": torch.full((batch, tokens, 37), -1, dtype=torch.long, device=device),
        "condition_cath-label_1_residue": torch.full((batch, tokens, 3), -1, dtype=torch.long, device=device),
        "condition_index-group_1_token": torch.zeros(batch, tokens, dtype=torch.long, device=device),
        "molecule_iid": torch.zeros(batch, tokens, dtype=torch.long, device=device),
        "chain_iid": torch.zeros(batch, tokens, dtype=torch.long, device=device),
        "token_bond_path_length": torch.zeros(batch, tokens, tokens, dtype=torch.long, device=device),
    }


class _FixedHead(torch.nn.Module):
    """An output head that returns chosen values, whatever the features are."""

    def __init__(self, value: torch.Tensor) -> None:
        super().__init__()
        self.value = value

    def forward(self, single: torch.Tensor) -> torch.Tensor:
        return self.value.to(single.dtype)


class _DecoderPredictions(torch.nn.Module):
    """Fixed numerical predictions for layout tests."""

    num_residue_types = 33
    dtype = torch.float32

    def __init__(self) -> None:
        super().__init__()

    def forward(self, backbone_ca, local_latents, mask, **kwargs):
        del backbone_ca, local_latents, kwargs
        return {
            "coords": torch.zeros(*mask.shape, 37, 3),
            "sequence_logits": torch.zeros(*mask.shape, 33),
            "residue_type": torch.ones_like(mask, dtype=torch.long) * mask,
        }


def _model_with_decoder(decoder: torch.nn.Module) -> RFProteina:
    model = _small_model()
    model.decoder = decoder
    return model


@pytest.mark.parametrize("sliced", [False, True])
def test_decode_returns_presence_logits_in_original_token_layout(sliced: bool) -> None:
    class PresenceDecoder(_DecoderPredictions):
        def forward(self, backbone_ca, local_latents, mask, **kwargs):
            result = super().forward(backbone_ca, local_latents, mask, **kwargs)
            result["atom_presence_logits"] = backbone_ca[..., :1].expand(*mask.shape, 37).clone()
            return result

    model = _model_with_decoder(PresenceDecoder())
    model.config.decoder.use_atom_presence = True
    padding = torch.tensor([[True, True, True], [True, True, False], [True, True, True]])
    emit = torch.tensor([[True, False, True], [False, False, False], [False, True, False]]) if sliced else padding
    state = {"bb_ca": torch.arange(27).reshape(3, 3, 3).float(), "local_latents": torch.zeros(3, 3, 4)}
    decoded = model.decode(state, padding, can_be_encoded=emit)
    expected = state["bb_ca"][..., :1].expand(3, 3, 37)
    torch.testing.assert_close(decoded["atom_presence_logits"][emit], expected[emit])
    assert torch.isneginf(decoded["atom_presence_logits"][~emit]).all()


_ALA, _GLY, _TYR = 1, 8, 19
_BACKBONE = [0, 1, 2, 4]  # N, CA, C, O


def _encoder_setup(chemistry: bool = False) -> tuple[RFProteina, dict[str, torch.Tensor]]:
    """A small unified-vocabulary model over four tokens, the second fixed to GLY and its backbone.

    The decoder predicts TYR everywhere and denies every atom but the reference one.
    """
    mask = torch.ones(1, 4, dtype=torch.bool, device="cuda")
    static_features = _native_static_features(mask)
    residue_type = torch.tensor([[_ALA, _GLY, _TYR, _ALA]], device="cuda")
    atom_mask = get_residue_atom_mask(residue_type, 33, mask)
    coordinates = torch.randn(1, 4, 37, 3, device="cuda") * atom_mask.unsqueeze(-1)
    static_features.update(
        {
            "residue_type": residue_type,
            "atom37_mask": atom_mask,
            "can_be_encoded": mask.clone(),
            "coords_nm": coordinates,
        }
    )
    fixed = torch.zeros_like(atom_mask)
    fixed[0, 1, _BACKBONE] = True
    static_features["mask_coordinate_1_atom"] = fixed
    static_features["condition_coordinate_1_atom"] = torch.where(fixed.unsqueeze(-1), coordinates * 10, 0.0)
    static_features["condition_CoordinateGroup_1_atom"][0, 1, _BACKBONE] = 0
    static_features["mask_sequence_1_residue"] = torch.tensor([[False, True, False, False]], device="cuda")
    static_features["condition_sequence_1_residue"] = residue_type.clone()

    model = (
        RFProteina(
            RFProteinaConfig(
                dtype="float32",
                trunk=_small_trunk_config(),
                encoder=_small_encoder_config(
                    input_schema="unified",
                    num_residue_types=33,
                    sequence_separation_bins=64,
                    use_pair_bias=False,
                    precompute_bias=False,
                    **(
                        {
                            "atom_chemistry": True,
                            "num_token_kinds": 7,
                            "num_elements": 9,
                            "element_embedding_dim": 4,
                            "num_atom_charges": 11,
                            "atom_charge_embedding_dim": 6,
                        }
                        if chemistry
                        else {}
                    ),
                ),
                decoder=_small_decoder_config(
                    input_schema="unified", num_residue_types=33, use_pair_bias=False, use_atom_presence=True
                ),
                simulation=_deterministic_simulation_config(),
            )
        )
        .cuda()
        .eval()
    )
    init_module_weights(model)
    logits = torch.full((1, 4, 33), -5.0, device="cuda")
    logits[..., _TYR] = 5.0
    model.decoder.logit_linear = _FixedHead(logits)
    model.decoder.atom_presence_linear = _FixedHead(torch.full((1, 4, 37), -1.0, device="cuda"))
    return model, static_features


def test_rfproteina_encode_reads_the_chemistry_of_each_atom() -> None:
    model, static_features = _encoder_setup(chemistry=True)
    occupied = static_features["atom37_mask"]
    carbon = torch.where(occupied, 6, 0)
    nitrogen = carbon.clone()
    nitrogen[0, 1] = torch.where(occupied[0, 1], 7, 0)
    bonds = torch.zeros(1, 4, 37, 10, device="cuda")

    def encode(**chemistry):
        features = {**static_features, **chemistry}
        return model.encode(features, sample_latent=False).mean

    with_carbon = encode(ground_truth_element=carbon, charge=torch.zeros_like(carbon), incident_bond_type_counts=bonds)
    with_nitrogen = encode(
        ground_truth_element=nitrogen, charge=torch.zeros_like(carbon), incident_bond_type_counts=bonds
    )
    # Upstream's batch spells the element ground_truth_element; BioIR's own name reaches the encoder just the same.
    renamed = encode(atom37_element=nitrogen, atom37_charge=torch.zeros_like(carbon), incident_bond_type_counts=bonds)

    assert not torch.allclose(with_carbon[0, 1], with_nitrogen[0, 1])
    torch.testing.assert_close(with_nitrogen, renamed, atol=0, rtol=0)
    # A batch without chemistry still encodes, on default chemistry.
    assert torch.isfinite(encode()).all()


def _nucleic_static_features() -> dict[str, torch.Tensor]:
    """Build protein plus fixed RNA/DNA context in unified tensor space."""
    padding_mask = torch.ones(1, 4, dtype=torch.bool)
    static_features = _native_static_features(padding_mask)
    static_features["token_type"] = torch.tensor([[0, 1, 2, 2]])
    static_features["residue_type"] = torch.tensor([[1, 22, 27, 30]])
    static_features["can_be_encoded"] = torch.ones_like(padding_mask)
    static_features["atom37_mask"] = get_residue_atom_mask(
        static_features["residue_type"],
        33,
        padding_mask,
    )
    nucleic_mask = static_features["token_type"] > 0
    coordinate_mask = static_features["atom37_mask"] & nucleic_mask.unsqueeze(-1)
    static_features["mask_coordinate_1_atom"] = coordinate_mask
    coordinate_values = torch.zeros(1, 4, 37, 3)
    coordinate_values[coordinate_mask] = torch.arange(
        int(coordinate_mask.sum()) * 3,
        dtype=torch.float32,
    ).reshape(-1, 3)
    static_features["condition_coordinate_1_atom"] = coordinate_values
    static_features["mask_sequence_1_residue"] = nucleic_mask
    static_features["condition_sequence_1_residue"] = static_features["residue_type"].clone()
    return static_features


def test_rfproteina_latest_schema_consumes_na_secondary_structure_conditions() -> None:
    static_features = _nucleic_static_features()
    static_features["na_ss_state"] = torch.tensor([[0, 1, 2, 0]])
    static_features["na_ss_state_mask"] = torch.tensor([[False, True, False, False]])
    static_features["na_ss_pair"] = torch.zeros(1, 4, 4)
    static_features["na_ss_pair"][0, 1, 2] = 1
    static_features["na_ss_pair_mask"] = torch.zeros(1, 4, 4, dtype=torch.bool)
    static_features["na_ss_pair_mask"][0, 1, 2] = True
    model = RFProteina(
        RFProteinaConfig(
            dtype="float32",
            trunk=_small_trunk_config(),
            decoder=_small_decoder_config(num_residue_types=33),
            simulation=_deterministic_simulation_config(),
        )
    )
    model = model.cuda()
    static_features = {name: value.cuda() for name, value in static_features.items()}

    state = {
        "bb_ca": torch.zeros(1, 4, 3, device="cuda"),
        "local_latents": torch.zeros(1, 4, 4, device="cuda"),
    }
    times = {"bb_ca": torch.zeros(1, device="cuda"), "local_latents": torch.zeros(1, device="cuda")}
    self_conditioning = {name: torch.zeros_like(value) for name, value in state.items()}
    projection_inputs = {}

    def capture(name):
        def hook(_module, args):
            projection_inputs[name] = args[0]

        return hook

    handle = model.representation_builder.single_projection.register_forward_pre_hook(capture("single"))
    model.representation_builder(
        static_features,
        state,
        times,
        self_conditioning,
        False,
        static_features["padding_mask"],
    )
    handle.remove()
    # The pair kernel reads the nucleic-acid pair channels as the last two prepared scalars.
    projection_inputs["pair"] = model.representation_builder.prepare(static_features).pair_features.scalars

    config = model.config.representation
    na_state_offset = (
        3
        + config.latent_dim
        + config.token_type_embedding_dim
        + config.num_conditional_residue_types
        + 2 * 37 * 4
        + 37
        + config.secondary_structure_embedding_dim
        + 2 * 37
        + 37
        + 2 * 37
    )
    expected_state = torch.stack(
        (static_features["na_ss_state"].float(), static_features["na_ss_state_mask"].float()),
        dim=-1,
    )
    torch.testing.assert_close(projection_inputs["single"][..., na_state_offset : na_state_offset + 2], expected_state)
    torch.testing.assert_close(
        projection_inputs["pair"][..., -2:],
        torch.stack(
            (static_features["na_ss_pair"], static_features["na_ss_pair_mask"].float()),
            dim=-1,
        ),
    )


def test_cuda_schedule_resolves_host_times_during_validation() -> None:
    times = torch.tensor([1.0, 0.5, 0.25], device="cuda")
    schedule = FlowMatchingSchedule(times=times, noise_rate=times[1:])
    unset_noise = FlowMatchingSchedule(times=times, noise_rate=None)
    with torch.inference_mode():
        _ = schedule.delta_times
        _ = unset_noise.zero_noise_rate
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        assert schedule.host_times == (1.0, 0.5, 0.25)
        assert schedule.host_delta_times == (-0.5, -0.25)
        assert schedule.host_noise_rates == (0.5, 0.25)
        assert unset_noise.host_noise_rates == (0.0, 0.0)
        assert schedule.delta_times.shape == (2,)
        assert unset_noise.zero_noise_rate.shape == ()
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    # Cached tensors accessed under inference_mode remain usable with autograd.
    x = torch.ones(2, device="cuda", requires_grad=True)
    ((x * schedule.delta_times[0]) + unset_noise.zero_noise_rate).sum().backward()
    assert x.grad is not None
    with pytest.raises(ValueError, match="nonnegative"):
        FlowMatchingSchedule(times=times, noise_rate=-times[1:])


def test_rfproteina_velocity_trunk_cudagraph_matches_eager() -> None:
    """Graphing the velocity trunk must not change the rollout.

    The trunk sees identical shapes on every sampling step, so one capture
    serves the whole rollout. The run must be long enough to get past the
    tracker's warmup thresholds, otherwise this would silently only exercise
    the eager fallback -- hence the explicit capture assertion.
    """
    trunk = _small_trunk_config()
    sampling = _deterministic_simulation_config()
    mask = torch.tensor([[True] * 8 + [False] * 2], device="cuda")
    torch.manual_seed(3)
    single = torch.randn(1, 10, trunk.token_dim, device="cuda")
    pair = torch.randn(1, 10, 10, trunk.pair_dim, device="cuda")
    condition = torch.randn(1, 10, trunk.condition_dim, device="cuda")

    def build_representations(state, times, self_conditioning, active):
        del state, times, self_conditioning, active
        return RFProteinaRepresentations(single=single, pair=pair, condition=condition)

    def build_model() -> RFProteina:
        torch.manual_seed(11)
        model = (
            RFProteina(
                RFProteinaConfig(dtype="float32", trunk=trunk, decoder=_small_decoder_config(), simulation=sampling)
            )
            .cuda()
            .eval()
        )
        init_module_weights(model)
        return model

    eager = build_model()
    eager.reset_graphs()
    graphed = build_model()
    graphed.optimize(
        {
            "velocity_model": AcceleratedConfig(
                backend=BackendType.TORCH,
                default=BaseConfig(
                    graph_optimization_config=CUDAGraphOptimizationConfig(
                        graph_optimization_mode=(GraphOptimizationMode.CUDA_GRAPH_VIA_TORCH),
                        # GRAPH_VERIFIED is only reachable when the runtime is
                        # asked to verify; the default leaves capture at
                        # GRAPH_CAPTURED. Assert the stronger state and enable
                        # the check that produces it.
                        verify_capture=True,
                    )
                ),
            )
        }
    )

    reference = _run_model(eager, mask, build_representations, seed=5)
    captured = _run_model(graphed, mask, build_representations, seed=5)

    tracker = graphed.velocity_model.trunk_graph.tracker
    assert isinstance(tracker, CUDAGraphOptimizationTracker)
    states = list(tracker.graph_state_by_key.values())
    assert len(states) == 1, "one shape across the rollout means one graph, whatever its depths"
    assert states[0].preparation_state == CUDAGraphPreparationState.GRAPH_VERIFIED
    assert not tracker.fallback_to_eager_by_key, "captured, not run eagerly"

    for modality in ("bb_ca", "local_latents"):
        torch.testing.assert_close(captured.state[modality], reference.state[modality], atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("loader", ["state_dicts", "example"])
def test_rfproteina_default_graphs_match_eager_with_released_weights(loader: str) -> None:
    """The default loader captures a real trunk and preserves seeded designs bit for bit."""
    flow = resolve_rfproteina_checkpoint()
    autoencoder = resolve_rfproteina_autoencoder_checkpoint()
    if flow is None or not flow.is_file() or autoencoder is None or not autoencoder.is_file():
        pytest.skip("RFPROTEINA_LDM_CKPT and RFPROTEINA_AE_CKPT are not set to the released checkpoints")
    if loader == "example":
        model = load_model(flow, autoencoder)
    else:
        model = RFProteina.from_reference_state_dicts(
            load_rfproteina_checkpoint_state(flow),
            load_rfproteina_checkpoint_state(autoencoder),
            simulation_config=RFProteinaSimulationConfig(),
            device="cuda",
        )
    assert model.graph_status()["enabled"]
    features = _native_static_features(torch.ones(1, 16, dtype=torch.bool, device="cuda"))
    for token in representation_builder_module.SEQUENCE_PROBABILITY_TOKENS:
        features[f"condition_sequence-probability-{token}_1_residue"] = torch.full((1, 16), torch.nan, device="cuda")
    with torch.inference_mode():
        first = _run_model(model, features["padding_mask"], static_features=features, seed=42)
        replay = _run_model(model, features["padding_mask"], static_features=features, seed=42)
        status = model.graph_status()
        assert status["captured"] == 1, status
        assert status["fallback"] == 0, status
        model.reset_graphs()
        eager = _run_model(model, features["padding_mask"], static_features=features, seed=42)
    for output in (first, replay):
        for modality in ("bb_ca", "local_latents"):
            assert torch.equal(output.state[modality], eager.state[modality]), modality
        decoded = model.decode(output.state, features["padding_mask"])
        reference = model.decode(eager.state, features["padding_mask"])
        for name in decoded:
            assert torch.equal(decoded[name], reference[name]), name


def test_rfproteina_trunk_graph_default_and_opt_out() -> None:
    """Each config owns one bounded cache and callers can choose eager execution."""
    from bionemo_ir.models.rfproteina.config import trunk_graph_max_tokens

    config = _small_trunk_config()
    policy = config.graph_optimization_config
    assert policy is not None
    # A raw-feature caller can request the final pair separately from recycled passes.
    assert policy.num_graphs_max_for_this_module == 2
    assert policy.input_routing_config.input_acceptance_dims[0].dim_len_max == trunk_graph_max_tokens()
    assert _small_trunk_config().graph_optimization_config is not policy
    model = RFProteina(
        RFProteinaConfig(
            dtype="float32",
            trunk=config.model_copy(update={"graph_optimization_config": None}),
            decoder=_small_decoder_config(),
        )
    )
    assert model.graph_status()["enabled"] is False


@pytest.mark.parametrize(("over_cap", "captures"), [(False, 1), (True, 0)])
def test_rfproteina_default_graph_cap_applies_after_token_padding(over_cap: bool, captures: int) -> None:
    """Alignment past the device-resolved default cap must take the eager path."""
    from bionemo_ir.models.rfproteina.config import trunk_graph_max_tokens

    cap = trunk_graph_max_tokens()
    aligned_at_cap = (cap // 8) * 8
    tokens = aligned_at_cap + 1 if over_cap else aligned_at_cap
    trunk = _small_trunk_config()
    model = RFProteina(RFProteinaConfig(dtype="float32", trunk=trunk, decoder=_small_decoder_config())).cuda().eval()
    init_module_weights(model)
    with torch.inference_mode():
        model.velocity_model(
            single=torch.randn(1, tokens, trunk.token_dim, device="cuda"),
            pair=torch.randn(1, tokens, tokens, trunk.pair_dim, device="cuda"),
            condition=torch.randn(1, tokens, trunk.condition_dim, device="cuda"),
            padding_mask=torch.ones(1, tokens, dtype=torch.bool, device="cuda"),
        )
    status = model.graph_status()
    assert status["captured"] == captures, status
    assert status["fallback"] == 0, status


def test_rfproteina_kf_trunk_cudagraph_replays_are_stable() -> None:
    """A graphed KF trunk must replay the same answer every time, and match eager.

    The sibling test above runs a float32 trunk too narrow for the fused TriMul
    KF chain, so it exercises the regular path only. This one picks widths the
    KF configs ship for and turns on token padding, which is what selects the
    chain.

    This covers KF-path graph parity, not launch-ordering races: those depend
    on timing, so a small trunk can pass while a wide one fails. The invariant
    that keeps them away lives in
    ``tests/ops/test_trimul_kf.py::test_source_kernels_never_request_programmatic_dependent_launch``.
    """
    trunk = _small_trunk_config().model_copy(
        update={"dtype": "bfloat16", "pair_dim": 32, "trimul_hidden_dim": 32, "enable_token_pad": True}
    )
    sampling = _deterministic_simulation_config()
    mask = torch.ones(1, 16, dtype=torch.bool, device="cuda")
    torch.manual_seed(5)
    single = torch.randn(1, 16, trunk.token_dim, device="cuda", dtype=torch.bfloat16)
    pair = torch.randn(1, 16, 16, trunk.pair_dim, device="cuda", dtype=torch.bfloat16)
    condition = torch.randn(1, 16, trunk.condition_dim, device="cuda", dtype=torch.bfloat16)

    def build_representations(state, times, self_conditioning, active):
        del state, times, self_conditioning, active
        return RFProteinaRepresentations(single=single, pair=pair, condition=condition)

    def build_model() -> RFProteina:
        torch.manual_seed(11)
        model = (
            RFProteina(
                RFProteinaConfig(dtype="bfloat16", trunk=trunk, decoder=_small_decoder_config(), simulation=sampling)
            )
            .cuda()
            .eval()
        )
        init_module_weights(model)
        return model

    eager = build_model()
    eager.reset_graphs()
    if not any(isinstance(module, TriangleMultiplicationNode) and module.kf_available for module in eager.modules()):
        pytest.skip("the fused TriMul KF chain does not ship for this GPU or these widths")

    graphed = build_model()
    graphed.configure_graphs(capacity=4, verify_capture=True)

    reference = _run_model(eager, mask, build_representations, seed=5)
    first = _run_model(graphed, mask, build_representations, seed=5)
    second = _run_model(graphed, mask, build_representations, seed=5)

    status = graphed.graph_status()
    assert status["captured"] >= 1, "the trunk must replay from a graph, not run eagerly"
    assert status["fallback"] == 0, f"capture fell back to eager: {status}"

    for modality in ("bb_ca", "local_latents"):
        assert torch.equal(first.state[modality], second.state[modality]), (
            f"two replays of the same input disagree on {modality}"
        )
        torch.testing.assert_close(first.state[modality], reference.state[modality], atol=1e-5, rtol=1e-4)


def test_rfproteina_model_level_sampling_smoke() -> None:
    trunk = _small_trunk_config()
    sampling = _deterministic_simulation_config()
    model = RFProteina(
        RFProteinaConfig(dtype="float32", trunk=trunk, decoder=_small_decoder_config(), simulation=sampling)
    ).cuda()
    init_module_weights(model)
    mask = torch.tensor([[True] * 8 + [False] * 2], device="cuda")
    single = torch.randn(1, 10, trunk.token_dim, device="cuda")
    pair = torch.randn(1, 10, 10, trunk.pair_dim, device="cuda")
    condition = torch.randn(1, 10, trunk.condition_dim, device="cuda")
    active_flags: list[bool] = []

    def build_representations(state, times, self_conditioning, active):
        del state, times, self_conditioning
        active_flags.append(active)
        return RFProteinaRepresentations(single=single, pair=pair, condition=condition)

    output = _run_model(model, mask, build_representations)
    assert output.state["bb_ca"].shape == (1, 10, 3)
    assert output.state["local_latents"].shape == (1, 10, 4)
    assert torch.isfinite(output.state["bb_ca"]).all()
    assert torch.isfinite(output.state["local_latents"]).all()
    decoded = model.decode(output.state, mask)
    assert decoded["coords"].shape == (1, 10, 37, 3)
    assert decoded["sequence_logits"].shape == (1, 10, 20)
    assert decoded["residue_type"].shape == (1, 10)
    assert active_flags == [False, True, True, True]


@pytest.mark.parametrize(
    ("motif_positions", "is_unindexed_context"),
    [((1, 2), False), ((6, 7), True)],
    ids=["indexed", "unindexed-context"],
)
def test_rfproteina_model_native_motif_prediction_smoke(
    motif_positions: tuple[int, int],
    is_unindexed_context: bool,
) -> None:
    trunk = _small_trunk_config()
    model = RFProteina(
        RFProteinaConfig(
            dtype="float32",
            trunk=trunk,
            decoder=_small_decoder_config(),
            simulation=_deterministic_simulation_config(),
        )
    ).cuda()
    init_module_weights(model)
    mask = torch.tensor([[True] * 8 + [False] * 2], device="cuda")
    static_features = _native_static_features(mask)
    coordinate_mask = torch.zeros(1, 10, 37, dtype=torch.bool, device="cuda")
    coordinate_mask[:, motif_positions, 36] = True
    static_features["mask_coordinate_1_atom"] = coordinate_mask
    static_features["condition_coordinate_1_atom"] = torch.randn(1, 10, 37, 3, device="cuda")
    sequence_mask = torch.zeros_like(mask)
    sequence_mask[:, motif_positions] = True
    static_features["mask_sequence_1_residue"] = sequence_mask
    static_features["condition_sequence_1_residue"] = torch.full((1, 10), 5, dtype=torch.long, device="cuda")
    index_mask = torch.ones(1, 10, 37, dtype=torch.bool, device="cuda")
    if is_unindexed_context:
        index_mask[:, motif_positions] = False
    static_features["mask_index_1_residue"] = index_mask

    output = _run_model(model, mask, static_features=static_features, seed=17)
    assert output.seed == 17
    assert output.insertion_logits is not None
    assert output.insertion_logits.shape == (1, 10, 10)
    assert torch.isfinite(output.insertion_logits).all()
    pair_mask = mask.unsqueeze(-1) & mask.unsqueeze(-2)
    assert torch.count_nonzero(output.insertion_logits[~pair_mask]) == 0
    decoded = model.decode(output.state, mask)
    assert decoded["coords"].shape == (1, 10, 37, 3)
    assert decoded["sequence_logits"].shape == (1, 10, 20)
    assert torch.isfinite(decoded["coords"]).all()
    assert torch.isfinite(decoded["sequence_logits"]).all()


def test_rfproteina_resolves_motif_runtime_masks_from_static_features() -> None:
    model = _small_model()
    mask = torch.tensor([[True, True, True, True, False]])
    static_features = _native_static_features(mask)
    static_features["can_be_encoded"] = torch.tensor([[True, False, True, True, True]])
    static_features["has_known_index"] = torch.tensor([[True, True, False, True, True]])
    coordinate_mask = torch.zeros(1, 5, 37, dtype=torch.bool)
    coordinate_mask[0, 1, 36] = True
    coordinate_mask[0, 4, 0] = True
    static_features["mask_coordinate_1_atom"] = coordinate_mask

    recorder = _MaskRecordingSampler()
    model.simulator = recorder
    _run_model(model, mask, static_features=static_features)

    torch.testing.assert_close(
        recorder.can_be_encoded,
        torch.tensor([[True, False, False, True, False]]),
    )
    torch.testing.assert_close(
        recorder.coordinate_condition_mask,
        torch.tensor([[False, True, False, False, False]]),
    )

    static_features["mask_coordinate_1_atom"] = torch.zeros(1, 5, 36, dtype=torch.bool)
    with pytest.raises(ValueError, match="mask_coordinate_1_atom"):
        _run_model(model, mask, static_features=static_features)


class _MaskRecordingSampler:
    """Stands in for the sampler and keeps the masks the model hands it."""

    group_keys = frozenset()

    def __init__(self) -> None:
        self.padding_mask = None
        self.can_be_encoded = None
        self.coordinate_condition_mask = None

    def partial_simulation(self, predict, padding_mask, dtype, **kwargs):
        del predict, dtype
        self.padding_mask = padding_mask
        self.can_be_encoded = kwargs["can_be_encoded"]
        self.coordinate_condition_mask = kwargs["coordinate_condition_mask"]
        state = {"bb_ca": torch.zeros(*padding_mask.shape, 3), "local_latents": torch.zeros(*padding_mask.shape, 4)}
        return RFProteinaSimulationOutput(
            state=state, clean_prediction=state, insertion_logits=None, trajectory=[], seed=kwargs["seed"]
        )


def test_rfproteina_flow_backbone_mask_is_the_rollout_mask_and_narrows_latents() -> None:
    """A conditioning-only token stays a real token for the trunk but leaves the rollout.

    The sampler takes its generated-token mask where it takes the padding mask, and latents are emitted
    only where the backbone is, so a caller that supplies one mask cannot leave the other disagreeing.
    """
    model = _small_model()
    mask = torch.tensor([[True, True, True, True, False]])
    static_features = _native_static_features(mask)
    static_features["flow_backbone_mask"] = torch.tensor([[True, False, True, True, True]])
    recorder = _MaskRecordingSampler()
    model.simulator = recorder

    _run_model(model, mask, static_features=static_features)

    # Token 1 only conditions; token 4 is padding, which the backbone mask cannot bring back.
    torch.testing.assert_close(recorder.padding_mask, torch.tensor([[True, False, True, True, False]]))
    torch.testing.assert_close(recorder.can_be_encoded, torch.tensor([[True, False, True, True, False]]))

    del static_features["flow_backbone_mask"]
    _run_model(model, mask, static_features=static_features)
    torch.testing.assert_close(recorder.padding_mask, mask)
    torch.testing.assert_close(recorder.can_be_encoded, mask)

    static_features["flow_backbone_mask"] = torch.ones(1, 4, dtype=torch.bool)
    with pytest.raises(ValueError, match="flow_backbone_mask"):
        model.partial_simulation(static_features, {}, ts={}, gt={}, recycle_depths=[])


class _EmitMaskRecordingHeads(torch.nn.Module):
    """A frontend readout that emits zero velocity and keeps the emit masks the model hands it."""

    requires_pair = False

    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.seen: list[dict[str, torch.Tensor]] = []

    def forward(self, single, pair, padding_mask, emit_masks=None):
        del pair, padding_mask
        self.seen.append({name: mask.clone() for name, mask in emit_masks.items()})
        batch, tokens = single.shape[:2]
        return {
            "bb_ca": {"v": single.new_zeros(batch, tokens, 3)},
            "local_latents": {"v": single.new_zeros(batch, tokens, self.latent_dim)},
        }


class _FixedFeatureBuilder(torch.nn.Module):
    """Hands the trunk fixed features, so a rollout reaches its readout without the native feature plumbing."""

    output_dtype = torch.float32
    pair_adaln_dtype = torch.bfloat16

    def __init__(self, representations: RFProteinaRepresentations) -> None:
        super().__init__()
        self.representations = representations

    def prepare(self, static_features, padding_mask):
        return object()

    def forward(self, **kwargs):
        return self.representations


def test_rfproteina_heads_get_the_masks_the_sampler_integrates_with() -> None:
    """A host that does not narrow its own masks still gets a readout that agrees with the rollout.

    The host marks a conditioning-only token, an atomized token and a token of unknown index as emitting
    latents, and marks a padded token as generated. The sampler drops each of them, so a readout that took the
    raw features would emit velocity for tokens the rollout holds at zero.
    """
    model = _small_model().cuda()
    init_module_weights(model)
    trunk, tokens = model.config.trunk, 6
    mask = torch.tensor([[True, True, True, True, True, False]], device="cuda")
    features = _native_static_features(mask)
    features["token_type"][0, 2] = ATOMIZED_TOKEN_TYPE
    features["flow_backbone_mask"] = torch.tensor([[True, False, True, True, True, True]], device="cuda")
    features["can_be_encoded"] = torch.ones(1, tokens, dtype=torch.bool, device="cuda")
    features["has_known_index"] = torch.tensor([[True, True, True, False, True, True]], device="cuda")
    heads = _EmitMaskRecordingHeads(trunk.latent_dim)
    model.velocity_model.heads = heads
    model.representation_builder = _FixedFeatureBuilder(
        RFProteinaRepresentations(
            single=torch.randn(1, tokens, trunk.token_dim, device="cuda"),
            pair=torch.randn(1, tokens, tokens, trunk.pair_dim, device="cuda"),
            condition=torch.randn(1, tokens, trunk.condition_dim, device="cuda"),
        )
    )
    sampler_masks: dict[str, torch.Tensor] = {}
    simulate = model.simulator.partial_simulation

    def spy(**kwargs):
        sampler_masks.update(generated=kwargs["padding_mask"], latents=kwargs["can_be_encoded"])
        return simulate(**kwargs)

    model.simulator.partial_simulation = spy
    _run_model(model, mask, static_features=features)

    generated = torch.tensor([[True, False, True, True, True, False]], device="cuda")
    latents = torch.tensor([[True, False, False, False, True, False]], device="cuda")
    assert heads.seen, "the rollout never reached the readout"
    for emit_masks in heads.seen:
        torch.testing.assert_close(emit_masks["bb_ca"], sampler_masks["generated"])
        torch.testing.assert_close(emit_masks["local_latents"], sampler_masks["latents"])
        torch.testing.assert_close(emit_masks["bb_ca"], generated)
        torch.testing.assert_close(emit_masks["local_latents"], latents)


def test_rfproteina_reference_state_centers_over_the_generated_tokens_only() -> None:
    config = RFProteinaSimulationConfig()
    config.bb_ca.reference.zero_com_noise = True
    config.bb_ca.reference.stochastic_centering_mode = "none"  # the offset would move the centre on purpose
    generated = torch.tensor([[True, False, True, True, True, True, False]], device="cuda")
    generator = torch.Generator(device="cuda")
    generator.manual_seed(7)

    state = RFProteinaProductSpaceFlowMatcher(config, 4).sample_noise(generated, generator=generator)

    assert (state["bb_ca"][:, ~generated[0]] == 0).all(), "a conditioning-only token starts at the origin"
    torch.testing.assert_close(
        state["bb_ca"][0, generated[0]].mean(0), torch.zeros(3, device="cuda"), atol=1e-6, rtol=0
    )


def test_rfproteina_conditioning_only_tokens_hold_zero_state_through_a_rollout() -> None:
    trunk = _small_trunk_config()
    sampling = _deterministic_simulation_config()
    sampling.bb_ca.reference.zero_com_noise = True
    model = RFProteina(
        RFProteinaConfig(dtype="float32", trunk=trunk, decoder=_small_decoder_config(), simulation=sampling)
    ).cuda()
    init_module_weights(model)
    tokens, conditioning_only = 6, 2
    mask = torch.ones(1, tokens, dtype=torch.bool, device="cuda")
    generated = mask.clone()
    generated[0, conditioning_only] = False
    single = torch.randn(1, tokens, trunk.token_dim, device="cuda")
    pair = torch.randn(1, tokens, tokens, trunk.pair_dim, device="cuda")
    condition = torch.randn(1, tokens, trunk.condition_dim, device="cuda")
    seen: list[dict[str, torch.Tensor]] = []

    def build_representations(state, times, self_conditioning, active):
        del times, self_conditioning, active
        seen.append({name: value.clone() for name, value in state.items()})
        return RFProteinaRepresentations(single=single, pair=pair, condition=condition)

    held = _run_model(
        model, mask, build_representations, static_features={"padding_mask": mask, "flow_backbone_mask": generated}
    )
    held_states, seen[:] = list(seen), []
    free = _run_model(model, mask, build_representations, static_features={"padding_mask": mask})

    assert len(held_states) == 4
    for snapshot in held_states:
        # The trunk is handed every token on every step, and the held one never leaves the origin.
        assert snapshot["bb_ca"].shape == (1, tokens, 3)
        assert (snapshot["bb_ca"][0, conditioning_only] == 0).all()
        assert (snapshot["local_latents"][0, conditioning_only] == 0).all()
        assert (snapshot["bb_ca"][0, generated[0]] != 0).any()
    torch.testing.assert_close(
        held_states[0]["bb_ca"][0, generated[0]].mean(0), torch.zeros(3, device="cuda"), atol=1e-6, rtol=0
    )
    assert (held.state["bb_ca"][0, conditioning_only] == 0).all()
    assert model.decode(held.state, mask)["coords"].shape == (1, tokens, 37, 3)
    # Without the mask the same token is drawn and integrated like any other, so the check above can fail.
    assert (seen[0]["bb_ca"][0, conditioning_only] != 0).any()
    assert (free.state["bb_ca"][0, conditioning_only] != 0).any()


def _unified_builder_inputs(
    simulation: RFProteinaSimulationConfig | None = None, **representation: bool | str
) -> tuple[RFProteina, dict[str, torch.Tensor], dict, dict, dict, torch.Tensor]:
    """A recycling model whose builder has the unified checkpoints' sequence-probability schema and remaining-pass
    conditioning, and one step's inputs: two designs of different lengths, with populated coordinate groups.
    ``representation`` overrides builder settings, such as the chirality alignment."""
    trunk = _small_trunk_config().model_copy(update={"dtype": "bfloat16", "recycle_enabled": True})
    model = RFProteina(
        RFProteinaConfig(
            dtype="bfloat16",
            trunk=trunk,
            representation=RFProteinaRepresentationConfig(
                **{
                    "latent_dim": trunk.latent_dim,
                    "input_schema": "sequence_probability",
                    "recycle_conditioning": "recycle_remaining",
                    "dtype": "float32",
                    "pair_adaln_dtype": "bfloat16",
                    **representation,
                }
            ),
            decoder=_small_decoder_config(),
            **({} if simulation is None else {"simulation": simulation}),
        )
    ).cuda()
    mask = torch.tensor([[True] * 6 + [False] * 2, [True] * 5 + [False] * 3], device="cuda")
    batch, tokens = mask.shape
    static = _native_static_features(mask)
    for token in representation_builder_module.SEQUENCE_PROBABILITY_TOKENS:
        static[f"condition_sequence-probability-{token}_1_residue"] = torch.full(
            (batch, tokens), torch.nan, device="cuda"
        )
    static["condition_sequence-probability-ALA_1_residue"][:, :2] = 0.5
    groups = static["condition_CoordinateGroup_1_atom"]
    groups[:, 0, :3] = 2
    groups[:, 2, 1] = 5
    groups[1, 4, 0] = 0
    state = {
        "bb_ca": torch.randn(batch, tokens, 3, device="cuda"),
        "local_latents": torch.randn(batch, tokens, trunk.latent_dim, device="cuda"),
    }
    times = {
        "bb_ca": torch.tensor([0.25, 0.75], device="cuda"),
        "local_latents": torch.tensor([0.5, 0.125], device="cuda"),
    }
    self_conditioning = {name: torch.zeros_like(value) for name, value in state.items()}
    return model, static, state, times, self_conditioning, mask


def test_a_step_on_prepared_static_parts_matches_a_full_build_and_never_waits_on_the_device() -> None:
    """A design's static track parts make a step's tracks bit for bit what a build from the features alone makes.

    The step reads the coordinate groups' distinct labels from the parts, so it draws the same permutation and never
    synchronizes with the device; its condition stack, one per trunk pass, is the one built from the features.
    """
    model, static, state, times, self_conditioning, mask = _unified_builder_inputs()
    builder = model.representation_builder
    with torch.inference_mode():
        parts = builder.prepare(static, mask)
        torch.manual_seed(5)
        expected = builder(static, state, times, self_conditioning, False, mask)
        expected_stack = builder.condition_stack(static, times, mask, 3)
        torch.manual_seed(5)
        torch.cuda.set_sync_debug_mode("error")
        try:
            reused = builder(static, state, times, self_conditioning, False, mask, parts=parts, recycle_depth=3)
        finally:
            torch.cuda.set_sync_debug_mode("default")

    assert parts.coordinate_groups.counts == (2, 3)
    for track in ("single", "pair"):
        assert torch.equal(getattr(reused, track), getattr(expected, track)), track
    assert torch.equal(reused.condition, expected_stack)
    assert torch.equal(expected_stack[0], expected.condition)


@pytest.mark.parametrize("frames", [False, True], ids=["no-frames", "frames"])
def test_noise_aligned_chirality_finds_its_frames_once_per_rollout(frames: bool) -> None:
    """A step aligns chirality with the frames its rollout found once, bit for bit as a build from the features
    alone does. Without a frame the chirality is static, so the step never waits on the device."""
    model, static, state, times, self_conditioning, mask = _unified_builder_inputs(noise_align_chirality=True)
    batch, tokens = mask.shape
    slots = 6
    static["chirality"] = torch.randn(batch, tokens, 3 * slots, device="cuda")
    frame_atoms = torch.full((batch, tokens, slots, 8), -1, dtype=torch.long, device="cuda")
    owners = torch.full((batch, tokens, slots), -1, dtype=torch.long, device="cuda")
    if frames:
        # A stereocentre at token 0 whose neighbours, tokens 1 to 3, carry slot 0.
        frame_atoms[0, 0, 0, :5] = torch.tensor([0, 0, 1, 2, 3])
        owners[0, 1:4, 0] = 0
    static.update(chiral_frame_atoms=frame_atoms, chiral_slot_owner=owners)
    builder = model.representation_builder
    with torch.inference_mode():
        parts = builder.prepare(static, mask)
        torch.manual_seed(5)
        expected = builder(static, state, times, self_conditioning, False, mask)
        torch.manual_seed(5)
        torch.cuda.set_sync_debug_mode("default" if frames else "error")
        try:
            from bionemo_ir._torch.modules.rfproteina import chirality as chirality_module

            with patch.object(
                chirality_module, "prepare_chirality", side_effect=AssertionError("reprepared chirality")
            ):
                reused = builder(static, state, times, self_conditioning, False, mask, parts=parts)
        finally:
            torch.cuda.set_sync_debug_mode("default")

    assert (parts.chirality is None) == frames
    assert parts.chiral_frames[0].numel() == int(frames)
    for track in ("single", "pair", "condition"):
        assert torch.equal(getattr(reused, track), getattr(expected, track)), track


@pytest.mark.parametrize("prepared_training", [False, True])
@pytest.mark.parametrize("call_training", [False, True])
def test_prepared_coordinate_groups_follow_current_feature_mode(prepared_training: bool, call_training: bool) -> None:
    model, static, state, times, self_conditioning, mask = _unified_builder_inputs()
    builder = model.representation_builder.train(prepared_training)
    with torch.inference_mode():
        parts = builder.prepare(static, mask)
        builder.train(call_training)
        torch.manual_seed(19)
        expected = builder(static, state, times, self_conditioning, False, mask)
        expected_rng = torch.cuda.get_rng_state()
        torch.manual_seed(19)
        actual = builder(static, state, times, self_conditioning, False, mask, parts=parts)
        assert torch.equal(torch.cuda.get_rng_state(), expected_rng)
    for track in ("single", "pair", "condition"):
        torch.testing.assert_close(getattr(actual, track), getattr(expected, track), rtol=0, atol=0)


@pytest.mark.parametrize("grad_enabled", [False, True])
def test_bf16_feature_projections_match_native_autocast(grad_enabled: bool) -> None:
    model, static, state, times, self_conditioning, mask = _unified_builder_inputs(factory_norm="rms_norm")
    reference = model.representation_builder.eval()
    builder = (
        representation_builder_module.RFProteinaRepresentationBuilder(
            reference.config.model_copy(update={"projection_dtype": "bfloat16"}), model.config.trunk
        )
        .cuda()
        .eval()
    )
    builder.load_state_dict(reference.state_dict(), strict=True)
    with torch.set_grad_enabled(grad_enabled):
        expected_parts = reference.prepare(static, mask)
        parts = builder.prepare(static, mask)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            expected_single = reference._single(static, state, self_conditioning, False, mask, expected_parts)
            expected_condition = reference._condition(static, times, mask)
            expected_stack = reference.condition_stack(static, times, mask, 3)
        actual_single = builder._single(static, state, self_conditioning, False, mask, parts)
        actual_condition = builder._condition(static, times, mask)
        actual_stack = builder.condition_stack(static, times, mask, 3)
        for actual, expected in (
            (actual_single, expected_single),
            (actual_condition, expected_condition),
            (actual_stack, expected_stack),
        ):
            assert actual.dtype == torch.bfloat16
            torch.testing.assert_close(actual, expected.bfloat16(), rtol=0, atol=0)
        if grad_enabled:
            (actual_single.float().sum() + actual_condition.float().sum()).backward()
            assert builder.single_projection.weight.grad is not None
    assert parts.valid.dtype == torch.bfloat16
    assert parts.single_static.dtype == builder._time(times).dtype == builder.dtype == torch.float32
    assert builder.token_type_embedding.weight.dtype == torch.float32


@pytest.mark.parametrize("graphs", [False, True])
def test_bf16_projection_prepared_predict_step_matches_implicit_cache(graphs: bool) -> None:
    model, static, state, times, _, mask = _unified_builder_inputs(projection_dtype="bfloat16", factory_norm="rms_norm")
    init_module_weights(model)
    model.eval()
    if graphs:
        model.configure_graphs(capacity=1)
    prepared = model.prepare_step_batch(static)
    assert prepared.parts.valid.dtype == torch.bfloat16
    with torch.inference_mode():
        expected = model.predict_step(static, state, times, recycle_depth=2)
        assert all(torch.isfinite(value).all() for values in expected.values() for value in values.values())
        expected = {mode: {name: value.clone() for name, value in values.items()} for mode, values in expected.items()}
        actual = model.predict_step(prepared, state, times, recycle_depth=2)
        assert all(torch.isfinite(value).all() for values in actual.values() for value in values.values())
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(model.predict_step(static, state, times, recycle_depth=2), expected, rtol=0, atol=0)
    assert model._predict_step_cache
    if graphs:
        assert model.graph_status()["captured"] > 0
        assert model.graph_status()["fallback"] == 0
    stale = dataclasses.replace(prepared, parts=dataclasses.replace(prepared.parts, valid=mask[..., None].float()))
    with pytest.raises(ValueError, match="projection dtype"):
        model.predict_step(stale, state, times)


def _one_hot_pair(
    builder: torch.nn.Module,
    static: dict[str, torch.Tensor],
    mask: torch.Tensor,
    coordinates: torch.Tensor,
    self_coordinates: torch.Tensor,
    active: float,
    time: torch.Tensor,
) -> torch.Tensor:
    """The upstream pair track in FP64: the concatenated one-hot and scalar pair features projected, normalized,
    rounded to the AdaLN dtype as the norm stores it, conditioned per design and masked."""
    config = builder.config
    legacy = config.input_schema == "legacy_self_conditioned"
    edges = torch.linspace(config.pair_distance_min, config.pair_distance_max, config.pair_distance_bins - 1).cuda()

    def bins(x: torch.Tensor) -> torch.Tensor:
        distance = torch.norm(x.unsqueeze(2) - x.unsqueeze(1), dim=-1)
        return torch.nn.functional.one_hot(torch.bucketize(distance, edges), config.pair_distance_bins).double()

    def same(key: str) -> torch.Tensor:
        return (static[key].unsqueeze(-1) == static[key].unsqueeze(-2)).double().unsqueeze(-1)

    def one_hot(key: str, classes: int) -> torch.Tensor:
        return torch.nn.functional.one_hot(static[key].long().clamp(max=classes - 1), classes).double()

    def scalar(key: str) -> torch.Tensor:
        return static[key].double().unsqueeze(-1)

    features = [bins(coordinates)] + ([bins(self_coordinates) * active] if legacy else [])
    features += [scalar("bond_mask"), one_hot("bond_order", config.num_bond_orders), scalar("is_aromatic")]
    features += [same("condition_index-group_1_token"), same("molecule_iid")]
    features += [] if legacy else [same("molecule_entity_id")]
    features += [one_hot("token_bond_path_length", config.token_bond_path_bins), scalar("canonical_polymer_ordering")]
    features += [] if legacy else [scalar("na_ss_pair"), scalar("na_ss_pair_mask")]
    packed = torch.cat(features, dim=-1)
    if config.projection_dtype is not None:
        packed = packed.to(builder.projection_dtype).double()
    projected = packed @ builder.pair_projection.weight.double().T
    if config.projection_dtype == "bfloat16":
        projected = projected.bfloat16().double()
    norm = builder.pair_norm
    if isinstance(norm, torch.nn.LayerNorm):
        weight, bias = norm.weight.double(), norm.bias.double()
        normed = torch.nn.functional.layer_norm(projected, norm.normalized_shape, weight, bias, norm.eps)
    else:
        normed = torch.nn.functional.rms_norm(projected, norm.normalized_shape, norm.weight.double(), norm.eps)
    if config.projection_dtype is not None:
        normed = normed.to(builder.projection_dtype)
    pair = normed.to(builder.pair_adaln_dtype).double()
    condition = builder.pair_condition_norm(builder.pair_condition_projection(time.to(builder.projection_dtype)))
    if config.projection_dtype is not None:
        condition = condition.to(builder.projection_dtype)
    scale, shift = builder.pair_adaln.modulation(condition.to(builder.pair_adaln_dtype))
    pair = torch.nn.functional.rms_norm(pair, (pair.shape[-1],), eps=builder.pair_adaln.eps)
    pair = torch.sigmoid(scale.double())[:, None, None] * pair + shift.double()[:, None, None]
    return pair * (mask.unsqueeze(-1) & mask.unsqueeze(-2)).unsqueeze(-1)


@pytest.mark.parametrize("norm", ["layer_norm", "rms_norm"])
@pytest.mark.parametrize("schema", ["sequence_probability", "legacy_self_conditioned"])
@pytest.mark.parametrize("projection_dtype", [None, "bfloat16"])
def test_pair_track_matches_the_one_hot_projection(schema: str, norm: str, projection_dtype: str | None) -> None:
    """One kernel builds the pair track from class indices and scalars; it matches the projection of the one-hot
    features in FP64 to the AdaLN dtype's rounding, distances on a bin edge and every static channel included."""
    model, static, _state, times, _self_conditioning, mask = _unified_builder_inputs(
        input_schema=schema, factory_norm=norm, projection_dtype=projection_dtype
    )
    builder = model.representation_builder
    config = builder.config
    batch, tokens = mask.shape
    generator = torch.Generator(device="cuda").manual_seed(3)
    classes = {"bond_order": config.num_bond_orders, "token_bond_path_length": config.token_bond_path_bins + 3}
    for key, high in classes.items():
        static[key] = torch.randint(0, high, (batch, tokens, tokens), device="cuda", generator=generator)
    for key in ("bond_mask", "is_aromatic", "canonical_polymer_ordering", "na_ss_pair", "na_ss_pair_mask"):
        static[key] = torch.randint(0, 2, (batch, tokens, tokens), device="cuda", generator=generator).bool()
    static["na_ss_pair"] = static["na_ss_pair"].float() * 0.5009
    static["molecule_iid"][:, tokens // 2 :] = 1
    static["molecule_entity_id"] = torch.zeros_like(static["molecule_iid"])
    edges = torch.linspace(config.pair_distance_min, config.pair_distance_max, config.pair_distance_bins - 1)
    coordinates = torch.randn(batch, tokens, 3, device="cuda", generator=generator)
    # Token k + 1 sits exactly one bin edge from token 0, so their distance is that edge.
    coordinates[:, 0] = 0
    coordinates[:, 1:tokens, 0] = edges[: tokens - 1].cuda()
    coordinates[:, 1:tokens, 1:] = 0
    # Token 1 sits on the first edge off the axes, where a fused multiply-add in the squared distance would
    # round past the edge into the next bin.
    coordinates[:, 1] = torch.tensor([-0.004625731613487005, -0.0016711255302652717, -0.09987898170948029])
    self_coordinates = torch.randn(batch, tokens, 3, device="cuda", generator=generator)
    with torch.inference_mode():
        parts = builder.prepare(static, mask)
        if projection_dtype == "bfloat16" and schema != "legacy_self_conditioned":
            torch.testing.assert_close(
                parts.pair_features.scalars[..., -2], static["na_ss_pair"].bfloat16().float(), rtol=0, atol=0
            )
        time = builder._time(times)
        for active in (False, True):
            pair = builder._pair(parts, {"bb_ca": coordinates}, time, {"bb_ca": self_coordinates}, active)
            expected = _one_hot_pair(builder, static, mask, coordinates, self_coordinates, float(active), time)
            assert pair.dtype == builder.pair_adaln_dtype
            torch.testing.assert_close(pair.double(), expected, rtol=2**-6, atol=2**-6)
            assert (pair.double() - expected).abs().mean() < 2e-3


def test_sparse_pair_projection_rounds_before_normalization() -> None:
    from bionemo_ir.dsl_kernels.triton.rfd4_pair_init import rfd4_pair_init

    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(7)
    rows = [torch.randn(1, 16, device=device, generator=generator).bfloat16().float() for _ in range(3)]
    rows.append(torch.empty(0, 16, device=device))
    kwargs = {
        "coordinates": torch.zeros(1, 1, 3, device=device),
        "classes": torch.zeros(1, 1, 1, 2, device=device, dtype=torch.int32),
        "scalars": torch.empty(1, 1, 1, 0, device=device),
        "padding_mask": torch.ones(1, 1, device=device, dtype=torch.bool),
        "edges": torch.empty(0, device=device),
        "weights": tuple(rows),
        "norm_weight": torch.ones(16, device=device),
        "norm_bias": None,
        "scale": torch.zeros(1, 16, device=device),
        "bias": torch.zeros(1, 16, device=device),
        "norm_eps": 1e-5,
        "adaln_eps": 1e-5,
        "out_dtype": torch.float32,
    }
    projected = (rows[0] + rows[1] + rows[2]).bfloat16().float()
    normalized = torch.nn.functional.rms_norm(projected, (16,), eps=1e-5).bfloat16().float()
    expected = (0.5 * torch.nn.functional.rms_norm(normalized, (16,), eps=1e-5))[:, None, None]
    actual = rfd4_pair_init(**kwargs, projection_dtype=torch.bfloat16)
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)
    unrounded = rfd4_pair_init(**kwargs)
    assert (actual - unrounded).abs().max() > 1e-4
    torch.testing.assert_close(rfd4_pair_init(**kwargs, projection_dtype=torch.float32), unrounded, rtol=0, atol=0)
    with pytest.raises(ValueError, match="projection dtype"):
        rfd4_pair_init(**kwargs, projection_dtype=torch.float16)


def test_pair_track_writes_both_padded_buffers_as_the_trunk_would_pad_it() -> None:
    """Into two padded buffers, the pair track lands as the trunk's masked padding of it, bit for bit, whatever the
    buffers held."""
    from bionemo_ir._torch.layers.transformers import local_latents_transformer

    model, static, state, times, self_conditioning, mask = _unified_builder_inputs()
    builder = model.representation_builder
    batch, tokens = mask.shape
    padded = tokens + 8
    with torch.inference_mode():
        parts = builder.prepare(static, mask)
        time = builder._time(times)
        plain = builder._pair(parts, state, time, self_conditioning, False)
        buffers = tuple(
            torch.full((batch, padded, padded, plain.shape[-1]), torch.nan, device="cuda", dtype=plain.dtype)
            for _ in range(2)
        )
        written = builder._pair(parts, state, time, self_conditioning, False, out=buffers)
        expected = local_latents_transformer._masked_pair(plain, mask, padded)
    assert written.data_ptr() == buffers[0].data_ptr() and written.shape == plain.shape
    for buffer in buffers:
        assert torch.equal(buffer, expected)


def test_pair_track_reads_strided_feature_views() -> None:
    """The pair kernel reads non-dense views of its features and projection rows as it reads their dense copies."""
    model, static, state, times, self_conditioning, mask = _unified_builder_inputs()
    builder = model.representation_builder

    def strided(t: torch.Tensor) -> torch.Tensor:
        # The same values, stored with the last two axes swapped (non-contiguous even when dim 0 has size 1).
        return t.transpose(-2, -1).contiguous().transpose(-2, -1)

    with torch.inference_mode():
        parts = builder.prepare(static, mask)
        time = builder._time(times)
        features = parts.pair_features
        views = features._replace(
            classes=strided(features.classes),
            scalars=strided(features.scalars),
            weights=tuple(strided(weight) for weight in features.weights),
        )
        assert not views.classes.is_contiguous() and not views.scalars.is_contiguous()
        dense = builder._pair(parts, state, time, self_conditioning, False)
        viewed = builder._pair(dataclasses.replace(parts, pair_features=views), state, time, self_conditioning, False)
    assert torch.equal(viewed, dense)


def test_a_rollout_prepares_its_static_parts_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every step of a native rollout, two trunk passes each, reuses the parts its first step built."""
    sampling = _deterministic_simulation_config()
    model, static, _state, _times, _self_conditioning, mask = _unified_builder_inputs(sampling)
    assert model.config.simulation == sampling
    init_module_weights(model)
    builder = model.representation_builder
    prepared, built = [], []
    prepare = builder.prepare
    monkeypatch.setattr(builder, "prepare", lambda *args, **kwargs: prepared.append(1) or prepare(*args, **kwargs))
    handle = builder.register_forward_pre_hook(lambda _module, _args: built.append(1))
    try:
        with torch.inference_mode():
            _run_model(model, mask, static_features=static, seed=0)
    finally:
        handle.remove()
    assert len(prepared) == 1
    assert len(built) > 1


def test_rfproteina_native_builder_hoists_pair_condition_and_uses_bfloat16() -> None:
    trunk = _small_trunk_config().model_copy(update={"dtype": "bfloat16"})
    model = RFProteina(
        RFProteinaConfig(
            dtype="bfloat16",
            trunk=trunk,
            representation=RFProteinaRepresentationConfig(
                latent_dim=trunk.latent_dim,
                dtype="float32",
                pair_adaln_dtype="bfloat16",
            ),
            decoder=_small_decoder_config(),
        )
    ).cuda()
    mask = torch.tensor(
        [
            [True, True, True, True, True, True, False, False],
            [True, True, True, True, True, False, False, False],
        ],
        device="cuda",
    )
    batch, tokens = mask.shape
    state = {
        "bb_ca": torch.randn(batch, tokens, 3, device="cuda"),
        "local_latents": torch.randn(batch, tokens, 4, device="cuda"),
    }
    times = {
        "bb_ca": torch.tensor([0.25, 0.75], device="cuda"),
        "local_latents": torch.tensor([0.5, 0.125], device="cuda"),
    }
    self_conditioning = {name: torch.zeros_like(value) for name, value in state.items()}

    projection_input_shapes: list[torch.Size] = []
    adaln_conditions: list[torch.Tensor] = []

    def capture_projection_input(_module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        projection_input_shapes.append(args[0].shape)

    def capture_adaln_condition(_module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        adaln_conditions.append(args[0].detach().clone())

    handles = [
        model.representation_builder.pair_condition_projection.register_forward_pre_hook(capture_projection_input),
        model.representation_builder.pair_adaln.norm_cond.register_forward_pre_hook(capture_adaln_condition),
    ]
    try:
        representations = model.representation_builder(
            _native_static_features(mask),
            state,
            times,
            self_conditioning,
            False,
            mask,
        )
    finally:
        for handle in handles:
            handle.remove()

    pair_time = torch.cat(
        [
            representation_builder_module._time_embedding(
                times["bb_ca"], model.config.representation.time_embedding_dim
            ),
            representation_builder_module._time_embedding(
                times["local_latents"], model.config.representation.time_embedding_dim
            ),
        ],
        dim=-1,
    ).to(model.representation_builder.dtype)
    # The pair AdaLN takes one condition row per design and broadcasts it over the pairs.
    expected_condition = model.representation_builder.pair_condition_norm(
        model.representation_builder.pair_condition_projection(pair_time)
    ).to(model.representation_builder.pair_adaln_dtype)

    assert model.representation_builder.single_projection.weight.dtype == (torch.float32)
    assert model.representation_builder.pair_projection.weight.dtype == (torch.float32)
    assert model.representation_builder.pair_adaln.norm_cond.weight.dtype == (torch.bfloat16)
    assert projection_input_shapes == [torch.Size((batch, model.config.representation.pair_condition_input_dim))]
    assert len(adaln_conditions) == 1
    torch.testing.assert_close(adaln_conditions[0], expected_condition, atol=0, rtol=0)
    assert representations.single.dtype == torch.bfloat16
    assert representations.pair.dtype == torch.bfloat16
    assert representations.condition.dtype == torch.bfloat16


def test_decode_narrows_its_own_mask_without_touching_the_caller() -> None:
    """``decode`` excludes atomized tokens from encoding; the caller keeps its padding mask.

    A bool mask is its own ``.to(torch.bool)``, so narrowing one in place writes
    through to whatever the caller passed.
    """
    model = _small_model().cuda()
    init_module_weights(model.decoder)
    padding_mask = torch.ones(1, 4, dtype=torch.bool, device="cuda")
    token_type = torch.tensor([[0, ATOMIZED_TOKEN_TYPE, 0, ATOMIZED_TOKEN_TYPE]], device="cuda")
    state = {
        "bb_ca": torch.zeros(1, 4, 3, device="cuda"),
        "local_latents": torch.zeros(1, 4, model.config.trunk.latent_dim, device="cuda"),
    }
    with torch.inference_mode():
        model.decode(state, padding_mask, token_type=token_type)

    assert padding_mask.all(), "decode narrowed the caller's padding mask in place"


def test_reconfiguring_graphs_repolicies_the_region_without_stacking_state() -> None:
    """Reconfiguring re-policies the one region and drops what the old policy captured.

    The region captures the trunk's own loop in place, so the trunk keeps its identity
    and its parameter paths, and a second ``configure_graphs`` cannot stack state on
    the first the way re-wrapping the module would.
    """
    model = _small_model()
    trunk = model.velocity_model
    model.configure_graphs(capacity=2)
    model.configure_graphs(capacity=4)

    assert model.velocity_model is trunk, "the trunk module is never replaced"
    assert model.graph_status()["capacity"] == 4
    # The previous policy's tracker is gone; the next call builds one under the new policy.
    assert trunk.trunk_graph.tracker is None
    model.reset_graphs()
    assert model.graph_status()["enabled"] is False
    assert model.velocity_model is trunk


def test_vf_tsr_scaled_score_drift_matches_the_rfd4_update() -> None:
    from bionemo_ir._torch.modules.rfproteina.vf_tsr import compute_tsr_ratio, score_to_velocity, velocity_to_score
    from bionemo_ir._torch.sampling.random import randn
    from bionemo_ir.models.rfproteina.config import RFProteinaVFStepConfig

    config = RFProteinaVFStepConfig(
        sampling_mode="vf_tsr", sc_scale_noise=0.7, tsr_k=16.0, tsr_sigma=3.0, tsr_scaled_score_drift=True
    )
    torch.manual_seed(3)
    state, velocity = torch.randn(1, 6, 3), torch.randn(1, 6, 3)
    mask = torch.ones(1, 6, dtype=torch.bool)
    time, delta_time, noise_rate = torch.tensor([0.5]), torch.tensor([0.01]), torch.tensor([2.0])

    actual = velocity_flow_step(
        state, velocity, time, delta_time, noise_rate, mask, config,
        generator=torch.Generator().manual_seed(11), time_value=0.5,
    )  # fmt: skip

    score = velocity_to_score(state, velocity, time)
    scaled_score = score * compute_tsr_ratio(time, config.tsr_k, config.tsr_sigma)[..., None, None]
    noise = randn(state.shape, dtype=state.dtype, device=state.device, generator=torch.Generator().manual_seed(11))
    std = torch.sqrt(2.0 * noise_rate * config.sc_scale_noise * delta_time)
    expected = (
        state + (score_to_velocity(state, scaled_score, time) + noise_rate * scaled_score) * delta_time + std * noise
    )
    torch.testing.assert_close(actual, expected)


def test_vf_tsr_scaled_score_drift_excludes_matched_noise() -> None:
    from bionemo_ir.models.rfproteina.config import RFProteinaVFStepConfig

    with pytest.raises(ValidationError, match="mutually exclusive"):
        RFProteinaVFStepConfig(tsr_scaled_score_drift=True, tsr_matched_noise=True)


@pytest.mark.parametrize("modality", ["bb_ca", "local_latents"])
@pytest.mark.parametrize("field", [None, "step", "reference"])
def test_simulation_rejects_unknown_nested_settings(modality: str, field: str | None) -> None:
    config = RFProteinaSimulationConfig().model_dump()
    target = config[modality] if field is None else config[modality][field]
    target["typo"] = 1
    with pytest.raises(ValueError, match="typo"):
        RFProteinaSimulationConfig.model_validate(config)


def test_step_batch_lru_owns_its_mapping_and_bypasses_inference_tensors() -> None:
    # Exercise the cache on CPU without constructing the CUDA-only trunk.
    model = RFProteina.__new__(RFProteina)
    torch.nn.Module.__init__(model)
    model.decoder = SimpleNamespace(num_residue_types=33)
    model._predict_step_cache = OrderedDict()
    batch = {"padding_mask": torch.ones(1, 3, dtype=torch.bool), "value": torch.zeros(1)}
    original = batch.copy()
    first = model._step_batch(batch)
    batch["value"] = batch["value"].clone()
    second = model._step_batch(batch)
    assert first is not second
    assert first.features["value"] is original["value"]
    assert model._step_batch(dict(reversed(list(original.items())))) is first

    with torch.inference_mode():
        unversioned = {**batch, "value": torch.ones(1)}
        assert model._step_batch(unversioned) is not model._step_batch(unversioned)
    assert model._step_batch(batch) is second
    assert model._step_batch(original) is first

    # The third entry evicts the least recently used batch, even when the tensors compare equal.
    model._step_batch({**batch, "value": batch["value"].clone()})
    assert model._step_batch(original) is first
    rebuilt = model._step_batch(batch)
    assert rebuilt is not second
    batch["value"].add_(1)
    assert model._step_batch(batch) is not rebuilt
    model.to(dtype=torch.float64)
    assert not model._predict_step_cache


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_predict_step_matches_partial_simulation_cuda_graphs_and_dynamic_conditions() -> None:
    """predict_step matches partial_simulation, replays CUDA graphs, caches static tracks, and tracks edits."""
    torch.manual_seed(0)
    trunk = _small_trunk_config().model_copy(
        update={"dtype": "bfloat16", "recycle_enabled": True, "use_sequence_readout": True}
    )
    rep = RFProteinaRepresentationConfig(
        input_schema="legacy_self_conditioned",
        token_dim=32,
        pair_dim=16,
        condition_dim=8,
        latent_dim=4,
        dtype="bfloat16",
    )
    model = (
        RFProteina(
            RFProteinaConfig(
                dtype="bfloat16",
                trunk=trunk,
                decoder=_small_decoder_config(dtype="bfloat16"),
                representation=rep,
                simulation=_deterministic_simulation_config(),
            )
        )
        .cuda()
        .eval()
    )
    init_module_weights(model)
    device = torch.device("cuda")
    mask = torch.tensor([[True, True, True, True, True, True, True, False]], device=device)
    raw = {**_native_static_features(mask), "example_id": "test"}
    batch = model.prepare_batch({"features": raw})
    assert "example_id" not in batch and "example_id" in raw
    batch["condition_coordinate_1_atom"] = torch.full((1, 8, 37, 3), float("nan"), device=device)
    batch["condition_coordinate_1_atom"][:, 0, 1, :] = torch.tensor([[1.0, 2.0, 3.0]], device=device)
    batch["condition_ChainCentroid_1_chain"] = torch.zeros(1, 8, 3, device=device)
    batch["condition_ChainCentroid_1_chain"][:, :4, :] = torch.tensor([[[12.0, 0.0, 0.0]]], device=device)
    x = {
        "bb_ca": torch.randn(1, 8, 3, device=device) * mask[..., None],
        "local_latents": torch.randn(1, 8, 4, device=device) * mask[..., None],
    }
    t = {"bb_ca": torch.tensor([0.25], device=device), "local_latents": torch.tensor([0.25], device=device)}
    ts = {m: torch.tensor([0.25, 0.55], device=device) for m in ("bb_ca", "local_latents")}
    gt = {m: torch.zeros(1, device=device) for m in ("bb_ca", "local_latents")}

    x_before = {k: v.clone() for k, v in x.items()}
    step_out = model.predict_step(batch, x, t, recycle_depth=2)
    sim_out = model.partial_simulation(batch, x, start_step=0, end_step=1, ts=ts, gt=gt, recycle_depths=[2])
    for m in ("bb_ca", "local_latents"):
        expected_clean = velocity_to_clean(x[m], step_out[m]["v"], t[m], mask)
        torch.testing.assert_close(sim_out.clean_prediction[m], expected_clean, rtol=0, atol=1e-5)
        torch.testing.assert_close(x[m], x_before[m], rtol=0, atol=0)

    # Scalar 0-D time broadcasts cleanly and unchanged tensors reuse cached tracks regardless of key order.
    builder = model.representation_builder
    with patch.object(builder, "prepare", wraps=builder.prepare) as prepare:
        scalar_out = model.predict_step(
            dict(reversed(list(batch.items()))), x, {mode: time[0] for mode, time in t.items()}, recycle_depth=2
        )
        torch.testing.assert_close(scalar_out["bb_ca"]["v"], step_out["bb_ca"]["v"], rtol=0, atol=0)
        prepare.assert_not_called()
        uncond = {k: v for k, v in batch.items() if k != "condition_ChainCentroid_1_chain"}
        for features in (uncond, batch, uncond):
            model.predict_step(features, x, t, recycle_depth=2)
        prepare.assert_called_once()

    # Self-conditioning alters predictions; CUDA graphs capture and replay deterministically.
    sc = {m: torch.ones_like(v) for m, v in x.items()}
    assert not torch.allclose(
        model.predict_step(batch, x, t, self_conditioning=sc, recycle_depth=2)["bb_ca"]["v"], step_out["bb_ca"]["v"]
    )
    model.configure_graphs(capacity=2, verify_capture=False)
    g1 = model.predict_step(batch, x, t, recycle_depth=2)
    tracker = model._graph_tracker()
    assert tracker is not None
    with patch.object(tracker, "_replay", wraps=tracker._replay) as replay:
        g2 = model.predict_step(batch, x, t, recycle_depth=2)
        assert replay.called
    torch.testing.assert_close(g1["bb_ca"]["v"], g2["bb_ca"]["v"], rtol=0, atol=0)
    status = model.graph_status()
    assert status["captured"] >= 1, status
    assert status["fallback"] == 0, status

    # Eval labels are deterministic and consume neither the global nor the supplied RNG stream.
    grp_batch = {**batch, "condition_CoordinateGroup_1_atom": torch.full((1, 8, 37), -1, device=device)}
    grp_batch["condition_CoordinateGroup_1_atom"][:, :3, 1] = 1
    grp_batch["condition_CoordinateGroup_1_atom"][:, 3:6, 1] = 2
    default_rng = torch.cuda.get_rng_state()
    s1 = model.predict_step(grp_batch, x, t, recycle_depth=2, seed=7)
    context = SamplingContext.create(device, seed=7)
    before = context.generator.get_state()
    s2 = model.predict_step(grp_batch, x, t, recycle_depth=2, context=context, seed=999)
    assert torch.equal(context.generator.get_state(), before)
    assert torch.equal(torch.cuda.get_rng_state(), default_rng)
    torch.testing.assert_close(s1["bb_ca"]["v"], s2["bb_ca"]["v"], rtol=0, atol=0)

    # In-place updates to coordinate and centroid conditions each invalidate a hot cache independently.
    model.predict_step(batch, x, t, recycle_depth=2)
    batch["condition_coordinate_1_atom"][:, 0, 1, :] += 10.0
    assert not torch.allclose(model.predict_step(batch, x, t, recycle_depth=2)["bb_ca"]["v"], g1["bb_ca"]["v"])
    batch["condition_coordinate_1_atom"][:, 0, 1, :] -= 10.0
    restored = model.predict_step(batch, x, t, recycle_depth=2)
    torch.testing.assert_close(restored["bb_ca"]["v"], g1["bb_ca"]["v"], rtol=0, atol=0)
    batch["condition_ChainCentroid_1_chain"][:, :4, :] += 10.0
    assert not torch.allclose(model.predict_step(batch, x, t, recycle_depth=2)["bb_ca"]["v"], g1["bb_ca"]["v"])

    # reset_graphs() releases cached static tracks and strong GPU references.
    model.reset_graphs()
    assert not model._predict_step_cache

    # Inference-mode tensors bypass track caching so in-place edits cannot serve stale predictions.
    with torch.inference_mode():
        inf_batch = {k: v.clone() for k, v in batch.items()}
        inf_out1 = model.predict_step(inf_batch, x, t, recycle_depth=2)
        assert not model._predict_step_cache
        inf_batch["condition_ChainCentroid_1_chain"][:, :4, :] += 10.0
        inf_out2 = model.predict_step(inf_batch, x, t, recycle_depth=2)
        assert not model._predict_step_cache
        assert not torch.allclose(inf_out2["bb_ca"]["v"], inf_out1["bb_ca"]["v"])


def test_prepare_batch_sets_ae_attention_mask_to_non_context_tokens() -> None:
    """``prepare_batch`` sets ``ae_attention_mask`` to ``padding_mask & ~is_in_context_conditioning``."""
    model = _small_model()
    batch = {
        "padding_mask": torch.tensor([[True, True, True, True, False]]),
        "is_in_context_conditioning": torch.tensor([[False, False, True, False, False]]),
        "token_type": torch.tensor([[0, ATOMIZED_TOKEN_TYPE, 0, 0, 0]]),
    }
    prepared = model.prepare_batch(batch)
    expected_attn = torch.tensor([[True, True, False, True, False]])
    expected_emit = torch.tensor([[True, False, False, True, False]])
    torch.testing.assert_close(prepared["ae_attention_mask"], expected_attn)
    torch.testing.assert_close(prepared["flow_backbone_mask"], expected_attn)
    torch.testing.assert_close(prepared["can_be_encoded"], expected_emit)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_decode_runs_batched_and_separates_attention_and_emit_masks() -> None:
    """``decode`` executes a single batched decoder call, supports empty rows, and honours ``attention_mask``."""
    model, _ = _encoder_setup(chemistry=False)
    # Replace fixed-shape test stubs with real linear heads matching [B, N].
    model.decoder.logit_linear = torch.nn.Linear(model.decoder.config.token_dim, 33, bias=False).cuda()
    model.decoder.atom_presence_linear = torch.nn.Linear(model.decoder.config.token_dim, 37, bias=False).cuda()
    init_module_weights(model.decoder)

    torch.manual_seed(31)
    padding_mask = torch.tensor([[True, True, True, True], [True, True, False, False]], device="cuda")
    attention_mask = torch.tensor([[True, True, True, False], [False, False, False, False]], device="cuda")
    can_be_encoded = torch.tensor([[True, False, True, False], [False, False, False, False]], device="cuda")
    token_type = torch.tensor([[0, ATOMIZED_TOKEN_TYPE, 0, 0], [0, 0, 0, 0]], device="cuda")
    state = {
        "bb_ca": torch.randn(2, 4, 3, device="cuda"),
        "local_latents": torch.randn(2, 4, model.config.trunk.latent_dim, device="cuda"),
    }

    with patch.object(model.decoder, "forward", wraps=model.decoder.forward) as forward:
        decoded = model.decode(
            state,
            padding_mask,
            token_type=token_type,
            can_be_encoded=can_be_encoded,
            attention_mask=attention_mask,
        )
        assert forward.call_count == 1

    # Perturbing the non-context atomized token's backbone_ca changes emitted tokens via attention_mask.
    moved_state = {"bb_ca": state["bb_ca"].clone(), "local_latents": state["local_latents"].clone()}
    moved_state["bb_ca"][0, 1] += 5.0
    moved = model.decode(
        moved_state,
        padding_mask,
        token_type=token_type,
        can_be_encoded=can_be_encoded,
        attention_mask=attention_mask,
    )
    assert not torch.allclose(decoded["sequence_logits"][0, 0], moved["sequence_logits"][0, 0])

    # Non-emitted tokens obey RFProteina.decode()'s masking contract, including all-False rows.
    assert not decoded["coords"][~can_be_encoded].any()
    assert not decoded["sequence_logits"][~can_be_encoded].any()
    assert (decoded["residue_type"][~can_be_encoded] == -1).all()
    assert torch.isneginf(decoded["atom_presence_logits"][~can_be_encoded]).all()
    assert torch.isfinite(decoded["coords"]).all()
    assert torch.isfinite(decoded["sequence_logits"]).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_rfproteina_encode_unified_accepts_omitted_or_147_residue_type_and_ae_attention_mask() -> None:
    """Unified ``encode`` handles omitted or vocab-147 residue types and separates attention from emit masks."""
    model, static_features = _encoder_setup(chemistry=True)
    # Token 1 is non-context atomized; token 3 is in-context conditioning (excluded from AE attention).
    features = {
        "padding_mask": torch.tensor([[True, True, True, True]], device="cuda"),
        "is_in_context_conditioning": torch.tensor([[False, False, False, True]], device="cuda"),
        "token_type": torch.tensor([[0, ATOMIZED_TOKEN_TYPE, 0, 0]], device="cuda"),
        "coords_nm": static_features["coords_nm"].clone(),
        "atom37_mask": static_features["atom37_mask"].clone(),
    }
    encoded_no_res = model.encode(features, sample_latent=False)
    encoded_vocab147 = model.encode(
        {**features, "residue_type": torch.full((1, 4), 120, dtype=torch.long, device="cuda")},
        sample_latent=False,
    )

    expected_emit = torch.tensor([[True, False, True, False]], device="cuda")
    torch.testing.assert_close(encoded_no_res.encoding_mask, expected_emit)
    torch.testing.assert_close(encoded_no_res.mean, encoded_vocab147.mean, atol=0, rtol=0)
    assert not encoded_no_res.clean_state["local_latents"][~expected_emit].any()

    # Non-context atomized token participates in encoder attention; in-context token does not.
    moved_atomized = {**features, "coords_nm": features["coords_nm"].clone()}
    moved_atomized["coords_nm"][0, 1] += 5.0
    assert not torch.allclose(model.encode(moved_atomized, sample_latent=False).mean[0, 0], encoded_no_res.mean[0, 0])

    moved_in_context = {**features, "coords_nm": features["coords_nm"].clone()}
    moved_in_context["coords_nm"][0, 3] += 5.0
    torch.testing.assert_close(
        model.encode(moved_in_context, sample_latent=False).mean, encoded_no_res.mean, atol=0, rtol=0
    )

    # Raw batches with supports_local_latent or flow_backbone_mask match prepare_batch() without pre-preparation.
    raw_with_supports = {
        **features,
        "token_type": torch.zeros(1, 4, dtype=torch.long, device="cuda"),
        "supports_local_latent": torch.tensor([[True, False, True, False]], device="cuda"),
    }
    encoded_raw = model.encode(raw_with_supports, sample_latent=False)
    encoded_prepared = model.encode(model.prepare_batch(raw_with_supports), sample_latent=False)
    torch.testing.assert_close(encoded_raw.encoding_mask, expected_emit)
    torch.testing.assert_close(encoded_raw.encoding_mask, encoded_prepared.encoding_mask)
    torch.testing.assert_close(encoded_raw.mean, encoded_prepared.mean, atol=0, rtol=0)

    raw_flow_only = {
        "padding_mask": torch.tensor([[True, True, True, True]], device="cuda"),
        "flow_backbone_mask": torch.tensor([[True, False, True, True]], device="cuda"),
        "coords_nm": static_features["coords_nm"].clone(),
        "atom37_mask": static_features["atom37_mask"].clone(),
    }
    encoded_flow_raw = model.encode(raw_flow_only, sample_latent=False)
    encoded_flow_prepared = model.encode(model.prepare_batch(raw_flow_only), sample_latent=False)
    torch.testing.assert_close(encoded_flow_raw.encoding_mask, encoded_flow_prepared.encoding_mask)
    torch.testing.assert_close(encoded_flow_raw.mean, encoded_flow_prepared.mean, atol=0, rtol=0)

    # Raw batches with explicit can_be_encoded and no ae_attention_mask/in-context mask also match prepare_batch().
    raw_explicit_emit = {
        "padding_mask": torch.tensor([[True, True, True, True]], device="cuda"),
        "can_be_encoded": torch.tensor([[True, False, True, True]], device="cuda"),
        "coords_nm": static_features["coords_nm"].clone(),
        "atom37_mask": static_features["atom37_mask"].clone(),
    }
    encoded_emit_raw = model.encode(raw_explicit_emit, sample_latent=False)
    encoded_emit_prepared = model.encode(model.prepare_batch(raw_explicit_emit), sample_latent=False)
    torch.testing.assert_close(encoded_emit_raw.encoding_mask, encoded_emit_prepared.encoding_mask)
    torch.testing.assert_close(encoded_emit_raw.mean, encoded_emit_prepared.mean, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_decode_batch_preserves_caller_ae_attention_and_emit_masks() -> None:
    """``decode_batch`` preserves caller-supplied ``ae_attention_mask`` and ``can_be_encoded``."""
    model, _ = _encoder_setup(chemistry=False)
    model.decoder.logit_linear = torch.nn.Linear(model.decoder.config.token_dim, 33, bias=False).cuda()
    model.decoder.atom_presence_linear = torch.nn.Linear(model.decoder.config.token_dim, 37, bias=False).cuda()
    init_module_weights(model.decoder)

    torch.manual_seed(41)
    padding_mask = torch.tensor([[True, True, True, True]])
    ae_attention_mask = torch.tensor([[True, False, True, True]])
    can_be_encoded = torch.tensor([[True, True, False, True]])
    raw_features = {
        "padding_mask": padding_mask,
        "ae_attention_mask": ae_attention_mask,
        "can_be_encoded": can_be_encoded,
        "token_type": torch.tensor([[0, 0, 0, 0]]),
    }
    state = {
        "bb_ca": torch.randn(1, 4, 3),
        "local_latents": torch.randn(1, 4, model.config.trunk.latent_dim),
    }

    batch_out = model.decode_batch(raw_features, state)
    expected_emit = ae_attention_mask & can_be_encoded
    torch.testing.assert_close(batch_out["emit_mask"], expected_emit)

    direct_out = model.decode(
        {mode: value.cuda() for mode, value in state.items()},
        padding_mask.cuda(),
        token_type=raw_features["token_type"].cuda(),
        can_be_encoded=can_be_encoded.cuda(),
        attention_mask=ae_attention_mask.cuda(),
    )
    torch.testing.assert_close(batch_out["coors_nm"], direct_out["coords"].cpu().float(), atol=0, rtol=0)
    torch.testing.assert_close(
        batch_out["atom_presence_logits"], direct_out["atom_presence_logits"].cpu(), atol=0, rtol=0
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_decode_legacy_holed_mask_preserves_compacted_separations() -> None:
    """Legacy ``decode`` preserves compacted sequence-separation indices across interior mask holes."""
    device = torch.device("cuda")
    model = _small_model().to(device).eval()
    init_module_weights(model)
    assert model.config.decoder.input_schema != "unified"

    torch.manual_seed(73)
    padding_mask = torch.tensor([[True, True, True]], device=device)
    can_be_encoded = torch.tensor([[True, False, True]], device=device)
    state = {
        "bb_ca": torch.randn(1, 3, 3, device=device),
        "local_latents": torch.randn(1, 3, model.config.trunk.latent_dim, device=device),
    }
    holed = model.decode(state, padding_mask, can_be_encoded=can_be_encoded)
    compacted_state = {mode: tensor[:, [0, 2]] for mode, tensor in state.items()}
    compacted = model.decode(compacted_state, torch.tensor([[True, True]], device=device))

    torch.testing.assert_close(holed["coords"][:, [0, 2]], compacted["coords"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(holed["sequence_logits"][:, [0, 2]], compacted["sequence_logits"], atol=1e-5, rtol=1e-5)
    assert not holed["coords"][:, 1].any()
    assert int(holed["residue_type"][0, 1]) == -1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("num_steps", [1, 4])
@pytest.mark.parametrize(
    ("use_insertion_head", "use_sequence_readout"),
    [(True, False), (True, True), (False, True)],
    ids=["insertion-only", "insertion-and-sequence", "sequence-only"],
)
def test_rollout_defers_insertion_head_to_final_step_with_bit_exact_parity(
    num_steps: int,
    use_insertion_head: bool,
    use_sequence_readout: bool,
) -> None:
    """Rollouts compute the [B, N, N] insertion head only on the final step with bit-exact parity.

    Also verifies sequence readout still runs every step, segmented rollouts match full rollouts,
    predict_step defaults to computing insertion logits, and legacy 5-arg predict callbacks keep working.
    """
    torch.manual_seed(17)
    trunk = _small_trunk_config().model_copy(
        update={
            "dtype": "bfloat16",
            "use_insertion_head": use_insertion_head,
            "use_sequence_readout": use_sequence_readout,
        }
    )
    rep = RFProteinaRepresentationConfig(
        input_schema="legacy_self_conditioned",
        token_dim=trunk.token_dim,
        pair_dim=trunk.pair_dim,
        condition_dim=trunk.condition_dim,
        latent_dim=trunk.latent_dim,
        dtype="bfloat16",
    )
    model = (
        RFProteina(
            RFProteinaConfig(
                dtype="bfloat16",
                trunk=trunk,
                decoder=_small_decoder_config(dtype="bfloat16"),
                representation=rep,
                simulation=_deterministic_simulation_config(),
            )
        )
        .cuda()
        .eval()
    )
    init_module_weights(model)
    device = torch.device("cuda")
    mask = torch.tensor(
        [
            [True] * 14 + [False] * 2,
            [True] * 11 + [False] * 5,
        ],
        device=device,
    )
    batch = model.prepare_batch({"features": _native_static_features(mask)})
    initial_state = {
        "bb_ca": torch.randn(2, 16, 3, device=device) * mask[..., None],
        "local_latents": torch.randn(2, 16, trunk.latent_dim, device=device) * mask[..., None],
    }
    ts = {m: torch.linspace(0.0, 1.0, num_steps + 1, device=device) for m in ("bb_ca", "local_latents")}
    gt = {m: torch.zeros(num_steps, device=device) for m in ("bb_ca", "local_latents")}
    recycle_depths = [1] * num_steps

    insertion_calls = 0
    sequence_calls = 0
    handles = []
    if use_insertion_head:
        handles.append(model.velocity_model.insertion_q_proj.register_forward_pre_hook(lambda _mod, _args: _inc("ins")))
    if use_sequence_readout:
        handles.append(model.velocity_model.sequence_readout.register_forward_pre_hook(lambda _mod, _args: _inc("seq")))

    def _inc(kind: str) -> None:
        nonlocal insertion_calls, sequence_calls
        if kind == "ins":
            insertion_calls += 1
        else:
            sequence_calls += 1

    try:
        deferred = model.partial_simulation(
            batch,
            initial_state,
            start_step=0,
            end_step=num_steps,
            ts=ts,
            gt=gt,
            recycle_depths=recycle_depths,
            save_trajectory_every=1,
            seed=42,
        )
        deferred_ins_calls, deferred_seq_calls = insertion_calls, sequence_calls

        # Reference: force compute_insertion_logits=True on every step via a 5-arg wrapper.
        insertion_calls = sequence_calls = 0
        predict_default = model._make_predict_fn(
            static_features=batch,
            padding_mask=mask,
            emit_masks={"bb_ca": mask, "local_latents": mask},
        )

        def eager_five_arg_predict(
            state: dict[str, torch.Tensor],
            times: dict[str, torch.Tensor],
            clean: dict[str, torch.Tensor],
            active: bool,
            depth: int,
        ) -> dict[str, object]:
            return predict_default(state, times, clean, active, depth)

        schedules = {m: FlowMatchingSchedule(times=ts[m], noise_rate=gt[m]) for m in ("bb_ca", "local_latents")}
        reference = model.simulator.partial_simulation(
            predict=eager_five_arg_predict,
            initial_state=initial_state,
            padding_mask=mask,
            dtype=model.state_dtype,
            start_step=0,
            end_step=num_steps,
            carry_self_condition=False,
            schedules=schedules,
            recycle_depths=recycle_depths,
            save_trajectory_every=1,
            seed=42,
        )
        ref_ins_calls, ref_seq_calls = insertion_calls, sequence_calls

        # Segmented rollout parity for multi-step runs.
        if num_steps > 1:
            insertion_calls = sequence_calls = 0
            mid = num_steps // 2
            seg1 = model.partial_simulation(
                batch,
                initial_state,
                start_step=0,
                end_step=mid,
                ts=ts,
                gt=gt,
                recycle_depths=recycle_depths,
                seed=42,
            )
            seg1_ins_calls = insertion_calls
            insertion_calls = 0
            seg2 = model.partial_simulation(
                batch,
                seg1.state,
                initial_clean=seg1.clean_prediction,
                start_step=mid,
                end_step=num_steps,
                ts=ts,
                gt=gt,
                recycle_depths=recycle_depths,
                seed=42,
            )
            seg2_ins_calls = insertion_calls
    finally:
        for handle in handles:
            handle.remove()

    assert deferred_ins_calls == (1 if use_insertion_head else 0)
    assert ref_ins_calls == (num_steps if use_insertion_head else 0)
    assert deferred_seq_calls == (num_steps if use_sequence_readout else 0)
    assert ref_seq_calls == (num_steps if use_sequence_readout else 0)
    for modality in ("bb_ca", "local_latents"):
        torch.testing.assert_close(deferred.state[modality], reference.state[modality], atol=0, rtol=0)
        torch.testing.assert_close(
            deferred.clean_prediction[modality], reference.clean_prediction[modality], atol=0, rtol=0
        )
    if use_insertion_head:
        assert deferred.insertion_logits is not None and reference.insertion_logits is not None
        assert deferred.insertion_logits.shape == (2, 16, 16)
        torch.testing.assert_close(deferred.insertion_logits, reference.insertion_logits, atol=0, rtol=0)
    else:
        assert deferred.insertion_logits is None
    if use_sequence_readout:
        assert deferred.trunk_sequence_logits is not None and reference.trunk_sequence_logits is not None
        torch.testing.assert_close(deferred.trunk_sequence_logits, reference.trunk_sequence_logits, atol=0, rtol=0)
        assert len(deferred.trajectory) == num_steps
        for frame_d, frame_r in zip(deferred.trajectory, reference.trajectory, strict=True):
            assert frame_d["sequence_logits"] is not None and frame_r["sequence_logits"] is not None
            torch.testing.assert_close(frame_d["sequence_logits"], frame_r["sequence_logits"], atol=0, rtol=0)

    if num_steps > 1 and use_insertion_head:
        assert seg1_ins_calls == 1 and seg2_ins_calls == 1
        assert seg2.insertion_logits is not None
        torch.testing.assert_close(seg2.insertion_logits, reference.insertion_logits, atol=0, rtol=0)

    # Single-step predict_step defaults to computing insertion logits and supports opting out.
    t_one = {m: torch.tensor([0.25, 0.25], device=device) for m in ("bb_ca", "local_latents")}
    step_with = model.predict_step(batch, initial_state, t_one)
    step_without = model.predict_step(batch, initial_state, t_one, compute_insertion_logits=False)
    assert ("insertion" in step_with) is use_insertion_head
    assert "insertion" not in step_without
    for modality in ("bb_ca", "local_latents"):
        torch.testing.assert_close(step_without[modality]["v"], step_with[modality]["v"], atol=0, rtol=0)


def test_supports_compute_insertion_logits_rejects_var_keyword_forwarding_wrappers() -> None:
    """Only explicit named ``compute_insertion_logits`` parameters trigger deferred insertion kwargs."""
    import functools

    from bionemo_ir._torch.modules.rfproteina.simulator import _supports_compute_insertion_logits

    def legacy_five_arg(
        state: object, times: object, clean: object, active: object, depth: object
    ) -> tuple[object, ...]:
        return state, times, clean, active, depth

    def forwarding_wrapper(*args: object, **kwargs: object) -> tuple[object, ...]:
        return legacy_five_arg(*args, **kwargs)

    def explicit_kw(
        state: object,
        times: object,
        clean: object,
        active: object,
        depth: object,
        *,
        compute_insertion_logits: bool = True,
    ) -> tuple[object, ...]:
        return state, times, clean, active, depth, compute_insertion_logits

    def positional_only(
        state: object, times: object, clean: object, active: object, compute_insertion_logits: object, /
    ) -> tuple[object, ...]:
        return state, times, clean, active, compute_insertion_logits

    def positional_fifth_named(
        state: object, times: object, clean: object, active: object, compute_insertion_logits: object
    ) -> tuple[object, ...]:
        return state, times, clean, active, compute_insertion_logits

    @functools.wraps(explicit_kw)
    def decorated_five_arg(
        state: object, times: object, clean: object, active: object, depth: object
    ) -> tuple[object, ...]:
        return explicit_kw(state, times, clean, active, depth)

    @functools.wraps(decorated_five_arg)
    def outer_forwarder_around_fixed(*args: object, **kwargs: object) -> tuple[object, ...]:
        return decorated_five_arg(*args, **kwargs)

    @functools.wraps(explicit_kw)
    def decorated_forwarder(*args: object, **kwargs: object) -> tuple[object, ...]:
        return explicit_kw(*args, **kwargs)

    @functools.wraps(legacy_five_arg)
    def decorated_legacy_forwarder(*args: object, **kwargs: object) -> tuple[object, ...]:
        return legacy_five_arg(*args, **kwargs)

    assert not _supports_compute_insertion_logits(legacy_five_arg)
    assert not _supports_compute_insertion_logits(forwarding_wrapper)
    assert not _supports_compute_insertion_logits(positional_only)
    assert not _supports_compute_insertion_logits(positional_fifth_named)
    assert not _supports_compute_insertion_logits(decorated_five_arg)
    assert not _supports_compute_insertion_logits(outer_forwarder_around_fixed)
    assert not _supports_compute_insertion_logits(decorated_legacy_forwarder)
    assert _supports_compute_insertion_logits(explicit_kw)
    assert _supports_compute_insertion_logits(decorated_forwarder)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    ("mode", "t_val", "center_every_step", "all_valid", "matched_noise", "scaled_drift", "requires_grad"),
    [
        ("vf", 0.35, False, True, False, False, False),
        ("vf", 0.35, True, False, False, False, False),
        ("vf_tsr", 0.35, False, True, False, False, False),
        ("vf_tsr", 0.35, True, False, True, False, False),
        ("vf_tsr", 0.35, True, False, False, True, False),
        ("vf_tsr", 0.99, False, True, False, False, False),
        ("vf_tsr", 0.35, True, False, False, False, True),
    ],
)
def test_fused_velocity_step_matches_tensor_path(
    dtype: torch.dtype,
    mode: str,
    t_val: float,
    center_every_step: bool,
    all_valid: bool,
    matched_noise: bool,
    scaled_drift: bool,
    requires_grad: bool,
) -> None:
    from bionemo_ir.models.rfproteina.config import RFProteinaVFStepConfig

    device = torch.device("cuda")
    torch.manual_seed(13)
    state = torch.randn(2, 16, 3, device=device, dtype=dtype, requires_grad=requires_grad)
    velocity = torch.randn(2, 16, 3, device=device, dtype=dtype, requires_grad=requires_grad)
    mask = torch.ones(2, 16, dtype=torch.bool, device=device)
    if not all_valid:
        mask[0, -3:] = False
        mask[1, -5:] = False
    mask_f = mask.unsqueeze(-1).to(state.dtype)
    inv_count = mask_f.sum(dim=-2, keepdim=True).clamp_min(1.0).reciprocal()
    t = torch.full((2,), t_val, device=device, dtype=torch.float32)
    dt_val = 0.05
    gt_val = 0.4
    dt = torch.tensor(dt_val, device=device, dtype=torch.float32)
    gt = torch.tensor(gt_val, device=device, dtype=torch.float32)
    config = RFProteinaVFStepConfig(
        sampling_mode=mode,
        center_every_step=center_every_step,
        tsr_matched_noise=matched_noise,
        tsr_scaled_score_drift=scaled_drift,
    )

    gen_ref = torch.Generator(device=device).manual_seed(17)
    gen_opt = torch.Generator(device=device).manual_seed(17)
    clean_ref = velocity_to_clean(state, velocity, t, mask)
    clean_opt = velocity_to_clean(state, velocity, t, mask, time_value=t_val, mask_value=mask_f, skip_mask=all_valid)
    assert clean_opt.dtype == clean_ref.dtype
    tol = 1e-5 if dtype == torch.float32 else 2e-3
    torch.testing.assert_close(clean_opt, clean_ref, atol=tol, rtol=tol)

    step_ref = velocity_flow_step(state, velocity, t, dt, gt, mask, config, generator=gen_ref, time_value=t_val)
    step_opt = velocity_flow_step(
        state,
        velocity,
        t,
        dt,
        gt,
        mask,
        config,
        generator=gen_opt,
        time_value=t_val,
        delta_time_value=dt_val,
        noise_rate_value=gt_val,
        mask_value=mask_f,
        inv_count=inv_count,
        skip_mask=all_valid,
    )
    assert step_opt.dtype == step_ref.dtype
    torch.testing.assert_close(step_opt, step_ref, atol=tol, rtol=tol)
    assert torch.equal(gen_opt.get_state(), gen_ref.get_state())


def test_vf_tsr_2d_centering_and_negative_delta_time_parity() -> None:
    from bionemo_ir._torch.modules.rfproteina.vf_tsr import _masked_center
    from bionemo_ir.models.rfproteina.config import RFProteinaVFStepConfig

    device = torch.device("cuda")
    x_2d = torch.randn(8, 3, device=device)
    centered = _masked_center(x_2d.clone(), None, skip_mask=True)
    assert centered.shape == (8, 3)
    torch.testing.assert_close(centered.mean(dim=0), torch.zeros(3, device=device), atol=1e-6, rtol=0)

    x_2d_grad = x_2d.clone().requires_grad_(True)
    centered_grad = _masked_center(x_2d_grad, None, skip_mask=True)
    assert centered_grad.shape == (8, 3)

    # Decreasing schedules (delta_time < 0) produce NaN on both tensor and scalar paths.
    state = torch.randn(2, 6, 3, device=device)
    velocity = torch.randn(2, 6, 3, device=device)
    mask = torch.ones(2, 6, dtype=torch.bool, device=device)
    t = torch.full((2,), 0.4, device=device)
    dt = torch.tensor(-0.1, device=device)
    gt = torch.tensor(0.2, device=device)
    cfg = RFProteinaVFStepConfig(sampling_mode="vf_tsr", center_every_step=False)
    ref = velocity_flow_step(state, velocity, t, dt, gt, mask, cfg, time_value=0.4)
    opt = velocity_flow_step(
        state,
        velocity,
        t,
        dt,
        gt,
        mask,
        cfg,
        time_value=0.4,
        delta_time_value=-0.1,
        noise_rate_value=0.2,
    )
    assert torch.isnan(ref).all() and torch.isnan(opt).all()


@pytest.mark.parametrize("scope", ["all", "unconditioned", "per_group"])
@pytest.mark.parametrize("mode", ["x_0", "x_1", "x_t"])
def test_sample_noised_backbone_cached_partitions_match_direct(scope: str, mode: str) -> None:
    device = torch.device("cuda")
    sim = RFProteinaSimulationConfig()
    sim.bb_ca.reference.stochastic_centering_scale = 0.5
    sim.bb_ca.reference.stochastic_centering_scope = scope
    sim.bb_ca.reference.stochastic_centering_mode = mode
    sim.bb_ca.reference.stochastic_centering_group_keys = ("chain_iid",)
    matcher = RFProteinaProductSpaceFlowMatcher(sim, latent_dim=4)

    mask = torch.ones(2, 16, dtype=torch.bool, device=device)
    mask[1, -4:] = False
    coord_mask = torch.zeros(2, 16, dtype=torch.bool, device=device)
    coord_mask[:, :3] = True
    groups = {
        "chain_iid": torch.cat(
            [torch.zeros(2, 8, dtype=torch.long, device=device), torch.ones(2, 8, dtype=torch.long, device=device)],
            dim=1,
        )
    }
    torch.manual_seed(5)
    target_bb = torch.randn(2, 16, 3, device=device)
    t_val = 0.35
    t_tensor = torch.tensor(t_val, device=device)
    mask_f = mask.unsqueeze(-1).to(target_bb.dtype)
    partitions = tuple(
        part.unsqueeze(-1).to(device=device, dtype=target_bb.dtype)
        for part in matcher.resolve_offset_partitions("bb_ca", mask, coord_mask, groups)
    )

    gen_ref = torch.Generator(device=device).manual_seed(17)
    gen_opt = torch.Generator(device=device).manual_seed(17)
    ref = matcher.sample_noised_backbone(
        target_bb,
        t_tensor,
        mask,
        generator=gen_ref,
        coordinate_condition_mask=coord_mask,
        groups=groups,
    )
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        opt = matcher.sample_noised_backbone(
            target_bb,
            t_tensor,
            mask,
            generator=gen_opt,
            coordinate_condition_mask=coord_mask,
            groups=groups,
            time_value=t_val,
            offset_partitions=partitions,
            mask_value=mask_f,
        )
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    torch.testing.assert_close(opt, ref, atol=1e-6, rtol=1e-6)
    assert torch.equal(gen_opt.get_state(), gen_ref.get_state())

    # 3D offset_partitions with mismatched dtype/device must not double-unsqueeze.
    mismatched_partitions = tuple(part.to(device="cpu", dtype=torch.float32) for part in partitions)
    target_bf16 = target_bb.to(torch.bfloat16)
    out_bf16 = matcher.sample_noised_backbone(
        target_bf16,
        t_tensor,
        mask,
        generator=torch.Generator(device=device).manual_seed(17),
        coordinate_condition_mask=coord_mask,
        groups=groups,
        time_value=t_val,
        offset_partitions=mismatched_partitions,
    )
    assert out_bf16.shape == target_bf16.shape
    assert out_bf16.dtype == torch.bfloat16


def test_prepare_denoise_step_zero_clean_handles_shape_and_inference_mode() -> None:
    from bionemo_ir._torch.sampling.contracts import SamplingContext
    from bionemo_ir._torch.sampling.flow_matching import (
        FlowMatchingIntegrator,
        FlowMatchingIntegratorConfig,
        FlowMatchingRolloutPlan,
        FlowMatchingState,
    )

    device = torch.device("cuda", 0)
    sched = FlowMatchingSchedule(times=torch.tensor([0.0, 0.5, 1.0], device=device))
    plan = FlowMatchingRolloutPlan(schedule={"x": sched}, device=device, dtype=torch.float32)
    integrator = FlowMatchingIntegrator(
        FlowMatchingIntegratorConfig(self_condition=False),
        initial_value={"x": torch.zeros(2, 4, 3, device=device)},
    )
    state_b2 = FlowMatchingState(
        value={"x": torch.zeros(2, 4, 3, device=device)},
        clean={"x": torch.zeros(2, 4, 3, device=device)},
    )
    state_b4 = FlowMatchingState(
        value={"x": torch.zeros(4, 4, 3, device=device)},
        clean={"x": torch.zeros(4, 4, 3, device=device)},
    )
    ctx = SamplingContext(generator=None, seed=None)
    with torch.inference_mode():
        step_b2 = integrator.prepare_denoise_step(0, state_b2, plan, ctx)
    assert step_b2.self_conditioning["x"].shape == (2, 4, 3)
    assert not step_b2.self_conditioning["x"].is_inference()
    step_b4 = integrator.prepare_denoise_step(0, state_b4, plan, ctx)
    assert step_b4.self_conditioning["x"].shape == (4, 4, 3)
    assert not step_b4.self_conditioning["x"].is_inference()


@pytest.mark.parametrize("inverse_folding", [False, True])
def test_rollout_loop_zero_cuda_syncs(inverse_folding: bool) -> None:
    """After step-0 static preparation, the multi-step rollout loop must not synchronize CUDA."""
    device = torch.device("cuda")
    sim = RFProteinaSimulationConfig()
    if inverse_folding:
        sim.bb_ca.reference.stochastic_centering_scale = 0.5
        sim.bb_ca.reference.stochastic_centering_scope = "per_group"
        sim.bb_ca.reference.stochastic_centering_mode = "x_0"
        sim.bb_ca.reference.stochastic_centering_group_keys = ("chain_iid",)
    model = (
        RFProteina(
            RFProteinaConfig(
                trunk=_small_trunk_config(),
                representation=RFProteinaRepresentationConfig(
                    input_schema="sequence_probability",
                    latent_dim=4,
                    recycle_conditioning="recycle_remaining",
                    recycle_remaining_dim=1,
                ),
                decoder=_small_decoder_config(),
                simulation=sim,
            )
        )
        .to(device)
        .eval()
    )
    init_module_weights(model)
    mask = torch.ones(1, 16, dtype=torch.bool, device=device)
    features = _native_static_features(mask)
    for token in representation_builder_module.SEQUENCE_PROBABILITY_TOKENS:
        features[f"condition_sequence-probability-{token}_1_residue"] = torch.full((1, 16), float("nan"), device=device)
    features["chain_iid"] = torch.cat(
        [torch.zeros(1, 8, dtype=torch.long, device=device), torch.ones(1, 8, dtype=torch.long, device=device)],
        dim=1,
    )
    x0 = {
        "bb_ca": torch.randn(1, 16, 3, device=device),
        "local_latents": torch.randn(1, 16, 4, device=device),
    }
    ts = {m: torch.linspace(0.05, 0.99, 7, device=device) for m in ("bb_ca", "local_latents")}
    gt = {m: torch.full((6,), 0.25, device=device) for m in ("bb_ca", "local_latents")}
    recycles = (4, 3, 2, 1, 1, 1)
    target_backbone = torch.randn(1, 16, 3, device=device) if inverse_folding else None

    zeros_bb = torch.zeros(1, 16, 3, device=device)
    zeros_lat = torch.zeros(1, 16, 4, device=device)
    model.velocity_model.forward = lambda *args, **kwargs: {
        "bb_ca": {"v": zeros_bb},
        "local_latents": {"v": zeros_lat},
    }

    previous = torch.cuda.get_sync_debug_mode()
    step_count = 0
    original_predict = model._predict

    def checked_predict(*args, **kwargs):
        nonlocal step_count
        if step_count == 1:
            torch.cuda.set_sync_debug_mode("error")
        step_count += 1
        return original_predict(*args, **kwargs)

    model._predict = checked_predict
    try:
        with torch.inference_mode():
            out = model.partial_simulation(
                features,
                x0,
                ts=ts,
                gt=gt,
                recycle_depths=recycles,
                seed=17,
                target_backbone=target_backbone,
            )
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    assert step_count == 6
    assert torch.isfinite(out.state["bb_ca"]).all()
    assert torch.isfinite(out.state["local_latents"]).all()


def test_rollout_edge_cases_mask_promotion_none_centering_and_mixed_time_dtypes() -> None:
    """Cover mixed-dtype mask preservation in vf_tsr, none-mode per_group centering, and mixed-dtype times."""
    from bionemo_ir._torch.modules.rfproteina.flow_matcher import RFProteinaProductSpaceFlowMatcher
    from bionemo_ir._torch.modules.rfproteina.representation_builder import (
        TIME_EMBEDDING_MAX_POSITIONS,
        RFProteinaRepresentationBuilder,
        _frequencies,
    )
    from bionemo_ir._torch.modules.rfproteina.vf_tsr import velocity_flow_step
    from bionemo_ir.models.rfproteina.config import (
        RFProteinaReferenceConfig,
        RFProteinaRepresentationConfig,
        RFProteinaVFStepConfig,
    )

    # 1. BF16 state + FP32 schedule time must preserve combined encodable mask_value.
    state = torch.randn(2, 6, 4, dtype=torch.bfloat16)
    vel = torch.randn(2, 6, 4, dtype=torch.bfloat16)
    t = torch.tensor([0.3, 0.3], dtype=torch.float32)
    dt = torch.tensor([0.1, 0.1], dtype=torch.float32)
    gt = torch.tensor([0.2, 0.2], dtype=torch.float32)
    padding_mask = torch.ones(2, 6, dtype=torch.bool)
    encodable_mask = torch.tensor([[1, 1, 1, 0, 0, 1], [1, 0, 1, 1, 1, 0]], dtype=torch.bool)
    mask_value = encodable_mask.unsqueeze(-1).to(torch.bfloat16)
    step_cfg = RFProteinaVFStepConfig(sampling_mode="vf_tsr", tsr_k=1.0, tsr_sigma=1.0)
    out = velocity_flow_step(
        state,
        vel,
        t,
        dt,
        gt,
        padding_mask,
        step_cfg,
        time_value=0.3,
        delta_time_value=0.1,
        noise_rate_value=0.2,
        mask_value=mask_value,
    )
    assert out.dtype == torch.float32
    assert torch.equal(out[~encodable_mask], torch.zeros_like(out[~encodable_mask]))

    # 2. stochastic_centering_mode="none" with per_group returns empty partitions without group tensors.
    ref_cfg = RFProteinaReferenceConfig(
        stochastic_centering_mode="none",
        stochastic_centering_scale=1.0,
        stochastic_centering_scope="per_group",
        stochastic_centering_group_keys=("chain_iid",),
    )
    assert RFProteinaProductSpaceFlowMatcher._resolve_partitions(ref_cfg, padding_mask, groups=None) == ()

    # 3. Mixed-dtype backbone/latent time inputs preserve per-modality rounding before FP32 cast.
    trunk_cfg = _small_trunk_config()
    rep_cfg = RFProteinaRepresentationConfig(time_embedding_dim=16, latent_dim=trunk_cfg.latent_dim)
    builder = RFProteinaRepresentationBuilder(rep_cfg, trunk_cfg)
    bb_t = torch.tensor([0.125, 0.375], dtype=torch.bfloat16)
    lat_t = torch.tensor([0.25, 0.625], dtype=torch.float32)
    actual = builder._time({"bb_ca": bb_t, "local_latents": lat_t})
    freqs = _frequencies(8, TIME_EMBEDDING_MAX_POSITIONS, bb_t.device)
    ref_parts = []
    for tensor in (bb_t, lat_t):
        angles = (tensor * TIME_EMBEDDING_MAX_POSITIONS).float().unsqueeze(-1) * freqs
        ref_parts.append(torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1))
    expected = torch.cat(ref_parts, dim=-1)
    torch.testing.assert_close(actual, expected, atol=0.0, rtol=0.0)

    # 4. t == 0.0 mixed-dtype promotion matches t > 0, partial pre-bound insertion kwarg is respected,
    # callable __call__ wraps are detected, and _recycle_basis bypasses CUDA graph capture.
    import functools

    from bionemo_ir._torch.modules.rfproteina.representation_builder import (
        _RECYCLE_BASIS_CACHE,
        _recycle_basis,
    )
    from bionemo_ir._torch.modules.rfproteina.simulator import _supports_compute_insertion_logits

    t0 = torch.tensor([0.0, 0.0], dtype=torch.float32)
    out0 = velocity_flow_step(state, vel, t0, dt, gt, padding_mask, step_cfg, time_value=0.0)
    assert out0.dtype == torch.float32

    def _base_pred(a, b, c, d, e, *, compute_insertion_logits=True):
        return {}

    def _pass_through(fn):
        @functools.wraps(fn)
        def _wrapped(*args, **kwargs):
            return fn(*args, **kwargs)

        return _wrapped

    assert not _supports_compute_insertion_logits(functools.partial(_base_pred, compute_insertion_logits=False))

    class _DecoratedKwCallable:
        @_pass_through
        def __call__(self, a, b, c, d, e, *, compute_insertion_logits=True):
            return {}

    class _DecoratedPos5Callable:
        @_pass_through
        def __call__(self, a, b, c, d, compute_insertion_logits):
            return {}

    class _DecoratedLegacyCallable:
        @_pass_through
        def __call__(self, a, b, c, d, e):
            return {}

    class _InstanceWrappedCallable:
        def __init__(self) -> None:
            self.__wrapped__ = _base_pred

        def __call__(self, *args, **kwargs):
            return _base_pred(*args, **kwargs)

    class _DecoratedMethods:
        @_pass_through
        def kw_predict(self, a, b, c, d, e, *, compute_insertion_logits=True):
            return {}

        @_pass_through
        def pos5_predict(self, a, b, c, d, compute_insertion_logits):
            return {}

    assert _supports_compute_insertion_logits(_DecoratedKwCallable())
    assert not _supports_compute_insertion_logits(_DecoratedPos5Callable())
    assert not _supports_compute_insertion_logits(_DecoratedLegacyCallable())
    assert _supports_compute_insertion_logits(_InstanceWrappedCallable())
    methods = _DecoratedMethods()
    assert _supports_compute_insertion_logits(methods.kw_predict)
    assert not _supports_compute_insertion_logits(methods.pos5_predict)

    if torch.cuda.is_available():
        _RECYCLE_BASIS_CACHE.clear()
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
            _ = _recycle_basis("recycle_index", 16, 4, torch.device("cuda"), torch.float32)
        assert not _RECYCLE_BASIS_CACHE
        b1 = _recycle_basis("recycle_index", 16, 4, torch.device("cuda"), torch.float32)
        b2 = _recycle_basis("recycle_index", 16, 4, torch.device("cuda", torch.cuda.current_device()), torch.float32)
        assert b1 is b2
        sched = FlowMatchingSchedule(times=torch.linspace(0.0, 1.0, 5, device="cuda"))
        assert sched._delta_times.shape == (4,) and sched._zero_noise_rate.shape == ()
