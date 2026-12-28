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
"""Tests for RFProteína host ergonomics, prepared step batches, and VF-TSR t=0 parity."""

from __future__ import annotations

import copy
import pickle
from typing import cast
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from bionemo_ir._torch.modules.rfproteina.vf_tsr import velocity_flow_step
from bionemo_ir.models.rfproteina import RFProteinaPreparedBatch, UnsupportedModelSemanticsError
from bionemo_ir.models.rfproteina.config import (
    RFProteinaModalitySimulationConfig,
    RFProteinaRepresentationConfig,
    RFProteinaSimulationConfig,
    RFProteinaTrunkConfig,
    RFProteinaVFStepConfig,
)
from bionemo_ir.models.rfproteina.convert import validate_reference_config
from tests._torch import init_module_weights
from tests._torch.test_rfd4_sampling import _native_static_features, _small_model


def test_vf_tsr_step_at_zero_time_emits_zero_delta_and_rejects_out_of_range() -> None:
    """VF-TSR step at ``t == 0`` returns a zero delta (with optional centering) and rejects ``t`` outside ``[0, 1)``."""
    torch.manual_seed(7)
    state = torch.randn(1, 5, 3)
    velocity = torch.randn(1, 5, 3)
    mask = torch.tensor([[True, True, True, True, False]])
    dt = torch.tensor([0.05])
    noise_rate = torch.tensor([1.0])

    config_uncentered = RFProteinaVFStepConfig(sampling_mode="vf_tsr", center_every_step=False)
    out = velocity_flow_step(state, velocity, torch.tensor([0.0]), dt, noise_rate, mask, config_uncentered)
    expected = state * mask.unsqueeze(-1).to(state.dtype)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)

    config_centered = RFProteinaVFStepConfig(sampling_mode="vf_tsr", center_every_step=True)
    out_centered = velocity_flow_step(
        state, velocity, torch.tensor([0.0]), dt, noise_rate, mask, config_centered, time_value=0.0
    )
    mean = expected[:, :4].mean(dim=1, keepdim=True)
    torch.testing.assert_close(out_centered, (expected - mean) * mask.unsqueeze(-1).to(state.dtype))

    for bad_t in (-0.1, 1.0, 1.2):
        with pytest.raises(ValueError, match=r"\[0, 1\)"):
            velocity_flow_step(
                state, velocity, torch.tensor([bad_t]), dt, noise_rate, mask, config_uncentered, time_value=bad_t
            )

    # Mixed-dtype promotion at t == 0.0 must match t > 0 across 0-D and 1-D schedule tensors.
    bf_state = state.to(torch.bfloat16)
    bf_vel = velocity.to(torch.bfloat16)
    for dt_t, nr_t, t_t, t_pos_t, cfg in (
        (
            torch.tensor(0.05, dtype=torch.float32),
            torch.tensor(0.1, dtype=torch.float32),
            torch.tensor([0.0], dtype=torch.float32),
            torch.tensor([0.2], dtype=torch.float32),
            config_uncentered,
        ),
        (
            torch.tensor([0.05], dtype=torch.float32),
            torch.tensor(0.1, dtype=torch.bfloat16),
            torch.tensor([0.0], dtype=torch.bfloat16),
            torch.tensor([0.2], dtype=torch.bfloat16),
            config_uncentered,
        ),
        (
            torch.tensor(0.05, dtype=torch.bfloat16),
            torch.tensor([0.1], dtype=torch.float32),
            torch.tensor([0.0], dtype=torch.bfloat16),
            torch.tensor([0.2], dtype=torch.bfloat16),
            RFProteinaVFStepConfig(sampling_mode="vf_tsr", center_every_step=False, t_lim_ode=0.9, t_lim_ode_below=0.0),
        ),
    ):
        out_zero = velocity_flow_step(bf_state, bf_vel, t_t, dt_t, nr_t, mask, cfg, time_value=0.0)
        out_pos = velocity_flow_step(bf_state, bf_vel, t_pos_t, dt_t, nr_t, mask, cfg, time_value=0.2)
        assert out_zero.dtype == out_pos.dtype


def test_unsupported_model_semantics_error_is_typed_value_error() -> None:
    """``validate_reference_config`` raises typed ``UnsupportedModelSemanticsError(ValueError)`` on semantic drift."""
    assert issubclass(UnsupportedModelSemanticsError, ValueError)
    with pytest.raises(UnsupportedModelSemanticsError, match="xt_pair_dist_max"):
        validate_reference_config(
            {"xt_pair_dist_max": 30.0},
            RFProteinaTrunkConfig(),
            RFProteinaRepresentationConfig(),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_prepare_step_batch_reuses_static_tracks_under_inference_mode_and_update_simulation_config() -> None:
    """``prepare_step_batch`` caches tracks across steps, rejects stale weights, and updates simulation atomically."""
    device = torch.device("cuda")
    model = _small_model().to(device).eval()
    init_module_weights(model)
    mask = torch.tensor([[True, True, True, True, True, False]], device=device)
    batch = model.prepare_batch(_native_static_features(mask))
    x = {
        "bb_ca": torch.randn(1, 6, 3, device=device) * mask[..., None],
        "local_latents": torch.randn(1, 6, model.config.trunk.latent_dim, device=device) * mask[..., None],
    }
    t = {"bb_ca": torch.tensor([0.3], device=device), "local_latents": torch.tensor([0.3], device=device)}

    with torch.inference_mode():
        inf_batch = {k: v.clone() for k, v in batch.items()}
        prepared = model.prepare_step_batch(inf_batch)
        assert isinstance(prepared, RFProteinaPreparedBatch)
        assert not prepared.padding_mask.is_inference()
        assert prepared.parts is not None and not prepared.parts.valid.is_inference()
        assert prepared.masks is not None and not prepared.masks.padding_mask.is_inference()
        expected = model.predict_step(batch, x, t, recycle_depth=1)
        with patch.object(
            model.representation_builder, "prepare", wraps=model.representation_builder.prepare
        ) as prep_spy:
            out1 = model.predict_step(prepared, x, t, recycle_depth=1)
            out2 = model.predict_step(prepared, x, t, recycle_depth=1)
            ts = {m: torch.tensor([0.2, 0.6, 1.0], device=device) for m in ("bb_ca", "local_latents")}
            gt = {m: torch.zeros(2, device=device) for m in ("bb_ca", "local_latents")}
            sim_prepared = model.partial_simulation(prepared, x, ts=ts, gt=gt, recycle_depths=[1, 1], seed=13)
            prep_spy.assert_not_called()
        sim_raw = model.partial_simulation(batch, x, ts=ts, gt=gt, recycle_depths=[1, 1], seed=13)

    torch.testing.assert_close(out1["bb_ca"]["v"], expected["bb_ca"]["v"], rtol=0, atol=0)
    torch.testing.assert_close(out2["bb_ca"]["v"], expected["bb_ca"]["v"], rtol=0, atol=0)
    torch.testing.assert_close(sim_prepared.state["bb_ca"], sim_raw.state["bb_ca"], rtol=0, atol=0)

    # Device mismatch on prepared batch fails loudly.
    cpu_prepared = RFProteinaPreparedBatch(
        features={k: v.cpu() for k, v in batch.items()},
        padding_mask=batch["padding_mask"].cpu(),
        emit_masks={"bb_ca": batch["padding_mask"].cpu(), "local_latents": batch["padding_mask"].cpu()},
    )
    with pytest.raises(ValueError, match="expected model device"):
        model.predict_step(cpu_prepared, x, t, recycle_depth=1)

    # update_simulation_config swaps integrator settings in place without clearing captured graphs.
    model.configure_graphs(capacity=2, verify_capture=False)
    model.predict_step(prepared, x, t, recycle_depth=1)
    captured_before = model.graph_status()["captured"]
    assert captured_before >= 1
    new_sim = RFProteinaSimulationConfig(
        self_condition=False,
        bb_ca=RFProteinaModalitySimulationConfig(step=RFProteinaVFStepConfig(sampling_mode="vf")),
        local_latents=RFProteinaModalitySimulationConfig(step=RFProteinaVFStepConfig(sampling_mode="vf")),
    )
    model.update_simulation_config(new_sim)
    assert model.config.simulation == new_sim
    assert model.simulator.config == new_sim
    assert model.graph_status()["captured"] == captured_before

    # Changing state_dtype invalidates _predict_step_cache while preserving captured graphs.
    model._predict_step_cache[frozenset()] = prepared
    model.update_simulation_config(new_sim.model_copy(update={"state_dtype": "bfloat16"}))
    assert model.state_dtype == torch.bfloat16
    assert not model._predict_step_cache
    model.update_simulation_config(new_sim)

    # Rejected simulation updates leave config, state_dtype, and simulator untouched.
    bad_sim = RFProteinaSimulationConfig(state_dtype="not_a_dtype")
    prev_config = model.config.simulation
    prev_dtype = model.state_dtype
    prev_sim = model.simulator
    with pytest.raises(ValueError, match="Unsupported state_dtype"):
        model.update_simulation_config(bad_sim)
    # Under `python -O`, str_dtype_to_torch strips its assert and returns None.
    with (
        patch("bionemo_ir.models.rfproteina.modeling.str_dtype_to_torch", return_value=None),
        pytest.raises(ValueError, match="Unsupported state_dtype"),
    ):
        model.update_simulation_config(bad_sim)
    assert model.config.simulation == prev_config
    assert model.state_dtype == prev_dtype
    assert model.simulator is prev_sim

    with pytest.raises(TypeError, match="RFProteinaSimulationConfig"):
        model.update_simulation_config(cast(RFProteinaSimulationConfig, {"self_condition": False}))

    # Reloading representation_builder weights invalidates prior prepared batches on both paths.
    model.reset_graphs()
    updated_state = {
        k: (v + 0.5 if v.is_floating_point() else v.clone())
        for k, v in model.representation_builder.state_dict().items()
    }
    model.representation_builder.load_state_dict(updated_state)
    with pytest.raises(ValueError, match="prepare_step_batch"):
        model.predict_step(prepared, x, t, recycle_depth=1)
    with pytest.raises(ValueError, match="prepare_step_batch"):
        model.partial_simulation(prepared, x, ts=ts, gt=gt, recycle_depths=[1, 1], seed=13)

    fresh_prepared = model.prepare_step_batch(batch)
    fresh_out = model.predict_step(fresh_prepared, x, t, recycle_depth=1)
    raw_out = model.predict_step(batch, x, t, recycle_depth=1)
    torch.testing.assert_close(fresh_out["bb_ca"]["v"], raw_out["bb_ca"]["v"], rtol=0, atol=0)

    # In-place parameter edits on representation_builder also reject stale prepared batches.
    first_param = next(model.representation_builder.parameters())
    with torch.no_grad():
        first_param.add_(0.25)
    with pytest.raises(ValueError, match="prepare_step_batch"):
        model.predict_step(fresh_prepared, x, t, recycle_depth=1)

    # representation_builder remains picklable/deepcopyable without parent weakref hooks.
    assert pickle.loads(pickle.dumps(model.representation_builder)) is not None
    assert copy.deepcopy(model.representation_builder) is not None

    # Swapping a square parameter for a transposed view (same data_ptr, _version == 0) invalidates prepared batches.
    square_submodule = next(
        submodule
        for submodule in model.representation_builder.modules()
        if isinstance(getattr(submodule, "weight", None), nn.Parameter)
        and submodule.weight.ndim == 2
        and submodule.weight.shape[0] == submodule.weight.shape[1]
    )
    with torch.no_grad():
        square_submodule.weight = nn.Parameter(square_submodule.weight.detach().clone())
        view_prepared = model.prepare_step_batch(batch)
        square_submodule.weight = nn.Parameter(square_submodule.weight.t())
    with pytest.raises(ValueError, match="prepare_step_batch"):
        model.predict_step(view_prepared, x, t, recycle_depth=1)

    # Models constructed inside inference_mode lack parameter version counters: refuse reusable
    # prepared batches and bypass the raw step cache rather than serving stale tracks.
    with torch.inference_mode():
        inf_model = _small_model().to(device).eval()
        init_module_weights(inf_model)
        with pytest.raises(RuntimeError, match="versioned representation_builder parameters"):
            inf_model.prepare_step_batch(batch)
        inf_model.predict_step(batch, x, t, recycle_depth=1)
        assert not inf_model._predict_step_cache
