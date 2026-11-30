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
"""The plan a design run integrates: this model's schedules and recycle depths, and the generic partial start.

The references are the ``sample_schedule``, ``recycle_depths``, ``corrupt_batch`` and ``partial_simulation`` calls of
the upstream runs (``data/PROVENANCE.md``). Tolerances are frozen: the grids and noise rates are float32 results of the
same operations, so they must match exactly. The model owns its schedules
(:mod:`bionemo_ir.models.rfproteina.components.sampler`); the design task owns only the step arithmetic that a
program drives (:mod:`bionemo_ir.experimental.workflows.tasks.design.plan`), so a second design model reuses it.
"""

from __future__ import annotations

import pytest
import torch
from pydantic import ValidationError

from bionemo_ir.experimental.workflows.contracts import Plan
from bionemo_ir.experimental.workflows.tasks.design.engine import partial_t_for_fraction, remaining_steps
from bionemo_ir.models.rfproteina.components.sampler import (
    MODALITIES,
    RECYCLE_PRESETS,
    SamplerSpec,
    ScheduleSpec,
    build_schedule,
    make_times,
    recycle_depths,
    start_times,
)
from tests.experimental.design.fixtures import call, load_trace


def _start_step(num_steps: int, fraction: float) -> int:
    """The step a partial run starts at, the way the program resolves it."""
    return Plan(num_steps=num_steps).step_at(partial_t_for_fraction(num_steps, fraction))


_trace = load_trace
_call = call


def test_the_full_schedule_equals_the_upstream_grids_and_noise_rates() -> None:
    ts, gt = _call(_trace("unconditional"), "sample_schedule")["result"]
    schedule = build_schedule(SamplerSpec())
    assert schedule.nsteps == 60
    for name in MODALITIES:
        assert schedule.times[name].shape == ts[name].shape == (61,)
        assert torch.equal(schedule.times[name], ts[name]), f"{name} times"
        assert torch.equal(schedule.noise_rate[name], gt[name]), f"{name} noise rate"


def test_the_released_recycle_preset_runs_180_passes_in_the_upstream_order() -> None:
    reference = _call(_trace("unconditional"), "recycle_depths")["result"]
    depths = recycle_depths(SamplerSpec(), 60)
    assert list(depths) == list(reference)
    assert sum(depths) == 180


def test_a_half_trajectory_starts_where_the_upstream_corrupts_to() -> None:
    trace = _trace("partial")
    schedule = build_schedule(SamplerSpec())
    step = _start_step(60, 0.5)
    assert step == 30
    expected = _call(trace, "corrupt_batch")["t"]
    resolved = start_times(schedule, step)
    for name in MODALITIES:
        assert resolved[name] == pytest.approx(float(expected[name]), rel=0, abs=0), name
    # the modalities start at different times because their grids differ
    assert resolved["bb_ca"] != resolved["local_latents"]


def test_the_tail_the_upstream_integrates_is_the_tail_of_the_full_schedule() -> None:
    trace = _trace("partial")
    simulation = _call(trace, "partial_simulation")["args"]
    schedule = build_schedule(SamplerSpec())
    step = _start_step(60, 0.5)
    for name in MODALITIES:
        assert torch.equal(schedule.times[name][step:], simulation["ts"][name]), f"{name} times"
        assert torch.equal(schedule.noise_rate[name][step:], simulation["gt"][name]), f"{name} noise rate"
    assert list(recycle_depths(SamplerSpec(), 60)[step:]) == list(simulation["recycle_depths"])
    # the upstream asked for the schedule twice at the full step count and never at the tail's own count
    assert [c["args"]["nsteps"] for c in trace["calls"] if c["kind"] == "sample_schedule"] == [60, 60]


@pytest.mark.parametrize(
    ("fraction", "step"),
    [(1.0, 0), (0.5, 30), (0.25, 45), (1 / 60, 59), (0.34, 40), (0.35, 39), (0.3333, 40)],
)
def test_partial_start_step_leaves_round_fraction_times_steps_remaining(fraction: float, step: int) -> None:
    assert _start_step(60, fraction) == step
    assert remaining_steps(60, fraction) == 60 - step


@pytest.mark.parametrize("fraction", [0.0, -0.1, 1.5, 0.001])
def test_partial_start_step_rejects_fractions_with_no_step_to_run(fraction: float) -> None:
    with pytest.raises(ValueError, match="fraction"):
        _start_step(60, fraction)


def test_a_start_step_outside_the_plan_is_rejected() -> None:
    schedule = build_schedule(SamplerSpec())
    for step in (-1, 60):
        with pytest.raises(ValueError, match="start step"):
            start_times(schedule, step)


def test_every_preset_covers_the_released_step_count() -> None:
    for name, bands in RECYCLE_PRESETS.items():
        assert sum(width for width, _ in bands) == 60, name
        assert len(recycle_depths(SamplerSpec(recycle=name), 60)) == 60


def test_explicit_recycle_bands_must_cover_the_steps() -> None:
    assert recycle_depths(SamplerSpec(nsteps=4, recycle=((1, 3), (3, 1)))) == (3, 1, 1, 1)
    with pytest.raises(ValidationError, match="expected nsteps=4"):
        SamplerSpec(nsteps=4, recycle=((1, 3), (2, 1)))
    with pytest.raises(ValidationError, match="unknown recycle preset"):
        SamplerSpec(recycle="medium/sideways")


def test_a_schedule_without_a_tail_and_an_ode_noise_rate_build() -> None:
    spec = SamplerSpec.model_validate(
        {
            "nsteps": 10,
            "recycle": [[10, 1]],
            "bb_ca": {
                "schedule": {"mode": "uniform"},
                "gt": {"mode": "ode"},
                "step": {"sampling_mode": "vf"},
            },
            "local_latents": {
                "schedule": {"mode": "power", "p": 2.0},
                "gt": {"mode": "1-t/t", "p": 2.0, "clamp_val": 5.0},
                "step": {"sampling_mode": "vf"},
            },
        }
    )
    schedule = build_schedule(spec)
    assert torch.equal(schedule.times["bb_ca"], torch.linspace(0, 1, 11))
    assert torch.count_nonzero(schedule.noise_rate["bb_ca"]) == 0
    assert float(schedule.noise_rate["local_latents"].max()) <= 5.0
    assert torch.all(schedule.times["local_latents"][1:] > schedule.times["local_latents"][:-1])


@pytest.mark.parametrize(
    "bad",
    [
        {"mode": "power"},
        {"mode": "log", "p": 0.0},
        {"mode": "log", "p": float("nan")},
        {"mode": "log", "p": float("inf")},
        {"mode": "uniform", "tail_steps": 3, "tail_step_multiplier": 1},
        {"mode": "cosine"},
    ],
)
def test_invalid_schedule_settings_are_rejected(bad: dict) -> None:
    with pytest.raises(ValidationError):
        SamplerSpec.model_validate({"bb_ca": {"schedule": bad, "gt": {"mode": "ode"}, "step": {}}})


def test_a_tail_that_does_not_fit_the_step_count_is_rejected() -> None:
    spec = SamplerSpec.model_validate({"nsteps": 12, "recycle": [[12, 1]]})
    with pytest.raises(ValueError, match="tail_steps"):
        build_schedule(spec)


@pytest.mark.parametrize(
    ("schedule_cfg", "tsr_safe"),
    [
        ({"mode": "log", "p": 7.0}, True),
        ({"mode": "log", "p": 7.0}, False),
        ({"mode": "log", "p": 6.2, "tail_steps": 10, "tail_step_multiplier": 2}, True),
        ({"mode": "log", "p": 1e-8}, False),
        ({"mode": "power", "p": 1e-6}, True),
        ({"mode": "power", "p": 1e-4}, True),
    ],
)
def test_collapsed_schedules_are_rejected_before_reaching_tsr_ratio(schedule_cfg: dict, tsr_safe: bool) -> None:
    with pytest.raises(ValueError, match="schedule"):
        make_times(ScheduleSpec.model_validate(schedule_cfg), 60, tsr_safe=tsr_safe)


def test_build_schedule_rejects_log_grid_that_rounds_to_one_and_accepts_valid_steep_grid() -> None:
    collapsed = SamplerSpec.model_validate(
        {
            "bb_ca": {
                "schedule": {"mode": "log", "p": 7.0, "tail_steps": 10, "tail_step_multiplier": 2},
                "gt": {"mode": "1/t"},
                "step": {"sampling_mode": "vf_tsr", "tsr_k": 16.0, "tsr_sigma": 3.0},
            }
        }
    )
    with pytest.raises(ValueError, match="collapsed"):
        build_schedule(collapsed)

    steep_valid = SamplerSpec.model_validate(
        {
            "bb_ca": {
                "schedule": {"mode": "log", "p": 6.0, "tail_steps": 10, "tail_step_multiplier": 2},
                "gt": {"mode": "1/t"},
                "step": {"sampling_mode": "vf_tsr", "tsr_k": 16.0, "tsr_sigma": 3.0},
            }
        }
    )
    schedule = build_schedule(steep_valid)
    assert torch.all(schedule.times["bb_ca"][:-1] > 0.0)
    assert torch.all(schedule.times["bb_ca"][:-1] < 1.0)
    assert torch.all(torch.isfinite(schedule.noise_rate["bb_ca"]))
