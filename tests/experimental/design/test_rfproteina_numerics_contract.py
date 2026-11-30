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
"""CPU contract tests for RFProteína workflow integration, flow-matcher corruption, and registry isolation."""

from __future__ import annotations

import inspect
import subprocess
import sys

import pytest
import torch

from bionemo_ir._torch.modules.rfproteina.flow_matcher import RFProteinaProductSpaceFlowMatcher
from bionemo_ir.experimental.workflows.adapter import factory_hook
from bionemo_ir.experimental.workflows.components import ModelComponentsFactory
from bionemo_ir.experimental.workflows.tasks.design.engine import GenerativeModel
from bionemo_ir.hubs.support_matrix import GenerativeSupportMatrix
from bionemo_ir.models.rfproteina import modeling as rfproteina_modeling
from bionemo_ir.models.rfproteina.components import (
    SamplerSpec,
    build_schedule,
    simulation_config_from_sampler,
    start_times,
)
from bionemo_ir.models.rfproteina.factory import RFProteinaFactory
from bionemo_ir.models.rfproteina.modeling import RFProteina
from bionemo_ir.registry import GenerativeRegistry
from tests.experimental.design.fixtures import call, load_batch, load_trace


def test_rfproteina_modeling_implements_generative_model_without_importing_experimental() -> None:
    source = inspect.getsource(rfproteina_modeling)
    assert "experimental" not in source
    for method in (
        "from_bundle",
        "from_checkpoints",
        "plan_steps",
        "schedule",
        "encode_state",
        "sample_reference",
        "corrupt",
        "advance",
        "decode_batch",
    ):
        assert callable(getattr(RFProteina, method, None)), method
    assert isinstance(RFProteina.__new__(RFProteina), GenerativeModel)


def test_generative_registry_registers_rfproteina_without_loading_modeling() -> None:
    assert GenerativeSupportMatrix.RFProteina in GenerativeRegistry.get_models()
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, bionemo_ir; "
            "from bionemo_ir.registry import GenerativeRegistry; "
            "assert 'rfproteina' in GenerativeRegistry.get_models(); "
            "assert not any(m.endswith('.modeling') for m in sys.modules)",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_rfproteina_factory_conforms_to_model_components_factory() -> None:
    assert issubclass(RFProteinaFactory, ModelComponentsFactory)
    assert GenerativeRegistry.get_factory(GenerativeSupportMatrix.RFProteina) is RFProteinaFactory
    assert GenerativeRegistry.get_model_class(GenerativeSupportMatrix.RFProteina) is RFProteina
    assert GenerativeRegistry.get_engine_class(GenerativeSupportMatrix.RFProteina) is None
    assert GenerativeRegistry.get_default_runtime_args(GenerativeSupportMatrix.RFProteina) == (
        RFProteinaFactory.get_default_runtime_args()
    )

    RFProteinaFactory.validate_runtime_args(RFProteinaFactory.get_default_runtime_args())
    with pytest.raises(ValueError, match="unsupported RFProteína runtime_args"):
        RFProteinaFactory.validate_runtime_args({"bogus": 1})

    for hook_name in ("get_tokenizer", "get_feature_factory", "get_postprocessor"):
        assert factory_hook(RFProteinaFactory, hook_name) is None
        with pytest.raises(NotImplementedError):
            getattr(RFProteinaFactory, hook_name)()


def test_flow_matcher_corrupt_matches_linear_interpolation_with_recorded_noise() -> None:
    trace = load_trace("partial")
    batch = load_batch("partial")
    corrupt_call = call(trace, "corrupt_batch")
    expected_x0 = corrupt_call["x_0"]
    expected_x1 = corrupt_call["x_1"]
    expected_xt = corrupt_call["x_t"]

    sim_cfg = simulation_config_from_sampler(
        SamplerSpec(),
        {
            "bb_ca": {
                "zero_com_noise": True,
                "stochastic_centering_mode": "x_0",
                "stochastic_centering_scale": 0.2,
                "stochastic_centering_scope": "per_group",
                "stochastic_centering_group_keys": ("molecule_iid",),
            },
            "local_latents": {"zero_com_noise": False, "stochastic_centering_mode": "none"},
        },
    )
    fm = RFProteinaProductSpaceFlowMatcher(sim_cfg, latent_dim=32)
    schedule = build_schedule(SamplerSpec())
    times = start_times(schedule, 30)

    padding_mask = batch["padding_mask"]
    groups = {"molecule_iid": batch["molecule_iid"]}

    # Using recorded x_0 (with stochastic offset recorded in first_draws[3] for bb_ca), verify exact interpolation.
    x0_with_offset = {
        "bb_ca": expected_x0["bb_ca"] + 0.2 * trace["first_draws"][3].unsqueeze(-2),
        "local_latents": expected_x0["local_latents"],
    }
    for mode in ("bb_ca", "local_latents"):
        rebuilt = fm._interpolate_modality(
            type(fm.modalities[mode])(
                fm.modalities[mode].dim,
                fm.modalities[mode].config.model_copy(update={"stochastic_centering_mode": "none"}),
            ),
            x0_with_offset[mode],
            expected_x1[mode],
            times[mode],
            padding_mask,
            1,
            torch.float32,
            None,
            None,
            groups,
        )
        torch.testing.assert_close(rebuilt, expected_xt[mode], atol=1e-6, rtol=1e-6)
