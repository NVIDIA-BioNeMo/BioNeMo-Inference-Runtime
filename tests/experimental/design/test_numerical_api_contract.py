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
"""The numerical API a host application binds to stays as it is, whatever the design task gains.

An external application reaches the design model through a small surface: it converts its own weights, configures
graphs, and calls the model's numerical methods per request, reading named fields off the results.
It passes most arguments by keyword, so a renamed parameter breaks it as surely as a renamed method.

This test pins that surface: the methods, every parameter name a caller passes, the result fields it reads, and the
configuration classes it builds. Work on the design workflow is additive, so these must never change. Changing one is a
breaking change for every host: update this list only together with the hosts that call it.

Nothing here loads weights or touches a device; it compares signatures and type definitions.
"""

from __future__ import annotations

import inspect
import typing
from collections.abc import Callable

import pytest

from bionemo_ir.models.rfproteina import (
    RFProteina,
    RFProteinaCleanStateEncoding,
    RFProteinaDecodedOutput,
    RFProteinaPrediction,
    RFProteinaSimulationConfig,
    RFProteinaSimulationOutput,
    RFProteinaState,
    RFProteinaTrajectoryFrame,
)
from bionemo_ir.models.rfproteina.config import RFProteinaModalitySimulationConfig, RFProteinaVFStepConfig

#: Methods a host application calls on the model.
REQUIRED_METHODS = (
    "from_reference_state_dicts",
    "configure_graphs",
    "graph_status",
    "reset_graphs",
    "prepare_batch",
    "predict_step",
    "partial_simulation",
    "encode",
    "decode",
)

#: Parameters a host passes by keyword, per method. A parameter missing from this list may still exist.
REQUIRED_PARAMETERS = {
    "from_reference_state_dicts": (
        "flow_state",
        "autoencoder_state",
        "simulation_config",
        "device",
        "attention_backend",
        "heads",
        "reference_config",
    ),
    "configure_graphs": ("capacity", "verify_capture", "max_tokens"),
    "encode": ("static_features",),
    "prepare_batch": ("batch", "batch_size"),
    "predict_step": ("batch", "x", "t", "self_conditioning", "recycle_depth", "context", "seed"),
    "partial_simulation": (
        "batch",
        "x",
        "start_step",
        "end_step",
        "initial_clean",
        "carry_self_condition",
        "ts",
        "gt",
        "recycle_depths",
        "context",
        "seed",
        "target_backbone",
        "save_trajectory_every",
    ),
    "decode": (
        "state",
        "padding_mask",
        "token_type",
        "can_be_encoded",
        "conditional_residue_type",
        "conditional_residue_mask",
    ),
}

#: Fields a host reads off each result.
REQUIRED_RESULT_FIELDS = {
    RFProteinaSimulationOutput: (
        "state",
        "clean_prediction",
        "insertion_logits",
        "trajectory",
        "trunk_sequence_logits",
    ),
    RFProteinaCleanStateEncoding: ("clean_state",),
}

#: Keys a host reads out of the decoder output and of a trajectory frame.
REQUIRED_DECODED_KEYS = ("coords", "sequence_logits", "residue_type", "atom_presence_logits")
REQUIRED_TRAJECTORY_KEYS = ("x_1", "x_t", "sequence_logits")

#: Keys a host reads out of ``graph_status()``.
REQUIRED_GRAPH_STATUS_KEYS = ("capacity", "active", "captured", "verified", "fallback")


def _method(name: str) -> Callable[..., object]:
    attribute = inspect.getattr_static(RFProteina, name)
    return attribute.__func__ if isinstance(attribute, classmethod) else attribute


@pytest.mark.parametrize("name", REQUIRED_METHODS)
def test_the_model_keeps_the_method_a_host_calls(name: str) -> None:
    assert callable(getattr(RFProteina, name, None)), f"a host application calls RFProteina.{name}"


@pytest.mark.parametrize("name", sorted(REQUIRED_PARAMETERS))
def test_the_model_keeps_the_parameter_names_a_host_passes(name: str) -> None:
    parameters = inspect.signature(_method(name)).parameters
    missing = [p for p in REQUIRED_PARAMETERS[name] if p not in parameters]
    assert not missing, f"RFProteina.{name} no longer accepts {missing}"
    positional = [
        p.name
        for p in parameters.values()
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.name not in ("self", "cls")
    ]
    # A host passes these positionally, so their order is part of the contract.
    expected_order = {
        "encode": ["static_features"],
        "prepare_batch": ["batch"],
        "predict_step": ["batch", "x", "t"],
        "partial_simulation": ["batch", "x"],
        "decode": ["state", "padding_mask"],
        "from_reference_state_dicts": ["flow_state", "autoencoder_state"],
    }.get(name)
    if expected_order is not None:
        assert positional[: len(expected_order)] == expected_order


@pytest.mark.parametrize("name", ("encode", "prepare_batch", "predict_step", "partial_simulation", "decode"))
def test_a_host_can_omit_every_optional_argument_of_a_per_request_call(name: str) -> None:
    """Only the arguments a host always passes are required; the rest keep defaults."""
    required = {
        "encode": {"static_features"},
        "prepare_batch": {"batch"},
        "predict_step": {"batch", "x", "t"},
        "partial_simulation": {"batch", "x", "ts", "gt", "recycle_depths", "carry_self_condition"},
        "decode": {"state", "padding_mask"},
    }[name]
    for parameter in inspect.signature(_method(name)).parameters.values():
        if parameter.name in ("self", "cls") or parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            continue
        if parameter.name not in required:
            assert parameter.default is not inspect.Parameter.empty, (
                f"RFProteina.{name}.{parameter.name} became required; a host that omits it breaks"
            )


@pytest.mark.parametrize(("result", "fields"), list(REQUIRED_RESULT_FIELDS.items()))
def test_a_result_keeps_the_fields_a_host_reads(result: type, fields: tuple[str, ...]) -> None:
    annotations = typing.get_type_hints(result)
    missing = [field for field in fields if field not in annotations]
    assert not missing, f"{result.__name__} no longer carries {missing}"


def test_the_decoded_output_and_trajectory_frames_keep_their_keys() -> None:
    decoded = set(RFProteinaDecodedOutput.__annotations__)
    assert not set(REQUIRED_DECODED_KEYS) - decoded, (
        f"decoder output lost {sorted(set(REQUIRED_DECODED_KEYS) - decoded)}"
    )
    frame = set(RFProteinaTrajectoryFrame.__annotations__)
    assert not set(REQUIRED_TRAJECTORY_KEYS) - frame, (
        f"trajectory frame lost {sorted(set(REQUIRED_TRAJECTORY_KEYS) - frame)}"
    )
    # The state a host hands in and gets back is a mapping of modality name to tensor.
    assert typing.get_origin(RFProteinaState) in (dict, None) or hasattr(RFProteinaState, "__annotations__")
    assert typing.get_type_hints(RFProteina.predict_step)["return"] == RFProteinaPrediction


def test_graph_status_reports_the_keys_a_host_reads() -> None:
    source = inspect.getsource(RFProteina.graph_status)
    missing = [key for key in REQUIRED_GRAPH_STATUS_KEYS if f'"{key}"' not in source]
    assert not missing, f"graph_status no longer reports {missing}"


def test_a_host_builds_the_simulation_config_from_its_own_sampler_settings() -> None:
    """A host passes plain dicts of its own configuration, as its adapter does."""
    config = RFProteinaSimulationConfig(
        bb_ca=RFProteinaModalitySimulationConfig(
            step={"sampling_mode": "vf_tsr", "tsr_k": 16.0, "tsr_sigma": 3.0, "tsr_scaled_score_drift": True},
            reference={
                "zero_com_noise": True,
                "stochastic_centering_mode": "x_0",
                "stochastic_centering_scale": 0.2,
                "stochastic_centering_scope": "per_group",
                "stochastic_centering_group_keys": ("molecule_iid",),
            },
        ),
        local_latents=RFProteinaModalitySimulationConfig(
            step={"sampling_mode": "vf_tsr", "tsr_k": 4.0, "tsr_sigma": 12.0, "tsr_scaled_score_drift": True},
            reference={"zero_com_noise": False, "stochastic_centering_mode": "none"},
        ),
    )
    assert isinstance(config.bb_ca.step, RFProteinaVFStepConfig)
    assert config.bb_ca.reference.stochastic_centering_group_keys == ("molecule_iid",)
    assert config.local_latents.step.tsr_sigma == 12.0


def test_the_design_task_adds_nothing_to_the_numerical_package() -> None:
    """The workflow layer builds on the numerical API; the model package must not import it back."""
    import bionemo_ir.models.rfproteina.components.sampler as sampler

    source = inspect.getsource(sampler)
    assert "experimental" not in source, "a model's components must not import the workflow layer"
