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
"""RFProteína workflow integration, upstream tensor parity, and registry isolation."""

from __future__ import annotations

import inspect
import subprocess
import sys

import pytest
import torch

from bionemo_ir._torch.modules.rfproteina.flow_matcher import RFProteinaProductSpaceFlowMatcher
from bionemo_ir._torch.modules.rfproteina.representation_builder import RFProteinaRepresentationBuilder
from bionemo_ir.data.parsers.annotated_structure import read_annotated_structure, realize_segments
from bionemo_ir.experimental.workflows.adapter import factory_hook
from bionemo_ir.experimental.workflows.components import ModelComponentsFactory
from bionemo_ir.experimental.workflows.tasks.design.engine import GenerativeModel
from bionemo_ir.hubs.support_matrix import GenerativeSupportMatrix
from bionemo_ir.models.rfproteina import (
    CONDITION_NAMES,
    SEQUENCE_PROBABILITY_KEYS,
    RFProteina,
    condition_names_for_schema,
)
from bionemo_ir.models.rfproteina import modeling as rfproteina_modeling
from bionemo_ir.models.rfproteina.components import (
    SamplerSpec,
    Schedule,
    build_schedule,
    simulation_config_from_sampler,
    start_times,
)
from bionemo_ir.models.rfproteina.components.features import featurize
from bionemo_ir.models.rfproteina.config import (
    RFProteinaConfig,
    RFProteinaDecoderConfig,
    RFProteinaRepresentationConfig,
    RFProteinaTrunkConfig,
)
from bionemo_ir.models.rfproteina.factory import RFProteinaFactory
from bionemo_ir.registry import GenerativeRegistry
from tests._torch import init_module_weights
from tests.common.test_utils.rfproteina.ref_layers_from_oss import load_upstream_rdn_flow_matcher
from tests.experimental.design.fixtures import DATA, call, load_batch, load_trace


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
        "prepare_batch",
        "predict_step",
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
            "from bionemo_ir.models import rfproteina as rf; "
            "assert rf.CONDITION_NAMES is rf.condition_names.CONDITION_NAMES; "
            "assert rf.condition_names_for_schema('latest') is rf.SCHEMA_CONDITION_NAMES['latest']; "
            "assert len(rf.SEQUENCE_PROBABILITY_KEYS) == len(rf.SEQUENCE_PROBABILITY_TOKENS); "
            "rf.validate_conditions({}); "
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


def test_model_advertises_its_tensor_contract() -> None:
    assert RFProteina.condition_names == CONDITION_NAMES
    for schema in ("legacy_self_conditioned", "latest", "sequence_probability"):
        model = RFProteina.__new__(RFProteina)
        model.config = RFProteinaConfig(representation=RFProteinaRepresentationConfig(input_schema=schema))
        assert model.schema_condition_names == condition_names_for_schema(schema)


@pytest.mark.parametrize("entrypoint", ["encode", "partial_simulation", "prepare", "encode_state", "predict_step"])
@pytest.mark.parametrize("name", ["condition_unknown_1_atom", "mask_unknown_1_atom", "na_ss_unknown"])
def test_conditions_fail_before_numerical_work(entrypoint: str, name: str) -> None:
    # No weights or GPU allocation: invalid inputs must fail before using them.
    features = {name: torch.zeros(1)}
    model = RFProteina.__new__(RFProteina)
    with pytest.raises(ValueError, match=name):
        if entrypoint == "prepare":
            builder = RFProteinaRepresentationBuilder.__new__(RFProteinaRepresentationBuilder)
            builder.prepare(features)
        elif entrypoint == "encode":
            model.encode(features)
        elif entrypoint == "encode_state":
            model.encode_state({"features": features})
        elif entrypoint == "predict_step":
            model.predict_step(features, {}, {})
        else:
            model.partial_simulation(features, {}, ts={}, gt={}, recycle_depths=[])


def test_prepare_batch_rejects_non_tensor_conditions_before_filtering() -> None:
    model = RFProteina.__new__(RFProteina)
    with pytest.raises(TypeError, match="must be a tensor"):
        model.prepare_batch({"condition_sequence_1_residue": [1, 2], "metadata": "kept"})


@pytest.mark.parametrize("schema", ["legacy_self_conditioned", "latest", "sequence_probability"])
def test_canonical_conditions_reach_numerical_features(schema: str) -> None:
    builder = RFProteinaRepresentationBuilder(
        RFProteinaRepresentationConfig(input_schema=schema, latent_dim=4),
        RFProteinaTrunkConfig(token_dim=32, pair_dim=16, condition_dim=8, latent_dim=4, num_heads=4),
    )
    padding = torch.ones(1, 2, dtype=torch.bool)
    atoms = torch.ones(1, 2, 37, dtype=torch.bool)
    atoms[0, 0, 0] = False
    features = {
        "token_type": torch.zeros(1, 2, dtype=torch.long),
        "atom37_mask": atoms,
        **dict.fromkeys(SEQUENCE_PROBABILITY_KEYS, torch.full((1, 2), torch.nan)),
    }
    baseline, _, _ = builder._single_static(features, padding)
    selection = torch.zeros_like(atoms)
    selection[0, 0, :2] = True
    features.update(
        condition_hotspot_1_atom=selection,
        condition_pistack_1_atom=selection,
        condition_ChainCentroid_1_chain=torch.tensor([[[10.0, 20.0, 30.0], [torch.nan] * 3]]),
    )

    conditioned, _, centroid = builder._single_static(features, padding)

    # Each supported flag contributes one selected, occupied atom.
    difference = conditioned - baseline
    expected_flags = 1 if schema == "legacy_self_conditioned" else 2
    assert torch.count_nonzero(difference).item() == expected_flags
    assert difference.sum().item() == expected_flags
    torch.testing.assert_close(centroid, torch.tensor([[[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]]))


def test_predict_step_validates_inputs() -> None:
    """predict_step rejects invalid recycle_depth, missing modalities, and malformed time shapes."""
    model = RFProteina.__new__(RFProteina)
    model.state_dtype = torch.float32
    batch = {"padding_mask": torch.ones(2, 4, dtype=torch.bool)}
    x = {"bb_ca": torch.zeros(2, 4, 3), "local_latents": torch.zeros(2, 4, 4)}
    t = {"bb_ca": torch.zeros(2), "local_latents": torch.zeros(2)}
    with pytest.raises(ValueError, match="recycle_depth"):
        model.predict_step(batch, x, t, recycle_depth=-1)
    with pytest.raises(ValueError, match="modality"):
        model.predict_step(batch, {"bb_ca": x["bb_ca"]}, t)
    with pytest.raises(ValueError, match="t must provide modality"):
        model.predict_step(batch, x, {})
    with pytest.raises(ValueError, match="self_conditioning must provide modality"):
        model.predict_step(batch, x, t, self_conditioning={})
    with pytest.raises(ValueError, match="shape"):
        model.predict_step(batch, x, {"bb_ca": torch.zeros(3), "local_latents": t["local_latents"]})
    with pytest.raises(TypeError, match="torch.Tensor"):
        model.predict_step({**batch, "meta": "non-tensor"}, x, t)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="RFProteina pair features require CUDA")
@pytest.mark.parametrize(("run", "source"), [("unconditional", "unconditional_spec"), ("partial", "partial_input")])
def test_upstream_step_readout_matches_workflow_advance(run: str, source: str) -> None:
    """Compare the OSS consumer of a raw prediction with one workflow interval on the same recorded inputs.

    The upstream traces record inputs, not intermediate velocities. Use the same small, fixed network
    on both sides to isolate differences in feature preparation, mask handling, time and readout.
    """
    upstream = load_upstream_rdn_flow_matcher()
    args = call(load_trace(run), "partial_simulation")["args"]
    width = args["x"]["local_latents"].shape[-1]
    dims = {"token_dim": 32, "pair_dim": 16, "condition_dim": 8, "latent_dim": width}
    layers = {**dims, "num_layers": 2, "num_heads": 4, "pairwise_attention_backend": "SDPA"}
    torch.manual_seed(0)
    model = (
        RFProteina(
            RFProteinaConfig(
                dtype="bfloat16",
                trunk=RFProteinaTrunkConfig(
                    **layers, trimul_hidden_dim=8, recycle_enabled=True, use_sequence_readout=True
                ),
                representation=RFProteinaRepresentationConfig(
                    **dims, input_schema="sequence_probability", recycle_conditioning="recycle_remaining"
                ),
                decoder=RFProteinaDecoderConfig(**layers),
            )
        )
        .cuda()
        .eval()
    )
    init_module_weights(model)
    # The host supplies its own collated batch, state and scalar times.
    batch = model.prepare_batch(load_batch(run))
    state = {key: tensor.cuda() for key, tensor in args["x"].items()}
    times = {key: grid[0].cuda() for key, grid in args["ts"].items()}
    depths = tuple(args["recycle_depths"])
    prediction = model.predict_step(batch, state, times, recycle_depth=depths[0], seed=11)

    # The workflow starts at the original input, with no tensors copied from the upstream batch.
    structure = realize_segments(read_annotated_structure(DATA / f"{source}.cif.zst"))
    _, clean, extras = model.advance(
        {"features": featurize(structure)},
        state,
        (0, 1),
        (Schedule(times=args["ts"], noise_rate=args["gt"]), depths),
        generator=torch.Generator(device="cuda").manual_seed(11),
    )
    assert clean is not None
    for mode, value in state.items():
        matcher = upstream.RDNFlowMatcher(dim=value.shape[-1])
        mask = batch["flow_backbone_mask" if mode == "bb_ca" else "can_be_encoded"]
        expected = matcher.nn_out_add_clean_sample_prediction(value, times[mode], mask, prediction[mode])
        torch.testing.assert_close(clean[mode], expected["x_1"], rtol=0, atol=1e-5)
    torch.testing.assert_close(extras["sequence_logits"], prediction["sequence"]["logits"].cpu(), rtol=0, atol=0)
