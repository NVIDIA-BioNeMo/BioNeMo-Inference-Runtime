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

"""The pieces every adapter needs, public so that an out-of-tree adapter copies none of them."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from pydantic import Field, ValidationError

from bionemo_ir import registry as registry_module
from bionemo_ir.data.utils import get_all_residue_types
from bionemo_ir.experimental.workflows import (
    CONDITIONING_COLUMN,
    CallableMetricsProvider,
    Capabilities,
    ExecutionSpec,
    MetricsScorerSpec,
    RescoreSpec,
    SinglePassSpec,
    StageConfigBase,
    StagesSpec,
    WorkflowConfig,
    coerce_capabilities,
    cpu_stage_defaults,
    factory_hook,
    get_adapter,
    register_metrics_provider,
    resolve_device,
)
from bionemo_ir.experimental.workflows.tasks.folding import FoldingAdapter, FoldingEngineSpec, FoldingStagesSpec
from bionemo_ir.hubs import local as local_hub
from bionemo_ir.hubs import metadata as metadata_hub
from bionemo_ir.hubs.local import LocalCheckpoint, register_checkpoint, resolve_local_checkpoint_path
from bionemo_ir.hubs.metadata import MetadataFile, load_metadata, register_metadata
from bionemo_ir.registry import GenerativeRegistry, ModelRegistry, ProtenixFactory
from tests.experimental.workflows.toy_adapter import ToyRowsAdapter


def test_a_device_the_caller_names_is_kept_with_its_index() -> None:
    assert resolve_device("cuda:1") == "cuda:1"
    assert resolve_device("cpu") == "cpu"
    assert resolve_device() == ("cuda" if torch.cuda.is_available() else "cpu")


def test_a_stage_inherits_what_the_execution_names() -> None:
    defaults = cpu_stage_defaults(ExecutionSpec(batch_size=3, concurrency=(1, 2), runtime_env={"env_vars": {"A": "1"}}))
    assert defaults == {"batch_size": 3, "compute": (1, 2), "runtime_env": {"env_vars": {"A": "1"}}}


def test_capabilities_come_as_the_object_or_as_a_mapping_that_imports_no_contracts() -> None:
    caps = Capabilities(segmentable=True)
    assert coerce_capabilities(caps) is caps
    assert coerce_capabilities({"segmentable": True, "batched": True}) == Capabilities(segmentable=True, batched=True)
    with pytest.raises(TypeError, match="expected Capabilities or mapping"):
        coerce_capabilities("segmentable")  # type: ignore[arg-type]


def test_a_factory_may_leave_a_hook_out() -> None:
    from bionemo_ir.experimental.workflows.components import ModelComponentsFactory

    class _Factory:
        @classmethod
        def capabilities(cls) -> dict[str, bool]:
            return {}

        not_callable = 3

    class _MinimalComponentsFactory(ModelComponentsFactory):
        @classmethod
        def get_model_class(cls):
            return object

    class _PostProcessorFactory(_MinimalComponentsFactory):
        @classmethod
        def get_postprocessor(cls):
            return object

    assert factory_hook(_Factory, "capabilities") is not None
    assert factory_hook(_Factory, "get_featurizer") is None
    assert factory_hook(_Factory, "not_callable") is None
    assert factory_hook(None, "capabilities") is None

    assert factory_hook(ModelComponentsFactory, "get_model_class") is None
    assert factory_hook(_MinimalComponentsFactory, "get_model_class") is not None
    for hook_name in ("get_tokenizer", "get_feature_factory", "get_postprocessor"):
        assert factory_hook(_MinimalComponentsFactory, hook_name) is None
        with pytest.raises(NotImplementedError):
            getattr(_MinimalComponentsFactory, hook_name)()
    assert factory_hook(_PostProcessorFactory, "get_postprocessor") is not None


class _ReaderConfig(StageConfigBase):
    input_root: str | None = None


class _WriterConfig(StageConfigBase):
    output_dir: str | None = None


class _Stages(StagesSpec):
    stage_configs = {"reader": _ReaderConfig, "writer": _WriterConfig}
    required_stages = ("reader",)

    reader: bool | _ReaderConfig = Field(default=True)
    writer: bool | _WriterConfig = Field(default=True)
    note: str = ""


def test_a_stages_spec_validates_its_sections_from_two_class_variables() -> None:
    stages = _Stages.model_validate({"reader": {"input_root": "/in"}, "writer": False, "note": "x"})
    assert stages.reader == _ReaderConfig(input_root="/in") and stages.writer is False and stages.note == "x"
    assert _Stages(reader=_ReaderConfig(input_root="a")).reader.input_root == "a"
    with pytest.raises(ValidationError, match="stages.reader cannot be False"):
        _Stages(reader=False)
    with pytest.raises(ValidationError, match=r"Extra inputs are not permitted for stages.writer: \['nope'\]"):
        _Stages.model_validate({"writer": {"nope": 1}})
    with pytest.raises(ValidationError, match=r"stages.reader.enabled=False is not supported"):
        _Stages.model_validate({"reader": {"enabled": False}})


def test_stage_configs_and_resolve_stage_config_reject_unknown_fields() -> None:
    from bionemo_ir.experimental.workflows.stage import EngineStageConfig, resolve_stage_config
    from bionemo_ir.experimental.workflows.tasks.folding.stages.configs import (
        FeatureGeneratorStageConfig,
        ParserStageConfig,
        TokenizerStageConfig,
        WriterStageConfig,
    )

    for cfg_cls in (
        StageConfigBase,
        EngineStageConfig,
        ParserStageConfig,
        TokenizerStageConfig,
        FeatureGeneratorStageConfig,
        WriterStageConfig,
        _ReaderConfig,
        _WriterConfig,
    ):
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            cfg_cls(misspelled_option=1)
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            resolve_stage_config({"misspelled_option": 1}, cfg_cls)

    resolved = resolve_stage_config(
        {"num_gpus": 0.5},
        EngineStageConfig,
        {"batch_size": 4, "model_source": "ignored-default"},
    )
    assert resolved.num_gpus == 0.5 and resolved.batch_size == 4


# A derived model --------------------------------------------------------------------------------------


@pytest.fixture
def derived_folding_model(monkeypatch: pytest.MonkeyPatch) -> str:
    """A fine-tune of a shipped folding model, registered under a name that says nothing of its family."""
    shipped = ProtenixFactory.get_supported_model_names()[0]

    class _Derived(ProtenixFactory):
        vocabulary_family = shipped

        @classmethod
        def get_supported_model_names(cls) -> list[str]:
            return ["lab-fine-tune"]

    monkeypatch.setattr(ModelRegistry, "_factories", dict(ModelRegistry._factories))
    ModelRegistry.register_factory(_Derived)
    return "lab-fine-tune"


def test_a_derived_model_names_the_vocabulary_it_shares(derived_folding_model: str) -> None:
    with pytest.raises(ValueError, match=r"vocabulary_family"):
        get_all_residue_types(derived_folding_model)
    stages = FoldingAdapter().post_stages(
        FoldingEngineSpec(model_source=derived_folding_model), FoldingStagesSpec(), ExecutionSpec()
    )
    mappings = stages[0].fn_constructor_kwargs["mappings"]
    assert mappings["res_type_mapping"] == dict(
        enumerate(get_all_residue_types(ProtenixFactory.get_supported_model_names()[0]))
    )


def test_a_derived_model_registers_where_its_checkpoint_comes_from(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(local_hub, "LOCAL_CHECKPOINTS", dict(local_hub.LOCAL_CHECKPOINTS))
    checkpoint = LocalCheckpoint(env="LAB_FINE_TUNE_CKPT", weights_only=True, state_dict_key="state_dict")
    assert resolve_local_checkpoint_path("lab-fine-tune") is None
    register_checkpoint("lab-fine-tune", checkpoint)
    register_checkpoint("lab-fine-tune", checkpoint)  # the same checkpoint again is a no-op
    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"")
    monkeypatch.setenv("LAB_FINE_TUNE_CKPT", str(weights))
    assert resolve_local_checkpoint_path("lab-fine-tune") == weights
    with pytest.raises(ValueError, match="already registered for 'lab-fine-tune'"):
        register_checkpoint("lab-fine-tune", LocalCheckpoint(env="OTHER", weights_only=True, state_dict_key=None))


def test_loading_an_unregistered_checkpoint_says_how_to_register_one() -> None:
    with pytest.raises(ValueError, match=r"no local checkpoint is registered for 'nobody'; call register_checkpoint"):
        local_hub.load_local_weights("nobody")


def test_a_derived_model_registers_its_metadata_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(metadata_hub, "HF_MODEL_METADATA", dict(metadata_hub.HF_MODEL_METADATA))
    files = [MetadataFile(metadata_key="ccd_path", repo_id=None, filename="ccd.pkl", env="LAB_CCD_PATH")]
    register_metadata("lab-fine-tune", files)
    register_metadata("lab-fine-tune", list(files))
    ccd = tmp_path / "ccd.pkl"
    ccd.write_bytes(b"")
    monkeypatch.setenv("LAB_CCD_PATH", str(ccd))
    assert load_metadata("lab-fine-tune", cache_dir=tmp_path) == {"ccd_path": str(ccd)}
    with pytest.raises(ValueError, match="already registered for 'lab-fine-tune'"):
        register_metadata("lab-fine-tune", [])


def test_a_generative_factory_that_replaces_another_is_logged(monkeypatch: pytest.MonkeyPatch) -> None:
    warned: list[str] = []
    monkeypatch.setattr(registry_module.logger, "warning", warned.append)
    monkeypatch.setattr(GenerativeRegistry, "_factories", dict(GenerativeRegistry._factories))
    GenerativeRegistry.register("probe-model", object)
    GenerativeRegistry.register("probe-model", object)  # the same factory again says nothing
    assert not warned
    GenerativeRegistry.register("probe-model", int)
    assert len(warned) == 1 and "probe-model" in warned[0]


@pytest.mark.parametrize("domain", ["design", "scoring", "folding"])
def test_a_program_that_drives_no_engine_validates_without_one(domain: str) -> None:
    adapter = get_adapter(domain)
    adapter.validate(None, RescoreSpec(), adapter.stages_spec(), ExecutionSpec(), {})
    assert WorkflowConfig(adapter=domain, program=RescoreSpec()).engine is None
    with pytest.raises(ValidationError, match="requires 'engine' or 'engines'"):
        WorkflowConfig(adapter=domain, program=SinglePassSpec())


# The base adapter -------------------------------------------------------------------------------------


def test_a_row_becomes_a_task_that_carries_its_conditioning() -> None:
    adapter = get_adapter("folding")
    row = {"__record_id": "r", CONDITIONING_COLUMN: {"target": "A"}}
    task = adapter.to_task(row)
    assert (task.task_id, task.batch, task.conditioning) == ("r", row, {"target": "A"})
    assert adapter.to_task({"__record_id": "r"}).conditioning == {}


def test_a_request_is_a_mapping_or_an_object_with_an_input_id() -> None:
    class _Own:
        input_id = 7

    adapter = get_adapter("folding")
    assert adapter.record_id({"input_id": "a"}) == "a"
    assert adapter.record_id(_Own()) == "7"
    assert adapter.record_id({"length": 100}) is None and adapter.record_id(object()) is None


@pytest.mark.usefixtures("toy_adapter")
def test_every_engine_of_a_configuration_is_validated_by_its_own_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def validate_engine(self: object, engine: Any) -> None:
        seen.append(engine.model_source)
        if engine.engine_kwargs.get("bad"):
            raise ValueError(f"{engine.model_source} was configured badly")

    monkeypatch.setattr(ToyRowsAdapter, "validate_engine", validate_engine)
    engines = {
        "gen": {"family": "toy_rows", "model_source": "first"},
        "aux": {"family": "toy_rows", "model_source": "second", "engine_kwargs": {"bad": True}},
    }
    with pytest.raises(ValidationError, match="second was configured badly"):
        WorkflowConfig(engines=engines)
    assert seen == ["first", "second"], "the second slot is checked too, not only the primary one"
    seen.clear()
    WorkflowConfig(engines={**engines, "aux": {**engines["aux"], "engine_kwargs": {}}})
    assert seen == ["first", "second"]


def test_a_metrics_scorer_may_name_a_provider_a_plugin_registers_later(
    toy_adapter: type[ToyRowsAdapter], isolated_registry: None
) -> None:
    spec = MetricsScorerSpec(provider="registered_by_a_plugin")  # a Python object is built before its plugin loads
    config = {"engine": {"family": "toy_rows", "model_source": "m"}, "scorers": {"x": spec}}
    with pytest.raises(ValidationError, match="unknown metrics provider 'registered_by_a_plugin'"):
        WorkflowConfig.model_validate(config)
    provider = CallableMetricsProvider.per_request("registered_by_a_plugin", lambda request: {"x": 1.0})
    register_metrics_provider("registered_by_a_plugin", lambda: provider)
    assert WorkflowConfig.model_validate(config).scorers["x"].provider == "registered_by_a_plugin"
