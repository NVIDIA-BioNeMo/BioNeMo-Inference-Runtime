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

"""Compatibility tests for the deprecated ``bionemo_ir.pipeline`` proxy and ``build_processor`` API."""

from __future__ import annotations

import contextlib
import importlib
import inspect
import json
import subprocess
import sys
import warnings
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from bionemo_ir.data.schemas import InputRequest, Polymer
from bionemo_ir.data.utils import get_all_atom_types, get_all_residue_types
from bionemo_ir.experimental import workflows as experimental_workflows
from bionemo_ir.experimental.workflows import WorkflowConfig
from bionemo_ir.experimental.workflows.components import ModelComponentsFactory
from bionemo_ir.experimental.workflows.contracts import Capabilities
from bionemo_ir.experimental.workflows.processor import (
    PipelinedSerialProcessor,
    Processor,
    ProcessorConfig,
    _ProcessorBase,
)
from bionemo_ir.experimental.workflows.processor import utils as experimental_proc_utils
from bionemo_ir.experimental.workflows.stage import unpack_pipeline_row
from bionemo_ir.experimental.workflows.tasks.folding import (
    FoldingAdapter,
    FoldingEngineSpec,
    FoldingStagesSpec,
)
from bionemo_ir.experimental.workflows.tasks.folding import adapter as folding_adapter
from bionemo_ir.experimental.workflows.tasks.folding.engine import FoldingEngine
from bionemo_ir.experimental.workflows.tasks.folding.stages.configs import (
    EngineStageConfig,
    FeatureGeneratorStageConfig,
    ParallelismMode,
    ParserStageConfig,
    StageConfigBase,
    TokenizerStageConfig,
    WriterStageConfig,
)
from bionemo_ir.models.openfold3.config import OpenFold3Config
from bionemo_ir.pipeline._deprecation import deprecated
from bionemo_ir.pipeline.processor import engine_proc
from bionemo_ir.pipeline.processor.engine_proc import EngineProcessorConfig, build_processor
from tests.common.test_utils.synthetic_folding_outputs import multi_polymer_folding

_REPO_ROOT = Path(__file__).resolve().parents[2]
_THIS_FILE = Path(__file__).resolve()


@contextlib.contextmanager
def _assert_deprecated_here(match: str) -> Iterator[None]:
    with pytest.warns(DeprecationWarning, match=match) as recorded:
        yield
    assert len(recorded) == 1
    assert Path(recorded[0].filename).resolve() == _THIS_FILE


def _run_python(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_legacy_signatures_preserved() -> None:
    """``build_processor`` and ``EngineProcessorConfig`` retain their release/0.3.0rc0 signatures."""
    bp_sig = inspect.signature(build_processor)
    assert list(bp_sig.parameters) == ["config"]

    replica_sig = inspect.signature(EngineProcessorConfig.create_default_replica_mode_config)
    assert list(replica_sig.parameters) == [
        "model_source",
        "output_dir",
        "output_format",
        "parser_stage_actors",
        "tokenizer_stage_actors",
        "tokenizer_stage_num_cpus",
        "feature_generator_stage_actors",
        "feature_generator_stage_num_cpus",
        "engine_stage_num_gpus",
        "engine_stage_num_cpus",
        "engine_stage_memory",
        "writer_stage_actors",
        "writer_stage_num_cpus",
        "should_continue_on_error",
    ]
    assert replica_sig.parameters["output_format"].default == "pdb"
    assert replica_sig.parameters["should_continue_on_error"].default is True

    expected_fields = {
        "batch_size",
        "prefetch_workers",
        "max_prefetch_host_bytes",
        "pin_memory",
        "accelerator_type",
        "concurrency",
        "model_source",
        "runtime_env",
        "max_pending_requests",
        "max_concurrent_batches",
        "should_continue_on_error",
        "executor_backend",
        "engine_kwargs",
        "parser_stage",
        "tokenizer_stage",
        "feature_generator_stage",
        "writer_stage",
        "engine_stage",
        "metadata",
        "metadata_loader",
        "runtime_args",
        "compact_confidence",
    }
    assert expected_fields == set(EngineProcessorConfig.model_fields)
    assert issubclass(EngineProcessorConfig, ProcessorConfig)


def test_deprecated_decorator_preserves_plain_class_signature_and_cls_kwarg() -> None:
    @deprecated("OldThing is deprecated")
    class OldThing:
        def __init__(self, x: int, *, cls: str = "ok") -> None:
            self.x = x
            self.cls = cls

    assert list(inspect.signature(OldThing).parameters) == ["x", "cls"]
    with _assert_deprecated_here("OldThing is deprecated"):
        thing = OldThing(3, cls="custom")
    assert thing.x == 3
    assert thing.cls == "custom"


def test_engine_processor_config_emits_deprecation_and_preserves_validation() -> None:
    with _assert_deprecated_here("EngineProcessorConfig is deprecated"):
        cfg = EngineProcessorConfig(model_source="boltz-2")
    assert isinstance(cfg, EngineProcessorConfig)
    assert isinstance(cfg, ProcessorConfig)
    assert cfg.model_source == "boltz-2"
    assert cfg.compact_confidence is True
    assert cfg.executor_backend is None

    with pytest.warns(DeprecationWarning, match="EngineProcessorConfig is deprecated"):
        default_cfg = EngineProcessorConfig()
    assert default_cfg.model_source is None

    with pytest.warns(DeprecationWarning, match="EngineProcessorConfig is deprecated"):
        validated = EngineProcessorConfig.model_validate({"model_source": "boltz-2", "batch_size": 2})
    assert validated.batch_size == 2

    with (
        pytest.warns(DeprecationWarning, match="EngineProcessorConfig is deprecated"),
        pytest.raises(ValidationError),
    ):
        EngineProcessorConfig(model_source="boltz-2", max_concurrent_batches=0)


def test_create_default_replica_mode_config_warns_and_translates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine_proc, "get_available_gpu_count", lambda: 4)
    with _assert_deprecated_here("EngineProcessorConfig is deprecated"):
        cfg = EngineProcessorConfig.create_default_replica_mode_config(
            model_source="boltz-2",
            output_dir="/tmp/out",
            output_format="cif",
            writer_stage_actors=2,
            writer_stage_num_cpus=0,
            engine_stage_num_cpus=6,
            engine_stage_memory=1024,
        )
    assert cfg.executor_backend == "ray"
    assert cfg.should_continue_on_error is True
    assert cfg.parser_stage == ParserStageConfig(compute=4)
    assert cfg.tokenizer_stage == TokenizerStageConfig(compute=4, num_cpus=4)
    assert cfg.feature_generator_stage == FeatureGeneratorStageConfig(compute=4, num_cpus=8)
    assert cfg.writer_stage == WriterStageConfig(compute=2, output_path="/tmp/out", format="cif", num_cpus=0)
    assert cfg.engine_stage == EngineStageConfig(
        parallelism_mode=ParallelismMode.REPLICA,
        compute=4,
        num_cpus=6,
        memory=1024,
    )

    wf_cfg = cfg.to_workflow_config()
    assert isinstance(wf_cfg, WorkflowConfig)
    assert isinstance(wf_cfg.engine, FoldingEngineSpec)
    assert isinstance(wf_cfg.stages, FoldingStagesSpec)
    assert wf_cfg.execution.backend == "ray"
    assert wf_cfg.stages.writer == cfg.writer_stage
    assert wf_cfg.stages.engine == cfg.engine_stage

    monkeypatch.setattr(
        engine_proc,
        "get_available_gpu_count",
        lambda: pytest.fail("must not probe GPUs when all actor/GPU counts are explicit"),
    )
    with _assert_deprecated_here("EngineProcessorConfig is deprecated"):
        explicit = EngineProcessorConfig.create_default_replica_mode_config(
            model_source="boltz-2",
            output_dir="/tmp/out",
            parser_stage_actors=1,
            tokenizer_stage_actors=1,
            feature_generator_stage_actors=1,
            writer_stage_actors=1,
            engine_stage_num_gpus=1,
        )
    assert explicit.engine_stage.compute == 1


def test_compact_confidence_helpers_match_legacy_behavior() -> None:
    user_config = OpenFold3Config()
    with pytest.warns(DeprecationWarning, match="EngineProcessorConfig is deprecated"):
        cfg = EngineProcessorConfig(
            model_source="openfold3",
            compact_confidence=True,
            engine_kwargs={"config": user_config, "profile_inference": True},
        )
    engine_kwargs = cfg.folding_engine_kwargs()
    assert engine_kwargs["profile_inference"] is True
    assert engine_kwargs["config"].auxiliary_heads_config.compact_output is True
    assert engine_kwargs["config"] is not user_config
    assert user_config.auxiliary_heads_config.compact_output is False
    assert cfg.get_model_pretrained_config().auxiliary_heads_config.compact_output is True

    with pytest.warns(DeprecationWarning, match="EngineProcessorConfig is deprecated"):
        opt_out = EngineProcessorConfig(model_source="openfold3", compact_confidence=False)
    assert opt_out.get_model_pretrained_config().auxiliary_heads_config.compact_output is False
    assert "config" not in opt_out.folding_engine_kwargs()
    assert opt_out._apply_compact_confidence(user_config) is user_config

    with pytest.warns(DeprecationWarning, match="EngineProcessorConfig is deprecated"):
        none_compact = EngineProcessorConfig(
            model_source="openfold3", compact_confidence=True, engine_kwargs={"config": None}
        )
    assert none_compact.get_model_pretrained_config().auxiliary_heads_config.compact_output is True
    assert none_compact.folding_engine_kwargs()["config"].auxiliary_heads_config.compact_output is True

    with pytest.warns(DeprecationWarning, match="EngineProcessorConfig is deprecated"):
        none_raw = EngineProcessorConfig(
            model_source="openfold3", compact_confidence=False, engine_kwargs={"config": None}
        )
    assert none_raw.get_model_pretrained_config().auxiliary_heads_config.compact_output is False


@pytest.mark.parametrize(
    ("legacy_module", "attr", "target_module", "target_attr", "expected_msg"),
    [
        (
            "bionemo_ir.pipeline",
            "FoldingEngine",
            "bionemo_ir.experimental.workflows.tasks.folding",
            "FoldingEngine",
            "'bionemo_ir.pipeline' is deprecated",
        ),
        (
            "bionemo_ir.pipeline.base",
            "ModelComponentsFactory",
            "bionemo_ir.experimental.workflows.components",
            "ModelComponentsFactory",
            "'bionemo_ir.pipeline.base' is deprecated",
        ),
        (
            "bionemo_ir.pipeline.engine",
            "FoldingEngine",
            "bionemo_ir.experimental.workflows.tasks.folding.engine",
            "FoldingEngine",
            "'bionemo_ir.pipeline.engine' is deprecated",
        ),
        (
            "bionemo_ir.pipeline.processor",
            "Processor",
            "bionemo_ir.experimental.workflows.processor",
            "Processor",
            "'bionemo_ir.pipeline.processor' is deprecated",
        ),
        (
            "bionemo_ir.pipeline.processor.base",
            "SerialProcessor",
            "bionemo_ir.experimental.workflows.processor.base",
            "SerialProcessor",
            "'bionemo_ir.pipeline.processor.base' is deprecated",
        ),
        (
            "bionemo_ir.pipeline.processor.pipelined",
            "PipelinedSerialProcessor",
            "bionemo_ir.experimental.workflows.processor.pipelined",
            "PipelinedSerialProcessor",
            "'bionemo_ir.pipeline.processor.pipelined' is deprecated",
        ),
        (
            "bionemo_ir.pipeline.processor.utils",
            "get_available_gpu_count",
            "bionemo_ir.experimental.workflows.processor.utils",
            "get_available_gpu_count",
            "'bionemo_ir.pipeline.processor.utils' is deprecated",
        ),
        (
            "bionemo_ir.pipeline.stages",
            "ParserStage",
            "bionemo_ir.experimental.workflows.tasks.folding.stages",
            "ParserStage",
            "'bionemo_ir.pipeline.stages' is deprecated",
        ),
        (
            "bionemo_ir.pipeline.stages",
            "FoldingEngineStage",
            "bionemo_ir.experimental.workflows.tasks.folding.stages",
            "FoldingEngineStage",
            "'bionemo_ir.pipeline.stages' is deprecated",
        ),
        (
            "bionemo_ir.pipeline.stages.base",
            "StatefulStage",
            "bionemo_ir.experimental.workflows.stage",
            "StatefulStage",
            "'bionemo_ir.pipeline.stages.base' is deprecated",
        ),
        (
            "bionemo_ir.pipeline.stages.configs",
            "WriterStageConfig",
            "bionemo_ir.experimental.workflows.tasks.folding.stages.configs",
            "WriterStageConfig",
            "'bionemo_ir.pipeline.stages.configs' is deprecated",
        ),
        (
            "bionemo_ir.pipeline.stages.configs",
            "_StageConfigBase",
            "bionemo_ir.experimental.workflows.tasks.folding.stages.configs",
            "StageConfigBase",
            "import 'StageConfigBase' from 'bionemo_ir.experimental.workflows.tasks.folding.stages.configs'",
        ),
        (
            "bionemo_ir.pipeline.stages.engine_stage",
            "FoldingEngineStage",
            "bionemo_ir.experimental.workflows.tasks.folding.stages.engine_stage",
            "FoldingEngineStage",
            "'bionemo_ir.pipeline.stages.engine_stage' is deprecated",
        ),
        (
            "bionemo_ir.pipeline.stages.parser_stage",
            "ParserStage",
            "bionemo_ir.experimental.workflows.tasks.folding.stages.parser_stage",
            "ParserStage",
            "'bionemo_ir.pipeline.stages.parser_stage' is deprecated",
        ),
        (
            "bionemo_ir.pipeline.stages.tokenizer_stage",
            "TokenizerStage",
            "bionemo_ir.experimental.workflows.tasks.folding.stages.tokenizer_stage",
            "TokenizerStage",
            "'bionemo_ir.pipeline.stages.tokenizer_stage' is deprecated",
        ),
        (
            "bionemo_ir.pipeline.stages.feature_generator_stage",
            "FeatureGeneratorStage",
            "bionemo_ir.experimental.workflows.tasks.folding.stages.feature_generator_stage",
            "FeatureGeneratorStage",
            "'bionemo_ir.pipeline.stages.feature_generator_stage' is deprecated",
        ),
        (
            "bionemo_ir.pipeline.stages.writer_stage",
            "WriterStage",
            "bionemo_ir.experimental.workflows.tasks.folding.stages.writer_stage",
            "WriterStage",
            "'bionemo_ir.pipeline.stages.writer_stage' is deprecated",
        ),
    ],
)
def test_legacy_module_proxies_forward_with_deprecation(
    legacy_module: str,
    attr: str,
    target_module: str,
    target_attr: str,
    expected_msg: str,
) -> None:
    legacy = importlib.import_module(legacy_module)
    target = importlib.import_module(target_module)
    with _assert_deprecated_here(expected_msg):
        value = getattr(legacy, attr)
    assert value is getattr(target, target_attr)
    assert "deprecated_module_proxy" not in vars(legacy)


def test_proxy_legacy_extras_and_missing_attributes() -> None:
    from bionemo_ir.pipeline.processor import utils as legacy_utils
    from bionemo_ir.pipeline.stages import configs as legacy_configs

    with _assert_deprecated_here("extract_resource_kwargs' is deprecated and has no direct replacement"):
        extract = legacy_utils.extract_resource_kwargs
    assert extract.__name__ == "extract_resource_kwargs"
    assert extract({"env_vars": {"A": "1"}}, 2, None) == {"runtime_env": {"env_vars": {"A": "1"}}, "num_cpus": 2}
    assert extract(None, None, None) == {}

    with _assert_deprecated_here("import 'StageConfigBase'"):
        assert legacy_configs._StageConfigBase is StageConfigBase

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        assert not hasattr(legacy_configs, "DoesNotExist")
        assert not hasattr(legacy_utils, "__nonexistent_dunder__")
        assert not hasattr(legacy_configs, "deprecated_module_proxy")
    assert recorded == []


@pytest.mark.parametrize(
    ("legacy_module", "expected_symbols"),
    [
        ("bionemo_ir.pipeline.base", {"ModelComponentsFactory"}),
        ("bionemo_ir.pipeline.engine", {"FoldingEngine"}),
        ("bionemo_ir.pipeline.processor.base", {"Processor", "ProcessorConfig", "SerialProcessor"}),
        ("bionemo_ir.pipeline.processor.pipelined", {"PipelinedSerialProcessor"}),
        ("bionemo_ir.pipeline.processor.utils", {"get_available_gpu_count", "extract_resource_kwargs"}),
        ("bionemo_ir.pipeline.stages.configs", {"WriterStageConfig", "_StageConfigBase"}),
        ("bionemo_ir.pipeline.stages.writer_stage", {"WriterStage"}),
    ],
)
def test_star_import_discovers_proxied_exports_and_warns(
    legacy_module: str,
    expected_symbols: set[str],
) -> None:
    namespace: dict[str, Any] = {}
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always", DeprecationWarning)
        exec(f"from {legacy_module} import *", namespace)
    assert expected_symbols <= set(namespace)
    assert "deprecated_module_proxy" not in namespace
    assert any(issubclass(w.category, DeprecationWarning) for w in recorded)


def test_imports_stay_lazy_and_submodules_are_not_shadowed() -> None:
    """Fresh-process checks: submodule resolution isn't shadowed and lazy modules stay unloaded."""
    result = _run_python(
        "import sys, warnings\n"
        "warnings.simplefilter('ignore', DeprecationWarning)\n"
        "from bionemo_ir.pipeline.processor import utils\n"
        "assert utils.__name__ == 'bionemo_ir.pipeline.processor.utils', utils.__name__\n"
        "assert utils.extract_resource_kwargs(None, 2, None) == {'num_cpus': 2}\n"
        "from bionemo_ir.pipeline.processor.engine_proc import EngineProcessorConfig, build_processor\n"
        "assert not any(m == 'ray' or m.startswith('ray.') for m in sys.modules)\n"
        "forbidden = (\n"
        "    'bionemo_ir.experimental.workflows.adapter',\n"
        "    'bionemo_ir.experimental.workflows.config',\n"
        "    'bionemo_ir.experimental.workflows.workflow',\n"
        "    'bionemo_ir.experimental.workflows.tasks.folding.adapter',\n"
        "    'bionemo_ir.experimental.workflows.tasks.folding.oracle',\n"
        ")\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'engine_proc loaded: {loaded}'\n"
        "from bionemo_ir.pipeline.stages.configs import WriterStageConfig\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'configs loaded: {loaded}'\n"
    )
    assert result.returncode == 0, result.stderr


@pytest.fixture
def stubbed_folding_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    tokenizer = SimpleNamespace(
        context_generator_specs={},
        transform_specs=[],
        context_merger_func=lambda ctx: ctx,
    )
    feature_factory = SimpleNamespace(
        pre_init=None,
        feature_generator_specs=[],
        feature_collator_specs=[],
        features_merger_func=lambda feats: feats,
    )
    monkeypatch.setattr(folding_adapter, "get_tokenizer", lambda model_source: tokenizer)
    monkeypatch.setattr(folding_adapter, "get_feature_factory", lambda model_source: feature_factory)
    monkeypatch.setattr(folding_adapter, "get_all_residue_types", lambda model_source: [])
    monkeypatch.setattr(folding_adapter, "get_all_atom_types", lambda model_source: [])
    monkeypatch.setattr(folding_adapter.ModelRegistry, "get_factory", lambda model_source: ModelComponentsFactory)
    monkeypatch.setattr(FoldingEngine, "capabilities_for", classmethod(lambda cls, src, args=None: Capabilities()))
    monkeypatch.setattr(FoldingEngineSpec, "get_model_pretrained_config", lambda self: None)
    monkeypatch.setattr(FoldingEngineSpec, "folding_engine_kwargs", lambda self: {})
    monkeypatch.setattr(experimental_proc_utils, "get_cluster_gpu_count", lambda: 2)


def test_build_processor_serial_delegates_to_build_workflow(stubbed_folding_runtime: None) -> None:
    with pytest.warns(DeprecationWarning, match="EngineProcessorConfig is deprecated"):
        cfg = EngineProcessorConfig(
            model_source="stub-folding",
            batch_size=2,
            concurrency=(1, 3),
            max_pending_requests=4,
            max_concurrent_batches=5,
            should_continue_on_error=True,
            metadata={"ccd_path": "/tmp/ccd"},
            runtime_args={"recycling_steps": 3},
            parser_stage={"input_root": "/tmp/inputs"},
            tokenizer_stage=TokenizerStageConfig(init_context={"random_seed": 42}),
            writer_stage=WriterStageConfig(output_path="/tmp/out", format=["pdb", "cif"]),
        )

    wf_cfg = cfg.to_workflow_config()
    assert wf_cfg.execution.backend == "pipelined"
    assert wf_cfg.execution.prefetch == 2
    assert wf_cfg.execution.batch_size == 2
    assert wf_cfg.execution.concurrency == (1, 3)
    assert wf_cfg.execution.max_pending_requests == 4
    assert wf_cfg.execution.max_concurrent_batches == 5
    assert wf_cfg.execution.should_continue_on_error is True
    assert wf_cfg.engine.model_source == "stub-folding"
    assert wf_cfg.engine.metadata == {"ccd_path": "/tmp/ccd"}
    assert wf_cfg.engine.runtime_args == {"recycling_steps": 3}

    with _assert_deprecated_here("build_processor is deprecated"):
        processor = build_processor(cfg)
    assert isinstance(processor, PipelinedSerialProcessor)
    assert isinstance(processor, _ProcessorBase)
    assert processor.list_stage_names() == [
        "ParserStage",
        "TokenizerStage",
        "FeatureGeneratorStage",
        "ProgramStage",
        "WriterStage",
    ]
    assert processor.config.model_source == "stub-folding"
    assert processor.config.batch_size == 2
    assert processor.config.should_continue_on_error is True
    assert processor.get_stage_by_name("ParserStage").fn_constructor_kwargs["input_root"] == "/tmp/inputs"
    assert processor.get_stage_by_name("WriterStage").fn_constructor_kwargs["output_path"] == "/tmp/out"
    assert processor.get_stage_by_name("WriterStage").fn_constructor_kwargs["format"] == ["pdb", "cif"]
    processor.close()


def test_build_processor_ray_delegates_to_build_workflow(
    stubbed_folding_runtime: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    sentinel_processor = object()

    class _FakeWorkflow:
        def as_processor(self) -> Any:
            return sentinel_processor

    def _fake_build_workflow(wf_config: WorkflowConfig) -> _FakeWorkflow:
        captured["wf_config"] = wf_config
        return _FakeWorkflow()

    monkeypatch.setattr(experimental_workflows, "build_workflow", _fake_build_workflow)

    with pytest.warns(DeprecationWarning, match="EngineProcessorConfig is deprecated"):
        cfg = EngineProcessorConfig(
            model_source="stub-folding",
            executor_backend="ray",
            accelerator_type="H100",
            runtime_env={"env_vars": {"FOO": "bar"}},
            engine_stage=EngineStageConfig(compute=2, num_cpus=4, memory=2048),
        )
    with _assert_deprecated_here("build_processor is deprecated"):
        result = build_processor(cfg)

    assert result is sentinel_processor
    wf_config = captured["wf_config"]
    assert wf_config.execution.backend == "ray"
    assert wf_config.execution.accelerator_type == "H100"
    assert wf_config.execution.runtime_env == {"env_vars": {"FOO": "bar"}}
    assert wf_config.stages.engine == EngineStageConfig(compute=2, num_cpus=4, memory=2048)


def test_engine_proc_reexports_legacy_processor_types_with_deprecation() -> None:
    for name, expected in (
        ("Processor", Processor),
        ("ProcessorConfig", ProcessorConfig),
        ("_ProcessorBase", _ProcessorBase),
        ("PipelinedSerialProcessor", PipelinedSerialProcessor),
    ):
        with _assert_deprecated_here("bionemo_ir.pipeline.processor.engine_proc"):
            assert getattr(engine_proc, name) is expected


def test_build_processor_end_to_end_runs_legacy_records(
    stubbed_folding_runtime: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A processor built via legacy ``build_processor`` executes rows end-to-end through ``build_workflow``."""
    res_types = get_all_residue_types("openfold3")
    atom_types = get_all_atom_types("openfold3")
    monkeypatch.setattr(folding_adapter, "get_all_residue_types", lambda model_source: res_types)
    monkeypatch.setattr(folding_adapter, "get_all_atom_types", lambda model_source: atom_types)

    folding_output = {**multi_polymer_folding(), "ptm": 0.85, "model_inference_time": 0.25}

    def _create_stub_engine(self: FoldingAdapter, engine_args: dict[str, Any]) -> FoldingEngine:
        del self, engine_args
        engine = FoldingEngine.__new__(FoldingEngine)
        engine.model_cls = type("_StubModel", (), {"forward": lambda self, batch: {}})
        engine.runtime_args = {}
        engine.config = SimpleNamespace(all_samples=False, keep_extras=False)
        engine.execute = lambda batch: dict(folding_output)
        return engine

    monkeypatch.setattr(FoldingAdapter, "create_engine", _create_stub_engine)

    with pytest.warns(DeprecationWarning, match="EngineProcessorConfig is deprecated"):
        cfg = EngineProcessorConfig(
            model_source="stub-folding",
            metadata={},
            writer_stage=WriterStageConfig(output_path=str(tmp_path), format="pdb"),
        )
    with pytest.warns(DeprecationWarning, match="build_processor is deprecated"):
        processor = build_processor(cfg)

    try:
        rows = processor([{"record": InputRequest(input_id="req1", polymers=[Polymer(chain_id="A", sequence="MKV")])}])
    finally:
        processor.close()

    assert len(rows) == 1
    row = unpack_pipeline_row(rows[0])
    assert row["format"] == "pdb"
    assert row["output_path"] is not None
    assert Path(row["output_path"]).is_file()
    assert "ATOM" in row["output_raw"]
    assert json.loads(row["scores"])["ptm"] == pytest.approx(0.85)
    assert "FoldingEngine" in row["stage_timing_s"]
    assert row["__inference_error__"] == {"error_msg": None, "traceback": None}
