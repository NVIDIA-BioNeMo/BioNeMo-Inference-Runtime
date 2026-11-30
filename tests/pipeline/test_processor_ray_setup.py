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

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from bionemo_ir.experimental.workflows import ExecutionSpec, ProgramStage, SinglePassSpec
from bionemo_ir.experimental.workflows.components import ModelComponentsFactory
from bionemo_ir.experimental.workflows.processor import normalize_cpu_stage_concurrency
from bionemo_ir.experimental.workflows.processor import utils as processor_utils
from bionemo_ir.experimental.workflows.tasks.folding import (
    FoldingAdapter,
    FoldingEngineSpec,
    FoldingStagesSpec,
)
from bionemo_ir.experimental.workflows.tasks.folding import adapter as folding_adapter


@pytest.fixture
def folding_setup(monkeypatch: pytest.MonkeyPatch) -> tuple[FoldingAdapter, FoldingEngineSpec, FoldingStagesSpec]:
    tokenizer = SimpleNamespace(context_generator_specs={}, transform_specs=[], context_merger_func=None)
    feature_factory = SimpleNamespace(
        pre_init=None, feature_generator_specs=[], feature_collator_specs=[], features_merger_func=None
    )
    monkeypatch.setattr(folding_adapter, "get_tokenizer", lambda model_source: tokenizer)
    monkeypatch.setattr(folding_adapter, "get_feature_factory", lambda model_source: feature_factory)
    monkeypatch.setattr(folding_adapter, "get_all_residue_types", lambda model_source: [])
    monkeypatch.setattr(folding_adapter, "get_all_atom_types", lambda model_source: [])
    monkeypatch.setattr(folding_adapter.ModelRegistry, "get_factory", lambda model_source: ModelComponentsFactory)
    monkeypatch.setattr(processor_utils, "get_cluster_gpu_count", lambda: 1)
    monkeypatch.setattr(FoldingEngineSpec, "get_model_pretrained_config", lambda self: None)
    monkeypatch.setattr(FoldingEngineSpec, "folding_engine_kwargs", lambda self: {})

    stage_settings = {
        "compute": (2, 3),
        "batch_size": 4,
        "runtime_env": {"env_vars": {"STAGE_TEST": "1"}},
        "num_cpus": 2,
        "memory": 1024,
        "compute_by_rows": False,
        "drop_keys": ["stage_test"],
    }
    engine = FoldingEngineSpec(model_source="stage-test", metadata={})
    stages = FoldingStagesSpec(
        parser=stage_settings,
        tokenizer=stage_settings,
        feature_generator=stage_settings,
        writer=stage_settings,
    )
    return FoldingAdapter(), engine, stages


def test_folding_adapter_import_avoids_ray() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from bionemo_ir.experimental.workflows.tasks.folding import "
            "FoldingAdapter, FoldingEngineSpec, FoldingStagesSpec; "
            "assert not any(name == 'ray' or name.startswith('ray.') for name in sys.modules)",
        ],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr


def test_serial_stages_skip_ray_kwargs(
    folding_setup: tuple[FoldingAdapter, FoldingEngineSpec, FoldingStagesSpec],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "ray", None)
    monkeypatch.setitem(sys.modules, "ray.data", None)
    adapter, engine, stages_spec = folding_setup
    execution = ExecutionSpec(backend="inline")

    prep = list(adapter.prep_stages(engine, stages_spec, execution))
    binding = adapter.engine_binding(engine, stages_spec, execution)
    post = list(adapter.post_stages(engine, stages_spec, execution))

    assert len(prep) == 3 and len(post) == 1
    for stage in [*prep, *post]:
        assert stage.map_batches_kwargs == {}
        assert stage.compute_by_rows is False
        assert stage.drop_keys == ["stage_test"]
    assert binding.map_batches_kwargs["num_gpus"] == 1


def test_ray_stages_preserve_resources(
    folding_setup: tuple[FoldingAdapter, FoldingEngineSpec, FoldingStagesSpec],
) -> None:
    from ray.data import ActorPoolStrategy

    adapter, engine, stages_spec = folding_setup
    execution = ExecutionSpec(backend="ray")

    prep = list(adapter.prep_stages(engine, stages_spec, execution))
    binding = adapter.engine_binding(engine, stages_spec, execution)
    post = list(adapter.post_stages(engine, stages_spec, execution))

    for stage in [*prep, *post]:
        kwargs = stage.map_batches_kwargs
        assert isinstance(kwargs["compute"], ActorPoolStrategy)
        assert kwargs["compute"].min_size == 2
        assert kwargs["compute"].max_size == 3
        assert kwargs["zero_copy_batch"] is True
        assert kwargs["batch_size"] == 4
        assert kwargs["num_cpus"] == 2
        assert kwargs["memory"] == 1024
        assert kwargs["runtime_env"] == {"env_vars": {"STAGE_TEST": "1"}}
    assert binding.map_batches_kwargs["num_gpus"] == 1
    assert isinstance(binding.map_batches_kwargs["compute"], ActorPoolStrategy)


@pytest.mark.parametrize("num_cpus", [None, 0.0, 0.5, 2.0])
def test_ray_engine_stage_preserves_cpu_reservation(
    folding_setup: tuple[FoldingAdapter, FoldingEngineSpec, FoldingStagesSpec],
    num_cpus: float | None,
) -> None:
    adapter, engine, _ = folding_setup
    stages_spec = FoldingStagesSpec(engine={"compute": 1, "num_cpus": num_cpus})
    binding = adapter.engine_binding(engine, stages_spec, ExecutionSpec(backend="ray"))
    stage = ProgramStage.create(
        adapter,
        binding.engine_args,
        SinglePassSpec(),
        map_batches_kwargs=binding.map_batches_kwargs,
        drop_keys=binding.drop_keys,
    )
    kwargs = stage.get_dataset_map_batches_kwargs(batch_size=1)
    if num_cpus is None:
        assert "num_cpus" not in stage.map_batches_kwargs
        assert "num_cpus" not in kwargs
    else:
        assert stage.map_batches_kwargs["num_cpus"] == num_cpus
        assert kwargs["num_cpus"] == num_cpus


@pytest.mark.parametrize("engine_num_cpus, expected_num_cpus", [(4, 4), (2, 2)])
def test_ray_engine_stage_autosizes_across_available_gpus(
    folding_setup: tuple[FoldingAdapter, FoldingEngineSpec, FoldingStagesSpec],
    monkeypatch: pytest.MonkeyPatch,
    engine_num_cpus: int,
    expected_num_cpus: int,
) -> None:
    monkeypatch.setattr(processor_utils, "get_cluster_gpu_count", lambda: 8)
    adapter, engine, _ = folding_setup
    stages_spec = FoldingStagesSpec(engine={"num_cpus": engine_num_cpus})
    binding = adapter.engine_binding(engine, stages_spec, ExecutionSpec(backend="ray"))
    stage = ProgramStage.create(
        adapter,
        binding.engine_args,
        SinglePassSpec(),
        map_batches_kwargs=binding.map_batches_kwargs,
        drop_keys=binding.drop_keys,
    )
    kwargs = stage.get_dataset_map_batches_kwargs(batch_size=1)
    assert kwargs["num_cpus"] == expected_num_cpus
    assert kwargs["compute"].min_size == kwargs["compute"].max_size == 8


def test_ray_engine_stage_explicit_cpu_override_is_preserved(
    folding_setup: tuple[FoldingAdapter, FoldingEngineSpec, FoldingStagesSpec],
) -> None:
    adapter, engine, _ = folding_setup
    stages_spec = FoldingStagesSpec(engine={"compute": 1, "num_cpus": 2.0})
    binding = adapter.engine_binding(engine, stages_spec, ExecutionSpec(backend="ray"))
    stage = ProgramStage.create(
        adapter,
        binding.engine_args,
        SinglePassSpec(),
        map_batches_kwargs=binding.map_batches_kwargs,
        drop_keys=binding.drop_keys,
    )
    stage.map_batches_kwargs["num_cpus"] = 0.5
    assert stage.get_dataset_map_batches_kwargs(batch_size=1)["num_cpus"] == 0.5
    assert stages_spec.engine.num_cpus == 2.0


def test_serial_engine_stage_skips_cpu_reservation(
    folding_setup: tuple[FoldingAdapter, FoldingEngineSpec, FoldingStagesSpec],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "ray", None)
    adapter, engine, _ = folding_setup
    stages_spec = FoldingStagesSpec(engine={"num_cpus": 2.0})
    binding = adapter.engine_binding(engine, stages_spec, ExecutionSpec(backend="inline"))
    assert "num_cpus" not in binding.map_batches_kwargs


@pytest.mark.parametrize("concurrency, expected", [(None, (1, 1)), (4, (1, 4)), ((2, 5), (2, 5))])
def test_ray_concurrency_ranges(concurrency: int | tuple[int, int] | None, expected: tuple[int, int]) -> None:
    strategy = normalize_cpu_stage_concurrency(concurrency)
    assert (strategy.min_size, strategy.max_size) == expected
