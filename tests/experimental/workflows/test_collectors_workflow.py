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

"""End-to-end tests for Collector Plugins wired into ``build_workflow`` (A1 + B1 + C1)."""

from __future__ import annotations

import importlib
import sys
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pytest
from pydantic import ValidationError

from bionemo_ir.experimental.workflows import (
    Candidate,
    CandidateSet,
    Capabilities,
    CollectJob,
    Collector,
    CollectorSpecBase,
    CollectorStageConfig,
    Engine,
    EngineBinding,
    EngineSpec,
    ExecutionSpec,
    InitMode,
    Plan,
    ProcessorAdapter,
    Segment,
    StagesSpec,
    State,
    StatefulStage,
    StatefulStageUDF,
    Task,
    WorkflowConfig,
    build_workflow,
    register_adapter,
    register_collector_spec,
)
from bionemo_ir.experimental.workflows.adapter import _REGISTRY as _ADAPTERS
from bionemo_ir.experimental.workflows.collectors.registry import _COLLECTOR_SPECS
from bionemo_ir.experimental.workflows.tasks.design.adapter import DesignStagesSpec
from bionemo_ir.experimental.workflows.tasks.folding.adapter import FoldingStagesSpec
from bionemo_ir.experimental.workflows.tasks.scoring.adapter import ScoringStagesSpec

# ---------------------------------------------------------------------------
# Minimal GPU-tagged fake adapter so we can exercise inline + pipelined + Ray
# ---------------------------------------------------------------------------


class _PrepUDF(StatefulStageUDF):
    async def udf_for_item(self, row: dict[str, Any]) -> dict[str, Any]:
        rec = dict(row["record"])
        rec["prepped"] = f"prep({rec.get('enriched')})"
        return {"record": rec}


class _PrepStage(StatefulStage):
    fn: type[StatefulStageUDF] = _PrepUDF


class _PostUDF(StatefulStageUDF):
    async def udf_for_item(self, row: dict[str, Any]) -> dict[str, Any]:
        return {"post_tag": f"post({row.get('__record_id')})"}


class _PostStage(StatefulStage):
    fn: type[StatefulStageUDF] = _PostUDF


@dataclass
class _FakeState:
    step: int
    data: Any = None


class _FakeEngine(Engine):
    def __init__(self, on_advance: Any = None) -> None:
        self._on_advance = on_advance

    @property
    def capabilities(self) -> Capabilities:
        return Capabilities(segmentable=False, branchable=False, partial=False)

    def prepare(self, task: Task) -> Any:
        return task

    def plan(self, prepared: Any) -> Plan:
        del prepared
        return Plan(num_steps=1)

    def init_state(self, prepared: Any, mode: InitMode, rng: Any) -> State:
        del prepared, mode, rng
        return _FakeState(step=0)

    def advance(self, prepared: Any, state: State, segment: Segment, rng: Any) -> State:
        del segment, rng
        if self._on_advance is not None:
            self._on_advance(prepared)
        return _FakeState(step=state.step + 1, data=dict(prepared))

    def readout(self, prepared: Any, state: State) -> list[Candidate]:
        return [Candidate(candidate_id=f"{prepared['input_id']}:0", payload=state.data, metrics={"score": 1.0})]


class _DemoEngineSpec(EngineSpec):
    family: str = "_test_collector_demo"
    include_prep: bool = True
    include_post: bool = True
    gpu_tag: bool = True


class _DemoStagesSpec(StagesSpec):
    pass


class _DemoAdapter(ProcessorAdapter):
    name = "_test_collector_demo"
    engine_spec = _DemoEngineSpec
    stages_spec = _DemoStagesSpec

    def capabilities(self, engine: _DemoEngineSpec) -> Capabilities:
        del engine
        return Capabilities(segmentable=False, branchable=False, partial=False)

    def prep_stages(
        self,
        engine: _DemoEngineSpec | None,
        stages: _DemoStagesSpec,
        execution: ExecutionSpec,
    ) -> Sequence[StatefulStage]:
        del stages, execution
        if engine is not None and not engine.include_prep:
            return ()
        return (_PrepStage(),)

    def post_stages(
        self,
        engine: _DemoEngineSpec | None,
        stages: _DemoStagesSpec,
        execution: ExecutionSpec,
    ) -> Sequence[StatefulStage]:
        del stages, execution
        if engine is not None and not engine.include_post:
            return ()
        return (_PostStage(),)

    def engine_binding(
        self,
        engine: _DemoEngineSpec,
        stages: _DemoStagesSpec,
        execution: ExecutionSpec,
    ) -> EngineBinding:
        del stages, execution
        map_kwargs = {"num_gpus": 1.0} if engine.gpu_tag else {}
        return EngineBinding(
            engine_args={"on_advance": engine.engine_kwargs.get("on_advance")},
            map_batches_kwargs=map_kwargs,
        )

    def create_engine(self, engine_args: Mapping[str, Any]) -> Engine:
        return _FakeEngine(on_advance=engine_args.get("on_advance"))

    def record_id(self, request: Any) -> str:
        return str(request["input_id"])

    def to_task(self, row: Mapping[str, Any]) -> Task:
        return Task(task_id=str(row["__record_id"]), batch=row["record"])

    def to_row(self, row: Mapping[str, Any], result: Any, elapsed: float) -> dict[str, Any]:
        del row, elapsed
        return {"payload": result.candidates[0].payload, "metrics": result.candidates[0].metrics}

    def from_row(self, row: Mapping[str, Any], record_id: str) -> CandidateSet:
        payload = dict(row["payload"])
        if "post_tag" in row:
            payload["post_tag"] = row["post_tag"]
        return CandidateSet(
            record_id,
            [Candidate(candidate_id=f"{record_id}:0", payload=payload, metrics=dict(row["metrics"]))],
        )


@pytest.fixture(autouse=True)
def _register_demo_adapter() -> Any:
    register_adapter(_DemoAdapter)
    try:
        yield
    finally:
        _ADAPTERS.pop(_DemoAdapter.name, None)


# ---------------------------------------------------------------------------
# A1: Config, StagesSpec inheritance, JSON round-trip, and WorkflowConfig.plugins
# ---------------------------------------------------------------------------


def test_stages_spec_inheritance_and_collector_stage_validation() -> None:
    for stages_cls in (StagesSpec, FoldingStagesSpec, DesignStagesSpec, ScoringStagesSpec):
        default_stages = stages_cls()
        assert default_stages.collector is True

        configured = stages_cls.model_validate(
            {"collector": {"cache_dir": "/tmp/bioir-cache", "max_concurrency": 12, "batch_size": 16}}
        )
        assert isinstance(configured.collector, CollectorStageConfig)
        assert configured.collector.cache_dir == "/tmp/bioir-cache"
        assert configured.collector.max_concurrency == 12
        assert configured.collector.batch_size == 16

        disabled = stages_cls.model_validate({"collector": False})
        assert disabled.collector is False

        with pytest.raises(ValidationError, match="Extra inputs are not permitted for stages.collector"):
            stages_cls.model_validate({"collector": {"unknown_knob": 1}})


def test_workflow_config_json_roundtrip_with_builtin_collectors() -> None:
    cfg = WorkflowConfig.model_validate(
        {
            "engine": {"family": "_test_collector_demo", "model_source": "demo"},
            "collectors": [
                "msa",
                {"kind": "templates", "source": "colabfold", "max_templates": 2, "max_template_date": "2023-01-01"},
            ],
            "stages": {"collector": {"cache_dir": "/tmp/c", "max_concurrency": 4, "batch_size": 16}},
            "execution": {"backend": "inline"},
        }
    )
    dumped = cfg.model_dump(mode="json")
    restored = WorkflowConfig.model_validate(dumped)
    assert [c.kind for c in restored.collectors] == ["msa", "templates"]
    assert restored.collectors[1].max_templates == 2  # type: ignore[attr-defined]
    assert restored.stages.collector.batch_size == 16  # type: ignore[union-attr]


def test_no_collector_stage_when_empty_or_disabled() -> None:
    cfg_none = WorkflowConfig(
        engine={"family": "_test_collector_demo", "model_source": "demo"},
        execution={"backend": "inline"},
    )
    wf_none = build_workflow(cfg_none)
    assert "CollectorStage" not in wf_none.as_processor().list_stage_names()
    wf_none.close()

    cfg_off = WorkflowConfig(
        engine={"family": "_test_collector_demo", "model_source": "demo"},
        collectors=["msa"],
        stages={"collector": False},
        execution={"backend": "inline"},
    )
    wf_off = build_workflow(cfg_off)
    assert "CollectorStage" not in wf_off.as_processor().list_stage_names()
    wf_off.close()


def test_third_party_collector_plugin_loaded_via_workflow_config_plugins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plugin_name = "_bioir_test_ext_collector_plugin"
    plugin_file = tmp_path / f"{plugin_name}.py"
    plugin_file.write_text(
        """
from typing import Any, Literal
from bionemo_ir.experimental.workflows.collectors import (
    CollectJob,
    Collector,
    CollectorSpecBase,
    register_collector_spec,
)

class ExternalDbCollector(Collector):
    name = "ext_db"
    def __init__(self, prefix: str) -> None:
        self.prefix = prefix
    def plan(self, record: Any) -> list[CollectJob]:
        return [CollectJob("ext", record["key"])]
    def fetch(self, job: CollectJob) -> str:
        return f"{self.prefix}:{job.key}"
    def apply(self, record: Any, results: dict[CollectJob, Any]) -> Any:
        record["enriched"] = results[CollectJob("ext", record["key"])]
        return record

@register_collector_spec
class ExternalDbSpec(CollectorSpecBase):
    kind: Literal["ext_db_test"] = "ext_db_test"
    prefix: str = "db"
    def build(self) -> Collector:
        return ExternalDbCollector(self.prefix)
"""
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        raw_cfg = {
            "plugins": [plugin_name],
            "engine": {"family": "_test_collector_demo", "model_source": "demo"},
            "collectors": [{"kind": "ext_db_test", "prefix": "corp"}],
            "execution": {"backend": "inline"},
        }
        cfg = WorkflowConfig.model_validate(raw_cfg)
        # Round-trip JSON cleanly too.
        cfg2 = WorkflowConfig.model_validate(cfg.model_dump(mode="json"))
        with build_workflow(cfg2) as wf:
            stage_names = wf.as_processor().list_stage_names()
            assert stage_names[0] == "CollectorStage"
            # WorkflowConfig.plugins is propagated to CollectorStage as well.
            collector_stage = wf.as_processor().get_stage_by_name("CollectorStage")
            assert collector_stage.fn_constructor_kwargs["plugins"] == (plugin_name,)
            results = wf.run([{"input_id": "r1", "key": "K1"}, {"input_id": "r2", "key": "K2"}])
            assert [r.candidates[0].payload["prepped"] for r in results] == ["prep(corp:K1)", "prep(corp:K2)"]
            assert [r.candidates[0].payload["post_tag"] for r in results] == ["post(r1)", "post(r2)"]
    finally:
        _COLLECTOR_SPECS.pop("ext_db_test", None)
        sys.modules.pop(plugin_name, None)
        importlib.invalidate_caches()


# ---------------------------------------------------------------------------
# C1: PipelinedSerialProcessor windowed streaming collect + GPU overlap + order
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("include_prep", [True, False])
def test_pipelined_collector_streams_ready_rows_to_gpu_and_preserves_order(include_prep: bool) -> None:
    """Deterministically prove zero head-of-line blocking, cross-row dedup, GPU overlap, and exact ordering.

    Request 0 blocks in ``fetch("slow")`` until the GPU finishes Request 1.
    If ``PipelinedSerialProcessor`` blocked on the full batch or waited for Request 0
    before sending Request 1 to the GPU, this test would deadlock (caught by timeout).
    """
    slow_unblock = threading.Event()
    gpu_order: list[str] = []
    fetch_counts: dict[str, int] = {}
    lock = threading.Lock()

    class _StreamingCollector(Collector):
        name = "stream_probe"

        def plan(self, record: Any) -> Sequence[CollectJob]:
            return [CollectJob("item", record["key"])]

        def fetch(self, job: CollectJob) -> str:
            key = str(job.key)
            with lock:
                fetch_counts[key] = fetch_counts.get(key, 0) + 1
            if key == "slow":
                # Only unblocks once the GPU has ALREADY processed Request 1!
                assert slow_unblock.wait(timeout=5.0), "GPU never overlapped with slow collector fetch!"
            return f"fetched:{key}"

        def apply(self, record: Any, results: Mapping[CollectJob, Any | Exception]) -> Any:
            record["enriched"] = results[CollectJob("item", record["key"])]
            return record

    @register_collector_spec
    class _StreamingProbeSpec(CollectorSpecBase):
        kind: Literal["_test_stream_probe"] = "_test_stream_probe"

        def build(self) -> Collector:
            return _StreamingCollector()

    def _on_gpu(prepared: Mapping[str, Any]) -> None:
        rid = str(prepared["input_id"])
        gpu_order.append(rid)
        if rid == "r1":
            slow_unblock.set()

    try:
        cfg = WorkflowConfig(
            engine={
                "family": "_test_collector_demo",
                "model_source": "demo",
                "include_prep": include_prep,
                "include_post": True,
                "gpu_tag": True,
                "engine_kwargs": {"on_advance": _on_gpu},
            },
            collectors=[{"kind": "_test_stream_probe"}],
            stages={"collector": {"batch_size": 8, "max_concurrency": 4}},
            execution={"backend": "pipelined", "prefetch": 2},
        )
        requests = [
            {"input_id": "r0", "key": "slow"},
            {"input_id": "r1", "key": "fast"},
            {"input_id": "r2", "key": "fast"},  # deduplicated with r1!
        ]
        with build_workflow(cfg) as wf:
            results = wf.run(requests)

        # 1. Cross-row deduplication across r1 & r2: "fast" fetched ONCE.
        assert fetch_counts == {"slow": 1, "fast": 1}
        # 2. Zero head-of-line blocking: r1 ran on GPU BEFORE r0 finished fetching!
        assert gpu_order.index("r1") < gpu_order.index("r0")
        # 3. Exact original output ordering preserved [r0, r1, r2]!
        assert [r.task_id for r in results] == ["r0", "r1", "r2"]
        assert [r.candidates[0].payload["enriched"] for r in results] == [
            "fetched:slow",
            "fetched:fast",
            "fetched:fast",
        ]
        assert [r.candidates[0].payload["post_tag"] for r in results] == ["post(r0)", "post(r1)", "post(r2)"]
    finally:
        _COLLECTOR_SPECS.pop("_test_stream_probe", None)


def test_pipelined_collector_multiple_windows_and_inline_parity() -> None:
    @register_collector_spec
    class _WindowSpec(CollectorSpecBase):
        kind: Literal["_test_window_spec"] = "_test_window_spec"

        def build(self) -> Collector:
            class _C(Collector):
                name = "window"

                def plan(self, record: Any) -> Sequence[CollectJob]:
                    return [CollectJob("w", record["key"])]

                def fetch(self, job: CollectJob) -> str:
                    return f"w:{job.key}"

                def apply(self, record: Any, results: Mapping[CollectJob, Any | Exception]) -> Any:
                    record["enriched"] = results[CollectJob("w", record["key"])]
                    return record

            return _C()

    try:
        requests = [{"input_id": f"req_{i}", "key": f"k{i % 3}"} for i in range(7)]
        outputs: dict[str, list[str]] = {}
        for backend in ("inline", "pipelined"):
            cfg = WorkflowConfig(
                engine={"family": "_test_collector_demo", "model_source": "demo"},
                collectors=[{"kind": "_test_window_spec"}],
                stages={"collector": {"batch_size": 3, "max_concurrency": 2}},
                execution={"backend": backend},
            )
            with build_workflow(cfg) as wf:
                sets = wf.run(requests)
                outputs[backend] = [
                    f"{s.task_id}:{s.candidates[0].payload['prepped']}:{s.candidates[0].payload['post_tag']}"
                    for s in sets
                ]
        assert outputs["inline"] == outputs["pipelined"]
        assert len(outputs["inline"]) == 7
    finally:
        _COLLECTOR_SPECS.pop("_test_window_spec", None)


def test_ray_processor_preserves_collector_batch_size_while_downstream_keeps_execution_batch_size() -> None:
    """Verify C1 Ray fix: CollectorStage keeps its own batch_size while downstream stages use execution.batch_size."""
    cfg = WorkflowConfig(
        engine={"family": "_test_collector_demo", "model_source": "demo"},
        collectors=["msa"],
        stages={"collector": {"batch_size": 32}},
        execution={"backend": "inline", "batch_size": 1},
    )
    with build_workflow(cfg) as wf:
        stages = list(wf.as_processor().stages.items())
        stage_batch_sizes = {
            name: stage.get_dataset_map_batches_kwargs(batch_size=cfg.execution.batch_size)["batch_size"]
            for name, stage in stages
        }
        assert stage_batch_sizes["CollectorStage"] == 32
        assert stage_batch_sizes["_PrepStage"] == 1
        assert stage_batch_sizes["ProgramStage"] == 1
        assert stage_batch_sizes["_PostStage"] == 1


@pytest.mark.parametrize("backend", ["inline", "pipelined"])
def test_workflow_isolates_per_row_collector_errors_without_failing_healthy_rows(backend: str) -> None:
    @register_collector_spec
    class _PartialFailSpec(CollectorSpecBase):
        kind: Literal["_test_partial_fail"] = "_test_partial_fail"

        def build(self) -> Collector:
            class _C(Collector):
                name = "partial_fail"

                def plan(self, record: Any) -> Sequence[CollectJob]:
                    return [CollectJob("k", record["key"])]

                def fetch(self, job: CollectJob) -> str:
                    if job.key == "bad":
                        raise RuntimeError("upstream unavailable")
                    return f"ok:{job.key}"

                def apply(self, record: Any, results: Mapping[CollectJob, Any | Exception]) -> Any:
                    res = results[CollectJob("k", record["key"])]
                    if isinstance(res, Exception):
                        raise res
                    record["enriched"] = res
                    return record

            return _C()

    try:
        cfg = WorkflowConfig(
            engine={"family": "_test_collector_demo", "model_source": "demo"},
            collectors=[{"kind": "_test_partial_fail"}],
            execution={"backend": backend, "should_continue_on_error": True},
        )
        with build_workflow(cfg) as wf:
            sets = wf.run(
                [
                    {"input_id": "ok_0", "key": "good0"},
                    {"input_id": "fail_1", "key": "bad"},
                    {"input_id": "ok_2", "key": "good2"},
                ]
            )
        assert [s.task_id for s in sets] == ["ok_0", "fail_1", "ok_2"]
        assert sets[0].error is None and sets[0].candidates[0].payload["enriched"] == "ok:good0"
        assert sets[1].error is not None and "upstream unavailable" in sets[1].error
        assert sets[1].candidates == []
        assert sets[2].error is None and sets[2].candidates[0].payload["enriched"] == "ok:good2"
    finally:
        _COLLECTOR_SPECS.pop("_test_partial_fail", None)
