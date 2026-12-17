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
"""Unit tests for Ray multi-GPU LPT scheduling, adaptive window sizing, persistent streaming run_campaign, and batched fsync."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from bionemo_ir.data.schemas import InputRequest, Polymer
from bionemo_ir.experimental.workflows import (
    ExecutionSpec,
    OfflineBatchConfig,
    Workflow,
    WorkflowConfig,
    build_workflow,
)
from bionemo_ir.experimental.workflows.batching.checkpoint import CampaignCheckpointStore
from bionemo_ir.experimental.workflows.processor.base import Processor, ProcessorConfig
from bionemo_ir.experimental.workflows.stage import StatefulStageUDF
from bionemo_ir.experimental.workflows.tasks.folding.adapter import FoldingAdapter, FoldingEngineSpec
from bionemo_ir.experimental.workflows.workflow import (
    _order_rows_for_execution,
    _resolve_ray_program_batch_size,
)
from tests.experimental.workflows.toy_adapter import toy_config


def _req(rid: str, length: int) -> InputRequest:
    return InputRequest(input_id=rid, polymers=[Polymer(chain_id=["A"], sequence="A" * length)])


def test_resolve_ray_program_batch_size_balances_across_replicas() -> None:
    """Adaptive windowing prevents multi-GPU starvation while preserving B > 1 packing."""
    # Single replica preserves configured window unchanged.
    assert _resolve_ray_program_batch_size(170, 64, replicas=1, max_batch_size=8) == 64
    # 170 Boltz-2 items across 4 GPUs (max_batch_size=8): 8 items/window -> 22 windows across 4 GPUs.
    assert _resolve_ray_program_batch_size(170, 64, replicas=4, max_batch_size=8) == 8
    # 240 OF2 items across 4 GPUs (max_batch_size=8): 10 items/window -> 24 windows across 4 GPUs.
    assert _resolve_ray_program_batch_size(240, 64, replicas=4, max_batch_size=8) == 10
    # 512 RFD4 items across 4 GPUs (window=32, max_batch_size=16): 22 items/window -> 24 windows.
    assert _resolve_ray_program_batch_size(512, 32, replicas=4, max_batch_size=16) == 22
    # Very large campaign (10k items): caps cleanly at configured window_size.
    assert _resolve_ray_program_batch_size(10_000, 64, replicas=4, max_batch_size=8) == 64
    # Small worklist >= replicas: keep batch count >= replicas while preserving B > 1 packing.
    bs_7 = _resolve_ray_program_batch_size(7, 64, replicas=4, max_batch_size=8)
    assert bs_7 == 2 and -(-7 // bs_7) == 4
    bs_9 = _resolve_ray_program_batch_size(9, 64, replicas=4, max_batch_size=8)
    assert bs_9 == 2 and -(-9 // bs_9) >= 4
    # Tiny worklist (< replicas): 1 item per GPU so all replicas can run in parallel.
    assert _resolve_ray_program_batch_size(3, 64, replicas=4, max_batch_size=8) == 1


def test_order_rows_for_execution_lpt_descending_on_multi_gpu_and_ascending_on_single_gpu() -> None:
    """Multi-GPU uses LPT descending order (heavy first); single-GPU preserves ascending order."""
    rows = [{"record": _req(f"r{n}", n)} for n in (100, 1500, 400, 900)]
    asc = [len(r["record"]["polymers"][0]["sequence"]) for r in _order_rows_for_execution(rows, replicas=1)]
    desc = [len(r["record"]["polymers"][0]["sequence"]) for r in _order_rows_for_execution(rows, replicas=4)]
    assert asc == [100, 400, 900, 1500]
    assert desc == [1500, 900, 400, 100]


def test_order_rows_balances_skewed_heavy_waves_across_replicas() -> None:
    """Quadratic-LPT wave balancing removes 1.76x single-GPU straggler skew on heterogeneous suites."""
    spec_lens = [29, 30, 111, 330, 373, 373, 635, 656, 766, 775, 856, 959, 1142, 1199, 1339, 1596, 1734]
    rows = [{"record": _req(f"r{i}", length)} for i, length in enumerate(spec_lens * 10)]
    ordered = _order_rows_for_execution(rows, replicas=4, window_size=8)
    lengths = [len(r["record"]["polymers"][0]["sequence"]) for r in ordered]
    assert len(lengths) == 170
    # Wave 0 (4 windows of 8 items): quadratic cost L^2 is balanced to < 5% across all 4 replicas.
    wave0_windows = [lengths[k * 8 : (k + 1) * 8] for k in range(4)]
    wave0_loads = [sum(n * n for n in w) for w in wave0_windows]
    assert max(wave0_loads) / min(wave0_loads) < 1.05
    # Every replica gets at least two N=1734 complexes and each window stays sorted descending.
    for w in wave0_windows:
        assert w.count(1734) >= 2
        assert w == sorted(w, reverse=True)


def test_checkpoint_store_record_batch_fsyncs_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """record_batch persists all outcomes cleanly with a single os.fsync per chunk."""
    fsync_calls: list[int] = []
    real_fsync = os.fsync

    def _counting_fsync(fd: int) -> None:
        fsync_calls.append(fd)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", _counting_fsync)
    store = CampaignCheckpointStore(tmp_path / "ckpt")
    batch = [(f"r{i}", "completed", f"/out/r{i}.cif", None) for i in range(64)]
    batch.append(("r_bad", "failed", None, "OOM"))
    store.record_batch(batch)
    assert len(fsync_calls) == 1

    reloaded = CampaignCheckpointStore(tmp_path / "ckpt")
    assert len(reloaded.completed_ids()) == 64
    assert reloaded.failed_ids() == {"r_bad"}


@pytest.mark.usefixtures("toy_adapter")
def test_inline_campaign_checkpoints_each_chunk_and_resumes(tmp_path: Path) -> None:
    requests = [{"input_id": str(i)} for i in range(5)]
    events = []
    with build_workflow(toy_config()) as workflow:
        summary = workflow.run_campaign(
            requests, checkpoint_dir=tmp_path, chunk_size=2, progress_callback=events.append
        )
        assert (summary.completed, summary.failed) == (5, 0)
        assert [event["completed"] for event in events] == [2, 4, 5]
        resumed = workflow.run_campaign(requests, checkpoint_dir=tmp_path, chunk_size=2)
    assert (resumed.skipped_completed, resumed.completed) == (5, 0)


_ID = StatefulStageUDF.RECORD_ID_IN_BATCH_COLUMN


class _RayProcessor(Processor):
    def __init__(self) -> None:
        self.config = ProcessorConfig(executor_backend="ray")
        self.stages = {}
        self.calls: list[dict[str, int] | None] = []

    def program_replica_count(self) -> int:
        return 4

    def __call__(self, dataset: Any, *, stage_batch_overrides: dict[str, int] | None = None) -> Any:
        self.calls.append(stage_batch_overrides)
        return dataset


class _Dataset:
    def __init__(self, rows: list[dict[str, Any]], override_num_blocks: int | None = None) -> None:
        self.rows = rows
        self.blocks = override_num_blocks

    def iter_rows(self) -> Iterator[dict[str, str]]:
        for row in self.rows:
            yield {_ID: row[_ID], "output_path": f"/out/{row[_ID]}.cif"}


@pytest.fixture
def ray_workflow(monkeypatch: pytest.MonkeyPatch) -> Workflow:
    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(data=SimpleNamespace(from_items=_Dataset)))
    cfg = WorkflowConfig(
        engine=FoldingEngineSpec(model_source="boltz-2", metadata={"ccd_path": "/tmp/x", "mol_dir": "/tmp/y"}),
        execution=ExecutionSpec(
            backend="ray",
            batching=OfflineBatchConfig(max_batch_size=8, window_size=64, sort_by_length=True),
        ),
    )
    return Workflow(cfg, FoldingAdapter(), _RayProcessor())


def test_ray_run_campaign_streams_through_one_persistent_actor_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ray_workflow: Workflow
) -> None:
    """One dataset serves the whole campaign. The fake has no materialize method."""
    batches = []
    order = []

    def inspect_rows(dataset: _Dataset) -> Iterator[dict[str, str]]:
        batches.append(dataset.blocks)
        order.extend(len(r["record"]["polymers"][0]["sequence"]) for r in dataset.rows)
        return iter(dataset.rows)

    monkeypatch.setattr(_Dataset, "iter_rows", inspect_rows)
    reqs = [_req(f"t{i:03d}", 50 + (i % 10) * 150) for i in range(100)]
    events = []
    summary = ray_workflow.run_campaign(reqs, checkpoint_dir=tmp_path, chunk_size=32, progress_callback=events.append)
    assert (summary.completed, summary.failed) == (100, 0)
    assert ray_workflow.as_processor().calls == [{"ProgramStage": 8}]
    assert batches == [13]
    assert sorted(order[:32], reverse=True) == sorted(order, reverse=True)[:32]
    assert [e["completed"] for e in events] == [32, 64, 96, 100]

    resumed = ray_workflow.run_campaign(reqs, checkpoint_dir=tmp_path, resume=True, chunk_size=32)
    assert (resumed.skipped_completed, resumed.completed) == (100, 0)
    assert len(ray_workflow.as_processor().calls) == 1

    events.clear()
    ray_workflow.run_campaign(reqs, chunk_size=32, progress_callback=events.append)
    assert [e["completed"] for e in events] == [32, 64, 96, 100]


def test_processor_program_replica_count_variants() -> None:
    """program_replica_count inspects int, tuple, and ActorPoolStrategy-style compute/concurrency values."""
    proc = Processor.__new__(Processor)
    proc.stages = {}
    assert proc.program_replica_count() == 1

    proc.stages = {"ProgramStage": SimpleNamespace(map_batches_kwargs={"concurrency": 4})}
    assert proc.program_replica_count() == 4

    proc.stages = {"ProgramStage": SimpleNamespace(map_batches_kwargs={"concurrency": (2, 8)})}
    assert proc.program_replica_count() == 8

    proc.stages = {
        "ProgramStage": SimpleNamespace(map_batches_kwargs={"compute": SimpleNamespace(min_size=1, max_size=6)})
    }
    assert proc.program_replica_count() == 6


def test_ray_run_campaign_flushes_journal_on_midstream_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ray_workflow: Workflow
) -> None:
    emitted = set()

    def fail_during_stream(dataset: _Dataset) -> Iterator[dict[str, Any]]:
        for row in dataset.rows[:3]:
            emitted.add(row[_ID])
            yield row
        raise RuntimeError("worker crashed")

    monkeypatch.setattr(_Dataset, "iter_rows", fail_during_stream)
    with pytest.raises(RuntimeError, match="worker crashed"):
        ray_workflow.run_campaign([_req(f"m{i}", 100) for i in range(10)], checkpoint_dir=tmp_path, chunk_size=32)
    store = CampaignCheckpointStore(tmp_path)
    assert len(emitted) == 3
    assert store.completed_ids() == emitted
    assert store.failed_ids() == set()


def test_ray_campaign_counts_each_pending_id_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ray_workflow: Workflow
) -> None:
    rows = [{_ID: "foreign"}, {_ID: "ok", "output_path": "first.cif"}, {_ID: "ok"}, {}]
    monkeypatch.setattr(_Dataset, "iter_rows", lambda _: iter(rows))
    events = []
    summary = ray_workflow.run_campaign(
        [_req("ok", 100), _req("lost", 200)], checkpoint_dir=tmp_path, chunk_size=2, progress_callback=events.append
    )
    assert (summary.completed, summary.failed) == (1, 1)
    assert "no row" in summary.failed_records["lost"]
    assert len(events) == 1
    store = CampaignCheckpointStore(tmp_path)
    assert store.completed_ids() == {"ok"}
    assert store.failed_ids() == {"lost"}
    assert store.get("ok").output_path == "first.cif"


@pytest.mark.parametrize("source", ["processor", "from_items"])
def test_ray_internal_type_error_propagates_once(
    monkeypatch: pytest.MonkeyPatch, ray_workflow: Workflow, source: str
) -> None:
    calls = []

    def fail(*args: Any, **kwargs: Any) -> None:
        calls.append(kwargs)
        raise TypeError("stage bug")

    if source == "processor":
        monkeypatch.setattr(_RayProcessor, "__call__", fail)
    else:
        monkeypatch.setattr(sys.modules["ray"].data, "from_items", fail)
    with pytest.raises(TypeError, match="stage bug"):
        ray_workflow.run_campaign([_req("a", 100), _req("b", 100)])
    assert len(calls) == 1


def test_ray_journal_error_is_not_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ray_workflow: Workflow
) -> None:
    writes = []

    def fail_write(_store: CampaignCheckpointStore, entries: list) -> None:
        writes.append(list(entries))
        raise OSError("disk full")

    monkeypatch.setattr(CampaignCheckpointStore, "record_batch", fail_write)
    with pytest.raises(OSError, match="disk full"):
        ray_workflow.run_campaign([_req("a", 100)], checkpoint_dir=tmp_path, chunk_size=1)
    assert len(writes) == 1
