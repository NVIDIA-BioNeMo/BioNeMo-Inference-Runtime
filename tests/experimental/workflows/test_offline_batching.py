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
"""Unit tests for memory-aware offline batching primitives (Step 2)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from bionemo_ir._torch.graph_optimization import GraphCacheCoordinator, GraphRegion
from bionemo_ir._torch.graph_optimization.cuda_graph.runtime import CUDAGraphState
from bionemo_ir._torch.graph_optimization.graph_policy import trunk_graph_config
from bionemo_ir._torch.memory import (
    MemoryEstimator,
    RequestMemoryFeatures,
    VRAMBudget,
    profile_for_model,
)
from bionemo_ir._torch.utils.auto_chunk import (
    CHUNK_REGISTRY,
    OUTER_PRODUCT_MEAN,
    PAIR_TRANSITION,
    ChunkPolicy,
    chunk_scope,
    select_chunk_overrides,
)
from bionemo_ir.data.schemas import InputRequest, Polymer
from bionemo_ir.experimental.workflows.batching import (
    BatchItemSpec,
    BatchPlanner,
    CampaignCheckpointStore,
    OfflineBatchConfig,
    SafeBatchExecutor,
    estimate_request_length,
    quadratic_padding_overhead,
    snap_to_bucket,
)

GIB = 1 << 30


# ---------------------------------------------------------------------------
# 1. Dynamic Scoped Chunking
# ---------------------------------------------------------------------------


def test_chunk_scope_overrides_and_restores_cleanly() -> None:
    orig_pair = CHUNK_REGISTRY.get(PAIR_TRANSITION)
    orig_opm = CHUNK_REGISTRY.get(OUTER_PRODUCT_MEAN)
    assert orig_pair is not None and orig_opm is not None

    with chunk_scope(chunk_size=128, min_size=0):
        scoped_pair = CHUNK_REGISTRY.get(PAIR_TRANSITION)
        scoped_opm = CHUNK_REGISTRY.get(OUTER_PRODUCT_MEAN)
        assert scoped_pair is not None and scoped_pair.chunk_size == 128 and scoped_pair.min_size == 0
        assert scoped_opm is not None and scoped_opm.chunk_size == 32 and scoped_opm.min_size == 0

        # Nested override merges cleanly
        with chunk_scope({PAIR_TRANSITION: ChunkPolicy(chunk_size=64, min_size=0)}):
            assert CHUNK_REGISTRY.get(PAIR_TRANSITION).chunk_size == 64
            assert CHUNK_REGISTRY.get(OUTER_PRODUCT_MEAN).chunk_size == 32

        assert CHUNK_REGISTRY.get(PAIR_TRANSITION).chunk_size == 128

    assert CHUNK_REGISTRY.get(PAIR_TRANSITION) == orig_pair
    assert CHUNK_REGISTRY.get(OUTER_PRODUCT_MEAN) == orig_opm


def test_chunk_scope_restores_on_exception() -> None:
    orig = CHUNK_REGISTRY.get(PAIR_TRANSITION)
    with pytest.raises(RuntimeError, match="boom"):
        with chunk_scope(chunk_size=64, min_size=0):
            assert CHUNK_REGISTRY.get(PAIR_TRANSITION).chunk_size == 64
            raise RuntimeError("boom")
    assert CHUNK_REGISTRY.get(PAIR_TRANSITION) == orig


def test_select_chunk_overrides_scales_with_pressure() -> None:
    assert select_chunk_overrides(predicted_bytes=20 * GIB, budget_bytes=60 * GIB, num_tokens=512) is None
    mid = select_chunk_overrides(predicted_bytes=50 * GIB, budget_bytes=60 * GIB, num_tokens=1024)
    assert mid is not None and mid[PAIR_TRANSITION].chunk_size == 256
    high = select_chunk_overrides(predicted_bytes=58 * GIB, budget_bytes=60 * GIB, num_tokens=1024)
    assert high is not None and high[PAIR_TRANSITION].chunk_size == 64


# ---------------------------------------------------------------------------
# 2. Calibrated VRAM Budget & MemoryEstimator
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "num_tokens", "observed_gb"),
    [
        ("boltz-2", 635, 3.83),
        ("boltz-2", 1199, 8.35),
        ("boltz-2", 1734, 15.52),
        ("protenix-v2", 635, 6.04),
        ("protenix-v2", 1199, 17.91),
        ("protenix-v2", 1734, 35.81),
        ("openfold3", 635, 4.87),
        ("openfold3", 1199, 11.38),
        ("openfold3", 1734, 21.14),
    ],
)
def test_memory_estimator_calibrated_to_observed_baselines(model: str, num_tokens: int, observed_gb: float) -> None:
    est = MemoryEstimator(model, safety_margin=1.18)
    pred_gb = est.estimate_total_bytes(RequestMemoryFeatures(model_name=model, num_tokens=num_tokens)) / GIB
    # Safety-margined prediction should safely upper-bound or stay within 15% of observed peak.
    assert pred_gb >= observed_gb * 0.90
    assert pred_gb <= observed_gb * 1.65


def test_vram_budget_admission_and_oom_margin_bump() -> None:
    budget = VRAMBudget(budget_fraction=0.85, reserve_gb=2.0, total_vram_bytes=80 * GIB)
    assert budget.effective_budget_bytes == int(80 * 0.85 * GIB) - 2 * GIB

    est = MemoryEstimator("boltz-2", safety_margin=1.15)
    small = est.estimate_total_bytes(RequestMemoryFeatures("boltz-2", num_tokens=384, batch_size=4))
    assert budget.can_admit(small).admitted is True

    huge = est.estimate_total_bytes(RequestMemoryFeatures("protenix-v2", num_tokens=2048, batch_size=4))
    assert budget.can_admit(huge).admitted is False

    old_margin = est.safety_margin
    new_margin = est.record_oom()
    assert new_margin > old_margin
    assert profile_for_model("unknown-future-model").model_family == "default"


# ---------------------------------------------------------------------------
# 3. GraphCacheCoordinator
# ---------------------------------------------------------------------------


class _FakeTracker:
    def __init__(self, states: dict[str, CUDAGraphState]) -> None:
        self.graph_state_by_key = dict(states)
        self.execution_counts: Counter[str] = Counter()

    def _evict_key(self, key: str) -> None:
        if key in self.graph_state_by_key:
            del self.graph_state_by_key[key]
            self.execution_counts["eviction"] += 1

    def _evict_all_keys(self) -> int:
        n = len(self.graph_state_by_key)
        self.graph_state_by_key.clear()
        self.execution_counts["eviction"] += n
        return n


class _DummyModelWithRegions(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.r1 = GraphRegion(self, "_step", trunk_graph_config())
        self.r2 = GraphRegion(self, "_step", trunk_graph_config())

    def _step(self, x: torch.Tensor) -> torch.Tensor:
        return x


def _make_state(bytes_used: int) -> CUDAGraphState:
    st = CUDAGraphState()
    st.working_set_bytes = bytes_used // 2
    st.warmup_peak_activation_bytes = bytes_used - st.working_set_bytes
    return st


def test_graph_cache_coordinator_enforces_shared_budget_and_oor_eviction() -> None:
    model = _DummyModelWithRegions()
    model.r1.tracker = _FakeTracker({"k_new": _make_state(2 * GIB), "k_old": _make_state(3 * GIB)})
    model.r2.tracker = _FakeTracker({"m_old": _make_state(4 * GIB)})

    coord = GraphCacheCoordinator(model, budget_bytes=5 * GIB)
    assert coord.estimated_resident_bytes() == 9 * GIB

    evicted = coord.enforce_budget()
    assert evicted == 1
    assert coord.estimated_resident_bytes() == 5 * GIB
    assert coord.cached_graph_count() == 2

    # Out-of-range token count (>1024 for trunk_graph_config) evicts remaining graphs
    evicted_oor = coord.evict_out_of_range(num_tokens=1536)
    assert evicted_oor == 2
    assert coord.cached_graph_count() == 0
    snap = coord.snapshot()
    assert snap.region_count == 2
    assert snap.counters["eviction"] == 3


# ---------------------------------------------------------------------------
# 4. OfflineBatchConfig & BatchPlanner
# ---------------------------------------------------------------------------


class _DummyAdapter:
    model_family = "boltz-2"

    def describe_item(self, index: int, record_id: str, row: dict[str, Any], merged_runtime_args: dict[str, Any]):
        raise NotImplementedError

    def max_beneficial_batch_size(self, spec: BatchItemSpec, configured_max: int) -> int:
        if spec.num_tokens <= 512:
            return min(configured_max, 8)
        if spec.num_tokens <= 896:
            return min(configured_max, 4)
        return 1

    def collate_batch(self, items, *, target_tokens: int, target_atoms: int):
        return {}

    def unbatch_outputs(self, batched_input, raw_output, items, postprocessor, *, all_samples: bool = False):
        return []


def _item(
    idx: int,
    tokens: int,
    *,
    compat: tuple[Any, ...] = (3, 200, 5, False),
    allow_batching: bool = True,
) -> BatchItemSpec:
    return BatchItemSpec(
        index=idx,
        record_id=f"req_{idx}",
        num_tokens=tokens,
        num_atoms=tokens * 8,
        num_msa=100,
        num_templates=0,
        diffusion_samples=5,
        compatibility_key=compat,
        runtime_args={"recycling_steps": 3, "num_sampling_steps": 200, "diffusion_samples": 5},
        row={"__record_id": f"req_{idx}"},
        allow_batching=allow_batching,
    )


def test_offline_batch_config_validation() -> None:
    cfg = OfflineBatchConfig()
    assert cfg.resolved_graph_cache_budget_bytes(60 * GIB) == 6 * GIB
    with pytest.raises(ValueError, match="Extra inputs"):
        OfflineBatchConfig(unknown_knob=123)
    with pytest.raises(ValueError):
        OfflineBatchConfig(max_batch_size=True)
    with pytest.raises(ValueError):
        OfflineBatchConfig(token_buckets=(256, 256))


def test_estimate_request_length_and_padding_helpers() -> None:
    req = InputRequest(
        input_id="test",
        polymers=[
            Polymer(polymer_type="protein", chain_id=["A", "B"], sequence="ACDEFGHIKL"),
            Polymer(polymer_type="ccd_ligand", chain_id=["C"], sequence="ATP"),
        ],
    )
    assert estimate_request_length(req) == 2 * 10 + 16
    # Malformed polymers return 0 instead of raising so per-row validation handles bad records.
    for bad in (
        {"polymers": 123},
        {"polymers": True},
        {"polymers": "ACDEFG"},
        {"polymers": b"ACDEFG"},
        {"polymers": {"sequence": "ACDEFG"}},
        {"polymers": [123]},
        {"polymers": ["ACDEFG"]},
        {"polymers": [None]},
    ):
        assert estimate_request_length(bad) == 0
    assert snap_to_bucket(330, (128, 256, 384, 512)) == 384
    assert snap_to_bucket(2500, (128, 256, 384, 512)) == 2500
    assert quadratic_padding_overhead([384, 384], 384) == 0.0
    assert quadratic_padding_overhead([200, 384], 384) == pytest.approx(1.0 - (200**2 + 384**2) / (2 * 384**2))


def test_batch_planner_groups_compatibly_and_respects_padding_and_vram() -> None:
    cfg = OfflineBatchConfig(max_batch_size=4, max_padding_overhead=0.25, vram_budget_gb=20.0, reserve_vram_gb=2.0)
    budget = VRAMBudget(budget_gb=20.0, reserve_gb=2.0, total_vram_bytes=80 * GIB)
    est = MemoryEstimator("boltz-2")
    planner = BatchPlanner(cfg, est, budget, adapter=_DummyAdapter())

    items = [
        _item(0, 350, compat=(3, 200, 5, False)),
        _item(1, 360, compat=(3, 200, 5, False)),
        _item(2, 370, compat=(3, 200, 5, True)),  # incompatible (has_templates=True)
        _item(3, 760, compat=(3, 200, 5, False)),  # too far in length -> padding waste > 25%
        _item(4, 380, compat=(3, 200, 5, False)),
    ]
    plans = planner.plan_window(items)
    seen_ids = [it.record_id for p in plans for it in p.items]
    assert sorted(seen_ids) == ["req_0", "req_1", "req_2", "req_3", "req_4"]

    # req_0, req_1, req_4 should pack together into one B=3 batch at bucket 384
    packed = [p for p in plans if p.batch_size == 3]
    assert len(packed) == 1
    assert {it.record_id for it in packed[0].items} == {"req_0", "req_1", "req_4"}
    assert packed[0].target_tokens == 384
    assert packed[0].padding_overhead <= 0.25

    # req_2 (template-bearing) and req_3 (760 tokens) stay isolated
    singles = [p for p in plans if p.batch_size == 1]
    assert {p.items[0].record_id for p in singles} == {"req_2", "req_3"}


def test_batch_planner_routes_tight_single_request_to_chunking_or_oversized() -> None:
    cfg = OfflineBatchConfig(max_batch_size=4, vram_budget_gb=12.0, reserve_vram_gb=1.0, dynamic_chunking=True)
    budget = VRAMBudget(budget_gb=12.0, reserve_gb=1.0, total_vram_bytes=24 * GIB)
    est = MemoryEstimator("protenix-v2")
    planner = BatchPlanner(cfg, est, budget, adapter=None)

    plans = planner.plan_window([_item(0, 1500)])
    assert len(plans) == 1
    assert plans[0].oversized is True
    assert plans[0].use_cuda_graphs is False
    assert plans[0].chunk_overrides is not None


# ---------------------------------------------------------------------------
# 5. SafeBatchExecutor Bounded OOM Recovery Ladder
# ---------------------------------------------------------------------------


def test_safe_batch_executor_recovers_via_eager_split_and_chunk_stepdown() -> None:
    cfg = OfflineBatchConfig(max_batch_size=4, oom_recovery=True, max_oom_retries=6, dynamic_chunking=True)
    budget = VRAMBudget(budget_gb=24.0, reserve_gb=2.0, total_vram_bytes=24 * GIB)
    est = MemoryEstimator("boltz-2")
    executor = SafeBatchExecutor(cfg, est, budget)

    items = tuple(_item(i, 360) for i in range(4))
    planner = BatchPlanner(cfg, est, budget, adapter=_DummyAdapter())
    [plan] = planner.plan_window(items)
    assert plan.batch_size == 4

    seen_calls: list[tuple[int, bool, int | None]] = []

    def flaky_run(batch_items, active_plan):
        active_chunk = CHUNK_REGISTRY.get(PAIR_TRANSITION)
        chunk_sz = active_chunk.chunk_size if active_chunk and active_chunk.min_size == 0 else None
        seen_calls.append((len(batch_items), active_plan.use_cuda_graphs, chunk_sz))
        # Fail whenever CUDA graphs are on or B > 1; also require chunk <= 256 for req_3
        if active_plan.use_cuda_graphs:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory during graph capture")
        if len(batch_items) > 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory at B>1")
        if batch_items[0].record_id == "req_3" and (chunk_sz is None or chunk_sz > 256):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory until chunk<=256")
        return [{"ok": it.record_id} for it in batch_items]

    outcomes = executor.execute_plan(plan, flaky_run, should_continue_on_error=True)
    assert [o.item.record_id for o in outcomes] == ["req_0", "req_1", "req_2", "req_3"]
    assert all(o.error is None for o in outcomes)
    assert [o.output["ok"] for o in outcomes] == ["req_0", "req_1", "req_2", "req_3"]
    # req_3 specifically stepped down to chunk tier 256
    assert outcomes[3].chunk_tier_used == 256
    assert executor.metrics.eager_fallbacks == 1
    assert executor.metrics.batch_splits >= 3
    assert executor.metrics.chunk_stepdowns >= 2
    assert executor.metrics.oom_recoveries == 1
    assert executor.metrics.to_dict()["oom_recoveries"] == 1
    assert executor.metrics.requests_completed == 4
    assert executor.metrics.requests_failed == 0


def test_safe_batch_executor_marks_unexecutable_item_terminal_without_dropping_siblings() -> None:
    cfg = OfflineBatchConfig(max_batch_size=2, oom_recovery=True, max_oom_retries=6, dynamic_chunking=True)
    budget = VRAMBudget(budget_gb=24.0, reserve_gb=2.0, total_vram_bytes=24 * GIB)
    est = MemoryEstimator("boltz-2")
    executor = SafeBatchExecutor(cfg, est, budget)

    items = (_item(0, 360), _item(1, 360))
    planner = BatchPlanner(cfg, est, budget, adapter=_DummyAdapter())
    [plan] = planner.plan_window(items)

    def poison_req_1(batch_items, _active_plan):
        if any(it.record_id == "req_1" for it in batch_items):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory permanently on req_1")
        return [{"ok": it.record_id} for it in batch_items]

    outcomes = executor.execute_plan(plan, poison_req_1, should_continue_on_error=True)
    assert len(outcomes) == 2
    assert outcomes[0].item.record_id == "req_0" and outcomes[0].error is None
    assert outcomes[1].item.record_id == "req_1" and outcomes[1].error is not None
    assert "cannot fit in VRAM" in outcomes[1].error or "exhausted max_oom_retries" in outcomes[1].error
    assert executor.metrics.requests_completed == 1
    assert executor.metrics.requests_failed == 1


def test_safe_batch_executor_never_swallows_device_fatal_errors() -> None:
    cfg = OfflineBatchConfig(max_batch_size=2, oom_recovery=True)
    budget = VRAMBudget(budget_gb=24.0, reserve_gb=2.0, total_vram_bytes=24 * GIB)
    est = MemoryEstimator("boltz-2")
    executor = SafeBatchExecutor(cfg, est, budget)
    [plan] = BatchPlanner(cfg, est, budget).plan_window([_item(0, 360)])

    def fatal_run(_items, _plan):
        raise RuntimeError("CUDA error: an illegal memory access was encountered")

    with pytest.raises(RuntimeError, match="illegal memory access"):
        executor.execute_plan(plan, fatal_run, should_continue_on_error=True)


# ---------------------------------------------------------------------------
# 6. CampaignCheckpointStore
# ---------------------------------------------------------------------------


def test_campaign_checkpoint_store_persists_resumes_and_ignores_truncated_tail(tmp_path: Path) -> None:
    store = CampaignCheckpointStore(tmp_path / "ckpt")
    store.record("r1", status="completed", output_path="/out/r1.cif")
    store.record("r2", status="failed", error="OOM")

    # Simulate an abrupt kill leaving a partial trailing JSON line.
    with store.journal_path.open("a", encoding="utf-8") as f:
        f.write('{"record_id":"r3","status":"comp')

    reloaded = CampaignCheckpointStore(tmp_path / "ckpt")
    assert reloaded.completed_ids() == {"r1"}
    assert reloaded.failed_ids() == {"r2"}
    assert reloaded.get("r1").output_path == "/out/r1.cif"
    assert reloaded.get("r3") is None

    # Retrying r2 and succeeding updates latest status cleanly.
    reloaded.record("r2", status="completed", output_path="/out/r2.cif")
    reloaded2 = CampaignCheckpointStore(tmp_path / "ckpt")
    assert reloaded2.completed_ids() == {"r1", "r2"}
    assert reloaded2.failed_ids() == set()


# ---------------------------------------------------------------------------
# 7. Step 3 & Step 4: Model Fixes, BatchAdapters, ExecutionSpec & Streaming
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="TemplatePairStack uses CUDA fused LayerNorm")
def test_template_pair_block_preserves_batch_dim_for_b_gt_1() -> None:
    """Regression test for OpenFold3 TemplatePairStack B>1 shape preservation across blocks."""
    from bionemo_ir._torch.layers.transformers.template_pair import TemplatePairStack

    device = torch.device("cuda")
    stack = (
        TemplatePairStack(
            c_t=16,
            c_hidden_tri_att=8,
            c_hidden_tri_mul=16,
            no_heads=2,
            no_blocks=2,
            pair_transition_n=2,
            tri_mul_first=True,
            dtype=torch.float32,
            triangle_attn_backend="VANILLA",
        )
        .to(device)
        .eval()
    )
    t = torch.randn(2, 1, 8, 8, 16, device=device)
    mask = torch.ones(2, 1, 8, 8, device=device)
    with torch.inference_mode():
        out = stack(t=t, mask=mask)
    assert out.shape == (2, 1, 8, 8, 16)


def test_execution_spec_coerces_batching_shorthand() -> None:
    from bionemo_ir.experimental.workflows import ExecutionSpec

    assert ExecutionSpec().batching is None
    assert ExecutionSpec(batching=False).batching is None
    spec_true = ExecutionSpec(batching=True)
    assert isinstance(spec_true.batching, OfflineBatchConfig)
    spec_dict = ExecutionSpec(batching={"max_batch_size": 4, "vram_budget_gb": 40.0})
    assert spec_dict.batching is not None
    assert spec_dict.batching.max_batch_size == 4
    assert spec_dict.batching.vram_budget_gb == 40.0


def test_folding_batch_adapters_collate_and_unbatch_heterogeneous_shapes() -> None:
    from bionemo_ir.experimental.workflows.tasks.folding.batch_adapters import (
        Boltz2BatchAdapter,
        OpenFold3BatchAdapter,
        ProtenixBatchAdapter,
        get_folding_batch_adapter,
    )

    assert isinstance(get_folding_batch_adapter("boltz-2"), Boltz2BatchAdapter)
    assert isinstance(get_folding_batch_adapter("openfold3"), OpenFold3BatchAdapter)
    assert isinstance(get_folding_batch_adapter("protenix-v2"), ProtenixBatchAdapter)
    assert get_folding_batch_adapter("unknown-model") is None

    adapter = Boltz2BatchAdapter()
    r1 = {
        "token_pad_mask": torch.ones(1, 10),
        "atom_pad_mask": torch.ones(1, 32),
        "atom_to_token": torch.zeros(1, 32, 10, dtype=torch.long),
        "msa": torch.zeros(1, 4, 10, dtype=torch.long),
        "has_templates": torch.tensor([False]),
        "cyclic_period": torch.zeros(1, 10, dtype=torch.long),
        "token_resnames": ["ALA"] * 10,
    }
    r2 = {
        "token_pad_mask": torch.ones(1, 14),
        "atom_pad_mask": torch.ones(1, 48),
        "atom_to_token": torch.zeros(1, 48, 14, dtype=torch.long),
        "msa": torch.zeros(1, 6, 14, dtype=torch.long),
        "has_templates": torch.tensor([False]),
        "cyclic_period": torch.zeros(1, 14, dtype=torch.long),
        "token_resnames": ["GLY"] * 14,
    }
    s1 = adapter.describe_item(0, "a", r1, {"recycling_steps": 3, "diffusion_samples": 5})
    s2 = adapter.describe_item(1, "b", r2, {"recycling_steps": 3, "diffusion_samples": 5})
    compat_a = s1.compatibility_key
    compat_b = s2.compatibility_key
    assert compat_a == compat_b

    # Requests with different sampling seeds must not share a batch.
    s_seed = adapter.describe_item(2, "c", r1, {"recycling_steps": 3, "diffusion_samples": 5, "sampling_seed": 7})
    assert s_seed.compatibility_key != compat_a

    # Singleton bucket padding pads to the requested bucket shape while keeping unpadded calls zero-copy.
    padded_single = adapter.collate_batch([s1], target_tokens=16, target_atoms=64)
    assert padded_single["token_pad_mask"].shape == (1, 16)
    assert padded_single["atom_pad_mask"].shape == (1, 64)
    unpadded_single = adapter.collate_batch([s1], target_tokens=10, target_atoms=32)
    assert unpadded_single["token_pad_mask"] is r1["token_pad_mask"]

    collated = adapter.collate_batch([s1, s2], target_tokens=16, target_atoms=64)
    assert collated["token_pad_mask"].shape == (2, 16)
    assert collated["atom_pad_mask"].shape == (2, 64)
    assert collated["atom_to_token"].shape == (2, 64, 16)
    assert collated["msa"].shape == (2, 6, 16)
    assert collated["token_pad_mask"][0, 10:].sum().item() == 0.0
    assert collated["token_pad_mask"][1, 14:].sum().item() == 0.0
    assert collated["token_resnames"] == [r1["token_resnames"], r2["token_resnames"]]

    # Verify unbatch_outputs slices tensors and restores per-item metadata
    seen: list[tuple[int, int]] = []

    def fake_post(batch, out):
        seen.append((int(batch["token_pad_mask"].sum().item()), len(batch["token_resnames"])))
        return {"ok": True, "score": float(out["score"].item())}

    raw_out = {"score": torch.tensor([0.9, 0.8])}
    unbatched = adapter.unbatch_outputs(collated, raw_out, [s1, s2], fake_post, all_samples=False)
    assert seen == [(10, 10), (14, 14)]
    assert [round(u["score"], 2) for u in unbatched] == [0.9, 0.8]


def test_protenix_plans_collates_and_unbatches_heterogeneous_items() -> None:
    from bionemo_ir.experimental.workflows.tasks.folding.batch_adapters import ProtenixBatchAdapter

    adapter = ProtenixBatchAdapter()
    cfg = OfflineBatchConfig(token_buckets=(32,))
    planner = BatchPlanner(cfg, MemoryEstimator("protenix-v2"), VRAMBudget(total_vram_bytes=80 * GIB), adapter)
    items = []
    for i, (tokens, atoms, depth) in enumerate(((30, 95, 3), (32, 111, 7))):
        row = {
            "token_mask": torch.ones(1, tokens),
            "atom_mask": torch.ones(1, atoms),
            "msa": torch.zeros(1, depth, tokens),
            "token_bonds": torch.ones(1, tokens, tokens),
            "relp": torch.ones(1, tokens, tokens, 3),
        }
        items.append(adapter.describe_item(i, str(i), row, {"diffusion_samples": 5}))
    singleton = adapter.collate_batch(items[:1], target_tokens=40, target_atoms=96)
    assert singleton["relp"].shape == (1, 40, 40, 3)
    (plan,) = planner.plan_window(items)
    assert plan.batch_size == 2
    assert plan.target_msa == 7
    batch = adapter.collate_batch(items, target_tokens=plan.target_tokens, target_atoms=plan.target_atoms, target_msa=8)
    assert batch["msa_mask"].shape == (2, 8, 32)
    assert batch["atom_mask"].shape == (2, 128)
    assert batch["msa_mask"].sum((1, 2)).tolist() == [90, 224]
    sizes = adapter.unbatch_outputs(
        batch,
        {"batch_outputs": [{}, {}]},
        items,
        lambda row, _: (row["atom_mask"].shape[-1], row["token_bonds"].shape[-2:]),
    )
    assert sizes == [(95, (30, 30)), (111, (32, 32))]
    raw = {"coordinate": torch.zeros(2, 5, 128, 3), "pae_logits": torch.zeros(2, 5, 32, 32, 4)}
    assert (
        adapter.unbatch_outputs(
            batch, raw, items, lambda row, out: (out["coordinate"].shape[-2], out["pae_logits"].shape[-3:-1])
        )
        == sizes
    )


@pytest.mark.parametrize("step, expected", [(None, 160), (128, 256)])
def test_boltz_singleton_atom_bucket(step: int | None, expected: int) -> None:
    from bionemo_ir.experimental.workflows.tasks.folding.batch_adapters import Boltz2BatchAdapter

    adapter = Boltz2BatchAdapter()
    planner = BatchPlanner(
        OfflineBatchConfig(atom_bucket_step=step),
        MemoryEstimator("boltz-2"),
        VRAMBudget(total_vram_bytes=80 * GIB),
        adapter,
    )
    item = adapter.describe_item(
        0, "sample", {"atom_pad_mask": torch.ones(1, 160), "token_pad_mask": torch.ones(1, 32)}, {}
    )
    (plan,) = planner.plan_window([item])
    assert plan.target_atoms == expected
    batch = adapter.collate_batch([item], target_atoms=expected, target_tokens=plan.target_tokens)
    assert batch["atom_pad_mask"].shape == (1, expected)
    assert batch["atom_pad_mask"].sum().item() == 160


def test_vram_budget_explicit_ceiling_floor_and_high_margin_preservation() -> None:
    # Explicit budget_gb overrides the fractional default (capped only by total_vram_bytes).
    explicit = VRAMBudget(budget_fraction=0.85, budget_gb=78.0, reserve_gb=2.0, total_vram_bytes=80 * GIB)
    assert explicit.effective_budget_bytes == 76 * GIB

    # Small explicit budgets must not be silently floored up to 1 GiB.
    small = VRAMBudget(budget_gb=0.5, reserve_gb=0.0, total_vram_bytes=80 * GIB)
    assert small.effective_budget_bytes == int(0.5 * GIB)
    assert small.can_admit(int(0.75 * GIB)).admitted is False

    # record_oom() must not lower a safety_margin that already exceeds 2.5.
    est = MemoryEstimator("boltz-2", safety_margin=3.0)
    assert est.record_oom() == 3.0


def test_graph_cache_coordinator_lru_eviction_order_without_promotion() -> None:
    from lru import LRU

    class _LruTracker:
        def __init__(self) -> None:
            self.graph_state_by_key = LRU(8)
            self.execution_counts: Counter[str] = Counter()

        def _evict_key(self, key: str) -> None:
            if key in self.graph_state_by_key:
                del self.graph_state_by_key[key]
                self.execution_counts["eviction"] += 1

        def _evict_all_keys(self) -> int:
            n = len(self.graph_state_by_key)
            self.graph_state_by_key.clear()
            self.execution_counts["eviction"] += n
            return n

    model = _DummyModelWithRegions()
    t1 = _LruTracker()
    # Insert oldest first; in lru-dict oldest is at the tail (peek_last_item).
    t1.graph_state_by_key["oldest"] = _make_state(2 * GIB)
    t1.graph_state_by_key["newer"] = _make_state(2 * GIB)
    t2 = _LruTracker()
    t2.graph_state_by_key["largest_old"] = _make_state(4 * GIB)
    model.r1.tracker = t1
    model.r2.tracker = t2

    # First eviction removes largest_old (4G); second must evict "oldest" (not "newer").
    coord = GraphCacheCoordinator(model, budget_bytes=2 * GIB)
    evicted = coord.enforce_budget()
    assert evicted == 2
    assert "newer" in t1.graph_state_by_key
    assert "oldest" not in t1.graph_state_by_key


def test_cuda_graph_input_key_separates_chunk_scope_policies() -> None:
    from bionemo_ir._torch.graph_optimization.config import CUDAGraphOptimizationConfig
    from bionemo_ir._torch.graph_optimization.cuda_graph.runtime import CUDAGraphOptimizationTracker

    mod = nn.Linear(4, 4)
    tracker = CUDAGraphOptimizationTracker(CUDAGraphOptimizationConfig(), inner_module=mod)
    x = torch.zeros(1, 4)
    key_default = tracker.input_key_for_this_call(x)
    with chunk_scope(chunk_size=128, min_size=0):
        key_128 = tracker.input_key_for_this_call(x)
    with chunk_scope(chunk_size=64, min_size=0):
        key_64 = tracker.input_key_for_this_call(x)
    assert key_default != key_128
    assert key_128 != key_64


def test_batch_planner_applies_per_candidate_batch_limit() -> None:
    from bionemo_ir.experimental.workflows.tasks.folding.batch_adapters import OpenFold3BatchAdapter

    cfg = OfflineBatchConfig(max_batch_size=8, max_padding_overhead=0.50, vram_budget_gb=68.0)
    budget = VRAMBudget(budget_gb=68.0, total_vram_bytes=80 * GIB)
    est = MemoryEstimator("openfold3")
    planner = BatchPlanner(cfg, est, budget, adapter=OpenFold3BatchAdapter())

    # First item (512 tok) allows B=8, remaining items (520 tok) allow only B=4.
    items = [_item(0, 512)] + [_item(i, 520) for i in range(1, 8)]
    plans = planner.plan_window(items)
    assert all(p.batch_size <= 4 for p in plans)


def test_safe_batch_executor_releases_failed_frame_before_retry() -> None:
    import weakref

    cfg = OfflineBatchConfig(max_batch_size=1, oom_recovery=True, max_oom_retries=3, dynamic_chunking=True)
    budget = VRAMBudget(budget_gb=24.0, reserve_gb=2.0, total_vram_bytes=24 * GIB)
    est = MemoryEstimator("boltz-2")
    executor = SafeBatchExecutor(cfg, est, budget)
    [plan] = BatchPlanner(cfg, est, budget).plan_window([_item(0, 360)])

    holder_ref: list[weakref.ref[object]] = []
    alive_on_retry: list[bool] = []

    class _TempTensorHolder:
        pass

    def run_fn(batch_items, active_plan):
        if active_plan.use_cuda_graphs:
            temp = _TempTensorHolder()
            holder_ref.append(weakref.ref(temp))
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        alive_on_retry.append(holder_ref[0]() is not None)
        return [{"ok": batch_items[0].record_id}]

    outcomes = executor.execute_plan(plan, run_fn, should_continue_on_error=True)
    assert outcomes[0].error is None
    assert alive_on_retry == [False]


def test_batch_adapters_pad_compact_gpu_wire_keys() -> None:
    from bionemo_ir.experimental.workflows.tasks.folding.batch_adapters import (
        Boltz2BatchAdapter,
        OpenFold3BatchAdapter,
    )

    b_adapter = Boltz2BatchAdapter()
    r1 = {
        "token_pad_mask": torch.ones(1, 10),
        "atom_pad_mask": torch.ones(1, 32),
        "atom_to_token_idx": torch.zeros(1, 32, dtype=torch.int16),
        "token_to_rep_atom_idx": torch.zeros(1, 10, dtype=torch.int32),
        "contact_conditioning_idx": torch.zeros(1, 10, 10, dtype=torch.uint8),
        "ref_element_idx": torch.zeros(1, 32, dtype=torch.uint8),
        "ref_atom_name_chars_idx": torch.zeros(1, 32, 4, dtype=torch.uint8),
        "atom_backbone_feat_idx": torch.zeros(1, 32, dtype=torch.uint8),
        "has_templates": torch.tensor([False]),
    }
    r2 = {
        "token_pad_mask": torch.ones(1, 14),
        "atom_pad_mask": torch.ones(1, 48),
        "atom_to_token_idx": torch.zeros(1, 48, dtype=torch.int16),
        "token_to_rep_atom_idx": torch.zeros(1, 14, dtype=torch.int32),
        "contact_conditioning_idx": torch.zeros(1, 14, 14, dtype=torch.uint8),
        "ref_element_idx": torch.zeros(1, 48, dtype=torch.uint8),
        "ref_atom_name_chars_idx": torch.zeros(1, 48, 4, dtype=torch.uint8),
        "atom_backbone_feat_idx": torch.zeros(1, 48, dtype=torch.uint8),
        "has_templates": torch.tensor([False]),
    }
    s1 = b_adapter.describe_item(0, "a", r1, {})
    s2 = b_adapter.describe_item(1, "b", r2, {})
    batched = b_adapter.collate_batch([s1, s2], target_tokens=16, target_atoms=64)
    assert batched["atom_to_token_idx"].shape == (2, 64)
    assert batched["token_to_rep_atom_idx"].shape == (2, 16)
    assert batched["contact_conditioning_idx"].shape == (2, 16, 16)
    assert batched["ref_atom_name_chars_idx"].shape == (2, 64, 4)

    of3_adapter = OpenFold3BatchAdapter()
    o1 = {
        "token_mask": torch.ones(1, 10),
        "atom_mask": torch.ones(1, 32),
        "template_backbone_frame_coords": torch.zeros(1, 2, 10, 3, 3),
        "template_pseudo_beta_coords": torch.zeros(1, 2, 10, 3),
    }
    o2 = {
        "token_mask": torch.ones(1, 14),
        "atom_mask": torch.ones(1, 40),
        "template_backbone_frame_coords": torch.zeros(1, 2, 14, 3, 3),
        "template_pseudo_beta_coords": torch.zeros(1, 2, 14, 3),
    }
    os1 = of3_adapter.describe_item(0, "a", o1, {})
    os2 = of3_adapter.describe_item(1, "b", o2, {})
    obatched = of3_adapter.collate_batch([os1, os2], target_tokens=16, target_atoms=40)
    assert obatched["template_backbone_frame_coords"].shape == (2, 2, 16, 3, 3)
    assert obatched["template_pseudo_beta_coords"].shape == (2, 2, 16, 3)


def test_prepare_gpu_does_not_double_count_resident_graph_pools() -> None:
    cfg = OfflineBatchConfig(max_batch_size=2, vram_budget_gb=20.0, reserve_vram_gb=0.0)
    budget = VRAMBudget(budget_gb=20.0, reserve_gb=0.0, total_vram_bytes=80 * GIB)
    est = MemoryEstimator("boltz-2", weights_bytes=1 * GIB)
    planner = BatchPlanner(cfg, est, budget, adapter=_DummyAdapter())
    [plan] = planner.plan_window([_item(0, 360)], graph_pool_bytes=6 * GIB)
    assert plan.graph_pool_bytes == 6 * GIB

    seen_act: list[int] = []

    class _SpyCoord:
        coordinator_evictions = 0
        allocator_reclaims = 0

        def prepare_for_batch(self, *, num_tokens, predicted_activation_bytes, vram_budget_bytes, device=None):
            seen_act.append(predicted_activation_bytes)
            return 0

    executor = SafeBatchExecutor(cfg, est, budget, graph_coordinator=_SpyCoord())
    executor._prepare_gpu(plan)
    expected_act = plan.predicted_bytes - est.weights_bytes - 6 * GIB
    assert seen_act == [expected_act]


def test_postprocessor_failure_isolates_failing_item_without_dropping_siblings() -> None:
    from bionemo_ir.experimental.workflows.tasks.folding.batch_adapters import Boltz2BatchAdapter

    adapter = Boltz2BatchAdapter()
    r1 = {
        "token_pad_mask": torch.ones(1, 120),
        "atom_pad_mask": torch.ones(1, 320),
        "has_templates": torch.tensor([False]),
        "token_resnames": ["ALA"] * 120,
    }
    r2 = {
        "token_pad_mask": torch.ones(1, 120),
        "atom_pad_mask": torch.ones(1, 320),
        "has_templates": torch.tensor([False]),
        "token_resnames": ["BAD"] * 120,
    }
    s1 = adapter.describe_item(0, "ok_item", r1, {})
    s2 = adapter.describe_item(1, "bad_item", r2, {})
    collated = adapter.collate_batch([s1, s2], target_tokens=128, target_atoms=320)

    def flaky_post(batch, out):
        if batch["token_resnames"][0] == "BAD":
            raise ValueError("corrupt geometry on bad_item")
        return {"score": float(out["score"].item())}

    cfg = OfflineBatchConfig(max_batch_size=2, vram_budget_gb=24.0)
    budget = VRAMBudget(budget_gb=24.0, total_vram_bytes=24 * GIB)
    est = MemoryEstimator("boltz-2")
    executor = SafeBatchExecutor(cfg, est, budget)
    [plan] = BatchPlanner(cfg, est, budget, adapter=adapter).plan_window([s1, s2])

    def run_fn(items, _active_plan):
        raw_out = {"score": torch.tensor([0.91, 0.42])}
        return adapter.unbatch_outputs(collated, raw_out, items, flaky_post)

    outcomes = executor.execute_plan(plan, run_fn, should_continue_on_error=True)
    assert len(outcomes) == 2
    assert outcomes[0].error is None and outcomes[0].output == {"score": pytest.approx(0.91)}
    assert outcomes[1].error is not None and "corrupt geometry on bad_item" in outcomes[1].error
    assert executor.metrics.requests_completed == 1
    assert executor.metrics.requests_failed == 1


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
@pytest.mark.parametrize(
    "depths, buckets, target",
    [
        ((3,), (4, 8), 4),
        ((3, 5), (4, 8), 8),
        ((9,), (4, 8), 9),
        ((3,), (), None),
    ],
)
def test_boltz_msa_bucket_shapes_and_masks(
    device: str,
    depths: tuple[int, ...],
    buckets: tuple[int, ...],
    target: int | None,
) -> None:
    from bionemo_ir.experimental.workflows.tasks.folding.batch_adapters import Boltz2BatchAdapter

    adapter = Boltz2BatchAdapter()
    cfg = OfflineBatchConfig(token_buckets=(32,), msa_buckets=buckets)
    budget = VRAMBudget(budget_gb=20, total_vram_bytes=80 * GIB)
    planner = BatchPlanner(cfg, MemoryEstimator("boltz-2"), budget, adapter)
    keys = ("msa", "msa_mask", "msa_paired", "has_deletion", "deletion_value")
    items = []
    for i, depth in enumerate(depths):
        row = {k: torch.full((1, depth, 32), i + 1, device=device) for k in keys}
        row.update(token_pad_mask=torch.ones(1, 32, device=device), atom_pad_mask=torch.ones(1, 160, device=device))
        items.append(adapter.describe_item(i, str(i), row, {}))
    (plan,) = planner.plan_window(items)
    assert plan.target_msa == target
    assert plan.target_atoms == 160
    batch = adapter.collate_batch(items, target_tokens=32, target_atoms=160, target_msa=plan.target_msa)
    for k in keys:
        assert batch[k].shape == (len(depths), target or max(depths), 32)
        for i, item in enumerate(items):
            assert torch.equal(batch[k][i, : item.num_msa], item.row[k][0])
            assert not torch.count_nonzero(batch[k][i, item.num_msa :])
    if len(items) == 1:
        assert batch["atom_pad_mask"] is items[0].row["atom_pad_mask"]


@pytest.mark.parametrize("buckets", [(3, 2), (0,), (32, 32), (True,)])
def test_invalid_msa_buckets(buckets: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        OfflineBatchConfig(msa_buckets=buckets)


def test_singleton_engine_applies_msa_bucket_and_preserves_transfer_metadata() -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    from bionemo_ir.data.features.template_transfer import TEMPLATE_TRANSFER_COLUMN
    from bionemo_ir.experimental.workflows.tasks.folding.batch_adapters import Boltz2BatchAdapter
    from bionemo_ir.experimental.workflows.tasks.folding.engine import FoldingEngine

    adapter = Boltz2BatchAdapter()
    row = {
        "msa": torch.ones(1, 3, 32, dtype=torch.int8),
        "msa_mask": torch.ones(1, 3, 32, dtype=torch.bool),
        "token_pad_mask": torch.ones(1, 32),
        "atom_pad_mask": torch.ones(1, 64),
        TEMPLATE_TRANSFER_COLUMN: {"template_mask": (1, (), (1, 4, 32))},
    }
    item = adapter.describe_item(0, "a", row, {})
    engine = object.__new__(FoldingEngine)
    engine.config = SimpleNamespace(all_samples=True)
    engine.execute_samples = Mock(return_value=["first", "second"])
    assert engine.execute_batch([item], adapter, target_msa=8, target_atoms=64, target_tokens=32) == [
        ["first", "second"]
    ]
    (received,) = engine.execute_samples.call_args.args
    assert received[TEMPLATE_TRANSFER_COLUMN] is row[TEMPLATE_TRANSFER_COLUMN]
    assert received["atom_pad_mask"] is row["atom_pad_mask"]
    assert received["msa_mask"].shape == (1, 8, 32)
    assert not received["msa_mask"][:, 3:].any()
    assert row["msa"].shape == (1, 3, 32)


def test_batch_adapters_separate_shallow_and_deep_msa_tiers() -> None:
    """All four folding adapters isolate shallow (<=512) from deep (>512) MSA depths."""
    from bionemo_ir.experimental.workflows.tasks.folding.batch_adapters import (
        Boltz2BatchAdapter,
        OpenFold2BatchAdapter,
        OpenFold3BatchAdapter,
        ProtenixBatchAdapter,
    )

    b2 = Boltz2BatchAdapter()
    s_b2 = b2.describe_item(
        0,
        "a",
        {"token_pad_mask": torch.ones(1, 128), "atom_pad_mask": torch.ones(1, 512), "msa": torch.zeros(1, 16, 128)},
        {},
    )
    d_b2 = b2.describe_item(
        1,
        "b",
        {"token_pad_mask": torch.ones(1, 128), "atom_pad_mask": torch.ones(1, 512), "msa": torch.zeros(1, 4096, 128)},
        {},
    )
    assert s_b2.compatibility_key != d_b2.compatibility_key

    px = ProtenixBatchAdapter()
    s_px = px.describe_item(
        0, "a", {"token_mask": torch.ones(1, 128), "atom_mask": torch.ones(1, 512), "msa": torch.zeros(1, 16, 128)}, {}
    )
    d_px = px.describe_item(
        1,
        "b",
        {"token_mask": torch.ones(1, 128), "atom_mask": torch.ones(1, 512), "msa": torch.zeros(1, 4096, 128)},
        {},
    )
    assert s_px.compatibility_key != d_px.compatibility_key

    of3 = OpenFold3BatchAdapter()
    s_of3 = of3.describe_item(
        0,
        "a",
        {"token_mask": torch.ones(1, 128), "atom_mask": torch.ones(1, 512), "msa": torch.zeros(1, 16, 128, 32)},
        {},
    )
    d_of3 = of3.describe_item(
        1,
        "b",
        {"token_mask": torch.ones(1, 128), "atom_mask": torch.ones(1, 512), "msa": torch.zeros(1, 4096, 128, 32)},
        {},
    )
    assert s_of3.compatibility_key != d_of3.compatibility_key

    of2 = OpenFold2BatchAdapter()
    s_of2 = of2.describe_item(0, "a", {"seq_mask": torch.ones(128, 4), "msa_mask": torch.ones(16, 128, 4)}, {})
    d_of2 = of2.describe_item(1, "b", {"seq_mask": torch.ones(128, 4), "msa_mask": torch.ones(1024, 128, 4)}, {})
    assert s_of2.compatibility_key != d_of2.compatibility_key


def test_openfold2_adapter_isolates_per_item_postprocessor_errors() -> None:
    """OpenFold2BatchAdapter wraps non-fatal postprocessor errors in BatchItemError."""
    from bionemo_ir.experimental.workflows.batching.contracts import BatchItemError
    from bionemo_ir.experimental.workflows.tasks.folding.batch_adapters import OpenFold2BatchAdapter

    adapter = OpenFold2BatchAdapter()
    row_ok = {"seq_mask": torch.ones(8, 4), "msa_mask": torch.ones(4, 8, 4)}
    row_bad = {"seq_mask": torch.ones(8, 4), "msa_mask": torch.ones(4, 8, 4)}
    s_ok = adapter.describe_item(0, "ok", row_ok, {})
    s_bad = adapter.describe_item(1, "bad", row_bad, {})

    calls = 0

    def flaky_post(_batch, _out):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ValueError("corrupt geometry on item 2")
        return {"ok": True}

    raw_out = {"final_atom_positions": torch.zeros(2, 8, 37, 3)}
    results = adapter.unbatch_outputs({}, raw_out, [s_ok, s_bad], flaky_post)
    assert results[0] == {"ok": True}
    assert isinstance(results[1], BatchItemError)
    assert "corrupt geometry" in str(results[1].error)


def test_ray_batching_scopes_window_size_to_program_stage_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Under Ray batching, only ProgramStage uses window_size; CPU prep/writer keep execution.batch_size."""
    import sys
    from types import SimpleNamespace

    from bionemo_ir.experimental.workflows import WorkflowConfig, build_workflow
    from bionemo_ir.experimental.workflows import workflow as workflow_mod
    from bionemo_ir.experimental.workflows.config import ExecutionSpec
    from bionemo_ir.experimental.workflows.processor import utils as processor_utils
    from bionemo_ir.experimental.workflows.tasks.folding.adapter import FoldingEngineSpec

    # Stub Ray and Processor so Phase-1 xdist workers never boot a live local Ray cluster.
    ray_data = SimpleNamespace(ActorPoolStrategy=lambda min_size, max_size: (min_size, max_size))
    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(is_initialized=lambda: True, data=ray_data))
    monkeypatch.setitem(sys.modules, "ray.data", ray_data)
    monkeypatch.setattr(processor_utils, "get_cluster_gpu_count", lambda: 1)

    class _StubRayProcessor:
        def __init__(self, config: Any, stages: list[Any]) -> None:
            self.config = config
            self._stages = {type(stage).__name__: stage for stage in stages}

        def get_stage_by_name(self, name: str) -> Any:
            return self._stages[name]

    monkeypatch.setattr(workflow_mod, "Processor", _StubRayProcessor)
    wf = build_workflow(
        WorkflowConfig(
            engine=FoldingEngineSpec(model_source="boltz-2", metadata={"ccd_path": "/tmp/x", "mol_dir": "/tmp/y"}),
            execution=ExecutionSpec(
                backend="ray",
                concurrency=4,
                batch_size=1,
                batching=OfflineBatchConfig(window_size=32, max_batch_size=4),
            ),
        )
    )
    proc = wf.as_processor()
    assert isinstance(proc, _StubRayProcessor)
    assert proc.config.executor_backend == "ray"
    prep_stage = proc.get_stage_by_name("FusedPrepStage")
    prog_stage = proc.get_stage_by_name("ProgramStage")
    writer_stage = proc.get_stage_by_name("WriterStage")
    assert prep_stage.get_dataset_map_batches_kwargs(proc.config.batch_size)["batch_size"] == 1
    assert prog_stage.get_dataset_map_batches_kwargs(proc.config.batch_size)["batch_size"] == 32
    assert writer_stage.get_dataset_map_batches_kwargs(proc.config.batch_size)["batch_size"] == 1


def test_folding_engine_satisfies_batchable_engine_protocol() -> None:
    """FoldingEngine implements BatchableEngine without reflection duck-typing."""
    from bionemo_ir.experimental.workflows.batching import BatchableEngine
    from bionemo_ir.experimental.workflows.tasks.folding.engine import FoldingEngine

    engine = object.__new__(FoldingEngine)
    engine.model_name = "boltz-2"
    assert isinstance(engine, BatchableEngine)


def test_run_batched_rows_isolates_describe_item_errors_and_reraises_fatal_or_fail_fast() -> None:
    from bionemo_ir.data.columns import INFERENCE_ERROR_COLUMN
    from bionemo_ir.experimental.workflows.batching.contracts import BatchExecutionMetrics
    from bionemo_ir.experimental.workflows.candidates import Candidate
    from bionemo_ir.experimental.workflows.contracts import Task
    from bionemo_ir.experimental.workflows.programs.single_pass import SinglePass
    from bionemo_ir.experimental.workflows.rng import NULL_PLAN
    from bionemo_ir.experimental.workflows.stage import ProgramStageError, ProgramStageUDF

    class _FakeBatchAdapter:
        def __init__(self, bad_error: Exception) -> None:
            self._bad_error = bad_error

        def max_beneficial_batch_size(self, spec: BatchItemSpec, configured_max: int) -> int:
            del spec
            return configured_max

        def describe_item(self, index: int, record_id: str, row: dict[str, Any], merged_runtime_args: dict[str, Any]):
            if row.get("fail_describe"):
                raise self._bad_error
            return BatchItemSpec(
                index=index,
                record_id=record_id,
                num_tokens=32,
                num_atoms=32,
                num_msa=1,
                num_templates=0,
                diffusion_samples=1,
                compatibility_key=("fake",),
                runtime_args=dict(merged_runtime_args),
                row=row,
            )

    class _FakeEngine:
        runtime_args: dict[str, Any] = {}

        def execute_batch(self, items, batch_adapter, *, target_tokens, target_atoms, target_msa=None):
            del batch_adapter, target_tokens, target_atoms, target_msa
            return [{"ok": item.record_id} for item in items]

        def readout_output(self, prepared, output, *, seed=None, what="final"):
            del prepared, seed, what
            return [Candidate(candidate_id="0", payload=output)]

    class _FakeProcessorAdapter:
        def rng_plan(self, row, program, engine_args):
            del row, program, engine_args
            return NULL_PLAN

        def to_task(self, row):
            return Task(task_id=str(row.get(ProgramStageUDF.RECORD_ID_IN_BATCH_COLUMN)), batch=row)

        def run_provenance(self, row, plan_rng):
            del row, plan_rng
            return {}

        def to_row(self, row, result_set, elapsed):
            del row, elapsed
            return {"result": result_set.candidates[0].payload["ok"]}

    def _make_udf(*, bad_error: Exception, should_continue: bool) -> ProgramStageUDF:
        cfg = OfflineBatchConfig(max_batch_size=4, window_size=4)
        budget = VRAMBudget(budget_gb=16.0, reserve_gb=0.0, total_vram_bytes=16 << 30)
        est = MemoryEstimator("boltz-2", weights_bytes=1 << 30)
        metrics = BatchExecutionMetrics()
        batch_adapter = _FakeBatchAdapter(bad_error)

        udf = ProgramStageUDF.__new__(ProgramStageUDF)
        udf.adapter = _FakeProcessorAdapter()
        udf.program = SinglePass()
        udf.engine = _FakeEngine()
        udf.engine_args = {}
        udf.batching_config = cfg
        udf.graph_coordinator = None
        udf._batch_adapter = batch_adapter
        udf.batch_metrics = metrics
        udf.batch_planner = BatchPlanner(cfg, est, budget, adapter=batch_adapter)
        udf.batch_executor = SafeBatchExecutor(cfg, est, budget, metrics=metrics)
        udf.should_continue_on_error = should_continue
        return udf

    rows = [
        {ProgramStageUDF.RECORD_ID_IN_BATCH_COLUMN: "r0", ProgramStageUDF.IDX_IN_BATCH_COLUMN: 0},
        {
            ProgramStageUDF.RECORD_ID_IN_BATCH_COLUMN: "r1",
            ProgramStageUDF.IDX_IN_BATCH_COLUMN: 1,
            "fail_describe": True,
        },
        {ProgramStageUDF.RECORD_ID_IN_BATCH_COLUMN: "r2", ProgramStageUDF.IDX_IN_BATCH_COLUMN: 2},
    ]

    # Continue mode: bad row gets error payload while valid siblings still execute in order.
    continue_udf = _make_udf(bad_error=ValueError("malformed input"), should_continue=True)
    outputs = continue_udf._run_batched_rows(rows)
    assert len(outputs) == 3
    assert outputs[0]["result"] == "r0" and outputs[0][INFERENCE_ERROR_COLUMN]["error_msg"] is None
    assert outputs[1][ProgramStageUDF.IDX_IN_BATCH_COLUMN] == 1
    assert outputs[1][INFERENCE_ERROR_COLUMN]["error_msg"] == "ValueError: malformed input"
    assert outputs[1][INFERENCE_ERROR_COLUMN]["traceback"] is not None
    assert outputs[2]["result"] == "r2" and outputs[2][INFERENCE_ERROR_COLUMN]["error_msg"] is None
    assert continue_udf.batch_metrics.requests_failed == 1
    assert continue_udf.batch_metrics.requests_completed == 2

    # Fail-fast mode: re-raises ProgramStageError wrapping the describe_item error.
    fail_fast_udf = _make_udf(bad_error=ValueError("malformed input"), should_continue=False)
    with pytest.raises(ProgramStageError) as exc_info:
        fail_fast_udf._run_batched_rows(rows)
    assert isinstance(exc_info.value.__cause__, ValueError)

    # Device-fatal error in continue mode: still re-raises ProgramStageError.
    fatal_udf = _make_udf(
        bad_error=RuntimeError("CUDA error: an illegal memory access was encountered"),
        should_continue=True,
    )
    with pytest.raises(ProgramStageError) as fatal_info:
        fatal_udf._run_batched_rows(rows)
    assert isinstance(fatal_info.value.__cause__, RuntimeError)


def test_run_batched_rows_applies_single_pass_selection_and_keep() -> None:
    from bionemo_ir.experimental.workflows.batching.contracts import BatchExecutionMetrics
    from bionemo_ir.experimental.workflows.candidates import Candidate
    from bionemo_ir.experimental.workflows.contracts import Task
    from bionemo_ir.experimental.workflows.programs.single_pass import SinglePass
    from bionemo_ir.experimental.workflows.rng import NULL_PLAN
    from bionemo_ir.experimental.workflows.stage import ProgramStageUDF

    class _FakeBatchAdapter:
        def max_beneficial_batch_size(self, spec: BatchItemSpec, configured_max: int) -> int:
            del spec
            return configured_max

        def describe_item(self, index: int, record_id: str, row: dict[str, Any], merged_runtime_args: dict[str, Any]):
            return BatchItemSpec(
                index=index,
                record_id=record_id,
                num_tokens=32,
                num_atoms=32,
                num_msa=1,
                num_templates=0,
                diffusion_samples=4,
                compatibility_key=("fake",),
                runtime_args=dict(merged_runtime_args),
                row=row,
            )

    class _MultiCandidateEngine:
        runtime_args: dict[str, Any] = {}

        def execute_batch(self, items, batch_adapter, *, target_tokens, target_atoms, target_msa=None):
            del batch_adapter, target_tokens, target_atoms, target_msa
            return [{"scores": [0.2, 0.9, 0.5, 0.7]} for _ in items]

        def readout_output(self, prepared, output, *, seed=None, what="final"):
            del prepared, seed, what
            return [
                Candidate(candidate_id=f"c{idx}", payload={"id": f"c{idx}"}, metrics={"score": val})
                for idx, val in enumerate(output["scores"])
            ]

    class _CapturingAdapter:
        def rng_plan(self, row, program, engine_args):
            del row, program, engine_args
            return NULL_PLAN

        def to_task(self, row):
            return Task(task_id=str(row.get(ProgramStageUDF.RECORD_ID_IN_BATCH_COLUMN)), batch=row)

        def run_provenance(self, row, plan_rng):
            del row, plan_rng
            return {}

        def to_row(self, row, result_set, elapsed):
            del row, elapsed
            return {
                "kept_ids": [cand.candidate_id for cand in result_set.candidates],
                "considered": result_set.considered,
                "batch_size": result_set.info["batch_size"],
            }

    def _run_with_program(program: SinglePass) -> dict[str, Any]:
        cfg = OfflineBatchConfig(max_batch_size=4, window_size=4)
        budget = VRAMBudget(budget_gb=16.0, reserve_gb=0.0, total_vram_bytes=16 << 30)
        est = MemoryEstimator("boltz-2", weights_bytes=1 << 30)
        metrics = BatchExecutionMetrics()
        batch_adapter = _FakeBatchAdapter()

        udf = ProgramStageUDF.__new__(ProgramStageUDF)
        udf.adapter = _CapturingAdapter()
        udf.program = program
        udf.engine = _MultiCandidateEngine()
        udf.engine_args = {}
        udf.batching_config = cfg
        udf.graph_coordinator = None
        udf._batch_adapter = batch_adapter
        udf.batch_metrics = metrics
        udf.batch_planner = BatchPlanner(cfg, est, budget, adapter=batch_adapter)
        udf.batch_executor = SafeBatchExecutor(cfg, est, budget, metrics=metrics)
        udf.should_continue_on_error = True
        rows = [{ProgramStageUDF.RECORD_ID_IN_BATCH_COLUMN: "r0", ProgramStageUDF.IDX_IN_BATCH_COLUMN: 0}]
        return udf._run_batched_rows(rows)[0]

    # keep=2 ranks descending by metric and retains only the top 2 while recording considered=4.
    kept_two = _run_with_program(SinglePass(metric="score", keep=2))
    assert kept_two["kept_ids"] == ["c1", "c3"]
    assert kept_two["considered"] == 4
    assert kept_two["batch_size"] == 1

    # keep=None with metric retains all 4 candidates ranked best-first.
    ranked_all = _run_with_program(SinglePass(metric="score", keep=None))
    assert ranked_all["kept_ids"] == ["c1", "c3", "c2", "c0"]
    assert ranked_all["considered"] == 4

    # metric=None, keep=None retains all 4 candidates in original order.
    unranked = _run_with_program(SinglePass())
    assert unranked["kept_ids"] == ["c0", "c1", "c2", "c3"]
    assert unranked["considered"] == 4
