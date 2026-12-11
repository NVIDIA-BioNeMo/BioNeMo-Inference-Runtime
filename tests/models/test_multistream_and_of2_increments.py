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
"""Unit and parity tests for multi-stream BatchEngine, B=1 bucketing, monomer template caching, and M=128 multimer."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
import torch
import torch.nn as nn

from bionemo_ir._torch.graph_optimization.config import CUDAGraphOptimizationConfig, GraphOptimizationMode
from bionemo_ir._torch.graph_optimization.cuda_graph.runtime import current_graph_stream_slot, graph_stream_slot
from bionemo_ir._torch.graph_optimization.region import GraphRegion
from bionemo_ir._torch.memory.budget import MemoryEstimator, VRAMBudget
from bionemo_ir.experimental.workflows.batching.config import OfflineBatchConfig
from bionemo_ir.experimental.workflows.batching.contracts import BatchItemSpec, BatchPlan
from bionemo_ir.experimental.workflows.batching.executor import SafeBatchExecutor
from bionemo_ir.models.openfold2.modeling import OpenFold2


def test_graph_stream_slot_context_manager() -> None:
    assert current_graph_stream_slot() == 0
    with graph_stream_slot(3):
        assert current_graph_stream_slot() == 3
        with graph_stream_slot(1):
            assert current_graph_stream_slot() == 1
        assert current_graph_stream_slot() == 3
    assert current_graph_stream_slot() == 0
    with pytest.raises(ValueError, match="non-negative"):
        with graph_stream_slot(-1):
            pass


def test_offline_batch_config_concurrent_streams_validation() -> None:
    cfg = OfflineBatchConfig()
    assert cfg.concurrent_streams == 1
    assert cfg.concurrent_max_tokens == 1024

    cfg4 = OfflineBatchConfig(concurrent_streams=4, concurrent_max_tokens=768, enable_bucket_padding_b1=True)
    assert cfg4.concurrent_streams == 4
    assert cfg4.concurrent_max_tokens == 768
    assert cfg4.enable_bucket_padding_b1 is True


@pytest.mark.xdist_group("openfold2-batching-cuda")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for multi-stream GraphRegion test")
def test_multistream_executor_isolated_graph_slots_and_parity() -> None:
    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(32, 32, bias=False)
            policy = CUDAGraphOptimizationConfig(
                graph_optimization_mode=GraphOptimizationMode.CUDA_GRAPH_VIA_TORCH,
                num_calls_for_kernel_compilation=1,
                num_calls_for_memory_allocator=1,
            )
            self.region = GraphRegion(self, "_step", policy)

        def _step(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin(x) * 2.0 + 1.0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.region(x)

    model = _ToyModel().cuda().eval()
    inputs = [torch.randn(16 + 4 * i, 32, device="cuda") for i in range(8)]
    with torch.inference_mode():
        expected = [model._step(x).cpu() for x in inputs]

    plans = [
        BatchPlan(
            items=(
                BatchItemSpec(
                    index=i,
                    record_id=f"r{i}",
                    num_tokens=16 + 4 * i,
                    num_atoms=16 + 4 * i,
                    num_msa=1,
                    num_templates=0,
                    diffusion_samples=1,
                    compatibility_key=("toy",),
                    runtime_args={},
                    row={"x": inputs[i]},
                ),
            ),
            target_tokens=16 + 4 * i,
            target_atoms=16 + 4 * i,
            padding_overhead=0.0,
            predicted_bytes=1 << 20,
            budget_bytes=1 << 30,
        )
        for i in range(8)
    ]

    cfg = OfflineBatchConfig(concurrent_streams=4, concurrent_max_tokens=512)
    executor = SafeBatchExecutor(cfg, MemoryEstimator("openfold2"), VRAMBudget(budget_gb=16.0))

    def _run(items, _plan):
        with torch.inference_mode():
            return [model(items[0].row["x"]).cpu()]

    all_outcomes = executor.execute_plans(plans, _run)
    assert len(all_outcomes) == 8
    for i, outcomes in enumerate(all_outcomes):
        assert len(outcomes) == 1
        assert outcomes[0].error is None
        torch.testing.assert_close(outcomes[0].output, expected[i], atol=1e-5, rtol=1e-5)

    # Multiple isolated slot trackers should have been created and cleaned up cleanly on reset.
    assert len(model.region.all_trackers()) >= 2
    model.region.reset()
    assert len(model.region.all_trackers()) == 0


@pytest.mark.xdist_group("openfold2-batching-cuda")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for monomer template cache parity test")
def test_monomer_pass0_template_cache_bit_exact_and_runs_once() -> None:
    cfg = OpenFold2.get_pretrained_config("openfold2_ptm_1")
    cfg.trunk.evoformer_stack.no_blocks = 1
    cfg.trunk.extra_msa_stack.no_blocks = 1
    torch.manual_seed(7)
    model = OpenFold2(config=cfg, include_load_weights=False, model_name="openfold2_ptm_1").cuda().eval()
    # Checkpoint-free linears own empty parameter storage. Give both paths
    # finite, reproducible weights before comparing the template cache.
    with torch.no_grad():
        for name, weight in model.named_parameters():
            if name.endswith("bias"):
                weight.zero_()
            elif "norm" in name and name.endswith("weight"):
                weight.fill_(1)
            else:
                weight.normal_(0, 0.02)
        for module in model.modules():
            if hasattr(module, "post_load_weights"):
                module.post_load_weights()

    n_res, n_msa, n_extra, n_templ, n_rec = 32, 8, 8, 2, 4
    torch.manual_seed(7)
    base = {
        "aatype": torch.randint(0, 20, (n_res,), device="cuda"),
        "residue_index": torch.arange(n_res, device="cuda"),
        "seq_mask": torch.ones(n_res, device="cuda"),
        "target_feat": torch.randn(n_res, 22, device="cuda"),
        "msa_feat": torch.randn(n_msa, n_res, 49, device="cuda"),
        "msa_mask": torch.ones(n_msa, n_res, device="cuda"),
        "extra_msa": torch.randint(0, 22, (n_extra, n_res), device="cuda"),
        "extra_msa_mask": torch.ones(n_extra, n_res, device="cuda"),
        "extra_has_deletion": torch.zeros(n_extra, n_res, device="cuda"),
        "extra_deletion_value": torch.zeros(n_extra, n_res, device="cuda"),
        "atom37_atom_exists": torch.ones(n_res, 37, device="cuda"),
        "residx_atom37_to_atom14": torch.zeros(n_res, 37, dtype=torch.int64, device="cuda"),
        "atom14_atom_exists": torch.ones(n_res, 14, device="cuda"),
        "is_template_present": torch.tensor(True, device="cuda"),
        "template_aatype": torch.randint(0, 20, (n_templ, n_res), device="cuda"),
        "template_all_atom_positions": torch.randn(n_templ, n_res, 37, 3, device="cuda"),
        "template_all_atom_mask": torch.ones(n_templ, n_res, 37, device="cuda"),
        "template_pseudo_beta": torch.randn(n_templ, n_res, 3, device="cuda"),
        "template_pseudo_beta_mask": torch.ones(n_templ, n_res, device="cuda"),
        "template_mask": torch.ones(n_templ, device="cuda"),
        "template_torsion_angles_sin_cos": torch.randn(n_templ, n_res, 7, 2, device="cuda"),
        "template_alt_torsion_angles_sin_cos": torch.randn(n_templ, n_res, 7, 2, device="cuda"),
        "template_torsion_angles_mask": torch.ones(n_templ, n_res, 7, device="cuda"),
    }
    stacked = {
        k: (
            v.unsqueeze(-1).expand(*v.shape, n_rec).contiguous()
            if v.ndim >= 1
            else v.unsqueeze(-1).expand(n_rec).contiguous()
        )
        for k, v in base.items()
    }

    calls = {"pair_stack": 0}
    orig_tps = model.template_embedder.template_pair_stack.forward

    def _counting_tps(*args, **kwargs):
        calls["pair_stack"] += 1
        return orig_tps(*args, **kwargs)

    model.template_embedder.template_pair_stack.forward = _counting_tps
    model.trunk_graph.enabled = False
    model.structure_graph.enabled = False

    with torch.inference_mode():
        out_cached = model(stacked, recycling_steps=4)
    assert calls["pair_stack"] == 1, f"expected template_pair_stack to run once, ran {calls['pair_stack']} times"

    # Reference without pass-0 caching (temporarily run cycle-by-cycle uncached).
    calls["pair_stack"] = 0
    orig_embed_pair_stack = model.template_embedder.embed_pair_stack
    with torch.inference_mode():
        # Force uncached path by bypassing cache_monomer_templates (enable_grad=False but run via manual iteration loop)
        prevs = [
            torch.zeros(n_res, cfg.input_embedder.c_m, device="cuda", dtype=cfg.trunk.evoformer_stack.torch_dtype),
            torch.zeros(
                n_res, n_res, cfg.input_embedder.c_z, device="cuda", dtype=cfg.trunk.evoformer_stack.torch_dtype
            ),
            torch.zeros(n_res, 37, 3, device="cuda", dtype=cfg.structure_module.torch_dtype),
        ]
        for cyc in range(4):
            b = model.get_current_batch(stacked, cyc)
            so, m1, zp, xp, _ = model.iteration(b, prevs, extra_msa_present=True)
            prevs = [m1, zp, xp]
    assert calls["pair_stack"] == 4
    torch.testing.assert_close(out_cached["final_atom_positions"], so["final_atom_positions"], atol=1e-4, rtol=1e-4)
    assert orig_embed_pair_stack is not None


class _TinySlotLifecycleModel(nn.Module):
    def __init__(self) -> None:
        """Initialize a minimal linear model wrapped in a CUDA-graph region."""
        super().__init__()
        self.lin = nn.Linear(16, 16)
        policy = CUDAGraphOptimizationConfig(
            graph_optimization_mode=GraphOptimizationMode.CUDA_GRAPH_VIA_TORCH,
            num_calls_for_kernel_compilation=1,
            num_calls_for_memory_allocator=1,
            capture_on_first_call=True,
            verify_capture=False,
        )
        self.region = GraphRegion(self, "_body", policy)

    def _body(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.lin(inputs)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Run the wrapped linear layer through the CUDA-graph region.

        Args:
            inputs: Floating-point input tensor of shape ``[batch, 16]``.

        Returns:
            Output tensor of shape ``[batch, 16]``.
        """
        return self.region(inputs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_slot_trackers_registered_as_child_modules_for_lifecycle_hooks() -> None:
    """Slot trackers are child modules so _apply, train/eval, and load_state_dict reach them without changing state_dict."""
    import copy
    import pickle

    model = _TinySlotLifecycleModel().cuda().eval()
    keys_before = set(model.state_dict().keys())

    inputs = torch.randn(2, 16, device="cuda")
    with torch.inference_mode(), graph_stream_slot(1):
        _ = model(inputs)
        _ = model(inputs)

    slot_trackers = [tracker for tracker in model.region.all_trackers() if tracker is not model.region.tracker]
    assert len(slot_trackers) == 1
    slot_tracker = slot_trackers[0]
    assert slot_tracker in set(model.modules())
    assert set(model.state_dict().keys()) == keys_before
    assert len(slot_tracker.graph_state_by_key) > 0

    # train()/eval() propagates to registered slot trackers.
    model.train(True)
    assert slot_tracker.training is True
    model.eval()
    assert slot_tracker.training is False

    # load_state_dict triggers _reset_before_load on slot trackers.
    model.load_state_dict(model.state_dict())
    assert len(slot_tracker.graph_state_by_key) == 0

    # Recapture on slot 1, then verify _apply (e.g. .to()) invalidates captures.
    with torch.inference_mode(), graph_stream_slot(1):
        _ = model(inputs)
        _ = model(inputs)
    assert len(slot_tracker.graph_state_by_key) > 0
    model.to(dtype=torch.float32)
    assert len(slot_tracker.graph_state_by_key) == 0

    # Pickle and deepcopy round-trips rebuild an empty nn.ModuleDict matching the region's training flag.
    for restored in (pickle.loads(pickle.dumps(model)), copy.deepcopy(model)):
        assert isinstance(restored.region._slot_trackers, nn.ModuleDict)
        assert len(restored.region._slot_trackers) == 0
        assert restored.region._slot_trackers.training is False

    # reset() clears registered slot trackers from the child ModuleDict.
    model.region.reset()
    assert len(model.region.all_trackers()) == 0
    assert slot_tracker not in set(model.modules())


def test_concurrent_plan_admission_enforces_combined_vram_budget() -> None:
    from bionemo_ir._torch.memory.budget import GIB

    def _make_plan(idx: int, predicted_gib: float, graph_pool_gib: float = 0.0) -> BatchPlan:
        return BatchPlan(
            items=(
                BatchItemSpec(
                    index=idx,
                    record_id=f"p{idx}",
                    num_tokens=64,
                    num_atoms=64,
                    num_msa=1,
                    num_templates=0,
                    diffusion_samples=1,
                    compatibility_key=("k",),
                    runtime_args={},
                    row={},
                ),
            ),
            target_tokens=64,
            target_atoms=64,
            padding_overhead=0.0,
            predicted_bytes=int(predicted_gib * GIB),
            budget_bytes=int(10 * GIB),
            graph_pool_bytes=int(graph_pool_gib * GIB),
        )

    class _FakeGraphCoordinator:
        def __init__(self, resident_gib: float) -> None:
            self._resident_bytes = int(resident_gib * GIB)

        def estimated_resident_bytes(self) -> int:
            return self._resident_bytes

    cfg = OfflineBatchConfig(concurrent_streams=4, concurrent_max_tokens=512)
    # 10 GiB effective budget (reserve=0), 1 GiB shared weights (counted once), 1 GiB live graph residency.
    # Remaining activation budget for overlapping plans: 10 - 1 - 1 = 8 GiB.
    estimator = MemoryEstimator("openfold2", weights_bytes=int(1 * GIB))
    budget = VRAMBudget(budget_gb=10.0, reserve_gb=0.0, total_vram_bytes=int(16 * GIB))
    executor = SafeBatchExecutor(cfg, estimator, budget, graph_coordinator=_FakeGraphCoordinator(1.0))

    # 1. Four plans each needing 3 GiB activations (predicted=4 GiB = 1 GiB weights + 3 GiB act):
    #    1 + 1 + 2*3 = 8 <= 10 fits k=2, whereas k=3 needs 11 > 10.
    uniform_plans = [_make_plan(idx, predicted_gib=4.0) for idx in range(4)]
    concurrent, serial, k_workers = executor._admit_concurrent_plans(uniform_plans, [0, 1, 2, 3], max_streams=4)
    assert concurrent == [0, 1, 2, 3]
    assert serial == []
    assert k_workers == 2

    # 2. Mixed plans: three small (2 GiB act each) + one large (7 GiB act).
    #    The large plan cannot overlap with even one small plan (1 + 1 + 7 + 2 = 11 > 10) -> demoted to serial,
    #    while the three small plans overlap with k_workers=3 (1 + 1 + 3*2 = 8 <= 10).
    mixed_plans = [
        _make_plan(0, predicted_gib=8.0),
        _make_plan(1, predicted_gib=3.0),
        _make_plan(2, predicted_gib=3.0),
        _make_plan(3, predicted_gib=3.0),
    ]
    concurrent, serial, k_workers = executor._admit_concurrent_plans(mixed_plans, [0, 1, 2, 3], max_streams=4)
    assert concurrent == [1, 2, 3]
    assert serial == [0]
    assert k_workers == 3

    # 3. High graph residency consumes remaining budget so no two plans can overlap -> all serial.
    tight_executor = SafeBatchExecutor(cfg, estimator, budget, graph_coordinator=_FakeGraphCoordinator(5.0))
    tight_plans = [_make_plan(0, predicted_gib=3.5), _make_plan(1, predicted_gib=3.5)]
    # 1 GiB weights + 5 GiB graph + 2 * 2.5 GiB act = 11 GiB > 10 GiB -> cannot overlap.
    concurrent, serial, k_workers = tight_executor._admit_concurrent_plans(tight_plans, [0, 1], max_streams=4)
    assert concurrent == []
    assert serial == [0, 1]
    assert k_workers == 0

    # 4. Without a coordinator, per-plan graph pools are reserved per concurrent slot rather than once.
    #    Each plan: 1 GiB weights + 3 GiB graph pool + 2 GiB act = 6 GiB predicted.
    #    Two overlapping slots need 1 + 2*(2 + 3) = 11 GiB > 10 GiB -> serial.
    no_coord_executor = SafeBatchExecutor(cfg, estimator, budget, graph_coordinator=None)
    per_slot_graph_plans = [
        _make_plan(0, predicted_gib=6.0, graph_pool_gib=3.0),
        _make_plan(1, predicted_gib=6.0, graph_pool_gib=3.0),
    ]
    concurrent, serial, k_workers = no_coord_executor._admit_concurrent_plans(
        per_slot_graph_plans, [0, 1], max_streams=4
    )
    assert concurrent == []
    assert serial == [0, 1]
    assert k_workers == 0

    # 5. Pools already reported by the coordinator are counted once, while extra per-plan graph pool
    #    beyond coordinator residency is reserved per concurrent slot.
    coord_2g_executor = SafeBatchExecutor(cfg, estimator, budget, graph_coordinator=_FakeGraphCoordinator(2.0))
    # Plans carrying coordinator's 2 GiB snapshot: 1 weights + 2 live_graph + 2*3 act = 9 <= 10 -> k=2.
    snapshot_plans = [
        _make_plan(0, predicted_gib=6.0, graph_pool_gib=2.0),
        _make_plan(1, predicted_gib=6.0, graph_pool_gib=2.0),
    ]
    concurrent, serial, k_workers = coord_2g_executor._admit_concurrent_plans(snapshot_plans, [0, 1], max_streams=4)
    assert concurrent == [0, 1]
    assert serial == []
    assert k_workers == 2

    # Plans needing 2 GiB extra graph pool above coordinator's 2 GiB: 1 + 2 + 2*(3 + 2) = 13 > 10 -> serial.
    extra_graph_plans = [
        _make_plan(0, predicted_gib=8.0, graph_pool_gib=4.0),
        _make_plan(1, predicted_gib=8.0, graph_pool_gib=4.0),
    ]
    concurrent, serial, k_workers = coord_2g_executor._admit_concurrent_plans(extra_graph_plans, [0, 1], max_streams=4)
    assert concurrent == []
    assert serial == [0, 1]
    assert k_workers == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for concurrent BatchItemError test")
def test_concurrent_execute_plans_handles_batch_item_error_like_serial() -> None:
    """Verify concurrent ``BatchItemError`` handling matches serial execution in continue and fail-fast modes.

    In continue mode (``should_continue_on_error=True``), healthy sibling items succeed while the
    failing item records its formatted error, traceback, and failed-request count; in fail-fast mode
    (``should_continue_on_error=False``), the underlying exception is raised.
    """
    from bionemo_ir.experimental.workflows.batching.contracts import BatchItemError

    # Ensure CUDA is initialized so execute_plans enters the concurrent path.
    _ = torch.zeros(1, device="cuda")

    def _make_item(idx: int, record_id: str) -> BatchItemSpec:
        return BatchItemSpec(
            index=idx,
            record_id=record_id,
            num_tokens=32,
            num_atoms=32,
            num_msa=1,
            num_templates=0,
            diffusion_samples=1,
            compatibility_key=("k",),
            runtime_args={},
            row={},
        )

    plans = [
        BatchPlan(
            items=(_make_item(0, "ok_0"), _make_item(1, "bad_1")),
            target_tokens=32,
            target_atoms=32,
            padding_overhead=0.0,
            predicted_bytes=1 << 20,
            budget_bytes=1 << 30,
        ),
        BatchPlan(
            items=(_make_item(2, "ok_2"), _make_item(3, "ok_3")),
            target_tokens=32,
            target_atoms=32,
            padding_overhead=0.0,
            predicted_bytes=1 << 20,
            budget_bytes=1 << 30,
        ),
    ]

    def _run(items: Sequence[BatchItemSpec], _plan: BatchPlan) -> list[dict[str, str] | BatchItemError]:
        out: list[dict[str, str] | BatchItemError] = []
        for item in items:
            if item.record_id == "bad_1":
                out.append(BatchItemError(error=ValueError("corrupt item"), traceback="tb: bad_1"))
            else:
                out.append({"id": item.record_id})
        return out

    cfg = OfflineBatchConfig(concurrent_streams=2, concurrent_max_tokens=512)
    continue_executor = SafeBatchExecutor(cfg, MemoryEstimator("openfold2"), VRAMBudget(budget_gb=16.0))
    all_outcomes = continue_executor.execute_plans(plans, _run, should_continue_on_error=True)

    assert len(all_outcomes) == 2
    assert all_outcomes[0][0].error is None and all_outcomes[0][0].output == {"id": "ok_0"}
    assert all_outcomes[0][1].output is None
    assert all_outcomes[0][1].error == "ValueError: corrupt item"
    assert all_outcomes[0][1].traceback == "tb: bad_1"
    assert [outcome.output for outcome in all_outcomes[1]] == [{"id": "ok_2"}, {"id": "ok_3"}]
    assert continue_executor.metrics.requests_completed == 3
    assert continue_executor.metrics.requests_failed == 1

    fail_fast_executor = SafeBatchExecutor(cfg, MemoryEstimator("openfold2"), VRAMBudget(budget_gb=16.0))
    with pytest.raises(ValueError, match="corrupt item"):
        fail_fast_executor.execute_plans(plans, _run, should_continue_on_error=False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for concurrent prepare_for_batch test")
def test_concurrent_execute_plans_runs_prepare_for_batch_once_before_workers() -> None:
    from bionemo_ir._torch.memory.budget import GIB

    _ = torch.zeros(1, device="cuda")

    events: list[str] = []
    prepare_calls: list[dict[str, object]] = []

    class _SpyCoordinator:
        coordinator_evictions = 2
        allocator_reclaims = 1

        def estimated_resident_bytes(self) -> int:
            return int(1 * GIB)

        def prepare_for_batch(
            self,
            *,
            num_tokens: int,
            predicted_activation_bytes: int,
            vram_budget_bytes: int,
            device: object = None,
        ) -> int:
            events.append("prepare")
            prepare_calls.append(
                {
                    "num_tokens": num_tokens,
                    "predicted_activation_bytes": predicted_activation_bytes,
                    "vram_budget_bytes": vram_budget_bytes,
                    "device": device,
                }
            )
            return 0

    def _make_plan(idx: int, tokens: int, predicted_gib: float) -> BatchPlan:
        return BatchPlan(
            items=(
                BatchItemSpec(
                    index=idx,
                    record_id=f"p{idx}",
                    num_tokens=tokens,
                    num_atoms=tokens,
                    num_msa=1,
                    num_templates=0,
                    diffusion_samples=1,
                    compatibility_key=("k",),
                    runtime_args={},
                    row={},
                ),
            ),
            target_tokens=tokens,
            target_atoms=tokens,
            padding_overhead=0.0,
            predicted_bytes=int(predicted_gib * GIB),
            budget_bytes=int(10 * GIB),
            graph_pool_bytes=int(1 * GIB),
        )

    # 10 GiB budget, 1 GiB weights, 1 GiB live graph.
    # Plans have act bytes: 3 GiB (tokens=128), 2 GiB (tokens=256), 1 GiB (tokens=64).
    # All 3 admit at k_workers=3 (1 + 1 + 3 + 2 + 1 = 8 <= 10).
    plans = [
        _make_plan(0, tokens=128, predicted_gib=5.0),
        _make_plan(1, tokens=256, predicted_gib=4.0),
        _make_plan(2, tokens=64, predicted_gib=3.0),
    ]
    cfg = OfflineBatchConfig(concurrent_streams=4, concurrent_max_tokens=512)
    estimator = MemoryEstimator("openfold2", weights_bytes=int(1 * GIB))
    budget = VRAMBudget(budget_gb=10.0, reserve_gb=0.0, total_vram_bytes=int(16 * GIB))
    executor = SafeBatchExecutor(cfg, estimator, budget, graph_coordinator=_SpyCoordinator())

    def _run(items, _plan):
        events.append(f"run:{items[0].record_id}")
        return [{"id": items[0].record_id}]

    outcomes = executor.execute_plans(plans, _run)
    assert len(outcomes) == 3
    assert len(prepare_calls) == 1
    assert events[0] == "prepare"
    assert prepare_calls[0]["num_tokens"] == 256
    assert prepare_calls[0]["predicted_activation_bytes"] == int((3 + 2 + 1) * GIB)
    assert prepare_calls[0]["vram_budget_bytes"] == budget.effective_budget_bytes
    assert executor.metrics.graph_evictions == 2
    assert executor.metrics.allocator_reclaims == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for concurrent OOM event accounting test")
def test_concurrent_oom_retries_increment_oom_events_per_failed_plan() -> None:
    _ = torch.zeros(1, device="cuda")

    def _make_plan(idx: int, record_id: str) -> BatchPlan:
        return BatchPlan(
            items=(
                BatchItemSpec(
                    index=idx,
                    record_id=record_id,
                    num_tokens=32,
                    num_atoms=32,
                    num_msa=1,
                    num_templates=0,
                    diffusion_samples=1,
                    compatibility_key=("k",),
                    runtime_args={},
                    row={},
                ),
            ),
            target_tokens=32,
            target_atoms=32,
            padding_overhead=0.0,
            predicted_bytes=1 << 20,
            budget_bytes=1 << 30,
        )

    plans = [_make_plan(0, "oom_a"), _make_plan(1, "oom_b"), _make_plan(2, "ok_c")]
    attempts: dict[str, int] = {}

    def _run(items, _plan):
        rid = items[0].record_id
        attempts[rid] = attempts.get(rid, 0) + 1
        if rid.startswith("oom_") and attempts[rid] == 1:
            raise RuntimeError("CUDA out of memory")
        return [{"id": rid}]

    cfg = OfflineBatchConfig(concurrent_streams=3, concurrent_max_tokens=512)
    estimator = MemoryEstimator("openfold2", safety_margin=1.18)
    executor = SafeBatchExecutor(cfg, estimator, VRAMBudget(budget_gb=16.0))
    outcomes = executor.execute_plans(plans, _run, should_continue_on_error=True)

    assert [plan_outcomes[0].output for plan_outcomes in outcomes] == [{"id": "oom_a"}, {"id": "oom_b"}, {"id": "ok_c"}]
    assert executor.metrics.oom_events == 2
    assert estimator.safety_margin == pytest.approx(round(1.18 * 1.20, 4))
