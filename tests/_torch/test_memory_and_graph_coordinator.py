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
"""Unit tests for scoped dynamic chunking, VRAM budgeting, and GraphCacheCoordinator."""

from __future__ import annotations

from collections import Counter

import pytest
import torch
import torch.nn as nn

from bionemo_ir._torch.graph_optimization import GraphCacheCoordinator, GraphRegion
from bionemo_ir._torch.graph_optimization.cuda_graph.runtime import CUDAGraphState
from bionemo_ir._torch.graph_optimization.graph_policy import trunk_graph_config
from bionemo_ir._torch.memory import MemoryEstimator, RequestMemoryFeatures, VRAMBudget, profile_for_model
from bionemo_ir._torch.utils.auto_chunk import (
    CHUNK_REGISTRY,
    OUTER_PRODUCT_MEAN,
    PAIR_TRANSITION,
    ChunkPolicy,
    chunk_scope,
    select_chunk_overrides,
)

GIB = 1 << 30


def test_chunk_scope_overrides_nests_and_restores() -> None:
    orig_pair = CHUNK_REGISTRY.get(PAIR_TRANSITION)
    orig_opm = CHUNK_REGISTRY.get(OUTER_PRODUCT_MEAN)
    assert orig_pair is not None and orig_opm is not None

    with chunk_scope(chunk_size=128, min_size=0):
        assert CHUNK_REGISTRY.get(PAIR_TRANSITION).chunk_size == 128
        assert CHUNK_REGISTRY.get(OUTER_PRODUCT_MEAN).chunk_size == 32
        with chunk_scope({PAIR_TRANSITION: ChunkPolicy(chunk_size=64, min_size=0)}):
            assert CHUNK_REGISTRY.get(PAIR_TRANSITION).chunk_size == 64
        assert CHUNK_REGISTRY.get(PAIR_TRANSITION).chunk_size == 128

    assert CHUNK_REGISTRY.get(PAIR_TRANSITION) == orig_pair
    assert CHUNK_REGISTRY.get(OUTER_PRODUCT_MEAN) == orig_opm


def test_select_chunk_overrides_scales_with_pressure() -> None:
    assert select_chunk_overrides(predicted_bytes=20 * GIB, budget_bytes=60 * GIB, num_tokens=512) is None
    mid = select_chunk_overrides(predicted_bytes=50 * GIB, budget_bytes=60 * GIB, num_tokens=1024)
    assert mid is not None and mid[PAIR_TRANSITION].chunk_size == 256
    high = select_chunk_overrides(predicted_bytes=58 * GIB, budget_bytes=60 * GIB, num_tokens=1024)
    assert high is not None and high[PAIR_TRANSITION].chunk_size == 64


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
def test_memory_estimator_calibrated(model: str, num_tokens: int, observed_gb: float) -> None:
    est = MemoryEstimator(model, safety_margin=1.18)
    pred_gb = est.estimate_total_bytes(RequestMemoryFeatures(model_name=model, num_tokens=num_tokens)) / GIB
    assert observed_gb * 0.90 <= pred_gb <= observed_gb * 1.65


def test_vram_budget_admission_and_oom_bump() -> None:
    budget = VRAMBudget(budget_fraction=0.85, reserve_gb=2.0, total_vram_bytes=80 * GIB)
    est = MemoryEstimator("boltz-2", safety_margin=1.15)
    assert budget.can_admit(
        est.estimate_total_bytes(RequestMemoryFeatures("boltz-2", num_tokens=384, batch_size=4))
    ).admitted
    assert not budget.can_admit(
        est.estimate_total_bytes(RequestMemoryFeatures("protenix-v2", num_tokens=2048, batch_size=4))
    ).admitted
    assert est.record_oom() > 1.15
    assert profile_for_model("opendde-v2").model_family == "opendde"
    assert profile_for_model("custom-new-model").model_family == "default"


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


class _DummyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.r1 = GraphRegion(self, "_step", trunk_graph_config())
        self.r2 = GraphRegion(self, "_step", trunk_graph_config())

    def _step(self, x: torch.Tensor) -> torch.Tensor:
        return x


def _state(nbytes: int) -> CUDAGraphState:
    st = CUDAGraphState()
    st.working_set_bytes = nbytes // 2
    st.warmup_peak_activation_bytes = nbytes - st.working_set_bytes
    return st


def test_graph_cache_coordinator_budget_and_oor() -> None:
    model = _DummyModel()
    model.r1.tracker = _FakeTracker({"k_new": _state(2 * GIB), "k_old": _state(3 * GIB)})
    model.r2.tracker = _FakeTracker({"m_old": _state(4 * GIB)})
    coord = GraphCacheCoordinator(model, budget_bytes=5 * GIB)
    assert coord.enforce_budget() == 1
    assert coord.estimated_resident_bytes() == 5 * GIB
    assert coord.evict_out_of_range(num_tokens=1536) == 2
    assert coord.cached_graph_count() == 0


def test_shared_graph_pool_accounting_and_lifecycle() -> None:
    from bionemo_ir._torch.graph_optimization.config import CUDAGraphOptimizationConfig
    from bionemo_ir._torch.graph_optimization.cuda_graph.runtime import CUDAGraphOptimizationTracker, SharedGraphPool

    pool = SharedGraphPool()
    t1 = CUDAGraphOptimizationTracker(CUDAGraphOptimizationConfig(), nn.ReLU())
    t2 = CUDAGraphOptimizationTracker(CUDAGraphOptimizationConfig(), nn.ReLU())
    t1.set_shared_graph_pool(pool)
    t2.set_shared_graph_pool(pool)

    # Two regions sharing one pool count working_set_bytes summed + max(activation_peak) once.
    s1 = CUDAGraphState()
    s1.working_set_bytes = 1 * GIB
    s1.warmup_peak_activation_bytes = 4 * GIB
    s2 = CUDAGraphState()
    s2.working_set_bytes = 1 * GIB
    s2.warmup_peak_activation_bytes = 6 * GIB
    t1.graph_state_by_key["a"] = s1
    t2.graph_state_by_key["b"] = s2

    model = _DummyModel()
    model.r1.tracker = t1
    model.r2.tracker = t2
    coord = GraphCacheCoordinator(model, budget_bytes=20 * GIB)
    assert coord.estimated_resident_bytes() == (1 + 1 + 6) * GIB

    # With no live CUDAGraph objects, has_live_graphs is False so acquire() refreshes safely.
    assert pool.has_live_graphs() is False
    if torch.cuda.is_available():
        h1 = pool.acquire()
        h2 = pool.acquire()
        assert h1 is not None and h2 is not None and h1 != h2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Shared CUDA graph pool capture requires CUDA")
def test_shared_graph_pool_reuses_handle_across_shapes_and_renews_after_full_eviction() -> None:
    from bionemo_ir._torch.graph_optimization.config import CUDAGraphOptimizationConfig
    from bionemo_ir._torch.graph_optimization.cuda_graph.runtime import CUDAGraphOptimizationTracker

    cfg = CUDAGraphOptimizationConfig(
        capture_on_first_call=True,
        num_calls_for_kernel_compilation=1,
        num_calls_for_memory_allocator=1,
        num_graphs_max_for_this_module=4,
    )
    mod = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 32)).cuda().eval()
    tracker = CUDAGraphOptimizationTracker(cfg, mod).eval()
    x1 = torch.randn(4, 32, device="cuda")
    x2 = torch.randn(8, 32, device="cuda")

    with torch.inference_mode():
        y1 = tracker(x1)
        h_first = tracker._shared_graph_pool._handle
        y2 = tracker(x2)
        h_second = tracker._shared_graph_pool._handle
        assert h_first is not None and h_second == h_first
        torch.testing.assert_close(y1, mod(x1), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(y2, mod(x2), atol=1e-5, rtol=1e-5)

        # Full eviction releases the old pool; next capture must mint a fresh handle without crashing.
        tracker._evict_all_keys()
        y3 = tracker(x1)
        assert tracker._shared_graph_pool._handle is not None
        assert tracker._shared_graph_pool._handle != h_first
        torch.testing.assert_close(y3, mod(x1), atol=1e-5, rtol=1e-5)


def test_release_unused_graphs_evicts_bloated_stale_shape_and_preserves_same_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from bionemo_ir._torch.graph_optimization.config import (
        CUDAGraphOptimizationConfig,
        InputAcceptanceDimSpec,
        InputRoutingConfig,
        NamedDimTies,
    )
    from bionemo_ir._torch.graph_optimization.graph_policy import _release_unused_graphs

    routing = InputRoutingConfig(
        named_dim_ties=[NamedDimTies(name="num_tokens", input_dims=(("s", (-2,)),))],
        input_acceptance_dims=[InputAcceptanceDimSpec(name="num_tokens", dim_len_max=1024)],
    )
    policy = CUDAGraphOptimizationConfig(input_routing_config=routing, num_graphs_max_for_this_module=2)

    st = _state(3 * GIB)
    st.cached_input_tensor_shapes_host = {"s_shape": (1, 768, 384)}
    model = _DummyModel()
    model.r1.policy = policy
    model.r1.tracker = _FakeTracker({"k768": st})

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *_a, **_k: 10 * GIB)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *_a, **_k: 2 * GIB)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    # Same-shape hit (raw 766 -> padded 768): must NOT evict.
    _release_unused_graphs((model.r1,), num_tokens=766)
    assert "k768" in model.r1.tracker.graph_state_by_key

    # Different shape (856 -> 856/856) with 8 GiB unused reserved: MUST evict stale 768 graph.
    _release_unused_graphs((model.r1,), num_tokens=856)
    assert len(model.r1.tracker.graph_state_by_key) == 0
