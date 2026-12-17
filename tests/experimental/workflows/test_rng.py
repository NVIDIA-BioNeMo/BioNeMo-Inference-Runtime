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
"""The RNG plan: compat mode keeps the documented draw order, keyed mode makes results depend on keys only."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from bionemo_ir._torch.sampling.contracts import SamplingContext
from bionemo_ir.experimental.workflows import (
    BestOfN,
    CandidateSet,
    Engine,
    RngPlan,
    SinglePass,
    Task,
    TopKSelector,
    derive_seed,
)
from tests.experimental.workflows.toy_engines import ToyEuclideanEngine, ToyManifoldEngine, ToyPhaseSpaceEngine

REFERENCE_SEEDS = (6550028945402703729, 4034331174195152257, 8110840166485936661)

ENGINES = [
    pytest.param(ToyEuclideanEngine, id="euclidean"),
    pytest.param(ToyManifoldEngine, id="manifold"),
    pytest.param(ToyPhaseSpaceEngine, id="phase_space"),
]


def _same(first: CandidateSet, second: CandidateSet) -> bool:
    """Whether two results hold the same candidate payloads, in order. Toy payloads are tensors."""
    a, b = list(first.candidates), list(second.candidates)
    return len(a) == len(b) and all(torch.equal(x.payload, y.payload) for x, y in zip(a, b, strict=True))


def _compat(seed: int) -> RngPlan:
    return RngPlan.compat(SamplingContext.create(torch.device("cpu"), seed=seed))


def test_derived_seeds_are_pinned_and_key_sensitive() -> None:
    # Pinned so that a change of hash or encoding, which would silently change every keyed run, fails here.
    assert derive_seed(0, ("t", 0)) == 3399842772978105836
    assert derive_seed(0, ("t", 0)) != derive_seed(0, ("t", 1)) != derive_seed(1, ("t", 0))
    assert derive_seed(0, ("a/0", 1)) != derive_seed(0, ("a", 0, 1))
    assert derive_seed(0, ("t", "0")) != derive_seed(0, ("t", 0))
    assert 0 <= derive_seed(2**62, ("x" * 100, 10**9)) < 2**63


def test_a_plan_is_compat_with_a_shared_context_or_keyed_without_one() -> None:
    ctx = SamplingContext.create(torch.device("cpu"), seed=3)
    assert RngPlan.compat(ctx).context("anything") is ctx
    assert RngPlan.keyed(3).shared is None
    with pytest.raises(ValueError, match="mode must be 'compat', 'keyed' or 'rfd4'"):
        RngPlan("bogus", 3)
    with pytest.raises(ValueError, match="compat mode needs a shared context"):
        RngPlan("compat", 3)
    with pytest.raises(ValueError, match="keyed mode takes none"):
        RngPlan("keyed", 3, shared=ctx)


def test_a_keyed_context_replays_and_keys_differ() -> None:
    plan = RngPlan.keyed(11)
    first = torch.randn(4, generator=plan.context("t", 0).generator)
    again = torch.randn(4, generator=plan.context("t", 0).generator)
    other = torch.randn(4, generator=plan.context("t", 1).generator)
    assert torch.equal(first, again) and not torch.equal(first, other)


@pytest.mark.parametrize("make_engine", ENGINES)
def test_keyed_results_do_not_depend_on_task_order_or_batching(make_engine: Callable[[], Engine]) -> None:
    program = BestOfN(n=3, metric="score", selector=TopKSelector(3))
    t0, t1 = Task("t0", {"members": 1}), Task("t1", {"members": 1})

    together = program.run([t0, t1], make_engine(), {}, RngPlan.keyed(5))
    swapped = program.run([t1, t0], make_engine(), {}, RngPlan.keyed(5))
    alone = program.run([t0], make_engine(), {}, RngPlan.keyed(5))

    assert _same(together[0], swapped[1]) and _same(together[1], swapped[0])
    assert _same(together[0], alone[0])
    # Compat mode shares one stream, so the same swap changes what t0 gets.
    compat = program.run([t0, t1], make_engine(), {}, _compat(5))
    compat_swapped = program.run([t1, t0], make_engine(), {}, _compat(5))
    assert not _same(compat[0], compat_swapped[1])


@pytest.mark.parametrize("make_engine", ENGINES)
def test_keyed_single_pass_replays_the_first_best_of_n_member(make_engine: Callable[[], Engine]) -> None:
    task = Task("t", {"members": 1})
    [single] = SinglePass().run([task], make_engine(), {}, RngPlan.keyed(9))
    [members] = BestOfN(n=3, metric="score", selector=TopKSelector(3)).run([task], make_engine(), {}, RngPlan.keyed(9))
    first = next(c for c in members.candidates if c.provenance["member"] == 0)
    assert _same(single, CandidateSet("t", [first]))


@pytest.mark.parametrize("make_engine", ENGINES)
def test_compat_draws_follow_the_documented_order(make_engine: Callable[[], Engine]) -> None:
    """BestOfN's member m draws exactly what a single pass over the m-th of N equal tasks draws."""
    tasks = [Task(f"t{m}", {"members": 1}) for m in range(3)]
    singles = SinglePass().run(tasks, make_engine(), {}, _compat(4))
    [members] = BestOfN(n=3, metric="score", selector=TopKSelector(3)).run(
        [Task("t", {"members": 1})], make_engine(), {}, _compat(4)
    )
    by_member = {c.provenance["member"]: c for c in members.candidates}
    for m, single in enumerate(singles):
        assert _same(single, CandidateSet("t", [by_member[m]]))


def test_keyed_draws_have_the_same_distribution_as_compat_draws() -> None:
    """Two-sample Kolmogorov-Smirnov on 4,000 standard-normal draws per mode (deterministic seeds)."""
    count = 4000
    keyed_plan = RngPlan.keyed(21)
    keyed = torch.stack([torch.randn(1, generator=keyed_plan.context("t", m).generator)[0] for m in range(count)])
    compat = torch.randn(count, generator=SamplingContext.create(torch.device("cpu"), seed=21).generator)

    grid = torch.sort(torch.cat([keyed, compat])).values
    cdf_keyed = torch.searchsorted(torch.sort(keyed).values, grid, right=True) / count
    cdf_compat = torch.searchsorted(torch.sort(compat).values, grid, right=True) / count
    statistic = float((cdf_keyed - cdf_compat).abs().max())
    # Critical value at alpha = 0.001 for two samples of 4,000: 1.95 * sqrt(2 / 4000) = 0.0436.
    assert statistic < 0.0436, statistic


# The rfd4 mode: the search streams of the RFD4 service ----------------------------------------------------------------


def test_rfd4_search_seeds_equal_the_ones_the_service_pins() -> None:
    from bionemo_ir.experimental.workflows.rng import derive_search_seed

    # Reference values from the service's pinned search code.
    assert derive_search_seed(11, 0, 1) == REFERENCE_SEEDS[0]
    assert derive_search_seed(11, 1, 2, 1, 40) == REFERENCE_SEEDS[1]
    assert derive_search_seed(12345678901234, 2, 0, 1, 60) == REFERENCE_SEEDS[2]


def _seed(plan: RngPlan, *key: str | int) -> int:
    return plan.context(*key).seed


def test_rfd4_names_a_search_stream_by_rank_branch_and_step() -> None:
    from bionemo_ir.experimental.workflows.rng import derive_search_seed

    plan = RngPlan.for_seed(11, "rfd4", steps=(0, 40, 60))

    assert _seed(plan, "t", "init", 1) == derive_search_seed(11, 0, 1)
    assert _seed(plan, "t", 1, 2, 1) == derive_search_seed(11, 1, 2, 1, 40)
    assert _seed(plan, "t", 0, 2, 1) == derive_search_seed(11, 1, 2, 1, 0)
    assert _seed(plan, "t", 0, 2, 1, "lookahead") == derive_search_seed(11, 2, 2, 1, 40)
    assert _seed(plan, "t", 1, 0, 0, "lookahead") == derive_search_seed(11, 2, 0, 0, 60)


def test_rfd4_gives_the_branches_of_a_parent_and_its_rollout_different_streams() -> None:
    plan = RngPlan.for_seed(11, "rfd4", steps=(0, 40, 60))

    seeds = {_seed(plan, "t", 0, 0, 0), _seed(plan, "t", 0, 0, 1), _seed(plan, "t", 0, 0, 0, "lookahead")}

    assert len(seeds) == 3
    # compat hands the same stream to all of them.
    compat = RngPlan.for_seed(11, "compat")
    assert compat.context("t", 0, 0, 0) is compat.context("t", 0, 0, 1)


def test_rfd4_draws_a_single_pass_from_the_root_seed() -> None:
    plan = RngPlan.for_seed(11, "rfd4")

    assert _seed(plan, "t", 0) == 11


def test_steps_belong_to_the_rfd4_mode() -> None:
    with pytest.raises(ValueError, match="rfd4"):
        RngPlan("keyed", 1, torch.device("cpu"), None, (), (0, 40))
    for mode in ("keyed", "compat"):
        with pytest.raises(ValueError, match="rfd4"):
            RngPlan.for_seed(1, mode, steps=(0, 40))
