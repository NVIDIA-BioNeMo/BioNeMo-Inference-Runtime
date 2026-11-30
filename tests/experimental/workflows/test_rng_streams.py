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

"""A context owns named random streams, and code that draws from the process-global generators can run on them."""

from __future__ import annotations

import random
import threading
from typing import Any

import numpy as np
import pytest
import torch

from bionemo_ir._torch.sampling.contracts import SamplingContext
from bionemo_ir.experimental.workflows import (
    NULL_CONTEXT,
    NULL_PLAN,
    BestOfN,
    RngPlan,
    SinglePass,
    build_workflow,
    context_streams,
    global_streams,
)
from bionemo_ir.experimental.workflows.adapter import ProcessorAdapter
from tests.common.test_utils.seeding import seed_everything
from tests.experimental.workflows.toy_adapter import ToyRowsAdapter, toy_config


def _draw() -> tuple[float, float, float]:
    """One draw from each process-global CPU stream."""
    return random.random(), float(np.random.rand()), float(torch.rand(1))


def _context(seed: int = 7, device: str = "cpu") -> Any:
    return RngPlan.keyed(seed, device).context("task", 0)


def test_a_context_has_one_set_of_streams() -> None:
    ctx = _context()
    assert context_streams(ctx) is context_streams(ctx)
    assert context_streams(ctx) is not context_streams(_context(8))


def test_a_context_that_cannot_hold_streams_is_refused() -> None:
    class _Slotted:
        __slots__ = ("generator", "seed")

        def __init__(self) -> None:
            self.generator, self.seed = torch.Generator(), 1

    with pytest.raises(TypeError, match="cannot hold streams"):
        context_streams(_Slotted())


def test_the_streams_are_seeded_the_way_seed_everything_seeds_the_globals() -> None:
    ctx = _context(11)
    streams = context_streams(ctx)
    seed_everything(ctx.seed)
    expected = _draw()
    assert (
        streams.python().random(),
        float(streams.numpy().rand()),
        float(torch.rand(1, generator=streams.torch())),
    ) == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_context_on_cuda_is_one_stream_however_the_device_is_spelled() -> None:
    ctx = _context(13, "cuda")
    streams = context_streams(ctx)
    assert streams.torch("cuda:0") is ctx.generator and streams.torch("cuda") is ctx.generator
    assert streams.torch() is ctx.generator

    def blocks(spellings: tuple[str, str]) -> list[torch.Tensor]:
        context = _context(13, "cuda")
        draws = []
        for spelling in spellings:
            with global_streams(context, spelling):
                draws.append(torch.randn(3, device="cuda"))
        return draws

    plain, mixed = blocks(("cuda", "cuda")), blocks(("cuda:0", "cuda"))
    assert not torch.equal(plain[0], plain[1]), "the second block continues the stream"
    assert all(torch.equal(a, b) for a, b in zip(plain, mixed, strict=True)), (
        "a spelling must not start a second stream"
    )


def test_cpu_is_one_stream_however_the_device_is_spelled() -> None:
    ctx = _context(13, "cpu")
    streams = context_streams(ctx)
    assert streams.torch("cpu:0") is ctx.generator and streams.torch("cpu") is ctx.generator


def test_the_null_context_owns_no_streams() -> None:
    with pytest.raises(ValueError, match="draws nothing"):
        context_streams(NULL_CONTEXT)
    with pytest.raises(ValueError, match="draws nothing"):
        context_streams(NULL_PLAN.context("task", 0))
    with global_streams(NULL_CONTEXT) as streams:
        assert streams is None


def test_the_numpy_stream_takes_the_seed_modulo_what_numpy_accepts() -> None:
    ctx = SamplingContext.create(torch.device("cpu"), seed=2**40 + 5)
    assert context_streams(ctx).numpy().randint(1 << 30) == np.random.RandomState(5).randint(1 << 30)


def test_a_bridged_block_draws_on_the_context_and_restores_the_process() -> None:
    ctx = _context(11)
    seed_everything(99)
    untouched = _draw()
    seed_everything(99)
    with global_streams(ctx):
        inside = _draw()
    assert _draw() == untouched, "the process continues where it was"
    seed_everything(ctx.seed)
    assert inside == _draw(), "inside, the globals were the context's streams"


def test_a_second_block_on_the_same_context_continues_the_streams() -> None:
    ctx = _context(5)
    with global_streams(ctx):
        first = _draw()
    with global_streams(ctx):
        second = _draw()
    seed_everything(ctx.seed)
    assert (first, second) == (_draw(), _draw())


def test_a_block_inside_a_block_of_the_same_context_continues_the_outer_streams() -> None:
    reference = _context(5)
    with global_streams(reference):
        expected = [_draw() for _ in range(4)]
    nested = _context(5)
    with global_streams(nested):
        first = _draw()
        with global_streams(nested):
            second = _draw()
        third = _draw()
    with global_streams(nested):
        fourth = _draw()
    assert [first, second, third, fourth] == expected, "the inner block does not replay the outer block's draws"


def test_blocks_on_two_contexts_restore_the_process_in_order() -> None:
    seed_everything(3)
    before = _draw()
    seed_everything(3)
    with global_streams(_context(5)), global_streams(_context(6)):
        _draw()
    assert _draw() == before


def test_reentering_an_outer_context_inside_another_switches_back_and_continues_it() -> None:
    ref_a, ref_b = _context(5), _context(6)
    with global_streams(ref_a):
        want_a = [_draw() for _ in range(3)]
    with global_streams(ref_b):
        want_b = [_draw() for _ in range(2)]

    seed_everything(99)
    untouched = _draw()
    seed_everything(99)

    ctx_a, ctx_b = _context(5), _context(6)
    with global_streams(ctx_a):
        a0 = _draw()
        with global_streams(ctx_b):
            b0 = _draw()
            with global_streams(ctx_a):
                a1 = _draw()
            b1 = _draw()
        a2 = _draw()
    assert [a0, a1, a2] == want_a, "re-entering A draws from A, and leaving B resumes A after the inner draw"
    assert [b0, b1] == want_b
    assert _draw() == untouched, "the process is restored after all nested blocks exit"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_widening_a_nested_block_from_cpu_to_cuda_bridges_the_cuda_stream() -> None:
    ctx = _context(17, "cpu")
    torch.cuda.manual_seed_all(5)
    before = torch.cuda.get_rng_state().clone()
    with global_streams(ctx, "cpu"):
        with global_streams(ctx, "cuda:0"):
            bridged = torch.randn(4, device="cuda:0")
    assert torch.equal(torch.cuda.get_rng_state(), before), "the process CUDA generator is restored"
    torch.cuda.manual_seed_all(ctx.seed)
    assert torch.equal(bridged, torch.randn(4, device="cuda:0"))


def test_the_process_is_restored_when_the_block_raises() -> None:
    ctx = _context()
    seed_everything(3)
    expected = _draw()
    seed_everything(3)
    with pytest.raises(RuntimeError), global_streams(ctx):
        _draw()
        raise RuntimeError("the engine diverged")
    assert _draw() == expected


def test_the_null_context_leaves_the_process_alone() -> None:
    seed_everything(4)
    expected = _draw()
    seed_everything(4)
    with global_streams(NULL_CONTEXT) as streams:
        assert streams is None
        inside = _draw()
    assert inside == expected, "the engine keeps the randomness its input carries"


def test_a_keyed_plan_replays_whatever_the_process_seed_is() -> None:
    def engine_call(process_seed: int) -> tuple[float, float, float]:
        seed_everything(process_seed)
        with global_streams(RngPlan.keyed(21).context("task", 3)):
            return _draw()

    assert engine_call(1) == engine_call(2), "with the bridge the plan decides every draw"
    seed_everything(1)
    unbridged_a = _draw()
    seed_everything(2)
    assert unbridged_a != _draw(), "without it the process seed decides"


def test_blocks_on_different_threads_do_not_interleave() -> None:
    contexts = [_context(seed) for seed in (1, 2, 3, 4)]
    expected = []
    for ctx in contexts:
        seed_everything(ctx.seed)
        expected.append([_draw() for _ in range(50)])
    fresh = [_context(seed) for seed in (1, 2, 3, 4)]
    results: dict[int, list[tuple[float, float, float]]] = {}

    def work(index: int) -> None:
        with global_streams(fresh[index]):
            results[index] = [_draw() for _ in range(50)]

    threads = [threading.Thread(target=work, args=(index,)) for index in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert [results[index] for index in range(4)] == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_the_device_default_generator_is_bridged_too() -> None:
    ctx = _context(13, "cuda")
    torch.manual_seed(5)
    torch.cuda.manual_seed_all(5)
    before = torch.cuda.get_rng_state().clone()
    with global_streams(ctx):
        bridged = torch.randn(4, device="cuda")
    assert torch.equal(torch.cuda.get_rng_state(), before), "the process generator is restored"
    torch.manual_seed(ctx.seed)
    torch.cuda.manual_seed_all(ctx.seed)
    assert torch.equal(bridged, torch.randn(4, device="cuda"))


def test_a_plan_for_a_seed_is_keyed_or_compat() -> None:
    keyed = RngPlan.for_seed(3)
    assert keyed.mode == "keyed" and keyed.seed == 3
    assert keyed.context("a", 0).seed != keyed.context("a", 1).seed
    shared = RngPlan.for_seed(3, mode="compat")
    assert shared.mode == "compat" and shared.context("a", 0) is shared.context("b", 9)
    assert shared.context("a").seed == 3
    assert RngPlan.for_seed(3, device="cpu").device == torch.device("cpu")


# The base adapter's plan: what a row's seed means ---------------------------------------------------------


@pytest.fixture
def adapter(toy_adapter: type[ToyRowsAdapter]) -> ProcessorAdapter:
    return toy_adapter()


def test_a_row_without_a_seed_is_seeded_once_and_a_plan_without_one_is_rooted_at_a_fresh_seed(
    adapter: ProcessorAdapter,
) -> None:
    row: dict[str, object] = {}
    seed = adapter.request_seed(row)
    assert row["random_seed"] == seed and adapter.request_seed(row) == seed, "drawn once, then read back"
    assert adapter.request_seed({"__sampling_seed": 4, "random_seed": 9}) == 4
    assert adapter.rng_plan({}, SinglePass(), {}).seed != adapter.rng_plan({}, SinglePass(), {}).seed, (
        "no seed 0 default"
    )


def test_a_row_seed_keys_the_plan_of_a_program_that_draws_nothing(adapter: ProcessorAdapter) -> None:
    plan = adapter.rng_plan({"random_seed": 9}, SinglePass(), {})
    assert plan.mode == "keyed" and plan.seed == 9
    assert adapter.rng_plan({"__sampling_seed": 4, "random_seed": 9}, SinglePass(), {}).seed == 4


def test_a_domain_whose_engine_reads_the_seed_itself_keeps_the_null_plan() -> None:
    class _ReadsItsOwnSeed(ToyRowsAdapter):
        seed_keys_plan = False

    own = _ReadsItsOwnSeed()
    assert own.rng_plan({"random_seed": 9}, SinglePass(), {}) is NULL_PLAN
    assert own.rng_plan({"random_seed": 9}, BestOfN(n=2, metric="score"), {}).seed == 9, "a program that draws is keyed"


def test_a_program_that_draws_is_keyed_without_a_seed(adapter: ProcessorAdapter) -> None:
    plan = adapter.rng_plan({}, BestOfN(n=2, metric="score"), {})
    assert plan.mode == "keyed" and isinstance(plan.seed, int)


def test_the_engine_arguments_choose_the_mode_and_the_device(adapter: ProcessorAdapter) -> None:
    compat = adapter.rng_plan({"random_seed": 6}, SinglePass(), {"rng_mode": "compat", "device": "cpu"})
    assert compat.mode == "compat" and compat.shared is not None and compat.shared.seed == 6
    keyed = adapter.rng_plan({"random_seed": 6}, SinglePass(), {"device": "cpu"})
    assert keyed.mode == "keyed" and keyed.device == torch.device("cpu")


@pytest.mark.usefixtures("toy_adapter")
def test_a_keyed_single_pass_through_a_workflow_replays_the_first_best_of_n_member() -> None:
    request = {"input_id": "r", "members": 1, "seed": 7}
    with build_workflow(toy_config({"kind": "single_pass"})) as single:
        [one] = single.run([request])
    with build_workflow(toy_config({"kind": "best_of_n", "n": 2, "metric": "score", "keep": 2})) as best:
        [many] = best.run([request])
    first = next(c for c in many.candidates if c.candidate_id.endswith("_0"))
    assert torch.equal(first.payload["x"], one.candidates[0].payload["x"])
    assert many.considered == 2
