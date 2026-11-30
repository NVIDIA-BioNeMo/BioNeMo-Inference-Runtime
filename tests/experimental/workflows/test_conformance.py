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
"""The conformance helper passes the toy engines, and fails a walk engine that breaks the contract of one check.

A check that no mutant fails would pass whatever an engine did, so every check has a mutant: the walk engine below
with one flag set.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
import torch

from bionemo_ir.experimental.workflows import Candidate, Capabilities, InitMode, Plan, RngContext, Segment, Task
from bionemo_ir.experimental.workflows.conformance import CHECKS, ConformanceError, check_engine, payload_equal
from bionemo_ir.experimental.workflows.engines import GenerativeEngine
from tests.experimental.workflows import toy_engines as toys

TASK = Task("t", {"members": 1})
ROWS = {"rows_honored", "select_semantics"}

# The toy engines pass ------------------------------------------------------------------------------------------------

TOYS = {
    "euclidean": (toys.ToyEuclideanEngine, {}, set(CHECKS) - ROWS),
    # It wraps its angles at the end of every segment, which rounds differently from wrapping once: a cut moves the
    # result by about 1e-7, so it conforms to a tolerance, not bitwise.
    "manifold": (toys.ToyManifoldEngine, {"atol": 1e-5}, set(CHECKS) - ROWS),
    "phase_space": (toys.ToyPhaseSpaceEngine, {}, set(CHECKS) - ROWS),
    "batched": (toys.ToyBatchedEngine, {}, set(CHECKS)),
    "one_shot": (lambda: toys.ToyEuclideanEngine(segmentable=False), {}, {"advance_is_pure", "readout", "replay"}),
}


@pytest.mark.parametrize("engine", TOYS)
def test_a_toy_engine_passes_the_checks_its_capabilities_enable(engine: str) -> None:
    make, options, expected = TOYS[engine]
    assert set(check_engine(make, TASK, **options)) == expected


def test_the_manifold_toy_is_not_bitwise_cut_invariant_so_it_conforms_only_to_a_tolerance() -> None:
    with pytest.raises(ConformanceError, match="serialize.. differs"):
        check_engine(toys.ToyManifoldEngine, TASK, only=["cut_anywhere"])
    assert check_engine(toys.ToyManifoldEngine, TASK, only=["cut_anywhere"], atol=1e-5) == ["cut_anywhere"]


# A walk engine with one flag per contract it can break ---------------------------------------------------------------


@dataclass
class _Rows:
    value: torch.Tensor
    bugs: frozenset[str] = frozenset()

    def clone(self) -> _Rows:
        return _Rows(self.value if "alias_clone" in self.bugs else self.value.clone(), self.bugs)

    def select(self, rows: Sequence[int]) -> _Rows:
        picked = sorted(rows) if "unordered_select" in self.bugs else list(rows)
        if "alias_select" in self.bugs and picked == list(range(len(self.value))):
            return self
        return _Rows(self.value[picked].clone(), self.bugs)

    def serialize(self) -> bytes:
        return self.value.detach().numpy().tobytes()


class _Walk(GenerativeEngine):
    """A batched noisy walk. ``bugs`` names the contracts it breaks; none gives an engine that conforms."""

    def __init__(self, num_steps: int = 5, *bugs: str) -> None:
        self.num_steps, self.bugs, self.advances = num_steps, frozenset(bugs), 0
        self.capabilities = Capabilities(
            segmentable=True, branchable=True, batched=True, context_rng="hidden_context_rng" not in self.bugs
        )

    def plan(self, task: Task) -> Plan:
        return Plan(num_steps=self.num_steps)

    def prepare(self, batch: Mapping[str, Any]) -> Any:
        return {"members": int(batch.get("members", 1))}

    def init_state(self, prepared: Any, mode: InitMode, ctx: RngContext) -> _Rows:
        rows = prepared["members"] if "ignore_rows" in self.bugs or mode.rows is None else mode.rows
        if "fake_context_rng" in self.bugs:
            return _Rows(torch.ones(rows, 4), self.bugs)
        return _Rows(torch.randn(rows, 4, generator=ctx.generator), self.bugs)

    def noise(self, shape: tuple[int, ...], ctx: RngContext) -> torch.Tensor:
        if "global_draws" in self.bugs:
            return torch.randn(shape)
        if "fake_context_rng" in self.bugs:
            return torch.zeros(shape)
        return torch.randn(shape, generator=ctx.generator)

    def advance(self, prepared: Any, state: _Rows, segment: Segment, ctx: RngContext) -> _Rows:
        self.advances += 1
        if "mutate_input" in self.bugs:
            state.value.mul_(1.001)
        value = state.value.clone() * (1.0 + 0.01 * self.advances * ("engine_state" in self.bugs))
        steps = range(segment.start, segment.end)
        if "chunked_draws" in self.bugs:  # every step of one chunk of rows, then the next chunk: a cut reorders draws
            for low in range(0, len(value), 2):
                for _ in steps:
                    value[low : low + 2] = 0.7 * value[low : low + 2] + 0.05 * self.noise(
                        value[low : low + 2].shape, ctx
                    )
        else:
            for _ in steps:
                value = 0.7 * value + 0.05 * self.noise(value.shape, ctx)
        return _Rows(value, self.bugs)

    def readout(self, prepared: Any, state: _Rows, what: str = "final") -> list[Candidate]:
        view = "view_readout" in self.bugs
        return [
            Candidate(
                "0" if "duplicate_ids" in self.bugs else f"r{row}",
                payload={"x": state.value[row] if view else state.value[row].clone()},
            )
            for row in range(len(state.value))
        ]


MUTANTS = [
    ("mutate_input", "advance_is_pure"),
    ("chunked_draws", "cut_anywhere"),
    ("alias_clone", "clone_independent"),
    ("engine_state", "branch_replay"),
    ("ignore_rows", "rows_honored"),
    ("unordered_select", "select_semantics"),
    ("alias_select", "select_semantics"),
    ("duplicate_ids", "readout"),
    ("view_readout", "readout"),
    ("global_draws", "replay"),
    ("fake_context_rng", "replay"),
    ("hidden_context_rng", "replay"),
]


def test_the_clean_walk_passes_every_check() -> None:
    assert check_engine(_Walk, TASK) == list(CHECKS)


@pytest.mark.parametrize(("bug", "check"), MUTANTS, ids=[f"{bug}-{check}" for bug, check in MUTANTS])
def test_an_engine_that_breaks_a_contract_fails_the_check_for_it(bug: str, check: str) -> None:
    with pytest.raises(ConformanceError, match=f"  {check}: "):
        check_engine(lambda: _Walk(5, bug), TASK)
    with pytest.raises(ConformanceError, match=f"  {check}: "):
        check_engine(lambda: _Walk(5, bug), TASK, only=[check])


def test_every_check_has_a_mutant() -> None:
    assert {check for _, check in MUTANTS} == set(CHECKS)


def test_the_error_names_every_failed_check_and_how_many_ran() -> None:
    with pytest.raises(ConformanceError, match=r"2 of 8 engine checks failed") as error:
        check_engine(lambda: _Walk(5, "alias_clone", "duplicate_ids"), TASK)
    assert "  clone_independent: " in str(error.value) and "  readout: " in str(error.value)


def test_a_declared_check_can_be_chosen_or_skipped_and_an_unknown_name_is_refused() -> None:
    assert check_engine(_Walk, TASK, only=["replay", "readout"]) == ["readout", "replay"]
    assert "replay" not in check_engine(_Walk, TASK, skip=["replay"])
    assert check_engine(lambda: _Walk(5, "alias_clone"), TASK, skip=["clone_independent"])
    with pytest.raises(ValueError, match="unknown checks"):
        check_engine(_Walk, TASK, only=["nonsense"])


def test_the_contexts_are_made_on_the_device_the_caller_names() -> None:
    assert check_engine(_Walk, TASK, only=["replay", "readout"], device=torch.device("cpu")) == ["readout", "replay"]
    with pytest.raises(ConformanceError, match="Invalid device"):
        check_engine(_Walk, TASK, only=["readout"], device="no-such-device")


def test_a_decoder_may_read_the_batch_size_but_not_the_other_rows() -> None:
    class Sized(_Walk):
        def readout(self, prepared: Any, state: _Rows, what: str = "final") -> list[Candidate]:
            return [
                Candidate(f"r{row}", payload={"x": state.value[row] * len(state.value)})
                for row in range(len(state.value))
            ]

    class Centered(_Walk):
        def readout(self, prepared: Any, state: _Rows, what: str = "final") -> list[Candidate]:
            centered = state.value - state.value.mean(dim=0)
            return [Candidate(f"r{row}", payload={"x": centered[row].clone()}) for row in range(len(state.value))]

    for rows in (2, 3, 4):
        assert "select_semantics" in check_engine(lambda: Sized(5), TASK, rows=rows), "the same batch size each time"
        with pytest.raises(ConformanceError, match="  select_semantics: "):
            check_engine(lambda: Centered(5), TASK, only=["select_semantics"], rows=rows)


def test_a_plan_with_nothing_to_cut_passes_the_checks_that_cut() -> None:
    assert check_engine(lambda: _Walk(1), TASK) == list(CHECKS)


def test_a_view_that_numpy_takes_of_a_tensor_batch_is_a_view_too() -> None:
    class Numpy(_Walk):
        def readout(self, prepared: Any, state: _Rows, what: str = "final") -> list[Candidate]:
            return [Candidate(f"r{row}", payload=state.value[row].numpy()) for row in range(len(state.value))]

    with pytest.raises(ConformanceError, match="views into larger buffers"):
        check_engine(Numpy, TASK, only=["readout"])


def test_payload_equal_compares_tensors_arrays_containers_and_numbers() -> None:
    a = {"x": torch.tensor([1.0, float("nan")]), "n": np.array([1, 2]), "s": [1, (2.0, "a")], "f": float("nan")}
    b = {"x": torch.tensor([1.0, float("nan")]), "n": np.array([1, 2]), "s": [1, (2.0, "a")], "f": float("nan")}
    assert payload_equal(a, b)
    assert not payload_equal(a, {**b, "n": np.array([1, 3])})
    assert not payload_equal({"x": torch.ones(2)}, {"x": torch.ones(2, dtype=torch.float64)}), "dtype counts"
    assert not payload_equal({"x": torch.ones(2)}, {"x": np.ones(2)}), "a tensor is not an array"
    assert not payload_equal({"x": 1}, {"x": 1, "y": 2})
    assert payload_equal(torch.tensor([1.0]), torch.tensor([1.0 + 1e-6]), atol=1e-5)
    assert not payload_equal(torch.tensor([1.0]), torch.tensor([1.0 + 1e-6]))
    assert payload_equal(torch.ones(2, dtype=torch.bfloat16), torch.ones(2, dtype=torch.bfloat16))
    assert payload_equal(torch.ones(2, requires_grad=True), torch.ones(2, requires_grad=True))
    assert payload_equal(Candidate("a", {"x": 1.0}), Candidate("a", {"x": 1.0}))
    assert not payload_equal(Candidate("a", {"x": 1.0}), Candidate("a", {"x": 2.0}))
    assert not payload_equal(2**62, 2**62 + 1), "exact comparison does not lose 63-bit integer precision"
    assert payload_equal(2**62, 2**62)
