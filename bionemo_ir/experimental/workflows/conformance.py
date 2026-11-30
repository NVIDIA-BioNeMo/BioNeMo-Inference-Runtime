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

"""Conformance checks for engines: does an engine honor what programs rely on?

Programs trust invariants no type checker sees: a cut plan resumes to the result of an uncut one, a clone shares no
storage with its source, a keyed context replays under any process seeds. A model outside the tree states them once::

    check_engine(lambda: MyEngine(model), Task("t", batch))

A check runs only when the engine declares the capability it exercises. Runs start from noise, on CPU, under keyed
contexts of their own, and compare bitwise unless ``rtol`` or ``atol`` is set. Each check runs the plan several times.
"""

from __future__ import annotations

import copy
import types
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import AbstractContextManager
from typing import Any

import numpy as np
import torch

from bionemo_ir.experimental.workflows.candidates import Candidate
from bionemo_ir.experimental.workflows.contracts import Capabilities, Engine, InitMode, RngContext, Segment, State, Task
from bionemo_ir.experimental.workflows.rng import ContextStreams, RngPlan, global_streams

__all__ = ["CHECKS", "ConformanceError", "check_engine", "payload_equal"]

_Key = str | int
_ARRAY = torch.Tensor | np.ndarray
_OPAQUE = type | types.ModuleType | types.FunctionType | torch.nn.Module | Engine


class ConformanceError(AssertionError):
    """An engine violates a contract that programs rely on; the message names every failed check."""


def _expect(condition: object, message: str) -> None:
    if not condition:
        raise ConformanceError(message)


def payload_equal(first: Any, second: Any, rtol: float = 0.0, atol: float = 0.0) -> bool:
    """Return whether two payloads hold the same values: tensors, arrays, mappings, sequences, objects and numbers.

    NaN equals NaN. With ``rtol`` and ``atol`` of zero the comparison is exact, and shapes and dtypes must match.
    """
    if first is second:
        return True
    if isinstance(first, _ARRAY) or isinstance(second, _ARRAY):
        if type(first) is not type(second) or first.shape != second.shape or first.dtype != second.dtype:
            return False
        x, y = (v.detach().cpu() if isinstance(v, torch.Tensor) else v for v in (first, second))
        x, y = (v.float() if v.dtype is torch.bfloat16 else v for v in (x, y))  # numpy has no bfloat16
        x, y = (v.numpy() if isinstance(v, torch.Tensor) else v for v in (x, y))
        return bool(np.allclose(x, y, rtol, atol, equal_nan=True) if x.dtype.kind in "fc" else np.array_equal(x, y))
    if isinstance(first, Mapping) and isinstance(second, Mapping):
        return first.keys() == second.keys() and all(payload_equal(first[k], second[k], rtol, atol) for k in first)
    if isinstance(first, list | tuple) and isinstance(second, list | tuple) and len(first) == len(second):
        return all(payload_equal(a, b, rtol, atol) for a, b in zip(first, second, strict=True))
    if isinstance(first, int | float | np.number) and isinstance(second, int | float | np.number):
        if (
            rtol == 0.0
            and atol == 0.0
            and isinstance(first, int | np.integer)
            and isinstance(second, int | np.integer)
            and not isinstance(first, bool | np.bool_)
            and not isinstance(second, bool | np.bool_)
        ):
            return int(first) == int(second)
        return bool(np.isclose(first, second, rtol, atol, equal_nan=True))
    if type(first) is type(second) and hasattr(first, "__dict__"):
        return payload_equal(vars(first), vars(second), rtol, atol)
    try:
        return bool(first == second)
    except (TypeError, ValueError, RuntimeError):
        return False


def _arrays(value: Any, seen: set[int] | None = None) -> Iterator[Any]:
    """Yield every tensor and array reachable through mappings, sequences and instance attributes."""
    seen = set() if seen is None else seen
    if id(value) in seen:
        return
    seen.add(id(value))
    if isinstance(value, _ARRAY):
        yield value
        return
    if isinstance(value, Mapping):
        children = value.values()
    elif isinstance(value, list | tuple | set):
        children = value
    elif hasattr(value, "__dict__") and not isinstance(value, _OPAQUE):
        children = vars(value).values()
    else:
        return
    for child in children:
        yield from _arrays(child, seen)


def _buffer(array: Any) -> tuple[str, int, int, int]:
    """Return ``(device, address, bytes of the whole buffer, bytes the array spans)`` of the memory behind ``array``."""
    if isinstance(array, torch.Tensor):
        storage = array.untyped_storage()
        return str(array.device), storage.data_ptr(), storage.nbytes(), array.numel() * array.element_size()
    root = array
    while isinstance(root.base, np.ndarray):
        root = root.base
    if isinstance(root.base, torch.Tensor):
        return (*_buffer(root.base)[:3], array.nbytes)
    return "cpu", int(root.__array_interface__["data"][0]), int(root.nbytes), int(array.nbytes)


def _overlap(first: Any, second: Any) -> bool:
    """Return whether an array reachable from ``first`` shares a buffer with one reachable from ``second``."""
    spans = [[(d, a, a + w) for d, a, w, _ in map(_buffer, _arrays(v)) if w] for v in (first, second)]
    return any(d == e and a < hi and lo < b for d, a, b in spans[1] for e, lo, hi in spans[0])


class _Env:
    """What the checks share: the engine, its prepared input and plan, and the options of a run."""

    def __init__(
        self, engine: Engine, task: Task, seed: int, rows: int, rtol: float, atol: float, device: torch.device | str
    ) -> None:
        self.engine, self.seed, self.rtol, self.atol, self.device = engine, seed, rtol, atol, device
        self.caps, self.steps = engine.capabilities, engine.plan(task).num_steps
        self.rows = rows if self.caps.batched else None
        self.prepared = engine.prepare(task.batch)

    def ctx(self, *key: _Key, seed: int | None = None) -> RngContext:
        """Return a fresh keyed context: the same key and seed give the same draws."""
        return RngPlan.keyed(self.seed if seed is None else seed, self.device).context("conformance", *key)

    def advance(self, state: State, low: int, high: int, ctx: RngContext) -> State:
        return self.engine.advance(self.prepared, state, Segment(low, high), ctx)

    def out(self, state: State) -> list[Candidate]:
        return self.engine.readout(self.prepared, state)

    def start(self, *key: _Key, seed: int | None = None, rows: int | None = None) -> tuple[RngContext, State]:
        """Return a fresh keyed context and the first state drawn from it."""
        ctx = self.ctx(*key, seed=seed)
        return ctx, self.engine.init_state(self.prepared, InitMode("noise", rows=rows or self.rows), ctx)

    def run(self, *key: _Key, bounds: tuple[int, ...] = (), seed: int | None = None, rows: int | None = None) -> State:
        """Run one member from noise to the end of the plan, cut at ``bounds``, under one keyed context."""
        ctx, state = self.start(*key, seed=seed, rows=rows)
        edges = [0, *bounds, self.steps]
        for low, high in zip(edges, edges[1:], strict=False):
            state = self.advance(state, low, high, ctx)
        return state

    def midway(self, *key: _Key) -> tuple[RngContext, State, int]:
        """Return ``(context, state, step)``: a state one step into the plan, or the first if the engine cannot stop."""
        ctx, state = self.start(*key)
        if self.caps.segmentable and self.steps >= 2:
            return ctx, self.advance(state, 0, 1, ctx), 1
        return ctx, state, 0

    def differs(self, first: State, second: State) -> str | None:
        """Return how two final states differ, or ``None``: their bytes, then what they read out."""
        if not (self.rtol or self.atol) and first.serialize() != second.serialize():
            return "serialize() differs"
        return None if payload_equal(self.out(first), self.out(second), self.rtol, self.atol) else "readouts differ"


_REGISTRY: dict[str, tuple[Callable[[_Env], None], tuple[str, ...]]] = {}


def _check(*needs: str) -> Callable[[Callable[[_Env], None]], Callable[[_Env], None]]:
    """Register a check under its function name; ``needs`` are the capabilities an engine must declare for it."""

    def register(check: Callable[[_Env], None]) -> Callable[[_Env], None]:
        _REGISTRY[check.__name__.removeprefix("_check_")] = (check, needs)
        return check

    return register


@_check()
def _check_advance_is_pure(env: _Env) -> None:
    """advance returns a new state and leaves the state it was given, and what that reads out, unchanged."""
    ctx, state, step = env.midway("pure")
    try:
        seen = copy.deepcopy(env.out(state))
    except Exception:  # an unadvanced state may legitimately refuse a readout
        seen = None
    blob, out = state.serialize(), env.advance(state, step, env.steps, ctx)
    same = isinstance(blob, bytes) and state.serialize() == blob
    _expect(same, "serialize() is not deterministic, or advance() modified its input state")
    _expect(seen is None or payload_equal(seen, env.out(state)), "advance() changed what its input state reads out")
    _expect(step == env.steps or out is not state, "advance() returned the state it was given")


@_check("segmentable")
def _check_cut_anywhere(env: _Env) -> None:
    """Cutting the plan at any step and resuming, under one context, gives what not cutting it gives."""
    whole, steps = env.run("cut"), env.steps
    singles = range(1, steps) if steps <= 8 else sorted({1, steps // 2, steps - 1})
    many = tuple(range(1, steps)) if steps <= 12 else (steps // 3, 2 * steps // 3)
    for bounds in dict.fromkeys([*((cut,) for cut in singles), many]) if steps >= 2 else ():
        why = env.differs(whole, env.run("cut", bounds=bounds))
        _expect(why is None, f"cutting the plan at steps {list(bounds)} changes the result: {why}")


@_check("branchable")
def _check_clone_independent(env: _Env) -> None:
    """clone() returns a new object that serializes alike and shares no storage with its source."""
    _, state, _ = env.midway("clone")
    twin = state.clone()
    _expect(
        twin is not state and twin.serialize() == state.serialize(), "clone() is its source or serializes unlike it"
    )
    _expect(not _overlap(twin, state), "clone() shares storage with its source")


@_check("segmentable", "branchable")
def _check_branch_replay(env: _Env) -> None:
    """A state advanced twice, or cloned and advanced, finishes the same under one key: a branch leaves no trace."""
    _, state, step = env.midway("branch")
    finish = lambda branch: env.advance(branch, step, env.steps, env.ctx("branch", "a"))
    first = finish(state)
    for what, other in (("advanced a second time", finish(state)), ("cloned", finish(state.clone()))):
        why = env.differs(first, other)
        _expect(why is None, f"a state {what} finishes differently under one key: {why}")


@_check("batched")
def _check_rows_honored(env: _Env) -> None:
    """init_state honors InitMode.rows, and a state of n rows reads out n candidates."""
    for rows in sorted({1, 2, env.rows or 1}):
        got = len(env.out(env.run("rows", rows, rows=rows)))
        _expect(got == rows, f"InitMode(rows={rows}) read out {got} candidates")


@_check("batched")
def _check_select_semantics(env: _Env) -> None:
    """select picks, reorders and duplicates rows into owning copies, and selecting every row in order is the identity."""
    state = env.run("select")
    want = env.out(state)
    rows = len(want)
    # Every selection keeps the row count, so a decoder that batches decodes the batch size it saw for the source.
    reordered = [list(reversed(range(rows))), [rows - 1, rows - 1, *range(rows - 2)]] if rows >= 2 else []
    for order in [*reordered, list(range(rows))]:
        picked = state.select(order)
        got = env.out(picked)
        same = len(got) == len(order) and all(
            payload_equal(got[i].payload, want[j].payload, env.rtol, env.atol) for i, j in enumerate(order)
        )
        _expect(same, f"select({order}) does not read out those rows, in that order")
        _expect(not _overlap(picked, state), f"select({order}) shares storage with its source")


@_check()
def _check_readout(env: _Env) -> None:
    """readout returns Candidates with unique ids, one per row of a batched state, and each owns its storage."""
    out = env.out(env.run("readout"))
    ids = [c.candidate_id for c in out]
    _expect(out and all(isinstance(c, Candidate) for c in out), "readout() must return a non-empty list of Candidates")
    _expect(len(set(ids)) == len(ids), f"readout() repeats candidate ids {ids}")
    _expect(not env.rows or len(out) == env.rows, f"a state of {env.rows} rows read out {len(out)} candidates")
    views = [c.candidate_id for c in out if any(w > o > 0 for _, _, w, o in map(_buffer, _arrays(c.payload)))]
    _expect(not views, f"the payloads of candidates {views} are views into larger buffers")


@_check()
def _check_replay(env: _Env) -> None:
    """A keyed context replays under any process seeds, and context_rng is declared exactly when the seed matters."""

    def streams(seed: int) -> AbstractContextManager[ContextStreams | None]:
        return global_streams(RngPlan.for_seed(seed, "compat", env.device).shared)

    with streams(1):  # the process streams, seeded one way then another
        one = env.run("replay")
    with streams(2):
        two = env.run("replay")
    why = env.differs(one, two)
    _expect(why is None, f"two runs under one key differ ({why}); wrap process-stream draws in global_streams(ctx)")
    matters = env.differs(one, env.run("replay", seed=env.seed + 1)) is not None
    _expect(matters == env.caps.context_rng, f"context_rng is {env.caps.context_rng}, but the seed matters: {matters}")


#: The names of the checks, in the order they run.
CHECKS: tuple[str, ...] = tuple(_REGISTRY)


def check_engine(
    make_engine: Callable[[], Engine],
    task: Task,
    *,
    only: Iterable[str] | None = None,
    skip: Iterable[str] = (),
    seed: int = 0,
    rows: int = 3,
    rtol: float = 0.0,
    atol: float = 0.0,
    device: torch.device | str = "cpu",
) -> list[str]:
    """Check that an engine honors the contract, raising :class:`ConformanceError` that names every failed check.

    Args:
        make_engine: Builds the engine under test.
        task: A task it runs, with a batch that holds whatever its ``prepare`` needs.
        only: Run just these checks, by name; all of :data:`CHECKS` by default.
        skip: Checks to leave out, such as ``select_semantics`` for a decoder whose result for a row depends on the other
            rows of its batch (a batch norm, a row-dependent padding): it compares each read-out row with its read-out in
            the whole batch.
        seed: Root seed of the keyed contexts every run draws from.
        rows: Rows of a state, for an engine that declares ``batched``.
        rtol: Relative tolerance of the comparisons; with ``atol`` zero, the default, results must match bitwise.
        atol: Absolute tolerance of the comparisons.
        device: Device of the contexts' generators, and of the process streams the replay check seeds: the engine's own,
            when its model draws on CUDA.

    Returns:
        The names of the checks that ran: those the engine's capabilities enable, less ``skip``.

    Raises:
        ConformanceError: A check failed. ``ValueError``: a name in ``only`` or ``skip`` is not a check.
    """
    chosen, left_out = None if only is None else set(only), set(skip)
    if unknown := ((chosen or set()) | left_out) - set(CHECKS):
        raise ValueError(f"unknown checks {sorted(unknown)}; the checks are {sorted(CHECKS)}")
    env = _Env(make_engine(), task, seed, rows, rtol, atol, device)
    ran, failed = [], []
    for name, (check, needs) in _REGISTRY.items():
        skipped = (chosen is not None and name not in chosen) or name in left_out
        if skipped or env.caps.missing_for(Capabilities(**dict.fromkeys(needs, True))):
            continue
        ran.append(name)
        try:
            check(env)
        except ConformanceError as error:
            failed.append(f"  {name}: {error}")
        except Exception as error:  # the engine under test may raise anything
            failed.append(f"  {name}: raised {type(error).__name__}: {error}")
    if failed:
        raise ConformanceError(f"{len(failed)} of {len(ran)} engine checks failed:\n" + "\n".join(failed))
    return ran
