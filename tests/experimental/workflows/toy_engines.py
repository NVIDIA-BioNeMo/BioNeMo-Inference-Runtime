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
"""Toy engines for the workflow conformance tests.

Each engine is a few lines of arithmetic with no model behind it, so every program can be exercised
on CPU. ``ToyEuclideanEngine`` carries a plain tensor state. ``ToyManifoldEngine`` carries a rotation
and a torsion angle, which keeps the contracts honest about states that are not plain tensors: a
program may clone, subset and serialize them but never average them.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import torch

from bionemo_ir.experimental.workflows.candidates import Candidate
from bionemo_ir.experimental.workflows.contracts import Capabilities, InitMode, Plan, RngContext, Segment, Task
from bionemo_ir.experimental.workflows.engines import GenerativeEngine


@dataclass
class _Counter:
    """Per-engine record of what a program asked for, so tests can assert the call pattern."""

    prepare: int = 0
    init: int = 0
    advance: list[tuple[int, int]] = field(default_factory=list)
    readout: int = 0


class ToyEuclideanEngine(GenerativeEngine):
    """A drift-plus-noise walk on ``[members, dim]``. Its score is the negative distance to zero."""

    def __init__(self, num_steps: int = 4, dim: int = 3, segmentable: bool = True) -> None:
        self.num_steps = num_steps
        self.dim = dim
        self.capabilities = Capabilities(
            segmentable=segmentable,
            branchable=segmentable,
            partial=True,
            carries_aux_state=True,
            context_rng=True,
            state_kind="euclidean",
        )
        self.calls = _Counter()

    def plan(self, task: Task) -> Plan:
        del task
        return Plan(num_steps=self.num_steps)

    def prepare(self, batch: Mapping[str, Any]) -> Any:
        self.calls.prepare += 1
        return {"drift": float(batch.get("drift", 0.5)), "members": int(batch.get("members", 1))}

    def init_state(self, prepared: Any, mode: InitMode, ctx: RngContext) -> _EuclideanState:
        self.calls.init += 1
        shape = (prepared["members"], self.dim)
        if mode.kind == "given":
            if mode.given is None:
                raise ValueError("InitMode('given') requires a state")
            return mode.given.clone()
        value = torch.randn(shape, generator=ctx.generator)
        if mode.kind == "corrupt":
            clean = torch.zeros(shape)
            t = 0.0 if mode.t is None else float(mode.t)
            value = (1.0 - t) * value + t * clean
        return _EuclideanState(value)

    def advance(self, prepared: Any, state: _EuclideanState, segment: Segment, ctx: RngContext) -> _EuclideanState:
        self.calls.advance.append((segment.start, segment.end))
        value = state.value.clone()
        for _ in range(segment.start, segment.end):
            value = value - prepared["drift"] * value + 0.01 * torch.randn(value.shape, generator=ctx.generator)
        return _EuclideanState(value)

    def readout(self, prepared: Any, state: _EuclideanState, what: str = "final") -> list[Candidate]:
        del prepared, what
        self.calls.readout += 1
        return [
            Candidate(
                candidate_id=f"m{row}",
                payload=state.value[row].clone(),
                metrics={"score": -float(state.value[row].norm())},
            )
            for row in range(state.value.shape[0])
        ]


class ToyBatchedEngine(ToyEuclideanEngine):
    """The Euclidean walk with ``batched`` rows: a state holds ``rows`` members that ``advance`` steps in one call.

    ``InitMode.rows`` sets the count; without it the task's ``members`` does, as an ensemble size would.
    """

    def __init__(self, num_steps: int = 4, dim: int = 3) -> None:
        super().__init__(num_steps=num_steps, dim=dim)
        self.capabilities = replace(self.capabilities, batched=True)

    def init_state(self, prepared: Any, mode: InitMode, ctx: RngContext) -> _EuclideanState:
        rows = mode.rows if mode.rows is not None else prepared["members"]
        return super().init_state({**prepared, "members": rows}, mode, ctx)

    def readout(self, prepared: Any, state: _EuclideanState, what: str = "final") -> list[Candidate]:
        """One candidate per row. Its payload is a mapping that owns its storage, as a workflow row needs."""
        return [
            replace(candidate, payload={"x": candidate.payload, "score": candidate.metrics["score"]})
            for candidate in super().readout(prepared, state, what)
        ]


@dataclass
class _EuclideanState:
    """A plain tensor state."""

    value: torch.Tensor

    def clone(self) -> _EuclideanState:
        return _EuclideanState(self.value.clone())

    def select(self, rows: Sequence[int]) -> _EuclideanState:
        return _EuclideanState(self.value[list(rows)].clone())

    def serialize(self) -> bytes:
        return self.value.detach().cpu().numpy().tobytes()


class ToyManifoldEngine(GenerativeEngine):
    """A walk on SO(2) x torus: a rotation angle and a torsion, both wrapped to ``[-pi, pi)``.

    The state is not a plain tensor, so a program that averaged states or assumed Euclidean
    arithmetic would produce an invalid state here instead of a slightly wrong one.
    """

    def __init__(self, num_steps: int = 4) -> None:
        self.num_steps = num_steps
        self.capabilities = Capabilities(
            segmentable=True, branchable=True, carries_aux_state=True, context_rng=True, state_kind="manifold"
        )
        self.calls = _Counter()

    def plan(self, task: Task) -> Plan:
        del task
        return Plan(num_steps=self.num_steps)

    def prepare(self, batch: Mapping[str, Any]) -> Any:
        self.calls.prepare += 1
        return {"members": int(batch.get("members", 1))}

    def init_state(self, prepared: Any, mode: InitMode, ctx: RngContext) -> _ManifoldState:
        self.calls.init += 1
        if mode.kind == "given":
            if mode.given is None:
                raise ValueError("InitMode('given') requires a state")
            return mode.given.clone()
        members = prepared["members"]
        angles = (torch.rand((members, 2), generator=ctx.generator) * 2 - 1) * math.pi
        return _ManifoldState(angles)

    def advance(self, prepared: Any, state: _ManifoldState, segment: Segment, ctx: RngContext) -> _ManifoldState:
        del prepared
        self.calls.advance.append((segment.start, segment.end))
        angles = state.angles.clone()
        for _ in range(segment.start, segment.end):
            angles = angles + 0.1 * torch.randn(angles.shape, generator=ctx.generator)
        return _ManifoldState(angles).canonicalize()

    def readout(self, prepared: Any, state: _ManifoldState, what: str = "final") -> list[Candidate]:
        del prepared, what
        self.calls.readout += 1
        return [
            Candidate(
                candidate_id=f"m{row}",
                payload=state.angles[row].clone(),
                metrics={"score": float(torch.cos(state.angles[row, 0]))},
            )
            for row in range(state.angles.shape[0])
        ]


@dataclass
class _ManifoldState:
    """Angles on SO(2) x torus, wrapped by ``canonicalize``."""

    angles: torch.Tensor

    def canonicalize(self) -> _ManifoldState:
        wrapped = torch.remainder(self.angles + math.pi, 2 * math.pi) - math.pi
        return _ManifoldState(wrapped)

    def clone(self) -> _ManifoldState:
        return _ManifoldState(self.angles.clone())

    def select(self, rows: Sequence[int]) -> _ManifoldState:
        return _ManifoldState(self.angles[list(rows)].clone())

    def serialize(self) -> bytes:
        return self.angles.detach().cpu().numpy().tobytes()


class ToyPhaseSpaceEngine(GenerativeEngine):
    """Damped Langevin dynamics in a harmonic well. The state is a position and a velocity.

    The velocity is part of the state, so a program that kept only positions, or reset velocities at
    a segment boundary, would change the trajectory; the resume and branch tests would catch it.
    """

    def __init__(self, num_steps: int = 4, dim: int = 3, friction: float = 0.5, dt: float = 0.1) -> None:
        self.num_steps = num_steps
        self.dim = dim
        self.friction = friction
        self.dt = dt
        self.capabilities = Capabilities(
            segmentable=True,
            branchable=True,
            partial=True,
            carries_aux_state=True,
            context_rng=True,
            state_kind="phase_space",
        )
        self.calls = _Counter()

    def plan(self, task: Task) -> Plan:
        del task
        return Plan(num_steps=self.num_steps)

    def prepare(self, batch: Mapping[str, Any]) -> Any:
        self.calls.prepare += 1
        return {"members": int(batch.get("members", 1))}

    def init_state(self, prepared: Any, mode: InitMode, ctx: RngContext) -> _PhaseState:
        self.calls.init += 1
        if mode.kind == "given":
            if mode.given is None:
                raise ValueError("InitMode('given') requires a state")
            return mode.given.clone()
        shape = (prepared["members"], self.dim)
        position = torch.randn(shape, generator=ctx.generator)
        velocity = torch.randn(shape, generator=ctx.generator)
        if mode.kind == "corrupt":
            keep = 0.0 if mode.t is None else float(mode.t)
            position, velocity = (1.0 - keep) * position, (1.0 - keep) * velocity
        return _PhaseState(position, velocity)

    def advance(self, prepared: Any, state: _PhaseState, segment: Segment, ctx: RngContext) -> _PhaseState:
        del prepared
        self.calls.advance.append((segment.start, segment.end))
        position, velocity = state.position.clone(), state.velocity.clone()
        kick = math.sqrt(2.0 * self.friction * self.dt)
        for _ in range(segment.start, segment.end):
            noise = torch.randn(velocity.shape, generator=ctx.generator)
            velocity = velocity - self.dt * (position + self.friction * velocity) + kick * noise
            position = position + self.dt * velocity
        return _PhaseState(position, velocity)

    def readout(self, prepared: Any, state: _PhaseState, what: str = "final") -> list[Candidate]:
        del prepared, what
        self.calls.readout += 1
        return [
            Candidate(
                candidate_id=f"m{row}",
                payload=torch.cat([state.position[row], state.velocity[row]]),
                metrics={"score": -float(state.position[row].norm())},
            )
            for row in range(state.position.shape[0])
        ]


@dataclass
class _PhaseState:
    """Positions and velocities, ``[members, dim]`` each."""

    position: torch.Tensor
    velocity: torch.Tensor

    def clone(self) -> _PhaseState:
        return _PhaseState(self.position.clone(), self.velocity.clone())

    def select(self, rows: Sequence[int]) -> _PhaseState:
        index = list(rows)
        return _PhaseState(self.position[index].clone(), self.velocity[index].clone())

    def serialize(self) -> bytes:
        return torch.cat([self.position, self.velocity], dim=-1).detach().cpu().numpy().tobytes()
