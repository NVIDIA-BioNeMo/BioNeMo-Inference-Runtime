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

"""``Partial``: corrupt the task's input to a time ``t`` and integrate the rest of the plan."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from bionemo_ir.experimental.workflows.candidates import Candidate, CandidateSet
from bionemo_ir.experimental.workflows.contracts import (
    Capabilities,
    Engine,
    EngineInput,
    InitMode,
    Program,
    Scorer,
    Segment,
    Task,
    resolve_engine,
)
from bionemo_ir.experimental.workflows.programs.common import lineage, score_groups
from bionemo_ir.experimental.workflows.rng import RngPlan


class Partial(Program):
    """Redesign from a partially corrupted input: corrupt it to time ``t``, then run the tail of the plan.

    ``t`` is the fraction of the plan already traversed: 0 starts from pure noise, like a full run,
    and 1 keeps the input. The engine's plan maps ``t`` to a start step (:meth:`Plan.step_at`), and
    ``init_state`` corrupts the task's input to that step's time. Every member is kept.

    Draws, per task in order: for each member ``m``, ``init_state`` (the corruption) then ``advance``
    from context ``(task_id, m)``.

    Args:
        t: Corruption time in ``[0, 1]``.
        members: Designs drawn per task. More than one needs an engine with ``context_rng``.
        rows: Rows of the state each member holds, drawn from the member's stream, so a service that runs its replicates
            in one batch is reproduced. ``None`` leaves the count to the engine. More than one needs ``batched``.
        engine_name: Named engine slot to drive when multiple engines are supplied.

    Raises:
        ValueError: ``t`` outside ``[0, 1]`` or fewer than one member.
    """

    def __init__(self, t: float, members: int = 1, engine_name: str | None = None, rows: int | None = None) -> None:
        if not 0.0 <= t <= 1.0:
            raise ValueError(f"t must lie in [0, 1], got {t}")
        if members < 1:
            raise ValueError("members must be at least 1")
        self.t = t
        self.members = members
        self.engine_name = engine_name
        if rows is not None and (isinstance(rows, bool) or rows < 1):
            raise ValueError(f"rows must be a positive integer, got {rows!r}")
        self.rows = rows
        self.requires = Capabilities(partial=True, context_rng=members > 1, batched=rows is not None and rows > 1)

    def run(
        self, tasks: Sequence[Task], engines: EngineInput, scorers: Mapping[str, Scorer], rng: RngPlan
    ) -> list[CandidateSet]:
        """Return every member of every task, scored."""
        engine = resolve_engine(engines, self.engine_name)
        groups = [self._rollout(task, engine, rng) for task in tasks]
        scored = score_groups(groups, scorers)
        return [CandidateSet(task.task_id, candidates) for task, candidates in zip(tasks, scored, strict=True)]

    def _rollout(self, task: Task, engine: Engine, rng: RngPlan) -> list[Candidate]:
        prepared = engine.prepare(task.batch)
        plan = engine.plan(task)
        start = plan.step_at(self.t)
        times = plan.data.get("times")
        snapped_t = (
            float(times[start]) if times is not None else (start / plan.num_steps if plan.num_steps > 0 else self.t)
        )
        candidates: list[Candidate] = []
        for member in range(self.members):
            ctx = rng.context(task.task_id, member)
            state = engine.init_state(prepared, InitMode("corrupt", t=snapped_t, rows=self.rows), ctx)
            state = engine.advance(prepared, state, Segment(start, plan.num_steps), ctx)
            provenance = {"member": member, "t": self.t, "start_step": start}
            candidates += lineage(task, str(member), engine.readout(prepared, state), provenance)
        return candidates
