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

"""``BestOfN``: draw N independent members, score them, keep the best."""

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
    Selector,
    Task,
    resolve_engine,
)
from bionemo_ir.experimental.workflows.programs.common import apply_scorers, keep_best, lineage, score_groups
from bionemo_ir.experimental.workflows.programs.selectors import TopKSelector
from bionemo_ir.experimental.workflows.rng import RngPlan


class BestOfN(Program):
    """Run N independent members per task and keep those the selector picks.

    Members differ only when the engine draws its randomness from the context, so ``BestOfN``
    requires ``context_rng``. An engine that seeds itself would return one member N times. A selector
    that keeps more than ``n`` members needs an engine whose state holds several rows, so ``BestOfN``
    then also requires ``batched``.

    Draws, per task in order: for each member ``m``, ``init_state`` then ``advance`` from context
    ``(task_id, m)``; then the selector from context ``(task_id, "select")``.

    Args:
        n: Members per task.
        metric: Metric the selector maximizes. Scorers or engine heads must provide it.
        selector: Rule that keeps members. Defaults to the single best.
        engine_name: Named engine slot to drive when multiple engines are supplied.
    """

    requires = Capabilities(context_rng=True)

    def __init__(self, n: int, metric: str, selector: Selector | None = None, engine_name: str | None = None) -> None:
        if n < 1:
            raise ValueError("n must be at least 1")
        self.n = n
        self.metric = metric
        self.selector: Selector = selector or TopKSelector(1)
        self.engine_name = engine_name
        self.requires = Capabilities(context_rng=True, batched=getattr(self.selector, "k", 0) > n)

    def run(
        self, tasks: Sequence[Task], engines: EngineInput, scorers: Mapping[str, Scorer], rng: RngPlan
    ) -> list[CandidateSet]:
        """Return, per task, the members the selector kept and how many were considered."""
        engine = resolve_engine(engines, self.engine_name)
        # Keep per-task interleaved draws in compat mode if a custom selector may consume RNG.
        if rng.mode == "compat" and len(tasks) > 1 and not isinstance(self.selector, TopKSelector):
            results: list[CandidateSet] = []
            for task in tasks:
                members = apply_scorers(self._rollout(task, engine, rng), scorers)
                results.append(self._select(task, members, rng))
            return results
        groups = [self._rollout(task, engine, rng) for task in tasks]
        scored = score_groups(groups, scorers)
        return [self._select(task, members, rng) for task, members in zip(tasks, scored, strict=True)]

    def _rollout(self, task: Task, engine: Engine, rng: RngPlan) -> list[Candidate]:
        prepared = engine.prepare(task.batch)
        plan = engine.plan(task)
        members: list[Candidate] = []
        for member in range(self.n):
            ctx = rng.context(task.task_id, member)
            state = engine.init_state(prepared, InitMode("noise"), ctx)
            state = engine.advance(prepared, state, Segment(0, plan.num_steps), ctx)
            members += lineage(task, str(member), engine.readout(prepared, state), {"member": member})
        return members

    def _select(self, task: Task, members: list[Candidate], rng: RngPlan) -> CandidateSet:
        kept = keep_best(members, self.metric, self.selector, rng.context(task.task_id, "select"))
        return CandidateSet(task.task_id, kept, considered=len(members))
