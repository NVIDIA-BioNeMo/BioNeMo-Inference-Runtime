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

"""``SinglePass``: one full segment, optional scorers, optional ranking. Folding runs as this program."""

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
from bionemo_ir.experimental.workflows.programs.common import assign_task, keep_best, score_groups
from bionemo_ir.experimental.workflows.programs.selectors import TopKSelector
from bionemo_ir.experimental.workflows.rng import RngPlan


class SinglePass(Program):
    """Initialize, advance the whole plan once, read out, and score.

    Draws, per task in order: ``init_state`` then ``advance`` from context ``(task_id, 0)``, the
    same key as ``BestOfN``'s first member, so a keyed single pass replays that member.

    The state may hold several rows, one candidate each. Every candidate is kept unless ``metric`` is set: then
    they come back best first, and ``keep`` cuts the list to the best ones. Ranking draws nothing.

    Args:
        engine_name: Named engine slot to drive when multiple engines are supplied.
        metric: Metric to rank the candidates by, highest first; a candidate without it ranks last.
        keep: How many of the ranked candidates to keep; every candidate when ``None``. Needs ``metric``.
        rows: Rows of the one state the run draws, each a candidate that shares the run's stream; ``None`` leaves the
            count to the engine. More than one needs an engine that runs several rows in one state (``batched``).
    """

    def __init__(
        self,
        engine_name: str | None = None,
        metric: str | None = None,
        keep: int | None = None,
        rows: int | None = None,
    ) -> None:
        if rows is not None and (isinstance(rows, bool) or rows < 1):
            raise ValueError(f"rows must be a positive integer, got {rows!r}")
        self.rows = rows
        self.requires = Capabilities(batched=rows is not None and rows > 1)
        if keep is not None and metric is None:
            raise ValueError("keep needs a metric to rank by")
        if keep is not None and (isinstance(keep, bool) or keep < 1):
            raise ValueError(f"keep must be a positive integer, got {keep!r}")
        self.engine_name = engine_name
        self.metric = metric
        self.keep = keep

    def run(
        self, tasks: Sequence[Task], engines: EngineInput, scorers: Mapping[str, Scorer], rng: RngPlan
    ) -> list[CandidateSet]:
        """Run each task once and return its candidates.

        Args:
            tasks: Tasks to run, each once.
            engines: The engine (or mapping containing ``engine_name``) that runs the plan.
            scorers: Scorers applied to every task's candidates, by name; may be empty.
            rng: Random plan; each task draws from context ``(task_id, 0)``.
        """
        engine = resolve_engine(engines, self.engine_name)
        groups = [self._rollout(task, engine, rng) for task in tasks]
        scored = score_groups(groups, scorers)
        return [self._ranked(task, candidates, rng) for task, candidates in zip(tasks, scored, strict=True)]

    def _ranked(self, task: Task, candidates: list[Candidate], rng: RngPlan) -> CandidateSet:
        if self.metric is None or not candidates:
            return CandidateSet(task.task_id, candidates)
        selector = TopKSelector(self.keep or len(candidates))
        kept = keep_best(candidates, self.metric, selector, rng.context(task.task_id, "select"))
        return CandidateSet(task.task_id, kept, considered=len(candidates))

    def _rollout(self, task: Task, engine: Engine, rng: RngPlan) -> list[Candidate]:
        ctx = rng.context(task.task_id, 0)
        prepared = engine.prepare(task.batch)
        plan = engine.plan(task)
        state = engine.init_state(prepared, InitMode("noise", rows=self.rows), ctx)
        state = engine.advance(prepared, state, Segment(0, plan.num_steps), ctx)
        return assign_task(engine.readout(prepared, state), task)
