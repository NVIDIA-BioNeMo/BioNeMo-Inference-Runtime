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

"""``Rounds``: repeat an inner program up to ``max_rounds`` with optional early stopping."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace

from bionemo_ir.experimental.workflows.candidates import Candidate, CandidateSet
from bionemo_ir.experimental.workflows.contracts import (
    Capabilities,
    EngineInput,
    Program,
    Scorer,
    Task,
)
from bionemo_ir.experimental.workflows.programs.common import keep_best
from bionemo_ir.experimental.workflows.programs.selectors import TopKSelector
from bionemo_ir.experimental.workflows.rng import RngPlan


class Rounds(Program):
    """Run an inner ``program`` across rounds per task with optional acceptance and early stop.

    Each round runs active tasks under ``rng.scoped("round", r)``, so tasks that finish early in
    keyed mode do not alter draws for remaining tasks. When ``max_rounds > 1`` and the inner
    program drives an engine, ``context_rng`` is added to its requirements so rounds vary.

    Args:
        program: Inner program executed on each round.
        max_rounds: Maximum number of rounds per task (at least 1).
        metric: Metric checked against ``threshold`` and/or ranked when ``keep`` is set.
        threshold: Minimum finite value of ``metric`` for a candidate to count as accepted.
        min_accepted: Stop a task early once at least this many candidates are accepted.
        keep: Optional cap keeping only the top ``keep`` candidates per task by ``metric``.
        accept: Optional custom acceptance predicate overriding ``threshold``.
    """

    def __init__(
        self,
        program: Program,
        max_rounds: int,
        metric: str | None = None,
        threshold: float | None = None,
        min_accepted: int = 1,
        keep: int | None = None,
        accept: Callable[[Candidate], bool] | None = None,
    ) -> None:
        if max_rounds < 1:
            raise ValueError("max_rounds must be at least 1")
        if min_accepted < 1:
            raise ValueError("min_accepted must be at least 1")
        if keep is not None and keep < 1:
            raise ValueError("keep must be at least 1")
        if accept is not None and threshold is not None:
            raise ValueError("pass either accept or threshold, not both")
        if threshold is not None:
            if not metric:
                raise ValueError("threshold requires metric to be set")
            if isinstance(threshold, bool) or not math.isfinite(threshold):
                raise ValueError(f"threshold must be finite, got {threshold}")
        if keep is not None and not metric:
            raise ValueError("keep requires metric to be set")

        self.program = program
        self.max_rounds = max_rounds
        self.metric = metric
        self.threshold = threshold
        self.min_accepted = min_accepted
        self.keep = keep
        self.accept = accept

        inner_multi = program.required_engines()
        if inner_multi is not None:
            if not inner_multi:
                self._requires_engines: Mapping[str, Capabilities] | None = {}
                self.requires = Capabilities()
            elif max_rounds > 1:
                self._requires_engines = {
                    slot: caps.merged_with(Capabilities(context_rng=True)) for slot, caps in inner_multi.items()
                }
                self.requires = Capabilities()
            else:
                self._requires_engines = dict(inner_multi)
                self.requires = Capabilities()
        else:
            self._requires_engines = None
            self.engine_name = program.engine_name
            self.requires = (
                program.requires.merged_with(Capabilities(context_rng=True)) if max_rounds > 1 else program.requires
            )

    def required_engines(self) -> Mapping[str, Capabilities] | None:
        """Forward multi- or zero-engine requirements from ``program``, or ``None``."""
        return dict(self._requires_engines) if self._requires_engines is not None else None

    def run(
        self,
        tasks: Sequence[Task],
        engines: EngineInput,
        scorers: Mapping[str, Scorer],
        rng: RngPlan,
    ) -> list[CandidateSet]:
        """Run rounds until each task meets its acceptance count or reaches ``max_rounds``."""
        if not tasks:
            return []

        filtering = self.accept is not None or self.threshold is not None
        active = list(range(len(tasks)))
        pool: list[list[Candidate]] = [[] for _ in tasks]
        accepted: list[list[Candidate]] = [[] for _ in tasks]
        considered = [0] * len(tasks)
        errors: list[str | None] = [None] * len(tasks)

        for round_idx in range(self.max_rounds):
            if not active:
                break
            round_sets = self.program.run(
                [tasks[i] for i in active],
                engines,
                scorers,
                rng.scoped("round", round_idx),
            )
            next_active: list[int] = []
            for task_idx, cs in zip(active, round_sets, strict=True):
                considered[task_idx] += cs.considered
                errors[task_idx] = cs.error
                for cand in cs.candidates:
                    cid = f"{cand.candidate_id}_r{round_idx}" if self.max_rounds > 1 else cand.candidate_id
                    tagged = replace(cand, candidate_id=cid, provenance={**cand.provenance, "round": round_idx})
                    pool[task_idx].append(tagged)
                    if self._is_accepted(tagged):
                        accepted[task_idx].append(tagged)
                if not filtering or len(accepted[task_idx]) < self.min_accepted:
                    next_active.append(task_idx)
            active = next_active

        selector = TopKSelector(self.keep) if self.keep is not None else None
        results: list[CandidateSet] = []
        for idx, task in enumerate(tasks):
            kept = accepted[idx] if filtering else pool[idx]
            if selector is not None and kept:
                assert self.metric is not None
                kept = keep_best(kept, self.metric, selector, rng.context(task.task_id, "rounds_select"))
            results.append(
                CandidateSet(task.task_id, kept, considered=considered[idx], error=None if kept else errors[idx])
            )
        return results

    def _is_accepted(self, candidate: Candidate) -> bool:
        if self.accept is not None:
            return bool(self.accept(candidate))
        if self.threshold is not None:
            assert self.metric is not None
            value = candidate.metrics.get(self.metric)
            if isinstance(value, bool) or not isinstance(value, int | float):
                return False
            scalar = float(value)
            return math.isfinite(scalar) and scalar >= self.threshold
        return True
