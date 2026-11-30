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

"""``PopulationSearch``: beam search, FK steering and SMC as one program over the rows of one state.

The population is the rows of one state. The program advances it to a decision step, evaluates the rows, lets a selector
choose the parents, and applies them with ``State.select``. The three algorithms differ in parameters only:

==============  ===================  ==============  ====================  ==========================
algorithm       decision steps       lookahead       score                 selector
==============  ===================  ==============  ====================  ==========================
beam search     ``steps`` (a list)   ``rollout``     ``level``             ``TopKSelector``
FK steering     ``steps`` (a list)   ``rollout``     ``level``             ``MultinomialSelector``
SMC             ``window`` on an     ``clean``       ``difference``        ``StratifiedResampler``
                axis of the plan
==============  ===================  ==============  ====================  ==========================

* ``rollout`` evaluates a copy of the state advanced to the end of the plan, and ``clean`` the clean prediction the state
  carries. A decision at the end of the plan evaluates the state itself.
* ``level`` hands the selector the metric of the evaluated rows. ``difference`` keeps the running log weights
  ``log_w += reward - previous reward`` (float32, as upstream's SMC computes them; the previous reward is that of the step
  before, and 0 when that step was not a decision) and hands the selector ``log_w``. A selector that returns
  ``Parents.weights = None`` says the kept rows are equally weighted, and the log weights restart at zero.
* A resampling selector may fill ``Parents.info`` (the effective sample size). The program records it with the decision in
  ``CandidateSet.info["trail"]``.

Draws, per task in order, from the keys the plan resolves (a compat plan collapses all of them to one stream, so only the
order matters): ``init_state`` from ``(task_id, "init")``; at decision ``k``: the branching advance from
``(task_id, k, "advance")``, the lookahead advance from ``(task_id, k, "lookahead")`` (``rollout`` only, not at the plan's
end), the selector from ``(task_id, k, "select")``. Scoring and read-outs draw nothing.

An engine that serves a window publishes the axis in its plan: ``Plan.data[axis]`` holds ``num_steps + 1`` values.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Literal

import torch

from bionemo_ir.experimental.workflows.candidates import Candidate, CandidateSet
from bionemo_ir.experimental.workflows.contracts import (
    Capabilities,
    Engine,
    EngineInput,
    InitMode,
    Plan,
    Program,
    Scorer,
    Segment,
    Selector,
    Task,
    check_capabilities,
    resolve_engine,
)
from bionemo_ir.experimental.workflows.programs.common import apply_scorers, check_steps, lineage
from bionemo_ir.experimental.workflows.rng import RngPlan


class _Lineage:
    """Where each row came from, as indices; upstream's tag string is written only for the rows that are returned.

    ``bounds[k]`` is the segment decision ``k`` advanced, ``picked[k]`` the rows (of the branched population) it kept. A tag
    is ``{tag}_orig0[_bm{b}]`` plus ``-s{start}to{end}br{j}`` per decision, as upstream's ``metadata_tag``.
    """

    def __init__(self, tag: str, n_branch: int) -> None:
        self.tag, self.n_branch = tag, n_branch
        self.n0: int | None = None  # the initial population: the engine may choose it, so the first read-out says
        self.bounds: list[tuple[int, int]] = []
        self.picked: list[list[int]] = []

    def name(self, row: int, k: int) -> str:
        """Return the tag of ``row`` among the branched rows of decision ``k``."""
        path = []
        for j in range(k, -1, -1):
            path.append(f"-s{self.bounds[j][0]}to{self.bounds[j][1]}br{row % self.n_branch}")
            row //= self.n_branch
            if j:
                row = self.picked[j - 1][row]
        return f"{self.tag}_orig0" + (f"_bm{row}" if self.n0 and self.n0 > 1 else "") + "".join(reversed(path))

    def rows(
        self, candidates: Sequence[Candidate], task: Task, k: int, stem: str, extra: Mapping[str, Any]
    ) -> list[Candidate]:
        """Name the read-out of decision ``k``'s branched rows: ids ``{task}_{stem}_{row}``, the tag in the provenance."""
        named = lineage(task, stem, candidates, extra)
        return [c.with_provenance({"tag": self.name(row, k)}) for row, c in enumerate(named)]

    def final(self, candidates: Sequence[Candidate], task: Task) -> list[Candidate]:
        """Name the survivors of the last decision."""
        named = lineage(task, "final", candidates, {"sample_type": "final"})
        last = len(self.bounds) - 1
        return [
            c.with_provenance({"tag": self.name(row, last), "parent": row})
            for c, row in zip(named, self.picked[-1], strict=True)
        ]


class PopulationSearch(Program):
    """Steer the rows of one state: advance to a decision step, evaluate the rows, let a selector choose the parents.

    ``rows`` rows start from noise (``None`` leaves the count to the engine, which reads it from the task, such as an
    ensemble size). At each decision every row is branched ``n_branch`` times (``State.select`` with duplicates, replica
    major, like upstream), all rows advance together to the decision step, the evaluated rows are scored by the workflow's
    scorers, and the selector's parents continue. The result is the survivors of the decision at the end of the plan, decoded
    and scored again as one batch, then (with ``keep_lookahead``) every evaluated row, then (with ``save_intermediates``) the
    decoded branches before the end.

    Args:
        selector: Chooses the parents at every decision but the last.
        metric: Metric of the scored rows that the selector acts on (``scorer.metric``).
        steps: Decision steps, strictly increasing and no later than the plan's end. The plan's end is always a decision
            (the run stops there and the final selector acts), so a list that stops short gets it appended. Give this or
            ``window``.
        window: ``(start, end)`` on the plan's ``axis``: decide at every step ``i`` with ``start >= axis[i] >= end``, and at
            the plan's end.
        axis: Key of ``Plan.data`` that holds ``num_steps + 1`` values of the axis, such as ``"diffusion_time"``;
            needed with ``window``.
        rows: Rows in the initial population; needed to branch.
        n_branch: Children per row before each advance.
        lookahead: ``rollout`` or ``clean``, see the module docstring. ``clean`` needs ``carries_aux_state``.
        score: ``level`` or ``difference``, see the module docstring. ``difference`` needs a finite ``metric`` on every row.
        final_selector: Chooses at the decision at the plan's end; defaults to ``selector``.
        keep_lookahead: Also return every evaluated row (``sample_type="lookahead"``).
        reward_threshold: Drop kept lookahead rows with ``metric`` at or below this value.
        save_intermediates: Also return the decoded branches of every decision before the end (unscored).
        tag: Prefix of the lineage tags.
        engine_name: Named engine slot to drive.
    """

    def __init__(
        self,
        selector: Selector,
        metric: str,
        *,
        steps: Sequence[int] | None = None,
        window: tuple[float, float] | None = None,
        axis: str | None = None,
        rows: int | None = None,
        n_branch: int = 1,
        lookahead: Literal["rollout", "clean"] = "rollout",
        score: Literal["level", "difference"] = "level",
        final_selector: Selector | None = None,
        keep_lookahead: bool = False,
        reward_threshold: float | None = None,
        save_intermediates: bool = False,
        tag: str = "beam",
        engine_name: str | None = None,
    ) -> None:
        if (steps is None) == (window is None):
            raise ValueError("give exactly one of steps and window")
        if steps is not None:
            steps = check_steps(steps, name="steps", minimum=0)
        if window is not None and not 0.0 <= window[1] <= window[0] <= 1.0:
            raise ValueError(
                f"Steering time window invalid: need 0.0 <= end ({window[1]}) <= start ({window[0]}) <= 1.0"
            )
        if window is not None and axis is None:
            raise ValueError("a window needs an axis: the key of Plan.data that holds the values it reads")
        if (rows is not None and rows < 1) or n_branch < 1:
            raise ValueError("rows and n_branch must be at least 1")
        if n_branch > 1 and rows is None:
            raise ValueError("branching needs rows")
        if lookahead not in ("rollout", "clean") or score not in ("level", "difference"):
            raise ValueError(
                f"lookahead is rollout or clean, score is level or difference; got {lookahead!r}, {score!r}"
            )
        self.selector, self.metric = selector, metric
        self.final_selector = selector if final_selector is None else final_selector
        self.steps, self.window, self.axis = steps, window, axis
        self.rows, self.n_branch, self.lookahead, self.score = rows, n_branch, lookahead, score
        self.keep_lookahead, self.reward_threshold, self.save_intermediates = (
            keep_lookahead,
            reward_threshold,
            save_intermediates,
        )
        self.tag, self.engine_name = tag, engine_name
        self.requires = Capabilities(
            segmentable=True, branchable=True, batched=True, context_rng=True, carries_aux_state=lookahead == "clean"
        )

    def run(
        self, tasks: Sequence[Task], engines: EngineInput, scorers: Mapping[str, Scorer], rng: RngPlan
    ) -> list[CandidateSet]:
        """Return, per task, the survivors (then the optional lookahead rows and intermediates) and the trail."""
        check_capabilities(engines, self)  # build_workflow checks too; a direct run would fail inside State.select
        engine = resolve_engine(engines, self.engine_name)
        return [self._search(task, engine, scorers, rng) for task in tasks]

    def _decisions(self, plan: Plan) -> list[int]:
        if self.steps is not None:
            if self.steps[-1] > plan.num_steps:
                raise ValueError(
                    f"the last decision step ({self.steps[-1]}) is beyond the plan's end ({plan.num_steps})"
                )
            return [*self.steps, plan.num_steps] if self.steps[-1] < plan.num_steps else list(self.steps)
        axis = plan.data.get(self.axis)
        if axis is None or len(axis) != plan.num_steps + 1:
            raise ValueError(
                f"a window needs the engine's plan to publish Plan.data[{self.axis!r}] ({plan.num_steps + 1} values)"
            )
        start, end = self.window
        return [i for i in range(plan.num_steps) if start >= axis[i] >= end] + [plan.num_steps]

    def _reward(self, scored: Sequence[Candidate], device: torch.device) -> torch.Tensor:
        values = [c.metrics.get(self.metric) for c in scored]
        if any(v is None for v in values):
            raise ValueError(
                f"scorers gave no metric {self.metric!r}; the evaluated rows carry {sorted(scored[0].metrics)}"
            )
        reward = torch.tensor([float(v) for v in values], dtype=torch.float32, device=device)
        if not torch.isfinite(reward).all():
            raise ValueError(f"metric {self.metric!r} is not finite for some rows")
        return reward

    def _search(self, task: Task, engine: Engine, scorers: Mapping[str, Scorer], rng: RngPlan) -> CandidateSet:
        prepared, plan, key = engine.prepare(task.batch), engine.plan(task), task.task_id
        steps = self._decisions(plan)
        state = engine.init_state(prepared, InitMode("noise", rows=self.rows), rng.context(key, "init"))
        lin = _Lineage(self.tag, self.n_branch)
        n, start, considered = self.rows, 0, 0
        log_w = previous = 0.0  # score="difference": the running log weights and the reward of the previous decision
        kept_lookahead, intermediates, trail = [], [], []
        for k, end in enumerate(steps):
            last = end == plan.num_steps
            if self.n_branch > 1:
                branch_index = [b for b in range(n) for _ in range(self.n_branch)]
                state = state.select(branch_index)
                if self.score == "difference":
                    if isinstance(log_w, torch.Tensor):
                        log_w = log_w[torch.as_tensor(branch_index, device=log_w.device)]
                    if isinstance(previous, torch.Tensor):
                        previous = previous[torch.as_tensor(branch_index, device=previous.device)]
            lin.bounds.append((start, end))
            state = engine.advance(prepared, state, Segment(start, end), rng.context(key, k, "advance"))
            if self.lookahead == "clean" and not last:
                evaluated = engine.readout(prepared, state, what="clean")
            else:
                rollout = (
                    state
                    if last
                    else engine.advance(prepared, state, Segment(end, plan.num_steps), rng.context(key, k, "lookahead"))
                )
                evaluated = engine.readout(prepared, rollout)
                rollout = None  # the rolled-out state is not needed again: free it before the next advance
            lin.n0 = lin.n0 or len(evaluated) // self.n_branch
            if self.save_intermediates and not last:
                extra = {"checkpoint": k, "step": end, "sample_type": "intermediate"}
                intermediates += lin.rows(engine.readout(prepared, state), task, k, f"c{k}i", extra)
            scored = apply_scorers(lineage(task, f"c{k}r", evaluated, {"checkpoint": k, "step": end}), scorers)
            considered += len(scored)
            levels = [c.metrics.get(self.metric, -math.inf) for c in scored]
            if self.keep_lookahead:  # a tag costs a walk up the lineage, so only the rows that are returned get one
                kept_lookahead += [
                    replace(
                        c,
                        candidate_id=f"{c.candidate_id}_lookahead",
                        provenance={**c.provenance, "tag": lin.name(row, k), "sample_type": "lookahead"},
                    )
                    for row, (c, level) in enumerate(zip(scored, levels, strict=True))
                    if self.reward_threshold is None or level > self.reward_threshold
                ]
            ctx = rng.context(key, k, "select")
            if self.score == "level":
                seen = levels
            else:
                reward = self._reward(scored, ctx.generator.device)
                # A step that is not a decision has reward 0, as in upstream: after a gap the increment is the full reward.
                log_w = log_w + reward - (previous if k and steps[k - 1] == end - 1 else 0.0)
                seen = log_w.tolist()
            parents = (self.final_selector if last else self.selector).select(seen, None, ctx)
            indices = list(parents.indices)
            moved = indices != list(range(len(scored)))
            trail.append({"step": end, "moved": moved, **parents.info})
            if moved:
                state = state.select(indices)
            if self.score == "difference":
                if moved:
                    index = torch.as_tensor(indices, device=reward.device)
                    reward, log_w = reward[index], log_w[index]
                previous = reward
                if parents.weights is None:
                    log_w = 0.0  # equally weighted again: the log weights restart
            lin.picked.append(indices)
            n, start = len(indices), end
        # Decode the survivors again as one batch, like upstream's final formatting and re-scoring (a row decoded inside a batch
        # of rows * n_branch differs from the same row alone at the last bits).
        finals = apply_scorers(lin.final(engine.readout(prepared, state), task), scorers)
        return CandidateSet(
            task.task_id, [*finals, *kept_lookahead, *intermediates], considered=considered, info={"trail": trail}
        )


__all__ = ["PopulationSearch"]
