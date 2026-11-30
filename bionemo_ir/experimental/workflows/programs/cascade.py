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

"""``Cascade``: multi-step funnel composing named engines, scorers and inner programs."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import overload

from bionemo_ir.experimental.workflows.candidates import Candidate, CandidateSet
from bionemo_ir.experimental.workflows.contracts import (
    DEFAULT_ENGINE_NAME,
    Capabilities,
    EngineInput,
    Program,
    Scorer,
    Task,
    resolve_engine,
)
from bionemo_ir.experimental.workflows.programs.common import payload_batch
from bionemo_ir.experimental.workflows.rng import RngPlan
from bionemo_ir.logger import logger

TaskMapper = Callable[[Candidate, Task], Task]
_TASK_MAPPERS: dict[str, TaskMapper] = {}


@overload
def register_task_mapper(name: str, mapper: None = None) -> Callable[[TaskMapper], TaskMapper]: ...


@overload
def register_task_mapper(name: str, mapper: TaskMapper) -> TaskMapper: ...


def register_task_mapper(
    name: str, mapper: TaskMapper | None = None
) -> TaskMapper | Callable[[TaskMapper], TaskMapper]:
    """Register a hand-off by ``name``, so a :class:`~.specs.CascadeStepSpec` can carry it as data.

    A hand-off turns a kept candidate of the previous step, and the task it came from, into the task of the next
    engine-driving step. Call it as ``register_task_mapper("name", fn)``, or use it as a decorator.

    Raises:
        ValueError: ``name`` is empty or another hand-off already holds it.
        TypeError: ``mapper`` is not callable.
    """
    if not name:
        raise ValueError("a task mapper needs a name")
    if mapper is None:
        return partial(register_task_mapper, name)
    if not callable(mapper):
        raise TypeError(f"a task mapper must be callable, got {type(mapper).__name__}")
    existing = _TASK_MAPPERS.get(name)
    if existing is not None and existing is not mapper:
        raise ValueError(f"task mapper {name!r} is already registered")
    _TASK_MAPPERS[name] = mapper
    return mapper


def task_mapper(name: str) -> TaskMapper:
    """Return the hand-off registered under ``name``."""
    try:
        return _TASK_MAPPERS[name]
    except KeyError:
        raise ValueError(f"unknown task mapper {name!r}; known: {sorted(_TASK_MAPPERS)}") from None


@dataclass(frozen=True)
class CascadeStep:
    """One stage in a :class:`Cascade` funnel.

    Attributes:
        name: Unique step label, also used to scope keyed RNG streams.
        program: Inner policy to execute at this step.
        engine: Named engine slot passed to ``program`` (defaults to ``program.engine_name`` or
            ``"default"``; ignored for zero-engine steps such as ``Rescore``).
        scorer_names: The outer ``scorers`` this step applies, by name. A step applies the scorers it names and no
            others, so a scorer that costs something, such as a relaxation, runs where the funnel wants it.
        scorers: Optional step-local scorers merged after any selected outer scorers.
        to_task: Optional adapter turning a kept candidate from the previous step and its original
            task into a :class:`Task` for an engine-driving step. The default hands the candidate's payload
            over as the whole batch, which fits a step that refolds or rescores what the last step made; a step
            that also needs what the original task carried (an embedding, a target) supplies its own.
        metric_prefix: Prefix for the metrics an engine-driving step after the first adds to a kept candidate,
            written ``{prefix}.{name}``. Without one, a metric the step produces replaces the same name from an
            earlier step, and the cascade logs the replacement once per step. The first step and a scorer already
            name their metrics.
    """

    name: str
    program: Program
    engine: str | None = None
    scorer_names: Sequence[str] = ()
    scorers: Mapping[str, Scorer] | None = None
    to_task: TaskMapper | None = None
    metric_prefix: str | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("CascadeStep name must not be empty")


@register_task_mapper("payload")
def _default_to_task(candidate: Candidate, origin: Task) -> Task:
    conditioning = candidate.conditioning or origin.conditioning
    return Task(
        task_id=candidate.candidate_id,
        batch=payload_batch(candidate.payload, conditioning, "payload"),
        candidates=(candidate,),
        conditioning=conditioning,
        provenance=origin.provenance,
    )


def _child_id(task_id: str, child_id: str) -> str:
    """Return a child's id, unique among the siblings of a request.

    ``BestOfN``, ``Partial`` and ``BeamSearch`` name a child after the task it ran, so their ids pass unchanged.
    ``SinglePass`` keeps the engine's own id (``"0"``), which every task shares, so it gets the task's id in front.
    """
    return child_id if child_id.startswith(f"{task_id}_") else f"{task_id}_{child_id}"


def _merge_metrics(parent: Candidate, child: Candidate, prefix: str | None, replaced: set[str]) -> dict[str, float]:
    """Return the parent's metrics with the child's added, under ``prefix`` when there is one.

    A name that overwrites a different value goes into ``replaced``.
    """
    merged = dict(parent.metrics)
    for key, value in child.metrics.items():
        name = key if prefix is None else f"{prefix}.{key}"
        if name in merged and merged[name] != value:
            replaced.add(name)
        merged[name] = value
    return merged


class Cascade(Program):
    """Run a sequence of inner programs, threading kept (and refined) candidates forward.

    Each step runs under a step-scoped RNG plan (``rng.scoped("cascade", step.name)``), keeping
    compat draw order intact while isolating keyed streams across steps. Zero-engine steps
    (such as ``Rescore``) evaluate all candidates currently kept for each task; engine-driving steps
    after step 0 expand each kept candidate into a task and regroup results under the original
    ``task_id``.

    A step applies the scorers it names in ``scorer_names`` and none else, so an analysis scorer never runs on a
    candidate that is only a backbone unless the funnel says so. A step that ranks by a scorer's metric must name
    that scorer. A kept child is named after the task that made it (see :func:`_child_id`).

    Args:
        steps: Ordered steps, either :class:`CascadeStep` instances or ``(name, program)`` pairs.
    """

    def __init__(self, steps: Sequence[CascadeStep | tuple[str, Program]]) -> None:
        normalized: list[CascadeStep] = [
            step if isinstance(step, CascadeStep) else CascadeStep(step[0], step[1]) for step in steps
        ]
        if not normalized:
            raise ValueError("Cascade needs at least one step")
        names = [step.name for step in normalized]
        if len(set(names)) != len(names):
            raise ValueError("Cascade step names must be distinct")
        self.steps: tuple[CascadeStep, ...] = tuple(normalized)
        self._requires_engines = self._compute_requires_engines()
        self.requires = (
            self._requires_engines[DEFAULT_ENGINE_NAME]
            if set(self._requires_engines) == {DEFAULT_ENGINE_NAME}
            else Capabilities()
        )

    def _compute_requires_engines(self) -> dict[str, Capabilities]:
        req_map: dict[str, Capabilities] = {}
        for step in self.steps:
            multi = step.program.required_engines()
            if multi is not None:
                for slot, caps in multi.items():
                    req_map[slot] = req_map[slot].merged_with(caps) if slot in req_map else caps
            else:
                slot = step.engine or step.program.engine_name or DEFAULT_ENGINE_NAME
                caps = step.program.requires
                req_map[slot] = req_map[slot].merged_with(caps) if slot in req_map else caps
        return req_map

    def required_engines(self) -> Mapping[str, Capabilities]:
        """Return required capabilities per named engine slot across all steps."""
        return dict(self._requires_engines)

    def run(
        self,
        tasks: Sequence[Task],
        engines: EngineInput,
        scorers: Mapping[str, Scorer],
        rng: RngPlan,
    ) -> list[CandidateSet]:
        """Execute every step in order and return one :class:`CandidateSet` per input task."""
        orig_tasks = list(tasks)
        current_groups: list[list[Candidate]] = [[] for _ in orig_tasks]
        considered = [0] * len(orig_tasks)
        errors: list[str | None] = [None] * len(orig_tasks)

        for step_index, step in enumerate(self.steps):
            step_rng = rng.scoped("cascade", step.name)
            step_scorers = self._step_scorers(step, scorers)
            step_engines = self._step_engines(step, engines)
            multi = step.program.required_engines()

            if step_index == 0:
                step_sets = step.program.run(orig_tasks, step_engines, step_scorers, step_rng)
                for idx, cs in enumerate(step_sets):
                    considered[idx] += cs.considered
                    if cs.error is not None:
                        errors[idx] = cs.error
                    current_groups[idx] = list(cs.candidates)
                continue

            if multi == {}:
                rescore_tasks = [
                    Task(
                        task_id=orig.task_id,
                        batch=orig.batch,
                        candidates=current_groups[idx],
                        conditioning=orig.conditioning,
                        provenance=orig.provenance,
                    )
                    for idx, orig in enumerate(orig_tasks)
                ]
                step_sets = step.program.run(rescore_tasks, None, step_scorers, step_rng)
                for idx, cs in enumerate(step_sets):
                    considered[idx] += cs.considered
                    if cs.error is not None:
                        errors[idx] = cs.error
                    current_groups[idx] = list(cs.candidates)
                continue

            expanded_tasks: list[Task] = []
            parents: list[tuple[int, Candidate]] = []
            adapter = step.to_task or _default_to_task
            for idx, orig in enumerate(orig_tasks):
                for cand in current_groups[idx]:
                    task = adapter(cand, orig)
                    expanded_tasks.append(replace(task, provenance={**orig.provenance, **task.provenance}))
                    parents.append((idx, cand))

            next_groups: list[list[Candidate]] = [[] for _ in orig_tasks]
            if expanded_tasks:
                replaced: set[str] = set()
                step_sets = step.program.run(expanded_tasks, step_engines, step_scorers, step_rng)
                for (orig_idx, parent_cand), task, cs in zip(parents, expanded_tasks, step_sets, strict=True):
                    considered[orig_idx] += cs.considered
                    if cs.error is not None and errors[orig_idx] is None:
                        errors[orig_idx] = cs.error
                    origin_task = orig_tasks[orig_idx]
                    for child in cs.candidates:
                        next_groups[orig_idx].append(
                            replace(
                                child,
                                candidate_id=_child_id(task.task_id, child.candidate_id),
                                metrics=_merge_metrics(parent_cand, child, step.metric_prefix, replaced),
                                provenance={**parent_cand.provenance, **child.provenance},
                                task_id=origin_task.task_id,
                                conditioning=child.conditioning or parent_cand.conditioning or origin_task.conditioning,
                            )
                        )
                if replaced:
                    logger.warning(
                        f"Cascade step {step.name!r} replaced metrics {sorted(replaced)} of its parents; "
                        "set metric_prefix on the step to keep both"
                    )
            current_groups = next_groups

        return [
            CandidateSet(orig.task_id, group, considered=total, error=err)
            for orig, group, total, err in zip(orig_tasks, current_groups, considered, errors, strict=True)
        ]

    @staticmethod
    def _step_scorers(step: CascadeStep, outer: Mapping[str, Scorer]) -> dict[str, Scorer]:
        missing = [name for name in step.scorer_names if name not in outer]
        if missing:
            raise ValueError(
                f"Cascade step {step.name!r} references unknown scorer(s) {missing}; available: {sorted(outer)}"
            )
        selected = {name: outer[name] for name in step.scorer_names}
        if step.scorers:
            selected.update(step.scorers)
        return selected

    @staticmethod
    def _step_engines(step: CascadeStep, engines: EngineInput) -> EngineInput:
        multi = step.program.required_engines()
        if multi == {}:
            return None
        if multi is not None:
            return engines
        if step.program.engine_name is not None:
            if step.engine is not None and step.engine != step.program.engine_name:
                return {step.program.engine_name: resolve_engine(engines, step.engine)}
            return engines
        if step.engine is not None:
            return resolve_engine(engines, step.engine)
        return engines
