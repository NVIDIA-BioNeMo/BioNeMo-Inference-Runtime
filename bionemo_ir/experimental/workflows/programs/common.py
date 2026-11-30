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

"""Helpers every program, shipped or written outside the package, uses to name, score and keep candidates.

``assign_task`` and ``lineage`` name candidates, ``apply_scorers`` and ``score_groups`` run scorers over them,
``keep_best`` keeps the best by a metric, ``payload_batch`` hands a candidate to the next engine, and ``check_steps``
validates the steps a program acts at. A program that builds its own candidates calls these, so its ids, scores and
refusals follow the shipped convention.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from bionemo_ir.data.columns import CONDITIONING_COLUMN
from bionemo_ir.experimental.workflows.candidates import Candidate
from bionemo_ir.experimental.workflows.contracts import RngContext, Scorer, Selector, Task


def check_steps(steps: Sequence[int], *, name: str, minimum: int) -> list[int]:
    """Return ``steps`` as a list after checking that it holds integers from ``minimum`` up, each later than the last.

    ``BeamSearch`` validates its checkpoints and ``PopulationSearch`` its decision steps with it, so a program that acts
    at chosen steps refuses a bad list in the same words.

    Args:
        steps: The steps a program acts at.
        name: What the steps are called in the error, such as ``checkpoints``.
        minimum: The smallest step allowed: 1 when step 0 has nothing before it to act on, otherwise 0.

    Raises:
        ValueError: The list is empty, holds a value that is not an integer (a ``bool`` is not) or is below
            ``minimum``, or has a step that does not come after its predecessor.
    """
    values = list(steps)
    if (
        not values
        or any(isinstance(step, bool) or not isinstance(step, int) for step in values)
        or values[0] < minimum
        or any(later <= earlier for earlier, later in zip(values, values[1:], strict=False))
    ):
        raise ValueError(
            f"{name} must be {'positive' if minimum > 0 else 'non-negative'} integers and strictly increasing, got {values}"
        )
    return values


def assign_task(candidates: Sequence[Candidate], task: Task) -> list[Candidate]:
    """Name ``task`` and carry its conditioning and run provenance on every candidate that does not already."""
    return [candidate.in_task(task.task_id, task.conditioning, task.provenance) for candidate in candidates]


def lineage(task: Task, label: str, readout: Sequence[Candidate], provenance: Mapping[str, Any]) -> list[Candidate]:
    """Return ``readout`` renamed for lineage: ``{task}_{label}``, plus ``_{row}`` when a state holds several rows.

    Args:
        task: The task the candidates belong to.
        label: Where they came from within the task, such as a member index or a beam path.
        readout: Candidates an engine read out of one state.
        provenance: Entries added to each candidate's provenance, over the task's own and the engine's.
    """
    suffix = len(readout) > 1
    return [
        Candidate(
            candidate_id=f"{task.task_id}_{label}" + (f"_{row}" if suffix else ""),
            payload=candidate.payload,
            metrics=candidate.metrics,
            provenance={**task.provenance, **candidate.provenance, **provenance},
            task_id=task.task_id,
            conditioning=task.conditioning,
        )
        for row, candidate in enumerate(readout)
    ]


def apply_scorers(candidates: Sequence[Candidate], scorers: Mapping[str, Scorer]) -> list[Candidate]:
    """Run every scorer over ``candidates`` and fold returned metrics and refinements into copies."""
    scored = list(candidates)
    for name, scorer in scorers.items():
        result = scorer.score(scored)
        if len(result.metrics) != len(scored):
            raise ValueError(f"scorer {name!r} returned {len(result.metrics)} results for {len(scored)} candidates")
        if result.candidates is not None:
            if len(result.candidates) != len(scored):
                raise ValueError(
                    f"scorer {name!r} returned {len(result.candidates)} candidates for {len(scored)} inputs"
                )
            next_scored: list[Candidate] = []
            for original, refined, extra_metrics in zip(scored, result.candidates, result.metrics, strict=True):
                next_scored.append(
                    replace(
                        refined,
                        metrics={**original.metrics, **refined.metrics, **extra_metrics},
                        provenance={**original.provenance, **refined.provenance},
                        task_id=refined.task_id if refined.task_id is not None else original.task_id,
                        conditioning=refined.conditioning or original.conditioning,
                    )
                )
            scored = next_scored
        else:
            scored = [c.with_metrics(m) for c, m in zip(scored, result.metrics, strict=True)]
        if result.provenance is not None:
            scored = [
                c.with_provenance(extra) if extra else c for c, extra in zip(scored, result.provenance, strict=True)
            ]
    return scored


def score_groups(groups: Sequence[Sequence[Candidate]], scorers: Mapping[str, Scorer]) -> list[list[Candidate]]:
    """Score candidates across all tasks in one batch per scorer, preserving task groups."""
    if not scorers:
        return [list(group) for group in groups]
    flat = [candidate for group in groups for candidate in group]
    if not flat:
        return [[] for _ in groups]
    scored = apply_scorers(flat, scorers)
    grouped: list[list[Candidate]] = []
    offset = 0
    for group in groups:
        size = len(group)
        grouped.append(scored[offset : offset + size])
        offset += size
    return grouped


def keep_best(candidates: Sequence[Candidate], metric: str, selector: Selector, ctx: RngContext) -> list[Candidate]:
    """Return the candidates ``selector`` keeps when it ranks them by ``metric``; a candidate without it ranks last.

    Args:
        candidates: The scored candidates.
        metric: Metric the selector maximizes.
        selector: Rule that keeps members.
        ctx: Context the selector draws from; ``TopKSelector`` draws nothing.
    """
    scores = [c.metrics.get(metric, -math.inf) for c in candidates]
    return [candidates[i] for i in selector.select(scores, None, ctx).indices]


def payload_batch(payload: Any, conditioning: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    """Return ``payload`` as the batch of the next engine, carrying ``conditioning``.

    A mapping payload is the batch. Any other payload sits under ``key``.
    """
    if isinstance(payload, Mapping):
        if conditioning and CONDITIONING_COLUMN not in payload:
            return {**payload, CONDITIONING_COLUMN: dict(conditioning)}
        return payload
    batch: dict[str, Any] = {key: payload}
    if conditioning:
        batch[CONDITIONING_COLUMN] = dict(conditioning)
    return batch
