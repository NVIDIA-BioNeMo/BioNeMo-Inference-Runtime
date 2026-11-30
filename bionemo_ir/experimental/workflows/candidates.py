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
"""Candidates and candidate sets: what a program returns."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from bionemo_ir.data.columns import RANDOM_SEED_COLUMN, RNG_MODE_COLUMN, SAMPLING_SEED_ARG, STAGE_TIMING_COLUMN

#: Provenance keys the program stage records on every candidate it keeps: the seed the run was rooted at (the
#: request's, or the one it drew), and how its plan drew (``keyed`` or ``compat``). A scorer or a replay reads them back.
SEED_PROVENANCE = "seed"
RNG_MODE_PROVENANCE = "rng_mode"

#: The provenance entries a flat row keeps as scalar columns, by provenance key: what a candidate needs to be replayed. A
#: writer that returns Arrow rows cannot hold the candidate list, so it keeps these for the candidate it describes.
PROVENANCE_COLUMNS: Mapping[str, str] = {
    SEED_PROVENANCE: RANDOM_SEED_COLUMN,
    RNG_MODE_PROVENANCE: RNG_MODE_COLUMN,
    SAMPLING_SEED_ARG: SAMPLING_SEED_ARG,
}

#: The key of ``CandidateSet.info`` that holds the run's timings, and the row columns it is read from: the model slot's
#: wall time (``time_taken``), the engine's own forward time (``model_inference_time``, and
#: ``model_inference_time_samples`` for an engine that times each sample) and the seconds of every stage
#: (``stage_timing_s``). They belong to the run, not to one candidate, so a request that kept several has them here.
TIMING_INFO_KEY = "timing"
TIMING_COLUMNS = ("time_taken", "model_inference_time", "model_inference_time_samples", STAGE_TIMING_COLUMN)


def stage_seconds(timing: Mapping[str, Any], *stages: str) -> float:
    """Return the seconds ``stages`` took in a run, summed, from its ``info["timing"]``.

    ``stage_timing_s`` is keyed by the class name of each stage's UDF (``ParserUDF``, ``TokenizerUDF``,
    ``FeatureGeneratorUDF``, ``WriterUDF``, ``DesignReaderUDF``, ...), except the model slot, which is keyed by its
    adapter's ``timing_key`` (``FoldingEngine``). A dictionary lookup with a default turns a wrong guess, such as the
    stage name ``ParserStage``, into zero seconds. This raises instead.

    Args:
        timing: The ``info["timing"]`` of a :class:`CandidateSet`.
        *stages: The keys of ``stage_timing_s`` to add up.

    Raises:
        KeyError: ``timing`` holds no ``stage_timing_s``, or one of ``stages`` is not a key of it. The message lists
            the keys that are.
    """
    seconds = timing.get(STAGE_TIMING_COLUMN)
    if not isinstance(seconds, Mapping):
        raise KeyError(f"the run's timing holds no {STAGE_TIMING_COLUMN!r}: its keys are {sorted(timing)}")
    missing = [stage for stage in stages if stage not in seconds]
    if missing:
        raise KeyError(f"no stage timing for {missing}: {STAGE_TIMING_COLUMN!r} is keyed by {sorted(seconds)}")
    return float(sum(seconds[stage] for stage in stages))


def provenance_columns(provenance: Mapping[str, Any]) -> dict[str, Any]:
    """Return the scalar columns a flat row keeps for a candidate with this ``provenance``."""
    return {column: provenance[key] for key, column in PROVENANCE_COLUMNS.items() if provenance.get(key) is not None}


def provenance_from_columns(row: Mapping[str, Any]) -> dict[str, Any]:
    """Return the provenance a flat row describes through its columns: the inverse of :func:`provenance_columns`."""
    return {key: row[column] for key, column in PROVENANCE_COLUMNS.items() if row.get(column) is not None}


@dataclass(frozen=True)
class Candidate:
    """One result of a workflow: a structure or pose, its metrics and where it came from.

    Attributes:
        candidate_id: Stable id, ``{task}_{member}`` by default, for lineage and resume.
        payload: The engine's output, such as coordinates or a structure record.
        metrics: Scalar metrics added by scorers and engine heads.
        provenance: Seed key, config hash, checkpoint identity and the like.
        task_id: The task this candidate belongs to. ``None`` until a program assigns it.
        conditioning: The conditioning record of that task, such as a target chain, so that a
            scorer like a refolding oracle can use it.
    """

    candidate_id: str
    payload: Any = None
    metrics: Mapping[str, float] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)
    task_id: str | None = None
    conditioning: Mapping[str, Any] = field(default_factory=dict)

    @property
    def request_id(self) -> str:
        """Return the id a scorer's request carries: ``{task_id}_{candidate_id}``, else ``candidate_id``.

        Candidate ids repeat across tasks, so the task id keeps the request ids of one batch distinct.
        """
        return f"{self.task_id}_{self.candidate_id}" if self.task_id else self.candidate_id

    @property
    def seed(self) -> int | None:
        """Return the seed of the run that made this candidate (:data:`SEED_PROVENANCE`), or ``None``."""
        seed = self.provenance.get(SEED_PROVENANCE)
        return seed if isinstance(seed, int) and not isinstance(seed, bool) else None

    def with_metrics(self, extra: Mapping[str, float]) -> Candidate:
        """Return a copy whose metrics also hold ``extra`` (later values win)."""
        return replace(self, metrics={**self.metrics, **extra})

    def with_provenance(self, extra: Mapping[str, Any]) -> Candidate:
        """Return a copy whose provenance also holds ``extra`` (later values win)."""
        return replace(self, provenance={**self.provenance, **extra})

    def in_task(
        self, task_id: str, conditioning: Mapping[str, Any], provenance: Mapping[str, Any] | None = None
    ) -> Candidate:
        """Return a copy that names its task; a candidate that already belongs to a task is kept unchanged.

        Args:
            task_id: The task to name when the candidate names none.
            conditioning: The record to carry when the candidate carries none.
            provenance: The run's provenance, under what the candidate already records.
        """
        if self.task_id is not None:
            return self
        return replace(
            self,
            task_id=task_id,
            conditioning=self.conditioning or conditioning,
            provenance={**(provenance or {}), **self.provenance},
        )


@dataclass(frozen=True)
class CandidateSet:
    """The candidates a program kept for one task.

    Attributes:
        task_id: The task these belong to.
        candidates: The kept candidates, best first when a selector ran.
        considered: How many candidates the program looked at before keeping these.
        error: Why the task produced no candidates; ``None`` when it ran.
        info: Facts about the run as a whole that no candidate holds, such as the resampling trail of a population
            search. A program reports its own; ``Cascade`` and ``Rounds`` do not forward the info of their steps.
            ``Workflow.run`` adds the run's timings under ``info["timing"]`` (:data:`TIMING_COLUMNS`) when its rows
            carry them, whatever the number of candidates kept. Read a stage's seconds with :func:`stage_seconds`.
    """

    task_id: str
    candidates: Sequence[Candidate]
    considered: int = 0
    error: str | None = None
    info: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.considered == 0:
            object.__setattr__(self, "considered", len(self.candidates))

    def __len__(self) -> int:
        return len(self.candidates)
