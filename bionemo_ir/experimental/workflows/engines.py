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
"""Engine kinds that need no model code: generative engines and score engines.

Both subclass :class:`~bionemo_ir.experimental.workflows.contracts.Engine`, as does the folding
engine in :mod:`bionemo_ir.experimental.workflows.tasks.folding`, so programs drive every kind through the
same five calls.
"""

from __future__ import annotations

import json
import pickle
from abc import abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from bionemo_ir.experimental.workflows.candidates import Candidate
from bionemo_ir.experimental.workflows.contracts import (
    Capabilities,
    Engine,
    InitMode,
    Plan,
    RngContext,
    Segment,
    State,
    Task,
)
from bionemo_ir.experimental.workflows.rng import global_streams

if TYPE_CHECKING:
    import torch


class GenerativeEngine(Engine):
    """An engine that samples new candidates, such as a diffusion or flow model over structures.

    It integrates its plan from noise, or from a corrupted input (``InitMode("corrupt", t)``) when it
    declares ``partial``. One that declares ``segmentable`` and ``branchable`` lets search programs
    stop, branch and resume it, and one that declares ``carries_aux_state`` returns its clean
    prediction from ``readout(..., what="clean")``.
    """


@dataclass(frozen=True)
class _ScoreState:
    """The metrics of one evaluation, and its extras; ``None`` metrics before :meth:`ScoreEngine.advance` runs."""

    metrics: Mapping[str, float] | None = None
    extras: Mapping[str, Any] = field(default_factory=dict)

    def clone(self) -> State:
        return _ScoreState(None if self.metrics is None else dict(self.metrics), dict(self.extras))

    def select(self, rows: Sequence[int]) -> State:
        del rows
        return self.clone()

    def serialize(self) -> bytes:
        if self.metrics is None:
            return b""
        if not self.extras:
            return json.dumps(sorted(self.metrics.items())).encode()
        return pickle.dumps(
            (sorted(self.metrics.items()), sorted(self.extras.items())), protocol=pickle.HIGHEST_PROTOCOL
        )


class ScoreEngine(Engine):
    """An engine that evaluates the input it is given instead of sampling a new one.

    A subclass implements :meth:`evaluate`, and may override :meth:`prepare` to featurize its input.
    This class runs the evaluation as a one-step plan, so a program drives a score engine like any
    other, and :class:`~bionemo_ir.experimental.workflows.scorers.EngineScorer` puts one behind the
    ``Scorer`` contract.

    A model that draws while it evaluates (a diffusion head, dropout) draws from the context ``advance`` receives:
    the process-global generators are swapped for the context's streams during ``evaluate`` (:func:`global_streams`),
    on ``self.device`` when the engine has one. Under :data:`NULL_CONTEXT` nothing is swapped.

    Attributes:
        capabilities: Nothing by default: an evaluation runs in one call.
        device: The device the model evaluates on, when it has one that its draws should follow.
    """

    capabilities = Capabilities()
    device: torch.device | str | None = None

    @abstractmethod
    def evaluate(self, prepared: Any) -> Mapping[str, float]:
        """Return the metrics of one prepared input."""

    def evaluate_with_extras(self, prepared: Any) -> tuple[Mapping[str, float], Mapping[str, Any]]:
        """Return the metrics of one prepared input, and its extras.

        Extras are values the model computed that are not scalar metrics, such as an embedding. The state holds them
        for :meth:`readout`, which decides where a candidate carries them. This default has none.
        """
        return self.evaluate(prepared), {}

    def plan(self, task: Task) -> Plan:
        """Return a one-step plan: the whole evaluation is one call."""
        del task
        return Plan(num_steps=1)

    def prepare(self, batch: Mapping[str, Any]) -> Any:
        """Return the input unchanged."""
        return batch

    def init_state(self, prepared: Any, mode: InitMode, ctx: RngContext) -> State:
        """Return the empty state the evaluation fills; only ``InitMode("noise")``, a program's default start."""
        del prepared, ctx
        if mode.kind != "noise":
            raise ValueError(f"a score engine evaluates its input as given; got InitMode({mode.kind!r})")
        return _ScoreState()

    def advance(self, prepared: Any, state: State, segment: Segment, ctx: RngContext) -> State:
        """Evaluate the input and hold its metrics."""
        if (segment.start, segment.end) != (0, 1):
            raise ValueError(f"a score engine runs one segment [0, 1), got {segment}")
        if not isinstance(state, _ScoreState):
            raise TypeError(f"expected a score engine state, got {type(state).__name__}")
        with global_streams(ctx, self.device):
            metrics, extras = self.evaluate_with_extras(prepared)
        return _ScoreState(dict(metrics), dict(extras))

    def readout(self, prepared: Any, state: State, what: str = "final") -> list[Candidate]:
        """Return the evaluated input as one candidate carrying its metrics."""
        if what != "final":
            raise ValueError(f"a score engine only supports readout(..., what='final'), got {what!r}")
        if not isinstance(state, _ScoreState) or state.metrics is None:
            raise ValueError("advance the state before reading it out")
        return [Candidate(candidate_id="0", payload=prepared, metrics=dict(state.metrics))]
