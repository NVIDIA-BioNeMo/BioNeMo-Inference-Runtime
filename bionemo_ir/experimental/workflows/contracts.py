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

"""Contracts for multi-step inference workflows.

An :class:`Engine` is a numerical model. A :class:`Program` is a policy that drives one or more
named engines, :class:`Scorer` objects and :class:`Selector` rules. Programs import these
contracts only, never a model, so the same program runs on any engine whose :class:`Capabilities`
satisfy it. Every kind of engine subclasses :class:`Engine`: folding engines predict structures,
generative engines sample new candidates, and score engines evaluate existing ones
(:mod:`bionemo_ir.experimental.workflows.engines`).
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol, runtime_checkable

from bionemo_ir import _type_hints
from bionemo_ir.experimental.workflows.candidates import Candidate, CandidateSet

if TYPE_CHECKING:
    from bionemo_ir.experimental.workflows.rng import RngPlan

#: Key used when a single engine is wrapped as a named-engine mapping.
DEFAULT_ENGINE_NAME = "default"


class CapabilityError(ValueError):
    """Raised when a program is paired with an engine that lacks a capability it requires."""


@dataclass(frozen=True)
class Capabilities:
    """What an engine can do, or what a program needs.

    Attributes:
        segmentable: ``advance`` can run any ``[start, end)`` slice of the plan and resume from the
            returned state.
        branchable: A state can be cloned and the copies advanced independently.
        partial: The engine can start from a corrupted input instead of noise.
        batched: A state can hold several rows (members). ``init_state`` honors ``InitMode.rows``, ``advance``
            steps every row in one call, and ``readout`` returns one candidate per row.
        carries_aux_state: The state includes auxiliary values, such as a clean prediction.
        context_rng: ``init_state`` and ``advance`` draw their randomness from the ``RngContext`` a
            program passes, so states built one after another differ. A folding model derives a
            sampling seed from the context for its ``forward``, so it declares this too; one that
            cannot take a seed, such as AlphaFold-2, does not.
        state_kind: One of ``euclidean``, ``product``, ``manifold`` or ``phase_space``.
    """

    segmentable: bool = False
    branchable: bool = False
    partial: bool = False
    batched: bool = False
    carries_aux_state: bool = False
    context_rng: bool = False
    state_kind: Literal["euclidean", "product", "manifold", "phase_space"] = "euclidean"

    _FLAGS: ClassVar[tuple[str, ...]] = (
        "segmentable",
        "branchable",
        "partial",
        "batched",
        "carries_aux_state",
        "context_rng",
    )

    def missing_for(self, required: Capabilities) -> list[str]:
        """Return the boolean capabilities ``required`` asks for that this object lacks."""
        return [name for name in self._FLAGS if getattr(required, name) and not getattr(self, name)]

    def merged_with(self, other: Capabilities) -> Capabilities:
        """Return the union of two capability requirements."""
        if self.state_kind != other.state_kind and other.state_kind != "euclidean":
            state_kind = other.state_kind
        else:
            state_kind = self.state_kind
        return Capabilities(
            segmentable=self.segmentable or other.segmentable,
            branchable=self.branchable or other.branchable,
            partial=self.partial or other.partial,
            batched=self.batched or other.batched,
            carries_aux_state=self.carries_aux_state or other.carries_aux_state,
            context_rng=self.context_rng or other.context_rng,
            state_kind=state_kind,
        )


@dataclass(frozen=True)
class Segment:
    """A slice ``[start, end)`` of a plan, in absolute step indices."""

    start: int
    end: int

    def __post_init__(self) -> None:
        if self.start < 0 or self.end < self.start:
            raise ValueError(f"invalid segment [{self.start}, {self.end})")


@dataclass(frozen=True)
class Plan:
    """The schedule an engine integrates over.

    Attributes:
        num_steps: Number of integration intervals.
        data: Engine-specific schedule data, such as time grids per modality.
    """

    num_steps: int
    data: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.num_steps < 0:
            raise ValueError(f"num_steps must be non-negative, got {self.num_steps}")
        times = self.data.get("times")
        if times is not None:
            if len(times) != self.num_steps + 1:
                raise ValueError(f"data['times'] must have {self.num_steps + 1} entries, got {len(times)}")
            if any(not math.isfinite(t) for t in times):
                raise ValueError("data['times'] must contain only finite numbers")
            if any(b < a for a, b in zip(times, times[1:], strict=False)):
                raise ValueError("data['times'] must be non-decreasing")

    def step_at(self, t: float) -> int:
        """Return the step nearest time ``t``, where 0 is the start of the plan (noise) and 1 its end.

        An engine with an uneven grid puts its ``num_steps + 1`` increasing time points, from 0 to 1, in
        ``data["times"]``; otherwise the steps are evenly spaced.

        Raises:
            ValueError: ``t`` lies outside ``[0, 1]``.
        """
        if not 0.0 <= t <= 1.0:
            raise ValueError(f"t must lie in [0, 1], got {t}")
        times = self.data.get("times")
        if times is None:
            return round(t * self.num_steps)
        return min(range(len(times)), key=lambda step: abs(times[step] - t))

    def slice(self, segment: Segment) -> Plan:
        """Return the plan restricted to ``segment`` with ``data['times']`` sliced to match."""
        if segment.end > self.num_steps:
            raise ValueError(f"segment {segment} exceeds a plan of {self.num_steps} steps")
        data = dict(self.data)
        times = data.get("times")
        if times is not None:
            data["times"] = tuple(times[segment.start : segment.end + 1])
        return Plan(num_steps=segment.end - segment.start, data=data)


@dataclass(frozen=True)
class InitMode:
    """How ``init_state`` builds the first state.

    Attributes:
        kind: ``noise`` draws from the reference distribution, ``corrupt`` noises a clean input to
            time ``t``, and ``given`` uses ``given`` as is.
        t: Corruption time for ``corrupt``.
        given: State for ``given``.
        rows: How many members the new state holds, for an engine with ``batched``. ``None`` leaves the count to
            the engine, which reads it from the task, such as the ensemble size a request asks for; a program that
            drives the rows itself (a search that branches and resamples them) passes an explicit count.
    """

    kind: Literal["noise", "corrupt", "given"] = "noise"
    t: float | None = None
    given: State | None = None
    rows: int | None = None

    def __post_init__(self) -> None:
        if self.rows is not None and (isinstance(self.rows, bool) or self.rows < 1):
            raise ValueError(f"rows must be a positive integer, got {self.rows!r}")


@dataclass(frozen=True)
class Task:
    """One unit of work for a program.

    Attributes:
        task_id: Stable identifier carried into every candidate for lineage.
        batch: Engine input, already featurized.
        candidates: Structures to score, for programs that start from candidates (``Rescore``).
        conditioning: What the task is conditioned on, such as a target chain or a motif. Programs
            copy it onto every candidate, so a scorer can use it without knowing which task a
            candidate came from.
        provenance: What the run records about itself, such as the seed it is rooted at. Programs copy
            it onto every candidate they name, like the conditioning, so a scorer inside the run can
            replay the candidate it scores.
    """

    task_id: str
    batch: Mapping[str, Any] = field(default_factory=dict)
    candidates: Sequence[Candidate] = ()
    conditioning: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class RngContext(Protocol):
    """Random context a program hands to an engine. ``SamplingContext`` satisfies it."""

    generator: _type_hints.Generator
    seed: int


@runtime_checkable
class State(Protocol):
    """Opaque to programs: they clone, subset and serialize it, and never average it.

    A state may hold several rows, one per member. ``select`` then picks, reorders or duplicates rows, which is
    how a search branches and a resampler resamples. The engine's ``readout`` returns one candidate per row, and each
    candidate owns its storage: a tensor that is a view of a batch tensor pickles the whole batch.
    """

    def clone(self) -> State:
        """Return an independent copy."""
        ...

    def select(self, rows: Sequence[int]) -> State:
        """Return a state holding the given members, in order, duplicates allowed."""
        ...

    def serialize(self) -> bytes:
        """Return bytes that identify the state, for resume and for hashing."""
        ...


class Engine(ABC):
    """Abstract base of every engine: a numerical model that owns arithmetic and no policy.

    Programs drive every engine through the same five calls, so one program runs on a folding, a
    generative or a score engine alike, as long as the engine's capabilities satisfy it.

    Attributes:
        capabilities: What the engine can do. There is no default: a subclass declares it as a class
            attribute, or in ``__init__`` when it depends on the model.
    """

    capabilities: Capabilities

    @abstractmethod
    def plan(self, task: Task) -> Plan:
        """Return the schedule for ``task``."""

    @abstractmethod
    def prepare(self, batch: Mapping[str, Any]) -> Any:
        """Compute what stays fixed across steps, once per input."""

    @abstractmethod
    def init_state(self, prepared: Any, mode: InitMode, ctx: RngContext) -> State:
        """Build the first state."""

    @abstractmethod
    def advance(self, prepared: Any, state: State, segment: Segment, ctx: RngContext) -> State:
        """Run ``segment`` and return the new state without modifying ``state``."""

    @abstractmethod
    def readout(self, prepared: Any, state: State, what: str = "final") -> list[Candidate]:
        """Decode a state into candidates."""


@dataclass(frozen=True)
class CostModel:
    """Compute cost hint for a scorer, used for budgeting funnels and search.

    Attributes:
        relative_cost: Approximate per-candidate cost relative to one generator step (``0.0`` for
            reading an already-computed head metric; ``>= 1.0`` for refolding oracles).
        batched: Whether ``score`` amortizes across a batch of candidates.
    """

    relative_cost: float = 0.0
    batched: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.relative_cost, bool) or not math.isfinite(self.relative_cost) or self.relative_cost < 0.0:
            raise ValueError(f"relative_cost must be finite and non-negative, got {self.relative_cost}")


@dataclass(frozen=True)
class ResourceProfile:
    """Execution resource hint for scorer scheduling and engine co-residence.

    Attributes:
        num_gpus: Fractional or whole GPUs required (``0.0`` for CPU-only scorers).
        num_cpus: CPU cores expected.
        memory_gb: Approximate host or device memory footprint in GiB.
        external_process: True when evaluation crosses a process or service boundary.
    """

    num_gpus: float = 0.0
    num_cpus: float = 1.0
    memory_gb: float = 0.0
    external_process: bool = False

    def __post_init__(self) -> None:
        for field_name in ("num_gpus", "num_cpus", "memory_gb"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{field_name} must be finite and non-negative, got {value}")


@dataclass(frozen=True)
class ScoreResult:
    """Metrics (and optional refined candidates) for each scored candidate, aligned with input order.

    Attributes:
        metrics: Per-candidate scalar metrics added by the scorer.
        candidates: Optional refined candidates replacing the scored inputs when a scorer updates
            structure or state (such as a cofold pose or minimized structure).
        provenance: Optional per-candidate entries added to each candidate's provenance, such as the status and
            error of a scorer that could not score it. A candidate a scorer left unscored carries no metrics, and
            this says why.
    """

    metrics: Sequence[Mapping[str, float]]
    candidates: Sequence[Candidate] | None = None
    provenance: Sequence[Mapping[str, Any]] | None = None

    def __post_init__(self) -> None:
        for name in ("candidates", "provenance"):
            aligned = getattr(self, name)
            if aligned is not None and len(aligned) != len(self.metrics):
                raise ValueError(f"ScoreResult {name} ({len(aligned)}) must match metrics ({len(self.metrics)})")


@runtime_checkable
class Scorer(Protocol):
    """Candidates in, metrics (and optional refined candidates) out.

    A score engine, a metrics provider, a workflow, or an oracle provider can sit behind it,
    through ``EngineScorer``, ``MetricsScorer``, ``Workflow.as_scorer``, or ``OracleScorer``.
    """

    name: str
    cost: CostModel
    resources: ResourceProfile

    def score(self, candidates: Sequence[Candidate]) -> ScoreResult:
        """Score ``candidates``."""
        ...


def scorer_cost(scorer: Any) -> CostModel:
    """Return ``scorer.cost`` or a default :class:`CostModel` for duck-typed scorers."""
    cost = getattr(scorer, "cost", None)
    return cost if isinstance(cost, CostModel) else CostModel()


def scorer_resources(scorer: Any) -> ResourceProfile:
    """Return ``scorer.resources`` or a default :class:`ResourceProfile` for duck-typed scorers."""
    resources = getattr(scorer, "resources", None)
    return resources if isinstance(resources, ResourceProfile) else ResourceProfile()


@dataclass(frozen=True)
class Parents:
    """The members a selector keeps: indices into the scored candidates, with weights.

    ``weights`` is ``None`` when the kept members are equally weighted. ``info`` holds what the selector measured
    on the way, such as the effective sample size of a resampler; a program may record it.
    """

    indices: Sequence[int]
    weights: Sequence[float] | None = None
    info: Mapping[str, float] = field(default_factory=dict)


@runtime_checkable
class Selector(Protocol):
    """A resampler: top-k, beam, weighted ensemble or replica exchange."""

    def select(self, scores: Sequence[float], weights: Sequence[float] | None, ctx: RngContext) -> Parents:
        """Choose which members continue."""
        ...


EngineInput = Engine | Mapping[str, Engine] | None


def normalize_engines(engines: EngineInput) -> dict[str, Engine]:
    """Normalize a single engine, named-engine mapping or ``None`` into ``{name: Engine}``."""
    if engines is None:
        return {}
    if isinstance(engines, Engine):
        return {DEFAULT_ENGINE_NAME: engines}
    if isinstance(engines, Mapping):
        return dict(engines)
    raise TypeError(f"expected Engine, Mapping[str, Engine], or None; got {type(engines).__name__}")


def resolve_engine(engines: EngineInput, name: str | None = None) -> Engine:
    """Pick one engine from ``engines`` by ``name``, or the sole / default engine when omitted."""
    if isinstance(engines, Engine):
        if name is not None and name != DEFAULT_ENGINE_NAME:
            raise ValueError(f"program requires engine {name!r}, got a single unnamed {type(engines).__name__}")
        return engines
    mapping = normalize_engines(engines)
    if not mapping:
        raise ValueError("program requires an engine, got none")
    if name is not None:
        if name not in mapping:
            raise ValueError(f"program requires engine {name!r}; available: {sorted(mapping)}")
        return mapping[name]
    if DEFAULT_ENGINE_NAME in mapping and len(mapping) == 1:
        return mapping[DEFAULT_ENGINE_NAME]
    if len(mapping) == 1:
        return next(iter(mapping.values()))
    if DEFAULT_ENGINE_NAME in mapping:
        return mapping[DEFAULT_ENGINE_NAME]
    raise ValueError(f"program needs an engine_name when multiple engines are given: {sorted(mapping)}")


class Program(ABC):
    """Abstract base of every program: a policy that composes engines, scorers and selectors.

    A program imports no model. Single-engine subclasses declare ``requires`` (no default, so a
    subclass that forgets fails instead of running on any engine) and optionally ``engine_name``.
    Multi-engine subclasses declare ``requires_engines`` mapping each named engine slot to its
    required :class:`Capabilities`. Every program takes its random contexts from :class:`RngPlan`.
    """

    requires: Capabilities
    requires_engines: ClassVar[Mapping[str, Capabilities] | None] = None
    engine_name: str | None = None

    def required_engines(self) -> Mapping[str, Capabilities] | None:
        """Return ``{slot: Capabilities}`` for zero- or multi-engine programs, else ``None``."""
        return dict(self.requires_engines) if self.requires_engines is not None else None

    @abstractmethod
    def run(
        self,
        tasks: Sequence[Task],
        engines: EngineInput,
        scorers: Mapping[str, Scorer],
        rng: RngPlan,
    ) -> list[CandidateSet]:
        """Run every task and return one candidate set per task.

        Args:
            tasks: The tasks to run.
            engines: An :class:`Engine`, a mapping of named engines, or ``None`` when the program
                uses no engine (``Rescore``).
            scorers: Scorers to apply to the candidates, by name; may be empty.
            rng: Where every random draw comes from.
        """


def _extract_capabilities(
    target: Engine | type[Engine] | Capabilities, label: str | None = None
) -> tuple[Capabilities, str]:
    if isinstance(target, Capabilities):
        return target, label or "the engine"
    if isinstance(target, type):
        declared = getattr(target, "capabilities", None)
        if not isinstance(declared, Capabilities):
            raise TypeError(
                f"check_capabilities cannot inspect {target.__name__} as a class because its "
                "capabilities are set per instance; pass an instance or Capabilities instead"
            )
        return declared, label or target.__name__
    declared = target.capabilities
    if not isinstance(declared, Capabilities):
        raise TypeError(f"{type(target).__name__}.capabilities must be Capabilities, got {type(declared).__name__}")
    return declared, label or type(target).__name__


def check_capabilities(
    engines: Engine | type[Engine] | Capabilities | Mapping[str, Engine | type[Engine] | Capabilities],
    program: Program,
    engine_name: str | None = None,
    engine_labels: Mapping[str, str] | None = None,
) -> None:
    """Raise :class:`CapabilityError` when ``engines`` cannot serve ``program``.

    Args:
        engines: A single engine, its class, its declared :class:`Capabilities`, or a mapping of
            named engines / declared capabilities.
        program: The program the workflow would run.
        engine_name: How the error names a single engine; its class name by default.
        engine_labels: Optional display names per engine slot when checking a mapping.

    Raises:
        CapabilityError: A required engine slot is missing or lacks a capability ``program`` needs.
    """
    multi = program.required_engines()
    if multi is not None:
        if isinstance(engines, Mapping):
            available = dict(engines)
        else:
            available = {DEFAULT_ENGINE_NAME: engines}
        for slot, required in multi.items():
            if slot not in available:
                raise CapabilityError(
                    f"{type(program).__name__} requires engine {slot!r}, which is not configured "
                    f"(configured: {sorted(available)})"
                )
            slot_label = (engine_labels or {}).get(slot) or (engine_name if len(available) == 1 else f"engine {slot!r}")
            declared, name = _extract_capabilities(available[slot], slot_label)
            missing = declared.missing_for(required)
            if missing:
                raise CapabilityError(
                    f"{type(program).__name__} requires {', '.join(missing)} on engine {slot!r}, "
                    f"which {name} does not declare"
                )
        return

    # Single-engine (or zero-engine, e.g. Rescore) program.
    if isinstance(engines, Mapping):
        if not engines:
            if program.requires == Capabilities():
                return
            raise CapabilityError(f"{type(program).__name__} requires an engine, none configured")
        slot = program.engine_name
        if slot is None:
            if len(engines) == 1:
                slot = next(iter(engines))
            elif DEFAULT_ENGINE_NAME in engines:
                slot = DEFAULT_ENGINE_NAME
            else:
                raise CapabilityError(
                    f"{type(program).__name__} needs an engine_name when multiple engines are configured: "
                    f"{sorted(engines)}"
                )
        elif slot not in engines:
            raise CapabilityError(
                f"{type(program).__name__} requires engine {slot!r}, which is not configured "
                f"(configured: {sorted(engines)})"
            )
        target = engines[slot]
        label = (engine_labels or {}).get(slot) or engine_name
    else:
        if program.engine_name is not None and program.engine_name != DEFAULT_ENGINE_NAME:
            raise CapabilityError(f"{type(program).__name__} requires named engine {program.engine_name!r}")
        target = engines
        label = engine_name

    declared, name = _extract_capabilities(target, label)
    missing = declared.missing_for(program.requires)
    if missing:
        raise CapabilityError(f"{type(program).__name__} requires {', '.join(missing)}, which {name} does not declare")
