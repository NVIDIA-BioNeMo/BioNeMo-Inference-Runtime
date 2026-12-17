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

"""Serializable program configurations.

A spec names a program by ``kind`` and holds its parameters, so a workflow configuration can be
validated, stored and sent to a worker before any program object exists. ``build`` makes the
program.

The kinds are a registry, not a closed list: the shipped specs register themselves below, and a
program written outside the package registers its own with :func:`register_program_spec`. A
configuration then names it by ``kind``, validates, dumps and loads like a shipped one.
"""

from __future__ import annotations

import math
from abc import abstractmethod
from collections.abc import Mapping
from typing import Annotated, Any, ClassVar, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, SerializeAsAny, model_validator

from bionemo_ir.experimental.workflows.contracts import Program, Selector
from bionemo_ir.experimental.workflows.programs import (
    BeamSearch,
    BestOfN,
    Cascade,
    Partial,
    Rescore,
    Rounds,
    SinglePass,
)
from bionemo_ir.experimental.workflows.programs.beam_search import BeamCheckpoint
from bionemo_ir.experimental.workflows.programs.cascade import CascadeStep, task_mapper
from bionemo_ir.experimental.workflows.programs.criteria import (
    RewardTerm,
    ThresholdSpec,
)
from bionemo_ir.experimental.workflows.programs.population import PopulationSearch
from bionemo_ir.experimental.workflows.programs.selectors import MultinomialSelector, StratifiedResampler, TopKSelector


def _reject_bool(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("expected an integer, got bool")
    return value


#: An integer field that refuses ``True`` and ``False``, which pydantic would take for 1 and 0.
NonBoolInt = Annotated[int, BeforeValidator(_reject_bool)]
_ResumePath = Annotated[str, Field(min_length=1)]


class _StrictSpec(BaseModel):
    """Strict and immutable: an unknown field is an error, and a validated spec never changes."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ProgramSpecBase(_StrictSpec):
    """Base of every program spec.

    A subclass declares ``kind`` as a ``Literal`` string with that string as its default, implements
    :meth:`build`, and registers with :func:`register_program_spec`.
    """

    kind: str

    @abstractmethod
    def build(self) -> Program:
        """Return the program this spec describes."""


_SPECS: dict[str, type[ProgramSpecBase]] = {}


def register_program_spec[SpecT: ProgramSpecBase](spec_cls: type[SpecT]) -> type[SpecT]:
    """Register a :class:`ProgramSpecBase` subclass under its ``kind``, so a configuration can name it.

    Use it as a class decorator. Registering the same class twice is a no-op.

    Raises:
        ValueError: The class declares no string default for ``kind``, or another class already holds that kind.
    """
    field = spec_cls.model_fields.get("kind")
    kind = None if field is None else field.default
    if not isinstance(kind, str) or not kind:
        raise ValueError(f"{spec_cls.__name__} must declare kind: Literal['name'] = 'name'")
    existing = _SPECS.get(kind)
    if existing is not None and existing is not spec_cls:
        raise ValueError(f"program kind {kind!r} is already registered by {existing.__name__}")
    _SPECS[kind] = spec_cls
    return spec_cls


def program_kinds() -> list[str]:
    """Return the sorted kinds a configuration can name."""
    return sorted(_SPECS)


def _resolve_spec(value: Any) -> Any:
    """Turn a mapping into the spec class its ``kind`` names; a spec instance passes through."""
    if isinstance(value, ProgramSpecBase):
        return value
    if isinstance(value, Mapping):
        kind = value.get("kind")
        spec_cls = _SPECS.get(kind) if isinstance(kind, str) else None
        if spec_cls is None:
            raise ValueError(f"unknown program kind {kind!r}; known: {program_kinds()}")
        return spec_cls.model_validate(dict(value))
    raise ValueError(f"expected a program spec or a mapping with a 'kind', got {type(value).__name__}")


#: Every program a workflow configuration can name, told apart by ``kind``. ``SerializeAsAny`` keeps the fields of the
#: registered subclass when a configuration is dumped.
ProgramSpec = Annotated[SerializeAsAny[ProgramSpecBase], BeforeValidator(_resolve_spec)]


@register_program_spec
class SinglePassSpec(ProgramSpecBase):
    """Run :class:`SinglePass`: one full segment per task."""

    kind: Literal["single_pass"] = Field(default="single_pass", description="Selects this program.")
    engine_name: str | None = Field(default=None, min_length=1, description="Named engine slot to run.")
    metric: str | None = Field(
        default=None, min_length=1, description="Rank the candidates by this metric, best first."
    )
    keep: NonBoolInt | None = Field(
        default=None, ge=1, description="Cut the ranked candidates to the best ones; needs metric."
    )
    rows: NonBoolInt | None = Field(
        default=None, ge=1, description="Rows of the one batched state, each a candidate; needs a `batched` engine."
    )

    @model_validator(mode="after")
    def _keep_needs_metric(self) -> SinglePassSpec:
        if self.keep is not None and self.metric is None:
            raise ValueError("keep needs a metric to rank by")
        return self

    def build(self) -> SinglePass:
        """Return the program this spec describes."""
        return SinglePass(engine_name=self.engine_name, metric=self.metric, keep=self.keep, rows=self.rows)


@register_program_spec
class BestOfNSpec(ProgramSpecBase):
    """Run :class:`BestOfN`: draw N independent members per task and keep the best."""

    kind: Literal["best_of_n"] = Field(default="best_of_n", description="Selects this program.")
    n: NonBoolInt = Field(ge=1, description="Members drawn per task.")
    metric: str = Field(min_length=1, description="Metric the selector maximizes.")
    keep: NonBoolInt = Field(
        default=1,
        ge=1,
        description="Members kept per task, best first. More than n needs an engine that runs several rows in one "
        "state (`batched`).",
    )
    engine_name: str | None = Field(default=None, min_length=1, description="Named engine slot to run.")

    def build(self) -> BestOfN:
        """Return the program this spec describes."""
        return BestOfN(self.n, self.metric, TopKSelector(self.keep), engine_name=self.engine_name)


@register_program_spec
class PartialSpec(ProgramSpecBase):
    """Run :class:`Partial`: corrupt the input to time ``t`` and integrate the rest of the plan."""

    kind: Literal["partial"] = Field(default="partial", description="Selects this program.")
    t: float = Field(ge=0.0, le=1.0, description="Corruption time: 0 starts from noise, 1 keeps the input.")
    members: NonBoolInt = Field(default=1, ge=1, description="Designs drawn per task.")
    rows: NonBoolInt | None = Field(
        default=None, ge=1, description="Rows of the batched state each member holds; needs a `batched` engine."
    )
    engine_name: str | None = Field(default=None, min_length=1, description="Named engine slot to run.")

    def build(self) -> Partial:
        """Return the program this spec describes."""
        return Partial(self.t, self.members, engine_name=self.engine_name, rows=self.rows)


class BeamCheckpointSpec(_StrictSpec):
    """Self-contained checkpoint settings inside :class:`BeamSearchSpec`."""

    n_branch: NonBoolInt | None = Field(default=None, ge=1, description="Override branch count for this interval.")
    scorer_names: tuple[str, ...] | None = Field(
        default=None, description="Explicit subset of workflow scorers to evaluate at this checkpoint."
    )
    rewards: dict[str, RewardTerm] | None = Field(
        default=None, description="Mapping of metric keys to weight/clip/normalize_by reward terms."
    )
    lookahead: bool = Field(
        default=True,
        description="If True, roll out to plan end before scoring; if False, score the clean prediction.",
    )
    use_clean_prediction: bool | None = Field(
        default=None,
        description="Upstream alias for ``lookahead=False``; mutually exclusive with conflicting ``lookahead``.",
    )
    continuation_criteria: dict[str, ThresholdSpec] = Field(
        default_factory=dict,
        description="Raw-metric thresholds; stops an input if all selected survivors fail.",
    )

    @model_validator(mode="before")
    @classmethod
    def _resolve_clean_prediction(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        data = dict(data)
        if "use_clean_prediction" in data and data["use_clean_prediction"] is not None:
            ucp = data["use_clean_prediction"]
            if not isinstance(ucp, bool):
                raise ValueError(f"use_clean_prediction must be a bool, got {ucp!r}")
            if "lookahead" in data and bool(data["lookahead"]) == ucp:
                raise ValueError("lookahead and use_clean_prediction cannot conflict")
            data["lookahead"] = not ucp
        return data

    def build(self) -> BeamCheckpoint:
        return BeamCheckpoint(
            n_branch=self.n_branch,
            scorer_names=self.scorer_names,
            rewards=self.rewards,
            lookahead=self.lookahead,
            continuation_criteria=self.continuation_criteria,
        )


def _coerce_checkpoint_steps(raw: Any) -> Any:
    if not isinstance(raw, dict):
        return raw
    coerced: dict[int, Any] = {}
    for key, val in raw.items():
        if isinstance(key, str) and key.isascii() and key.isdigit():
            step = int(key)
        elif not isinstance(key, bool) and isinstance(key, int):
            step = key
        else:
            raise ValueError(f"checkpoint step keys must be positive integers, got {key!r}")
        if step in coerced:
            raise ValueError(f"duplicate checkpoint step {step}")
        coerced[step] = val
    return dict(sorted(coerced.items()))


@register_program_spec
class BeamSearchSpec(ProgramSpecBase):
    """Run :class:`BeamSearch`: prune trajectories at checkpoints and keep the best."""

    kind: Literal["beam_search"] = Field(default="beam_search", description="Selects this program.")
    checkpoints: tuple[NonBoolInt, ...] | dict[NonBoolInt, BeamCheckpointSpec] = Field(
        description="Strictly increasing pruning steps, or step -> BeamCheckpointSpec mapping."
    )
    beam_width: NonBoolInt = Field(ge=1, description="Trajectories kept per task.")
    n_branch: NonBoolInt = Field(ge=1, description="Children per kept trajectory at each checkpoint.")
    metric: str | None = Field(
        default=None,
        min_length=1,
        description="Reward to maximize when shorthand integer checkpoints are used.",
    )
    lookahead: bool = Field(default=True, description="Score children by a rollout to the end of the plan.")
    save_rollouts: bool = Field(
        default=False,
        description="Keep completed scoring rollouts passing save_criteria alongside the final beam.",
    )
    save_criteria: dict[str, ThresholdSpec] | None = Field(
        default=None,
        description="Optional raw-metric thresholds for retaining completed scoring rollouts.",
    )
    partial_t: float | None = Field(
        default=None,
        ge=0.0,
        lt=1.0,
        description=(
            "Optional fraction of the plan already traversed, in [0, 1), at which beam search starts from the corrupted"
            " input instead of noise; upstream's partial_trajectory_fraction_steps is 1 - partial_t."
        ),
    )
    save_states_dir: str | None = Field(
        default=None,
        min_length=1,
        description="Optional directory where surviving beam states are saved after each non-final checkpoint.",
    )
    resume_from: _ResumePath | list[_ResumePath] | None = Field(
        default=None,
        description=(
            "Optional path to a saved checkpoint state (.pt) to resume beam search from, cloned into every beam "
            "slot; or beam_width paths, one state per slot."
        ),
    )
    export_children: bool = Field(
        default=False,
        description=(
            "Stop at the first checkpoint reached and return every scored child unpruned, saving each child's state "
            "to save_states_dir (required); the paths are info['exported_states']['paths']."
        ),
    )
    engine_name: str | None = Field(default=None, min_length=1, description="Named engine slot to run.")

    @model_validator(mode="before")
    @classmethod
    def _normalize_checkpoints_map(cls, data: Any) -> Any:
        if isinstance(data, dict) and "checkpoints" in data and isinstance(data["checkpoints"], dict):
            data = dict(data)
            data["checkpoints"] = _coerce_checkpoint_steps(data["checkpoints"])
        return data

    @model_validator(mode="after")
    def _buildable(self) -> BeamSearchSpec:
        self.build()  # the program's own checks, at validation time
        return self

    def build(self) -> BeamSearch:
        """Return the program this spec describes."""
        built_checkpoints: tuple[int, ...] | dict[int, BeamCheckpoint] = (
            {step: cp.build() for step, cp in sorted(self.checkpoints.items())}
            if isinstance(self.checkpoints, dict)
            else self.checkpoints
        )
        return BeamSearch(
            built_checkpoints,
            self.beam_width,
            self.n_branch,
            metric=self.metric,
            lookahead=self.lookahead,
            save_rollouts=self.save_rollouts,
            save_criteria=self.save_criteria,
            partial_t=self.partial_t,
            save_states_dir=self.save_states_dir,
            resume_from=self.resume_from,
            export_children=self.export_children,
            engine_name=self.engine_name,
        )


class TopKSpec(_StrictSpec):
    """Keep the best ``rows`` rows (beam search)."""

    kind: Literal["top_k"] = "top_k"
    tag: ClassVar[str] = "beam"
    needs_rows: ClassVar[bool] = True

    def build(self, rows: int | None) -> tuple[Selector, Selector | None]:
        """Return the selector, and the one for the decision at the plan's end when that differs."""
        return TopKSelector(rows), None


class MultinomialSpec(_StrictSpec):
    """Draw ``rows`` rows with replacement, ``P`` proportional to ``exp(score / temperature)`` (FK steering)."""

    kind: Literal["multinomial"] = "multinomial"
    temperature: float = Field(gt=0, allow_inf_nan=False, description="Softmax temperature.")
    tag: ClassVar[str] = "fk"
    needs_rows: ClassVar[bool] = True

    def build(self, rows: int | None) -> tuple[Selector, Selector | None]:
        """Return the selector, and the one for the decision at the plan's end when that differs."""
        return MultinomialSelector(rows, self.temperature), None


class StratifiedSpec(_StrictSpec):
    """Stratified resampling inside groups, gated by the effective sample size and forced at the plan's end (SMC)."""

    kind: Literal["stratified"] = "stratified"
    group_size: NonBoolInt = Field(ge=1, description="Particles per output sample.")
    ess_threshold: float = Field(
        default=0.5, ge=0.0, le=1.0, description="Normalized ESS below which a group resamples."
    )
    tag: ClassVar[str] = "smc"
    needs_rows: ClassVar[bool] = False

    def build(self, rows: int | None) -> tuple[Selector, Selector | None]:
        """Return the selector, and the one for the decision at the plan's end when that differs."""
        del rows  # the population keeps its size: one row out for every row in
        return (
            StratifiedResampler(self.group_size, self.ess_threshold),
            StratifiedResampler(self.group_size, self.ess_threshold, force=True),
        )


SelectorSpec = Annotated[TopKSpec | MultinomialSpec | StratifiedSpec, Field(discriminator="kind")]


@register_program_spec
class PopulationSearchSpec(ProgramSpecBase):
    """Run :class:`PopulationSearch`: beam search, FK steering or SMC over the rows of one state."""

    kind: Literal["population_search"] = Field(default="population_search", description="Selects this program.")
    selector: SelectorSpec = Field(description="How the parents are chosen.")
    metric: str = Field(min_length=1, description="Metric of the scored rows that the selector acts on.")
    steps: tuple[NonBoolInt, ...] | None = Field(
        default=None, description="Decision steps; the plan's end is a decision too and is appended when missing."
    )
    window: tuple[float, float] | None = Field(default=None, description="``(start, end)`` on the plan's axis.")
    axis: str | None = Field(
        default=None, min_length=1, description="Key of Plan.data that the window reads, such as 'diffusion_time'."
    )
    rows: NonBoolInt | None = Field(default=None, ge=1, description="Rows in the initial population.")
    n_branch: NonBoolInt = Field(default=1, ge=1, description="Children per row before each advance.")
    lookahead: Literal["rollout", "clean"] = Field(default="rollout", description="What the rows are scored on.")
    score: Literal["level", "difference"] = Field(default="level", description="What the selector sees.")
    keep_lookahead: bool = Field(default=False, description="Also return every evaluated row.")
    reward_threshold: float | None = Field(default=None, description="Drop kept lookahead rows at or below this value.")
    save_intermediates: bool = Field(default=False, description="Also return the decoded branches before the end.")
    engine_name: str | None = Field(default=None, min_length=1, description="Named engine slot to run.")

    @model_validator(mode="after")
    def _buildable(self) -> PopulationSearchSpec:
        if self.selector.needs_rows and self.rows is None:
            raise ValueError(f"the {self.selector.kind} selector keeps rows, so give rows")
        self.build()  # the program's own checks, at validation time
        return self

    def build(self) -> PopulationSearch:
        """Return the program this spec describes."""
        selector, final_selector = self.selector.build(self.rows)
        return PopulationSearch(
            selector,
            self.metric,
            steps=self.steps,
            window=self.window,
            axis=self.axis,
            rows=self.rows,
            n_branch=self.n_branch,
            lookahead=self.lookahead,
            score=self.score,
            final_selector=final_selector,
            keep_lookahead=self.keep_lookahead,
            reward_threshold=self.reward_threshold,
            save_intermediates=self.save_intermediates,
            tag=self.selector.tag,
            engine_name=self.engine_name,
        )


@register_program_spec
class RescoreSpec(ProgramSpecBase):
    """Run :class:`Rescore`: apply scorers to the candidates each task already carries."""

    kind: Literal["rescore"] = Field(default="rescore", description="Selects this program.")

    def build(self) -> Rescore:
        """Return the program this spec describes."""
        return Rescore()


class CascadeStepSpec(_StrictSpec):
    """One named step in a :class:`CascadeSpec` funnel."""

    name: str = Field(min_length=1, description="Unique step label.")
    program: ProgramSpec = Field(description="Inner program run at this step.")
    engine: str | None = Field(default=None, min_length=1, description="Named engine slot for this step.")
    scorer_names: tuple[str, ...] = Field(
        default=(), description="The workflow's scorers this step applies, by name; none when omitted."
    )
    to_task: str | None = Field(
        default=None,
        min_length=1,
        description="Name of a registered hand-off (`register_task_mapper`) that turns a kept candidate of the "
        "previous step into the task of this one; the candidate's payload becomes the batch when omitted.",
    )
    metric_prefix: str | None = Field(
        default=None,
        min_length=1,
        description="Prefix for the metrics this step adds, so they cannot overwrite an earlier step's. Applies to "
        "a step that runs an engine after the first.",
    )

    def build(self) -> CascadeStep:
        """Return the cascade step this spec describes."""
        return CascadeStep(
            name=self.name,
            program=self.program.build(),
            engine=self.engine,
            scorer_names=self.scorer_names,
            to_task=None if self.to_task is None else task_mapper(self.to_task),
            metric_prefix=self.metric_prefix,
        )


@register_program_spec
class CascadeSpec(ProgramSpecBase):
    """Run :class:`Cascade`: thread kept (and refined) candidates through ordered steps."""

    kind: Literal["cascade"] = Field(default="cascade", description="Selects this program.")
    steps: tuple[CascadeStepSpec, ...] = Field(min_length=1, description="Ordered steps of the funnel.")

    @model_validator(mode="after")
    def _unique_step_names(self) -> CascadeSpec:
        names = [step.name for step in self.steps]
        if len(set(names)) != len(names):
            raise ValueError(f"CascadeSpec step names must be distinct, got {names}")
        return self

    def build(self) -> Cascade:
        """Return the program this spec describes."""
        return Cascade([step.build() for step in self.steps])


@register_program_spec
class RoundsSpec(ProgramSpecBase):
    """Run :class:`Rounds`: repeat an inner program up to ``max_rounds`` with optional early stop."""

    kind: Literal["rounds"] = Field(default="rounds", description="Selects this program.")
    program: ProgramSpec = Field(description="Inner program run on each round.")
    max_rounds: NonBoolInt = Field(ge=1, description="Maximum number of rounds per task.")
    metric: str | None = Field(default=None, min_length=1, description="Metric checked for acceptance and ranking.")
    threshold: float | None = Field(default=None, description="Minimum finite metric value to accept a candidate.")
    min_accepted: NonBoolInt = Field(default=1, ge=1, description="Accepted candidates required to stop early.")
    keep: NonBoolInt | None = Field(default=None, ge=1, description="Optional cap on kept candidates by metric.")

    @model_validator(mode="after")
    def _validate_criteria(self) -> RoundsSpec:
        if self.threshold is not None:
            if not self.metric:
                raise ValueError("threshold requires metric to be set")
            if isinstance(self.threshold, bool) or not math.isfinite(self.threshold):
                raise ValueError(f"threshold must be finite, got {self.threshold}")
        if self.keep is not None and not self.metric:
            raise ValueError("keep requires metric to be set")
        return self

    def build(self) -> Rounds:
        """Return the program this spec describes."""
        return Rounds(
            program=self.program.build(),
            max_rounds=self.max_rounds,
            metric=self.metric,
            threshold=self.threshold,
            min_accepted=self.min_accepted,
            keep=self.keep,
        )
