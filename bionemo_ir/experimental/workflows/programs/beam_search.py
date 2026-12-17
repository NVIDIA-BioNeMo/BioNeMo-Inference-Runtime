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

"""``BeamSearch``: keep the best partial trajectories at each self-contained checkpoint."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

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
    State,
    Task,
    resolve_engine,
)
from bionemo_ir.experimental.workflows.programs.common import apply_scorers, check_steps, lineage
from bionemo_ir.experimental.workflows.programs.criteria import (
    SEARCH_REWARD_KEY,
    RewardTerm,
    ThresholdSpec,
    coerce_reward_map,
    coerce_thresholds,
    compute_reward,
    evaluate_thresholds,
    required_threshold_keys,
)
from bionemo_ir.experimental.workflows.programs.selectors import TopKSelector
from bionemo_ir.experimental.workflows.providers import OracleProvider
from bionemo_ir.experimental.workflows.rng import RngPlan


@dataclass(frozen=True)
class BeamCheckpoint:
    """Self-contained policy for one pruning step in :class:`BeamSearch`.

    Attributes:
        n_branch: Optional override for children per kept trajectory on this interval.
        scorer_names: Explicit subset of workflow scorer names to run at this checkpoint
            (``None`` runs all configured workflow scorers; ``()`` runs none).
        rewards: Mapping of ``scorer.metric`` (or metric name) to :class:`RewardTerm`.
            Empty dict gives ``0.0`` reward for every candidate (preserving order). When ``None``,
            the program's top-level ``metric`` is used with weight ``1.0``.
        lookahead: If ``True``, roll out each branch to the end of the plan before scoring. If
            ``False`` (upstream ``use_clean_prediction``), score the engine's clean prediction at
            the checkpoint step without rollout or external/oracle scorers.
        continuation_criteria: Raw-metric thresholds evaluated after top-k selection on
            non-final checkpoints. A task stops early only when every selected candidate fails.
    """

    n_branch: int | None = None
    scorer_names: tuple[str, ...] | None = None
    rewards: Mapping[str, RewardTerm] | None = None
    lookahead: bool = True
    continuation_criteria: Mapping[str, ThresholdSpec] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.n_branch is not None and (isinstance(self.n_branch, bool) or self.n_branch < 1):
            raise ValueError(f"checkpoint n_branch must be positive, got {self.n_branch!r}")
        if self.scorer_names is not None:
            object.__setattr__(self, "scorer_names", tuple(self.scorer_names))
        if self.rewards is not None:
            object.__setattr__(self, "rewards", coerce_reward_map(self.rewards))
        if self.continuation_criteria:
            object.__setattr__(self, "continuation_criteria", coerce_thresholds(self.continuation_criteria))


@dataclass(frozen=True)
class _Beam:
    """One kept trajectory: its state at the last checkpoint and its lineage label."""

    state: State
    label: str


def _is_external_scorer(scorer: Scorer) -> bool:
    resources = getattr(scorer, "resources", None)
    if getattr(resources, "external_process", False):
        return True
    if isinstance(getattr(scorer, "provider", None), OracleProvider):
        return True
    return hasattr(scorer, "workflow")


def _unlisted_scorers(keys: Iterable[str], scorers: Mapping[str, Scorer], listed: set[str]) -> list[str]:
    """Return the scorers a set of metric keys needs that run on the workflow but not at this checkpoint."""
    return sorted(
        {
            prefix
            for key in keys
            if key != SEARCH_REWARD_KEY and "." in key and (prefix := key.split(".", 1)[0]) in scorers
            if prefix not in listed
        }
    )


def _normalize_checkpoints(
    checkpoints: Sequence[int] | Mapping[int, BeamCheckpoint],
    *,
    default_metric: str | None,
    default_lookahead: bool,
) -> dict[int, BeamCheckpoint]:
    """Return the checkpoints by step, from a step list or a mapping of already-built checkpoints.

    Untyped configuration — string keys, raw mappings, the ``use_clean_prediction`` spelling — is the spec
    layer's job: :class:`~bionemo_ir.experimental.workflows.programs.specs.BeamSearchSpec` coerces it and
    hands this constructor typed objects.
    """
    if isinstance(checkpoints, Mapping):
        if any(isinstance(step, bool) or not isinstance(step, int) for step in checkpoints):
            raise ValueError(f"checkpoint steps must be positive integers, got {list(checkpoints)}")
        check_steps(sorted(checkpoints), name="checkpoints", minimum=1)
        for step, cfg in checkpoints.items():
            if not isinstance(cfg, BeamCheckpoint):
                raise TypeError(f"checkpoint {step} expected BeamCheckpoint, got {type(cfg).__name__}")
        return dict(sorted(checkpoints.items()))

    steps = check_steps(checkpoints, name="checkpoints", minimum=1)
    if not default_metric:
        raise ValueError("metric is required when checkpoints are given as step integers")
    reward_map = {default_metric: RewardTerm(weight=1.0)}
    return {step: BeamCheckpoint(rewards=reward_map, lookahead=default_lookahead) for step in steps}


class BeamSearch(Program):
    """Prune trajectories at self-contained checkpoints: branch, score, and keep the best.

    The beam starts with ``beam_width`` states drawn from noise.
    At each configured checkpoint step every kept state branches ``n_branch`` times (or the
    checkpoint's own ``n_branch``) and advances to the checkpoint step. Each child is scored on a
    lookahead rollout to the end of the plan, or when ``lookahead=False`` (``use_clean_prediction``)
    on the engine's clean prediction (``readout(..., what="clean")``). Rewards are clipped,
    normalized, weighted into ``search.reward``, and the best ``beam_width`` children form the next
    beam. Equal scores prefer the lower branch index, then the lower parent rank.

    A checkpoint at the schedule end (``num_steps``) is optional. When omitted, every survivor of
    the last configured checkpoint finishes once without additional branching or selection (and
    without a final checkpoint ``search.reward``).

    When ``continuation_criteria`` is configured on a non-final checkpoint, an input task stops
    early only if every reward-selected survivor fails the raw-metric thresholds. When
    ``save_rollouts=True``, completed scoring rollouts passing ``save_criteria`` are appended after
    the final beam without duplicating final-beam members.

    Candidate ids record the lineage path: ``{task}_{replica}_{checkpoint}_{branch}...``.

    Draws, per task in order: replica ``r``'s ``init_state`` from context ``(task_id, "init", r)``;
    at checkpoint ``k``, for each kept state ``b`` in rank order and branch ``j``, ``advance`` from
    ``(task_id, k, b, j)`` and then any lookahead rollout from ``(task_id, k, b, j, "lookahead")``.
    When batched expansion runs (``len(beam) * branch_count > 1``, ``engine.capabilities.batched``,
    stackable states, and ``rng.mode != "compat"``), the batched ``engine.advance`` draws all
    children from the shared ``rng.context(task.task_id, k, "batch_advance")`` context, and any
    batched lookahead rollout draws from ``rng.context(task.task_id, k, "batch_lookahead")``.
    The selector receives ``(task_id, k, "select")``; the top-k rule draws nothing from it. If the
    last checkpoint precedes the plan's end, each final survivor's completion draws from
    ``(task_id, "final", r)``.

    Args:
        checkpoints: Strictly increasing positive steps as a sequence of ints (using ``metric`` and
            ``lookahead``) or mapping ``step -> BeamCheckpoint``. A checkpoint at ``num_steps`` is
            optional.
        beam_width: Trajectories kept per task.
        n_branch: Default children per kept trajectory at each checkpoint interval.
        metric: Metric maximized when checkpoints omit ``rewards`` (defaults to ``"search.reward"``
            when per-checkpoint ``rewards`` are supplied).
        lookahead: Default lookahead setting for shorthand checkpoints.
        save_rollouts: Also keep completed scoring rollouts (filtered by ``save_criteria``) that lost
            selection.
        save_criteria: Optional raw-metric thresholds for ``save_rollouts=True``.
        partial_t: Optional fraction of the plan already traversed, in ``[0, 1)``. Beam search corrupts the input
            to the step :meth:`Plan.step_at` maps it to, as :class:`Partial` does, instead of starting from noise.
            Upstream's ``partial_trajectory_fraction_steps`` is ``1 - partial_t``; its ``partial_t_backbone`` is a
            flow time, not this fraction. Mutually exclusive with ``resume_from``.
        save_states_dir: Optional directory where surviving beam states are saved as ``.pt`` files
            after each non-final checkpoint (requires ``engine.dump_state``).
        resume_from: Optional path to a saved checkpoint state ``.pt`` file to resume beam search
            from (mutually exclusive with ``partial_t``; requires ``engine.load_state``). One path is
            cloned into every beam slot. A sequence of exactly ``beam_width`` paths gives each slot its
            own state, so a beam chosen elsewhere resumes as chosen.
        export_children: Stop at the first checkpoint the run reaches, before pruning. Every child
            (``n_branch`` per kept state, in rank order) is scored as usual and returned, and its state is
            saved to ``save_states_dir`` (required) as ``{task}_step{step}_child{i}.pt``. The paths, in
            candidate order, are ``info["exported_states"]["paths"]``. A caller that ranks the children itself
            passes the chosen ones back through ``resume_from``.
        engine_name: Named engine slot to drive when multiple engines are supplied.
    """

    def __init__(
        self,
        checkpoints: Sequence[int] | Mapping[int, BeamCheckpoint],
        beam_width: int,
        n_branch: int,
        metric: str | None = None,
        lookahead: bool = True,
        *,
        save_rollouts: bool = False,
        save_criteria: Mapping[str, ThresholdSpec | Mapping[str, Any]] | None = None,
        partial_t: float | None = None,
        save_states_dir: str | Path | None = None,
        resume_from: str | Path | Sequence[str | Path] | None = None,
        export_children: bool = False,
        engine_name: str | None = None,
    ) -> None:
        if isinstance(beam_width, bool) or beam_width < 1 or isinstance(n_branch, bool) or n_branch < 1:
            raise ValueError("beam_width and n_branch must be at least 1")
        if save_criteria is not None and not save_rollouts:
            raise ValueError("save_criteria requires save_rollouts=True")
        if partial_t is not None and resume_from is not None:
            raise ValueError("partial_t and resume_from are mutually exclusive")
        if export_children and save_states_dir is None:
            raise ValueError("export_children requires save_states_dir")
        self.resume_from: Path | list[Path] | None = None
        if isinstance(resume_from, str | Path):
            if not resume_from:
                raise ValueError("resume_from requires a non-empty path")
            self.resume_from = Path(resume_from)
        elif resume_from is not None:
            if any(not path for path in resume_from):
                raise ValueError("resume_from requires non-empty paths")
            self.resume_from = [Path(path) for path in resume_from]
            if len(resume_from) != beam_width:
                raise ValueError(
                    f"resume_from names {len(resume_from)} states and the beam is {beam_width} wide; "
                    "give one path, or one per beam slot"
                )
        if partial_t is not None and (
            isinstance(partial_t, bool) or not math.isfinite(partial_t) or not 0.0 <= partial_t < 1.0
        ):
            raise ValueError(f"partial_t must lie in [0, 1), got {partial_t!r}")
        self.checkpoints = _normalize_checkpoints(
            checkpoints,
            default_metric=metric,
            default_lookahead=lookahead,
        )
        self.beam_width = beam_width
        self.n_branch = n_branch
        self._default_metric = metric
        self.metric = metric or SEARCH_REWARD_KEY
        self.lookahead = lookahead
        self.save_rollouts = save_rollouts
        self.save_criteria = coerce_thresholds(save_criteria) if save_criteria is not None else {}
        self.partial_t = None if partial_t is None else float(partial_t)
        self.save_states_dir = None if save_states_dir is None else Path(save_states_dir)
        self.export_children = export_children
        self.engine_name = engine_name
        self.requires = Capabilities(
            segmentable=True,
            branchable=True,
            partial=self.partial_t is not None,
            context_rng=True,
            carries_aux_state=any(not cp.lookahead for cp in self.checkpoints.values()),
        )
        self.selector = TopKSelector(beam_width)

    def _validate_against_plan_and_scorers(self, num_steps: int, scorers: Mapping[str, Scorer]) -> list[int]:
        steps = list(self.checkpoints)
        if steps[-1] > num_steps:
            raise ValueError(f"checkpoint {steps[-1]} lies beyond the plan's {num_steps} steps")

        save_keys = required_threshold_keys(self.save_criteria) if self.save_rollouts and self.save_criteria else set()
        for step, cp in self.checkpoints.items():
            if step == num_steps and not cp.lookahead:
                raise ValueError("a checkpoint at the schedule end cannot use clean prediction (lookahead=False)")
            if step == num_steps and cp.continuation_criteria:
                raise ValueError("continuation_criteria must target checkpoints before the schedule end")
            if cp.scorer_names is None:
                if not cp.lookahead:
                    external = [name for name, scorer in scorers.items() if _is_external_scorer(scorer)]
                    if external:
                        raise ValueError(
                            f"checkpoint {step} with lookahead=False cannot run external/oracle scorers: {external}"
                        )
                continue

            unknown = sorted(set(cp.scorer_names) - set(scorers))
            if unknown:
                raise ValueError(f"checkpoint {step} requests unknown scorers: {unknown}")
            if not cp.lookahead:
                external = [name for name in cp.scorer_names if _is_external_scorer(scorers[name])]
                if external:
                    raise ValueError(
                        f"checkpoint {step} with lookahead=False cannot select external/oracle scorers: {external}"
                    )

            listed = set(cp.scorer_names)
            if cp.rewards is not None:
                reward_keys = {key for key, term in cp.rewards.items() if term.weight != 0.0}
            elif self._default_metric:
                reward_keys = {self._default_metric}
            else:
                reward_keys = set()
            # A reward or criterion names a scorer by the prefix of its key; one that runs elsewhere but not
            # here would leave the key missing at this checkpoint.
            for label, keys in (
                ("rewards", reward_keys),
                ("continuation_criteria", required_threshold_keys(cp.continuation_criteria)),
                ("save_criteria", save_keys if cp.lookahead else set()),
            ):
                missing = _unlisted_scorers(keys, scorers, listed)
                if missing:
                    where = (
                        f"save_criteria at rollout checkpoint {step}"
                        if label == "save_criteria"
                        else f"checkpoint {step} {label}"
                    )
                    raise ValueError(f"{where} require unlisted scorers: {missing}")
        return steps

    @staticmethod
    def _require_engine_method(engine: Engine, method_name: str, option_name: str) -> Callable[..., Any]:
        method = getattr(engine, method_name, None)
        if not callable(method):
            raise NotImplementedError(
                f"{type(engine).__name__} does not implement {method_name}() required by {option_name}"
            )
        return method

    def _load_resumed_states(self, engine: Engine) -> list[tuple[State, Any]]:
        """One ``(state, step)`` per beam slot: the one saved state repeated, or each slot's own."""
        load_state = self._require_engine_method(engine, "load_state", "resume_from")
        paths = self.resume_from if isinstance(self.resume_from, list) else [self.resume_from] * self.beam_width
        loaded: dict[Path, tuple[State, Any]] = {}
        for path in paths:
            if path in loaded:
                continue
            payload = torch.load(path, map_location="cpu", weights_only=True)
            resumed = load_state(payload)
            start = getattr(resumed, "step", None)
            if start is None and isinstance(payload, Mapping):
                start = payload.get("step")
            loaded[path] = (resumed, start)
        steps = {loaded[path][1] for path in paths}
        if len(steps) > 1:
            raise ValueError(f"resumed states sit at different steps {sorted(map(str, steps))}; a beam has one step")
        return [loaded[path] for path in paths]

    def run(
        self, tasks: Sequence[Task], engines: EngineInput, scorers: Mapping[str, Scorer], rng: RngPlan
    ) -> list[CandidateSet]:
        """Return, per task, the final beam, best first, plus saved rollouts, and children scored."""
        engine = resolve_engine(engines, self.engine_name)
        resumed = self._load_resumed_states(engine) if self.resume_from is not None and tasks else None
        return [self._search(task, engine, scorers, rng, resumed=resumed) for task in tasks]

    def _initial_beam(
        self,
        task: Task,
        engine: Engine,
        prepared: object,
        plan: Plan,
        steps: list[int],
        rng: RngPlan,
        *,
        resumed: list[tuple[State, Any]] | None = None,
    ) -> tuple[list[_Beam], int, list[int], dict[str, Any]]:
        """Initialize the beam from noise, partial corruption, or a saved checkpoint state."""
        num_steps = plan.num_steps
        info: dict[str, Any] = {}
        active_steps = steps
        if self.resume_from is not None:
            slots = resumed if resumed is not None else self._load_resumed_states(engine)
            start = slots[0][1]
            if isinstance(start, bool) or not isinstance(start, int) or not 0 <= start < num_steps:
                raise ValueError(f"resumed state step must be an integer in [0, {num_steps}), got {start!r}")
            active_steps = [step for step in steps if step > start]
            info["resumed_from"] = (
                [str(path) for path in self.resume_from]
                if isinstance(self.resume_from, list)
                else str(self.resume_from)
            )
            info["start_step"] = start
            states = (state for state, _ in slots)

            def make_mode() -> InitMode:
                return InitMode("given", given=next(states).clone())
        elif self.partial_t is not None:
            start = plan.step_at(self.partial_t)
            if start >= num_steps:
                raise ValueError(
                    f"partial_t={self.partial_t} maps to step {start} >= plan end {num_steps}, leaving no step to run"
                )
            unreachable = [step for step in steps if step <= start]
            if unreachable:
                raise ValueError(f"checkpoints {unreachable} are not strictly greater than partial start step {start}")
            info["start_step"] = start
            partial_t = self.partial_t

            def make_mode() -> InitMode:
                return InitMode("corrupt", t=partial_t)
        else:
            start = 0

            def make_mode() -> InitMode:
                return InitMode("noise")

        beam = [
            _Beam(engine.init_state(prepared, make_mode(), rng.context(task.task_id, "init", r)), str(r))
            for r in range(self.beam_width)
        ]
        return beam, start, active_steps, info

    def _save_beam_states(
        self, task_id: str, engine: Engine, beam: Sequence[_Beam], step: int, save_dir: Path, *, stem: str = "beam"
    ) -> list[str]:
        dump_state = self._require_engine_method(engine, "dump_state", "save_states_dir")
        save_dir.mkdir(parents=True, exist_ok=True)
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", task_id) or "task"
        paths: list[str] = []
        for rank, member in enumerate(beam):
            out_path = save_dir / f"{safe_id}_step{step}_{stem}{rank}.pt"
            torch.save(dump_state(member.state), out_path)
            paths.append(str(out_path))
        return paths

    def _search(
        self,
        task: Task,
        engine: Engine,
        scorers: Mapping[str, Scorer],
        rng: RngPlan,
        *,
        resumed: list[tuple[State, Any]] | None = None,
    ) -> CandidateSet:
        prepared = engine.prepare(task.batch)
        plan = engine.plan(task)
        num_steps = plan.num_steps
        steps = self._validate_against_plan_and_scorers(num_steps, scorers)

        beam, start, active_steps, info = self._initial_beam(task, engine, prepared, plan, steps, rng, resumed=resumed)
        rng = rng.for_search(start, active_steps)
        considered, kept, saved_rollouts = 0, [], []
        for k, end in enumerate(active_steps):
            cp = self.checkpoints[end]
            branch_count = cp.n_branch if cp.n_branch is not None else self.n_branch
            kept = []
            children, scored = self._expand_checkpoint(
                task, engine, prepared, beam, k, start, end, num_steps, branch_count, rng, cp
            )
            beam = []
            if end == num_steps:
                children = []

            cp_scorers = scorers if cp.scorer_names is None else {name: scorers[name] for name in cp.scorer_names}
            scored = apply_scorers(scored, cp_scorers)
            scored, selection_scores = self._score_candidates(scored, cp)
            considered += len(scored)

            if self.export_children:
                return self._export(task, engine, children, scored, end, num_steps, considered, info)

            # Expansion and scoring visit each parent's children together. Upstream flattens the
            # score matrix by branch first, so present that order to the stable top-k selector.
            order = [i for branch in range(branch_count) for i in range(branch, len(scored), branch_count)]
            selected = self.selector.select(
                [selection_scores[i] for i in order],
                None,
                rng.context(task.task_id, k, "select"),
            )
            parent_indices = [order[i] for i in selected.indices]

            if cp.continuation_criteria:
                passes = evaluate_thresholds(
                    [c.metrics for c in scored],
                    cp.continuation_criteria,
                    context=f"continuation_criteria at step {end}",
                )
                continuing = any(passes[idx] for idx in parent_indices)
            else:
                continuing = True

            if continuing and not any(math.isfinite(score) for score in selection_scores):
                raise ValueError(f"No finite rewards at checkpoint step {end} for task {task.task_id!r}")

            survivor_indices = set(parent_indices) if end == num_steps else set()
            if self.save_rollouts and (end == num_steps or cp.lookahead):
                save_mask = (
                    evaluate_thresholds(
                        [c.metrics for c in scored],
                        self.save_criteria,
                        context=f"save_criteria at step {end}",
                    )
                    if self.save_criteria
                    else [True] * len(scored)
                )
                for idx, passed in enumerate(save_mask):
                    if passed and idx not in survivor_indices:
                        saved_id = (
                            f"{scored[idx].candidate_id}_rollout" if end < num_steps else scored[idx].candidate_id
                        )
                        saved_rollouts.append(
                            replace(
                                scored[idx],
                                candidate_id=saved_id,
                                provenance={**scored[idx].provenance, "rollout": True},
                            )
                        )

            if not continuing:
                del children, scored
                return CandidateSet(task.task_id, saved_rollouts, considered=considered, info=info)

            if end != num_steps:
                beam = [children[i] for i in parent_indices]
                if self.save_states_dir is not None:
                    info.setdefault("saved_states", {})[end] = self._save_beam_states(
                        task.task_id, engine, beam, end, self.save_states_dir
                    )
            kept = [scored[i] for i in parent_indices]
            del children, scored
            start = end

        if not active_steps or active_steps[-1] < num_steps:
            # Schedule end was omitted (or resume started at/after the last checkpoint): finish every survivor once.
            completed: list[Candidate] = []
            for rank, survivor in enumerate(beam):
                final_state = engine.advance(
                    prepared,
                    survivor.state,
                    Segment(start, num_steps),
                    rng.context(task.task_id, "final", rank),
                )
                readout = engine.readout(prepared, final_state)
                if len(readout) != 1:
                    raise ValueError(
                        f"BeamSearch scores one candidate per state; give each task one member, got {len(readout)}"
                    )
                completed.append(lineage(task, survivor.label, readout, {"checkpoint": "final", "beam_rank": rank})[0])
            kept = apply_scorers(completed, scorers)
            considered += len(kept)

        return CandidateSet(task.task_id, [*kept, *saved_rollouts], considered=considered, info=info)

    def _export(
        self,
        task: Task,
        engine: Engine,
        children: Sequence[_Beam],
        scored: list[Candidate],
        end: int,
        num_steps: int,
        considered: int,
        info: dict[str, Any],
    ) -> CandidateSet:
        """Return every scored child, unpruned, with each one's state saved for a later ``resume_from``."""
        if end == num_steps:
            raise ValueError(f"export_children needs a checkpoint before the plan's end {num_steps}, got {end}")
        assert self.save_states_dir is not None  # checked in the constructor
        paths = self._save_beam_states(task.task_id, engine, children, end, self.save_states_dir, stem="child")
        info["exported_states"] = {"step": end, "paths": paths}
        return CandidateSet(task.task_id, list(scored), considered=considered, info=info)

    def _score_candidates(
        self, candidates: Sequence[Candidate], cp: BeamCheckpoint
    ) -> tuple[list[Candidate], list[float]]:
        if cp.rewards is not None:
            rewards = [compute_reward(c.metrics, cp.rewards) for c in candidates]
            updated = [c.with_metrics({SEARCH_REWARD_KEY: r}) for c, r in zip(candidates, rewards, strict=True)]
            return updated, rewards
        if self._default_metric is None:
            rewards = [compute_reward(c.metrics, {}) for c in candidates]
            updated = [c.with_metrics({SEARCH_REWARD_KEY: r}) for c, r in zip(candidates, rewards, strict=True)]
            return updated, rewards
        # Kept inline rather than routed through compute_reward: a weighted sum starting at 0.0 would publish
        # +0.0 for a metric of -0.0, and this value is checked for bit-exactness against the upstream search.
        rewards = [
            float(val)
            if isinstance(val := c.metrics.get(self._default_metric), int | float)
            and not isinstance(val, bool)
            and math.isfinite(float(val))
            else float("-inf")
            for c in candidates
        ]
        updated = [c.with_metrics({SEARCH_REWARD_KEY: r}) for c, r in zip(candidates, rewards, strict=True)]
        return updated, rewards

    def _expand_checkpoint(
        self,
        task: Task,
        engine: Engine,
        prepared: object,
        beam: Sequence[_Beam],
        k: int,
        start: int,
        end: int,
        num_steps: int,
        branch_count: int,
        rng: RngPlan,
        cp: BeamCheckpoint,
    ) -> tuple[list[_Beam], list[Candidate]]:
        total_children = len(beam) * branch_count
        stack_fn = getattr(type(beam[0].state), "stack", None) if beam else None
        if total_children > 1 and engine.capabilities.batched and callable(stack_fn) and rng.mode == "keyed":
            return self._expand_batched(
                task, engine, prepared, beam, stack_fn, k, start, end, num_steps, branch_count, rng, cp
            )
        children: list[_Beam] = []
        scored: list[Candidate] = []
        for b, parent in enumerate(beam):
            for j in range(branch_count):
                ctx = rng.context(task.task_id, k, b, j)
                child = _Beam(
                    engine.advance(prepared, parent.state, Segment(start, end), ctx),
                    f"{parent.label}_{k}_{j}",
                )
                children.append(child)
                scored.append(self._score_one(task, engine, prepared, child, end, num_steps, rng, (k, b, j), cp))
        return children, scored

    def _expand_batched(
        self,
        task: Task,
        engine: Engine,
        prepared: object,
        beam: Sequence[_Beam],
        stack_fn: Callable[[Sequence[State]], State],
        k: int,
        start: int,
        end: int,
        num_steps: int,
        branch_count: int,
        rng: RngPlan,
        cp: BeamCheckpoint,
    ) -> tuple[list[_Beam], list[Candidate]]:
        child_meta = [(b, j, f"{parent.label}_{k}_{j}") for b, parent in enumerate(beam) for j in range(branch_count)]
        stacked = stack_fn([parent.state for parent in beam for _ in range(branch_count)])
        batched_children = engine.advance(
            prepared, stacked, Segment(start, end), rng.context(task.task_id, k, "batch_advance")
        )
        children = (
            [_Beam(batched_children.select([idx]), label) for idx, (_, _, label) in enumerate(child_meta)]
            if end < num_steps
            else []
        )
        if end == num_steps:
            readouts = engine.readout(prepared, batched_children)
        elif cp.lookahead:
            rollouts = engine.advance(
                prepared,
                batched_children,
                Segment(end, num_steps),
                rng.context(task.task_id, k, "batch_lookahead"),
            )
            readouts = engine.readout(prepared, rollouts)
        else:
            readouts = engine.readout(prepared, batched_children, what="clean")
        if len(readouts) != len(child_meta):
            raise ValueError(f"BeamSearch batched readout expected {len(child_meta)} candidates, got {len(readouts)}")
        scored = [
            lineage(
                task,
                label,
                [cand],
                {
                    "checkpoint": k,
                    "step": end,
                    "parent_rank": b,
                    "branch": j,
                    "is_clean_prediction": end < num_steps and not cp.lookahead,
                },
            )[0]
            for (b, j, label), cand in zip(child_meta, readouts, strict=True)
        ]
        return children, scored

    def _score_one(
        self,
        task: Task,
        engine: Engine,
        prepared: object,
        child: _Beam,
        end: int,
        num_steps: int,
        rng: RngPlan,
        key: tuple[int, int, int],
        cp: BeamCheckpoint,
    ) -> Candidate:
        """Read out the candidate that stands for ``child``: its lookahead, its clean prediction, or itself."""
        if end == num_steps:
            readout = engine.readout(prepared, child.state)
        elif cp.lookahead:
            rollout = engine.advance(
                prepared, child.state, Segment(end, num_steps), rng.context(task.task_id, *key, "lookahead")
            )
            readout = engine.readout(prepared, rollout)
        else:
            readout = engine.readout(prepared, child.state, what="clean")
        if len(readout) != 1:
            raise ValueError(
                f"BeamSearch scores one candidate per state; give each task one member, got {len(readout)}"
            )
        k, b, j = key
        return lineage(
            task,
            child.label,
            readout,
            {
                "checkpoint": k,
                "step": end,
                "parent_rank": b,
                "branch": j,
                "is_clean_prediction": end < num_steps and not cp.lookahead,
            },
        )[0]


__all__ = ["BeamCheckpoint", "BeamSearch"]
