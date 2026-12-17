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

"""Processor adapters and registry: how a domain runs ``prep -> model -> post``.

A :class:`ProcessorAdapter` connects a domain's data preparation, model engine, and trailing writers
to the workflow runtime. It declares the validation models for its engine and stage settings, builds
the ``prep`` stages (before the model slot) and ``post`` stages (trailing writer stages after the
model slot), supplies the :class:`EngineBinding` for the model slot (where postprocessing and
restoration stay so scorers always see decoded candidates), and maps pipeline rows to tasks and back.

This module sits below :mod:`bionemo_ir.experimental.workflows.config` in the dependency order and
never imports configuration or builder modules.
"""

from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, ClassVar

import torch
from pydantic import BaseModel

from bionemo_ir.data.columns import (
    CANDIDATES_COLUMN,
    CONDITIONING_COLUMN,
    CONSIDERED_COLUMN,
    INFO_COLUMN,
    RESULT_COLUMNS,
    SAMPLING_SEED_COLUMN,
    STAGE_TIMING_COLUMN,
)
from bionemo_ir.data.features.rng import coerce_seed, ensure_seed
from bionemo_ir.experimental.workflows.candidates import (
    PROVENANCE_COLUMNS,
    RNG_MODE_PROVENANCE,
    SEED_PROVENANCE,
    TIMING_COLUMNS,
    TIMING_INFO_KEY,
    Candidate,
    CandidateSet,
    provenance_from_columns,
)
from bionemo_ir.experimental.workflows.components import ModelComponentsFactory
from bionemo_ir.experimental.workflows.contracts import Capabilities, Engine, Program, Task
from bionemo_ir.experimental.workflows.processor import build_engine_stage_map_kwargs
from bionemo_ir.experimental.workflows.rng import NULL_PLAN, RngPlan, is_null_context
from bionemo_ir.experimental.workflows.stage import (
    EngineStageConfig,
    StatefulStage,
    StatefulStageUDF,
    resolve_stage_config,
)

if TYPE_CHECKING:
    from bionemo_ir.experimental.workflows.config import ExecutionSpec, WorkflowConfig

_RECORD_ID = StatefulStageUDF.RECORD_ID_IN_BATCH_COLUMN
_IDX_IN_BATCH = StatefulStageUDF.IDX_IN_BATCH_COLUMN

#: Default processor adapter when none is given explicitly.
DEFAULT_ADAPTER = "folding"


def resolve_device(requested: str | None = None) -> str:
    """Return the device a model runs on: ``requested`` as named, such as ``cuda:1``, else CUDA when there is one."""
    if requested is not None:
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def cpu_stage_defaults(execution: ExecutionSpec) -> dict[str, Any]:
    """Return the settings a CPU stage inherits from the workflow's execution when it names none of its own."""
    return {
        "batch_size": execution.batch_size,
        "compute": execution.concurrency,
        "runtime_env": execution.runtime_env,
    }


def coerce_capabilities(raw: Capabilities | Mapping[str, Any]) -> Capabilities:
    """Return ``raw`` as :class:`Capabilities`: a factory may give a mapping so that it imports no contracts."""
    if isinstance(raw, Capabilities):
        return raw
    if isinstance(raw, Mapping):
        return Capabilities(**raw)
    raise TypeError(f"expected Capabilities or mapping, got {type(raw).__name__}")


_UNIMPLEMENTED_FACTORY_HOOKS = frozenset(
    {
        ModelComponentsFactory.get_model_class.__func__,
        ModelComponentsFactory.get_tokenizer.__func__,
        ModelComponentsFactory.get_feature_factory.__func__,
        ModelComponentsFactory.get_postprocessor.__func__,
    }
)


def factory_hook(factory: Any | None, name: str) -> Callable[..., Any] | None:
    """Return one of a factory's optional hooks, or ``None`` when that factory omits or does not implement it."""
    hook = getattr(factory, name, None)
    if not callable(hook) or getattr(hook, "__func__", hook) in _UNIMPLEMENTED_FACTORY_HOOKS:
        return None
    return hook


@dataclass(frozen=True)
class EngineBinding:
    """How a processor adapter configures the runtime's model slot (``ProgramStage``).

    Attributes:
        engine_args: Worker construction arguments passed to ``adapter.create_engine``.
        map_batches_kwargs: Ray placement / device resources (e.g. ``num_gpus``) for the model slot.
        drop_keys: Optional columns dropped when packing the model slot's output.
    """

    engine_args: Mapping[str, Any]
    map_batches_kwargs: Mapping[str, Any] = field(default_factory=dict)
    drop_keys: list[str] | None = None


def engine_stage_binding(
    stage: bool | dict[str, Any] | EngineStageConfig,
    execution: ExecutionSpec,
    engine_args: Mapping[str, Any],
) -> EngineBinding:
    """Return the binding of a model slot that runs one engine on ``engine_args["device"]``.

    Args:
        stage: The slot's ``stages.engine`` section: its batch size and Ray resources. A GPU is reserved when the
            device is CUDA or omitted under Ray (so a CPU-only driver still schedules GPU actors).
        execution: The workflow's executor settings.
        engine_args: Worker construction arguments for :meth:`ProcessorAdapter.create_engine`, with ``device``
            named explicitly or ``None`` for worker-side resolution via :func:`resolve_device`.
    """
    resolved = resolve_stage_config(stage, EngineStageConfig, {"batch_size": execution.batch_size})
    device = engine_args.get("device")
    if device is None:
        use_gpu = execution.backend == "ray" or torch.cuda.is_available()
    else:
        use_gpu = torch.device(device).type == "cuda"
    num_gpus = resolved.num_gpus if use_gpu else 0
    map_kwargs = build_engine_stage_map_kwargs(
        resolved,
        num_gpus=num_gpus,
        max_concurrent_batches=execution.max_concurrent_batches,
        accelerator_type=execution.accelerator_type,
        runtime_env=execution.runtime_env,
        executor_backend=execution.backend,
    )
    return EngineBinding(engine_args=dict(engine_args), map_batches_kwargs=map_kwargs)


class ProcessorAdapter(ABC):
    """Abstract adapter for a domain processor: ``prep -> model (Program over Engine) -> post``.

    The runtime constructs the stage graph around one model slot (:class:`ProgramStage`), placing
    :meth:`prep_stages` ahead of it and :meth:`post_stages` behind it, so "exactly one model slot"
    holds by construction. Domain postprocessing and structure restoration run inside the engine's
    model slot (``readout`` / ``execute``) so scorers always inspect decoded candidates; trailing
    ``post_stages`` handle serialization and disk writing.

    Attributes:
        name: Adapter name in ``WorkflowConfig.adapter`` / ``EngineSpec.family``.
        engine_spec: Pydantic model class validating this adapter's ``engine`` section.
        stages_spec: Pydantic model class validating this adapter's ``stages`` section.
    """

    name: ClassVar[str]
    engine_spec: ClassVar[type[BaseModel]]
    stages_spec: ClassVar[type[BaseModel]]
    #: Whether a row's seed keys the RNG plan under a program that draws nothing, such as ``SinglePass``. A domain
    #: whose engine reads the request's own seed (folding) sets ``False``, so the request keeps its seed.
    seed_keys_plan: ClassVar[bool] = True
    #: The ``STAGE_TIMING_COLUMN`` entry that holds the model slot's wall time.
    timing_key: ClassVar[str] = "ProgramStage"
    #: The names this adapter accepts in ``Workflow.run(..., overrides=...)``. None by default.
    request_overrides: ClassVar[tuple[str, ...]] = ()
    #: Row columns of a request's overrides that a stage after the model slot reads, so ``to_row`` carries them on.
    carried_override_columns: ClassVar[tuple[str, ...]] = ()

    # Engine capabilities and config validation ------------------------------------------------------

    @abstractmethod
    def capabilities(self, engine: Any) -> Capabilities:
        """Return what the engine configured by ``engine`` can do before weights load."""

    def engine_label(self, engine: Any) -> str:
        """Return how capability errors name ``engine``."""
        return f"the {engine.model_source} {self.name} engine"

    def validate_engine(self, engine: Any) -> None:
        """Reject an engine configuration this adapter cannot run.

        ``WorkflowConfig`` calls it for every engine of the configuration, each on the adapter of its own family, and
        a scorer that wraps a registered model calls it for that engine.
        """
        del engine

    def validate(
        self,
        engine: Any,
        program: Any,
        stages: Any,
        execution: Any,
        scorers: Mapping[str, Any],
    ) -> None:
        """Reject a workflow this adapter cannot run. Called when ``WorkflowConfig`` validates.

        ``engine`` is the primary engine, ``None`` for a program that drives no engine, such as ``Rescore``.
        """
        del engine, program, stages, execution, scorers

    # Stage graph: prep -> model slot -> post --------------------------------------------------------

    def prep_stages(self, engine: Any, stages: Any, execution: Any) -> Sequence[StatefulStage]:
        """Return the stages that prepare inputs before the model slot."""
        del engine, stages, execution
        return ()

    @abstractmethod
    def engine_binding(self, engine: Any, stages: Any, execution: Any) -> EngineBinding:
        """Return the model-slot arguments and device resources for ``engine``."""

    def post_stages(self, engine: Any, stages: Any, execution: Any) -> Sequence[StatefulStage]:
        """Return trailing stages (such as writers) that follow the model slot."""
        del engine, stages, execution
        return ()

    # Worker-side model-slot hooks -----------------------------------------------------------------

    @abstractmethod
    def create_engine(self, engine_args: Mapping[str, Any]) -> Engine:
        """Create an :class:`Engine` on the worker from ``EngineBinding.engine_args``."""

    def to_task(self, row: Mapping[str, Any]) -> Task:
        """Map one row into the :class:`Task` handed to ``Program.run``.

        The row's ``__conditioning__`` rides along, and the candidates it lists in ``__candidates__`` become the
        task's candidates, which a program that scores existing structures, such as ``Rescore``, reads.
        """
        raw_id = row.get(_RECORD_ID)
        if raw_id is None:
            raw_id = row.get(_IDX_IN_BATCH, "0")
        task_id = str(raw_id)
        candidates = self.unpack_candidates(row, task_id) or ()
        return Task(
            task_id=task_id,
            batch=row,
            candidates=tuple(candidates),
            conditioning=dict(row.get(CONDITIONING_COLUMN) or {}),
        )

    def configured_seed(self, config: WorkflowConfig) -> int | None:
        """Return the seed a request takes when it names none and the configuration pins one, else ``None``.

        An adapter whose stages take a default seed from their settings (folding: ``init_context={"random_seed": N}``
        on the feature-generator stage) returns it here, so ``Workflow.run`` honors the pin instead of drawing.
        """
        del config
        return None

    def override_columns(self, config: WorkflowConfig, overrides: Mapping[str, Any]) -> dict[str, Any]:
        """Return the row columns that carry one request's ``overrides``, after validating them.

        The names in ``overrides`` are already known to be in :attr:`request_overrides`. An adapter that lists names
        there implements this, and raises ``ValueError`` for a value its stages could not honor.
        """
        del config, overrides
        return {}

    def request_columns(self, config: WorkflowConfig, overrides: Mapping[str, Any] | None) -> dict[str, Any]:
        """Return the row columns for one request's per-request ``overrides``, or ``{}`` for none.

        Raises:
            ValueError: ``overrides`` is not a mapping, names something this adapter does not take, or a value its
                stages cannot honor.
        """
        if overrides is None:
            return {}
        if not isinstance(overrides, Mapping):
            raise ValueError(f"overrides must be a mapping or None, got {type(overrides).__name__}")
        if not overrides:
            return {}
        unknown = sorted(set(overrides) - set(self.request_overrides))
        if unknown:
            takes = ", ".join(repr(name) for name in self.request_overrides) or "none"
            raise ValueError(f"the {self.name} workflow takes no per-request override {unknown}; it takes {takes}")
        return self.override_columns(config, overrides)

    def request_seed(self, row: MutableMapping[str, Any]) -> int:
        """Return the seed ``row`` runs under: its ``__sampling_seed``, else its ``random_seed``.

        ``Workflow.run`` seeds every row. A row that a caller passed to the processor without a seed and that no stage
        seeded gets a fresh one here, stored under ``random_seed``.
        """
        raw = row.get(SAMPLING_SEED_COLUMN)
        return ensure_seed(row) if raw is None else coerce_seed(raw)

    def rng_plan(self, row: MutableMapping[str, Any], program: Program, engine_args: Mapping[str, Any]) -> RngPlan:
        """Return the RNG plan for ``row`` under ``program``.

        A program that needs ``context_rng`` always gets a plan, rooted at the row's seed (:meth:`request_seed`). A
        program that draws nothing gets :data:`NULL_PLAN` when ``seed_keys_plan`` is false, so the engine keeps the
        randomness its input carries; otherwise the seed keys the plan, and a keyed ``SinglePass`` replays ``BestOfN``'s
        first member.

        Args:
            row: The row the program runs on.
            program: The program.
            engine_args: The model slot's :class:`EngineBinding` arguments. ``device`` places the plan's generators
                (``cpu`` when absent; resolved on the worker via :func:`resolve_device` when ``None``) and ``rng_mode``
                (``keyed`` by default, ``compat`` or ``rfd4``) says what a key means.
        """
        multi = program.required_engines()
        needs_rng = (
            any(caps.context_rng for caps in multi.values()) if multi is not None else program.requires.context_rng
        )
        if not needs_rng and not self.seed_keys_plan:
            return NULL_PLAN
        device = resolve_device(engine_args["device"]) if "device" in engine_args else "cpu"
        return RngPlan.for_seed(
            self.request_seed(row),
            mode=engine_args.get("rng_mode") or "keyed",
            device=device,
            **({"steps": engine_args["rng_steps"]} if engine_args.get("rng_steps") else {}),
        )

    def run_provenance(self, row: MutableMapping[str, Any], plan: RngPlan) -> dict[str, Any]:
        """Return what a run records about its randomness: the seed it is rooted at and how its plan draws.

        Programs copy it onto every candidate they name, so a scorer inside the run replays the candidate it scores.
        Under :data:`NULL_PLAN` the engine keeps the randomness its input carries, so only the request's own seed is
        recorded, and no mode.
        """
        if is_null_context(plan.shared):
            return {SEED_PROVENANCE: self.request_seed(row)}
        return {SEED_PROVENANCE: plan.seed, RNG_MODE_PROVENANCE: plan.mode}

    def to_row(self, row: Mapping[str, Any], result: CandidateSet, elapsed: float) -> dict[str, Any]:
        """Map the model slot's :class:`CandidateSet` back into a pipeline row.

        The row lists every kept candidate in ``__candidates__`` (one entry each, however many are kept), puts the
        first candidate's payload at the top level where a writer reads it, and carries ``__considered__`` and
        ``__conditioning__``. ``row_fields`` adds the columns of a domain, and the wall time of the model slot goes
        under :attr:`timing_key`. :meth:`unpack_candidates` reads the layout back.
        """
        entries = [self.candidate_entry(candidate) for candidate in result.candidates]
        timing = dict(row.get(STAGE_TIMING_COLUMN) or {})
        timing[self.timing_key] = self.model_seconds(result, elapsed)
        return {
            **(entries[0]["payload"] if entries else {}),
            **{column: row[column] for column in self.carried_override_columns if column in row},
            **self.carry_fields(result),
            CANDIDATES_COLUMN: entries,
            **self.row_fields(result, entries),
            "time_taken": elapsed,
            STAGE_TIMING_COLUMN: timing,
        }

    def row_fields(self, result: CandidateSet, entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Return the columns a domain adds to its row, such as the ones its writer reads. None by default."""
        del result, entries
        return {}

    def model_seconds(self, result: CandidateSet, elapsed: float) -> float:
        """Return the seconds the model slot spent, for the stage timing; ``elapsed`` unless the engine times itself."""
        del result
        return elapsed

    def from_row(self, row: Mapping[str, Any], task_id: str) -> CandidateSet:
        """Return the :class:`CandidateSet` a finished row carries: the inverse of :meth:`to_row`.

        A row that lists its candidates gives them back with their id, metrics, provenance and conditioning. A row of
        one candidate is also its own payload: what a later stage adds to the row reaches the candidate, and what the
        stage leaves out of it stays, so a writer that returns less than the payload loses nothing. A flat row, which
        the folding and scoring writers return, lists none and is one candidate: the request's, with the seed and draw
        mode that its columns keep (:func:`provenance_columns`).
        """
        candidates = self.unpack_candidates(row, task_id)
        payload = {key: value for key, value in row.items() if key not in RESULT_COLUMNS}
        if candidates is None:
            conditioning = dict(row.get(CONDITIONING_COLUMN) or {})
            candidates = [
                Candidate(
                    task_id,
                    {key: value for key, value in payload.items() if key not in PROVENANCE_COLUMNS.values()},
                    self.result_metrics(row),
                    provenance_from_columns(row),
                    task_id=task_id,
                    conditioning=conditioning,
                )
            ]
        elif len(candidates) == 1:
            candidates = [replace(candidates[0], payload={**candidates[0].payload, **payload})]
        timing = {
            column: dict(value) if isinstance(value, Mapping) else value
            for column in TIMING_COLUMNS
            if (value := row.get(column)) is not None
        }
        return CandidateSet(
            task_id,
            candidates,
            considered=int(row.get(CONSIDERED_COLUMN, len(candidates))),
            info={**({TIMING_INFO_KEY: timing} if timing else {}), **(row.get(INFO_COLUMN) or {})},
        )

    def unpack_candidates(self, row: Mapping[str, Any], task_id: str) -> list[Candidate] | None:
        """Return the candidates ``row`` lists in ``__candidates__``, or ``None`` for a row that lists none.

        This is the inverse of :meth:`to_row`: a stage that rebuilds candidates from a row, and ``Workflow.run``,
        read them through it. An entry's own metrics, provenance and conditioning stay with its candidate; the row's
        ``__conditioning__`` stands in for an entry that has none.
        """
        entries = row.get(CANDIDATES_COLUMN)
        if entries is None:
            return None
        conditioning = dict(row.get(CONDITIONING_COLUMN) or {})
        return [
            Candidate(
                candidate_id=str(entry.get("candidate_id") or task_id),
                payload=dict(entry.get("payload") or {}),
                metrics=dict(entry.get("metrics") or self.result_metrics(entry.get("payload") or {})),
                provenance=dict(entry.get("provenance") or {}),
                task_id=task_id,
                conditioning=dict(entry.get("conditioning") or conditioning),
            )
            for entry in entries
        ]

    def carry_fields(self, result: CandidateSet) -> dict[str, Any]:
        """Return the fields every row carries from its candidate set.

        They are the ``__considered__`` count, the shared ``__conditioning__`` and the program's ``__info__``.
        """
        fields: dict[str, Any] = {CONSIDERED_COLUMN: result.considered}
        if result.info:
            fields[INFO_COLUMN] = dict(result.info)
        conditioning = result.candidates[0].conditioning if result.candidates else {}
        if conditioning:
            fields[CONDITIONING_COLUMN] = dict(conditioning)
        return fields

    def candidate_entry(self, candidate: Candidate) -> dict[str, Any]:
        """Return the ``__candidates__`` entry of one candidate."""
        return {
            "candidate_id": candidate.candidate_id,
            "payload": dict(self._mapping_payload(candidate)),
            "metrics": self.entry_metrics(candidate),
            "provenance": dict(candidate.provenance),
            "conditioning": dict(candidate.conditioning),
        }

    def entry_metrics(self, candidate: Candidate) -> dict[str, float]:
        """Return the metrics a ``__candidates__`` entry records for ``candidate``."""
        return dict(candidate.metrics)

    def kept_payload(self, result: CandidateSet) -> Mapping[str, Any]:
        """Return the payload of the single candidate carried by a row."""
        if len(result.candidates) != 1:
            raise ValueError(f"a {self.name} row holds one candidate; the program kept {len(result.candidates)}")
        return self._mapping_payload(result.candidates[0])

    def _mapping_payload(self, candidate: Candidate) -> Mapping[str, Any]:
        if not isinstance(candidate.payload, Mapping):
            raise ValueError(f"a {self.name} row needs a mapping payload, got {type(candidate.payload).__name__}")
        return candidate.payload

    # Driver-side workflow I/O ---------------------------------------------------------------------

    def record_id(self, request: Any) -> str | None:
        """Return the unique identifier of a request, or ``None`` if it has none.

        A request is a mapping or an object, such as a model's own request schema, that has an ``input_id``.
        """
        raw = request.get("input_id") if isinstance(request, Mapping) else getattr(request, "input_id", None)
        return None if raw is None else str(raw)

    def record_seed(self, request: Any) -> int | None:
        """Return the seed a request carries itself, or ``None`` if it names none.

        A request is a mapping or an object whose ``seed`` is an integer, as for :meth:`record_id`.
        """
        raw = request.get("seed") if isinstance(request, Mapping) else getattr(request, "seed", None)
        if raw is None:
            return None
        return coerce_seed(raw, label="a request's seed")

    def result_metrics(self, row: Mapping[str, Any]) -> dict[str, float]:
        """Extract scalar metrics from a final output row."""
        del row
        return {}


#: Built-in processor adapters imported on first lookup.
_BUILTIN: dict[str, str] = {
    "design": "bionemo_ir.experimental.workflows.tasks.design.adapter:DesignAdapter",
    "folding": "bionemo_ir.experimental.workflows.tasks.folding.adapter:FoldingAdapter",
    "scoring": "bionemo_ir.experimental.workflows.tasks.scoring.adapter:ScoringAdapter",
}
_REGISTRY: dict[str, ProcessorAdapter] = {}


def register_adapter(adapter: type[ProcessorAdapter]) -> type[ProcessorAdapter]:
    """Register a :class:`ProcessorAdapter` subclass under its ``name``."""
    existing = _REGISTRY.get(adapter.name)
    if existing is not None and type(existing) is not adapter:
        raise ValueError(f"processor adapter {adapter.name!r} is already registered by {type(existing).__name__}")
    _REGISTRY[adapter.name] = adapter()
    return adapter


def get_adapter(name: str) -> ProcessorAdapter:
    """Return the registered :class:`ProcessorAdapter` named ``name``, loading built-ins lazily."""
    if name not in _REGISTRY and name in _BUILTIN:
        module, _, attr = _BUILTIN[name].partition(":")
        register_adapter(getattr(importlib.import_module(module), attr))
    adapter = _REGISTRY.get(name)
    if adapter is None:
        raise ValueError(
            f"unknown processor adapter {name!r}; known: {sorted({*_REGISTRY, *_BUILTIN})}. A model package "
            "registers its adapter when it is imported: name its module in WorkflowConfig.plugins"
        )
    return adapter


def adapters() -> Sequence[str]:
    """Return the sorted names of registered and built-in processor adapters."""
    return sorted({*_REGISTRY, *_BUILTIN})
