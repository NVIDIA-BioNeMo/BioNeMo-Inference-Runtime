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

"""Workflow configuration models: engine, program, scorers, stages and execution.

Configuration imports :mod:`bionemo_ir.experimental.workflows.adapter` to validate domain-specific
sections and never the reverse, keeping configuration, adapters and builder decoupled.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, ExitStack
from typing import Annotated, Any, ClassVar, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializeAsAny,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from bionemo_ir.data.resolvers import annotated_structure_to_resolved, resolved_structure_to_input_request
from bionemo_ir.data.schemas import (
    InputRequest,
    MetricsRequest,
    MetricsResponse,
    OracleRequest,
    OracleResponse,
    ResolvedStructure,
)
from bionemo_ir.data.schemas.design import is_annotated_or_atom_array
from bionemo_ir.experimental.workflows.adapter import DEFAULT_ADAPTER, get_adapter
from bionemo_ir.experimental.workflows.batching.config import OfflineBatchConfig
from bionemo_ir.experimental.workflows.candidates import Candidate
from bionemo_ir.experimental.workflows.collectors.registry import CollectorSpec
from bionemo_ir.experimental.workflows.contracts import (
    DEFAULT_ENGINE_NAME,
    CostModel,
    Program,
    ResourceProfile,
    Scorer,
)
from bionemo_ir.experimental.workflows.engines import ScoreEngine
from bionemo_ir.experimental.workflows.programs import BeamSearch, Cascade, Rounds
from bionemo_ir.experimental.workflows.programs.common import payload_batch
from bionemo_ir.experimental.workflows.programs.specs import NonBoolInt, ProgramSpec, SinglePassSpec
from bionemo_ir.experimental.workflows.providers import (
    MetricsProvider,
    OracleProvider,
    get_metrics_provider,
    is_external_provider,
    metrics_providers,
    resolve_provider,
)
from bionemo_ir.experimental.workflows.scorers import (
    EngineScorer,
    HeadScorer,
    MetricsScorer,
    OracleScorer,
    default_metrics_request,
)
from bionemo_ir.experimental.workflows.stage import CollectorStageConfig, StageConfigBase, load_plugins


class StrictModel(BaseModel):
    """Rejects unknown fields, so a misspelled setting fails instead of being ignored."""

    model_config = ConfigDict(extra="forbid")


class EngineSpec(StrictModel):
    """The engine a workflow drives. A processor adapter subclasses it for its own settings."""

    family: str = Field(default=DEFAULT_ADAPTER, min_length=1, description="Processor adapter / engine family name.")
    model_source: str = Field(min_length=1, description="Registered model name, such as 'boltz-2'.")
    engine_kwargs: dict[str, Any] = Field(
        default_factory=dict,
        description="Engine arguments, such as 'config' to replace the pretrained model configuration.",
    )
    runtime_args: dict[str, Any] = Field(
        default_factory=dict,
        description="Arguments passed to the model on each call; the model's registered defaults fill the rest.",
    )


class StagesSpec(StrictModel):
    """Settings of the stages around the model slot. Each processor adapter subclasses it.

    A subclass whose sections follow the common shape (``True``, a mapping of overrides, or the stage's config
    object) declares ``stage_configs``, the config class of each section, and ``required_stages``, the sections that
    cannot be switched off. This base then validates them: an override a stage does not have is an error that names it.
    """

    stage_configs: ClassVar[Mapping[str, type[StageConfigBase]]] = {}
    required_stages: ClassVar[tuple[str, ...]] = ()

    collector: bool | CollectorStageConfig = Field(
        default=True,
        description="Settings for the collector stage running before adapter prep stages when collectors are configured.",
    )

    @field_validator("*", mode="before")
    @classmethod
    def _coerce_stage_section(cls, value: Any, info: ValidationInfo) -> Any:
        name = info.field_name or ""
        stage_cls = cls.stage_configs.get(name)
        if stage_cls is None and name == "collector":
            stage_cls = CollectorStageConfig
        if stage_cls is None:
            return value
        if isinstance(value, Mapping):
            # Let the stage normalize aliases and legacy options before reporting unknown fields.
            try:
                value = stage_cls.model_validate(value, extra="forbid")
            except ValidationError as exc:
                unknown = sorted(
                    str(error["loc"][0])
                    for error in exc.errors()
                    if error["type"] == "extra_forbidden" and len(error["loc"]) == 1
                )
                if unknown:
                    raise ValueError(f"Extra inputs are not permitted for stages.{name}: {unknown}") from exc
                raise
        if name in cls.required_stages:
            if value is False:
                raise ValueError(f"stages.{name} cannot be False")
            if isinstance(value, stage_cls) and not value.enabled:
                raise ValueError(f"stages.{name}.enabled=False is not supported")
        return value


class ExecutionSpec(StrictModel):
    """Where the stages run and how much work is in flight."""

    backend: Literal["pipelined", "inline", "ray"] = Field(
        default="pipelined",
        description="'pipelined' runs CPU stages on threads beside the engine; 'inline' runs every stage in "
        "turn on the calling thread, for a workflow nested in another program; 'ray' runs on Ray Data.",
    )
    prefetch_workers: NonBoolInt = Field(
        default=1, ge=1, description="CPU preparation workers. Multiple workers run in separate processes."
    )
    max_prefetch_host_bytes: NonBoolInt | None = Field(
        default=None, ge=1, description="Maximum queued prepared array bytes. A larger request queues alone."
    )
    pin_memory: bool = Field(default=False, description="Stage prepared IPC buffers in pinned host memory for CUDA.")
    prefetch: NonBoolInt = Field(default=2, ge=1, description="Requests prepared ahead of the engine ('pipelined').")
    batch_size: NonBoolInt = Field(default=1, ge=1, description="Rows per batch handed to each stage.")
    concurrency: int | tuple[int, int] = Field(
        default=1, description="Workers per CPU stage under Ray, or a (min, max) autoscaling range."
    )
    accelerator_type: str | None = Field(default=None, description="Ray accelerator type for the engine stage.")
    runtime_env: dict[str, Any] | None = Field(default=None, description="Ray runtime environment.")
    max_pending_requests: NonBoolInt | None = Field(
        default=None, ge=1, description="Requests queued per engine; the engine's default when None."
    )
    max_concurrent_batches: NonBoolInt = Field(
        default=8, ge=1, description="Batches one engine replica overlaps under Ray."
    )
    should_continue_on_error: bool = Field(
        default=False, description="Report a failed request on its result instead of raising."
    )
    batching: OfflineBatchConfig | None = Field(
        default=None,
        description="Optional memory-aware offline batching config (pass True for device-scaled defaults).",
    )

    @field_validator("batching", mode="before")
    @classmethod
    def _coerce_batching(cls, value: Any) -> Any:
        if value is False or value is None:
            return None
        if value is True:
            return OfflineBatchConfig()
        return value

    @field_validator("concurrency", mode="before")
    @classmethod
    def _reject_bool_concurrency(cls, concurrency: Any) -> Any:
        if isinstance(concurrency, bool) or (
            isinstance(concurrency, tuple | list) and any(isinstance(c, bool) for c in concurrency)
        ):
            raise ValueError("concurrency must be a positive int or 2-tuple of positive ints, got bool")
        return concurrency

    @field_validator("concurrency")
    @classmethod
    def _validate_concurrency(cls, concurrency: int | tuple[int, int]) -> int | tuple[int, int]:
        if isinstance(concurrency, int):
            if concurrency < 1:
                raise ValueError(f"concurrency must be positive, got {concurrency}")
        elif isinstance(concurrency, tuple):
            if any(c < 1 for c in concurrency):
                raise ValueError(f"concurrency tuple items must be positive ints, got {concurrency}")
            if concurrency[0] > concurrency[1]:
                raise ValueError(f"min > max in the concurrency tuple `{concurrency}`!")
        return concurrency

    def require_in_caller(self, user: str) -> None:
        """Raise unless a workflow with these settings can run inside its caller."""
        if self.backend == "ray":
            raise ValueError(
                f"{user} runs inside its caller; build its workflow with the 'inline' or 'pipelined' backend"
            )
        if not self.should_continue_on_error:
            raise ValueError(f"{user} must set execution.should_continue_on_error")


def _coerce_resolved_structure(payload: Any) -> ResolvedStructure | None:
    if isinstance(payload, ResolvedStructure):
        return payload
    candidate = payload.get("structure") if isinstance(payload, Mapping) else payload
    if isinstance(candidate, ResolvedStructure):
        return candidate
    # An exact test, not a duck-type: an AtomArrayStack also carries coord and res_name, and holds several
    # models, so coercing it here would silently resolve the wrong thing.
    if is_annotated_or_atom_array(candidate):
        return annotated_structure_to_resolved(candidate)
    return None


def _default_workflow_request(candidate: Candidate) -> Any:
    payload = candidate.payload
    fallback_id = candidate.request_id
    if isinstance(payload, Mapping):
        if "polymers" in payload:
            return InputRequest(
                input_id=str(payload.get("input_id") or fallback_id),
                polymers=payload["polymers"],
                constraints=payload.get("constraints"),
                distance_constraint=payload.get("distance_constraint"),
            )
        if "input_request" in payload and payload["input_request"] is not None:
            raw_req = payload["input_request"]
            return InputRequest(
                input_id=fallback_id,
                polymers=raw_req.get("polymers"),
                constraints=raw_req.get("constraints"),
                distance_constraint=raw_req.get("distance_constraint"),
            )
        resolved = _coerce_resolved_structure(payload)
        if resolved is not None:
            return resolved_structure_to_input_request(fallback_id, resolved)
        if "input_id" in payload:
            return dict(payload)
        return {"input_id": fallback_id, **payload}
    resolved = _coerce_resolved_structure(payload)
    if resolved is not None:
        return resolved_structure_to_input_request(fallback_id, resolved)
    return payload


def _default_oracle_request(candidate: Candidate) -> OracleRequest:
    request_id = candidate.request_id
    payload = candidate.payload
    resolved = _coerce_resolved_structure(payload)
    if resolved is None:
        resolved = payload
    input_request = payload.get("input_request") if isinstance(payload, Mapping) else None
    return OracleRequest(request_id=request_id, structure=resolved, input_request=input_request, seed=candidate.seed)


class _ScorerSpecBase(StrictModel):
    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    cost: CostModel | None = Field(default=None, description="Optional compute cost hint.")
    resources: ResourceProfile | None = Field(default=None, description="Optional execution resource hint.")

    def check(self, name: str) -> None:
        """Resolve what this scorer names in a registry. ``WorkflowConfig`` calls it once its plugins are imported."""
        del name


class HeadScorerSpec(_ScorerSpecBase):
    """Build a :class:`HeadScorer` exposing an already-computed metric under the scorer name."""

    kind: Literal["head"] = Field(default="head", description="Selects this scorer.")
    source: str = Field(min_length=1, description="Metric key read from each candidate.")

    def build_managed(self, name: str) -> tuple[Scorer, Callable[[], None] | None]:
        return HeadScorer(self.source, name=name, cost=self.cost, resources=self.resources), None


def _default_scoring_batch(candidate: Candidate) -> Mapping[str, Any]:
    return payload_batch(candidate.payload, candidate.conditioning, "structure")


class EngineScorerSpec(_ScorerSpecBase):
    """Build an :class:`EngineScorer` wrapping a :class:`ScoreEngine`, factory, or registered scoring model."""

    kind: Literal["engine"] = Field(default="engine", description="Selects this scorer.")
    engine: ScoreEngine | Callable[[], ScoreEngine] | None = Field(
        default=None,
        description="Score engine instance or factory (mutually exclusive with model_source).",
    )
    model_source: str | None = Field(
        default=None,
        min_length=1,
        description="Registered scoring model name (mutually exclusive with engine).",
    )
    family: str = Field(
        default="scoring",
        min_length=1,
        description="Processor adapter name used when resolving model_source.",
    )
    device: str | None = Field(
        default=None,
        description="Target device when creating a scoring model by model_source.",
    )
    engine_kwargs: dict[str, Any] = Field(
        default_factory=dict,
        description="Engine keyword arguments passed when creating the scoring model.",
    )
    runtime_args: dict[str, Any] = Field(
        default_factory=dict,
        description="Runtime arguments passed to the scoring model.",
    )
    to_batch: Callable[[Candidate], Mapping[str, Any]] | None = Field(
        default=None, description="Optional mapper from candidate to score-engine batch."
    )
    refine: bool = Field(default=False, description="Replace candidate payload when readout returns one.")

    @model_validator(mode="after")
    def _validate_engine_source(self) -> EngineScorerSpec:
        if (self.engine is None) == (self.model_source is None):
            raise ValueError("EngineScorerSpec requires exactly one of 'engine' or 'model_source'")
        return self

    def _engine_spec(self) -> EngineSpec:
        return get_adapter(self.family).engine_spec.model_validate(
            {
                "family": self.family,
                "model_source": self.model_source,
                "engine_kwargs": dict(self.engine_kwargs),
                "runtime_args": dict(self.runtime_args),
                **({"device": self.device} if self.device is not None else {}),
            }
        )

    def check(self, name: str) -> None:
        """Validate the registered model this scorer wraps: its adapter, capabilities and arguments."""
        del name
        if self.model_source is not None:
            adapter = get_adapter(self.family)
            spec = self._engine_spec()
            adapter.capabilities(spec)
            adapter.validate_engine(spec)

    def build_managed(self, name: str) -> tuple[Scorer, Callable[[], None] | None]:
        if self.engine is not None:
            engine = self.engine if isinstance(self.engine, ScoreEngine) else self.engine()
            default_to_batch = None
        else:
            adapter = get_adapter(self.family)
            binding = adapter.engine_binding(self._engine_spec(), adapter.stages_spec(), ExecutionSpec())
            engine = adapter.create_engine(binding.engine_args)
            if not isinstance(engine, ScoreEngine):
                raise TypeError(f"adapter {self.family!r} created {type(engine).__name__}, expected a ScoreEngine")
            default_to_batch = _default_scoring_batch
        resources = self.resources
        if resources is None and _is_external_scorer_spec(self):
            # Say on the built scorer what this spec already knows, so a program reads one flag rather than
            # re-deriving the rule from the scorer's type.
            resources = ResourceProfile(external_process=True)
        kwargs: dict[str, Any] = {"refine": self.refine, "cost": self.cost, "resources": resources}
        mapper = self.to_batch if self.to_batch is not None else default_to_batch
        if mapper is not None:
            kwargs["to_batch"] = mapper
        return EngineScorer(name, engine, **kwargs), None


def _build_managed_provider(
    provider: AbstractContextManager[object], build_scorer: Callable[[], Scorer]
) -> tuple[Scorer, Callable[[], None]]:
    """Set up ``provider`` and build its scorer; the returned closer tears the provider down once."""
    with ExitStack() as stack:
        stack.enter_context(provider)
        scorer = build_scorer()
        return scorer, stack.pop_all().close


class MetricsScorerSpec(_ScorerSpecBase):
    """Build a :class:`MetricsScorer` over a registered or custom :class:`MetricsProvider`."""

    kind: Literal["metrics"] = Field(default="metrics", description="Selects this scorer.")
    provider: str | MetricsProvider | Callable[[], MetricsProvider] = Field(
        description="Registered metrics provider name (such as 'design'), MetricsProvider instance, or factory."
    )
    provider_kwargs: dict[str, Any] = Field(
        default_factory=dict,
        description="Keyword arguments passed to the registered provider factory when provider is a name.",
    )
    to_request: Callable[[Candidate], MetricsRequest] | None = Field(
        default=None, description="Optional mapper from candidate to MetricsRequest."
    )
    score_response: Callable[[Candidate, MetricsResponse], Mapping[str, float]] | None = Field(
        default=None,
        description="Optional callback computing extra scalar metrics from (candidate, MetricsResponse).",
    )
    refine: bool = Field(default=False, description="Update candidate payload from OK metrics responses.")

    @model_validator(mode="after")
    def _validate_provider(self) -> MetricsScorerSpec:
        # A registered name is looked up when the workflow validates, once its plugins are imported, and again
        # when the worker builds the scorer.
        if not isinstance(self.provider, str) and self.provider_kwargs:
            raise ValueError("provider_kwargs is only supported when provider is a registered name")
        return self

    def check(self, name: str) -> None:
        """Reject a provider name nothing registered."""
        if isinstance(self.provider, str) and self.provider not in metrics_providers():
            raise ValueError(
                f"scorer {name!r}: unknown metrics provider {self.provider!r}; known: {metrics_providers()}"
            )

    def build_managed(self, name: str) -> tuple[Scorer, Callable[[], None] | None]:
        if isinstance(self.provider, str):
            provider = get_metrics_provider(self.provider, **self.provider_kwargs)
        else:
            provider = resolve_provider(MetricsProvider, self.provider)
        mapper = self.to_request or default_metrics_request
        return _build_managed_provider(
            provider,
            lambda: MetricsScorer(
                name,
                provider,
                mapper,
                refine=self.refine,
                score_response=self.score_response,
                cost=self.cost,
                resources=self.resources,
            ),
        )


class OracleScorerSpec(_ScorerSpecBase):
    """Build an :class:`OracleScorer` over an :class:`OracleProvider` (or factory returning one)."""

    kind: Literal["oracle"] = Field(default="oracle", description="Selects this scorer.")
    provider: OracleProvider | Callable[[], OracleProvider] = Field(
        description="Oracle provider (such as WorkflowOracle) or factory returning one."
    )
    to_request: Callable[[Candidate], OracleRequest] | None = Field(
        default=None, description="Mapper from candidate to OracleRequest."
    )
    score_response: Callable[[Candidate, OracleResponse], Mapping[str, float]] | None = Field(
        default=None,
        description="Optional callback computing extra scalar metrics from (candidate, OracleResponse).",
    )
    refine: bool = Field(default=False, description="Update candidate payload from OK oracle responses.")

    def build_managed(self, name: str) -> tuple[Scorer, Callable[[], None] | None]:
        provider = resolve_provider(OracleProvider, self.provider)
        mapper = self.to_request or _default_oracle_request
        return _build_managed_provider(
            provider,
            lambda: OracleScorer(
                name,
                provider,
                mapper,
                refine=self.refine,
                score_response=self.score_response,
                cost=self.cost,
                resources=self.resources,
            ),
        )


class WorkflowScorerSpec(_ScorerSpecBase):
    """Build a :class:`WorkflowScorer` from a nested :class:`WorkflowConfig`."""

    kind: Literal["workflow"] = Field(default="workflow", description="Selects this scorer.")
    workflow: WorkflowConfig = Field(description="Nested workflow configuration (inline or pipelined).")
    to_request: Callable[[Candidate], Any] | None = Field(
        default=None, description="Optional mapper from candidate to nested workflow request."
    )
    refine: bool = Field(default=False, description="Update candidate payload from nested workflow output.")

    @model_validator(mode="after")
    def _validate_nested_execution(self) -> WorkflowScorerSpec:
        self.workflow.execution.require_in_caller("a scoring workflow")
        return self

    def build_managed(self, name: str) -> tuple[Scorer, Callable[[], None] | None]:
        from bionemo_ir.experimental.workflows.workflow import build_workflow

        wf = build_workflow(self.workflow)
        try:
            scorer = wf.as_scorer(
                name,
                self.to_request or _default_workflow_request,
                refine=self.refine,
                cost=self.cost,
                resources=self.resources,
            )
        except BaseException:
            wf.close()
            raise
        return scorer, wf.close


ScorerSpec = Annotated[
    HeadScorerSpec | EngineScorerSpec | MetricsScorerSpec | OracleScorerSpec | WorkflowScorerSpec,
    Field(discriminator="kind"),
]


class WorkflowConfig(StrictModel):
    """Everything ``build_workflow`` needs: engines, program, scorers, stages and executor."""

    schema_version: Literal[1] = Field(default=1, description="Version of this configuration schema.")
    plugins: tuple[str, ...] = Field(
        default=(),
        description="Modules to import before this configuration resolves its adapter, collectors, program kinds and "
        "providers, and in the worker of every stage before it builds. A plugin registers what a model, collector, or "
        "program needs when it is imported. Importing runs its code, so a configuration that names plugins is as "
        "trusted as a script.",
    )
    collectors: tuple[CollectorSpec, ...] = Field(
        default=(),
        description="Ordered data collectors that run before adapter prep stages to populate missing inputs "
        "(such as MSAs, templates, structures, or custom plugin collectors).",
    )
    adapter: str | None = Field(
        default=None,
        min_length=1,
        description="Processor adapter name; defaults to engine.family or 'folding'.",
    )
    engine: SerializeAsAny[EngineSpec] | None = Field(
        default=None, description="Single engine shorthand (mutually exclusive with engines)."
    )
    engines: dict[str, SerializeAsAny[EngineSpec]] = Field(
        default_factory=dict, description="Named engines for multi-engine programs."
    )
    program: ProgramSpec = Field(default_factory=SinglePassSpec, description="The program each request runs.")
    scorers: dict[str, ScorerSpec] = Field(
        default_factory=dict, description="Configured scorers available to the program by name."
    )
    stages: SerializeAsAny[StagesSpec] = Field(
        default_factory=StagesSpec, description="Settings of the prep and post stages around the model slot."
    )
    execution: ExecutionSpec = Field(default_factory=ExecutionSpec, description="Executor settings.")

    @staticmethod
    def _validate_engine_entry(raw_engine: Any) -> Any:
        if not isinstance(raw_engine, EngineSpec | Mapping):
            return raw_engine
        if isinstance(raw_engine, EngineSpec):
            family_name = raw_engine.family
            raw_data: Any = raw_engine.model_dump()
        else:
            family_name = raw_engine.get("family", DEFAULT_ADAPTER)
            raw_data = raw_engine
        if not isinstance(family_name, str) or not family_name:
            return raw_engine
        adapter = get_adapter(family_name)
        if (
            type(raw_engine) is not EngineSpec
            and isinstance(raw_engine, EngineSpec)
            and not isinstance(raw_engine, adapter.engine_spec)
        ):
            raise ValueError(
                f"engine spec {type(raw_engine).__name__} does not match adapter {adapter.name!r} "
                f"(expected {adapter.engine_spec.__name__})"
            )
        if isinstance(raw_engine, adapter.engine_spec):
            return raw_engine
        return adapter.engine_spec.model_validate(raw_data)

    @model_validator(mode="before")
    @classmethod
    def _validate_adapter_sections(cls, data: Any) -> Any:
        """Validate ``engine``, ``engines`` and ``stages`` against their processor adapters."""
        if not isinstance(data, Mapping):
            return data
        data = dict(data)
        # Plugins first: the engine, program and scorer sections below resolve names that a plugin registers.
        if (raw_plugins := data.get("plugins")) is not None:
            load_plugins(raw_plugins)
        raw_engine = data.get("engine")
        raw_engines = data.get("engines")
        if raw_engine is not None and raw_engines:
            raise ValueError("configure either 'engine' or 'engines', not both")

        if raw_engine is not None:
            data["engine"] = cls._validate_engine_entry(raw_engine)
        if isinstance(raw_engines, Mapping):
            data["engines"] = {str(slot): cls._validate_engine_entry(spec) for slot, spec in raw_engines.items()}

        adapter_name = data.get("adapter")
        if adapter_name is None:
            validated_engine = data.get("engine")
            if isinstance(validated_engine, EngineSpec):
                adapter_name = validated_engine.family
            elif isinstance(data.get("engines"), Mapping) and data["engines"]:
                first = next(iter(data["engines"].values()))
                if isinstance(first, EngineSpec):
                    adapter_name = first.family
        if adapter_name is None:
            adapter_name = DEFAULT_ADAPTER
        if not isinstance(adapter_name, str) or not adapter_name:
            return data

        adapter = get_adapter(adapter_name)
        stages = data.get("stages", {})
        if (
            isinstance(stages, StagesSpec)
            and type(stages) is not StagesSpec
            and not isinstance(stages, adapter.stages_spec)
        ):
            raise ValueError(
                f"stages spec {type(stages).__name__} does not match adapter {adapter.name!r} "
                f"(expected {adapter.stages_spec.__name__})"
            )
        if not isinstance(stages, adapter.stages_spec):
            raw_stages = stages.model_dump(exclude_unset=True) if isinstance(stages, BaseModel) else stages
            data["stages"] = adapter.stages_spec.model_validate(raw_stages)
        return data

    def resolved_adapter(self) -> str:
        """Return the processor adapter name that owns this workflow's stages and row mapping."""
        if self.adapter is not None:
            return self.adapter
        if self.engine is not None:
            return self.engine.family
        if self.engines:
            return next(iter(self.engines.values())).family
        return DEFAULT_ADAPTER

    def resolved_engines(self) -> dict[str, EngineSpec]:
        """Return named engine specs (``{DEFAULT_ENGINE_NAME: engine}`` for single-engine configs)."""
        if self.engine is not None:
            return {DEFAULT_ENGINE_NAME: self.engine}
        return dict(self.engines)

    def primary_engine(self) -> EngineSpec | None:
        """Return the engine the adapter builds its stages around: the single engine, else the first engine of its family."""
        if self.engine is not None or not self.engines:
            return self.engine
        family = self.resolved_adapter()
        return next(
            (spec for spec in self.engines.values() if spec.family == family), next(iter(self.engines.values()))
        )

    @model_validator(mode="after")
    def _validate_with_adapter(self) -> WorkflowConfig:
        if self.engine is not None and self.engines:
            raise ValueError("configure either 'engine' or 'engines', not both")
        built_program = self.program.build()
        required = built_program.required_engines()
        engines = self.resolved_engines()
        if not engines and required != {}:
            raise ValueError("WorkflowConfig requires 'engine' or 'engines' unless the program needs no engine")
        adapter = get_adapter(self.resolved_adapter())
        primary = self.primary_engine()
        for spec in engines.values():
            get_adapter(spec.family).validate_engine(spec)
        for name, scorer in self.scorers.items():
            scorer.check(name)
        for collector in self.collectors:
            if collector.enabled:
                collector.check()
        adapter.validate(primary, self.program, self.stages, self.execution, self.scorers)
        _validate_program_scorers(built_program, self.scorers)
        return self


def _is_external_scorer_spec(spec: ScorerSpec) -> bool:
    if isinstance(spec, OracleScorerSpec | WorkflowScorerSpec):
        return True
    if isinstance(spec, MetricsScorerSpec) and spec.resources is None:
        return is_external_provider(spec.provider)
    if spec.resources is not None and spec.resources.external_process:
        return True
    return isinstance(spec, EngineScorerSpec) and spec.family == "folding"


def _validate_cascade_scorers(cascade: Cascade, scorers: Mapping[str, ScorerSpec]) -> None:
    """Reject a step that names an unknown scorer, or ranks by a scorer's metric without applying that scorer."""
    for step in cascade.steps:
        unknown = sorted(set(step.scorer_names) - set(scorers))
        if unknown:
            raise ValueError(
                f"Cascade step {step.name!r} references unknown scorer(s) {unknown}; known: {sorted(scorers)}"
            )
        metric = getattr(step.program, "metric", None)
        scorer = metric.split(".", 1)[0] if isinstance(metric, str) else None
        if scorer in scorers and scorer not in step.scorer_names and not isinstance(step.program, BeamSearch):
            raise ValueError(f"Cascade step {step.name!r} ranks by {metric!r} but does not apply scorer {scorer!r}")
        step_scorers = {name: scorers[name] for name in step.scorer_names}
        _validate_program_scorers(step.program, step_scorers)


def _validate_program_scorers(built_program: Program, scorers: Mapping[str, ScorerSpec]) -> None:
    if isinstance(built_program, Cascade):
        _validate_cascade_scorers(built_program, scorers)
        return
    if isinstance(built_program, Rounds):
        _validate_program_scorers(built_program.program, scorers)
        return
    if not isinstance(built_program, BeamSearch):
        return
    for step, cp in built_program.checkpoints.items():
        if cp.scorer_names is not None:
            unknown = sorted(set(cp.scorer_names) - set(scorers))
            if unknown:
                raise ValueError(f"checkpoint {step} requests unknown scorers: {unknown}")
        if not cp.lookahead:
            selected = cp.scorer_names if cp.scorer_names is not None else tuple(scorers)
            external = [name for name in selected if _is_external_scorer_spec(scorers[name])]
            if external:
                raise ValueError(
                    f"checkpoint {step} with lookahead=False cannot select external/oracle scorers: {external}"
                )


WorkflowScorerSpec.model_rebuild()
WorkflowConfig.model_rebuild()
