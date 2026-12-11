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

"""The folding processor adapter: registered folding models behind the workflow runtime.

A folding processor runs ``prep -> model -> post``:
- ``prep`` parses, tokenizes and featurizes each request with the folding stages;
- the model slot runs a ``Program`` over :class:`FoldingEngine` (which includes the postprocessor
  so scorers always see decoded :class:`FoldingOutput` candidates);
- ``post`` writes the kept structure and scores with the writer stage.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
from pydantic import BaseModel, Field, ValidationInfo, field_validator

from bionemo_ir.data.columns import (
    CANDIDATES_COLUMN,
    RANDOM_SEED_COLUMN,
    RUNTIME_ARGS_COLUMN,
    SAMPLING_SEED_ARG,
    WRITER_FORMAT_COLUMN,
)
from bionemo_ir.data.features.rng import coerce_seed
from bionemo_ir.data.utils import get_all_atom_types, get_all_residue_types
from bionemo_ir.experimental.workflows.adapter import (
    EngineBinding,
    ProcessorAdapter,
    cpu_stage_defaults,
    register_adapter,
)
from bionemo_ir.experimental.workflows.candidates import Candidate, CandidateSet, provenance_columns
from bionemo_ir.experimental.workflows.components import ModelComponentsFactory
from bionemo_ir.experimental.workflows.config import EngineSpec, ExecutionSpec, StagesSpec
from bionemo_ir.experimental.workflows.contracts import Capabilities, Engine
from bionemo_ir.experimental.workflows.overrides import (
    RUNTIME_ARGS_OVERRIDE,
    encode_override,
    validate_runtime_args_override,
)
from bionemo_ir.experimental.workflows.processor import build_cpu_stage_map_kwargs, build_engine_stage_map_kwargs
from bionemo_ir.experimental.workflows.programs.specs import SinglePassSpec
from bionemo_ir.experimental.workflows.stage import StatefulStage
from bionemo_ir.experimental.workflows.tasks.folding.engine import FoldingEngine
from bionemo_ir.experimental.workflows.tasks.folding.extras import EXTRAS_COLUMN, EXTRAS_PAYLOAD_KEY
from bionemo_ir.experimental.workflows.tasks.folding.stages import (
    FeatureGeneratorStage,
    ParserStage,
    TokenizerStage,
    WriterStage,
)
from bionemo_ir.experimental.workflows.tasks.folding.stages.configs import (
    EngineStageConfig,
    FeatureGeneratorStageConfig,
    ParserStageConfig,
    TokenizerStageConfig,
    WriterStageConfig,
    resolve_stage_config,
)
from bionemo_ir.experimental.workflows.tasks.folding.stages.engine_stage import FoldingEngineWrapper
from bionemo_ir.experimental.workflows.tasks.folding.stages.fused_prep_stage import (
    FusedPrepStage,
    fuse_ray_prep_enabled,
)
from bionemo_ir.experimental.workflows.tasks.folding.stages.writer_stage import (
    normalize_writer_formats,
    program_metrics_json,
)
from bionemo_ir.registry import (
    ModelRegistry,
    get_default_runtime_args,
    get_feature_factory,
    get_model_class,
    get_tokenizer,
    load_metadata,
)

_STAGE_CONFIG_CLASSES: dict[str, type[BaseModel]] = {
    "parser": ParserStageConfig,
    "tokenizer": TokenizerStageConfig,
    "feature_generator": FeatureGeneratorStageConfig,
    "engine": EngineStageConfig,
    "writer": WriterStageConfig,
}


class FoldingEngineSpec(EngineSpec):
    """A registered folding model and what its engine receives."""

    compact_confidence: bool = Field(
        default=True,
        description=(
            "Use model-specific compact confidence outputs during inference. Preserves pipeline "
            "scores and maps, reduces pair logits in row blocks where supported, and skips unused heads."
        ),
    )
    all_samples: bool = Field(
        default=False,
        description=(
            "Read out every diffusion sample of a forward as a candidate, best first, instead of the best one alone; "
            "the program then ranks and keeps them (SinglePass keeps all, or the best `keep`)."
        ),
    )
    keep_extras: bool = Field(
        default=False,
        description=(
            "Carry what the model's postprocessor adds to its output beyond the structure fields (model-specific "
            "scores, per-sample indices, nested tables) to each candidate: whole in payload['extras'], and the finite "
            "scalars also as metrics."
        ),
    )
    metadata: dict[str, Any] | None = Field(
        default=None,
        description="Metadata for context and feature generators; loaded from the model's factory when None.",
    )
    metadata_loader: Callable[[], dict[str, Any]] | None = Field(
        default=None, description="Returns the metadata when metadata is None, in place of the factory's loader."
    )

    def resolve_runtime_args(self) -> dict[str, Any]:
        """Merge registry defaults with caller-supplied ``runtime_args`` and validate them."""
        merged = _merged_runtime_args(self)
        ModelRegistry.get_factory(self.model_source).validate_runtime_args(merged)
        return merged

    def resolve_metadata(self) -> dict[str, Any] | None:
        """Return explicit metadata, ``metadata_loader()``, or the registered factory's metadata."""
        if self.metadata is not None:
            return self.metadata
        if self.metadata_loader is not None:
            return self.metadata_loader()
        return load_metadata(self.model_source) or None

    def get_model_pretrained_config(self) -> Any:
        """Return the model config with ``compact_confidence`` applied when enabled."""
        result = self.engine_kwargs.get("config")
        if result is None:
            result = get_model_class(self.model_source).get_pretrained_config(self.model_source)
        if not self.compact_confidence:
            return result
        return ModelRegistry.get_factory(self.model_source).compact_confidence_config(result)

    def folding_engine_kwargs(self) -> dict[str, Any]:
        """Return ``engine_kwargs`` for the folding engine: the compact-confidence config, ``all_samples``, ``keep_extras``."""
        kwargs = dict(self.engine_kwargs)
        if self.compact_confidence:
            kwargs["config"] = self.get_model_pretrained_config()
        if self.all_samples:
            kwargs["all_samples"] = True
        if self.keep_extras:
            kwargs["keep_extras"] = True
        return kwargs


def _hint(info: ValidationInfo) -> str:
    """Return what to set instead of switching off the stage a caller named, for the stages that have an answer."""
    if info.field_name == "writer":
        return "; to write no file, set stages.writer.output_path=None (the writer still renders each structure)"
    return ""


class FoldingStagesSpec(StagesSpec):
    """Settings of the folding prep and post stages around the model slot.

    Each field takes ``True`` (defaults), a dict of overrides (validated strictly against the
    stage's config fields), or the stage's config object. ``False`` / ``enabled=False`` are rejected
    because folding always runs all stages; the writer with ``output_path=None`` (the default) writes no file and still
    renders each structure to ``output_raw``. ``engine`` configures the model slot's replicas and
    devices.
    """

    parser: bool | ParserStageConfig = Field(default=True, description="Parser prep stage.")
    tokenizer: bool | TokenizerStageConfig = Field(default=True, description="Tokenizer prep stage.")
    feature_generator: bool | FeatureGeneratorStageConfig = Field(
        default=True, description="Feature generator prep stage."
    )
    engine: bool | EngineStageConfig = Field(
        default=True, description="Model slot: replicas, GPUs per replica and placement."
    )
    writer: bool | WriterStageConfig = Field(default=True, description="Writer post stage.")

    @field_validator("parser", "tokenizer", "feature_generator", "engine", "writer", mode="before")
    @classmethod
    def _coerce_stage_dict(cls, value: Any, info: ValidationInfo) -> Any:
        if isinstance(value, bool):
            if not value:
                raise ValueError(
                    f"stages.{info.field_name} cannot be False; all folding stages always run{_hint(info)}"
                )
            return value
        stage_cls = _STAGE_CONFIG_CLASSES[info.field_name]
        if isinstance(value, stage_cls):
            return value
        if isinstance(value, Mapping):
            unknown = sorted(set(value) - set(stage_cls.model_fields))
            if unknown:
                raise ValueError(f"Extra inputs are not permitted for stages.{info.field_name}: {unknown}")
            batch_size = value.get("batch_size")
            if isinstance(batch_size, bool):
                raise ValueError(f"stages.{info.field_name}.batch_size must be a positive integer, got bool")
            compute = value.get("compute")
            if isinstance(compute, bool) or (
                isinstance(compute, tuple | list) and any(isinstance(c, bool) for c in compute)
            ):
                raise ValueError(f"stages.{info.field_name}.compute cannot contain bool values")
            return stage_cls(**value)
        return value

    @field_validator("parser", "tokenizer", "feature_generator", "engine", "writer")
    @classmethod
    def _validate_stage_fields(cls, value: Any, info: ValidationInfo) -> Any:
        if isinstance(value, bool):
            return value
        if not value.enabled:
            raise ValueError(
                f"stages.{info.field_name}.enabled=False is not supported; all folding stages always run{_hint(info)}"
            )
        if value.batch_size is not None and (isinstance(value.batch_size, bool) or value.batch_size < 1):
            raise ValueError(f"stages.{info.field_name}.batch_size must be a positive integer, got {value.batch_size}")
        compute = value.compute
        if compute is not None:
            if isinstance(compute, bool):
                raise ValueError(f"stages.{info.field_name}.compute must be an int or 2-tuple, got bool")
            if isinstance(compute, int):
                if compute < 1:
                    raise ValueError(f"stages.{info.field_name}.compute must be positive, got {compute}")
            elif isinstance(compute, tuple):
                if len(compute) != 2 or any(isinstance(c, bool) or c < 1 for c in compute):
                    raise ValueError(
                        f"stages.{info.field_name}.compute tuple must hold two positive ints, got {compute}"
                    )
                if compute[0] > compute[1]:
                    raise ValueError(f"min > max in stages.{info.field_name}.compute tuple {compute}")
        if isinstance(value, WriterStageConfig) and value.format is not None:
            normalize_writer_formats(value.format, label="stages.writer.format")
        return value


def _merged_runtime_args(engine: EngineSpec) -> dict[str, Any]:
    try:
        defaults = get_default_runtime_args(engine.model_source)
    except ValueError:
        return dict(engine.runtime_args)
    return {**defaults, **engine.runtime_args}


def _check_runtime_args(engine: Any, overrides: Any) -> dict[str, Any]:
    """Refuse per-request ``overrides`` that the model, its factory or the built feature stages cannot honor."""
    if not isinstance(engine, FoldingEngineSpec):
        raise ValueError("runtime_args override requires a folding engine")
    cleaned = validate_runtime_args_override(
        overrides,
        model_source=engine.model_source,
        forward=get_model_class(engine.model_source).forward,
    )
    if not cleaned:
        return {}
    built = engine.resolve_runtime_args()
    merged = {**built, **cleaned}
    factory = ModelRegistry.get_factory(engine.model_source)
    factory.validate_runtime_args(merged)
    if (
        getattr(factory.featurization_config, "__func__", None)
        is not ModelComponentsFactory.featurization_config.__func__
    ):
        config = engine.get_model_pretrained_config()
        if factory.featurization_config(config, merged) != factory.featurization_config(config, built):
            changed = sorted(name for name in cleaned if cleaned[name] != built.get(name))
            raise ValueError(
                f"runtime_args {changed} change how the {engine.model_source} features are built, which is fixed when "
                "the workflow is built: set them in FoldingEngineSpec.runtime_args"
            )
    return cleaned


def _cpu_defaults(engine: FoldingEngineSpec, execution: ExecutionSpec) -> dict[str, Any]:
    return {**cpu_stage_defaults(execution), "model_source": engine.model_source}


def _build_parser_stage(
    stages_cfg: FoldingStagesSpec, execution: ExecutionSpec, cpu_defaults: dict[str, Any]
) -> StatefulStage:
    parser_stage_cfg = resolve_stage_config(stages_cfg.parser, ParserStageConfig, cpu_defaults)
    return ParserStage(
        fn_constructor_kwargs={"input_root": parser_stage_cfg.input_root},
        map_batches_kwargs=build_cpu_stage_map_kwargs(parser_stage_cfg) if execution.backend == "ray" else {},
        compute_by_rows=parser_stage_cfg.compute_by_rows,
        drop_keys=parser_stage_cfg.drop_keys,
    )


def _build_tokenizer_stage(
    engine: FoldingEngineSpec,
    stages_cfg: FoldingStagesSpec,
    execution: ExecutionSpec,
    cpu_defaults: dict[str, Any],
    metadata: dict[str, Any] | None,
) -> StatefulStage:
    model_pretrained_config = engine.get_model_pretrained_config()
    tokenizer_stage_cfg = resolve_stage_config(stages_cfg.tokenizer, TokenizerStageConfig, cpu_defaults)
    feature_generator_stage_cfg = resolve_stage_config(
        stages_cfg.feature_generator, FeatureGeneratorStageConfig, cpu_defaults
    )
    tokenizer = get_tokenizer(engine.model_source)
    feature_factory = get_feature_factory(engine.model_source)
    context_generators = {}
    for k, generator_spec in tokenizer.context_generator_specs.items():
        context_generators[k] = generator_spec.generator(
            config=model_pretrained_config,
            metadata=metadata,
        )
        context_generators[k].required_kwargs = generator_spec.required_kwargs

    transform_funcs = []
    for transform_spec in tokenizer.transform_specs:
        transform_cls = transform_spec.transform
        transform_funcs.append(transform_cls(config=model_pretrained_config, **transform_spec.kwargs))

    init_context = tokenizer_stage_cfg.init_context
    if init_context is None:
        init_context = feature_generator_stage_cfg.init_context

    return TokenizerStage(
        fn_constructor_kwargs={
            "context_generators": context_generators,
            "context_merger_func": tokenizer.context_merger_func,
            "transform_funcs": transform_funcs,
            "pre_init": feature_factory.pre_init,
            "init_context": init_context,
        },
        map_batches_kwargs=build_cpu_stage_map_kwargs(tokenizer_stage_cfg) if execution.backend == "ray" else {},
        compute_by_rows=tokenizer_stage_cfg.compute_by_rows,
        drop_keys=tokenizer_stage_cfg.drop_keys,
    )


def _build_feature_generator_stage(
    engine: FoldingEngineSpec,
    stages_cfg: FoldingStagesSpec,
    execution: ExecutionSpec,
    cpu_defaults: dict[str, Any],
    metadata: dict[str, Any] | None,
    runtime_args: dict[str, Any],
) -> StatefulStage:
    model_pretrained_config = ModelRegistry.get_factory(engine.model_source).featurization_config(
        engine.get_model_pretrained_config(), runtime_args
    )
    feature_generator_stage_cfg = resolve_stage_config(
        stages_cfg.feature_generator, FeatureGeneratorStageConfig, cpu_defaults
    )

    feature_factory = get_feature_factory(engine.model_source)
    feature_generators = []
    feature_collators = []

    for generator_spec in feature_factory.feature_generator_specs:
        generator = generator_spec.functor(config=model_pretrained_config, metadata=metadata, **generator_spec.kwargs)
        generator.name = generator_spec.name
        feature_generators.append(generator)
    for collator_spec in feature_factory.feature_collator_specs:
        collator = collator_spec.functor(config=model_pretrained_config, metadata=metadata, **collator_spec.kwargs)
        collator.name = collator_spec.name
        feature_collators.append(collator)
    return FeatureGeneratorStage(
        fn_constructor_kwargs={
            "feature_generators": feature_generators,
            "feature_collators": feature_collators,
            "features_merger_func": feature_factory.features_merger_func,
            "pre_init": feature_factory.pre_init,
            "init_context": feature_generator_stage_cfg.init_context,
            "preserve_conditioning": True,
        },
        map_batches_kwargs=build_cpu_stage_map_kwargs(feature_generator_stage_cfg)
        if execution.backend == "ray"
        else {},
        compute_by_rows=feature_generator_stage_cfg.compute_by_rows,
        drop_keys=feature_generator_stage_cfg.drop_keys
        if feature_generator_stage_cfg.drop_keys is not None
        else ["parsed"],
    )


def _build_writer_stage(
    engine: FoldingEngineSpec,
    stages_cfg: FoldingStagesSpec,
    execution: ExecutionSpec,
    cpu_defaults: dict[str, Any],
) -> StatefulStage:
    writer_stage_cfg = resolve_stage_config(stages_cfg.writer, WriterStageConfig, cpu_defaults)
    vocabulary = ModelRegistry.get_factory(engine.model_source).vocabulary_family or engine.model_source
    res_types = get_all_residue_types(vocabulary)
    res_type_mapping = dict(enumerate(res_types))
    atom_types = get_all_atom_types(vocabulary)
    atom_type_mapping = dict(enumerate(atom_types))
    mappings = {
        "res_type_mapping": res_type_mapping,
        "atom_type_mapping": atom_type_mapping,
    }
    return WriterStage(
        fn_constructor_kwargs={
            "mappings": mappings,
            "output_path": writer_stage_cfg.output_path,
            "format": writer_stage_cfg.format,
            **({"extras": True} if engine.keep_extras else {}),
        },
        map_batches_kwargs=build_cpu_stage_map_kwargs(writer_stage_cfg) if execution.backend == "ray" else {},
        compute_by_rows=writer_stage_cfg.compute_by_rows,
        drop_keys=writer_stage_cfg.drop_keys,
    )


@register_adapter
class FoldingAdapter(ProcessorAdapter):
    """Processor adapter for registered folding models: ``prep -> model -> post``."""

    name = "folding"
    engine_spec = FoldingEngineSpec
    stages_spec = FoldingStagesSpec
    timing_key = "FoldingEngine"
    request_overrides = (RUNTIME_ARGS_OVERRIDE, "writer_format")
    carried_override_columns = (WRITER_FORMAT_COLUMN,)
    # The engine reads the request's own sampling seed from the row, so a seed does not key the plan.
    seed_keys_plan = False

    def capabilities(self, engine: EngineSpec) -> Capabilities:
        """Return what the folding engine of ``engine.model_source`` can do before loading weights."""
        return FoldingEngine.capabilities_for(engine.model_source, _merged_runtime_args(engine))

    def engine_label(self, engine: EngineSpec) -> str:
        """Name the engine, noting when ``runtime_args`` pins the sampling seed."""
        if _merged_runtime_args(engine).get(SAMPLING_SEED_ARG) is not None:
            return f"the {engine.model_source} folding engine (with pinned {SAMPLING_SEED_ARG})"
        return f"the {engine.model_source} folding engine"

    def validate(
        self,
        engine: Any,
        program: Any,
        stages: Any,
        execution: Any,
        scorers: Mapping[str, Any],
    ) -> None:
        """Reject ``SinglePass`` keeping several structures from an engine that reads out one.

        One forward gives one structure unless the engine reads out every diffusion sample (``all_samples``), so
        ``SinglePass(keep > 1)`` would silently keep one. Independent forwards are ``BestOfN(n, keep=k)``.
        """
        del stages, execution, scorers
        if (
            isinstance(program, SinglePassSpec)
            and (program.keep or 1) > 1
            and not getattr(engine, "all_samples", False)
        ):
            raise ValueError(
                f"a folding engine reads one structure per forward, so SinglePass cannot keep {program.keep}; "
                "set all_samples=True to keep the samples of one forward, or use BestOfN(n=..., keep=...)"
            )

    def override_columns(self, config: Any, overrides: Mapping[str, Any]) -> dict[str, Any]:
        """Validate one request's ``runtime_args`` and ``writer_format`` and return the columns that carry them.

        ``runtime_args`` are merged over the engine's for this request, and must be arguments the model's ``forward``
        takes and its factory accepts. An argument the features depend on, such as OpenFold-2's ``recycling_steps``, is
        refused: the feature stages are built once, so changing it per request would run the model on the wrong features.
        The seed is not one: pass ``random_seeds``. ``writer_format`` is ``"pdb"``, ``"cif"`` or a list of them.
        """
        columns: dict[str, Any] = {}
        if (runtime_args := overrides.get(RUNTIME_ARGS_OVERRIDE)) is not None:
            if cleaned := _check_runtime_args(config.primary_engine(), runtime_args):
                columns[RUNTIME_ARGS_COLUMN] = encode_override(RUNTIME_ARGS_OVERRIDE, cleaned)
        if (writer_format := overrides.get("writer_format")) is not None:
            formats = normalize_writer_formats(writer_format)
            columns[WRITER_FORMAT_COLUMN] = encode_override("writer_format", formats)
        return columns

    def configured_seed(self, config: Any) -> int | None:
        """Return the default seed the stages pin: the tokenizer's ``init_context`` seed, else the feature generator's."""
        stages = config.stages if isinstance(config.stages, FoldingStagesSpec) else FoldingStagesSpec()
        for stage in (stages.tokenizer, stages.feature_generator):
            seed = (getattr(stage, "init_context", None) or {}).get(RANDOM_SEED_COLUMN)
            if seed is not None:
                return coerce_seed(seed)
        return None

    def prep_stages(self, engine: Any, stages: Any, execution: Any) -> Sequence[StatefulStage]:
        """Build the folding prep stages: parser, tokenizer and feature generator.

        Under Ray execution, fuses the three CPU prep stages into a single
        :class:`FusedPrepStage` actor pool when they share identical Ray
        resource/runtime settings and use row-based execution, eliminating two
        intermediate Plasma pickle round-trips per request.
        """
        stages_cfg = stages if isinstance(stages, FoldingStagesSpec) else FoldingStagesSpec()
        runtime_args = engine.resolve_runtime_args()
        metadata = engine.resolve_metadata()
        defaults = _cpu_defaults(engine, execution)
        prep = [
            _build_parser_stage(stages_cfg, execution, defaults),
            _build_tokenizer_stage(engine, stages_cfg, execution, defaults, metadata),
            _build_feature_generator_stage(engine, stages_cfg, execution, defaults, metadata, runtime_args),
        ]
        if (
            execution.backend == "ray"
            and fuse_ray_prep_enabled()
            and all(stage.compute_by_rows for stage in prep)
            and all(stage.map_batches_kwargs == prep[0].map_batches_kwargs for stage in prep[1:])
        ):
            return [
                FusedPrepStage(
                    fn_constructor_kwargs={"stages": prep},
                    map_batches_kwargs=dict(prep[0].map_batches_kwargs),
                    compute_by_rows=False,
                    drop_keys=None,
                )
            ]
        return prep

    def engine_binding(self, engine: Any, stages: Any, execution: Any) -> EngineBinding:
        """Return engine constructor args and device placement for the folding model slot."""
        stages_cfg = stages if isinstance(stages, FoldingStagesSpec) else FoldingStagesSpec()
        runtime_args = engine.resolve_runtime_args()
        engine_defaults = {
            "batch_size": execution.batch_size,
            "runtime_env": execution.runtime_env,
            "model_source": engine.model_source,
        }
        engine_stage_cfg = resolve_stage_config(stages_cfg.engine, EngineStageConfig, engine_defaults)
        map_batches_kwargs = build_engine_stage_map_kwargs(
            engine_stage_cfg,
            num_gpus=engine_stage_cfg.num_gpus,
            max_concurrent_batches=execution.max_concurrent_batches,
            accelerator_type=execution.accelerator_type,
            runtime_env=execution.runtime_env,
            executor_backend=execution.backend,
        )
        engine_kwargs = engine.folding_engine_kwargs()
        if execution.backend == "pipelined" and execution.pin_memory:
            engine_kwargs["non_blocking_h2d"] = True
        return EngineBinding(
            engine_args={
                "model": engine.model_source,
                "engine_kwargs": engine_kwargs,
                "runtime_args": runtime_args or None,
            },
            map_batches_kwargs=map_batches_kwargs,
            drop_keys=engine_stage_cfg.drop_keys,
        )

    def post_stages(self, engine: Any, stages: Any, execution: Any) -> Sequence[StatefulStage]:
        """Build the trailing writer stage."""
        stages_cfg = stages if isinstance(stages, FoldingStagesSpec) else FoldingStagesSpec()
        return [_build_writer_stage(engine, stages_cfg, execution, _cpu_defaults(engine, execution))]

    def create_engine(self, engine_args: Mapping[str, Any]) -> Engine:
        """Load the model the way the folding engine stage does and return its :class:`FoldingEngine`."""
        return FoldingEngineWrapper(
            engine_args["model"], engine_args["engine_kwargs"], runtime_args=engine_args.get("runtime_args")
        ).engine

    def model_seconds(self, result: CandidateSet, elapsed: float) -> float:
        """Return the inference time the engine reported for the first kept candidate, or ``elapsed`` without one."""
        payload = result.candidates[0].payload if result.candidates else {}
        return payload.get("model_inference_time", elapsed) if isinstance(payload, Mapping) else elapsed

    def row_fields(self, result: CandidateSet, entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Return the first candidate's finite metrics as JSON and its seed columns, which the flat writer carries on."""
        del result
        if not entries:
            return {}
        metrics = program_metrics_json(entries[0]["metrics"])
        return {**({"__program_metrics__": metrics} if metrics else {}), **provenance_columns(entries[0]["provenance"])}

    def from_row(self, row: Mapping[str, Any], task_id: str) -> CandidateSet:
        """Return the :class:`CandidateSet` of a folding row, restoring flat-row provenance and hiding internal keys."""
        result = super().from_row(row, task_id)
        if row.get(CANDIDATES_COLUMN) is None and len(result.candidates) == 1:
            only = result.candidates[0]
            raw_prov = row.get("__provenance__")
            extra_prov = json.loads(raw_prov) if isinstance(raw_prov, str) else raw_prov
            provenance = {**only.provenance, **extra_prov} if isinstance(extra_prov, Mapping) else only.provenance
            payload = {
                key: value
                for key, value in only.payload.items()
                if key not in ("__program_metrics__", "__provenance__", EXTRAS_COLUMN)
            }
            payload.update(_decoded_extras(only.payload))
            return replace(result, candidates=[replace(only, payload=payload, provenance=provenance)])
        return result

    def unpack_candidates(self, row: Mapping[str, Any], task_id: str) -> list[Candidate] | None:
        """Return the candidates ``row`` lists, decoding the JSON string a flat writer keeps them in."""
        raw = row.get(CANDIDATES_COLUMN)
        if isinstance(raw, str):
            row = {**row, CANDIDATES_COLUMN: json.loads(raw)}
        candidates = super().unpack_candidates(row, task_id)
        if candidates is None:
            return None
        return [
            replace(
                c,
                payload={
                    **{
                        key: value
                        for key, value in c.payload.items()
                        if key not in ("__program_metrics__", EXTRAS_COLUMN)
                    },
                    **_decoded_extras(c.payload),
                },
            )
            if isinstance(c.payload, Mapping) and ("__program_metrics__" in c.payload or EXTRAS_COLUMN in c.payload)
            else c
            for c in candidates
        ]

    def result_metrics(self, row: Mapping[str, Any]) -> dict[str, float]:
        """Return finite numeric scalars from ``scores`` plus any external program/cascade metrics."""
        metrics = _scalar_scores(row.get("scores"))
        metrics.update(_scalar_scores(row.get("__program_metrics__")))
        return metrics


def _decoded_extras(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``{"extras": {...}}`` for a flat payload that carries the writer's JSON extras, else nothing."""
    raw = payload.get(EXTRAS_COLUMN)
    if raw is None:
        return {}
    return {EXTRAS_PAYLOAD_KEY: json.loads(raw) if isinstance(raw, str) else raw}


def _scalar_scores(scores: str | Mapping[str, Any] | None) -> dict[str, float]:
    """Return finite numeric scalars of a writer's ``scores`` column, plus ``plddt_mean`` when present."""
    if not scores:
        return {}
    values = json.loads(scores) if isinstance(scores, str) else scores
    if not isinstance(values, Mapping):
        return {}
    metrics: dict[str, float] = {}
    for key, value in values.items():
        if isinstance(value, int | float) and not isinstance(value, bool):
            scalar = float(value)
            if math.isfinite(scalar):
                metrics[key] = scalar
    plddt = values.get("plddt")
    if isinstance(plddt, Sequence | np.ndarray) and not isinstance(plddt, str | bytes):
        arr = [float(v) for v in plddt if isinstance(v, int | float | np.number) and not isinstance(v, bool)]
        if arr and len(arr) == len(plddt):
            mean = sum(arr) / len(arr)
            if "plddt_mean" not in metrics and math.isfinite(mean):
                metrics["plddt_mean"] = mean
            # The scale a consumer needs to tell a 0..1 model from a 0..100 one, from this one parse.
            largest = max(arr)
            if "plddt_max" not in metrics and math.isfinite(largest):
                metrics["plddt_max"] = largest
    return metrics
