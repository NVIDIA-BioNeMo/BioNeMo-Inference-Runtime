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
"""The scoring processor adapter: registered scoring models behind ``prep -> model -> post``."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import Field

from bionemo_ir.data.columns import RUNTIME_ARGS_COLUMN
from bionemo_ir.experimental.workflows.adapter import (
    EngineBinding,
    ProcessorAdapter,
    coerce_capabilities,
    cpu_stage_defaults,
    engine_stage_binding,
    factory_hook,
    register_adapter,
    resolve_device,
)
from bionemo_ir.experimental.workflows.candidates import CandidateSet, provenance_columns
from bionemo_ir.experimental.workflows.config import EngineSpec, ExecutionSpec, StagesSpec
from bionemo_ir.experimental.workflows.contracts import Capabilities, Engine
from bionemo_ir.experimental.workflows.overrides import (
    RUNTIME_ARGS_OVERRIDE,
    encode_override,
    validate_runtime_args_override,
)
from bionemo_ir.experimental.workflows.processor import build_cpu_stage_map_kwargs
from bionemo_ir.experimental.workflows.programs.specs import BestOfNSpec
from bionemo_ir.experimental.workflows.stage import (
    EngineStageConfig,
    StatefulStage,
    StatefulStageUDF,
    resolve_stage_config,
)
from bionemo_ir.experimental.workflows.tasks.scoring.engine import ScoringEngine
from bionemo_ir.experimental.workflows.tasks.scoring.stages import (
    ScoringReaderStage,
    ScoringReaderStageConfig,
    ScoringWriterStage,
    ScoringWriterStageConfig,
)
from bionemo_ir.registry import ScoringRegistry

_RECORD_ID = StatefulStageUDF.RECORD_ID_IN_BATCH_COLUMN


class ScoringEngineSpec(EngineSpec):
    """Model-agnostic engine configuration for any registered scoring model."""

    family: str = Field(default="scoring", min_length=1, description="Processor adapter name.")
    device: str | None = Field(
        default=None, description="Target device ('cuda' or 'cpu'); defaults to CUDA when available."
    )
    keep_extras: bool = Field(
        default=False,
        description=(
            "Keep what the model's output holds beyond its scalar scores, such as embeddings, in each candidate's "
            "payload['extras']."
        ),
    )


class ScoringStagesSpec(StagesSpec):
    """Settings for the scoring ``prep -> model -> post`` stages."""

    stage_configs = {
        "reader": ScoringReaderStageConfig,
        "engine": EngineStageConfig,
        "writer": ScoringWriterStageConfig,
    }
    required_stages = ("reader", "engine")

    reader: bool | ScoringReaderStageConfig = Field(default=True, description="Reader and featurizer prep stage.")
    engine: bool | EngineStageConfig = Field(default=True, description="Model slot placement and devices.")
    writer: bool | ScoringWriterStageConfig = Field(default=True, description="Optional JSON score writer post stage.")


def _uses_direct_model(engine: ScoringEngineSpec) -> bool:
    return "model" in engine.engine_kwargs or "model_factory" in engine.engine_kwargs


def _registered_factory(model_source: str) -> Any | None:
    """Return the factory owning ``model_source``, or ``None`` when no registered model answers to that name."""
    if model_source not in ScoringRegistry.get_models():
        return None
    return ScoringRegistry.get_factory(model_source)


def _lazy_featurizer(factory: Any, engine_kwargs: Mapping[str, Any], runtime_args: Mapping[str, Any]) -> Any | None:
    get_featurizer = factory_hook(factory, "get_featurizer")
    if get_featurizer is None:
        return None
    cached: dict[str, Any] = {}

    def _featurize(item: Any, example_id: str | None = None, **kwargs: Any) -> Any:
        if "fn" not in cached:
            cached["fn"] = get_featurizer(engine_kwargs, runtime_args)
        eid = (
            example_id
            if example_id is not None
            else (item.get("example_id") or item.get(_RECORD_ID) if isinstance(item, Mapping) else None)
        )
        return cached["fn"](item, eid, **kwargs)

    return _featurize


@register_adapter
class ScoringAdapter(ProcessorAdapter):
    """Processor adapter for forward-scoring models: ``reader -> ScoringEngine -> writer``."""

    name = "scoring"
    engine_spec = ScoringEngineSpec
    stages_spec = ScoringStagesSpec
    timing_key = "ScoringEngine"
    request_overrides = (RUNTIME_ARGS_OVERRIDE,)
    # A scoring model reads its seed through the reader's featurization context, not from the plan.
    seed_keys_plan = False

    def capabilities(self, engine: ScoringEngineSpec) -> Capabilities:
        custom = engine.engine_kwargs.get("capabilities")
        if custom is not None:
            return coerce_capabilities(custom)
        factory = _registered_factory(engine.model_source)
        if factory is None and not _uses_direct_model(engine):
            ScoringRegistry.get_factory(engine.model_source)  # raises, naming the registered models
        cap_fn = factory_hook(factory, "capabilities")
        if cap_fn is None:
            return Capabilities()
        return coerce_capabilities(cap_fn(engine.engine_kwargs, engine.runtime_args))

    def engine_label(self, engine: ScoringEngineSpec) -> str:
        return f"the {engine.model_source} scoring engine"

    def override_columns(self, config: Any, overrides: Mapping[str, Any]) -> dict[str, Any]:
        """Validate one request's ``runtime_args`` the way the engine's own are, and return the column that carries them.

        The factory's ``validate_args`` sees them merged over the engine's, and a model's ``forward`` signature is
        checked when available. A model that evaluates through ``model.evaluate`` takes no ``runtime_args``.
        """
        runtime_args = overrides.get(RUNTIME_ARGS_OVERRIDE)
        if runtime_args is None:
            return {}
        engine = config.primary_engine()
        if not isinstance(engine, ScoringEngineSpec):
            raise ValueError("runtime_args override requires a scoring engine")
        factory = _registered_factory(engine.model_source)
        target = engine.engine_kwargs.get("model")
        if target is None and (get_model_class := factory_hook(factory, "get_model_class")) is not None:
            target = get_model_class()
        if target is not None and callable(getattr(target, "evaluate", None)):
            if validate_runtime_args_override(runtime_args, model_source=engine.model_source):
                raise ValueError(f"the {engine.model_source} scoring model uses evaluate() and takes no runtime_args")
            return {}
        forward = (
            getattr(target, "forward", None if isinstance(target, type) else (target if callable(target) else None))
            if target is not None
            else None
        )
        cleaned = validate_runtime_args_override(runtime_args, model_source=engine.model_source, forward=forward)
        if not cleaned:
            return {}
        validate_args = factory_hook(factory, "validate_args")
        if validate_args is not None:
            validate_args(engine.engine_kwargs, {**engine.runtime_args, **cleaned})
        return {RUNTIME_ARGS_COLUMN: encode_override(RUNTIME_ARGS_OVERRIDE, cleaned)}

    def validate_engine(self, engine: ScoringEngineSpec) -> None:
        factory = _registered_factory(engine.model_source)
        if factory is None and not _uses_direct_model(engine):
            ScoringRegistry.get_factory(engine.model_source)  # raises, naming the registered models
        validate_args = factory_hook(factory, "validate_args")
        if validate_args is not None:
            validate_args(engine.engine_kwargs, engine.runtime_args)

    def validate(
        self,
        engine: Any,
        program: Any,
        stages: Any,
        execution: Any,
        scorers: Mapping[str, Any],
    ) -> None:
        del engine, stages, execution, scorers
        if isinstance(program, BestOfNSpec) and program.keep != 1:
            raise ValueError(f"a scoring workflow keeps one result per request; set keep=1, got {program.keep}")

    def prep_stages(
        self, engine: ScoringEngineSpec | None, stages: ScoringStagesSpec, execution: ExecutionSpec
    ) -> Sequence[StatefulStage]:
        reader_cfg = stages.reader
        if reader_cfg is False:
            return ()
        cfg = resolve_stage_config(reader_cfg, ScoringReaderStageConfig, cpu_stage_defaults(execution))

        featurizer = None
        if engine is not None:
            featurizer = engine.engine_kwargs.get("featurizer")
            if featurizer is None:
                get_featurizer = factory_hook(_registered_factory(engine.model_source), "get_featurizer")
                if get_featurizer is not None:
                    featurizer_kwargs = dict(engine.engine_kwargs)
                    if cfg.input_root is not None:
                        featurizer_kwargs.setdefault("input_root", cfg.input_root)
                    featurizer = get_featurizer(featurizer_kwargs, engine.runtime_args)

        map_kwargs = build_cpu_stage_map_kwargs(cfg) if execution.backend == "ray" else {}
        return [
            ScoringReaderStage.create(
                featurizer=featurizer,
                input_root=cfg.input_root,
                map_batches_kwargs=map_kwargs,
                drop_keys=cfg.drop_keys,
            )
        ]

    def engine_binding(
        self, engine: ScoringEngineSpec, stages: ScoringStagesSpec, execution: ExecutionSpec
    ) -> EngineBinding:
        # Leave device=None unresolved on the driver so a CPU-only Ray driver defers selection to the worker.
        engine_args = {
            "model_source": engine.model_source,
            "engine_kwargs": dict(engine.engine_kwargs),
            "runtime_args": dict(engine.runtime_args),
            "device": engine.device,
            **({"keep_extras": True} if engine.keep_extras else {}),
        }
        return engine_stage_binding(stages.engine, execution, engine_args)

    def post_stages(
        self, engine: ScoringEngineSpec | None, stages: ScoringStagesSpec, execution: ExecutionSpec
    ) -> Sequence[StatefulStage]:
        writer_cfg = stages.writer
        if writer_cfg is False or (isinstance(writer_cfg, ScoringWriterStageConfig) and not writer_cfg.enabled):
            return ()
        cfg = resolve_stage_config(writer_cfg, ScoringWriterStageConfig, cpu_stage_defaults(execution))
        map_kwargs = build_cpu_stage_map_kwargs(cfg) if execution.backend == "ray" else {}
        return [
            ScoringWriterStage.create(
                output_dir=cfg.output_dir,
                output_path=cfg.output_path,
                filename_template=cfg.filename_template,
                map_batches_kwargs=map_kwargs,
                drop_keys=cfg.drop_keys,
                pack_output=bool(getattr(engine, "keep_extras", False)),
            )
        ]

    def create_engine(self, engine_args: Mapping[str, Any]) -> Engine:
        extra = dict(engine_args.get("engine_kwargs") or {})
        runtime_args = dict(engine_args.get("runtime_args") or {})
        model_source = str(engine_args["model_source"])
        device = resolve_device(engine_args.get("device"))
        capabilities = extra.get("capabilities")
        postprocessor = extra.get("postprocessor")
        featurizer = extra.get("featurizer")

        factory = _registered_factory(model_source)
        defaults = factory_hook(factory, "get_default_runtime_args")
        if defaults is not None:
            runtime_args = {**defaults(), **runtime_args}

        if "model" in extra:
            model = extra["model"]
        elif "model_factory" in extra:
            model = extra["model_factory"]()
        else:
            if factory is None:
                raise ValueError(f"Scoring model {model_source!r} not registered and no model supplied")
            model = factory.create_model(engine_kwargs=extra, device=device, model_source=str(model_source))

        engine_cls = ScoringEngine
        if factory is not None:
            get_postprocessor = factory_hook(factory, "get_postprocessor")
            cap_fn = factory_hook(factory, "capabilities")
            get_engine_class = factory_hook(factory, "get_engine_class")
            if get_engine_class is not None:
                engine_cls = get_engine_class() or ScoringEngine
            if postprocessor is None and get_postprocessor is not None:
                postprocessor = get_postprocessor()()
            if featurizer is None:
                featurizer = _lazy_featurizer(factory, extra, runtime_args)
            if capabilities is None and cap_fn is not None:
                capabilities = cap_fn(extra, runtime_args)
        return engine_cls(
            model,
            postprocessor=postprocessor,
            featurizer=featurizer,
            runtime_args=runtime_args,
            device=device,
            capabilities=coerce_capabilities(capabilities) if capabilities is not None else None,
            # Passed only when set, so an engine class that predates the flag is built as it was.
            **({"keep_extras": True} if engine_args.get("keep_extras") else {}),
        )

    def row_fields(self, result: CandidateSet, entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Return ``scores`` (the kept candidate's metrics under the payload's own), ``metrics`` and the seed columns."""
        del entries
        payload = self.kept_payload(result)  # a scoring request has one result
        kept = result.candidates[0]
        scores = dict(kept.metrics)
        if isinstance(payload.get("scores"), Mapping):
            scores = {**scores, **payload["scores"]}
        return {"scores": scores, "metrics": dict(kept.metrics), **provenance_columns(kept.provenance)}

    def result_metrics(self, row: Mapping[str, Any]) -> dict[str, float]:
        merged: dict[str, float] = {}
        for source_key in ("scores", "metrics"):
            source = row.get(source_key)
            if isinstance(source, Mapping):
                for key, value in source.items():
                    if isinstance(value, int | float) and not isinstance(value, bool):
                        scalar = float(value)
                        if math.isfinite(scalar):
                            merged[str(key)] = scalar
        return merged


__all__ = ["ScoringAdapter", "ScoringEngineSpec", "ScoringStagesSpec"]
