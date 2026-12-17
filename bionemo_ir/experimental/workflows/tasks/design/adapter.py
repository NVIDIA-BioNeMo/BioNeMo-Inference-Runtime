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
"""The design processor adapter: generative design models behind ``prep -> model -> post``."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import Field

from bionemo_ir.data.schemas.design import is_annotated_or_atom_array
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
from bionemo_ir.experimental.workflows.candidates import Candidate, CandidateSet
from bionemo_ir.experimental.workflows.config import EngineSpec, ExecutionSpec, StagesSpec
from bionemo_ir.experimental.workflows.contracts import Capabilities, Engine
from bionemo_ir.experimental.workflows.processor import build_cpu_stage_map_kwargs
from bionemo_ir.experimental.workflows.stage import EngineStageConfig, StatefulStage, resolve_stage_config
from bionemo_ir.experimental.workflows.tasks.design.engine import DesignEngine
from bionemo_ir.experimental.workflows.tasks.design.stages import (
    DesignReaderStage,
    DesignReaderStageConfig,
    DesignWriterStage,
    DesignWriterStageConfig,
)
from bionemo_ir.registry import GenerativeRegistry


class DesignEngineSpec(EngineSpec):
    """Model-agnostic engine configuration for any registered generative design model."""

    family: str = Field(default="design", min_length=1, description="Processor adapter name.")
    device: str | None = Field(
        default=None, description="Target device ('cuda' or 'cpu'); defaults to CUDA when available."
    )
    rng_mode: Literal["compat", "keyed", "rfd4"] = Field(
        default="keyed",
        description=(
            "RNG mode: 'compat' shares one sequential stream; 'keyed' isolates per key; 'rfd4' seeds a beam "
            "search by the active interval, rank and branch."
        ),
    )
    rng_steps: tuple[int, ...] = Field(
        default=(),
        description="Optional RFD4 boundaries for direct stream lookups. Beam search derives its own active steps.",
    )


class DesignStagesSpec(StagesSpec):
    """Settings for the design ``prep -> model -> post`` stages."""

    stage_configs = {"reader": DesignReaderStageConfig, "engine": EngineStageConfig, "writer": DesignWriterStageConfig}
    required_stages = ("reader", "engine")

    reader: bool | DesignReaderStageConfig = Field(default=True, description="Reader and featurizer prep stage.")
    engine: bool | EngineStageConfig = Field(default=True, description="Model slot placement and devices.")
    writer: bool | DesignWriterStageConfig = Field(default=True, description="Optional mmCIF writer post stage.")


def _uses_direct_model(engine: DesignEngineSpec) -> bool:
    return "model" in engine.engine_kwargs or "model_factory" in engine.engine_kwargs


def _registered_factory(model_source: str) -> Any | None:
    """Return the factory owning ``model_source``, or ``None`` when no registered model answers to that name."""
    if model_source not in GenerativeRegistry.get_models():
        return None
    return GenerativeRegistry.get_factory(model_source)


@register_adapter
class DesignAdapter(ProcessorAdapter):
    """Processor adapter for generative design models: ``reader -> DesignEngine -> writer``."""

    name = "design"
    engine_spec = DesignEngineSpec
    stages_spec = DesignStagesSpec
    timing_key = "DesignEngine"

    def capabilities(self, engine: DesignEngineSpec) -> Capabilities:
        custom = engine.engine_kwargs.get("capabilities")
        if custom is not None:
            return coerce_capabilities(custom)
        factory = _registered_factory(engine.model_source)
        if factory is None and not _uses_direct_model(engine):
            GenerativeRegistry.get_factory(engine.model_source)  # raises, naming the registered models
        cap_fn = factory_hook(factory, "capabilities")
        if cap_fn is not None:
            return coerce_capabilities(cap_fn(engine.engine_kwargs, engine.runtime_args))
        # A model supplied directly answers for itself, the way DesignEngine reads it, so what a program is
        # checked against and what the engine declares cannot diverge.
        supplied = engine.engine_kwargs.get("model")
        declared = getattr(supplied, "capabilities", None) if supplied is not None else None
        if isinstance(declared, Capabilities):
            return declared
        return Capabilities(
            segmentable=True,
            branchable=True,
            partial=True,
            carries_aux_state=True,
            context_rng=True,
            state_kind="product",
        )

    def engine_label(self, engine: DesignEngineSpec) -> str:
        return f"the {engine.model_source} design engine"

    def validate_engine(self, engine: DesignEngineSpec) -> None:
        factory = _registered_factory(engine.model_source)
        if factory is None and not _uses_direct_model(engine):
            GenerativeRegistry.get_factory(engine.model_source)  # raises, naming the registered models
        validate_args = factory_hook(factory, "validate_args")
        if validate_args is not None:
            validate_args(engine.engine_kwargs, engine.runtime_args)

    def prep_stages(
        self, engine: DesignEngineSpec | None, stages: DesignStagesSpec, execution: ExecutionSpec
    ) -> Sequence[StatefulStage]:
        reader_cfg = stages.reader
        if reader_cfg is False:
            return ()
        cfg = resolve_stage_config(reader_cfg, DesignReaderStageConfig, cpu_stage_defaults(execution))

        featurizer = None
        if engine is not None:
            featurizer = engine.engine_kwargs.get("featurizer")
            if featurizer is None:
                get_featurizer = factory_hook(_registered_factory(engine.model_source), "get_featurizer")
                if get_featurizer is not None:
                    featurizer = get_featurizer(engine.engine_kwargs, engine.runtime_args)

        map_kwargs = build_cpu_stage_map_kwargs(cfg) if execution.backend == "ray" else {}
        return [
            DesignReaderStage.create(
                featurizer=featurizer,
                input_root=cfg.input_root,
                segment_seed=cfg.segment_seed,
                map_batches_kwargs=map_kwargs,
                drop_keys=cfg.drop_keys,
            )
        ]

    def engine_binding(
        self,
        engine: DesignEngineSpec,
        stages: DesignStagesSpec,
        execution: ExecutionSpec,
        *,
        has_scorers: bool = False,
    ) -> EngineBinding:
        # Leave device=None unresolved on the driver so a CPU-only Ray driver defers selection to the worker.
        writer_enabled = not (
            stages.writer is False or (isinstance(stages.writer, DesignWriterStageConfig) and not stages.writer.enabled)
        )
        engine_args = {
            "model_source": engine.model_source,
            "engine_kwargs": dict(engine.engine_kwargs),
            "runtime_args": dict(engine.runtime_args),
            "device": engine.device,
            "rng_mode": engine.rng_mode,
            "defer_restore": writer_enabled and execution.batching is not None and not has_scorers,
            "rng_steps": engine.rng_steps,
        }
        return engine_stage_binding(stages.engine, execution, engine_args)

    def post_stages(
        self, engine: DesignEngineSpec | None, stages: DesignStagesSpec, execution: ExecutionSpec
    ) -> Sequence[StatefulStage]:
        del engine
        writer_cfg = stages.writer
        if writer_cfg is False or (isinstance(writer_cfg, DesignWriterStageConfig) and not writer_cfg.enabled):
            return ()
        cfg = resolve_stage_config(writer_cfg, DesignWriterStageConfig, cpu_stage_defaults(execution))
        map_kwargs = build_cpu_stage_map_kwargs(cfg) if execution.backend == "ray" else {}
        return [
            DesignWriterStage.create(
                output_dir=cfg.output_dir,
                format=cfg.format,
                author=cfg.author,
                date=cfg.date,
                time=cfg.time,
                include_entities=cfg.include_entities,
                legacy_annotations=cfg.legacy_annotations,
                map_batches_kwargs=map_kwargs,
                drop_keys=cfg.drop_keys,
            )
        ]

    def create_engine(self, engine_args: Mapping[str, Any]) -> Engine:
        extra = dict(engine_args.get("engine_kwargs") or {})
        runtime_args = dict(engine_args.get("runtime_args") or {})
        capabilities = extra.get("capabilities")
        postprocessor = extra.get("postprocessor")
        featurizer = extra.get("featurizer")

        factory = _registered_factory(str(engine_args["model_source"]))
        if "model" in extra:
            model = extra["model"]
        elif "model_factory" in extra:
            model = extra["model_factory"]()
        else:
            if factory is None:
                raise ValueError(f"Design model {engine_args['model_source']!r} not registered and no model supplied")
            model = factory.create_model(
                engine_kwargs=extra,
                runtime_args=runtime_args,
                device=resolve_device(engine_args.get("device")),
                model_source=str(engine_args["model_source"]),
            )
        engine_cls = DesignEngine
        # A caller-supplied model replaces the model, never the components its own factory builds.
        if factory is not None:
            build_postprocessor = factory_hook(factory, "build_postprocessor")
            get_featurizer = factory_hook(factory, "get_featurizer")
            cap_fn = factory_hook(factory, "capabilities")
            get_engine_class = factory_hook(factory, "get_engine_class")
            if get_engine_class is not None:
                engine_cls = get_engine_class() or DesignEngine
            if postprocessor is None and build_postprocessor is not None:
                postprocessor = build_postprocessor(engine_kwargs=extra, runtime_args=runtime_args)
            if featurizer is None and get_featurizer is not None:
                featurizer = get_featurizer(extra, runtime_args)
            if capabilities is None and cap_fn is not None:
                capabilities = coerce_capabilities(cap_fn(extra, runtime_args))
        return engine_cls(
            model,
            postprocessor=postprocessor,
            featurizer=featurizer,
            self_conditions=bool(extra.get("self_conditions", True)),
            capabilities=coerce_capabilities(capabilities) if capabilities is not None else None,
            model_name=str(engine_args.get("model_source") or ""),
            defer_restore=bool(engine_args.get("defer_restore", False)),
        )

    def entry_metrics(self, candidate: Candidate) -> dict[str, float]:
        """Return one candidate's metrics, read from its own payload the way a single-candidate row is read."""
        return self.result_metrics({**self._mapping_payload(candidate), "metrics": dict(candidate.metrics)})

    def row_fields(self, result: CandidateSet, entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Return the first candidate's ``metrics`` and ``provenance``, the columns ``result_metrics`` reads back."""
        del result
        first = entries[0] if entries else {}
        return {"metrics": dict(first.get("metrics") or {}), "provenance": dict(first.get("provenance") or {})}

    def result_metrics(self, row: Mapping[str, Any]) -> dict[str, float]:
        merged: dict[str, float] = {}
        structure = row.get("structure")
        if is_annotated_or_atom_array(structure):
            from bionemo_ir.experimental.workflows.tasks.design.metrics import compute_design_metrics

            ref = row.get("input_structure")
            merged.update(compute_design_metrics(structure, ref if is_annotated_or_atom_array(ref) else None))
        elif row.get("coords_ca") is not None:
            from bionemo_ir.experimental.workflows.tasks.design.metrics import compute_ca_geometry_metrics

            merged.update(compute_ca_geometry_metrics(row["coords_ca"]))
        # The metrics a model measured on its decoded tensors come first, so a stated ``metrics`` entry wins.
        for source in (row.get("local_metrics"), row.get("metrics")):
            if isinstance(source, Mapping):
                for key, value in source.items():
                    if isinstance(value, int | float) and not isinstance(value, bool):
                        scalar = float(value)
                        if math.isfinite(scalar):
                            merged[key] = scalar
        return merged


__all__ = ["DesignAdapter", "DesignEngineSpec", "DesignStagesSpec"]
