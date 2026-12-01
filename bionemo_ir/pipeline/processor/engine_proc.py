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

"""Deprecated ``EngineProcessorConfig`` and ``build_processor`` compatibility layer.

Delegates directly to :func:`bionemo_ir.experimental.workflows.build_workflow` while preserving
the legacy configuration schema, method signatures, and return types.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from pydantic import Field

from bionemo_ir.experimental.workflows.processor.base import ProcessorConfig as _ProcessorConfig
from bionemo_ir.experimental.workflows.processor.utils import get_available_gpu_count
from bionemo_ir.pipeline._deprecation import deprecated as _deprecated
from bionemo_ir.pipeline._deprecation import deprecated_module_proxy as _deprecated_module_proxy
from bionemo_ir.registry import ModelRegistry

if TYPE_CHECKING:
    from bionemo_ir.experimental.workflows import WorkflowConfig
    from bionemo_ir.experimental.workflows.processor.base import _ProcessorBase

_LEGACY_PROCESSOR_REEXPORTS = (
    "Processor",
    "ProcessorConfig",
    "_ProcessorBase",
    "PipelinedSerialProcessor",
)

__all__ = [
    "EngineProcessorConfig",
    "build_processor",
    *_LEGACY_PROCESSOR_REEXPORTS,
]

__getattr__, __dir__ = _deprecated_module_proxy(
    __name__,
    "bionemo_ir.experimental.workflows.processor",
    allowed=_LEGACY_PROCESSOR_REEXPORTS,
)


@_deprecated(
    "bionemo_ir.pipeline.processor.engine_proc.EngineProcessorConfig is deprecated; "
    "use bionemo_ir.experimental.workflows.WorkflowConfig with FoldingEngineSpec, "
    "FoldingStagesSpec, and ExecutionSpec instead."
)
class EngineProcessorConfig(_ProcessorConfig):
    """Legacy folding processor configuration; prefer :class:`WorkflowConfig`."""

    engine_kwargs: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "The kwargs to pass to the engine. "
            "{'config': Optional[BaseConfig], 'accelerated_configs': Optional[Dict[str, AcceleratedConfig]]}"
        ),
    )
    parser_stage: Any = Field(
        default=True,
        description="Parser stage config (bool | dict | ParserStageConfig).",
    )
    tokenizer_stage: Any = Field(
        default=True,
        description="Tokenizer stage config (bool | dict | TokenizerStageConfig).",
    )
    feature_generator_stage: Any = Field(
        default=True,
        description="Feature generator stage config (bool | dict | FeatureGeneratorStageConfig).",
    )
    writer_stage: Any = Field(
        default=True,
        description="Writer stage config (bool | dict | WriterStageConfig).",
    )
    engine_stage: Any = Field(
        default=True,
        description=(
            "Engine stage config (bool | dict | EngineStageConfig). "
            "Controls folding engine replicas and GPU allocation."
        ),
    )
    metadata: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Optional metadata (e.g. ccd_path, mol_dir) for context generators and feature generators. "
            "When None, the model factory's load_metadata (or a custom metadata_loader) is called automatically."
        ),
    )
    metadata_loader: Callable[[], dict[str, Any]] | None = Field(
        default=None,
        description=(
            "Optional callable that returns a metadata dict. When set, overrides the model factory's default "
            "load_metadata. Ignored if metadata is provided explicitly."
        ),
    )
    runtime_args: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Runtime arguments passed to model.forward() alongside feed_dict. For Boltz models: "
            "recycling_steps, num_sampling_steps, diffusion_samples, sampling_seed, steering_args, etc."
        ),
    )
    compact_confidence: bool = Field(
        default=True,
        description=(
            "Use model-specific compact confidence during inference. Preserve pipeline scores and maps, "
            "reduce pair logits in row blocks where supported, and skip unused heads. "
            "False preserves the supplied model config. Unsupported execution modes retain raw outputs."
        ),
    )

    @classmethod
    def create_default_replica_mode_config(
        cls,
        model_source: str,
        output_dir: str,
        output_format: str = "pdb",
        parser_stage_actors: int | None = None,
        tokenizer_stage_actors: int | None = None,
        tokenizer_stage_num_cpus: int | None = None,
        feature_generator_stage_actors: int | None = None,
        feature_generator_stage_num_cpus: int | None = None,
        engine_stage_num_gpus: int | None = None,
        engine_stage_num_cpus: int | None = None,
        engine_stage_memory: int | None = None,
        writer_stage_actors: int | None = None,
        writer_stage_num_cpus: int | None = None,
        should_continue_on_error: bool = True,
    ) -> EngineProcessorConfig:
        """Build a processor config for replica mode (one engine per GPU) using all available GPUs."""
        from bionemo_ir.experimental.workflows.tasks.folding.stages.configs import (
            EngineStageConfig,
            FeatureGeneratorStageConfig,
            ParallelismMode,
            ParserStageConfig,
            TokenizerStageConfig,
            WriterStageConfig,
        )

        gpu_defaults = (
            parser_stage_actors,
            tokenizer_stage_actors,
            feature_generator_stage_actors,
            writer_stage_actors,
            engine_stage_num_gpus,
        )
        num_gpus = get_available_gpu_count() if any(v is None for v in gpu_defaults) else 0
        return cls(
            model_source=model_source,
            executor_backend="ray",
            parser_stage=ParserStageConfig(
                compute=parser_stage_actors if parser_stage_actors is not None else num_gpus
            ),
            tokenizer_stage=TokenizerStageConfig(
                compute=tokenizer_stage_actors if tokenizer_stage_actors is not None else num_gpus,
                num_cpus=tokenizer_stage_num_cpus if tokenizer_stage_num_cpus is not None else 4,
            ),
            feature_generator_stage=FeatureGeneratorStageConfig(
                num_cpus=feature_generator_stage_num_cpus if feature_generator_stage_num_cpus is not None else 8,
                compute=feature_generator_stage_actors if feature_generator_stage_actors is not None else num_gpus,
            ),
            writer_stage=WriterStageConfig(
                compute=writer_stage_actors if writer_stage_actors is not None else num_gpus,
                output_path=output_dir,
                format=output_format,
                num_cpus=writer_stage_num_cpus if writer_stage_num_cpus is not None else 1,
            ),
            engine_stage=EngineStageConfig(
                parallelism_mode=ParallelismMode.REPLICA,
                compute=engine_stage_num_gpus if engine_stage_num_gpus is not None else num_gpus,
                num_cpus=engine_stage_num_cpus if engine_stage_num_cpus is not None else 4,
                memory=engine_stage_memory,
            ),
            should_continue_on_error=should_continue_on_error,
        )

    def _require_model_source(self) -> str:
        if not self.model_source:
            raise ValueError("EngineProcessorConfig.model_source must be a non-empty string")
        return self.model_source

    def _apply_compact_confidence(self, model_config: Any) -> Any:
        """Return ``model_config`` with compact confidence outputs enabled when requested."""
        if not self.compact_confidence:
            return model_config
        return ModelRegistry.get_factory(self._require_model_source()).compact_confidence_config(model_config)

    def get_model_pretrained_config(self) -> Any:
        """Return the model pretrained config with compact confidence applied when enabled."""
        model_source = self._require_model_source()
        result = self.engine_kwargs.get("config")
        if result is None:
            result = ModelRegistry.get_model_class(model_source).get_pretrained_config(model_source)
        return self._apply_compact_confidence(result)

    def folding_engine_kwargs(self) -> dict[str, Any]:
        """Return ``engine_kwargs`` for the folding engine, carrying compact-confidence config when enabled."""
        kwargs = dict(self.engine_kwargs)
        if self.compact_confidence:
            kwargs["config"] = self.get_model_pretrained_config()
        return kwargs

    def to_workflow_config(self) -> WorkflowConfig:
        """Translate this legacy config into an equivalent :class:`WorkflowConfig`."""
        from bionemo_ir.experimental.workflows import ExecutionSpec, WorkflowConfig

        return WorkflowConfig(
            engine={
                "model_source": self._require_model_source(),
                "engine_kwargs": dict(self.engine_kwargs),
                "runtime_args": dict(self.runtime_args),
                "compact_confidence": self.compact_confidence,
                "metadata": self.metadata,
                "metadata_loader": self.metadata_loader,
            },
            stages={
                "parser": self.parser_stage,
                "tokenizer": self.tokenizer_stage,
                "feature_generator": self.feature_generator_stage,
                "engine": self.engine_stage,
                "writer": self.writer_stage,
            },
            execution=ExecutionSpec(
                backend="ray" if self.executor_backend == "ray" else "pipelined",
                prefetch=2,
                batch_size=self.batch_size,
                concurrency=self.concurrency,
                accelerator_type=self.accelerator_type,
                runtime_env=self.runtime_env,
                max_pending_requests=self.max_pending_requests,
                max_concurrent_batches=self.max_concurrent_batches,
                should_continue_on_error=self.should_continue_on_error,
            ),
        )


@_deprecated(
    "bionemo_ir.pipeline.processor.engine_proc.build_processor is deprecated; "
    "use bionemo_ir.experimental.workflows.build_workflow instead."
)
def build_processor(config: EngineProcessorConfig) -> _ProcessorBase:
    """Build a processor from the given config by delegating to :func:`build_workflow`.

    Returns a :class:`Processor` (Ray-backed) when ``config.executor_backend == "ray"``,
    or a :class:`PipelinedSerialProcessor` when the backend is ``None``.
    """
    from bionemo_ir.experimental.workflows import build_workflow

    return build_workflow(config.to_workflow_config()).as_processor()
