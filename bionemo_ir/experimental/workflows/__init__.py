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

"""Workflows: policy above numerical engines.

Experimental: the API may change without a deprecation period. No module here imports model code;
each one has one responsibility:

- ``contracts``, ``candidates`` and ``rng``: what engines, programs, scorers and selectors agree on,
  the candidates they pass, and where every random draw comes from.
- ``engines``, ``providers`` and ``scorers``: the engine kinds; the shared batch-provider
  contract (``BatchProvider``, ``OracleProvider``, ``MetricsProvider`` and its registry); and the
  scorers that put an engine head, a score engine, a metrics provider or an oracle behind
  ``Scorer``.
- ``programs``: the policies, the selectors they use and their serializable specs.
- ``components``: the contracts of a model's data pipeline, which the model packages implement.
- The runtime, split strictly by responsibility: ``stage`` (stage machinery and ``ProgramStage``),
  ``processor`` (executors), ``adapter`` (``ProcessorAdapter`` and registry), ``config``
  (``WorkflowConfig``, ``ScorerSpec``, and section models), and ``workflow`` (``build_workflow``,
  ``Workflow``, ``WorkflowScorer``).
- ``tasks``: one package per domain; ``tasks.folding`` supplies the folding engine and its stages.

Exports load on first use: the model registry imports the component contracts whenever
``bionemo_ir`` is imported, and that should not load the programs.
"""

from __future__ import annotations

import importlib
from typing import Any

# Public name -> submodule that defines it, relative to this package.
_EXPORTS = {
    "Candidate": ".candidates",
    "CandidateSet": ".candidates",
    "RNG_MODE_PROVENANCE": ".candidates",
    "SEED_PROVENANCE": ".candidates",
    "stage_seconds": ".candidates",
    "Capabilities": ".contracts",
    "CapabilityError": ".contracts",
    "CostModel": ".contracts",
    "DEFAULT_ENGINE_NAME": ".contracts",
    "Engine": ".contracts",
    "EngineInput": ".contracts",
    "InitMode": ".contracts",
    "Parents": ".contracts",
    "Plan": ".contracts",
    "Program": ".contracts",
    "ResourceProfile": ".contracts",
    "RngContext": ".contracts",
    "Scorer": ".contracts",
    "ScoreResult": ".contracts",
    "Segment": ".contracts",
    "Selector": ".contracts",
    "State": ".contracts",
    "Task": ".contracts",
    "check_capabilities": ".contracts",
    "normalize_engines": ".contracts",
    "resolve_engine": ".contracts",
    "ModelComponentsFactory": ".components",
    "GenerativeEngine": ".engines",
    "ScoreEngine": ".engines",
    "BatchProvider": ".providers",
    "CallableMetricsProvider": ".providers",
    "CallableOracleProvider": ".providers",
    "CompositeMetricsProvider": ".providers",
    "MetricsProvider": ".providers",
    "OracleCallable": ".providers",
    "OracleProvider": ".providers",
    "get_metrics_provider": ".providers",
    "metrics_providers": ".providers",
    "register_metrics_provider": ".providers",
    "BeamSearch": ".programs",
    "BeamCheckpoint": ".programs.beam_search",
    "BestOfN": ".programs",
    "Cascade": ".programs",
    "CascadeStep": ".programs.cascade",
    "register_task_mapper": ".programs.cascade",
    "apply_scorers": ".programs.common",
    "assign_task": ".programs.common",
    "check_steps": ".programs.common",
    "keep_best": ".programs.common",
    "lineage": ".programs.common",
    "payload_batch": ".programs.common",
    "score_groups": ".programs.common",
    "ClipBounds": ".programs.criteria",
    "Partial": ".programs",
    "PopulationSearch": ".programs",
    "Rescore": ".programs",
    "RewardTerm": ".programs.criteria",
    "Rounds": ".programs",
    "SEARCH_REWARD_KEY": ".programs.criteria",
    "SinglePass": ".programs",
    "ThresholdSpec": ".programs.criteria",
    "NULL_CONTEXT": ".rng",
    "NULL_PLAN": ".rng",
    "ContextStreams": ".rng",
    "RngPlan": ".rng",
    "context_streams": ".rng",
    "derive_seed": ".rng",
    "global_streams": ".rng",
    "is_null_context": ".rng",
    "EngineScorer": ".scorers",
    "HeadScorer": ".scorers",
    "MetricsScorer": ".scorers",
    "OracleScorer": ".scorers",
    "default_metrics_request": ".scorers",
    "MultinomialSelector": ".programs.selectors",
    "StratifiedResampler": ".programs.selectors",
    "TopKSelector": ".programs.selectors",
    "BeamCheckpointSpec": ".programs.specs",
    "BeamSearchSpec": ".programs.specs",
    "BestOfNSpec": ".programs.specs",
    "CascadeSpec": ".programs.specs",
    "CascadeStepSpec": ".programs.specs",
    "MultinomialSpec": ".programs.specs",
    "NonBoolInt": ".programs.specs",
    "PartialSpec": ".programs.specs",
    "PopulationSearchSpec": ".programs.specs",
    "ProgramSpec": ".programs.specs",
    "ProgramSpecBase": ".programs.specs",
    "RescoreSpec": ".programs.specs",
    "RoundsSpec": ".programs.specs",
    "SinglePassSpec": ".programs.specs",
    "StratifiedSpec": ".programs.specs",
    "TopKSpec": ".programs.specs",
    "program_kinds": ".programs.specs",
    "register_program_spec": ".programs.specs",
    "ProgramStage": ".stage",
    "ProgramStageError": ".stage",
    "ProgramStageUDF": ".stage",
    "EngineStageConfig": ".stage",
    "StageConfigBase": ".stage",
    "StatefulStage": ".stage",
    "StatefulStageUDF": ".stage",
    "resolve_stage_config": ".stage",
    "build_cpu_stage_map_kwargs": ".processor",
    "CANDIDATES_COLUMN": ".adapter",
    "CONDITIONING_COLUMN": ".adapter",
    "CONSIDERED_COLUMN": ".adapter",
    "DEFAULT_ADAPTER": ".adapter",
    "EngineBinding": ".adapter",
    "INFO_COLUMN": ".adapter",
    "ProcessorAdapter": ".adapter",
    "RESULT_COLUMNS": ".adapter",
    "adapters": ".adapter",
    "coerce_capabilities": ".adapter",
    "cpu_stage_defaults": ".adapter",
    "engine_stage_binding": ".adapter",
    "factory_hook": ".adapter",
    "get_adapter": ".adapter",
    "register_adapter": ".adapter",
    "resolve_device": ".adapter",
    "EngineScorerSpec": ".config",
    "EngineSpec": ".config",
    "ExecutionSpec": ".config",
    "HeadScorerSpec": ".config",
    "MetricsScorerSpec": ".config",
    "OracleScorerSpec": ".config",
    "ScorerSpec": ".config",
    "StagesSpec": ".config",
    "StrictModel": ".config",
    "WorkflowConfig": ".config",
    "WorkflowScorerSpec": ".config",
    "Workflow": ".workflow",
    "WorkflowScorer": ".workflow",
    "CampaignSummary": ".workflow",
    "build_workflow": ".workflow",
    "BYTES_CODEC": ".collectors.contracts",
    "JSON_CODEC": ".collectors.contracts",
    "TEXT_CODEC": ".collectors.contracts",
    "CacheCodec": ".collectors.contracts",
    "CallableCollector": ".collectors.contracts",
    "CollectJob": ".collectors.contracts",
    "Collector": ".collectors.contracts",
    "CollectorCache": ".collectors.contracts",
    "CollectorContext": ".collectors.contracts",
    "ConcurrencyLimiter": ".collectors.contracts",
    "SharedStore": ".collectors.contracts",
    "DiskCollectorCache": ".collectors.cache",
    "canonical_json": ".collectors.cache",
    "job_cache_key": ".collectors.cache",
    "CollectorSpec": ".collectors.registry",
    "CollectorSpecBase": ".collectors.registry",
    "collector_kinds": ".collectors.registry",
    "register_collector_spec": ".collectors.registry",
    "CollectorStage": ".stage",
    "CollectorStageConfig": ".stage",
    "CollectorStageUDF": ".stage",
    "ColabFoldMsaSourceSpec": ".collectors.msa",
    "MsaCollector": ".collectors.msa",
    "MsaCollectorSpec": ".collectors.msa",
    "MsaNimSourceSpec": ".collectors.msa",
    "MsaSourceSpec": ".collectors.msa",
    "MsaSourceSpecBase": ".collectors.msa",
    "msa_source_kinds": ".collectors.msa",
    "register_msa_source": ".collectors.msa",
    "ColabFoldTemplateSourceSpec": ".collectors.templates",
    "StructureSourceSpec": ".collectors.templates",
    "TemplateCollector": ".collectors.templates",
    "TemplateCollectorSpec": ".collectors.templates",
    "TemplateSourceSpec": ".collectors.templates",
    "TemplateSourceSpecBase": ".collectors.templates",
    "template_chain_id": ".collectors.templates",
    "template_source_kinds": ".collectors.templates",
    "register_template_source": ".collectors.templates",
    "BatchExecutionMetrics": ".batching",
    "CampaignCheckpointStore": ".batching",
    "OfflineBatchConfig": ".batching",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
