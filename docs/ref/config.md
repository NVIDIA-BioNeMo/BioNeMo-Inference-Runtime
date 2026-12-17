---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
{}
---

# Config Architecture

BioNeMo Inference Runtime (BioIR) has two pydantic trees. They do not
share types.

- **Model configs** describe the `nn.Module`. Every node is a
  `BaseConfig`.
- **Workflow configs** describe the five-stage pipeline. The root is
  `WorkflowConfig`, carrying `FoldingEngineSpec`, `FoldingStagesSpec`, and
  `ExecutionSpec`.

They meet at `EngineConfig`: `FoldingAdapter` puts a model tree (or
`get_pretrained_config()`) next to device and acceleration settings,
then `FoldingEngine` builds the module. How to *call* that surface is
in the [API reference][api].

```mermaid
flowchart TB
    WC[WorkflowConfig / FoldingEngineSpec] --> EC[EngineConfig]
    BC[BaseConfig tree] --> EC
    EC --> FE[FoldingEngine]
    FE --> MOD[nn.Module]
```

## Model Configs

`bionemo_ir/configs/` holds shared types only. Family composites live
in `bionemo_ir/models/<family>/config.py` next to that family's
`PRETRAINED_CONFIG_REGISTRY`.

Primitives (`PairformerConfig`, `DiffusionTransformerConfig`,
`EvoformerStackConfig`) are reusable layers. Family stacks
(`MSAModuleConfig`, `ExtraMSAStackConfig`, `AffinityModuleConfig`)
are family-specific assemblies — that is why they are not in
`configs/modules.py`.

```mermaid
classDiagram
    BaseConfig <|-- PrimitiveConfig
    BaseConfig <|-- FamilyConfig
    FamilyConfig *-- PrimitiveConfig
    FamilyConfig *-- FamilyStack
```

`Boltz1Config` reuses `MSAModuleConfig` from Boltz-2. Other family
roots (`OpenFold3Config`, `ProtenixConfig`, …) follow the same
pattern: inherit `BaseConfig`, compose primitives, keep family stacks
in the family file. Pretrained variants (`OpenFold2_FT2_Config`,
`AlphaFold2_1_Config`, `Boltz2AffinityConfig`, …) subclass the family
root.

`set_*` helpers (`set_dtype`, `set_triangle_attention_backend`, …)
walk the tree **by value**. Class defaults are not what a run uses —
`get_pretrained_config()` in `modeling.py` fills dtypes and backends.
`runtime_args` (`recycling_steps`, …) are a workflow dict, not fields
on this tree.

`BaseConfig.enable_fp8` defaults to `False`. Call
`config.set_enable_fp8(True)` before model construction to allow FP8
throughout a config tree. Only operators with an FP8 implementation use
the flag. Each module keeps its configured `dtype`.

`EngineConfig` does **not** inherit `BaseConfig`. It wraps one:

```mermaid
classDiagram
    class EngineConfig {
        name
        model : BaseConfig
        device : DeviceConfig
        accelerated : AcceleratedConfig
        postprocessor : PostProcessorConfig
    }
    EngineConfig *-- BaseConfig
    EngineConfig *-- DeviceConfig
    EngineConfig *-- AcceleratedConfig
    EngineConfig *-- PostProcessorConfig
```

`FoldingEngineWrapper` fills `EngineConfig` from `engine_kwargs`
(`config`, `device`, `accelerated_configs`, `postprocessor_config`,
`profile_inference`). CUDA-graph wrap is
[architecture — acceleration][accel].

Folding configs hold each graph region's CUDA-graph policy in a
`graph_optimization_config` field, such as `trunk.graph_optimization_config`.
A region with a policy captures by default.
`config.disable_cuda_graphs()` clears every policy in the tree; setting one
field to `None` keeps that region eager. Both apply to models constructed from
the config afterwards; refer to [API — CUDA graphs][cuda-graphs].

Policies do not verify their captures by default. Set `verify_capture=True` on
a region's policy, such as `config.trunk.graph_optimization_config`, to compare
each new shape's first replay with eager execution bit for bit and keep that
shape eager on a mismatch. Each check runs the region eagerly once more, about
0.15 s on a Boltz-2 trunk. The test suite turns it on for every trunk and
confidence region.

## Boltz-2 Graph Caches

Each Boltz-2 region keeps a bounded number of exact input shapes, so traffic
that rotates through more shapes recaptures graphs.
`Boltz2Config.with_graph_cache` returns a copy of the config with new limits:

```python
from bionemo_ir.models.boltz2 import Boltz2
from bionemo_ir.models.boltz2.config import Boltz2GraphCacheConfig

config = Boltz2.get_pretrained_config("boltz-2")
config = config.with_graph_cache(
    Boltz2GraphCacheConfig(
        max_tokens=2048,
        max_graphs=4,
        budget_bytes=16 << 30,
    )
)
```

The limits apply to each of the `trunk`, `diffusion_module`, and
`confidence_pairformer` regions: `max_tokens` is the inclusive token limit for
exact shapes without padding, `max_graphs` the maximum number of cached shapes,
and `budget_bytes` the estimated graph memory budget. Retained graphs consume
GPU memory alongside model weights and activations; choose limits for the device
and workload. Pass the returned config when constructing the model or as
`engine_kwargs["config"]`.

## Workflow Configs

`ExecutionSpec` configures the executor (`backend`, `batch_size`, Ray
worker counts). `FoldingEngineSpec` adds the model key, `engine_kwargs`,
`runtime_args`, and `metadata`, while `FoldingStagesSpec` configures each
stage (`collector`, `parser`, `tokenizer`, `feature_generator`, `engine`,
`writer`). Those stage configs all inherit `StageConfigBase`.

```mermaid
classDiagram
    WorkflowConfig *-- FoldingEngineSpec
    WorkflowConfig *-- FoldingStagesSpec
    WorkflowConfig *-- ExecutionSpec
    StageConfigBase <|-- StageConfig
    FoldingStagesSpec --> StageConfig : five stages plus optional collector
```

Each stage field accepts `bool`, `dict`, or a typed `*StageConfig`.
`True` means "run with workflow defaults."
`resolve_stage_config()` is the constructor `FoldingAdapter`
uses: copy a typed config, wrap a `bool`, or parse a `dict`, then fill
`None` fields from `ExecutionSpec` (`batch_size`, `concurrency`,
`runtime_env`, `model_source`).

`build_workflow` always runs all five folding stages (`False` and
`enabled=False` are rejected for them). `stages.collector`
(`CollectorStageConfig`) is optional: it runs before `prep_stages` whenever
`WorkflowConfig.collectors` has enabled specs and `stages.collector` is not
`False` or `enabled=False`. Refer to
[Fill MSAs and Templates with Collectors][collectors].

Stage extras: `init_context` on tokenizer / feature generator (set a default
`random_seed` on the **feature-generator** stage; a row-level seed overrides
it), `output_path` / `format` on the writer,
`parallelism_mode=REPLICA` and `num_gpus` on the engine. Worked examples:
[API — `build_workflow`][build-workflow].

```text
WorkflowConfig
  ├─ FoldingEngineSpec     → model_source, runtime_args, engine_kwargs.config → EngineConfig
  ├─ collectors            → ordered CollectorSpec plugins ("msa", "templates", custom)
  ├─ FoldingStagesSpec     → five *StageConfig specs plus optional collector
  └─ ExecutionSpec         → backend, batch_size, concurrency, Ray settings
```

## Related

- [API reference][api] — constructing a workflow or an `nn.Module`.
- [Architecture][architecture] — stages, registry, acceleration.
- [Support matrix][support-matrix] — which keys have a pipeline.

[accel]: architecture.md#acceleration
[api]: api.md
[architecture]: architecture.md
[build-workflow]: api.md#build_workflow
[collectors]: ../advanced/collect-inputs.md
[cuda-graphs]: api.md#cuda-graphs
[support-matrix]: support-matrix.md
