---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
{}
---

# Scale Batch Inference with Ray

In this tutorial, you scale Boltz-2 batch inference across every visible
GPU with Ray. You create a worklist of independent protein requests,
configure one complete model replica per GPU, run the workflow, and inspect
completion, throughput, and confidence summaries.

The complete runnable script is available at
[`examples/quickstart/boltz2_ray.py`][ray-example]. The sections
below explain its worklist, Ray configuration, and output.

[ray-example]: ../examples/quickstart/boltz2_ray.py

Ray replicas process independent requests concurrently. They do not split one
structure prediction across several GPUs.

## Before You Begin

Complete the [installation][installation] with the `all` extra
(`pip install "bionemo-ir[all]"`) on a system with at least one supported GPU.
Run the serial [Quickstart][quickstart] first to verify the wheel, checkpoint,
and metadata.

[installation]: install.md
[quickstart]: quickstart.md

If you do not have a repository checkout, create `quickstart_ray.py` with the
following example. Both versions configure the Ray workers to import BioNeMo
Inference Runtime (BioIR) from the installed wheel rather than an editable
checkout.

Start at the top-level imports.

```python
import json
import logging
import os
import time
from pathlib import Path

os.environ.setdefault("RAY_BACKEND_LOG_LEVEL", "fatal")

import ray
import torch

from bionemo_ir.data.schemas import InputRequest, MSARecord, Polymer
from bionemo_ir.experimental.workflows import ExecutionSpec, WorkflowConfig, build_workflow
from bionemo_ir.experimental.workflows.tasks.folding import FoldingEngineSpec, FoldingStagesSpec
from bionemo_ir.experimental.workflows.tasks.folding.stages.configs import (
    EngineStageConfig,
    FeatureGeneratorStageConfig,
    WriterStageConfig,
)
```

## Understand the Worklist

The first part of `quickstart_ray.py` detects the visible GPUs and creates one
prediction request for each GPU:

```python
SEQUENCE = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"

replicas = torch.cuda.device_count()
if not replicas:
    raise RuntimeError("this example requires at least one visible GPU")

requests = []
for index in range(replicas):
    record_id = f"1UBQ-{index + 1}"
    requests.append(
        InputRequest(
            input_id=record_id,
            polymers=[
                Polymer(
                    chain_id=["A1"],
                    sequence=SEQUENCE,
                    msas=[MSARecord(content=f">{record_id}\n{SEQUENCE}\n")],
                )
            ],
        )
    )
```

This block creates the Ray worklist:

- `torch.cuda.device_count()` determines how many complete model replicas the
  example can run and stops with an error when no GPU is visible.
- Each `InputRequest` contains protein chain `A1`, the 1UBQ ubiquitin sequence,
  and an inline, query-only unpaired MSA.
- Each request has a unique `input_id` (`1UBQ-1`, `1UBQ-2`, …), which becomes
  the CIF filename stem.
- The number of requests matches the number of replicas so the example verifies
  that each replica can complete one prediction.

Use a larger, representative worklist when measuring sustained throughput. Refer
to [Input Requests][input-requests] for other biomolecule types, MSAs, and
templates.

[input-requests]: ref/api.md#input-requests

## Understand the Workflow Configuration

The next block configures deterministic feature generation and one Ray engine
actor per visible GPU:

```python
SAMPLING_STEPS = 50
SEED = 42


def seed_worker() -> None:
    """Seed each Ray worker before it loads a pipeline stage."""
    torch.manual_seed(SEED)


launch_dir = Path.cwd()
config = WorkflowConfig(
    engine=FoldingEngineSpec(
        model_source="boltz-2",
        runtime_args={"num_sampling_steps": SAMPLING_STEPS},
    ),
    stages=FoldingStagesSpec(
        feature_generator=FeatureGeneratorStageConfig(init_context={"random_seed": SEED}),
        engine=EngineStageConfig(compute=replicas),
        writer=WriterStageConfig(
            output_path=str(launch_dir / f"output/ray-{replicas}gpu"),
            format="cif",
        ),
    ),
    execution=ExecutionSpec(backend="ray", should_continue_on_error=False),
)
```

The configuration controls the distributed prediction pipeline:

- `ExecutionSpec(backend="ray")` sends requests through the Ray Data pipeline.
- `EngineStageConfig(compute=replicas)` creates one engine actor per visible
  GPU. Each actor reserves one GPU and loads one complete Boltz-2 model replica.
- `num_sampling_steps=50` shortens the diffusion stage for this example.
- `random_seed=42` seeds each request's preprocessing and model sampling. The
  worker setup hook also seeds PyTorch before each worker loads its pipeline
  stage.
- `WriterStageConfig` uses an absolute path captured before the workers change
  directories and writes one CIF structure per request.
- `should_continue_on_error=False` stops the example if any request fails.

Refer to [`WorkflowConfig` and `FoldingEngineSpec`][workflow-config],
[Runtime Args][runtime-args], and
[Ray Multi-GPU Replicas][ray-replicas] for the available controls.

[workflow-config]: ref/api.md#workflowconfig-and-foldingenginespec
[runtime-args]: ref/api.md#runtime-args
[ray-replicas]: ref/api.md#ray-multi-gpu-replicas

## Understand Ray Execution

The next block starts Ray, submits the worklist, waits for every result, and
shuts Ray down:

```python
# Keep workers outside a mounted source checkout so they use the installed wheel.
os.chdir("/tmp")
logging.getLogger().setLevel(logging.WARNING)
logging.getLogger("ray.data._internal").setLevel(logging.ERROR)
ray.init(
    include_dashboard=False,
    logging_level="ERROR",
    log_to_driver=False,
    runtime_env={"worker_process_setup_hook": seed_worker},
)
data_context = ray.data.DataContext.get_current()
data_context.enable_progress_bars = False
data_context.enable_operator_progress_bars = False

start = time.perf_counter()
try:
    with build_workflow(config) as workflow:
        results = workflow.run(requests)
    resources = ray.cluster_resources()
finally:
    elapsed = time.perf_counter() - start
    ray.shutdown()

outputs = [result.candidates[0].payload for result in results]
```

The script starts workers from `/tmp` so a mounted source checkout cannot
shadow the installed wheel. `ray.init()` disables the dashboard and verbose
driver logs, then runs `seed_worker` in each worker process.

`build_workflow(config)` assembles the Ray pipeline, and
`workflow.run(requests)` creates the Ray dataset and collects the results.
Callers that already hold a Ray `Dataset` can pass it directly to
`workflow.as_processor()`. The `finally` block records elapsed worklist time and
shuts Ray down even if inference fails.

## Understand the Results

The final block calculates whole-worklist throughput and builds a compact
summary from one representative prediction:

```python
row = sorted(outputs, key=lambda output: output["__record_id"])[0]
scores = json.loads(row["scores"])
throughput = len(outputs) * 3600 / elapsed
summary = {
    "visible_gpus": replicas,
    "ray_gpus": resources.get("GPU", 0),
    "completed_structures": f"{len(outputs)}/{len(requests)}",
    "worklist_wall_s": round(elapsed, 2),
    "structures_per_hour": round(throughput, 2),
    "structures_per_gpu_hour": round(throughput / replicas, 2),
    "example": {
        "record_id": row["__record_id"],
        "output_path": row["output_path"],
        "ptm": scores["ptm"],
        "mean_plddt": round(sum(scores["plddt"]) / len(scores["plddt"]), 2),
        "pae_shape": [len(scores["pae"]), len(scores["pae"][0])],
    },
}
print(json.dumps(summary, indent=2))
```

The summary reports:

- `completed_structures` — the number of successful outputs compared with the
  number of submitted requests.
- `worklist_wall_s` — the elapsed time for materializing the complete worklist.
- `structures_per_hour` — worklist throughput across all visible GPUs.
- `structures_per_gpu_hour` — aggregate throughput divided by the number of
  replicas.
- `example` — the output path and confidence metrics from the first result,
  without printing the complete pLDDT and PAE arrays.

Refer to [Outputs][outputs] for the complete output-row schema.

[outputs]: ref/api.md#outputs

## Run the Example

From the repository root, run the maintained example:

```bash
python examples/quickstart/boltz2_ray.py
```

If you copied the example into a standalone file, run that file instead:

```bash
python quickstart_ray.py
```

## Example Output

The output path starts under the directory where you launch the script. Timing
and scores can vary across GPUs, systems, and releases.

### One NVIDIA H100 80 GB HBM3

This captured run used one 700 W H100:

```json
{
  "visible_gpus": 1,
  "ray_gpus": 1.0,
  "completed_structures": "1/1",
  "worklist_wall_s": 24.95,
  "structures_per_hour": 144.31,
  "structures_per_gpu_hour": 144.31,
  "example": {
    "record_id": "1UBQ-1",
    "output_path": "/bioir/output/ray-1gpu/1UBQ-1.cif",
    "ptm": 0.9149,
    "mean_plddt": 0.93,
    "pae_shape": [
      76,
      76
    ]
  }
}
```

### Eight NVIDIA H200 NVL GPUs

This captured run used eight 600 W H200 NVL GPUs:

```json
{
  "visible_gpus": 8,
  "ray_gpus": 8.0,
  "completed_structures": "8/8",
  "worklist_wall_s": 54.25,
  "structures_per_hour": 530.91,
  "structures_per_gpu_hour": 66.36,
  "example": {
    "record_id": "1UBQ-1",
    "output_path": "/bioir/output/ray-8gpu/1UBQ-1.cif",
    "ptm": 0.9149,
    "mean_plddt": 0.93,
    "pae_shape": [
      76,
      76
    ]
  }
}
```

Treat these values as successful-run examples, not benchmarks. Each run uses
only one short request per GPU and includes pipeline and model setup in the
worklist time. The stable result is that `completed_structures` matches the
request count and every reported output path contains a non-empty CIF file.

## Optimize Ray Workflows

Beyond single-request scaling, BioIR combines fused CPU preparation,
compact GPU wire transport, VRAM-budgeted `B > 1` batching, and bounded
CUDA-graph pools to maximize throughput on Ray.

### Reuse GPU replicas across worklists

Keep one workflow open for worklists that use the same model and settings.
The first nonempty run starts the fixed GPU replicas. Later runs reuse
their weights and compiled kernels. The context manager closes the engines
and releases their GPU reservations on exit. A workflow built outside a
`with` block owns those resources until you call `workflow.close()`.

```python
with build_workflow(config) as workflow:
    for requests in worklists:
        results = workflow.run(requests)
        consume(results)
```

Each run still builds its own Ray Data pipeline for CPU preparation and
writing. A range such as `EngineStageConfig(compute=(1, 4))` lets Ray Data
resize and release the GPU pool per dataset. Use that option when sharing
GPUs with other workloads between calls.

### Automatic Ray Pipeline Optimizations

When `ExecutionSpec(backend="ray")` builds a folding workflow, BioIR activates
four runtime optimizations automatically:

- **Fused CPU preparation (`FusedPrepStage`)**: combines `ParserStage`,
  `TokenizerStage`, and `FeatureGeneratorStage` into a single Ray actor pool
  whenever all three stages share resource settings. Fusion eliminates two
  Plasma serialization round-trips per request and keeps parsed alignments in
  process. Set `BIOIR_FUSE_RAY_PREP=0` to run the three stages separately.
- **Vectorized A3M parsing**: parses ASCII alignments directly with NumPy and
  falls back to Biopython only for non-ASCII or non-standard headers.
- **Compact GPU wire transport**: replaces large dense CPU tensors with compact
  index and boolean representations expanded on device. Boltz-2 transfers
  compact index arrays and boolean `msa_paired` / `msa_mask` tensors
  (`BIOIR_BOLTZ2_GPU_COMPACT=0` disables this). OpenFold2 transports raw MSA
  arrays and builds each recycle lazily on device (`BIOIR_OF2_GPU_RECYCLE=0`
  disables this). OpenFold3 builds template features directly on the GPU.
- **Shared CUDA-graph pools**: when offline batching is enabled,
  `GraphCacheCoordinator` shares one `SharedGraphPool` across model regions and
  bounds each repeated region to two cached graphs, preventing unbounded VRAM
  growth across heterogeneous sequence lengths.

### Enable Offline Batching on Ray

Attach `OfflineBatchConfig` to `ExecutionSpec.batching` (or pass
`batching=True` for defaults) to pack compatible requests into `B > 1` GPU
forwards within a VRAM ceiling. Under Ray, `build_workflow` applies
`window_size` only to `ProgramStage`; `FusedPrepStage` and `WriterStage` keep
`ExecutionSpec.batch_size` so CPU preparation and structure writing stay
parallel across every CPU actor.

```python
from pathlib import Path

from bionemo_ir.experimental.workflows import (
    ExecutionSpec,
    OfflineBatchConfig,
    WorkflowConfig,
    build_workflow,
)
from bionemo_ir.experimental.workflows.tasks.folding import FoldingEngineSpec, FoldingStagesSpec
from bionemo_ir.experimental.workflows.tasks.folding.stages.configs import (
    EngineStageConfig,
    WriterStageConfig,
)

config = WorkflowConfig(
    engine=FoldingEngineSpec(
        model_source="boltz-2",
        runtime_args={"recycling_steps": 3, "num_sampling_steps": 200, "diffusion_samples": 1},
    ),
    stages=FoldingStagesSpec(
        engine=EngineStageConfig(compute=1),
        writer=WriterStageConfig(output_path=str(Path.cwd() / "output/cifs"), format="cif"),
    ),
    execution=ExecutionSpec(
        backend="ray",
        concurrency=(8, 8),
        batch_size=1,
        max_concurrent_batches=1,
        should_continue_on_error=True,
        batching=OfflineBatchConfig(
            max_batch_size=8,
            window_size=64,
            vram_budget_fraction=0.85,
            reserve_vram_gb=2.0,
            max_padding_overhead=0.25,
            sort_by_length=True,
            dynamic_chunking=True,
            oom_recovery=True,
        ),
    ),
)
```

Key configuration settings:

- `concurrency=(N, N)`: pin the CPU actor pool size for `FusedPrepStage` and
  `WriterStage` so Ray starts all preparation workers immediately instead of
  scaling up from one actor.
- `batch_size=1`: keep CPU prep and writer tasks fine-grained so one slow
  target cannot block shorter targets on the same CPU actor.
- `window_size`: number of featurized rows `ProgramStage` inspects together
  when forming batches. Choose a window large enough to expose same-bucket
  neighbors (typically `32`–`64`).
- `max_batch_size` and `max_padding_overhead`: bound the batch size and the
  maximum quadratic $N^2$ token padding waste tolerated when packing unequal
  lengths.
- `sort_by_length=True`: sorts requests by estimated sequence length before
  featurization so adjacent batches share bucket shapes and reuse CUDA graphs.
- `vram_budget_fraction` / `vram_budget_gb` and `reserve_vram_gb`: control VRAM
  admission. When a large complex approaches the ceiling, `dynamic_chunking`
  applies pair-row chunking and `oom_recovery` retries through eager fallback,
  batch splitting, and chunk step-down without altering scientific settings.
- `msa_buckets`: snaps Boltz-2 MSA depths to coarse anchors
  (`(128, 512, 1024, 2048)` by default) to reduce CUDA-graph recaptures.

### Per-Model Batching Guidance

Each registered folding adapter defines its own compatibility rules and
beneficial `B > 1` token caps through the `BatchAdapter` contract. All four
adapters separate shallow MSAs ($\le 512$ rows) from deep MSAs ($> 512$ rows)
so short or single-sequence inputs are never padded up to deep MSA depths
inside a batch.

- **Boltz-2**: batches up to `B = 8` for `num_tokens <= 512` and runs `B = 1`
  above `512` tokens to avoid cubic triangle-multiplication padding overhead.
- **Protenix-v2**: batches up to `B = 8` for `num_tokens <= 256` (and up to
  `B = 4` for `num_tokens <= 450` when `diffusion_samples <= 2`), sharing
  diffusion conditioning across the batch while running `B = 1` for larger
  multi-sample complexes.
- **OpenFold3**: batches up to `B = 8` for `num_tokens <= 256` and up to
  `B = 4` (`diffusion_samples <= 2`) or `B = 2` (`diffusion_samples > 2`) for
  `num_tokens <= 512`, keeping exact per-batch atom counts.
- **RFProteína (design)**: packs compatible design requests up to `B = 16` for
  `num_tokens <= 384` (aligning heterogeneous lengths to multiples of 16 while
  keeping exact lengths for equal-length replicates) and overlaps sub-batch CPU
  preparation, batched GPU rollouts, and deferred CPU structure restoration
  across Ray writer actors. Setting `window_size=16` and `max_batch_size=16` on
  a 32-design worklist overlaps sub-batch preparation and CIF writing with GPU
  sampling; `BeamSearch` with `rng_mode="keyed"` batches all checkpoint branches
  into one GPU rollout.
- **OpenFold2**: compacts zero extra-MSA rows, skips empty multimer MSA
  branches, caches pass-0 monomer templates across recycles, and batches up to
  `B = 8` for `num_tokens <= 256` and `B = 4` (`<= 512` MSA rows) or `B = 2`
  for `num_tokens <= 384`.

### Large Campaigns and Checkpointing

For large offline worklists, call `workflow.run_campaign(...)` instead of
`workflow.run(...)`. It processes requests in bounded-RAM chunks, records
completed and failed IDs in a JSONL journal when `checkpoint_dir` is set, and
resumes without re-running completed inputs.

```python
with build_workflow(config) as workflow:
    summary = workflow.run_campaign(
        requests,
        checkpoint_dir="output/checkpoint",
        resume=True,
        chunk_size=64,
    )
print(summary.completed, summary.structures_per_hour, summary.failed)
```

For single-GPU local runs without Ray, use
`ExecutionSpec(backend="pipelined", prefetch_workers=4, pin_memory=True, batching=...)`
to overlap multi-process CPU preparation and pinned host-to-device transfers
with the same `OfflineBatchConfig` engine.

## Next Steps

- Configure stage resources and larger worklists in
  [Ray Multi-GPU Replicas][ray-replicas].
- Review controlled performance measurements in [Benchmarks][benchmarks].
- Check supported accelerators in the [Support Matrix][support-matrix].

[benchmarks]: ref/benchmark.md
[support-matrix]: ref/support-matrix.md
