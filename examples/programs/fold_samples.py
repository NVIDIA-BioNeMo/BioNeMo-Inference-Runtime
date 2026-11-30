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
"""Fold bundled samples with a workflow program, end to end.

Builds a folding workflow with the experimental ``build_workflow`` and runs one or more
``examples/data/samples`` JSON files through it with one of two programs:

- ``single_pass``: one forward per request with the request's own seed. The output is the same as
  ``examples/folding/run_demo.py`` writes for the same model, sample and seed.
- ``best_of_n``: N forwards per request, each with its own sampling seed, keeping the member with the
  best confidence. It needs a model that takes a sampling seed (Boltz-1, Boltz-2, OpenFold-3,
  Protenix); AlphaFold-2 and OpenFold-2 are deterministic and refuse it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from bionemo_ir.data.schemas import InputRequest, MSARecord, Polymer, Template
from bionemo_ir.experimental.workflows import (
    BestOfNSpec,
    CandidateSet,
    ExecutionSpec,
    SinglePassSpec,
    WorkflowConfig,
    build_workflow,
)
from bionemo_ir.experimental.workflows.tasks.folding import FoldingEngineSpec, FoldingStagesSpec
from bionemo_ir.experimental.workflows.tasks.folding.stages.configs import (
    FeatureGeneratorStageConfig,
    WriterStageConfig,
)
from bionemo_ir.registry import ModelRegistry

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"
DIFFUSION_MODELS = {"boltz-1", "boltz-2", "openfold3", "protenix-v2"}


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _resolve(path: str | None, base_dir: Path) -> str | None:
    if path is None:
        return None
    return str(Path(path) if Path(path).is_absolute() else base_dir / path)


def _msas(value: Any, base_dir: Path) -> list[MSARecord]:
    records = []
    for item in _as_list(value):
        item = {"path": item} if isinstance(item, str) else item
        if not isinstance(item, dict):
            raise ValueError(f"Unsupported MSA entry: {item!r}")
        records.append(
            MSARecord(
                content=item.get("content"),
                path=_resolve(item.get("path"), base_dir),
                format=item.get("format", "a3m"),
            )
        )
    return records


def _templates(value: Any, base_dir: Path) -> list[Template]:
    records = []
    for item in _as_list(value):
        item = {"path": item} if isinstance(item, str) else item
        if not isinstance(item, dict):
            raise ValueError(f"Unsupported template entry: {item!r}")
        records.append(
            Template(
                content=item.get("content"),
                path=_resolve(item.get("path"), base_dir),
                format=item.get("format", "cif"),
                chain_id=item.get("chain_id"),
            )
        )
    return records


def load_requests(path: Path) -> list[InputRequest]:
    """Load one sample file in the declarative JSON format of ``examples/data/samples``."""
    raw = json.loads(path.read_text())
    requests = []
    for entry in raw if isinstance(raw, list) else [raw]:
        polymers = [
            Polymer(
                polymer_type=polymer.get("polymer_type", "protein"),
                chain_id=polymer.get("chain_id"),
                sequence=polymer["sequence"],
                msas=_msas(polymer.get("msas"), path.parent),
                paired_msas=_msas(polymer.get("paired_msas"), path.parent),
                templates=_templates(polymer.get("templates"), path.parent),
            )
            for polymer in entry.get("polymers", [])
        ]
        requests.append(InputRequest(input_id=entry["input_id"], polymers=polymers))
    return requests


def _summary(result: CandidateSet) -> str:
    if result.error is not None:
        return f"{result.task_id}: failed: {result.error}"
    if not result.candidates:
        return f"{result.task_id}: no structure was kept"
    lines = []
    for candidate in result.candidates:  # best first; a lone candidate has the request's id
        scores = ", ".join(f"{name} {value:.3f}" for name, value in sorted(candidate.metrics.items()))
        lines.append(f"{candidate.candidate_id}: {candidate.payload['output_path']} ({scores})")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fold bundled samples with a workflow program.")
    parser.add_argument("--model-source", choices=ModelRegistry.get_models(), default="boltz-2")
    parser.add_argument(
        "--input", type=Path, nargs="+", default=[SAMPLES / "monomers" / "T1031.json"], help="sample JSON files"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    parser.add_argument("--program", choices=("single_pass", "best_of_n"), default="single_pass")
    parser.add_argument("--n", type=int, default=4, help="best_of_n: sampling seeds per request")
    parser.add_argument(
        "--metric",
        choices=("plddt_mean", "ptm", "iptm"),
        default="plddt_mean",
        help="best_of_n: confidence to maximize",
    )
    parser.add_argument(
        "--keep", type=int, default=1, help="members (best_of_n) or samples (--all-samples) to write, best first"
    )
    parser.add_argument(
        "--all-samples",
        action="store_true",
        help="single_pass: rank the diffusion samples of one forward by --metric and write the best --keep",
    )
    parser.add_argument("--backend", choices=("pipelined", "inline"), default="pipelined")
    parser.add_argument("--keep-going", action="store_true", help="report a failed request and continue")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--recycling-steps", type=int, default=3)
    parser.add_argument("--sampling-steps", type=int, default=50)
    parser.add_argument("--diffusion-samples", type=int, default=1)
    args = parser.parse_args()

    # Step 1: describe the workflow. The engine, stage and seed settings match run_demo.py.
    runtime_args = {}
    if args.model_source in DIFFUSION_MODELS:
        runtime_args = {
            "recycling_steps": args.recycling_steps,
            "num_sampling_steps": args.sampling_steps,
            "diffusion_samples": args.diffusion_samples,
        }
    if args.program == "best_of_n":
        program = BestOfNSpec(n=args.n, metric=args.metric, keep=args.keep)
    elif args.all_samples:
        program = SinglePassSpec(metric=args.metric, keep=args.keep)
    else:
        program = SinglePassSpec()
    config = WorkflowConfig(
        engine=FoldingEngineSpec(
            model_source=args.model_source, runtime_args=runtime_args, all_samples=args.all_samples
        ),
        program=program,
        stages=FoldingStagesSpec(
            feature_generator=FeatureGeneratorStageConfig(init_context={"random_seed": args.seed}),
            writer=WriterStageConfig(output_path=str(args.output_dir), format="cif"),
        ),
        execution=ExecutionSpec(backend=args.backend, should_continue_on_error=args.keep_going),
    )

    # Step 2: build it once and run every request. build_workflow refuses a program the model cannot
    # serve, such as best_of_n on AlphaFold-2, before any weights load.
    requests = [request for path in args.input for request in load_requests(path)]
    input_ids = [request.get("input_id") for request in requests]
    if len(set(input_ids)) != len(input_ids):
        raise ValueError("Input files contain duplicate input_id values")
    with build_workflow(config) as workflow:
        results = workflow.run(requests)

    # Step 3: one candidate set per request, holding each written structure and its scores.
    for result in results:
        print(_summary(result))


if __name__ == "__main__":
    main()
