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
  best confidence. It needs a model that takes a sampling seed (Boltz-1, Boltz-2, OpenDDE, OpenFold-3,
  Protenix); AlphaFold-2 and OpenFold-2 are deterministic and refuse it.

Optional data collectors populate missing protein MSAs (ColabFold or NVIDIA MSA Search NIM) and
templates (ColabFold + RCSB) before parsing. Pass ``--drop-msas`` or ``--drop-templates`` to ignore
pre-bundled files on sample JSONs and fetch them fresh.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path
from typing import Any

from bionemo_ir.data.schemas import InputRequest, MSARecord, Polymer, Template
from bionemo_ir.experimental.workflows import (
    BestOfNSpec,
    CandidateSet,
    ColabFoldMsaSourceSpec,
    ColabFoldTemplateSourceSpec,
    CollectorSpecBase,
    CollectorStageConfig,
    ExecutionSpec,
    MsaCollectorSpec,
    SinglePassSpec,
    TemplateCollectorSpec,
    WorkflowConfig,
    build_workflow,
    msa_source_kinds,
    stage_seconds,
    template_source_kinds,
)
from bionemo_ir.experimental.workflows.tasks.folding import FoldingEngineSpec, FoldingStagesSpec
from bionemo_ir.experimental.workflows.tasks.folding.stages.configs import (
    FeatureGeneratorStageConfig,
    WriterStageConfig,
)
from bionemo_ir.registry import ModelRegistry

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"
DIFFUSION_MODELS = {"boltz-1", "boltz-2", "opendde", "openfold3", "protenix-v2"}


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


def load_requests(
    path: Path,
    *,
    drop_msas: bool = False,
    drop_templates: bool = False,
) -> list[InputRequest]:
    """Load one sample file in the declarative JSON format of ``examples/data/samples``.

    Args:
        path: Path to a JSON sample file.
        drop_msas: Omit ``msas`` and ``paired_msas`` from loaded polymers so an MSA collector
            fetches them fresh.
        drop_templates: Omit ``templates`` from loaded polymers so a template collector fetches
            them fresh.
    """
    raw = json.loads(path.read_text())
    requests = []
    for entry in raw if isinstance(raw, list) else [raw]:
        polymers = [
            Polymer(
                polymer_type=polymer.get("polymer_type", "protein"),
                chain_id=polymer.get("chain_id"),
                sequence=polymer["sequence"],
                msas=[] if drop_msas else _msas(polymer.get("msas"), path.parent),
                paired_msas=[] if drop_msas else _msas(polymer.get("paired_msas"), path.parent),
                templates=[] if drop_templates else _templates(polymer.get("templates"), path.parent),
            )
            for polymer in entry.get("polymers", [])
        ]
        requests.append(
            InputRequest(
                input_id=entry["input_id"],
                polymers=polymers,
                distance_constraint=entry.get("distance_constraint"),
            )
        )
    return requests


def _build_collectors(args: argparse.Namespace) -> tuple[CollectorSpecBase, ...]:
    if args.colabfold_url is not None and args.msa_collector != "colabfold" and args.template_collector != "colabfold":
        raise SystemExit("--colabfold-url requires --msa-collector colabfold or --template-collector colabfold")
    if args.max_template_date is not None and args.template_collector == "none":
        raise SystemExit("--max-template-date requires --template-collector")

    collectors: list[CollectorSpecBase] = []
    if args.msa_collector != "none":
        msa_source: str | ColabFoldMsaSourceSpec
        if args.msa_collector == "colabfold" and args.colabfold_url is not None:
            msa_source = ColabFoldMsaSourceSpec(url=args.colabfold_url)
        else:
            msa_source = args.msa_collector
        collectors.append(
            MsaCollectorSpec(
                source=msa_source,
                paired=not args.no_paired_msa,
                on_error=args.msa_on_error,
            )
        )
    if args.template_collector != "none":
        template_source: str | ColabFoldTemplateSourceSpec
        if args.template_collector == "colabfold" and args.colabfold_url is not None:
            template_source = ColabFoldTemplateSourceSpec(url=args.colabfold_url)
        else:
            template_source = args.template_collector
        collectors.append(
            TemplateCollectorSpec(
                source=template_source,
                max_templates=args.max_templates,
                max_template_date=args.max_template_date,
            )
        )
    return tuple(collectors)


def _protein_polymers(request: InputRequest) -> list[Polymer]:
    return [
        polymer
        for polymer in request.get("polymers") or []
        if (polymer.get("polymer_type") or "protein") == "protein" and polymer.get("sequence")
    ]


def _has_missing_msa(requests: list[InputRequest], *, paired: bool) -> bool:
    for request in requests:
        proteins = _protein_polymers(request)
        if any(not polymer.get("msas") for polymer in proteins):
            return True
        if paired and not any(polymer.get("paired_msas") for polymer in proteins):
            if len({polymer["sequence"] for polymer in proteins}) >= 2:
                return True
    return False


def _validate_distance_constraints(requests: list[InputRequest], model_source: str) -> None:
    """Reject requests carrying ``distance_constraint`` when ``model_source`` is not ``opendde``."""
    if model_source == "opendde":
        return
    unsupported = [str(req.get("input_id")) for req in requests if req.get("distance_constraint") is not None]
    if unsupported:
        raise ValueError(
            f"distance_constraint is only supported with --model-source opendde, not {model_source!r} "
            f"(requests: {', '.join(unsupported)})"
        )


def _has_missing_templates(requests: list[InputRequest]) -> bool:
    return any(not polymer.get("templates") for request in requests for polymer in _protein_polymers(request))


def _summary(result: CandidateSet) -> str:
    if result.error is not None:
        return f"{result.task_id}: failed: {result.error}"
    if not result.candidates:
        return f"{result.task_id}: no structure was kept"
    collect_suffix = ""
    timing = result.info.get("timing")
    if isinstance(timing, dict) and "CollectorStageUDF" in (timing.get("stage_timing_s") or {}):
        collect_suffix = f" [collected in {stage_seconds(timing, 'CollectorStageUDF'):.2f}s]"
    lines = []
    for candidate in result.candidates:  # best first; a lone candidate has the request's id
        scores = ", ".join(f"{name} {value:.3f}" for name, value in sorted(candidate.metrics.items()))
        lines.append(f"{candidate.candidate_id}: {candidate.payload['output_path']} ({scores}){collect_suffix}")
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
    parser.add_argument(
        "--msa-collector",
        choices=("none", *msa_source_kinds()),
        default="none",
        help="built-in MSA collector source for protein chains missing MSAs (e.g. colabfold, msa_nim)",
    )
    parser.add_argument(
        "--template-collector",
        choices=("none", *template_source_kinds()),
        default="none",
        help="built-in template collector source for protein chains missing templates (shares ColabFold /ticket/msa)",
    )
    parser.add_argument(
        "--colabfold-url",
        type=str,
        default=None,
        help="override the ColabFold MMseqs2 server URL (defaults to https://api.colabfold.com)",
    )
    parser.add_argument(
        "--no-paired-msa",
        action="store_true",
        help="disable paired MSA collection for multi-chain protein complexes",
    )
    parser.add_argument(
        "--msa-on-error",
        choices=("fail", "query_only"),
        default="fail",
        help="MSA collector policy on transient search errors",
    )
    parser.add_argument(
        "--max-templates",
        type=int,
        default=4,
        help="maximum templates attached per protein chain when --template-collector is enabled",
    )
    parser.add_argument(
        "--max-template-date",
        type=datetime.date.fromisoformat,
        default=None,
        help="drop collected templates released after this YYYY-MM-DD date",
    )
    parser.add_argument(
        "--collector-cache-dir",
        type=Path,
        default=None,
        help="directory for the collector on-disk cache (disabled when unset)",
    )
    parser.add_argument(
        "--collector-concurrency",
        type=int,
        default=8,
        help="maximum remote collector jobs in flight per worker",
    )
    parser.add_argument(
        "--drop-msas",
        action="store_true",
        help="ignore msas and paired_msas in --input JSON files so --msa-collector fetches them fresh",
    )
    parser.add_argument(
        "--drop-templates",
        action="store_true",
        help="ignore templates in --input JSON files so --template-collector fetches them fresh",
    )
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

    collectors = _build_collectors(args)
    collector_stage: bool | CollectorStageConfig = True
    if collectors:
        collector_stage = CollectorStageConfig(
            cache_dir=str(args.collector_cache_dir) if args.collector_cache_dir is not None else None,
            max_concurrency=args.collector_concurrency,
        )

    config = WorkflowConfig(
        engine=FoldingEngineSpec(
            model_source=args.model_source, runtime_args=runtime_args, all_samples=args.all_samples
        ),
        collectors=collectors,
        program=program,
        stages=FoldingStagesSpec(
            collector=collector_stage,
            feature_generator=FeatureGeneratorStageConfig(init_context={"random_seed": args.seed}),
            writer=WriterStageConfig(output_path=str(args.output_dir), format="cif"),
        ),
        execution=ExecutionSpec(backend=args.backend, should_continue_on_error=args.keep_going),
    )

    # Step 2: build it once and run every request. build_workflow refuses a program the model cannot
    # serve, such as best_of_n on AlphaFold-2, before any weights load.
    requests = [
        request
        for path in args.input
        for request in load_requests(path, drop_msas=args.drop_msas, drop_templates=args.drop_templates)
    ]
    input_ids = [request.get("input_id") for request in requests]
    if len(set(input_ids)) != len(input_ids):
        raise ValueError("Input files contain duplicate input_id values")
    _validate_distance_constraints(requests, args.model_source)
    if (
        args.msa_collector != "none"
        and not args.drop_msas
        and not _has_missing_msa(requests, paired=not args.no_paired_msa)
    ):
        print(
            f"Note: all input protein chains already provide MSAs; pass --drop-msas to fetch via "
            f"{args.msa_collector!r}.",
            file=sys.stderr,
        )
    if args.template_collector != "none" and not args.drop_templates and not _has_missing_templates(requests):
        print(
            f"Note: all input protein chains already provide templates; pass --drop-templates to fetch via "
            f"{args.template_collector!r}.",
            file=sys.stderr,
        )
    with build_workflow(config) as workflow:
        results = workflow.run(requests)

    # Step 3: one candidate set per request, holding each written structure and its scores.
    for result in results:
        print(_summary(result))


if __name__ == "__main__":
    main()
