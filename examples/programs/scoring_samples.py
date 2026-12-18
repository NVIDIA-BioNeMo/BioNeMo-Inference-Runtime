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
"""Score biomolecular complexes or poses with a workflow program, end to end.

Builds a scoring or fold-and-score workflow with
:func:`~bionemo_ir.experimental.workflows.build_workflow` over
:class:`~bionemo_ir.experimental.workflows.tasks.scoring.ScoringAdapter` (for example
``boltz-2-affinity``) and runs one of three programs:

- ``single_pass``: score each JSON or structure input directly through ``ScoringAdapter``.
- ``best_of_n``: fold ``N`` candidates with a folding model, rank them using an
  ``EngineScorerSpec`` over the scoring model, and write the winning structure and scores.
- ``cascade``: fold each input in step 1 and score the predicted complex in step 2 inside one
  ``Cascade`` workflow.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from bionemo_ir.data.schemas import InputRequest, MSARecord, Polymer, ScoringRequest, Template
from bionemo_ir.experimental.workflows import (
    BestOfNSpec,
    CandidateSet,
    CascadeSpec,
    CascadeStepSpec,
    EngineScorerSpec,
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
from bionemo_ir.experimental.workflows.tasks.scoring import (
    ScoringEngineSpec,
    ScoringStagesSpec,
    ScoringWriterStageConfig,
)
from bionemo_ir.registry import ModelRegistry, ScoringRegistry

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"
DEFAULT_SAMPLE = SAMPLES / "rna_dna_ligand" / "T1152.json"


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _resolve(path: str | None, base_dir: Path) -> str | None:
    if path is None:
        return None
    return str(Path(path) if Path(path).is_absolute() else base_dir / path)


def _normalize_msas(value: Any, base_dir: Path) -> list[dict[str, Any]] | None:
    items = _as_list(value)
    if not items:
        return None
    out: list[dict[str, Any]] = []
    for item in items:
        raw = {"path": item} if isinstance(item, str) else item
        if not isinstance(raw, dict):
            raise ValueError(f"Unsupported MSA entry: {raw!r}")
        out.append(
            dict(
                MSARecord(
                    content=raw.get("content"),
                    path=_resolve(raw.get("path"), base_dir),
                    format=raw.get("format", "a3m"),
                )
            )
        )
    return out


def _normalize_templates(value: Any, base_dir: Path) -> list[dict[str, Any]] | None:
    items = _as_list(value)
    if not items:
        return None
    out: list[dict[str, Any]] = []
    for item in items:
        raw = {"path": item} if isinstance(item, str) else item
        if not isinstance(raw, dict):
            raise ValueError(f"Unsupported template entry: {raw!r}")
        out.append(
            dict(
                Template(
                    content=raw.get("content"),
                    path=_resolve(raw.get("path"), base_dir),
                    format=raw.get("format", "cif"),
                    chain_id=raw.get("chain_id"),
                )
            )
        )
    return out


def _load_json_entries(path: Path) -> list[tuple[dict[str, Any], Path]]:
    raw = json.loads(path.read_text())
    entries = raw if isinstance(raw, list) else [raw]
    return [(entry, path.parent) for entry in entries]


def _build_scoring_requests(args: argparse.Namespace) -> list[ScoringRequest]:
    structures = list(args.structure or [])
    if args.input:
        entries = [item for path in args.input for item in _load_json_entries(path)]
        if structures and len(structures) != len(entries):
            raise ValueError(
                f"Got {len(structures)} --structure files for {len(entries)} JSON requests; pass 0 or 1 per request"
            )
        requests: list[ScoringRequest] = []
        for idx, (entry, base_dir) in enumerate(entries):
            polymers = [
                {
                    "polymer_type": p.get("polymer_type", "protein"),
                    "chain_id": p.get("chain_id"),
                    "sequence": p["sequence"],
                    "msas": _normalize_msas(p.get("msas"), base_dir),
                    "paired_msas": _normalize_msas(p.get("paired_msas"), base_dir),
                    "templates": _normalize_templates(p.get("templates"), base_dir),
                }
                for p in entry.get("polymers", [])
            ]
            options = dict(entry.get("options") or {})
            binder = args.binder or entry.get("affinity_binder") or options.get("binder")
            if binder is not None:
                options["binder"] = binder
            struct_path = structures[idx] if structures else entry.get("structure_path")
            requests.append(
                ScoringRequest(
                    input_id=entry["input_id"],
                    polymers=polymers or None,
                    structure_path=str(struct_path) if struct_path is not None else None,
                    options=options,
                )
            )
    else:
        if not structures:
            raise SystemExit("Pass --input JSON files and/or --structure PDB/mmCIF files")
        requests = []
        for path in structures:
            stem = path.name
            for suffix in (".cif.zst", ".cif.gz", ".cif", ".pdb"):
                if stem.endswith(suffix):
                    stem = stem[: -len(suffix)]
                    break
            options = {"binder": args.binder} if args.binder is not None else {}
            requests.append(ScoringRequest(input_id=stem, structure_path=str(path), options=options))

    ids = [r.input_id for r in requests]
    if len(set(ids)) != len(ids):
        raise ValueError("Input requests contain duplicate input_id values")
    return requests


def _build_folding_requests(args: argparse.Namespace) -> list[InputRequest]:
    if not args.input:
        raise SystemExit("--program best_of_n / cascade requires --input JSON sample files")
    requests: list[InputRequest] = []
    for path in args.input:
        for entry, base_dir in _load_json_entries(path):
            polymers = [
                Polymer(
                    polymer_type=p.get("polymer_type", "protein"),
                    chain_id=p.get("chain_id"),
                    sequence=p["sequence"],
                    msas=[MSARecord(**m) for m in (_normalize_msas(p.get("msas"), base_dir) or [])] or None,
                    paired_msas=[MSARecord(**m) for m in (_normalize_msas(p.get("paired_msas"), base_dir) or [])]
                    or None,
                    templates=[Template(**t) for t in (_normalize_templates(p.get("templates"), base_dir) or [])]
                    or None,
                )
                for p in entry.get("polymers", [])
            ]
            requests.append(
                InputRequest(
                    input_id=entry["input_id"],
                    polymers=polymers,
                    distance_constraint=entry.get("distance_constraint"),
                )
            )
    ids = [req.get("input_id") for req in requests]
    if len(set(ids)) != len(ids):
        raise ValueError("Input files contain duplicate input_id values")
    return requests


def _validate_distance_constraints(requests: list[InputRequest], fold_model: str) -> None:
    """Reject folding requests carrying ``distance_constraint`` when ``fold_model`` is not ``opendde``."""
    if fold_model == "opendde":
        return
    unsupported = [str(req.get("input_id")) for req in requests if req.get("distance_constraint") is not None]
    if unsupported:
        raise ValueError(
            f"distance_constraint is only supported with --fold-model opendde, not {fold_model!r} "
            f"(requests: {', '.join(unsupported)})"
        )


def _summary(result: CandidateSet) -> str:
    if result.error is not None:
        return f"{result.task_id}: failed: {result.error}"
    if not result.candidates:
        return f"{result.task_id}: no score was produced"
    candidate = result.candidates[0]
    payload = candidate.payload
    metrics = candidate.metrics
    priority_keys = (
        "affinity_pred_value",
        "affinity_probability_binary",
        "score.affinity_pred_value",
        "score.affinity_probability_binary",
        "affinity.affinity_pred_value",
        "affinity.affinity_probability_binary",
        "ptm",
        "iptm",
        "plddt_mean",
    )
    shown: list[str] = []
    for key in priority_keys:
        if key in metrics:
            shown.append(f"{key}={metrics[key]:.4f}")
    if len(shown) == 0:
        shown = [f"{k}={v:.4f}" for k, v in sorted(metrics.items())[:6]]
    elif all(k in ("ptm", "iptm", "plddt_mean") for k in (s.split("=", 1)[0] for s in shown)):
        extras = [
            f"{k}={v:.4f}" for k, v in sorted(metrics.items()) if k not in priority_keys and k.startswith("score.")
        ][:4]
        shown = extras + shown
    artifact = payload.get("output_path") or payload.get("output_file") or "<in-memory>"
    return f"{result.task_id}: {artifact} ({', '.join(shown)})"


def main() -> None:
    parser = argparse.ArgumentParser(description="Score biomolecular complexes or poses with build_workflow.")
    parser.add_argument(
        "--model-source",
        choices=ScoringRegistry.get_models(),
        default="boltz-2-affinity",
        help="registered scoring model",
    )
    parser.add_argument(
        "--fold-model",
        choices=ModelRegistry.get_models(),
        default="boltz-2",
        help="folding model used ahead of scoring in best_of_n / cascade",
    )
    parser.add_argument(
        "--input",
        type=Path,
        nargs="+",
        default=None,
        help="sample JSON files (defaults to T1152.json when neither --input nor --structure is set)",
    )
    parser.add_argument(
        "--structure",
        type=Path,
        nargs="+",
        default=None,
        help="optional PDB or mmCIF structures supplying 3D coordinates (standalone or paired 1:1 with --input)",
    )
    parser.add_argument("--binder", type=str, default=None, help="chain id of the ligand binder to score")
    parser.add_argument(
        "--program",
        choices=("single_pass", "best_of_n", "cascade"),
        default="single_pass",
    )
    parser.add_argument("--n", type=int, default=2, help="best_of_n: folding samples ranked by the scoring model")
    parser.add_argument(
        "--metric",
        default="affinity_probability_binary",
        help="best_of_n: metric returned by the scoring model to maximize",
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=None, help="optional local checkpoint path for scoring model"
    )
    parser.add_argument("--no-crop", action="store_true", help="disable AffinityCropper pocket cropping")
    parser.add_argument("--mw-correction", action="store_true", help="enable molecular-weight affinity correction")
    parser.add_argument("--recycling-steps", type=int, default=5)
    parser.add_argument("--sampling-steps", type=int, default=50)
    parser.add_argument("--diffusion-samples", type=int, default=1)
    parser.add_argument("--fold-recycling-steps", type=int, default=3)
    parser.add_argument("--fold-sampling-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cuda", "cpu"), default=None)
    parser.add_argument("--backend", choices=("pipelined", "inline", "ray"), default="pipelined")
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    parser.add_argument("--keep-going", action="store_true", help="report failed requests and continue")
    args = parser.parse_args()

    if args.input is None and args.structure is None:
        args.input = [DEFAULT_SAMPLE]

    score_engine_kwargs: dict[str, Any] = {}
    if args.checkpoint is not None:
        score_engine_kwargs["checkpoint_path"] = str(args.checkpoint)
    if args.binder is not None:
        score_engine_kwargs["affinity_binder"] = args.binder
    if args.no_crop:
        score_engine_kwargs["crop"] = False
    if args.mw_correction:
        score_engine_kwargs["affinity_mw_correction"] = True

    score_runtime_args = {
        "recycling_steps": args.recycling_steps,
        "num_sampling_steps": args.sampling_steps,
        "diffusion_samples": args.diffusion_samples,
        "max_parallel_samples": 1,
    }

    if args.program == "single_pass":
        config = WorkflowConfig(
            adapter="scoring",
            engine=ScoringEngineSpec(
                model_source=args.model_source,
                device=args.device,
                engine_kwargs=score_engine_kwargs,
                runtime_args=score_runtime_args,
            ),
            program=SinglePassSpec(),
            stages=ScoringStagesSpec(
                writer=ScoringWriterStageConfig(output_dir=str(args.output_dir)),
            ),
            execution=ExecutionSpec(backend=args.backend, should_continue_on_error=args.keep_going),
        )
        requests: list[Any] = _build_scoring_requests(args)
        seeds = [args.seed] * len(requests)
    else:
        fold_runtime_args = {
            "recycling_steps": args.fold_recycling_steps,
            "num_sampling_steps": args.fold_sampling_steps,
            "diffusion_samples": 1,
        }
        fold_spec = FoldingEngineSpec(model_source=args.fold_model, runtime_args=fold_runtime_args)
        if args.program == "best_of_n":
            metric_key = args.metric if "." in args.metric else f"score.{args.metric}"
            config = WorkflowConfig(
                adapter="folding",
                engine=fold_spec,
                program=BestOfNSpec(n=args.n, keep=1, metric=metric_key),
                scorers={
                    "score": EngineScorerSpec(
                        kind="engine",
                        model_source=args.model_source,
                        family="scoring",
                        device=args.device,
                        engine_kwargs=score_engine_kwargs,
                        runtime_args=score_runtime_args,
                    )
                },
                stages=FoldingStagesSpec(
                    feature_generator=FeatureGeneratorStageConfig(init_context={"random_seed": args.seed}),
                    writer=WriterStageConfig(output_path=str(args.output_dir), format="cif"),
                ),
                execution=ExecutionSpec(backend=args.backend, should_continue_on_error=args.keep_going),
            )
        else:
            score_spec = ScoringEngineSpec(
                model_source=args.model_source,
                device=args.device,
                engine_kwargs=score_engine_kwargs,
                runtime_args=score_runtime_args,
            )
            config = WorkflowConfig(
                adapter="folding",
                engines={"fold": fold_spec, "score": score_spec},
                program=CascadeSpec(
                    steps=[
                        CascadeStepSpec(name="fold", program=SinglePassSpec(), engine="fold"),
                        CascadeStepSpec(name="score", program=SinglePassSpec(), engine="score"),
                    ]
                ),
                stages=FoldingStagesSpec(
                    feature_generator=FeatureGeneratorStageConfig(init_context={"random_seed": args.seed}),
                    writer=WriterStageConfig(output_path=str(args.output_dir), format="cif"),
                ),
                execution=ExecutionSpec(backend=args.backend, should_continue_on_error=args.keep_going),
            )
        requests = _build_folding_requests(args)
        _validate_distance_constraints(requests, args.fold_model)
        seeds = None

    with build_workflow(config) as workflow:
        results = workflow.run(requests, random_seeds=seeds)

    for result in results:
        print(_summary(result))


if __name__ == "__main__":
    main()
