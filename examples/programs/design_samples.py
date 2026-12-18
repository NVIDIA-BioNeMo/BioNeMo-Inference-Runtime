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
"""Design protein structures with a workflow program, end to end.

Builds a design workflow with :func:`~bionemo_ir.experimental.workflows.build_workflow` over
:class:`~bionemo_ir.experimental.workflows.tasks.design.DesignAdapter` and runs unconditional
(``--length`` or segment mmCIF), conditioned/partial, or fixed-backbone inverse-folding
(``--inverse-folding`` with ``--input``) design under one of five programs:

- ``single_pass``: one full trajectory from reference noise (or resampled backbone forward marginals
  under ``--inverse-folding``).
- ``partial``: encode an input structure, corrupt to the step matching ``--partial-fraction``, and
  integrate the tail of the plan.
- ``best_of_n``: sample ``N`` trajectories per request and keep the candidate maximizing ``--metric``.
- ``beam_search``: branch and prune trajectories at ``--checkpoints`` using the built-in ``design``
  :class:`~bionemo_ir.experimental.workflows.MetricsProvider` and an optional structure-folding
  ``WorkflowOracle`` (e.g. ``boltz-2``, ``openfold3``, or ``opendde``). Supports partial-diffusion starts
  (``--partial-fraction``) and saving/resuming intermediate beam states (``--save-states-dir``,
  ``--resume-from``).
- ``population_search``: batched top-K beam search over the rows of one state at ``--checkpoints``.

All search programs also score :func:`hydrophobic_fraction`, a user-defined metric that shows how to
plug in your own: optimize it with ``--metric custom.hydrophobic_fraction``.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from bionemo_ir.data.schemas import DesignRequest, MetricsRequest
from bionemo_ir.experimental.workflows import (
    BeamCheckpointSpec,
    BeamSearchSpec,
    BestOfNSpec,
    CallableMetricsProvider,
    Candidate,
    CandidateSet,
    ExecutionSpec,
    MetricsScorerSpec,
    OracleScorerSpec,
    PartialSpec,
    PopulationSearchSpec,
    RewardTerm,
    SinglePassSpec,
    TopKSpec,
    WorkflowConfig,
    build_workflow,
)
from bionemo_ir.experimental.workflows.tasks.design import (
    DesignEngineSpec,
    DesignStagesSpec,
    DesignWriterStageConfig,
    design_refolding_metrics,
    partial_t_for_fraction,
)
from bionemo_ir.experimental.workflows.tasks.folding import (
    FoldingEngineSpec,
    WorkflowOracle,
    complex_request,
    protein_request,
)
from bionemo_ir.registry import GenerativeRegistry

HYDROPHOBIC_RESIDUES = frozenset("AVILMFW")


def hydrophobic_fraction(request: MetricsRequest) -> dict[str, float]:
    """Return the fraction of hydrophobic residues in the designed sequence.

    A custom metric is a function from one :class:`~bionemo_ir.data.schemas.MetricsRequest`, which
    carries the candidate's ``structure``, ``reference``, ``sequence`` and ``coords_ca``, to a mapping
    of finite scalars. Returning ``{}`` leaves a candidate unscored, so selectors rank it last.
    """
    sequence = request.sequence
    if not sequence:
        return {}
    return {"hydrophobic_fraction": sum(res in HYDROPHOBIC_RESIDUES for res in sequence) / len(sequence)}


def _build_requests(args: argparse.Namespace) -> list[DesignRequest]:
    if args.input:
        requests: list[DesignRequest] = []
        for path in args.input:
            stem = path.name
            for suffix in (".cif.zst", ".cif.gz", ".cif"):
                if stem.endswith(suffix):
                    stem = stem[: -len(suffix)]
                    break
            requests.append(DesignRequest(input_id=stem, structure_path=str(path)))
        ids = [req.input_id for req in requests]
        if len(set(ids)) != len(ids):
            raise ValueError("Input files produce duplicate input_id values")
        return requests

    length = 100 if args.length is None else args.length
    return [DesignRequest(input_id=f"unconditional_{length}", length=length)]


def _build_program_spec(args: argparse.Namespace) -> Any:
    if args.program == "single_pass":
        return SinglePassSpec()
    if args.program == "partial":
        fraction = 0.5 if args.partial_fraction is None else args.partial_fraction
        return PartialSpec(t=partial_t_for_fraction(args.nsteps, fraction))

    metric = args.metric if "." in args.metric else f"design.{args.metric}"
    if args.program == "best_of_n":
        return BestOfNSpec(n=args.n, keep=1, metric=metric)

    steps = sorted(args.checkpoints)
    if args.program == "population_search":
        return PopulationSearchSpec(
            selector=TopKSpec(),
            metric=metric,
            steps=tuple(steps),
            rows=args.beam_width,
            n_branch=args.n_branch,
            lookahead="clean" if args.no_lookahead else "rollout",
            keep_lookahead=args.save_rollouts,
        )

    has_oracle = args.oracle != "none"
    checkpoint_map: dict[int, BeamCheckpointSpec] = {}
    for step in steps:
        is_final_step = step == args.nsteps
        clean_pred = args.no_lookahead and not is_final_step
        if has_oracle and not clean_pred and (not args.final_oracle_only or is_final_step):
            scorers = ("design", "custom", "oracle")
            cp_metric = args.oracle_metric if "." in args.oracle_metric else f"oracle.{args.oracle_metric}"
            cp_weight = args.oracle_reward_weight
        else:
            scorers = ("design", "custom")
            cp_metric = metric
            cp_weight = args.reward_weight
        checkpoint_map[step] = BeamCheckpointSpec(
            scorer_names=scorers,
            rewards={cp_metric: RewardTerm(weight=cp_weight)},
            lookahead=not clean_pred,
        )

    partial_t = None if args.partial_fraction is None else partial_t_for_fraction(args.nsteps, args.partial_fraction)
    return BeamSearchSpec(
        checkpoints=checkpoint_map,
        beam_width=args.beam_width,
        n_branch=args.n_branch,
        save_rollouts=args.save_rollouts,
        partial_t=partial_t,
        save_states_dir=None if args.save_states_dir is None else str(args.save_states_dir),
        resume_from=None if args.resume_from is None else str(args.resume_from),
    )


def _format_candidate(candidate: Candidate) -> str:
    payload = candidate.payload
    metrics = candidate.metrics
    parts = [
        f"len={int(metrics['ca_count'])}" if "ca_count" in metrics else None,
        f"rg={metrics['ca_rg']:.2f}A" if "ca_rg" in metrics else None,
        f"ca_bond={metrics['ca_bond_length_mean']:.3f}A" if "ca_bond_length_mean" in metrics else None,
        f"helix={metrics['helix_fraction']:.2f}" if "helix_fraction" in metrics else None,
        f"clash={metrics['frac_atoms_clashing_1p5A']:.3f}" if "frac_atoms_clashing_1p5A" in metrics else None,
        f"contacts={int(metrics['interchain_contact_count'])}" if "interchain_contact_count" in metrics else None,
        f"hbonds={int(metrics['interchain_hbond_count'])}" if "interchain_hbond_count" in metrics else None,
        f"hydrophobic_pairs={int(metrics['interchain_hydrophobic_count'])}"
        if "interchain_hydrophobic_count" in metrics
        else None,
        f"motif_bb={metrics['motif_backbone_rmsd']:.3f}A" if "motif_backbone_rmsd" in metrics else None,
        f"seq_id={metrics['sequence_identity_to_input']:.2f}" if "sequence_identity_to_input" in metrics else None,
        f"ca_rmsd_in={metrics['ca_rmsd_to_input']:.3f}A" if "ca_rmsd_to_input" in metrics else None,
        f"hydrophobic={metrics['custom.hydrophobic_fraction']:.2f}"
        if "custom.hydrophobic_fraction" in metrics
        else None,
        f"reward={metrics['search.reward']:.4f}" if "search.reward" in metrics else None,
        f"oracle_plddt={metrics['oracle.plddt_0_100']:.1f}" if "oracle.plddt_0_100" in metrics else None,
        f"oracle_ptm={metrics['oracle.ptm']:.3f}" if "oracle.ptm" in metrics else None,
        f"oracle_iptm={metrics['oracle.iptm']:.3f}" if "oracle.iptm" in metrics else None,
        f"oracle_ipae={metrics['oracle.ipae']:.2f}A" if "oracle.ipae" in metrics else None,
        f"oracle_sc={metrics['oracle.shape_comp_global_pred']:.3f}"
        if "oracle.shape_comp_global_pred" in metrics
        else None,
        f"sc_bb_rmsd={metrics['oracle.sc_backbone_rmsd']:.3f}A" if "oracle.sc_backbone_rmsd" in metrics else None,
        f"sc_ca_rmsd={metrics['oracle.sc_ca_rmsd']:.3f}A" if "oracle.sc_ca_rmsd" in metrics else None,
        f"sc_binder_bb={metrics['oracle.sc_binder_backbone_rmsd']:.3f}A"
        if "oracle.sc_binder_backbone_rmsd" in metrics
        else None,
        f"sc_tgt_binder_bb={metrics['oracle.sc_target_aligned_binder_backbone_rmsd']:.3f}A"
        if "oracle.sc_target_aligned_binder_backbone_rmsd" in metrics
        else None,
        f"sc_motif_bb={metrics['oracle.sc_motif_backbone_rmsd']:.3f}A"
        if "oracle.sc_motif_backbone_rmsd" in metrics
        else None,
    ]
    summary = ", ".join(p for p in parts if p is not None)
    path = payload.get("designed_structure_path") or "<in-memory>"
    seq = payload.get("sequence", "")
    seq_preview = f"{seq[:24]}..." if len(seq) > 24 else seq
    return f"{candidate.candidate_id}: {path} ({summary}; seq={seq_preview})"


def _summary(result: CandidateSet) -> str:
    if result.error is not None:
        return f"{result.task_id}: failed: {result.error}"
    if not result.candidates:
        return f"{result.task_id}: no structure was kept (considered={result.considered})"
    lines = [_format_candidate(candidate) for candidate in result.candidates]
    if len(lines) == 1:
        return f"{result.task_id}: {lines[0].split(': ', 1)[1]}"
    return f"{result.task_id} ({len(lines)} kept, {result.considered} considered):\n  " + "\n  ".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run protein design programs with build_workflow.")
    parser.add_argument(
        "--model-source",
        choices=GenerativeRegistry.get_models(),
        default="rfproteina",
        help="registered generative design model",
    )
    parser.add_argument(
        "--bundle",
        type=str,
        default=None,
        help="exported model bundle directory or Hugging Face repo (defaults to RFPROTEINA_BUNDLE when set)",
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="flow checkpoint path (when not using --bundle)")
    parser.add_argument(
        "--autoencoder-checkpoint",
        type=Path,
        default=None,
        help="autoencoder checkpoint path (when not using --bundle)",
    )
    parser.add_argument(
        "--input", type=Path, nargs="+", default=None, help="annotated mmCIF files (.cif/.cif.gz/.cif.zst)"
    )
    parser.add_argument(
        "--length", type=int, default=None, help="unconditional residue count (default 100 without --input)"
    )
    parser.add_argument(
        "--program",
        choices=("single_pass", "partial", "best_of_n", "beam_search", "population_search"),
        default="single_pass",
    )
    parser.add_argument(
        "--inverse-folding",
        action="store_true",
        help="keep the input backbone fixed via resampled forward marginals while designing sequence and sidechains",
    )
    parser.add_argument(
        "--partial-fraction",
        type=float,
        default=None,
        help="partial / beam_search: fraction of steps remaining (default 0.5 for partial, disabled for beam_search)",
    )
    parser.add_argument("--n", type=int, default=4, help="best_of_n: candidate rollouts per request")
    parser.add_argument(
        "--checkpoints",
        type=int,
        nargs="+",
        default=[30],
        help="beam_search / population_search: pruning step checkpoints",
    )
    parser.add_argument(
        "--beam-width",
        type=int,
        default=1,
        help="beam_search / population_search: survivors kept per checkpoint",
    )
    parser.add_argument(
        "--n-branch",
        type=int,
        default=2,
        help="beam_search / population_search: branches per kept state",
    )
    parser.add_argument(
        "--no-lookahead",
        action="store_true",
        help="beam_search / population_search: score non-final clean predictions without rollout",
    )
    parser.add_argument(
        "--save-rollouts",
        action="store_true",
        help="beam_search / population_search: keep completed scoring rollouts too",
    )
    parser.add_argument(
        "--save-states-dir",
        type=Path,
        default=None,
        help="beam_search: save surviving beam states (.pt) after each non-final checkpoint",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="beam_search: resume from a saved checkpoint state (.pt)",
    )
    parser.add_argument(
        "--metric",
        default="helix_fraction",
        help=(
            "best_of_n / beam_search / population_search: metric to optimize "
            "(e.g. helix_fraction, ca_rg, design.motif_backbone_rmsd, custom.hydrophobic_fraction)"
        ),
    )
    parser.add_argument(
        "--reward-weight",
        type=float,
        default=1.0,
        help="beam_search: reward weight for --metric (negative minimizes)",
    )
    parser.add_argument(
        "--oracle",
        choices=("none", "boltz-2", "openfold3", "protenix-v2", "opendde", "boltz-1", "alphafold2_1"),
        default="none",
        help="optional WorkflowOracle refolding model for best_of_n / beam_search / population_search",
    )
    parser.add_argument(
        "--oracle-sampling-steps",
        type=int,
        default=20,
        help="diffusion sampling steps for the folding oracle (when applicable)",
    )
    parser.add_argument(
        "--oracle-recycling-steps",
        type=int,
        default=None,
        help="optional recycling steps override for the folding oracle (e.g. 3 for fast pruning)",
    )
    parser.add_argument(
        "--oracle-metric",
        default="sc_backbone_rmsd",
        help="oracle metric used at oracle-scored beam checkpoints (e.g. sc_backbone_rmsd, plddt_0_100)",
    )
    parser.add_argument(
        "--oracle-reward-weight",
        type=float,
        default=-1.0,
        help="reward weight for --oracle-metric (default -1.0 minimizes RMSD; use 1.0 to maximize plddt)",
    )
    parser.add_argument(
        "--final-oracle-only",
        action="store_true",
        help="beam_search: score intermediate checkpoints with design metrics and run --oracle on final checkpoint",
    )
    parser.add_argument(
        "--nsteps",
        type=int,
        default=60,
        help="sampling steps per full trajectory; --recycle must name a preset covering exactly this many steps",
    )
    parser.add_argument(
        "--recycle", type=str, default="medium/front_loaded", help="recycle preset name (the presets cover 60 steps)"
    )
    parser.add_argument("--rng-mode", choices=("keyed", "compat"), default="keyed")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--device", choices=("cuda", "cpu"), default=None)
    parser.add_argument("--no-cuda-graphs", action="store_true")
    parser.add_argument("--backend", choices=("pipelined", "inline", "ray"), default="pipelined")
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    parser.add_argument("--format", choices=("cif", "cif.zst", "cif.gz"), default="cif")
    parser.add_argument("--keep-going", action="store_true", help="report failed requests and continue")
    args = parser.parse_args()

    if args.input and args.length is not None:
        raise SystemExit("Pass either --input or --length, not both")
    uses_raw_checkpoints = args.checkpoint is not None or args.autoencoder_checkpoint is not None
    if args.bundle is not None and uses_raw_checkpoints:
        raise SystemExit("Pass either --bundle or --checkpoint/--autoencoder-checkpoint, not both")
    if args.inverse_folding and not args.input:
        raise SystemExit("--inverse-folding requires --input with finite backbone coordinates")
    if args.partial_fraction is not None and args.program not in ("partial", "beam_search"):
        raise SystemExit("--partial-fraction only applies to --program partial or beam_search")
    if (args.program == "partial" or args.partial_fraction is not None) and not args.input:
        raise SystemExit("Partial diffusion requires --input")
    if (args.save_states_dir is not None or args.resume_from is not None) and args.program != "beam_search":
        raise SystemExit("--save-states-dir and --resume-from only apply to --program beam_search")
    if args.resume_from is not None and args.partial_fraction is not None:
        raise SystemExit("Pass either --partial-fraction or --resume-from, not both")

    engine_kwargs: dict[str, Any] = {"cuda_graphs": not args.no_cuda_graphs}
    bundle = args.bundle or (None if uses_raw_checkpoints else os.getenv("RFPROTEINA_BUNDLE"))
    if bundle is not None:
        engine_kwargs["bundle_path"] = bundle
    if args.checkpoint is not None:
        engine_kwargs["checkpoint_path"] = str(args.checkpoint)
    if args.autoencoder_checkpoint is not None:
        engine_kwargs["autoencoder_checkpoint_path"] = str(args.autoencoder_checkpoint)

    runtime_args: dict[str, Any] = {"nsteps": args.nsteps, "recycle": args.recycle}
    if args.inverse_folding:
        runtime_args["inverse_folding"] = True
    program = _build_program_spec(args)
    scorers: dict[str, Any] = {}
    if args.program in ("best_of_n", "beam_search", "population_search"):
        scorers["design"] = MetricsScorerSpec(provider="design")
        # A user-defined metric: wrap a function over one MetricsRequest as a provider. The scorer name is
        # the metric prefix, so this adds ``custom.hydrophobic_fraction`` to every candidate.
        scorers["custom"] = MetricsScorerSpec(
            provider=CallableMetricsProvider.per_request("hydrophobic_fraction", hydrophobic_fraction)
        )
        if args.oracle != "none":
            is_all_atom_oracle = args.oracle in {"boltz-1", "boltz-2", "opendde", "openfold3", "protenix-v2"}
            oracle_rt: dict[str, Any] = {}
            if is_all_atom_oracle:
                oracle_rt["num_sampling_steps"] = args.oracle_sampling_steps
                if args.oracle_recycling_steps is not None:
                    oracle_rt["recycling_steps"] = args.oracle_recycling_steps
            oracle_cfg = WorkflowConfig(
                engine=FoldingEngineSpec(
                    model_source=args.oracle,
                    runtime_args=oracle_rt,
                ),
                execution=ExecutionSpec(backend="inline", should_continue_on_error=True),
            )
            scorers["oracle"] = OracleScorerSpec(
                provider=WorkflowOracle(
                    oracle_cfg,
                    to_input=complex_request if is_all_atom_oracle else protein_request,
                ),
                score_response=design_refolding_metrics,
            )

    config = WorkflowConfig(
        adapter="design",
        engine=DesignEngineSpec(
            model_source=args.model_source,
            device=args.device,
            rng_mode=args.rng_mode,
            engine_kwargs=engine_kwargs,
            runtime_args=runtime_args,
        ),
        program=program,
        scorers=scorers,
        stages=DesignStagesSpec(
            writer=DesignWriterStageConfig(output_dir=str(args.output_dir), format=args.format),
        ),
        execution=ExecutionSpec(backend=args.backend, should_continue_on_error=args.keep_going),
    )

    requests = _build_requests(args)
    seeds = [args.seed] * len(requests)
    with build_workflow(config) as workflow:
        results = workflow.run(requests, random_seeds=seeds)

    for result in results:
        print(_summary(result))


if __name__ == "__main__":
    main()
