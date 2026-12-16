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
"""GPU tests of Boltz-2 pocket and bond constraints and of the affinity request arguments, through ``build_workflow``.

They need the Boltz-2 weights that ``scripts/fetch_weights.sh`` stages (``BOLTZ2_CKPT``, ``BOLTZ2_AFFINITY_CKPT``,
``BOLTZ_CCD_PATH``, ``BOLTZ_MOL_DIR``) and skip without them.
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

from bionemo_ir.data.schemas import (
    BondConstraint,
    InputRequest,
    MSARecord,
    PocketConstraint,
    Polymer,
    ScoringRequest,
)
from bionemo_ir.experimental.workflows import Candidate, ExecutionSpec, WorkflowConfig, build_workflow
from bionemo_ir.experimental.workflows.tasks.folding import FoldingEngineSpec, FoldingStagesSpec
from bionemo_ir.experimental.workflows.tasks.folding.stages.configs import (
    FeatureGeneratorStageConfig,
    WriterStageConfig,
)
from bionemo_ir.experimental.workflows.tasks.scoring import ScoringEngineSpec, ScoringStagesSpec

if TYPE_CHECKING:
    from biotite.structure import AtomArray

_WEIGHT_ENV = ("BOLTZ2_CKPT", "BOLTZ_CCD_PATH", "BOLTZ_MOL_DIR")
_requires_affinity = pytest.mark.skipif(
    not os.environ.get("BOLTZ2_AFFINITY_CKPT"), reason="requires BOLTZ2_AFFINITY_CKPT"
)

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
    pytest.mark.skipif(
        any(not os.environ.get(name) for name in _WEIGHT_ENV), reason=f"requires {', '.join(_WEIGHT_ENV)}"
    ),
]

# T4 lysozyme: a small protein with a ligand cavity (L99A) and two cysteines (54, 97).
T4L = (
    "MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNCNGVITKDEAEKLFNQDVDAAVRGILRNAKLKPVYDSLDAVRRCALINMVFQ"
    "MGETGVAGFTNSLRMLQQKRWDEAAVNLAKSRWYNQTPNRAKRVITTFRTGTWDAYKNL"
)
POCKET_RESIDUES = (88, 91, 99, 111, 118)


def _metadata() -> dict[str, str]:
    return {"ccd_path": os.environ["BOLTZ_CCD_PATH"], "mol_dir": os.environ["BOLTZ_MOL_DIR"]}


def _protein() -> Polymer:
    return Polymer(chain_id="A", sequence=T4L, msas=[MSARecord(content=f">101\n{T4L}\n", format="a3m")])


def _fold_config(seed: int) -> WorkflowConfig:
    return WorkflowConfig(
        engine=FoldingEngineSpec(
            model_source="boltz-2",
            metadata=_metadata(),
            runtime_args={"recycling_steps": 3, "num_sampling_steps": 50, "diffusion_samples": 1},
        ),
        stages=FoldingStagesSpec(
            feature_generator=FeatureGeneratorStageConfig(init_context={"random_seed": seed}),
            writer=WriterStageConfig(output_path=None, format="cif"),
        ),
        execution=ExecutionSpec(backend="inline"),
    )


def _fold(request: InputRequest, seed: int = 0) -> Candidate:
    with build_workflow(_fold_config(seed)) as workflow:
        [result] = workflow.run([request], random_seeds=[seed])
    assert result.error is None, result.error
    return result.candidates[0]


def _structure(candidate: Candidate) -> AtomArray:
    import biotite.structure.io.pdbx as pdbx

    return pdbx.get_structure(pdbx.CIFFile.read(io.StringIO(candidate.payload["output_raw"])), model=1)


def test_pocket_constraint_pulls_the_ligand_into_the_cavity() -> None:
    """Check that the ligand comes within the requested distance of the pocket."""
    request = InputRequest(
        input_id="pocket",
        polymers=[_protein(), Polymer(polymer_type="ccd_ligand", chain_id="B", sequence="BNZ")],
        constraints=[
            PocketConstraint("B", [{"chain_id": "A", "residue_index": r} for r in POCKET_RESIDUES], max_distance=6.0)
        ],
    )
    structure = _structure(_fold(request))
    protein, ligand = structure[~structure.hetero], structure[structure.hetero]
    pocket = protein[np.isin(protein.res_id, POCKET_RESIDUES)]
    distance = np.linalg.norm(ligand.coord[:, None] - pocket.coord[None], axis=-1).min()
    # OSS Boltz-2 puts benzene 3.5 to 4 A from the pocket residues; a free fold has no such tie.
    assert distance < 6.0, f"ligand is {distance:.1f} A from the pocket residues"


def test_bond_constraint_joins_the_two_atoms() -> None:
    """Check that the two constrained sulfur atoms lie within bonding distance."""
    request = InputRequest(
        input_id="bond",
        polymers=[_protein(), Polymer(polymer_type="ccd_ligand", chain_id="B", sequence="BME")],
        constraints=[BondConstraint(["A", 97, "SG"], ["B", 1, "S2"])],
    )
    structure = _structure(_fold(request))
    sg = structure[(~structure.hetero) & (structure.res_id == 97) & (structure.atom_name == "SG")]
    s2 = structure[structure.hetero & (structure.atom_name == "S2")]
    distance = float(np.linalg.norm(sg.coord[0] - s2.coord[0]))
    assert distance < 2.6, f"SG-S2 is {distance:.2f} A apart; a disulfide is about 2.05 A"


def test_unresolvable_constraint_fails_the_request_with_its_name() -> None:
    """Check that the workflow reports the missing atom by name."""
    request = InputRequest(
        input_id="bad",
        polymers=[_protein(), Polymer(polymer_type="ccd_ligand", chain_id="B", sequence="BNZ")],
        constraints=[BondConstraint(["A", 97, "XX"], ["B", 1, "C1"])],
    )
    with build_workflow(_fold_config(0)) as workflow:
        [result] = workflow.run([request], random_seeds=[0])
    assert result.error is not None
    assert "XX" in str(result.error)


@_requires_affinity
def test_affinity_request_arguments_through_a_scoring_workflow() -> None:
    """Fold, then score the fold: the affinity engine takes its sampling and MW correction per request."""
    ligand = "c1ccccc1"
    cif = _fold(
        InputRequest(
            input_id="aff_fold",
            polymers=[_protein(), Polymer(polymer_type="smiles_ligand", chain_id="B", sequence=ligand)],
        ),
        seed=7,
    ).payload["output_raw"]

    config = WorkflowConfig(
        engine=ScoringEngineSpec(
            model_source="boltz-2-affinity",
            keep_extras=True,
            engine_kwargs={"checkpoint_path": os.environ["BOLTZ2_AFFINITY_CKPT"], "metadata": _metadata()},
            runtime_args={
                "recycling_steps": 1,
                "num_sampling_steps": 20,
                "diffusion_samples": 1,
                "max_parallel_samples": 1,
            },
        ),
        stages=ScoringStagesSpec(writer=False),
        execution=ExecutionSpec(backend="inline"),
    )

    def request(input_id: str) -> ScoringRequest:
        return ScoringRequest(
            input_id=input_id,
            polymers=[
                {"polymer_type": "protein", "chain_id": ["A"], "sequence": T4L},
                {"polymer_type": "smiles_ligand", "chain_id": ["B"], "sequence": ligand},
            ],
            structure_text=cif,
            options={"binder": "B"},
        )

    with build_workflow(config) as workflow:
        plain, corrected, shorter = workflow.run(
            [request("aff"), request("aff_mw"), request("aff_short")],
            random_seeds=[7, 7, 7],
            overrides=[
                None,
                {"runtime_args": {"affinity_mw_correction": True}},
                {"runtime_args": {"num_sampling_steps": 10, "diffusion_samples": 2}},
            ],
        )
    for result in (plain, corrected, shorter):
        assert result.error is None, result.error
    a, b = plain.candidates[0], corrected.candidates[0]

    # What the NIM returns: the ensemble value and probability, the two members, and the three embeddings.
    for key in (
        "affinity_pred_value",
        "affinity_probability_binary",
        "affinity_pred_value1",
        "affinity_probability_binary1",
        "affinity_pred_value2",
        "affinity_probability_binary2",
    ):
        assert np.isfinite(a.metrics[key]), key
    assert a.metrics["affinity_pred_value"] == pytest.approx(
        (a.metrics["affinity_pred_value1"] + a.metrics["affinity_pred_value2"]) / 2, abs=0.05
    )
    for key in ("affinity_embedding", "affinity_embedding1", "affinity_embedding2"):
        assert a.payload["extras"]["embeddings"][key].shape == (1, 384), key

    # The per-request MW correction is the OSS formula on the same ensemble value, with the weight OSS reads off a
    # SMILES ligand (heavy atoms only: 72.066 for benzene). The members stay uncorrected.
    mw = 72.066
    expected = 1.03525938 * a.metrics["affinity_pred_value"] - 0.59992683 * mw**0.3 + 2.83288489
    assert b.metrics["affinity_pred_value"] == pytest.approx(expected, abs=0.05)
    assert b.metrics["affinity_pred_value1"] == pytest.approx(a.metrics["affinity_pred_value1"], abs=0.05)
    assert abs(b.metrics["affinity_pred_value"] - a.metrics["affinity_pred_value"]) > 0.05

    # The request's own sampling arguments reach the model: a different sampling changes the structure the head sees.
    assert shorter.candidates[0].metrics["affinity_pred_value"] != a.metrics["affinity_pred_value"]


def test_every_diffusion_sample_is_ranked_and_written(tmp_path: Path) -> None:
    """Check that the default BioIR layout stores each ranked sample with its summary, PAE and PDE.

    Args:
        tmp_path: Temporary output directory for the folding workflow.
    """
    protein = Polymer(chain_id=["A", "B"], sequence=T4L[:60], msas=[MSARecord(content=f">q\n{T4L[:60]}\n")])
    request = InputRequest(
        input_id="dimer", polymers=[protein, Polymer(polymer_type="ccd_ligand", chain_id="C", sequence="BNZ")]
    )
    config = WorkflowConfig(
        engine=FoldingEngineSpec(
            model_source="boltz-2",
            all_samples=True,
            keep_extras=True,
            metadata=_metadata(),
            runtime_args={"recycling_steps": 1, "num_sampling_steps": 10, "diffusion_samples": 3},
        ),
        stages=FoldingStagesSpec(
            feature_generator=FeatureGeneratorStageConfig(init_context={"random_seed": 3}),
            writer=WriterStageConfig(
                output_path=str(tmp_path),
                format="cif",
                write_full_pae=True,
                write_full_pde=True,
                write_confidence_summary=True,
            ),
        ),
        execution=ExecutionSpec(backend="inline"),
    )
    with build_workflow(config) as workflow:
        [result] = workflow.run([request], random_seeds=[3])
    assert result.error is None, result.error
    assert [c.candidate_id for c in result.candidates] == ["dimer_0", "dimer_1", "dimer_2"]
    scores = [c.metrics["confidence_score"] for c in result.candidates]
    assert scores == sorted(scores, reverse=True)
    n_tokens = 2 * 60 + 6
    for rank in range(3):
        stem = tmp_path / "dimer" / f"dimer_{rank}"
        assert stem.with_suffix(".cif").is_file()
        assert np.load(f"{stem}_pae.npz")["pae"].shape == (n_tokens, n_tokens)
        assert np.load(f"{stem}_pde.npz")["pde"].shape == (n_tokens, n_tokens)
        summary = json.loads(Path(f"{stem}_confidence.json").read_text())
        assert {"confidence_score", "ptm", "iptm", "ligand_iptm", "protein_iptm", "complex_plddt"} <= set(summary)
        assert set(summary["chains_ptm"]) == set(summary["pair_chains_iptm"])
        assert all(summary["chains_ptm"][c] == summary["pair_chains_iptm"][c][c] for c in summary["chains_ptm"])


@_requires_affinity
def test_constraints_and_affinity_in_one_request() -> None:
    """A pocket constraint reaches the structure and the affinity trunk of one scoring request."""
    ligand = "c1ccccc1"
    constraints = [PocketConstraint("B", [{"chain_id": "A", "residue_index": r} for r in POCKET_RESIDUES])]
    polymers = [_protein(), Polymer(polymer_type="smiles_ligand", chain_id="B", sequence=ligand)]
    cif = _fold(InputRequest(input_id="cf", polymers=polymers, constraints=constraints), seed=5).payload["output_raw"]
    config = WorkflowConfig(
        engine=ScoringEngineSpec(
            model_source="boltz-2-affinity",
            engine_kwargs={"checkpoint_path": os.environ["BOLTZ2_AFFINITY_CKPT"], "metadata": _metadata()},
            runtime_args={"recycling_steps": 1, "num_sampling_steps": 10, "diffusion_samples": 1},
        ),
        stages=ScoringStagesSpec(writer=False),
        execution=ExecutionSpec(backend="inline"),
    )

    def score(request_constraints: list[dict]) -> float:
        request = ScoringRequest(
            input_id="cf",
            polymers=[
                {"polymer_type": "protein", "chain_id": ["A"], "sequence": T4L},
                {"polymer_type": "smiles_ligand", "chain_id": ["B"], "sequence": ligand},
            ],
            structure_text=cif,
            options={"binder": "B"},
            constraints=request_constraints,
        )
        with build_workflow(config) as workflow:
            [result] = workflow.run([request], random_seeds=[5])
        assert result.error is None, result.error
        return float(result.candidates[0].metrics["affinity_pred_value"])

    constrained = score([dict(c) for c in constraints])
    assert np.isfinite(constrained)
    # The pocket conditions the affinity trunk, so dropping it changes the value.
    assert score([]) != constrained
