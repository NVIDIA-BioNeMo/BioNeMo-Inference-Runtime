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
"""Contract and lazy-loading tests for ``Boltz2AffinityFactory`` and ``Boltz2Affinity``."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from bionemo_ir.data.schemas import ScoringOutput, ScoringRequest
from bionemo_ir.experimental.workflows import (
    Capabilities,
    ExecutionSpec,
    WorkflowConfig,
    build_workflow,
    factory_hook,
)
from bionemo_ir.experimental.workflows.tasks.scoring import ScoringEngineSpec, ScoringStagesSpec
from bionemo_ir.hubs import FoldingSupportMatrix, ScoringSupportMatrix
from bionemo_ir.models.boltz2_affinity.components.postprocessor import PostProcessor
from bionemo_ir.models.boltz2_affinity.factory import Boltz2AffinityFactory
from bionemo_ir.registry import ModelRegistry, ScoringRegistry, register_all_factories


def test_boltz2_affinity_registered_under_scoring_matrix_only() -> None:
    register_all_factories()
    assert ScoringSupportMatrix.Boltz2Affinity == "boltz-2-affinity"
    assert ScoringSupportMatrix.Boltz2Affinity in ScoringRegistry.get_models()
    assert not FoldingSupportMatrix.is_supported(ScoringSupportMatrix.Boltz2Affinity)
    assert ScoringSupportMatrix.Boltz2Affinity not in ModelRegistry.get_models()


def test_boltz2_affinity_registration_and_components_load_no_network() -> None:
    code = (
        "import sys\n"
        "import bionemo_ir\n"
        "from bionemo_ir.registry import ScoringRegistry\n"
        "assert 'boltz-2-affinity' in ScoringRegistry.get_models()\n"
        "f = ScoringRegistry.get_factory('boltz-2-affinity')\n"
        "f.get_default_runtime_args()\n"
        "f.get_tokenizer()\n"
        "f.get_feature_factory()\n"
        "nets = [m for m in sys.modules if m.endswith('.modeling')]\n"
        "sys.exit(', '.join(nets) if nets else 0)\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"loaded modeling modules unexpectedly: {res.stderr.strip()}"


def test_boltz2_affinity_factory_validate_args_and_capabilities() -> None:
    caps = Boltz2AffinityFactory.capabilities()
    assert Capabilities(**caps) == Capabilities()
    Boltz2AffinityFactory.validate_args(
        engine_kwargs={"crop": True, "affinity_mw_correction": True},
        runtime_args={"recycling_steps": 5, "num_sampling_steps": 200, "diffusion_samples": 3},
    )
    with pytest.raises(ValueError, match="Unknown Boltz2Affinity"):
        Boltz2AffinityFactory.validate_args(engine_kwargs={"unknown_flag": 1})
    with pytest.raises(ValueError, match="diffusion_samples"):
        Boltz2AffinityFactory.validate_args(runtime_args={"diffusion_samples": 0})
    with pytest.raises(ValueError, match="diffusion_samples"):
        Boltz2AffinityFactory.validate_runtime_args({"diffusion_samples": 0})
    assert ScoringRegistry.get_engine_class(ScoringSupportMatrix.Boltz2Affinity) is None
    assert factory_hook(Boltz2AffinityFactory, "get_postprocessor") is not None


def test_postprocessor_handles_bfloat16_embeddings_and_ensemble_scalars() -> None:
    pp = PostProcessor()
    raw = {
        "affinity_pred_value": torch.tensor(1.5, dtype=torch.bfloat16),
        "affinity_probability_binary": torch.tensor(0.8, dtype=torch.bfloat16),
        "affinity_pred_value1": torch.tensor(1.25, dtype=torch.bfloat16),
        "affinity_probability_binary1": torch.tensor(0.75, dtype=torch.bfloat16),
        "affinity_pred_value2": torch.tensor(1.75, dtype=torch.bfloat16),
        "affinity_probability_binary2": torch.tensor(0.85, dtype=torch.bfloat16),
        "affinity_embedding": torch.ones((1, 16), dtype=torch.bfloat16),
        "confidence_score": torch.tensor([[0.4, 0.9]]),
        "ptm": torch.tensor([[0.5, 0.8]]),
        "iptm": torch.tensor([[0.3, 0.7]]),
    }
    out = pp({}, raw)
    assert isinstance(out, ScoringOutput)
    assert out["scores"]["affinity_pred_value"] == pytest.approx(1.5, abs=1e-2)
    assert out["scores"]["affinity_probability_binary"] == pytest.approx(0.8, abs=1e-2)
    assert out["scores"]["ptm"] == pytest.approx(0.8, abs=1e-5)
    # The NIM's ``affinity_pic50`` is ``(6 - affinity_pred_value) * 1.364``.
    assert out["scores"]["affinity_pic50"] == pytest.approx((6 - 1.5) * 1.364, abs=1e-2)
    assert out["embeddings"]["affinity_embedding"].dtype == np.float32


def test_boltz2_affinity_model_and_scoring_workflow_with_stub_model(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []

    class _StubModel:
        def __call__(self, batch: dict[str, Any], **runtime_args: Any) -> dict[str, Any]:
            calls.append(runtime_args)
            n_tok = int(batch["token_pad_mask"].shape[1])
            return {
                "affinity_pred_value": torch.tensor(2.25, dtype=torch.bfloat16),
                "affinity_probability_binary": torch.tensor(0.65, dtype=torch.bfloat16),
                "affinity_pred_value1": torch.tensor(2.0, dtype=torch.bfloat16),
                "affinity_probability_binary1": torch.tensor(0.6, dtype=torch.bfloat16),
                "affinity_pred_value2": torch.tensor(2.5, dtype=torch.bfloat16),
                "affinity_probability_binary2": torch.tensor(0.7, dtype=torch.bfloat16),
                "affinity_embedding": torch.zeros((1, 8), dtype=torch.bfloat16),
                "confidence_score": torch.tensor([[0.85]]),
                "ptm": torch.tensor([[0.75]]),
                "iptm": torch.tensor([[0.68]]),
                "plddt": torch.ones((1, 1, n_tok)),
            }

    # Build tiny local CCD + mols without hitting network
    import pickle

    from rdkit import Chem

    from tests.experimental.scoring.test_boltz2_affinity_pipeline import _make_named_conformer_mol

    Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)

    mol_dir = tmp_path / "mols"
    mol_dir.mkdir()
    from bionemo_ir.models.boltz2_affinity.const import canonical_tokens, ref_atoms

    ccd = {}
    for tok in canonical_tokens:
        m = _make_named_conformer_mol(tok, ref_atoms.get(tok, ["N", "CA", "C", "O"]))
        ccd[tok] = m
        with open(mol_dir / f"{tok}.pkl", "wb") as f:
            pickle.dump(m, f)
    ccd_path = tmp_path / "ccd.pkl"
    with open(ccd_path, "wb") as f:
        pickle.dump(ccd, f)

    metadata = {"ccd_path": str(ccd_path), "mol_dir": str(mol_dir)}
    cfg = WorkflowConfig(
        engine=ScoringEngineSpec(
            model_source="boltz-2-affinity",
            device="cpu",
            engine_kwargs={"model": _StubModel(), "metadata": metadata, "affinity_binder": "B"},
            runtime_args={"recycling_steps": 2, "num_sampling_steps": 5, "diffusion_samples": 1},
        ),
        stages=ScoringStagesSpec(writer={"output_dir": str(tmp_path / "out")}),
        execution=ExecutionSpec(backend="inline"),
    )
    req = ScoringRequest(
        input_id="stub_aff",
        polymers=[
            {"polymer_type": "protein", "chain_id": ["A"], "sequence": "ACDE"},
            {"polymer_type": "smiles_ligand", "chain_id": ["B"], "sequence": "CCO"},
        ],
    )
    with build_workflow(cfg) as wf:
        [cs] = wf.run([req], random_seeds=[42])

    assert cs.error is None
    assert cs.candidates[0].metrics["affinity_pred_value"] == pytest.approx(2.25, abs=1e-2)
    assert cs.candidates[0].metrics["affinity_probability_binary"] == pytest.approx(0.65, abs=1e-2)
    assert calls and calls[0]["recycling_steps"] == 2 and calls[0]["sampling_seed"] == 42
    assert (tmp_path / "out" / "stub_aff" / "stub_aff_scores.json").is_file()
