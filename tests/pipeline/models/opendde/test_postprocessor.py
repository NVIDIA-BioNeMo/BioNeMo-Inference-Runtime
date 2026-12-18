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

"""Unit tests for OpenDDE PostProcessor, shape_comp_* extras, and CLI/oracle distance_constraint wiring."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from bionemo_ir._torch.modules.opendde import OpenDDEConfidenceSummary
from bionemo_ir.data.features.atom import encode_atom_name_chars_one_hot
from bionemo_ir.data.schemas import (
    AtomIdentity,
    AtomTypes,
    EncodedStructure,
    InputRequest,
    OracleRequest,
    Polymer,
    PolymerType,
    ResidueIdentity,
    ResolvedStructure,
    ResTypes,
)
from bionemo_ir.experimental.workflows.conformance import payload_equal
from bionemo_ir.experimental.workflows.tasks.folding.extras import extras_json, output_extras, scalar_extras
from bionemo_ir.experimental.workflows.tasks.folding.oracle import protein_request
from bionemo_ir.hubs import FoldingSupportMatrix as SupMat
from bionemo_ir.models.opendde.components.postprocessor import PostProcessor
from bionemo_ir.registry import get_postprocessor

_NAN = float("nan")
_REPO_ROOT = Path(__file__).resolve().parents[4]


def _sampled_inputs(
    scores: list[float],
    *,
    num_tokens: int = 4,
    padded_tokens: int = 4,
    include_shape_comp: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    num_samples = len(scores)
    generator = torch.Generator().manual_seed(7)
    token_mask = torch.zeros(1, padded_tokens)
    token_mask[:, :num_tokens] = 1.0
    batch = {
        "atom_mask": torch.ones(1, num_tokens),
        "token_mask": token_mask,
        "atom_to_token_idx": torch.arange(num_tokens)[None],
        "ref_atom_name_chars": encode_atom_name_chars_one_hot(["N", "CA", "C", "O"])[None],
        "ref_element": F.one_hot(torch.full((1, num_tokens), 5), 128),
        "restype": F.one_hot(torch.zeros(1, padded_tokens, dtype=torch.long), 32),
        "residue_index": torch.arange(padded_tokens)[None],
        "asym_id": torch.tensor([[0, 0, 1, 1] + [1] * (padded_tokens - num_tokens)]),
        "token_resnames": ["ALA"] * padded_tokens,
        "token_mol_types": [0] * padded_tokens,
    }
    output: dict[str, Any] = {
        "coordinate": torch.randn(num_samples, num_tokens, 3, generator=generator) * 5,
        "summary_confidence": [
            {
                "ptm": torch.rand((), generator=generator),
                "iptm": torch.rand((), generator=generator),
                "has_clash": torch.tensor(False),
                "ranking_score": torch.tensor(score),
            }
            for score in scores
        ],
        "full_data": [
            {
                "atom_plddt": torch.rand(num_tokens, generator=generator),
                "token_pair_pae": torch.rand(padded_tokens, padded_tokens, generator=generator) * 30,
            }
            for _ in scores
        ],
    }
    if include_shape_comp:
        output.update(
            {
                "shape_comp_uses_structural_tokens": torch.zeros(1, dtype=torch.long),
                "shape_comp_global_pred": torch.tensor([0.1 * (i + 1) for i in range(num_samples)]),
                "shape_comp_pair_mean_pred": torch.tensor([0.2 * (i + 1) for i in range(num_samples)]),
                "shape_comp_pair_topk_mean_pred": torch.tensor([0.3 * (i + 1) for i in range(num_samples)]),
                "shape_comp_valid_pair_frac_pred": torch.tensor([0.05 * (i + 1) for i in range(num_samples)]),
                "shape_comp_token_pred": torch.arange(num_samples * padded_tokens, dtype=torch.float32).reshape(
                    num_samples, padded_tokens
                ),
                "shape_comp_token_mask": torch.ones(num_samples, padded_tokens, dtype=torch.bool),
            }
        )
    return batch, output


def _load_example_module(rel_path: str, name: str) -> ModuleType:
    path = _REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _minimal_resolved_structure() -> ResolvedStructure:
    encoded = EncodedStructure(
        coordinates=np.zeros((1, 1, 3)),
        atom_mask=np.ones((1, 1), dtype=bool),
        residue_type_indices=np.zeros(1, dtype=int),
        atom_type_indices=np.zeros((1, 1), dtype=int),
        source_token_indices=np.zeros(1, dtype=int),
        chain_indices=np.zeros(1, dtype=int),
    )
    return ResolvedStructure(
        encoded=encoded,
        residues=(ResidueIdentity(0, ResTypes.A, "A", PolymerType.PROTEIN),),
        atoms=((AtomIdentity(0, AtomTypes.CA, "C"),),),
    )


def test_registry_returns_opendde_postprocessor() -> None:
    """Verify the model registry maps ``SupMat.OpenDDE`` to OpenDDE's ``PostProcessor``."""
    assert get_postprocessor(SupMat.OpenDDE) is PostProcessor


@pytest.mark.parametrize(
    ("scores", "expected_order"),
    [
        ([0.2, 0.9, 0.4], [1, 2, 0]),
        ([0.5, 0.5, 0.5], [0, 1, 2]),
        ([0.4, 0.9, 0.9], [1, 2, 0]),
        ([0.2, _NAN, 0.4], [2, 0, 1]),
        ([_NAN, 0.3, 0.1], [1, 2, 0]),
        ([_NAN, _NAN, 0.1], [2, 0, 1]),
        ([_NAN, _NAN], [0, 1]),
    ],
)
def test_nan_safe_ranking_matches_confidence_summary(scores: list[float], expected_order: list[int]) -> None:
    """Verify postprocessor sample ranking matches ``OpenDDEConfidenceSummary.ranking`` including NaN handling.

    Args:
        scores: Per-sample ``ranking_score`` values, possibly containing NaNs or ties.
        expected_order: Expected sample indices ordered from best to worst.
    """
    batch, output = _sampled_inputs(scores)
    assert OpenDDEConfidenceSummary.ranking(output["summary_confidence"]) == expected_order

    postprocessor = PostProcessor()
    records = postprocessor.samples(batch, output)
    best = postprocessor(batch, output)

    assert payload_equal(best, records[0])
    assert [r["shape_comp_global_pred"] for r in records] == pytest.approx([0.1 * (idx + 1) for idx in expected_order])


def test_shape_comp_extras_preserved_trimmed_and_json_serializable() -> None:
    """Verify ``shape_comp_*`` outputs are preserved, trimmed to valid tokens, promoted, and JSON-serializable."""
    batch, output = _sampled_inputs([0.2, 0.8], num_tokens=4, padded_tokens=6)
    postprocessor = PostProcessor()
    best = postprocessor(batch, output)

    assert best["shape_comp_global_pred"] == pytest.approx(0.2)
    assert best["shape_comp_pair_mean_pred"] == pytest.approx(0.4)
    assert best["shape_comp_pair_topk_mean_pred"] == pytest.approx(0.6)
    assert best["shape_comp_valid_pair_frac_pred"] == pytest.approx(0.1)
    assert best["shape_comp_uses_structural_tokens"] is False
    assert best["shape_comp_token_pred"].shape == (4,)
    assert best["shape_comp_token_mask"].shape == (4,)
    np.testing.assert_array_equal(best["shape_comp_token_pred"], np.arange(6, 10, dtype=np.float32))

    # Workflow extras promotion: scalar_extras exposes the 4 numeric scores, excluding bool flags and arrays.
    scalars = scalar_extras(best)
    assert set(scalars) == {
        "shape_comp_global_pred",
        "shape_comp_pair_mean_pred",
        "shape_comp_pair_topk_mean_pred",
        "shape_comp_valid_pair_frac_pred",
    }
    assert set(output_extras(best)) == set(scalars) | {
        "shape_comp_uses_structural_tokens",
        "shape_comp_token_pred",
        "shape_comp_token_mask",
    }
    encoded = extras_json(best)
    assert encoded is not None
    decoded = json.loads(encoded)
    assert decoded["shape_comp_uses_structural_tokens"] is False
    assert len(decoded["shape_comp_token_pred"]) == 4


def test_af3_ranking_still_preserves_shape_comp_extras() -> None:
    """Verify AF3 ranking mode retains OpenDDE ``shape_comp_*`` extras on the selected sample."""
    batch, output = _sampled_inputs([0.9, 0.1])
    output["summary_confidence"][0].update(ptm=0.2, iptm=0.2, has_clash=torch.tensor(False))
    output["summary_confidence"][1].update(ptm=0.9, iptm=0.9, has_clash=torch.tensor(False))

    af3 = PostProcessor({"ranking": "af3"})
    best = af3(batch, output)
    assert best["sample_index"] == 1
    assert best["shape_comp_global_pred"] == pytest.approx(0.2)


def test_bundled_distance_constraint_sample_and_program_loaders() -> None:
    """Verify bundled distance-constraint sample loading, model validation, and ``WorkflowOracle`` forwarding."""
    sample_path = (
        _REPO_ROOT / "examples" / "data" / "samples" / "heterooligomers" / "7sfy_with_distance_constraint.json"
    )
    assert sample_path.is_file()

    fold_mod = _load_example_module("examples/programs/fold_samples.py", "_test_fold_samples")
    assert "opendde" in fold_mod.DIFFUSION_MODELS
    fold_reqs = fold_mod.load_requests(sample_path)
    assert len(fold_reqs) == 1
    assert "distance_constraint" in fold_reqs[0]
    assert len(fold_reqs[0]["distance_constraint"]["pair"]) == 1
    assert len(fold_reqs[0]["distance_constraint"]["site"]) == 1
    fold_mod._validate_distance_constraints(fold_reqs, "opendde")
    with pytest.raises(ValueError, match="distance_constraint is only supported"):
        fold_mod._validate_distance_constraints(fold_reqs, "boltz-2")

    scoring_mod = _load_example_module("examples/programs/scoring_samples.py", "_test_scoring_samples")
    ns = type("_Args", (), {"input": [sample_path]})()
    score_reqs = scoring_mod._build_folding_requests(ns)
    assert score_reqs[0]["distance_constraint"] == fold_reqs[0]["distance_constraint"]
    scoring_mod._validate_distance_constraints(score_reqs, "opendde")
    with pytest.raises(ValueError, match="distance_constraint is only supported"):
        scoring_mod._validate_distance_constraints(score_reqs, "boltz-2")

    # WorkflowOracle preserves distance_constraint on InputRequest.
    oracle_req = OracleRequest(
        request_id="constrained",
        structure=_minimal_resolved_structure(),
        input_request=InputRequest(
            input_id="src",
            polymers=[Polymer(chain_id=["A"], sequence="ACDE")],
            distance_constraint=fold_reqs[0]["distance_constraint"],
        ),
    )
    built = protein_request(oracle_req)
    assert built["input_id"] == "constrained"
    assert built["distance_constraint"] == fold_reqs[0]["distance_constraint"]
