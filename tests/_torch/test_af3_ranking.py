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
"""Cross-model confidence reductions and ranking policy."""

import math

import numpy as np
import pytest
import torch

from bionemo_ir._torch.utils.ranking import (
    best_af3,
    compute_gpde,
    compute_has_clash,
    compute_ranking_score,
    contact_weighted_pde,
    polymer_chain_clashes,
    rank_af3,
)
from bionemo_ir.data.schemas import FoldingOutput


def test_tensor_ranking_retains_model_weights_and_device() -> None:
    ptm = torch.tensor([0.5, 0.8])
    iptm = torch.tensor([0.7, 0.4])
    clash = torch.tensor([0.0, 1.0])
    score = compute_ranking_score(
        ptm, iptm, clash, ptm_weight=0.25, iptm_weight=0.75, clash_penalty=10, disorder_term=0.1
    )
    torch.testing.assert_close(score, torch.tensor([0.75, -9.4]))
    assert compute_ranking_score(0.5, None, 0.0) == 0.5
    assert compute_ranking_score(0.5, 0.0, 0.0) == pytest.approx(0.1)


def test_contact_weighted_pde_preserves_sample_axes_and_empty_mask_policy() -> None:
    pde = torch.tensor([[[[2.0, 4.0], [1.0, 8.0]], [[3.0, 1.0], [4.0, 8.0]]]])
    contacts = torch.tensor([[[[0.0, 0.25], [0.75, 0.0]], [[0.0, 0.0], [0.0, 0.0]]]])
    torch.testing.assert_close(contact_weighted_pde(pde, contacts), torch.tensor([[1.75, torch.nan]]), equal_nan=True)
    assert contact_weighted_pde(pde, contacts, eps=1e-5)[0, 1] == 0


def test_polymer_clashes_handles_samples_and_sums_counts_across_blocks() -> None:
    # Neither block alone passes the absolute limit. The two closest atoms span a block boundary.
    coords = torch.zeros(2, 2050, 3)
    coords[:, :2049] = 10
    coords[0, 2047:2049] = 0
    chains = [torch.arange(2049), torch.tensor([2049])]
    flags = polymer_chain_clashes(coords, chains, violation_abs=1, violation_frac=3.0)
    torch.testing.assert_close(flags, torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(polymer_chain_clashes(coords, []), torch.zeros(2))


def test_missing_confidence_and_empty_samples() -> None:
    def record(ptm: float | None, iptm: float | None, plddt: float | None = None) -> FoldingOutput:
        result = FoldingOutput(
            atom_positions=np.zeros((2, 1, 3)),
            residue_types=np.zeros(2),
            atom_mask=np.ones((2, 1)),
            residue_indices=np.arange(2),
            ptm=ptm,
            iptm=iptm,
            plddt=None if plddt is None else np.full(2, plddt),
        )
        result["has_clash"] = 0.0
        return result

    placeholder = record(None, None, 50.0)
    placeholder["has_plddt"] = False
    records = [record(None, None), record(0.6, None), record(0.8, 0.0), record(None, None, 0.6), placeholder]
    ranked = rank_af3(iter(records))
    assert [r["sample_index"] for r in ranked] == [1, 2, 3, 0, 4]
    assert best_af3(iter(records)) is ranked[0]
    assert ranked[0]["ranking_score"] == 0.6
    assert ranked[1]["ranking_score"] == pytest.approx(0.16)
    assert math.isnan(ranked[-1]["ranking_score"])
    assert rank_af3([]) == []


def test_gpde_matches_a_dense_reference_across_row_blocks() -> None:
    generator = torch.Generator().manual_seed(0)
    n = 300  # more than one 256-row block
    pde_logits = torch.randn(n, n, 64, generator=generator) * 2
    distogram_logits = torch.randn(n, n, 64, generator=generator) * 2

    pde = (torch.softmax(pde_logits, -1) * (torch.arange(64) * 0.5 + 0.25)).sum(-1)
    ends = torch.linspace(2.0, 22.0, 65)[1:]
    contact = torch.softmax(distogram_logits, -1)[..., ends <= 8.0].sum(-1)
    expected = float((contact * pde).sum() / (contact.sum() + 1e-8))

    assert compute_gpde(pde_logits, distogram_logits) == pytest.approx(expected, rel=1e-5)


def test_gpde_weights_pde_by_contact_probability() -> None:
    pde_logits = torch.full((2, 2, 64), -30.0)
    pde_logits[0, :, 3] = 30.0  # PDE 1.75 A on row 0
    pde_logits[1, :, 63] = 30.0  # PDE 31.75 A on row 1
    distogram_logits = torch.full((2, 2, 64), -30.0)
    distogram_logits[0, :, 0] = 30.0  # row 0 is in contact
    distogram_logits[1, :, 63] = 30.0  # row 1 is not

    assert compute_gpde(pde_logits, distogram_logits) == pytest.approx(1.75, abs=1e-3)


def test_gpde_rejects_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="differ"):
        compute_gpde(torch.zeros(3, 3, 64), torch.zeros(4, 4, 64))


def _clash(positions: list[list[float]], chains: list[int], polymer: list[bool], **kwargs: float) -> float:
    n = len(chains)
    return compute_has_clash(
        torch.tensor(positions), torch.ones(n), torch.tensor(chains), torch.tensor(polymer), **kwargs
    )


def test_clash_needs_two_polymer_chains_that_overlap() -> None:
    near = [[0.0, 0, 0], [3.0, 0, 0], [0.5, 0, 0], [3.5, 0, 0]]
    far = [[0.0, 0, 0], [3.0, 0, 0], [20.0, 0, 0], [23.0, 0, 0]]
    chains = [1, 1, 2, 2]

    assert _clash(near, chains, [True] * 4) == 1.0
    assert _clash(far, chains, [True] * 4) == 0.0
    assert _clash(near, chains, [True, True, False, False]) == 0.0  # chain 2 is a ligand
    assert _clash(near, [1, 1, 1, 1], [True] * 4) == 0.0  # one chain only


def test_clash_honours_the_absolute_and_fractional_thresholds() -> None:
    # Chain 1 has 4 atoms, chain 2 has 4. One pair of atoms touches.
    positions = [
        [0.0, 0, 0],
        [5.0, 0, 0],
        [10.0, 0, 0],
        [15.0, 0, 0],
        [0.5, 0, 0],
        [30.0, 0, 0],
        [40.0, 0, 0],
        [50.0, 0, 0],
    ]
    chains, polymer = [1] * 4 + [2] * 4, [True] * 8

    assert _clash(positions, chains, polymer) == 0.0  # 1 pair of 4 atoms is under half
    assert _clash(positions, chains, polymer, violation_frac=0.2) == 1.0
    assert _clash(positions, chains, polymer, violation_abs=0, violation_frac=1.0) == 1.0


def test_clash_ignores_masked_atoms() -> None:
    positions = torch.tensor([[0.0, 0, 0], [0.5, 0, 0]])
    flag = compute_has_clash(positions, torch.tensor([1, 0]), torch.tensor([1, 2]), torch.ones(2, dtype=torch.bool))
    assert flag == 0.0


def test_masked_nonpolymer_atom_does_not_exclude_a_polymer_chain() -> None:
    positions = torch.zeros(3, 3)
    chains = torch.tensor([1, 2, 2])
    polymer = torch.tensor([True, True, False])

    assert compute_has_clash(positions, torch.tensor([1, 1, 0]), chains, polymer) == 1.0
    assert compute_has_clash(positions, torch.ones(3), chains, polymer) == 0.0


def test_ranking_score_weights_and_nan_handling() -> None:
    assert compute_ranking_score(0.5, 0.9, 0.0) == pytest.approx(0.8 * 0.9 + 0.2 * 0.5)
    assert compute_ranking_score(0.5, 0.9, 1.0) == pytest.approx(0.82 - 100.0)
    assert compute_ranking_score(0.5, math.nan, 0.0) == 0.5  # a single chain ranks on pTM
    assert math.isnan(compute_ranking_score(math.nan, 0.9, 0.0))


def test_tensor_iptm_nan_keeps_the_native_confidence_head_behavior() -> None:
    ptm = torch.tensor([0.5, 0.25])
    iptm = torch.tensor([math.nan, 0.0])
    scores = compute_ranking_score(ptm, iptm, torch.zeros_like(ptm))
    torch.testing.assert_close(scores, torch.tensor([math.nan, 0.05]), equal_nan=True)
