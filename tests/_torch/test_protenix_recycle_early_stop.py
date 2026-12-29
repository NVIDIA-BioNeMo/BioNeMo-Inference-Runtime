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

"""Tests for the Protenix trunk's per-item recycle-early-stop movement metric.

The early stop judges each batch item on its own masked RMS movement of the
distogram's expected pair distances (ProtenixTrunk._recycle_movement); these
tests pin the properties the recycling loop depends on:
- identical consecutive distances report exactly zero movement,
- the pair mask excludes padded pairs (they contribute nothing),
- a batched forward judges items independently (a converged structure cannot
  hide an unconverged one behind the batch average).
"""

from __future__ import annotations

import math

import pytest
import torch

from bionemo_ir._torch.modules.protenix.trunk import ProtenixTrunk


def _expected(b: int, n: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(b, n, n, generator=generator)


def test_identical_distances_report_zero_movement() -> None:
    expected = _expected(2, 16, seed=0)
    mask = torch.ones(2, 16, 16)
    movement = ProtenixTrunk._recycle_movement(expected, expected.clone(), mask)
    assert torch.equal(movement, torch.zeros(2))


def test_movement_is_masked_rms_over_valid_pairs() -> None:
    expected = _expected(1, 8, seed=1)
    prev = _expected(1, 8, seed=2)
    mask = torch.ones(1, 8, 8)
    movement = ProtenixTrunk._recycle_movement(expected, prev, mask)
    sq_diff = (expected - prev).square().sum(dim=(-2, -1))
    assert math.isclose(movement.item(), math.sqrt(sq_diff.item() / 64.0), rel_tol=1e-6)


def test_padded_pairs_are_excluded() -> None:
    expected = _expected(1, 8, seed=3)
    prev = _expected(1, 8, seed=4)
    # Zero out everything involving token 7 (a fully padded row/column): the
    # movement must equal the metric over the 7x7 valid sub-block only.
    mask = torch.ones(1, 8, 8)
    mask[..., 7, :] = 0.0
    mask[..., :, 7] = 0.0
    movement = ProtenixTrunk._recycle_movement(expected, prev, mask)
    sq_diff_valid = ((expected[..., :7, :7] - prev[..., :7, :7]).square()).sum()
    assert math.isclose(movement.item(), math.sqrt(sq_diff_valid.item() / 49.0), rel_tol=1e-6)
    # And a large movement confined to the padded region contributes nothing.
    padded_only = expected.clone()
    padded_only[..., 7, :] = 100.0
    padded_only[..., :, 7] = 100.0
    movement_perturbed = ProtenixTrunk._recycle_movement(padded_only, prev, mask)
    assert torch.equal(movement_perturbed, movement)


def test_batch_items_are_judged_independently() -> None:
    # Item 0 converged (identical), item 1 did not (large movement): the
    # per-item metric must expose the difference. A batch-scalar average over
    # the two items would instead report a single mid value for both.
    n = 8
    converged = _expected(1, n, seed=5)
    unconverged_prev = _expected(1, n, seed=6)
    unconverged_next = unconverged_prev + 10.0
    expected = torch.cat([converged, unconverged_next], dim=0)
    prev = torch.cat([converged, unconverged_prev], dim=0)
    mask = torch.ones(2, n, n)
    movement = ProtenixTrunk._recycle_movement(expected, prev, mask)
    assert movement.shape == (2,)
    assert movement[0].item() == 0.0
    assert movement[1].item() == pytest.approx(10.0, rel=1e-6)
    # All-items-within-tolerance is exactly the batched stop predicate: with
    # a 0.5 A tolerance this batch must NOT stop, and any batch-scalar
    # average of these two items (5.0) could never express that.
    assert not bool((movement <= 0.5).all())
