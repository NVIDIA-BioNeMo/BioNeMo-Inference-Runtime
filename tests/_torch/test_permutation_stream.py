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
"""Feature permutations on a stream of their own, so they do not move the noise that follows them."""

from types import SimpleNamespace

import torch

from bionemo_ir._torch.sampling.random import randn, randperm, use_generator, use_permutation_generator
from bionemo_ir.models.rfproteina.modeling import RFProteina


def _generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def test_a_permutation_on_the_rollout_stream_moves_the_next_noise() -> None:
    rollout, reference = _generator(1), _generator(1)
    with use_generator(rollout):
        randperm(6, device="cpu")
        moved = randn((4,), device="cpu")

    assert not torch.equal(moved, torch.randn(4, generator=reference))


def test_a_permutation_on_its_own_stream_leaves_the_noise_where_it_was() -> None:
    rollout, reference = _generator(1), _generator(1)
    with use_generator(rollout), use_permutation_generator(_generator(2)):
        randperm(6, device="cpu")
        kept = randn((4,), device="cpu")

    assert torch.equal(kept, torch.randn(4, generator=reference))


def test_the_permutation_stream_is_kept_for_the_life_of_the_rollout_stream() -> None:
    model = SimpleNamespace(permutation_stream="separate")
    rollout = _generator(7)

    first = RFProteina._permutation_generator(model, rollout, rollout.device)
    again = RFProteina._permutation_generator(model, rollout, rollout.device)
    other = RFProteina._permutation_generator(model, _generator(7), rollout.device)

    assert first is again and first is not other
    assert first.initial_seed() == 7
    assert (
        RFProteina._permutation_generator(SimpleNamespace(permutation_stream="context"), rollout, rollout.device)
        is None
    )
