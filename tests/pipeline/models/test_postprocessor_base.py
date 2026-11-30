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
"""``PostProcessorBase.samples`` and the sample ranking that the per-model postprocessors share."""

from typing import Any

import pytest

from bionemo_ir.experimental.workflows.components import PostProcessorBase

_NAN = float("nan")
_INF = float("inf")


def test_samples_defaults_to_the_one_output_of_a_call() -> None:
    class CountingPostProcessor(PostProcessorBase):
        calls = 0

        def __call__(self, batch: dict[str, Any], output: dict[str, Any]) -> dict[str, Any]:
            self.calls += 1
            return {"call": self.calls, **output}

    postprocessor = CountingPostProcessor()

    assert postprocessor.samples({}, {"x": 1}) == [{"call": 1, "x": 1}]
    assert postprocessor.calls == 1


@pytest.mark.parametrize(
    ("best", "scores", "order"),
    [
        pytest.param(0, [0.5], [0], id="one-sample"),
        pytest.param(1, [0.2, 0.9, 0.4], [1, 2, 0], id="descending"),
        pytest.param(2, [0.9, 0.9, 0.1, 0.9], [2, 0, 1, 3], id="best-leads-then-ties-to-the-lower-index"),
        pytest.param(1, [0.2, _NAN, 0.4, _NAN, 0.3], [1, 2, 4, 0, 3], id="nan-scores-last"),
        pytest.param(0, [_NAN, 0.1, 0.9], [0, 2, 1], id="best-leads-with-a-nan-score"),
        pytest.param(0, [0.0, -_INF, _INF], [0, 2, 1], id="infinities-order-as-numbers"),
    ],
)
def test_rank_samples_puts_best_first_then_scores_descending(best: int, scores: list[float], order: list[int]) -> None:
    assert PostProcessorBase.rank_samples(best, scores) == order
