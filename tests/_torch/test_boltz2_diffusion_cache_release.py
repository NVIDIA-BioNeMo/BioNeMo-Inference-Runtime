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

import pytest
import torch

from bionemo_ir.models.boltz2 import modeling as boltz2_modeling
from bionemo_ir.models.boltz2.config import Boltz2Config


def test_diffusion_cache_release_is_opt_in() -> None:
    assert not Boltz2Config().release_diffusion_cache


@pytest.mark.parametrize(
    ("device", "capturing", "released"),
    [
        pytest.param("cuda", False, True, id="cuda"),
        pytest.param("cuda", True, False, id="cuda-graph-capture"),
        pytest.param("cpu", False, False, id="cpu"),
    ],
)
def test_diffusion_cache_released_before_confidence_outside_capture(
    device: str, capturing: bool, released: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty_cache"))

    assert boltz2_modeling._release_diffusion_cache(torch.device(device)) is released
    assert events == ["empty_cache"] * released
