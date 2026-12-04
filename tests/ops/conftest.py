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
from collections.abc import Iterator

import pytest

from bionemo_ir._torch.utils.kernel import CuTeDSLKernelLibraryExecutable
from tests._torch import SM_VERSION
from tests.ops.test_trimul_kf import _CUTEDSL_MODES, _use_mode, library_carries


def _stage(k: int, mode: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A numeric pass counts only when the selected stage used the requested executable type."""
    if SM_VERSION != 120:
        pytest.skip(f"requires SM120, got SM{SM_VERSION}")
    if mode == "cubin" and not library_carries(f"trimul_kf_k{k}", SM_VERSION):
        pytest.skip(f"this library carries no SM120 K{k} images")
    cache = _use_mode(mode, monkeypatch)[k - 1]
    yield
    assert cache and all(isinstance(v, CuTeDSLKernelLibraryExecutable) == (mode == "cubin") for v in cache.values())


@pytest.fixture(params=_CUTEDSL_MODES)
def sm120_k1_backend(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    yield from _stage(1, request.param, monkeypatch)


@pytest.fixture(params=_CUTEDSL_MODES)
def sm120_k2_backend(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    yield from _stage(2, request.param, monkeypatch)


@pytest.fixture(params=_CUTEDSL_MODES)
def sm120_k3_backend(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    yield from _stage(3, request.param, monkeypatch)
