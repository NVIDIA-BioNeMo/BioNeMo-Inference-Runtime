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

"""Fixtures of the workflow tests."""

from __future__ import annotations

import pytest

from bionemo_ir.experimental.workflows import adapter as adapter_registry
from bionemo_ir.experimental.workflows import providers as providers_module
from bionemo_ir.experimental.workflows import register_adapter
from tests.experimental.workflows.toy_adapter import ToyRowsAdapter


@pytest.fixture
def toy_adapter(monkeypatch: pytest.MonkeyPatch) -> type[ToyRowsAdapter]:
    """:class:`ToyRowsAdapter`, registered for one test."""
    monkeypatch.setattr(adapter_registry, "_REGISTRY", dict(adapter_registry._REGISTRY))
    register_adapter(ToyRowsAdapter)
    return ToyRowsAdapter


@pytest.fixture
def isolated_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give a test its own copy of the metrics-provider registry, so its registrations do not leak."""
    monkeypatch.setattr(providers_module, "_METRICS_REGISTRY", dict(providers_module._METRICS_REGISTRY))
