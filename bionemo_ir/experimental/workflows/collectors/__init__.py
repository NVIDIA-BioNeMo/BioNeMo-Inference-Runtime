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

"""Plug-and-play data collectors for ``build_workflow``.

Core contracts, caching, and registry are domain-agnostic and independent of the
workflow runtime. Built-in collectors (``msa``, ``templates``) load lazily when
named in a :class:`~bionemo_ir.experimental.workflows.WorkflowConfig` or imported
explicitly.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS = {
    "BYTES_CODEC": ".contracts",
    "JSON_CODEC": ".contracts",
    "TEXT_CODEC": ".contracts",
    "CacheCodec": ".contracts",
    "CallableCollector": ".contracts",
    "CollectJob": ".contracts",
    "Collector": ".contracts",
    "CollectorCache": ".contracts",
    "CollectorContext": ".contracts",
    "ConcurrencyLimiter": ".contracts",
    "SharedStore": ".contracts",
    "DiskCollectorCache": ".cache",
    "canonical_json": ".cache",
    "job_cache_key": ".cache",
    "CollectorSpec": ".registry",
    "CollectorSpecBase": ".registry",
    "collector_kinds": ".registry",
    "register_collector_spec": ".registry",
    "MsaCollector": ".msa",
    "MsaCollectorSpec": ".msa",
    "MsaSourceSpec": ".msa",
    "MsaSourceSpecBase": ".msa",
    "MsaNimSourceSpec": ".msa",
    "ColabFoldMsaSourceSpec": ".msa",
    "msa_source_kinds": ".msa",
    "register_msa_source": ".msa",
    "TemplateCollector": ".templates",
    "TemplateCollectorSpec": ".templates",
    "TemplateSourceSpec": ".templates",
    "TemplateSourceSpecBase": ".templates",
    "ColabFoldTemplateSourceSpec": ".templates",
    "StructureSourceSpec": ".templates",
    "template_chain_id": ".templates",
    "template_source_kinds": ".templates",
    "register_template_source": ".templates",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
