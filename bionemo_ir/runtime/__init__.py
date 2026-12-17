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

from typing import Any

_BACKEND_EXPORTS = (
    "AutoFallback",
    "FallbackStrategy",
    "TorchFallbackStrategy",
    "FALLBACK_STRATEGIES",
    "BackendType",
    "BackendBase",
)
_BUFFER_EXPORTS = ("PreallocatedBuffers", "ensure_buffer")

__all__ = [*_BACKEND_EXPORTS, *_BUFFER_EXPORTS]


def __getattr__(name: str) -> Any:
    if name in _BACKEND_EXPORTS:
        from . import backend

        return getattr(backend, name)
    if name in _BUFFER_EXPORTS:
        from . import buffers

        return getattr(buffers, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
