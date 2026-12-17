# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import importlib
import logging
import os
import sys
from pathlib import Path

from ._torch.utils.kernel import require_kernel_backend
from .runtime.threading import configure_default_thread_env, configure_torch_threads
from .version import __version__

# Clamp BLAS/OpenMP defaults only when a real cgroup CPU quota (< host CPUs) is
# active, before torch/numpy/scipy initialize native thread pools (no-op on
# uncapped bare-metal hosts; prevents 5-25s thread storms in containers).
configure_default_thread_env()
if "torch" in sys.modules:
    configure_torch_threads()

_log_level = os.environ.get("BIOIR_LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, _log_level, logging.INFO), format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

CACHE_DIR = Path(os.getenv("BIOIR_CACHE", str(Path.home() / ".cache" / "bionemo_ir")))

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"

# Validate the installation without importing PyTorch or loading a CUDA library.
require_kernel_backend()


def __getattr__(name: str) -> object:
    """Keep direct access to the modules formerly loaded at package import."""
    if name in {"registry", "hubs", "models", "data", "experimental", "logger", "configs"}:
        return importlib.import_module(f".{name}", __name__)
    if name == "register_all_factories":
        from .registry import register_all_factories

        return register_all_factories
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["__version__", "CACHE_DIR", "EXAMPLES_DIR"]
