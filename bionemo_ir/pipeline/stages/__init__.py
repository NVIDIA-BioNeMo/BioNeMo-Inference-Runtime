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

"""Deprecated compatibility proxy for ``bionemo_ir.experimental.workflows.tasks.folding.stages``."""

from bionemo_ir.pipeline._deprecation import deprecated_module_proxy as _deprecated_module_proxy

__all__ = ["ParserStage", "TokenizerStage", "FeatureGeneratorStage", "FoldingEngineStage", "WriterStage"]

__getattr__, __dir__ = _deprecated_module_proxy(
    __name__,
    "bionemo_ir.experimental.workflows.tasks.folding.stages",
    allowed=__all__,
)
