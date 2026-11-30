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

"""A plugin: importing it registers a program kind, the way a model package registers what it needs."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from bionemo_ir.experimental.workflows import ProgramSpecBase, SinglePass, register_program_spec


@register_program_spec
class StubSpec(ProgramSpecBase):
    kind: Literal["stub_plugin"] = Field(default="stub_plugin")
    times: int = Field(default=1, ge=1)

    def build(self) -> SinglePass:
        return SinglePass()
