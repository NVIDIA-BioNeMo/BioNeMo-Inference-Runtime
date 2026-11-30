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

"""``Rescore``: score structures that already exist. No engine step runs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from bionemo_ir.experimental.workflows.candidates import CandidateSet
from bionemo_ir.experimental.workflows.contracts import (
    Capabilities,
    EngineInput,
    Program,
    Scorer,
    Task,
)
from bionemo_ir.experimental.workflows.programs.common import assign_task, score_groups
from bionemo_ir.experimental.workflows.rng import RngPlan


class Rescore(Program):
    """Score the candidates each task carries and return them with the new metrics."""

    requires = Capabilities()
    requires_engines = {}

    def run(
        self, tasks: Sequence[Task], engines: EngineInput, scorers: Mapping[str, Scorer], rng: RngPlan
    ) -> list[CandidateSet]:
        """Apply every scorer to each task's candidates. ``engines`` is unused and may be ``None``; no draws.

        Args:
            tasks: Tasks whose ``candidates`` are scored.
            engines: Unused; may be ``None`` or empty.
            scorers: Scorers to apply, by name; at least one.
            rng: Unused; ``Rescore`` draws nothing.
        """
        del engines, rng
        if not scorers:
            raise ValueError("Rescore needs at least one scorer")
        groups = [assign_task(task.candidates, task) for task in tasks]
        scored = score_groups(groups, scorers)
        return [CandidateSet(task.task_id, candidates) for task, candidates in zip(tasks, scored, strict=True)]
