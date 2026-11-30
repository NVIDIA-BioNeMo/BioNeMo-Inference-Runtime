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
"""Affinity tokenization helpers built atop Boltz-2's ``tokenize_structure``."""

from __future__ import annotations

from bionemo_ir.models.boltz2.components.tokenizer_logic import tokenize_structure
from bionemo_ir.models.boltz2_affinity.const import Structure, Token, TokenBond


def tokenize_affinity_structure(
    struct: Structure,
    affinity_chain_id: int,
) -> tuple[list[Token], list[TokenBond]]:
    """Tokenize ``struct`` and mark tokens belonging to ``affinity_chain_id`` with ``affinity_mask=True``."""
    return tokenize_structure(struct, affinity_chain_id=affinity_chain_id)
