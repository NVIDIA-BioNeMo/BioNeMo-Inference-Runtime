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

"""OpenDDE structural-token roles and atom groups.

Values follow OpenDDE 2.0.0 ``opendde/data/tokenizer.py`` (Apache-2.0).
"""

ROLES = {"atom": 0, "protein_bb": 1, "protein_sc": 2, "dna_bb": 3, "dna_base": 4, "rna_bb": 5, "rna_base": 6}
BACKBONE_ROLES = frozenset({ROLES["protein_bb"], ROLES["dna_bb"], ROLES["rna_bb"]})
CHILD_ROLES = frozenset({ROLES["protein_sc"], ROLES["dna_base"], ROLES["rna_base"]})
NO_TWIN = -1

PROTEIN_BACKBONE_ATOMS = frozenset(["N", "CA", "C", "O", "OXT"])
# fmt: off
NUCLEIC_BACKBONE_ATOMS = frozenset([
    "P", "OP1", "OP2", "OP3", "O1P", "O2P", "O3P", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'",
    "O5*", "C5*", "C4*", "O4*", "C3*", "O3*", "C2*", "O2*", "C1*", "O5T", "O3T",
])
# fmt: on
PURINES = frozenset(["DA", "DG", "A", "G"])
PYRIMIDINES = frozenset(["DC", "DT", "C", "U"])

# Centre-atom preferences: the first present name wins, else the group's first atom.
PROTEIN_BACKBONE_CENTRE = ("CA", "N", "C")
PROTEIN_SIDECHAIN_CENTRE = ("CB",)
NUCLEIC_BACKBONE_CENTRE = ("C4'", "C4*", "C1'", "C1*")
PURINE_BASE_CENTRE = ("N9", "C4", "C8", "N7", "C5")
PYRIMIDINE_BASE_CENTRE = ("N1", "C2", "C6", "C5", "C4")
OTHER_BASE_CENTRE = ("C1'", "C1*", "N9", "N1")
