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
"""The chemistry of a residue, as the Chemical Component Dictionary states it.

A design workflow writes a structure whose residues are new, so each residue's atoms come from this table instead of
from an input. Each entry holds the atoms in the dictionary's order, hydrogens included, and the bonds between them.
That order is the one a PDBx file lists a standard residue in, and it differs from the atom37 slot order of
:mod:`.vocabulary`: the carbonyl oxygen precedes the side chain here and follows ``CB`` there.

The twenty are a literal table here, because a design writes them whatever its input held.
:func:`dictionary_component` reads any other component, such as a ligand, out of the dictionary snapshot biotite
bundles, which is the snapshot the literal table was read from.

The rows were read from the wwPDB dictionary snapshot that biotite 1.6.0 bundles, through the template function the
upstream design code writes its ``_chem_comp_atom`` and ``_chem_comp_bond`` categories from. One block per residue:

* ``type <chem_comp type>``,
* one row per atom, ``<name> <element> <formal charge> <aromatic Y/N> <leaving Y/N> <x> <y> <z>``, with the ideal
  coordinates to three decimals,
* ``bonds``, then one row per bond, ``<atom> <atom> <order> <aromatic Y/N>``, sorted by atom position.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np

#: One-letter code of each residue.
ONE_LETTER: dict[str, str] = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}

_ROWS: dict[str, str] = {
    "ALA": """\
type L-PEPTIDE LINKING
N N 0 N N -0.966 0.493 1.500
CA C 0 N N 0.257 0.418 0.692
C C 0 N N -0.094 0.017 -0.716
O O 0 N N -1.056 -0.682 -0.923
CB C 0 N N 1.204 -0.620 1.296
OXT O 0 N Y 0.661 0.439 -1.742
H H 0 N N -1.383 -0.425 1.482
H2 H 0 N Y -0.676 0.661 2.452
HA H 0 N N 0.746 1.392 0.682
HB1 H 0 N N 1.459 -0.330 2.316
HB2 H 0 N N 0.715 -1.594 1.307
HB3 H 0 N N 2.113 -0.676 0.697
HXT H 0 N Y 0.435 0.182 -2.647
bonds
N CA SING N
N H SING N
N H2 SING N
CA C SING N
CA CB SING N
CA HA SING N
C O DOUB N
C OXT SING N
CB HB1 SING N
CB HB2 SING N
CB HB3 SING N
OXT HXT SING N
""",
    "ARG": """\
type L-PEPTIDE LINKING
N N 0 N N -0.469 1.110 -0.993
CA C 0 N N 0.004 2.294 -1.708
C C 0 N N -0.907 2.521 -2.901
O O 0 N N -1.827 1.789 -3.242
CB C 0 N N 1.475 2.150 -2.127
CG C 0 N N 1.745 1.017 -3.130
CD C 0 N N 3.210 0.954 -3.557
NE N 0 N N 4.071 0.726 -2.421
CZ C 0 N N 5.469 0.624 -2.528
NH1 N 0 N N 6.259 0.404 -1.405
NH2 N 1 N N 6.078 0.744 -3.773
OXT O 0 N Y -0.588 3.659 -3.574
H H 0 N N -0.058 0.903 -0.109
H2 H 0 N Y -1.024 0.452 -1.494
HA H 0 N N -0.103 3.152 -1.034
HB2 H 0 N N 2.086 1.988 -1.230
HB3 H 0 N N 1.814 3.099 -2.563
HG2 H 0 N N 1.136 1.170 -4.029
HG3 H 0 N N 1.447 0.054 -2.698
HD2 H 0 N N 3.348 0.133 -4.269
HD3 H 0 N N 3.505 1.880 -4.062
HE H 0 N N 3.674 0.627 -1.479
HH11 H 0 N N 7.271 0.331 -1.484
HH12 H 0 N N 5.858 0.307 -0.476
HH21 H 0 N N 5.530 0.906 -4.614
HH22 H 0 N N 7.088 0.675 -3.874
HXT H 0 N Y -1.149 3.855 -4.355
bonds
N CA SING N
N H SING N
N H2 SING N
CA C SING N
CA CB SING N
CA HA SING N
C O DOUB N
C OXT SING N
CB CG SING N
CB HB2 SING N
CB HB3 SING N
CG CD SING N
CG HG2 SING N
CG HG3 SING N
CD NE SING N
CD HD2 SING N
CD HD3 SING N
NE CZ SING N
NE HE SING N
CZ NH1 SING N
CZ NH2 DOUB N
NH1 HH11 SING N
NH1 HH12 SING N
NH2 HH21 SING N
NH2 HH22 SING N
OXT HXT SING N
""",
    "ASN": """\
type L-PEPTIDE LINKING
N N 0 N N -0.293 1.686 0.094
CA C 0 N N -0.448 0.292 -0.340
C C 0 N N -1.846 -0.179 -0.031
O O 0 N N -2.510 0.402 0.794
CB C 0 N N 0.562 -0.588 0.401
CG C 0 N N 1.960 -0.197 -0.002
OD1 O 0 N N 2.132 0.697 -0.804
ND2 N 0 N N 3.019 -0.841 0.527
OXT O 0 N Y -2.353 -1.243 -0.673
H H 0 N N -0.904 2.297 -0.427
H2 H 0 N Y -0.453 1.776 1.086
HA H 0 N N -0.270 0.223 -1.413
HB2 H 0 N N 0.442 -0.451 1.476
HB3 H 0 N N 0.389 -1.633 0.146
HD21 H 0 N N 2.881 -1.556 1.168
HD22 H 0 N N 3.919 -0.590 0.268
HXT H 0 N Y -3.254 -1.508 -0.441
bonds
N CA SING N
N H SING N
N H2 SING N
CA C SING N
CA CB SING N
CA HA SING N
C O DOUB N
C OXT SING N
CB CG SING N
CB HB2 SING N
CB HB3 SING N
CG OD1 DOUB N
CG ND2 SING N
ND2 HD21 SING N
ND2 HD22 SING N
OXT HXT SING N
""",
    "ASP": """\
type L-PEPTIDE LINKING
N N 0 N N -0.317 1.688 0.066
CA C 0 N N -0.470 0.286 -0.344
C C 0 N N -1.868 -0.180 -0.029
O O 0 N N -2.534 0.415 0.786
CB C 0 N N 0.539 -0.580 0.413
CG C 0 N N 1.938 -0.195 0.004
OD1 O 0 N N 2.109 0.681 -0.810
OD2 O 0 N N 2.992 -0.826 0.543
OXT O 0 N Y -2.374 -1.256 -0.652
H H 0 N N -0.928 2.289 -0.467
H2 H 0 N Y -0.478 1.795 1.056
HA H 0 N N -0.292 0.199 -1.416
HB2 H 0 N N 0.419 -0.425 1.485
HB3 H 0 N N 0.367 -1.630 0.176
HD2 H 0 N N 3.869 -0.545 0.250
HXT H 0 N Y -3.275 -1.517 -0.416
bonds
N CA SING N
N H SING N
N H2 SING N
CA C SING N
CA CB SING N
CA HA SING N
C O DOUB N
C OXT SING N
CB CG SING N
CB HB2 SING N
CB HB3 SING N
CG OD1 DOUB N
CG OD2 SING N
OD2 HD2 SING N
OXT HXT SING N
""",
    "CYS": """\
type L-PEPTIDE LINKING
N N 0 N N 1.585 0.483 -0.081
CA C 0 N N 0.141 0.450 0.186
C C 0 N N -0.095 0.006 1.606
O O 0 N N 0.685 -0.742 2.143
CB C 0 N N -0.533 -0.530 -0.774
SG S 0 N N -0.247 0.004 -2.484
OXT O 0 N Y -1.174 0.443 2.275
H H 0 N N 1.928 -0.454 0.063
H2 H 0 N Y 1.693 0.682 -1.065
HA H 0 N N -0.277 1.446 0.042
HB2 H 0 N N -0.114 -1.526 -0.630
HB3 H 0 N N -1.604 -0.554 -0.575
HG H 0 N N -0.904 -0.965 -3.145
HXT H 0 N Y -1.326 0.158 3.186
bonds
N CA SING N
N H SING N
N H2 SING N
CA C SING N
CA CB SING N
CA HA SING N
C O DOUB N
C OXT SING N
CB SG SING N
CB HB2 SING N
CB HB3 SING N
SG HG SING N
OXT HXT SING N
""",
    "GLN": """\
type L-PEPTIDE LINKING
N N 0 N N 1.858 -0.148 1.125
CA C 0 N N 0.517 0.451 1.112
C C 0 N N -0.236 0.022 2.344
O O 0 N N -0.005 -1.049 2.851
CB C 0 N N -0.236 -0.013 -0.135
CG C 0 N N 0.529 0.421 -1.385
CD C 0 N N -0.213 -0.036 -2.614
OE1 O 0 N N -1.252 -0.650 -2.500
NE2 N 0 N N 0.277 0.236 -3.839
OXT O 0 N Y -1.165 0.831 2.878
H H 0 N N 1.729 -1.148 1.137
H2 H 0 N Y 2.286 0.078 0.240
HA H 0 N N 0.605 1.537 1.099
HB2 H 0 N N -0.324 -1.100 -0.122
HB3 H 0 N N -1.231 0.431 -0.144
HG2 H 0 N N 0.617 1.508 -1.398
HG3 H 0 N N 1.524 -0.023 -1.375
HE21 H 0 N N -0.200 -0.058 -4.630
HE22 H 0 N N 1.109 0.727 -3.930
HXT H 0 N Y -1.649 0.556 3.669
bonds
N CA SING N
N H SING N
N H2 SING N
CA C SING N
CA CB SING N
CA HA SING N
C O DOUB N
C OXT SING N
CB CG SING N
CB HB2 SING N
CB HB3 SING N
CG CD SING N
CG HG2 SING N
CG HG3 SING N
CD OE1 DOUB N
CD NE2 SING N
NE2 HE21 SING N
NE2 HE22 SING N
OXT HXT SING N
""",
    "GLU": """\
type L-PEPTIDE LINKING
N N 0 N N 1.199 1.867 -0.117
CA C 0 N N 1.138 0.515 0.453
C C 0 N N 2.364 -0.260 0.041
O O 0 N N 3.010 0.096 -0.916
CB C 0 N N -0.113 -0.200 -0.062
CG C 0 N N -1.360 0.517 0.461
CD C 0 N N -2.593 -0.187 -0.046
OE1 O 0 N N -2.485 -1.161 -0.753
OE2 O 0 N N -3.811 0.269 0.287
OXT O 0 N Y 2.737 -1.345 0.737
H H 0 N N 1.237 1.834 -1.125
H2 H 0 N Y 0.421 2.427 0.197
HA H 0 N N 1.098 0.580 1.540
HB2 H 0 N N -0.117 -0.187 -1.152
HB3 H 0 N N -0.113 -1.231 0.289
HG2 H 0 N N -1.357 0.504 1.551
HG3 H 0 N N -1.360 1.548 0.109
HE2 H 0 N N -4.571 -0.215 -0.062
HXT H 0 N Y 3.530 -1.809 0.435
bonds
N CA SING N
N H SING N
N H2 SING N
CA C SING N
CA CB SING N
CA HA SING N
C O DOUB N
C OXT SING N
CB CG SING N
CB HB2 SING N
CB HB3 SING N
CG CD SING N
CG HG2 SING N
CG HG3 SING N
CD OE1 DOUB N
CD OE2 SING N
OE2 HE2 SING N
OXT HXT SING N
""",
    "GLY": """\
type PEPTIDE LINKING
N N 0 N N 1.931 0.090 -0.034
CA C 0 N N 0.761 -0.799 -0.008
C C 0 N N -0.498 0.029 -0.005
O O 0 N N -0.429 1.235 -0.023
OXT O 0 N Y -1.697 -0.574 0.018
H H 0 N N 1.910 0.738 0.738
H2 H 0 N Y 2.788 -0.442 -0.037
HA2 H 0 N N 0.772 -1.440 -0.889
HA3 H 0 N N 0.793 -1.415 0.891
HXT H 0 N Y -2.477 -0.002 0.019
bonds
N CA SING N
N H SING N
N H2 SING N
CA C SING N
CA HA2 SING N
CA HA3 SING N
C O DOUB N
C OXT SING N
OXT HXT SING N
""",
    "HIS": """\
type L-PEPTIDE LINKING
N N 0 N N -0.040 -1.210 0.053
CA C 0 N N 1.172 -1.709 0.652
C C 0 N N 1.083 -3.207 0.905
O O 0 N N 0.040 -3.770 1.222
CB C 0 N N 1.484 -0.975 1.962
CG C 0 Y N 2.940 -1.060 2.353
ND1 N 1 Y N 3.380 -2.075 3.129
CD2 C 0 Y N 3.960 -0.251 2.046
CE1 C 0 Y N 4.693 -1.908 3.317
NE2 N 0 Y N 5.058 -0.801 2.662
OXT O 0 N Y 2.247 -3.882 0.744
H H 0 N N -0.102 -1.155 -0.950
H2 H 0 N Y -0.715 -0.741 0.634
HA H 0 N N 1.965 -1.558 -0.089
HB2 H 0 N N 1.215 0.087 1.879
HB3 H 0 N N 0.859 -1.368 2.775
HD1 H 0 N N 2.828 -2.838 3.511
HD2 H 0 N N 4.108 0.647 1.479
HE1 H 0 N N 5.340 -2.550 3.892
HE2 H 0 N N 6.002 -0.428 2.627
HXT H 0 N Y 2.188 -4.848 0.901
bonds
N CA SING N
N H SING N
N H2 SING N
CA C SING N
CA CB SING N
CA HA SING N
C O DOUB N
C OXT SING N
CB CG SING N
CB HB2 SING N
CB HB3 SING N
CG ND1 SING Y
CG CD2 DOUB Y
ND1 CE1 DOUB Y
ND1 HD1 SING N
CD2 NE2 SING Y
CD2 HD2 SING N
CE1 NE2 SING Y
CE1 HE1 SING N
NE2 HE2 SING N
OXT HXT SING N
""",
    "ILE": """\
type L-PEPTIDE LINKING
N N 0 N N -1.944 0.335 -0.343
CA C 0 N N -0.487 0.519 -0.369
C C 0 N N 0.066 -0.032 -1.657
O O 0 N N -0.484 -0.958 -2.203
CB C 0 N N 0.140 -0.219 0.814
CG1 C 0 N N -0.421 0.341 2.122
CG2 C 0 N N 1.658 -0.027 0.788
CD1 C 0 N N 0.206 -0.397 3.305
OXT O 0 N Y 1.171 0.504 -2.197
H H 0 N N -2.112 -0.656 -0.410
H2 H 0 N Y -2.256 0.622 0.572
HA H 0 N N -0.253 1.582 -0.299
HB H 0 N N -0.092 -1.281 0.744
HG12 H 0 N N -1.502 0.204 2.141
HG13 H 0 N N -0.188 1.403 2.192
HG21 H 0 N N 1.891 1.034 0.857
HG22 H 0 N N 2.105 -0.554 1.631
HG23 H 0 N N 2.059 -0.427 -0.143
HD11 H 0 N N -0.193 0.001 4.237
HD12 H 0 N N -0.026 -1.460 3.235
HD13 H 0 N N 1.287 -0.261 3.286
HXT H 0 N Y 1.527 0.150 -3.024
bonds
N CA SING N
N H SING N
N H2 SING N
CA C SING N
CA CB SING N
CA HA SING N
C O DOUB N
C OXT SING N
CB CG1 SING N
CB CG2 SING N
CB HB SING N
CG1 CD1 SING N
CG1 HG12 SING N
CG1 HG13 SING N
CG2 HG21 SING N
CG2 HG22 SING N
CG2 HG23 SING N
CD1 HD11 SING N
CD1 HD12 SING N
CD1 HD13 SING N
OXT HXT SING N
""",
    "LEU": """\
type L-PEPTIDE LINKING
N N 0 N N -1.661 0.627 -0.406
CA C 0 N N -0.205 0.441 -0.467
C C 0 N N 0.180 -0.055 -1.836
O O 0 N N -0.591 -0.731 -2.474
CB C 0 N N 0.221 -0.583 0.585
CG C 0 N N -0.170 -0.079 1.976
CD1 C 0 N N 0.256 -1.104 3.029
CD2 C 0 N N 0.526 1.254 2.250
OXT O 0 N Y 1.382 0.254 -2.348
H H 0 N N -2.077 -0.272 -0.592
H2 H 0 N Y -1.884 0.858 0.550
HA H 0 N N 0.291 1.391 -0.271
HB2 H 0 N N 1.301 -0.722 0.540
HB3 H 0 N N -0.275 -1.534 0.390
HG H 0 N N -1.250 0.058 2.021
HD11 H 0 N N -0.022 -0.745 4.019
HD12 H 0 N N -0.240 -2.055 2.833
HD13 H 0 N N 1.336 -1.243 2.984
HD21 H 0 N N 1.606 1.115 2.205
HD22 H 0 N N 0.222 1.984 1.500
HD23 H 0 N N 0.247 1.613 3.241
HXT H 0 N Y 1.630 -0.064 -3.226
bonds
N CA SING N
N H SING N
N H2 SING N
CA C SING N
CA CB SING N
CA HA SING N
C O DOUB N
C OXT SING N
CB CG SING N
CB HB2 SING N
CB HB3 SING N
CG CD1 SING N
CG CD2 SING N
CG HG SING N
CD1 HD11 SING N
CD1 HD12 SING N
CD1 HD13 SING N
CD2 HD21 SING N
CD2 HD22 SING N
CD2 HD23 SING N
OXT HXT SING N
""",
    "LYS": """\
type L-PEPTIDE LINKING
N N 0 N N 1.422 1.796 0.198
CA C 0 N N 1.394 0.355 0.484
C C 0 N N 2.657 -0.284 -0.032
O O 0 N N 3.316 0.275 -0.876
CB C 0 N N 0.184 -0.278 -0.206
CG C 0 N N -1.102 0.282 0.407
CD C 0 N N -2.313 -0.351 -0.283
CE C 0 N N -3.598 0.208 0.329
NZ N 1 N N -4.761 -0.400 -0.332
OXT O 0 N Y 3.050 -1.476 0.446
H H 0 N N 1.489 1.891 -0.804
H2 H 0 N Y 0.521 2.162 0.464
HA H 0 N N 1.322 0.200 1.560
HB2 H 0 N N 0.210 -0.047 -1.270
HB3 H 0 N N 0.211 -1.359 -0.068
HG2 H 0 N N -1.128 0.050 1.471
HG3 H 0 N N -1.130 1.363 0.269
HD2 H 0 N N -2.287 -0.120 -1.348
HD3 H 0 N N -2.285 -1.432 -0.145
HE2 H 0 N N -3.625 -0.023 1.394
HE3 H 0 N N -3.626 1.289 0.192
HZ1 H 0 N N -4.736 -0.185 -1.318
HZ2 H 0 N N -4.735 -1.400 -0.205
HZ3 H 0 N N -5.609 -0.031 0.071
HXT H 0 N Y 3.861 -1.886 0.115
bonds
N CA SING N
N H SING N
N H2 SING N
CA C SING N
CA CB SING N
CA HA SING N
C O DOUB N
C OXT SING N
CB CG SING N
CB HB2 SING N
CB HB3 SING N
CG CD SING N
CG HG2 SING N
CG HG3 SING N
CD CE SING N
CD HD2 SING N
CD HD3 SING N
CE NZ SING N
CE HE2 SING N
CE HE3 SING N
NZ HZ1 SING N
NZ HZ2 SING N
NZ HZ3 SING N
OXT HXT SING N
""",
    "MET": """\
type L-PEPTIDE LINKING
N N 0 N N -1.816 0.142 -1.166
CA C 0 N N -0.392 0.499 -1.214
C C 0 N N 0.206 0.002 -2.504
O O 0 N N -0.236 -0.989 -3.033
CB C 0 N N 0.334 -0.145 -0.032
CG C 0 N N -0.273 0.359 1.277
SD S 0 N N 0.589 -0.405 2.678
CE C 0 N N -0.314 0.353 4.056
OXT O 0 N Y 1.232 0.661 -3.066
H H 0 N N -1.865 -0.864 -1.220
H2 H 0 N Y -2.149 0.399 -0.248
HA H 0 N N -0.287 1.582 -1.158
HB2 H 0 N N 1.391 0.119 -0.068
HB3 H 0 N N 0.229 -1.229 -0.088
HG2 H 0 N N -1.330 0.094 1.313
HG3 H 0 N N -0.168 1.442 1.333
HE1 H 0 N N 0.090 -0.010 5.000
HE2 H 0 N N -0.207 1.436 4.008
HE3 H 0 N N -1.369 0.088 3.988
HXT H 0 N Y 1.616 0.342 -3.894
bonds
N CA SING N
N H SING N
N H2 SING N
CA C SING N
CA CB SING N
CA HA SING N
C O DOUB N
C OXT SING N
CB CG SING N
CB HB2 SING N
CB HB3 SING N
CG SD SING N
CG HG2 SING N
CG HG3 SING N
SD CE SING N
CE HE1 SING N
CE HE2 SING N
CE HE3 SING N
OXT HXT SING N
""",
    "PHE": """\
type L-PEPTIDE LINKING
N N 0 N N 1.317 0.962 1.014
CA C 0 N N -0.020 0.426 1.300
C C 0 N N -0.109 0.047 2.756
O O 0 N N 0.879 -0.317 3.346
CB C 0 N N -0.270 -0.809 0.434
CG C 0 Y N -0.181 -0.430 -1.020
CD1 C 0 Y N 1.031 -0.498 -1.680
CD2 C 0 Y N -1.314 -0.018 -1.698
CE1 C 0 Y N 1.112 -0.150 -3.015
CE2 C 0 Y N -1.231 0.333 -3.032
CZ C 0 Y N -0.018 0.265 -3.691
OXT O 0 N Y -1.286 0.113 3.396
H H 0 N N 1.975 0.230 1.235
H2 H 0 N Y 1.365 1.104 0.017
HA H 0 N N -0.770 1.184 1.076
HB2 H 0 N N 0.480 -1.568 0.659
HB3 H 0 N N -1.262 -1.207 0.646
HD1 H 0 N N 1.915 -0.824 -1.152
HD2 H 0 N N -2.262 0.034 -1.183
HE1 H 0 N N 2.060 -0.203 -3.530
HE2 H 0 N N -2.116 0.659 -3.560
HZ H 0 N N 0.045 0.538 -4.734
HXT H 0 N Y -1.343 -0.130 4.330
bonds
N CA SING N
N H SING N
N H2 SING N
CA C SING N
CA CB SING N
CA HA SING N
C O DOUB N
C OXT SING N
CB CG SING N
CB HB2 SING N
CB HB3 SING N
CG CD1 DOUB Y
CG CD2 SING Y
CD1 CE1 SING Y
CD1 HD1 SING N
CD2 CE2 DOUB Y
CD2 HD2 SING N
CE1 CZ DOUB Y
CE1 HE1 SING N
CE2 CZ SING Y
CE2 HE2 SING N
CZ HZ SING N
OXT HXT SING N
""",
    "PRO": """\
type L-PEPTIDE LINKING
N N 0 N N -0.816 1.108 0.254
CA C 0 N N 0.001 -0.107 0.509
C C 0 N N 1.408 0.091 0.005
O O 0 N N 1.650 0.980 -0.777
CB C 0 N N -0.703 -1.227 -0.286
CG C 0 N N -2.163 -0.753 -0.439
CD C 0 N N -2.218 0.614 0.276
OXT O 0 N Y 2.391 -0.721 0.424
H H 0 N Y -0.707 1.708 1.057
HA H 0 N N 0.009 -0.343 1.573
HB2 H 0 N N -0.240 -1.345 -1.266
HB3 H 0 N N -0.666 -2.165 0.267
HG2 H 0 N N -2.416 -0.638 -1.493
HG3 H 0 N N -2.843 -1.458 0.040
HD2 H 0 N N -2.872 1.300 -0.263
HD3 H 0 N N -2.559 0.492 1.304
HXT H 0 N Y 3.293 -0.594 0.101
bonds
N CA SING N
N CD SING N
N H SING N
CA C SING N
CA CB SING N
CA HA SING N
C O DOUB N
C OXT SING N
CB CG SING N
CB HB2 SING N
CB HB3 SING N
CG CD SING N
CG HG2 SING N
CG HG3 SING N
CD HD2 SING N
CD HD3 SING N
OXT HXT SING N
""",
    "SER": """\
type L-PEPTIDE LINKING
N N 0 N N 1.525 0.493 -0.608
CA C 0 N N 0.100 0.469 -0.252
C C 0 N N -0.053 0.004 1.173
O O 0 N N 0.751 -0.760 1.649
CB C 0 N N -0.642 -0.489 -1.184
OG O 0 N N -0.496 -0.049 -2.535
OXT O 0 N Y -1.084 0.440 1.913
H H 0 N N 1.867 -0.449 -0.499
H2 H 0 N Y 1.574 0.707 -1.593
HA H 0 N N -0.316 1.471 -0.354
HB2 H 0 N N -0.225 -1.491 -1.081
HB3 H 0 N N -1.699 -0.507 -0.920
HG H 0 N N -0.978 -0.679 -3.088
HXT H 0 N Y -1.183 0.142 2.828
bonds
N CA SING N
N H SING N
N H2 SING N
CA C SING N
CA CB SING N
CA HA SING N
C O DOUB N
C OXT SING N
CB OG SING N
CB HB2 SING N
CB HB3 SING N
OG HG SING N
OXT HXT SING N
""",
    "THR": """\
type L-PEPTIDE LINKING
N N 0 N N 1.543 -0.702 0.430
CA C 0 N N 0.122 -0.706 0.056
C C 0 N N -0.038 -0.090 -1.309
O O 0 N N 0.732 0.761 -1.683
CB C 0 N N -0.675 0.104 1.079
OG1 O 0 N N -0.193 1.448 1.103
CG2 C 0 N N -0.511 -0.521 2.466
OXT O 0 N Y -1.039 -0.488 -2.110
H H 0 N N 1.839 0.261 0.434
H2 H 0 N Y 1.593 -1.025 1.385
HA H 0 N N -0.245 -1.732 0.038
HB H 0 N N -1.729 0.101 0.802
HG1 H 0 N N 0.740 1.406 1.352
HG21 H 0 N N -1.080 0.056 3.194
HG22 H 0 N N -0.879 -1.547 2.448
HG23 H 0 N N 0.542 -0.518 2.743
HXT H 0 N Y -1.143 -0.092 -2.986
bonds
N CA SING N
N H SING N
N H2 SING N
CA C SING N
CA CB SING N
CA HA SING N
C O DOUB N
C OXT SING N
CB OG1 SING N
CB CG2 SING N
CB HB SING N
OG1 HG1 SING N
CG2 HG21 SING N
CG2 HG22 SING N
CG2 HG23 SING N
OXT HXT SING N
""",
    "TRP": """\
type L-PEPTIDE LINKING
N N 0 N N 1.278 1.121 2.059
CA C 0 N N -0.008 0.417 1.970
C C 0 N N -0.490 0.076 3.357
O O 0 N N 0.308 -0.130 4.240
CB C 0 N N 0.168 -0.868 1.161
CG C 0 Y N 0.650 -0.526 -0.225
CD1 C 0 Y N 1.928 -0.418 -0.622
CD2 C 0 Y N -0.186 -0.256 -1.396
NE1 N 0 Y N 1.978 -0.095 -1.951
CE2 C 0 Y N 0.701 0.014 -2.454
CE3 C 0 Y N -1.564 -0.210 -1.615
CZ2 C 0 Y N 0.190 0.314 -3.712
CZ3 C 0 Y N -2.044 0.086 -2.859
CH2 C 0 Y N -1.173 0.348 -3.907
OXT O 0 N Y -1.806 0.001 3.610
H H 0 N N 1.921 0.493 2.518
H2 H 0 N Y 1.611 1.237 1.113
HA H 0 N N -0.740 1.058 1.479
HB2 H 0 N N 0.900 -1.509 1.652
HB3 H 0 N N -0.786 -1.390 1.095
HD1 H 0 N N 2.789 -0.564 0.012
HE1 H 0 N N 2.791 0.036 -2.462
HE3 H 0 N N -2.248 -0.413 -0.804
HZ2 H 0 N N 0.860 0.521 -4.534
HZ3 H 0 N N -3.110 0.116 -3.029
HH2 H 0 N N -1.567 0.582 -4.885
HXT H 0 N Y -2.115 -0.217 4.500
bonds
N CA SING N
N H SING N
N H2 SING N
CA C SING N
CA CB SING N
CA HA SING N
C O DOUB N
C OXT SING N
CB CG SING N
CB HB2 SING N
CB HB3 SING N
CG CD1 DOUB Y
CG CD2 SING Y
CD1 NE1 SING Y
CD1 HD1 SING N
CD2 CE2 DOUB Y
CD2 CE3 SING Y
NE1 CE2 SING Y
NE1 HE1 SING N
CE2 CZ2 SING Y
CE3 CZ3 DOUB Y
CE3 HE3 SING N
CZ2 CH2 DOUB Y
CZ2 HZ2 SING N
CZ3 CH2 SING Y
CZ3 HZ3 SING N
CH2 HH2 SING N
OXT HXT SING N
""",
    "TYR": """\
type L-PEPTIDE LINKING
N N 0 N N 1.320 0.952 1.428
CA C 0 N N -0.018 0.429 1.734
C C 0 N N -0.103 0.094 3.201
O O 0 N N 0.886 -0.254 3.799
CB C 0 N N -0.274 -0.831 0.907
CG C 0 Y N -0.189 -0.496 -0.559
CD1 C 0 Y N 1.022 -0.589 -1.219
CD2 C 0 Y N -1.324 -0.102 -1.244
CE1 C 0 Y N 1.103 -0.282 -2.563
CE2 C 0 Y N -1.247 0.210 -2.587
CZ C 0 Y N -0.032 0.118 -3.252
OH O 0 N N 0.044 0.420 -4.574
OXT O 0 N Y -1.279 0.184 3.842
H H 0 N N 1.977 0.225 1.669
H2 H 0 N Y 1.365 1.063 0.426
HA H 0 N N -0.767 1.183 1.489
HB2 H 0 N N 0.473 -1.585 1.152
HB3 H 0 N N -1.268 -1.219 1.134
HD1 H 0 N N 1.905 -0.902 -0.683
HD2 H 0 N N -2.269 -0.031 -0.727
HE1 H 0 N N 2.049 -0.354 -3.078
HE2 H 0 N N -2.132 0.523 -3.121
HH H 0 N N -0.123 -0.399 -5.059
HXT H 0 N Y -1.333 -0.030 4.784
bonds
N CA SING N
N H SING N
N H2 SING N
CA C SING N
CA CB SING N
CA HA SING N
C O DOUB N
C OXT SING N
CB CG SING N
CB HB2 SING N
CB HB3 SING N
CG CD1 DOUB Y
CG CD2 SING Y
CD1 CE1 SING Y
CD1 HD1 SING N
CD2 CE2 DOUB Y
CD2 HD2 SING N
CE1 CZ DOUB Y
CE1 HE1 SING N
CE2 CZ SING Y
CE2 HE2 SING N
CZ OH SING N
OH HH SING N
OXT HXT SING N
""",
    "VAL": """\
type L-PEPTIDE LINKING
N N 0 N N 1.564 -0.642 0.454
CA C 0 N N 0.145 -0.698 0.079
C C 0 N N -0.037 -0.093 -1.288
O O 0 N N 0.703 0.784 -1.664
CB C 0 N N -0.682 0.086 1.098
CG1 C 0 N N -0.497 -0.528 2.487
CG2 C 0 N N -0.218 1.543 1.119
OXT O 0 N Y -1.022 -0.529 -2.089
H H 0 N N 1.825 0.332 0.455
H2 H 0 N Y 1.624 -0.959 1.410
HA H 0 N N -0.186 -1.736 0.064
HB H 0 N N -1.736 0.044 0.820
HG11 H 0 N N -1.087 0.031 3.214
HG12 H 0 N N -0.828 -1.566 2.472
HG13 H 0 N N 0.555 -0.486 2.765
HG21 H 0 N N 0.835 1.585 1.397
HG22 H 0 N N -0.350 1.981 0.130
HG23 H 0 N N -0.808 2.103 1.845
HXT H 0 N Y -1.139 -0.140 -2.967
bonds
N CA SING N
N H SING N
N H2 SING N
CA C SING N
CA CB SING N
CA HA SING N
C O DOUB N
C OXT SING N
CB CG1 SING N
CB CG2 SING N
CB HB SING N
CG1 HG11 SING N
CG1 HG12 SING N
CG1 HG13 SING N
CG2 HG21 SING N
CG2 HG22 SING N
CG2 HG23 SING N
OXT HXT SING N
""",
}


@dataclass(frozen=True)
class ComponentAtom:
    """One atom of a component.

    Attributes:
        name: Atom name, such as ``CA``.
        element: Element symbol.
        charge: Formal charge.
        aromatic: Whether the atom is flagged aromatic.
        leaving: Whether the atom leaves when the residue joins a chain, such as ``OXT``.
        ideal: Ideal coordinates in ångströms, as the dictionary states them.
    """

    name: str
    element: str
    charge: int
    aromatic: bool
    leaving: bool
    ideal: tuple[float, float, float]


@dataclass(frozen=True)
class ComponentBond:
    """One bond of a component.

    Attributes:
        atom_1: Name of the first atom.
        atom_2: Name of the second atom.
        order: Bond order as the dictionary spells it: ``SING``, ``DOUB`` or ``TRIP``.
        aromatic: Whether the bond is flagged aromatic.
    """

    atom_1: str
    atom_2: str
    order: str
    aromatic: bool


@dataclass(frozen=True)
class Component:
    """A standard amino acid.

    Attributes:
        name: Three-letter residue name.
        one_letter: One-letter code.
        chem_type: The ``_chem_comp.type`` value, such as ``L-PEPTIDE LINKING``.
        atoms: Every atom, in the dictionary's order.
        bonds: Every bond, sorted by the position of its atoms.
        parent: The standard residue the dictionary calls this one's parent, such as ``LYS`` for ``MLY``; empty when
            it names none. A canonical sequence spells a modified residue with its parent's letter.
    """

    name: str
    one_letter: str
    chem_type: str
    atoms: tuple[ComponentAtom, ...]
    bonds: tuple[ComponentBond, ...]
    parent: str = ""

    @property
    def heavy_atom_names(self) -> tuple[str, ...]:
        """Names of the non-hydrogen atoms, in the dictionary's order."""
        return tuple(atom.name for atom in self.atoms if atom.element != "H")


def _parse(name: str, text: str) -> Component:
    """Read one residue block of ``_ROWS``."""
    lines = text.splitlines()
    chem_type = lines[0].removeprefix("type ")
    split = lines.index("bonds")
    atoms = []
    for row in lines[1:split]:
        atom, element, charge, aromatic, leaving, x, y, z = row.split()
        atoms.append(
            ComponentAtom(atom, element, int(charge), aromatic == "Y", leaving == "Y", (float(x), float(y), float(z)))
        )
    bonds = []
    for row in lines[split + 1 :]:
        first, second, order, aromatic = row.split()
        bonds.append(ComponentBond(first, second, order, aromatic == "Y"))
    return Component(name, ONE_LETTER[name], chem_type, tuple(atoms), tuple(bonds))


@cache
def standard_component(name: str) -> Component:
    """Return the component of a standard amino acid.

    Args:
        name: Three-letter residue name, such as ``LEU``.

    Returns:
        The component.

    Raises:
        ValueError: If ``name`` is not one of the twenty standard amino acids.
    """
    if name not in _ROWS:
        raise ValueError(f"{name!r} is not one of the twenty standard amino acids: {sorted(_ROWS)}")
    return _parse(name, _ROWS[name])


#: Columns of ``_chem_comp_atom`` the dictionary states a component's atoms in.
_IDEAL_COLUMNS = ("pdbx_model_Cartn_x_ideal", "pdbx_model_Cartn_y_ideal", "pdbx_model_Cartn_z_ideal")
_MODEL_COLUMNS = ("model_Cartn_x", "model_Cartn_y", "model_Cartn_z")


@cache
def dictionary_component(name: str) -> Component | None:
    """Return a component of the dictionary that is not one of the twenty, such as a ligand.

    The source is the wwPDB snapshot biotite bundles, read row by row: the atoms in the order the dictionary lists
    them, with its ideal coordinates, and the bonds in its order, each written from the atom that comes first. That
    is the shape the upstream writer prints, which reads the same snapshot through its own template.

    Args:
        name: Component code, such as ``HEM``.

    Returns:
        The component, or ``None`` when the dictionary does not name it.
    """
    from biotite.structure.info import ccd as biotite_ccd  # a large table, loaded on first use

    block = biotite_ccd.get_ccd()
    atom_rows = block["chem_comp_atom"]
    selected = atom_rows["comp_id"].as_array() == name
    if not selected.any():
        return None
    atom_names = atom_rows["atom_id"].as_array()[selected]

    def conformer(columns: tuple[str, str, str]) -> np.ndarray | None:
        """Return one stated conformer, or ``None`` when the dictionary states none: all zero or all NaN."""
        values = np.stack([atom_rows[column].as_array(np.float32)[selected] for column in columns], axis=-1)
        return None if (values == 0).all() or np.isnan(values).all() else values

    # The ideal conformer first, then the model one, and NaN when the dictionary states neither. That is the order
    # the upstream reader takes them in, and a component such as a lone iron states neither.
    coords = conformer(_IDEAL_COLUMNS)
    if coords is None:
        coords = conformer(_MODEL_COLUMNS)
    if coords is None:
        coords = np.full((int(selected.sum()), 3), np.nan, dtype=np.float32)
    flags = {
        column: atom_rows[column].as_array()[selected] == "Y"
        for column in ("pdbx_aromatic_flag", "pdbx_leaving_atom_flag")
    }
    atoms = tuple(
        ComponentAtom(
            name=str(atom_names[index]),
            element=str(atom_rows["type_symbol"].as_array()[selected][index]),
            charge=int(atom_rows["charge"].as_array(np.int64)[selected][index]),
            aromatic=bool(flags["pdbx_aromatic_flag"][index]),
            leaving=bool(flags["pdbx_leaving_atom_flag"][index]),
            ideal=tuple(float(value) for value in coords[index]),
        )
        for index in range(len(atom_names))
    )
    position = {atom.name: index for index, atom in enumerate(atoms)}
    bond_rows = block["chem_comp_bond"]
    bonded = bond_rows["comp_id"].as_array() == name
    bonds = []
    for first, second, order, aromatic in zip(
        bond_rows["atom_id_1"].as_array()[bonded].tolist(),
        bond_rows["atom_id_2"].as_array()[bonded].tolist(),
        bond_rows["value_order"].as_array()[bonded].tolist(),
        (bond_rows["pdbx_aromatic_flag"].as_array()[bonded] == "Y").tolist(),
        strict=True,
    ):
        if position[first] > position[second]:
            first, second = second, first
        bonds.append(ComponentBond(first, second, order, aromatic))
    chem_comp = block["chem_comp"]
    stated = chem_comp["id"].as_array() == name
    types = chem_comp["type"].as_array()[stated]
    parents = chem_comp["mon_nstd_parent_comp_id"].as_array()[stated]
    parent = str(parents[0]) if len(parents) else "?"
    return Component(
        name=name,
        one_letter=ONE_LETTER.get(name, "X"),
        chem_type=str(types[0]).upper() if len(types) else _OTHER_CHEM_TYPE,
        atoms=atoms,
        bonds=tuple(bonds),
        parent="" if parent in ("?", ".") else parent,
    )


#: What a component whose type the dictionary leaves unstated is called.
_OTHER_CHEM_TYPE = "OTHER"

#: Three-letter names of the twenty standard amino acids.
STANDARD_AMINO_ACIDS: tuple[str, ...] = tuple(sorted(_ROWS))


def default_formal_charges(res_name: np.ndarray, atom_name: np.ndarray) -> np.ndarray:
    """Return the formal charge each atom has in its component, for a file that states none.

    A residue of the twenty gives its atom the charge of the component, such as ``+1`` on the ``NZ`` of a lysine. Any
    other residue and any atom the component does not list has none.

    Args:
        res_name: Residue name for each atom in input order.
        atom_name: Atom names aligned with the residue names.

    Returns:
        One integer charge per input atom.
    """
    names, atoms = np.asarray(res_name, dtype=str), np.asarray(atom_name, dtype=str)
    charge = np.zeros(len(names), dtype=np.int64)
    for residue in np.unique(names).tolist():
        if residue not in _ROWS:
            continue
        table = {atom.name: atom.charge for atom in standard_component(residue).atoms}
        for position in np.flatnonzero(names == residue).tolist():
            charge[position] = table.get(str(atoms[position]), 0)
    return charge


__all__ = [
    "ONE_LETTER",
    "STANDARD_AMINO_ACIDS",
    "Component",
    "ComponentAtom",
    "ComponentBond",
    "default_formal_charges",
    "dictionary_component",
    "standard_component",
]
