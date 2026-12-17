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
"""Secondary-structure metrics read the same symbols from every biotite release.

Biotite 1.x returns ``a``/``b``/``c`` from ``annotate_sse``; biotite 2.x returns ``PSeaElement`` integers. A reader
that compares against the letters reports every helix of a 2.x install as a loop.
"""

from __future__ import annotations

import numpy as np
import pytest

from bionemo_ir._extras import pipeline_extra
from bionemo_ir.experimental.workflows.tasks.design import metrics as metrics_module

with pipeline_extra():
    import biotite.structure as bs


def _ideal_helix(length: int) -> bs.AtomArray:
    """Return the C-alpha trace of an ideal alpha helix: 100 degrees and 1.5 A per residue, radius 2.3 A."""
    angle = np.deg2rad(100.0) * np.arange(length)
    coord = np.stack([2.3 * np.cos(angle), 2.3 * np.sin(angle), 1.5 * np.arange(length)], axis=1)
    array = bs.AtomArray(length)
    array.coord = coord.astype(np.float32)
    array.atom_name[:] = "CA"
    array.res_name[:] = "ALA"
    array.element[:] = "C"
    array.chain_id[:] = "A"
    array.res_id = np.arange(1, length + 1)
    return array


def test_an_ideal_helix_reads_as_helical() -> None:
    metrics = metrics_module._sse_metrics(_ideal_helix(30))

    assert metrics["helix_fraction"] > 0.8
    assert metrics["sheet_fraction"] == 0.0
    assert metrics["helix_fraction"] + metrics["loop_fraction"] == pytest.approx(1.0)


def test_symbols_are_letters_whatever_the_biotite_release() -> None:
    symbols = metrics_module._sse_symbols(_ideal_helix(30))

    assert symbols.dtype.kind == "U"
    assert set(symbols) <= {"a", "b", "c", ""}
    assert "a" in set(symbols)
