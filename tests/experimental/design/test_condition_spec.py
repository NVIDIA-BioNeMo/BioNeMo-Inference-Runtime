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
"""Conditions stated by selection expressions."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest

from bionemo_ir.data.parsers.annotated_structure import MASKED, read_annotated_structure, unconditional_structure
from bionemo_ir.data.parsers.condition_spec import apply_condition_spec, select_atoms
from bionemo_ir.data.schemas import AnnotatedStructure, DesignRequest
from bionemo_ir.experimental.workflows.tasks.design.stages.reader_stage import DesignReaderUDF

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def structure() -> AnnotatedStructure:
    return read_annotated_structure(DATA / "de_novo_9cc6.cif.zst")


def test_a_selection_combines_comparisons_with_and_or_not(structure: AnnotatedStructure) -> None:
    chain = np.asarray(structure.chain_id) == "A"
    low = np.asarray(structure.res_id) < 10

    assert np.array_equal(select_atoms(structure, "chain_id == 'A' and res_id < 10"), chain & low)
    assert np.array_equal(select_atoms(structure, "not (chain_id == 'A') or res_id < 10"), ~chain | low)
    assert np.array_equal(
        select_atoms(structure, "atom_name in ['CA', 'N']"), np.isin(structure.atom_name, ["CA", "N"])
    )


@pytest.mark.parametrize(
    "expression", ["__import__('os').system('true')", "chain_id.upper() == 'A'", "secret == 1", "res_id + 1", "1"]
)
def test_an_expression_that_is_not_a_selection_is_refused(structure: AnnotatedStructure, expression: str) -> None:
    with pytest.raises(ValueError):
        select_atoms(structure, expression)


def test_the_three_conditions_state_their_columns(structure: AnnotatedStructure) -> None:
    spec = {
        "C_CRD": {"true": [{"select": "chain_id == 'A'"}]},
        "C_SEQ": {"true": [{"select": "chain_id == 'A' and res_id < 5"}, {"select": "chain_id == 'B'"}]},
        "C_HOT": {"true": [{"select": "chain_id == 'B' and atom_name == 'CA'"}]},
    }

    stated = apply_condition_spec(structure, spec).annotations

    on_a = np.asarray(structure.chain_id) == "A"
    coordinate = stated["condition_coordinate_1_atom"]
    assert np.isfinite(coordinate[on_a]).all() and np.isnan(coordinate[~on_a]).all()
    sequence = stated["condition_sequence_1_residue"]
    kept = on_a & (np.asarray(structure.res_id) < 5) | (np.asarray(structure.chain_id) == "B")
    assert np.array_equal(sequence != MASKED, kept)
    assert (sequence[kept] == np.asarray(structure.res_name)[kept]).all()
    expected = (structure.chain_id == "B") & (structure.atom_name == "CA")
    assert expected.any() and np.array_equal(stated["condition_hotspot_1_atom"], expected)


def test_signed_numbers_are_allowed_only_on_numeric_literals(structure: AnnotatedStructure) -> None:
    assert np.array_equal(
        select_atoms(structure, "-1 <= res_id < +5"), (structure.res_id >= -1) & (structure.res_id < 5)
    )
    assert np.array_equal(select_atoms(structure, "res_id in (-2, +1)"), np.isin(structure.res_id, [-2, 1]))
    for invalid in ("-res_id < 1", "res_id in [-True]", "res_id in [res_id]"):
        with pytest.raises(ValueError):
            select_atoms(structure, invalid)


def test_sequence_selection_covers_the_whole_residue(structure: AnnotatedStructure) -> None:
    """A single atom selects the residue for sequence, leaving other conditions atom-specific."""
    block = {"true": [{"select": "chain_id == 'A' and atom_name == 'CA'"}]}
    result = apply_condition_spec(structure, {"C_SEQ": block, "C_HOT": block})
    ca = (structure.chain_id == "A") & (structure.atom_name == "CA")
    residues = (structure.chain_id == "A") & np.isin(structure.res_id, structure.res_id[ca])
    assert residues.sum() > ca.sum()
    assert np.array_equal(result.annotations["condition_sequence_1_residue"] != MASKED, residues)
    assert np.array_equal(result.annotations["condition_hotspot_1_atom"], ca)


def test_sequence_selection_rejects_an_expandable_segment() -> None:
    """A chain selection must not turn a segment length into a residue name."""
    with pytest.raises(ValueError, match="C_SEQ.*expandable segment '5-5'"):
        apply_condition_spec(unconditional_structure(5), {"C_SEQ": {"true": [{"select": "chain_id == 'A'"}]}})


def test_an_unsupported_condition_is_refused(structure: AnnotatedStructure) -> None:
    with pytest.raises(ValueError, match="unsupported conditions"):
        apply_condition_spec(structure, {"C_XYZ": {"true": []}})


def test_a_request_carries_the_conditions_to_the_reader() -> None:
    request = DesignRequest(
        input_id="x",
        structure_path=str(DATA / "de_novo_9cc6.cif.zst"),
        conditions={"C_SEQ": {"true": [{"select": "chain_id == 'A' and res_id < 5"}]}},
    )

    out = asyncio.run(DesignReaderUDF().udf_for_item({"record": request}))

    realized = out["structure"]
    sequence = realized.annotations["condition_sequence_1_residue"]
    kept = (np.asarray(realized.chain_id) == "A") & (np.asarray(realized.res_id) < 5)
    assert kept.any()
    assert np.array_equal(sequence != MASKED, kept)
    assert (sequence[kept] == np.asarray(realized.res_name)[kept]).all()
