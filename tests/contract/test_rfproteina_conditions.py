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
"""The numerical condition interface needs no frontend or kernel build."""

import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = runpy.run_path(str(ROOT / "bionemo_ir/_torch/modules/rfproteina/condition_names.py"))


def test_validation_does_not_read_copy_or_change_tensors() -> None:
    torch = pytest.importorskip("torch")
    # Meta tensors have no data to read; validation needs only names and types.
    value = torch.empty(1, 2, 3, device="meta")
    fields = dict.fromkeys(CONTRACT["CONDITION_NAMES"], value)
    fields["metadata"] = "kept"
    original = dict(fields)

    assert CONTRACT["validate_conditions"](fields) is None
    assert fields.keys() == original.keys()
    assert all(fields[key] is original[key] for key in fields)


@pytest.mark.parametrize(
    "name",
    [
        "condition_unknown_1_atom",
        "mask_unknown_1_atom",
        "na_ss_unknown",
        "condition_ChainCentroid_1_atom",
        "mask_hotspot_1_atom",
        "mask_pistack_1_atom",
    ],
)
def test_unknown_condition_keys_raise(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        CONTRACT["validate_conditions"]({name: None})


def test_known_conditions_require_tensors() -> None:
    with pytest.raises(TypeError, match="must be a tensor"):
        CONTRACT["validate_conditions"]({CONTRACT["CHAIN_CENTROID"]: "not tensorized"})


def test_missing_conditions_are_not_synthesized() -> None:
    fields = {"metadata": "kept"}
    CONTRACT["validate_conditions"](fields)
    assert fields == {"metadata": "kept"}


def test_schema_condition_names_partition_the_contract() -> None:
    schemas = CONTRACT["SCHEMA_CONDITION_NAMES"]
    assert frozenset().union(*schemas.values()) == CONTRACT["CONDITION_NAMES"]
    assert CONTRACT["PISTACK"] not in schemas["legacy_self_conditioned"]
    assert CONTRACT["NA_SS_PAIR"] not in schemas["legacy_self_conditioned"]
    assert CONTRACT["PISTACK"] in schemas["latest"]
    assert CONTRACT["SALT_BRIDGE"] not in schemas["latest"]
    assert CONTRACT["SALT_BRIDGE"] in schemas["sequence_probability"]
    assert set(CONTRACT["SEQUENCE_PROBABILITY_KEYS"]) <= schemas["sequence_probability"]
    assert CONTRACT["SEQUENCE"] not in schemas["sequence_probability"]
    with pytest.raises(ValueError, match="unknown_schema"):
        CONTRACT["condition_names_for_schema"]("unknown_schema")
