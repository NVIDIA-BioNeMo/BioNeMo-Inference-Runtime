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
"""The RFProteina tensor condition interface.

These names belong to the numerical API. Frontends translate their own naming,
units and annotations into this contract; upstream renames do not change it.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

SEQUENCE = "condition_sequence_1_residue"
COORDINATE = "condition_coordinate_1_atom"
INTERNAL_COORDINATE = "condition_InternalCoordinate_1_atom"
RASA = "condition_rasa-binned_1_atom"
SECONDARY_STRUCTURE = "condition_secondary-structure_1_residue"
HBOND = "condition_hbond_1_atom"
PISTACK = "condition_pistack_1_atom"
PICATION = "condition_pication_1_atom"
SALT_BRIDGE = "condition_saltbridge_1_atom"
HYDROPHOBIC = "condition_hydrophobic_1_atom"
METAL_COORDINATION = "condition_metal-coord_1_atom"
HOTSPOT = "condition_hotspot_1_atom"
CHAIN_CENTROID = "condition_ChainCentroid_1_chain"
CATH = "condition_cath-label_1_residue"
INDEX_GROUP = "condition_index-group_1_token"
INDEX = "condition_index_1_residue"
COORDINATE_GROUP = "condition_CoordinateGroup_1_atom"

SEQUENCE_PROBABILITY_TOKENS = (
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
    "A",
    "C",
    "G",
    "U",
    "DA",
    "DC",
    "DG",
    "DT",
)
SEQUENCE_PROBABILITY_PREFIX = "condition_sequence-probability-"
SEQUENCE_PROBABILITY_KEYS = tuple(
    f"{SEQUENCE_PROBABILITY_PREFIX}{token}_1_residue" for token in SEQUENCE_PROBABILITY_TOKENS
)

SEQUENCE_MASK = "mask_sequence_1_residue"
COORDINATE_MASK = "mask_coordinate_1_atom"
INTERNAL_COORDINATE_MASK = "mask_InternalCoordinate_1_atom"
INDEX_MASK = "mask_index_1_residue"
NOT_CYSTEINE = "mask_not-cysteine_1_residue"
NA_SS_STATE = "na_ss_state"
NA_SS_STATE_MASK = "na_ss_state_mask"
NA_SS_PAIR = "na_ss_pair"
NA_SS_PAIR_MASK = "na_ss_pair_mask"

# INDEX is accepted as batch metadata; its positional effect is already encoded
# in token/index-group features. Raw structure annotations are not tensor inputs.
_COMMON_CONDITION_NAMES = frozenset(
    {
        COORDINATE,
        COORDINATE_MASK,
        INTERNAL_COORDINATE,
        INTERNAL_COORDINATE_MASK,
        COORDINATE_GROUP,
        RASA,
        SECONDARY_STRUCTURE,
        HBOND,
        HOTSPOT,
        CHAIN_CENTROID,
        CATH,
        INDEX_GROUP,
        INDEX,
        INDEX_MASK,
    }
)
_NA_CONDITION_NAMES = frozenset(
    {
        NA_SS_STATE,
        NA_SS_STATE_MASK,
        NA_SS_PAIR,
        NA_SS_PAIR_MASK,
    }
)
_DISCRETE_SEQUENCE_CONDITION_NAMES = frozenset({SEQUENCE, SEQUENCE_MASK, NOT_CYSTEINE})

SCHEMA_CONDITION_NAMES: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "legacy_self_conditioned": _COMMON_CONDITION_NAMES | _DISCRETE_SEQUENCE_CONDITION_NAMES,
        "latest": _COMMON_CONDITION_NAMES
        | _DISCRETE_SEQUENCE_CONDITION_NAMES
        | _NA_CONDITION_NAMES
        | frozenset({PISTACK, PICATION}),
        "sequence_probability": _COMMON_CONDITION_NAMES
        | _NA_CONDITION_NAMES
        | frozenset({*SEQUENCE_PROBABILITY_KEYS, PISTACK, PICATION, SALT_BRIDGE, HYDROPHOBIC, METAL_COORDINATION}),
    }
)

CONDITION_NAMES: frozenset[str] = frozenset().union(*SCHEMA_CONDITION_NAMES.values())


def condition_names_for_schema(input_schema: str) -> frozenset[str]:
    """Return the condition keys and metadata for a checkpoint schema.

    Args:
        input_schema: Name of the checkpoint's representation schema.
    """
    names = SCHEMA_CONDITION_NAMES.get(input_schema)
    if names is None:
        supported = ", ".join(sorted(SCHEMA_CONDITION_NAMES))
        raise ValueError(f"Unsupported RFProteina input_schema {input_schema!r}; expected one of: {supported}")
    return names


def validate_conditions(fields: Mapping[str, object]) -> None:
    """Check the tensor condition interface without modifying or reading tensors.

    Args:
        fields: Tensorized model features. Conditions use ``condition_*``,
            ``mask_*`` or ``na_ss_*`` keys; other batch fields are untouched.

    Raises:
        ValueError: A condition key is not part of the interface.
        TypeError: A condition value is not a tensor.
    """
    unknown = sorted(
        name for name in fields if name.startswith(("condition_", "mask_", "na_ss_")) and name not in CONDITION_NAMES
    )
    if unknown:
        raise ValueError(f"Unsupported RFProteina condition fields: {', '.join(unknown)}")
    present = fields.keys() & CONDITION_NAMES
    if not present:
        return
    try:
        import torch
    except ImportError:
        torch = None
    for name in present:
        if torch is None or not torch.is_tensor(fields[name]):
            raise TypeError(f"RFProteina condition {name!r} must be a tensor.")
