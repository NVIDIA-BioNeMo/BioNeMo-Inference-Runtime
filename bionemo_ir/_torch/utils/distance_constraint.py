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
"""Canonical 5-channel distance-constraint pair tensor builder and validator.

Mirrors upstream ``opendde/data/constraint/distance_constraint.py`` (v2.0.0) using only
pure ``torch``/``numpy``/``math`` so shared constraint embedders and model modules never
pull in pipeline extras or create cross-model reverse imports.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch

MAX_DISTANCE_ANGSTROM = 32.0
N_DISTANCE_CONSTRAINT_CHANNELS = 5

PairTokenConstraint = tuple[Sequence[int], Sequence[int], float, float]
SiteTokenConstraint = tuple[Sequence[int], Sequence[int], float]


class ConstraintInputError(ValueError):
    """Raised when a distance-constraint specification or tensor is malformed."""


def validate_distance_constraint_tensor(
    distance: torch.Tensor,
    *,
    name: str = "distance_constraint",
) -> torch.Tensor:
    """Validate and return the canonical normalized distance-constraint tensor.

    Args:
        distance: Floating-point tensor of shape ``[..., N_token, N_token, 5]`` holding
            ``(pair_present, pair_min_norm, pair_max_norm, site_present, site_max_norm)``.
        name: Label included in error messages.

    Returns:
        ``distance`` unchanged, preserving device, dtype, and autograd semantics.
    """
    if not isinstance(distance, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if (
        distance.ndim < 3
        or distance.shape[-3] != distance.shape[-2]
        or distance.shape[-1] != N_DISTANCE_CONSTRAINT_CHANNELS
    ):
        raise ValueError(
            f"{name} must have shape [..., N_token, N_token, "
            f"{N_DISTANCE_CONSTRAINT_CHANNELS}]; got {tuple(distance.shape)}"
        )
    if not torch.is_floating_point(distance):
        raise TypeError(f"{name} must use a floating dtype")
    if not torch.isfinite(distance).all():
        raise ValueError(f"{name} must contain only finite values")

    pair_present_value = distance[..., 0]
    site_present_value = distance[..., 3]
    for channel_name, present in (
        ("pair_present", pair_present_value),
        ("site_present", site_present_value),
    ):
        if torch.any((present != 0) & (present != 1)):
            raise ValueError(f"{name} {channel_name} must be binary")

    normalized_bounds = distance[..., (1, 2, 4)]
    if torch.any((normalized_bounds < 0) | (normalized_bounds > 1)):
        raise ValueError(f"{name} normalized bounds must lie in [0, 1]")

    pair_present = pair_present_value.bool()
    site_present = site_present_value.bool()
    pair_min = distance[..., 1]
    pair_max = distance[..., 2]
    site_max = distance[..., 4]

    if torch.any(pair_present & (pair_min > pair_max)):
        raise ValueError(f"{name} pair distance constraints require min_distance <= max_distance")
    if torch.any(pair_present & (pair_max <= 0)):
        raise ValueError(f"{name} pair distance max_distance must be positive")
    if torch.any(site_present & (site_max <= 0)):
        raise ValueError(f"{name} site distance max_distance must be positive")

    if torch.any(~pair_present & ((pair_min != 0) | (pair_max != 0))):
        raise ValueError(f"{name} pair distance bounds must be zero without pair_present")
    if torch.any(~site_present & (site_max != 0)):
        raise ValueError(f"{name} site_max_norm must be zero without site_present")

    if torch.any(torch.diagonal(pair_present, dim1=-2, dim2=-1)):
        raise ValueError(f"{name} pair distance constraints must not target a token itself")
    if not torch.equal(pair_present, pair_present.transpose(-1, -2)):
        raise ValueError(f"{name} pair distance presence must be symmetric")
    for channel, channel_name in (
        (pair_min, "pair_min_norm"),
        (pair_max, "pair_max_norm"),
    ):
        if not torch.equal(channel, channel.transpose(-1, -2)):
            raise ValueError(f"{name} pair distance {channel_name} must be symmetric")

    if torch.any(torch.diagonal(site_present, dim1=-2, dim2=-1)):
        raise ValueError(f"{name} site distance source and site tokens must be disjoint")

    # Every active source edge into one site token represents the same logical site
    # condition and must carry one shared threshold.
    if distance.shape[-2] > 0:
        active_site_column = site_present.any(dim=-2)
        minimum = torch.where(site_present, site_max, torch.inf).amin(dim=-2)
        maximum = torch.where(site_present, site_max, -torch.inf).amax(dim=-2)
        if torch.any(active_site_column & (minimum != maximum)):
            raise ValueError(f"{name} all sources of one site token must share one max_distance")

    return distance


def _validate_distance(value: object, *, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
        raise ValueError(f"{field_name} must be a finite number")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{field_name} must be a finite number")
    return numeric


def _validated_token_indices(indices: Sequence[int], *, n_token: int, name: str) -> list[int]:
    if not indices:
        raise ConstraintInputError(f"{name} must select at least one token")
    normalized: list[int] = []
    for index in indices:
        if isinstance(index, bool) or not isinstance(index, int | np.integer):
            raise ConstraintInputError(f"{name} token indices must be integers")
        int_index = int(index)
        if int_index < 0 or int_index >= n_token:
            raise ConstraintInputError(f"{name} token index {int_index} is outside [0, {n_token})")
        normalized.append(int_index)
    return sorted(set(normalized))


def _validated_bound(value: object, *, name: str, allow_zero: bool) -> float:
    try:
        numeric = _validate_distance(value, field_name=name)
    except ValueError as exc:
        raise ConstraintInputError(str(exc)) from exc
    lower_bound_invalid = numeric < 0 if allow_zero else numeric <= 0
    if lower_bound_invalid or numeric > MAX_DISTANCE_ANGSTROM:
        interval = "[0" if allow_zero else "(0"
        raise ConstraintInputError(f"{name} must lie within {interval}, {MAX_DISTANCE_ANGSTROM}] Å")
    return numeric


def build_distance_constraint_tensor(
    n_token: int,
    *,
    pair_constraints: Sequence[PairTokenConstraint] = (),
    site_constraints: Sequence[SiteTokenConstraint] = (),
) -> torch.Tensor:
    """Build the canonical ``[n_token, n_token, 5]`` float32 distance-constraint tensor.

    Args:
        n_token: Number of residue tokens.
        pair_constraints: Sequence of ``(left_tokens, right_tokens, min_distance, max_distance)``.
        site_constraints: Sequence of ``(source_tokens, site_tokens, max_distance)``.

    Returns:
        Validated ``[n_token, n_token, 5]`` float32 tensor.
    """
    if isinstance(n_token, bool) or not isinstance(n_token, int) or n_token < 0:
        raise ConstraintInputError("n_token must be a non-negative integer")
    feature = torch.zeros((n_token, n_token, N_DISTANCE_CONSTRAINT_CHANNELS), dtype=torch.float32)

    pair_bounds: dict[tuple[int, int], tuple[float, float]] = {}
    for spec_index, (left_raw, right_raw, min_raw, max_raw) in enumerate(pair_constraints):
        left = _validated_token_indices(left_raw, n_token=n_token, name=f"pair_constraints[{spec_index}].left")
        right = _validated_token_indices(right_raw, n_token=n_token, name=f"pair_constraints[{spec_index}].right")
        min_distance = _validated_bound(min_raw, name="minDistance", allow_zero=True)
        max_distance = _validated_bound(max_raw, name="maxDistance", allow_zero=False)
        if min_distance > max_distance:
            raise ConstraintInputError("minDistance must be less than or equal to maxDistance")
        for row in left:
            for col in right:
                for key in ((row, col), (col, row)):
                    existing = pair_bounds.get(key)
                    merged_min = min_distance if existing is None else max(existing[0], min_distance)
                    merged_max = max_distance if existing is None else min(existing[1], max_distance)
                    if merged_min > merged_max:
                        raise ConstraintInputError(
                            f"overlapping pair_distance constraints have an empty distance intersection for token pair {key}"
                        )
                    pair_bounds[key] = (merged_min, merged_max)

    for (row, col), (min_distance, max_distance) in pair_bounds.items():
        feature[row, col, 0] = 1.0
        feature[row, col, 1] = min_distance / MAX_DISTANCE_ANGSTROM
        feature[row, col, 2] = max_distance / MAX_DISTANCE_ANGSTROM

    claimed_site_tokens: set[int] = set()
    for spec_index, (source_raw, site_raw, max_raw) in enumerate(site_constraints):
        source = _validated_token_indices(source_raw, n_token=n_token, name=f"site_constraints[{spec_index}].source")
        site = _validated_token_indices(site_raw, n_token=n_token, name=f"site_constraints[{spec_index}].site")
        overlapping_tokens = sorted(set(source).intersection(site))
        if overlapping_tokens:
            raise ConstraintInputError(
                "site_distance source and site selections must be disjoint; "
                f"overlapping token indices: {overlapping_tokens}"
            )
        repeated_site_tokens = sorted(claimed_site_tokens.intersection(site))
        if repeated_site_tokens:
            raise ConstraintInputError(
                "one site token cannot belong to multiple independent site_distance constraints; "
                f"repeated token indices: {repeated_site_tokens}"
            )
        claimed_site_tokens.update(site)
        max_distance = _validated_bound(max_raw, name="maxDistance", allow_zero=False)
        source_indices = torch.as_tensor(source, dtype=torch.long).unsqueeze(1)
        site_indices = torch.as_tensor(site, dtype=torch.long).unsqueeze(0)
        feature[source_indices, site_indices, 3] = 1.0
        feature[source_indices, site_indices, 4] = max_distance / MAX_DISTANCE_ANGSTROM

    return validate_distance_constraint_tensor(feature)
