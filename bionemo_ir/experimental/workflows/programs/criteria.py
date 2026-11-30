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
"""Checkpoint reward aggregation and threshold evaluation for search programs."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from statistics import fmean
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

#: Key under which aggregated checkpoint reward is published on ``candidate.metrics``.
SEARCH_REWARD_KEY = "search.reward"

_REDUCERS: dict[str, Callable[[Sequence[float]], float]] = {
    "min_of": min,
    "max_of": max,
    "mean_of": fmean,
}


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(float(value))


class ClipBounds(BaseModel):
    """Inclusive bounds applied to a metric before normalizing and weighting."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    min: float | None = Field(default=None, description="Lower clip bound.")
    max: float | None = Field(default=None, description="Upper clip bound.")

    @model_validator(mode="after")
    def _validate_bounds(self) -> ClipBounds:
        if self.min is None and self.max is None:
            raise ValueError("clip must set min and/or max")
        for label, bound in (("min", self.min), ("max", self.max)):
            if bound is not None and not _is_finite_number(bound):
                raise ValueError(f"clip {label} must be a finite number, got {bound!r}")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError(f"clip min ({self.min}) must not exceed max ({self.max})")
        return self

    def apply(self, value: float) -> float:
        """Clamp ``value`` to ``[min, max]``."""
        clipped = float(value)
        if self.min is not None:
            clipped = max(clipped, float(self.min))
        if self.max is not None:
            clipped = min(clipped, float(self.max))
        return clipped


class RewardTerm(BaseModel):
    """One weighted term of a checkpoint reward: ``weight * (clip(metric) / normalize_by)``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    weight: float = Field(default=1.0, description="Multiplier; negative values minimize the metric.")
    clip: ClipBounds | None = Field(default=None, description="Optional bounds applied before normalization.")
    normalize_by: float = Field(default=1.0, description="Positive scale divisor applied after clipping.")

    @model_validator(mode="after")
    def _validate_term(self) -> RewardTerm:
        if not _is_finite_number(self.weight):
            raise ValueError(f"reward weight must be a finite number, got {self.weight!r}")
        if not _is_finite_number(self.normalize_by) or float(self.normalize_by) <= 0.0:
            raise ValueError(f"reward normalize_by must be positive and finite, got {self.normalize_by!r}")
        return self


class ThresholdSpec(BaseModel):
    """Raw-metric threshold for ``continuation_criteria`` and ``save_criteria``.

    Supports direct bounds on the outer key or reduction (``min_of`` / ``max_of`` / ``mean_of``)
    over a list of metric keys before thresholding.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    min: float | None = Field(default=None, description="Inclusive lower bound (>=).")
    max: float | None = Field(default=None, description="Inclusive upper bound (<=).")
    min_exclusive: float | None = Field(default=None, description="Strict lower bound (>).")
    max_exclusive: float | None = Field(default=None, description="Strict upper bound (<).")
    min_of: tuple[str, ...] | None = Field(default=None, description="Take minimum over these keys before bounding.")
    max_of: tuple[str, ...] | None = Field(default=None, description="Take maximum over these keys before bounding.")
    mean_of: tuple[str, ...] | None = Field(default=None, description="Take mean over these keys before bounding.")

    @model_validator(mode="after")
    def _validate_threshold(self) -> ThresholdSpec:
        reducers = [name for name in _REDUCERS if getattr(self, name) is not None]
        if len(reducers) > 1:
            raise ValueError(f"threshold carries more than one of {sorted(_REDUCERS)}: {reducers}")
        if reducers:
            keys = getattr(self, reducers[0])
            if not keys or any(not isinstance(k, str) or not k for k in keys):
                raise ValueError(f"threshold '{reducers[0]}' must be a non-empty list of metric keys")
        for label in ("min", "max", "min_exclusive", "max_exclusive"):
            bound = getattr(self, label)
            if bound is not None and not _is_finite_number(bound):
                raise ValueError(f"threshold {label} must be finite, got {bound!r}")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError(f"threshold min ({self.min}) must not exceed max ({self.max})")
        return self

    def resolved_keys(self, label: str) -> tuple[str, ...]:
        """Return metric keys read by this threshold (either ``(label,)`` or the reducer's list)."""
        for name in _REDUCERS:
            keys = getattr(self, name)
            if keys is not None:
                return tuple(keys)
        return (label,)

    def passes(self, label: str, metrics: Mapping[str, float]) -> bool:
        """Return whether ``metrics`` satisfies every configured bound (missing/non-finite fails)."""
        keys = self.resolved_keys(label)
        values: list[float] = []
        for key in keys:
            val = metrics.get(key)
            if not _is_finite_number(val):
                return False
            values.append(float(val))
        reducer_name = next((name for name in _REDUCERS if getattr(self, name) is not None), None)
        value = values[0] if reducer_name is None else _REDUCERS[reducer_name](values)
        if self.min is not None and value < self.min:
            return False
        if self.max is not None and value > self.max:
            return False
        if self.min_exclusive is not None and not value > self.min_exclusive:
            return False
        if self.max_exclusive is not None and not value < self.max_exclusive:
            return False
        return True


def coerce_reward_map(raw: Mapping[str, RewardTerm | Mapping[str, Any]]) -> dict[str, RewardTerm]:
    """Normalize a mapping of metric keys to :class:`RewardTerm` values."""
    out: dict[str, RewardTerm] = {}
    for key, term in raw.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"reward key must be a non-empty string, got {key!r}")
        out[key] = term if isinstance(term, RewardTerm) else RewardTerm.model_validate(term)
    return out


def coerce_thresholds(raw: Mapping[str, ThresholdSpec | Mapping[str, Any]]) -> dict[str, ThresholdSpec]:
    """Normalize a mapping of labels/metric keys to :class:`ThresholdSpec` values."""
    out: dict[str, ThresholdSpec] = {}
    for key, spec in raw.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"threshold key must be a non-empty string, got {key!r}")
        out[key] = spec if isinstance(spec, ThresholdSpec) else ThresholdSpec.model_validate(spec)
    return out


def required_threshold_keys(thresholds: Mapping[str, ThresholdSpec]) -> set[str]:
    """Return every metric key required across ``thresholds``."""
    return {key for label, spec in thresholds.items() for key in spec.resolved_keys(label)}


def compute_reward(metrics: Mapping[str, float], terms: Mapping[str, RewardTerm]) -> float:
    """Aggregate ``metrics`` according to ``terms``, returning ``-inf`` when any nonzero term is invalid.

    An empty mapping returns ``0.0`` (preserving input order on tie-breaking). Raw ``metrics`` are
    never mutated.
    """
    total = 0.0
    for key, term in terms.items():
        if term.weight == 0.0:
            continue
        raw_val = metrics.get(key)
        if not _is_finite_number(raw_val):
            return float("-inf")
        clipped = term.clip.apply(float(raw_val)) if term.clip is not None else float(raw_val)
        total += (float(term.weight) / float(term.normalize_by)) * clipped
    return total


def evaluate_thresholds(
    metrics_list: Sequence[Mapping[str, float]],
    thresholds: Mapping[str, ThresholdSpec],
    *,
    context: str = "criteria",
) -> list[bool]:
    """Evaluate ``thresholds`` over a candidate pool, rejecting keys absent from the entire pool."""
    if not thresholds:
        return [True] * len(metrics_list)
    required = required_threshold_keys(thresholds)
    present_in_pool = {key for entry in metrics_list for key in entry}
    if missing := required - present_in_pool:
        raise ValueError(f"{context} requests metrics absent from every candidate: {sorted(missing)}")
    return [all(spec.passes(label, metrics) for label, spec in thresholds.items()) for metrics in metrics_list]


__all__ = [
    "SEARCH_REWARD_KEY",
    "ClipBounds",
    "RewardTerm",
    "ThresholdSpec",
    "coerce_reward_map",
    "coerce_thresholds",
    "compute_reward",
    "evaluate_thresholds",
    "required_threshold_keys",
]
