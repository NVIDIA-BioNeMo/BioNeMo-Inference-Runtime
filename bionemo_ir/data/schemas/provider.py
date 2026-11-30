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
"""Shared data schemas for batch evaluation providers (oracles and metrics)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

import numpy as np


class ProviderStatus(StrEnum):
    """Outcome of evaluating one provider request."""

    OK = "ok"
    UNSUPPORTED = "unsupported"
    FAILED = "failed"
    TIMEOUT = "timeout"
    SKIPPED = "skipped"


class ProviderRequest(Protocol):
    """Minimal request contract shared by batch providers."""

    @property
    def request_id(self) -> str:
        """Return the unique identifier for this request within a batch."""
        ...


@dataclass(frozen=True)
class ProviderResponse:
    """Base batch-evaluation result shared by oracle and metrics providers.

    Search and scoring consume only finite scalar entries in ``metrics`` from
    ``OK`` responses. ``output`` holds an optional provider-native or refined
    payload, and ``artifacts`` maps artifact names to paths or URIs.
    """

    request_id: str
    status: ProviderStatus
    metrics: Mapping[str, float] = field(default_factory=dict)
    output: object | None = None
    artifacts: Mapping[str, str] = field(default_factory=dict)
    error: str | None = None

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("request_id must not be empty")
        if not isinstance(self.status, ProviderStatus):
            raise TypeError(f"status must be ProviderStatus, got {type(self.status).__name__}")


@dataclass(frozen=True)
class MetricsRequest:
    """One candidate evaluation request for a :class:`~bionemo_ir.experimental.workflows.MetricsProvider`.

    Carries whatever structural, sequence, coordinate, reference, or conditioning
    data a candidate exposes, without forcing a lossy vocabulary conversion.

    Attributes:
        request_id: Unique identifier within a batch.
        structure: Candidate structure to evaluate (for example
            :class:`AnnotatedStructure`, Biotite ``AtomArray``,
            :class:`ResolvedStructure`, or :class:`FoldingOutput`).
        reference: Optional reference or input structure for motif RMSD or
            redesign comparison.
        sequence: Optional sequence string for sequence-based metrics.
        coords_ca: Optional ``[N, 3]`` C-alpha coordinates in ångströms.
        conditioning: Task conditioning record carried onto the candidate.
        metrics: The candidate's metrics so far, for a provider that ranks a batch by one of them or refines only
            its best candidates.
        tags: Optional labels attached to the request.
        metadata: Further fields for custom providers to read; the default mapper
            fills it with the candidate's whole payload.
    """

    request_id: str
    structure: object | None = None
    reference: object | None = None
    sequence: str | None = None
    coords_ca: np.ndarray | None = None
    conditioning: Mapping[str, object] = field(default_factory=dict)
    metrics: Mapping[str, float] = field(default_factory=dict)
    tags: tuple[str, ...] = ()
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("request_id must not be empty")
        if self.coords_ca is not None:
            coords = np.asarray(self.coords_ca)
            if coords.ndim != 2 or coords.shape[1] != 3:
                raise ValueError(f"coords_ca must have shape [N, 3], got {tuple(coords.shape)}")


@dataclass(frozen=True)
class MetricsResponse(ProviderResponse):
    """Result for one metrics-provider request.

    ``metrics`` carries scalar metrics consumed by search and reporting when
    ``status`` is :attr:`ProviderStatus.OK`. ``output`` optionally carries a
    refined structure or payload (for example after physical relaxation) when
    used with ``refine=True``.
    """


__all__ = [
    "MetricsRequest",
    "MetricsResponse",
    "ProviderRequest",
    "ProviderResponse",
    "ProviderStatus",
]
