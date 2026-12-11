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
"""Contracts for model-agnostic compatible batching, planning, and execution diagnostics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from bionemo_ir._torch.utils.auto_chunk import ChunkPolicy


@dataclass(frozen=True)
class BatchItemSpec:
    """Extracted shape and compatibility metadata for one featurized request row."""

    index: int
    record_id: str
    num_tokens: int
    num_atoms: int
    num_msa: int
    num_templates: int
    diffusion_samples: int
    compatibility_key: tuple[Any, ...]
    runtime_args: Mapping[str, Any]
    row: Mapping[str, Any]
    allow_batching: bool = True


@dataclass(frozen=True)
class BatchPlan:
    """One VRAM-admitted batch ready for execution."""

    items: tuple[BatchItemSpec, ...]
    target_tokens: int
    target_atoms: int
    padding_overhead: float
    predicted_bytes: int
    budget_bytes: int
    graph_pool_bytes: int = 0
    chunk_overrides: Mapping[str, ChunkPolicy] | None = None
    use_cuda_graphs: bool = True
    oversized: bool = False
    admission_reason: str = "ok"
    target_msa: int | None = None

    @property
    def batch_size(self) -> int:
        return len(self.items)


@dataclass(frozen=True)
class BatchItemError:
    """Per-item non-fatal postprocessing error returned from ``unbatch_outputs`` to isolate sibling items."""

    error: Exception
    traceback: str | None = None


@dataclass(frozen=True)
class BatchItemOutcome:
    """Result or terminal error of one request inside an executed batch."""

    item: BatchItemSpec
    output: Any = None
    error: str | None = None
    traceback: str | None = None
    batch_size: int = 1
    padding_overhead: float = 0.0
    oom_retries: int = 0
    used_eager_fallback: bool = False
    chunk_tier_used: int | None = None
    elapsed_s: float = 0.0


@dataclass
class BatchExecutionMetrics:
    """Cumulative batching, memory, OOM-recovery, and CUDA-graph telemetry."""

    batches_executed: int = 0
    requests_completed: int = 0
    requests_failed: int = 0
    batch_size_histogram: dict[int, int] = field(default_factory=dict)
    padding_overheads: list[float] = field(default_factory=list)
    oom_events: int = 0
    # Number of top-level batches that encountered CUDA OOM and recovered at least one item
    # (individual recovery actions are counted separately in eager_fallbacks/batch_splits/chunk_stepdowns).
    oom_recoveries: int = 0
    batch_splits: int = 0
    chunk_stepdowns: int = 0
    eager_fallbacks: int = 0
    peak_alloc_bytes: int = 0
    peak_reserved_bytes: int = 0
    graph_evictions: int = 0
    allocator_reclaims: int = 0

    def record_batch(self, batch_size: int, padding_overhead: float) -> None:
        self.batches_executed += 1
        self.batch_size_histogram[batch_size] = self.batch_size_histogram.get(batch_size, 0) + 1
        self.padding_overheads.append(padding_overhead)

    def to_dict(self) -> dict[str, Any]:
        mean_pad = (
            round(sum(self.padding_overheads) / len(self.padding_overheads), 4) if self.padding_overheads else 0.0
        )
        return {
            "batches_executed": self.batches_executed,
            "requests_completed": self.requests_completed,
            "requests_failed": self.requests_failed,
            "batch_size_histogram": dict(sorted(self.batch_size_histogram.items())),
            "mean_padding_overhead": mean_pad,
            "oom_events": self.oom_events,
            "oom_recoveries": self.oom_recoveries,
            "batch_splits": self.batch_splits,
            "chunk_stepdowns": self.chunk_stepdowns,
            "eager_fallbacks": self.eager_fallbacks,
            "peak_alloc_gb": round(self.peak_alloc_bytes / (1 << 30), 3),
            "peak_reserved_gb": round(self.peak_reserved_bytes / (1 << 30), 3),
            "graph_evictions": self.graph_evictions,
            "allocator_reclaims": self.allocator_reclaims,
        }


@runtime_checkable
class BatchAdapter(Protocol):
    """Model-specific hooks enabling true multi-input ``B > 1`` execution.

    Models without a registered ``BatchAdapter`` still run through the offline batch engine at
    ``B = 1`` and receive length ordering, VRAM admission, dynamic chunking, bounded graph
    caching, and bounded OOM recovery automatically.
    """

    model_family: str

    def describe_item(
        self,
        index: int,
        record_id: str,
        row: Mapping[str, Any],
        merged_runtime_args: Mapping[str, Any],
    ) -> BatchItemSpec:
        """Extract shape and compatibility metadata from one featurized row."""
        ...

    def max_beneficial_batch_size(self, spec: BatchItemSpec, configured_max: int) -> int:
        """Return the largest ``B <= configured_max`` that improves throughput for ``spec``."""
        ...

    def min_beneficial_batch_size(self, spec: BatchItemSpec) -> int:
        """Return the smallest ``B > 1`` worth batching for ``spec`` (packs fall back to ``B = 1`` below this)."""
        ...

    def collate_batch(
        self,
        items: Sequence[BatchItemSpec],
        *,
        target_tokens: int,
        target_atoms: int,
        target_msa: int | None = None,
    ) -> dict[str, Any]:
        """Pad and stack ``items`` into one ``B = len(items)`` feature dictionary."""
        ...

    def unbatch_outputs(
        self,
        batched_input: Mapping[str, Any],
        raw_output: Any,
        items: Sequence[BatchItemSpec],
        postprocessor: Any,
        *,
        all_samples: bool = False,
    ) -> list[Any]:
        """Slice ``raw_output`` back into one postprocessed output (or sample list) per item."""
        ...


@runtime_checkable
class BatchableEngine(Protocol):
    """Engine contract for VRAM-budgeted multi-input ``B > 1`` execution inside ``ProgramStage``."""

    @property
    def batch_adapter(self) -> BatchAdapter | None:
        """Return the model-specific :class:`BatchAdapter`, or ``None`` for ``B = 1`` fallback."""
        ...

    def execute_batch(
        self,
        items: Sequence[BatchItemSpec],
        batch_adapter: BatchAdapter,
        *,
        target_tokens: int,
        target_atoms: int,
        target_msa: int | None = None,
    ) -> list[Any]:
        """Execute one compatible batch and return one postprocessed output per item."""
        ...

    def readout_output(
        self,
        prepared: Any,
        output: Any,
        *,
        seed: int | None = None,
        what: str = "final",
    ) -> list[Any]:
        """Convert one raw engine output back into workflow candidates."""
        ...


__all__ = [
    "BatchAdapter",
    "BatchExecutionMetrics",
    "BatchItemError",
    "BatchItemOutcome",
    "BatchItemSpec",
    "BatchPlan",
    "BatchableEngine",
]
