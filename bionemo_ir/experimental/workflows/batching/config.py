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
"""Configuration for BioIR's memory-aware offline batch execution mode."""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, Field, field_validator

from bionemo_ir.experimental.workflows.programs.specs import NonBoolInt

DEFAULT_TOKEN_BUCKETS: tuple[int, ...] = (
    64,
    128,
    192,
    256,
    320,
    384,
    448,
    512,
    576,
    640,
    704,
    768,
    832,
    896,
    960,
    1024,
    1280,
    1536,
    1792,
    2048,
)


class OfflineBatchConfig(BaseModel):
    """Settings for memory-aware offline batching, VRAM admission, and OOM recovery.

    Attach to ``ExecutionSpec.batching`` (or pass ``batching=True`` for defaults) so existing
    ``build_workflow(config)`` callers opt into length clustering, VRAM-budgeted multi-input
    batching, bounded CUDA-graph caching, dynamic auto-chunking, and bounded OOM recovery
    without changing their request or output handling code.
    """

    model_config = ConfigDict(extra="forbid")

    vram_budget_fraction: float = Field(
        default=0.85,
        ge=0.1,
        le=0.98,
        description="Fraction of total device VRAM available to this worker when vram_budget_gb is unset.",
    )
    vram_budget_gb: float | None = Field(
        default=None,
        gt=0.0,
        description="Optional explicit VRAM ceiling in GiB (capped by physical device memory).",
    )
    reserve_vram_gb: float = Field(
        default=2.0,
        ge=0.0,
        description="Fixed VRAM headroom in GiB reserved for CUDA context, workspaces, and fragmentation.",
    )
    max_batch_size: NonBoolInt = Field(
        default=8,
        ge=1,
        description="Maximum number of compatible requests packed into a single GPU forward pass.",
    )
    window_size: NonBoolInt = Field(
        default=64,
        ge=1,
        description="Number of featurized requests inspected together to form compatible batches.",
    )
    atom_bucket_step: NonBoolInt | None = Field(
        default=None,
        gt=0,
        multiple_of=32,
        description="Optional Boltz-2 atom bucket width in atoms. Must be a multiple of the 32-atom query window.",
    )
    msa_buckets: tuple[NonBoolInt, ...] = Field(
        default=(128, 512, 1024, 2048),
        description="Boltz-2 MSA row buckets. An empty tuple keeps native depths.",
    )
    token_buckets: tuple[int, ...] = Field(
        default=DEFAULT_TOKEN_BUCKETS,
        description="Ascending token-length bucket anchors used to bound padding and CUDA-graph churn.",
    )
    max_padding_overhead: float = Field(
        default=0.25,
        ge=0.0,
        le=0.95,
        description="Maximum tolerated quadratic N^2 padding waste fraction when packing B > 1 requests.",
    )
    graph_cache_budget_gb: float | None = Field(
        default=None,
        gt=0.0,
        description="Shared CUDA-graph cache memory ceiling across all model regions; auto-scaled when None.",
    )
    dynamic_chunking: bool = Field(
        default=True,
        description="Dynamically select pair-row chunk sizes via chunk_scope when approaching the VRAM budget.",
    )
    oom_recovery: bool = Field(
        default=True,
        description="Recover from unexpected CUDA OOMs via bounded graph eviction, eager fallback, batch splitting, and chunk step-down.",
    )
    max_oom_retries: NonBoolInt = Field(
        default=6,
        ge=1,
        description="Maximum OOM recovery attempts per logical batch before recording a terminal failure.",
    )
    sort_by_length: bool = Field(
        default=True,
        description="Cluster requests by approximate sequence length before featurization to bound host RAM and graph churn.",
    )
    stream_writer: bool = Field(
        default=True,
        description="Flush completed GPU batches through the writer stage incrementally instead of buffering the entire run.",
    )
    safety_margin: float = Field(
        default=1.18,
        ge=1.0,
        le=3.0,
        description="Initial multiplicative safety margin applied to predicted activation memory.",
    )
    batching_max_tokens: NonBoolInt | None = Field(
        default=None,
        ge=1,
        description="Optional token length above which requests run at B = 1; defaults to model-specific heuristic.",
    )
    enable_bucket_padding_b1: bool = Field(
        default=False,
        description="When True, pad B = 1 requests to the enclosing token bucket for higher CUDA-graph reuse.",
    )
    concurrent_streams: NonBoolInt = Field(
        default=1,
        ge=1,
        le=8,
        description=(
            "Number of concurrent CUDA streams executing independent batches in parallel on one GPU "
            "(sharing one resident copy of model weights). Default 1 preserves serial execution."
        ),
    )
    concurrent_max_tokens: NonBoolInt = Field(
        default=1024,
        ge=64,
        description="Maximum target token length eligible for multi-stream concurrent execution; larger inputs run serially.",
    )

    @field_validator(
        "vram_budget_gb", "reserve_vram_gb", "graph_cache_budget_gb", "max_padding_overhead", "safety_margin"
    )
    @classmethod
    def _validate_finite(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError(f"expected a finite number, got {value!r}")
        return value

    @field_validator("token_buckets")
    @classmethod
    def _validate_buckets(cls, buckets: tuple[int, ...]) -> tuple[int, ...]:
        if not buckets:
            raise ValueError("token_buckets must contain at least one positive integer")
        if any(isinstance(b, bool) or b < 1 for b in buckets):
            raise ValueError(f"token_buckets entries must be positive integers, got {buckets!r}")
        sorted_unique = tuple(sorted(set(buckets)))
        if len(sorted_unique) != len(buckets):
            raise ValueError(f"token_buckets must not contain duplicates, got {buckets!r}")
        return sorted_unique

    @field_validator("msa_buckets")
    @classmethod
    def _validate_msa_buckets(cls, buckets: tuple[int, ...]) -> tuple[int, ...]:
        if any(b < 1 for b in buckets) or tuple(sorted(set(buckets))) != buckets:
            raise ValueError("msa_buckets must contain strictly increasing positive integers")
        return buckets

    def resolved_graph_cache_budget_bytes(self, effective_vram_budget_bytes: int) -> int:
        """Return the shared CUDA-graph cache budget in bytes."""
        if self.graph_cache_budget_gb is not None:
            return int(self.graph_cache_budget_gb * (1 << 30))
        # Cap at 6 GiB or 12% of usable VRAM so graph pools never crowd execution activations.
        return max(1 << 30, min(6 << 30, int(effective_vram_budget_bytes * 0.12)))


__all__ = ["DEFAULT_TOKEN_BUCKETS", "OfflineBatchConfig"]
