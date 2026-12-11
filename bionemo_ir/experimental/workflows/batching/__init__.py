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
"""Memory-aware offline batching: config, planner, safe OOM executor, and checkpoint journal."""

from .checkpoint import CampaignCheckpointStore, CheckpointEntry
from .config import DEFAULT_TOKEN_BUCKETS, OfflineBatchConfig
from .contracts import (
    BatchableEngine,
    BatchAdapter,
    BatchExecutionMetrics,
    BatchItemError,
    BatchItemOutcome,
    BatchItemSpec,
    BatchPlan,
)
from .executor import BatchRunFn, SafeBatchExecutor, is_cuda_oom
from .planner import BatchPlanner, estimate_request_length, quadratic_padding_overhead, snap_to_bucket

__all__ = [
    "BatchAdapter",
    "BatchExecutionMetrics",
    "BatchItemError",
    "BatchItemOutcome",
    "BatchItemSpec",
    "BatchPlan",
    "BatchPlanner",
    "BatchRunFn",
    "BatchableEngine",
    "CampaignCheckpointStore",
    "CheckpointEntry",
    "DEFAULT_TOKEN_BUCKETS",
    "OfflineBatchConfig",
    "SafeBatchExecutor",
    "estimate_request_length",
    "is_cuda_oom",
    "quadratic_padding_overhead",
    "snap_to_bucket",
]
