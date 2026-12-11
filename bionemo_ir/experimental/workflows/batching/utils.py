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
"""Shared low-overhead helpers for workflow batching planners and model adapters."""

from __future__ import annotations

import atexit
import os
import threading
import traceback
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from bionemo_ir.experimental.workflows.batching.contracts import BatchItemError
from bionemo_ir.experimental.workflows.batching.executor import is_cuda_oom
from bionemo_ir.utils import is_device_fatal

_POOL_LOCK = threading.Lock()
_CPU_POOL: ThreadPoolExecutor | None = None


def align_up(value: int, multiple: int = 32) -> int:
    """Round ``value`` up to the nearest positive multiple of ``multiple``.

    Args:
        value: Integer size to align. Non-positive values clamp up to ``multiple``.
        multiple: Positive alignment stride.

    Returns:
        The smallest positive multiple of ``multiple`` greater than or equal to ``value``.
    """
    if value <= 0:
        return multiple
    return ((value + multiple - 1) // multiple) * multiple


def freeze_compat_value(value: Any) -> Any:
    """Convert nested mappings, lists, and sets into hashable compatibility-key tuples."""
    if isinstance(value, Mapping):
        return tuple(sorted((str(k), freeze_compat_value(v)) for k, v in value.items()))
    if isinstance(value, list | tuple):
        return tuple(freeze_compat_value(v) for v in value)
    if isinstance(value, set | frozenset):
        return tuple(sorted(freeze_compat_value(v) for v in value))
    if isinstance(value, int | float | str | bool | type(None)):
        return value
    return repr(value)


def resolve_by_prefix[T](
    name: str | None,
    table: Mapping[str, T],
    prefixes: Sequence[tuple[tuple[str, ...], str]],
    *,
    default: T | None = None,
    match_substring: bool = False,
) -> T | None:
    """Look up ``name`` in ``table`` by exact key first, then by declarative prefix/substring table.

    Args:
        name: Model or adapter identifier to resolve (stripped and lowercased). Returns ``default`` when empty or ``None``.
        table: Mapping from canonical target keys to resolved values.
        prefixes: Ordered sequence of ``(tokens, target_key)`` rules evaluated after exact lookup misses.
        default: Fallback value returned when ``name`` is empty or matches no key or rule.
        match_substring: When ``True``, match if any token in ``tokens`` occurs anywhere in the normalized name;
            when ``False``, match only when the normalized name starts with one of ``tokens``.

    Returns:
        The matched entry from ``table``, or ``default`` if no match is found.
    """
    if not name:
        return default
    key = name.strip().lower()
    if key in table:
        return table[key]
    for tokens, target in prefixes:
        if match_substring:
            if any(tok in key for tok in tokens):
                return table[target]
        elif key.startswith(tokens):
            return table[target]
    return default


def token_batch_cap(
    num_tokens: int,
    configured_max: int,
    tiers: Sequence[tuple[int, int]],
    *,
    allow_batching: bool = True,
    default: int = 1,
) -> int:
    """Return the beneficial batch cap from ascending ``(max_tokens, cap)`` tiers.

    For ``num_tokens`` above the last tier's ``max_tokens``, this helper returns
    ``min(configured_max, default)`` rather than rejecting the input.

    Args:
        num_tokens: Request length in tokens used to select a tier.
        configured_max: Upper bound configured on the batching policy.
        tiers: Ascending ``(max_tokens, cap)`` thresholds; the first tier with ``num_tokens <= max_tokens`` applies.
        allow_batching: When ``False``, forces batch size ``1`` regardless of tiers.
        default: Fallback cap used when ``num_tokens`` exceeds all entries in ``tiers``.

    Returns:
        The effective batch size cap, clamped to ``configured_max`` (or ``1`` when ``allow_batching`` is ``False``).
    """
    if not allow_batching:
        return 1
    for max_tok, cap in tiers:
        if num_tokens <= max_tok:
            return min(configured_max, cap)
    return min(configured_max, default)


def isolate_item_call(fn: Callable[[], Any]) -> Any:
    """Invoke ``fn()`` and wrap non-fatal errors in :class:`BatchItemError` while re-raising OOM/device faults.

    Args:
        fn: Zero-argument callable producing one per-item result.

    Returns:
        The return value of ``fn()``, or a :class:`BatchItemError` capturing the exception and traceback on
        non-fatal failure.
    """
    try:
        return fn()
    except Exception as exc:
        if is_device_fatal(exc) or is_cuda_oom(exc):
            raise
        return BatchItemError(error=exc, traceback=traceback.format_exc())


def shared_cpu_pool() -> ThreadPoolExecutor:
    """Return a process-wide lazy thread pool to avoid per-batch OS thread spawn/teardown overhead.

    Returns:
        The shared :class:`concurrent.futures.ThreadPoolExecutor` instance created on first use and registered
        for shutdown at process exit.
    """
    global _CPU_POOL
    if _CPU_POOL is None:
        with _POOL_LOCK:
            if _CPU_POOL is None:
                workers = min(8, max(2, os.cpu_count() or 4))
                _CPU_POOL = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="bioir-batch-cpu")
                atexit.register(_CPU_POOL.shutdown, wait=False)
    return _CPU_POOL


__all__ = [
    "align_up",
    "freeze_compat_value",
    "isolate_item_call",
    "resolve_by_prefix",
    "shared_cpu_pool",
    "token_batch_cap",
]
