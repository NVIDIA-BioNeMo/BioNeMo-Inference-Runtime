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

"""Domain-agnostic contracts for plug-and-play workflow data collectors.

A :class:`Collector` runs before an adapter's ``prep_stages`` to populate missing
inputs from external services, databases, or files. Its three-phase contract
(``plan -> fetch / afetch_batch -> apply``) lets :class:`CollectorStageUDF`
deduplicate lookups across rows, coalesce concurrent requests, serve cached
results, and bound remote concurrency without knowing anything about the domain.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import sys
import threading
from abc import ABC, abstractmethod
from collections import OrderedDict, deque
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from types import TracebackType
from typing import Any, Protocol, Self


@dataclass(frozen=True)
class CollectJob:
    """One deduplicatable, cache-addressable lookup planned by a :class:`Collector`.

    Attributes:
        kind: Operation name within the collector, such as ``"unpaired"``,
            ``"paired"``, ``"templates"``, ``"mmcif"``, or ``"pubchem_smiles"``.
        key: Hashable, canonical-JSON-serializable lookup key (for example a
            sequence string, tuple of sequences, PDB ID, or tuple of key-value
            pairs). Two jobs with the same ``(kind, key)`` within one collector
            share one remote fetch and one cache entry.
    """

    kind: str
    key: Hashable

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or not self.kind:
            raise ValueError(f"CollectJob.kind must be a non-empty string, got {self.kind!r}")
        try:
            hash(self.key)
        except TypeError as exc:
            raise TypeError(f"CollectJob.key must be hashable, got {type(self.key).__name__}") from exc


@dataclass(frozen=True)
class CacheCodec:
    """Serialization codec paired with a file extension for :class:`CollectorCache`.

    Attributes:
        extension: File extension without leading dot (for example ``"json"``, ``"txt"``, ``"bin"``).
        encode: Serialize a fetched result to ``bytes``.
        decode: Deserialize stored ``bytes`` back to the fetched result.
    """

    extension: str
    encode: Callable[[Any], bytes]
    decode: Callable[[bytes], Any]


def _encode_json(value: Any) -> bytes:
    return json.dumps(value).encode("utf-8")


def _decode_json(data: bytes) -> Any:
    return json.loads(data.decode("utf-8"))


def _encode_text(value: Any) -> bytes:
    if not isinstance(value, str):
        raise TypeError(f"TEXT_CODEC expects str, got {type(value).__name__}")
    return value.encode("utf-8")


def _decode_text(data: bytes) -> str:
    return data.decode("utf-8")


def _encode_bytes(value: Any) -> bytes:
    if isinstance(value, bytearray):
        return bytes(value)
    if not isinstance(value, bytes):
        raise TypeError(f"BYTES_CODEC expects bytes, got {type(value).__name__}")
    return value


def _decode_bytes(data: bytes) -> bytes:
    return data


JSON_CODEC = CacheCodec(extension="json", encode=_encode_json, decode=_decode_json)
TEXT_CODEC = CacheCodec(extension="txt", encode=_encode_text, decode=_decode_text)
BYTES_CODEC = CacheCodec(extension="bin", encode=_encode_bytes, decode=_decode_bytes)


class CollectorCache(Protocol):
    """Storage protocol for content-addressed collector cache backends."""

    def get(self, key: str, *, extension: str = "bin") -> bytes | None:
        """Return stored bytes for ``key`` or ``None`` on a miss."""
        ...

    def put(self, key: str, data: bytes, *, extension: str = "bin") -> None:
        """Store ``data`` under ``key``."""
        ...


class _FlightSlot:
    __slots__ = ("error", "event", "value")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.value: Any = None
        self.error: BaseException | None = None


class SingleFlight:
    """Thread-safe in-flight coalescer ensuring concurrent callers share one call per key."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._inflight: dict[Hashable, _FlightSlot] = {}

    def do[T](self, key: Hashable, fn: Callable[[], T]) -> tuple[bool, T]:
        """Run ``fn`` once for ``key``, returning ``(coalesced, result)``."""
        with self._lock:
            existing = self._inflight.get(key)
            if existing is None:
                slot = _FlightSlot()
                self._inflight[key] = slot
                owner = True
            else:
                slot = existing
                owner = False

        if not owner:
            slot.event.wait()
            if slot.error is not None:
                raise slot.error
            return True, slot.value

        try:
            value = fn()
            slot.value = value
            return False, value
        except BaseException as exc:
            slot.error = exc
            raise
        finally:
            slot.event.set()
            with self._lock:
                if self._inflight.get(key) is slot:
                    self._inflight.pop(key, None)


class SharedStore:
    """Thread-safe, bounded worker-local store shared across collectors in one stage.

    Collectors running in the same :class:`CollectorStageUDF` worker can share
    bounded in-memory caches (for example ColabFold result archives or downloaded
    RCSB mmCIF entries) and lazily constructed helper resources without leaking
    unbounded memory.

    Args:
        max_entries: Maximum LRU entries retained by :meth:`put`.
        max_bytes: Maximum approximate byte budget across LRU entries.
    """

    def __init__(self, *, max_entries: int = 128, max_bytes: int = 256 * 1024**2) -> None:
        if max_entries < 1:
            raise ValueError(f"max_entries must be positive, got {max_entries}")
        if max_bytes < 1:
            raise ValueError(f"max_bytes must be positive, got {max_bytes}")
        self._max_entries = max_entries
        self._max_bytes = max_bytes
        self._lock = threading.Lock()
        self._entries: OrderedDict[object, tuple[object, int]] = OrderedDict()
        self._total_bytes = 0
        self._resources: dict[object, object] = {}
        self._flight = SingleFlight()

    def get(self, key: object) -> object | None:
        """Return the cached value for ``key`` (refreshing LRU order), or ``None``."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            self._entries.move_to_end(key)
            return entry[0]

    def put(self, key: object, value: object, *, size_bytes: int | None = None) -> None:
        """Store ``value`` in the bounded LRU, evicting oldest entries as needed."""
        item_size = _estimate_size(value) if size_bytes is None else max(0, int(size_bytes))
        if item_size > self._max_bytes:
            return
        with self._lock:
            previous = self._entries.pop(key, None)
            if previous is not None:
                self._total_bytes -= previous[1]
            self._entries[key] = (value, item_size)
            self._total_bytes += item_size
            while self._entries and (len(self._entries) > self._max_entries or self._total_bytes > self._max_bytes):
                _, (_, evicted_size) = self._entries.popitem(last=False)
                self._total_bytes -= evicted_size

    def coalesce[T](self, key: Hashable, fn: Callable[[], T]) -> T:
        """Run ``fn`` once across concurrent threads sharing ``key``."""
        _, value = self._flight.do(key, fn)
        return value

    def get_or_fetch[T](
        self,
        key: Hashable,
        fn: Callable[[], T],
        *,
        size_bytes: Callable[[T], int] | int | None = None,
    ) -> T:
        """Return cached value for ``key``, or coalesce ``fn()`` and store its result."""
        cached = self.get(key)
        if cached is not None:
            return cached  # type: ignore[return-value]

        def _load() -> T:
            rechecked = self.get(key)
            if rechecked is not None:
                return rechecked  # type: ignore[return-value]
            value = fn()
            computed_size = size_bytes(value) if callable(size_bytes) else size_bytes
            self.put(key, value, size_bytes=computed_size)
            return value

        return self.coalesce(key, _load)

    def get_or_create[T](self, key: object, factory: Callable[[], T]) -> T:
        """Return a named shared resource, creating it once under lock if absent."""
        with self._lock:
            if key not in self._resources:
                self._resources[key] = factory()
            return self._resources[key]  # type: ignore[return-value]

    def substore(
        self,
        key: object,
        *,
        max_entries: int = 128,
        max_bytes: int = 256 * 1024**2,
    ) -> SharedStore:
        """Return a dedicated bounded child :class:`SharedStore` keyed under ``key``."""
        return self.get_or_create(key, lambda: SharedStore(max_entries=max_entries, max_bytes=max_bytes))

    def clear(self) -> None:
        """Clear all LRU entries and shared resource references."""
        with self._lock:
            self._entries.clear()
            self._total_bytes = 0
            self._resources.clear()


def _estimate_size(value: object) -> int:
    if isinstance(value, bytes | bytearray):
        return len(value)
    if isinstance(value, str):
        return len(value) if value.isascii() else sys.getsizeof(value)
    if isinstance(value, Mapping):
        return sum(_estimate_size(k) + _estimate_size(v) for k, v in value.items())
    if isinstance(value, list | tuple):
        return sum(_estimate_size(v) for v in value)
    return 64


class _Waiter:
    __slots__ = ("cancelled", "future", "granted", "loop", "returned")

    def __init__(self, loop: asyncio.AbstractEventLoop, future: asyncio.Future[None]) -> None:
        self.loop = loop
        self.future = future
        self.granted = False
        self.cancelled = False
        self.returned = False


def _complete_waiter(waiter: _Waiter) -> None:
    if not waiter.future.done():
        waiter.future.set_result(None)


class ConcurrencyLimiter:
    """Thread- and multi-event-loop-safe async concurrency limiter.

    Enforces a fixed permit cap across concurrent coroutines on the same event
    loop as well as across distinct threads/event loops sharing one worker,
    without blocking any event loop or thread-pool worker while waiting.

    When ``parent`` is provided, acquiring a permit acquires one slot from this
    limiter and one from ``parent`` in strict child-then-parent order so sibling
    limiters sharing one parent cannot deadlock.
    """

    def __init__(self, limit: int, *, parent: ConcurrencyLimiter | None = None) -> None:
        if limit < 1:
            raise ValueError(f"concurrency limit must be positive, got {limit}")
        self._limit = limit
        self._parent = parent
        self._available = limit
        self._lock = threading.Lock()
        self._waiters: deque[_Waiter] = deque()

    @property
    def limit(self) -> int:
        """Return the effective maximum concurrent permits enforced by this limiter."""
        return self._limit if self._parent is None else min(self._limit, self._parent.limit)

    @property
    def parent(self) -> ConcurrencyLimiter | None:
        """Return the optional parent limiter shared across collectors on the worker."""
        return self._parent

    async def _acquire_local(self) -> None:
        loop = asyncio.get_running_loop()
        with self._lock:
            if self._available > 0:
                self._available -= 1
                return
            waiter = _Waiter(loop, loop.create_future())
            self._waiters.append(waiter)
        try:
            await waiter.future
        except BaseException:
            should_release = False
            with self._lock:
                if waiter.granted and not waiter.returned:
                    waiter.returned = True
                    should_release = True
                else:
                    waiter.cancelled = True
                    with contextlib.suppress(ValueError):
                        self._waiters.remove(waiter)
            if should_release:
                self._release_local()
            raise

    def _release_local(self) -> None:
        while True:
            with self._lock:
                target: _Waiter | None = None
                while self._waiters:
                    candidate = self._waiters.popleft()
                    if candidate.cancelled or candidate.loop.is_closed():
                        continue
                    candidate.granted = True
                    target = candidate
                    break
                if target is None:
                    if self._available >= self._limit:
                        raise ValueError("ConcurrencyLimiter released more times than acquired")
                    self._available += 1
                    return
            try:
                target.loop.call_soon_threadsafe(_complete_waiter, target)
                return
            except RuntimeError:
                with self._lock:
                    if target.returned:
                        return
                    target.returned = True
                continue

    async def acquire(self) -> None:
        """Acquire one permit, suspending asynchronously until a permit is available."""
        await self._acquire_local()
        if self._parent is not None:
            try:
                await self._parent.acquire()
            except BaseException:
                self._release_local()
                raise

    def release(self) -> None:
        """Release one previously acquired permit."""
        try:
            if self._parent is not None:
                self._parent.release()
        finally:
            self._release_local()

    async def __aenter__(self) -> Self:
        await self.acquire()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exc_type, exc_value, traceback
        self.release()


@dataclass
class CollectorContext:
    """Worker-scoped context passed to :meth:`Collector.setup`.

    Attributes:
        shared: Thread-safe bounded store shared by every collector in the stage.
        cache: Stage cache backend, or ``None`` when caching is disabled.
        limiter: Worker-owned concurrency limiter enforcing ``max_concurrency``
            across concurrent calls on the worker, or ``None`` standalone.
    """

    shared: SharedStore = field(default_factory=SharedStore)
    cache: CollectorCache | None = None
    limiter: ConcurrencyLimiter | None = None


class Collector(ABC):
    """Abstract base class for plug-and-play external data collectors.

    Lifecycle on a worker:
        ``setup(context) -> [plan -> fetch / afetch_batch -> apply]* -> teardown()``

    Subclasses implement :meth:`plan`, :meth:`apply`, and either :meth:`fetch`
    (for single-job blocking lookups run concurrently by the stage) or
    :meth:`afetch_batch` (for native async clients or bulk server endpoints).
    """

    name: str = "collector"
    _concurrency_limiter: ConcurrencyLimiter | None = None

    def setup(self, context: CollectorContext) -> None:
        """Allocate optional worker-side resources (HTTP clients, pools, shared caches)."""
        self._concurrency_limiter = context.limiter

    def teardown(self) -> None:
        """Release resources owned by this collector."""
        self._concurrency_limiter = None
        return None

    @abstractmethod
    def plan(self, record: Any) -> Sequence[CollectJob]:
        """Inspect one raw request record and return the jobs it needs (empty if none).

        Args:
            record: Raw request payload from ``row["record"]``.
        """

    def fetch(self, job: CollectJob) -> Any:
        """Execute one lookup job (blocking; run on a worker thread pool by default).

        Args:
            job: Lookup job produced by :meth:`plan`.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement fetch() or override afetch_batch()")

    async def afetch_batch(
        self,
        jobs: Sequence[CollectJob],
        *,
        max_concurrency: int,
        limiter: ConcurrencyLimiter | None = None,
    ) -> dict[CollectJob, Any | Exception]:
        """Fetch cache-missed jobs concurrently.

        The default implementation delegates each job to :meth:`fetch` on a worker
        thread bounded by ``limiter`` when provided, otherwise the worker-owned
        limiter attached via :meth:`setup`, falling back to a local limiter of
        ``max_concurrency`` when invoked standalone.

        Subclasses backed by native async clients or bulk server APIs (such as
        SQL ``IN`` queries or batched gRPC) may override this method, and must
        accept ``limiter: ConcurrencyLimiter | None = None`` (or ``**kwargs``)
        and acquire it around each concurrent remote operation so overlapping
        calls share the worker concurrency cap.
        """
        cap = max(1, max_concurrency)
        active_limiter = limiter if limiter is not None else self._concurrency_limiter
        if active_limiter is None:
            active_limiter = ConcurrencyLimiter(cap)
        elif cap < active_limiter.limit:
            active_limiter = ConcurrencyLimiter(cap, parent=active_limiter)

        async def _run(job: CollectJob) -> Any | Exception:
            async with active_limiter:
                try:
                    return await asyncio.to_thread(self.fetch, job)
                except Exception as exc:  # noqa: BLE001 — apply() decides per-request fallback
                    return exc

        values = await asyncio.gather(*(_run(job) for job in jobs))
        return dict(zip(jobs, values, strict=True))

    @abstractmethod
    def apply(self, record: Any, results: Mapping[CollectJob, Any | Exception]) -> Any:
        """Write fetched results into ``record`` and return the enriched record.

        Args:
            record: The request record :meth:`plan` inspected.
            results: Mapping from each job returned by :meth:`plan` to its fetched
                value or raised ``Exception``.
        """

    def cache_identity(self) -> Mapping[str, Any] | None:
        """Return JSON-serializable settings that change results, or ``None`` to skip caching."""
        return None

    def is_valid_cached(self, job: CollectJob, value: Any) -> bool:
        """Return whether a cached ``value`` has the expected shape for ``job``."""
        del job, value
        return True

    def cache_codec(self, job: CollectJob) -> CacheCodec:
        """Return the :class:`CacheCodec` used to persist ``job`` results."""
        del job
        return JSON_CODEC

    def __enter__(self) -> Self:
        self.setup(CollectorContext())
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exc_type, exc_value, traceback
        self.teardown()


class CallableCollector(Collector):
    """Wrap plain Python callables as a :class:`Collector` for lightweight scripts and tests.

    Args:
        name: Stable collector name for diagnostics and cache keys.
        plan: Function ``record -> Sequence[CollectJob]``.
        fetch: Function ``CollectJob -> result``.
        apply: Function ``(record, results) -> enriched_record``.
        identity: Optional static cache identity mapping; ``None`` disables caching.
        validate_cached: Optional predicate ``(job, value) -> bool``.
        codec: Cache codec used when ``identity`` is set.
    """

    def __init__(
        self,
        name: str,
        *,
        plan: Callable[[Any], Sequence[CollectJob]],
        fetch: Callable[[CollectJob], Any],
        apply: Callable[[Any, Mapping[CollectJob, Any | Exception]], Any],
        identity: Mapping[str, Any] | None = None,
        validate_cached: Callable[[CollectJob, Any], bool] | None = None,
        codec: CacheCodec = JSON_CODEC,
    ) -> None:
        if not name:
            raise ValueError("collector name must not be empty")
        self.name = name
        self._plan = plan
        self._fetch = fetch
        self._apply = apply
        self._identity = dict(identity) if identity is not None else None
        self._validate_cached = validate_cached
        self._codec = codec

    def plan(self, record: Any) -> Sequence[CollectJob]:
        return self._plan(record)

    def fetch(self, job: CollectJob) -> Any:
        return self._fetch(job)

    def apply(self, record: Any, results: Mapping[CollectJob, Any | Exception]) -> Any:
        return self._apply(record, results)

    def cache_identity(self) -> Mapping[str, Any] | None:
        return self._identity

    def is_valid_cached(self, job: CollectJob, value: Any) -> bool:
        if self._validate_cached is None:
            return True
        return self._validate_cached(job, value)

    def cache_codec(self, job: CollectJob) -> CacheCodec:
        del job
        return self._codec


__all__ = [
    "BYTES_CODEC",
    "JSON_CODEC",
    "TEXT_CODEC",
    "CacheCodec",
    "CallableCollector",
    "CollectJob",
    "Collector",
    "CollectorCache",
    "CollectorContext",
    "ConcurrencyLimiter",
    "SharedStore",
    "SingleFlight",
]
