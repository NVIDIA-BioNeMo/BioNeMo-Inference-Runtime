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

"""Unit tests for the domain-agnostic collector core: contracts, cache, registry, and CollectorStageUDF."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from bionemo_ir.data.columns import INFERENCE_ERROR_COLUMN, STAGE_TIMING_COLUMN
from bionemo_ir.experimental.workflows.collectors import (
    BYTES_CODEC,
    JSON_CODEC,
    TEXT_CODEC,
    CallableCollector,
    CollectJob,
    Collector,
    CollectorContext,
    CollectorSpecBase,
    ConcurrencyLimiter,
    DiskCollectorCache,
    SharedStore,
    canonical_json,
    collector_kinds,
    job_cache_key,
    register_collector_spec,
)
from bionemo_ir.experimental.workflows.collectors.registry import _COLLECTOR_SPECS, _resolve_collector_spec
from bionemo_ir.experimental.workflows.stage import (
    DEFAULT_COLLECTOR_BATCH_SIZE,
    CollectorStage,
    CollectorStageConfig,
    CollectorStageUDF,
    StatefulStageUDF,
)


def _run_udf(udf: CollectorStageUDF, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    batch = {k: [r.get(k) for r in rows] for k in {key for r in rows for key in r}}

    async def _go() -> list[dict[str, Any]]:
        out_batches = [chunk async for chunk in udf(batch)]
        assert len(out_batches) == 1
        return udf._unpack_rows_from_batch(out_batches[0])

    return asyncio.run(_go())


# ---------------------------------------------------------------------------
# CollectJob, Codecs, Canonical Keys, Disk Cache, and SharedStore
# ---------------------------------------------------------------------------


def test_collect_job_accepts_general_hashable_keys_and_rejects_invalid() -> None:
    assert CollectJob("pdb", "1abc").key == "1abc"
    assert CollectJob("pair", ("AAA", "BBB")).key == ("AAA", "BBB")
    assert CollectJob("smiles", (123, frozenset({"a", "b"}))).kind == "smiles"
    with pytest.raises(ValueError, match="non-empty string"):
        CollectJob("", "x")
    with pytest.raises(TypeError, match="hashable"):
        CollectJob("bad", ["unhashable"])  # type: ignore[arg-type]


def test_codecs_round_trip_and_type_check() -> None:
    assert JSON_CODEC.decode(JSON_CODEC.encode({"a": [1, 2]})) == {"a": [1, 2]}
    assert TEXT_CODEC.decode(TEXT_CODEC.encode("hello\n")) == "hello\n"
    assert BYTES_CODEC.decode(BYTES_CODEC.encode(b"\x00\x01")) == b"\x00\x01"
    with pytest.raises(TypeError):
        TEXT_CODEC.encode(123)
    with pytest.raises(TypeError):
        BYTES_CODEC.encode("not-bytes")


def test_canonical_json_and_job_cache_key_are_deterministic() -> None:
    k1 = job_cache_key("c", {"b": 2, "a": 1}, CollectJob("op", ("x", "y")))
    k2 = job_cache_key("c", {"a": 1, "b": 2}, CollectJob("op", ("x", "y")))
    k3 = job_cache_key("c", {"a": 1, "b": 2}, CollectJob("op", ("y", "x")))
    assert k1 == k2
    assert k1 != k3
    assert canonical_json((1, 2)) != canonical_json([1, 2])
    assert canonical_json((1, 2)) != canonical_json({"__tuple__": [1, 2]})
    assert canonical_json([1, 2]) != canonical_json({"__list__": [1, 2]})
    assert canonical_json({1, 2}) != canonical_json({"__set__": [1, 2]})
    assert canonical_json({"a": 1}) != canonical_json({"__mapping__": {"a": 1}})
    assert canonical_json(frozenset({"b", "a"})) == canonical_json({"a", "b"})

    job = CollectJob("op", "k")
    assert job_cache_key("c", {"params": (1, 2)}, job) != job_cache_key("c", {"params": {"__tuple__": [1, 2]}}, job)
    assert job_cache_key("c", {"params": frozenset({"a", "b"})}, job) != job_cache_key(
        "c", {"params": {"__set__": ["a", "b"]}}, job
    )


def test_disk_collector_cache_atomic_write_and_extensions(tmp_path: Path) -> None:
    cache = DiskCollectorCache(tmp_path)
    assert cache.enabled
    assert cache.get("abcdef0123", extension="txt") is None
    cache.put("abcdef0123", b">q\nACDE\n", extension="txt")
    assert cache.get("abcdef0123", extension="txt") == b">q\nACDE\n"
    assert (tmp_path / "ab" / "abcdef0123.txt").is_file()
    assert not list((tmp_path / "ab").glob("*.tmp"))

    disabled = DiskCollectorCache(None)
    assert not disabled.enabled
    disabled.put("abcdef0123", b"x")
    assert disabled.get("abcdef0123") is None


def test_shared_store_lru_eviction_and_get_or_create() -> None:
    store = SharedStore(max_entries=2, max_bytes=10)
    store.put("k1", b"12345")
    store.put("k2", b"67890")
    assert store.get("k1") == b"12345"  # refresh k1
    store.put("k3", b"abcde")  # evicts k2
    assert store.get("k2") is None
    assert store.get("k1") == b"12345"
    assert store.get("k3") == b"abcde"

    # Single item larger than max_bytes is skipped rather than clearing everything.
    store.put("huge", b"x" * 100)
    assert store.get("huge") is None

    created = 0

    def make() -> object:
        nonlocal created
        created += 1
        return object()

    a = store.get_or_create("svc", make)
    b = store.get_or_create("svc", make)
    assert a is b
    assert created == 1
    store.clear()
    assert store.get("k1") is None


# ---------------------------------------------------------------------------
# Registry & CollectorStageConfig validation
# ---------------------------------------------------------------------------


def test_collector_registry_resolution_and_validation() -> None:
    assert "msa" in collector_kinds()
    assert "templates" in collector_kinds()

    @register_collector_spec
    class _DummyCollectorSpec(CollectorSpecBase):
        kind: Literal["_test_dummy"] = "_test_dummy"
        tag: str = "v1"

        def build(self) -> Collector:
            return CallableCollector(
                "_test_dummy",
                plan=lambda _r: (),
                fetch=lambda _j: None,
                apply=lambda r, _res: r,
            )

    try:
        # Re-registering same class is a no-op.
        register_collector_spec(_DummyCollectorSpec)
        assert isinstance(_resolve_collector_spec("_test_dummy"), _DummyCollectorSpec)
        assert _resolve_collector_spec({"kind": "_test_dummy", "tag": "v2"}).tag == "v2"

        with pytest.raises(ValueError, match="already registered"):

            @register_collector_spec
            class _ConflictSpec(CollectorSpecBase):
                kind: Literal["_test_dummy"] = "_test_dummy"

                def build(self) -> Collector:
                    raise NotImplementedError

        with pytest.raises(TypeError, match="must subclass CollectorSpecBase"):

            class _WrongBaseSpec(BaseModel):
                kind: Literal["_wrong_base"] = "_wrong_base"

            register_collector_spec(_WrongBaseSpec)  # type: ignore[type-var]

        with pytest.raises(ValueError, match="WorkflowConfig.plugins"):
            _resolve_collector_spec({"kind": "nonexistent_kind_xyz"})
    finally:
        _COLLECTOR_SPECS.pop("_test_dummy", None)


def test_collector_stage_config_validation() -> None:
    cfg = CollectorStageConfig()
    assert cfg.batch_size == DEFAULT_COLLECTOR_BATCH_SIZE == 32
    assert cfg.max_concurrency == 8

    with pytest.raises(ValidationError, match="compute_by_rows=False"):
        CollectorStageConfig(compute_by_rows=False)
    with pytest.raises(ValidationError, match="bool"):
        CollectorStageConfig(max_concurrency=True)
    with pytest.raises(ValidationError, match="positive integer"):
        CollectorStageConfig(batch_size=0)


# ---------------------------------------------------------------------------
# CollectorStageUDF: dedup, ordering, bulk afetch_batch, concurrency, cache,
# coalescing, error isolation, and typed-record preservation
# ---------------------------------------------------------------------------


def test_collector_stage_dedup_chaining_timing_and_lifecycle(tmp_path: Path) -> None:
    events: list[str] = []
    fetch_calls: list[CollectJob] = []

    class _FirstCollector(Collector):
        name = "first"

        def setup(self, context: CollectorContext) -> None:
            events.append("first.setup")
            context.shared.put("token", "shared-ok")

        def teardown(self) -> None:
            events.append("first.teardown")

        def cache_identity(self) -> Mapping[str, Any]:
            return {"v": 1}

        def plan(self, record: Any) -> Sequence[CollectJob]:
            return [CollectJob("lookup", record["key"])]

        def fetch(self, job: CollectJob) -> Any:
            fetch_calls.append(job)
            return f"val:{job.key}"

        def apply(self, record: Any, results: Mapping[CollectJob, Any | Exception]) -> Any:
            record["first"] = results[CollectJob("lookup", record["key"])]
            return record

    class _SecondCollector(Collector):
        name = "second"

        def setup(self, context: CollectorContext) -> None:
            self._token = context.shared.get("token")
            events.append("second.setup")

        def teardown(self) -> None:
            events.append("second.teardown")

        def plan(self, record: Any) -> Sequence[CollectJob]:
            # Sees record enriched by _FirstCollector!
            return [CollectJob("derive", record["first"])]

        def fetch(self, job: CollectJob) -> Any:
            return f"{job.key}|{self._token}"

        def apply(self, record: Any, results: Mapping[CollectJob, Any | Exception]) -> Any:
            record["second"] = results[CollectJob("derive", record["first"])]
            return record

    udf = CollectorStageUDF(collectors=[_FirstCollector(), _SecondCollector()], cache_dir=tmp_path)
    assert events == ["first.setup", "second.setup"]

    rows = [
        {
            "record": {"input_id": f"r{i}", "key": "A" if i % 2 == 0 else "B"},
            StatefulStageUDF.RECORD_ID_IN_BATCH_COLUMN: f"r{i}",
        }
        for i in range(4)
    ]
    out = _run_udf(udf, rows)
    # Only 2 unique keys fetched across 4 rows.
    assert len(fetch_calls) == 2
    assert [r["record"]["second"] for r in out] == [
        "val:A|shared-ok",
        "val:B|shared-ok",
        "val:A|shared-ok",
        "val:B|shared-ok",
    ]
    assert all(STAGE_TIMING_COLUMN in r and "CollectorStageUDF" in r[STAGE_TIMING_COLUMN] for r in out)

    # Second run hits disk cache for _FirstCollector -> 0 additional fetches!
    _run_udf(udf, rows)
    assert len(fetch_calls) == 2

    udf.close()
    assert events == ["first.setup", "second.setup", "second.teardown", "first.teardown"]


def test_collector_stage_bulk_afetch_batch_skips_cache_hits(tmp_path: Path) -> None:
    batches_seen: list[list[CollectJob]] = []

    class _BulkCollector(Collector):
        name = "bulk"

        def cache_identity(self) -> Mapping[str, Any]:
            return {"v": 1}

        def plan(self, record: Any) -> Sequence[CollectJob]:
            return [CollectJob("id", record["id"])]

        async def afetch_batch(
            self,
            jobs: Sequence[CollectJob],
            *,
            max_concurrency: int,
            limiter: ConcurrencyLimiter | None = None,
        ) -> dict[CollectJob, Any | Exception]:
            del max_concurrency, limiter
            batches_seen.append(list(jobs))
            return {job: f"bulk:{job.key}" for job in jobs}

        def apply(self, record: Any, results: Mapping[CollectJob, Any | Exception]) -> Any:
            record["fetched"] = results[CollectJob("id", record["id"])]
            return record

    udf = CollectorStageUDF(collectors=[_BulkCollector()], cache_dir=tmp_path)
    out1 = _run_udf(udf, [{"record": {"id": 1}}, {"record": {"id": 2}}, {"record": {"id": 1}}])
    assert [r["record"]["fetched"] for r in out1] == ["bulk:1", "bulk:2", "bulk:1"]
    assert len(batches_seen) == 1
    assert batches_seen[0] == [CollectJob("id", 1), CollectJob("id", 2)]

    # Second run: id=1 hits cache, only id=3 reaches afetch_batch!
    out2 = _run_udf(udf, [{"record": {"id": 1}}, {"record": {"id": 3}}])
    assert [r["record"]["fetched"] for r in out2] == ["bulk:1", "bulk:3"]
    assert batches_seen[1] == [CollectJob("id", 3)]
    udf.close()


def test_collector_stage_respects_max_concurrency_and_coalesces_threads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    active = 0
    peak = 0
    calls = 0
    lock = threading.Lock()
    gate = threading.Event()

    class _SlowCollector(Collector):
        name = "slow"

        def plan(self, record: Any) -> Sequence[CollectJob]:
            return [CollectJob("k", record["k"])]

        def fetch(self, job: CollectJob) -> Any:
            nonlocal active, peak, calls
            with lock:
                active += 1
                peak = max(peak, active)
                calls += 1
            time.sleep(0.03)
            with lock:
                active -= 1
            return f"ok:{job.key}"

        def apply(self, record: Any, results: Mapping[CollectJob, Any | Exception]) -> Any:
            record["v"] = results[CollectJob("k", record["k"])]
            return record

    udf = CollectorStageUDF(collectors=[_SlowCollector()], max_concurrency=2)
    rows = [{"record": {"k": i}} for i in range(6)]
    out = _run_udf(udf, rows)
    assert [r["record"]["v"] for r in out] == [f"ok:{i}" for i in range(6)]
    assert peak <= 2
    assert calls == 6
    udf.close()

    # Cross-thread in-flight coalescing on the same worker.
    coalesce_calls = 0
    fetch_started = threading.Event()
    second_joined = threading.Event()

    class _GatedCollector(Collector):
        name = "gated"

        def plan(self, record: Any) -> Sequence[CollectJob]:
            return [CollectJob("shared", record["k"])]

        def fetch(self, job: CollectJob) -> Any:
            nonlocal coalesce_calls
            with lock:
                coalesce_calls += 1
            fetch_started.set()
            assert gate.wait(timeout=5.0), "gate was never released"
            return f"done:{job.key}"

        def apply(self, record: Any, results: Mapping[CollectJob, Any | Exception]) -> Any:
            record["v"] = results[CollectJob("shared", record["k"])]
            return record

    udf2 = CollectorStageUDF(collectors=[_GatedCollector()], max_concurrency=4)
    results: list[Any] = []

    def worker() -> None:
        results.append(_run_udf(udf2, [{"record": {"k": "same"}}]))

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    try:
        t1.start()
        assert fetch_started.wait(timeout=5.0), "first caller never entered fetch"
        with udf2._flight._lock:
            assert len(udf2._flight._inflight) == 1
            (slot,) = udf2._flight._inflight.values()
        orig_wait = slot.event.wait

        def _wait_for_flight(timeout: float | None = None) -> bool:
            second_joined.set()
            return orig_wait(timeout)

        monkeypatch.setattr(slot.event, "wait", _wait_for_flight)
        t2.start()
        assert second_joined.wait(timeout=5.0), "second caller never joined in-flight slot"
        gate.set()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
    finally:
        gate.set()
        for t in (t1, t2):
            if t.is_alive():
                t.join(timeout=5.0)
        udf2.close()
    assert not t1.is_alive()
    assert not t2.is_alive()
    assert coalesce_calls == 1
    assert len(results) == 2
    assert results[0][0]["record"]["v"] == "done:same"
    assert results[1][0]["record"]["v"] == "done:same"


def test_collector_stage_corrupt_or_invalid_cache_refetches_and_isolates_row_errors(tmp_path: Path) -> None:
    calls = 0

    class _ValidatingCollector(Collector):
        name = "validating"

        def cache_identity(self) -> Mapping[str, Any]:
            return {"v": 1}

        def is_valid_cached(self, job: CollectJob, value: Any) -> bool:
            del job
            return isinstance(value, dict) and value.get("ok") is True

        def plan(self, record: Any) -> Sequence[CollectJob]:
            return [CollectJob("x", record["k"])]

        def fetch(self, job: CollectJob) -> Any:
            nonlocal calls
            calls += 1
            if job.key == "boom":
                raise RuntimeError("remote error")
            return {"ok": True, "k": job.key}

        def apply(self, record: Any, results: Mapping[CollectJob, Any | Exception]) -> Any:
            res = results[CollectJob("x", record["k"])]
            if isinstance(res, Exception):
                raise res
            record["v"] = res
            return record

    # Pre-seed an invalid-shape cache entry for "good".
    cache = DiskCollectorCache(tmp_path)
    bad_key = job_cache_key("validating", {"v": 1}, CollectJob("x", "good"))
    cache.put(bad_key, JSON_CODEC.encode({"ok": False}), extension="json")

    udf = CollectorStageUDF(collectors=[_ValidatingCollector()], cache_dir=tmp_path)
    out = _run_udf(udf, [{"record": {"k": "good"}}, {"record": {"k": "boom"}}])
    assert calls == 2
    assert out[0][INFERENCE_ERROR_COLUMN]["error_msg"] is None
    assert out[0]["record"]["v"] == {"ok": True, "k": "good"}
    assert "remote error" in out[1][INFERENCE_ERROR_COLUMN]["error_msg"]
    udf.close()


class _FrozenTypedRequest(BaseModel):
    model_config = ConfigDict(frozen=True)
    input_id: str
    target: str
    annotation: str | None = None


@dataclass(frozen=True)
class _DataclassTypedRequest:
    input_id: str
    tag: str = ""


def test_collector_stage_preserves_non_dict_typed_records() -> None:
    collector = CallableCollector(
        "typed",
        plan=lambda r: [CollectJob("t", r.target)] if isinstance(r, _FrozenTypedRequest) else (),
        fetch=lambda j: f"ann:{j.key}",
        apply=lambda r, res: (
            r.model_copy(update={"annotation": res[CollectJob("t", r.target)]})
            if isinstance(r, _FrozenTypedRequest)
            else r
        ),
    )
    udf = CollectorStageUDF(collectors=[collector])
    req1 = _FrozenTypedRequest(input_id="a", target="T1")
    req2 = _DataclassTypedRequest(input_id="b", tag="keep")
    out = _run_udf(udf, [{"record": req1}, {"record": req2}])
    assert isinstance(out[0]["record"], _FrozenTypedRequest)
    assert out[0]["record"].annotation == "ann:T1"
    assert isinstance(out[1]["record"], _DataclassTypedRequest)
    assert out[1]["record"] == req2
    udf.close()


def test_collector_stage_preserves_batch_size_in_ray_map_batches_kwargs() -> None:
    stage = CollectorStage.create((), stage_cfg=CollectorStageConfig(batch_size=48))
    kwargs = stage.get_dataset_map_batches_kwargs(batch_size=1)
    assert kwargs["batch_size"] == 48
    assert stage.batched_input is True


def test_stream_rows_cache_hits_bypass_remote_semaphore(tmp_path: Path) -> None:
    """Cached rows must stream immediately even while all remote permits are occupied."""
    slow_started = threading.Event()
    release_slow = threading.Event()
    emitted: list[int] = []

    def fetch(job: CollectJob) -> str:
        if job.key == "slow":
            slow_started.set()
            assert release_slow.wait(timeout=5.0), "cached row never bypassed remote semaphore"
            return "slow_val"
        raise AssertionError(f"unexpected remote fetch for cached key {job.key!r}")

    collector = CallableCollector(
        "c",
        plan=lambda r: [CollectJob("k", r["key"])],
        fetch=fetch,
        apply=lambda r, res: {**r, "val": res[CollectJob("k", r["key"])]},
        identity={"v": 1},
    )
    cache = DiskCollectorCache(tmp_path)
    cache.put(
        job_cache_key("c", {"v": 1}, CollectJob("k", "cached")), JSON_CODEC.encode("cached_val"), extension="json"
    )

    udf = CollectorStageUDF(collectors=[collector], max_concurrency=1, cache_dir=tmp_path)

    def on_ready(pos: int, _batch: dict[str, Any]) -> None:
        emitted.append(pos)
        if pos == 1:
            assert slow_started.wait(timeout=5.0)
            release_slow.set()

    asyncio.run(udf.stream_rows([{"record": {"key": "slow"}}, {"record": {"key": "cached"}}], on_ready))
    assert emitted == [1, 0]
    udf.close()


def test_worker_limiter_shared_across_stream_batch_afetch_batch_and_threads() -> None:
    """One worker-owned limiter enforces max_concurrency across stream_rows, batch calls, afetch_batch, and threads."""
    active = 0
    peak = 0
    lock = threading.Lock()

    def _tracked_fetch(prefix: str, job: CollectJob) -> str:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            time.sleep(0.03)
            return f"{prefix}:{job.key}"
        finally:
            with lock:
                active -= 1

    collector_a = CallableCollector(
        "a",
        plan=lambda r: [CollectJob("a", r["k"])],
        fetch=lambda j: _tracked_fetch("a", j),
        apply=lambda r, res: {**r, "a": res[CollectJob("a", r["k"])]},
    )
    collector_b = CallableCollector(
        "b",
        plan=lambda r: [CollectJob("b", r["k"])],
        fetch=lambda j: _tracked_fetch("b", j),
        apply=lambda r, res: {**r, "b": res[CollectJob("b", r["k"])]},
    )

    udf = CollectorStageUDF(collectors=[collector_a, collector_b], max_concurrency=2)
    stream_out: list[int] = []
    batch_out: list[Any] = []
    direct_out: list[dict[CollectJob, Any]] = []
    errors: list[BaseException] = []

    def _run_stream() -> None:
        try:
            rows = [{"record": {"k": f"s{i}"}} for i in range(4)]
            asyncio.run(udf.stream_rows(rows, lambda pos, _b: stream_out.append(pos)))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def _run_batch() -> None:
        try:
            rows = [{"record": {"k": f"b{i}"}} for i in range(4)]
            batch_out.extend(_run_udf(udf, rows))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def _run_direct() -> None:
        try:
            jobs = [CollectJob("a", f"d{i}") for i in range(4)]
            direct_out.append(asyncio.run(collector_a.afetch_batch(jobs, max_concurrency=4)))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [
        threading.Thread(target=_run_stream),
        threading.Thread(target=_run_batch),
        threading.Thread(target=_run_direct),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
        assert not t.is_alive()

    assert not errors
    assert peak <= 2
    assert len(stream_out) == 4
    assert len(batch_out) == 4
    assert len(direct_out) == 1 and len(direct_out[0]) == 4
    udf.close()


def test_afetch_batch_overrides_share_worker_limiter_and_reject_incompatible() -> None:
    """Async batch overrides share the worker limiter across overlapping batches; incompatible overrides fail fast."""
    active = 0
    peak = 0
    limiters_seen: list[ConcurrencyLimiter | None] = []
    lock = threading.Lock()

    class _LimiterAwareBulkCollector(Collector):
        name = "aware_bulk"

        def plan(self, record: Any) -> Sequence[CollectJob]:
            return [CollectJob("k", record["k"])]

        async def afetch_batch(
            self,
            jobs: Sequence[CollectJob],
            *,
            max_concurrency: int,
            limiter: ConcurrencyLimiter | None = None,
        ) -> dict[CollectJob, Any | Exception]:
            del max_concurrency
            limiters_seen.append(limiter)
            assert limiter is not None

            async def _one(job: CollectJob) -> str:
                nonlocal active, peak
                async with limiter:
                    with lock:
                        active += 1
                        peak = max(peak, active)
                    try:
                        await asyncio.sleep(0.03)
                        return f"ok:{job.key}"
                    finally:
                        with lock:
                            active -= 1

            vals = await asyncio.gather(*(_one(j) for j in jobs))
            return dict(zip(jobs, vals, strict=True))

        def apply(self, record: Any, results: Mapping[CollectJob, Any | Exception]) -> Any:
            return {**record, "v": results[CollectJob("k", record["k"])]}

    udf = CollectorStageUDF(collectors=[_LimiterAwareBulkCollector()], max_concurrency=2)

    async def _run_two_batches() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        async def _collect(prefix: str) -> list[dict[str, Any]]:
            batch = {"record": [{"k": f"{prefix}{i}"} for i in range(4)]}
            chunks = [chunk async for chunk in udf(batch)]
            return udf._unpack_rows_from_batch(chunks[0])

        return await asyncio.gather(_collect("x"), _collect("y"))

    out_x, out_y = asyncio.run(_run_two_batches())
    assert [r["record"]["v"] for r in out_x] == [f"ok:x{i}" for i in range(4)]
    assert [r["record"]["v"] for r in out_y] == [f"ok:y{i}" for i in range(4)]
    assert peak <= 2
    assert len(limiters_seen) == 2 and limiters_seen[0] is limiters_seen[1]
    udf.close()

    # Delegating override forwarding limiter to super().afetch_batch also shares the worker cap across overlapping batches.
    super_active = 0
    super_peak = 0

    class _DelegatingSuperCollector(Collector):
        name = "delegating_super"

        def plan(self, record: Any) -> Sequence[CollectJob]:
            return [CollectJob("k", record["k"])]

        def fetch(self, job: CollectJob) -> Any:
            nonlocal super_active, super_peak
            with lock:
                super_active += 1
                super_peak = max(super_peak, super_active)
            try:
                time.sleep(0.03)
                return f"sup:{job.key}"
            finally:
                with lock:
                    super_active -= 1

        async def afetch_batch(
            self,
            jobs: Sequence[CollectJob],
            *,
            max_concurrency: int,
            limiter: ConcurrencyLimiter | None = None,
        ) -> dict[CollectJob, Any | Exception]:
            return await super().afetch_batch(jobs, max_concurrency=max_concurrency, limiter=limiter)

        def apply(self, record: Any, results: Mapping[CollectJob, Any | Exception]) -> Any:
            return {**record, "v": results[CollectJob("k", record["k"])]}

    udf_super = CollectorStageUDF(collectors=[_DelegatingSuperCollector()], max_concurrency=2)

    async def _run_super_overlap() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        async def _collect(prefix: str) -> list[dict[str, Any]]:
            batch = {"record": [{"k": f"{prefix}{i}"} for i in range(3)]}
            chunks = [chunk async for chunk in udf_super(batch)]
            return udf_super._unpack_rows_from_batch(chunks[0])

        return await asyncio.gather(_collect("p"), _collect("q"))

    out_p, out_q = asyncio.run(_run_super_overlap())
    assert [r["record"]["v"] for r in out_p] == ["sup:p0", "sup:p1", "sup:p2"]
    assert [r["record"]["v"] for r in out_q] == ["sup:q0", "sup:q1", "sup:q2"]
    assert super_peak <= 2
    udf_super.close()

    # Incompatible afetch_batch override omitting limiter is rejected at bind time before setup().
    setup_called = False

    class _IncompatibleBulkCollector(Collector):
        name = "incompatible_bulk"

        def setup(self, context: CollectorContext) -> None:
            nonlocal setup_called
            del context
            setup_called = True

        def plan(self, record: Any) -> Sequence[CollectJob]:
            return [CollectJob("k", record["k"])]

        async def afetch_batch(
            self,
            jobs: Sequence[CollectJob],
            *,
            max_concurrency: int,
        ) -> dict[CollectJob, Any | Exception]:
            del max_concurrency
            return {job: job.key for job in jobs}

        def apply(self, record: Any, results: Mapping[CollectJob, Any | Exception]) -> Any:
            return {**record, "v": results[CollectJob("k", record["k"])]}

    with pytest.raises(TypeError, match="must accept a 'limiter' keyword argument"):
        CollectorStageUDF(collectors=[_IncompatibleBulkCollector()], max_concurrency=2)
    assert not setup_called


def test_concurrency_limiter_cancellation_and_per_collector_cap() -> None:
    """Cancelling a queued acquire never leaks a permit, and child limiters enforce both caps."""

    async def _check() -> None:
        parent = ConcurrencyLimiter(2)
        child = ConcurrencyLimiter(1, parent=parent)
        await child.acquire()
        waiter = asyncio.create_task(child.acquire())
        await asyncio.sleep(0)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        child.release()

        # Both child and parent permits must still be fully available.
        await child.acquire()
        await parent.acquire()
        parent.release()
        child.release()

    asyncio.run(_check())


def test_failing_cache_get_treated_as_miss_without_aborting_batch_or_stream() -> None:
    """A raising CollectorCache.get() for one job falls back to fetch instead of aborting the window."""

    class _FlakyCache:
        def __init__(self, fail_keys: set[str], preset: dict[str, bytes]) -> None:
            self._fail_keys = fail_keys
            self._store = dict(preset)

        def get(self, key: str, *, extension: str = "bin") -> bytes | None:
            del extension
            if key in self._fail_keys:
                raise RuntimeError("transient cache backend failure")
            return self._store.get(key)

        def put(self, key: str, data: bytes, *, extension: str = "bin") -> None:
            del extension
            self._store[key] = data

    # 1) Bulk afetch_batch path (_run_batch_collector): one failing cache.get() must not abort the batch.
    bulk_fetched: list[CollectJob] = []

    class _BulkCollector(Collector):
        name = "bulk_flaky"

        def cache_identity(self) -> Mapping[str, Any]:
            return {"v": 1}

        def plan(self, record: Any) -> Sequence[CollectJob]:
            return [CollectJob("id", record["id"])]

        async def afetch_batch(
            self,
            jobs: Sequence[CollectJob],
            *,
            max_concurrency: int,
            limiter: ConcurrencyLimiter | None = None,
        ) -> dict[CollectJob, Any | Exception]:
            del max_concurrency, limiter
            bulk_fetched.extend(jobs)
            return {job: f"fresh:{job.key}" for job in jobs}

        def apply(self, record: Any, results: Mapping[CollectJob, Any | Exception]) -> Any:
            return {**record, "val": results[CollectJob("id", record["id"])]}

    fail_bulk_key = job_cache_key("bulk_flaky", {"v": 1}, CollectJob("id", "bad_cache"))
    hit_bulk_key = job_cache_key("bulk_flaky", {"v": 1}, CollectJob("id", "cached"))
    bulk_cache = _FlakyCache(
        fail_keys={fail_bulk_key},
        preset={hit_bulk_key: JSON_CODEC.encode("from_cache")},
    )
    bulk_udf = CollectorStageUDF(collectors=[_BulkCollector()], cache=bulk_cache)
    bulk_out = _run_udf(
        bulk_udf,
        [{"record": {"id": "bad_cache"}}, {"record": {"id": "cached"}}, {"record": {"id": "miss"}}],
    )
    assert [r["record"]["val"] for r in bulk_out] == ["fresh:bad_cache", "from_cache", "fresh:miss"]
    assert bulk_fetched == [CollectJob("id", "bad_cache"), CollectJob("id", "miss")]
    bulk_udf.close()

    # 2) Streaming single-job path (stream_rows): failing cache.get() also treats the job as a miss.
    stream_fetched: list[CollectJob] = []
    stream_collector = CallableCollector(
        "stream_flaky",
        plan=lambda r: [CollectJob("id", r["id"])],
        fetch=lambda j: (stream_fetched.append(j), f"fresh:{j.key}")[1],
        apply=lambda r, res: {**r, "val": res[CollectJob("id", r["id"])]},
        identity={"v": 1},
    )
    fail_stream_key = job_cache_key("stream_flaky", {"v": 1}, CollectJob("id", "bad_cache"))
    hit_stream_key = job_cache_key("stream_flaky", {"v": 1}, CollectJob("id", "cached"))
    stream_cache = _FlakyCache(
        fail_keys={fail_stream_key},
        preset={hit_stream_key: JSON_CODEC.encode("from_cache")},
    )
    stream_udf = CollectorStageUDF(collectors=[stream_collector], cache=stream_cache)
    stream_results: dict[int, Any] = {}

    def _on_ready(pos: int, batch: dict[str, Any]) -> None:
        stream_results[pos] = stream_udf._unpack_rows_from_batch(batch)[0]["record"]["val"]

    asyncio.run(
        stream_udf.stream_rows(
            [{"record": {"id": "bad_cache"}}, {"record": {"id": "cached"}}],
            _on_ready,
        )
    )
    assert [stream_results[0], stream_results[1]] == ["fresh:bad_cache", "from_cache"]
    assert stream_fetched == [CollectJob("id", "bad_cache")]
    stream_udf.close()
