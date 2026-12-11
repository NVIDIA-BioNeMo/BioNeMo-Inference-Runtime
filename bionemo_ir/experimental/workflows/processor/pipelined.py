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

"""Pipelined serial executor: overlap CPU stages of neighbouring requests with the device stage."""

from __future__ import annotations

import asyncio
import contextlib
import multiprocessing
import os
import pickle
import queue
import threading
import traceback
import weakref
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from multiprocessing.reduction import ForkingPickler
from typing import Any, Literal

import numpy as np
import torch
import torch.multiprocessing  # noqa: F401  registers the shared-memory tensor reducers
from torch.utils._pytree import tree_map_only

from bionemo_ir.experimental.workflows.processor.base import (
    ProcessorConfig,
    SerialProcessor,
    _run_async,
    build_stage_udf,
)
from bionemo_ir.experimental.workflows.stage import CollectorStageUDF, StatefulStage, StatefulStageUDF, _close_owned
from bionemo_ir.logger import logger

StageGroup = list[tuple[str, StatefulStage]]
# index, batch, formatted traceback, reserved payload bytes
_Message = tuple[int, dict[str, Any] | None, str | None, int]

_SHARED_KEY = "__shared_tensors__"
_ALIGN = 16


def _encode_ipc(value: Any) -> bytes:
    """Serialize ``value`` synchronously using multiprocessing's reducer table (preserving shared-memory tensors)."""
    return bytes(ForkingPickler.dumps(value))


def _decode_ipc(blob: bytes) -> Any:
    """Deserialize an IPC payload produced by :func:`_encode_ipc`."""
    return pickle.loads(blob)


def _run_stages(udfs: Sequence[StatefulStageUDF], batch: dict[str, Any]) -> dict[str, Any]:
    for udf in udfs:
        batch = _run_async(SerialProcessor._run_udf(udf, batch))
    return batch


def _build_udfs(stages: StageGroup) -> list[StatefulStageUDF]:
    udfs = [build_stage_udf(stage) for _, stage in stages]
    for udf in udfs:
        udf.prepare()
    return udfs


def _as_cpu_tensor(value: Any) -> torch.Tensor | None:
    """Return a CPU tensor sharing ``value``'s memory, or None when pickling must handle it."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if not isinstance(value, np.ndarray) or value.dtype == object:
        return None
    # ascontiguousarray would promote 0-d arrays to 1-d.
    array = value if value.flags.c_contiguous else np.ascontiguousarray(value)
    if not array.flags.writeable:
        array = array.copy()
    try:
        return torch.from_numpy(array)
    except TypeError:
        return None


def _pack_batch(batch: dict[str, Any]) -> dict[str, Any]:
    """Move the tensor and array values of packed rows into one shared-memory buffer."""
    rows = batch.get(StatefulStageUDF.DATA_COLUMN)
    if not isinstance(rows, list):
        return batch
    slots: list[tuple[int, str, bool, torch.dtype, tuple[int, ...], int, int]] = []
    chunks: list[tuple[int, torch.Tensor]] = []
    total = 0
    out_rows: list[dict[str, Any]] = []
    for row_index, row in enumerate(rows):
        out: dict[str, Any] = {}
        for key, value in row.items():
            tensor = _as_cpu_tensor(value)
            if tensor is None:
                out[key] = value
                continue
            flat = tensor.contiguous().view(-1)
            nbytes = flat.numel() * flat.element_size()
            offset = -(-total // _ALIGN) * _ALIGN
            slots.append(
                (row_index, key, isinstance(value, np.ndarray), flat.dtype, tuple(tensor.shape), offset, nbytes)
            )
            chunks.append((offset, flat))
            total = offset + nbytes
            out[key] = None
        out_rows.append(out)
    if not slots:
        return batch
    buffer = torch.empty(0, dtype=torch.uint8).set_(torch.UntypedStorage._new_shared(max(total, 1)))
    for offset, flat in chunks:
        if flat.numel():
            buffer[offset : offset + flat.numel() * flat.element_size()].view(flat.dtype).copy_(flat)
    return {**batch, StatefulStageUDF.DATA_COLUMN: out_rows, _SHARED_KEY: (slots, buffer)}


def _unpack_batch(batch: dict[str, Any], *, pin_memory: bool = False, stage_shared: bool = True) -> dict[str, Any]:
    def stage(buffer: torch.Tensor) -> torch.Tensor:
        if buffer.device.type == "cpu" and buffer.is_shared():
            return buffer.pin_memory() if pin_memory else buffer.clone()
        return buffer

    shared = batch.pop(_SHARED_KEY, None)
    if stage_shared:
        # Nested tensors outside the packed slots can also arrive through
        # multiprocessing's own shared-storage reducer.
        batch = tree_map_only(torch.Tensor, stage, batch)
    if shared is None:
        return batch
    slots, buffer = shared
    # First-touch /dev/shm on the CPU. Registering cold shared pages during
    # pageable H2D can otherwise stall CUDA for seconds on large complexes.
    if stage_shared:
        buffer = stage(buffer)
    rows = batch[StatefulStageUDF.DATA_COLUMN]
    for row_index, key, is_array, dtype, shape, offset, nbytes in slots:
        if nbytes:
            tensor = buffer[offset : offset + nbytes].view(dtype).view(shape)
        else:
            tensor = torch.empty(shape, dtype=dtype)
        rows[row_index][key] = tensor.numpy() if is_array else tensor
    return batch


def _payload_bytes(value: Any) -> int:
    """Charge tensor and array payloads at IPC alignment before the worker allocates shared storage."""
    if isinstance(value, torch.Tensor):
        return -(-value.nbytes // _ALIGN) * _ALIGN
    if isinstance(value, np.ndarray):
        return -(-value.nbytes // _ALIGN) * _ALIGN
    if isinstance(value, bytes | bytearray):
        return len(value)
    if isinstance(value, Mapping):
        return sum(_payload_bytes(v) for v in value.values())
    if isinstance(value, tuple | list):
        return sum(map(_payload_bytes, value))
    return 0


class _PrefetchBudget:
    """Admit completed CPU batches in request order before publishing them."""

    def __init__(self, limit: int) -> None:
        ctx = multiprocessing.get_context("spawn")
        self.limit = limit
        self.condition = ctx.Condition()
        self.queued = ctx.RawValue("Q", 0)
        self.next_ticket = ctx.RawValue("Q", 0)
        self.closed = ctx.RawValue("b", False)
        self.peak = ctx.RawValue("Q", 0)

    def acquire(self, ticket: int, size: int, parent_pid: int | None = None) -> bool:
        with self.condition:
            while not self.closed.value and (
                ticket != self.next_ticket.value or (self.queued.value and self.queued.value + size > self.limit)
            ):
                if parent_pid is not None and os.getppid() != parent_pid:
                    return False
                self.condition.wait(timeout=None if parent_pid is None else 1.0)
            if self.closed.value:
                return False
            self.queued.value += size
            self.peak.value = max(self.peak.value, self.queued.value)
            self.next_ticket.value += 1
            self.condition.notify_all()
            return True

    def release(self, size: int) -> None:
        with self.condition:
            self.queued.value -= size
            self.condition.notify_all()

    def close(self) -> None:
        with self.condition:
            self.closed.value = True
            self.condition.notify_all()


class _StageGroupWorker:
    """Runs one stage group over a stream of batches, preserving submission order."""

    def submit(self, index: int, batch: dict[str, Any]) -> None:
        raise NotImplementedError

    def result(self) -> tuple[int, dict[str, Any]]:
        raise NotImplementedError

    def wait_prepared(self) -> None:
        """Block until the stages are built and prepared, or failed; a failure surfaces on the first result."""
        raise NotImplementedError

    def raise_if_failed(self) -> None:
        """Raise immediately if stage initialization failed before any request was submitted."""
        raise NotImplementedError

    def close(self, abort: bool = False) -> None:
        raise NotImplementedError


def _next_request(requests: Any, parent_pid: int | None) -> tuple[int, dict[str, Any]] | None:
    """Block for the next request; None once the queue closes or the parent process is gone."""
    while True:
        try:
            return requests.get(timeout=1.0)
        except queue.Empty:
            if parent_pid is not None and os.getppid() != parent_pid:
                return None


def _serve(
    stages: StageGroup,
    requests: Any,
    results: Any,
    shared_memory: bool,
    prepared: Any,
    parent_pid: int | None = None,
    budget: _PrefetchBudget | None = None,
) -> None:
    try:
        udfs = _build_udfs(stages)
    except Exception:
        error_msg = (-1, None, traceback.format_exc(), 0)
        results.put(_encode_ipc(error_msg) if shared_memory else error_msg)
        return
    finally:
        prepared.set()
    while (raw_item := _next_request(requests, parent_pid)) is not None:
        index = -1
        charge = 0
        item = None
        batch = None
        payload = None
        try:
            item = _decode_ipc(raw_item) if shared_memory else raw_item
            index, batch = item
            if shared_memory:
                batch = _unpack_batch(batch, stage_shared=False)
            batch = _run_stages(udfs, batch)
            if budget is not None:
                charge = max(1, _payload_bytes(batch))
                if not budget.acquire(index, charge, parent_pid):
                    break
            if shared_memory:
                batch = _pack_batch(batch)
            payload = _encode_ipc((index, batch, None, charge)) if shared_memory else (index, batch, None, charge)
        except Exception:
            error_msg = (index, None, traceback.format_exc(), charge)
            results.put(_encode_ipc(error_msg) if shared_memory else error_msg)
        else:
            results.put(payload)
        del batch, item, payload, raw_item
    _close_owned([udf.close for udf in udfs])


def _serve_process(
    stages_blob: bytes, requests: Any, results: Any, prepared: Any, parent_pid: int, budget: _PrefetchBudget | None
) -> None:
    _serve(
        pickle.loads(stages_blob),
        requests,
        results,
        shared_memory=True,
        prepared=prepared,
        parent_pid=parent_pid,
        budget=budget,
    )


def _drain(requests: Any) -> None:
    while True:
        try:
            requests.get_nowait()
        except queue.Empty:
            return


def _stop_thread(requests: queue.Queue[Any], thread: threading.Thread, budget: _PrefetchBudget | None = None) -> None:
    if budget is not None:
        budget.close()
    _drain(requests)
    requests.put(None)
    thread.join()


def _stop_process(process: Any, requests: Any, results: Any, abort: bool, owner_pid: int) -> None:
    if os.getpid() != owner_pid:
        return
    if process.is_alive():
        if abort:
            process.terminate()
        else:
            requests.put(None)
        process.join(timeout=60.0)
        if process.is_alive():
            process.kill()
            process.join()
    requests.close()
    results.close()


class _ThreadWorker(_StageGroupWorker):
    def __init__(self, stages: StageGroup, budget: _PrefetchBudget | None = None) -> None:
        self._budget = budget
        self._requests: queue.Queue[tuple[int, dict[str, Any]] | None] = queue.Queue()
        self._results: queue.Queue[_Message] = queue.Queue()
        self._prepared = threading.Event()
        self._thread = threading.Thread(
            target=_serve,
            args=(stages, self._requests, self._results, False, self._prepared, None, budget),
            name="bioir-stage-group",
            daemon=True,
        )
        self._thread.start()
        self._finalizer = weakref.finalize(self, _stop_thread, self._requests, self._thread, budget)
        self._finalizer.atexit = False

    def submit(self, index: int, batch: dict[str, Any]) -> None:
        self._requests.put((index, batch))

    def result(self) -> tuple[int, dict[str, Any]]:
        index, batch, error, charge = self._results.get()
        if error is not None:
            raise RuntimeError(f"stage worker failed:\n{error}")
        if self._budget is not None:
            self._budget.release(charge)
        return index, batch

    def wait_prepared(self) -> None:
        self._prepared.wait()

    def raise_if_failed(self) -> None:
        self.wait_prepared()
        try:
            index, batch, error, charge = self._results.get_nowait()
        except queue.Empty:
            return
        if error is not None:
            raise RuntimeError(f"stage worker failed:\n{error}")
        self._results.put((index, batch, error, charge))

    def close(self, abort: bool = False) -> None:
        if self._finalizer.alive:
            _stop_thread(self._requests, self._thread, self._budget)
            self._finalizer.detach()


class _ProcessWorker(_StageGroupWorker):
    def __init__(self, stages: StageGroup, budget: _PrefetchBudget | None = None, *, pin_memory: bool = False) -> None:
        self._budget = budget
        self._pin_memory = pin_memory and torch.cuda.is_available()
        context = multiprocessing.get_context("spawn")
        self._requests = context.Queue()
        self._results = context.Queue()
        self._prepared = context.Event()
        self._process = context.Process(
            target=_serve_process,
            args=(pickle.dumps(stages), self._requests, self._results, self._prepared, os.getpid(), budget),
            name="bioir-stage-group",
            daemon=True,
        )
        self._process.start()
        self._owner_pid = os.getpid()
        self._finalizer = weakref.finalize(
            self, _stop_process, self._process, self._requests, self._results, abort=True, owner_pid=self._owner_pid
        )

    def submit(self, index: int, batch: dict[str, Any]) -> None:
        self._requests.put(_encode_ipc((index, _pack_batch(batch))))

    def result(self) -> tuple[int, dict[str, Any]]:
        while True:
            try:
                raw = self._results.get(timeout=1.0)
            except queue.Empty:
                if not self._process.is_alive():
                    raise RuntimeError(f"stage worker exited with code {self._process.exitcode}") from None
                continue
            index, batch, error, charge = _decode_ipc(raw)
            if error is not None:
                if self._budget is not None and charge:
                    self._budget.release(charge)
                raise RuntimeError(f"stage worker failed:\n{error}")
            staged = _unpack_batch(batch, pin_memory=self._pin_memory)
            if self._budget is not None:
                self._budget.release(charge)
            return index, staged

    def wait_prepared(self) -> None:
        while not self._prepared.wait(timeout=1.0):
            if not self._process.is_alive():
                return

    def raise_if_failed(self) -> None:
        self.wait_prepared()
        if not self._process.is_alive():
            try:
                raw = self._results.get(timeout=0.5)
            except queue.Empty:
                raise RuntimeError(f"stage worker exited with code {self._process.exitcode}") from None
            _, _, error, _ = _decode_ipc(raw)
            if error is not None:
                raise RuntimeError(f"stage worker failed:\n{error}")

    def close(self, abort: bool = False) -> None:
        if self._finalizer.alive:
            _stop_process(self._process, self._requests, self._results, abort, self._owner_pid)
            self._finalizer.detach()


class _PrefetchWorkers(_StageGroupWorker):
    """Read round-robin prologue workers in submission order across repeated calls."""

    def __init__(self, stages: StageGroup, config: ProcessorConfig, use_processes: bool) -> None:
        limit = config.max_prefetch_host_bytes
        self.budget = _PrefetchBudget(limit) if limit is not None else None
        self.workers: list[_StageGroupWorker] = []
        self.pending: deque[tuple[int, int]] = deque()
        self.submitted = 0
        try:
            for _ in range(config.prefetch_workers):
                worker = (
                    _ProcessWorker(stages, self.budget, pin_memory=config.pin_memory)
                    if use_processes
                    else _ThreadWorker(stages, self.budget)
                )
                self.workers.append(worker)
        except BaseException:
            self.close(abort=True)
            raise

    def submit(self, index: int, batch: dict[str, Any]) -> None:
        ticket = self.submitted
        self.workers[ticket % len(self.workers)].submit(ticket, batch)
        self.pending.append((ticket, index))
        self.submitted += 1

    def result(self) -> tuple[int, dict[str, Any]]:
        ticket, index = self.pending.popleft()
        got, batch = self.workers[ticket % len(self.workers)].result()
        if got != ticket:
            raise RuntimeError(f"prologue returned ticket {got}, expected {ticket}")
        return index, batch

    def wait_prepared(self) -> None:
        for worker in self.workers:
            worker.wait_prepared()

    def raise_if_failed(self) -> None:
        for worker in self.workers:
            worker.raise_if_failed()

    def close(self, abort: bool = False) -> None:
        if self.budget is not None:
            self.budget.close()
        for worker in self.workers:
            worker.close(abort)
        self.pending.clear()


class _DeviceWindowDispatcher:
    """Run device stages on windows of ready rows and optionally stream completed windows to the epilogue."""

    def __init__(
        self,
        processor: PipelinedSerialProcessor,
        udfs: Sequence[StatefulStageUDF],
        count: int,
        *,
        can_stream_epilogue: bool,
    ) -> None:
        self._processor = processor
        self._udfs = udfs
        self._epilogue = processor._epilogue
        self._can_stream_epilogue = can_stream_epilogue
        self._ordered: list[dict[str, Any] | None] = [None] * count
        self._in_flight_orders: deque[tuple[int, list[int]]] = deque()
        self._next_ticket = 0

    def _record_batch(self, orig_indices: list[int], batch: dict[str, Any]) -> None:
        if len(orig_indices) == 1:
            self._ordered[orig_indices[0]] = batch
            return
        rows = self._processor._columnar_to_rows(batch)
        if len(rows) != len(orig_indices):
            raise RuntimeError(f"expected {len(orig_indices)} rows from stage batch, got {len(rows)}")
        for orig_idx, row in zip(orig_indices, rows, strict=True):
            self._ordered[orig_idx] = self._processor._rows_to_columnar([row])

    def _drain_one_epilogue(self) -> None:
        assert self._epilogue is not None
        expected_ticket, orig_indices = self._in_flight_orders.popleft()
        got_ticket, written = self._epilogue.result()
        if got_ticket != expected_ticket:
            raise RuntimeError(f"epilogue returned window {got_ticket}, expected {expected_ticket}")
        self._record_batch(orig_indices, written)

    def dispatch(
        self,
        window: Sequence[tuple[int, dict[str, Any]]],
        on_device_done: Callable[[int], None] | None = None,
    ) -> None:
        orig_indices = [orig_idx for orig_idx, _ in window]
        if len(window) == 1:
            device_in = window[0][1]
        else:
            window_rows = [row for _, batch in window for row in self._processor._columnar_to_rows(batch)]
            device_in = self._processor._rows_to_columnar(window_rows)
        device_out = _run_stages(self._udfs, device_in)
        if on_device_done is not None:
            on_device_done(len(window))
        if self._can_stream_epilogue:
            assert self._epilogue is not None
            ticket = self._next_ticket
            self._next_ticket += 1
            self._epilogue.submit(ticket, device_out)
            self._in_flight_orders.append((ticket, orig_indices))
            # Keep at most 2 writer windows in flight so host RAM stays bounded.
            if len(self._in_flight_orders) >= 2:
                self._drain_one_epilogue()
        else:
            self._record_batch(orig_indices, device_out)

    def finish(self) -> list[dict[str, Any]]:
        if self._can_stream_epilogue:
            while self._in_flight_orders:
                self._drain_one_epilogue()
            resolved = [out for out in self._ordered if out is not None]
            if len(resolved) != len(self._ordered):
                raise RuntimeError(f"expected {len(self._ordered)} outputs, got {len(resolved)}")
            return resolved
        resolved = [out for out in self._ordered if out is not None]
        if len(resolved) != len(self._ordered):
            raise RuntimeError(f"expected {len(self._ordered)} outputs, got {len(resolved)}")
        return self._processor._run_epilogue(resolved)


class PipelinedSerialProcessor(SerialProcessor):
    """Serial processor whose CPU stages run alongside the device stage of neighbouring requests."""

    def __init__(
        self,
        config: ProcessorConfig,
        stages: list[StatefulStage],
        workers: Literal["thread", "process"] = "thread",
        prefetch: int = 1,
        *,
        device_window_size: int = 1,
        stream_epilogue: bool = False,
    ) -> None:
        super().__init__(config, stages)
        if prefetch < 1:
            raise ValueError(f"prefetch must be positive, got {prefetch}")
        if device_window_size < 1:
            raise ValueError(f"device_window_size must be positive, got {device_window_size}")
        self.workers = workers
        self.prefetch = prefetch
        self.device_window_size = device_window_size
        self.stream_epilogue = stream_epilogue
        self._prologue: _StageGroupWorker | None = None
        self._epilogue: _StageGroupWorker | None = None
        self._collector_udfs: list[StatefulStageUDF] | None = None
        if self.workers == "thread":
            self._start_workers()
            for worker in (self._prologue, self._epilogue):
                if worker is not None:
                    worker.wait_prepared()

    def _split_stage_groups(self) -> tuple[StageGroup, StageGroup, StageGroup, StageGroup]:
        items = list(self.stages.items())
        device = [i for i, (_, stage) in enumerate(items) if stage.map_batches_kwargs.get("num_gpus")]
        if not device:
            return [], items, [], []
        before_device = items[: device[0]]
        collector_end = 0
        while collector_end < len(before_device) and before_device[collector_end][1].batched_input:
            collector_end += 1
        return (
            before_device[:collector_end],
            before_device[collector_end:],
            items[device[0] : device[-1] + 1],
            items[device[-1] + 1 :],
        )

    def _get_or_create_collector_udfs(self, collector_stages: StageGroup) -> list[StatefulStageUDF]:
        if self._collector_udfs is None:
            self._collector_udfs = _build_udfs(collector_stages)
        return self._collector_udfs

    def get_stage_udf(self, name: str) -> StatefulStageUDF:
        """Return a live UDF on the calling thread, such as the engine stage."""
        self.get_stage_by_name(name)
        _, _, device_stages, _ = self._split_stage_groups()
        if device_stages and name not in dict(device_stages):
            raise ValueError(f"Stage {name} executes in a worker; its live UDF is unavailable")
        return super().get_stage_udf(name)

    def _spawn(self, stages: StageGroup) -> _StageGroupWorker | None:
        if not stages:
            return None
        logger.debug("Starting %s worker for stages %s", self.workers, [name for name, _ in stages])
        if self.workers == "process":
            return _ProcessWorker(stages)
        return _ThreadWorker(stages)

    def _start_workers(self) -> None:
        _, prologue_stages, device_stages, epilogue_stages = self._split_stage_groups()
        if not device_stages:
            return
        if self._prologue is None:
            cfg = self.config
            if prologue_stages and (
                cfg.prefetch_workers > 1 or cfg.max_prefetch_host_bytes is not None or cfg.pin_memory
            ):
                # Isolate per-request RNG and mutable featurizer state in each concurrent worker.
                processes = self.workers == "process" or cfg.prefetch_workers > 1 or cfg.pin_memory
                self._prologue = _PrefetchWorkers(prologue_stages, cfg, processes)
            else:
                self._prologue = self._spawn(prologue_stages)
        if self._epilogue is None:
            self._epilogue = self._spawn(epilogue_stages)

    def __call__(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Run all stages on the given records, overlapping CPU stages across requests."""
        self._validate_input_keys(key for record in records for key in record)
        collector_stages, _, device_stages, _ = self._split_stage_groups()
        if not records or not device_stages:
            return super().__call__(records)
        self._start_workers()
        try:
            if collector_stages:
                outputs = self._run_streaming_collector_pipeline(records, collector_stages, device_stages)
            else:
                batches = [self._rows_to_columnar([record]) for record in records]
                outputs = self._run_pipeline(batches, device_stages)
        except BaseException:
            self.close(abort=True)
            raise
        return [row for batch in outputs for row in self._columnar_to_rows(batch)]

    @staticmethod
    def _slice_batch_row(batch: dict[str, Any], index: int) -> dict[str, Any]:
        sliced: dict[str, Any] = {}
        for key, value in batch.items():
            if isinstance(value, list):
                sliced[key] = [value[index]]
            elif isinstance(value, np.ndarray) and value.ndim > 0:
                pos = index + value.shape[0] if index < 0 else index
                if pos < 0 or pos >= value.shape[0]:
                    raise IndexError(f"index {index} out of range for column {key!r} of length {value.shape[0]}")
                sliced[key] = value[pos : pos + 1].copy()
            else:
                sliced[key] = value
        return sliced

    def _run_epilogue(self, outputs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if self._epilogue is None:
            return outputs
        # Preserve batch indices for unnamed output filenames.
        rows = [row for output in outputs for row in self._columnar_to_rows(output)]
        batch = self._rows_to_columnar(rows)
        self._epilogue.submit(0, batch)
        _, batch = self._epilogue.result()
        return [batch]

    def _can_stream_epilogue(self, rows: Sequence[Mapping[str, Any]]) -> bool:
        # Stream per-window epilogue writes only when every request carries a record id; unnamed
        # requests fall back to batch-local indices in WriterStage, so merging prevents filename collisions.
        return (
            self._epilogue is not None
            and self.stream_epilogue
            and all(bool(row.get(StatefulStageUDF.RECORD_ID_IN_BATCH_COLUMN)) for row in rows)
        )

    def _make_window_dispatcher(
        self,
        udfs: Sequence[StatefulStageUDF],
        count: int,
        *,
        can_stream_epilogue: bool,
    ) -> _DeviceWindowDispatcher:
        return _DeviceWindowDispatcher(self, udfs, count, can_stream_epilogue=can_stream_epilogue)

    def _run_streaming_collector_pipeline(
        self,
        records: list[dict[str, Any]],
        collector_stages: StageGroup,
        device_stages: StageGroup,
    ) -> list[dict[str, Any]]:
        count = len(records)
        prologue, epilogue = self._prologue, self._epilogue
        if epilogue is not None:
            epilogue.raise_if_failed()

        collector_udfs = self._get_or_create_collector_udfs(collector_stages)
        window_size = max(1, collector_stages[0][1].batch_size or self.config.batch_size)
        stream_udf = (
            collector_udfs[0] if len(collector_udfs) == 1 and isinstance(collector_udfs[0], CollectorStageUDF) else None
        )

        ready: deque[tuple[int, dict[str, Any]] | BaseException | None] = deque()
        cancel = threading.Event()
        cond = threading.Condition()
        in_flight = 0
        collector_waiting = False
        collector_finished = False
        empty_sentinel = object()

        def _emit_ready(global_index: int, single_batch: dict[str, Any]) -> None:
            nonlocal in_flight
            with cond:
                in_flight += 1
                ready.append((global_index, single_batch))
                cond.notify_all()

        def _collector_worker() -> None:
            nonlocal collector_waiting, collector_finished
            try:
                runner_cm = asyncio.Runner() if stream_udf is not None else contextlib.nullcontext()
                with runner_cm as runner:
                    for start in range(0, count, window_size):
                        if start > 0:
                            with cond:
                                while not cancel.is_set() and in_flight >= window_size:
                                    collector_waiting = True
                                    cond.notify_all()
                                    cond.wait()
                                collector_waiting = False
                        if cancel.is_set():
                            return
                        window_rows = [dict(row) for row in records[start : start + window_size]]
                        if stream_udf is not None and runner is not None:
                            runner.run(
                                stream_udf.stream_rows(
                                    window_rows,
                                    lambda pos, batch, base=start: _emit_ready(base + pos, batch),
                                )
                            )
                        else:
                            collected = _run_stages(collector_udfs, self._rows_to_columnar(window_rows))
                            for pos in range(len(window_rows)):
                                _emit_ready(start + pos, self._slice_batch_row(collected, pos))
            except BaseException as exc:  # noqa: BLE001 — forward fatal collector error to caller
                with cond:
                    ready.append(exc)
                    cond.notify_all()
            finally:
                with cond:
                    ready.append(None)
                    collector_finished = True
                    cond.notify_all()

        collector_thread = threading.Thread(
            target=_collector_worker,
            name="bioir-collector",
            daemon=True,
        )
        collector_thread.start()

        can_stream_epilogue = self._can_stream_epilogue(records)
        try:
            # Model construction on the first call overlaps with the first collector window.
            udfs = [self._get_or_create_udf(name, stage) for name, stage in device_stages]
            dispatcher = self._make_window_dispatcher(udfs, count, can_stream_epilogue=can_stream_epilogue)

            def _release_credits(completed: int) -> None:
                nonlocal in_flight
                with cond:
                    in_flight -= completed
                    cond.notify_all()

            def _pop_ready(*, block: bool, allow_partial: bool) -> Any:
                with cond:
                    if not ready and block:
                        while not ready and not collector_finished and not (allow_partial and collector_waiting):
                            cond.wait()
                    if not ready:
                        return empty_sentinel
                    return ready.popleft()

            processed = 0
            collector_done = False
            if prologue is None:
                while processed < count:
                    window: list[tuple[int, dict[str, Any]]] = []
                    target = min(self.device_window_size, count - processed)
                    while len(window) < target:
                        item = _pop_ready(block=True, allow_partial=len(window) > 0)
                        if item is empty_sentinel:
                            if window:
                                break
                            raise RuntimeError("collector exited before producing all requests")
                        if item is None:
                            collector_done = True
                            if window:
                                break
                            raise RuntimeError("collector exited before producing all requests")
                        if isinstance(item, BaseException):
                            raise item
                        window.append(item)
                    dispatcher.dispatch(window, on_device_done=_release_credits)
                    processed += len(window)
            else:
                in_prologue = 0
                submitted_to_prologue = 0
                prefetch_limit = max(self.prefetch + 1, self.device_window_size)

                def _drain_ready(*, block: bool, allow_partial: bool) -> None:
                    nonlocal in_prologue, submitted_to_prologue, collector_done
                    while not collector_done and in_prologue < prefetch_limit and submitted_to_prologue < count:
                        item = _pop_ready(block=block and in_prologue == 0, allow_partial=allow_partial)
                        if item is empty_sentinel:
                            return
                        if item is None:
                            collector_done = True
                            return
                        if isinstance(item, BaseException):
                            raise item
                        prologue.submit(*item)
                        in_prologue += 1
                        submitted_to_prologue += 1

                while processed < count:
                    window = []
                    target = min(self.device_window_size, count - processed)
                    while len(window) < target:
                        _drain_ready(block=True, allow_partial=len(window) > 0)
                        if in_prologue == 0:
                            if window:
                                break
                            raise RuntimeError("collector exited before producing all requests")
                        got_idx, prepared = prologue.result()
                        in_prologue -= 1
                        window.append((got_idx, prepared))
                        _drain_ready(block=False, allow_partial=True)
                    dispatcher.dispatch(window, on_device_done=_release_credits)
                    processed += len(window)
            return dispatcher.finish()
        finally:
            cancel.set()
            with cond:
                cond.notify_all()
            collector_thread.join()

    def _run_pipeline(self, batches: list[dict[str, Any]], device_stages: StageGroup) -> list[dict[str, Any]]:
        count = len(batches)
        prologue, epilogue = self._prologue, self._epilogue
        if epilogue is not None:
            epilogue.raise_if_failed()
        submitted = 0

        def feed(limit: int) -> None:
            nonlocal submitted
            while submitted < min(count, limit):
                prologue.submit(submitted, batches[submitted])
                submitted += 1

        if prologue is not None:
            feed(max(self.prefetch + 1, self.device_window_size))
        # Model construction on the first call overlaps the prologue of the first requests.
        udfs = [self._get_or_create_udf(name, stage) for name, stage in device_stages]

        all_rows = [row for batch in batches for row in self._columnar_to_rows(batch)]
        can_stream_epilogue = self._can_stream_epilogue(all_rows)
        dispatcher = self._make_window_dispatcher(udfs, count, can_stream_epilogue=can_stream_epilogue)

        cursor = 0
        prefetch_depth = (
            max(self.prefetch, self.device_window_size)
            if self.device_window_size > 1 or can_stream_epilogue
            else self.prefetch
        )
        while cursor < count:
            win_end = min(count, cursor + self.device_window_size)
            window: list[tuple[int, dict[str, Any]]] = []
            for index in range(cursor, win_end):
                if prologue is not None:
                    got, batch = prologue.result()
                    if got != index:
                        raise RuntimeError(f"prologue returned request {got}, expected {index}")
                    feed(index + 1 + prefetch_depth)
                else:
                    batch = batches[index]
                window.append((index, batch))
            dispatcher.dispatch(window)
            cursor = win_end

        return dispatcher.finish()

    def close(self, abort: bool = False) -> None:
        """Stop the stage workers and close collector and device-stage UDFs; the next call restarts them."""
        closers: list[Callable[[], None]] = [super().close]
        if self._epilogue is not None:
            epilogue = self._epilogue
            self._epilogue = None
            closers.append(lambda w=epilogue: w.close(abort))
        if self._prologue is not None:
            prologue = self._prologue
            self._prologue = None
            closers.append(lambda w=prologue: w.close(abort))
        collector_udfs = self._collector_udfs
        self._collector_udfs = None
        if collector_udfs is not None:
            closers.extend(udf.close for udf in collector_udfs)
        _close_owned(closers)

    def __enter__(self) -> PipelinedSerialProcessor:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
