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
from collections.abc import Callable, Sequence
from typing import Any, Literal

import numpy as np
import torch
import torch.multiprocessing  # noqa: F401  registers the shared-memory tensor reducers

from bionemo_ir.experimental.workflows.processor.base import (
    ProcessorConfig,
    SerialProcessor,
    _run_async,
    build_stage_udf,
)
from bionemo_ir.experimental.workflows.stage import CollectorStageUDF, StatefulStage, StatefulStageUDF, _close_owned
from bionemo_ir.logger import logger

StageGroup = list[tuple[str, StatefulStage]]
# index, batch, formatted traceback
_Message = tuple[int, dict[str, Any] | None, str | None]

_SHARED_KEY = "__shared_tensors__"
_ALIGN = 16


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


def _unpack_batch(batch: dict[str, Any]) -> dict[str, Any]:
    shared = batch.pop(_SHARED_KEY, None)
    if shared is None:
        return batch
    slots, buffer = shared
    rows = batch[StatefulStageUDF.DATA_COLUMN]
    for row_index, key, is_array, dtype, shape, offset, nbytes in slots:
        if nbytes:
            tensor = buffer[offset : offset + nbytes].view(dtype).view(shape)
        else:
            tensor = torch.empty(shape, dtype=dtype)
        rows[row_index][key] = tensor.numpy() if is_array else tensor
    return batch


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
) -> None:
    try:
        udfs = _build_udfs(stages)
    except Exception:
        results.put((-1, None, traceback.format_exc()))
        return
    finally:
        prepared.set()
    while (item := _next_request(requests, parent_pid)) is not None:
        index, batch = item
        try:
            if shared_memory:
                batch = _unpack_batch(batch)
            batch = _run_stages(udfs, batch)
            if shared_memory:
                batch = _pack_batch(batch)
        except Exception:
            results.put((index, None, traceback.format_exc()))
        else:
            results.put((index, batch, None))
    _close_owned([udf.close for udf in udfs])


def _serve_process(stages_blob: bytes, requests: Any, results: Any, prepared: Any, parent_pid: int) -> None:
    _serve(pickle.loads(stages_blob), requests, results, shared_memory=True, prepared=prepared, parent_pid=parent_pid)


def _drain(requests: Any) -> None:
    while True:
        try:
            requests.get_nowait()
        except queue.Empty:
            return


def _stop_thread(requests: queue.Queue[Any], thread: threading.Thread) -> None:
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
    def __init__(self, stages: StageGroup) -> None:
        self._requests: queue.Queue[tuple[int, dict[str, Any]] | None] = queue.Queue()
        self._results: queue.Queue[_Message] = queue.Queue()
        self._prepared = threading.Event()
        self._thread = threading.Thread(
            target=_serve,
            args=(stages, self._requests, self._results, False, self._prepared),
            name="bioir-stage-group",
            daemon=True,
        )
        self._thread.start()
        self._finalizer = weakref.finalize(self, _stop_thread, self._requests, self._thread)
        self._finalizer.atexit = False

    def submit(self, index: int, batch: dict[str, Any]) -> None:
        self._requests.put((index, batch))

    def result(self) -> tuple[int, dict[str, Any]]:
        index, batch, error = self._results.get()
        if error is not None:
            raise RuntimeError(f"stage worker failed:\n{error}")
        return index, batch

    def wait_prepared(self) -> None:
        self._prepared.wait()

    def raise_if_failed(self) -> None:
        self.wait_prepared()
        try:
            index, batch, error = self._results.get_nowait()
        except queue.Empty:
            return
        if error is not None:
            raise RuntimeError(f"stage worker failed:\n{error}")
        self._results.put((index, batch, error))

    def close(self, abort: bool = False) -> None:
        if self._finalizer.alive:
            _stop_thread(self._requests, self._thread)
            self._finalizer.detach()


class _ProcessWorker(_StageGroupWorker):
    def __init__(self, stages: StageGroup) -> None:
        context = multiprocessing.get_context("spawn")
        self._requests = context.Queue()
        self._results = context.Queue()
        self._prepared = context.Event()
        self._process = context.Process(
            target=_serve_process,
            args=(pickle.dumps(stages), self._requests, self._results, self._prepared, os.getpid()),
            name="bioir-stage-group",
            daemon=True,
        )
        self._process.start()
        self._owner_pid = os.getpid()
        self._finalizer = weakref.finalize(
            self, _stop_process, self._process, self._requests, self._results, abort=True, owner_pid=self._owner_pid
        )

    def submit(self, index: int, batch: dict[str, Any]) -> None:
        self._requests.put((index, _pack_batch(batch)))

    def result(self) -> tuple[int, dict[str, Any]]:
        while True:
            try:
                index, batch, error = self._results.get(timeout=1.0)
            except queue.Empty:
                if not self._process.is_alive():
                    raise RuntimeError(f"stage worker exited with code {self._process.exitcode}") from None
                continue
            if error is not None:
                raise RuntimeError(f"stage worker failed:\n{error}")
            return index, _unpack_batch(batch)

    def wait_prepared(self) -> None:
        while not self._prepared.wait(timeout=1.0):
            if not self._process.is_alive():
                return

    def raise_if_failed(self) -> None:
        self.wait_prepared()
        if not self._process.is_alive():
            try:
                _, _, error = self._results.get(timeout=0.5)
            except queue.Empty:
                raise RuntimeError(f"stage worker exited with code {self._process.exitcode}") from None
            if error is not None:
                raise RuntimeError(f"stage worker failed:\n{error}")

    def close(self, abort: bool = False) -> None:
        if self._finalizer.alive:
            _stop_process(self._process, self._requests, self._results, abort, self._owner_pid)
            self._finalizer.detach()


class PipelinedSerialProcessor(SerialProcessor):
    """Serial processor whose CPU stages run alongside the device stage of neighbouring requests."""

    def __init__(
        self,
        config: ProcessorConfig,
        stages: list[StatefulStage],
        workers: Literal["thread", "process"] = "thread",
        prefetch: int = 1,
    ) -> None:
        super().__init__(config, stages)
        if prefetch < 1:
            raise ValueError(f"prefetch must be positive, got {prefetch}")
        self.workers = workers
        self.prefetch = prefetch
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

        ready_queue: queue.Queue[tuple[int, dict[str, Any]] | BaseException | None] = queue.Queue()
        cancel = threading.Event()
        cond = threading.Condition()
        in_flight = 0

        def _emit_ready(global_index: int, single_batch: dict[str, Any]) -> None:
            nonlocal in_flight
            with cond:
                in_flight += 1
            ready_queue.put((global_index, single_batch))

        def _collector_worker() -> None:
            try:
                runner_cm = asyncio.Runner() if stream_udf is not None else contextlib.nullcontext()
                with runner_cm as runner:
                    for start in range(0, count, window_size):
                        if start > 0:
                            with cond:
                                cond.wait_for(lambda: cancel.is_set() or in_flight < window_size)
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
                ready_queue.put(exc)
            finally:
                ready_queue.put(None)

        collector_thread = threading.Thread(
            target=_collector_worker,
            name="bioir-collector",
            daemon=True,
        )
        collector_thread.start()

        outputs: list[dict[str, Any] | None] = [None] * count
        try:
            # Model construction on the first call overlaps with the first collector window.
            udfs = [self._get_or_create_udf(name, stage) for name, stage in device_stages]

            def _run_device(orig_idx: int, batch: dict[str, Any]) -> None:
                nonlocal in_flight
                outputs[orig_idx] = _run_stages(udfs, batch)
                with cond:
                    in_flight -= 1
                    cond.notify_all()

            if prologue is None:
                for _ in range(count):
                    item = ready_queue.get()
                    if item is None:
                        raise RuntimeError("collector exited before producing all requests")
                    if isinstance(item, BaseException):
                        raise item
                    _run_device(*item)
            else:
                in_prologue = 0
                submitted_to_prologue = 0
                collector_done = False

                def drain_ready(block: bool) -> None:
                    nonlocal in_prologue, submitted_to_prologue, collector_done
                    while not collector_done and in_prologue < self.prefetch + 1 and submitted_to_prologue < count:
                        try:
                            item = ready_queue.get(block=block and in_prologue == 0)
                        except queue.Empty:
                            return
                        if item is None:
                            collector_done = True
                            return
                        if isinstance(item, BaseException):
                            raise item
                        prologue.submit(*item)
                        in_prologue += 1
                        submitted_to_prologue += 1

                for _ in range(count):
                    drain_ready(block=True)
                    if in_prologue == 0:
                        raise RuntimeError("collector exited before producing all requests")
                    got_idx, prepared = prologue.result()
                    in_prologue -= 1
                    drain_ready(block=False)
                    _run_device(got_idx, prepared)
        finally:
            cancel.set()
            with cond:
                cond.notify_all()
            collector_thread.join()

        resolved_outputs = [out for out in outputs if out is not None]
        if len(resolved_outputs) != count:
            raise RuntimeError(f"expected {count} collected outputs, got {len(resolved_outputs)}")
        return self._run_epilogue(resolved_outputs)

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
            feed(self.prefetch + 1)
        # Model construction on the first call overlaps the prologue of the first requests.
        udfs = [self._get_or_create_udf(name, stage) for name, stage in device_stages]

        outputs: list[dict[str, Any]] = []
        for index in range(count):
            if prologue is not None:
                got, batch = prologue.result()
                if got != index:
                    raise RuntimeError(f"prologue returned request {got}, expected {index}")
                feed(index + 1 + self.prefetch)
            else:
                batch = batches[index]
            outputs.append(_run_stages(udfs, batch))
        return self._run_epilogue(outputs)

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
