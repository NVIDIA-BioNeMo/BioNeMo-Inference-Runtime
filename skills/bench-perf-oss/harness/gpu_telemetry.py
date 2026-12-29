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
"""Sidecar GPU power and clock sampling during the measured forward.

Copy into ``$WORKDIR/bench/``. Prefer the default out-of-process NVML backend
(``backend="auto"`` / ``"nvml_process"``): spawning ``nvidia-smi`` from an
in-process Python thread inside a timed loop adds fork/exec and GIL contention
that slows host-bound eager PyTorch forwards while barely affecting CUDA-graphed
runs. The NVML sidecar runs in a separate process with ``CUDA_VISIBLE_DEVICES=""``
and slices observations strictly within ``[t0_ns, t1_ns]``.

Usage (persistent sidecar across samples, recommended)::

    with GpuSampler() as sampler:
        for sample in samples:
            sampler.start()
            try:
                elapsed = timed_forward(...)
            finally:
                telemetry = sampler.stop()

Standalone ``sampler.start()`` / ``sampler.stop()`` also works and reaps its
sidecar process on ``stop()``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import FrameType, ModuleType
from typing import Any, Literal

__all__ = [
    "SMI_TIMEOUT_S",
    "GpuSampler",
    "aggregate_file_telemetry",
    "nvml_snapshot",
    "query_gpu_snapshot",
    "summarize_polls",
]

_QUERY = (
    "power.draw,"
    "clocks.current.sm,"
    "clocks.current.graphics,"
    "clocks.current.memory,"
    "pstate,"
    "clocks_event_reasons.active,"
    "clocks_event_reasons.gpu_idle,"
    "clocks_event_reasons.sw_power_cap,"
    "clocks_event_reasons.hw_slowdown,"
    "clocks_event_reasons.sw_thermal_slowdown,"
    "clocks_event_reasons.applications_clocks_setting"
)
_KEYS = [
    "power_draw_w",
    "clocks_sm_mhz",
    "clocks_graphics_mhz",
    "clocks_memory_mhz",
    "pstate",
    "event_reasons",
    "gpu_idle",
    "sw_power_cap",
    "hw_slowdown",
    "sw_thermal_slowdown",
    "applications_clocks",
]

# NVML clock-event reason bitmasks matching the nvidia-smi query fields above.
_NVML_REASONS: dict[str, int] = {
    "gpu_idle": 0x01,
    "applications_clocks": 0x02,
    "sw_power_cap": 0x04,
    "hw_slowdown": 0x08,
    "sw_thermal_slowdown": 0x20,
}

# A hung nvidia-smi must not hold the sampler thread past the sample it polls.
SMI_TIMEOUT_S = 10.0

SamplerBackend = Literal["auto", "nvml_process", "smi_thread"]

# Minimal environment allowlist for the NVML sidecar: avoids leaking API keys or
# unrelated caller secrets while keeping Python and libnvidia-ml discoverable.
_SIDECAR_ENV_KEYS = (
    "PATH",
    "HOME",
    "TMPDIR",
    "LANG",
    "LC_ALL",
    "PYTHONPATH",
    "LD_LIBRARY_PATH",
    "SYSTEMROOT",
    "VIRTUAL_ENV",
)


def _sidecar_env() -> dict[str, str]:
    """Build a minimal environment for the NVML sidecar with CUDA devices hidden."""
    env = {name: os.environ[name] for name in _SIDECAR_ENV_KEYS if name in os.environ}
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONNOUSERSITE"] = "1"
    return env


def _resolve_nvml_target(gpu_uuid: str | None, gpu_index: int) -> tuple[str | None, int | None]:
    """Map caller-visible GPU selection to a physical NVML UUID or device index.

    When ``gpu_uuid`` is given, it is used directly. Otherwise, if
    ``CUDA_VISIBLE_DEVICES`` is set and non-empty in the caller, ``gpu_index``
    indexes into that visible-device list so a process pinned to e.g.
    ``CUDA_VISIBLE_DEVICES=1`` or ``CUDA_VISIBLE_DEVICES=GPU-...`` polls the
    physical GPU it actually computes on even though the sidecar runs with
    ``CUDA_VISIBLE_DEVICES=""``.
    """
    if gpu_uuid is not None:
        return gpu_uuid, None
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return None, gpu_index
    tokens = [token.strip() for token in visible.split(",") if token.strip()]
    if not tokens or tokens == ["NoDevFiles"]:
        return None, gpu_index
    if gpu_index >= len(tokens):
        raise ValueError(f"gpu_index {gpu_index} out of range for CUDA_VISIBLE_DEVICES={visible!r}")
    entry = tokens[gpu_index]
    if entry.startswith(("GPU-", "MIG-")):
        return entry, None
    try:
        physical_index = int(entry)
    except ValueError as exc:
        raise ValueError(f"Unsupported CUDA_VISIBLE_DEVICES entry {entry!r} in {visible!r}") from exc
    if physical_index < 0:
        raise ValueError(f"Negative CUDA_VISIBLE_DEVICES index {physical_index!r} in {visible!r}")
    return None, physical_index


def _is_nvml_not_supported(nvml: ModuleType, exc: BaseException) -> bool:
    """True only when ``exc`` represents NVML's explicit NOT_SUPPORTED error."""
    not_supported_cls = getattr(nvml, "NVMLError_NotSupported", None)
    if (
        isinstance(not_supported_cls, type)
        and issubclass(not_supported_cls, BaseException)
        and isinstance(exc, not_supported_cls)
    ):
        return True
    nvml_err = getattr(nvml, "NVMLError", None)
    not_supported_code = getattr(nvml, "NVML_ERROR_NOT_SUPPORTED", None)
    return (
        isinstance(nvml_err, type)
        and issubclass(nvml_err, BaseException)
        and isinstance(exc, nvml_err)
        and not_supported_code is not None
        and getattr(exc, "value", None) == not_supported_code
    )


def _parse_number(text: str) -> float | None:
    token = text.strip()
    if not token or token.upper() in {"[N/A]", "N/A", "NA"}:
        return None
    if "deprecated" in token.lower():
        return None
    try:
        return float(token.split()[0].replace(",", ""))
    except ValueError:
        return None


def query_gpu_snapshot() -> dict[str, Any]:
    """Read one ``nvidia-smi`` row. Host-side; never call inside ``timed_forward``."""
    raw = subprocess.check_output(
        ["nvidia-smi", f"--query-gpu={_QUERY}", "--format=csv,noheader,nounits"],
        text=True,
        shell=False,
        timeout=SMI_TIMEOUT_S,
    ).strip()
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != len(_KEYS):
        raise RuntimeError(f"nvidia-smi field count {len(parts)} != {len(_KEYS)}: {raw!r}")
    row: dict[str, Any] = {}
    for key, value in zip(_KEYS, parts, strict=True):
        if key in {
            "pstate",
            "event_reasons",
            "gpu_idle",
            "sw_power_cap",
            "hw_slowdown",
            "sw_thermal_slowdown",
            "applications_clocks",
        }:
            row[key] = value
        else:
            row[key] = _parse_number(value)
    return row


def nvml_snapshot(nvml: ModuleType, handle: Any) -> dict[str, Any]:
    """Read one NVML device sample in the same field schema as ``query_gpu_snapshot``.

    Args:
        nvml: Imported ``pynvml`` module.
        handle: NVML device handle returned by ``nvmlDeviceGetHandleBy*``.
    """
    reasons = int(nvml.nvmlDeviceGetCurrentClocksEventReasons(handle))
    power_mw = nvml.nvmlDeviceGetPowerUsage(handle)
    mem_used = nvml.nvmlDeviceGetMemoryInfo(handle).used
    pstate_fn = getattr(nvml, "nvmlDeviceGetPerformanceState", None)
    if pstate_fn is None:
        pstate = "N/A"
    else:
        try:
            pstate = f"P{int(pstate_fn(handle))}"
        except Exception as exc:
            if not _is_nvml_not_supported(nvml, exc):
                raise
            pstate = "N/A"
    return {
        "power_draw_w": float(power_mw) / 1000.0,
        "clocks_sm_mhz": float(nvml.nvmlDeviceGetClockInfo(handle, nvml.NVML_CLOCK_SM)),
        "clocks_graphics_mhz": float(nvml.nvmlDeviceGetClockInfo(handle, nvml.NVML_CLOCK_GRAPHICS)),
        "clocks_memory_mhz": float(nvml.nvmlDeviceGetClockInfo(handle, nvml.NVML_CLOCK_MEM)),
        "memory_used_mib": float(mem_used) / float(1024**2),
        "pstate": pstate,
        "event_reasons": hex(reasons),
        **{name: "Active" if reasons & bit else "Not Active" for name, bit in _NVML_REASONS.items()},
        "monotonic_ns": time.monotonic_ns(),
    }


def _collect_nvml_sidecar(
    out_path: Path,
    interval_s: float,
    gpu_uuid: str | None = None,
    gpu_index: int = 0,
    parent_pid: int | None = None,
) -> None:
    """Poll one GPU via NVML and append complete JSONL snapshots until SIGTERM or parent exit."""
    if not math.isfinite(interval_s) or interval_s <= 0:
        raise ValueError(f"interval_s must be positive finite, got {interval_s!r}")
    if gpu_index < 0:
        raise ValueError(f"gpu_index must be non-negative, got {gpu_index!r}")
    if parent_pid is not None and parent_pid <= 0:
        raise ValueError(f"parent_pid must be positive, got {parent_pid!r}")
    expected_parent = os.getppid() if parent_pid is None else parent_pid
    if os.getppid() != expected_parent:
        return
    import pynvml as nvml

    stopped = False

    def _handle_stop(_signum: int, _frame: FrameType | None) -> None:
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, _handle_stop)
    nvml.nvmlInit()
    try:
        handle = (
            nvml.nvmlDeviceGetHandleByUUID(gpu_uuid)
            if gpu_uuid is not None
            else nvml.nvmlDeviceGetHandleByIndex(gpu_index)
        )
        with out_path.open("w", encoding="utf-8") as stream:
            while not stopped and os.getppid() == expected_parent:
                tick = time.monotonic()
                row = nvml_snapshot(nvml, handle)
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                remaining = interval_s - (time.monotonic() - tick)
                if remaining > 0:
                    time.sleep(remaining)
    finally:
        nvml.nvmlShutdown()


def _busy(row: dict[str, Any]) -> bool:
    return str(row.get("gpu_idle", "")).lower() != "active"


def _minmaxmean(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {
        "min": min(values),
        "max": max(values),
        "mean": statistics.fmean(values),
    }


def summarize_polls(polls: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize busy-only power, clocks, and active throttle reasons over ``polls``."""
    busy = [p for p in polls if _busy(p)]
    throttle = []
    for key in ("sw_power_cap", "hw_slowdown", "sw_thermal_slowdown", "applications_clocks"):
        if any(str(p.get(key, "")).lower() == "active" for p in busy):
            throttle.append(key)
    return {
        "n_polls": len(polls),
        "n_busy": len(busy),
        "power_draw_w": _minmaxmean([p["power_draw_w"] for p in busy if p.get("power_draw_w") is not None]),
        "clocks_sm_mhz": _minmaxmean([p["clocks_sm_mhz"] for p in busy if p.get("clocks_sm_mhz") is not None]),
        "clocks_graphics_mhz": _minmaxmean(
            [p["clocks_graphics_mhz"] for p in busy if p.get("clocks_graphics_mhz") is not None]
        ),
        "clocks_memory_mhz": _minmaxmean(
            [p["clocks_memory_mhz"] for p in busy if p.get("clocks_memory_mhz") is not None]
        ),
        "throttle": throttle,
    }


_ORIGINAL_QUERY_SNAPSHOT = query_gpu_snapshot
_ORIGINAL_CHECK_OUTPUT = subprocess.check_output


def _can_use_nvml_sidecar() -> bool:
    """True when pynvml is importable in a fresh interpreter with ``_sidecar_env()``."""
    if query_gpu_snapshot is not _ORIGINAL_QUERY_SNAPSHOT or subprocess.check_output is not _ORIGINAL_CHECK_OUTPUT:
        return False
    try:
        probe = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--probe-nvml"],
            env=_sidecar_env(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=min(5.0, SMI_TIMEOUT_S),
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return probe.returncode == 0


class GpuSampler:
    """Sidecar GPU telemetry sampler. Start just before ``timed_forward``, stop after.

    By default (``backend="auto"``), uses an out-of-process NVML sidecar
    (``CUDA_VISIBLE_DEVICES=""``) whenever ``pynvml`` is installed, eliminating
    the host-side perturbation caused by spawning ``nvidia-smi`` from an
    in-process thread. Falls back to the threaded ``nvidia-smi`` path when
    ``pynvml`` is unavailable or ``backend="smi_thread"`` is explicitly requested.

    Use as a context manager around a sample loop to keep one NVML sidecar alive
    across samples while slicing exact ``[t0_ns, t1_ns]`` windows per sample.
    """

    def __init__(
        self,
        interval_s: float = 0.05,
        stop_timeout_s: float = SMI_TIMEOUT_S + 1.0,
        *,
        backend: SamplerBackend = "auto",
        gpu_uuid: str | None = None,
        gpu_index: int = 0,
    ) -> None:
        if not math.isfinite(interval_s) or interval_s <= 0:
            raise ValueError(f"interval_s must be positive finite, got {interval_s!r}")
        if not math.isfinite(stop_timeout_s) or stop_timeout_s <= 0:
            raise ValueError(f"stop_timeout_s must be positive finite, got {stop_timeout_s!r}")
        if backend not in {"auto", "nvml_process", "smi_thread"}:
            raise ValueError(f"backend must be 'auto', 'nvml_process', or 'smi_thread', got {backend!r}")
        if gpu_index < 0:
            raise ValueError(f"gpu_index must be non-negative, got {gpu_index!r}")
        self.interval_s = interval_s
        self.stop_timeout_s = stop_timeout_s
        self.backend: SamplerBackend = backend
        self.gpu_uuid = gpu_uuid
        self.gpu_index = gpu_index
        self.polls: list[dict[str, Any]] = []

        self._active_backend: Literal["nvml_process", "smi_thread"] | None = None
        self._running = False
        self._persistent = False

        # Threaded nvidia-smi fallback state.
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        # Out-of-process NVML sidecar state.
        self._proc: subprocess.Popen[bytes] | None = None
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self._log_path: Path | None = None
        self._window_t0_ns: int | None = None

    def _resolve_backend(self) -> Literal["nvml_process", "smi_thread"]:
        if self.backend == "smi_thread":
            return "smi_thread"
        if self.backend == "nvml_process":
            return "nvml_process"
        return "nvml_process" if _can_use_nvml_sidecar() else "smi_thread"

    def __enter__(self) -> GpuSampler:
        if self._resolve_backend() == "nvml_process":
            self._spawn_nvml_sidecar()
        self._persistent = True
        return self

    def __exit__(self, *_exc: object) -> None:
        self._persistent = False
        self.close()

    def close(self) -> None:
        """Stop any running sampler thread and reap any out-of-process NVML sidecar."""
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=self.stop_timeout_s)
            if not thread.is_alive():
                self._thread = None
        proc = self._proc
        self._proc = None
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=min(3.0, self.stop_timeout_s))
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            if proc.stderr is not None:
                proc.stderr.close()
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None
        self._log_path = None
        self._window_t0_ns = None
        if self._thread is None:
            self._running = False

    def _spawn_nvml_sidecar(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self.close()
        target_uuid, target_index = _resolve_nvml_target(self.gpu_uuid, self.gpu_index)
        self._tmpdir = tempfile.TemporaryDirectory(prefix="bioir_nvml_")
        self._log_path = Path(self._tmpdir.name) / "nvml_polls.jsonl"
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--nvml-sidecar",
            "--interval",
            str(self.interval_s),
            "--out",
            str(self._log_path),
            "--parent-pid",
            str(os.getpid()),
        ]
        if target_uuid is not None:
            cmd.extend(["--uuid", target_uuid])
        else:
            cmd.extend(["--index", str(target_index if target_index is not None else self.gpu_index)])
        proc = subprocess.Popen(cmd, env=_sidecar_env(), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        self._proc = proc
        deadline = time.monotonic() + min(15.0, self.stop_timeout_s)
        while True:
            if proc.poll() is not None:
                err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr is not None else ""
                self.close()
                raise RuntimeError(f"NVML sidecar exited before first poll: {err[-400:]}")
            if time.monotonic() >= deadline:
                self.close()
                raise RuntimeError("NVML sidecar timed out waiting for first poll")
            if self._log_path.is_file():
                with self._log_path.open("rb") as stream:
                    if stream.readline().endswith(b"\n"):
                        return
            time.sleep(0.01)

    def _read_nvml_window(self, t0_ns: int, t1_ns: int) -> list[dict[str, Any]]:
        if self._log_path is None or not self._log_path.is_file():
            return []
        deadline = time.monotonic() + min(2.0, self.stop_timeout_s)
        while True:
            rows: list[dict[str, Any]] = []
            seen_after = False
            with self._log_path.open("rb") as stream:
                for raw in stream:
                    if not raw.endswith(b"\n"):
                        continue
                    row = json.loads(raw)
                    ts = int(row["monotonic_ns"])
                    if ts > t1_ns:
                        seen_after = True
                        break
                    if ts >= t0_ns:
                        rows.append(row)
            if seen_after or time.monotonic() >= deadline or (self._proc is not None and self._proc.poll() is not None):
                return rows
            time.sleep(min(0.01, self.interval_s / 2.0))

    def start(self) -> None:
        """Begin sampling for one measured forward."""
        if self._running or (self._thread is not None and self._thread.is_alive()):
            raise RuntimeError("GPU sampler is already running; call stop() first")
        self.polls = []
        chosen = self._resolve_backend()
        self._active_backend = chosen
        if chosen == "nvml_process":
            self._spawn_nvml_sidecar()
            self._window_t0_ns = time.monotonic_ns()
            self._running = True
            return
        self._stop.clear()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        """End sampling and return the busy-poll summary for the completed forward."""
        if self._active_backend == "nvml_process":
            t1_ns = time.monotonic_ns()
            t0_ns = self._window_t0_ns if self._window_t0_ns is not None else t1_ns
            try:
                self.polls = self._read_nvml_window(t0_ns, t1_ns)
            finally:
                self._running = False
                self._window_t0_ns = None
                if not self._persistent:
                    self.close()
            return summarize_polls(self.polls)

        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.stop_timeout_s)
            if self._thread.is_alive():
                raise RuntimeError("GPU sampler did not stop; nvidia-smi is not returning")
            self._thread = None
        self._running = False
        return summarize_polls(self.polls)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.polls.append(query_gpu_snapshot())
            except (OSError, subprocess.SubprocessError, RuntimeError):
                pass
            self._stop.wait(self.interval_s)


def aggregate_file_telemetry(samples: dict[str, Any]) -> dict[str, Any]:
    """Min of mins, max of maxes, mean of means over ok rows."""
    rows = [row["gpu_telemetry"] for row in samples.values() if row.get("status") == "ok" and row.get("gpu_telemetry")]
    throttle: set[str] = set()
    n_busy_total = 0
    for tel in rows:
        n_busy_total += int(tel.get("n_busy") or 0)
        throttle.update(tel.get("throttle") or [])

    def collect(field: str) -> dict[str, float] | None:
        mins: list[float] = []
        maxs: list[float] = []
        means: list[float] = []
        for tel in rows:
            obj = tel.get(field)
            if not obj:
                continue
            if obj.get("min") is not None:
                mins.append(float(obj["min"]))
            if obj.get("max") is not None:
                maxs.append(float(obj["max"]))
            if obj.get("mean") is not None:
                means.append(float(obj["mean"]))
        if not means:
            return None
        return {"min": min(mins), "max": max(maxs), "mean": statistics.fmean(means)}

    return {
        "n_ok": len(rows),
        "n_busy_total": n_busy_total,
        "power_draw_w": collect("power_draw_w"),
        "clocks_sm_mhz": collect("clocks_sm_mhz"),
        "clocks_graphics_mhz": collect("clocks_graphics_mhz"),
        "clocks_memory_mhz": collect("clocks_memory_mhz"),
        "throttle": sorted(throttle),
    }


def _main() -> None:
    parser = argparse.ArgumentParser(description="Out-of-process NVML telemetry sidecar.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--nvml-sidecar", action="store_true")
    mode.add_argument("--probe-nvml", action="store_true")
    parser.add_argument("--interval", type=float, default=0.05)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--uuid", default=None)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--parent-pid", type=int, default=None)
    args = parser.parse_args()
    if args.probe_nvml:
        raise SystemExit(0 if importlib.util.find_spec("pynvml") is not None else 1)
    if args.out is None:
        parser.error("--out is required with --nvml-sidecar")
    _collect_nvml_sidecar(
        args.out,
        args.interval,
        gpu_uuid=args.uuid,
        gpu_index=args.index,
        parent_pid=args.parent_pid,
    )


if __name__ == "__main__":
    _main()
