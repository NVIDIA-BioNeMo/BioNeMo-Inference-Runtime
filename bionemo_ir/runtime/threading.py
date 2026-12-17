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
"""Container cgroup-aware CPU thread defaults for BLAS/OpenMP and PyTorch.

Large GPU hosts expose 112-256 logical CPUs via ``os.cpu_count()``, while
Kubernetes/Slurm/NIM containers often enforce a smaller cgroup CPU quota (e.g.
4-16 vCPUs). Without clamping, OpenBLAS (triggered on ``import scipy`` /
``numpy.testing``) and PyTorch LibOMP spawn 112-224 threads that contend on the
cgroup quota, causing 5-25 s cold-start stalls during imports and weight loading.
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

_AUTO_THREADS_ENV = "BIOIR_AUTO_THREADS"
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})
_DEFAULT_MAX_BLAS_THREADS = 8
_TORCH_THREAD_ENV_KEYS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
_THREAD_ENV_KEYS = (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
# Records only env values synthesized by configure_default_thread_env so
# caller-owned OMP_NUM_THREADS / MKL_NUM_THREADS settings are never overridden.
_GENERATED_THREAD_ENV: dict[str, str] = {}


def _read_cgroup_v2_max(directory: Path) -> int | None:
    try:
        parts = (directory / "cpu.max").read_text(encoding="utf-8").strip().split()
        if len(parts) == 2 and parts[0] != "max":
            quota, period = int(parts[0]), int(parts[1])
            if quota > 0 and period > 0:
                return max(1, math.ceil(quota / period))
    except (OSError, ValueError):
        pass
    return None


def _read_cgroup_v1_quota(directory: Path) -> int | None:
    try:
        quota = int((directory / "cpu.cfs_quota_us").read_text(encoding="utf-8").strip())
        period = int((directory / "cpu.cfs_period_us").read_text(encoding="utf-8").strip())
        if quota > 0 and period > 0:
            return max(1, math.ceil(quota / period))
    except (OSError, ValueError):
        pass
    return None


def _parse_proc_cgroup(proc_cgroup: Path) -> tuple[str | None, str | None]:
    """Return ``(v2_rel_path, v1_cpu_rel_path)`` from ``/proc/self/cgroup``."""
    v2_path: str | None = None
    v1_cpu_path: str | None = None
    try:
        lines = proc_cgroup.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None, None
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        hierarchy_id, controllers, rel = parts
        if hierarchy_id == "0" and controllers == "":
            v2_path = rel.strip()
        elif "cpu" in controllers.split(","):
            v1_cpu_path = rel.strip()
    return v2_path, v1_cpu_path


def _walk_cgroup_dirs(root: Path, rel_path: str | None) -> list[Path]:
    """Return visible cgroup directories from *root* down to ``root / rel_path``."""
    dirs: list[Path] = [root]
    if rel_path:
        current = root
        for part in Path(rel_path.lstrip("/")).parts:
            if part in ("", ".", ".."):
                continue
            current = current / part
            if current.is_dir():
                dirs.append(current)
            else:
                break
    return dirs


def _parse_mountinfo_cgroups(mountinfo: Path) -> tuple[list[tuple[str, Path]], list[tuple[str, Path]]]:
    """Return ``(v2_mounts, v1_cpu_mounts)`` as ``(mount_root, mount_point)`` pairs."""
    v2_mounts: list[tuple[str, Path]] = []
    v1_mounts: list[tuple[str, Path]] = []
    try:
        lines = mountinfo.read_text(encoding="utf-8").splitlines()
    except OSError:
        return [], []
    for line in lines:
        sep = line.find(" - ")
        if sep == -1:
            continue
        left = line[:sep].split()
        right = line[sep + 3 :].split()
        if len(left) < 5 or len(right) < 3:
            continue
        mount_root, mount_point = left[3], Path(left[4])
        fs_type = right[0]
        super_opts = right[2].split(",") if len(right) >= 3 else []
        if fs_type == "cgroup2":
            v2_mounts.append((mount_root, mount_point))
        elif fs_type == "cgroup" and "cpu" in super_opts:
            v1_mounts.append((mount_root, mount_point))
    return v2_mounts, v1_mounts


def _relative_to_mount_root(rel_path: str | None, mount_root: str) -> tuple[bool, str | None]:
    """Map ``rel_path`` relative to ``mount_root``; return ``(contains_process, effective_rel)``."""
    norm_root = "/" + mount_root.strip("/")
    if not rel_path:
        return (norm_root == "/", None)
    norm_rel = "/" + rel_path.strip("/")
    if norm_root == "/":
        return True, norm_rel
    if norm_rel == norm_root:
        return True, "/"
    if norm_rel.startswith(norm_root + "/"):
        return True, norm_rel[len(norm_root) :]
    return False, None


def _applicable_mounts(
    mounts: list[tuple[str, Path]], rel_path: str | None, fallback_roots: list[Path]
) -> list[tuple[Path, str | None]]:
    """Select mounts whose root contains *rel_path*, falling back to root-only inspection when none match."""
    if not mounts:
        return [(root, rel_path) for root in fallback_roots]
    matched: list[tuple[Path, str | None]] = []
    for mount_root, mount_point in mounts:
        contains, eff_rel = _relative_to_mount_root(rel_path, mount_root)
        if contains:
            matched.append((mount_point, eff_rel))
    if matched:
        return matched
    # Container cgroup namespaces may expose an external mount_root while /proc/self/cgroup is "/".
    if rel_path in (None, "/"):
        return [(mount_point, None) for _, mount_point in mounts]
    return [(root, None) for root in fallback_roots]


def _cgroup_cpu_quota(
    proc_cgroup: Path = Path("/proc/self/cgroup"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
    proc_mountinfo: Path = Path("/proc/self/mountinfo"),
) -> int | None:
    """Return the tightest visible cgroup CPU quota for this process, or ``None`` if unlimited."""
    v2_rel, v1_rel = _parse_proc_cgroup(proc_cgroup)
    v2_mounts, v1_mounts = _parse_mountinfo_cgroups(proc_mountinfo)
    limits: list[int] = []

    # cgroup v2: resolve membership against mounts that contain this process's cgroup.
    for mount_point, eff_rel in _applicable_mounts(v2_mounts, v2_rel, [cgroup_root]):
        for directory in _walk_cgroup_dirs(mount_point, eff_rel):
            limit = _read_cgroup_v2_max(directory)
            if limit is not None:
                limits.append(limit)
    if limits:
        return min(limits)

    # cgroup v1 fallback across cpu / cpu,cpuacct mount hierarchies.
    v1_fallbacks = [cgroup_root / name for name in ("cpu", "cpu,cpuacct")]
    for mount_point, eff_rel in _applicable_mounts(v1_mounts, v1_rel, v1_fallbacks):
        if not mount_point.is_dir():
            continue
        for directory in _walk_cgroup_dirs(mount_point, eff_rel):
            limit = _read_cgroup_v1_quota(directory)
            if limit is not None:
                limits.append(limit)
    return min(limits) if limits else None


def _constrained_cgroup_cpu_quota(
    proc_cgroup: Path = Path("/proc/self/cgroup"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
    proc_mountinfo: Path = Path("/proc/self/mountinfo"),
) -> int | None:
    """Return the cgroup CPU quota only when it is strictly below ``os.cpu_count()``.

    Uncapped bare-metal hosts (no cgroup limit or quota >= host CPUs) return
    ``None`` so importing ``bionemo_ir`` never globally throttles customer
    processes.
    """
    quota = _cgroup_cpu_quota(
        proc_cgroup=proc_cgroup,
        cgroup_root=cgroup_root,
        proc_mountinfo=proc_mountinfo,
    )
    if quota is None:
        return None
    host = os.cpu_count()
    if host is None or host <= 0 or quota >= host:
        return None
    return quota


def effective_cpu_count() -> int:
    """Return the effective CPU budget visible to this process (cgroup quota & affinity aware)."""
    return _cpu_budget(_cgroup_cpu_quota())


def _cpu_budget(quota: int | None) -> int:
    candidates: list[int] = []
    if quota is not None:
        candidates.append(quota)
    if hasattr(os, "sched_getaffinity"):
        try:
            affinity = len(os.sched_getaffinity(0))
            if affinity > 0:
                candidates.append(affinity)
        except OSError:
            pass
    host = os.cpu_count()
    if host is not None and host > 0:
        candidates.append(host)
    return max(1, min(candidates)) if candidates else 1


def _auto_threads_enabled() -> bool:
    raw = os.environ.get(_AUTO_THREADS_ENV)
    return raw is None or raw.strip().lower() not in _FALSE_VALUES


def _has_caller_torch_thread_override() -> bool:
    """Return ``True`` when the caller explicitly set ``OMP_NUM_THREADS`` or ``MKL_NUM_THREADS``."""
    for key in _TORCH_THREAD_ENV_KEYS:
        val = os.environ.get(key)
        if val is not None and _GENERATED_THREAD_ENV.get(key) != val:
            return True
    return False


def configure_default_thread_env(max_threads: int = _DEFAULT_MAX_BLAS_THREADS) -> int | None:
    """Set conservative BLAS/OpenMP thread env defaults in cgroup-throttled containers.

    No-op on uncapped bare-metal hosts (when no cgroup CPU quota strictly below
    ``os.cpu_count()`` is active). Must run before ``torch``, ``numpy``, or
    ``scipy`` initialize their native thread pools. Existing environment
    variables are never overwritten, and if the caller explicitly set
    ``OMP_NUM_THREADS``, ``MKL_NUM_THREADS`` is left unset so PyTorch preserves
    the caller's OpenMP thread limit.
    """
    if not _auto_threads_enabled():
        return None
    quota = _constrained_cgroup_cpu_quota()
    if quota is None:
        return None
    target = max(1, min(_cpu_budget(quota), max_threads))
    target_str = str(target)
    omp_val = os.environ.get("OMP_NUM_THREADS")
    caller_set_omp = omp_val is not None and _GENERATED_THREAD_ENV.get("OMP_NUM_THREADS") != omp_val
    for key in _THREAD_ENV_KEYS:
        if key == "MKL_NUM_THREADS" and caller_set_omp and key not in os.environ:
            continue
        if key not in os.environ:
            os.environ[key] = target_str
            _GENERATED_THREAD_ENV[key] = target_str
    return target


def configure_torch_threads(max_threads: int = _DEFAULT_MAX_BLAS_THREADS) -> int | None:
    """Clamp PyTorch's intra-op thread count when a cgroup CPU quota is below host CPUs.

    PyTorch initializes its LibOMP thread pool from host ``cpu_count()`` (e.g. 144 on a
    288-CPU node) even when a Kubernetes cgroup limits the pod to 8-16 vCPUs, causing
    ~10x CPU slowdowns during weight loading and featurization. No-op on uncapped
    bare-metal hosts; caller-owned ``OMP_NUM_THREADS`` / ``MKL_NUM_THREADS`` overrides
    are always honored.
    """
    if not _auto_threads_enabled() or _has_caller_torch_thread_override():
        return None
    quota = _constrained_cgroup_cpu_quota()
    if quota is None:
        return None
    import torch

    target = max(1, min(_cpu_budget(quota), max_threads))
    if torch.get_num_threads() > target:
        torch.set_num_threads(target)
    return target


@contextmanager
def clamped_torch_threads(max_threads: int = _DEFAULT_MAX_BLAS_THREADS) -> Iterator[None]:
    """Temporarily clamp ``torch.set_num_threads`` during CPU-heavy init/weight loading.

    Protects both containers and bare-metal callers from 64-224 thread LibOMP
    contention during small-tensor ``__init__`` / ``load_weights`` / conversion,
    restoring the caller's original thread count on exit. Caller-owned
    ``OMP_NUM_THREADS`` / ``MKL_NUM_THREADS`` overrides are always honored.
    """
    if not _auto_threads_enabled() or _has_caller_torch_thread_override():
        yield
        return

    import torch

    previous = torch.get_num_threads()
    if previous == 1:
        yield
        return
    target = max(1, min(effective_cpu_count(), max_threads))
    if previous <= target:
        yield
        return
    torch.set_num_threads(target)
    try:
        yield
    finally:
        torch.set_num_threads(previous)
