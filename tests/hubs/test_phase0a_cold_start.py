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
"""Unit tests for Phase 0A cold-start optimizations: Grace ATS mmap guard, cgroup threading, and pure-NumPy block_diag."""

from __future__ import annotations

import os
import platform
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

import bionemo_ir.runtime.threading as threading_mod
from bionemo_ir.hubs.local import host_allows_checkpoint_mmap, should_use_checkpoint_mmap
from bionemo_ir.models.openfold2.components.msa_pairing import block_diag
from bionemo_ir.runtime.threading import (
    _cgroup_cpu_quota,
    clamped_torch_threads,
    configure_default_thread_env,
    configure_torch_threads,
    effective_cpu_count,
)


def _make_zip_file(path: Path) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("data.pkl", b"placeholder")
    return path


def test_should_use_checkpoint_mmap_disables_on_grace_aarch64(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt = _make_zip_file(tmp_path / "model.ckpt")
    st = tmp_path / "model.safetensors"
    st.write_bytes(b"not-a-zip")

    monkeypatch.delenv("BIOIR_CHECKPOINT_MMAP", raising=False)
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(platform, "machine", lambda: "aarch64")
    assert host_allows_checkpoint_mmap() is False
    assert should_use_checkpoint_mmap(ckpt) is False

    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    assert host_allows_checkpoint_mmap() is True
    assert should_use_checkpoint_mmap(ckpt) is True
    # ZIP check stays scoped to torch.load zip checkpoints, while host policy applies to safetensors too.
    assert should_use_checkpoint_mmap(st) is False

    # Explicit environment overrides win over auto-detection.
    monkeypatch.setenv("BIOIR_CHECKPOINT_MMAP", "0")
    assert host_allows_checkpoint_mmap() is False
    assert should_use_checkpoint_mmap(ckpt) is False
    monkeypatch.setattr(platform, "machine", lambda: "aarch64")
    monkeypatch.setenv("BIOIR_CHECKPOINT_MMAP", "1")
    assert host_allows_checkpoint_mmap() is True
    assert should_use_checkpoint_mmap(ckpt) is True


def test_cgroup_cpu_quota_reads_process_cgroup_and_ancestors(tmp_path: Path) -> None:
    cgroup_root = tmp_path / "cgroup"
    job_dir = cgroup_root / "slice" / "job"
    job_dir.mkdir(parents=True)
    (cgroup_root / "cpu.max").write_text("max 100000\n", encoding="utf-8")
    (cgroup_root / "slice" / "cpu.max").write_text("600000 100000\n", encoding="utf-8")
    (job_dir / "cpu.max").write_text("200000 100000\n", encoding="utf-8")

    proc_cgroup = tmp_path / "proc_cgroup"
    proc_cgroup.write_text("0::/slice/job\n", encoding="utf-8")
    missing_mountinfo = tmp_path / "no_mountinfo"
    assert _cgroup_cpu_quota(proc_cgroup=proc_cgroup, cgroup_root=cgroup_root, proc_mountinfo=missing_mountinfo) == 2

    # When child is unlimited, ancestor quota still applies.
    (job_dir / "cpu.max").write_text("max 100000\n", encoding="utf-8")
    assert _cgroup_cpu_quota(proc_cgroup=proc_cgroup, cgroup_root=cgroup_root, proc_mountinfo=missing_mountinfo) == 6

    # Bind-mounted tenant root: /tenant mounted at cgroup_root with membership /tenant/job -> cgroup_root/job/cpu.max.
    tenant_root = tmp_path / "tenant_cg"
    (tenant_root / "job").mkdir(parents=True)
    (tenant_root / "cpu.max").write_text("max 100000\n", encoding="utf-8")
    (tenant_root / "job" / "cpu.max").write_text("200000 100000\n", encoding="utf-8")
    proc_cgroup.write_text("0::/tenant/job\n", encoding="utf-8")
    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_text(
        f"31 24 0:28 /tenant {tenant_root} rw,nosuid - cgroup2 cgroup2 rw\n",
        encoding="utf-8",
    )
    assert _cgroup_cpu_quota(proc_cgroup=proc_cgroup, cgroup_root=tenant_root, proc_mountinfo=mountinfo) == 2

    # Unrelated subtree mount listed before the full hierarchy must be ignored.
    other_root = tmp_path / "other_cg"
    other_root.mkdir(parents=True)
    (other_root / "cpu.max").write_text("max 100000\n", encoding="utf-8")
    full_root = tmp_path / "full_cg"
    (full_root / "tenant" / "job").mkdir(parents=True)
    (full_root / "cpu.max").write_text("max 100000\n", encoding="utf-8")
    (full_root / "tenant" / "job" / "cpu.max").write_text("200000 100000\n", encoding="utf-8")
    mountinfo.write_text(
        f"30 24 0:28 /other {other_root} rw,nosuid - cgroup2 cgroup2 rw\n"
        f"31 24 0:28 / {full_root} rw,nosuid - cgroup2 cgroup2 rw\n",
        encoding="utf-8",
    )
    assert _cgroup_cpu_quota(proc_cgroup=proc_cgroup, cgroup_root=other_root, proc_mountinfo=mountinfo) == 2


def test_configure_default_thread_env_respects_existing_and_opt_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(threading_mod, "_GENERATED_THREAD_ENV", {})
    monkeypatch.delenv("BIOIR_AUTO_THREADS", raising=False)
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    # Bare-metal / uncapped (no cgroup quota < host_cpus): no-op, never mutates env.
    monkeypatch.setattr(threading_mod, "_constrained_cgroup_cpu_quota", lambda: None)
    assert configure_default_thread_env(max_threads=4) is None
    assert "OPENBLAS_NUM_THREADS" not in os.environ
    assert "MKL_NUM_THREADS" not in os.environ

    # Constrained cgroup container (quota < host_cpus): clamps unset defaults.
    monkeypatch.setattr(threading_mod, "_constrained_cgroup_cpu_quota", lambda: 12)
    target = configure_default_thread_env(max_threads=4)
    assert target is not None and 1 <= target <= 4
    assert os.environ["OPENBLAS_NUM_THREADS"] == str(target)
    # Never overwrite an explicit caller setting or inject a larger MKL_NUM_THREADS over OMP_NUM_THREADS.
    assert os.environ["OMP_NUM_THREADS"] == "1"
    assert "MKL_NUM_THREADS" not in os.environ

    monkeypatch.setenv("BIOIR_AUTO_THREADS", "0")
    assert configure_default_thread_env(max_threads=4) is None


def test_constrained_cgroup_cpu_quota_distinguishes_bare_metal_and_container(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: 64)
    monkeypatch.setattr(threading_mod, "_cgroup_cpu_quota", lambda **_: None)
    assert threading_mod._constrained_cgroup_cpu_quota() is None
    monkeypatch.setattr(threading_mod, "_cgroup_cpu_quota", lambda **_: 64)
    assert threading_mod._constrained_cgroup_cpu_quota() is None
    monkeypatch.setattr(threading_mod, "_cgroup_cpu_quota", lambda **_: 128)
    assert threading_mod._constrained_cgroup_cpu_quota() is None
    monkeypatch.setattr(threading_mod, "_cgroup_cpu_quota", lambda **_: 12)
    assert threading_mod._constrained_cgroup_cpu_quota() == 12


def test_configure_and_clamped_torch_threads_honor_caller_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(threading_mod, "_GENERATED_THREAD_ENV", {})
    monkeypatch.delenv("BIOIR_AUTO_THREADS", raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    before = torch.get_num_threads()
    try:
        # Uncapped bare metal: configure_torch_threads is a no-op, while scoped clamped_torch_threads clamps and restores.
        torch.set_num_threads(4)
        monkeypatch.setattr(threading_mod, "_constrained_cgroup_cpu_quota", lambda: None)
        assert configure_torch_threads(max_threads=2) is None
        assert torch.get_num_threads() == 4
        with clamped_torch_threads(max_threads=1):
            assert torch.get_num_threads() == 1
        assert torch.get_num_threads() == 4

        @clamped_torch_threads(max_threads=1)
        def load() -> None:
            assert torch.get_num_threads() == 1
            raise ValueError("invalid checkpoint")

        with pytest.raises(ValueError, match="invalid checkpoint"):
            load()
        assert torch.get_num_threads() == 4

        # Constrained cgroup container: configure_torch_threads clamps globally.
        monkeypatch.setattr(threading_mod, "_constrained_cgroup_cpu_quota", lambda: 12)
        target = configure_torch_threads(max_threads=2)
        assert target is not None and torch.get_num_threads() <= 2
        with clamped_torch_threads(max_threads=1):
            assert torch.get_num_threads() == 1
        assert torch.get_num_threads() <= 2
        assert effective_cpu_count() >= 1

        # Caller-owned OMP_NUM_THREADS / MKL_NUM_THREADS exempts both clamps.
        torch.set_num_threads(4)
        monkeypatch.setenv("OMP_NUM_THREADS", "4")
        assert configure_torch_threads(max_threads=1) is None
        assert torch.get_num_threads() == 4
        with clamped_torch_threads(max_threads=1):
            assert torch.get_num_threads() == 4
    finally:
        torch.set_num_threads(before)


def test_pure_numpy_block_diag_matches_expected_layout_and_padding() -> None:
    a = np.array([[1, 2], [3, 4]], dtype=np.int32)
    b = np.array([[5, 6, 7]], dtype=np.int32)
    out = block_diag(a, b, pad_value=-1)
    expected = np.array(
        [
            [1, 2, -1, -1, -1],
            [3, 4, -1, -1, -1],
            [-1, -1, 5, 6, 7],
        ],
        dtype=np.int32,
    )
    assert out.dtype == np.int32
    np.testing.assert_array_equal(out, expected)
    assert block_diag().shape == (1, 0)


def test_protenix_pure_numpy_periodic_table_and_so3_rotation() -> None:
    from bionemo_ir.models.protenix.components.feature_generators import _ELEMENT_INDEX, _random_rotation_matrix

    assert len(_ELEMENT_INDEX) == 118
    assert _ELEMENT_INDEX["H"] == 0
    assert _ELEMENT_INDEX["C"] == 5
    assert _ELEMENT_INDEX["N"] == 6
    assert _ELEMENT_INDEX["O"] == 7
    assert _ELEMENT_INDEX["OG"] == 117

    rng = np.random.default_rng(1234)
    for _ in range(32):
        rot = _random_rotation_matrix(rng)
        assert rot.shape == (3, 3)
        np.testing.assert_allclose(rot @ rot.T, np.eye(3), atol=1e-12)
        assert abs(float(np.linalg.det(rot)) - 1.0) < 1e-12


def test_design_cif_check_scope_skips_ccd_for_standard_amino_acids(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from bionemo_ir.data.writers import design_cif

    monkeypatch.setattr(
        design_cif,
        "dictionary_component",
        lambda name: (_ for _ in ()).throw(AssertionError(f"unexpected CCD lookup for {name}")),
    )
    structure = SimpleNamespace(
        res_name=np.array(["ALA", "GLY", "VAL", "LEU"]),
        chain_id=np.array(["A", "A", "A", "A"]),
        annotations={},
        categories={},
    )
    names, entities = design_cif._check_scope(structure, np.array([0, 1, 2, 3]))
    assert names == ["ALA", "GLY", "VAL", "LEU"]
    assert entities.tolist() == ["1", "1", "1", "1"]


def test_fp32_projection_streaming_skips_unused_plain_and_mixed_at_init(monkeypatch: pytest.MonkeyPatch) -> None:
    from bionemo_ir.dsl_kernels.triton import fused_ln_proj_moveaxis_pad as mod
    from bionemo_ir.dsl_kernels.triton.fused_ln_proj_moveaxis_pad import FusedLNProjMoveaxisPad

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(FusedLNProjMoveaxisPad, "_global_cache", {})
    monkeypatch.setattr(mod, "_streaming_tuning", lambda _: mod._STREAMING_TUNING[90])
    calls: list[tuple[object, object]] = []

    def _stub(self, dtypes, ln_dtype, kwargs, proj_dtype=None):
        calls.append((ln_dtype, proj_dtype))
        return {}

    monkeypatch.setattr(FusedLNProjMoveaxisPad, "_compile_streaming", _stub)
    op = FusedLNProjMoveaxisPad(D=128, H=16, rms_norm=True, fp32_projection=True)
    op._ensure_streaming_compiled([torch.bfloat16])
    assert calls and all(ln_dt is torch.float32 and proj_dt is torch.float32 for ln_dt, proj_dt in calls)

    calls.clear()
    op._ensure_streaming_compiled([torch.bfloat16], fp32_projection=False)
    assert set(calls) == {(None, None), (torch.float32, None)}
    calls.clear()
    op._ensure_streaming_compiled([torch.bfloat16])
    assert not calls
