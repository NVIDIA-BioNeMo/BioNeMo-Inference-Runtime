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
"""CPU checks for the shared helpers the bench-perf-oss skill ships."""

import copy
import importlib.util
import json
import stat
import subprocess
import threading
from pathlib import Path

import pytest

HARNESS = Path(__file__).resolve().parents[2] / "skills" / "bench-perf-oss" / "harness"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"bench_perf_oss_{name}", HARNESS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


timing = _load("timing")
scoring = _load("scoring")
telemetry = _load("gpu_telemetry")
speedup = _load("summarize_speedup")
check = _load("check_results")


def test_scorer_does_not_inherit_credentials_or_oss_imports(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NGC_API_KEY", "test-key")
    monkeypatch.setenv("PYTHONPATH", "/unrelated/oss")
    monkeypatch.setenv("UNRELATED_SERVICE_TOKEN", "test-token")
    monkeypatch.setenv("LANG", "C.UTF-8")
    env = scoring._scorer_env()
    assert env["LANG"] == "C.UTF-8"
    assert env["PYTHONNOUSERSITE"] == "1"
    assert "NGC_API_KEY" not in env
    assert "UNRELATED_SERVICE_TOKEN" not in env
    assert "PYTHONPATH" not in env
    assert scoring.os.environ["PYTHONPATH"] == "/unrelated/oss"


def _row(residues, forward_s, **extra):
    row = {
        "residues": residues,
        "status": "ok",
        "forward_s": [forward_s],
        "peak_alloc_gb": 1.0,
        "peak_reserved_gb": 1.5,
        "gpu_telemetry": {"n_polls": 3, "n_busy": 3, "throttle": []},
        "unpaired_msas": [],
        "paired_msas": [],
        "templates": [],
        "template_status": "none_declared",
        "n_templates_supplied": 0,
        "n_templates_attached": 0,
        "lddt": 0.8,
        "dockq": None,
        "dockq_status": "single_chain",
        "dockq_scope": "protein_only",
    }
    row.update(extra)
    return row


def _result(backend, samples):
    data = {
        "backend": backend,
        "model_source": "boltz-2",
        "gpu": {"device_name": "test"},
        "config": {"recycling_steps": 3},
        "warmup": 1,
        "repeats": 1,
        "samples": samples,
        "gpu_telemetry": {
            "n_ok": sum(row.get("status") == "ok" for row in samples.values()),
            **dict.fromkeys(check.TELEMETRY_FIELDS),
        },
    }
    if backend == "oss_compile":
        data["compile_stats"] = {"measurement_stable": True, "compile_dynamic": None}
        for row in samples.values():
            row.setdefault("warmup_compile_delta", 1)
            row.setdefault("measure_compile_delta", 0)
    return data


def _write_results(results, bioir, eager, compiled=None):
    results.mkdir(parents=True, exist_ok=True)
    (results / "bioir_forward.json").write_text(json.dumps(_result("bioir_build_workflow", bioir)))
    (results / "oss_eager.json").write_text(json.dumps(_result("oss_eager", eager)))
    if compiled is not None:
        (results / "oss_compile.json").write_text(json.dumps(_result("oss_compile", compiled)))


def test_residues_sum_every_polymer_chain():
    item = {
        "polymers": [
            {"polymer_type": "protein", "chain_id": "A", "sequence": "M" * 867},
            {"polymer_type": "protein", "chain_id": "B", "sequence": "M" * 867},
            {"polymer_type": "rna", "chain_id": ["C", "D"], "sequence": "ACGU"},
            {"polymer_type": "ligand", "chain_id": "E", "sequence": "ATP"},
        ]
    }
    assert timing.residues_all_chains(item) == 867 + 867 + 2 * 4


def test_speedup_bins_and_empty_bin(tmp_path):
    results = tmp_path / "results"
    bioir = {"a": _row(100, 1.0), "b": _row(300, 2.0), "c": _row(800, 4.0)}
    eager = {"a": _row(100, 2.0), "b": _row(300, 8.0), "c": _row(800, 4.0)}
    _write_results(results, bioir, eager)

    payload = speedup.summarize(results)

    block = payload["vs_eager"]
    assert block["overall"]["n"] == 3
    assert block["overall"]["geomean"] == pytest.approx((2.0 * 4.0 * 1.0) ** (1 / 3))
    assert block["overall"]["median"] == pytest.approx(2.0)
    assert block["short"]["ids"] == ["a", "b"]
    assert block["medium"]["ids"] == ["c"]
    assert block["long"] == {"n": 0, "geomean": None, "median": None, "ids": [], "rule": "residues > 1024"}
    assert "vs_compile" not in payload
    assert json.loads((results / "speedup.json").read_text()) == payload


def test_speedup_skips_rows_not_ok_on_both_sides(tmp_path):
    results = tmp_path / "results"
    bioir = {"a": _row(100, 1.0), "b": _row(300, 2.0)}
    eager = {"a": _row(100, 3.0), "b": {"residues": 300, "status": "oom"}}
    _write_results(results, bioir, eager, compiled={"a": _row(100, 1.5)})

    payload = speedup.summarize(results)

    assert payload["vs_eager"]["overall"]["ids"] == ["a"]
    assert payload["vs_compile"]["overall"]["geomean"] == pytest.approx(1.5)


def test_valid_results_have_no_problems():
    samples = {"a": _row(100, 1.0), "b": _row(300, 2.0, dockq=0.6, dockq_status="ok")}
    files = {
        "bioir": _result("bioir_build_workflow", copy.deepcopy(samples)),
        "eager": _result("oss_eager", copy.deepcopy(samples)),
        "compile": _result("oss_compile", copy.deepcopy(samples)),
    }
    assert [p for data in files.values() for p in check.check_file(data)] == []
    assert check.check_pair(files) == []


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"dockq": 0.0}, "dockq must be null"),
        ({"forward_s": [1.0, 1.1]}, "forward_s must be one positive time"),
        ({"residues": 0}, "residues must be a positive int"),
        ({"status": "error"}, "status 'error' not in"),
        ({"template_status": "dropped"}, "template_status 'dropped' not in"),
        ({"n_templates_attached": 2, "n_templates_supplied": 1}, "n_templates_attached <= n_templates_supplied"),
        ({"gpu_telemetry": None}, "gpu_telemetry missing"),
        ({"gpu_telemetry": {}}, "gpu_telemetry.n_polls must be a positive int"),
        ({"gpu_telemetry": {"n_polls": 2, "n_busy": 3}}, "gpu_telemetry.n_busy must be in [0, n_polls]"),
        ({"lddt": 81.0}, "lddt must be null or in [0, 1]"),
    ],
)
def test_bad_row_is_reported(change, message):
    row = _row(100, 1.0)
    row.update(change)
    data = _result("bioir_build_workflow", {"a": row})
    assert any(message in p for p in check.check_file(data))


def test_file_telemetry_must_cover_every_ok_row():
    data = _result("bioir_build_workflow", {"a": _row(100, 1.0), "b": _row(300, 2.0)})
    data["gpu_telemetry"]["n_ok"] = 1
    assert any("gpu_telemetry.n_ok must be 2" in p for p in check.check_file(data))


@pytest.mark.parametrize("key", ["n_templates_supplied", "n_templates_attached"])
def test_boolean_counts_are_rejected(key):
    data = _result("bioir_build_workflow", {"a": _row(100, 1.0, **{key: True})})
    assert any("n_templates_attached <= n_templates_supplied" in p for p in check.check_file(data))


def test_boolean_compile_delta_is_rejected():
    data = _result("oss_compile", {"a": _row(100, 1.0, measure_compile_delta=False)})
    assert any("measure_compile_delta missing" in p for p in check.check_file(data))


def test_malformed_samples_are_reported_not_raised():
    good = _result("bioir_build_workflow", {"a": _row(100, 1.0)})
    listed = _result("oss_eager", {"a": _row(100, 1.0)})
    listed["samples"] = [listed["samples"]["a"]]
    bad_row = _result("oss_eager", {"a": _row(100, 1.0)})
    bad_row["samples"]["a"] = "oom"

    assert any("samples must be a non-empty object" in p for p in check.check_file(listed))
    assert any("samples[a] must be an object" in p for p in check.check_file(bad_row))
    assert check.check_pair({"bioir": good, "eager": listed}) == []
    assert check.check_pair({"bioir": good, "eager": bad_row}) == []


def test_compile_recapture_on_measured_forward_is_reported():
    data = _result("oss_compile", {"a": _row(100, 1.0, measure_compile_delta=1)})
    assert any("measured forward recompiled" in p for p in check.check_file(data))


def test_sides_must_agree_on_samples_and_templates():
    bioir = _result("bioir_build_workflow", {"a": _row(100, 1.0, n_templates_supplied=4, n_templates_attached=4)})
    eager = _result(
        "oss_eager",
        {"a": _row(100, 1.0, n_templates_supplied=4, n_templates_attached=3), "b": _row(300, 1.0)},
    )
    problems = check.check_pair({"bioir": bioir, "eager": eager})
    assert any("cover different samples" in p for p in problems)
    assert any("n_templates_attached differs" in p for p in problems)


@pytest.mark.parametrize(
    ("types", "n_chains", "has_gt", "expected"),
    [
        (["protein"], 2, False, "no_gt"),
        (["protein"], 1, True, "single_chain"),
        (["protein", "dna"], 3, True, "unsupported_chain_types"),
        (["rna"], 1, True, "unsupported_chain_types"),
        (["protein", "rna"], 2, False, "unsupported_chain_types"),
        (["protein", "ligand"], 2, True, None),
    ],
)
def test_dockq_skip_status(types, n_chains, has_gt, expected):
    assert scoring.dockq_skip_status(types, n_chains, has_gt) == expected


@pytest.mark.parametrize(("value", "band"), [(0.1, "incorrect"), (0.23, "acceptable"), (0.5, "medium"), (0.8, "high")])
def test_dockq_band(value, band):
    assert scoring.dockq_band(value) == band


def _fake_tool(path, body):
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


def test_score_dockq_reads_global_dockq(tmp_path):
    report = {"GlobalDockQ": 0.62, "best_mapping_str": "AB:AB", "best_result": {"AB": {"DockQ": 0.62}}}
    tool = _fake_tool(tmp_path / "DockQ", f"echo '{json.dumps(report)}' > \"$4\"\n")

    row = scoring.score_dockq(
        tool, "model.cif", "native.cif", tmp_path / "out.json", ["--short"], polymer_types=["protein"], n_chains=2
    )

    assert row["dockq"] == pytest.approx(0.62)
    assert row["dockq_status"] == "ok"
    assert row["dockq_scope"] == "protein_only"
    assert row["dockq_mapping"] == "AB:AB"


def test_score_dockq_without_native_interface_is_not_zero(tmp_path):
    tool = _fake_tool(tmp_path / "DockQ", f"echo '{scoring.NO_NATIVE_INTERFACES}' >&2\nexit 1\n")

    row = scoring.score_dockq(
        tool, "model.cif", "native.cif", tmp_path / "out.json", [], polymer_types=["protein"], n_chains=2
    )

    assert row["dockq"] is None
    assert row["dockq_status"] == "no_native_interfaces"


def test_report_without_lddt_is_a_failed_score(tmp_path):
    ost = _fake_tool(tmp_path / "ost", 'echo \'{"lddt": null}\' > "$7"\n')

    row = scoring.score_lddt(ost, "m.cif", "r.cif", tmp_path / "ost.json")

    assert row["lddt"] is None
    assert "no lddt value" in row["lddt_stderr"]


def test_unreadable_reports_are_failed_scores(tmp_path):
    ost = _fake_tool(tmp_path / "ost", 'echo "not json" > "$7"\n')
    dockq = _fake_tool(tmp_path / "DockQ", 'echo \'{"best_mapping_str": "AB:AB"}\' > "$4"\n')

    lddt = scoring.score_lddt(ost, "m.cif", "r.cif", tmp_path / "ost.json")
    row = scoring.score_dockq(
        dockq, "m.cif", "r.cif", tmp_path / "dockq.json", [], polymer_types=["protein"], n_chains=2
    )

    assert lddt["lddt"] is None
    assert "invalid lDDT report" in lddt["lddt_stderr"]
    assert (row["dockq"], row["dockq_status"]) == (None, "failed")
    assert "invalid DockQ report" in row["dockq_stderr"]


def test_score_lddt_failure_keeps_stderr(tmp_path):
    ok = _fake_tool(tmp_path / "ost_ok", 'echo \'{"lddt": 0.81}\' > "$7"\n')
    bad = _fake_tool(tmp_path / "ost_bad", "echo boom >&2\nexit 2\n")

    assert scoring.score_lddt(ok, "m.cif", "r.cif", tmp_path / "ok.json")["lddt"] == pytest.approx(0.81)
    failed = scoring.score_lddt(bad, "m.cif", "r.cif", tmp_path / "bad.json")
    assert failed["lddt"] is None
    assert "boom" in failed["lddt_stderr"]


def test_nvidia_smi_timeout_is_passed_and_survived(monkeypatch):
    seen = {}
    ready = threading.Event()

    def hung(*_args, **kwargs):
        seen["timeout"] = kwargs.get("timeout")
        ready.set()
        raise subprocess.TimeoutExpired("nvidia-smi", kwargs.get("timeout"))

    monkeypatch.setattr(telemetry.subprocess, "check_output", hung)
    sampler = telemetry.GpuSampler(interval_s=0.01)
    sampler.start()
    assert ready.wait(1.0)
    summary = sampler.stop()

    assert seen["timeout"] == telemetry.SMI_TIMEOUT_S
    assert summary["n_polls"] == 0


def test_sampler_that_cannot_stop_fails_loudly(monkeypatch):
    release = threading.Event()
    ready = threading.Event()

    def blocked():
        ready.set()
        release.wait(5.0)
        return {}

    monkeypatch.setattr(telemetry, "query_gpu_snapshot", blocked)
    sampler = telemetry.GpuSampler(interval_s=0.01, stop_timeout_s=0.05)
    sampler.start()
    try:
        assert ready.wait(1.0)
        with pytest.raises(RuntimeError, match="did not stop"):
            sampler.stop()
        with pytest.raises(RuntimeError, match="already running"):
            sampler.start()
    finally:
        release.set()


def test_telemetry_summaries_use_busy_polls_only():
    polls = [
        {"gpu_idle": "Active", "power_draw_w": 60.0, "clocks_sm_mhz": 300.0},
        {"gpu_idle": "Not Active", "power_draw_w": 500.0, "clocks_sm_mhz": 1800.0, "sw_power_cap": "Active"},
        {"gpu_idle": "Not Active", "power_draw_w": 600.0, "clocks_sm_mhz": 1700.0},
    ]
    summary = telemetry.summarize_polls(polls)
    assert summary["n_polls"] == 3
    assert summary["n_busy"] == 2
    assert summary["power_draw_w"] == {"min": 500.0, "max": 600.0, "mean": 550.0}
    assert summary["throttle"] == ["sw_power_cap"]

    aggregate = telemetry.aggregate_file_telemetry(
        {"a": {"status": "ok", "gpu_telemetry": summary}, "b": {"status": "oom", "gpu_telemetry": summary}}
    )
    assert aggregate["n_ok"] == 1
    assert aggregate["clocks_sm_mhz"] == {"min": 1700.0, "max": 1800.0, "mean": 1750.0}


def test_plot_writes_both_charts(tmp_path):
    pytest.importorskip("matplotlib")
    plot = _load("plot_latency")
    results = tmp_path / "results"
    _write_results(results, {"a": _row(100, 1.0)}, {"a": _row(100, 2.0)})
    config = tmp_path / "bench_config.json"
    config.write_text(json.dumps({"model_source": "boltz-2", "gpu_name": "test"}))

    written = plot.plot(results, config)

    assert [p.name for p in written] == ["latency_vs_residues.png", "speedup_vs_residues.png"]
    assert all(p.stat().st_size > 0 for p in written)


def test_score_dockq_sanitizes_nonfinite_interface_diagnostics(tmp_path: Path) -> None:
    # DockQ 2.1.3 writes literal Infinity for LRMSD on some small-molecule interfaces (e.g. 7R1L).
    raw_report = (
        '{"GlobalDockQ": 0.41, "best_mapping_str": "AB:AB", '
        '"best_result": {"AD": {"DockQ": 0.41, "LRMSD": Infinity, "fnat": 0.5}}}'
    )
    tool = _fake_tool(tmp_path / "DockQ", f"cat <<'EOF' > \"$4\"\n{raw_report}\nEOF\n")

    row = scoring.score_dockq(
        tool,
        "m.cif",
        "r.cif",
        tmp_path / "dockq.json",
        ["--short", "--small_molecule"],
        polymer_types=["protein", "ccd_ligand"],
        n_chains=2,
    )

    assert row["dockq_status"] == "ok"
    assert row["dockq"] == pytest.approx(0.41)
    assert row["dockq_interfaces"]["AD"]["LRMSD"] == "Infinity"
    # Strict RFC 8259 serialization must succeed without allow_nan.
    json.dumps(row, allow_nan=False)


@pytest.mark.parametrize("bad_value", ["NaN", "Infinity", "-0.1", "1.5"])
def test_scorers_reject_nonfinite_and_out_of_range_scores(tmp_path: Path, bad_value: str) -> None:
    ost = _fake_tool(tmp_path / "ost", f'echo \'{{"lddt": {bad_value}}}\' > "$7"\n')
    dockq = _fake_tool(tmp_path / "DockQ", f'echo \'{{"GlobalDockQ": {bad_value}}}\' > "$4"\n')

    lddt_row = scoring.score_lddt(ost, "m.cif", "r.cif", tmp_path / "ost.json")
    dq_row = scoring.score_dockq(
        dockq, "m.cif", "r.cif", tmp_path / "dockq.json", [], polymer_types=["protein"], n_chains=2
    )

    assert lddt_row["lddt"] is None
    assert "invalid lDDT report" in lddt_row["lddt_stderr"]
    assert dq_row["dockq"] is None
    assert dq_row["dockq_status"] == "failed"
    assert "invalid DockQ report" in dq_row["dockq_stderr"]


def test_check_results_rejects_nested_nonfinite_float() -> None:
    row = _row(100, 1.0, dockq=0.5, dockq_status="ok", dockq_interfaces={"AD": {"LRMSD": float("inf")}})
    data = _result("bioir_build_workflow", {"a": row})
    problems = check.check_file(data)
    assert any("non-finite float" in p and "dockq_interfaces.AD.LRMSD" in p for p in problems)


def test_check_results_rejects_nonfinite_on_failed_rows_and_file_config() -> None:
    failed_row = {"status": "failed", "residues": 100, "error_metric": float("nan")}
    data = _result("bioir_build_workflow", {"a": _row(100, 1.0), "b": failed_row})
    data["config"] = {"seed": 101, "bad_limit": float("inf")}
    problems = check.check_file(data)
    assert any("non-finite float" in p and "samples.b.error_metric" in p for p in problems)
    assert any("non-finite float" in p and "config.bad_limit" in p for p in problems)


def test_nvml_snapshot_bitmask_translation() -> None:
    class _FakeMem:
        used = 4 * 1024**3

    class _FakeNvml:
        NVML_CLOCK_SM = 0
        NVML_CLOCK_GRAPHICS = 1
        NVML_CLOCK_MEM = 2

        @staticmethod
        def nvmlDeviceGetCurrentClocksEventReasons(_h: object) -> int:
            return 0x04 | 0x20  # sw_power_cap + sw_thermal_slowdown, not idle

        @staticmethod
        def nvmlDeviceGetPowerUsage(_h: object) -> int:
            return 685_000

        @staticmethod
        def nvmlDeviceGetClockInfo(_h: object, clock: int) -> int:
            return {0: 1920, 1: 1920, 2: 2619}[clock]

        @staticmethod
        def nvmlDeviceGetMemoryInfo(_h: object) -> _FakeMem:
            return _FakeMem()

        @staticmethod
        def nvmlDeviceGetPerformanceState(_h: object) -> int:
            return 0

    row = telemetry.nvml_snapshot(_FakeNvml, object())
    assert row["power_draw_w"] == pytest.approx(685.0)
    assert row["clocks_sm_mhz"] == pytest.approx(1920.0)
    assert row["gpu_idle"] == "Not Active"
    assert row["sw_power_cap"] == "Active"
    assert row["sw_thermal_slowdown"] == "Active"
    assert row["hw_slowdown"] == "Not Active"
    assert row["pstate"] == "P0"
    summary = telemetry.summarize_polls([row])
    assert summary["n_busy"] == 1
    assert summary["throttle"] == ["sw_power_cap", "sw_thermal_slowdown"]


def test_nvml_snapshot_handles_unsupported_pstate_and_propagates_other_errors() -> None:
    class _FakeMem:
        used = 2 * 1024**3

    class _FakeNvmlError(Exception):
        def __init__(self, value: int) -> None:
            super().__init__(f"nvml error {value}")
            self.value = value

    class _FakeNvml:
        NVML_CLOCK_SM = 0
        NVML_CLOCK_GRAPHICS = 1
        NVML_CLOCK_MEM = 2
        NVML_ERROR_NOT_SUPPORTED = 3
        NVMLError = _FakeNvmlError

        def __init__(self, err_code: int) -> None:
            self._err_code = err_code

        @staticmethod
        def nvmlDeviceGetCurrentClocksEventReasons(_h: object) -> int:
            return 0

        @staticmethod
        def nvmlDeviceGetPowerUsage(_h: object) -> int:
            return 250_000

        @staticmethod
        def nvmlDeviceGetClockInfo(_h: object, clock: int) -> int:
            return {0: 1500, 1: 1500, 2: 2000}[clock]

        @staticmethod
        def nvmlDeviceGetMemoryInfo(_h: object) -> _FakeMem:
            return _FakeMem()

        def nvmlDeviceGetPerformanceState(self, _h: object) -> int:
            raise _FakeNvmlError(self._err_code)

    row = telemetry.nvml_snapshot(_FakeNvml(3), object())
    assert row["pstate"] == "N/A"
    with pytest.raises(_FakeNvmlError):
        telemetry.nvml_snapshot(_FakeNvml(15), object())


def test_resolve_nvml_target_honors_cuda_visible_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert telemetry._resolve_nvml_target(None, 0) == (None, 0)
    assert telemetry._resolve_nvml_target("GPU-explicit", 0) == ("GPU-explicit", None)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,5")
    assert telemetry._resolve_nvml_target(None, 0) == (None, 2)
    assert telemetry._resolve_nvml_target(None, 1) == (None, 5)
    with pytest.raises(ValueError, match="out of range"):
        telemetry._resolve_nvml_target(None, 2)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-abc123")
    assert telemetry._resolve_nvml_target(None, 0) == ("GPU-abc123", None)


def test_read_nvml_window_slices_exact_bounds(tmp_path: Path) -> None:
    sampler = telemetry.GpuSampler(interval_s=0.01, backend="nvml_process")
    log = tmp_path / "nvml_polls.jsonl"
    rows = [
        {"monotonic_ns": 90, "power_draw_w": 100.0, "gpu_idle": "Not Active"},
        {"monotonic_ns": 100, "power_draw_w": 200.0, "gpu_idle": "Not Active"},
        {"monotonic_ns": 150, "power_draw_w": 300.0, "gpu_idle": "Not Active"},
        {"monotonic_ns": 200, "power_draw_w": 400.0, "gpu_idle": "Not Active"},
        {"monotonic_ns": 250, "power_draw_w": 500.0, "gpu_idle": "Not Active"},
    ]
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    sampler._log_path = log

    sliced = sampler._read_nvml_window(100, 200)
    assert [r["monotonic_ns"] for r in sliced] == [100, 150, 200]
    assert telemetry.summarize_polls(sliced)["power_draw_w"]["mean"] == pytest.approx(300.0)


def test_nvml_context_enter_failure_does_not_leave_persistent_set(monkeypatch: pytest.MonkeyPatch) -> None:
    sampler = telemetry.GpuSampler(interval_s=0.01, backend="nvml_process")
    monkeypatch.setattr(sampler, "_spawn_nvml_sidecar", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        sampler.__enter__()
    assert sampler._persistent is False


def test_auto_backend_probes_fresh_sidecar_env_ignoring_user_site_pth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import venv

    clean_venv = tmp_path / "clean_venv"
    venv.create(clean_venv, with_pip=False, system_site_packages=False)
    venv_python = clean_venv / "bin" / "python"

    # Put pynvml in an external dir referenced via parent sys.path and a user-site .pth file.
    external_dir = tmp_path / "external_via_pth"
    external_dir.mkdir()
    (external_dir / "pynvml.py").write_text("", encoding="utf-8")
    fake_home = tmp_path / "fake_home"
    ver = f"{telemetry.sys.version_info.major}.{telemetry.sys.version_info.minor}"
    user_site = fake_home / ".local" / "lib" / f"python{ver}" / "site-packages"
    user_site.mkdir(parents=True)
    (user_site / "extra.pth").write_text(f"{external_dir}\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(telemetry.sys, "executable", str(venv_python))
    monkeypatch.syspath_prepend(str(external_dir))
    monkeypatch.delenv("PYTHONPATH", raising=False)

    assert telemetry._can_use_nvml_sidecar() is False
    assert telemetry.GpuSampler(backend="auto")._resolve_backend() == "smi_thread"

    # Once pynvml is reachable in the sidecar's PYTHONPATH, backend="auto" selects nvml_process.
    monkeypatch.setenv("PYTHONPATH", str(external_dir))
    assert telemetry._can_use_nvml_sidecar() is True
    assert telemetry.GpuSampler(backend="auto")._resolve_backend() == "nvml_process"


def test_nvml_sidecar_exits_immediately_when_parent_pid_mismatches(tmp_path: Path) -> None:
    out = tmp_path / "should_not_exist.jsonl"
    # Passing a mismatched parent_pid must exit before touching pynvml or opening out_path.
    telemetry._collect_nvml_sidecar(out, 0.01, parent_pid=telemetry.os.getppid() + 999_999)
    assert not out.exists()


def test_smi_thread_context_exit_stops_thread_on_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    ready = threading.Event()

    def quick_snapshot() -> dict[str, object]:
        ready.set()
        return {"gpu_idle": "Not Active", "power_draw_w": 300.0}

    monkeypatch.setattr(telemetry, "query_gpu_snapshot", quick_snapshot)
    with pytest.raises(RuntimeError, match="forward failed"):
        with telemetry.GpuSampler(interval_s=0.01, backend="smi_thread") as sampler:
            sampler.start()
            assert ready.wait(1.0)
            raise RuntimeError("forward failed")

    assert sampler._thread is None
    assert sampler._running is False


def test_nvml_sidecar_polls_out_of_process_with_cuda_hidden(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Provide a pure-Python fake pynvml on PYTHONPATH so the real sidecar subprocess executes on CPU.
    fake_pkg = tmp_path / "fake_site"
    fake_pkg.mkdir()
    marker = tmp_path / "sidecar_env.json"
    (fake_pkg / "pynvml.py").write_text(
        f"""import json, os
NVML_CLOCK_SM = 0
NVML_CLOCK_GRAPHICS = 1
NVML_CLOCK_MEM = 2
class _Mem:
    used = 8 * 1024**3
_handle_seen = None
def _write_marker():
    with open({str(marker)!r}, "w") as f:
        json.dump(
            {{
                "pid": os.getpid(),
                "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "has_ngc_key": "NGC_API_KEY" in os.environ,
                "handle": _handle_seen,
            }},
            f,
        )
def nvmlInit():
    pass
def nvmlShutdown():
    pass
def nvmlDeviceGetHandleByIndex(idx):
    global _handle_seen
    _handle_seen = ("index", idx)
    _write_marker()
    return idx
def nvmlDeviceGetHandleByUUID(uuid):
    global _handle_seen
    _handle_seen = ("uuid", uuid)
    _write_marker()
    return uuid
def nvmlDeviceGetCurrentClocksEventReasons(_h):
    return 0x04
def nvmlDeviceGetPowerUsage(_h):
    return 540_000
def nvmlDeviceGetClockInfo(_h, clock):
    return {{0: 1950, 1: 1950, 2: 2619}}[clock]
def nvmlDeviceGetMemoryInfo(_h):
    return _Mem()
def nvmlDeviceGetPerformanceState(_h):
    return 0
""",
        encoding="utf-8",
    )
    existing = telemetry.os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv("PYTHONPATH", f"{fake_pkg}:{existing}" if existing else str(fake_pkg))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    monkeypatch.setenv("NGC_API_KEY", "secret-must-not-leak")

    with telemetry.GpuSampler(interval_s=0.01, backend="nvml_process") as sampler:
        proc_before = sampler._proc
        assert proc_before is not None
        pid_before = proc_before.pid
        sampler.start()
        telemetry.time.sleep(0.06)
        first = sampler.stop()
        # Persistent context keeps the exact same helper process alive across samples.
        assert sampler._proc is proc_before
        assert sampler._proc.pid == pid_before
        sampler.start()
        telemetry.time.sleep(0.06)
        second = sampler.stop()
        assert sampler._proc is proc_before

    env_seen = json.loads(marker.read_text())
    assert env_seen["pid"] != telemetry.os.getpid()
    assert env_seen["cuda_visible"] == ""
    assert env_seen["has_ngc_key"] is False
    assert env_seen["handle"] == ["index", 3]
    assert first["n_polls"] >= 1 and first["n_busy"] == first["n_polls"]
    assert first["power_draw_w"]["mean"] == pytest.approx(540.0)
    assert first["throttle"] == ["sw_power_cap"]
    assert second["n_polls"] >= 1
    assert sampler._proc is None
