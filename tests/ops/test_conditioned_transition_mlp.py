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
"""The conditioned transition MLP op: each config against the PyTorch reference from source and CUBINs, the config
choice, and the calls the op declines."""

from __future__ import annotations

import pytest
import torch

from bionemo_ir._torch.custom_ops.conditioned_transition_mlp import (
    EPS,
    _config,
    conditioned_transition_mlp_reference,
    get_conditioned_transition_mlp_op,
)
from bionemo_ir._torch.custom_ops.conditioned_transition_mlp import cutedsl as conditioned_cutedsl
from bionemo_ir._torch.custom_ops.conditioned_transition_mlp.cutedsl import ConditionedTransitionMlpCuTe
from bionemo_ir._torch.custom_ops.conditioned_transition_mlp.ops import ConditionedTransitionMlpOp
from bionemo_ir.dsl_kernels.cute_cache import CuteKernelCache
from tests._torch import cutedsl_test_modes, require_cubin_family, require_cubin_library, run_cutedsl_test_mode

_SOURCE_MODULE = "bionemo_ir._torch.custom_ops.conditioned_transition_mlp._source"
_WIDTH, _HIDDEN, _SAMPLES = 128, 256, 5
_SM100_SMS = (100, 103, 107)


def _require_kernel_sm() -> int:
    if not torch.cuda.is_available():
        pytest.skip("the conditioned transition needs CUDA")
    major, minor = torch.cuda.get_device_capability()
    sm = major * 10 + minor
    if sm not in _config.KERNEL_ABIS:
        pytest.skip("the conditioned transition runs on SM100, SM103, SM107, and SM120 only")
    return sm


def _pairs() -> int:
    return torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count // 2


def _shape(tile: str, pairs: int) -> tuple[int, int]:
    """``(rows, atoms)`` of a call that runs ``tile`` on ``pairs`` CTA pairs."""
    pair_rows = 2 * _config.CTA_ROWS
    atoms = {
        "base": pairs * pair_rows + 8,
        "staged": pairs * pair_rows,
        # One sample-major tile per pair, the last clipped at the atom count.
        "sample_major": pairs * 2 * _config.sample_atoms(_SAMPLES) - 5,
        "sample_stream": 224,
    }[tile]
    rows = atoms * _SAMPLES if tile.startswith("sample_") else atoms
    return rows, atoms


def _cases() -> list[tuple[str, str]]:
    """Every ``(activation, tile)`` the SM100 bundle ships."""
    return [
        (activation, tile)
        for activation in _config.ACTIVATIONS
        for tile in _config.configs(100, _WIDTH, _HIDDEN, activation)
    ]


def _operands(
    rows: int,
    atoms: int,
    activation: str = "silu_gate",
    seed: int = 0,
    width: int = _WIDTH,
    hidden: int = _HIDDEN,
) -> tuple[torch.Tensor, ...]:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    a = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16, generator=gen)
    blocks = _config.W1_BLOCKS[activation]
    w1 = torch.randn(blocks * hidden, width, device="cuda", dtype=torch.bfloat16, generator=gen) * 0.05
    w2 = torch.randn(width, hidden, device="cuda", dtype=torch.bfloat16, generator=gen) * 0.05
    cond = torch.rand(atoms, 3 * width, device="cuda", dtype=torch.bfloat16, generator=gen)
    return a, w1, w2, cond


@pytest.mark.parametrize("mode", cutedsl_test_modes(_SOURCE_MODULE))
@pytest.mark.parametrize(("activation", "tile"), _cases())
def test_each_config_matches_the_reference(
    mode: str, activation: str, tile: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every SM100 config computes ``a + sigmoid(g) * MLP(sigmoid(gamma) * LayerNorm(a) + beta)`` from source and from
    the packaged CUBIN, for the 2-way and the 3-way SwiGLU."""
    sm = _require_kernel_sm()
    if _config.KERNEL_ABIS[sm] != "sm100":
        pytest.skip("SM100 tile-matrix test")
    if mode == "cubin":
        require_cubin_family("conditioned_transition_mlp")
    tiles = _config.configs(sm, _WIDTH, _HIDDEN, activation)
    rows, atoms = _shape(tile, _pairs())
    assert _config.choose_config(rows, atoms, _pairs(), _SAMPLES, tiles) == tile
    a, w1, w2, cond = _operands(rows, atoms, activation)
    op = ConditionedTransitionMlpOp(ConditionedTransitionMlpCuTe(sm), _WIDTH, _HIDDEN, activation)
    out = run_cutedsl_test_mode(
        mode, monkeypatch, ConditionedTransitionMlpCuTe, conditioned_cutedsl, lambda: op(a, w1, w2, cond)
    )
    assert out is not None
    expected = conditioned_transition_mlp_reference(a, w1, w2, cond, EPS, activation)
    torch.testing.assert_close(out.float(), expected, atol=3e-2, rtol=2e-2)


@pytest.mark.parametrize("mode", cutedsl_test_modes(_SOURCE_MODULE))
@pytest.mark.parametrize("activation", _config.ACTIVATIONS)
@pytest.mark.parametrize(
    ("width", "hidden", "rows", "atoms"),
    [
        (128, 256, 37, 37),
        (128, 256, 2624, 2624),
        (128, 256, 3072, 1024),
        (128, 256, 5249, 5249),
        (128, 256, 6016, 6016),
        (128, 256, 6017, 6017),
        (128, 256, 12033, 12033),
        (768, 1536, 37, 37),
        (768, 1536, 512, 512),
        (768, 1536, 768, 768),
        (768, 1536, 1024, 512),
        (768, 1536, 1925, 385),
        (768, 1536, 3840, 768),
        (768, 1536, 4096, 2048),
    ],
)
def test_sm120_configs_match_the_reference(
    mode: str,
    activation: str,
    width: int,
    hidden: int,
    rows: int,
    atoms: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every SM120 dispatch bucket for ``(128, 256)`` and ``(768, 1536)`` matches the FP32 reference."""
    sm = _require_kernel_sm()
    if _config.KERNEL_ABIS[sm] != "sm120":
        pytest.skip("SM120 conditioned transition test")
    if mode == "cubin":
        require_cubin_family("conditioned_transition_mlp")
        launcher = require_cubin_library().conditioned_transition_mlp
        if not any(spec.target_sm == sm for spec in launcher.kernel_specs()):
            pytest.skip(f"conditioned_transition_mlp CUBIN pack has no sm_{sm} images")
    a, w1, w2, cond = _operands(rows, atoms, activation, width=width, hidden=hidden)
    op = ConditionedTransitionMlpOp(ConditionedTransitionMlpCuTe(sm), width, hidden, activation)
    out = run_cutedsl_test_mode(
        mode, monkeypatch, ConditionedTransitionMlpCuTe, conditioned_cutedsl, lambda: op(a, w1, w2, cond)
    )
    assert out is not None
    expected = conditioned_transition_mlp_reference(a, w1, w2, cond, EPS, activation)
    torch.testing.assert_close(out.float(), expected, atol=4e-2, rtol=3e-2)


@pytest.mark.parametrize(
    ("atoms", "config"),
    [
        (1776, "sample_stream"),
        (1777, "sample_major"),
        (3552, "sample_major"),
        (3553, "staged"),
        (7104, "sample_stream"),
        (7552, "base"),
        (7616, "sample_stream"),
        (11360, "base"),
        (13472, "sample_stream"),
    ],
)
def test_config_choice_on_74_pairs(atoms: int, config: str) -> None:
    """On B200's 74 CTA pairs, staged sample-major tiles run only when one round fills over half the pairs, and
    streamed ones only when their 120-row tiles add no round over the base config's 128-row tiles."""
    assert _config.choose_config(atoms * _SAMPLES, atoms, 74, _SAMPLES) == config


@pytest.mark.parametrize(("rows", "config"), [(74 * 256, "staged"), (74 * 256 + 1, "base")])
def test_config_choice_without_five_samples(rows: int, config: str) -> None:
    """Rows that are not five samples of the atoms take the row-tiled configs."""
    assert _config.choose_config(rows, rows, 74, _SAMPLES) == config


@pytest.mark.parametrize(("atoms", "config"), [(1777, "sample_stream"), (3553, "base"), (7104, "sample_stream")])
def test_config_choice_among_the_tiles_an_activation_ships(atoms: int, config: str) -> None:
    """The 3-way SwiGLU ships no staged tiles: calls that would stage their conditioning stream it."""
    assert _config.choose_config(atoms * _SAMPLES, atoms, 74, _SAMPLES, ("base", "sample_stream")) == config


@pytest.mark.parametrize(
    ("num_sms", "activation", "rows", "expected_tile"),
    [
        (82, "silu_gate", 1, "tiny_direct"),
        (82, "silu_gate", 32 * 82, "tiny_direct"),
        (82, "silu_gate", 32 * 82 + 1, "small_direct"),
        (82, "silu_gate", 40 * 82, "small_direct"),
        (82, "silu_gate", 40 * 82 + 1, "base"),
        (82, "silu_gate_3way", 1, "tiny_direct"),
        (82, "silu_gate_3way", 32 * 82, "tiny_direct"),
        (82, "silu_gate_3way", 32 * 82 + 1, "small_direct"),
        (82, "silu_gate_3way", 64 * 82, "small_direct"),
        (82, "silu_gate_3way", 64 * 82 + 1, "base"),
        (188, "silu_gate", 32 * 188, "tiny_direct"),
        (188, "silu_gate", 32 * 188 + 1, "small_direct"),
        (188, "silu_gate", 8192, "base"),
        (188, "silu_gate_3way", 32 * 188, "tiny_direct"),
        (188, "silu_gate_3way", 32 * 188 + 1, "small_direct"),
        (188, "silu_gate_3way", 12032, "small_direct"),
        (188, "silu_gate_3way", 12033, "base"),
    ],
)
def test_sm120_single_dispatch_cutoffs(num_sms: int, activation: str, rows: int, expected_tile: str) -> None:
    """SM120 keeps the 32-row tiny tile through one CTA per SM, then switches to the 64-row tile."""
    chosen = _config.choose_sm120_single(120, 128, 256, activation, rows, num_sms=num_sms)
    assert chosen is not None and chosen[0] == expected_tile


@pytest.mark.parametrize(
    ("num_sms", "rows", "atoms", "activation", "expected"),
    [
        # 82-SM reference (RTX PRO 4500 Blackwell)
        (82, 128, 128, "silu_gate", ("rf_w8_p", "small_2cta", "small_n64_reg")),
        (82, 256, 256, "silu_gate", ("rf_w8_p", "med", "small_n64_reg")),
        (82, 512, 512, "silu_gate", ("rf_w8_p", "large", "small_n64_reg")),
        (82, 768, 768, "silu_gate", ("rf_w8_p", "large", "small_n64_vec")),
        (82, 1024, 512, "silu_gate", ("ag_w4", "med", "large")),
        (82, 1925, 385, "silu_gate", ("rf_w8_p", "med", "small_n64_vec")),
        (82, 2560, 512, "silu_gate", ("ag_w4", "large", "small_n64_vec")),
        (82, 3840, 768, "silu_gate", ("ag_w8", "med", "large")),
        (82, 5120, 1024, "silu_gate", ("ag_w8", "large", "large")),
        (82, 128, 128, "silu_gate_3way", ("rf_w8_p", "tiny_1cta", "small_n64_reg")),
        (82, 384, 384, "silu_gate_3way", ("rf_w8_p", "large", "small_n64_reg")),
        (82, 512, 512, "silu_gate_3way", ("rf_w8_p", "small_2cta", "small_n64_reg")),
        (82, 576, 576, "silu_gate_3way", ("rf_w8_p", "small_2cta", "small_n64_vec")),
        (82, 768, 768, "silu_gate_3way", ("rf_w8_p", "large", "small_n64_vec")),
        # 188-SM reference (RTX PRO 6000 Blackwell)
        (188, 384, 384, "silu_gate", ("rf_w8_p", "small_2cta", "small_n64_reg")),
        (188, 768, 768, "silu_gate", ("rf_w8_p", "med", "small_n64_reg")),
        (188, 960, 960, "silu_gate", ("rf_w8_p", "small_2cta", "small_n64_reg")),
        (188, 1280, 1280, "silu_gate", ("rf_w8_p", "large", "small_n64_vec")),
        (188, 2560, 512, "silu_gate", ("rf_w8_p", "med", "large")),
        (188, 3072, 1024, "silu_gate", ("ag_w4", "large", "large")),
        (188, 4096, 2048, "silu_gate", ("ag_w8", "med", "small_n64_vec")),
        (188, 384, 384, "silu_gate_3way", ("rf_w8_p", "tiny_1cta", "small_n64_reg")),
        (188, 512, 512, "silu_gate_3way", ("rf_w8_p", "large", "small_n64_reg")),
        (188, 1024, 1024, "silu_gate_3way", ("rf_w8_p", "small_2cta", "small_n64_reg")),
        (188, 1408, 1408, "silu_gate_3way", ("rf_w8_p", "small_2cta", "small_n64_vec")),
        (188, 1536, 1536, "silu_gate_3way", ("rf_w8_p", "large", "small_n64_vec")),
    ],
)
def test_sm120_staged_wave_dispatch(
    num_sms: int, rows: int, atoms: int, activation: str, expected: tuple[str, str, str]
) -> None:
    """SM120 ``(768, 1536)`` selects SM-scaled wave-aware buckets across all three stages."""
    chosen = _config.choose_sm120_staged(120, 768, 1536, activation, rows, atoms, num_sms=num_sms)
    assert chosen is not None
    assert (chosen["stage0"][0], chosen["stage1"][0], chosen["stage2"][0]) == expected


def test_every_bundle_ships_both_activations() -> None:
    """SM100/103/107 ship ``(128, 256)``; SM120 ships both ``(128, 256)`` and ``(768, 1536)`` for both activations."""
    for sm in _SM100_SMS:
        assert _config.shipped_shapes(sm) == {(_WIDTH, _HIDDEN, activation) for activation in _config.ACTIVATIONS}
        assert tuple(_config.configs(sm, _WIDTH, _HIDDEN, "silu_gate")) == _config.TILES
        assert tuple(_config.configs(sm, _WIDTH, _HIDDEN, "silu_gate_3way")) == ("base", "sample_stream")
    for activation in _config.ACTIVATIONS:
        assert _config.configs(103, _WIDTH, _HIDDEN, activation) == _config.configs(100, _WIDTH, _HIDDEN, activation)
    assert _config.shipped_shapes(120) == {
        (width, hidden, activation) for width, hidden in ((128, 256), (768, 1536)) for activation in _config.ACTIVATIONS
    }
    assert _config.kernel_variant(120, 128, 256) == "single"
    assert _config.kernel_variant(120, 768, 1536) == "staged"


@pytest.mark.parametrize(
    ("configs", "message"),
    [
        ({"base": {}}, "invalid conditioned transition config key"),
        ({"act=silu_gate|tile=sample_stream": {"sample_major": 5}}, "no base tile"),
        ({"act=silu_gate|tile=base": {"cond_stage": 1}}, "cond_stage"),
        ({"act=silu_gate|tile=base": {"x_stages": True}}, "non-negative integers"),
        (
            {
                "act=silu_gate|tile=base": {},
                "act=silu_gate|tile=sample_stream": {"sample_major": 5},
                "act=silu_gate|tile=sample_major": {"sample_major": 4, "cond_stage": 1},
            },
            "same samples",
        ),
    ],
)
def test_malformed_bundles_are_rejected(configs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _config.validate_config("sm100", None, configs, "CT128_H256_sm100.json")


@pytest.mark.parametrize(
    ("filename", "variant", "mutate", "message"),
    [
        (
            "CT128_H256_sm120.json",
            "single",
            lambda cfg: cfg["silu_gate"]["dispatch"][-1].__setitem__("tile", ["base"]),
            "unknown tile",
        ),
        (
            "CT128_H256_sm120.json",
            "single",
            lambda cfg: cfg["silu_gate"]["variants"]["base"].__setitem__("bm", 0),
            "positive integer",
        ),
        (
            "CT128_H256_sm120.json",
            "single",
            lambda cfg: cfg["silu_gate"]["variants"]["base"].__setitem__("bm", True),
            "positive integer",
        ),
        (
            "CT128_H256_sm120.json",
            "single",
            lambda cfg: cfg["silu_gate"]["variants"]["base"].__setitem__("grid_impl", 42),
            "non-empty string",
        ),
        (
            "CT768_H1536_sm120.json",
            "staged",
            lambda cfg: cfg["silu_gate"]["stage0"]["dispatch"][-1].__setitem__("bucket", ["rf_w8_p"]),
            "invalid stage0 rule",
        ),
        (
            "CT768_H1536_sm120.json",
            "staged",
            lambda cfg: cfg["silu_gate"]["stage1"]["wave_ratio"].__setitem__("small_bucket", {"bad": 1}),
            "unknown bucket name",
        ),
        (
            "CT768_H1536_sm120.json",
            "staged",
            lambda cfg: cfg["silu_gate"]["stage1"]["wave_ratio"].__setitem__("large_bucket", ["large"]),
            "unknown bucket name",
        ),
        (
            "CT768_H1536_sm120.json",
            "staged",
            lambda cfg: cfg["silu_gate_3way"]["stage1"]["wave_3way"].__setitem__("tiny_bucket", "missing"),
            "unknown bucket name",
        ),
        (
            "CT768_H1536_sm120.json",
            "staged",
            lambda cfg: cfg["silu_gate"]["stage2"]["wave_ratio"].__setitem__("reg_bucket", "missing"),
            "unknown bucket name",
        ),
        (
            "CT768_H1536_sm120.json",
            "staged",
            lambda cfg: cfg["silu_gate"]["stage0"]["variants"]["rf_w8_p"].__setitem__("preload_cond", "yes"),
            "boolean",
        ),
    ],
)
def test_malformed_sm120_bundles_are_rejected(filename: str, variant: str, mutate, message: str) -> None:
    """SM120 config validation rejects invalid parameter values and non-string dispatch targets."""
    import json
    from pathlib import Path

    raw = json.loads((Path(_config.__file__).parent / "configs" / filename).read_text())
    mutate(raw["configs"])
    with pytest.raises(ValueError, match=message):
        _config.validate_config("sm120", variant, raw["configs"], filename)


def test_sm120_source_cache_keys_and_forwards_num_sms(monkeypatch: pytest.MonkeyPatch) -> None:
    """SM120 source cache keys include ``num_sms`` and forward it into source compilation."""
    from types import SimpleNamespace

    seen_keys: list[tuple] = []
    seen_sms: list[int | None] = []

    def _fake_compile_single(_compile_fn, _params, _w, _h, _act, *, num_sms=None):
        seen_sms.append(num_sms)
        return f"exe-{num_sms}"

    fake_source = SimpleNamespace(compile_sm120_single_source=_fake_compile_single)
    monkeypatch.setattr(conditioned_cutedsl, "_source_available", lambda: True)
    monkeypatch.setattr(conditioned_cutedsl, "load_source_module", lambda _pkg: fake_source)
    monkeypatch.setattr(ConditionedTransitionMlpCuTe, "_compiled_cache", {})
    backend = ConditionedTransitionMlpCuTe(120)
    monkeypatch.setattr(backend, "load_from_cache", lambda key: seen_keys.append(key) or None)
    monkeypatch.setattr(backend, "save_to_cache", lambda _key, _exe: None)

    params = _config.configs(120, 128, 256, "silu_gate")["base"]
    exe_82 = backend._get_or_compile_sm120(128, 256, "silu_gate", 0, "base", params, False, num_sms=82)
    exe_188 = backend._get_or_compile_sm120(128, 256, "silu_gate", 0, "base", params, False, num_sms=188)

    assert exe_82 == "exe-82"
    assert exe_188 == "exe-188"
    assert seen_sms == [82, 188]
    assert len(seen_keys) == 2 and seen_keys[0] != seen_keys[1]


def test_compile_failure_releases_cache_claim(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A compile failure after claiming the cache lock releases the inter-process ``.compile`` lock."""
    import fcntl
    import os

    from bionemo_ir.dsl_kernels import cute_cache

    monkeypatch.setattr(cute_cache, "CACHE_ENABLED", True)
    monkeypatch.setattr(cute_cache, "get_cache_dir", lambda: tmp_path)
    cache = CuteKernelCache()
    key = ("cond_trans_test", "sm120", 128)
    assert cache.load_from_cache(key) is None
    compile_locks = list(tmp_path.rglob("*.compile"))
    assert len(compile_locks) == 1

    # While claimed, another open file descriptor cannot take the exclusive lock.
    probe_fd = os.open(str(compile_locks[0]), os.O_WRONLY)
    try:
        with pytest.raises(BlockingIOError):
            fcntl.flock(probe_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        os.close(probe_fd)

    cache.release_compile_claim(key)
    probe_fd = os.open(str(compile_locks[0]), os.O_WRONLY)
    try:
        fcntl.flock(probe_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(probe_fd, fcntl.LOCK_UN)
    finally:
        os.close(probe_fd)


def test_op_serves_only_the_shipped_block() -> None:
    """The op serves a bf16 2-way or 3-way SwiGLU block with a LayerNorm AdaLN of its epsilon, at a shipped
    shape."""
    sm = _require_kernel_sm()
    assert get_conditioned_transition_mlp_op(torch.float16, _WIDTH, _HIDDEN, "silu_gate", EPS, "layer_norm") is None
    assert get_conditioned_transition_mlp_op(torch.bfloat16, 384, 768, "silu_gate", EPS, "layer_norm") is None
    if _config.KERNEL_ABIS[sm] == "sm100":
        assert get_conditioned_transition_mlp_op(torch.bfloat16, 768, 1536, "silu_gate", EPS, "layer_norm") is None
    else:
        assert get_conditioned_transition_mlp_op(torch.bfloat16, 768, 1536, "silu_gate", EPS, "layer_norm") is not None
    assert get_conditioned_transition_mlp_op(torch.bfloat16, _WIDTH, _HIDDEN, "relu", EPS, "layer_norm") is None
    assert get_conditioned_transition_mlp_op(torch.bfloat16, _WIDTH, _HIDDEN, "silu_gate", 1e-6, "layer_norm") is None
    assert get_conditioned_transition_mlp_op(torch.bfloat16, _WIDTH, _HIDDEN, "silu_gate", EPS, "rms_norm") is None
    op = ConditionedTransitionMlpOp(ConditionedTransitionMlpCuTe(sm), _WIDTH, _HIDDEN)
    a, w1, w2, cond = _operands(10, 3)
    # Rows that are not a whole number of the conditioning's rows, a non-contiguous input and a wrong dtype.
    assert op(a, w1, w2, cond) is None
    a, w1, w2, cond = _operands(12, 3)
    assert op(a.t().contiguous().t(), w1, w2, cond) is None
    assert op(a.float(), w1, w2, cond) is None
