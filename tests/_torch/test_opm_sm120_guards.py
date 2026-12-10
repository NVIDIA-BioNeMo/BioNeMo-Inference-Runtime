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
"""SM120 OPM guards that need no GPU: the native tile table, the Triton chunk, and the source fallback."""

from dataclasses import replace

import pytest
import torch

from bionemo_ir._torch.custom_ops.outer_product_mean import cutedsl as opm_cutedsl
from bionemo_ir._torch.custom_ops.outer_product_mean._config import (
    _SM120_NARROW_TILE,
    _SM120_TILES,
    Sm120KernelConfig,
    _select_opm_config_bucket,
    config_identity,
    default_config,
    sm120_default_config,
)
from bionemo_ir._torch.custom_ops.outer_product_mean._cubin import OuterProductMeanCubinMissing
from bionemo_ir._torch.custom_ops.outer_product_mean.cutedsl import OuterProductMeanCuTe
from bionemo_ir._torch.utils.kernel import CuTeDSLKernelLibraryError
from bionemo_ir.dsl_kernels.cute_cache import FORCE_CUBIN_ENV
from bionemo_ir.dsl_kernels.triton import dense_outer_product as triton_opm

_MIB = 1 << 20
# L2 of the RTX PRO 4000 Blackwell SFF and the RTX PRO 6000 Blackwell Server.
_PRO4000_L2 = 48 * _MIB
_PRO6000_L2 = 128 * _MIB


def _sm120_tiles(C_z: int) -> list[Sm120KernelConfig]:
    return [Sm120KernelConfig(C_z=C_z, **tile) for _, tile in _SM120_TILES[C_z]]


def _sm120_rows(C_z: int) -> list[tuple[int, int, Sm120KernelConfig]]:
    """(shallowest S, deepest S, tile) of each table row; the last row stands in 16384 for its open end."""
    rows, first = [], 1
    for (max_s, _), tile in zip(_SM120_TILES[C_z], _sm120_tiles(C_z), strict=True):
        last = 16384 if max_s is None else max_s
        rows.append((first, last, tile))
        first = last + 1
    return rows


@pytest.mark.parametrize("C_z", [128, 256])
@pytest.mark.parametrize("dtype_str", ["bf16", "fp16"])
def test_sm120_selector_takes_the_native_tile(C_z, dtype_str):
    """Every flag combination and dtype takes the native tile of its depth's row, at both ends of the row."""
    for first, last, tile in _sm120_rows(C_z):
        for S in (first, last):
            for norm_before, has_bias in ((True, True), (False, False)):
                config, bucket = _select_opm_config_bucket(120, 263, 511, S, norm_before, has_bias, dtype_str, C_z=C_z)
                assert config == Sm120KernelConfig(**dict(tile.to_dict(), ab_dtype=dtype_str))
                assert bucket == (config,)
                assert config == sm120_default_config(dtype_str, C_z=C_z, S=S)


@pytest.mark.parametrize(
    "num_sms,S,N,narrow",
    [
        # RTX PRO 6000 (188 SMs): 8 x 8 tiles on either side of max(1, sqrt(S) / 8) waves.
        (188, 64, 64, True),
        (188, 64, 128, False),
        (188, 1024, 192, True),
        (188, 1024, 256, False),
        (188, 4096, 256, True),
        (188, 4096, 320, False),
        (188, 16384, 384, True),
        (188, 16384, 512, False),
        # RTX PRO 4000 (70 SMs): the same N fills more waves.
        (70, 1024, 128, True),
        (70, 1024, 192, False),
    ],
)
@pytest.mark.parametrize("C_z", [128, 256])
def test_sm120_short_grid_takes_the_narrow_tile(num_sms, S, N, narrow, C_z):
    """A grid short of max(1, sqrt(S) / 8) waves runs its row's tile on 4 x 8 pairs in one C pass."""
    config, bucket = _select_opm_config_bucket(120, N, N, S, False, True, "bf16", C_z=C_z, num_sms=num_sms)
    wide = sm120_default_config("bf16", C_z=C_z, S=S)
    assert config == (replace(wide, **_SM120_NARROW_TILE) if narrow else wide)
    assert bucket == (config,)


def test_sm120_config_identity():
    """Each tile, its narrow form, dtype and width is its own compiled kernel, and none shares an identity with
    another SM's."""
    configs = [
        replace(sm120_default_config(dt, C_z=C_z, S=first), **narrow)
        for dt in ("bf16", "fp16")
        for C_z in (128, 256)
        for first, _, _ in _sm120_rows(C_z)
        for narrow in ({}, _SM120_NARROW_TILE)
    ]
    identities = {config_identity(config) for config in configs}
    assert len(identities) == len(configs)
    assert all(identity.startswith("sm120|") for identity in identities)
    for config in configs:
        assert Sm120KernelConfig.from_dict(config.to_dict()) == config


@pytest.mark.parametrize(
    "l2,N,rows",
    [
        # The whole 256-row intermediate fits L2: one chunk.
        (_PRO6000_L2, 192, 256),
        (_PRO6000_L2, 256, 256),
        (_PRO4000_L2, 156, 256),
        # Past L2, the fewest equal chunks within 5/8 of it.
        (_PRO6000_L2, 263, 132),
        (_PRO6000_L2, 384, 96),
        (_PRO6000_L2, 512, 74),
        (_PRO6000_L2, 1024, 40),
        (_PRO4000_L2, 192, 64),
        (_PRO4000_L2, 512, 29),
        # Never below 16 rows.
        (_PRO4000_L2, 2048, 16),
    ],
)
@pytest.mark.parametrize("S", [1, 64, 512])
def test_sm120_shallow_msa_chunks_stay_in_l2(l2, N, rows, S):
    assert triton_opm._SM120_TUNING.rows_per_chunk(S, N, N, 2, l2) == rows


@pytest.mark.parametrize("l2", [_PRO4000_L2, _PRO6000_L2], ids=["48MiB", "128MiB"])
def test_sm120_shallow_msa_takes_the_fewest_equal_chunks(l2):
    """A split never leaves a sliver: every chunk but the last has the same rows, and the last is nearly as many."""
    tuning = triton_opm._SM120_TUNING
    for N in range(1, 2049):
        rows = min(N, tuning.rows_per_chunk(64, N, N, 2, l2))
        chunks = -(-N // rows)
        assert rows == -(-N // chunks)
        assert N - (chunks - 1) * rows > rows - chunks
        # The budget scales with the element size.
        assert tuning.rows_per_chunk(64, N, 2 * N, 1, l2) == tuning.rows_per_chunk(64, N, N, 2, l2)


@pytest.mark.parametrize("S", [513, 1024, 4096])
@pytest.mark.parametrize("N", [64, 256, 512])
def test_sm120_deep_msa_keeps_the_default_chunk(S, N):
    tuning = triton_opm._SM120_TUNING
    assert tuning.rows_per_chunk(S, N, N, 2, _PRO4000_L2) == tuning.chunk == 256


@pytest.mark.parametrize("sm", [80, 90, 100, 103, 110])
def test_other_sms_chunk_unchanged(sm):
    tuning = triton_opm._tuning(sm)
    for S, N in ((1, 1), (64, 256), (512, 512), (4096, 1024)):
        assert tuning.rows_per_chunk(S, N, N, 2, _PRO4000_L2) == tuning.chunk
        assert tuning.rows_per_chunk(S, N, N, 2, 0) == tuning.chunk


def _backend(sm: int) -> OuterProductMeanCuTe:
    backend = OuterProductMeanCuTe.__new__(OuterProductMeanCuTe)
    backend._sm_version = sm
    backend._last_resolution = None
    return backend


_KEY = (120, ("config",), True, True)


@pytest.mark.parametrize("sm", [90, 120])
@pytest.mark.parametrize("error", [RuntimeError("smem"), AssertionError("tile invariant")], ids=["runtime", "assert"])
def test_source_construction_failure_raises(monkeypatch: pytest.MonkeyPatch, sm: int, error: Exception) -> None:
    def resolve(*_args):
        raise error

    monkeypatch.delenv(FORCE_CUBIN_ENV, raising=False)
    monkeypatch.setattr(OuterProductMeanCuTe, "_compiled_cache", {})
    monkeypatch.setattr(OuterProductMeanCuTe, "_triton_fallback_keys", set())
    monkeypatch.setattr(OuterProductMeanCuTe, "_resolve_source", staticmethod(resolve))
    config = sm120_default_config("bf16") if sm == 120 else default_config("bf16")
    with pytest.raises(type(error)):
        _backend(sm)._get_or_compile(config, torch.bfloat16, True, True, (sm, ("config",), True, True))


@pytest.mark.parametrize("cause", ["force_cubin", "no_sources"])
def test_sm120_missing_cubin_falls_back_to_triton(monkeypatch: pytest.MonkeyPatch, cause: str) -> None:
    """When the kernel library lacks SM120 OPM images, forced CUBIN and source-free calls fall back to Triton."""

    def no_cubin(*_args, **_kwargs):
        raise OuterProductMeanCubinMissing("no outer-product-mean CUBIN for SM120")

    def no_sources(*_args):
        raise ImportError("no CuTeDSL outer-product-mean sources")

    monkeypatch.setattr(opm_cutedsl, "populate_compiled_cache_from_library", no_cubin)
    monkeypatch.setattr(OuterProductMeanCuTe, "_compiled_cache", {})
    monkeypatch.setattr(OuterProductMeanCuTe, "_triton_fallback_keys", set())
    if cause == "force_cubin":
        monkeypatch.setenv(FORCE_CUBIN_ENV, "1")
    else:
        monkeypatch.delenv(FORCE_CUBIN_ENV, raising=False)
        monkeypatch.setattr(OuterProductMeanCuTe, "_resolve_source", staticmethod(no_sources))
    config = sm120_default_config("bf16")
    assert _backend(120)._get_or_compile(config, torch.bfloat16, True, True, _KEY) is None
    assert _KEY in OuterProductMeanCuTe._triton_fallback_keys


def test_sm120_broken_library_raises_instead_of_taking_triton(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only a missing image falls back to Triton: a broken kernel library raises under CUTEDSL_FORCE_CUBIN=1."""

    def broken_library(*_args, **_kwargs):
        raise CuTeDSLKernelLibraryError("failed to load _cutedsl_kernels")

    monkeypatch.setattr(opm_cutedsl, "populate_compiled_cache_from_library", broken_library)
    monkeypatch.setattr(OuterProductMeanCuTe, "_compiled_cache", {})
    monkeypatch.setattr(OuterProductMeanCuTe, "_triton_fallback_keys", set())
    monkeypatch.setenv(FORCE_CUBIN_ENV, "1")
    with pytest.raises(RuntimeError, match=FORCE_CUBIN_ENV):
        _backend(120)._get_or_compile(sm120_default_config("bf16"), torch.bfloat16, True, True, _KEY)


@pytest.mark.parametrize("sm", [100, 120])
def test_unforced_call_compiles_source_after_a_forced_missing_cubin(monkeypatch: pytest.MonkeyPatch, sm: int) -> None:
    """A key a forced call sent to Triton for a missing CUBIN tries the source once CUTEDSL_FORCE_CUBIN is off."""
    key = (sm, ("config",), True, True)
    kernel, compiled = object(), object()

    def no_cubin(*_args, **_kwargs):
        raise OuterProductMeanCubinMissing(f"no outer-product-mean CUBIN for SM{sm}")

    monkeypatch.setattr(opm_cutedsl, "populate_compiled_cache_from_library", no_cubin)
    monkeypatch.setattr(OuterProductMeanCuTe, "_compiled_cache", {})
    monkeypatch.setattr(OuterProductMeanCuTe, "_triton_fallback_keys", set())
    monkeypatch.setattr(OuterProductMeanCuTe, "_resolve_source", lambda *_args: (kernel, None))
    monkeypatch.setattr(OuterProductMeanCuTe, "_load_or_compile_source", lambda *_args: compiled)
    config = sm120_default_config("bf16") if sm == 120 else default_config("bf16", sm=sm)
    backend = _backend(sm)
    monkeypatch.setenv(FORCE_CUBIN_ENV, "1")
    assert backend._get_or_compile(config, torch.bfloat16, True, True, key) is None
    assert key in OuterProductMeanCuTe._triton_fallback_keys
    monkeypatch.delenv(FORCE_CUBIN_ENV, raising=False)
    assert backend._get_or_compile(config, torch.bfloat16, True, True, key) is compiled


def test_sm120_cached_missing_cubin_does_not_reprobe_library(monkeypatch: pytest.MonkeyPatch) -> None:
    """Once a forced call records a missing CUBIN, subsequent forced calls stay on Triton without reprobing."""
    lookups = []

    monkeypatch.setenv(FORCE_CUBIN_ENV, "1")
    monkeypatch.setattr(OuterProductMeanCuTe, "_compiled_cache", {})
    monkeypatch.setattr(OuterProductMeanCuTe, "_triton_fallback_keys", {_KEY})
    monkeypatch.setattr(
        opm_cutedsl,
        "populate_compiled_cache_from_library",
        lambda *args, **kwargs: lookups.append((args, kwargs)),
    )
    assert _backend(120)._get_or_compile(sm120_default_config("bf16"), torch.bfloat16, True, True, _KEY) is None
    assert lookups == []


@pytest.mark.parametrize("S", [0, 8], ids=["empty_s", "exe_none"])
def test_triton_fallback_does_not_allocate_cute_output(monkeypatch: pytest.MonkeyPatch, S: int) -> None:
    """Triton fallbacks (S == 0 or _resolve returning None) must not allocate an unused CuTe output tensor."""
    sentinel = object()
    allocations = []
    real_empty = torch.empty

    def spy_empty(*args, **kwargs):
        allocations.append(args)
        return real_empty(*args, **kwargs)

    a = real_empty(1, S, 4, 32, dtype=torch.bfloat16)
    b = real_empty(1, S, 8, 32, dtype=torch.bfloat16)
    num_mask = real_empty(1, 4, 8, dtype=torch.float32)
    W_o = real_empty(128, 1024, dtype=torch.bfloat16)

    backend = _backend(120)
    monkeypatch.setattr(backend, "_resolve", lambda *_args: (sm120_default_config("bf16"), None))
    monkeypatch.setattr(opm_cutedsl, "_invoke_triton_opm", lambda *_args: sentinel)
    monkeypatch.setattr(torch, "empty", spy_empty)

    assert backend(a, b, num_mask, W_o) is sentinel
    assert allocations == []


@pytest.mark.parametrize("shape", [(0, 4, 8), (1, 0, 8), (1, 4, 0)], ids=["empty_b", "empty_i", "empty_j"])
def test_empty_output_returns_without_resolving(monkeypatch: pytest.MonkeyPatch, shape: tuple[int, int, int]) -> None:
    """Zero-volume outputs return an empty tensor directly without resolving or launching a kernel."""
    B, I, J = shape
    a = torch.empty(B, 4, I, 32, dtype=torch.bfloat16)
    b = torch.empty(B, 4, J, 32, dtype=torch.bfloat16)
    num_mask = torch.empty(B, I, J, dtype=torch.float32)
    W_o = torch.empty(128, 1024, dtype=torch.bfloat16)

    resolved = []
    backend = _backend(120)
    monkeypatch.setattr(backend, "_resolve", lambda *args: resolved.append(args))
    out = backend(a, b, num_mask, W_o)
    assert out.shape == (B, I, J, 128)
    assert out.dtype == torch.bfloat16
    assert resolved == []
