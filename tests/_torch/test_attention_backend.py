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

from __future__ import annotations

import importlib
import sys

import pytest
import torch

import tests as tests_package
from bionemo_ir._torch import attention_backend
from bionemo_ir._torch.attention_backend import pairwise_attention, triangle_attention
from bionemo_ir._torch.attention_backend import utils as attention_utils
from bionemo_ir._torch.attention_backend.triangle_attention.cuequiv import cuequiv_supports
from tests import require_public_cutedsl_library
from tests._torch import (
    CUTEDSL_TEST_MODES_ENV,
    cutedsl_test_modes,
    make_left_aligned_pair_mask,
)


@pytest.mark.parametrize(
    "module",
    [attention_backend, pairwise_attention, triangle_attention],
    ids=["root", "pairwise", "triangle"],
)
def test_attention_backend_exports_are_importable(module):
    for name in module.__all__:
        assert hasattr(module, name), f"{module.__name__} does not export {name}"


@pytest.mark.parametrize(
    "attention_type,backend_name,expected",
    [
        (attention_backend.AttentionType.TRIANGLE, "VANILLA", triangle_attention.VanillaTriangleAttention),
        (attention_backend.AttentionType.TRIANGLE, "SDPA", triangle_attention.SDPATriangleAttention),
        (attention_backend.AttentionType.TRIANGLE, "CUEQUIV", triangle_attention.CuEquivAttention),
        (attention_backend.AttentionType.TRIANGLE, "CuTeDSL", triangle_attention.TriangleAttentionCuTeLeftMask),
        (
            attention_backend.AttentionType.TRIANGLE,
            "ClaudeKit",
            triangle_attention.ClaudeKitTriangleAttentionSM90D32,
        ),
        (attention_backend.AttentionType.TRIANGLE, "Heuristic", triangle_attention.HeuristicTriangleAttention),
        (attention_backend.AttentionType.PAIRWISE, "VANILLA", pairwise_attention.VanillaPairwiseAttention),
        (attention_backend.AttentionType.PAIRWISE, "SDPA", pairwise_attention.SDPAPairwiseAttention),
        (attention_backend.AttentionType.PAIRWISE, "CuTeDSL", pairwise_attention.PairwiseAttentionCuTeLeftMask),
    ],
)
def test_attention_backend_dispatch(attention_type, backend_name, expected):
    assert attention_backend.get_attention_backend(backend_name, attention_type) is expected


def test_removed_trifast_backend_is_rejected():
    with pytest.raises(ValueError, match="TRIFAST"):
        attention_backend.get_attention_backend("TRIFAST", attention_backend.AttentionType.TRIANGLE)


def test_create_triangle_sdpa_backend():
    backend = attention_backend.create_attention(
        "SDPA",
        layer_idx=0,
        num_heads=4,
        head_dim=32,
        num_kv_heads=4,
        attention_type=attention_backend.AttentionType.TRIANGLE,
    )
    assert isinstance(backend, triangle_attention.SDPATriangleAttention)


def test_triangle_auto_select_falls_back_to_sdpa(monkeypatch):
    monkeypatch.setattr(attention_utils, "get_sm_version", lambda: 70)
    monkeypatch.setitem(sys.modules, "cuequivariance_ops_torch", None)

    assert attention_backend.auto_select_triangle_attention_backend(torch.float32) == "SDPA"


@pytest.mark.parametrize("sm", [80, 86, 89, 90, 100, 103, 107, 120])
def test_triangle_auto_select_uses_heur_on_supported_sm(monkeypatch, sm):
    monkeypatch.setattr(attention_utils, "get_sm_version", lambda: sm)

    assert attention_backend.auto_select_triangle_attention_backend(torch.bfloat16) == "Heuristic"


@pytest.mark.parametrize("sm", [80, 86, 89, 90, 100, 103, 107, 120])
def test_pairwise_auto_select_uses_cutedsl_where_cubins_ship(monkeypatch: pytest.MonkeyPatch, sm: int) -> None:
    monkeypatch.setattr(attention_utils, "get_sm_version", lambda: sm)
    monkeypatch.setenv("CUTEDSL_FORCE_CUBIN", "1")

    assert attention_backend.auto_select_pairwise_attention_backend(torch.bfloat16) == "CuTeDSL"
    assert attention_backend.auto_select_pairwise_attention_backend(torch.float32) == "SDPA"


@pytest.mark.parametrize("sm", [80, 100, 120])
@pytest.mark.parametrize(
    ("head_dim", "expected"),
    [
        (None, "CuTeDSL"),
        (24, "CuTeDSL"),
        (32, "CuTeDSL"),
        (48, "CuTeDSL"),
        (64, "CuTeDSL"),
        (16, "SDPA"),
        (96, "SDPA"),
        (128, "SDPA"),
    ],
)
def test_pairwise_auto_select_routes_head_dims(
    monkeypatch: pytest.MonkeyPatch, sm: int, head_dim: int | None, expected: str
) -> None:
    monkeypatch.setattr(attention_utils, "get_sm_version", lambda: sm)

    assert attention_backend.auto_select_pairwise_attention_backend(torch.bfloat16, head_dim=head_dim) == expected


def test_pairwise_auto_select_rejects_nonpositive_head_dim() -> None:
    with pytest.raises(ValueError, match="head_dim must be positive"):
        attention_backend.auto_select_pairwise_attention_backend(torch.bfloat16, head_dim=0)


@pytest.mark.parametrize("sm", [100, 103, 107, 120])
def test_triangle_auto_select_rejects_unsupported_blackwell_head_dim(monkeypatch, sm):
    monkeypatch.setattr(attention_utils, "get_sm_version", lambda: sm)
    monkeypatch.setitem(sys.modules, "cuequivariance_ops_torch", None)

    assert attention_backend.auto_select_triangle_attention_backend(torch.bfloat16, head_dim=256) == "SDPA"


@pytest.mark.parametrize("sm", [100, 103, 107, 120])
@pytest.mark.parametrize(
    ("head_dim", "expected"),
    [
        (None, "Heuristic"),
        (16, "Heuristic"),
        (32, "Heuristic"),
        (64, "Heuristic"),
        (128, "Heuristic"),
        (96, "CUEQUIV"),
        (256, "SDPA"),
    ],
)
def test_triangle_auto_select_routes_blackwell_head_dims(monkeypatch, sm, head_dim, expected):
    """D=32/64/128 keep the Heuristic router; cuEquivariance takes D=96 but raises past 128, so D=256 gets SDPA."""
    if not cuequiv_supports(torch.bfloat16):
        pytest.skip("cuEquivariance is not importable here")
    monkeypatch.setattr(attention_utils, "get_sm_version", lambda: sm)

    assert attention_backend.auto_select_triangle_attention_backend(torch.bfloat16, head_dim=head_dim) == expected


def test_window_auto_select_uses_cutedsl_where_its_kernel_serves(monkeypatch):
    asked = []

    def supported(*args):
        asked.append(args)
        return True

    monkeypatch.setattr(attention_utils, "window_attention_supported", supported)
    select = attention_backend.auto_select_window_attention_backend

    assert select(torch.bfloat16, 32, 32, 128) == "CuTeDSL"
    assert select(torch.bfloat16, 32, 32, 128, torch.device("cuda", 1)) == "CuTeDSL"
    assert asked == [(torch.bfloat16, 32, 32, 128, None), (torch.bfloat16, 32, 32, 128, 1)]


def test_window_auto_select_finds_no_backend_where_the_kernel_does_not_serve(monkeypatch):
    monkeypatch.setattr(attention_utils, "window_attention_supported", lambda *args: False)

    assert attention_backend.auto_select_window_attention_backend(torch.float32, 32, 32, 128) is None


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_window_auto_select_finds_no_backend_off_cuda(monkeypatch, device):
    monkeypatch.setattr(attention_utils, "window_attention_supported", lambda *args: pytest.fail("asked the kernel"))
    select = attention_backend.auto_select_window_attention_backend

    assert select(torch.bfloat16, 32, 32, 128, torch.device(device)) is None


def test_create_window_attention_binds_the_window_shape(monkeypatch):
    calls = []
    monkeypatch.setattr(attention_utils, "window_attention", lambda *args, **kwargs: calls.append((args, kwargs)))

    bound = attention_backend.create_window_attention("CuTeDSL", 32, 128)
    bound("q", "k", "v", "bias")
    bound("q", "k", "v", "bias", 0.5)

    window = {"n_queries": 32, "n_keys": 128}
    assert calls == [
        (("q", "k", "v", "bias"), {**window, "scale": None}),
        (("q", "k", "v", "bias"), {**window, "scale": 0.5}),
    ]


def test_create_window_attention_rejects_unknown_backends():
    with pytest.raises(ValueError, match=r"'SDPA'.*\['CuTeDSL'\]"):
        attention_backend.create_window_attention("SDPA", 32, 128)


@pytest.mark.parametrize("backend_name", ["VANILLA", "SDPA", "CUEQUIV"])
def test_triangle_default_mask_precompute_registry(backend_name):
    pair_mask = make_left_aligned_pair_mask(1, 8, dtype=torch.float32, device="cpu")
    result = attention_backend.precompute_pair_masks(backend_name, pair_mask)

    assert result.mask_bias.shape == (1, 8, 1, 1, 8)
    assert result.mask_bias_transposed.shape == (1, 8, 1, 1, 8)


@pytest.mark.parametrize("backend_name", ["CuTeDSL", "ClaudeKit", "Heuristic"])
def test_triangle_left_mask_precompute_registry(backend_name):
    pair_mask = make_left_aligned_pair_mask(2, 8, dtype=torch.float32, device="cpu")
    result = attention_backend.precompute_pair_masks(backend_name, pair_mask)

    assert result.mask_bias.shape == (2, 8)
    assert result.mask_bias_transposed.shape == (2, 8)
    assert result.mask_bias.dtype == torch.int32
    assert result.mask_bias_transposed.dtype == torch.int32


@pytest.mark.parametrize("backend_name", ["CuTeDSL", "ClaudeKit", "Heuristic"])
def test_optimized_attention_backends_use_preallocated_buffers(backend_name):
    assert attention_backend.backend_uses_preallocated_buffers(backend_name)
    assert attention_backend.backend_uses_left_mask(backend_name)
    assert attention_backend.triangle_bias_pad_multiple(backend_name) == 8


@pytest.mark.parametrize("backend_name", ["VANILLA", "SDPA", "CUEQUIV"])
def test_fallback_attention_backends_do_not_require_preallocated_buffers(backend_name):
    assert not attention_backend.backend_uses_preallocated_buffers(backend_name)
    assert not attention_backend.backend_uses_left_mask(backend_name)
    assert attention_backend.triangle_bias_pad_multiple(backend_name) == -1


def test_cutedsl_test_modes_auto_detects_private_source(monkeypatch):
    monkeypatch.delenv(CUTEDSL_TEST_MODES_ENV, raising=False)
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object())

    assert cutedsl_test_modes("private.cutedsl.source") == ("source",)


def test_cutedsl_test_modes_auto_detects_public_build(monkeypatch):
    monkeypatch.delenv(CUTEDSL_TEST_MODES_ENV, raising=False)
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)

    assert cutedsl_test_modes("private.cutedsl.source") == ("cubin",)


def test_public_source_accepts_built_cutedsl_library(monkeypatch, tmp_path):
    monkeypatch.setattr(tests_package, "_PRIVATE_CUTEDSL_SOURCE_DIR", tmp_path / "cute")
    monkeypatch.setattr(importlib, "import_module", lambda _name: object())

    require_public_cutedsl_library()


def test_public_source_with_only_package_init_requires_built_cutedsl_library(monkeypatch, tmp_path):
    source_dir = tmp_path / "cute"
    source_dir.mkdir()
    (source_dir / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(tests_package, "_PRIVATE_CUTEDSL_SOURCE_DIR", source_dir)
    # Nothing built: the advice to build is the right advice. Pointed at an empty
    # directory rather than the real one, which holds a built extension whenever
    # the suite is runnable at all.
    library_dir = tmp_path / "libs"
    library_dir.mkdir()
    monkeypatch.setattr(tests_package, "_CUTEDSL_LIBRARY_DIR", library_dir)

    def missing_library(name: str) -> None:
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(importlib, "import_module", missing_library)
    with pytest.warns(RuntimeWarning, match="Build the shared library first"):
        with pytest.raises(pytest.UsageError, match="_cutedsl_kernels"):
            require_public_cutedsl_library()


def test_public_source_with_built_library_blames_the_driver(monkeypatch, tmp_path):
    """A built extension that will not load is a driver problem, not a build one."""
    source_dir = tmp_path / "cute"
    source_dir.mkdir()
    (source_dir / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(tests_package, "_PRIVATE_CUTEDSL_SOURCE_DIR", source_dir)
    library_dir = tmp_path / "libs"
    library_dir.mkdir()
    (library_dir / "_cutedsl_kernels.cpython-312-x86_64-linux-gnu.so").write_bytes(b"")
    monkeypatch.setattr(tests_package, "_CUTEDSL_LIBRARY_DIR", library_dir)

    def unloadable_library(name: str) -> None:
        # What CPython raises when a DT_NEEDED library is missing: an ImportError,
        # indistinguishable by type from the module simply not being there.
        raise ImportError("libcuda.so.1: cannot open shared object file: No such file or directory")

    monkeypatch.setattr(importlib, "import_module", unloadable_library)
    with pytest.warns(RuntimeWarning, match="libcuda.so.1"):
        with pytest.raises(pytest.UsageError, match="will not load"):
            require_public_cutedsl_library()


def test_public_source_with_built_library_does_not_blame_the_driver_for_other_errors(monkeypatch, tmp_path):
    """A load failure the driver did not cause must not send the reader after the driver."""
    source_dir = tmp_path / "cute"
    source_dir.mkdir()
    (source_dir / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(tests_package, "_PRIVATE_CUTEDSL_SOURCE_DIR", source_dir)
    library_dir = tmp_path / "libs"
    library_dir.mkdir()
    (library_dir / "_cutedsl_kernels.cpython-312-x86_64-linux-gnu.so").write_bytes(b"")
    monkeypatch.setattr(tests_package, "_CUTEDSL_LIBRARY_DIR", library_dir)

    def wrong_abi(name: str) -> None:
        raise ImportError("libstdc++.so.6: version `GLIBCXX_3.4.32' not found")

    monkeypatch.setattr(importlib, "import_module", wrong_abi)
    with pytest.warns(RuntimeWarning, match="the build is not what failed") as warning:
        with pytest.raises(pytest.UsageError, match="will not load"):
            require_public_cutedsl_library()
    assert "libcuda.so.1" not in str(warning.list[0].message)


def test_private_source_does_not_require_built_cutedsl_library(monkeypatch, tmp_path):
    source_dir = tmp_path / "cute"
    source_dir.mkdir()
    (source_dir / "kernel.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(tests_package, "_PRIVATE_CUTEDSL_SOURCE_DIR", source_dir)

    def unexpected_import(name: str) -> None:
        raise AssertionError(f"private source unexpectedly imported {name}")

    monkeypatch.setattr(importlib, "import_module", unexpected_import)
    require_public_cutedsl_library()


def test_cutedsl_test_modes_parses_explicit_modes(monkeypatch):
    monkeypatch.setenv(CUTEDSL_TEST_MODES_ENV, " CUBIN,source,cubin ")

    assert cutedsl_test_modes() == ("cubin", "source")


@pytest.mark.parametrize("value", ["", "unknown", "source,invalid"])
def test_cutedsl_test_modes_rejects_invalid_values(monkeypatch, value):
    monkeypatch.setenv(CUTEDSL_TEST_MODES_ENV, value)

    with pytest.raises(pytest.UsageError, match=CUTEDSL_TEST_MODES_ENV):
        cutedsl_test_modes()


@pytest.mark.parametrize("debug", [False, True])
def test_cutedsl_pair_mask_validation_is_debug_only(monkeypatch: pytest.MonkeyPatch, debug: bool) -> None:
    """The left-aligned check reads the mask back to the host, so production skips it."""
    monkeypatch.setattr(attention_utils, "DEBUG_ASSERTS", debug)
    # Four valid tokens keep row 1 set through column 3, so zeroing column 2 is interior.
    pair_mask = make_left_aligned_pair_mask(2, 8, min_valid=4)
    valid = attention_utils._cutedsl_precompute_pair_masks(pair_mask)
    torch.testing.assert_close(valid.mask_bias, (pair_mask > 0.5).sum(-1).to(torch.int32))
    pair_mask[0, 1, 2] = 0  # interior zero -> not left-aligned
    if debug:
        with pytest.raises(ValueError, match="left-aligned"):
            attention_utils._cutedsl_precompute_pair_masks(pair_mask)
    else:
        attention_utils._cutedsl_precompute_pair_masks(pair_mask)


@pytest.mark.parametrize(
    "mask_dtype", [torch.bool, torch.uint8, torch.int32, torch.float16, torch.bfloat16, torch.float32]
)
@pytest.mark.parametrize("shape", [(2, 8), (0, 8), (2, 0)])
def test_cutedsl_precompute_masks_dtype_and_empty_parity(mask_dtype: torch.dtype, shape: tuple[int, int]) -> None:
    """CuTeDSL pair and single mask precompute match the bool-sum int32 reference across dtypes and empty shapes."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch, tokens = shape
    single_bool = torch.arange(tokens, device=device) < torch.full((batch, 1), tokens // 2, device=device)
    pair_bool = single_bool.unsqueeze(-1) & single_bool.unsqueeze(-2)
    single_mask = single_bool.to(mask_dtype)
    pair_mask = pair_bool.to(mask_dtype)

    pre_pair = attention_utils._cutedsl_precompute_pair_masks(pair_mask)
    pre_single = attention_utils._cutedsl_precompute_single_masks(single_mask)

    assert pre_pair.mask_bias.dtype == torch.int32
    assert pre_pair.mask_bias_transposed.dtype == torch.int32
    assert pre_single.mask_bias.dtype == torch.int32
    torch.testing.assert_close(pre_pair.mask_bias, pair_bool.sum(dim=-1).to(torch.int32))
    torch.testing.assert_close(pre_pair.mask_bias_transposed, pair_bool.sum(dim=-2).to(torch.int32))
    torch.testing.assert_close(pre_single.mask_bias, single_bool.sum(dim=-1, dtype=torch.int32).reshape(-1))
