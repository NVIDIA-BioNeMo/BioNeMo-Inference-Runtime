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
"""Source-or-CUBIN backend for fused dual-GEMM ``x0_x1``."""

from __future__ import annotations

import functools
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from bionemo_ir._torch.utils.kernel import (
    CuTeDSLKernelLibraryError,
    CuTeDSLKernelLibraryExecutable,
    cute_numeric,
    launch_compiled_kernel,
    load_source_module,
    populate_compiled_cache_from_library,
)
from bionemo_ir._torch.utils.kernel._kernel_config_loader import (
    _TUNED_CONFIG_ENV,
    _load_kernel_configs_cached,
)
from bionemo_ir.dsl_kernels.cute_cache import FORCE_CUBIN_ENV, CuteKernelCache
from bionemo_ir.logger import logger

from . import _config as _x0_x1_config
from ._config import (
    _CONFIGS_DIR,
    DualGemmX0X1KernelConfig,
    bucket_anchors,
    compute_S,
    config_kernel_abi,
    get_kernel_config,
    load_bundle,
    needs_independent_operand_strides,
    supports_fused_residual,
)
from ._cubin import DualGemmX0X1CubinExecutable

_MAX_FAST_ENTRIES = 1024

__all__ = [
    "DualGemmX0X1CuTe",
    "DualGemmX0X1KernelConfig",
    "_CONFIGS_DIR",
    "get_kernel_config",
]

_TORCH_TO_DTYPE_STR = {
    torch.float16: "fp16",
    torch.bfloat16: "bf16",
}


def _dtype_str(dtype: torch.dtype) -> str:
    name = _TORCH_TO_DTYPE_STR.get(dtype)
    if name is None:
        raise TypeError(f"Unsupported dtype: {dtype}")
    return name


@functools.cache
def _source_available() -> bool:
    """Whether this build carries the kernel source. Checked once: a failed import is slow to repeat."""
    try:
        load_source_module(__package__)
    except ImportError:
        return False
    return True


@functools.cache
def _library_has_residual_image(sm_version: int, dtype: torch.dtype, K: int, N: int, K1: int) -> bool:
    """Whether the packaged library holds a fused-residual image for this shape, at any anchor, with or without bias.

    The launcher falls back to the nearest anchor, so one probe per bias setting is enough.
    """
    for has_bias in (False, True):
        try:
            populate_compiled_cache_from_library(
                {},
                (),
                "dual_gemm_x0_x1",
                lambda library, launcher, has_bias=has_bias: DualGemmX0X1CubinExecutable(
                    library, launcher, sm_version, K, N, 0, dtype, has_bias, K1, True
                ),
            )
        except CuTeDSLKernelLibraryError:
            continue
        return True
    return False


def ships_fused_residual(sm_version: int, dtype: torch.dtype, K: int, N: int, K1: int) -> bool:
    """Whether this build can run the fused-residual epilogue on ``sm_version``: from source, or a packaged CUBIN.

    A source-free build, or one under ``CUTEDSL_FORCE_CUBIN``, needs a packaged image. A newly tuned SM gets its
    images only from the protected CUBIN refresh after merge; until then the caller keeps the unfused add.
    """
    if not CuteKernelCache.force_cubin() and _source_available():
        return True
    return _library_has_residual_image(sm_version, dtype, K, N, K1)


@dataclass(frozen=True)
class _DualGemmX0X1Variant:
    """Every property that selects a distinct compiled kernel."""

    dtype: torch.dtype
    K: int
    N: int
    bucket: int
    has_bias: bool
    # Second GEMM inner dim; equal to ``K`` for the symmetric case.
    K1: int
    fused_residual: bool = False


@dataclass(frozen=True, slots=True)
class _FastX0X1DispatchEntry:
    """Resolved launch metadata cached per runtime key when unpatched."""

    executable: Any
    compiled_cache: dict[tuple, Any]
    cache_key: tuple
    bundle: Any
    bundle_file: str
    abi: str | None
    is_cubin: bool
    launch_source: Callable[..., Any] | None


class DualGemmX0X1CuTe(CuteKernelCache):
    """Cache architecture-specific source or CUBIN executables."""

    _compiled_cache: dict[tuple, Any] = {}
    _compiled_arch: dict[tuple, str] = {}

    def __init__(self):
        major, minor = torch.cuda.get_device_capability()
        self._sm_version = major * 10 + minor
        self._last_exe = None
        self._last_variant: _DualGemmX0X1Variant | None = None
        self._last_fast_key: tuple | None = None
        self._last_fast_entry: _FastX0X1DispatchEntry | None = None
        self._fast_entries: dict[tuple, _FastX0X1DispatchEntry] = {}
        # Parsed tuning anchors by (K0, K1, N, has_bias).
        self._bucket_ranges: dict[tuple, list[tuple[int, str]] | None] = {}
        self._kernel_abis: dict[tuple[int, int, int], str | None] = {}
        self._fused_residual: dict[tuple[int, int, int], bool] = {}
        self._last_bucket: tuple[tuple, int] | None = None

    def _disk_cache_key(
        self,
        variant: _DualGemmX0X1Variant,
        config: DualGemmX0X1KernelConfig | None = None,
        kernel: Any | None = None,
    ) -> tuple:
        # Bump when the compiled ABI changes; a stale entry would reuse a
        # kernel with shared ``K0``/``K1`` layout or the old SM90 path.
        if config is not None and config.arch == "sm120":
            num_sms = getattr(kernel, "num_sms", None) if getattr(kernel, "persistent", False) else None
            return (
                "dual_gemm_x0_x1_cute_sm120_v2",
                self._sm_version,
                variant.dtype,
                variant.K,
                variant.K1,
                variant.N,
                variant.bucket,
                variant.has_bias,
                variant.fused_residual,
                json.dumps(config.tile_params, sort_keys=True),
                *(("num_sms", int(num_sms)) if num_sms is not None else ()),
            )
        return (
            "dual_gemm_x0_x1_cute_asym_v9",
            self._sm_version,
            variant.dtype,
            variant.K,
            variant.K1,
            variant.N,
            variant.bucket,
            variant.has_bias,
            variant.fused_residual,
        )

    def _kernel_abi(self, K: int, N: int, K1: int | None = None) -> str | None:
        """Return the calling convention ``(K, K1, N)`` resolves to."""
        K1 = K if K1 is None else K1
        if (K, K1, N) not in self._kernel_abis:
            self._kernel_abis[(K, K1, N)] = config_kernel_abi(self._sm_version, K, N, K1)
        return self._kernel_abis[(K, K1, N)]

    def _kernel_is_sm90(self, K: int, N: int, K1: int | None = None) -> bool:
        """Whether ``(K, K1, N)`` resolves to the Hopper calling convention."""
        return self._kernel_abi(K, N, K1) == "sm90"

    def _nearest_bucket(self, S: int, K: int, N: int, has_bias: bool, K1: int | None = None) -> int:
        """Return the tuned ``S`` anchor nearest ``S`` for this call site."""
        K1 = K if K1 is None else K1
        cache_key = (K, K1, N, bool(has_bias))
        ranges = self._bucket_ranges.get(cache_key)
        if cache_key not in self._bucket_ranges:
            try:
                bundle = load_bundle(self._sm_version, K, N, K1)
            except ValueError:
                ranges = None
            else:
                ranges = bucket_anchors(bundle.configs, has_bias) or None
            self._bucket_ranges[cache_key] = ranges
        if not ranges:
            return S
        last = self._last_bucket
        if last is not None and last[0] == (S, cache_key):
            return last[1]
        bucket = min(ranges, key=lambda anchor: (abs(anchor[0] - S), anchor[0]))[0]
        self._last_bucket = ((S, cache_key), bucket)
        return bucket

    def _resolve_source_kernel(
        self,
        variant: _DualGemmX0X1Variant,
        ct_dtype: type,
        dtype_str: str,
    ) -> tuple[DualGemmX0X1KernelConfig, Any]:
        config = get_kernel_config(
            self._sm_version,
            K=variant.K,
            N=variant.N,
            S=variant.bucket,
            has_bias=variant.has_bias,
            dtype_str=dtype_str,
            has_mask=variant.fused_residual,
            fused_residual=variant.fused_residual,
            K1=variant.K1,
        )
        # Both inner dims share one tile, so each must satisfy the kernel's
        # alignment and shared-memory limits.
        for inner in {variant.K, variant.K1}:
            if not config.can_implement(ct_dtype, inner, variant.N):
                raise RuntimeError(
                    f"dual_gemm x0_x1 kernel cannot implement: dtype={ct_dtype}, "
                    f"K0={variant.K}, K1={variant.K1}, N={variant.N}"
                )
        return config, config.kernel_factory()

    def _load_cubin_executable(
        self,
        variant: _DualGemmX0X1Variant,
        source_error: Exception | None = None,
    ):
        cache_key = (self._sm_version, variant)
        try:
            executable = populate_compiled_cache_from_library(
                DualGemmX0X1CuTe._compiled_cache,
                cache_key,
                "dual_gemm_x0_x1",
                lambda library, launcher: DualGemmX0X1CubinExecutable(
                    library,
                    launcher,
                    self._sm_version,
                    variant.K,
                    variant.N,
                    variant.bucket,
                    variant.dtype,
                    variant.has_bias,
                    variant.K1,
                    variant.fused_residual,
                ),
            )
        except CuTeDSLKernelLibraryError as library_error:
            if source_error is None:
                raise RuntimeError(
                    f"{FORCE_CUBIN_ENV} is set but the precompiled kernel "
                    f"library cannot provide this variant: {library_error}"
                ) from library_error
            raise RuntimeError(
                "CuTeDSL dual_gemm x0_x1 source is unavailable and the "
                f"precompiled kernel library cannot provide this variant: {library_error}"
            ) from source_error

        logger.info(
            f"CuTeDSL dual_gemm x0_x1: using precompiled CUBIN for "
            f"SM{self._sm_version}, dtype={variant.dtype}, K={variant.K}, "
            f"N={variant.N}, bucket={variant.bucket}, has_bias={variant.has_bias}"
        )
        return executable

    def _load_or_compile_source(
        self,
        variant: _DualGemmX0X1Variant,
        config: DualGemmX0X1KernelConfig,
        kernel: Any,
        compile_source: Any,
        ct_dtype: type,
    ):
        cache_key = (self._sm_version, variant)
        disk_key = self._disk_cache_key(variant, config, kernel)
        executable = self.load_from_cache(disk_key)
        if executable is not None:
            logger.info(f"CuTeDSL dual_gemm x0_x1: loaded cached kernel for SM{self._sm_version}, key={cache_key}")
            DualGemmX0X1CuTe._compiled_cache[cache_key] = executable
            DualGemmX0X1CuTe._compiled_arch[cache_key] = config.arch
            return executable

        logger.info(
            f"CuTeDSL dual_gemm x0_x1: compiling kernel for SM{self._sm_version} "
            f"({config.arch}), K={variant.K}, N={variant.N}, "
            f"S_anchor~{variant.bucket}, has_bias={variant.has_bias}, "
            f"dt={variant.dtype}, picked={config.chosen_key}, tile={config.tile_params}"
        )
        executable = compile_source(
            self.compile,
            kernel,
            config.arch,
            ct_dtype,
            variant.has_bias,
            asymmetric=needs_independent_operand_strides(variant.K, variant.K1, variant.N),
            has_mask=variant.fused_residual,
            fused_residual=variant.fused_residual,
            K=variant.K,
            K1=variant.K1,
        )
        DualGemmX0X1CuTe._compiled_cache[cache_key] = executable
        DualGemmX0X1CuTe._compiled_arch[cache_key] = config.arch
        self.save_to_cache(disk_key, executable)
        logger.info("CuTeDSL dual_gemm x0_x1: compilation done")
        return executable

    def _get_executable(self, variant: _DualGemmX0X1Variant, dtype_str: str):
        cache_key = (self._sm_version, variant)
        executable = DualGemmX0X1CuTe._compiled_cache.get(cache_key)
        if executable is not None:
            return executable

        if self.force_cubin():
            return self._load_cubin_executable(variant)

        try:
            source = load_source_module(__package__)
            ct_dtype = cute_numeric(variant.dtype)
            config, kernel = self._resolve_source_kernel(variant, ct_dtype, dtype_str)
        except ImportError as source_error:
            return self._load_cubin_executable(variant, source_error)

        return self._load_or_compile_source(
            variant,
            config,
            kernel,
            source.compile_dual_gemm_x0_x1_source,
            ct_dtype,
        )

    def __call__(
        self,
        X0: torch.Tensor,
        X1: torch.Tensor,
        W0: torch.Tensor,
        W1: torch.Tensor,
        bias0: torch.Tensor | None = None,
        bias1: torch.Tensor | None = None,
        actual_seqlen: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the fused output.

        Args:
            X0: First activation [*, K0].
            X1: Second activation [*, K1]; leading dims must match ``X0``.
            W0: First weight [N, K0].
            W1: Second weight [N, K1].
            bias0: Optional first bias [N].
            bias1: Optional second bias [N].
            actual_seqlen: Optional int32 valid-J counts for every ``(B, I)`` row.
            residual: Optional residual with the input leading shape and ``N`` channels.

        Returns:
            Output [*, N].
        """
        if X0.ndim < 1 or X1.ndim < 1:
            raise ValueError("X0 and X1 must each have at least one dimension")
        if W0.ndim != 2 or W1.ndim != 2:
            raise ValueError(f"W0 and W1 must be rank 2, got {W0.ndim} and {W1.ndim}")

        N, K = W0.shape  # dim_out, first dim_in (K0)
        N1, K1 = W1.shape  # second dim_in may differ from K0
        x0_orig_shape = X0.shape  # e.g. [B, R, R, K0]
        x0_ndim = X0.ndim
        device = X0.device
        dtype = X0.dtype

        if not X0.is_cuda:
            raise ValueError("dual_gemm x0_x1 CuTe operands must be CUDA tensors")
        if N1 != N:
            raise ValueError(f"W1 output dimension must be {N}, got {tuple(W1.shape)}")
        if x0_orig_shape[-1] != K:
            raise ValueError(f"X0 trailing dimension must match W0 K0={K}, got {tuple(x0_orig_shape)}")
        x0_leading = x0_orig_shape[:-1]
        if X1.shape[-1] != K1 or X1.shape[:-1] != x0_leading:
            raise ValueError(f"X1 expected leading shape {tuple(x0_leading)} and K1={K1}, got {tuple(X1.shape)}")
        if X1.dtype != dtype or X1.device != device:
            raise ValueError("X0 and X1 must have matching dtype and device")
        if W0.dtype != dtype or W0.device != device:
            raise ValueError("W0 must match X0 dtype and device")
        if not W0.is_contiguous():
            raise ValueError("W0 must be contiguous")
        if W0.data_ptr() % 16 != 0:
            raise ValueError("W0 must be 16-byte aligned")
        if W1.dtype != dtype or W1.device != device:
            raise ValueError("W1 must match X0 dtype and device")
        if not W1.is_contiguous():
            raise ValueError("W1 must be contiguous")
        if W1.data_ptr() % 16 != 0:
            raise ValueError("W1 must be 16-byte aligned")
        if (bias0 is None) != (bias1 is None):
            raise ValueError("bias0 and bias1 must both be supplied or both None.")
        has_bias = bias0 is not None
        if has_bias and bias1 is not None:
            if bias0.shape != (N,):
                raise ValueError(f"bias0 must have shape ({N},), got {tuple(bias0.shape)}")
            if bias0.dtype != dtype or bias0.device != device:
                raise ValueError("bias0 must match X0 dtype and device")
            if not bias0.is_contiguous():
                raise ValueError("bias0 must be contiguous")
            if bias0.data_ptr() % 16 != 0:
                raise ValueError("bias0 must be 16-byte aligned")
            if bias1.shape != (N,):
                raise ValueError(f"bias1 must have shape ({N},), got {tuple(bias1.shape)}")
            if bias1.dtype != dtype or bias1.device != device:
                raise ValueError("bias1 must match X0 dtype and device")
            if not bias1.is_contiguous():
                raise ValueError("bias1 must be contiguous")
            if bias1.data_ptr() % 16 != 0:
                raise ValueError("bias1 must be 16-byte aligned")
        if K % 8 != 0 or K1 % 8 != 0 or N % 8 != 0:
            raise ValueError("dual_gemm x0_x1 requires K0, K1 and N to be multiples of 8")

        X0_2d = X0.reshape(-1, K) if x0_ndim != 2 else X0
        X1_2d = X1.reshape(-1, K1) if x0_ndim != 2 else X1
        residual_2d = None
        M = X0_2d.shape[0]
        if M == 0:
            raise ValueError("dual_gemm x0_x1 requires at least one row")
        x0_s0, x0_s1 = X0_2d.stride()
        if x0_s1 != 1 or x0_s0 < K:
            raise ValueError("X0 must have contiguous rows")
        if x0_s0 % 8 != 0:
            raise ValueError("X0 row stride must be a multiple of 8 elements")
        if X0_2d.data_ptr() % 16 != 0:
            raise ValueError("X0 must be 16-byte aligned")
        x1_s0, x1_s1 = X1_2d.stride()
        if x1_s1 != 1 or x1_s0 < K1:
            raise ValueError("X1 must have contiguous rows")
        if x1_s0 % 8 != 0:
            raise ValueError("X1 row stride must be a multiple of 8 elements")
        if X1_2d.data_ptr() % 16 != 0:
            raise ValueError("X1 must be 16-byte aligned")
        # The compact signature was traced with one row-stride symbol for both
        # inputs and the output, so it can only bind inputs whose row stride is
        # already N. Shapes on the wide signature carry three independent
        # strides and may therefore consume aligned row-padded inputs.
        if not needs_independent_operand_strides(K, K1, N) and x0_s0 != N:
            raise ValueError(f"X0 row stride must equal output width N={N}, got {x0_s0}")
        fused_residual = residual is not None
        if fused_residual:
            fusable = self._fused_residual.get((K, N, K1))
            if fusable is None:
                fusable = self._fused_residual.setdefault(
                    (K, N, K1), supports_fused_residual(self._sm_version, K, N, K1)
                )
            if not fusable:
                raise ValueError("fused dual_gemm x0_x1 residual output is unavailable for this shape")
            if residual.shape != (*x0_leading, N):
                raise ValueError(f"residual must have shape {(*x0_leading, N)}, got {tuple(residual.shape)}")
            if residual.dtype != dtype or residual.device != device:
                raise ValueError("residual must match X0 dtype and device")
            if not residual.is_contiguous():
                raise ValueError("residual must be contiguous")
            residual_2d = residual.view(-1, N)
            res_s0, res_s1 = residual_2d.stride()
            if res_s1 != 1 or res_s0 % 8 != 0:
                raise ValueError("residual rows must be contiguous and 16-byte aligned")
            if residual_2d.data_ptr() % 16 != 0:
                raise ValueError("residual must be 16-byte aligned")

        can_fast = (
            load_source_module is _DEFAULT_LOAD_SOURCE_MODULE
            and _x0_x1_config.resolve_implementation is _DEFAULT_RESOLVE_IMPLEMENTATION
            and type(self)._get_executable is _DEFAULT_GET_EXECUTABLE
            and "_get_executable" not in self.__dict__
        )
        entry: _FastX0X1DispatchEntry | None = None
        user_dir: str | None = None
        fast_key: tuple | None = None
        if can_fast:
            user_dir = os.environ.get(_TUNED_CONFIG_ENV)
            force_cubin_env = os.environ.get(FORCE_CUBIN_ENV)
            fast_key = (
                self._sm_version,
                M,
                K,
                K1,
                N,
                dtype,
                has_bias,
                fused_residual,
                user_dir,
                force_cubin_env,
            )
            candidate = self._last_fast_entry if fast_key == self._last_fast_key else self._fast_entries.get(fast_key)
            if (
                candidate is not None
                and candidate.compiled_cache is DualGemmX0X1CuTe._compiled_cache
                and candidate.cache_key in candidate.compiled_cache
                and candidate.bundle is _load_kernel_configs_cached(user_dir, _CONFIGS_DIR, candidate.bundle_file)
            ):
                entry = candidate
                self._last_fast_key = fast_key
                self._last_fast_entry = entry

        synthesizes_sm120_mask = self._sm_version == 120 and fused_residual and actual_seqlen is None
        applies_sm120_post_mask = self._sm_version == 120 and not fused_residual and actual_seqlen is not None
        if entry is not None:
            abi = entry.abi
            uses_nullable_mask = abi in ("sm100", "sm120")
            if (
                not uses_nullable_mask
                and not synthesizes_sm120_mask
                and not applies_sm120_post_mask
                and fused_residual != (actual_seqlen is not None)
            ):
                raise ValueError("actual_seqlen and residual must both be supplied for fused residual output")
            exe = entry.executable
            self._last_exe = exe
            is_cubin = entry.is_cubin
            launch_source = entry.launch_source
        else:
            # Blackwell (sm100 / sm120) reads the mask through a nullable pointer, so either operand may come alone.
            bundle_abi = self._kernel_abi(K, N, K1)
            dtype_str = _dtype_str(dtype)
            variant = _DualGemmX0X1Variant(
                dtype=dtype,
                K=K,
                N=N,
                bucket=self._nearest_bucket(compute_S(M), K, N, has_bias, K1),
                has_bias=has_bias,
                K1=K1,
                fused_residual=fused_residual,
            )

            cache_key = (self._sm_version, variant)
            if variant == self._last_variant and cache_key in DualGemmX0X1CuTe._compiled_cache:
                exe = DualGemmX0X1CuTe._compiled_cache[cache_key]
                self._last_exe = exe
            else:
                exe = self._get_executable(variant, dtype_str)
                self._last_variant = variant
                self._last_exe = exe

            is_cubin = isinstance(exe, CuTeDSLKernelLibraryExecutable)
            abi = (
                getattr(exe, "kernel_abi", bundle_abi)
                if is_cubin
                else DualGemmX0X1CuTe._compiled_arch.get(cache_key, bundle_abi)
            )
            uses_nullable_mask = abi in ("sm100", "sm120")
            if (
                not uses_nullable_mask
                and not synthesizes_sm120_mask
                and not applies_sm120_post_mask
                and fused_residual != (actual_seqlen is not None)
            ):
                raise ValueError("actual_seqlen and residual must both be supplied for fused residual output")

            launch_source = None
            if uses_nullable_mask and not is_cubin:
                launch_source = load_source_module(__package__).launch_dual_gemm_x0_x1_source

            if can_fast and fast_key is not None and cache_key in DualGemmX0X1CuTe._compiled_cache:
                try:
                    bundle = load_bundle(self._sm_version, K, N, K1)
                except ValueError:
                    bundle = None
                if bundle is not None:
                    bundle_file = os.path.basename(bundle.source_path)
                    if _load_kernel_configs_cached(user_dir, _CONFIGS_DIR, bundle_file) is bundle:
                        if len(self._fast_entries) >= _MAX_FAST_ENTRIES:
                            self._fast_entries.clear()
                        new_entry = _FastX0X1DispatchEntry(
                            executable=exe,
                            compiled_cache=DualGemmX0X1CuTe._compiled_cache,
                            cache_key=cache_key,
                            bundle=bundle,
                            bundle_file=bundle_file,
                            abi=abi,
                            is_cubin=is_cubin,
                            launch_source=launch_source,
                        )
                        self._fast_entries[fast_key] = new_entry
                        self._last_fast_key = fast_key
                        self._last_fast_entry = new_entry

        out_2d = torch.empty((M, N), dtype=dtype, device=device)
        i_dim = 1
        if actual_seqlen is not None:
            i_dim = x0_orig_shape[-2] if x0_ndim >= 2 else 1
            kernel_B = M // i_dim
            if actual_seqlen.numel() != kernel_B:
                raise ValueError(f"actual_seqlen must have {kernel_B} elements, got shape {tuple(actual_seqlen.shape)}")
            if actual_seqlen.device != device or actual_seqlen.dtype != torch.int32:
                actual_seqlen = actual_seqlen.to(device=device, dtype=torch.int32)
            if actual_seqlen.ndim != 1 or not actual_seqlen.is_contiguous():
                actual_seqlen = actual_seqlen.reshape(kernel_B).contiguous()
            if actual_seqlen.data_ptr() % 16 != 0:
                actual_seqlen = actual_seqlen.clone(memory_format=torch.contiguous_format)
        elif not uses_nullable_mask and synthesizes_sm120_mask:
            # Hybrid SM120 bundles route some S buckets to the SM80 fused-residual
            # kernel, which expects a non-null row-length tensor; synthesize an
            # all-valid 1-element mask so nullable-mask support does not depend on S.
            i_dim = M
            actual_seqlen = torch.full((1,), M, dtype=torch.int32, device=device)
        if uses_nullable_mask:
            if is_cubin:
                exe(X0_2d, X1_2d, W0, W1, bias0, bias1, actual_seqlen, residual_2d, out_2d, i_dim)
            else:
                if launch_source is None:
                    launch_source = load_source_module(__package__).launch_dual_gemm_x0_x1_source
                launch_source(
                    exe,
                    x0=X0_2d,
                    x1=X1_2d,
                    w0=W0,
                    w1=W1,
                    bias0=bias0,
                    bias1=bias1,
                    actual_seqlen=actual_seqlen,
                    residual=residual_2d,
                    output=out_2d,
                    i_dim=i_dim,
                )
        elif abi == "sm90":
            # Hopper carries unused mask and I_dim slots.
            launch_compiled_kernel(
                exe,
                X0_2d,
                X1_2d,
                W0,
                W1,
                bias0,
                bias1,
                actual_seqlen,
                residual_2d,
                out_2d,
                i_dim,
            )
        elif fused_residual:
            launch_compiled_kernel(
                exe,
                X0_2d,
                X1_2d,
                W0,
                W1,
                bias0,
                bias1,
                actual_seqlen,
                residual_2d,
                out_2d,
                i_dim,
            )
        else:
            launch_compiled_kernel(exe, X0_2d, X1_2d, W0, W1, bias0, bias1, out_2d)
            if applies_sm120_post_mask and actual_seqlen is not None:
                # Hybrid SM120 bundles route some S buckets to the SM80 non-residual
                # kernel, which has no mask slot; apply NaN-safe row masking here so
                # nullable-mask support does not depend on S.
                row_idx = torch.arange(i_dim, device=device, dtype=torch.int32)
                row_mask = row_idx.unsqueeze(0) >= actual_seqlen.unsqueeze(1)
                out_2d.masked_fill_(row_mask.reshape(M, 1), 0)

        if x0_ndim == 2:
            return out_2d
        return out_2d.view(x0_leading + (N,))


_DEFAULT_LOAD_SOURCE_MODULE = load_source_module
_DEFAULT_RESOLVE_IMPLEMENTATION = _x0_x1_config.resolve_implementation
_DEFAULT_GET_EXECUTABLE = DualGemmX0X1CuTe._get_executable
