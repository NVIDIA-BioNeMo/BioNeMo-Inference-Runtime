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
"""Source-or-CUBIN CuTeDSL backend for dual-GEMM ``x_x``."""

from __future__ import annotations

import functools
import json
import math
import os
from collections.abc import Callable
from dataclasses import dataclass, replace
from types import ModuleType
from typing import Any

import torch

from bionemo_ir._torch.utils.kernel import (
    CuTeDSLKernelLibraryError,
    CuTeDSLKernelLibraryExecutable,
    load_source_module,
    populate_compiled_cache_from_library,
    resolve_implementation,
)
from bionemo_ir._torch.utils.kernel._kernel_config_loader import (
    _TUNED_CONFIG_ENV,
    _load_kernel_configs_cached,
)
from bionemo_ir.dsl_kernels.cute_cache import FORCE_CUBIN_ENV, CuteKernelCache
from bionemo_ir.logger import logger

from ._config import (
    _CONFIGS_DIR,
    _get_bucket_ranges,
    _get_config_selection,
    _has_direct_config_for_gate,
    _kernel_is_sm90,
    _optional_config_bundle,
    _uses_resident_kernel,
    _variant_key,
)
from ._cubin import DualGemmXxCubinExecutable

_MAX_FAST_ENTRIES = 1024

_TORCH_TO_DTYPE_STR = {
    torch.float16: "fp16",
    torch.bfloat16: "bf16",
}


@dataclass(frozen=True)
class _DualGemmXxVariant:
    """Every runtime axis that selects machine code or argument packing."""

    dtype: torch.dtype
    K: int
    N: int
    bucket: int
    transpose_out: bool
    has_bias: bool
    runtime_mask: bool
    gate: str = "sigmoid"


def _compute_S(I_dim: int) -> int:
    """Map a flattened row count to the per-side tuning axis."""
    return int(round(math.sqrt(max(I_dim, 1))))


def _dtype_str(dtype: torch.dtype) -> str:
    """Return the config dtype token for a supported torch dtype."""
    try:
        return _TORCH_TO_DTYPE_STR[dtype]
    except KeyError as error:
        raise TypeError(f"Unsupported dtype: {dtype}") from error


@functools.cache
def _source_available() -> bool:
    """Whether this build carries the kernel source. Checked once: a failed import is slow to repeat."""
    try:
        load_source_module(__package__)
    except ImportError:
        return False
    return True


@functools.cache
def _library_has_image(sm_version: int, dtype: torch.dtype, K: int, N: int, transpose_out: bool, gate: str) -> bool:
    """Whether the packaged library holds an image for this shape, at any anchor, with or without bias or mask.

    The launcher falls back to the nearest anchor, so one probe per axis it matches exactly is enough.
    """
    for has_bias in (False, True):
        for runtime_mask in (False, True):
            try:
                populate_compiled_cache_from_library(
                    {},
                    (),
                    "dual_gemm_x_x",
                    lambda library, launcher, has_bias=has_bias, runtime_mask=runtime_mask: DualGemmXxCubinExecutable(
                        library, launcher, sm_version, K, N, 0, dtype, transpose_out, has_bias, runtime_mask, gate
                    ),
                )
            except CuTeDSLKernelLibraryError:
                continue
            return True
    return False


def ships(
    sm_version: int, dtype: torch.dtype, K: int, N: int, transpose_out: bool = False, gate: str = "sigmoid"
) -> bool:
    """Whether this build can run the shape on ``sm_version``: from source, or from a packaged CUBIN.

    A source-free build, or one under ``CUTEDSL_FORCE_CUBIN``, needs a packaged image. A newly tuned SM gets its
    images only from the protected CUBIN refresh after merge; until then the caller keeps its previous path.
    """
    if not CuteKernelCache.force_cubin() and _source_available():
        return True
    return _library_has_image(sm_version, dtype, K, N, transpose_out, gate)


@dataclass(frozen=True, slots=True)
class _FastDispatchEntry:
    """Resolved launch metadata cached per runtime key when unpatched."""

    executable: Any
    compiled_cache: dict[tuple, Any]
    cache_key: tuple
    bundle: Any
    bundle_file: str
    is_sm90: bool
    is_resident: bool
    is_cubin: bool
    source_module: ModuleType | None
    launch_source: Callable[..., Any] | None


class DualGemmXxCuTe(CuteKernelCache):
    """Cached CuTeDSL backend for the dual-GEMM ``x_x`` variant.

    Source-enabled builds resolve and compile the implementation the ``_source``
    adapter selects for the JSON tuning bundle. Source-free builds populate the
    same executable cache with a direct adapter for
    ``_cutedsl_kernels.dual_gemm_x_x``.
    """

    _compiled_cache: dict[tuple, Any] = {}

    def __init__(self):
        major, minor = torch.cuda.get_device_capability()
        self._sm_version = major * 10 + minor
        self._last_exe = None
        self._last_cache_key: tuple | None = None
        self._last_source_module: ModuleType | None = None
        self._last_fast_key: tuple | None = None
        self._last_fast_entry: _FastDispatchEntry | None = None
        self._fast_entries: dict[tuple, _FastDispatchEntry] = {}
        self._bucket_ranges: dict[tuple[int, int, bool], list[tuple[int, str]] | None] = {}
        # Last (S, bucket) per shape: one instance serves every layer, and the layers alternate shapes.
        self._last_buckets: dict[tuple[int, int, bool], tuple[int, int]] = {}
        # Per-(K, N) bundle facts, cached so each launch skips re-reading its config.
        self._is_sm90: dict[tuple[int, int], bool] = {}
        # Keyed by (K, N, S, transpose_out): a bucket's tile_params may override
        # kernel_variant for just that anchor, so this can vary within one (K, N).
        self._resident: dict[tuple[int, int, int, bool], bool] = {}
        self._gate_configs: dict[tuple[int, int, str], bool] = {}

    def _disk_cache_key(self, variant: _DualGemmXxVariant, source: Any) -> tuple:
        """Return the source-object disk cache key.

        The gate joins the key at v3 because it changes the epilogue's machine
        code; a v2 entry compiled before the axis existed is always sigmoid, and
        reusing one for a silu request would return the wrong activation.

        The selected kernel class and tile join it at v4. The cache directory
        fingerprints kernel sources only, not tuning JSON, so a retuned or
        user-overridden tile with unchanged sources would otherwise load the
        kernel compiled for the previous one.
        """
        kernel_cls = type(source.kernel)
        num_sms = getattr(source.kernel, "num_sms", None) if getattr(source.kernel, "persistent", False) else None
        source_key = (
            variant.dtype,
            variant.K,
            variant.N,
            _variant_key(variant.bucket, variant.transpose_out),
            variant.transpose_out,
            variant.has_bias,
            variant.runtime_mask,
            variant.gate,
            f"{kernel_cls.__module__}.{kernel_cls.__qualname__}",
            json.dumps(source.config.tile_params, sort_keys=True, separators=(",", ":")),
            *(("num_sms", int(num_sms)) if num_sms is not None else ()),
        )
        return ("dual_gemm_x_x_cute_v4", self._sm_version) + source_key

    def _kernel_is_sm90(self, K: int, N: int) -> bool:
        """Whether this shape uses the duplicated-X SM90 source signature."""
        cached = self._is_sm90.get((K, N))
        if cached is None:
            cached = self._is_sm90.setdefault((K, N), _kernel_is_sm90(self._sm_version, K, N))
        return cached

    def _uses_resident_kernel(self, K: int, N: int, S: int, transpose_out: bool) -> bool:
        """Whether this shape's selected anchor uses the resident-weight kernel."""
        key = (K, N, S, transpose_out)
        cached = self._resident.get(key)
        if cached is None:
            cached = self._resident.setdefault(key, _uses_resident_kernel(self._sm_version, K, N, S, transpose_out))
        return cached

    def _has_gate_config(self, K: int, N: int, gate: str) -> bool:
        """Whether this target ships a tuning bundle for ``gate`` at this shape."""
        cached = self._gate_configs.get((K, N, gate))
        if cached is None:
            cached = self._gate_configs.setdefault(
                (K, N, gate), _has_direct_config_for_gate(self._sm_version, K, N, gate)
            )
        return cached

    def _source_variant(self, variant: _DualGemmXxVariant) -> _DualGemmXxVariant:
        """Collapse the runtime mask state for nullable-mask source kernels."""
        return replace(variant, runtime_mask=True)

    def _resolve_source_kernel(
        self,
        variant: _DualGemmXxVariant,
        x: torch.Tensor,
    ) -> tuple[ModuleType, Any]:
        """Import, resolve, and instantiate one development-time source."""
        source_module = load_source_module(__package__)

        selection = _get_config_selection(
            self._sm_version,
            variant.K,
            variant.N,
            variant.bucket,
            variant.transpose_out,
        )
        source = source_module.resolve_source_kernel(
            selection,
            x,
            has_bias=variant.has_bias,
            transpose_out=variant.transpose_out,
            dtype_str=_dtype_str(variant.dtype),
            gate=variant.gate,
        )
        self._last_source_module = source_module
        return source_module, source

    def _load_cubin_executable(
        self,
        variant: _DualGemmXxVariant,
        source_error: ImportError | None = None,
    ) -> DualGemmXxCubinExecutable:
        """Populate the shared cache from the packaged kernel library."""
        cache_key = (self._sm_version, variant)
        try:
            executable = populate_compiled_cache_from_library(
                DualGemmXxCuTe._compiled_cache,
                cache_key,
                "dual_gemm_x_x",
                lambda library, launcher: DualGemmXxCubinExecutable(
                    library,
                    launcher,
                    self._sm_version,
                    variant.K,
                    variant.N,
                    variant.bucket,
                    variant.dtype,
                    variant.transpose_out,
                    variant.has_bias,
                    variant.runtime_mask,
                    variant.gate,
                ),
            )
        except CuTeDSLKernelLibraryError as library_error:
            if source_error is None:
                raise RuntimeError(
                    f"{FORCE_CUBIN_ENV} is set but the precompiled kernel library "
                    f"cannot provide this variant: {library_error}"
                ) from library_error
            raise RuntimeError(
                "CuTeDSL dual_gemm_x_x source is unavailable and the precompiled "
                f"kernel library cannot provide this variant: {library_error}"
            ) from source_error

        self._last_source_module = None
        self._last_cache_key = cache_key
        logger.info(
            f"CuTeDSL dual_gemm x_x: using precompiled CUBIN for SM{self._sm_version}, "
            f"K={variant.K}, N={variant.N}, bucket={variant.bucket}, "
            f"transpose_out={variant.transpose_out}, has_bias={variant.has_bias}, "
            f"runtime_mask={variant.runtime_mask}, gate={variant.gate}, dtype={variant.dtype}"
        )
        return executable

    def _load_or_compile_source(
        self,
        variant: _DualGemmXxVariant,
        source_module: ModuleType,
        source: Any,
    ) -> Any:
        """Load the persistent source object or compile and save it."""
        disk_key = self._disk_cache_key(variant, source)
        self._last_cache_key = disk_key
        executable = DualGemmXxCuTe._compiled_cache.get(disk_key)
        if executable is not None:
            return executable
        executable = self.load_from_cache(disk_key)
        if executable is not None:
            logger.info(f"CuTeDSL dual_gemm x_x: loaded cached kernel for SM{self._sm_version}, key={variant}")
            DualGemmXxCuTe._compiled_cache[disk_key] = executable
            return executable

        logger.info(
            f"CuTeDSL dual_gemm x_x: compiling kernel for SM{self._sm_version}, "
            f"K={variant.K}, N={variant.N}, bucket={variant.bucket}, "
            f"transpose_out={variant.transpose_out}, has_bias={variant.has_bias}, "
            f"runtime_mask={variant.runtime_mask}, dtype={variant.dtype}, tile={source.config.tile_params}"
        )
        executable = source_module.compile_dual_gemm_x_x_source(
            self.compile,
            source,
            K=variant.K,
            transpose_out=variant.transpose_out,
            has_bias=variant.has_bias,
            is_sm90=self._kernel_is_sm90(variant.K, variant.N),
        )
        DualGemmXxCuTe._compiled_cache[disk_key] = executable
        self.save_to_cache(disk_key, executable)
        logger.info("CuTeDSL dual_gemm x_x: compilation done")
        return executable

    def _get_executable(self, variant: _DualGemmXxVariant, x: torch.Tensor) -> Any:
        """Resolve a cached source executable or direct CUBIN adapter."""
        force_cubin = self.force_cubin()
        if force_cubin:
            return self._load_cubin_executable(variant)

        source_variant = self._source_variant(variant)
        try:
            source_module, source = self._resolve_source_kernel(source_variant, x)
        except ImportError as source_error:
            return self._load_cubin_executable(variant, source_error)

        return self._load_or_compile_source(source_variant, source_module, source)

    def _can_use_fast_dispatch(self) -> bool:
        """Whether resolution hooks are unpatched so cached dispatch entries stay exact."""
        cls = type(self)
        inst_dict = self.__dict__
        return (
            load_source_module is _DEFAULT_LOAD_SOURCE_MODULE
            and cls._get_executable is _DEFAULT_GET_EXECUTABLE
            and cls._resolve_source_kernel is _DEFAULT_RESOLVE_SOURCE_KERNEL
            and cls._get_bucket_ranges is _DEFAULT_GET_BUCKET_RANGES
            and cls._uses_resident_kernel is _DEFAULT_USES_RESIDENT_KERNEL
            and cls._kernel_is_sm90 is _DEFAULT_KERNEL_IS_SM90
            and "_get_executable" not in inst_dict
            and "_resolve_source_kernel" not in inst_dict
            and "_get_bucket_ranges" not in inst_dict
        )

    def __call__(
        self,
        x: torch.Tensor,
        w0: torch.Tensor,
        w1: torch.Tensor,
        bias0: torch.Tensor | None = None,
        bias1: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        transpose_out: bool = False,
        actual_seqlen: torch.Tensor | None = None,
        gate: str = "sigmoid",
    ) -> torch.Tensor:
        """Run a gated dual GEMM with an optional left-aligned mask.

        Args:
            x: ``[..., I, K]`` activation with one or more leading dimensions.
            w0: ``[N, K]`` gate weight.
            w1: ``[N, K]`` value weight.
            bias0: Optional ``[N]`` gate bias.
            bias1: Optional ``[N]`` value bias.
            mask: Optional binary mask reduced to int32 leading lengths.
            transpose_out: Move the output ``N`` dimension to the front.
            actual_seqlen: Optional precomputed int32 leading lengths.
            gate: ``"sigmoid"`` for ``sigmoid(a0) * a1``, or ``"silu"`` for
                ``silu(a0) * a1``, which makes this a fused SwiGLU.

        Returns:
            The gated output with the same layout as the existing backend.
        """
        if not x.is_contiguous():
            x = x.contiguous()
        elif x.data_ptr() % 16 != 0:
            x = x.clone(memory_format=torch.contiguous_format)
        if not w0.is_contiguous():
            w0 = w0.contiguous()
        elif w0.data_ptr() % 16 != 0:
            w0 = w0.clone(memory_format=torch.contiguous_format)
        if not w1.is_contiguous():
            w1 = w1.contiguous()
        elif w1.data_ptr() % 16 != 0:
            w1 = w1.clone(memory_format=torch.contiguous_format)
        ndim = x.ndim
        if ndim < 2:
            raise ValueError(f"x must be at least 2-D, got shape {tuple(x.shape)}")

        if ndim == 2:
            I_dim, K = x.shape
            kernel_B = 1
            M = I_dim
            leading = None
        else:
            leading = x.shape[:-1]
            I_dim = leading[-1]
            kernel_B = math.prod(leading[:-1])
            K = x.shape[-1]
            M = kernel_B * I_dim

        N = w0.shape[0]
        device = x.device
        dtype = x.dtype

        if (bias0 is None) != (bias1 is None):
            raise ValueError("bias0 and bias1 must both be supplied or both None.")
        has_bias = bias0 is not None
        if bias0 is not None and bias1 is not None:
            if not bias0.is_contiguous():
                bias0 = bias0.contiguous()
            elif bias0.data_ptr() % 16 != 0:
                bias0 = bias0.clone(memory_format=torch.contiguous_format)
            if not bias1.is_contiguous():
                bias1 = bias1.contiguous()
            elif bias1.data_ptr() % 16 != 0:
                bias1 = bias1.clone(memory_format=torch.contiguous_format)
        runtime_mask = mask is not None or actual_seqlen is not None

        entry: _FastDispatchEntry | None = None
        can_fast = self._can_use_fast_dispatch()
        user_dir: str | None = None
        fast_key: tuple | None = None
        if can_fast:
            user_dir = os.environ.get(_TUNED_CONFIG_ENV)
            force_cubin_env = os.environ.get(FORCE_CUBIN_ENV)
            fast_key = (
                self._sm_version,
                ndim == 2,
                I_dim,
                K,
                N,
                dtype,
                transpose_out,
                has_bias,
                runtime_mask,
                gate,
                user_dir,
                force_cubin_env,
            )
            candidate = self._last_fast_entry if fast_key == self._last_fast_key else self._fast_entries.get(fast_key)
            if (
                candidate is not None
                and candidate.compiled_cache is DualGemmXxCuTe._compiled_cache
                and candidate.cache_key in candidate.compiled_cache
                and candidate.bundle is _load_kernel_configs_cached(user_dir, _CONFIGS_DIR, candidate.bundle_file)
                and (
                    candidate.source_module is None
                    or candidate.source_module.resolve_implementation is resolve_implementation
                )
            ):
                entry = candidate
                self._last_fast_key = fast_key
                self._last_fast_entry = entry

        if entry is not None:
            executable = entry.executable
            self._last_exe = executable
            is_sm90 = entry.is_sm90
            is_cubin = entry.is_cubin
            launch_source = entry.launch_source
            if not runtime_mask and entry.is_resident:
                actual_seqlen = torch.full((kernel_B,), I_dim, dtype=torch.int32, device=device)
                runtime_mask = True
        else:
            S = _compute_S(I_dim) if ndim == 2 else I_dim
            if gate == "silu" and not self._has_gate_config(K, N, gate):
                raise ValueError(f"No dual_gemm x_x silu tuning for SM{self._sm_version}, K={K}, N={N}")
            is_resident = self._uses_resident_kernel(K, N, S, transpose_out)
            if not runtime_mask and is_resident:
                # The resident kernel reads the lengths without a null check.
                actual_seqlen = torch.full((kernel_B,), I_dim, dtype=torch.int32, device=device)
                runtime_mask = True
            _dtype_str(dtype)

            bucket = self._nearest_bucket(S, K, N, transpose_out)
            variant = _DualGemmXxVariant(
                dtype=dtype,
                K=K,
                N=N,
                bucket=bucket,
                transpose_out=transpose_out,
                has_bias=has_bias,
                runtime_mask=runtime_mask,
                gate=gate,
            )

            # Resolve the selected source before consulting its tile-keyed cache:
            # an override can change the implementation without changing the variant.
            self._last_cache_key = None
            executable = self._get_executable(variant, x)
            self._last_exe = executable
            is_sm90 = self._kernel_is_sm90(K, N)
            is_cubin = isinstance(executable, CuTeDSLKernelLibraryExecutable)
            source_module = None if is_cubin else (self._last_source_module or load_source_module(__package__))
            launch_source = None if source_module is None else source_module.launch_dual_gemm_x_x_source

            if can_fast and fast_key is not None and self._last_cache_key is not None:
                bundle = _optional_config_bundle(self._sm_version, K, N)
                if bundle is not None:
                    bundle_file = os.path.basename(bundle.source_path)
                    if _load_kernel_configs_cached(user_dir, _CONFIGS_DIR, bundle_file) is bundle:
                        if len(self._fast_entries) >= _MAX_FAST_ENTRIES:
                            self._fast_entries.clear()
                        new_entry = _FastDispatchEntry(
                            executable=executable,
                            compiled_cache=DualGemmXxCuTe._compiled_cache,
                            cache_key=self._last_cache_key,
                            bundle=bundle,
                            bundle_file=bundle_file,
                            is_sm90=is_sm90,
                            is_resident=is_resident,
                            is_cubin=is_cubin,
                            source_module=source_module,
                            launch_source=launch_source,
                        )
                        self._fast_entries[fast_key] = new_entry
                        self._last_fast_key = fast_key
                        self._last_fast_entry = new_entry

        x_2d = x if ndim == 2 else x.reshape(M, K)
        if runtime_mask:
            actual_seqlen = self._get_actual_seqlen(
                actual_seqlen=actual_seqlen,
                mask=mask,
                kernel_B=kernel_B,
                I_dim=I_dim,
                device=device,
            )
        else:
            actual_seqlen = None

        if transpose_out:
            m_padded = (M + 7) // 8 * 8
            output_storage = torch.empty((N, m_padded), dtype=dtype, device=device)
            output = output_storage[:, :M].T
        else:
            output = torch.empty((M, N), dtype=dtype, device=device)
            output_storage = output

        if not is_cubin:
            if launch_source is None:
                launch_source = load_source_module(__package__).launch_dual_gemm_x_x_source
            launch_source(
                executable,
                x=x_2d,
                w0=w0,
                w1=w1,
                bias0=bias0,
                bias1=bias1,
                actual_seqlen=actual_seqlen,
                output=output,
                i_dim=I_dim,
                is_sm90=is_sm90,
            )
        elif is_sm90:
            executable(
                x_2d,
                x_2d,
                w0,
                w1,
                bias0,
                bias1,
                actual_seqlen,
                None,
                output,
                I_dim,
            )
        else:
            executable(
                x_2d,
                w0,
                w1,
                bias0,
                bias1,
                actual_seqlen,
                output,
                I_dim,
            )

        if transpose_out:
            result = output_storage[:, :M]
            if ndim == 2:
                return result
            return result.view(N, *leading)
        if ndim == 2:
            return output
        return output.view(*leading, N)

    def _get_bucket_ranges(self, K: int, N: int, transpose_out: bool) -> list[tuple[int, str]] | None:
        """Return cached sorted anchors for a shape and output layout."""
        cache_key = (K, N, bool(transpose_out))
        if cache_key not in self._bucket_ranges:
            self._bucket_ranges[cache_key] = _get_bucket_ranges(
                self._sm_version,
                K,
                N,
                transpose_out,
            )
        return self._bucket_ranges[cache_key]

    def _nearest_bucket(self, S: int, K: int, N: int, transpose_out: bool) -> int:
        """Return the anchor nearest ``S``, preferring the lower anchor on ties."""
        shape_key = (K, N, bool(transpose_out))
        last = self._last_buckets.get(shape_key)
        if last is not None and last[0] == S:
            return last[1]
        ranges = self._get_bucket_ranges(K, N, transpose_out)
        bucket = min(ranges, key=lambda candidate: (abs(candidate[0] - S), candidate[0]))[0] if ranges else S
        self._last_buckets[shape_key] = (S, bucket)
        return bucket

    def _nearest_anchor_key(self, S: int, K: int, N: int, transpose_out: bool) -> str:
        """Return the nearest JSON key, preferring the lower anchor on ties."""
        ranges = self._get_bucket_ranges(K, N, transpose_out)
        if not ranges:
            return f"S~{S}"
        return min(ranges, key=lambda candidate: (abs(candidate[0] - S), candidate[0]))[1]

    @staticmethod
    def _get_actual_seqlen(
        actual_seqlen: torch.Tensor | None,
        mask: torch.Tensor | None,
        kernel_B: int,
        I_dim: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Normalize a mask or explicit length tensor to contiguous int32."""
        if actual_seqlen is not None:
            if actual_seqlen.device != device:
                actual_seqlen = actual_seqlen.to(device)
            if actual_seqlen.dtype != torch.int32:
                actual_seqlen = actual_seqlen.to(torch.int32)
            if actual_seqlen.numel() != kernel_B:
                raise ValueError(
                    f"actual_seqlen must have {kernel_B} elements (kernel batch count), "
                    f"got shape {tuple(actual_seqlen.shape)}"
                )
            if actual_seqlen.ndim != 1 or not actual_seqlen.is_contiguous():
                actual_seqlen = actual_seqlen.reshape(kernel_B).contiguous()
            if actual_seqlen.data_ptr() % 16 != 0:
                actual_seqlen = actual_seqlen.clone(memory_format=torch.contiguous_format)
            return actual_seqlen
        if mask is not None:
            return (mask > 0).sum(-1).reshape(kernel_B).to(dtype=torch.int32, device=device)
        return torch.full((kernel_B,), I_dim, dtype=torch.int32, device=device)


_DEFAULT_LOAD_SOURCE_MODULE = load_source_module
_DEFAULT_GET_EXECUTABLE = DualGemmXxCuTe._get_executable
_DEFAULT_RESOLVE_SOURCE_KERNEL = DualGemmXxCuTe._resolve_source_kernel
_DEFAULT_GET_BUCKET_RANGES = DualGemmXxCuTe._get_bucket_ranges
_DEFAULT_USES_RESIDENT_KERNEL = DualGemmXxCuTe._uses_resident_kernel
_DEFAULT_KERNEL_IS_SM90 = DualGemmXxCuTe._kernel_is_sm90
