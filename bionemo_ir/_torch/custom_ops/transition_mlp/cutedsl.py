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
"""Source-or-CUBIN interface for the fused transition MLP."""

from __future__ import annotations

import contextlib
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Protocol

import torch

from bionemo_ir._torch.utils.kernel import (
    CuTeDSLKernelLibraryError,
    CuTeDSLKernelLibraryExecutable,
    cute_numeric,
    launch_compiled_kernel,
    load_source_module,
    populate_compiled_cache_from_library,
)
from bionemo_ir.dsl_kernels.cute_cache import FORCE_CUBIN_ENV, CuteKernelCache
from bionemo_ir.logger import logger

from ._config import (
    TransitionMlpVariant,
    buckets,
    get_tile_params,
    image_variant,
    min_seqlen,
    nearest_bucket,
    pseudo_seqlen,
    shipped_variants,
    w1_rows,
)
from ._config import kernel_abi as tile_kernel_abi
from ._cubin import TransitionMlpCubinExecutable, TransitionMlpCubinMissing

__all__ = ["TransitionMlpCuTe", "TransitionMlpExecutable", "TransitionMlpOp"]


class TransitionMlpExecutable(Protocol):
    """Uniform eight-operand callable for source-compiled and CUBIN transition MLP kernels."""

    def __call__(
        self,
        x: torch.Tensor,
        w1: torch.Tensor,
        b1: torch.Tensor | None,
        w2: torch.Tensor,
        b2: torch.Tensor | None,
        residual: torch.Tensor | None,
        mask: torch.Tensor | None,
        out: torch.Tensor,
        /,
    ) -> Any: ...


_DTYPES = (torch.bfloat16,)
# TMA and cp.async move these operands in 16-byte vectors, so base addresses and row strides need 16 bytes.
_ROW_ALIGNMENT_BYTES = 16
# The SM100 kernel stores each output row in 32-byte vectors.
_OUT_ALIGNMENT_BYTES = {"sm100": 32}
# SMs whose CUBINs shipped after earlier kernel libraries: under CUTEDSL_FORCE_CUBIN a library without
# them keeps the caller's path rather than failing.
_LAYER_FALLBACK_SMS = frozenset({100, 103, 107, 120})
# Dynamic shared memory one block may opt into, per SM, for a backend whose SM is not the current GPU's: SM120's
# 99 KiB (``sm120_helpers.SM120_MAX_SMEM_BYTES``). The current GPU's own limit is asked of the device.
_SMEM_PER_BLOCK_BYTES = {120: 101376}


def _rows_aligned(tensor: torch.Tensor, alignment: int = _ROW_ALIGNMENT_BYTES) -> bool:
    """Whether ``tensor``'s rows are contiguous and its base and row stride are ``alignment``-byte aligned."""
    row_bytes = tensor.stride(0) * tensor.element_size()
    return tensor.stride(-1) == 1 and tensor.data_ptr() % alignment == 0 and row_bytes % alignment == 0


def _device_index(device: torch.device | int | None) -> int:
    """Resolve ``device`` to an integer CUDA device index, defaulting to the current device."""
    if device is None:
        return torch.cuda.current_device()
    if isinstance(device, int):
        return device
    return torch.cuda.current_device() if device.index is None else device.index


class TransitionMlpCuTe(CuteKernelCache):
    """Cached backend for ``[residual +] mask * (act(x @ w1.T + b1) @ w2.T + b2)``.

    Each call runs the tile its variant's configs tune for the bucket nearest the call's pseudo
    sequence length, ``round(sqrt(rows))``.

    Args:
        sm_version: The SM whose configs and kernel to use; defaults to this GPU's. An SM90 GPU can
            also run the SM80 kernel.
    """

    _compiled_cache: dict[tuple, Any] = {}

    def __init__(self, sm_version: int | None = None) -> None:
        if sm_version is None:
            major, minor = torch.cuda.get_device_capability()
            sm_version = major * 10 + minor
        self._sm_version = sm_version
        self._variants = shipped_variants(sm_version)
        # Per variant and row count: the call's plan (:meth:`_plan`).
        self._plans: dict[tuple[TransitionMlpVariant, int], tuple[int, bool, int]] = {}
        # Per variant and bucket: whether its entry's kernel fits this SM's shared memory (:meth:`_fits`).
        self._fit: dict[tuple[TransitionMlpVariant, int], bool] = {}
        # Per variant and bucket: resolved kernel ABI and any configured SM120 num_sms override.
        self._bucket_abi: dict[tuple[TransitionMlpVariant, int], tuple[str | None, int]] = {}
        # Per CUDA device index: cached multi_processor_count for SM120 source cache keys.
        self._device_sm_counts: dict[int, int] = {}
        self._unavailable: set[tuple] = set()

    def _plan(self, variant: TransitionMlpVariant, rows: int) -> tuple[int, bool, int]:
        """``(bucket, served, alignment)`` for a call of ``variant`` over ``rows`` flattened rows: the bucket nearest
        its pseudo sequence length, whether that bucket's entry serves the call (its ``min_seqlen``, and its kernel
        fits the SM's shared memory: :meth:`_fits`), and the byte alignment the entry's kernel needs of the output
        rows."""
        key = (variant, rows)
        plan = self._plans.get(key)
        if plan is None:
            seqlen = pseudo_seqlen(rows)
            bucket = nearest_bucket(buckets(self._sm_version, variant), seqlen)
            served = not rows or (
                seqlen >= min_seqlen(self._sm_version, variant, bucket) and self._fits(variant, bucket)
            )
            alignment = _OUT_ALIGNMENT_BYTES.get(
                tile_kernel_abi(self._sm_version, variant, bucket), _ROW_ALIGNMENT_BYTES
            )
            plan = self._plans[key] = (bucket, served, alignment)
        return plan

    def _smem_per_block(self) -> int | None:
        """Dynamic shared memory one block may opt into on this backend's SM: the current GPU's when it is that SM,
        else :data:`_SMEM_PER_BLOCK_BYTES`, ``None`` when neither knows."""
        if torch.cuda.is_available():
            device = torch.cuda.current_device()
            major, minor = torch.cuda.get_device_capability(device)
            if major * 10 + minor == self._sm_version:
                return int(torch.cuda.get_device_properties(device).shared_memory_per_block_optin)
        return _SMEM_PER_BLOCK_BYTES.get(self._sm_version)

    def _fits(self, variant: TransitionMlpVariant, bucket: int) -> bool:
        """Whether ``variant``'s entry at ``bucket`` asks for no more dynamic shared memory than a block may have.

        An entry that does not fit or is invalid for its kernel declines its calls, which keep the caller's path,
        rather than fail to compile or launch. Only a source build can size an entry (``_source.dynamic_smem_bytes``),
        and only for kernel ABIs sized from the tile alone; a packaged CUBIN was checked against its SM when it was
        built. An entry whose kernel source cannot be imported does not fit either.
        """
        key = (variant, bucket)
        fits = self._fit.get(key)
        if fits is None:
            fits = True
            tile_params = get_tile_params(self._sm_version, variant, bucket)
            kernel_abi = tile_kernel_abi(self._sm_version, variant, bucket)
            try:
                source = load_source_module(__package__)
            except ImportError:
                source = None
            if source is not None and tile_params is not None and kernel_abi is not None:
                try:
                    needed = source.dynamic_smem_bytes(variant, tile_params, kernel_abi)
                except (ImportError, ValueError) as error:
                    # The entry's kernel source cannot load or rejects this config: decline its calls.
                    fits, needed = False, None
                    logger.warning(
                        f"CuTeDSL transition MLP: the SM{self._sm_version} {kernel_abi} kernel for {variant} at "
                        f"bucket {bucket} cannot run ({error}); its calls keep the unfused path"
                    )
                capacity = None if needed is None else self._smem_per_block()
                if capacity is not None and needed > capacity:
                    fits = False
                    logger.warning(
                        f"CuTeDSL transition MLP: the SM{self._sm_version} {kernel_abi} entry for {variant} at bucket "
                        f"{bucket} ({tile_params}) needs {needed} B of shared memory per block, more than the "
                        f"{capacity} B it may have; its calls keep the unfused path"
                    )
            self._fit[key] = fits
        return fits

    def _key(self, dtype: torch.dtype, variant: TransitionMlpVariant, bucket: int) -> tuple:
        """The device-independent in-process cache key of ``variant``'s CUBIN executable at ``bucket``."""
        return (self._sm_version, dtype, *variant, bucket)

    def _abi_and_configured_sms(self, variant: TransitionMlpVariant, bucket: int) -> tuple[str | None, int]:
        """Cached ``(kernel_abi, configured_num_sms)`` for ``(variant, bucket)``."""
        key = (variant, bucket)
        cached = self._bucket_abi.get(key)
        if cached is None:
            kernel_abi = tile_kernel_abi(self._sm_version, variant, bucket)
            configured = 0
            if kernel_abi == "sm120":
                tile_params = get_tile_params(self._sm_version, variant, bucket)
                if tile_params is not None:
                    configured = int(tile_params.get("num_sms", 0))
            cached = self._bucket_abi[key] = (kernel_abi, configured)
        return cached

    def _effective_sm_count(self, device: torch.device | int | None, configured: int = 0) -> int:
        """SM count baked into an SM120 source executable's persistent grid for ``device``."""
        if configured > 0:
            return configured
        if not torch.cuda.is_available():
            return 0
        index = _device_index(device)
        count = self._device_sm_counts.get(index)
        if count is None:
            count = self._device_sm_counts[index] = int(torch.cuda.get_device_properties(index).multi_processor_count)
        return count

    def _source_key(
        self,
        dtype: torch.dtype,
        variant: TransitionMlpVariant,
        bucket: int,
        *,
        device: torch.device | int | None = None,
    ) -> tuple:
        """The in-process cache key of ``variant``'s adapted source executable at ``bucket``."""
        base = self._key(dtype, variant, bucket)
        kernel_abi, configured = self._abi_and_configured_sms(variant, bucket)
        if kernel_abi == "sm120":
            return (*base, self._effective_sm_count(device, configured))
        return base

    def _lookup_cached(
        self,
        dtype: torch.dtype,
        variant: TransitionMlpVariant,
        bucket: int,
        force_cubin: bool,
        *,
        device: torch.device | int | None = None,
    ) -> TransitionMlpExecutable | None:
        """Return a cached executable for ``(dtype, variant, bucket)`` on ``device``, or ``None``."""
        cubin_key = self._key(dtype, variant, bucket)
        if force_cubin:
            executable = TransitionMlpCuTe._compiled_cache.get(cubin_key)
            return executable if isinstance(executable, CuTeDSLKernelLibraryExecutable) else None
        source_key = self._source_key(dtype, variant, bucket, device=device)
        executable = TransitionMlpCuTe._compiled_cache.get(source_key)
        if executable is not None:
            return executable
        if source_key != cubin_key:
            cubin = TransitionMlpCuTe._compiled_cache.get(cubin_key)
            if isinstance(cubin, CuTeDSLKernelLibraryExecutable):
                return cubin
        return None

    def ships(self, dtype: torch.dtype, variant: TransitionMlpVariant) -> bool:
        """Whether this build can run the variant, from source or from a packaged CUBIN.

        A source-free build, or ``CUTEDSL_FORCE_CUBIN``, needs the packaged image. Without one the
        caller keeps its own path rather than failing on a family that has not shipped.
        """
        if not self.force_cubin():
            try:
                load_source_module(__package__)
            except ImportError:
                pass
            else:
                return True
        anchors = buckets(self._sm_version, variant)
        if not anchors:
            return False
        key = self._key(dtype, variant, anchors[0])
        cached = TransitionMlpCuTe._compiled_cache.get(key)
        if cached is not None and not isinstance(cached, CuTeDSLKernelLibraryExecutable):
            # Compiled from source earlier in this process: not a packaged image, so it proves nothing here.
            TransitionMlpCuTe._compiled_cache.pop(key)
        try:
            self._load_cubin_executable(key, dtype, variant, anchors[0])
        except (CuTeDSLKernelLibraryError, RuntimeError):
            return False
        return True

    def _load_cubin_executable(
        self,
        key: tuple,
        dtype: torch.dtype,
        variant: TransitionMlpVariant,
        bucket: int,
        source_error: Exception | None = None,
    ) -> TransitionMlpCubinExecutable:
        try:
            executable = populate_compiled_cache_from_library(
                TransitionMlpCuTe._compiled_cache,
                key,
                "transition_mlp",
                lambda library, launcher: TransitionMlpCubinExecutable(
                    library, launcher, self._sm_version, dtype, variant, bucket
                ),
            )
        except CuTeDSLKernelLibraryError as library_error:
            missing = isinstance(library_error, TransitionMlpCubinMissing)
            if self.force_cubin() and not (missing and self._sm_version in _LAYER_FALLBACK_SMS):
                raise RuntimeError(
                    f"{FORCE_CUBIN_ENV}=1 forces the transition MLP CUBIN path, but no CUBIN is "
                    f"available for SM{self._sm_version}, dtype={dtype}, {variant}, bucket={bucket}"
                ) from library_error
            raise library_error from source_error
        logger.info(
            f"CuTeDSL transition MLP: using CUBIN kernel for SM{self._sm_version}, dtype={dtype}, {variant}, "
            f"bucket={bucket}"
        )
        return executable

    def _get_or_compile(
        self,
        dtype: torch.dtype,
        variant: TransitionMlpVariant,
        bucket: int,
        force_cubin: bool | None = None,
        *,
        capturing: bool = False,
        device: torch.device | int | None = None,
    ) -> TransitionMlpExecutable | None:
        """The executable for ``variant`` at ``bucket``; ``force_cubin`` is :meth:`force_cubin` read by the caller.

        With ``capturing``, a stream capture is open: an executable this process already built for the same
        compile (``disk_key``: another bucket with the same tile, or the other mask state of a run-time-mask kernel)
        is reused, and one it would build from source (a compile, or a disk-cache load of a compiled object) is not
        built, and this returns ``None``. A packaged CUBIN still loads, as it does outside a capture.
        """
        cubin_key = self._key(dtype, variant, bucket)
        if force_cubin is None:
            force_cubin = self.force_cubin()
        executable = self._lookup_cached(dtype, variant, bucket, force_cubin, device=device)
        if executable is not None:
            return executable
        if force_cubin:
            TransitionMlpCuTe._compiled_cache.pop(cubin_key, None)
            return self._load_cubin_executable(cubin_key, dtype, variant, bucket)
        try:
            source = load_source_module(__package__)
        except ImportError as source_error:
            return self._load_cubin_executable(cubin_key, dtype, variant, bucket, source_error)

        tile_params = get_tile_params(self._sm_version, variant, bucket)
        if tile_params is None:
            if capturing:
                return None
            raise ValueError(f"transition MLP has no SM{self._sm_version} config for {variant} at bucket {bucket}")
        kernel_abi = tile_kernel_abi(self._sm_version, variant, bucket)
        # Buckets that share a tile share its compile, and so do variants sharing a run-time-operand kernel.
        compiled = image_variant(variant, kernel_abi)
        tile = tuple(sorted(tile_params.items()))
        if kernel_abi == "sm120":
            configured_sms = int(tile_params.get("num_sms", 0))
            num_sms = self._effective_sm_count(device, configured_sms)
            source_key = (*cubin_key, num_sms)
            disk_key = ("transition_mlp_cute_v6", self._sm_version, dtype, *compiled, kernel_abi, tile, num_sms)
            compile_tile = {**tile_params, "num_sms": num_sms} if (num_sms > 0 and configured_sms <= 0) else tile_params
        else:
            source_key = cubin_key
            disk_key = ("transition_mlp_cute_v5", self._sm_version, dtype, *compiled, kernel_abi, tile)
            compile_tile = tile_params
        executable = TransitionMlpCuTe._compiled_cache.get(disk_key)
        if capturing:
            # Only an executable this process already holds; the disk cache and a compile wait for an eager call.
            if executable is None:
                return None
            executable = TransitionMlpCuTe._compiled_cache[source_key] = source.call_adapter(executable, kernel_abi)
            return executable
        if executable is None:
            executable = self.load_from_cache(disk_key)
        if executable is None:
            logger.info(
                f"CuTeDSL transition MLP: compiling kernel for SM{self._sm_version}, {compiled}, {compile_tile}"
            )
            executable = source.compile_transition_mlp_source(
                self.compile, cute_numeric(dtype), compiled, compile_tile, kernel_abi
            )
            self.save_to_cache(disk_key, executable)
        TransitionMlpCuTe._compiled_cache[disk_key] = executable
        executable = TransitionMlpCuTe._compiled_cache[source_key] = source.call_adapter(executable, kernel_abi)
        return executable

    def _build(
        self,
        dtype: torch.dtype,
        variant: TransitionMlpVariant,
        bucket: int,
        force_cubin: bool,
        capturing: bool,
        *,
        device: torch.device | int | None = None,
    ) -> TransitionMlpExecutable | None:
        """:meth:`_get_or_compile`, or ``None`` when the call keeps the caller's path: the library lacks the kernel,
        or a capture is open and the kernel would be built from source."""
        try:
            executable = self._get_or_compile(dtype, variant, bucket, force_cubin, capturing=capturing, device=device)
        except CuTeDSLKernelLibraryError as error:
            logger.warning(
                f"CuTeDSL transition MLP unavailable for {variant} at bucket {bucket}; using the unfused path: {error}"
            )
            # Keyed on the switch too: a kernel the library lacks under it still compiles once it is cleared.
            self._unavailable.add((force_cubin, dtype, *variant, bucket))
            return None
        if executable is None:
            # Not marked unavailable: the next call outside a capture compiles it.
            logger.warning_once(
                f"CuTeDSL transition MLP: the SM{self._sm_version} kernel for {variant} at bucket {bucket} is not "
                "built yet and a CUDA graph is capturing, so this capture records the unfused path. Build it "
                "before capturing with TransitionMlpOp.prepare(rows) or one eager call.",
                key=("transition_mlp_capture_miss", self._sm_version, dtype, *variant, bucket),
            )
        return executable

    def prepare(self, variant: TransitionMlpVariant, rows: Iterable[int], dtype: torch.dtype = torch.bfloat16) -> None:
        """Build now, not at a first call, the executable each call of ``variant`` over ``rows`` flattened rows selects.

        A call takes the tile of the bucket nearest its pseudo sequence length, so preparing every row count a
        model runs leaves nothing to compile in its first forward, or in a CUDA-graph capture of it, which builds
        nothing from source and keeps the unfused path instead. Preparation uses the current CUDA device, so
        select the intended device before warming or capturing a multi-GPU model. Does nothing without CUDA, for
        a variant or dtype this backend does not ship, or for row counts the kernel does not serve.

        Args:
            variant: Shipped transition MLP variant (activation, bias/mask/residual flags, width, hidden) to warm.
            rows: Flattened row counts (``x.numel() // C``) whose nearest-bucket executables should be prepared.
            dtype: Activation and weight dtype to prepare; currently only ``torch.bfloat16`` is supported.
        """
        if not torch.cuda.is_available() or variant not in self._variants or dtype not in _DTYPES:
            return
        force_cubin = self.force_cubin()
        capturing = torch.cuda.is_current_stream_capturing()
        for count in rows:
            bucket, served, _ = self._plan(variant, count)
            if count and served and (force_cubin, dtype, *variant, bucket) not in self._unavailable:
                self._build(dtype, variant, bucket, force_cubin, capturing)

    def accepts(
        self,
        variant: TransitionMlpVariant,
        like: torch.Tensor,
        mask: torch.Tensor | None,
        w1: torch.Tensor,
        b1: torch.Tensor | None,
        w2: torch.Tensor,
        b2: torch.Tensor | None,
    ) -> bool:
        """Whether a call with these operands can run, checked before the caller computes ``x``.

        ``like`` is the residual, or for a variant without one any tensor shaped like ``x``.
        """
        width, hidden = variant.width, variant.hidden
        dtype = like.dtype
        biases = (b1, b2)
        if (
            variant not in self._variants
            or not like.is_cuda
            or dtype not in _DTYPES
            or like.shape[-1] != width
            or w1.shape != (w1_rows(variant), width)
            or w2.shape != (width, hidden)
            or any((bias is not None) != variant.has_bias for bias in biases)
            or (mask is not None) != variant.has_mask
        ):
            return False
        rows = like.numel() // width
        bucket, served, _ = self._plan(variant, rows)
        if not served:
            return False
        # A kernel the library lacks declines before the caller computes x; keyed on the switch, as in run.
        if rows and self._unavailable and (self.force_cubin(), dtype, *variant, bucket) in self._unavailable:
            return False
        present = [t for t in (w1, w2, *biases) if t is not None]
        if any(t.dtype != dtype or t.device != like.device or not t.is_contiguous() for t in present):
            return False
        if variant.has_bias and (b1.shape != (w1.shape[0],) or b2.shape != (width,)):
            return False
        # ``run`` casts the mask's dtype but not its device.
        if variant.has_mask and (mask.device != like.device or mask.numel() * width != like.numel()):
            return False
        read = [w1, w2]
        if variant.has_residual:
            read.append(like.reshape(like.numel() // width, width))
        return all(_rows_aligned(t) for t in read)

    def run(
        self,
        variant: TransitionMlpVariant,
        x: torch.Tensor,
        w1: torch.Tensor,
        b1: torch.Tensor | None,
        w2: torch.Tensor,
        b2: torch.Tensor | None,
        residual: torch.Tensor | None,
        mask: torch.Tensor | None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Run ``variant``, or return ``None`` when this call needs the caller's own path."""
        width = variant.width
        like = residual if variant.has_residual else x
        if (
            (residual is not None) != variant.has_residual
            or x.shape != like.shape
            or x.dtype != like.dtype
            or x.device != like.device
            or not self.accepts(variant, like, mask, w1, b1, w2, b2)
        ):
            return None
        dtype = like.dtype
        rows = like.numel() // width
        x_rows = x.reshape(rows, width)
        residual_rows = None if residual is None else residual.reshape(rows, width)
        if out is None:
            out = torch.empty_like(like, memory_format=torch.contiguous_format)
        elif out.shape != like.shape or out.dtype != dtype or out.device != like.device:
            return None
        out_rows = out.view(rows, width) if out.is_contiguous() else None
        if rows == 0:
            return out if out_rows is not None else None
        bucket, _, out_alignment = self._plan(variant, rows)
        if out_rows is None or not _rows_aligned(x_rows) or not _rows_aligned(out_rows, out_alignment):
            return None
        force_cubin = self.force_cubin()
        executable = self._lookup_cached(dtype, variant, bucket, force_cubin, device=like.device)
        if executable is None:
            # Only a call whose executable is not built yet asks: nothing builds from source inside a CUDA-graph
            # capture, where the call records the caller's path instead. Query capture state on the operand's device.
            on_build_device = like.get_device() == torch.cuda.current_device()
            with contextlib.nullcontext() if on_build_device else torch.cuda.device(like.device):
                capturing = torch.cuda.is_current_stream_capturing()
                executable = self._build(dtype, variant, bucket, force_cubin, capturing, device=like.device)
            if executable is None:
                return None
        mask_rows = None if mask is None else mask.reshape(rows).to(dtype=dtype).contiguous()
        # A source-backed launch takes its stream from the current device, not the operands'. Switch
        # only when they differ: an unconditional guard costs several microseconds a call.
        on_device = like.get_device() == torch.cuda.current_device()
        with contextlib.nullcontext() if on_device else torch.cuda.device(like.device):
            launch_compiled_kernel(executable, x_rows, w1, b1, w2, b2, residual_rows, mask_rows, out_rows)
        return out


@dataclass(frozen=True)
class TransitionMlpOp:
    """The fused op bound to one variant; see :func:`get_transition_mlp_op`."""

    backend: TransitionMlpCuTe
    variant: TransitionMlpVariant

    def accepts(
        self,
        like: torch.Tensor,
        mask: torch.Tensor | None,
        w1: torch.Tensor,
        b1: torch.Tensor | None,
        w2: torch.Tensor,
        b2: torch.Tensor | None,
    ) -> bool:
        """Whether a call with these operands can run, checked before the caller computes ``x``.

        ``like`` is the residual, or for a variant without one any tensor shaped like ``x``.
        """
        return self.backend.accepts(self.variant, like, mask, w1, b1, w2, b2)

    def prepare(self, *rows: int) -> None:
        """Build the kernels that calls over ``rows`` flattened rows (``x.numel() // C``) select, before a first call.

        Run it, or one eager call per row count, before capturing a CUDA graph: a capture builds nothing from
        source, so a call whose kernel is not built yet records the caller's unfused path. Preparation uses
        the current CUDA device, so select the intended device before warming or capturing a multi-GPU model.

        Args:
            *rows: Flattened row counts (``x.numel() // C``) whose nearest-bucket executables should be prepared.
        """
        self.backend.prepare(self.variant, rows)

    def __call__(
        self,
        x: torch.Tensor,
        w1: torch.Tensor,
        b1: torch.Tensor | None,
        w2: torch.Tensor,
        b2: torch.Tensor | None,
        residual: torch.Tensor | None,
        mask: torch.Tensor | None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """``[residual +] mask * (act(x @ w1.T + b1) @ w2.T + b2)``, or ``None`` if this call can't run.

        Args:
            x: Normalized input with shape ``[..., C]``.
            w1: ``[H, C]``, or ``[2H, C]`` holding value rows then gate rows for ``"silu_gate"``, or
                ``[3H, C]`` holding value, gate and second-value rows for ``"silu_gate_3way"``.
            b1: One bias per ``w1`` row, present exactly when the variant has biases.
            w2: Second weight with shape ``[C, H]``.
            b2: ``[C]`` bias, present exactly when the variant has biases.
            residual: Residual with the shape of ``x``, present exactly when the variant adds one.
            mask: Row mask whose elements match ``x``'s leading dimensions, present exactly when
                the variant is masked.
            out: Output buffer shaped like ``x``; it may be ``residual`` itself.
        """
        return self.backend.run(self.variant, x, w1, b1, w2, b2, residual, mask, out)
