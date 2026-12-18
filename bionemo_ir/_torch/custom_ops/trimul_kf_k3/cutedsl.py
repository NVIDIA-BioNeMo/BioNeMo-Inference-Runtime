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
"""Source-or-CUBIN interface for the TriMul KF K3 on SM90, SM100/SM103/SM107 and SM120."""

from __future__ import annotations

import contextlib
from types import ModuleType
from typing import Any

import torch

from bionemo_ir._torch.utils.kernel import (
    CuTeDSLKernelLibraryError,
    CuTeDSLKernelLibraryExecutable,
    CuTeDSLKernelVariantUnavailable,
    launch_compiled_kernel,
    load_source_module,
    populate_compiled_cache_from_library,
)
from bionemo_ir.dsl_kernels.cute_cache import FORCE_CUBIN_ENV, CuteKernelCache
from bionemo_ir.logger import logger

from ..trimul_kf_k1.cutedsl import MAX_LAUNCH_ROWS, batch_chunks, flat_batch
from ._config import E4M3_VARIANTS, KERNEL_ABIS, PITCHED_VARIANTS, TrimulKFK3Selection, anchors, select, w_dtypes
from ._cubin import TrimulKFK3CubinExecutable, TrimulKFK3Sm100CubinExecutable, TrimulKFK3Sm120CubinExecutable

__all__ = ["TrimulKFK3CuTe"]

#: Kernel ABIs the packaged CUBIN library carries; the others run from source only.
CUBIN_ABIS = frozenset({"sm90", "sm100", "sm120"})
#: Disk-cache tag per kernel ABI. The compiled kernel's instantiation lives in ``_source``, outside the
#: cache's source fingerprint, so a change there bumps the tag.
_DISK_CACHE_TAGS = {
    "sm90": "trimul_kf_k3_cute_v3",
    "sm100": "trimul_kf_k3_cute_sm100_v1",
    "sm120": "trimul_kf_k3_cute_sm120_v3",
}


def one_launch_chunks(B: int, N: int) -> tuple[tuple[int, int], ...]:
    """Batch ranges of a variant whose row tiles may straddle batch items: only int32 row coordinates split."""
    batch_chunks(1, N)  # rejects planes past int32 coordinates
    max_batch = MAX_LAUNCH_ROWS // (N * N)
    chunks = -(-B // max_batch)
    step = -(-B // chunks)
    return tuple((b, min(B, b + step)) for b in range(0, B, step))


class TrimulKFK3CuTe(CuteKernelCache):
    """Cached backend for K3: output LayerNorm, projection and gate, with the optional fused residual.

    Each call runs the variant its ``(C, D)`` configs tune for the anchor nearest the token count, from
    source or the packaged CUBINs.

    Args:
        sm_version: The SM whose configs and kernels to use; defaults to this GPU's.
    """

    _compiled_cache: dict[tuple, Any] = {}

    def __init__(self, sm_version: int | None = None) -> None:
        if sm_version is None:
            major, minor = torch.cuda.get_device_capability()
            sm_version = major * 10 + minor
        self._sm_version = sm_version

    def select(self, C: int, D: int, n: int, *, allow_e4m3: bool = False) -> TrimulKFK3Selection | None:
        """The anchor and K3 variant a call over ``n`` tokens runs, or ``None`` when ``(C, D)`` does not ship.

        Args:
            C: Pair channel width.
            D: TriMul hidden width.
            n: Sequence token count.
            allow_e4m3: Permit selecting an E4M3 weight variant where configured for ``(C, D)``.
        """
        return select(self._sm_version, C, D, n, allow_e4m3=allow_e4m3)

    def offers_e4m3(self, C: int, D: int) -> bool:
        """Whether any shipped anchor for ``(C, D)`` on this SM declares E4M3 weights.

        Args:
            C: Pair channel width.
            D: TriMul hidden width.
        """
        dtypes = w_dtypes(self._sm_version, C, D)
        return bool(dtypes and "e4m3" in dtypes.values())

    def supports_e4m3(self, C: int, D: int, kernel_variant: str, residual: bool) -> bool:
        """Whether this build can run ``kernel_variant`` with dynamic-scale E4M3 weights.

        Args:
            C: Pair channel width.
            D: TriMul hidden width.
            kernel_variant: K3 variant name (e.g. ``"K3_S1"``).
            residual: Whether the fused residual-add variant is queried.
        """
        if kernel_variant not in E4M3_VARIANTS or KERNEL_ABIS.get(self._sm_version) != "sm120":
            return False
        if not self.force_cubin():
            try:
                load_source_module(__package__)
            except ImportError:
                pass
            else:
                return True
        key = self._key(C, D, kernel_variant, residual, w_dtype="e4m3")
        try:
            self._load_cubin_executable(key, C, D, kernel_variant, residual, w_dtype="e4m3")
        except (CuTeDSLKernelLibraryError, RuntimeError):
            return False
        return True

    def ships(self, C: int, D: int, residual: bool) -> bool:
        """Whether this build can run ``(C, D)`` with or without the residual, from source or packaged CUBINs."""
        entries = anchors(self._sm_version, C, D)
        if not entries:
            return False
        if not self.force_cubin():
            try:
                load_source_module(__package__)
            except ImportError:
                pass
            else:
                return True
        if KERNEL_ABIS[self._sm_version] not in CUBIN_ABIS:
            return False
        try:
            for kernel_variant in sorted(set(entries.values())):
                self._load_cubin_executable(self._key(C, D, kernel_variant, residual), C, D, kernel_variant, residual)
        except (CuTeDSLKernelLibraryError, RuntimeError):
            return False
        return True

    def _key(
        self, C: int, D: int, kernel_variant: str, residual: bool, pitched: bool = False, w_dtype: str = "bf16"
    ) -> tuple:
        # Two devices can have the same SM generation but different persistent grids and CUDA contexts.
        # A registry-only query on a CPU host must not initialize CUDA.
        device = torch.cuda.current_device() if torch.cuda.is_initialized() else None
        key = (self._sm_version, C, D, kernel_variant, residual, device)
        if pitched:
            key = (*key, "pitched")
        return (*key, w_dtype) if w_dtype != "bf16" else key

    def _load_cubin_executable(
        self,
        key: tuple,
        C: int,
        D: int,
        kernel_variant: str,
        residual: bool,
        source_error: Exception | None = None,
        pitched: bool = False,
        w_dtype: str = "bf16",
    ) -> Any:
        kernel_abi = KERNEL_ABIS[self._sm_version]
        if kernel_abi not in CUBIN_ABIS:
            if self.force_cubin():
                raise RuntimeError(
                    f"{FORCE_CUBIN_ENV}=1 forces the trimul KF K3 CUBIN path, but SM{self._sm_version} runs it from "
                    "source only"
                ) from source_error
            raise RuntimeError(
                f"trimul KF K3 runs from source only on SM{self._sm_version}, and this build has no kernel sources"
            ) from source_error
        product = "pitched" if pitched else "dense"
        e4m3 = w_dtype == "e4m3"
        cached = self._compiled_cache.get(key)
        if isinstance(cached, CuTeDSLKernelLibraryExecutable):
            return cached
        # An older backend may have stored a source executable under the CUBIN key.
        self._compiled_cache.pop(key, None)

        def make(library: ModuleType, launcher: Any) -> CuTeDSLKernelLibraryExecutable:
            if kernel_abi == "sm90":
                if e4m3:
                    raise CuTeDSLKernelVariantUnavailable(f"trimul KF K3 {kernel_variant} does not support E4M3")
                return TrimulKFK3CubinExecutable(
                    library, launcher, self._sm_version, C, D, kernel_variant, residual, pitched
                )
            if pitched:
                raise CuTeDSLKernelVariantUnavailable(f"trimul KF K3 {kernel_variant} reads a dense product only")
            cls = TrimulKFK3Sm120CubinExecutable if kernel_abi == "sm120" else TrimulKFK3Sm100CubinExecutable
            return cls(library, launcher, self._sm_version, C, D, kernel_variant, residual, e4m3=e4m3)

        try:
            executable = populate_compiled_cache_from_library(TrimulKFK3CuTe._compiled_cache, key, "trimul_kf_k3", make)
        except CuTeDSLKernelLibraryError as library_error:
            if self.force_cubin():
                raise RuntimeError(
                    f"{FORCE_CUBIN_ENV}=1 forces the trimul KF K3 CUBIN path, but no CUBIN is available for "
                    f"SM{self._sm_version}, C={C}, D={D}, {kernel_variant}, residual={residual}, "
                    f"{product} product, w_dtype={w_dtype}"
                ) from library_error
            raise library_error from source_error
        logger.info(
            f"CuTeDSL trimul KF K3: using CUBIN kernel for SM{self._sm_version}, C={C}, D={D}, {kernel_variant}, "
            f"residual={residual}, {product} product, w_dtype={w_dtype}"
        )
        return executable

    def supports_pitch(self, C: int, D: int, kernel_variant: str, residual: bool) -> bool:
        """Whether this build reads a pitched product with ``kernel_variant``, from source or packaged CUBINs."""
        if kernel_variant not in PITCHED_VARIANTS:
            return False
        if not self.force_cubin():
            try:
                load_source_module(__package__)
            except ImportError:
                pass
            else:
                return True
        key = self._key(C, D, kernel_variant, residual, pitched=True)
        try:
            self._load_cubin_executable(key, C, D, kernel_variant, residual, pitched=True)
        except (CuTeDSLKernelLibraryError, RuntimeError):
            return False
        return True

    def _get_or_compile(
        self, C: int, D: int, kernel_variant: str, residual: bool, pitched: bool = False, w_dtype: str = "bf16"
    ) -> Any:
        key = self._key(C, D, kernel_variant, residual, pitched, w_dtype)
        executable = TrimulKFK3CuTe._compiled_cache.get(key)
        force_cubin = self.force_cubin()
        if executable is not None and (not force_cubin or isinstance(executable, CuTeDSLKernelLibraryExecutable)):
            return executable
        if force_cubin:
            return self._load_cubin_executable(key, C, D, kernel_variant, residual, pitched=pitched, w_dtype=w_dtype)
        try:
            source = load_source_module(__package__)
        except ImportError as source_error:
            return self._load_cubin_executable(
                key, C, D, kernel_variant, residual, source_error, pitched, w_dtype=w_dtype
            )

        num_sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        kernel_abi = KERNEL_ABIS[self._sm_version]
        disk_key = (
            _DISK_CACHE_TAGS[kernel_abi],
            self._sm_version,
            C,
            D,
            kernel_variant,
            residual,
            pitched,
            num_sms,
            *(("e4m3",) if w_dtype == "e4m3" else ()),
        )
        executable = self.load_from_cache(disk_key)
        if executable is None:
            logger.info(
                f"CuTeDSL trimul KF K3: compiling {kernel_variant} residual={residual} for SM{self._sm_version}, "
                f"C={C}, D={D}, {'pitched' if pitched else 'dense'} product, w_dtype={w_dtype}"
            )
            executable = source.compile_trimul_kf_k3_source(
                self.compile, kernel_variant, C, D, residual, num_sms, pitched, w_dtype=w_dtype
            )
            self.save_to_cache(disk_key, executable)
        TrimulKFK3CuTe._compiled_cache[key] = executable
        return executable

    def run(
        self,
        prod: torch.Tensor,
        x: torch.Tensor,
        w_out: torch.Tensor,
        w_gate_out: torch.Tensor,
        vec_out: torch.Tensor,
        stats: torch.Tensor | None,
        actual_seqlen: torch.Tensor | None,
        eps: float,
        selection: TrimulKFK3Selection,
        out: torch.Tensor,
        *,
        w_dtype: str = "bf16",
    ) -> torch.Tensor:
        """Run ``selection``'s variant into ``out``; the caller has validated the operands.

        ``prod`` is dense or, for one of the :data:`PITCHED_VARIANTS`, a view of K2's ``[B, D, N, P]`` buffer: rows
        ``P`` elements apart, channels ``N`` rows apart. A pitched product runs the variant's per-row image.

        Args:
            w_dtype: Dtype of the ``w_out`` and ``w_gate_out`` tensors actually passed to ``run`` (``"bf16"`` or
                ``"e4m3"``); this may differ from ``selection.w_dtype`` when the backend falls back to BF16.
        """
        B, N, _, C = x.shape
        D = prod.shape[1]
        residual = actual_seqlen is not None
        pitch, plane = prod.stride(2), prod.stride(1)
        pitched = pitch != N
        single_launch = KERNEL_ABIS[self._sm_version] in ("sm100", "sm120")
        if single_launch and pitched:
            raise ValueError(f"trimul KF K3 {selection.kernel_variant} reads a dense product; got row pitch {pitch}")
        w_out = w_out.view(-1)
        w_gate_out = w_gate_out.view(-1)
        # Source compilation sizes its persistent grid on the current device; launch selects that device's stream.
        on_device = x.get_device() == torch.cuda.current_device()
        with contextlib.nullcontext() if on_device else torch.cuda.device(x.device):
            executable = self._get_or_compile(C, D, selection.kernel_variant, residual, pitched, w_dtype=w_dtype)
            if single_launch:
                # Tiles never straddle batches and every offset past a batch is 64-bit: one launch
                # covers the whole batch. The kernel reduces its own row statistics.
                launch_compiled_kernel(
                    executable,
                    prod.view(-1),
                    x.view(-1),
                    w_out,
                    w_gate_out,
                    vec_out,
                    None if actual_seqlen is None else actual_seqlen.view(-1),
                    out.view(-1),
                    N,
                    B,
                    eps,
                )
                return out
            for b0, b1 in (one_launch_chunks if selection.one_launch else batch_chunks)(B, N):
                nb = b1 - b0
                if pitched:
                    span = (nb * D - 1) * plane + (N - 1) * pitch + N
                    flat_prod = prod[b0:b1].as_strided((span,), (1,))
                    prod_strides = (pitch, plane)
                else:
                    flat_prod = flat_batch(prod, B, b0, b1)
                    # a variant that can read a pitch takes none for a dense product
                    prod_strides = (None, None) if selection.kernel_variant in PITCHED_VARIANTS else ()
                launch_compiled_kernel(
                    executable,
                    flat_prod,
                    flat_batch(x, B, b0, b1),
                    w_out,
                    w_gate_out,
                    vec_out,
                    None if stats is None else flat_batch(stats, B, b0, b1),
                    None if actual_seqlen is None else flat_batch(actual_seqlen, B, b0, b1),
                    flat_batch(out, B, b0, b1),
                    nb * N * N,
                    N,
                    nb,
                    eps,
                    *prod_strides,
                )
        return out
