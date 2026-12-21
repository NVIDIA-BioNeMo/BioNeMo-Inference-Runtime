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
"""Source-or-CUBIN interface for the TriMul KF K2 on SM90, SM100/SM103/SM107 and SM120."""

from __future__ import annotations

import contextlib
from typing import Any

import torch

from bionemo_ir._torch.utils.kernel import (
    CuTeDSLKernelLibraryError,
    CuTeDSLKernelLibraryExecutable,
    launch_compiled_kernel,
    load_source_module,
    populate_compiled_cache_from_library,
)
from bionemo_ir.dsl_kernels.cute_cache import FORCE_CUBIN_ENV, CuteKernelCache
from bionemo_ir.logger import logger

from ._config import KERNEL_ABIS, K2Tile, TrimulKFK2Sm100Tile, TrimulKFK2Sm120Tile, anchors, select, shipped_tiles
from ._cubin import TrimulKFK2CubinExecutable, TrimulKFK2Sm100CubinExecutable, TrimulKFK2Sm120CubinExecutable

__all__ = ["TrimulKFK2CuTe"]

#: Disk-cache key tags per kernel ABI. The cache fingerprint covers the kernel sources but not this host code, so
#: bump a tag when the arguments a tile compiles with change.
_DISK_KEY_TAGS = {
    "sm90": "trimul_kf_k2_cute_v2",
    "sm100": "trimul_kf_k2_cute_sm100_v2",
    "sm120": "trimul_kf_k2_cute_sm120_v1",
}


class TrimulKFK2CuTe(CuteKernelCache):
    """Cached backend for K2, the triangle contraction of K1's channel-major ``a`` and ``b``.

    Each call runs the tile its width's configs tune for the anchor nearest the token count, compiled from source
    or loaded from the packaged CUBINs.

    Args:
        sm_version: The SM whose configs and kernels to use; defaults to this GPU's.
    """

    _compiled_cache: dict[tuple, Any] = {}

    def __init__(self, sm_version: int | None = None) -> None:
        if sm_version is None:
            major, minor = torch.cuda.get_device_capability()
            sm_version = major * 10 + minor
        self._sm_version = sm_version
        self._kernel_abi = KERNEL_ABIS.get(sm_version)

    @property
    def sm_version(self) -> int:
        """The SM whose configs and kernels this backend uses."""
        return self._sm_version

    def select(self, D: int, n: int, outgoing: bool = True, ab_dtype: str = "bf16") -> tuple[int, K2Tile] | None:
        """The anchor a call over ``n`` tokens on ``ab_dtype`` planes selects and the tile that runs it in that
        direction, or ``None`` if ``D`` (or, for ``e4m3``, that anchor) ships no such tile."""
        return select(self._sm_version, D, n, outgoing, ab_dtype)

    def ships(self, D: int, outgoing: bool) -> bool:
        """Whether this build can run width ``D`` in one direction on bf16 planes, from source or from packaged
        CUBINs: a source-free build, or ``CUTEDSL_FORCE_CUBIN=1``, needs an image for every bf16 tile the configs
        name or fall back to. E4M3 tiles are optional (:meth:`supports`)."""
        entries = anchors(self._sm_version, D, outgoing)
        if not entries:
            return False
        if self._has_source():
            return True
        if self._kernel_abi is None:
            return False
        try:
            for tile in shipped_tiles(list(entries.values())):
                if tile.ab_dtype == "bf16":
                    self._load_cubin_executable(self._key(outgoing, tile), outgoing, tile)
        except (CuTeDSLKernelLibraryError, RuntimeError):
            return False
        return True

    def supports(self, outgoing: bool, tile: K2Tile) -> bool:
        """Whether this build runs ``tile`` in one direction: from source, or from a packaged CUBIN."""
        if self._has_source():
            return True
        if self._kernel_abi is None:
            return False
        try:
            self._load_cubin_executable(self._key(outgoing, tile), outgoing, tile)
        except (CuTeDSLKernelLibraryError, RuntimeError):
            return False
        return True

    def _has_source(self) -> bool:
        """Whether tiles compile from source here: the sources ship and ``CUTEDSL_FORCE_CUBIN`` is unset."""
        if self.force_cubin():
            return False
        try:
            load_source_module(__package__)
        except ImportError:
            return False
        return True

    def _key(self, outgoing: bool, tile: K2Tile) -> tuple:
        if not isinstance(tile, TrimulKFK2Sm120Tile) and tile.ab_dtype == "bf16":
            return (self._sm_version, outgoing, *tile[:-1])
        if isinstance(tile, TrimulKFK2Sm120Tile) and tile.ab_dtype == "bf16" and tile.group_m == 1:
            return (self._sm_version, outgoing, *tile[:-2])
        return (self._sm_version, outgoing, *tile)

    def _load_cubin_executable(
        self, key: tuple, outgoing: bool, tile: K2Tile, source_error: Exception | None = None
    ) -> Any:
        cached = self._compiled_cache.get(key)
        if isinstance(cached, CuTeDSLKernelLibraryExecutable):
            return cached
        # An older backend may have stored a source executable under the CUBIN key.
        self._compiled_cache.pop(key, None)
        if isinstance(tile, TrimulKFK2Sm120Tile):
            executable_type = TrimulKFK2Sm120CubinExecutable
        elif isinstance(tile, TrimulKFK2Sm100Tile):
            executable_type = TrimulKFK2Sm100CubinExecutable
        else:
            executable_type = TrimulKFK2CubinExecutable
        try:
            executable = populate_compiled_cache_from_library(
                TrimulKFK2CuTe._compiled_cache,
                key,
                "trimul_kf_k2",
                lambda library, launcher: executable_type(library, launcher, self._sm_version, outgoing, tile),
            )
        except CuTeDSLKernelLibraryError as library_error:
            if self.force_cubin():
                raise RuntimeError(
                    f"{FORCE_CUBIN_ENV}=1 forces the trimul KF K2 CUBIN path, but no CUBIN is available for "
                    f"SM{self._sm_version}, outgoing={outgoing}, {tile}"
                ) from library_error
            raise library_error from source_error
        logger.info(f"CuTeDSL trimul KF K2: using CUBIN kernel for SM{self._sm_version}, outgoing={outgoing}, {tile}")
        return executable

    def _get_or_compile(self, outgoing: bool, tile: K2Tile) -> Any:
        key = self._key(outgoing, tile)
        # The Driver launcher resolves its module in the current context. A source executable holds a device
        # module and its host wrapper bakes in the active SM count, even for two GPUs with the same compute capability.
        if self.force_cubin():
            return self._load_cubin_executable(key, outgoing, tile)
        device = torch.cuda.current_device()
        source_key = ("source", device, *key)
        executable = self._compiled_cache.get(source_key)
        if executable is not None:
            return executable
        try:
            source = load_source_module(__package__)
        except ImportError as source_error:
            executable = self._load_cubin_executable(key, outgoing, tile, source_error)
            self._compiled_cache[source_key] = executable
            return executable

        num_sms = torch.cuda.get_device_properties(device).multi_processor_count
        disk_key = (_DISK_KEY_TAGS[self._kernel_abi], *key, self._kernel_abi, num_sms)
        executable = self.load_from_cache(disk_key)
        if executable is None:
            logger.info(f"CuTeDSL trimul KF K2: compiling {tile} outgoing={outgoing} for SM{self._sm_version}")
            if isinstance(tile, TrimulKFK2Sm120Tile):
                executable = source.compile_trimul_kf_k2_sm120_source(self.compile, outgoing, tile, num_sms)
            elif isinstance(tile, TrimulKFK2Sm100Tile):
                executable = source.compile_trimul_kf_k2_sm100_source(self.compile, outgoing, tile, num_sms)
            else:
                executable = source.compile_trimul_kf_k2_source(
                    self.compile,
                    tile.kernel_variant,
                    outgoing,
                    tile.tile_n,
                    tile.cluster_m,
                    tile.defer_kmin,
                    tile.split_epi,
                    num_sms,
                    tile.dynamic,
                    tile.ab_dtype,
                )
            self.save_to_cache(disk_key, executable)
        self._compiled_cache[source_key] = executable
        return executable

    def run(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        outgoing: bool,
        tile: K2Tile,
        prod_pitch: int | None = None,
        counter: torch.Tensor | None = None,
        scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Contract ``a`` and ``b`` ``[B, D, N, N]`` with ``tile``; the caller has validated the operands.

        ``a`` and ``b`` may be views of K1's padded planes. The product is a bf16 ``[B, D, N, N]`` view of a
        ``[B, D, N, prod_pitch]`` buffer: rows ``prod_pitch`` elements apart (``N``, dense, by default),
        channels ``N`` rows apart; its pad columns hold zeros wherever a column tile reaches them. A dynamic tile
        takes ``counter``, int32 ``[COUNTER_WORDS]`` on ``a``'s device, zero before the call and zero again after
        it; launches that share one must be stream-ordered. A CUBIN library built before the tile's dynamic image
        runs its static image, which ignores the counter.

        An SM100/SM103/SM107 or SM120 tile writes a dense product only, so ``prod_pitch`` must be ``None`` or ``N``
        and it takes no counter.
        """
        B, D, N, _ = a.shape
        prod_pitch = N if prod_pitch is None else prod_pitch
        dense_only = isinstance(tile, (TrimulKFK2Sm100Tile, TrimulKFK2Sm120Tile))
        if dense_only and prod_pitch != N:
            raise ValueError(f"trimul KF K2 tile {tile} writes a dense product; got pitch {prod_pitch} for N={N}")
        if (tile.ab_dtype == "e4m3") != (scale is not None):
            raise ValueError(f"trimul KF K2 tile {tile} {'needs' if scale is None else 'takes no'} a product scale")
        l = B * D  # noqa: E741
        if not schedule_fits_i32(N, l, tile):
            raise ValueError(f"trimul KF K2 needs N, B * D and its tile count to fit int32; got N={N}, B * D={l}")
        pitch, plane = ab_strides(a)
        span = (l - 1) * plane + (N - 1) * pitch + N
        if tile.dynamic and counter is None:
            raise ValueError(f"trimul KF K2 tile {tile} claims its work from a counter; pass one")
        # Both compile/cache lookup and source stream selection depend on the current device.
        on_device = a.get_device() == torch.cuda.current_device()
        with contextlib.nullcontext() if on_device else torch.cuda.device(a.device):
            executable = self._get_or_compile(outgoing, tile)
            buffer = torch.empty((B, D, N, prod_pitch), dtype=torch.bfloat16, device=a.device)
            args = [a.as_strided((span,), (1,)), b.as_strided((span,), (1,)), buffer.view(-1), N, l, pitch, plane]
            if not dense_only:
                args += [prod_pitch, N * prod_pitch]
            if tile.dynamic:
                args.append(counter)
            if scale is not None:
                args.append(scale)
            launch_compiled_kernel(executable, *args)
        return buffer if prod_pitch == N else buffer[..., :N]


def schedule_fits_i32(n: int, planes: int, tile: K2Tile) -> bool:
    """Whether K2's signed int32 extents and scheduler work count fit before CuTe multiplies them."""
    limit = (1 << 31) - 1
    if not (0 < n <= limit and 0 < planes <= limit):
        return False
    if planes * n * n <= limit:
        return True
    if isinstance(tile, TrimulKFK2Sm120Tile):
        tm, tn = tile.tile_m, tile.tile_n
    elif isinstance(tile, TrimulKFK2Sm100Tile):
        # B2 redistributes the same ceil(n / 256)**2 tiles among its main block and two tail strips.
        tm, tn = tile.tile_m, tile.tile_n * tile.cluster_n
    else:
        # K2_0 counts clusters along M, K2_2 along N; K2_1 counts individual CTAs.
        tm = 128 * (tile.cluster_m if tile.kernel_variant == "K2_0" else 1)
        tn = tile.tile_n * (tile.cluster_m if tile.kernel_variant == "K2_2" else 1)
    return planes * (-(-n // tm)) * (-(-n // tn)) <= limit


def ab_strides(t: torch.Tensor) -> tuple[int, int]:
    """``(row pitch, plane stride)`` in elements of K1's channel-major ``[B, D, N, N]`` operand view."""
    return t.stride(2), t.stride(1)


def ab_layout_ok(t: torch.Tensor) -> bool:
    """Whether ``t`` ``[B, D, N, N]`` is laid out as K2 reads it; TMA needs 16-byte strides and base, so E4M3
    rows and planes sit a multiple of 16 elements apart."""
    _, D, N, _ = t.shape
    pitch, plane = ab_strides(t)
    align = 16 // t.element_size()
    return (
        t.stride(3) == 1
        and pitch >= N
        and pitch % align == 0
        and plane >= N * pitch
        and plane % align == 0
        and (t.shape[0] == 1 or t.stride(0) == D * plane)
        and t.data_ptr() % 16 == 0
    )
