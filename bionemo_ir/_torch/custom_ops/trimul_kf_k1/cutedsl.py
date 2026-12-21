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
"""Source-or-CUBIN interface for TriMul KF K1 on SM90, SM100/SM103/SM107 and SM120."""

from __future__ import annotations

import contextlib
import functools
from typing import Any, NamedTuple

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

from ._config import (
    AB_LAYOUTS,
    CENTRED_VARIANTS,
    E4M3_LAYOUTS,
    E4M3_VARIANTS,
    KERNEL_ABIS,
    PADDED_VARIANTS,
    TrimulKFK1Selection,
    TrimulKFK1Tile,
    ab_dtypes,
    anchors,
    gemm_e4m3_flags,
    layout_rules,
    select,
    tiles,
)
from ._cubin import TrimulKFK1CubinExecutable, TrimulKFK1Sm100CubinExecutable, TrimulKFK1Sm120CubinExecutable

__all__ = ["TrimulKFK1CuTe", "TrimulKFK1Output"]

#: Rows per K1 tile; a tile never straddles two batches.
TILE_ROWS = 128
#: Most rows, and positions per a/b plane, one launch addresses: TMA coordinates are int32.
MAX_LAUNCH_ROWS = 2**31 - 1 - TILE_ROWS
#: Kernel ABIs the packaged launcher understands; a pre-refresh library may still lack individual images.
CUBIN_ABIS = frozenset({"sm90", "sm100", "sm120"})
#: Bumped when the compile contract of a source kernel changes outside the hashed kernel sources.
_DISK_CACHE_VERSION = "trimul_kf_k1_cute_v1"


class TrimulKFK1Output(NamedTuple):
    """K1's outputs: channel-major ``a`` and ``b`` ``[B, D, N, N]``, and the row statistics K1_2 hands to K3."""

    a: torch.Tensor
    b: torch.Tensor
    stats: torch.Tensor | None


@functools.lru_cache(maxsize=256)
def batch_chunks(B: int, N: int, pitch: int | None = None) -> tuple[tuple[int, int], ...]:
    """Batch ranges one launch of a kernel that tiles the launch's rows flat covers: a 128-row tile must not
    straddle two batches, and a launch's rows and plane positions stay within :data:`MAX_LAUNCH_ROWS`."""
    if N * max(N, pitch or N) > MAX_LAUNCH_ROWS:
        raise ValueError(f"trimul KF supports N * P <= {MAX_LAUNCH_ROWS} plane positions, got N={N}, P={pitch}")
    if B > 1 and (N * N) % TILE_ROWS:
        return tuple((b, b + 1) for b in range(B))
    max_batch = MAX_LAUNCH_ROWS // (N * N)
    chunks = -(-B // max_batch)
    step = -(-B // chunks)
    return tuple((b, min(B, b + step)) for b in range(0, B, step))


def flat_batch(tensor: torch.Tensor, batch: int, start: int, end: int) -> torch.Tensor:
    """Flatten a contiguous batch range, avoiding an extra view for the usual single launch."""
    if end - start == batch:
        return tensor.view(-1)
    return tensor.view(batch, -1)[start:end].view(-1)


def stats_rows(N: int) -> int:
    """Rows of row statistics one batch holds: ``N * N`` rounded up to whole 128-row tiles."""
    return -(-N * N // TILE_ROWS) * TILE_ROWS


@functools.lru_cache(maxsize=256)
def launch_chunks(B: int, N: int, pitch: int | None = None) -> tuple[tuple[int, int], ...]:
    """Batch ranges one K1 launch covers. K1 tiles each batch on its own, its last tile running past the
    batch's rows, so batches split only where a launch's tile rows (:func:`stats_rows` a batch) or plane
    positions would pass :data:`MAX_LAUNCH_ROWS`."""
    batch_chunks(1, N, pitch)  # rejects planes past int32 coordinates
    max_batch = MAX_LAUNCH_ROWS // stats_rows(N)
    chunks = -(-B // max_batch)
    step = -(-B // chunks)
    return tuple((b, min(B, b + step)) for b in range(0, B, step))


class TrimulKFK1CuTe(CuteKernelCache):
    """Cached backend for K1: ``a``/``b`` from the folded input projections of ``x``.

    Each call runs the variant its ``(C, D)`` configs tune for the anchor nearest the token count,
    compiled from source or loaded from the packaged CUBINs.

    Args:
        sm_version: The SM whose configs and kernels to use; defaults to this GPU's.
    """

    _compiled_cache: dict[tuple, Any] = {}

    def __init__(self, sm_version: int | None = None) -> None:
        if sm_version is None:
            major, minor = torch.cuda.get_device_capability()
            sm_version = major * 10 + minor
        self._sm_version = sm_version

    @property
    def kernel_abi(self) -> str | None:
        """The kernel ABI this SM runs, or ``None`` when K1 ships none for it."""
        return KERNEL_ABIS.get(self._sm_version)

    @property
    def chunks_batches(self) -> bool:
        """Whether :meth:`run` spreads a call's batches over launches (SM90); SM100 and SM120 launch once for every batch."""
        return self.kernel_abi == "sm90"

    def select(self, C: int, D: int, n: int) -> TrimulKFK1Selection | None:
        """The anchor and K1 variant a call over ``n`` tokens runs, or ``None`` when ``(C, D)`` does not ship."""
        return select(self._sm_version, C, D, n)

    def centred(self, C: int, D: int) -> bool:
        """Whether a variant ``(C, D)``'s configs select drops the LayerNorm mean term and reads a centred fold."""
        return any(variant in CENTRED_VARIANTS for variant in (anchors(self._sm_version, C, D) or {}).values())

    def offers_e4m3(self, C: int, D: int) -> bool:
        """Whether an anchor of ``(C, D)``'s configs names E4M3 planes."""
        return "e4m3" in (ab_dtypes(self._sm_version, C, D) or {}).values()

    def runs_gemm_e4m3(self, C: int, D: int) -> bool:
        """Whether this build runs E4M3 GEMM + E4M3 planes at anchors of ``(C, D)`` naming them, before graph capture."""
        if self.kernel_abi == "sm90":
            return self.offers_e4m3(C, D) and all(
                self.supports(C, D, "K1_2", layout, ab_dtype="e4m3", gemm_e4m3=True) for layout in E4M3_LAYOUTS
            )
        if self.kernel_abi != "sm100" or C < 128 or C % 128:
            return False
        dtypes = ab_dtypes(self._sm_version, C, D) or {}
        flags = gemm_e4m3_flags(self._sm_version, C, D) or {}
        if not any(ab_dtype == "e4m3" and flags.get(bucket, False) for bucket, ab_dtype in dtypes.items()):
            return False
        variants = anchors(self._sm_version, C, D) or {}
        anchor_tiles = tiles(self._sm_version, C, D) or {}
        runs = False
        for bucket, ab_dtype in dtypes.items():
            if ab_dtype == "e4m3" and flags.get(bucket, False):
                tile = anchor_tiles[bucket]
                layouts = [
                    self.supports(C, D, variants[bucket], layout, tile, "e4m3", gemm_e4m3=True) for layout in AB_LAYOUTS
                ]
                runs = all(layouts) or runs
        return runs

    def runs_e4m3(self, C: int, D: int) -> bool:
        """Whether this build writes E4M3 planes at an anchor of ``(C, D)`` naming them. Loads every E4M3
        image those anchors name, so that later calls load none; call it outside graph capture."""
        if not self.offers_e4m3(C, D):
            return False
        if self.kernel_abi == "sm120":
            entries = anchors(self._sm_version, C, D) or {}
            dtypes = ab_dtypes(self._sm_version, C, D) or {}
            variants = sorted({entries[b] for b, dt in dtypes.items() if dt == "e4m3"})
            return bool(variants) and all(
                self.supports(C, D, v, layout, ab_dtype="e4m3")
                for v in variants
                for layout in (("dense", "padded") if v == "K1_S1" else ("dense",))
            )
        if self.runs_gemm_e4m3(C, D):
            return True
        dtypes = ab_dtypes(self._sm_version, C, D) or {}
        variants = anchors(self._sm_version, C, D) or {}
        anchor_tiles = tiles(self._sm_version, C, D) or {}
        req_layouts = E4M3_LAYOUTS if self.kernel_abi == "sm90" else AB_LAYOUTS
        runs = False
        for bucket, ab_dtype in dtypes.items():
            if ab_dtype == "e4m3":
                tile = anchor_tiles[bucket]
                layouts = [self.supports(C, D, variants[bucket], layout, tile, "e4m3") for layout in req_layouts]
                runs = all(layouts) or runs
        return runs

    def _has_cubins(self) -> bool:
        """Whether the packaged library can carry this SM's kernels at all."""
        return self.kernel_abi in CUBIN_ABIS

    def ships(self, C: int, D: int) -> bool:
        """Whether this build can run ``(C, D)``, from source or from a packaged CUBIN.

        A source-free build, or ``CUTEDSL_FORCE_CUBIN``, needs every packaged bf16 image the shape's
        configs name: each anchor's variant and, on SM100, SM103 and SM107, its tile in every a/b layout its
        rule writes. Without them the caller keeps its own path. E4M3 images are optional: where one is
        missing, :meth:`supports` says so and the chain stays bf16.
        """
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
        if not self._has_cubins():
            return False
        try:
            if self.kernel_abi in {"sm90", "sm120"}:
                for kernel_variant in sorted(set(entries.values())):
                    self._load_cubin_executable(self._key(C, D, kernel_variant), C, D, kernel_variant)
                return True
            rules, anchor_tiles = layout_rules(self._sm_version, C, D), tiles(self._sm_version, C, D)
            for bucket, kernel_variant in entries.items():
                tile = anchor_tiles[bucket]
                for ab_layout in ("dense",) if rules[bucket] == "dense" else ("dense", "padded"):
                    key = self._key(C, D, kernel_variant, ab_layout, tile)
                    self._load_cubin_executable(key, C, D, kernel_variant, ab_layout=ab_layout, tile=tile)
        except (CuTeDSLKernelLibraryError, RuntimeError):
            return False
        return True

    def _key(
        self,
        C: int,
        D: int,
        kernel_variant: str,
        ab_layout: str = "dense",
        tile: TrimulKFK1Tile | None = None,
        ab_dtype: str = "bf16",
        gemm_e4m3: bool = False,
    ) -> tuple:
        key = (self._sm_version, C, D, kernel_variant)
        if ab_layout != "dense":
            key = (*key, ab_layout)
        if tile is not None:
            key = (*key, *tile)
        if ab_dtype != "bf16":
            key = (*key, ab_dtype)
        return (*key, "gemm_e4m3") if gemm_e4m3 else key

    def supports(
        self,
        C: int,
        D: int,
        kernel_variant: str,
        ab_layout: str,
        tile: TrimulKFK1Tile | None = None,
        ab_dtype: str = "bf16",
        gemm_e4m3: bool = False,
    ) -> bool:
        """Whether this build writes ``ab_layout`` ``ab_dtype`` planes with ``kernel_variant`` (and, for ``K1_B0``,
        ``tile``)."""
        if ab_dtype == "e4m3" and kernel_variant not in E4M3_VARIANTS:
            return False
        if ab_dtype == "e4m3" and self.kernel_abi == "sm90" and (C, D) != (384, 256):
            return False
        if gemm_e4m3:
            sm90_gemm = self.kernel_abi == "sm90" and kernel_variant == "K1_2" and ab_dtype == "e4m3"
            sm100_gemm = (
                self.kernel_abi == "sm100"
                and kernel_variant == "K1_B0"
                and ab_dtype == "e4m3"
                and C >= 128
                and C % 128 == 0
            )
            if not (sm90_gemm or sm100_gemm):
                return False
        if self.kernel_abi == "sm120":
            if tile is not None or ab_layout not in ("dense", "padded"):
                return False
            if ab_layout == "padded" and not (ab_dtype == "e4m3" and kernel_variant == "K1_S1"):
                return False
            if kernel_variant not in (anchors(self._sm_version, C, D) or {}).values():
                return False
            if ab_dtype == "bf16":
                return self.ships(C, D)
            if not self.force_cubin():
                try:
                    load_source_module(__package__)
                except ImportError:
                    pass
                else:
                    return True
            if not self._has_cubins():
                return False
            key = self._key(C, D, kernel_variant, ab_layout, tile, ab_dtype)
            try:
                self._load_cubin_executable(
                    key, C, D, kernel_variant, ab_layout=ab_layout, tile=tile, ab_dtype=ab_dtype
                )
            except (CuTeDSLKernelLibraryError, RuntimeError):
                return False
            return True
        if ab_layout == "dense" and ab_dtype == "bf16" and not gemm_e4m3:
            return True
        if kernel_variant not in PADDED_VARIANTS:
            return False
        if not self.force_cubin():
            try:
                load_source_module(__package__)
            except ImportError:
                pass
            else:
                return True
        if not self._has_cubins():
            return False
        key = self._key(C, D, kernel_variant, ab_layout, tile, ab_dtype, gemm_e4m3=gemm_e4m3)
        try:
            self._load_cubin_executable(
                key, C, D, kernel_variant, ab_layout=ab_layout, tile=tile, ab_dtype=ab_dtype, gemm_e4m3=gemm_e4m3
            )
        except (CuTeDSLKernelLibraryError, RuntimeError):
            return False
        return True

    def _load_cubin_executable(
        self,
        key: tuple,
        C: int,
        D: int,
        kernel_variant: str,
        source_error: Exception | None = None,
        ab_layout: str = "dense",
        tile: TrimulKFK1Tile | None = None,
        ab_dtype: str = "bf16",
        gemm_e4m3: bool = False,
    ) -> Any:
        cached = self._compiled_cache.get(key)
        if isinstance(cached, CuTeDSLKernelLibraryExecutable):
            return cached
        # An older backend may have stored a source executable under the CUBIN key.
        self._compiled_cache.pop(key, None)
        if not self._has_cubins():
            mode = f"{FORCE_CUBIN_ENV}=1: " if self.force_cubin() else ""
            raise RuntimeError(f"{mode}No trimul KF K1 CUBIN ABI for SM{self._sm_version}") from source_error
        if self.kernel_abi == "sm90":

            def make(library: Any, launcher: Any) -> Any:
                return TrimulKFK1CubinExecutable(
                    library, launcher, self._sm_version, C, D, kernel_variant, ab_layout, ab_dtype, gemm_e4m3=gemm_e4m3
                )
        else:
            adapter = TrimulKFK1Sm120CubinExecutable if self.kernel_abi == "sm120" else TrimulKFK1Sm100CubinExecutable

            def make(library: Any, launcher: Any) -> Any:
                return adapter(
                    library, launcher, self._sm_version, C, D, kernel_variant, ab_layout, tile, ab_dtype, gemm_e4m3
                )

        tile_text = (
            ("" if tile is None else f", {tile}")
            + ("" if ab_dtype == "bf16" else f", {ab_dtype} planes")
            + (", e4m3 gemm" if gemm_e4m3 else "")
        )
        try:
            executable = populate_compiled_cache_from_library(TrimulKFK1CuTe._compiled_cache, key, "trimul_kf_k1", make)
        except CuTeDSLKernelLibraryError as library_error:
            if self.force_cubin():
                raise RuntimeError(
                    f"{FORCE_CUBIN_ENV}=1 forces the trimul KF K1 CUBIN path, but no CUBIN is available for "
                    f"SM{self._sm_version}, C={C}, D={D}, {kernel_variant}, {ab_layout} a/b{tile_text}"
                ) from library_error
            raise library_error from source_error
        logger.info(
            f"CuTeDSL trimul KF K1: using CUBIN kernel for SM{self._sm_version}, C={C}, D={D}, {kernel_variant}, "
            f"{ab_layout} a/b{tile_text}"
        )
        return executable

    def _get_or_compile(
        self,
        C: int,
        D: int,
        kernel_variant: str,
        ab_layout: str = "dense",
        tile: TrimulKFK1Tile | None = None,
        ab_dtype: str = "bf16",
        gemm_e4m3: bool = False,
    ) -> Any:
        key = self._key(C, D, kernel_variant, ab_layout, tile, ab_dtype, gemm_e4m3=gemm_e4m3)
        executable = TrimulKFK1CuTe._compiled_cache.get(key)
        if isinstance(executable, CuTeDSLKernelLibraryExecutable):
            return executable
        if self.force_cubin():
            return self._load_cubin_executable(
                key, C, D, kernel_variant, ab_layout=ab_layout, tile=tile, ab_dtype=ab_dtype, gemm_e4m3=gemm_e4m3
            )
        try:
            source = load_source_module(__package__)
        except ImportError as source_error:
            return self._load_cubin_executable(
                key, C, D, kernel_variant, source_error, ab_layout, tile, ab_dtype, gemm_e4m3=gemm_e4m3
            )
        # A source wrapper is compiled on the operand's device, with that device's SM count baked into its grid.
        device = torch.cuda.current_device()
        source_key = (*key, "source", device)
        executable = TrimulKFK1CuTe._compiled_cache.get(source_key)
        if executable is not None:
            return executable
        num_sms = torch.cuda.get_device_properties(device).multi_processor_count
        # The key carries the ABI and every compile-time axis (an SM100 tile included); the kernel
        # sources are hashed into the cache directory, the host-side compile contract is the version.
        disk_key = (_DISK_CACHE_VERSION, *key, self.kernel_abi, num_sms)
        executable = self.load_from_cache(disk_key)
        if executable is None:
            logger.info(
                f"CuTeDSL trimul KF K1: compiling {kernel_variant} ({ab_layout} {ab_dtype} a/b"
                f"{', e4m3 gemm' if gemm_e4m3 else ''}) for "
                f"SM{self._sm_version}, C={C}, D={D}{'' if tile is None else f', {tile}'}"
            )
            planes: dict[str, Any] = {} if ab_dtype == "bf16" else {"ab_dtype": ab_dtype}
            if gemm_e4m3:
                planes["gemm_e4m3"] = True
            executable = source.compile_trimul_kf_k1_source(
                self.compile, kernel_variant, C, D, num_sms, ab_layout, tile, **planes
            )
            self.save_to_cache(disk_key, executable)
        TrimulKFK1CuTe._compiled_cache[source_key] = executable
        return executable

    def run(
        self,
        x: torch.Tensor,
        actual_seqlen: torch.Tensor,
        w_in: torch.Tensor,
        w_gate_in: torch.Tensor | None,
        vec_in: torch.Tensor,
        eps: float,
        selection: TrimulKFK1Selection,
    ) -> TrimulKFK1Output:
        """Run on validated ``x`` ``[B, N, N, C]`` and return the planes in physical order for K2."""
        B, N, _, C = x.shape
        D = vec_in.shape[0] // 8
        P = selection.ab_pitch(N)
        planes_dtype = torch.float8_e4m3fn if selection.ab_dtype == "e4m3" else x.dtype
        planes = torch.empty((2, B, D, P, P), dtype=planes_dtype, device=x.device)
        a, b = planes.unbind(0)
        stats = (
            torch.empty((B, stats_rows(N), 2), dtype=torch.float32, device=x.device) if selection.writes_stats else None
        )
        w_in = w_in.view(-1)
        w_gate_in = None if w_gate_in is None else w_gate_in.view(-1)
        # The source compiler and launch wrapper both consult the current device.
        on_device = x.get_device() == torch.cuda.current_device()
        with contextlib.nullcontext() if on_device else torch.cuda.device(x.device):
            executable = self._get_or_compile(
                C,
                D,
                selection.kernel_variant,
                selection.ab_layout,
                selection.tile,
                selection.ab_dtype,
                gemm_e4m3=selection.gemm_e4m3,
            )
            if not self.chunks_batches:
                # Blackwell tiles each batch independently. Only K1_B0 addresses both plane sets from one buffer.
                plane_args = (planes.view(-1),) if selection.kernel_variant == "K1_B0" else (a.view(-1), b.view(-1))
                launch_compiled_kernel(
                    executable, x.view(-1), actual_seqlen.view(-1), w_in, w_gate_in, vec_in, *plane_args, N, B, eps
                )
            else:
                # Images built before K1 tiled each batch on its own tile the launch's rows flat.
                flat_tiles = isinstance(executable, TrimulKFK1CubinExecutable) and executable.flat_tiles
                for b0, b1 in (batch_chunks if flat_tiles else launch_chunks)(B, N, P):
                    nb = b1 - b0
                    launch_compiled_kernel(
                        executable,
                        flat_batch(x, B, b0, b1),
                        flat_batch(actual_seqlen, B, b0, b1),
                        w_in,
                        w_gate_in,
                        vec_in,
                        flat_batch(a, B, b0, b1),
                        flat_batch(b, B, b0, b1),
                        None if stats is None else flat_batch(stats, B, b0, b1),
                        nb * N * N,
                        N,
                        nb,
                        eps,
                    )
        # K2 consumes physical order directly. Standalone K1 restores logical (i, j) views.
        if P != N:
            a, b = a[..., :N, :N], b[..., :N, :N]
        return TrimulKFK1Output(a, b, stats)
