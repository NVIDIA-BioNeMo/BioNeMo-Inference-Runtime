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
"""CUBIN-backed executable adapters for Hopper and Blackwell TriMul KF K1."""

from __future__ import annotations

from types import ModuleType
from typing import Any

import torch

from bionemo_ir._torch.utils.kernel import (
    CuTeDSLKernelLibraryExecutable,
    CuTeDSLKernelVariantUnavailable,
    current_stream_handle,
    tensor_flat,
    tensor_s1_d0,
)

#: Launch ABI of the images that tile a launch's rows flat, so a tile may straddle two batches.
FLAT_TILE_LAUNCH_ABI = "trimul_kf_k1_sm90_v3"
#: The SM100/SM103 variants in the launcher's numbering.
SM100_VARIANTS = ("K1_B0", "K1_B1")


class TrimulKFK1CubinExecutable(CuTeDSLKernelLibraryExecutable):
    """Match the CuTeDSL compiled-function call ABI using the C++ launcher.

    Attributes:
        flat_tiles: Whether the image tiles the launch's rows flat, as images built before K1 tiled each batch
            on its own did: its batches whose rows end mid-tile then each take a launch.
    """

    def __init__(
        self,
        kernel_library: ModuleType,
        launcher: Any,
        target_sm: int,
        C: int,
        D: int,
        kernel_variant: str,
        ab_layout: str = "dense",
        ab_dtype: str = "bf16",
        gemm_e4m3: bool = False,
    ) -> None:
        planes = {"planes_e4m3": True} if ab_dtype == "e4m3" else {}
        if ab_layout == "transposed":
            planes["transposed"] = True
        if gemm_e4m3:
            planes["gemm_e4m3"] = True
        try:
            config = launcher.make_kernel_config(
                target_sm,
                launcher.DType.BFLOAT16,
                C,
                D,
                int(kernel_variant.removeprefix("K1_")),
                padded=ab_layout != "dense",
                **planes,
            )
        except (RuntimeError, TypeError, ValueError) as error:
            raise CuTeDSLKernelVariantUnavailable(
                f"No trimul KF K1 CUBIN for SM{target_sm}, C={C}, D={D}, {kernel_variant}, {ab_layout} a/b"
            ) from error
        self._kernel_library = kernel_library
        self._launcher = launcher
        self._config = config
        self._kernel_variant = kernel_variant
        self.flat_tiles = config.cubin.launch_abi == FLAT_TILE_LAUNCH_ABI

    def __call__(
        self,
        x: torch.Tensor,
        seqlen: torch.Tensor,
        w_in: torch.Tensor,
        w_gate_in: torch.Tensor | None,
        vec_in: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        stats: torch.Tensor | None,
        rows: int,
        n: int,
        nb: int,
        eps: float,
    ) -> None:
        if (w_gate_in is not None) != (self._kernel_variant == "K1_0") or (stats is not None) != (
            self._kernel_variant == "K1_2"
        ):
            raise CuTeDSLKernelVariantUnavailable(f"trimul KF K1 CUBIN operands do not match {self._kernel_variant}")
        library = self._kernel_library
        params = self._launcher.LaunchParams()
        params.x = tensor_flat(library, x)
        params.seqlen = tensor_s1_d0(library, seqlen)
        params.w_in = tensor_s1_d0(library, w_in)
        if w_gate_in is not None:
            params.w_gate_in = tensor_s1_d0(library, w_gate_in)
        params.vec_in = tensor_s1_d0(library, vec_in)
        params.a = tensor_flat(library, a)
        params.b = tensor_flat(library, b)
        if stats is not None:
            params.stats = tensor_flat(library, stats)
        params.rows = rows
        params.n = n
        params.nb = nb
        params.eps = eps
        params.stream = current_stream_handle(x)
        self._launcher.launch(self._config, params)


class _TrimulKFK1BlackwellCubinExecutable(CuTeDSLKernelLibraryExecutable):
    """Read separate projection and gate folds; only ``K1_B0`` takes a combined planes buffer."""

    _variants: tuple[str, ...]

    def __init__(
        self,
        kernel_library: ModuleType,
        launcher: Any,
        target_sm: int,
        C: int,
        D: int,
        kernel_variant: str,
        ab_layout: str = "dense",
        tile: Any = None,
        ab_dtype: str = "bf16",
        gemm_e4m3: bool = False,
    ) -> None:
        planes: dict[str, bool] = {"planes_e4m3": True} if ab_dtype == "e4m3" else {}
        if gemm_e4m3:
            planes["gemm_e4m3"] = True
        try:
            if target_sm == 120 and (
                tile is not None
                or gemm_e4m3
                or ab_layout not in ("dense", "padded")
                or (ab_layout == "padded" and not (ab_dtype == "e4m3" and kernel_variant == "K1_S1"))
            ):
                raise ValueError(
                    "SM120 K1 takes no tile override or gemm_e4m3 and supports padded planes only for K1_S1 E4M3"
                )
            config = launcher.make_kernel_config(
                target_sm,
                launcher.DType.BFLOAT16,
                C,
                D,
                self._variants.index(kernel_variant),
                padded=ab_layout == "padded",
                **({} if tile is None else {"tile": launcher.KernelTile(**tile._asdict())}),
                **planes,
            )
        except (RuntimeError, TypeError, ValueError) as error:
            raise CuTeDSLKernelVariantUnavailable(
                f"No trimul KF K1 CUBIN for SM{target_sm}, C={C}, D={D}, {kernel_variant}, {ab_layout} {ab_dtype} a/b"
                f"{', e4m3 gemm' if gemm_e4m3 else ''}{'' if tile is None else f', {tile}'}"
            ) from error
        self._kernel_library = kernel_library
        self._launcher = launcher
        self._config = config
        self._kernel_variant = kernel_variant

    def __call__(
        self,
        x: torch.Tensor,
        seqlen: torch.Tensor,
        proj: torch.Tensor,
        gate: torch.Tensor,
        vec: torch.Tensor,
        *planes_and_scalars: Any,
    ) -> None:
        """``(..., planes, n, nb, eps)`` for ``K1_B0``; ``(..., a, b, n, nb, eps)`` otherwise."""
        *planes, n, nb, eps = planes_and_scalars
        if len(planes) != (1 if self._kernel_variant == "K1_B0" else 2):
            raise CuTeDSLKernelVariantUnavailable(f"trimul KF K1 CUBIN operands do not match {self._kernel_variant}")
        library = self._kernel_library
        params = self._launcher.LaunchParams()
        params.x = tensor_flat(library, x)
        params.seqlen = tensor_s1_d0(library, seqlen)
        params.w_in = tensor_s1_d0(library, proj)
        params.w_gate_in = tensor_s1_d0(library, gate)
        params.vec_in = tensor_s1_d0(library, vec)
        if len(planes) == 1:
            params.planes = tensor_flat(library, planes[0])
        else:
            params.a = tensor_flat(library, planes[0])
            params.b = tensor_flat(library, planes[1])
        params.rows = nb * n * n
        params.n = n
        params.nb = nb
        params.eps = eps
        params.stream = current_stream_handle(x)
        self._launcher.launch(self._config, params)


class TrimulKFK1Sm100CubinExecutable(_TrimulKFK1BlackwellCubinExecutable):
    """Launch a tcgen05 K1 image, selected by shape, variant, layout and the optional ``K1_B0`` tile."""

    _variants = SM100_VARIANTS


class TrimulKFK1Sm120CubinExecutable(_TrimulKFK1BlackwellCubinExecutable):
    """Launch a dense SM120 K1 image, selected by shape and variant."""

    _variants = ("K1_S0", "K1_S1")
