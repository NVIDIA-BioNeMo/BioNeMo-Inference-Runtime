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
"""CUBIN-backed executable adapters for the Hopper and Blackwell TriMul KF K2."""

from __future__ import annotations

from types import ModuleType
from typing import TYPE_CHECKING, Any

import torch

from bionemo_ir._torch.utils.kernel import (
    CuTeDSLKernelLibraryExecutable,
    CuTeDSLKernelVariantUnavailable,
    current_stream_handle,
    tensor_flat,
)

from ._config import SM120_KERNEL_VARIANTS

if TYPE_CHECKING:
    from ._config import TrimulKFK2Sm100Tile, TrimulKFK2Sm120Tile, TrimulKFK2Tile

#: The SM100/SM103 variants in the launcher's numbering.
SM100_VARIANTS = ("K2_B0", "K2_B1", "K2_B2")


class TrimulKFK2CubinExecutable(CuTeDSLKernelLibraryExecutable):
    """Match the CuTeDSL compiled-function call ABI using the C++ launcher.

    A dynamic tile runs its dynamic image, which claims work units from a counter before any E4M3 scale. A library
    built before that image existed (no image, or a launcher without the ``dynamic`` axis) runs the tile's static
    image instead, which ignores the counter: the same product, on the static schedule.

    A library built before K2 wrote its product at a row pitch has no launch field for it and writes the product
    dense: a call for a dense product runs there, a call for a pitched one is unavailable.
    """

    def __init__(
        self, kernel_library: ModuleType, launcher: Any, target_sm: int, outgoing: bool, tile: TrimulKFK2Tile
    ) -> None:
        geometry = (
            target_sm,
            launcher.DType.BFLOAT16,
            outgoing,
            int(tile.kernel_variant.removeprefix("K2_")),
            tile.tile_n,
            tile.cluster_m,
            tile.defer_kmin,
            tile.split_epi,
        )
        self._scaled = tile.ab_dtype == "e4m3"
        operands = {"ab_e4m3": True} if self._scaled else {}
        config = None
        if tile.dynamic:
            try:
                config = launcher.make_kernel_config(*geometry, dynamic=True, **operands)
            except (RuntimeError, TypeError, ValueError):
                config = None
        if config is None:
            try:
                config = launcher.make_kernel_config(*geometry, **operands)
            except (RuntimeError, TypeError, ValueError) as error:
                raise CuTeDSLKernelVariantUnavailable(
                    f"No trimul KF K2 CUBIN for SM{target_sm}, outgoing={outgoing}, {tile}"
                ) from error
        self._kernel_library = kernel_library
        self._launcher = launcher
        self._config = config
        self.dynamic = bool(getattr(config.spec, "dynamic", False))
        self._counter_arg = tile.dynamic

    def __call__(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        prod: torch.Tensor,
        n: int,
        l: int,  # noqa: E741
        ab_pitch: int | None = None,
        ab_plane: int | None = None,
        prod_pitch: int | None = None,
        prod_plane: int | None = None,
        *extra: torch.Tensor,
    ) -> None:
        # The source ABI appends the requested schedule's counter, then the optional product scale.
        # A static fallback still consumes the counter argument but never reads its contents.
        if len(extra) != int(self._counter_arg) + int(self._scaled):
            raise CuTeDSLKernelVariantUnavailable("trimul KF K2 CUBIN received the wrong counter or product scale")
        counter = extra[0] if self._counter_arg else None
        scale = extra[-1] if self._scaled else None
        library = self._kernel_library
        params = self._launcher.LaunchParams()
        params.a = tensor_flat(library, a)
        params.b = tensor_flat(library, b)
        params.prod = tensor_flat(library, prod)
        params.n = n
        params.l = l
        params.ab_pitch = n if ab_pitch is None else ab_pitch
        params.ab_plane = n * n if ab_plane is None else ab_plane
        if hasattr(type(params), "prod_pitch"):
            params.prod_pitch = n if prod_pitch is None else prod_pitch
            params.prod_plane = n * n if prod_plane is None else prod_plane
        elif prod_pitch not in (None, n) or prod_plane not in (None, n * n):
            raise CuTeDSLKernelVariantUnavailable("this trimul KF K2 CUBIN library predates pitched products")
        if scale is not None:
            params.scale = tensor_flat(library, scale)
        if self.dynamic:
            if counter is None:
                raise ValueError("a dynamic trimul KF K2 CUBIN claims its work from a counter; pass one")
            params.counter = tensor_flat(library, counter)
        params.stream = current_stream_handle(a)
        self._launcher.launch(self._config, params)


class _DenseK2CubinExecutable(CuTeDSLKernelLibraryExecutable):
    """SM100 and SM120 share a host call signature: pitched inputs, dense product and no counter."""

    dynamic = False

    def __init__(self, kernel_library: ModuleType, launcher: Any, config: Any, *, scaled: bool = False) -> None:
        self._kernel_library = kernel_library
        self._launcher = launcher
        self._config = config
        self._scaled = scaled

    def __call__(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        prod: torch.Tensor,
        n: int,
        l: int,  # noqa: E741
        ab_pitch: int,
        ab_plane: int,
        *extra: torch.Tensor,
    ) -> None:
        if len(extra) != int(self._scaled):
            raise CuTeDSLKernelVariantUnavailable("trimul KF K2 CUBIN received the wrong product scale arguments")
        library = self._kernel_library
        params = self._launcher.LaunchParams()
        params.a = tensor_flat(library, a)
        params.b = tensor_flat(library, b)
        params.prod = tensor_flat(library, prod)
        params.n = n
        params.l = l
        params.ab_pitch = ab_pitch
        params.ab_plane = ab_plane
        params.prod_pitch = n
        params.prod_plane = n * n
        if self._scaled:
            params.scale = tensor_flat(library, extra[0])
        params.stream = current_stream_handle(a)
        self._launcher.launch(self._config, params)


class TrimulKFK2Sm100CubinExecutable(_DenseK2CubinExecutable):
    """Launch the SM100/SM103/SM107 contraction."""

    def __init__(
        self, kernel_library: ModuleType, launcher: Any, target_sm: int, outgoing: bool, tile: TrimulKFK2Sm100Tile
    ) -> None:
        pair = tile.kernel_variant != "K2_B0" or tile.tile_m == 256
        scaled = tile.ab_dtype == "e4m3"
        operands = {"ab_e4m3": True} if scaled else {}
        try:
            config = launcher.make_kernel_config(
                target_sm,
                launcher.DType.BFLOAT16,
                outgoing,
                SM100_VARIANTS.index(tile.kernel_variant),
                256 if tile.kernel_variant == "K2_B2" else tile.tile_n,
                2 if pair else 1,
                0,
                False,
                dynamic=False,
                cluster_n=1 if tile.kernel_variant == "K2_B2" else tile.cluster_n,
                clc=bool(tile.clc),
                tail_w=tile.tail_w,
                **operands,
            )
        except (RuntimeError, TypeError, ValueError) as error:
            raise CuTeDSLKernelVariantUnavailable(
                f"No trimul KF K2 CUBIN for SM{target_sm}, outgoing={outgoing}, {tile}"
            ) from error
        super().__init__(kernel_library, launcher, config, scaled=scaled)


class TrimulKFK2Sm120CubinExecutable(_DenseK2CubinExecutable):
    """Resolve SM120 by every compiled tile field; a library predating that lookup cannot serve it."""

    def __init__(
        self, kernel_library: ModuleType, launcher: Any, target_sm: int, outgoing: bool, tile: TrimulKFK2Sm120Tile
    ) -> None:
        make_config = getattr(launcher, "make_sm120_kernel_config", None)
        if make_config is None:
            raise CuTeDSLKernelVariantUnavailable("this trimul KF K2 CUBIN library predates SM120 tiles")
        scaled = tile.ab_dtype == "e4m3"
        extra: dict[str, Any] = {}
        if scaled:
            extra["ab_e4m3"] = True
        if tile.group_m != 1:
            extra["group_m"] = tile.group_m
        try:
            config = make_config(
                target_sm,
                launcher.DType.BFLOAT16,
                outgoing,
                SM120_KERNEL_VARIANTS.index(tile.kernel_variant),
                tile.tile_m,
                tile.tile_n,
                tile.tile_k,
                tile.stages,
                tile.warp_m,
                tile.warp_n,
                tile.blocks_per_sm,
                tile.epi_n,
                tile.epi_stages,
                **extra,
            )
        except (RuntimeError, TypeError, ValueError) as error:
            raise CuTeDSLKernelVariantUnavailable(
                f"No trimul KF K2 CUBIN for SM{target_sm}, outgoing={outgoing}, {tile}"
            ) from error
        super().__init__(kernel_library, launcher, config, scaled=scaled)
