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
"""CUBIN-backed executable adapter for the SM90 transition with its LayerNorm."""

from __future__ import annotations

from types import ModuleType
from typing import Any

import torch

from bionemo_ir._torch.custom_ops.transition_mlp_w_norm._config import f16_gemm2
from bionemo_ir._torch.utils.kernel import (
    CuTeDSLKernelLibraryExecutable,
    CuTeDSLKernelVariantUnavailable,
    current_stream_handle,
    tensor_flat,
    tensor_s1_d0,
)

#: The launch ABI this adapter drives: the kernel takes its launch layout (``split``, ``tile_wgs``) as arguments.
LAUNCH_ABI = "transition_mlp_w_norm_sm90_v3"
SM100_LAUNCH_ABI = "transition_mlp_w_norm_sm100_v1"
SM100_OUTPUT_LAUNCH_ABI = "transition_mlp_w_norm_sm100_output_v2"
#: The ReLU whose GEMM2 runs in fp16 (``_config.F16_WIDTHS``): its pack holds W2 in fp16.
SM100_F16_LAUNCH_ABI = "transition_mlp_w_norm_sm100_f16_v1"
SM120_LAUNCH_ABI = "transition_mlp_w_norm_sm120_v1"


class TransitionMlpWNormCubinExecutable(CuTeDSLKernelLibraryExecutable):
    """Launch one packaged image through the C++ launcher: the image of a shape that takes every launch layout, or its
    persistent one (``persistent``), which takes the full tile at split 1 only.

    The source kernel takes the mask and the item lengths as raw addresses, 0 for none. The launcher checks the spans
    behind them, so this adapter takes the tensors themselves, or ``None``, in their place.

    A library built before launch ABI ``transition_mlp_w_norm_sm90_v3`` launches a kernel without the launch layout
    arguments (and before v2, one without the ``Activation`` axis that requires the mask and the residual). It carries
    no image this adapter can run, so the variant is unavailable there and the op does not ship from it.
    """

    def __init__(
        self,
        kernel_library: ModuleType,
        launcher: Any,
        target_sm: int,
        width: int,
        hidden: int,
        activation: str,
        persistent: bool = False,
        ab_e4m3: bool = False,
    ) -> None:
        """Bind a packaged fused-transition CUBIN executable.

        Args:
            kernel_library: Embedded CUBIN library module.
            launcher: Fused-transition launcher namespace from ``kernel_library``.
            target_sm: Target compute capability (e.g. ``90``, ``100``, ``103``, ``107``, ``120``).
            width: Feature width ``C``.
            hidden: Hidden width ``H``.
            activation: Activation mode (``"relu"`` or ``"silu_gate"``).
            persistent: Whether to bind the persistent split-1 image instead of the multi-layout image.
            ab_e4m3: Select the E4M3 image, which expects E4M3-packed ``image`` and scale-bearing ``vec`` operands.
        """
        activations = getattr(launcher, "Activation", None)
        if target_sm == 120:
            abi_attribute, expected_abi = "SM120_LAUNCH_ABI", SM120_LAUNCH_ABI
        elif target_sm in (100, 103, 107):
            abi_attribute, expected_abi = "SM100_LAUNCH_ABI", SM100_LAUNCH_ABI
            if not ab_e4m3:
                if activation == "silu_gate" and width <= 128:
                    abi_attribute, expected_abi = "SM100_OUTPUT_LAUNCH_ABI", SM100_OUTPUT_LAUNCH_ABI
                if f16_gemm2(width, activation, "sm100"):
                    abi_attribute, expected_abi = "SM100_F16_LAUNCH_ABI", SM100_F16_LAUNCH_ABI
        else:
            abi_attribute, expected_abi = "LAUNCH_ABI", LAUNCH_ABI
        if activations is None or getattr(launcher, abi_attribute, None) != expected_abi:
            raise CuTeDSLKernelVariantUnavailable(
                f"this fused transition CUBIN library predates launch ABI {expected_abi}"
            )
        # Only pass ab_e4m3 when True so BF16 lookups keep working against libraries compiled before the axis existed.
        operands = {"ab_e4m3": True} if ab_e4m3 else {}
        try:
            config = launcher.make_kernel_config(
                target_sm,
                launcher.DType.BFLOAT16,
                width,
                hidden,
                activations.SILU_GATE if activation == "silu_gate" else activations.RELU,
                persistent,
                **operands,
            )
        except (RuntimeError, TypeError, ValueError) as error:
            raise CuTeDSLKernelVariantUnavailable(
                f"No fused transition CUBIN for SM{target_sm}, width={width}, hidden={hidden}, activation={activation}, "
                f"persistent={persistent}, ab_e4m3={ab_e4m3}"
            ) from error
        self._kernel_library = kernel_library
        self._launcher = launcher
        self._config = config
        spec = config.spec
        self.geometry = (int(spec.tile_m), int(spec.num_threads) // 128, int(spec.layouts))
        """Rows per full tile, warpgroups per CTA and the mask of the ``(tile_wgs, split)`` pairs the image takes."""

    def __call__(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None,
        image: torch.Tensor,
        vec: torch.Tensor,
        output: torch.Tensor,
        n_valid: torch.Tensor | None,
        rows: int,
        n: int,
        n_batch: int,
        eps: float,
        residual: int,
        split: int,
        tile_wgs: int,
    ) -> None:
        library = self._kernel_library
        params = self._launcher.LaunchParams()
        params.x = tensor_flat(library, x)
        if mask is not None:
            params.mask = tensor_flat(library, mask)
        params.image = tensor_flat(library, image)
        params.vec = tensor_s1_d0(library, vec)
        params.output = tensor_flat(library, output)
        if n_valid is not None:
            params.n_valid = tensor_s1_d0(library, n_valid)
        params.rows = rows
        params.n = n
        params.n_batch = n_batch
        params.eps = eps
        params.residual = bool(residual)
        params.split = split
        params.tile_wgs = tile_wgs
        params.stream = current_stream_handle(x)
        self._launcher.launch(self._config, params)
