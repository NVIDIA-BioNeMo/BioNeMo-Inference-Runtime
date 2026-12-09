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
"""Source-or-CUBIN interface for the conditioned transition MLP."""

from __future__ import annotations

import contextlib
import functools
from typing import Any

import torch

from bionemo_ir._torch.utils.kernel import (
    CuTeDSLKernelLibraryError,
    CuTeDSLKernelLibraryExecutable,
    launch_compiled_kernel,
    load_source_module,
    populate_compiled_cache_from_library,
)
from bionemo_ir.dsl_kernels.cute_cache import CuteKernelCache
from bionemo_ir.logger import logger

from . import _config
from ._cubin import ConditionedTransitionMlpCubinExecutable

__all__ = ["ConditionedTransitionMlpCuTe"]


@functools.cache
def _source_available() -> bool:
    """Whether this build carries the kernel source. Checked once: a failed import costs about 10 us a call."""
    try:
        load_source_module(__package__)
    except ImportError:
        return False
    return True


class ConditionedTransitionMlpCuTe(CuteKernelCache):
    """Cached backend for ``a + sigmoid(g) * MLP(sigmoid(gamma) * LayerNorm(a) + beta)``.

    On SM100, SM103, and SM107, each call runs the single-kernel config :func:`._config.choose_config` picks among its
    activation's tiles. On SM120, narrow shapes (``CT128_H256``) run a single fused warp-MMA kernel selected by
    :func:`._config.choose_sm120_single` and wide shapes (``CT768_H1536``) run a 3-stage pipeline selected by
    :func:`._config.choose_sm120_staged`, from source or from packaged CUBINs.

    A call whose kernel this build lacks returns ``None``, so the caller keeps its unfused path; ``CUTEDSL_FORCE_CUBIN``
    does not make that an error, as a library that predates the family has no image to run.

    Args:
        sm_version: The SM whose configs and kernel to use.
    """

    _compiled_cache: dict[tuple, Any] = {}

    def __init__(self, sm_version: int) -> None:
        self._sm_version = sm_version
        # Per (switch, width, hidden, activation, tile/stage): configs that failed to compile or load.
        self._unavailable: set[tuple] = set()
        # Per (device, switch, width, hidden, activation, rows, atoms): the executable(s) of the call's config.
        self._executables: dict[tuple, Any] = {}
        # Per device index: its SM count.
        self._num_sms: dict[int, int] = {}

    def _device_num_sms(self, device: int) -> int:
        num_sms = self._num_sms.get(device)
        if num_sms is None:
            num_sms = self._num_sms[device] = torch.cuda.get_device_properties(device).multi_processor_count
        return num_sms

    def ships(self, width: int, hidden: int, activation: str = "silu_gate") -> bool:
        """Whether this build can run ``(width, hidden, activation)``: from source, or from a packaged CUBIN of every
        config."""
        configs = _config.configs(self._sm_version, width, hidden, activation)
        if not configs:
            return False
        if not self.force_cubin() and _source_available():
            return True
        try:
            if _config.KERNEL_ABIS.get(self._sm_version) == "sm120":
                variant_kind = _config.kernel_variant(self._sm_version, width, hidden)
                if variant_kind == "single":
                    for params in configs.values():
                        self._load_cubin_executable(
                            width, hidden, activation, {}, stage=0, variant=int(params["variant"])
                        )
                elif variant_kind == "staged":
                    for params in configs["stage0"].values():
                        self._load_cubin_executable(
                            width, hidden, "silu_gate", {}, stage=1, variant=int(params["variant"])
                        )
                    for params in configs["stage1"].values():
                        self._load_cubin_executable(
                            width, hidden, activation, {}, stage=2, variant=int(params["variant"])
                        )
                    for params in configs["stage2"].values():
                        self._load_cubin_executable(
                            width, hidden, "silu_gate", {}, stage=3, variant=int(params["variant"])
                        )
                else:
                    return False
                return True
            for params in configs.values():
                self._load_cubin_executable(width, hidden, activation, params)
        except CuTeDSLKernelLibraryError:
            return False
        return True

    def _load_cubin_executable(
        self,
        width: int,
        hidden: int,
        activation: str,
        params: dict[str, int],
        *,
        stage: int = 0,
        variant: int = 0,
    ) -> Any:
        three_way = activation == "silu_gate_3way"
        cond_stage, samples = _config.image_key(params) if params else (False, 0)
        key = (self._sm_version, width, hidden, three_way, cond_stage, samples, stage, variant, "cubin")
        return populate_compiled_cache_from_library(
            ConditionedTransitionMlpCuTe._compiled_cache,
            key,
            "conditioned_transition_mlp",
            lambda library, launcher: ConditionedTransitionMlpCubinExecutable(
                library, launcher, self._sm_version, width, hidden, three_way, cond_stage, samples, stage, variant
            ),
        )

    def _get_or_compile(self, width: int, hidden: int, activation: str, tile: str, force_cubin: bool) -> Any:
        """The SM100 executable of ``activation``'s config ``tile``."""
        params = _config.configs(self._sm_version, width, hidden, activation)[tile]
        if force_cubin or not _source_available():
            return self._load_cubin_executable(width, hidden, activation, params)
        disk_key = (
            "conditioned_transition_mlp_cute_v2",
            self._sm_version,
            width,
            hidden,
            activation,
            *sorted(params.items()),
        )
        executable = ConditionedTransitionMlpCuTe._compiled_cache.get(disk_key) or self.load_from_cache(disk_key)
        if executable is None:
            logger.info(f"CuTeDSL conditioned transition: compiling {activation} {tile} for SM{self._sm_version}")
            source = load_source_module(__package__)
            try:
                executable = source.compile_conditioned_transition_mlp_source(
                    self.compile, params, width, hidden, activation
                )
            except Exception:
                self.release_compile_claim(disk_key)
                raise
            self.save_to_cache(disk_key, executable)
        ConditionedTransitionMlpCuTe._compiled_cache[disk_key] = executable
        return executable

    def _get_or_compile_sm120(
        self,
        width: int,
        hidden: int,
        activation: str,
        stage: int,
        bucket: str,
        params: dict[str, Any],
        force_cubin: bool,
        *,
        num_sms: int,
    ) -> Any:
        """The SM120 executable for ``(stage, bucket)`` (``stage=0`` single, ``1..3`` staged)."""
        variant = int(params["variant"])
        cubin_act = activation if stage in (0, 2) else "silu_gate"
        if force_cubin or not _source_available():
            return self._load_cubin_executable(width, hidden, cubin_act, {}, stage=stage, variant=variant)
        disk_key = (
            "conditioned_transition_mlp_sm120_v4",
            self._sm_version,
            width,
            hidden,
            cubin_act,
            stage,
            ("num_sms", num_sms),
            *sorted(params.items()),
        )
        executable = ConditionedTransitionMlpCuTe._compiled_cache.get(disk_key) or self.load_from_cache(disk_key)
        if executable is None:
            logger.info(
                f"CuTeDSL conditioned transition SM{self._sm_version}: compiling stage={stage} {cubin_act} {bucket}"
            )
            source = load_source_module(__package__)
            try:
                if stage == 0:
                    executable = source.compile_sm120_single_source(
                        self.compile, params, width, hidden, activation, num_sms=num_sms
                    )
                elif stage == 1:
                    executable = source.compile_sm120_stage0_source(self.compile, params, width, num_sms=num_sms)
                elif stage == 2:
                    executable = source.compile_sm120_stage1_source(
                        self.compile, params, width, hidden, activation, num_sms=num_sms
                    )
                elif stage == 3:
                    executable = source.compile_sm120_stage2_source(
                        self.compile, params, width, hidden, num_sms=num_sms
                    )
                else:
                    raise ValueError(f"Unsupported SM120 stage {stage}")
            except Exception:
                self.release_compile_claim(disk_key)
                raise
            self.save_to_cache(disk_key, executable)
        ConditionedTransitionMlpCuTe._compiled_cache[disk_key] = executable
        return executable

    def _executable(self, width: int, hidden: int, activation: str, rows: int, atoms: int, device: int) -> Any:
        """The executable (or 3-tuple of stage executables) for ``(rows, atoms)`` on ``device``, or ``None``."""
        force_cubin = self.force_cubin()
        key = (device, force_cubin, width, hidden, activation, rows, atoms)
        executable = self._executables.get(key)
        if executable is not None:
            return executable

        num_sms = self._device_num_sms(device)
        if _config.KERNEL_ABIS.get(self._sm_version) == "sm120":
            variant_kind = _config.kernel_variant(self._sm_version, width, hidden)
            if variant_kind == "single":
                chosen = _config.choose_sm120_single(self._sm_version, width, hidden, activation, rows, num_sms=num_sms)
                if chosen is None:
                    return None
                tile, params = chosen
                failed = (force_cubin, width, hidden, activation, 0, tile)
                if failed in self._unavailable:
                    return None
                try:
                    executable = self._get_or_compile_sm120(
                        width, hidden, activation, 0, tile, params, force_cubin, num_sms=num_sms
                    )
                except Exception as error:  # noqa: BLE001
                    logger.warning(
                        f"CuTeDSL conditioned transition SM120 {activation} {tile} unavailable; "
                        f"using the unfused path: {error}"
                    )
                    self._unavailable.add(failed)
                    return None
                self._executables[key] = executable
                return executable

            if variant_kind == "staged":
                chosen = _config.choose_sm120_staged(
                    self._sm_version, width, hidden, activation, rows, atoms, num_sms=num_sms
                )
                if chosen is None:
                    return None
                s0_name, s0_params = chosen["stage0"]
                s1_name, s1_params = chosen["stage1"]
                s2_name, s2_params = chosen["stage2"]
                stage_specs = (
                    (1, s0_name, s0_params),
                    (2, s1_name, s1_params),
                    (3, s2_name, s2_params),
                )
                for stage, name, _ in stage_specs:
                    if (force_cubin, width, hidden, activation, stage, name) in self._unavailable:
                        return None
                stage_exes = []
                for stage, name, params in stage_specs:
                    try:
                        exe = self._get_or_compile_sm120(
                            width, hidden, activation, stage, name, params, force_cubin, num_sms=num_sms
                        )
                    except Exception as error:  # noqa: BLE001
                        logger.warning(
                            f"CuTeDSL conditioned transition SM120 stage{stage} {activation} {name} unavailable; "
                            f"using the unfused path: {error}"
                        )
                        self._unavailable.add((force_cubin, width, hidden, activation, stage, name))
                        return None
                    stage_exes.append(exe)
                executable = tuple(stage_exes)
                self._executables[key] = executable
                return executable
            return None

        pairs = num_sms // 2
        configs = _config.configs(self._sm_version, width, hidden, activation)
        samples = next((_config.image_key(params)[1] for params in configs.values() if _config.image_key(params)[1]), 0)
        tile = _config.choose_config(rows, atoms, pairs, samples, configs)
        failed = (force_cubin, width, hidden, activation, tile)
        if failed in self._unavailable:
            return None
        try:
            executable = self._get_or_compile(width, hidden, activation, tile, force_cubin)
        except Exception as error:  # noqa: BLE001 - a kernel this build lacks or cannot compile keeps the caller's path
            logger.warning(
                f"CuTeDSL conditioned transition {activation} {tile} unavailable; using the unfused path: {error}"
            )
            self._unavailable.add(failed)
            return None
        self._executables[key] = executable
        return executable

    def run(
        self,
        x: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        cond: torch.Tensor,
        out: torch.Tensor,
        width: int,
        hidden: int,
        activation: str = "silu_gate",
    ) -> bool:
        """Launch on ``x`` and ``out`` ``[rows, width]`` and ``cond`` ``[atoms, 3 * width]``, which the caller has
        validated; ``False`` when this build has no kernel for the call."""
        device = x.get_device()
        executable = self._executable(width, hidden, activation, x.shape[0], cond.shape[0], device)
        if executable is None:
            return False
        if isinstance(executable, tuple):
            exe0, exe1, exe2 = executable
            rows = x.shape[0]
            u = torch.empty((rows, width), dtype=x.dtype, device=x.device)
            h = torch.empty((rows, hidden), dtype=x.dtype, device=x.device)
            if isinstance(exe0, CuTeDSLKernelLibraryExecutable):
                exe0.launch_stage0(x, cond, u)
                exe1.launch_stage1(u, w1, h)
                exe2.launch_stage2(h, w2, x, cond, out)
                return True
            with contextlib.nullcontext() if device == torch.cuda.current_device() else torch.cuda.device(device):
                launch_compiled_kernel(exe0, x, cond, u)
                launch_compiled_kernel(exe1, u, w1, h)
                launch_compiled_kernel(exe2, h, w2, x, cond, out)
            return True
        if isinstance(executable, CuTeDSLKernelLibraryExecutable):
            executable(x, w1, w2, cond, out)
            return True
        # A source-backed launch takes its stream from the current device; switch only when the operands' differs.
        with contextlib.nullcontext() if device == torch.cuda.current_device() else torch.cuda.device(device):
            launch_compiled_kernel(executable, x, w1, w2, cond, out)
        return True
