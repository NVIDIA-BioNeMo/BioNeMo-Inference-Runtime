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
"""Tile selection and PyTorch reference for the TriMul KF K2 on SM90, SM100/SM103/SM107 and SM120."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from cuda.bindings import driver
from torch._subclasses.fake_tensor import FakeTensor

from bionemo_ir.utils import get_sm_version

from ._config import COUNTER_WORDS, K2Tile, anchors
from .cutedsl import TrimulKFK2CuTe, ab_layout_ok, schedule_fits_i32

_SUPPORTED_DTYPE = torch.bfloat16
#: Token counts must keep every matrix row 16-byte aligned for TMA.
TOKEN_ALIGN = 8
# One backend per SM version, so a process that drives GPUs of different SMs gets each its own configs.
_trimul_kf_k2_instances: dict[int, TrimulKFK2CuTe] = {}
# The dynamic schedule's work counters: (device, stream) for eager launches, (device, stream, capture id) under
# CUDA-graph capture, at most one of each per stream (see work_counter).
_work_counters: dict[tuple[int, ...], torch.Tensor] = {}


def work_counter(device: torch.device) -> torch.Tensor:
    """The work counter of a dynamic K2 launch on ``device``'s current stream: int32 ``[COUNTER_WORDS]``, zero.

    Every launch leaves its counter at zero, so the launches of one stream, which run in order, share one. A launch
    under CUDA-graph capture takes its capture's own counter instead, zeroed by a node ahead of the graph's first
    use of it, so the graph zeroes it on every replay and shares it with no other graph and no eager launch: graphs
    captured on different streams, or in different captures, replay concurrently without racing on it. Replaying
    one graph on two streams at once is unsupported, as it would share the counter, like its activations.

    A capture's counter is one of its graph's intermediates: the graph's memory pool keeps its block for every
    replay. The op holds it only while the capture can still launch K2, and lets it go when its stream starts
    another capture, since a stream captures one sequence at a time. Repeated captures thus hold one counter per
    stream rather than one per graph.
    """
    index = device.index if device.index is not None else torch.cuda.current_device()
    stream = torch._C._cuda_getCurrentRawStream(index)
    key = (index, stream, *_capture_id(stream))
    counter = _work_counters.get(key)
    if counter is None:
        if len(key) > 2:
            for ended in [held for held in _work_counters if len(held) > 2 and held[:2] == key[:2]]:
                del _work_counters[ended]
        counter = _work_counters[key] = torch.zeros(COUNTER_WORDS, dtype=torch.int32, device=device)
    return counter


def _capture_id(stream: int) -> tuple[int, ...]:
    """``(id,)`` of the CUDA-graph capture ``stream`` is in, unique over the process, or ``()``."""
    result, status, capture_id, *_ = driver.cuStreamGetCaptureInfo(driver.CUstream(stream))
    if result != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuStreamGetCaptureInfo failed: {result}")
    return (int(capture_id),) if status == driver.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE else ()


@dataclass(frozen=True)
class TrimulKFK2Op:
    """K2 bound to one hidden width and contraction direction; see :func:`get_trimul_kf_k2_op`.

    A tile on the dynamic schedule claims its work from the :func:`work_counter` of the stream it runs on.
    """

    backend: TrimulKFK2CuTe
    D: int
    outgoing: bool
    _tiles: dict[int, K2Tile] = field(default_factory=dict, init=False, repr=False, compare=False)
    _e4m3_tiles: dict[tuple[int, bool], K2Tile | None] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def select(self, n: int) -> K2Tile:
        """The tile a call over ``n`` tokens on bf16 planes runs."""
        tile = self._tiles.get(n)
        if tile is None:
            selected = self.backend.select(self.D, n, self.outgoing)
            if selected is None:
                raise ValueError(f"trimul KF K2 ships no config for D={self.D}")
            tile = self._tiles[n] = selected[1]
        return tile

    @property
    def offers_e4m3(self) -> bool:
        """Whether the configs name an E4M3 tile for this width and direction at any anchor."""
        entries = anchors(self.backend.sm_version, self.D, self.outgoing) or {}
        return any(tile.ab_dtype == "e4m3" for tiles in entries.values() for tile in tiles)

    @property
    def runs_e4m3(self) -> bool:
        """Whether this build runs an E4M3 tile the configs name for this width and direction. Loads every E4M3
        image the configs name, so that :meth:`e4m3_tile` loads none later; call it outside graph capture."""
        entries = anchors(self.backend.sm_version, self.D, self.outgoing) or {}
        named = dict.fromkeys(tile for tiles in entries.values() for tile in tiles if tile.ab_dtype == "e4m3")
        loaded = [self.backend.supports(self.outgoing, tile) for tile in named]
        return any(loaded)

    def e4m3_tile(self, n: int) -> K2Tile | None:
        """The tile a call over ``n`` tokens on E4M3 planes runs, or ``None`` where it stays on bf16: the anchor
        ``n`` selects names no E4M3 tile, or this build cannot run it."""
        key = (n, self.backend.force_cubin())
        if key not in self._e4m3_tiles:
            selected = self.backend.select(self.D, n, self.outgoing, "e4m3")
            tile = None if selected is None else selected[1]
            self._e4m3_tiles[key] = tile if tile is not None and self.backend.supports(self.outgoing, tile) else None
        return self._e4m3_tiles[key]

    @property
    def transpose_e4m3(self) -> bool:
        """SM90 FP8 WGMMA needs K-major inputs. Ask K1 for unit stride along i for incoming."""
        return not self.outgoing and self.backend.sm_version == 90

    def accepts(self, a: torch.Tensor, b: torch.Tensor) -> bool:
        """Whether a call on channel-major ``a`` and ``b`` ``[B, D, N, N]`` can run."""
        if (
            a.dim() != 4
            or a.dtype not in (torch.bfloat16, torch.float8_e4m3fn)
            or not a.is_cuda
            or isinstance(a, FakeTensor)
        ):
            return False
        B, D, N, N_k = a.shape
        # b shares a's strides, so a's layout check covers both; only b's base address is left to check
        return (
            B > 0
            and D == self.D
            and 0 < N == N_k
            and N % TOKEN_ALIGN == 0
            and b.shape == a.shape
            and b.dtype == a.dtype
            and b.device == a.device
            and not isinstance(b, FakeTensor)
            and get_sm_version(a.device) == self.backend._sm_version
            and b.stride() == a.stride()
            and ab_layout_ok(a.mT if a.dtype == torch.float8_e4m3fn and self.transpose_e4m3 else a)
            and b.data_ptr() % 16 == 0
            and (a.dtype == _SUPPORTED_DTYPE or self.e4m3_tile(N) is not None)
            # A tile covers at least one element. Only larger problems need their exact scheduler counts.
            and (
                a.numel() < 1 << 31
                or schedule_fits_i32(N, B * D, self.select(N) if a.dtype == _SUPPORTED_DTYPE else self.e4m3_tile(N))
            )
        )

    def __call__(
        self, a: torch.Tensor, b: torch.Tensor, pitched: bool = False, scale: torch.Tensor | None = None
    ) -> torch.Tensor:
        """The bf16 product ``[B, D, N, N]`` of K1's ``a`` and ``b``, for the tile tuned for ``N``.

        Args:
            a: bf16 or E4M3 ``[B, D, N, N]`` channel-major operand, dense or a view of K1's padded planes. E4M3
                planes run where :meth:`e4m3_tile` names a tile. Pass ``transpose_ab=True`` to K1 when
                :attr:`transpose_e4m3` holds.
            b: ``a``'s partner, laid out the same way.
            pitched: Write the product's rows at ``a``'s row pitch ``P``, channels ``N`` rows apart: a
                ``[B, D, N, N]`` view of a ``[B, D, N, P]`` buffer, whose rows start on 128-byte lines when
                K1 pads its planes. Only a K3 that reads a pitched product takes it (``reads_pitch``).
                Dense otherwise.
            scale: For E4M3 planes, fp32 ``[D]`` contiguous on ``a``'s device: channel ``d``'s product is
                ``scale[d]`` times the contraction of the stored planes (``TrimulKFInputFold.prod_scale``).
                ``None`` for bf16 planes.
        """
        if not self.accepts(a, b):
            raise ValueError(
                f"trimul KF K2 needs non-empty bf16 (or, where E4M3 tiles ship, E4M3) CUDA a and b [B, {self.D}, N, "
                f"N] with N a multiple of {TOKEN_ALIGN}, dense or K1's padded planes (same strides, unit stride along i "
                "for incoming SM90 E4M3 or j otherwise, "
                "row pitch and plane stride whole 16-byte multiples)"
            )
        N = a.shape[2]
        if a.dtype == _SUPPORTED_DTYPE:
            if scale is not None:
                raise ValueError("trimul KF K2 takes a product scale for E4M3 planes only")
            tile = self.select(N)
        else:
            if (
                scale is None
                or scale.shape != (self.D,)
                or scale.dtype != torch.float32
                or scale.device != a.device
                or isinstance(scale, FakeTensor)
                or not scale.is_contiguous()
            ):
                raise ValueError(f"trimul KF K2 on E4M3 planes needs a contiguous fp32 scale [{self.D}] beside them")
            tile = self.e4m3_tile(N)
            if self.transpose_e4m3:
                a, b = a.mT, b.mT
        return self._run_selected(a, b, tile, pitched, scale)

    def _run_selected(
        self, a: torch.Tensor, b: torch.Tensor, tile: K2Tile, pitched: bool, scale: torch.Tensor | None
    ) -> torch.Tensor:
        """Contract K1's physical planes with the selected tile and its matching product scale."""
        counter = work_counter(a.device) if tile.dynamic else None
        pitch = a.stride(2) if pitched else a.shape[2]
        return self.backend.run(a, b, self.outgoing, tile, pitch, counter, scale)


def get_trimul_kf_k2_op(dtype: torch.dtype | None, hidden_dim: int, outgoing: bool) -> TrimulKFK2Op | None:
    """Return K2 when this build ships it for ``hidden_dim`` and the direction on the current GPU, else ``None``.

    SM90, SM100, SM103, SM107 and SM120 can run it from source or packaged CUBINs. A source-free build or
    ``CUTEDSL_FORCE_CUBIN=1`` requires every BF16 tile and fallback. E4M3 images are optional.
    """
    if dtype != _SUPPORTED_DTYPE or not torch.cuda.is_available():
        return None
    major, minor = torch.cuda.get_device_capability()
    sm_version = major * 10 + minor
    backend = _trimul_kf_k2_instances.get(sm_version)
    if backend is None:
        backend = _trimul_kf_k2_instances.setdefault(sm_version, TrimulKFK2CuTe(sm_version))
    if not backend.ships(hidden_dim, outgoing):
        return None
    return TrimulKFK2Op(backend, hidden_dim, outgoing)
