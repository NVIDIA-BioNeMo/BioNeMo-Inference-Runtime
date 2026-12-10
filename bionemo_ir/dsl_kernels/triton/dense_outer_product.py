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
"""Bounded two-stage half-precision outer product projection."""

from functools import cache
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from bionemo_ir.dsl_kernels.triton_cache import CachedKernel, TritonKernelCache

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)
_SUPPORTED_CZ = (128, 256)
# Sequence offsets at or past this many elements need 64-bit indexing.
_INDEX_LIMIT = 2**31


class _GemmTile(NamedTuple):
    """Tile and pipeline of one of the two GEMM kernels."""

    BM: int
    BN: int
    BK: int
    num_warps: int
    num_stages: int


class _OpmTuning(NamedTuple):
    """Kernel tiles and row chunking for one SM version."""

    #: Contraction tile: rows ``(i, c)`` x columns ``(j, d)`` x sequences.
    contract: _GemmTile
    #: Projection tile for ``C_z`` 128.
    project_128: _GemmTile
    #: Projection tile for ``C_z`` 256.
    project_256: _GemmTile
    #: Rows of ``a`` per contraction; bounds the intermediate to ``[chunk, J, 1024]``.
    chunk: int
    #: One group of the contraction's row blocks may hold ``L2 / group_l2_divisor`` bytes of ``a`` (0: the plain 2D
    #: grid). A group sweeps every column block before the next starts, so when a chunk's ``a`` outgrows L2 a wave of
    #: CTAs shares its slabs there instead of streaming all of ``a`` from DRAM once per column block; when it fits,
    #: the group spans every row block and the order is the plain grid's.
    group_l2_divisor: int = 0
    #: Minimum per-chunk L2-fit target for MSA depths up to :attr:`small_s` (0: always :attr:`chunk`). When a
    #: :attr:`chunk`-row intermediate outgrows L2, :meth:`rows_per_chunk` floors its L2-fit target at this value and
    #: then splits ``rows_i`` equally across ``ceil(rows_i / fit)`` launches.
    small_chunk: int = 0
    small_s: int = 0
    small_l2_share: float = 1.0

    def rows_per_chunk(self, sequences: int, rows_i: int, cols_j: int, itemsize: int, l2_bytes: int) -> int:
        """Return the chunk size for MSA depth ``sequences`` and an ``[I, J]`` pair of ``itemsize``-byte elements.

        A shallow MSA's contraction is too short to hide the ``[chunk, J, 1024]`` intermediate's round trip
        through DRAM, so the chunk shrinks until the intermediate stays in L2. One that already fits keeps the
        default chunk, which launches the fewest kernels. Otherwise :attr:`small_chunk` floors only the L2-fit
        target ``fit``; equal partitioning across ``ceil(rows_i / fit)`` launches can return fewer than
        :attr:`small_chunk` rows and, when the launch count exceeds ``fit``, the final launch can still take a
        smaller tail.
        """
        if not self.small_chunk or sequences > self.small_s:
            return self.chunk
        row_bytes = cols_j * 1024 * itemsize
        if min(self.chunk, rows_i) * row_bytes <= l2_bytes:
            return self.chunk
        fit = max(self.small_chunk, min(self.chunk, int(l2_bytes * self.small_l2_share) // row_bytes))
        return -(-rows_i // -(-rows_i // fit))

    def project(self, c_z: int) -> _GemmTile:
        """Return the projection tile for output width ``c_z`` (128 or 256)."""
        return self.project_256 if c_z == 256 else self.project_128


_DEFAULT_TILE = _GemmTile(BM=128, BN=128, BK=64, num_warps=8, num_stages=3)
#: SM versions without an entry in :data:`_TUNING`.
_DEFAULT_TUNING = _OpmTuning(contract=_DEFAULT_TILE, project_128=_DEFAULT_TILE, project_256=_DEFAULT_TILE, chunk=256)
_SM100_TUNING = _OpmTuning(
    contract=_GemmTile(BM=128, BN=256, BK=32, num_warps=4, num_stages=4),
    project_128=_GemmTile(BM=128, BN=128, BK=64, num_warps=4, num_stages=3),
    project_256=_GemmTile(BM=256, BN=256, BK=32, num_warps=8, num_stages=5),
    chunk=256,
)
# B300 (148 SMs) at the 17 benchmark samples' pair sizes (N=32-1736) and the four tuned depths, under CUDA-graph
# replay with the SM clock locked at 1500 MHz: 384-row chunks run 1-14% faster from N=336 up, within 1.3% of
# 512-row chunks for a quarter less transient intermediate. Calls of N <= 256 fit one chunk either way, so they
# keep SM100's timing, and there the projection tiles stay 9-42% behind the best ones (128x256x64 at C_z=256,
# 128x128x64 at C_z=128, 8 warps): chunking cannot change that, and the table holds one projection per C_z.
_SM103_TUNING = _SM100_TUNING._replace(chunk=384)
# RTX PRO 6000 Blackwell Server (188 SMs, 128 MiB L2) and RTX PRO 4000 Blackwell SFF (70 SMs, 48 MiB L2, 70 W), both
# with 99 KiB of shared memory per block, on BioIR's Boltz, OpenFold and Protenix OPM layers at S=64-4096 and
# N=256-512 (the PRO 6000 also at N=32-1024), C_z 128 and 256, BF16, under CUDA-graph replay, each choice read
# against the default in turn:
# - a 128x256x32 contraction tile (72 KiB, one CTA per SM) reads ``a`` half as often per FLOP as 128x128x64:
#   1.03-1.18x on every PRO 4000 sample and 0.97-1.06x on the PRO 6000; 128x128x32 (two CTAs per SM),
#   256x128x32, 4 stages and BK=64 were no faster on the PRO 4000;
# - grouping row blocks within a third of L2 keeps a wave's slabs of ``a`` in L2 once ``a``'s chunk outgrows it:
#   1.27-1.40x at S=4096 on the PRO 4000, and 0.98-1.03x on the PRO 6000, whose L2 holds them anyway;
# - up to S=512 the contraction is too short to hide the intermediate's round trip through DRAM, so an
#   intermediate that outgrows L2 splits into the fewest equal chunks within 5/8 of it, leaving the rest to the
#   operands: 1.04-1.56x at N=257-1024 on the PRO 6000, where 7/8 and 1/2 of L2 ran 5% slower and 3/4 no faster.
#   The PRO 4000's fixed 16-row chunks (1.2-1.6x there) left the PRO 6000's projection grid a third full:
#   0.23-0.77x;
# - a 64x256x32 projection tile spans C_z=256, so it reads the intermediate once instead of twice, yet launches as
#   many CTAs as 128x128x64 on small calls: 1.01-1.22x from N=128 up on the PRO 6000 and 0.97-0.99x below, where
#   128x256x32 (1.07-1.14x at S=64-512 on the PRO 4000) ran 0.56-0.63x.
# This table on the PRO 6000 at N=32-1024 in BF16 and FP16, over the default tiles: 1.16x geomean, 0.94x worst
# sample (1.5 us at N=32). The PRO 4000 has not run the equal chunks or the 64x256x32 projection.
_SM120_TUNING = _DEFAULT_TUNING._replace(
    contract=_GemmTile(BM=128, BN=256, BK=32, num_warps=8, num_stages=3),
    project_256=_GemmTile(BM=64, BN=256, BK=32, num_warps=4, num_stages=3),
    group_l2_divisor=3,
    small_chunk=16,
    small_s=512,
    small_l2_share=0.625,
)
#: Tuned SM versions. Constants are per SM, so one entry serves every SM count of that version.
_TUNING: dict[int, _OpmTuning] = {
    # B200 (148 SMs), Protenix (C_z=256) and OpenFold3 (C_z=128) MSA-module shapes, N=384-1536 tokens,
    # S=101-597 sequences, under CUDA-graph replay: 1.3-1.6x over the default in bf16 and fp16, same
    # bits. The contraction's K loop is only S long, so it is latency bound; the 4-warp 128x256 tile
    # keeps two CTAs per SM and, of every tile enumerated at S=64-1024, was the fastest from S=134 up
    # and within 5% of it below. A projection tile spanning C_z reads the intermediate once instead of
    # once per 128 output channels. The chunk stays at 256 rows: 384 rows ran 2-4% faster but need 1.5x
    # the transient intermediate.
    100: _SM100_TUNING,
    103: _SM103_TUNING,
    120: _SM120_TUNING,
}


def _tuning(sm_version: int) -> _OpmTuning:
    """Return the tuning for ``major * 10 + minor``; untuned versions keep the default."""
    return _TUNING.get(sm_version, _DEFAULT_TUNING)


@cache
def _l2_bytes(device: int) -> int:
    """Return the L2 cache size of the CUDA device index in bytes."""
    return torch.cuda.get_device_properties(device).L2_cache_size


@cache
def _sm_version(device: int) -> int:
    """Return ``major * 10 + minor`` for the CUDA device index."""
    major, minor = torch.cuda.get_device_capability(device)
    return major * 10 + minor


@triton.jit(do_not_specialize=["OFFSET", "S", "I", "J", "ROWS", "GROUP"])
def opm_contract(
    A,
    B,
    Z,
    OFFSET: tl.int32,
    S: tl.int32,
    I: tl.int32,
    J: tl.int32,
    ROWS: tl.int32,
    GROUP: tl.int32,
    WIDE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUPED: tl.constexpr,
):
    """Write ``Z[r, j, c * 32 + d] = sum_s A[s, OFFSET + r, c] * B[s, j, d]`` for ``r < ROWS``.

    Without ``GROUPED`` the 2D grid sets the tile order and ``GROUP`` is unused; with it a 1D grid walks ``GROUP``
    row blocks at a time.
    """
    if GROUPED:
        pid = tl.program_id(0)
        row_blocks = tl.cdiv(ROWS * 32, BM)
        group = tl.minimum(GROUP, row_blocks)
        width = group * tl.cdiv(J * 32, BN)
        first = pid // width * group
        size = tl.minimum(row_blocks - first, group)
        m = (first + pid % width % size) * BM + tl.arange(0, BM)
        n = (pid % width // size) * BN + tl.arange(0, BN)
    else:
        m = tl.program_id(0) * BM + tl.arange(0, BM)
        n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    if WIDE:
        k = k.to(tl.int64)
    acc = tl.zeros((BM, BN), tl.float32)
    # Whole sequence tiles skip the sequence mask; the tail tile applies it.
    for start in range(S // BK):
        rows = start * BK + k
        a = tl.load(A + rows[None, :] * I * 32 + (m[:, None] + OFFSET * 32), m[:, None] < ROWS * 32, other=0)
        b = tl.load(B + rows[:, None] * J * 32 + n[None, :], n[None, :] < J * 32, other=0)
        acc = tl.dot(a, b, acc)
    if S % BK != 0:
        rows = S // BK * BK + k
        a = tl.load(
            A + rows[None, :] * I * 32 + (m[:, None] + OFFSET * 32),
            (rows[None, :] < S) & (m[:, None] < ROWS * 32),
            other=0,
        )
        b = tl.load(B + rows[:, None] * J * 32 + n[None, :], (rows[:, None] < S) & (n[None, :] < J * 32), other=0)
        acc = tl.dot(a, b, acc)
    pairs = (m[:, None] // 32 * J + n[None, :] // 32).to(tl.int64)
    offsets = pairs * 1024 + m[:, None] % 32 * 32 + n[None, :] % 32
    tl.store(Z + offsets, acc, (m[:, None] < ROWS * 32) & (n[None, :] < J * 32))


@triton.jit(do_not_specialize=["OFFSET", "J", "ROWS"])
def opm_project(
    Z,
    W,
    MASK,
    BIAS,
    OUT,
    OFFSET: tl.int32,
    J: tl.int32,
    ROWS: tl.int32,
    CZ: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BEFORE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """Project ``ROWS * J`` intermediate rows to ``CZ`` channels and normalize by ``MASK``."""
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    rows = m.to(tl.int64) * 1024
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(1024 // BK):
        cols = start * BK + k
        z = tl.load(Z + rows[:, None] + cols[None, :], m[:, None] < ROWS * J, other=0)
        w = tl.load(W + n[None, :] * 1024 + cols[:, None])
        acc = tl.dot(z, w, acc)
    pairs = OFFSET.to(tl.int64) * J + m
    mask = tl.load(MASK + pairs, m < ROWS * J, other=1)
    inv = tl.div_rn(1.0, mask)
    if BEFORE:
        if HAS_BIAS:
            acc = tl.fma(acc, inv[:, None], tl.load(BIAS + n)[None, :].to(tl.float32))
        else:
            acc = acc * inv[:, None]
    else:
        if HAS_BIAS:
            acc = acc + tl.load(BIAS + n)[None, :].to(tl.float32)
        acc = acc * inv[:, None]
    tl.store(OUT + pairs[:, None] * CZ + n[None, :], acc, m[:, None] < ROWS * J)


class FusedOPM(TritonKernelCache):
    """Contraction and projection kernels for one dtype, output width, epilogue, index width, and tuning."""

    def __init__(
        self,
        dtype: torch.dtype,
        c_z: int,
        has_bias: bool,
        before: bool,
        wide: bool,
        tuning: _OpmTuning,
    ) -> None:
        """Compile the contraction and projection for one launch configuration.

        Args:
            dtype: Operand and output dtype, either fp16 or bf16.
            c_z: Output width, either 128 or 256.
            has_bias: Whether the projection adds a bias.
            before: Whether normalization precedes the projection.
            wide: Whether sequence offsets need 64-bit indexing.
            tuning: GEMM tiles and row chunk size for this device.
        """
        self.tuning = tuning
        contract, project = tuning.contract, tuning.project(c_z)
        self.contract = self.compile_for_dtypes(
            opm_contract,
            dtypes=[dtype],
            make_dummy_args=lambda dtype: (
                *(torch.empty(1, device="cuda", dtype=dtype) for _ in range(3)),
                2,
                2,
                2,
                2,
                2,
                2,
            ),
            grid=(0,),
            WIDE=wide,
            BM=contract.BM,
            BN=contract.BN,
            BK=contract.BK,
            GROUPED=tuning.group_l2_divisor > 0,
            num_warps=contract.num_warps,
            num_stages=contract.num_stages,
        )[dtype]
        self.project = self.compile_for_dtypes(
            opm_project,
            dtypes=[dtype],
            make_dummy_args=lambda dtype: (
                torch.empty(1, device="cuda", dtype=dtype),
                torch.empty(1, device="cuda", dtype=dtype),
                torch.empty(1, device="cuda", dtype=torch.float32),
                torch.empty(1, device="cuda", dtype=dtype),
                torch.empty(1, device="cuda", dtype=dtype),
                2,
                2,
                2,
            ),
            grid=(0,),
            CZ=c_z,
            HAS_BIAS=has_bias,
            BEFORE=before,
            BM=project.BM,
            BN=project.BN,
            BK=project.BK,
            num_warps=project.num_warps,
            num_stages=project.num_stages,
            enable_fp_fusion=False,
        )[dtype]


@cache
def _cached_kernels(device: int, dtype: torch.dtype, c_z: int, has_bias: bool, before: bool, wide: bool) -> FusedOPM:
    """Cache compiled kernels by device, dtype, output width, epilogue, and index width."""
    with torch.cuda.device(device):
        return FusedOPM(dtype, c_z, has_bias, before, wide, _tuning(_sm_version(device)))


def _aligned(tensor: torch.Tensor) -> torch.Tensor:
    tensor = tensor.contiguous()
    # Cached CUBINs assume aligned tensor pointers.
    return tensor.clone() if tensor.data_ptr() % 16 else tensor


def _launch(
    kernel: CachedKernel,
    grid: tuple[int, int],
    tensors: tuple[torch.Tensor, ...],
    scalars: tuple[int, ...],
    constexprs: tuple[int | bool, ...],
) -> None:
    if kernel.driver is not None:
        kernel.driver.launch_with((*(tensor.data_ptr() for tensor in tensors), *scalars), *grid)
    else:
        kernel.launch(grid, *tensors, *scalars, *constexprs)


def dense_outer_product(
    a: torch.Tensor,
    b: torch.Tensor,
    num_mask: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    norm_before: bool,
) -> torch.Tensor:
    """Contract half-precision ``[B, S, I, 32]`` and ``[B, S, J, 32]`` inputs and project to ``C_z`` channels.

    An intermediate in the input dtype preserves the fused kernel's rounding boundary.

    Args:
        a: Left input ``[B, S, I, 32]``, BF16 or FP16.
        b: Right input ``[B, S, J, 32]`` in ``a``'s dtype.
        num_mask: Normalization counts ``[B, I, J]``, read as FP32.
        weight: Projection ``[C_z, 1024]`` in ``a``'s dtype, with ``C_z`` 128 or 256.
        bias: Optional projection bias ``[C_z]`` in ``a``'s dtype.
        norm_before: Normalize before adding the bias instead of after.

    Returns:
        ``[B, I, J, C_z]`` in ``a``'s dtype.

    Raises:
        ValueError: The operands fall outside this contract.
    """
    batch, sequences, rows_i, channels = a.shape
    cols_j = b.shape[2]
    c_z = weight.shape[0]
    operands = (a, b, weight) if bias is None else (a, b, weight, bias)
    if (
        not a.is_cuda
        or channels != 32
        or b.shape != (batch, sequences, cols_j, 32)
        or c_z not in _SUPPORTED_CZ
        or weight.shape != (c_z, 1024)
        or (bias is not None and bias.shape != (c_z,))
        or num_mask.shape != (batch, rows_i, cols_j)
        or a.dtype not in _SUPPORTED_DTYPES
        or any(tensor.dtype != a.dtype for tensor in operands)
        or any(tensor.device != a.device for tensor in (*operands, num_mask))
    ):
        raise ValueError("dense_outer_product takes BF16 or FP16 [B, S, I, 32] x [B, S, J, 32] with C_z in (128, 256)")
    a, b = _aligned(a), _aligned(b)
    num_mask = num_mask.to(torch.float32).contiguous()
    weight = _aligned(weight)
    has_bias = bias is not None
    bias = _aligned(bias) if has_bias else weight
    output = torch.empty((batch, rows_i, cols_j, c_z), device=a.device, dtype=a.dtype)
    if output.numel() == 0:
        return output
    wide = sequences * max(rows_i, cols_j) * 32 >= _INDEX_LIMIT
    with torch.cuda.device(a.device):
        kernels = _cached_kernels(a.device.index, a.dtype, c_z, has_bias, norm_before, wide)
        contract, project = kernels.tuning.contract, kernels.tuning.project(c_z)
        grouped = kernels.tuning.group_l2_divisor > 0
        l2_bytes = _l2_bytes(a.device.index) if grouped or kernels.tuning.small_chunk else 0
        # Row blocks whose ``a`` slabs fit the group's L2 budget; past every row block the order is the plain grid's.
        group = 0
        if grouped:
            slab = contract.BM * max(sequences, 1) * a.element_size()
            group = max(1, l2_bytes // kernels.tuning.group_l2_divisor // slab)
        rows_chunk = kernels.tuning.rows_per_chunk(sequences, rows_i, cols_j, a.element_size(), l2_bytes)
        chunk = min(rows_chunk, rows_i)
        intermediate = torch.empty((chunk, cols_j, 1024), device=a.device, dtype=a.dtype)
        for index in range(batch):
            contract_args = (a[index], b[index], intermediate)
            project_args = (intermediate, weight, _aligned(num_mask[index]), bias, output[index])
            for offset in range(0, rows_i, chunk):
                rows = min(chunk, rows_i - offset)
                blocks = (triton.cdiv(rows * 32, contract.BM), triton.cdiv(cols_j * 32, contract.BN))
                _launch(
                    kernels.contract,
                    (blocks[0] * blocks[1], 1) if grouped else blocks,
                    contract_args,
                    (offset, sequences, rows_i, cols_j, rows, group),
                    (wide, contract.BM, contract.BN, contract.BK, grouped),
                )
                _launch(
                    kernels.project,
                    (triton.cdiv(rows * cols_j, project.BM), c_z // project.BN),
                    project_args,
                    (offset, cols_j, rows),
                    (c_z, has_bias, norm_before, project.BM, project.BN, project.BK),
                )
    return output
