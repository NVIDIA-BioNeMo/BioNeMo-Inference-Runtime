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
"""Weight pack, PyTorch reference and op for the SM90 and SM100 transition with its LayerNorm."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from ..trimul_kf_k3.ops import centre_rows_bf16
from . import _config
from ._config import ACTIVATIONS
from .cutedsl import TransitionMlpWNormCuTe

__all__ = [
    "ACTIVATIONS",
    "MAX_BATCH",
    "MAX_ROWS",
    "TransitionMlpWNormOp",
    "TransitionMlpWNormPack",
    "get_transition_mlp_w_norm_op",
    "pack_weights",
    "transition_mlp_w_norm_reference",
]

_SUPPORTED_DTYPE = torch.bfloat16
#: The kernel builds its tile table for at most this many pair maps in one launch.
MAX_BATCH = 64
#: Rows are int32 in the kernel's tile arithmetic, with a tile of headroom: ``rows < 2**31 - 256``.
MAX_ROWS = 2**31 - 257
#: Per activation and width: hidden units per chunk and W2 slots per chunk of the kernel's weight stream, as the
#: kernel's ``TILING`` holds them; W1 takes as many slots per chunk for each of its row blocks.
IMAGE_LAYOUT = {
    "relu": {384: (64, 2), 256: (128, 4), 128: (128, 1), 64: (64, 1)},
    "silu_gate": {512: (64, 2), 256: (64, 2), 128: (128, 1), 64: (64, 1)},
}
#: W1 row blocks per hidden unit, per activation: SwiGLU's ``value`` rows, then its ``gate`` rows.
_W1_BLOCKS = {"relu": 1, "silu_gate": 2}
#: Per activation, up to this width the kernel reads z from registers as GEMM 1's A fragments, and W1's columns
#: follow their order (:func:`_a_fragment_order`); the kernel's ``A_REGS_WIDTH`` is the same.
A_REGS_WIDTH = {"relu": 128}
#: Per activation, the widths the SM100 kernel takes. Its image is W1' and then W2, both row-major: it loads them
#: by tensor maps, which swizzle them into shared memory.
SM100_WIDTHS = {"relu": (64, 128, 256, 384), "silu_gate": (64, 128, 256, 512)}
#: Per activation, the widths the SM120 kernel takes (row-major W1' followed by W2 via TMA).
SM120_WIDTHS = {"relu": (64, 128, 256, 384), "silu_gate": (64, 128, 256, 512)}
# The kernel bulk-copies z and the weight image and stores the output 16 bytes at a time.
_ALIGNMENT_BYTES = 16
# fp16's largest finite value, where an fp16 GEMM2's hidden activations and released updates saturate.
_F16_MAX = torch.finfo(torch.float16).max
# One backend per SM version, so a process that drives GPUs of different SMs gets each its own configs.
_transition_mlp_w_norm_instances: dict[int, TransitionMlpWNormCuTe] = {}
# SM version per CUDA device index, read once: an op runs only on devices of its backend's SM.
_device_sms: dict[int, int] = {}


def _device_sm(device: torch.device) -> int:
    """The SM version of the CUDA ``device``."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    sm = _device_sms.get(index)
    if sm is None:
        major, minor = torch.cuda.get_device_capability(index)
        sm = _device_sms[index] = major * 10 + minor
    return sm


def _permuted_channel(n: torch.Tensor) -> torch.Tensor:
    """The output channel in row ``n`` of the packed W2.

    A WGMMA accumulator gives a thread the columns ``8 v + 2 (t % 4) + e`` of each 32-column group; in this order
    they are 8 consecutive channels, which the kernel reads and stores 16 bytes at a time.
    """
    return (n & ~31) | (((n >> 1) & 3) << 3) | (((n >> 3) & 3) << 1) | (n & 1)


def _kmajor_slabs(m: torch.Tensor) -> torch.Tensor:
    """``m`` ``[..., R, K]`` in WGMMA's K-major shared-memory layout, flattened over its last two dimensions.

    Slabs of ``S / 2`` columns, ``S`` the widest swizzle the columns allow: 128 bytes for whole 64-column slabs, else
    one slab of ``2 K`` bytes (64 or 32). Row ``n`` of a slab starts at ``n S``; its 16-byte unit ``c`` sits at
    ``c ^ ((n S / 128) mod (S / 16))``.
    """
    *lead, rows, cols = m.shape
    width = 128 if cols % 64 == 0 else 2 * cols
    per_slab, units = width // 2, width // 16
    device = m.device
    slab = torch.arange(cols // per_slab, device=device).view(-1, 1, 1, 1)
    n = torch.arange(rows, device=device).view(1, -1, 1, 1)
    pos = torch.arange(units, device=device).view(1, 1, -1, 1)
    e = torch.arange(8, device=device).view(1, 1, 1, -1)
    col = slab * per_slab + 8 * (pos ^ ((n * width >> 7) & (units - 1))) + e
    return m[..., n.expand_as(col), col].reshape(*lead, rows * cols)


def _a_fragment_order(width: int, device: torch.device) -> torch.Tensor:
    """The channel at each K position of GEMM 1 when its A operand comes from the threads' own channels.

    K-step ``2 u + h`` holds channels ``32 u + 8 q + 4 h + (0, 1)`` at fragment columns ``2 q + (0, 1)`` and
    ``32 u + 8 q + 4 h + (2, 3)`` at ``2 q + 8 + (0, 1)``, for each quad lane ``q``.
    """
    k = torch.arange(width, device=device)
    step, col = k // 16, k % 16
    return 32 * (step // 2) + 8 * ((col % 8) // 2) + 4 * (step % 2) + 2 * (col // 8) + col % 2


def _weight_image(w1_rows: torch.Tensor, w2: torch.Tensor, activation: str) -> torch.Tensor:
    """bf16 ``[(blocks + 1) * C * H]``: W1' and W2 in the order and shared-memory layout the kernel consumes them.

    ``w1_rows`` is ``[blocks * H, C]``, its row blocks one after the other. Per hidden chunk ``j`` of ``hc`` units
    (:data:`IMAGE_LAYOUT`), equal ring slots: the chunk's W1' rows (``hc`` of each block, block by block) split along
    C into ``blocks * w2_slots`` slots, then W2's permuted rows split along the chunk's hidden columns into
    ``w2_slots`` slots, each slot in :func:`_kmajor_slabs` layout.
    """
    width, hidden = w2.shape
    hidden_chunk, w2_slots = IMAGE_LAYOUT[activation][width]
    blocks = _W1_BLOCKS[activation]
    chunks, w1_slots = hidden // hidden_chunk, blocks * w2_slots
    if width <= A_REGS_WIDTH.get(activation, 0):
        w1_rows = w1_rows[:, _a_fragment_order(width, w1_rows.device)]
    if activation == "silu_gate" and width == 512:
        # 2-WG split-N/split-H: each warpgroup owns half of a hidden chunk's value and gate rows
        # ([val_0..31, gate_0..31] for WG0, then [val_32..63, gate_32..63] for WG1) so each warpgroup reads a
        # contiguous 64-row half of every W1 slot with zero redundant GEMM 1 compute.
        w1_chunks = (
            w1_rows.view(blocks, chunks, 2, hidden_chunk // 2, width)
            .permute(1, 2, 0, 3, 4)
            .reshape(chunks, blocks * hidden_chunk, w1_slots, width // w1_slots)
            .transpose(1, 2)
        )
    else:
        w1_chunks = (
            w1_rows.view(blocks, chunks, hidden_chunk, width)
            .transpose(0, 1)
            .reshape(chunks, blocks * hidden_chunk, w1_slots, width // w1_slots)
            .transpose(1, 2)
        )
    channels = _permuted_channel(torch.arange(width, device=w2.device))
    w2_chunks = w2[channels].view(width, chunks, w2_slots, hidden_chunk // w2_slots).permute(1, 2, 0, 3)
    return torch.cat([_kmajor_slabs(w1_chunks), _kmajor_slabs(w2_chunks)], dim=1).reshape(-1).contiguous()


def _kmajor_slabs_e4m3(m: torch.Tensor) -> torch.Tensor:
    """``m`` ``[..., R, K]`` (uint8 view of E4M3FN) in WGMMA's K-major shared-memory layout (128-byte slabs when
    ``K % 128 == 0``, else 64-byte slab for ``K == 64``), flattened over its last two dimensions."""
    *lead, rows, cols = m.shape
    width = 128 if cols % 128 == 0 else cols
    units = width // 16
    device = m.device
    slab = torch.arange(cols // width, device=device).view(-1, 1, 1, 1)
    n = torch.arange(rows, device=device).view(1, -1, 1, 1)
    pos = torch.arange(units, device=device).view(1, 1, -1, 1)
    e = torch.arange(16, device=device).view(1, 1, 1, -1)
    col = slab * width + 16 * (pos ^ ((n * width >> 7) & (units - 1))) + e
    return m[..., n.expand_as(col), col].reshape(*lead, rows * cols)


def _weight_image_e4m3(w1_e4m3_u8: torch.Tensor, w2_e4m3_u8: torch.Tensor, activation: str) -> torch.Tensor:
    """bf16 view ``[C * H]``: byte-packed E4M3 W1' and E4M3 W2 in the order and K-major shared-memory layout the SM90
    E4M3 kernel consumes them. Within each 16-column hidden block, W2's columns are permuted to match GEMM 1's lane
    register layout packed into GEMM 2's ``m64nNk32`` RS-WGMMA A fragments."""
    width, hidden = w2_e4m3_u8.shape
    hidden_chunk, w2_slots = IMAGE_LAYOUT[activation][width]
    chunks = hidden // hidden_chunk
    p1 = w2_slots // 2
    p2 = w2_slots // 2
    w1_chunks = w1_e4m3_u8.view(chunks, hidden_chunk, p1, width // p1).transpose(1, 2)
    channels = _permuted_channel(torch.arange(width, device=w2_e4m3_u8.device))
    col_perm = torch.arange(16, device=w2_e4m3_u8.device).view(2, 4, 2).transpose(0, 1).reshape(-1)
    w2_perm = w2_e4m3_u8[channels].view(width, hidden // 16, 16)[:, :, col_perm].reshape(width, hidden)
    w2_chunks = w2_perm.view(width, chunks, p2, hidden_chunk // p2).permute(1, 2, 0, 3)
    w1_bytes = _kmajor_slabs_e4m3(w1_chunks)
    w2_bytes = _kmajor_slabs_e4m3(w2_chunks)
    return torch.cat([w1_bytes, w2_bytes], dim=1).reshape(-1).contiguous().view(_SUPPORTED_DTYPE)


@dataclass(frozen=True)
class TransitionMlpWNormPack:
    """A transition's weights as the fused kernel reads them; see :func:`pack_weights`.

    Attributes:
        image: bf16 packed W1 and W2. SM90 holds ``(blocks + 1) * width * hidden`` elements in its shared-memory
            order, with permuted W2 rows (or ``width * hidden`` bf16-viewed elements when ``ab_dtype == "e4m3"``,
            packing both E4M3 W1 and E4M3 W2). Blackwell holds three ``width * hidden`` matrices in BF16:
            ReLU stores its folded W1 and a rounding correction as ``[hidden, 2 * width]``, then row-major W2;
            SwiGLU stores its value and gate rows as ``[2 * hidden, width]``, then W2. The correction accumulates
            into the same FP32 GEMM1 tile. On SM100 with ``ab_dtype == "e4m3"``, ``image`` holds ``width * hidden``
            bf16-viewed elements packing row-major E4M3 W1 bytes followed by row-major E4M3 W2 bytes.
        vec: fp32 ``[blocks * hidden + width]`` in BF16: ``b1 + W1 beta`` (SwiGLU: the value half, then the gate half
            halved), then ``b2``. With ``ab_dtype == "e4m3"``:
            - SM90 stores ``[2 * hidden + width + 2]`` interleaving ``(b1'[2k], b1'[2k+1], s_w1[2k], s_w1[2k+1])``
              followed by ``b2`` and ``(s_w2, 1 / s_w2)`` (1,922 floats for C=384, H=768).
            - SM100 stores ``[2 * hidden + 2 * width]`` ordered as ``[b1_eq, s_w1, b2, s_w2]``
              (2,304 floats for C=384, H=768).
        width: Feature width ``C``.
        hidden: Hidden width ``H``.
        activation: ``"relu"`` or ``"silu_gate"``.
        kernel_abi: The kernel whose image layout ``image`` holds: ``"sm90"`` (above), or ``"sm100"``, where W1' and
            W2 are row-major and W2's rows keep their order.
        ab_dtype: GEMM operand type (``"bf16"`` or ``"e4m3"``).
    """

    image: torch.Tensor
    vec: torch.Tensor
    width: int
    hidden: int
    activation: str = "relu"
    kernel_abi: str = "sm90"
    ab_dtype: str = "bf16"
    device: torch.device = field(init=False)

    def __post_init__(self) -> None:
        if self.activation not in _config.W1_BLOCKS:
            raise ValueError(f"TransitionMlpWNormPack has no {self.activation!r} activation")
        if self.kernel_abi not in _config.KERNEL_ABIS.values():
            raise ValueError(f"TransitionMlpWNormPack has no {self.kernel_abi!r} kernel layout")
        if self.ab_dtype not in _config.AB_DTYPES:
            raise ValueError(f"TransitionMlpWNormPack has no {self.ab_dtype!r} ab_dtype")
        width, hidden, activation = self.width, self.hidden, self.activation
        expected_image_dtype = (
            torch.float8_e4m3fn if self.ab_dtype == "e4m3" and self.kernel_abi == "sm120" else _SUPPORTED_DTYPE
        )
        if (
            self.image.dtype != expected_image_dtype
            or self.image.shape
            != (_config.image_elements(width, hidden, activation, kernel_abi=self.kernel_abi, ab_dtype=self.ab_dtype),)
            or not self.image.is_contiguous()
            or self.vec.dtype != torch.float32
            or self.vec.shape
            != (_config.vec_elements(width, hidden, activation, kernel_abi=self.kernel_abi, ab_dtype=self.ab_dtype),)
            or not self.vec.is_contiguous()
            or self.vec.device != self.image.device
            or any(t.data_ptr() % _ALIGNMENT_BYTES for t in (self.image, self.vec))
        ):
            raise ValueError(
                "TransitionMlpWNormPack needs the 16-byte aligned contiguous weight image and fp32 vector of pack_weights"
            )
        object.__setattr__(self, "device", self.image.device)


def _sm100_bias_order(folded_bias: torch.Tensor, hidden: int, activation: str) -> torch.Tensor:
    """Interleave the biases by hidden half, lane group, block, and column pair."""
    blocks = _W1_BLOCKS[activation]
    halves = folded_bias.view(blocks, hidden // 32, 4, 4, 2)
    return halves.permute(1, 3, 0, 2, 4).reshape(-1)


def _reject_e4m3_capture(device: torch.device) -> None:
    """Decline E4M3 weight packing while ``device``'s current stream is capturing."""
    if device.type == "cuda":
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                raise ValueError("the E4M3 fused transition cannot check its FP32 scale range under graph capture")


def _equalize_relu_e4m3_w1(
    w1d: torch.Tensor,
    norm_weight: torch.Tensor,
    bias1: torch.Tensor,
    beta: torch.Tensor,
    w2: torch.Tensor,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Positive-homogeneous ReLU equalization and W1 E4M3 quantization for SM90/SM100.

    Every LayerNorm row has ``||LN(z)||_2 <= sqrt(C)``, so
    ``ReLU(exact[k] @ LN(z) + b1'[k]) <= sqrt(C) * ||exact[k]||_2 + max(b1'[k], 0)``.
    Scaling hidden channel ``k`` by ``400 / h_bound`` keeps every hidden activation in
    ``[0, 400]`` (< 448) without dynamic reductions across chunks, while folding ``scale_h``
    into ``W2``'s columns preserves the output. Dead channels (``h_bound == 0``) have their
    ``W2`` columns zeroed so they cannot inflate ``W2``'s amax and underflow live weights.
    """
    exact = w1d * norm_weight.double()
    exact = exact - exact.mean(dim=-1, keepdim=True)
    folded_bias_d = bias1 + w1d @ beta
    h_bound = exact.norm(dim=-1) * (width**0.5) + folded_bias_d.clamp(min=0.0)
    scale_h = torch.where(h_bound > 0, h_bound / 400.0, torch.zeros_like(h_bound))
    inv_scale_h = torch.where(h_bound > 0, 400.0 / h_bound.clamp(min=1e-30), torch.ones_like(h_bound))
    w1_amax = exact.abs().amax(dim=-1)
    s_w1 = ((w1_amax / 448.0) * inv_scale_h).float()
    inv_w1 = torch.where(w1_amax > 0, 448.0 / w1_amax.clamp(min=1e-30), torch.zeros_like(w1_amax))
    w1_q = (exact * inv_w1.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    b1_scaled = (folded_bias_d * inv_scale_h).float()
    w2_eff = w2.double() * scale_h.unsqueeze(0)
    return w1_q, b1_scaled, s_w1, w2_eff


@torch.no_grad()
def pack_weights(
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor | None,
    w1: torch.Tensor,
    b1: torch.Tensor | None,
    w2: torch.Tensor,
    b2: torch.Tensor | None,
    *,
    activation: str = "relu",
    kernel_abi: str | None = None,
    ab_dtype: str = "bf16",
) -> TransitionMlpWNormPack:
    """Fold the LayerNorm into the first linear and lay both linears out for the fused kernel.

    ``LayerNorm(z) W1^T + b1 = rstd (z W1'^T) + b1'`` with ``W1' = W1 diag(gamma)``, each row centred by
    :func:`~bionemo_ir._torch.custom_ops.trimul_kf_k3.ops.centre_rows_bf16` so that the bf16 row still sums to about
    zero and the mean of ``z`` drops out, and ``b1' = b1 + W1 beta``. SwiGLU folds both halves of W1 alike and then
    halves the gate rows and their bias, exactly in bf16 and fp32: the kernel takes ``g / 2`` for
    ``silu(g) = (g / 2) (1 + tanh(g / 2))``. The fold is fixed for fixed weights and keeps no autograd history. Where
    GEMM2 runs in fp16, it bounds every hidden activation and update from the weights alone, for any ``z`` and a mask
    in ``[-1, 1]``: LayerNorm leaves a row with zero sum and a norm below ``sqrt(C)``, so a hidden activation is at
    most ``sqrt(C) |W1'_j| + |b1'_j|`` and an update at most ``|W2|`` times those bounds plus ``|b2|``. It refuses
    weights whose bound passes half of fp16's largest value (65504), the rest left for rounding, and a W2 that fp16
    cannot hold. The check costs one host synchronization; under graph capture, where it cannot run, the fold raises.
    A missing bias is zero.

    When ``ab_dtype == "e4m3"`` on SM100 ReLU (``C = 384, H = 768``), positive-homogeneous ReLU channel equalization
    bounds every pre-ReLU hidden activation to ``<= 400`` (below E4M3 max 448) by rescaling ``W1'`` and ``b1'`` down
    and ``W2``'s matching columns up. Both ``W1'`` and ``W2`` are quantized per output row to E4M3, packed into
    ``image``, with ``[b1_eq, s_w1, b2, s_w2]`` in ``vec``.

    Args:
        norm_weight: ``[C]`` LayerNorm weight ``gamma``.
        norm_bias: ``[C]`` LayerNorm bias ``beta``, or ``None``.
        w1: ``[H, C]`` first linear weight; SwiGLU's ``[2 H, C]`` holds the value rows, then the gate rows.
        b1: ``[H]`` (SwiGLU ``[2 H]``) first linear bias, or ``None``.
        w2: ``[C, H]`` second linear weight.
        b2: ``[C]`` second linear bias, or ``None``.
        activation: ``"relu"`` or ``"silu_gate"``; the kernel's weight order (:data:`IMAGE_LAYOUT`) depends on it
            and on ``C``.
        kernel_abi: The kernel to lay the weights out for (``"sm90"`` or ``"sm100"``); by default that of the
            weights' CUDA device, and SM90's off one.
        ab_dtype: Operand dtype for the packed weight image, ``"bf16"`` or ``"e4m3"``. ``"e4m3"`` requires
            ``activation="relu"`` on SM90 (``width % 128 == 0`` and ``width > 128``) or SM100
            (``(width, hidden)`` in :data:`._config.E4M3_SHAPES`); unsupported combinations raise ``ValueError``.
    """
    width, hidden = w2.shape
    if kernel_abi is None:
        kernel_abi = _config.KERNEL_ABIS.get(_device_sm(w1.device), "sm90") if w1.is_cuda else "sm90"
    widths = SM120_WIDTHS if kernel_abi == "sm120" else (SM100_WIDTHS if kernel_abi == "sm100" else IMAGE_LAYOUT)
    if (
        kernel_abi not in _config.KERNEL_ABIS.values()
        or activation not in widths
        or width not in widths[activation]
        or hidden not in (2 * width, 4 * width)
        or w1.shape != (_W1_BLOCKS[activation] * hidden, width)
        or norm_weight.shape != (width,)
        or (norm_bias is not None and norm_bias.shape != (width,))
        or (b1 is not None and b1.shape != (w1.shape[0],))
        or (b2 is not None and b2.shape != (width,))
    ):
        raise ValueError(
            f"the fused transition packs W1 [H, C] and W2 [C, H] with C in {sorted(widths.get(activation, ()))} "
            f"and H = 2 C or 4 C ({activation}, {kernel_abi}), not W1 {tuple(w1.shape)} and W2 {tuple(w2.shape)}"
        )
    if ab_dtype not in _config.AB_DTYPES:
        raise ValueError(f"unknown fused transition ab_dtype {ab_dtype!r}; expected one of {_config.AB_DTYPES}")
    device = w1.device
    w1d = w1.double()
    beta = torch.zeros(width, dtype=torch.float64, device=device) if norm_bias is None else norm_bias.double()
    bias1 = torch.zeros(w1.shape[0], dtype=torch.float64, device=device) if b1 is None else b1.double()
    bias2 = torch.zeros(width, dtype=torch.float32, device=device) if b2 is None else b2.float()
    folded_bias = (bias1 + w1d @ beta).float()
    if ab_dtype == "e4m3":
        if kernel_abi == "sm120":
            if not _config.e4m3_supported(width, hidden, activation, kernel_abi):
                raise ValueError(
                    f"SM120 E4M3 transition pack supports C=384, H=768, activation='relu', kernel_abi='sm120'; "
                    f"got C={width}, H={hidden}, {activation!r}, {kernel_abi!r}"
                )
            # Per-row E4M3 weight quantization: exact-ratio scales s = max(|row|) / 448.0 with zero-row guard.
            e4m3_max = 448.0
            w1_eff = w1d * norm_weight.double()
            s_w1 = w1_eff.abs().amax(dim=-1) / e4m3_max
            s_w1_safe = torch.where(s_w1 > 0, s_w1, torch.ones_like(s_w1))
            w1_q = (w1_eff / s_w1_safe.unsqueeze(-1)).clamp(-e4m3_max, e4m3_max).to(torch.float8_e4m3fn)
            w2d = w2.double()
            s_w2 = w2d.abs().amax(dim=-1) / e4m3_max
            s_w2_safe = torch.where(s_w2 > 0, s_w2, torch.ones_like(s_w2))
            w2_q = (w2d / s_w2_safe.unsqueeze(-1)).clamp(-e4m3_max, e4m3_max).to(torch.float8_e4m3fn)
            image = torch.cat([w1_q.reshape(-1), w2_q.reshape(-1)]).contiguous()
            vec = torch.cat([folded_bias, bias2, s_w1.float(), s_w2.float()]).contiguous()
            return TransitionMlpWNormPack(image, vec, width, hidden, activation, kernel_abi, ab_dtype="e4m3")
        if kernel_abi == "sm100":
            if not _config.e4m3_supported(width, hidden, activation, kernel_abi):
                raise ValueError(
                    f"the E4M3 fused transition does not support width={width}, hidden={hidden}, "
                    f"activation={activation!r}, kernel_abi={kernel_abi!r}"
                )
            # Checking packed FP32 scale finiteness needs a host sync, which graph capture forbids: decline
            # under capture so callers fall back to the unfused path rather than capturing non-finite scales.
            _reject_e4m3_capture(w2.device)
            w1_q, b1_scaled, s_w1, w2_eff = _equalize_relu_e4m3_w1(w1d, norm_weight, bias1, beta, w2, width)
            w1_q = w1_q.contiguous()

            w2_amax = w2_eff.abs().amax(dim=-1)
            s_w2 = (w2_amax / 448.0).float()
            inv_w2 = torch.where(w2_amax > 0, 448.0 / w2_amax.clamp(min=1e-30), torch.zeros_like(w2_amax))
            w2_q = (w2_eff * inv_w2[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()

            image_u8 = torch.cat([w1_q.view(torch.uint8).reshape(-1), w2_q.view(torch.uint8).reshape(-1)]).contiguous()
            image = image_u8.view(_SUPPORTED_DTYPE)
            vec = torch.cat([b1_scaled, s_w1, bias2, s_w2]).contiguous()
            if not torch.isfinite(vec).all():
                raise ValueError("the E4M3 fused transition requires finite FP32 scales and biases")
            return TransitionMlpWNormPack(image, vec, width, hidden, activation, kernel_abi, ab_dtype="e4m3")
        if kernel_abi != "sm90" or activation != "relu" or width % 128 != 0 or width <= A_REGS_WIDTH.get(activation, 0):
            raise ValueError(
                f"E4M3 fused transition pack requires SM90 ReLU (width % 128 == 0, width > 128) or SM100/SM120 ReLU "
                f"(C=384, H=768), got kernel_abi={kernel_abi!r}, activation={activation!r}, width={width}, hidden={hidden}"
            )
        # Checking packed FP32 scale finiteness needs a host sync, which graph capture forbids.
        _reject_e4m3_capture(w2.device)
        w1_q, b1_scaled, s_w1, w2_eff = _equalize_relu_e4m3_w1(w1d, norm_weight, bias1, beta, w2, width)
        amax_2 = w2_eff.abs().amax()
        w2_active = amax_2 > 448.0 * 1e-12
        s_w2 = torch.where(w2_active, amax_2 / 448.0, torch.ones_like(amax_2))
        inv_amax_2 = 448.0 / amax_2.clamp(min=1e-30)
        inv_s_w2_raw = torch.where(w2_active, inv_amax_2, torch.zeros_like(amax_2))
        inv_s_w2 = torch.where(w2_active, inv_amax_2, torch.ones_like(amax_2))
        w2_q = (w2_eff * inv_s_w2_raw).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        image = _weight_image_e4m3(w1_q.view(torch.uint8), w2_q.view(torch.uint8), activation)
        # Interleave (b1'[2k], b1'[2k+1], s_w1[2k], s_w1[2k+1]) so activate() reads bias + scale in one v4f load,
        # followed by b2 [C] and scalar (s_w2, 1/s_w2).
        vec_w1 = torch.cat([b1_scaled.view(-1, 2), s_w1.view(-1, 2)], dim=-1).reshape(-1)
        sw2_pair = torch.stack([s_w2.float(), inv_s_w2.float()])
        vec = torch.cat([vec_w1, bias2, sw2_pair]).contiguous()
        if not torch.isfinite(vec).all() or not torch.isfinite(w2).all() or not torch.isfinite(amax_2):
            raise ValueError("the E4M3 fused transition requires finite FP32 scales and biases")
        return TransitionMlpWNormPack(image, vec, width, hidden, activation, kernel_abi, ab_dtype="e4m3")
    folded = centre_rows_bf16(w1d * norm_weight.double())
    if activation == "silu_gate":
        folded = torch.cat([folded[:hidden], folded[hidden:] * 0.5])
        folded_bias = torch.cat([folded_bias[:hidden], folded_bias[hidden:] * 0.5])
    if kernel_abi == "sm100":
        if activation == "relu":
            # Recover the rounding lost when centering and folding gamma into bf16.
            # Both terms accumulate in one fp32 GEMM1 tile, reusing the raw input.
            exact = w1d * norm_weight.double()
            exact = exact - exact.mean(dim=-1, keepdim=True)
            correction = (exact - folded.double()).to(_SUPPORTED_DTYPE)
            folded = torch.cat([folded, correction], dim=-1)
        # Where GEMM2 runs in fp16, W2 goes in fp16 (exact for bf16 weights in its normal range) as bf16-typed bits.
        w2_image = w2.to(_SUPPORTED_DTYPE)
        if _config.f16_gemm2(width, activation, kernel_abi):
            w2_half = w2.to(torch.float16)
            # One host sync checks both: graph capture cannot sync.
            if w2.is_cuda and torch.cuda.is_current_stream_capturing():
                raise ValueError(f"the fused transition cannot check its fp16 range at C = {width} under graph capture")
            # ``exact`` holds the centred rows of W1 diag(gamma), so a LayerNorm row x (sum 0, |x| < sqrt(C)) gives
            # |exact_j x| <= sqrt(C) |exact_j|.
            hidden_bound = width**0.5 * exact.norm(dim=-1) + folded_bias.double().abs()
            update_bound = w2.double().abs() @ hidden_bound + bias2.double().abs()
            w2_overflow, bound = torch.stack(
                [(w2_half.isinf() & w2.isfinite()).any().double(), update_bound.max().maximum(hidden_bound.max())]
            ).tolist()
            if w2_overflow:
                raise ValueError(
                    f"the fused transition runs GEMM2 in fp16 at C = {width}, but W2 holds finite values beyond "
                    f"fp16's range (|w| > {_F16_MAX:g})"
                )
            if not bound <= _F16_MAX / 2:
                raise ValueError(
                    f"the fused transition runs GEMM2 in fp16 at C = {width}, but these weights bound a hidden "
                    f"activation or update only by {bound:g}, past half of fp16's range ({_F16_MAX / 2:g})"
                )
            w2_image = w2_half.view(_SUPPORTED_DTYPE)
        image = torch.cat([folded.reshape(-1), w2_image.reshape(-1)]).contiguous()
        folded_bias = _sm100_bias_order(folded_bias, hidden, activation)
    elif kernel_abi == "sm120":
        image = torch.cat([folded.reshape(-1), w2.to(_SUPPORTED_DTYPE).reshape(-1)]).contiguous()
    else:
        image = _weight_image(folded, w2.to(_SUPPORTED_DTYPE), activation)
    vec = torch.cat([folded_bias, bias2]).contiguous()
    return TransitionMlpWNormPack(image, vec, width, hidden, activation, kernel_abi)


def transition_mlp_w_norm_reference(
    z: torch.Tensor,
    mask: torch.Tensor | None,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor | None,
    w1: torch.Tensor,
    b1: torch.Tensor | None,
    w2: torch.Tensor,
    b2: torch.Tensor | None,
    eps: float,
    *,
    activation: str = "relu",
    residual: bool = True,
) -> torch.Tensor:
    """fp32 ``[z +] mask * (act(LayerNorm(z) @ w1.T + b1) @ w2.T + b2)``.

    ``act`` is ReLU, or for ``"silu_gate"`` ``silu(gate) * value`` where ``w1``'s first ``H`` rows make ``value`` and
    the next ``H`` rows ``gate``, as in :class:`~bionemo_ir._torch.layers.transition.Transition`. ``mask`` holds one
    value per row; ``None`` keeps every row.
    """
    zf = z.float()

    def fp32(t: torch.Tensor | None) -> torch.Tensor | None:
        return None if t is None else t.float()

    normed = torch.nn.functional.layer_norm(zf, (zf.shape[-1],), fp32(norm_weight), fp32(norm_bias), eps)
    projected = torch.nn.functional.linear(normed, w1.float(), fp32(b1))
    if activation == "silu_gate":
        value, gate = projected.chunk(2, dim=-1)
        hidden = torch.nn.functional.silu(gate) * value
    else:
        hidden = torch.relu(projected)
    update = torch.nn.functional.linear(hidden, w2.float(), fp32(b2))
    if mask is not None:
        update = mask.reshape(*zf.shape[:-1], 1).float() * update
    return zf + update if residual else update


def _overlaps(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether two contiguous tensors share any byte."""
    return a.data_ptr() < b.data_ptr() + b.nbytes and b.data_ptr() < a.data_ptr() + a.nbytes


@dataclass(frozen=True)
class TransitionMlpWNormOp:
    """The fused transition bound to one ``(width, hidden, activation)``; see :func:`get_transition_mlp_w_norm_op`.

    On Blackwell, ReLU at a width in ``_config.F16_WIDTHS`` (C = 384) runs GEMM2 in fp16. :func:`pack_weights`
    refuses weights that could drive a hidden activation or update past half of fp16's largest value (65504) for any
    ``z`` and a mask in ``[-1, 1]``, so neither reaches the kernel's saturation at 65504.
    """

    backend: TransitionMlpWNormCuTe
    width: int
    hidden: int
    activation: str = "relu"
    allow_e4m3: bool = False
    # The pack fields a call checks: this op's shape, activation and kernel layout.
    _pack_identity: tuple[int, int, str, str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        kernel_abi = _config.KERNEL_ABIS[self.backend.sm_version]
        object.__setattr__(self, "_pack_identity", (self.width, self.hidden, self.activation, kernel_abi))

    @property
    def offers_e4m3(self) -> bool:
        """Whether this op allows E4M3 operands and the SM's config entry names them."""
        return self.allow_e4m3 and self.backend.offers_e4m3(self.width, self.hidden, self.activation)

    @property
    def runs_e4m3(self) -> bool:
        """Whether this op allows E4M3 and both E4M3 images are available in the active execution mode."""
        return self.allow_e4m3 and self.backend.runs_e4m3(self.width, self.hidden, self.activation)

    @property
    def ab_dtype(self) -> str:
        """Active GEMM operand precision for this op (``"e4m3"`` when :attr:`runs_e4m3`, else ``"bf16"``)."""
        return "e4m3" if self.runs_e4m3 else "bf16"

    def accepts(self, z: torch.Tensor, mask: torch.Tensor | None, *, n_valid: torch.Tensor | None = None) -> bool:
        """Whether a call on ``z``, ``mask`` and ``n_valid`` can run.

        ``z`` is contiguous, 16-byte aligned bf16 ``[..., width]`` on a CUDA device of the backend's SM with between 1
        and :data:`MAX_ROWS` rows. ``mask`` is ``None``, or contiguous bf16 on ``z``'s device with one value per row,
        shaped ``z.shape[:-1]`` with or without a trailing 1. With ``n_valid``, ``z`` is a square pair map
        ``[B, N, N, width]`` with ``B <= MAX_BATCH`` and ``n_valid`` contiguous int32 ``[B]`` on its device; the SM100
        kernel takes flat rows only, so there ``n_valid`` must be ``None``.
        """
        if (
            z.dim() < 2
            or z.shape[-1] != self.width
            or z.dtype != _SUPPORTED_DTYPE
            or not z.is_cuda
            or _device_sm(z.device) != self.backend.sm_version
            or not z.is_contiguous()
            or z.data_ptr() % _ALIGNMENT_BYTES
            or not 0 < z.numel() // self.width <= MAX_ROWS
        ):
            return False
        if n_valid is not None and not (
            self.backend.sm_version < 100
            and z.dim() == 4
            and z.shape[0] <= MAX_BATCH
            and z.shape[1] == z.shape[2]
            and n_valid.dtype == torch.int32
            and n_valid.device == z.device
            and n_valid.is_contiguous()
            and n_valid.shape == (z.shape[0],)
        ):
            return False
        return mask is None or (
            mask.dtype == _SUPPORTED_DTYPE
            and mask.device == z.device
            and mask.is_contiguous()
            and mask.shape in (z.shape[:-1], (*z.shape[:-1], 1))
        )

    def __call__(
        self,
        z: torch.Tensor,
        mask: torch.Tensor | None,
        pack: TransitionMlpWNormPack,
        eps: float,
        *,
        residual: bool = True,
        n_valid: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        layout: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """``[z +] mask * (act(LayerNorm(z) @ W1.T + b1) @ W2.T + b2)`` over every row of ``z``, or a pair map's
        valid rows.

        A row whose mask is 0 comes out equal to ``z`` with the residual and 0 without it. A call too small to fill
        the GPU takes smaller row tiles, a hidden dimension split over a cluster of CTAs per tile, or both: the
        config's launch layouts by the call's waves on this device (:func:`._config.choose_layout`). A split sums its
        partials in a fixed order, so every layout's output is the same from call to call, and a split of 1 matches
        the full tile bit for bit.

        Args:
            z: bf16 ``[..., width]``, contiguous: flat rows (``[M, width]``, an MSA's ``[B, S, N, width]``) or, with
                ``n_valid``, pair maps ``[B, N, N, width]``; see :meth:`accepts`.
            mask: bf16 with one value per row, scaling the update; ``None`` keeps every row.
            pack: The weights :func:`pack_weights` packed for this op's shape and activation.
            eps: The LayerNorm's epsilon.
            residual: Whether to add ``z``.
            n_valid: int32 ``[B]``: only the rows ``(b, i, j)`` with ``i, j < n_valid[b]`` are computed (each length
                clamped to ``0 .. N``); the others are neither read nor written, so they keep what ``out`` held.
            out: Optional contiguous bf16 output shaped like ``z``: ``z`` itself (in place) or overlapping no
                operand. A new tensor by default.
            layout: ``(tile_wgs, split)`` to launch instead of the configured choice, one of :meth:`layouts`.
        """
        if not self.accepts(z, mask, n_valid=n_valid):
            raise ValueError(
                f"the fused transition needs contiguous bf16 z [..., {self.width}] on an SM{self.backend.sm_version} "
                f"device with at most {MAX_ROWS} rows, a "
                "contiguous bf16 mask with one value per row on its device or None, and, with n_valid, pair maps "
                f"[B, N, N, {self.width}] with B <= {MAX_BATCH} and contiguous int32 n_valid [B]"
            )
        return self.launch(z, mask, pack, eps, residual=residual, n_valid=n_valid, out=out, layout=layout)

    def launch(
        self,
        z: torch.Tensor,
        mask: torch.Tensor | None,
        pack: TransitionMlpWNormPack,
        eps: float,
        *,
        residual: bool = True,
        n_valid: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        layout: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """:meth:`__call__` for operands that :meth:`accepts` has passed, which it does not check again: a layer that
        checks them before its own work saves the second check on every call. It still checks ``pack`` and ``out``."""
        ab_e4m3 = pack.ab_dtype == "e4m3"
        if (pack.width, pack.hidden, pack.activation, pack.kernel_abi) != self._pack_identity or (
            pack.image.get_device() != z.get_device()
        ):
            width, hidden, activation, kernel_abi = self._pack_identity
            raise ValueError(
                f"the fused transition needs the width={width}, hidden={hidden}, "
                f"activation={activation!r}, kernel_abi={kernel_abi!r} pack on z's device"
            )
        if ab_e4m3 and not self.runs_e4m3:
            raise ValueError(
                "the fused transition got an E4M3 pack, but this op does not run E4M3 "
                f"(allow_e4m3={self.allow_e4m3}, or its E4M3 images are unavailable)"
            )
        if out is None:
            out = torch.empty_like(z)
        else:
            if (
                out.shape != z.shape
                or out.dtype != z.dtype
                or out.device != z.device
                or not out.is_contiguous()
                or out.data_ptr() % _ALIGNMENT_BYTES
            ):
                raise ValueError("the fused transition's output must be a contiguous, 16-byte aligned bf16 z")
            if out.data_ptr() != z.data_ptr() and _overlaps(out, z):
                raise ValueError("the fused transition's output must be z itself or not overlap it")
            if any(
                operand is not None and _overlaps(out, operand) for operand in (mask, n_valid, pack.image, pack.vec)
            ):
                raise ValueError("the fused transition's output must not overlap the mask, n_valid or the pack")
        n, n_batch = (z.shape[1], z.shape[0]) if n_valid is not None else (0, 0)
        self.backend.run(
            z.view(-1),
            None if mask is None else mask.view(-1),
            pack.image,
            pack.vec,
            n_valid,
            z.numel() // self.width,
            n,
            n_batch,
            float(eps),
            residual,
            out.view(-1),
            self.width,
            self.hidden,
            self.activation,
            layout,
            ab_e4m3=ab_e4m3,
        )
        return out

    def layouts(self) -> tuple[tuple[int, int], ...]:
        """Every ``(tile_wgs, split)`` launch layout the kernel takes: ``tile_wgs`` of its warpgroups per row tile and
        ``split`` CTAs per tile."""
        _, num_wg, allowed = self.backend.geometry(self.width, self.hidden, self.activation, ab_e4m3=self.runs_e4m3)
        return tuple(
            (tile_wgs, split)
            for tile_wgs in (1, 2, 4)
            if tile_wgs <= num_wg
            for split in range(1, 9)
            if allowed >> _config.layout_bit(tile_wgs, split) & 1
        )


def get_transition_mlp_w_norm_op(
    dtype: torch.dtype | None,
    width: int,
    hidden: int,
    activation: str = "relu",
    *,
    candidates: bool = False,
    allow_e4m3: bool = False,
) -> TransitionMlpWNormOp | None:
    """Return the fused transition when this build ships it for ``(width, hidden, activation)`` on this GPU, else
    ``None``.

    A shape ships in bf16 where its SM's config entry declares it (see :mod:`._config`), from source in a private
    checkout and as a packaged CUBIN otherwise. ``candidates`` also returns the op for a shape whose entry is a
    candidate: built, but not yet shown to beat the path it would replace. Set ``allow_e4m3=True`` to let callers
    opt into E4M3 operands where the SM's config entry ships them, falling back to BF16 if the E4M3 CUBIN is absent.
    """
    if dtype != _SUPPORTED_DTYPE or activation not in _config.W1_BLOCKS or not torch.cuda.is_available():
        return None
    major, minor = torch.cuda.get_device_capability()
    sm_version = major * 10 + minor
    if not _config.ships(sm_version, width, hidden, activation, candidates=candidates):
        return None
    backend = _transition_mlp_w_norm_instances.get(sm_version)
    if backend is None:
        backend = _transition_mlp_w_norm_instances.setdefault(sm_version, TransitionMlpWNormCuTe(sm_version))
    if not backend.ships(width, hidden, activation, candidates=candidates):
        return None
    return TransitionMlpWNormOp(backend, width, hidden, activation, allow_e4m3=allow_e4m3)
