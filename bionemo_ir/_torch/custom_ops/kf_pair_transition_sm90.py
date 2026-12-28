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
"""SM90a E4M3 fused PairTransition + RMSNorm attention pair-bias custom op."""

from __future__ import annotations

import importlib
import threading
import weakref
from dataclasses import dataclass
from types import ModuleType
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from bionemo_ir._torch.layers.transition import PairTransition

_KERNEL_LIBRARY_MODULE = "bionemo_ir.libs._cutedsl_kernels"
_KERNEL_SUBMODULE = "kf_pair_transition_sm90"
_PAIR_DIM = 384
_HIDDEN_DIM = 768
_NUM_HEADS = 12
_EXPECTED_EPS = 1e-5
_EPS_ATOL = 1e-9
# Unit-scale E4M3 saturates at 448.0. With worst-case simultaneous E4M3 rounding on both
# normalized activations and W1 ((1 + 1/16)^2 = 1.1289), keeping exact bounds <= 384.0
# guarantees pre-activations stay strictly below 448.0 (384 * 1.1289 = 433.5 < 448).
_E4M3_ACTIVATION_BOUND = 384.0

_UNLOADED = object()
_cached_module: ModuleType | None | object = _UNLOADED
_PACK_LOCK = threading.Lock()
_PACK_CACHE: weakref.WeakKeyDictionary[torch.nn.Module, PackedPairTransitionWeights] = weakref.WeakKeyDictionary()
_PACK_GEN: weakref.WeakKeyDictionary[torch.nn.Module, int] = weakref.WeakKeyDictionary()
_ParamFingerprint = tuple[int, int, tuple[int, ...], tuple[int, ...], torch.dtype]


def _load_kernel_module() -> ModuleType | None:
    """Import ``bionemo_ir.libs._cutedsl_kernels.kf_pair_transition_sm90`` on first use."""
    global _cached_module
    if _cached_module is not _UNLOADED:
        return _cached_module  # type: ignore[return-value]
    try:
        library = importlib.import_module(_KERNEL_LIBRARY_MODULE)
    except (ImportError, OSError):
        _cached_module = None
        return None
    submodule = getattr(library, _KERNEL_SUBMODULE, None)
    _cached_module = submodule if isinstance(submodule, ModuleType) else None
    return _cached_module


def is_kf_pair_transition_sm90_available(device: torch.device) -> bool:
    """Return True when the native SM90a E4M3 PairTransition+Bias kernel can run on ``device``."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability(device) != (9, 0):
        return False
    module = _load_kernel_module()
    if module is None:
        return False
    with torch.cuda.device(device):
        return bool(module.is_supported())


@dataclass(frozen=True)
class PackedPairTransitionWeights:
    """E4M3-quantized PairTransition weights and FP32 LayerNorm parameters on one CUDA device."""

    gamma: torch.Tensor
    beta: torch.Tensor
    w1_q: torch.Tensor
    alpha1: float
    b1: torch.Tensor
    w2_q: torch.Tensor
    alpha2: float
    b2: torch.Tensor
    device: torch.device
    weight_state: tuple[_ParamFingerprint, ...] | None
    weight_refs: tuple[weakref.ref[torch.Tensor], ...] = ()
    ready: tuple[torch.cuda.Stream, torch.cuda.Event] | None = None


def _transition_weight_params(transition: PairTransition) -> tuple[torch.Tensor, ...]:
    """Collect every parameter tensor read by the fused PairTransition kernel."""
    parts = (transition.layer_norm, transition.linear_1, transition.linear_2)
    params: list[torch.Tensor] = []
    for module in parts:
        parameters = module._parameters
        for name in ("weight", "bias"):
            param = parameters.get(name)
            if param is not None:
                params.append(param)
    return tuple(params)


def _transition_weight_state(params: tuple[torch.Tensor, ...]) -> tuple[_ParamFingerprint, ...] | None:
    """Versioned metadata for ``params``, or ``None`` if any parameter lacks a version counter."""
    try:
        return tuple(
            (param.data_ptr(), param._version, tuple(param.shape), tuple(param.stride()), param.dtype)
            for param in params
        )
    except RuntimeError:
        return None


def is_pack_current(transition: PairTransition, packed: PackedPairTransitionWeights) -> bool:
    """Whether ``packed`` still matches ``transition``'s live parameters (identity, shape, stride, version)."""
    params = _transition_weight_params(transition)
    state = _transition_weight_state(params)
    return (
        state is not None
        and packed.weight_state == state
        and len(packed.weight_refs) == len(params)
        and all(ref() is param for ref, param in zip(packed.weight_refs, params, strict=True))
    )


def _sync_pack_consumer(packed: PackedPairTransitionWeights, device: torch.device) -> None:
    """Synchronize cross-stream reads of cached packed tensors and extend allocator lifetime."""
    if packed.ready is None:
        return
    producer_stream, event = packed.ready
    consumer_stream = torch.cuda.current_stream(device)
    if consumer_stream != producer_stream:
        consumer_stream.wait_event(event)
        for tensor in (packed.gamma, packed.beta, packed.w1_q, packed.b1, packed.w2_q, packed.b2):
            if tensor.is_cuda:
                tensor.record_stream(consumer_stream)


def invalidate_pair_transition_pack(module: torch.nn.Module, *_args: object) -> None:
    """Drop any cached SM90a E4M3 pack for ``module`` and advance its invalidation generation."""
    with _PACK_LOCK:
        _PACK_GEN[module] = _PACK_GEN.get(module, 0) + 1
        _PACK_CACHE.pop(module, None)


def _activations_within_e4m3_range(
    gamma: torch.Tensor,
    beta: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
) -> bool:
    """Verify all packed tensors are finite and unit-scale E4M3 activations cannot saturate at 448.

    Every LayerNorm output ``x`` satisfies ``||x||_2 <= sqrt(C)`` (``C = 384``), so:
      * ``|gamma_i * x_i + beta_i| <= sqrt(C) * |gamma_i| + |beta_i|``
      * ``ReLU((w1 * gamma) @ x + b1 + w1 @ beta) <= sqrt(C) * ||w1 * gamma||_2 + max(b1 + w1 @ beta, 0)``
    """
    gamma_d = gamma.double()
    beta_d = beta.double()
    w1_d = w1.double()
    b1_d = b1.double()
    scale = _PAIR_DIM**0.5
    zn_bound = scale * gamma_d.abs() + beta_d.abs()
    folded_bias = b1_d + w1_d @ beta_d
    h_bound = scale * (w1_d * gamma_d).norm(dim=-1) + folded_bias.clamp(min=0.0)
    ok = (
        torch.isfinite(gamma).all()
        & torch.isfinite(beta).all()
        & torch.isfinite(b1).all()
        & torch.isfinite(b2).all()
        & torch.isfinite(w1).all()
        & torch.isfinite(w2).all()
        & (zn_bound.amax() <= _E4M3_ACTIVATION_BOUND)
        & (h_bound.amax() <= _E4M3_ACTIVATION_BOUND)
    )
    return bool(ok.item())


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.device != b.device or a.numel() == 0 or b.numel() == 0:
        return False
    a_start = a.data_ptr()
    a_end = a_start + a.numel() * a.element_size()
    b_start = b.data_ptr()
    b_end = b_start + b.numel() * b.element_size()
    return a_start < b_end and b_start < a_end


def _param_or_fill(
    param: torch.Tensor | None,
    size: int,
    fill: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if param is None:
        return torch.full((size,), fill, device=device, dtype=dtype)
    return param.detach().to(device=device, dtype=dtype).contiguous()


def _prepare_fold(fold: torch.Tensor, device: torch.device) -> torch.Tensor | None:
    if fold.device != device or fold.dtype != torch.bfloat16 or fold.shape != (_NUM_HEADS, _PAIR_DIM):
        return None
    return fold.contiguous()


def pack_pair_transition_weights(
    transition: PairTransition,
    device: torch.device,
) -> PackedPairTransitionWeights | None:
    """Return cached E4M3 weights for ``transition`` on ``device``, quantizing on miss outside capture."""
    if torch.is_grad_enabled():
        return None
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if not transition.enable_fp8 or transition.c_z != _PAIR_DIM or transition.n != 2:
        return None
    if abs(float(transition.layer_norm.eps) - _EXPECTED_EPS) > _EPS_ATOL:
        return None
    if not (transition.linear_1._weights_created and transition.linear_2._weights_created):
        return None
    w1 = transition.linear_1.weight
    w2 = transition.linear_2.weight
    if w1.shape != (_HIDDEN_DIM, _PAIR_DIM) or w2.shape != (_PAIR_DIM, _HIDDEN_DIM):
        return None

    with torch.cuda.device(device):
        capturing = torch.cuda.is_current_stream_capturing()

    params = _transition_weight_params(transition)
    state = _transition_weight_state(params)
    with _PACK_LOCK:
        gen = _PACK_GEN.get(transition, 0)
        cached = _PACK_CACHE.get(transition)
        if cached is not None and cached.device == device and is_pack_current(transition, cached):
            _sync_pack_consumer(cached, device)
            return cached
    if capturing:
        return None

    module = _load_kernel_module()
    if module is None:
        return None

    with _PACK_LOCK:
        if invalidate_pair_transition_pack not in transition._load_state_dict_post_hooks.values():
            transition.register_load_state_dict_post_hook(invalidate_pair_transition_pack)

    with torch.no_grad():
        gamma = _param_or_fill(transition.layer_norm.weight, _PAIR_DIM, 1.0, device, torch.float32)
        beta = _param_or_fill(transition.layer_norm.bias, _PAIR_DIM, 0.0, device, torch.float32)
        b1 = _param_or_fill(transition.linear_1.bias, _HIDDEN_DIM, 0.0, device, torch.bfloat16)
        b2 = _param_or_fill(transition.linear_2.bias, _PAIR_DIM, 0.0, device, torch.bfloat16)
        w1_bf16 = w1.detach().to(device=device, dtype=torch.bfloat16).contiguous()
        w2_bf16 = w2.detach().to(device=device, dtype=torch.bfloat16).contiguous()
        if not _activations_within_e4m3_range(gamma, beta, w1_bf16, b1, w2_bf16, b2):
            return None
        w1_q = torch.empty_like(w1_bf16, dtype=torch.uint8)
        w2_q = torch.empty_like(w2_bf16, dtype=torch.uint8)

        with torch.cuda.device(device):
            producer_stream = torch.cuda.current_stream(device)
            stream = producer_stream.cuda_stream
            try:
                alpha1 = float(module.quantize_weight(w1_bf16.data_ptr(), w1_q.data_ptr(), w1_bf16.numel(), stream))
                alpha2 = float(module.quantize_weight(w2_bf16.data_ptr(), w2_q.data_ptr(), w2_bf16.numel(), stream))
            except (RuntimeError, ValueError):
                return None
            event = torch.cuda.Event()
            event.record(producer_stream)

    packed = PackedPairTransitionWeights(
        gamma=gamma,
        beta=beta,
        w1_q=w1_q,
        alpha1=alpha1,
        b1=b1,
        w2_q=w2_q,
        alpha2=alpha2,
        b2=b2,
        device=device,
        weight_state=state,
        weight_refs=tuple(weakref.ref(param) for param in params) if state is not None else (),
        ready=(producer_stream, event),
    )
    if state is not None:
        with _PACK_LOCK:
            if _PACK_GEN.get(transition, 0) == gen:
                _PACK_CACHE[transition] = packed
    return packed


def run_kf_pair_transition_bias(
    z_in: torch.Tensor,
    packed: PackedPairTransitionWeights,
    token_mask: torch.Tensor | None,
    fold0: torch.Tensor,
    fold1: torch.Tensor | None,
    *,
    z_out: torch.Tensor | None = None,
    padded_keys: int | None = None,
    with_row_sumsq: bool = False,
    mask_fill_zero: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None] | None:
    """Run the SM90a E4M3 PairTransition + RMSNorm pair-bias kernel, or return ``None`` if declined.

    Args:
        z_in: Contiguous ``[B, N, N, 384]`` BF16 pair tensor before ``PairTransition``.
        packed: Quantized transition weights produced by :func:`pack_pair_transition_weights`.
        token_mask: Optional ``[B, N]`` boolean valid-token mask.
        fold0: Contiguous ``[12, 384]`` BF16 folded RMSNorm*projection weight for the first bias layer.
        fold1: Optional contiguous ``[12, 384]`` BF16 folded weight for a second bias layer.
        z_out: Optional contiguous ``[B, N, N, 384]`` BF16 output buffer disjoint from ``z_in``.
        padded_keys: Output key width (``>= N``); defaults to ``N``.
        with_row_sumsq: Also compute FP32 ``[B, N, N]`` row sum-of-squares of ``z_out``.
        mask_fill_zero: Write ``0.0`` to masked bias positions when True, else ``-1e4``.

    Returns:
        ``(z_out, bout0, bout1, row_sumsq)`` on launch, or ``None`` when the kernel declines.
    """
    if torch.is_grad_enabled():
        return None
    module = _load_kernel_module()
    if module is None:
        return None
    if (
        not z_in.is_cuda
        or z_in.dtype != torch.bfloat16
        or not z_in.is_contiguous()
        or z_in.ndim != 4
        or z_in.shape[1] != z_in.shape[2]
        or z_in.shape[3] != _PAIR_DIM
    ):
        return None
    batch, tokens = z_in.shape[0], z_in.shape[1]
    if batch <= 0 or tokens < 16 or tokens > 65535:
        return None
    out_keys = tokens if padded_keys is None else padded_keys
    if out_keys < tokens:
        return None
    device = z_in.device
    if packed.device != device:
        return None
    prepared_fold0 = _prepare_fold(fold0, device)
    if prepared_fold0 is None:
        return None
    fold0 = prepared_fold0
    bias_layers = 2 if fold1 is not None else 1
    if fold1 is not None:
        fold1 = _prepare_fold(fold1, device)
        if fold1 is None:
            return None

    mask_u8: torch.Tensor | None = None
    if token_mask is not None:
        if token_mask.device != device or token_mask.shape != (batch, tokens):
            return None
        mask_u8 = token_mask.to(torch.bool).contiguous().view(torch.uint8)

    if (
        z_out is None
        or z_out.device != device
        or z_out.shape != z_in.shape
        or z_out.dtype != torch.bfloat16
        or not z_out.is_contiguous()
        or _tensors_overlap(z_out, z_in)
    ):
        out = torch.empty_like(z_in, memory_format=torch.contiguous_format)
    else:
        out = z_out

    bout0 = torch.empty((batch, _NUM_HEADS, tokens, out_keys), device=device, dtype=torch.bfloat16)
    bout1 = (
        torch.empty((batch, _NUM_HEADS, tokens, out_keys), device=device, dtype=torch.bfloat16)
        if bias_layers == 2
        else None
    )
    row_sumsq = torch.empty((batch, tokens, tokens), device=device, dtype=torch.float32) if with_row_sumsq else None

    with torch.cuda.device(device):
        params = module.LaunchParams()
        params.z_in = z_in.data_ptr()
        params.gamma = packed.gamma.data_ptr()
        params.beta = packed.beta.data_ptr()
        params.w1_q = packed.w1_q.data_ptr()
        params.alpha1 = packed.alpha1
        params.b1 = packed.b1.data_ptr()
        params.w2_q = packed.w2_q.data_ptr()
        params.alpha2 = packed.alpha2
        params.b2 = packed.b2.data_ptr()
        params.fold0 = fold0.data_ptr()
        params.fold1 = fold1.data_ptr() if fold1 is not None else 0
        params.z_out = out.data_ptr()
        params.token_mask = mask_u8.data_ptr() if mask_u8 is not None else 0
        params.bout0 = bout0.data_ptr()
        params.bout1 = bout1.data_ptr() if bout1 is not None else 0
        params.row_sumsq = row_sumsq.data_ptr() if row_sumsq is not None else 0
        params.batch = batch
        params.tokens = tokens
        params.padded_keys = out_keys
        params.bias_layers = bias_layers
        params.mask_fill_zero = mask_fill_zero
        params.stream = torch.cuda.current_stream(device).cuda_stream
        if not module.launch(params):
            return None

    return out, bout0, bout1, row_sumsq
