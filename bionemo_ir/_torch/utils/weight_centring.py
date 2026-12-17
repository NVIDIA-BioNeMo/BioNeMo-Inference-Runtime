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
"""Replay weight centring with CUDA graphs shared across calls to the same algorithm."""

from __future__ import annotations

import threading
from collections.abc import Callable

import torch
from torch._subclasses.fake_tensor import FakeTensor

_Centre = Callable[[torch.Tensor, int], torch.Tensor]
_centre_graphs: dict[tuple, tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor, torch.cuda.Event]] = {}
_centre_counts: dict[tuple, int] = {}
_centre_lock = threading.Lock()


def centre_rows(w: torch.Tensor, passes: int, centre: _Centre, *, capture_threshold: int = 1) -> torch.Tensor:
    """Run the given centring passes on weight rows, reusing a graph for contiguous CUDA weights.

    Each algorithm has its own graph per shape, dtype, device and pass count. During an outer
    capture the passes belong to that graph, so run them directly.

    Args:
        w: Floating-point weights of shape ``[rows, columns]`` in a dtype supported by ``centre``.
        passes: Number of rounding passes to apply after subtracting the row means.
        centre: Callable that takes ``(w, passes)`` and returns centred weights of the same shape
            on the same device. CUDA graph capture also calls it with one pass for warmup.
        capture_threshold: Capture on this eligible call for the key. Earlier calls run eagerly.

    Returns:
        Centred weights in the dtype returned by ``centre``.
    """
    if (
        not w.is_cuda
        or not w.is_contiguous()
        or isinstance(w, FakeTensor)
        or (w.requires_grad and torch.is_grad_enabled())
    ):
        return centre(w, passes)
    with torch.cuda.device(w.device):
        if torch.cuda.is_current_stream_capturing():
            return centre(w, passes)
        key = (centre, tuple(w.shape), w.dtype, w.device, passes)
        with _centre_lock:
            entry = _centre_graphs.get(key)
            if entry is None:
                seen = _centre_counts.get(key, 0) + 1
                if seen < capture_threshold:
                    _centre_counts[key] = seen
                else:
                    entry = _centre_graphs[key] = _capture_centring(w, passes, centre)
                    _centre_counts.pop(key, None)
            if entry is not None:
                graph, static_in, static_out, done = entry
                # The last caller may still be reading the output on another stream.
                torch.cuda.current_stream().wait_event(done)
                static_in.copy_(w)
                graph.replay()
                centred = static_out.clone()
                done.record()
                return centred
        # Eager calls use no shared graph buffers.
        return centre(w, passes)


def _capture_centring(
    w: torch.Tensor, passes: int, centre: _Centre
) -> tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor, torch.cuda.Event]:
    # inference_mode(False) alone turns autograd back on; no_grad keeps the capture free of it.
    with torch.inference_mode(False), torch.no_grad():
        static_in = w.clone()
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            # One pass warms all the kernels before capture.
            centre(static_in, 1)
            # capture_begin, unlike torch.cuda.graph, leaves the caching allocator and the GC alone; a
            # thread-local capture leaves other threads' CUDA work alone too.
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                static_out = centre(static_in, passes)
            finally:
                graph.capture_end()
        torch.cuda.current_stream().wait_stream(stream)
    return graph, static_in, static_out, torch.cuda.Event()
