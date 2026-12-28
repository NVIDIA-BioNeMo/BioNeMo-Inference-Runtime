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

"""Tests for fused Triton 3x3 determinant and post-SVD proper-rotation kernels."""

from __future__ import annotations

import pytest
import torch

from bionemo_ir._torch.modules.rfproteina import chirality
from bionemo_ir.dsl_kernels.triton import det3x3 as det3x3_mod
from bionemo_ir.dsl_kernels.triton.det3x3 import _flatten_3x3, det3x3, proper_rotation_from_svd

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _det3x3_ref(matrix: torch.Tensor) -> torch.Tensor:
    return (
        matrix[..., 0, 0] * (matrix[..., 1, 1] * matrix[..., 2, 2] - matrix[..., 1, 2] * matrix[..., 2, 1])
        - matrix[..., 0, 1] * (matrix[..., 1, 0] * matrix[..., 2, 2] - matrix[..., 1, 2] * matrix[..., 2, 0])
        + matrix[..., 0, 2] * (matrix[..., 1, 0] * matrix[..., 2, 1] - matrix[..., 1, 1] * matrix[..., 2, 0])
    )


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("shape", [(3, 3), (1, 3, 3), (257, 3, 3), (2, 5, 13, 3, 3), (0, 3, 3)])
@pytest.mark.parametrize("layout", ["contiguous", "transposed", "unaligned_slice", "strided_batch", "non_linear_batch"])
def test_det3x3_triton_matches_reference(dtype: torch.dtype, shape: tuple[int, ...], layout: str) -> None:
    torch.manual_seed(0)
    if layout == "unaligned_slice":
        if len(shape) == 2 or shape[0] == 0:
            pytest.skip("unaligned slice needs a non-empty leading batch dim")
        backing = torch.randn((shape[0] + 1, *shape[1:]), device="cuda", dtype=dtype)
        matrix = backing[1:]
    elif layout == "strided_batch":
        if len(shape) == 2 or shape[0] == 0:
            pytest.skip("strided batch needs a non-empty leading batch dim")
        backing = torch.randn((shape[0] * 2, *shape[1:]), device="cuda", dtype=dtype)
        matrix = backing[::2]
    elif layout == "non_linear_batch":
        if len(shape) < 4:
            pytest.skip("non-linear batch requires >=2 batch dims")
        backing = torch.randn((shape[1], shape[0], *shape[2:]), device="cuda", dtype=dtype)
        matrix = backing.transpose(0, 1)
    else:
        matrix = torch.randn(shape, device="cuda", dtype=dtype)
        if layout == "transposed":
            matrix = matrix.transpose(-1, -2)

    got = det3x3(matrix)
    assert got is not None
    assert got.shape == shape[:-2]
    assert got.dtype == dtype
    ref = _det3x3_ref(matrix)
    tol = 1e-5 if dtype == torch.float32 else 1e-12
    torch.testing.assert_close(got, ref, rtol=tol, atol=tol)


@requires_cuda
def test_det3x3_special_values_and_fallbacks() -> None:
    # Reflection, singular, and NaN matrices.
    special = torch.stack(
        [
            torch.eye(3, device="cuda"),
            torch.diag(torch.tensor([1.0, 1.0, -1.0], device="cuda")),
            torch.zeros(3, 3, device="cuda"),
            torch.full((3, 3), float("nan"), device="cuda"),
        ]
    )
    got = det3x3(special)
    assert got is not None
    assert got[0].item() == pytest.approx(1.0)
    assert got[1].item() == pytest.approx(-1.0)
    assert got[2].item() == pytest.approx(0.0)
    assert torch.isnan(got[3])

    # Negated view, CPU tensor, and requires_grad decline Triton cleanly and fall back in chirality._det3x3.
    neg_view = torch.neg(special[:2])
    if neg_view.is_neg():
        assert det3x3(neg_view) is None
    assert det3x3(special.cpu()) is None
    grad_m = torch.randn(4, 3, 3, device="cuda", requires_grad=True)
    assert det3x3(grad_m) is None
    out = chirality._det3x3(grad_m)
    out.sum().backward()
    assert grad_m.grad is not None


@requires_cuda
@pytest.mark.parametrize("shape", [(3, 3), (1, 3, 3), (137, 3, 3), (2, 7, 3, 3), (0, 3, 3)])
def test_proper_rotation_from_svd_matches_pytorch_and_reads_cusolver_strides_zero_copy(
    shape: tuple[int, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(42)
    cov = torch.randn(shape, device="cuda", dtype=torch.float32)
    if len(shape) >= 3 and shape[0] >= 2:
        # Force reflections on half the batch so both det=+1 and det=-1 branches execute.
        cov[0] = -cov[0]
        cov[1] = torch.diag(torch.tensor([2.0, 3.0, -1.5], device="cuda"))

    u, _, vt = torch.linalg.svd(cov)
    if cov.numel() > 0:
        u_flat, _, _, _, _ = _flatten_3x3(u)
        vt_flat, _, _, _, _ = _flatten_3x3(vt)
        assert u_flat.data_ptr() == u.data_ptr()
        assert vt_flat.data_ptr() == vt.data_ptr()

    fused = chirality.proper_rotation(cov)
    monkeypatch.setattr(chirality, "_triton_proper_rotation_from_svd", lambda *_args: None)
    ref = chirality.proper_rotation(cov)
    torch.testing.assert_close(fused, ref, rtol=1e-5, atol=1e-5)

    if cov.numel() > 0:
        dets = _det3x3_ref(fused)
        torch.testing.assert_close(dets, torch.ones_like(dets), rtol=1e-5, atol=1e-5)


@requires_cuda
def test_det3x3_and_proper_rotation_cuda_graph_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    # Cold cache during capture declines cleanly without compiling inside graph capture.
    monkeypatch.setattr(det3x3_mod, "_DET_KERNELS", {})
    monkeypatch.setattr(det3x3_mod, "_PROPER_ROT_KERNELS", {})
    m = torch.randn(16, 3, 3, device="cuda", dtype=torch.float32)
    u, _, vt = torch.linalg.svd(m)

    g_cold = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), torch.cuda.graph(g_cold, stream=s):
        assert det3x3(m) is None
        assert proper_rotation_from_svd(u, vt) is None
    assert not det3x3_mod._DET_KERNELS
    assert not det3x3_mod._PROPER_ROT_KERNELS

    # Warm outside capture, then verify graph capture + replay matches eager.
    ref_det = det3x3(m)
    ref_rot = proper_rotation_from_svd(u, vt)
    assert ref_det is not None and ref_rot is not None

    g_warm = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s), torch.cuda.graph(g_warm, stream=s):
        cap_det = det3x3(m)
        cap_rot = proper_rotation_from_svd(u, vt)
    assert cap_det is not None and cap_rot is not None
    torch.cuda.current_stream().wait_stream(s)
    g_warm.replay()
    torch.testing.assert_close(cap_det, ref_det, rtol=0, atol=0)
    torch.testing.assert_close(cap_rot, ref_rot, rtol=0, atol=0)
