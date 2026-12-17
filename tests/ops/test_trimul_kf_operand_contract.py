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
"""Check KF's public launch contracts without compiling kernels or requiring a released pack."""

from dataclasses import dataclass, replace
from types import ModuleType, SimpleNamespace

import pytest
import torch

from bionemo_ir._torch.custom_ops.dual_gemm_x0_x1 import ops as x0_x1
from bionemo_ir._torch.custom_ops.dual_gemm_x_x import ops as x_x
from bionemo_ir._torch.custom_ops.trimul_kf_k1 import TrimulKFInputFold, TrimulKFK1Op, TrimulKFK1Selection
from bionemo_ir._torch.custom_ops.trimul_kf_k1.cutedsl import MAX_LAUNCH_ROWS, TrimulKFK1CuTe, stats_rows
from bionemo_ir._torch.custom_ops.trimul_kf_k2 import TrimulKFK2Op
from bionemo_ir._torch.custom_ops.trimul_kf_k2.cutedsl import TrimulKFK2CuTe
from bionemo_ir._torch.custom_ops.trimul_kf_k3 import TrimulKFK3Op, TrimulKFK3Selection, TrimulKFOutputFold
from bionemo_ir._torch.custom_ops.trimul_kf_k3.cutedsl import TrimulKFK3CuTe
from tests._torch import SM_VERSION


@pytest.mark.parametrize("transpose_out", [False, True], ids=["channels-last", "channels-first"])
@pytest.mark.parametrize("dual_input", [False, True], ids=["input-projection", "output-gate"])
def test_sm120_cuequiv_fallback_selects_zero_for_masked_nans(dual_input: bool, transpose_out: bool) -> None:
    if SM_VERSION != 120:
        pytest.skip("tests the SM120 regular projection backend")
    pytest.importorskip("cuequivariance_ops_torch.gated_gemm_torch")
    x = torch.zeros(1, 2, 4, 128, dtype=torch.bfloat16, device="cuda")
    x[:, :, 0, 0] = torch.nan
    w = x.new_zeros((128, 128))
    bias = x.new_ones(128)
    mask = x.new_ones(x.shape[:-1])
    mask[:, 0, 0] = 0  # The NaN at [0, 1, 0] is valid and must still propagate.
    mask[:, :, 1] = 0.5
    if dual_input:
        out = x0_x1._invoke_cuequiv_dual_gemm_x0_x1(x, x, w, w, None, bias, mask, transpose_out)
    else:
        out = x_x._invoke_cuequiv_dual_gemm_x_x(x, w, w, None, bias, mask, transpose_out)
    if transpose_out:
        out = out.movedim(0, -1)
    assert (out[mask == 0].view(torch.int16) == 0).all()
    assert out[0, 1, 0].isnan().all()
    assert (out[mask == 0.5] == 0.25).all()
    assert (out[:, :, 2:] == 0.5).all()


@dataclass
class _K3Call:
    op: TrimulKFK3Op
    prod: torch.Tensor
    x: torch.Tensor
    fold: TrimulKFOutputFold
    stats: torch.Tensor
    actual_seqlen: torch.Tensor

    def run(self, out: torch.Tensor) -> torch.Tensor:
        return self.op(
            self.prod, self.x, self.fold, self.stats, 1e-5, residual=True, actual_seqlen=self.actual_seqlen, out=out
        )


def _k3_call(monkeypatch: pytest.MonkeyPatch, *, c: int = 32, d: int = 32, variant: str = "K3_3") -> _K3Call:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA tensor storage")
    n = 8
    backend = TrimulKFK3CuTe(SM_VERSION)
    # The layouts are the same on any device. Stop at the launch boundary so the tests can exercise
    # both pitched and dense reads without asking this GPU to execute another SM's kernel.
    monkeypatch.setattr(backend, "run", lambda *args: args[-1])
    op = TrimulKFK3Op(backend, c, d)
    op._selections[n] = TrimulKFK3Selection(n, variant)

    def bf16(*shape: int) -> torch.Tensor:
        return torch.empty(shape, device="cuda", dtype=torch.bfloat16)

    return _K3Call(
        op,
        bf16(1, d, n, n),
        bf16(1, n, n, c),
        TrimulKFOutputFold(bf16(c, d), bf16(c, c), torch.empty(4 * c, device="cuda")),
        torch.empty(1, stats_rows(n), 2, device="cuda"),
        torch.empty(1, n, device="cuda", dtype=torch.int32),
    )


@pytest.mark.parametrize("name", ["x", "prod", "w_out", "w_gate", "vec", "stats", "actual_seqlen"])
@pytest.mark.parametrize("partial", [False, True], ids=["same-base", "16-byte-overlap"])
def test_k3_rejects_overlap_with_every_live_operand(name: str, partial: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    call = _k3_call(monkeypatch)
    folded = name in ("w_out", "w_gate", "vec")
    read = getattr(call.fold if folded else call, name)
    size = call.x.nbytes
    arena = torch.empty(2 * size + read.nbytes, dtype=torch.uint8, device="cuda")
    offset = size - 16 if partial else 0
    aliases = arena[offset : offset + read.nbytes].view(read.dtype).view_as(read)
    if folded:
        call.fold = replace(call.fold, **{name: aliases})
    else:
        setattr(call, name, aliases)
    out = arena[:size].view(call.x.dtype).view_as(call.x)
    with pytest.raises(ValueError, match=f"must not alias {name}"):
        call.run(out)
    # A neighbouring interval in the same allocation is safe, including across dtype views.
    start = offset + read.nbytes
    adjacent = arena[start : start + size].view(call.x.dtype).view_as(call.x)
    assert call.run(adjacent) is adjacent


def test_k3_pitched_overlap_uses_only_live_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    call = _k3_call(monkeypatch)
    _, d, n, _ = call.prod.shape
    size = call.x.numel()
    pitch = size + n
    arena = call.x.new_empty(d * n * pitch + size)
    call.prod = arena.as_strided((1, d, n, n), (d * n * pitch, n * pitch, pitch, 1))
    for offset in (n, (d * n - 1) * pitch + n):
        # Entirely inside a row's pad, or immediately past the last live column.
        out = arena[offset : offset + size].view_as(call.x)
        assert call.run(out) is out
    for offset in (n + 8, (d * n - 1) * pitch):
        # Cross from the padding into the next row, or touch the last row far beyond prod.nbytes.
        with pytest.raises(ValueError, match="must not alias prod"):
            call.run(arena[offset : offset + size].view_as(call.x))


def test_k3_centred_variant_checks_the_weights_it_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    call = _k3_call(monkeypatch, c=384, d=256, variant="K3_4")
    size = call.x.numel()
    unused = call.fold.w_gate.flatten()[:size].view_as(call.x)
    assert call.run(unused) is unused
    with pytest.raises(ValueError, match="must not alias w_gate"):
        call.run(call.fold.centred[1].flatten()[:size].view_as(call.x))


def test_k3_requires_operands_on_x_device_and_vector_alignment(monkeypatch: pytest.MonkeyPatch) -> None:
    call = _k3_call(monkeypatch)
    out = torch.empty_like(call.x)
    assert not call.op.accepts(call.prod.cpu(), call.x)
    with pytest.raises(ValueError, match="output must"):
        call.run(out.cpu())
    with pytest.raises(ValueError, match="actual_seqlen"):
        replace(call, actual_seqlen=call.actual_seqlen.cpu()).run(out)
    with pytest.raises(ValueError, match="fold on x's device"):
        replace(call, fold=TrimulKFOutputFold(call.fold.w_out.cpu(), call.fold.w_gate.cpu(), call.fold.vec.cpu())).run(
            out
        )
    with pytest.raises(ValueError, match="16-byte-aligned"):
        vec = call.fold.vec.new_empty(call.fold.vec.numel() + 1)[1:]
        replace(call, fold=replace(call.fold, vec=vec)).run(out)
    for stats in (
        call.stats.cpu(),
        torch.empty_like(call.stats.transpose(1, 2), memory_format=torch.contiguous_format).transpose(1, 2),
        call.stats.new_empty(call.stats.numel() + 1)[1:].view_as(call.stats),
    ):
        with pytest.raises(ValueError, match="row statistics"):
            replace(call, stats=stats).run(out)


def test_k1_requires_local_lengths_and_aligned_live_folds(monkeypatch: pytest.MonkeyPatch) -> None:
    call = _k3_call(monkeypatch)
    c = d = 32
    n = call.x.shape[1]
    op = TrimulKFK1Op(TrimulKFK1CuTe(SM_VERSION), c, d)
    monkeypatch.setattr(op.backend, "select", lambda *_: TrimulKFK1Selection(n, "K1_0"))
    monkeypatch.setattr(op.backend, "supports", lambda *_: True)
    assert op.accepts(call.x, call.actual_seqlen)
    assert not op.accepts(call.x, call.actual_seqlen.cpu())
    fold = TrimulKFInputFold(
        call.x.new_empty(2 * d, c), call.x.new_empty(2 * d, c), call.x.new_empty(4 * d, c), call.stats.new_empty(8 * d)
    )
    with pytest.raises(ValueError, match="fold on x's device"):
        op(
            call.x,
            call.actual_seqlen,
            TrimulKFInputFold(fold.proj.cpu(), fold.gate.cpu(), fold.interleaved.cpu(), fold.vec.cpu()),
            1e-5,
        )
    misaligned = fold.proj.new_empty(fold.proj.numel() + 1)[1:].view_as(fold.proj)
    with pytest.raises(ValueError, match="16-byte-aligned"):
        op(call.x, call.actual_seqlen, replace(fold, proj=misaligned), 1e-5)


def test_k1_launch_follows_force_cubin(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cached padded launch must give way to dense BF16 if only the dense image ships."""
    call = _k3_call(monkeypatch)
    backend = TrimulKFK1CuTe(SM_VERSION)
    op = TrimulKFK1Op(backend, 32, 32)
    monkeypatch.setattr(backend, "select", lambda c, d, n: TrimulKFK1Selection(n, "K1_0", "padded"))
    monkeypatch.setattr(backend, "supports", lambda *args: not backend.force_cubin())
    layouts = []
    monkeypatch.setattr(backend, "run", lambda *args: layouts.append(args[-1].ab_layout))
    fold = TrimulKFInputFold(
        call.x.new_empty(64, 32), call.x.new_empty(64, 32), call.x.new_empty(128, 32), call.stats.new_empty(256)
    )
    monkeypatch.delenv("CUTEDSL_FORCE_CUBIN", raising=False)
    op(call.x, call.actual_seqlen, fold, 1e-5)
    monkeypatch.setenv("CUTEDSL_FORCE_CUBIN", "1")
    op(call.x, call.actual_seqlen, fold, 1e-5)
    monkeypatch.delenv("CUTEDSL_FORCE_CUBIN")
    op(call.x, call.actual_seqlen, fold, 1e-5)
    assert layouts == ["padded", "dense", "padded"]


def test_k3_pitched_product_follows_force_cubin(monkeypatch: pytest.MonkeyPatch) -> None:
    """Switching to a library without the pitched K3 image must make K2 write dense products."""
    backend = TrimulKFK3CuTe(90)
    op = TrimulKFK3Op(backend, 384, 256)
    n = 504
    assert op.select(n).reads_pitch
    monkeypatch.setattr(backend, "supports_pitch", lambda *_: not backend.force_cubin())
    monkeypatch.delenv("CUTEDSL_FORCE_CUBIN", raising=False)
    assert op.reads_pitch(n, True)
    monkeypatch.setenv("CUTEDSL_FORCE_CUBIN", "1")
    assert not op.reads_pitch(n, True)
    monkeypatch.delenv("CUTEDSL_FORCE_CUBIN")
    assert op.reads_pitch(n, True)


def test_bound_ops_decline_another_architecture(monkeypatch: pytest.MonkeyPatch) -> None:
    call = _k3_call(monkeypatch)
    other_sm = 90 if SM_VERSION != 90 else 120
    assert not TrimulKFK1Op(TrimulKFK1CuTe(other_sm), 32, 32).accepts(call.x, call.actual_seqlen)
    assert not TrimulKFK2Op(TrimulKFK2CuTe(other_sm), 32, True).accepts(call.prod, call.prod)
    assert not TrimulKFK3Op(TrimulKFK3CuTe(other_sm), 32, 32).accepts(call.prod, call.x)


@pytest.mark.parametrize(
    ("module", "getter", "factory", "cache"),
    [
        (x_x, "_get_cute_dual_gemm_x_x", "DualGemmXxCuTe", "_DUAL_GEMM_XX_CUTE"),
        (x0_x1, "_get_cute_dual_gemm_x0_x1", "DualGemmX0X1CuTe", "_DUAL_GEMM_X0X1_CUTE"),
    ],
    ids=["input", "output"],
)
def test_regular_backend_does_not_reuse_a_foreign_sm(
    module: ModuleType, getter: str, factory: str, cache: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    sm = 90
    monkeypatch.setattr(module, "get_sm_version", lambda: sm)
    monkeypatch.setattr(module, factory, lambda: SimpleNamespace(_sm_version=sm))
    monkeypatch.setattr(module, cache, None)
    get = getattr(module, getter)
    first = get()
    assert first._sm_version == 90 and first is get()
    sm = 100
    second = get()
    assert second._sm_version == 100 and second is not first and second is get()


def test_k1_bounds_use_the_actual_plane_pitch(monkeypatch: pytest.MonkeyPatch) -> None:
    n = 520
    max_dense = MAX_LAUNCH_ROWS // (n * n)
    sm120 = TrimulKFK1Op(TrimulKFK1CuTe(120), 64, 64)
    assert sm120._launch_size_ok(max_dense, n)
    assert not sm120._launch_size_ok(max_dense + 1, n)
    sm100 = TrimulKFK1Op(TrimulKFK1CuTe(100), 64, 64)
    monkeypatch.setattr(sm100.backend, "select", lambda *_: TrimulKFK1Selection(n, "K1_B0", "padded"))
    monkeypatch.setattr(sm100.backend, "supports", lambda *_: True)
    assert not sm100._launch_size_ok(max_dense, n)


def test_k3_bounds_tile_and_length_counts_without_limiting_total_elements() -> None:
    op = TrimulKFK3Op(TrimulKFK3CuTe(120), 64, 64)
    limit = 2**31 - 1
    assert op._launch_size_ok(limit // 8, 8)
    assert not op._launch_size_ok(limit // 8 + 1, 8)  # too many row lengths
    assert not op._launch_size_ok(limit // (1024**2 // 64) + 1, 1024)  # too many 64-row tiles
    assert op._launch_size_ok(4096, 1024)  # over 2**31 rows, but lengths and tile counts still fit
