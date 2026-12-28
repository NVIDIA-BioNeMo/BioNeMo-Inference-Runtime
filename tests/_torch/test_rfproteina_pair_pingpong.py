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
"""Tests for pair-track 2-buffer ping-pong and in-place PairTransition."""

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from bionemo_ir._torch.attention_backend.utils import (
    PrecomputedPairMasks,
    PrecomputedSingleMasks,
    precompute_pair_masks,
    precompute_single_masks,
)
from bionemo_ir._torch.custom_ops.fused_pair_injection import PairInjection
from bionemo_ir._torch.layers.transformers.blocks import PairUpdateBlock
from bionemo_ir._torch.layers.transformers.local_latents_transformer import (
    LocalLatentsTransformer,
    _masked_pair,
)
from bionemo_ir._torch.layers.transition import PairTransition
from bionemo_ir._torch.layers.triangle_nodes import (
    TriangleMultiplicationMetadata,
    TriangleMultiplicationNode,
    TriangleMultiplicationNodeType,
    _KFFolds,
    precompute_trimul_metadata,
)
from bionemo_ir._torch.utils.auto_chunk import ChunkPolicy
from bionemo_ir.models.rfproteina.config import RFProteinaTrunkConfig, trunk_graph_config
from tests._torch import init_module_weights

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _reference_pair_update(
    block: PairUpdateBlock,
    single: torch.Tensor,
    pair: torch.Tensor,
    mask: torch.Tensor,
    trimul_metadata: TriangleMultiplicationMetadata,
    precomputed_masks: PrecomputedPairMasks | None,
    precomputed_single_masks: PrecomputedSingleMasks | None,
) -> torch.Tensor:
    """Out-of-place reference execution of PairUpdateBlock without ping-pong or in-place transition."""
    pair_mask = (
        precomputed_masks.pair_mask if precomputed_masks is not None else mask.unsqueeze(-1) & mask.unsqueeze(-2)
    )
    pair_mask = pair_mask.to(torch.bool)
    excluded = precomputed_single_masks.excluded if precomputed_single_masks is not None else None
    single = single.masked_fill(~mask.unsqueeze(-1) if excluded is None else excluded, 0)
    row, column = block.linear_x(block.layer_norm_in(single)).chunk(2, dim=-1)
    pair_mask_value = precomputed_masks.value_mask if precomputed_masks is not None else None
    if pair_mask_value is None or pair_mask_value.dtype != pair.dtype:
        pair_mask_value = pair_mask.unsqueeze(-1).to(pair.dtype)

    out = block.pair_injection(pair, row, column, pair_mask_value, inplace=False)
    if block.use_tri_mult:
        if block.tri_mult_out.can_fuse_residual(out):
            out = block.tri_mult_out(out, pair_mask, trimul_metadata=trimul_metadata, residual=True)
        else:
            update = block.tri_mult_out(out, pair_mask, trimul_metadata=trimul_metadata)
            out = block._masked_residual(out, update, pair_mask_value)
        if block.tri_mult_in.can_fuse_residual(out):
            out = block.tri_mult_in(out, pair_mask, trimul_metadata=trimul_metadata, residual=True)
        else:
            update = block.tri_mult_in(out, pair_mask, trimul_metadata=trimul_metadata)
            out = block._masked_residual(out, update, pair_mask_value)
    return block.transition_out(out, mask=pair_mask_value, residual=True, inplace=False)


def _make_pair_block(
    *,
    token_dim: int = 64,
    pair_dim: int = 32,
    trimul_hidden_dim: int = 16,
    dtype: torch.dtype = torch.bfloat16,
    pair_write: str = "sum",
    use_tri_mult: bool = True,
) -> PairUpdateBlock:
    block = PairUpdateBlock(
        layer_idx=0,
        token_dim=token_dim,
        pair_dim=pair_dim,
        trimul_hidden_dim=trimul_hidden_dim,
        pair_transition_expansion=2,
        pair_mask_left_aligned=True,
        trimul_high_precision=dtype == torch.float32,
        eps=1e-5,
        dtype=dtype,
        pair_write=pair_write,
        use_tri_mult=use_tri_mult,
    )
    return init_module_weights(block.cuda().eval())


# ---------------------------------------------------------------------------
# PairTransition tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("mask_kind", [None, "3d", "4d"], ids=["unmasked", "mask3d", "mask4d"])
@pytest.mark.parametrize("chunk_rows", [None, 8], ids=["dense", "chunked"])
def test_pair_transition_inplace_bitwise_and_aliasing(
    dtype: torch.dtype,
    mask_kind: str | None,
    chunk_rows: int | None,
) -> None:
    """In-place PairTransition matches out-of-place bitwise and aliases z iff residual=True."""
    torch.manual_seed(7)
    policy = None if chunk_rows is None else ChunkPolicy(chunk_size=chunk_rows, dim=1, min_rank=4, min_size=1)
    layer = init_module_weights(
        PairTransition(c_z=32, n=2, eps=1e-5, dtype=dtype, auto_chunk_policy=policy).cuda().eval()
    )

    z_orig = torch.randn(2, 16, 16, 32, device="cuda", dtype=dtype)
    if policy is not None:
        assert policy.should_chunk(z_orig)
    mask: torch.Tensor | None = None
    if mask_kind is not None:
        m = torch.ones(2, 16, 16, device="cuda", dtype=dtype)
        m[0, 11:, :] = 0
        m[0, :, 11:] = 0
        mask = m if mask_kind == "3d" else m.unsqueeze(-1)

    with torch.inference_mode():
        z_ref = z_orig.clone()
        expected = layer(z_ref, mask=mask, residual=True, inplace=False)
        assert torch.equal(z_ref, z_orig)
        assert expected.data_ptr() != z_ref.data_ptr()

        z_in = z_orig.clone()
        actual = layer(z_in, mask=mask, residual=True, inplace=True)
        assert actual.data_ptr() == z_in.data_ptr()
        assert torch.equal(actual, expected)

        # inplace=True without residual must not mutate caller storage.
        z_no_res = z_orig.clone()
        no_res_out = layer(z_no_res, mask=mask, residual=False, inplace=True)
        assert torch.equal(z_no_res, z_orig)
        assert no_res_out.data_ptr() != z_no_res.data_ptr()


@pytest.mark.parametrize("chunk_rows", [None, 8], ids=["dense", "chunked"])
def test_pair_transition_broadcast_mask_does_not_mutate_input(chunk_rows: int | None) -> None:
    """When mask broadcasts z along batch dim, inplace=True falls back cleanly without mutating z."""
    torch.manual_seed(8)
    policy = None if chunk_rows is None else ChunkPolicy(chunk_size=chunk_rows, dim=1, min_rank=4, min_size=1)
    layer = init_module_weights(
        PairTransition(c_z=32, n=2, eps=1e-5, dtype=torch.bfloat16, auto_chunk_policy=policy).cuda().eval()
    )
    z = torch.randn(1, 16, 16, 32, device="cuda", dtype=torch.bfloat16)
    z_orig = z.clone()
    if policy is not None:
        assert policy.should_chunk(z)
    mask = torch.ones(2, 16, 16, 1, device="cuda", dtype=torch.bfloat16)
    mask[1, 10:, :] = 0

    with torch.inference_mode():
        expected = layer(z.clone(), mask=mask, residual=True, inplace=False)
        actual = layer(z, mask=mask, residual=True, inplace=True)

    assert actual.shape == (2, 16, 16, 32)
    assert torch.equal(z, z_orig), "broadcasting mask must never mutate z"
    assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    ("z_shape", "mask_shape", "min_rank"),
    [
        ((16, 16, 32), (16, 16), 3),
        ((2, 16, 16, 32), (2, 16, 16), 4),
    ],
    ids=["3d_z_2d_mask", "4d_z_3d_mask"],
)
def test_pair_transition_chunked_inplace_negative_dim(
    z_shape: tuple[int, ...],
    mask_shape: tuple[int, ...],
    min_rank: int,
) -> None:
    """Chunked in-place PairTransition handles negative policy.dim=-3 for 2D and 3D masks."""
    torch.manual_seed(9)
    policy = ChunkPolicy(chunk_size=8, dim=-3, min_rank=min_rank, min_size=1)
    layer = init_module_weights(
        PairTransition(c_z=32, n=2, eps=1e-5, dtype=torch.bfloat16, auto_chunk_policy=policy).cuda().eval()
    )
    z_orig = torch.randn(z_shape, device="cuda", dtype=torch.bfloat16)
    assert policy.should_chunk(z_orig)
    mask = torch.ones(mask_shape, device="cuda", dtype=torch.bfloat16)
    mask[..., 11:, :] = 0

    with torch.inference_mode():
        expected = layer(z_orig.clone(), mask=mask, residual=True, inplace=False)
        z_in = z_orig.clone()
        actual = layer(z_in, mask=mask, residual=True, inplace=True)

    assert actual.data_ptr() == z_in.data_ptr()
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("chunk_rows", [None, 8], ids=["dense", "chunked"])
def test_pair_transition_expanded_view_does_not_mutate_or_crash(chunk_rows: int | None) -> None:
    """PairTransition(..., residual=True, inplace=True) safely falls back on expanded non-contiguous views."""
    torch.manual_seed(10)
    policy = None if chunk_rows is None else ChunkPolicy(chunk_size=chunk_rows, dim=1, min_rank=4, min_size=1)
    layer = init_module_weights(
        PairTransition(c_z=32, n=2, eps=1e-5, dtype=torch.bfloat16, auto_chunk_policy=policy).cuda().eval()
    )
    base = torch.randn(1, 16, 16, 32, device="cuda", dtype=torch.bfloat16)
    base_orig = base.clone()
    z_view = base.expand(2, 16, 16, 32)
    if policy is not None:
        assert policy.should_chunk(z_view)
    mask = torch.ones(2, 16, 16, 1, device="cuda", dtype=torch.bfloat16)
    mask[1, 9:, :] = 0

    with torch.inference_mode():
        expected = layer(z_view, mask=mask, residual=True, inplace=False)
        actual = layer(z_view, mask=mask, residual=True, inplace=True)

    assert torch.equal(base, base_orig), "expanded base storage must remain untouched"
    assert torch.equal(actual, expected)


def test_pair_transition_fused_retries_out_none_when_out_declined() -> None:
    """_forward_fused retries op(..., out=None) if op(..., out=x) declines (e.g. 32B SM100 alignment)."""
    torch.manual_seed(12)
    layer = init_module_weights(PairTransition(c_z=32, n=2, eps=1e-5, dtype=torch.bfloat16).cuda().eval())
    seen_out_is_none: list[bool] = []

    class _StubFusedOp:
        def accepts(self, *_args: object) -> bool:
            return True

        def __call__(
            self,
            normed: torch.Tensor,
            _w1: torch.Tensor,
            _b1: torch.Tensor | None,
            _w2: torch.Tensor,
            _b2: torch.Tensor | None,
            residual: torch.Tensor,
            _mask: torch.Tensor | None,
            out: torch.Tensor | None = None,
        ) -> torch.Tensor | None:
            seen_out_is_none.append(out is None)
            if out is not None:
                return None
            return residual + normed

    layer._w_norm_op = None
    layer._fused_mlp_ops[True] = _StubFusedOp()
    z = torch.randn(1, 8, 8, 32, device="cuda", dtype=torch.bfloat16)
    z_orig = z.clone()
    mask = torch.ones(1, 8, 8, 1, device="cuda", dtype=torch.bfloat16)

    with torch.inference_mode():
        out = layer(z, mask=mask, residual=True, inplace=True)

    assert seen_out_is_none == [False, True]
    assert out.data_ptr() != z.data_ptr()
    assert torch.equal(z, z_orig)


def test_pair_transition_w_norm_routes_inplace_and_respects_grad() -> None:
    """_forward_w_norm passes out=z only under no_grad with residual+inplace and yields to autograd."""
    torch.manual_seed(11)
    layer = init_module_weights(PairTransition(c_z=32, n=2, eps=1e-5, dtype=torch.bfloat16).cuda().eval())
    recorded: list[tuple[bool, int | None, int]] = []

    class _StubWNormOp:
        runs_e4m3 = False

        def accepts(self, x: torch.Tensor, row_mask: torch.Tensor | None) -> bool:
            return x.dtype == torch.bfloat16

        def launch(
            self,
            x: torch.Tensor,
            row_mask: torch.Tensor | None,
            pack: object,
            eps: float,
            *,
            residual: bool,
            out: torch.Tensor | None = None,
        ) -> torch.Tensor:
            recorded.append((residual, None if out is None else out.data_ptr(), x.data_ptr()))
            target = torch.empty_like(x) if out is None else out
            target.copy_(x + 1 if residual else x)
            return target

    device = torch.device("cuda", torch.cuda.current_device())
    pack_image = torch.zeros(64, device=device, dtype=torch.bfloat16)
    pack_vec = torch.zeros(32, device=device, dtype=torch.float32)
    layer._w_norm_op = _StubWNormOp()
    layer._w_norm_pack = SimpleNamespace(device=device, ab_dtype="bf16", image=pack_image, vec=pack_vec)
    layer._w_norm_state = layer._w_norm_weight_state(layer._w_norm_parts())

    z = torch.randn(1, 8, 8, 32, device="cuda", dtype=torch.bfloat16)
    mask = torch.ones(1, 8, 8, 1, device="cuda", dtype=torch.bfloat16)

    with torch.inference_mode():
        out_oo = layer(z.clone(), mask=mask, residual=True, inplace=False)
        z_ip = z.clone()
        out_ip = layer(z_ip, mask=mask, residual=True, inplace=True)
        # If x overlaps pack storage, _forward_w_norm must pass out=None rather than crashing.
        z_alias_pack = torch.randn(1, 8, 8, 32, device="cuda", dtype=torch.bfloat16)
        layer._w_norm_pack = SimpleNamespace(device=device, ab_dtype="bf16", image=z_alias_pack.view(-1), vec=pack_vec)
        out_alias = layer(z_alias_pack, mask=mask, residual=True, inplace=True)
        layer._w_norm_pack = SimpleNamespace(device=device, ab_dtype="bf16", image=pack_image, vec=pack_vec)
    assert out_ip.data_ptr() == z_ip.data_ptr()
    assert torch.equal(out_ip, out_oo)
    assert out_alias.data_ptr() != z_alias_pack.data_ptr()
    assert recorded == [
        (True, None, recorded[0][2]),
        (True, z_ip.data_ptr(), z_ip.data_ptr()),
        (True, None, z_alias_pack.data_ptr()),
    ]

    # Under autograd with requires_grad=True, w_norm must be bypassed completely.
    recorded.clear()
    z_grad = z.clone().requires_grad_(True)
    out_grad = layer(z_grad, mask=mask, residual=True, inplace=True)
    assert recorded == []
    assert out_grad.data_ptr() != z_grad.data_ptr()
    out_grad.sum().backward()
    assert z_grad.grad is not None and torch.isfinite(z_grad.grad).all()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
def test_pair_transition_autograd_ignores_inplace(dtype: torch.dtype) -> None:
    """When gradients are enabled, PairTransition(inplace=True) never mutates z and preserves gradients."""
    torch.manual_seed(13)
    layer = init_module_weights(PairTransition(c_z=32, n=2, eps=1e-5, dtype=dtype).cuda().train())
    z_base = torch.randn(2, 8, 8, 32, device="cuda", dtype=dtype)
    mask = torch.ones(2, 8, 8, 1, device="cuda", dtype=dtype)
    mask[0, 5:, :] = 0

    z_ref = z_base.clone().requires_grad_(True)
    out_ref = layer(z_ref, mask=mask, residual=True, inplace=False)
    out_ref.sum().backward()
    grad_ref = z_ref.grad.clone()
    layer.zero_grad(set_to_none=True)

    z_ip = z_base.clone().requires_grad_(True)
    out_ip = layer(z_ip, mask=mask, residual=True, inplace=True)
    assert out_ip.data_ptr() != z_ip.data_ptr()
    assert torch.equal(z_ip.detach(), z_base)
    assert torch.equal(out_ip.detach(), out_ref.detach())
    out_ip.sum().backward()
    assert torch.equal(z_ip.grad, grad_ref)


# ---------------------------------------------------------------------------
# PairInjection tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pair_write", ["sum", "hadamard"])
def test_pair_injection_inplace_edge_cases(pair_write: str) -> None:
    """PairInjection(..., inplace=True) covers contiguous, non-contiguous, expanded, mixed-dtype, CPU, and autograd."""
    torch.manual_seed(15)
    batch, tokens, pair_dim = 2, 16, 32
    inj_cuda = PairInjection(pair_dim=pair_dim, pair_write=pair_write, dtype=torch.bfloat16).cuda()
    inj_eager = PairInjection(pair_dim=pair_dim, pair_write=pair_write, dtype=torch.bfloat16).cuda()
    inj_eager._fused_kernel = None
    inj_cpu = PairInjection(pair_dim=pair_dim, pair_write=pair_write, dtype=torch.float32)

    proj = torch.randn(batch, tokens, 2 * pair_dim, device="cuda", dtype=torch.bfloat16)
    row, column = proj.chunk(2, dim=-1)
    mask = torch.ones(batch, tokens, tokens, 1, device="cuda", dtype=torch.bfloat16)
    mask[0, 11:, :] = 0

    with torch.inference_mode():
        # 1. Contiguous CUDA (fused + eager) writes in place and matches out-of-place bitwise.
        pair = torch.randn(batch, tokens, tokens, pair_dim, device="cuda", dtype=torch.bfloat16)
        for mod in (inj_cuda, inj_eager):
            expected = mod(pair.clone(), row, column, mask, inplace=False)
            p_in = pair.clone()
            actual = mod(p_in, row, column, mask, inplace=True)
            assert actual.data_ptr() == p_in.data_ptr()
            assert torch.equal(actual, expected)

        # 2. Non-contiguous transpose view does not mutate source and matches out-of-place bitwise.
        trans_base = torch.randn(batch, tokens, pair_dim, tokens, device="cuda", dtype=torch.bfloat16)
        trans_orig = trans_base.clone()
        trans_view = trans_base.transpose(2, 3)
        for mod in (inj_cuda, inj_eager):
            expected = mod(trans_view, row, column, mask, inplace=False)
            actual = mod(trans_view, row, column, mask, inplace=True)
            assert torch.equal(trans_base, trans_orig)
            assert torch.equal(actual, expected)

        # 3. Expanded view does not crash or mutate base on CUDA fused or eager paths.
        exp_base = torch.randn(1, tokens, tokens, pair_dim, device="cuda", dtype=torch.bfloat16)
        exp_orig = exp_base.clone()
        exp_view = exp_base.expand(batch, tokens, tokens, pair_dim)
        for mod in (inj_cuda, inj_eager):
            expected = mod(exp_view, row, column, mask, inplace=False)
            actual = mod(exp_view, row, column, mask, inplace=True)
            assert torch.equal(exp_base, exp_orig)
            assert torch.equal(actual, expected)

        # 4. Mixed dtype (bf16 pair + fp32 row/column) promotes to fp32 without mutating pair.
        pair_bf16 = pair.clone()
        pair_bf16_orig = pair_bf16.clone()
        row_fp32 = row.float()
        col_fp32 = column.float()
        for mod in (inj_cuda, inj_eager):
            expected = mod(pair_bf16.clone(), row_fp32, col_fp32, mask, inplace=False)
            actual = mod(pair_bf16, row_fp32, col_fp32, mask, inplace=True)
            assert actual.dtype == torch.float32
            assert torch.equal(pair_bf16, pair_bf16_orig)
            assert torch.equal(actual, expected)

        # 5. CPU / eager path: contiguous aliases, expanded & mixed-dtype stay out of place.
        cpu_pair = torch.randn(batch, tokens, tokens, pair_dim, dtype=torch.float32)
        cpu_row, cpu_col = torch.randn(batch, tokens, 2 * pair_dim, dtype=torch.float32).chunk(2, dim=-1)
        cpu_mask = mask.cpu().float()
        cpu_exp = inj_cpu(cpu_pair.clone(), cpu_row, cpu_col, cpu_mask, inplace=False)
        cpu_in = cpu_pair.clone()
        cpu_act = inj_cpu(cpu_in, cpu_row, cpu_col, cpu_mask, inplace=True)
        assert cpu_act.data_ptr() == cpu_in.data_ptr()
        assert torch.equal(cpu_act, cpu_exp)

        cpu_base = torch.randn(1, tokens, tokens, pair_dim, dtype=torch.float32)
        cpu_base_orig = cpu_base.clone()
        cpu_view = cpu_base.expand(batch, tokens, tokens, pair_dim)
        assert torch.equal(
            inj_cpu(cpu_view, cpu_row, cpu_col, cpu_mask, inplace=True),
            inj_cpu(cpu_view, cpu_row, cpu_col, cpu_mask, inplace=False),
        )
        assert torch.equal(cpu_base, cpu_base_orig)

    # 6. Autograd (requires_grad=True) never mutates pair and preserves gradients on CUDA and CPU.
    for mod, p0, r0, c0, m0 in (
        (inj_cuda, pair, row, column, mask),
        (inj_cpu, cpu_pair, cpu_row, cpu_col, cpu_mask),
    ):
        p_ref = p0.clone().requires_grad_(True)
        r_ref = r0.clone().requires_grad_(True)
        c_ref = c0.clone().requires_grad_(True)
        out_ref = mod(p_ref, r_ref, c_ref, m0, inplace=False)
        out_ref.sum().backward()

        p_ip = p0.clone().requires_grad_(True)
        r_ip = r0.clone().requires_grad_(True)
        c_ip = c0.clone().requires_grad_(True)
        out_ip = mod(p_ip, r_ip, c_ip, m0, inplace=True)
        assert out_ip.data_ptr() != p_ip.data_ptr()
        assert torch.equal(p_ip.detach(), p0)
        assert torch.equal(out_ip.detach(), out_ref.detach())
        out_ip.sum().backward()
        assert torch.equal(p_ip.grad, p_ref.grad)
        assert torch.equal(r_ip.grad, r_ref.grad)
        assert torch.equal(c_ip.grad, c_ref.grad)


# ---------------------------------------------------------------------------
# TriangleMultiplicationNode out= threading tests
# ---------------------------------------------------------------------------


def test_trimul_kf_threads_disjoint_out_and_rejects_unsafe_buffers() -> None:
    """TriangleMultiplicationNode passes out= to K3 iff no_grad, matching layout, and disjoint from x."""
    torch.manual_seed(17)
    node = init_module_weights(
        TriangleMultiplicationNode(
            layer_idx=0,
            dim=32,
            hidden_dim=16,
            multiplication_type=TriangleMultiplicationNodeType.OUTGOING,
            dtype=torch.bfloat16,
            high_precision=False,
        )
        .cuda()
        .eval()
    )

    seen_out_ptrs: list[int | None] = []

    class _StubK1:
        def accepts_pair(self, x: torch.Tensor) -> bool:
            return True

        def accepts(self, x: torch.Tensor, seqlen: torch.Tensor) -> bool:
            return True

        def select(self, n: int, *, transpose_ab: bool = False) -> SimpleNamespace:
            return SimpleNamespace(
                ab_dtype="bf16",
                gemm_e4m3=False,
                planes=lambda *_args, **_kwargs: None,
            )

        def _run_selected(
            self,
            x: torch.Tensor,
            seqlen: torch.Tensor,
            fold: Any,
            eps: float,
            launch: Any,
        ) -> tuple[torch.Tensor, torch.Tensor, None]:
            b, n, _, _ = x.shape
            a = torch.zeros(b, 16, n, n, device=x.device, dtype=x.dtype)
            return a, a, None

    class _StubK2:
        transpose_e4m3 = False

        def select(self, n: int) -> None:
            return None

        def _run_selected(
            self,
            a: torch.Tensor,
            b: torch.Tensor,
            tile: Any,
            pitched: Any,
            prod_scale: float,
        ) -> torch.Tensor:
            return torch.zeros_like(a)

    class _StubK3:
        def reads_pitch(self, n: int, residual: bool) -> bool:
            return False

        def select(self, n: int) -> None:
            return None

        def _run_selected(
            self,
            prod: torch.Tensor,
            x: torch.Tensor,
            fold: Any,
            stats: Any,
            eps: float,
            selection: Any,
            actual_seqlen: torch.Tensor,
            out: torch.Tensor | None = None,
        ) -> torch.Tensor:
            seen_out_ptrs.append(None if out is None else out.data_ptr())
            target = torch.empty_like(x) if out is None else out
            target.copy_(x)
            return target

    device = torch.device("cuda", torch.cuda.current_device())
    x = torch.randn(1, 16, 16, 32, device=device, dtype=torch.bfloat16)
    mask = torch.ones(1, 16, 16, device=device, dtype=torch.bool)
    meta = TriangleMultiplicationMetadata()
    good_out = torch.empty_like(x)
    bad_shape = torch.empty(1, 8, 8, 32, device=device, dtype=torch.bfloat16)
    bad_dtype = torch.empty_like(x, dtype=torch.float32)
    non_contig = torch.empty(1, 16, 32, 16, device=device, dtype=torch.bfloat16).transpose(2, 3)
    fold_alias_out = torch.empty_like(x)

    node._ops_device = device.index
    node._kf_ops = (_StubK1(), _StubK2(), _StubK3())
    node._kf_folds = _KFFolds(
        bf16=SimpleNamespace(device=device, ab_dtype="bf16", gemm_e4m3=False, prod_scale=1.0),
        output=SimpleNamespace(
            device=device,
            w_out=fold_alias_out.view(-1)[: 32 * 16].view(32, 16),
            w_gate=torch.zeros(32, 32, device=device, dtype=torch.bfloat16),
            vec=torch.zeros(4 * 32, device=device, dtype=torch.float32),
            e4m3_w_out=None,
            e4m3_w_gate=None,
            e4m3_vec=None,
            centred=None,
        ),
        e4m3=None,
    )

    with torch.inference_mode():
        # Valid disjoint buffer is forwarded to K3.
        res = node(x, mask, meta, residual=True, out=good_out)
        assert res.data_ptr() == good_out.data_ptr()
        # Aliasing x, wrong shape, wrong dtype, non-contiguous, or aliasing folds.output must fall back to out=None.
        node(x, mask, meta, residual=True, out=x)
        node(x, mask, meta, residual=True, out=bad_shape)
        node(x, mask, meta, residual=True, out=bad_dtype)
        node(x, mask, meta, residual=True, out=non_contig)
        node(x, mask, meta, residual=True, out=fold_alias_out)

    assert seen_out_ptrs == [good_out.data_ptr(), None, None, None, None, None]

    # When gradients are enabled and x requires grad, KF is bypassed and autograd runs cleanly.
    seen_out_ptrs.clear()
    x_grad = x.clone().requires_grad_(True)
    buf_before = good_out.clone()
    out_grad = node(x_grad, mask, meta, residual=True, out=good_out)
    assert seen_out_ptrs == []
    assert torch.equal(good_out, buf_before)
    out_grad.sum().backward()
    assert x_grad.grad is not None and torch.isfinite(x_grad.grad).all()


# ---------------------------------------------------------------------------
# PairUpdateBlock tests (parity, immutability, KF ping-pong, VRAM drop)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("masked", [False, True], ids=["unmasked", "masked"])
@pytest.mark.parametrize("pair_write", ["sum", "hadamard"])
@pytest.mark.parametrize("use_tri_mult", [True, False], ids=["trimul", "notrimul"])
def test_pair_update_block_bitwise_parity_and_immutability(
    dtype: torch.dtype,
    masked: bool,
    pair_write: str,
    use_tri_mult: bool,
) -> None:
    """PairUpdateBlock matches out-of-place reference bitwise and never mutates caller's pair."""
    torch.manual_seed(23)
    block = _make_pair_block(dtype=dtype, pair_write=pair_write, use_tri_mult=use_tri_mult)

    single = torch.randn(2, 16, 64, device="cuda", dtype=dtype)
    pair = torch.randn(2, 16, 16, 32, device="cuda", dtype=dtype)
    pair_orig = pair.clone()
    mask = torch.ones(2, 16, device="cuda", dtype=torch.bool)
    if masked:
        mask[0, 11:] = False
        mask[1, 13:] = False
    pm = mask.unsqueeze(-1) & mask.unsqueeze(-2)
    pre_pm = precompute_pair_masks("CuTeDSL", pm, inf=1e4, dtype=dtype, activation_dtype=dtype)
    pre_sm = precompute_single_masks("SDPA", mask, inf=1e4, activation_dtype=dtype)
    tm = precompute_trimul_metadata(pair, pre_pm.mask_bias, pre_pm.mask_bias_transposed, enabled=True)

    with torch.inference_mode():
        expected = _reference_pair_update(block, single, pair_orig.clone(), mask, tm, pre_pm, pre_sm)
        actual = block(single, pair, mask, tm, precomputed_masks=pre_pm, precomputed_single_masks=pre_sm)

    assert torch.equal(pair, pair_orig), "caller pair input must not be mutated"
    assert actual.data_ptr() != pair.data_ptr()
    assert torch.equal(actual, expected)


def test_pair_update_block_kf_two_buffer_pingpong(monkeypatch: pytest.MonkeyPatch) -> None:
    """With KF active, tri_mult_out writes buf_b (or pair_scratch), tri_mult_in writes out=buf_a, transition is inplace."""
    torch.manual_seed(31)
    block = _make_pair_block(dtype=torch.bfloat16)

    single = torch.randn(1, 16, 64, device="cuda", dtype=torch.bfloat16)
    pair = torch.randn(1, 16, 16, 32, device="cuda", dtype=torch.bfloat16)
    pair_orig = pair.clone()
    mask = torch.ones(1, 16, device="cuda", dtype=torch.bool)
    pm = mask.unsqueeze(-1) & mask.unsqueeze(-2)
    pre_pm = precompute_pair_masks("CuTeDSL", pm, inf=1e4, dtype=torch.bfloat16, activation_dtype=torch.bfloat16)
    pre_sm = precompute_single_masks("SDPA", mask, inf=1e4, activation_dtype=torch.bfloat16)
    tm = precompute_trimul_metadata(pair, pre_pm.mask_bias, pre_pm.mask_bias_transposed, enabled=True)

    trace: dict[str, tuple[int, int | None, int]] = {}
    for name, node in (("out", block.tri_mult_out), ("in", block.tri_mult_in)):
        node._kf_ops = (object(), object(), object())
        monkeypatch.setattr(node, "can_fuse_residual", lambda _x: True)

        def _fake_forward(
            x: torch.Tensor,
            _mask: torch.Tensor | None,
            trimul_metadata: TriangleMultiplicationMetadata | None = None,
            *,
            residual: bool = False,
            out: torch.Tensor | None = None,
            _name: str = name,
        ) -> torch.Tensor:
            target = torch.empty_like(x) if out is None else out
            target.copy_(x)
            trace[_name] = (x.data_ptr(), None if out is None else out.data_ptr(), target.data_ptr())
            return target

        monkeypatch.setattr(node, "forward", _fake_forward)

    with torch.inference_mode():
        # Case 1: standalone (pair_scratch=None) -> tri_mult_out allocates buf_b, tri_mult_in writes out=buf_a.
        result = block(single, pair, mask, tm, precomputed_masks=pre_pm, precomputed_single_masks=pre_sm)
        assert torch.equal(pair, pair_orig)
        buf_a_ptr, out_arg_ptr, buf_b_ptr = trace["out"]
        in_x_ptr, in_out_ptr, in_res_ptr = trace["in"]
        assert buf_a_ptr != pair.data_ptr()
        assert out_arg_ptr is None
        assert buf_b_ptr != buf_a_ptr
        assert in_x_ptr == buf_b_ptr
        assert in_out_ptr == buf_a_ptr
        assert in_res_ptr == buf_a_ptr
        assert result.data_ptr() == buf_a_ptr

        # Case 2: with pair_scratch -> tri_mult_out writes out=pair_scratch, tri_mult_in writes out=buf_a.
        scratch = torch.empty_like(pair)
        result2 = block(
            single,
            pair,
            mask,
            tm,
            precomputed_masks=pre_pm,
            precomputed_single_masks=pre_sm,
            pair_scratch=scratch,
        )
        assert torch.equal(pair, pair_orig)
        buf_a_ptr2, out_arg_ptr2, buf_b_ptr2 = trace["out"]
        in_x_ptr2, in_out_ptr2, in_res_ptr2 = trace["in"]
        assert out_arg_ptr2 == scratch.data_ptr()
        assert buf_b_ptr2 == scratch.data_ptr()
        assert in_x_ptr2 == scratch.data_ptr()
        assert in_out_ptr2 == buf_a_ptr2
        assert in_res_ptr2 == buf_a_ptr2
        assert result2.data_ptr() == buf_a_ptr2

        # Case 3: pair_scratch overlapping pair with inplace_pair=False must be ignored.
        result3 = block(
            single,
            pair,
            mask,
            tm,
            precomputed_masks=pre_pm,
            precomputed_single_masks=pre_sm,
            inplace_pair=False,
            pair_scratch=pair,
        )
        assert torch.equal(pair, pair_orig), (
            "pair_scratch overlapping pair must not mutate pair when inplace_pair=False"
        )
        assert trace["out"][1] is None
        assert result3.data_ptr() != pair.data_ptr()


def test_pair_update_block_peak_memory_drop_b4_n256() -> None:
    """PairUpdateBlock at (B=4, N=256) BF16 matches real out-of-place baseline and lowers peak CUDA memory."""
    torch.manual_seed(37)
    dtype = torch.bfloat16
    batch, tokens, token_dim, pair_dim, hidden_dim = 4, 256, 768, 384, 256
    block = init_module_weights(
        PairUpdateBlock(
            layer_idx=0,
            token_dim=token_dim,
            pair_dim=pair_dim,
            trimul_hidden_dim=hidden_dim,
            pair_transition_expansion=2,
            pair_mask_left_aligned=True,
            trimul_high_precision=False,
            eps=1e-5,
            dtype=dtype,
        )
        .cuda()
        .eval()
    )

    single = torch.randn(batch, tokens, token_dim, device="cuda", dtype=dtype)
    pair = torch.randn(batch, tokens, tokens, pair_dim, device="cuda", dtype=dtype)
    mask = torch.ones(batch, tokens, device="cuda", dtype=torch.bool)
    pm = mask.unsqueeze(-1) & mask.unsqueeze(-2)
    pre_pm = precompute_pair_masks("CuTeDSL", pm, inf=1e4, dtype=dtype, activation_dtype=dtype)
    pre_sm = precompute_single_masks("SDPA", mask, inf=1e4, activation_dtype=dtype)
    tm = precompute_trimul_metadata(pair, pre_pm.mask_bias, pre_pm.mask_bias_transposed, enabled=True)

    has_kf = block.tri_mult_out.kf_available and block.tri_mult_in.kf_available

    with torch.inference_mode():
        # Warmup both paths so caches/compilations do not skew peak stats.
        out_ref = _reference_pair_update(block, single, pair, mask, tm, pre_pm, pre_sm)
        pair_inplace = pair.clone()
        out_opt = block(
            single, pair_inplace, mask, tm, precomputed_masks=pre_pm, precomputed_single_masks=pre_sm, inplace_pair=True
        )
        if has_kf:
            assert out_opt.data_ptr() == pair_inplace.data_ptr()
        assert torch.equal(out_opt, out_ref)
        del out_opt, out_ref, pair_inplace
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        # Real baseline: out-of-place PairTransition(..., inplace=False) and tri_mult(..., out=None).
        torch.cuda.reset_peak_memory_stats()
        out_base = _reference_pair_update(block, single, pair, mask, tm, pre_pm, pre_sm)
        torch.cuda.synchronize()
        peak_baseline = torch.cuda.max_memory_allocated()
        del out_base

        # Ping-pong path: caller owns mutable pair storage (matching LocalLatentsTransformer).
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        out_pingpong = block(
            single, pair, mask, tm, precomputed_masks=pre_pm, precomputed_single_masks=pre_sm, inplace_pair=True
        )
        torch.cuda.synchronize()
        peak_pingpong = torch.cuda.max_memory_allocated()
        del out_pingpong

        if block.transition_out._w_norm_op is not None:
            pair_mask_value = pre_pm.value_mask
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t_out = block.transition_out(pair, mask=pair_mask_value, residual=True, inplace=False)
            torch.cuda.synchronize()
            peak_t_base = torch.cuda.max_memory_allocated()
            del t_out

            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t_in = block.transition_out(pair, mask=pair_mask_value, residual=True, inplace=True)
            assert t_in.data_ptr() == pair.data_ptr()
            torch.cuda.synchronize()
            peak_t_inplace = torch.cuda.max_memory_allocated()
            del t_in

            saved_t = peak_t_base - peak_t_inplace
            assert saved_t > 150_000_000, (
                f"Expected >150 MB PairTransition in-place VRAM drop, got {saved_t / 1e6:.2f} MB "
                f"(baseline={peak_t_base / 1e6:.2f} MB, inplace={peak_t_inplace / 1e6:.2f} MB)"
            )

    if has_kf:
        # One [4, 256, 256, 384] bf16 pair tensor is 201.3 MB; expect >150 MB peak reduction.
        saved_bytes = peak_baseline - peak_pingpong
        assert saved_bytes > 150_000_000, (
            f"Expected >150 MB peak VRAM drop, got {saved_bytes / 1e6:.2f} MB "
            f"(baseline={peak_baseline / 1e6:.2f} MB, pingpong={peak_pingpong / 1e6:.2f} MB)"
        )
    else:
        assert peak_pingpong <= peak_baseline, (
            f"Expected ping-pong peak <= baseline on non-KF hardware, got "
            f"pingpong={peak_pingpong / 1e6:.2f} MB > baseline={peak_baseline / 1e6:.2f} MB"
        )


# ---------------------------------------------------------------------------
# LocalLatentsTransformer.forward_features tests (eager + CUDA graph)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype_name", ["bfloat16", "float32"])
@pytest.mark.parametrize("masked", [False, True], ids=["unmasked", "masked"])
@pytest.mark.parametrize("use_graph", [False, True], ids=["eager", "cudagraph"])
def test_local_latents_transformer_forward_features_parity_and_immutability(
    monkeypatch: pytest.MonkeyPatch,
    dtype_name: str,
    masked: bool,
    use_graph: bool,
) -> None:
    """LocalLatentsTransformer.forward_features matches out-of-place reference bitwise and keeps pair_init intact."""
    if use_graph and dtype_name == "float32":
        pytest.skip("trunk CUDA graph path targets bfloat16")
    torch.manual_seed(43)
    dtype = getattr(torch, dtype_name)
    cfg = RFProteinaTrunkConfig(
        token_dim=128,
        pair_dim=64,
        condition_dim=64,
        num_heads=4,
        num_layers=4,
        pair_update_every=2,
        trimul_hidden_dim=32,
        pair_transition_expansion=2,
        recycle_enabled=True,
        dtype=dtype_name,
        graph_optimization_config=trunk_graph_config() if use_graph else None,
    )
    trunk = init_module_weights(LocalLatentsTransformer(cfg).cuda().eval())

    batch, tokens = 2, 24
    single = torch.randn(batch, tokens, cfg.token_dim, device="cuda", dtype=dtype)
    pair = torch.randn(batch, tokens, tokens, cfg.pair_dim, device="cuda", dtype=dtype)
    condition = torch.randn(batch, tokens, cfg.condition_dim, device="cuda", dtype=dtype)
    mask = torch.ones(batch, tokens, device="cuda", dtype=torch.bool)
    if masked:
        mask[0, 17:] = False
        mask[1, 20:] = False
    pair_orig = pair.clone()

    # Reference run: disable cross-block inplace_pair/pair_scratch and PairTransition inplace.
    ref_trunk = LocalLatentsTransformer(cfg.model_copy(update={"graph_optimization_config": None})).cuda().eval()
    ref_trunk.load_state_dict(trunk.state_dict())
    orig_pub_forward = PairUpdateBlock.forward
    orig_pt_forward = PairTransition.forward

    def _ref_pub_forward(
        self: PairUpdateBlock,
        *args: Any,
        inplace_pair: bool = False,
        pair_scratch: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        return orig_pub_forward(self, *args, inplace_pair=False, pair_scratch=None, **kwargs)

    def _ref_pt_forward(
        self: PairTransition,
        z: torch.Tensor,
        mask: torch.Tensor | None = None,
        *,
        residual: bool = False,
        inplace: bool = False,
    ) -> torch.Tensor:
        return orig_pt_forward(self, z, mask=mask, residual=residual, inplace=False)

    with torch.inference_mode():
        with monkeypatch.context() as mp:
            mp.setattr(PairUpdateBlock, "forward", _ref_pub_forward)
            mp.setattr(PairTransition, "forward", _ref_pt_forward)
            ref_s, ref_p = ref_trunk.forward_features(
                single, pair.clone(), condition, mask, recycle_depth=2, return_pair=True
            )
            ref_s_nopair, ref_none = ref_trunk.forward_features(
                single, pair.clone(), condition, mask, recycle_depth=2, return_pair=False
            )
            assert ref_none is None

        # Warm + replay when CUDA graphs are enabled.
        repeats = 3 if use_graph else 1
        for _ in range(repeats):
            act_s, act_p = trunk.forward_features(single, pair, condition, mask, recycle_depth=2, return_pair=True)
            act_s_nopair, act_none = trunk.forward_features(
                single, pair, condition, mask, recycle_depth=2, return_pair=False
            )
            assert act_none is None

        assert torch.equal(pair, pair_orig), "caller pair tensor must remain immutable"
        assert torch.equal(act_s, ref_s)
        assert torch.equal(act_p, ref_p)
        assert torch.equal(act_s_nopair, ref_s_nopair)

        if use_graph:
            tracker = trunk.trunk_graph.tracker
            assert tracker.execution_counts["replay"] > 0 and not tracker.fallback_to_eager_by_key
            # Verify pair_in_buffers preserves buffers[0] (pair_init) untouched across recycles.
            buffers = trunk.initial_pair_buffers(batch, tokens, pair.device)
            assert buffers is not None
            _masked_pair(pair, mask, buffers[0].shape[1], out=buffers)
            pair_init_before = buffers[0].clone()
            buf_s, buf_p = trunk.forward_features(
                single,
                buffers[0][:, :tokens, :tokens],
                condition,
                mask,
                recycle_depth=2,
                pair_in_buffers=True,
                return_pair=True,
            )
            assert torch.equal(buffers[0], pair_init_before), "pair_init buffer must never be mutated"
            assert torch.equal(buf_s, ref_s)
            assert torch.equal(buf_p, ref_p)


def test_trunk_step_never_mutates_pair_when_recycle_disabled_or_return_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """trunk_step(recycle_enabled=False, return_pair=True) never mutates distinct caller pair or passes it as scratch."""
    torch.manual_seed(47)
    dtype = torch.bfloat16
    cfg = RFProteinaTrunkConfig(
        token_dim=128,
        pair_dim=64,
        condition_dim=64,
        num_heads=4,
        num_layers=4,
        pair_update_every=2,
        trimul_hidden_dim=32,
        pair_transition_expansion=2,
        recycle_enabled=False,
        dtype="bfloat16",
        graph_optimization_config=None,
    )
    trunk = init_module_weights(LocalLatentsTransformer(cfg).cuda().eval())
    batch, tokens = 1, 16
    single = torch.randn(batch, tokens, cfg.token_dim, device="cuda", dtype=dtype)
    pair = torch.randn(batch, tokens, tokens, cfg.pair_dim, device="cuda", dtype=dtype)
    pair_init = torch.randn_like(pair)
    pair_orig = pair.clone()
    pair_init_orig = pair_init.clone()
    condition = torch.randn(batch, tokens, cfg.condition_dim, device="cuda", dtype=dtype)
    mask = torch.ones(batch, tokens, device="cuda", dtype=torch.bool)
    padding_mask, pre_pm, pre_sm, tm = trunk.prepare_masks(mask)

    seen_calls: list[tuple[bool, int | None]] = []
    for layer in trunk.pair_update_layers:
        if layer is None:
            continue
        for node in (layer.tri_mult_out, layer.tri_mult_in):
            node._kf_ops = (object(), object(), object())
            monkeypatch.setattr(node, "can_fuse_residual", lambda _x: True)

            def _fake_trimul(
                x: torch.Tensor,
                _mask: torch.Tensor | None,
                trimul_metadata: TriangleMultiplicationMetadata | None = None,
                *,
                residual: bool = False,
                out: torch.Tensor | None = None,
            ) -> torch.Tensor:
                target = torch.empty_like(x) if out is None else out
                target.copy_(x + 0.1)
                return target

            monkeypatch.setattr(node, "forward", _fake_trimul)
        orig_forward = layer.forward

        def _spy_forward(
            *args: Any,
            inplace_pair: bool = False,
            pair_scratch: torch.Tensor | None = None,
            _orig: Callable[..., torch.Tensor] = orig_forward,
            **kwargs: Any,
        ) -> torch.Tensor:
            seen_calls.append((inplace_pair, None if pair_scratch is None else pair_scratch.data_ptr()))
            return _orig(*args, inplace_pair=inplace_pair, pair_scratch=pair_scratch, **kwargs)

        monkeypatch.setattr(layer, "forward", _spy_forward)

    with torch.inference_mode():
        _, out_pair = trunk.trunk_step(
            single=single,
            pair=pair,
            single_init=single,
            pair_init=pair_init,
            condition=condition,
            padding_mask=padding_mask,
            trimul_metadata=tm,
            precomputed_masks=pre_pm,
            precomputed_single_masks=pre_sm,
            metadata=None,
            buffers=None,
            return_pair=True,
        )

    assert torch.equal(pair, pair_orig), "caller pair must never be mutated when recycle_enabled=False"
    assert torch.equal(pair_init, pair_init_orig)
    assert out_pair.data_ptr() != pair.data_ptr()
    assert all(scratch_ptr is None for _, scratch_ptr in seen_calls)
    assert seen_calls[0][0] is False and all(ip is True for ip, _ in seen_calls[1:])


def test_trunk_step_recycle_uses_carried_scratch_only_after_pair_owned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With recycle_enabled=True and return_pair=False, pair_scratch=carried is only passed once pair_owned=True."""
    torch.manual_seed(53)
    dtype = torch.bfloat16
    cfg = RFProteinaTrunkConfig(
        token_dim=128,
        pair_dim=64,
        condition_dim=64,
        num_heads=4,
        num_layers=4,
        pair_update_every=2,
        trimul_hidden_dim=32,
        pair_transition_expansion=2,
        recycle_enabled=True,
        dtype="bfloat16",
        graph_optimization_config=None,
    )
    trunk = init_module_weights(LocalLatentsTransformer(cfg).cuda().eval())
    batch, tokens = 1, 16
    single = torch.randn(batch, tokens, cfg.token_dim, device="cuda", dtype=dtype)
    pair = torch.randn(batch, tokens, tokens, cfg.pair_dim, device="cuda", dtype=dtype)
    pair_init = torch.randn_like(pair)
    pair_init_orig = pair_init.clone()
    condition = torch.randn(batch, tokens, cfg.condition_dim, device="cuda", dtype=dtype)
    mask = torch.ones(batch, tokens, device="cuda", dtype=torch.bool)
    padding_mask, pre_pm, pre_sm, tm = trunk.prepare_masks(mask)

    seen_calls: list[tuple[bool, int | None, int]] = []
    for layer in trunk.pair_update_layers:
        if layer is None:
            continue
        orig_forward = layer.forward

        def _spy_forward(
            s: torch.Tensor,
            p: torch.Tensor,
            *args: Any,
            inplace_pair: bool = False,
            pair_scratch: torch.Tensor | None = None,
            _orig: Callable[..., torch.Tensor] = orig_forward,
            **kwargs: Any,
        ) -> torch.Tensor:
            seen_calls.append((inplace_pair, None if pair_scratch is None else pair_scratch.data_ptr(), p.data_ptr()))
            return _orig(s, p, *args, inplace_pair=inplace_pair, pair_scratch=pair_scratch, **kwargs)

        monkeypatch.setattr(layer, "forward", _spy_forward)

    with torch.inference_mode():
        trunk.trunk_step(
            single=single,
            pair=pair,
            single_init=single,
            pair_init=pair_init,
            condition=condition,
            padding_mask=padding_mask,
            trimul_metadata=tm,
            precomputed_masks=pre_pm,
            precomputed_single_masks=pre_sm,
            metadata=None,
            buffers=None,
            return_pair=False,
        )

    assert torch.equal(pair_init, pair_init_orig)
    assert len(seen_calls) >= 2
    # First pair_update: pair is carried -> inplace_pair=False, pair_scratch=None.
    assert seen_calls[0] == (False, None, pair.data_ptr())
    # Subsequent pair_updates: pair is owned and disjoint from carried -> inplace_pair=True, pair_scratch=carried.
    for inplace_pair, scratch_ptr, p_ptr in seen_calls[1:]:
        assert inplace_pair is True
        assert scratch_ptr == pair.data_ptr()
        assert p_ptr != pair.data_ptr()


@pytest.mark.parametrize("pair_write", ["sum", "hadamard"])
def test_pair_injection_inplace_broadcast_and_aliased_operands(pair_write: str) -> None:
    """PairInjection(inplace=True) falls back safely when operands broadcast or alias pair."""
    torch.manual_seed(61)
    inj = PairInjection(pair_dim=32, pair_write=pair_write, dtype=torch.bfloat16)

    # 1) CPU/eager broadcasting row/col and mask: must match inplace=False and leave pair untouched.
    pair_b = torch.randn(1, 8, 8, 32, dtype=torch.bfloat16)
    row_b = torch.randn(2, 8, 32, dtype=torch.bfloat16)
    col_b = torch.randn(2, 8, 32, dtype=torch.bfloat16)
    mask_b = torch.ones(2, 8, 8, 1, dtype=torch.bfloat16)
    pair_b_ref = pair_b.clone()
    with torch.inference_mode():
        out_oop = inj(pair_b.clone(), row_b, col_b, mask_b, inplace=False)
        out_ip = inj(pair_b, row_b, col_b, mask_b, inplace=True)
    assert out_ip.shape == (2, 8, 8, 32)
    assert torch.equal(out_ip, out_oop)
    assert torch.equal(pair_b, pair_b_ref)

    # 2) CPU/eager broadcasting mask only: pair must not be partially mutated before masked_fill.
    row_s = torch.randn(1, 8, 32, dtype=torch.bfloat16)
    col_s = torch.randn(1, 8, 32, dtype=torch.bfloat16)
    with torch.inference_mode():
        out_oop_m = inj(pair_b.clone(), row_s, col_s, mask_b, inplace=False)
        out_ip_m = inj(pair_b, row_s, col_s, mask_b, inplace=True)
    assert out_ip_m.shape == (2, 8, 8, 32)
    assert torch.equal(out_ip_m, out_oop_m)
    assert torch.equal(pair_b, pair_b_ref)

    # 3) Eager aliased row/col (views into pair): must fall back to out-of-place.
    p_eager = torch.randn(2, 8, 8, 32, dtype=torch.bfloat16)
    p_eager_ref = p_eager.clone()
    m_eager = torch.ones(2, 8, 8, 1, dtype=torch.bfloat16)
    with torch.inference_mode():
        out_oop_a = inj(p_eager.clone(), p_eager[:, 0, :, :], p_eager[:, 1, :, :], m_eager, inplace=False)
        out_ip_a = inj(p_eager, p_eager[:, 0, :, :], p_eager[:, 1, :, :], m_eager, inplace=True)
    assert torch.equal(out_ip_a, out_oop_a)
    assert torch.equal(p_eager, p_eager_ref)

    # 4) Fused CUDA aliased row/col (views into pair): must avoid cross-CTA race.
    inj_cuda = PairInjection(pair_dim=64, pair_write=pair_write, dtype=torch.bfloat16).cuda()
    p_cuda = torch.randn(4, 64, 64, 64, device="cuda", dtype=torch.bfloat16)
    p_cuda_ref = p_cuda.clone()
    m_cuda = torch.ones(4, 64, 64, 1, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        out_oop_c = inj_cuda(p_cuda.clone(), p_cuda[:, 0, :, :], p_cuda[:, 1, :, :], m_cuda, inplace=False)
        out_ip_c = inj_cuda(p_cuda, p_cuda[:, 0, :, :], p_cuda[:, 1, :, :], m_cuda, inplace=True)
    assert torch.equal(out_ip_c, out_oop_c)
    assert torch.equal(p_cuda, p_cuda_ref)


def test_pair_transition_chunked_inplace_skips_when_mask_aliases_z() -> None:
    """Chunked PairTransition(inplace=True) falls back out-of-place when mask shares storage with z."""
    torch.manual_seed(67)
    policy = ChunkPolicy(chunk_size=4, dim=1, min_rank=4, min_size=1)
    layer = init_module_weights(
        PairTransition(c_z=32, n=2, dtype=torch.float32, auto_chunk_policy=policy).cuda().eval()
    )
    z = torch.randn(1, 8, 8, 32, device="cuda", dtype=torch.float32)
    z_orig = z.clone()
    mask = z[:, :1, :, :1]
    assert policy.should_chunk(z)
    with torch.inference_mode():
        out_oop = layer(z.clone(), mask=mask.clone(), residual=True, inplace=False)
        out_ip = layer(z, mask=mask, residual=True, inplace=True)
    assert torch.equal(out_ip, out_oop)
    assert torch.equal(z, z_orig)


def test_tensors_overlap_handles_fake_and_meta_tensors() -> None:
    """tensors_overlap conservatively returns True on FakeTensor/meta without touching data_ptr()."""
    import warnings

    from torch._subclasses.fake_tensor import FakeTensorMode

    from bionemo_ir._torch.utils.tensor import tensors_overlap

    a_meta = torch.empty(2, 4, device="meta")
    b_meta = torch.empty(2, 4, device="meta")
    assert tensors_overlap(a_meta, b_meta) is True

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with FakeTensorMode():
            a_fake = torch.empty(2, 4)
            b_fake = torch.empty(2, 4)
            assert tensors_overlap(a_fake, b_fake) is True
    assert not any("data pointer" in str(w.message).lower() for w in caught)
