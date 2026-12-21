# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import pytest
import torch
import torch.nn.functional as F
from test_utils.boltz.create_and_load_weights import (
    create_triangle_attention_node_weights,
    create_triangle_multiplication_node_weights,
    load_triangle_attention_node_weights_torch,
    load_triangle_multiplication_node_weights_torch,
)
from test_utils.boltz.ref_layers import RefTriangleAttentionNode, RefTriangleMultiplicationNode
from torch._subclasses.fake_tensor import FakeTensorMode

from bionemo_ir._torch.attention_backend import (
    AttentionType,
    auto_select_triangle_attention_backend,
    get_attention_backend,
)
from bionemo_ir._torch.custom_ops.dual_gemm_x0_x1 import _invoke_vanilla_dual_gemm_x0_x1
from bionemo_ir._torch.custom_ops.dual_gemm_x_x import _invoke_vanilla_dual_gemm_x_x
from bionemo_ir._torch.layers import triangle_nodes
from bionemo_ir._torch.layers.normalization import replace_with_fused_layernorm
from bionemo_ir._torch.layers.triangle_nodes import (
    TriangleAttentionNode,
    TriangleAttentionNodeType,
    TriangleMultiplicationMetadata,
    TriangleMultiplicationNode,
    TriangleMultiplicationNodeType,
    defer_kf_folds,
    precompute_trimul_metadata,
    set_trimul_token_padding,
    split_pair_bias_proj,
)
from bionemo_ir._torch.utils import ChunkPolicy, recursive_calling_load_weights
from bionemo_ir.utils import str_dtype_to_torch
from tests._torch import SM_VERSION, init_module_weights, make_left_aligned_pair_mask, skip_if_no_cutedsl


@dataclass(kw_only=True, frozen=True)
class AttnNodeScenario:
    backend: str
    seq_len: int = 32
    c_in: int = 128
    c_hidden: int = 32
    num_attention_heads: int = 4
    num_key_value_heads: int = 4
    chunk_size: int = 0
    torch_dtype: str = "float32"
    starting: bool = True
    fused_layer_norm: bool = False


@dataclass(kw_only=True, frozen=True)
class MulNodeScenario:
    seq_len: int = 16
    mul_type: TriangleMultiplicationNodeType = TriangleMultiplicationNodeType.OUTGOING
    torch_dtype: str = "float32"
    high_precision: bool = True


@pytest.mark.parametrize(
    "s",
    [
        AttnNodeScenario(backend="VANILLA"),
        AttnNodeScenario(backend="VANILLA", torch_dtype="bfloat16"),
        AttnNodeScenario(backend="SDPA"),
        AttnNodeScenario(backend="SDPA", torch_dtype="bfloat16"),
        AttnNodeScenario(backend="VANILLA", chunk_size=16),
        AttnNodeScenario(backend="VANILLA", chunk_size=8),
        AttnNodeScenario(backend="VANILLA", torch_dtype="bfloat16", chunk_size=16),
        AttnNodeScenario(backend="VANILLA", torch_dtype="bfloat16", chunk_size=8),
        AttnNodeScenario(backend="SDPA", torch_dtype="bfloat16", starting=False),
        AttnNodeScenario(backend="SDPA", torch_dtype="bfloat16", starting=False, fused_layer_norm=True),
        AttnNodeScenario(backend="VANILLA", starting=False, fused_layer_norm=True),
    ],
)
def test_triangle_attention_node(s: AttnNodeScenario):
    torch.manual_seed(42)
    os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    metadata_cls = get_attention_backend(s.backend, AttentionType.TRIANGLE).Metadata
    bs = 1

    dtype = str_dtype_to_torch(s.torch_dtype)
    device = torch.device("cuda")

    ref_node = RefTriangleAttentionNode.load_weights(no_heads=s.num_attention_heads, starting=s.starting)
    ref_node.to(device)
    ref_node.eval()

    weights_and_biases = create_triangle_attention_node_weights(from_ref=ref_node)
    chunk_policy = ChunkPolicy(chunk_size=s.chunk_size, min_size=1) if s.chunk_size else ChunkPolicy(enabled=False)
    node = TriangleAttentionNode(
        c_in=s.c_in,
        c_hidden=s.c_hidden,
        num_heads=ref_node.num_heads,
        node_type=TriangleAttentionNodeType.STARTING if s.starting else TriangleAttentionNodeType.ENDING,
        dtype=dtype,
        attn_backend=s.backend,
        skip_create_weights=False,
        chunk_policy=chunk_policy,
    )
    node.to(device)
    load_triangle_attention_node_weights_torch(node, weights_and_biases, dtype)
    if s.fused_layer_norm:
        assert replace_with_fused_layernorm(node) == 1
    attn_metadata = metadata_cls()
    x = torch.randn(bs, s.seq_len, s.seq_len, s.c_in, dtype=torch.float32).cuda()
    mask = make_left_aligned_pair_mask(bs, s.seq_len, dtype=torch.float32, device="cuda")

    seen_qkv_rows: list[int] = []

    def record_qkv_rows(_module, inputs) -> None:
        seen_qkv_rows.append(inputs[0].shape[1])

    handle = node.mha.in_proj.register_forward_pre_hook(record_qkv_rows)
    with torch.inference_mode():
        ref_output_float = ref_node(x, mask)
        x = x.to(dtype)
        mask = mask.to(dtype)
        ref_node = ref_node.to(dtype)
        ref_output = ref_node(x, mask)
        try:
            output = node(x, mask, attn_metadata=attn_metadata)
        finally:
            handle.remove()

    expected_qkv_rows = (
        [min(s.chunk_size, s.seq_len - start) for start in range(0, s.seq_len, s.chunk_size)]
        if s.chunk_size
        else [s.seq_len]
    )
    assert seen_qkv_rows == expected_qkv_rows
    assert output.shape == ref_output.shape
    if dtype == torch.float32:
        torch.testing.assert_close(output, ref_output, atol=1e-2, rtol=1e-3)
    elif dtype == torch.bfloat16:
        # This is right way to check float16 and bfloat16 accuracy
        diff0_max = torch.max(torch.abs(output.float() - ref_output_float))
        diff0_mean = torch.mean(torch.abs(output.float() - ref_output_float))
        diff1_max = torch.max(torch.abs(ref_output.float() - ref_output_float))
        diff1_mean = torch.mean(torch.abs(ref_output.float() - ref_output_float))

        assert diff0_max <= diff1_max * 1.5 + 1e-3
        assert diff0_mean <= diff1_mean + 0.05


@pytest.mark.parametrize(
    "s",
    [
        MulNodeScenario(mul_type=TriangleMultiplicationNodeType.OUTGOING),
        MulNodeScenario(mul_type=TriangleMultiplicationNodeType.INCOMING),
        MulNodeScenario(mul_type=TriangleMultiplicationNodeType.INCOMING, torch_dtype="bfloat16"),
        MulNodeScenario(mul_type=TriangleMultiplicationNodeType.OUTGOING, torch_dtype="bfloat16"),
        MulNodeScenario(mul_type=TriangleMultiplicationNodeType.OUTGOING, torch_dtype="bfloat16", high_precision=False),
        MulNodeScenario(mul_type=TriangleMultiplicationNodeType.OUTGOING, torch_dtype="bfloat16", seq_len=512),
        MulNodeScenario(
            mul_type=TriangleMultiplicationNodeType.OUTGOING, torch_dtype="bfloat16", seq_len=512, high_precision=False
        ),
    ],
)
def test_triangle_multiplication_node(s: MulNodeScenario):
    torch.manual_seed(42)
    os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    device = torch.device("cuda")
    dtype = str_dtype_to_torch(s.torch_dtype)
    ref_node = RefTriangleMultiplicationNode.load_weights(
        outgoing=s.mul_type == TriangleMultiplicationNodeType.OUTGOING
    )
    ref_node.to(device)
    ref_node.eval()
    bs = 1

    weights_and_biases = create_triangle_multiplication_node_weights(from_ref=ref_node)
    node = TriangleMultiplicationNode(
        dim=ref_node.dim,
        multiplication_type=s.mul_type,
        dtype=dtype,
        skip_create_weights=False,
        high_precision=s.high_precision,
    )
    node.to(device)
    load_triangle_multiplication_node_weights_torch(node, weights_and_biases, dtype)

    x = torch.randn(bs, s.seq_len, s.seq_len, ref_node.dim, device="cuda")
    mask = make_left_aligned_pair_mask(1, s.seq_len, device="cuda", dtype=torch.float32)

    with torch.inference_mode():
        ref_output_float = ref_node(x, mask)
        x = x.to(dtype)
        mask = mask.to(dtype)
        ref_node = ref_node.to(dtype)
        ref_output = ref_node(x, mask)
        output = node(x, mask, precompute_trimul_metadata(x, None, None))

    assert output.shape == ref_output.shape
    if dtype == torch.float32:
        torch.testing.assert_close(output, ref_output, atol=1e-3, rtol=1e-4)
    elif dtype == torch.bfloat16:
        diff0_max = torch.max(torch.abs(output.float() - ref_output_float))
        diff0_mean = torch.mean(torch.abs(output.float() - ref_output_float))
        diff1_max = torch.max(torch.abs(ref_output.float() - ref_output_float))
        diff1_mean = torch.mean(torch.abs(ref_output.float() - ref_output_float))

        assert abs(diff0_max - diff1_max) / torch.min(diff0_max, diff1_max) <= 0.5
        assert abs(diff0_mean - diff1_mean) <= 0.05


@pytest.mark.parametrize(
    ("hidden_dim", "dtype", "high_precision"),
    [
        pytest.param(196, torch.bfloat16, False, id="unaligned-bf16"),
        pytest.param(128, torch.bfloat16, False, id="aligned-bf16"),
        pytest.param(196, torch.float32, True, id="unaligned-fp32"),
    ],
)
def test_trimul_output_gate_keeps_native_widths(
    hidden_dim: int,
    dtype: torch.dtype,
    high_precision: bool,
) -> None:
    node = TriangleMultiplicationNode(
        dim=128,
        hidden_dim=hidden_dim,
        multiplication_type=TriangleMultiplicationNodeType.OUTGOING,
        dtype=dtype,
        high_precision=high_precision,
        bias_flags={"p_in": True, "g_in": True, "p_out": True, "g_out": True},
    ).cuda()
    assert not hasattr(node, "_k_pad_cache")
    assert not hasattr(node, "_k_align_or_off")

    x0 = torch.randn(2, 3, 128, device="cuda", dtype=dtype)
    x1 = torch.randn(2, 3, hidden_dim, device="cuda", dtype=dtype)
    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def operation(*args: object, **kwargs: object) -> torch.Tensor:
        calls.append((args, kwargs))
        return torch.empty(2, 3, 128, device="cuda", dtype=dtype)

    node._dual_gemm_x0_x1_op = operation
    output = node._output_gate(x0, x1)

    assert output.shape == (2, 3, 128)
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args[0] is x0
    assert args[1] is x1
    assert args[2] is node.g_out.weight
    assert args[3] is node.p_out.weight
    assert node.p_out.weight.shape == (128, hidden_dim)
    assert kwargs == {"actual_seqlen": None, "residual": None}


@pytest.mark.parametrize(
    "multiplication_type",
    [TriangleMultiplicationNodeType.OUTGOING, TriangleMultiplicationNodeType.INCOMING],
)
def test_trimul_fused_residual_matches_masked_update(multiplication_type) -> None:
    """Fuse the output gate and masked residual for aligned pair storage."""
    skip_if_no_cutedsl("dual_gemm_x0_x1")
    if SM_VERSION not in (86, 90, 100, 103, 120):
        pytest.skip(
            f"this fused triangle residual integration case requires SM86/90/100/103/120 (current SM{SM_VERSION})"
        )

    torch.manual_seed(73)
    node = TriangleMultiplicationNode(
        dim=384,
        hidden_dim=256,
        multiplication_type=multiplication_type,
        dtype=torch.bfloat16,
        high_precision=False,
        pair_mask_left_aligned=True,
    ).cuda()
    with torch.no_grad():
        for parameter in node.parameters():
            parameter.normal_(std=0.03)

    tokens, valid = 256, 249
    pair = torch.randn(1, tokens, tokens, 384, device="cuda", dtype=torch.bfloat16) * 0.03
    token_mask = torch.arange(tokens, device="cuda") < valid
    pair_mask = (token_mask[:, None] & token_mask[None, :]).unsqueeze(0)
    actual_out = pair_mask.sum(dim=-1, dtype=torch.int32)
    actual_in = pair_mask.sum(dim=-2, dtype=torch.int32)
    pair_mask_value = pair_mask.unsqueeze(-1).to(pair.dtype)
    assert node.can_fuse_residual(pair)
    trimul_metadata = precompute_trimul_metadata(pair, actual_out, actual_in)

    with torch.inference_mode():
        update = node._forward_impl(pair, pair_mask, trimul_metadata)
        expected = pair.clone().add_(update).mul_(pair_mask_value)
        actual_output = node._forward_impl(
            pair,
            pair_mask,
            trimul_metadata,
            residual=True,
        )

    torch.testing.assert_close(actual_output, expected, atol=1e-2, rtol=1e-2)
    assert torch.count_nonzero(actual_output[:, valid:]) == 0
    assert torch.count_nonzero(actual_output[:, :, valid:]) == 0

    unaligned = torch.empty(1, tokens + 1, tokens + 1, 384, device="meta")
    assert not node.can_fuse_residual(unaligned)


def test_trimul_metadata_precomputes_both_padded_row_lengths() -> None:
    """Token padding metadata is reusable across outgoing and incoming nodes."""
    skip_if_no_cutedsl()
    if SM_VERSION != 90:
        pytest.skip(f"token-aligned TriMul requires SM90 (current SM{SM_VERSION})")

    pair = torch.empty(2, 257, 259, 128, dtype=torch.bfloat16, device="cuda")
    outgoing = torch.randint(0, 260, (2, 257), dtype=torch.int32, device="cuda")
    incoming = torch.randint(0, 258, (2, 259), dtype=torch.int32, device="cuda")

    metadata = precompute_trimul_metadata(pair, outgoing, incoming)

    assert metadata.token_pad_multiple == 8
    assert metadata.outgoing_actual_seqlen is outgoing
    assert metadata.incoming_actual_seqlen is incoming
    assert metadata.padded_outgoing_actual_seqlen.shape == (2, 264)
    assert metadata.padded_incoming_actual_seqlen.shape == (2, 264)
    torch.testing.assert_close(metadata.padded_outgoing_actual_seqlen[:, :257], outgoing)
    torch.testing.assert_close(metadata.padded_incoming_actual_seqlen[:, :259], incoming)
    assert torch.count_nonzero(metadata.padded_outgoing_actual_seqlen[:, 257:]) == 0
    assert torch.count_nonzero(metadata.padded_incoming_actual_seqlen[:, 259:]) == 0


_KF_NODE = {
    "dim": 128,
    "dtype": torch.bfloat16,
    "high_precision": False,
    "bias_flags": {"p_in": True, "g_in": True, "p_out": True, "g_out": True},
    "pad_tokens": True,
}
_DIRECTIONS = [TriangleMultiplicationNodeType.OUTGOING, TriangleMultiplicationNodeType.INCOMING]
_KF_SMS = (90, 100, 103, 107, 120)


def _skip_without_kf_gpu() -> None:
    if SM_VERSION not in _KF_SMS:
        pytest.skip(f"the TriMul KF chain requires SM90, SM100, SM103, SM107 or SM120 (current SM{SM_VERSION})")


def _kf_trimul_node(**overrides: object) -> TriangleMultiplicationNode:
    """A CUDA node on the TriMul KF chain with realistic weights, or skip without the chain.

    The weights are filled in place, as ``load_weights`` does, so the node refolds them in ``post_load_weights``.
    """
    _skip_without_kf_gpu()
    node = TriangleMultiplicationNode(**(_KF_NODE | overrides)).cuda()
    if node._kf_ops is None:
        pytest.skip("this build ships no TriMul KF kernels for the node")
    with torch.no_grad():
        for name, parameter in node.named_parameters():
            if name.startswith("norm") and name.endswith("weight"):
                parameter.normal_(1.0, 0.2)
            elif name.endswith("bias"):
                parameter.normal_(0.0, 0.2)
            else:
                parameter.normal_(0.0, parameter.shape[-1] ** -0.5)
    node.post_load_weights()
    return node


def _kf_inputs(tokens: int, dim: int) -> tuple[torch.Tensor, torch.Tensor, TriangleMultiplicationMetadata]:
    """A bf16 pair, a left-aligned pair mask with two different lengths, and their row lengths."""
    x = torch.randn(2, tokens, tokens, dim, device="cuda", dtype=torch.bfloat16)
    lengths = torch.tensor([tokens - 7, tokens - 40], device="cuda")
    token_mask = torch.arange(tokens, device="cuda") < lengths[:, None]
    pair_mask = token_mask[:, :, None] & token_mask[:, None, :]
    metadata = precompute_trimul_metadata(x, pair_mask.sum(-1, dtype=torch.int32), pair_mask.sum(-2, dtype=torch.int32))
    return x, pair_mask, metadata


def _relative_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    difference = torch.linalg.vector_norm(actual.float() - expected.float())
    return (difference / torch.linalg.vector_norm(expected.float())).item()


def test_trimul_kf_chain_needs_token_padding_and_a_supported_node() -> None:
    _skip_without_kf_gpu()
    supported = _KF_NODE | {"skip_create_weights": True}
    nodes = torch.nn.ModuleList(
        TriangleMultiplicationNode(**(supported | {"multiplication_type": direction, "pad_tokens": False}))
        for direction in _DIRECTIONS
    )
    assert all(node._kf_ops is None for node in nodes)
    set_trimul_token_padding(nodes, True)
    if any(node._kf_ops is None for node in nodes):
        pytest.skip("this build ships no TriMul KF kernels for the node")
    assert all(node.pad_tokens for node in nodes)
    set_trimul_token_padding(nodes, False)
    assert all(not node.pad_tokens and node._kf_ops is None for node in nodes)

    for override in (
        {"hidden_dim": 64},
        {"dim": 384},
        {"dtype": torch.float32},
        {"high_precision": True},
        {"mean_normalization": True},
        {"pair_mask_left_aligned": False},
    ):
        assert TriangleMultiplicationNode(**(supported | override))._kf_ops is None, override


def _kf_shape(dim: int, hidden_dim: int, tokens: int, bias: bool, name: str) -> object:
    # One worker compiles each shape's chain.
    return pytest.param(dim, hidden_dim, tokens, bias, id=name, marks=pytest.mark.xdist_group(f"trimul-kf-{name}"))


def _e4m3_reference(
    node: TriangleMultiplicationNode, x: torch.Tensor, mask: torch.Tensor, residual: bool
) -> torch.Tensor:
    """Match K1's E4M3 path (E4M3 GEMM when ``gemm_e4m3`` is set, else BF16 GEMM) with E4M3-rounded planes."""
    e4m3_fold = node._kf_e4m3_fold
    scale = e4m3_fold.ab_scale
    if e4m3_fold.gemm_e4m3:
        xf = x.float()
        mu = xf.mean(dim=-1, keepdim=True)
        d = xf - mu
        rstd = torch.rsqrt((d * d).mean(dim=-1, keepdim=True) + node.eps)
        amax = d.abs().amax(dim=-1, keepdim=True)
        amax_eff = amax.clamp(min=1e-30)
        inv_sx = torch.where(amax > 0, 448.0 / amax_eff, torch.zeros_like(amax))
        xq = (d * inv_sx).to(torch.float8_e4m3fn).float()
        eff_rstd = rstd * (amax_eff / 448.0)
        p_scale, p_bias, g_scale, g_bias = e4m3_fold.vec.chunk(4)
        proj = F.linear(xq, e4m3_fold.proj.float()) * eff_rstd * p_scale + p_bias
        gate = F.linear(xq, e4m3_fold.gate.float()) * eff_rstd * g_scale + g_bias
        planes = (proj * gate.sigmoid() * mask[..., None]).to(torch.float8_e4m3fn)
    else:
        fold = node._kf_folds.bf16
        p_sum, p_bias, g_sum, g_bias = fold.vec.chunk(4)
        rstd = torch.rsqrt(x.float().var(dim=-1, correction=0, keepdim=True) + node.eps)
        proj = F.linear(x.float(), fold.proj.float())
        gate = F.linear(x.float(), fold.gate.float())
        if not fold.centred:
            mean = x.float().mean(dim=-1, keepdim=True)
            proj = proj - mean * p_sum
            gate = gate - mean * g_sum
        proj = proj * rstd + p_bias
        gate = gate * rstd + g_bias
        planes = ((proj * gate.sigmoid() * mask[..., None]) / scale).to(torch.float8_e4m3fn)
    a, b = (planes.float() * scale).chunk(2, dim=-1)
    product = node._einsum_compute(a, b).bfloat16()
    output = node._output_gate(node.norm_in(x), node.norm_out(product))
    return (x + output).masked_fill(~mask[..., None], 0) if residual else output


@pytest.mark.parametrize("residual", [False, True], ids=["update", "residual"])
@pytest.mark.parametrize("multiplication_type", _DIRECTIONS, ids=lambda direction: direction.name.lower())
@pytest.mark.parametrize(
    ("dim", "hidden_dim", "tokens", "bias"),
    [
        _kf_shape(128, 128, 128, True, "C128-N128-streaming"),
        _kf_shape(128, 128, 256, False, "C128-N256-pingpong-nobias"),
        _kf_shape(256, 256, 256, True, "C256-N256-row-stats"),
        _kf_shape(256, 256, 256, False, "C256-N256-row-stats-nobias"),
        _kf_shape(384, 256, 264, False, "C384-D256-N264-row-stats-nobias"),
        _kf_shape(384, 256, 520, True, "C384-D256-N520-padded-ab"),
        _kf_shape(384, 256, 504, True, "C384-D256-N504-pitched-product"),
    ],
)
def test_trimul_kf_chain_matches_dual_gemm_path(
    dim: int,
    hidden_dim: int,
    tokens: int,
    bias: bool,
    multiplication_type: TriangleMultiplicationNodeType,
    residual: bool,
) -> None:
    torch.manual_seed(31)
    node = _kf_trimul_node(
        dim=dim,
        hidden_dim=hidden_dim,
        multiplication_type=multiplication_type,
        bias_flags=dict.fromkeys(("p_in", "g_in", "p_out", "g_out"), bias),
    )
    assert node._kf_e4m3_fold is None
    assert node._kf_ops[0].select(tokens).ab_dtype == "bf16"
    x, pair_mask, metadata = _kf_inputs(tokens, dim)

    with torch.inference_mode():
        actual = node._kf_forward_if_supported(x, pair_mask, metadata, residual)
        assert actual is not None
        torch.testing.assert_close(node(x, pair_mask, metadata, residual=residual), actual, atol=0, rtol=0)
        expected = node._forward_impl(x, pair_mask, metadata, residual=residual)
        if residual and node._dual_gemm_x0_x1_residual_op is None:
            expected = expected * pair_mask.unsqueeze(-1).to(expected.dtype)

    assert actual.shape == x.shape and actual.dtype == torch.bfloat16
    assert _relative_l2(actual, expected) < 1e-2
    if residual:
        assert torch.count_nonzero(actual[~pair_mask]) == 0


def _runs_e4m3(node: TriangleMultiplicationNode, tokens: int) -> bool:
    k1, k2, _ = node._kf_ops
    return (
        node._kf_e4m3_fold is not None
        and k1.select(tokens, transpose_ab=k2.transpose_e4m3).ab_dtype == "e4m3"
        and k2.e4m3_tile(tokens) is not None
    )


@pytest.mark.parametrize("residual", [False, True], ids=["update", "residual"])
@pytest.mark.parametrize("multiplication_type", _DIRECTIONS, ids=lambda direction: direction.name.lower())
@pytest.mark.parametrize(("tokens", "bias"), [(264, False), (520, True), (504, True)])
def test_sm90_trimul_fp8_matches_rounded_reference(
    tokens: int, bias: bool, multiplication_type: TriangleMultiplicationNodeType, residual: bool
) -> None:
    """Check the opt-in path on the same C384 inputs as the default BF16 chain."""
    if SM_VERSION != 90:
        pytest.skip("SM90 TriMul precision selection")
    torch.manual_seed(31)
    node = _kf_trimul_node(
        dim=384,
        hidden_dim=256,
        multiplication_type=multiplication_type,
        bias_flags=dict.fromkeys(("p_in", "g_in", "p_out", "g_out"), bias),
        enable_fp8=True,
    )
    k1, k2, _ = node._kf_ops
    if not (k1.runs_e4m3 and k2.runs_e4m3):
        pytest.skip("this build lacks the SM90 E4M3 images")
    assert _runs_e4m3(node, tokens)
    x, mask, metadata = _kf_inputs(tokens, 384)
    with torch.inference_mode():
        actual = node(x, mask, metadata, residual=residual)
        expected = _e4m3_reference(node, x, mask, residual)
    assert actual.shape == x.shape and actual.dtype == torch.bfloat16
    assert _relative_l2(actual, expected) < 1e-2
    if residual:
        assert torch.count_nonzero(actual[~mask]) == 0


@pytest.mark.parametrize("multiplication_type", _DIRECTIONS, ids=lambda direction: direction.name.lower())
def test_sm90_trimul_e4m3_planes_feed_bf16_residual_k3(multiplication_type: TriangleMultiplicationNodeType) -> None:
    """With FP8 enabled, N304 must match E4M3 K1/K2 followed by the masked BF16 K3 exactly."""
    if SM_VERSION != 90:
        pytest.skip("SM90 TriMul precision selection")
    torch.manual_seed(71)
    tokens = 304
    node = _kf_trimul_node(dim=384, hidden_dim=256, multiplication_type=multiplication_type, enable_fp8=True)
    k1, k2, k3 = node._kf_ops
    assert k1.offers_e4m3 and k2.offers_e4m3
    if not (k1.runs_e4m3 and k2.runs_e4m3):
        pytest.skip("this build lacks the SM90 E4M3 images")
    assert not _runs_e4m3(node, 224)
    assert _runs_e4m3(node, tokens)
    x, mask, metadata = _kf_inputs(tokens, 384)
    lengths = metadata.outgoing_actual_seqlen
    fold = node._kf_e4m3_fold
    output_fold = node._kf_folds.output
    with torch.inference_mode():
        actual = node(x, mask, metadata, residual=True)
        a, b, stats = k1(x, lengths, fold, node.eps, transpose_ab=k2.transpose_e4m3)
        assert a.dtype == b.dtype == torch.float8_e4m3fn
        product = k2(a, b, pitched=k3.reads_pitch(tokens, True), scale=fold.prod_scale)
        assert product.dtype == output_fold.w_out.dtype == output_fold.w_gate.dtype == torch.bfloat16
        expected = k3(product, x, output_fold, stats, node.eps, residual=True, actual_seqlen=lengths)

    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual, expected)
    assert torch.count_nonzero(actual[~mask]) == 0


@pytest.mark.parametrize("residual", [False, True], ids=["update", "residual"])
@pytest.mark.parametrize("multiplication_type", _DIRECTIONS, ids=lambda direction: direction.name.lower())
@pytest.mark.parametrize(("tokens", "bias"), [(256, False), (384, True), (504, True), (512, True)])
def test_sm120_trimul_fp8_matches_rounded_reference(
    tokens: int, bias: bool, multiplication_type: TriangleMultiplicationNodeType, residual: bool
) -> None:
    """Check SM120 opt-in E4M3 TriMul on C=384, D=256 against the rounded E4M3 reference."""
    if SM_VERSION != 120:
        pytest.skip("SM120 TriMul precision selection")
    torch.manual_seed(31)
    node = _kf_trimul_node(
        dim=384,
        hidden_dim=256,
        multiplication_type=multiplication_type,
        bias_flags=dict.fromkeys(("p_in", "g_in", "p_out", "g_out"), bias),
        enable_fp8=True,
    )
    k1, k2, k3 = node._kf_ops
    if not (k1.runs_e4m3 and k2.runs_e4m3 and k3.runs_e4m3):
        pytest.skip("this build lacks the SM120 E4M3 images")
    assert _runs_e4m3(node, tokens)
    assert not _runs_e4m3(node, 224)
    assert _runs_e4m3(node, 264)
    x, mask, metadata = _kf_inputs(tokens, 384)
    with torch.inference_mode():
        actual = node(x, mask, metadata, residual=residual)
        expected = _e4m3_reference(node, x, mask, residual)
    assert actual.shape == x.shape and actual.dtype == torch.bfloat16
    assert _relative_l2(actual, expected) < (5e-2 if residual else 8e-2)
    if residual:
        assert torch.count_nonzero(actual[~mask]) == 0


@pytest.mark.parametrize("multiplication_type", _DIRECTIONS, ids=lambda direction: direction.name.lower())
def test_sm100_trimul_fp8_dispatch_thresholds(multiplication_type: TriangleMultiplicationNodeType) -> None:
    """SM100 TriMul keeps K1 in BF16 for N<96 and keeps K2 and the combined chain in BF16 for N<256."""
    if SM_VERSION != 100:
        pytest.skip("SM100 TriMul precision selection")
    torch.manual_seed(73)
    node_fp8 = _kf_trimul_node(dim=384, hidden_dim=256, multiplication_type=multiplication_type, enable_fp8=True)
    torch.manual_seed(73)
    node_bf16 = _kf_trimul_node(dim=384, hidden_dim=256, multiplication_type=multiplication_type, enable_fp8=False)
    k1, k2, _ = node_fp8._kf_ops
    assert k1.offers_e4m3 and k2.offers_e4m3
    if not (k1.runs_e4m3 and k2.runs_e4m3):
        pytest.skip("this build lacks the SM100 E4M3 images")
    for tokens in (64, 72, 88, 96, 192, 200, 224, 248, 256, 264):
        assert k1.select(tokens).ab_dtype == ("e4m3" if tokens >= 96 else "bf16"), tokens
        assert (k2.e4m3_tile(tokens) is not None) == (tokens >= 256), tokens
        assert _runs_e4m3(node_fp8, tokens) == (tokens >= 256), tokens
    # Verify actual execution stays bit-exact with BF16 below N=256 (where nearest-anchor previously enabled FP8).
    with torch.inference_mode():
        for tokens in (72, 200, 248):
            x, mask, metadata = _kf_inputs(tokens, 384)
            out_fp8 = node_fp8(x, mask, metadata, residual=True)
            out_bf16 = node_bf16(x, mask, metadata, residual=True)
            torch.testing.assert_close(out_fp8, out_bf16, atol=0.0, rtol=0.0)


@pytest.mark.parametrize(
    ("flag", "warm"),
    [("planes_e4m3", False), ("ab_e4m3", False), ("transposed", True), ("ab_e4m3", True)],
    ids=["k1", "k2", "force-k1-incoming", "force-k2"],
)
def test_kf_chain_falls_back_to_bf16_planes_without_e4m3_images(
    flag: str, warm: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing image must give the BF16 residual exactly, even after source mode selected E4M3."""
    if SM_VERSION != 90:
        pytest.skip("SM90 TriMul precision selection")
    from bionemo_ir._torch.custom_ops.trimul_kf_k1 import cutedsl as k1_cutedsl
    from bionemo_ir._torch.custom_ops.trimul_kf_k2 import cutedsl as k2_cutedsl
    from bionemo_ir._torch.utils.kernel import _cutedsl_kernel_library as library_runtime

    direction = (
        TriangleMultiplicationNodeType.INCOMING if flag == "transposed" else TriangleMultiplicationNodeType.OUTGOING
    )
    torch.manual_seed(67)
    node = _kf_trimul_node(dim=384, hidden_dim=256, multiplication_type=direction)
    tokens = 520
    assert node._kf_e4m3_fold is None
    try:
        library = library_runtime._load_kernel_library()
    except library_runtime.CuTeDSLKernelLibraryError:
        pytest.skip("this build has no CUBIN library")
    launcher = getattr(library, "trimul_kf_k2" if flag == "ab_e4m3" else "trimul_kf_k1")
    make = launcher.make_kernel_config

    def without_e4m3(*args: object, **kwargs: object) -> object:
        if kwargs.get(flag):
            raise ValueError("no E4M3 image")
        return make(*args, **kwargs)

    def missing(package: str) -> None:
        raise ImportError(package)

    monkeypatch.setattr(launcher, "make_kernel_config", without_e4m3)
    monkeypatch.delenv("CUTEDSL_FORCE_CUBIN", raising=False)
    for module in (k1_cutedsl, k2_cutedsl):
        # Only probe source availability. The forward pass below uses real CUBINs.
        monkeypatch.setattr(module, "load_source_module", (lambda _: object()) if warm else missing)
    monkeypatch.setattr(k1_cutedsl.TrimulKFK1CuTe, "_compiled_cache", {})
    monkeypatch.setattr(k2_cutedsl.TrimulKFK2CuTe, "_compiled_cache", {})
    torch.manual_seed(67)
    fallback = _kf_trimul_node(dim=384, hidden_dim=256, multiplication_type=direction, enable_fp8=True)
    k1, k2, _ = fallback._kf_ops
    if warm:
        assert _runs_e4m3(fallback, tokens)
        monkeypatch.setenv("CUTEDSL_FORCE_CUBIN", "1")
    else:
        assert fallback._kf_e4m3_fold is None
    assert not _runs_e4m3(fallback, tokens)
    if flag == "ab_e4m3":
        assert not k2.runs_e4m3 and k2.e4m3_tile(tokens) is None
    else:
        assert not k1.runs_e4m3 and k1.select(tokens, transpose_ab=k2.transpose_e4m3).ab_dtype == "bf16"
    x, pair_mask, metadata = _kf_inputs(tokens, 384)
    with torch.inference_mode():
        expected = node(x, pair_mask, metadata, residual=True)
        actual = fallback(x, pair_mask, metadata, residual=True)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("multiplication_type", _DIRECTIONS, ids=lambda direction: direction.name.lower())
def test_trimul_kf_chain_counts_mask_rows_without_metadata_lengths(
    multiplication_type: TriangleMultiplicationNodeType,
) -> None:
    torch.manual_seed(37)
    node = _kf_trimul_node(multiplication_type=multiplication_type)
    x, pair_mask, metadata = _kf_inputs(256, 128)

    with torch.inference_mode():
        expected = node._kf_forward_if_supported(x, pair_mask, metadata, True)
        actual = node._kf_forward_if_supported(x, pair_mask, TriangleMultiplicationMetadata(), True)

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_trimul_kf_chain_leaves_unaligned_tokens_to_the_dual_gemm_path() -> None:
    node = _kf_trimul_node()
    x, pair_mask, metadata = _kf_inputs(250, 128)

    with torch.inference_mode():
        assert node._kf_forward_if_supported(x, pair_mask, metadata, True) is None
        actual = node(x, pair_mask, metadata, residual=True)
        expected = node._forward_impl(x, pair_mask, metadata, residual=True)

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_trimul_kf_chain_refolds_after_load_weights() -> None:
    torch.manual_seed(41)
    node = _kf_trimul_node()
    x, pair_mask, metadata = _kf_inputs(128, 128)
    with torch.inference_mode():
        before = node(x, pair_mask, metadata)
    folds = node._kf_folds
    assert folds is not None

    norm_in = {"weight": 2 * node.norm_in.weight.detach(), "bias": node.norm_in.bias.detach() + 0.5}
    recursive_calling_load_weights(node, {"norm_in": [norm_in]}, filter_func=lambda name, _: name != "norm_in")
    assert node._kf_folds is not None and node._kf_folds is not folds

    with torch.inference_mode():
        actual = node(x, pair_mask, metadata)
        expected = node._forward_impl(x, pair_mask, metadata)
    assert _relative_l2(actual, expected) < 1e-2
    assert _relative_l2(before, expected) > 0.1


def test_trimul_kf_chain_refolds_after_load_state_dict() -> None:
    """``load_state_dict`` on a model refolds the KF weights of the nodes under it, as ``load_weights`` does."""
    torch.manual_seed(43)
    model = torch.nn.ModuleDict({"node": _kf_trimul_node()})
    node = model["node"]
    x, pair_mask, metadata = _kf_inputs(128, 128)
    with torch.inference_mode():
        before = node(x, pair_mask, metadata)
    folds = node._kf_folds
    model.load_state_dict(torch.nn.ModuleDict({"node": _kf_trimul_node()}).state_dict())
    assert node._kf_folds is not None and node._kf_folds is not folds

    with torch.inference_mode():
        actual = node(x, pair_mask, metadata)
        expected = node._forward_impl(x, pair_mask, metadata)
    assert _relative_l2(actual, expected) < 1e-2
    assert _relative_l2(before, expected) > 0.1


def test_trimul_kf_node_holds_its_folds_from_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    """A node on the KF chain folds its weights when it is built, centred where K1 drops the LayerNorm mean term,
    and its forward reuses the folds on the same device. A node without weights yet has none."""
    if SM_VERSION != 90:
        pytest.skip(f"the TriMul KF chain requires SM90 (current SM{SM_VERSION})")
    for dim, hidden_dim in ((128, 128), (384, 256)):
        node = TriangleMultiplicationNode(**(_KF_NODE | {"dim": dim, "hidden_dim": hidden_dim}))
        if node._kf_ops is None:
            pytest.skip("this build ships no TriMul KF kernels for the node")
        assert node._kf_folds is not None
        fold_in = node._kf_folds.bf16
        assert fold_in.centred == node._kf_ops[0].centred == (dim >= 256)
        assert fold_in.device == node.p_in.weight.device
    assert TriangleMultiplicationNode(**(_KF_NODE | {"skip_create_weights": True}))._kf_folds is None

    torch.manual_seed(47)
    node = _kf_trimul_node(dim=384, hidden_dim=256, enable_fp8=True)
    folds = node._kf_folds
    scaled = node._kf_e4m3_fold
    x, pair_mask, metadata = _kf_inputs(264, 384)
    monkeypatch.setattr(node, "_prepare_kf_weights", lambda *_: pytest.fail("refolded on the same device"))
    with torch.inference_mode():
        actual = node._kf_forward_if_supported(x, pair_mask, metadata, True)
        if _runs_e4m3(node, 264):
            expected = _e4m3_reference(node, x, pair_mask, True)
        else:
            expected = node._forward_impl(x, pair_mask, metadata, residual=True)
    assert node._kf_folds is folds
    assert node._kf_e4m3_fold is scaled
    assert _relative_l2(actual, expected) < 1e-2


def test_bias_free_trimul_has_no_bias_parameters_and_runs() -> None:
    """A node whose GEMMs and LayerNorms learn no bias still matches the regular path."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    torch.manual_seed(3)
    node = TriangleMultiplicationNode(
        dim=384,
        hidden_dim=256,
        bias_flags={"p_in": False, "g_in": False, "p_out": False, "g_out": False},
        norm_bias=False,
        dtype=torch.bfloat16,
        high_precision=False,
    ).cuda()
    with torch.no_grad():
        for parameter in node.parameters():
            parameter.normal_()
    assert node.norm_in.bias is None and node.norm_out.bias is None
    assert node.p_in.bias is None and node.g_in.bias is None
    assert node.p_out.bias is None and node.g_out.bias is None

    tokens = 16
    x = torch.randn(1, tokens, tokens, 384, device="cuda", dtype=torch.bfloat16)
    pair_mask = torch.ones(1, tokens, tokens, device="cuda", dtype=torch.bool)
    lengths = torch.full((1, tokens), tokens, device="cuda", dtype=torch.int32)
    metadata = precompute_trimul_metadata(x, lengths, lengths)

    from bionemo_ir._torch.custom_ops.dual_gemm_x_x.ops import (
        _invoke_cute_dual_gemm_x_x,
        _invoke_vanilla_dual_gemm_x_x,
    )

    with torch.inference_mode():
        actual = node(x, pair_mask, metadata)
    assert actual.shape == x.shape
    assert torch.isfinite(actual.float()).all()

    # The fused dual GEMM is selected only where a config ships for this shape
    # and architecture. Comparing it against the vanilla kernel elsewhere would
    # run the same op twice and assert nothing.
    if node._dual_gemm_x_x_op_transpose is _invoke_cute_dual_gemm_x_x:
        with torch.inference_mode():
            node._dual_gemm_x_x_op_transpose = _invoke_vanilla_dual_gemm_x_x
            expected = node(x, pair_mask, metadata)
        assert _relative_l2(actual, expected) < 1e-2
    node.set_token_padding(True)
    if node._kf_ops is not None:
        with torch.inference_mode():
            kf = node(x, pair_mask, metadata)
            regular = node._forward_impl(x, pair_mask, metadata)
        # Unscaled N(0, 1) weights: each bf16 path sits 0.7-0.9% from fp32, so they differ by about 1.1%.
        assert _relative_l2(kf, regular) < 1.5e-2


def _ln_pair_bias_node(node_type: TriangleAttentionNodeType, tokens: int, transposed_bias: bool = False):
    """A node with random weights, an input and its pair mask."""
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("the LayerNorm-bias kernel needs SM80+")
    torch.manual_seed(43)
    node = TriangleAttentionNode(
        c_in=256,
        c_hidden=32,
        num_heads=8,
        node_type=node_type,
        dtype=torch.bfloat16,
        attn_backend=auto_select_triangle_attention_backend(torch.bfloat16),
        skip_create_weights=False,
        transposed_bias=transposed_bias,
    ).cuda()
    with torch.no_grad():
        for name, parameter in node.named_parameters():
            if name.startswith("layer_norm") and name.endswith("weight"):
                parameter.normal_(1.0, 0.2)
            elif name.endswith("bias"):
                parameter.normal_(0.0, 0.2)
            else:
                parameter.normal_(0.0, parameter.shape[-1] ** -0.5)
    assert replace_with_fused_layernorm(node) == 1
    x = torch.randn(1, tokens, tokens, 256, device="cuda", dtype=torch.bfloat16)
    mask = make_left_aligned_pair_mask(1, tokens, dtype=torch.bfloat16, device="cuda")
    return node, x, mask


@pytest.mark.parametrize("tokens", [120, 123])
@pytest.mark.parametrize(
    ("node_type", "transposed_bias"),
    [
        (TriangleAttentionNodeType.STARTING, False),
        (TriangleAttentionNodeType.ENDING, False),
        (TriangleAttentionNodeType.ENDING, True),
    ],
    ids=["starting", "ending", "ending-transposed"],
)
def test_ln_pair_bias_matches_pytorch(node_type, transposed_bias, tokens, monkeypatch) -> None:
    """The LayerNorm-bias kernel matches the PyTorch path; 123 tokens pad the keys."""
    node, x, mask = _ln_pair_bias_node(node_type, tokens, transposed_bias)
    kernel = node._ln_pair_bias
    served = []

    def counted(*args, **kwargs):
        result = kernel(*args, **kwargs)
        served.append(result is not None)
        return result

    monkeypatch.setattr(node, "_ln_pair_bias", counted)
    with torch.inference_mode():
        actual = node(x, mask, residual=True)
        monkeypatch.setattr(node, "_ln_pair_bias", lambda *args, **kwargs: None)
        expected = node(x, mask, residual=True)
    assert served == [True]
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)


def test_tri_attn_converter_keeps_the_bias_heads_out_of_in_proj() -> None:
    """The bias heads go to ``pair_bias_proj``, and ``in_proj`` holds q, k, v and the gate."""
    from bionemo_ir.models.boltz1.convert import get_tri_attn_node_weights

    torch.manual_seed(0)
    c, heads, width = 64, 2, 32
    state = {
        "p.layer_norm.weight": torch.randn(c),
        "p.layer_norm.bias": torch.randn(c),
        "p.linear.weight": torch.randn(heads, c),
        "p.mha.linear_o.weight": torch.randn(c, heads * width),
    }
    for name in "qkvg":
        state[f"p.mha.linear_{name}.weight"] = torch.randn(heads * width, c)
    separate = get_tri_attn_node_weights(state, "p", "n")
    assert torch.equal(separate["n.pair_bias_proj.weight"], state["p.linear.weight"])
    qkvg = torch.cat([state[f"p.mha.linear_{name}.weight"] for name in "qkvg"])
    assert torch.equal(separate["n.mha.in_proj.weight"], qkvg)


def test_split_pair_bias_proj_moves_the_bias_segment() -> None:
    """Only triangle-attention nodes' last in_proj segment moves, once."""
    segments = [{"weight": torch.full((2, 4), float(i))} for i in range(5)]
    weights = {
        "layers.0.tri_attn_start.mha.in_proj": list(segments),
        "layers.0.tri_attn_end.mha.in_proj": list(segments),
        "blocks.0.msa_att_row.mha.in_proj": list(segments),
    }
    split = split_pair_bias_proj(split_pair_bias_proj(weights))
    for node in ("layers.0.tri_attn_start", "layers.0.tri_attn_end"):
        assert split[f"{node}.mha.in_proj"] == segments[:4]
        assert torch.equal(split[f"{node}.pair_bias_proj"][0]["weight"], segments[4]["weight"])
    assert split["blocks.0.msa_att_row.mha.in_proj"] == segments


def _fold_tensors(folds: tuple) -> list[torch.Tensor]:
    tensors = []
    for fold in folds:
        if fold is None:
            continue
        for name in sorted(fold.__dataclass_fields__):
            value = getattr(fold, name)
            values = value if isinstance(value, tuple) else (value,)
            tensors += [item for item in values if isinstance(item, torch.Tensor)]
    return tensors


def test_deferred_kf_folds_fold_once_from_the_final_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(47)
    reference = _kf_trimul_node()
    folds = []

    def spy(name: str) -> None:
        fold = getattr(triangle_nodes, name)

        def counted(*args: object, **kwargs: object) -> object:
            folds.append(name)
            return fold(*args, **kwargs)

        monkeypatch.setattr(triangle_nodes, name, counted)

    spy("fold_input_weights")
    spy("fold_output_weights")
    with defer_kf_folds():
        node = TriangleMultiplicationNode(**_KF_NODE).cuda()
        node.set_token_padding(True)
        node.load_state_dict(reference.state_dict())
        assert node._kf_folds is None and folds == []
    assert sorted(folds) == ["fold_input_weights", "fold_output_weights"]
    assert node._kf_folds.bf16.device == node.p_in.weight.device
    actual, expected = _fold_tensors(node._kf_folds), _fold_tensors(reference._kf_folds)
    assert len(actual) == len(expected) > 0
    for a, e in zip(actual, expected, strict=True):
        assert a.dtype == e.dtype and torch.equal(a, e)


def test_deferred_kf_folds_leave_a_failed_construction_to_the_forward() -> None:
    torch.manual_seed(53)
    reference = _kf_trimul_node()
    with pytest.raises(ValueError, match="construction failed"), defer_kf_folds():
        node = TriangleMultiplicationNode(**_KF_NODE).cuda()
        node.load_state_dict(reference.state_dict())
        raise ValueError("construction failed")
    assert node._kf_folds is None
    x, pair_mask, metadata = _kf_inputs(128, 128)
    with torch.inference_mode():
        actual = node._kf_forward_if_supported(x, pair_mask, metadata, True)
        expected = reference._kf_forward_if_supported(x, pair_mask, metadata, True)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_kf_only_can_fuse_residual_matches_kf_accepts() -> None:
    """When only the KF chain provides fused masked residuals, ``can_fuse_residual`` rejects pairs KF cannot run."""
    node = _kf_trimul_node()
    node._dual_gemm_x0_x1_residual_op = None
    square = torch.empty(1, 128, 128, 128, device="cuda", dtype=torch.bfloat16)
    assert node.can_fuse_residual(square)
    # Rectangular, unaligned, wrong dtype, or non-contiguous pairs must not promise a fused masked residual.
    assert not node.can_fuse_residual(torch.empty(1, 128, 64, 128, device="cuda", dtype=torch.bfloat16))
    assert not node.can_fuse_residual(torch.empty(1, 130, 130, 128, device="cuda", dtype=torch.bfloat16))
    assert not node.can_fuse_residual(torch.empty(1, 128, 128, 128, device="cuda", dtype=torch.float32))
    assert not node.can_fuse_residual(square.transpose(1, 2))


@pytest.mark.parametrize(
    ("dim", "fault"), [(32, "dtype"), (32, "stride"), (32, "device"), (32, "size"), (128, "dtype")]
)
def test_kf_only_residual_fallback_applies_mask(dim: int, fault: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Invalid output lengths decline the chain before K1 even when the incoming lengths are valid."""
    torch.manual_seed(59)
    node = _kf_trimul_node(dim=dim, multiplication_type=TriangleMultiplicationNodeType.INCOMING)
    node._dual_gemm_x0_x1_residual_op = None
    x, pair_mask, metadata = _kf_inputs(64, dim)
    clean = x.clone()
    x[:, -1, -1] = torch.nan
    if SM_VERSION == 120:
        # An invalid contraction row with a valid column can poison *valid* incoming pairs on the fallback.
        x[:, -1, 0] = torch.nan
    lengths = metadata.outgoing_actual_seqlen
    bad_metadata = TriangleMultiplicationMetadata(
        outgoing_actual_seqlen={
            "dtype": lengths.long(),
            "stride": lengths.repeat_interleave(2, dim=-1)[:, ::2],
            "device": lengths.cpu(),
            "size": lengths.flatten()[:-1],
        }[fault],
        incoming_actual_seqlen=metadata.incoming_actual_seqlen,
    )
    monkeypatch.setattr(node._kf_ops[0].backend, "run", lambda *_: pytest.fail("started K1 with invalid lengths"))
    assert node.can_fuse_residual(x)
    with torch.inference_mode():
        expected = (clean + node._forward_impl(clean, pair_mask, metadata)).masked_fill_(~pair_mask.unsqueeze(-1), 0)
        assert node._kf_forward_if_supported(x, pair_mask, bad_metadata, True) is None
        out = node(x, pair_mask, bad_metadata, residual=True)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


def _torch_trimul(
    node: TriangleMultiplicationNode, x: torch.Tensor, mask: torch.Tensor, residual: bool
) -> torch.Tensor:
    """Independent fp32 contraction: apply the mask before choosing the einsum's direction."""

    def norm(x: torch.Tensor, layer: torch.nn.LayerNorm) -> torch.Tensor:
        return F.layer_norm(x, layer.normalized_shape, layer.weight.float(), layer.bias.float(), layer.eps)

    def project(x: torch.Tensor, layer: torch.nn.Module) -> torch.Tensor:
        return F.linear(x, layer.weight.float(), None if layer.bias is None else layer.bias.float())

    z = norm(x.float(), node.norm_in)
    ab = project(z, node.p_in) * project(z, node.g_in).sigmoid()
    a, b = ab.masked_fill(~mask.unsqueeze(-1), 0).chunk(2, dim=-1)
    outgoing = node.multiplication_type == TriangleMultiplicationNodeType.OUTGOING
    product = torch.einsum("bikd,bjkd->bijd" if outgoing else "bkid,bkjd->bijd", a, b)
    update = project(norm(product, node.norm_out), node.p_out) * project(z, node.g_out).sigmoid()
    return (x + update).masked_fill(~mask.unsqueeze(-1), 0) if residual else update


def test_regular_incoming_uses_padded_original_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(60)
    node = TriangleMultiplicationNode(
        dim=32, dtype=torch.bfloat16, high_precision=False, multiplication_type=TriangleMultiplicationNodeType.INCOMING
    ).cuda()
    init_module_weights(node)
    n = 19
    x = torch.randn(1, n, n, 32, device="cuda", dtype=torch.bfloat16)
    i = torch.arange(n, device="cuda")
    mask = ((i[:, None] < 11) & (i < 16)).unsqueeze(0)
    metadata = precompute_trimul_metadata(x, mask.sum(-1, dtype=torch.int32), mask.sum(-2, dtype=torch.int32))
    assert not torch.equal(metadata.padded_outgoing_actual_seqlen, metadata.padded_incoming_actual_seqlen)

    # Exercise prefix masking even on builds that lack the regular CuTe kernel for this width.
    def project(
        z: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        b1: torch.Tensor | None,
        b2: torch.Tensor | None,
        mask: torch.Tensor,
        *,
        transpose_out: bool,
        actual_seqlen: torch.Tensor,
    ) -> torch.Tensor:
        assert actual_seqlen is metadata.padded_outgoing_actual_seqlen
        padded_mask = torch.arange(z.shape[2], device=z.device) < actual_seqlen[..., None]
        return _invoke_vanilla_dual_gemm_x_x(z, w1, w2, b1, b2, padded_mask, transpose_out=transpose_out)

    monkeypatch.setattr(node, "_dual_gemm_x_x_op_transpose", project)
    node._token_align_backend = True
    with torch.inference_mode():
        regular = node(x, mask, metadata)
        assert _relative_l2(regular, _torch_trimul(node, x, mask, False)) < 1.5e-2


@pytest.mark.parametrize("direction", _DIRECTIONS, ids=lambda direction: direction.name.lower())
@pytest.mark.parametrize("residual", [False, True], ids=["update", "residual"])
def test_trimul_asymmetric_prefix_and_independent_biases(
    direction: TriangleMultiplicationNodeType, residual: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(61)
    gate = direction == TriangleMultiplicationNodeType.OUTGOING
    node = _kf_trimul_node(
        dim=32,
        multiplication_type=direction,
        bias_flags={
            "g_in": gate,
            "p_in": not gate,
            "g_out": not gate,
            "p_out": gate,
        },
    )
    n = 24
    x = torch.randn(2, n, n, 32, device="cuda", dtype=torch.bfloat16)
    i = torch.arange(n, device="cuda")
    width = torch.tensor([20, 15], device="cuda")[:, None] - i // 2
    mask = (i < width[..., None]) & (i[None, :, None] < 16)
    rows, columns = mask.sum(-1, dtype=torch.int32), mask.sum(-2, dtype=torch.int32)
    assert not torch.equal(rows, columns)
    metadata = precompute_trimul_metadata(x, rows, columns)

    with torch.inference_mode():
        expected = _torch_trimul(node, x, mask, residual)
        fused = node._kf_forward_if_supported(x, mask, metadata, residual)
        assert fused is not None and _relative_l2(fused, expected) < 1.5e-2
        # Without the original row counts, derive them from the mask; transposed counts cannot substitute.
        columns_only = TriangleMultiplicationMetadata(incoming_actual_seqlen=columns)
        torch.testing.assert_close(node(x, mask, columns_only, residual=residual), fused, atol=0, rtol=0)

        # Check which metadata the regular input projection receives even where it ignores prefix counts.
        project = node._dual_gemm_x_x_op_transpose

        def checked(*args: object, **kwargs: object) -> torch.Tensor:
            assert kwargs["actual_seqlen"] is rows
            return project(*args, **kwargs)

        monkeypatch.setattr(node, "_dual_gemm_x_x_op_transpose", checked)
        regular = node._forward_impl(x, mask, metadata, residual=residual)
        assert _relative_l2(regular, expected) < 1.5e-2


@pytest.mark.parametrize("gate_bias", [False, True], ids=["value-bias", "gate-bias"])
@pytest.mark.parametrize("gate", ["sigmoid", "silu"])
def test_vanilla_trimul_projections_apply_independent_biases(gate_bias: bool, gate: str) -> None:
    torch.manual_seed(65)
    x, y = torch.randn(2, 3, 4), torch.randn(2, 3, 5)
    w, v, u = torch.randn(6, 4), torch.randn(6, 4), torch.randn(6, 5)
    b1, b2 = (torch.randn(6), None) if gate_bias else (None, torch.randn(6))
    mask = torch.tensor([[1, 0, 1], [0, 1, 1]], dtype=torch.bool)
    logits = x @ w.T + (b1 if b1 is not None else 0)
    values = x @ v.T + (b2 if b2 is not None else 0)
    expected = (logits.sigmoid() if gate == "sigmoid" else F.silu(logits)) * values * mask[..., None]
    actual = _invoke_vanilla_dual_gemm_x_x(x, w, v, b1, b2, mask, transpose_out=True, gate=gate)
    torch.testing.assert_close(actual, expected.movedim(-1, 0))
    values = y @ u.T + (b2 if b2 is not None else 0)
    torch.testing.assert_close(_invoke_vanilla_dual_gemm_x0_x1(x, y, w, u, b1, b2), logits.sigmoid() * values)


@pytest.mark.parametrize("mask_dtype", [torch.bool, torch.float32])
def test_vanilla_masks_isolate_nan_padding(mask_dtype: torch.dtype) -> None:
    x = torch.tensor([[1.0], [float("nan")], [2.0]])
    weight = torch.ones(1, 1)
    mask = torch.tensor([1.0, 0.0, 0.5]).to(mask_dtype)
    expected = torch.where(mask[:, None] != 0, x.sigmoid() * x * mask[:, None], 0)
    torch.testing.assert_close(_invoke_vanilla_dual_gemm_x_x(x, weight, weight, mask=mask), expected)
    torch.testing.assert_close(_invoke_vanilla_dual_gemm_x0_x1(x, x, weight, weight, mask=mask), expected)


@pytest.mark.parametrize("bind", ["move", "input"])
def test_trimul_reselects_regular_and_fused_ops_on_device_change(bind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    node = TriangleMultiplicationNode(**(_KF_NODE | {"skip_create_weights": True})).cpu()
    device = torch.cuda.current_device()
    x = torch.empty(1, 8, 8, 128, dtype=torch.bfloat16, device=device)
    mask = torch.ones_like(x[..., 0])
    # Simulate a module bound on a different GPU that is still current on this thread.
    # Only the selectors use the simulated context; no kernels launch there.
    current = node._ops_device = device + 1
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current)

    @contextmanager
    def switch(target: int) -> Iterator[None]:
        nonlocal current
        previous, current = current, target
        try:
            yield
        finally:
            current = previous

    monkeypatch.setattr(torch.cuda, "device", switch)
    selections = []

    def select(result: object) -> Callable[..., object]:
        def record(*args: object, **kwargs: object) -> object:
            selections.append(torch.cuda.current_device())
            return result

        return record

    # The destination may ship only the regular path. Never reuse projections or folds selected elsewhere.
    monkeypatch.setattr(triangle_nodes, "get_dual_gemm_x_x_op", select(_invoke_vanilla_dual_gemm_x_x))
    monkeypatch.setattr(triangle_nodes, "get_dual_gemm_x0_x1_op", select(_invoke_vanilla_dual_gemm_x0_x1))
    monkeypatch.setattr(triangle_nodes, "get_cute_dual_gemm_x0_x1_residual_op", select(None))
    monkeypatch.setattr(node, "_get_kf_ops", select(None))
    if bind == "move":
        node.to(x.device)
    else:
        assert node._kf_forward_if_supported(x, mask, TriangleMultiplicationMetadata(), True) is None
    assert not node.can_fuse_residual(x)
    assert current == device + 1
    assert selections == [device] * 4
    assert node._dual_gemm_x_x_op_transpose is _invoke_vanilla_dual_gemm_x_x
    assert node._dual_gemm_x0_x1_op is _invoke_vanilla_dual_gemm_x0_x1
    assert not node._token_align_backend and not node.kf_available and node._kf_folds is None


def test_trimul_placeholders_do_not_launch_or_fold() -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    with torch.device("meta"):
        node = TriangleMultiplicationNode(**_KF_NODE)
    assert node._kf_folds is None
    # Planning uses a meta pair of default dtype to probe just the dual GEMM's token alignment.
    node._dual_gemm_x0_x1_residual_op = lambda *_: pytest.fail("launched on a placeholder")
    assert node.can_fuse_residual(torch.empty(1, 8, 8, 128, device="meta"))
    assert not node.can_fuse_residual(torch.empty(1, 7, 7, 128, device="meta"))
    with FakeTensorMode():
        node = TriangleMultiplicationNode(**_KF_NODE)
        x = torch.empty(1, 7, 7, 128, device="cuda", dtype=torch.bfloat16)
        lengths = torch.empty(1, 7, device="cuda", dtype=torch.int32)
        metadata = precompute_trimul_metadata(x, lengths, lengths)
        assert metadata.padded_outgoing_actual_seqlen.shape == (1, 8)
        assert node._kf_folds is None and not node.can_fuse_residual(x)
        assert (
            node._kf_forward_if_supported(x, torch.ones_like(x[..., 0]), TriangleMultiplicationMetadata(), True) is None
        )


@pytest.mark.parametrize("enable_fp8", [False, True], ids=["bf16", "sm90-e4m3"])
def test_trimul_first_fold_in_graph_is_not_an_eager_cache(enable_fp8: bool) -> None:
    torch.manual_seed(67)
    if enable_fp8:
        if SM_VERSION != 90:
            pytest.skip("SM90 TriMul precision selection")
        node = _kf_trimul_node(dim=384, hidden_dim=256, enable_fp8=True)
        if not _runs_e4m3(node, 256):
            pytest.skip("this build lacks the SM90 E4M3 images")
        x, mask, metadata = _kf_inputs(256, 384)
    else:
        node = _kf_trimul_node(dim=32)
        x, mask, metadata = _kf_inputs(64, 32)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.inference_mode():
        with torch.cuda.stream(stream):
            expected = node(x, mask, metadata)
        torch.cuda.current_stream().wait_stream(stream)
        node._kf_folds = None
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = node(x, mask, metadata)
        assert node._kf_folds is None and node._kf_e4m3_fold is None
        torch.testing.assert_close(node(x, mask, metadata), expected, atol=0, rtol=0)
        graph.replay()
        torch.testing.assert_close(captured, expected, atol=0, rtol=0)
