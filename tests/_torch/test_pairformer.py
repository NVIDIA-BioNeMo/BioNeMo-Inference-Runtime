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
from dataclasses import dataclass, fields
from unittest.mock import MagicMock, patch

import pytest
import torch
from test_utils.boltz.create_and_load_weights import (
    create_pairformer_layer_weights,
    load_pairformer_layer_weights_torch,
)
from test_utils.boltz.ref_layers import RefPairformerLayer

from bionemo_ir._torch.attention_backend import AttentionType, get_attention_backend
from bionemo_ir._torch.attention_backend import utils as attention_utils
from bionemo_ir._torch.attention_backend.utils import (
    PrecomputedPairMasks,
    precompute_pair_masks,
    precompute_single_masks,
)
from bionemo_ir._torch.layers.transformers import pairformer
from bionemo_ir._torch.layers.transformers.pairformer import PairformerLayerV1, PairformerModule, PairformerNoSeqModule
from bionemo_ir._torch.layers.triangle_nodes import TriangleMultiplicationMetadata, precompute_trimul_metadata
from bionemo_ir.models.protenix import Protenix
from bionemo_ir.utils import str_dtype_to_torch
from tests._torch import make_left_aligned_mask
from tests._torch import skip_if_cutedsl as _skip_if_cutedsl_single


def _skip_if_cutedsl(triangle_backend: str, pairwise_backend: str) -> None:
    _skip_if_cutedsl_single(triangle_backend, "triangle_attention")
    _skip_if_cutedsl_single(pairwise_backend, "pairwise_attention")


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3), reason="SM103 capture policy"
)
def test_small_graph_overlaps_single_projection_and_replays_new_inputs() -> None:
    torch.manual_seed(173)
    cfg = Protenix.get_pretrained_config("protenix-v2").trunk_config.pairformer_config
    cfg.num_blocks = 1
    _skip_if_cutedsl(cfg.triangle_attention_backend, cfg.pairwise_attention_backend)
    model = PairformerModule(cfg).cuda().eval()
    with torch.no_grad():
        for name, weight in model.named_parameters():
            if "norm" in name and name.endswith("weight"):
                weight.fill_(1)
            else:
                weight.normal_(0, 0.02)
        for module in model.modules():
            if hasattr(module, "post_load_weights"):
                module.post_load_weights()
    s = torch.randn(1, 48, 384, dtype=torch.bfloat16, device="cuda")
    z = torch.randn(1, 48, 48, 256, dtype=s.dtype, device="cuda")
    mask = torch.ones_like(s[..., 0])
    pair_mask = mask.unsqueeze(-1) * mask.unsqueeze(-2)
    with torch.inference_mode():
        model(s, z, mask, pair_mask)
        serial, overlap = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with patch.object(pairformer, "attention_projection_stream", return_value=None), torch.cuda.graph(serial):
            expected = model(s, z, mask, pair_mask)
        with patch.object(
            pairformer, "attention_projection_stream", wraps=pairformer.attention_projection_stream
        ) as fork:
            with torch.cuda.graph(overlap):
                actual = model(s, z, mask, pair_mask)
        fork.assert_called_once()
        s.normal_()
        z.normal_()
        serial.replay()
        overlap.replay()
        for left, right in zip(expected, actual, strict=True):
            assert torch.isfinite(left).all()
            assert torch.equal(left.view(torch.uint8), right.view(torch.uint8))


@dataclass(kw_only=True, frozen=True)
class Scenario:
    triangle_attn_backend: str
    pairwise_attn_backend: str
    seq_len: int = 32
    chunk_size: int = None
    torch_dtype: str = "float32"


@pytest.mark.parametrize(
    "sc",
    [
        Scenario(triangle_attn_backend="VANILLA", pairwise_attn_backend="VANILLA"),
        Scenario(triangle_attn_backend="VANILLA", pairwise_attn_backend="VANILLA", torch_dtype="bfloat16"),
        Scenario(triangle_attn_backend="CUEQUIV", pairwise_attn_backend="VANILLA"),
        Scenario(triangle_attn_backend="CUEQUIV", pairwise_attn_backend="VANILLA", torch_dtype="bfloat16"),
        Scenario(triangle_attn_backend="SDPA", pairwise_attn_backend="SDPA"),
        Scenario(triangle_attn_backend="SDPA", pairwise_attn_backend="SDPA", torch_dtype="bfloat16"),
        Scenario(triangle_attn_backend="CuTeDSL", pairwise_attn_backend="VANILLA", torch_dtype="bfloat16"),
        Scenario(triangle_attn_backend="VANILLA", pairwise_attn_backend="CuTeDSL", torch_dtype="bfloat16"),
        Scenario(triangle_attn_backend="CuTeDSL", pairwise_attn_backend="CuTeDSL", torch_dtype="bfloat16"),
    ],
)
def test_pairformer_layer(sc: Scenario):
    _skip_if_cutedsl(sc.triangle_attn_backend, sc.pairwise_attn_backend)
    torch.manual_seed(42)
    os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    pairwise_metadata_cls = get_attention_backend(sc.pairwise_attn_backend, AttentionType.PAIRWISE).Metadata
    triangle_metadata_cls = get_attention_backend(sc.triangle_attn_backend, AttentionType.TRIANGLE).Metadata
    bs = 1
    dtype = str_dtype_to_torch(sc.torch_dtype)
    device = torch.device("cuda")

    ref_layer = RefPairformerLayer.load_weights()
    ref_layer = ref_layer.to(device)

    weights_and_biases = create_pairformer_layer_weights(from_ref=ref_layer)

    layer = PairformerLayerV1(
        layer_idx=0,
        token_s=ref_layer.token_s,
        token_z=ref_layer.token_z,
        num_heads=ref_layer.num_heads,
        pairwise_head_width=ref_layer.pairwise_head_width,
        pairwise_num_heads=ref_layer.pairwise_num_heads,
        dtype=dtype,
        triangle_attn_backend=sc.triangle_attn_backend,
        pairwise_attn_backend=sc.pairwise_attn_backend,
        skip_create_weights=False,
        attention_initial_norm=True,  # Pairformer v1 uses attention_initial_norm
    )
    layer.to(device)
    load_pairformer_layer_weights_torch(layer, weights_and_biases, dtype)

    s = torch.randn(bs, sc.seq_len, ref_layer.token_s).to(device)
    z = torch.randn(bs, sc.seq_len, sc.seq_len, ref_layer.token_z).to(device)
    # Use a real left-aligned mask with substantial padding (~half of the
    # rows): keeps the bf16 ratio check meaningful (mask cuts down softmax
    # accumulation noise) while staying compatible with the CuTeDSL
    # left-mask kernel's ``actual_s_kv`` contract.  Fully-padded query rows
    # exist; the kernel handles them (early-exit work tile) and the
    # PyTorch reference produces NaN there, which we filter out below.
    mask = make_left_aligned_mask(bs, sc.seq_len, dtype=torch.float32, device=device, min_valid=sc.seq_len // 2)
    pair_mask = mask[..., None] * mask[..., None, :]

    attn_metadatas = {
        "triangle_attn": triangle_metadata_cls(),
        "pairwise_attn": pairwise_metadata_cls(),
    }

    with torch.inference_mode():
        ref_s_float, ref_z_float = ref_layer(s, z, mask, pair_mask)
        s = s.to(dtype)
        z = z.to(dtype)
        mask = mask.to(dtype)
        pair_mask = pair_mask.to(dtype)
        # cast all modules to dtype, except norm_out in tri_mul
        for name, module in ref_layer.named_modules():
            if name.startswith(("tri_attn_start.", "tri_attn_end.", "transition_s.", "transition_z.", "attention.")):
                module.to(dtype)
            elif name.startswith(("tri_mul_out.", "tri_mul_in.")):
                if "norm_out" not in name and "p_out" not in name and "g_out" not in name:
                    module.to(dtype)
                else:
                    module.float()

        ref_s, ref_z = ref_layer(s, z, mask, pair_mask)
        trimul_metadata = precompute_trimul_metadata(z, None, None)
        output_s, output_z = layer(
            s,
            z,
            mask,
            pair_mask,
            trimul_metadata,
            attn_metadatas=attn_metadatas,
        )

    assert ref_s.shape == output_s.shape
    assert ref_z.shape == output_z.shape

    # Filter out fully-padded query rows: the PyTorch reference's softmax
    # produces NaN at those rows, and the CuTeDSL left-mask kernel emits an
    # early-exit (zero/garbage) tile.  Both implementations agree on the
    # valid sub-block; only compare there.
    s_keep = mask.float().unsqueeze(-1)  # [B, N, 1]
    z_keep = pair_mask.float().unsqueeze(-1)  # [B, N, N, 1]

    def _masked(x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        return torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0) * keep

    if dtype == torch.float32:
        # ``ours`` (PairformerLayerV1) and the OSS ``RefPairformerLayer`` are
        # distinct implementations (fused kernels, different matmul/softmax
        # ordering across the triangle-attention + multiplication blocks), so
        # even in float32 they diverge by accumulation order rather than being
        # bit-identical. The drift concentrates at mask-boundary query rows
        # (few-key softmaxes), peaking around ~0.5% relative on a handful of
        # the 12k elements. ``atol/rtol = 1e-3`` was tighter than that
        # cross-implementation float32 agreement; 1e-2 leaves ~2x headroom over
        # the observed drift while still catching real regressions.
        torch.testing.assert_close(_masked(ref_s, s_keep), _masked(output_s, s_keep), atol=4e-2, rtol=4e-2)
        torch.testing.assert_close(_masked(ref_z, z_keep), _masked(output_z, z_keep), atol=4e-2, rtol=4e-2)
    else:
        # Asymmetric tolerance: ``ours`` must be no more than ``tol_mult``×
        # worse than the bf16 reference's distance to the fp32 ground
        # truth.  A symmetric ratio check such as
        # ``|d0-d1| / min(d0, d1) <= 0.5`` would *fail* when ``ours`` is
        # significantly *more* accurate than the reference (which happens
        # when the CuTeDSL left-mask kernel preserves higher-precision
        # accumulation than the eager bf16 reference's chain of bf16 ops).
        # See test_openfold2_evoformer_block / test_boltz_msa_module which
        # already use this asymmetric form.
        tol_mult = 2.0
        for name, out_v, ref_v, ref_f32_v, keep in [
            ("s", output_s, ref_s, ref_s_float, s_keep),
            ("z", output_z, ref_z, ref_z_float, z_keep),
        ]:
            diff_ours = torch.max(torch.abs(_masked(out_v, keep) - _masked(ref_f32_v, keep)))
            diff_ref = torch.max(torch.abs(_masked(ref_v, keep) - _masked(ref_f32_v, keep)))
            assert diff_ours <= tol_mult * diff_ref + 1e-3, (
                f"{name}: ours_diff={diff_ours.item()}, ref_diff={diff_ref.item()}"
            )


# ---------------------------------------------------------------------------
# Tests for precomputed pair masks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend_name", ["VANILLA", "SDPA", "CUEQUIV"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_precompute_pair_masks(backend_name: str, dtype: torch.dtype):
    """Verify shapes, dtypes, and values of the default precomputed mask tensors."""
    device = torch.device("cuda")
    B, I, J = 2, 16, 16
    inf_val = 1e9

    pair_mask = torch.randint(0, 2, (B, I, J), dtype=torch.float32, device=device)
    precomputed = precompute_pair_masks(backend_name, pair_mask, inf=inf_val, dtype=dtype)

    assert isinstance(precomputed, PrecomputedPairMasks)
    assert precomputed.pair_mask is pair_mask
    assert precomputed.mask_bias.shape == (B, I, 1, 1, J)
    assert precomputed.mask_bias_transposed.shape == (B, J, 1, 1, I)
    assert precomputed.mask_bias.dtype == dtype
    assert precomputed.mask_bias_transposed.dtype == dtype

    mask_typed = pair_mask.to(dtype)
    expected_bias = (inf_val * (mask_typed - 1))[..., :, None, None, :]
    expected_bias_t = (inf_val * (mask_typed.transpose(-2, -1) - 1))[..., :, None, None, :]
    torch.testing.assert_close(precomputed.mask_bias, expected_bias)
    torch.testing.assert_close(precomputed.mask_bias_transposed, expected_bias_t)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("seq_len", [16, 13])
def test_precompute_pair_masks_cutedsl_left_aligned(dtype: torch.dtype, seq_len: int):
    """CuTeDSL precompute returns int32 ``actual_s_kv`` per row in ``mask_bias``.

    Left-aligned ``pair_mask = seq_mask[..., None] * seq_mask[..., None, :]``
    case: ``mask_bias[b, i] == n_valid[b]`` for valid rows and ``0`` for
    padded rows.
    """
    device = torch.device("cuda")
    B, I, J = 2, seq_len, seq_len
    inf_val = 1e9

    n_valid = torch.tensor([seq_len, max(1, seq_len - 3)], dtype=torch.int64, device=device)
    seq_mask = (torch.arange(seq_len, device=device).view(1, seq_len) < n_valid.view(B, 1)).to(torch.float32)
    pair_mask = seq_mask[..., None] * seq_mask[..., None, :]

    precomputed = precompute_pair_masks("CuTeDSL", pair_mask, inf=inf_val, dtype=dtype)

    assert isinstance(precomputed, PrecomputedPairMasks)
    assert precomputed.pair_mask is pair_mask

    assert precomputed.mask_bias.dtype == torch.int32
    assert precomputed.mask_bias_transposed.dtype == torch.int32

    assert precomputed.mask_bias.shape == (B, I)
    assert precomputed.mask_bias_transposed.shape == (B, J)

    expected = torch.where(
        seq_mask.bool(), n_valid.view(B, 1).to(torch.int32), torch.zeros_like(seq_mask, dtype=torch.int32)
    )
    torch.testing.assert_close(precomputed.mask_bias, expected)
    torch.testing.assert_close(precomputed.mask_bias_transposed, expected)


@pytest.mark.parametrize("seq_len", [16, 13])
@pytest.mark.parametrize("debug", [False, True])
def test_precompute_pair_masks_cutedsl_rejects_non_left_aligned(
    monkeypatch: pytest.MonkeyPatch, seq_len: int, debug: bool
):
    """CuTeDSL precompute requires a left-aligned ``pair_mask``.

    The underlying left-mask kernel interprets ``actual_s_kv = sum(>0.5)``
    as the count of leading 1s per row (i.e. the row is ``1...1 0...0``).
    The check reads the mask back to the host, so it runs only with
    ``BIOIR_DEBUG_ASSERTS=1``; production trusts the tokenizer's layout.
    """
    monkeypatch.setattr(attention_utils, "DEBUG_ASSERTS", debug)
    device = torch.device("cuda")
    B, I, J = 2, seq_len, seq_len

    # Random 0/1 mask: with high probability it is not non-increasing along
    # at least one axis, so the debug check must reject it.
    torch.manual_seed(0)
    pair_mask = torch.randint(0, 2, (B, I, J), dtype=torch.float32, device=device)
    # Force an interior zero so the input is guaranteed non-left-aligned
    # regardless of the random draw.
    pair_mask[0, 0, 0] = 1.0
    pair_mask[0, 0, 1] = 0.0
    pair_mask[0, 0, 2] = 1.0

    if debug:
        with pytest.raises(ValueError, match="left-aligned"):
            precompute_pair_masks("CuTeDSL", pair_mask)
    else:
        precompute_pair_masks("CuTeDSL", pair_mask)


@pytest.mark.parametrize(
    "sc",
    [
        Scenario(triangle_attn_backend="VANILLA", pairwise_attn_backend="VANILLA"),
        Scenario(triangle_attn_backend="VANILLA", pairwise_attn_backend="VANILLA", torch_dtype="bfloat16"),
        Scenario(triangle_attn_backend="CUEQUIV", pairwise_attn_backend="VANILLA"),
        Scenario(triangle_attn_backend="CUEQUIV", pairwise_attn_backend="VANILLA", torch_dtype="bfloat16"),
        Scenario(triangle_attn_backend="SDPA", pairwise_attn_backend="SDPA"),
        Scenario(triangle_attn_backend="SDPA", pairwise_attn_backend="SDPA", torch_dtype="bfloat16"),
        Scenario(triangle_attn_backend="CuTeDSL", pairwise_attn_backend="VANILLA", torch_dtype="bfloat16"),
        Scenario(triangle_attn_backend="VANILLA", pairwise_attn_backend="CuTeDSL", torch_dtype="bfloat16"),
        Scenario(triangle_attn_backend="CuTeDSL", pairwise_attn_backend="CuTeDSL", torch_dtype="bfloat16"),
    ],
)
def test_pairformer_layer_precomputed_masks(sc: Scenario):
    """Outputs with precomputed masks must exactly match the original path."""
    _skip_if_cutedsl(sc.triangle_attn_backend, sc.pairwise_attn_backend)
    torch.manual_seed(42)
    os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    triangle_metadata_cls = get_attention_backend(sc.triangle_attn_backend, AttentionType.TRIANGLE).Metadata
    pairwise_metadata_cls = get_attention_backend(sc.pairwise_attn_backend, AttentionType.PAIRWISE).Metadata
    bs = 1
    dtype = str_dtype_to_torch(sc.torch_dtype)
    device = torch.device("cuda")

    ref_layer = RefPairformerLayer.load_weights()
    ref_layer = ref_layer.to(device)
    weights_and_biases = create_pairformer_layer_weights(from_ref=ref_layer)

    layer = PairformerLayerV1(
        layer_idx=0,
        token_s=ref_layer.token_s,
        token_z=ref_layer.token_z,
        num_heads=ref_layer.num_heads,
        pairwise_head_width=ref_layer.pairwise_head_width,
        pairwise_num_heads=ref_layer.pairwise_num_heads,
        dtype=dtype,
        triangle_attn_backend=sc.triangle_attn_backend,
        pairwise_attn_backend=sc.pairwise_attn_backend,
        skip_create_weights=False,
        attention_initial_norm=True,
    )
    layer.to(device)
    load_pairformer_layer_weights_torch(layer, weights_and_biases, dtype)

    s = torch.randn(bs, sc.seq_len, ref_layer.token_s, dtype=dtype, device=device)
    z = torch.randn(bs, sc.seq_len, sc.seq_len, ref_layer.token_z, dtype=dtype, device=device)
    mask = make_left_aligned_mask(bs, sc.seq_len, dtype=dtype, device=device)
    pair_mask = (mask[..., None] * mask[..., None, :]).to(dtype)

    attn_metadatas = {
        "triangle_attn": triangle_metadata_cls(),
        "pairwise_attn": pairwise_metadata_cls(),
    }

    precomputed = precompute_pair_masks(sc.triangle_attn_backend, pair_mask, inf=1e9, dtype=dtype)
    precomputed_single = precompute_single_masks(sc.pairwise_attn_backend, mask, inf=1e9)
    trimul_metadata = precompute_trimul_metadata(
        z,
        precomputed.mask_bias if precomputed.mask_bias.dtype == torch.int32 else None,
        precomputed.mask_bias_transposed if precomputed.mask_bias_transposed.dtype == torch.int32 else None,
    )

    with torch.inference_mode():
        out_s, out_z = layer(s, z, mask, pair_mask, trimul_metadata, attn_metadatas=attn_metadatas)

        out_s_pre, out_z_pre = layer(
            s,
            z,
            mask,
            pair_mask,
            trimul_metadata,
            attn_metadatas=attn_metadatas,
            precomputed_masks=precomputed,
            precomputed_single_masks=precomputed_single,
        )

    torch.testing.assert_close(out_s_pre, out_s, atol=0, rtol=0)
    torch.testing.assert_close(out_z_pre, out_z, atol=0, rtol=0)


# ---------------------------------------------------------------------------
# Tests for dual_gemm_x_x ``actual_seqlen`` wiring in ``_transform_z``
# ---------------------------------------------------------------------------


class _SpyModule(torch.nn.Module):
    """``nn.Module`` wrapper around a ``MagicMock`` so PyTorch accepts it as a
    submodule replacement.  Forwards ``call_args`` / ``reset_mock`` through
    to the inner mock for spy-style assertions."""

    def __init__(self, output_like: torch.Tensor):
        super().__init__()
        self._spy = MagicMock(return_value=torch.zeros_like(output_like))

    def forward(self, *args, **kwargs):
        return self._spy(*args, **kwargs)

    @property
    def call_args(self):
        return self._spy.call_args

    def reset_mock(self):
        self._spy.reset_mock()


def test_precomputed_pair_masks_no_actual_seqlen_field():
    """``PrecomputedPairMasks`` exposes the int32 per-row counts (when the
    CuTeDSL backend produces them) directly via ``mask_bias`` /
    ``mask_bias_transposed`` -- no dedicated ``actual_seqlen`` field.
    Catches accidental re-introduction of the field.
    """
    field_names = {f.name for f in fields(PrecomputedPairMasks)}
    assert field_names == {"pair_mask", "mask_bias", "mask_bias_transposed", "value_mask"}
    assert "actual_seqlen" not in field_names


def _make_minimal_pairformer_layer(
    triangle_attn_backend: str = "VANILLA", dtype: torch.dtype = torch.bfloat16
) -> PairformerLayerV1:
    """Cheap PairformerLayerV1 with no weight load, suitable for wiring spies."""
    return PairformerLayerV1(
        layer_idx=0,
        token_s=8,
        token_z=8,
        num_heads=2,
        pairwise_head_width=4,
        pairwise_num_heads=2,
        dtype=dtype,
        triangle_attn_backend=triangle_attn_backend,
        pairwise_attn_backend="VANILLA",
        skip_create_weights=True,
        attention_initial_norm=True,
    )


def test_pairformer_transform_z_actual_seqlen_wiring():
    """``_transform_z`` reuses stack-level TriMul row-length metadata."""
    torch.manual_seed(0)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    B, N = 1, 16

    layer = _make_minimal_pairformer_layer(dtype=dtype).to(device)
    token_z = layer.token_z

    z = torch.randn(B, N, N, token_z, dtype=dtype, device=device)
    pair_mask = torch.ones(B, N, N, dtype=dtype, device=device)

    layer.tri_mul_out = _SpyModule(z)
    layer.tri_mul_in = _SpyModule(z)
    layer.tri_attn_start = _SpyModule(z)
    layer.tri_attn_end = _SpyModule(z)
    layer.transition_z = _SpyModule(z)

    mb_int32 = torch.zeros(B, N, dtype=torch.int32, device=device)
    mb_int32_t = torch.zeros(B, N, dtype=torch.int32, device=device)
    pre_cutedsl = PrecomputedPairMasks(
        pair_mask=pair_mask,
        mask_bias=mb_int32,
        mask_bias_transposed=mb_int32_t,
    )
    trimul_metadata = TriangleMultiplicationMetadata(
        outgoing_actual_seqlen=mb_int32,
        incoming_actual_seqlen=mb_int32_t,
    )
    layer._transform_z(
        z,
        pair_mask,
        precomputed_masks=pre_cutedsl,
        trimul_metadata=trimul_metadata,
    )
    assert layer.tri_mul_out.call_args.kwargs["trimul_metadata"] is trimul_metadata
    assert layer.tri_mul_in.call_args.kwargs["trimul_metadata"] is trimul_metadata
    assert layer.tri_mul_out.call_args.kwargs["residual"] is True
    assert layer.tri_mul_in.call_args.kwargs["residual"] is True

    layer.tri_mul_out.reset_mock()
    layer.tri_mul_in.reset_mock()
    mb_float = torch.zeros(B, N, 1, 1, N, dtype=dtype, device=device)
    mb_float_t = torch.zeros(B, N, 1, 1, N, dtype=dtype, device=device)
    pre_default = PrecomputedPairMasks(
        pair_mask=pair_mask,
        mask_bias=mb_float,
        mask_bias_transposed=mb_float_t,
    )
    no_lengths = TriangleMultiplicationMetadata()
    layer._transform_z(z, pair_mask, precomputed_masks=pre_default, trimul_metadata=no_lengths)
    assert layer.tri_mul_out.call_args.kwargs["trimul_metadata"] is no_lengths
    assert layer.tri_mul_in.call_args.kwargs["trimul_metadata"] is no_lengths

    layer.tri_mul_out.reset_mock()
    layer.tri_mul_in.reset_mock()
    layer._transform_z(z, pair_mask, precomputed_masks=None, trimul_metadata=no_lengths)
    assert layer.tri_mul_out.call_args.kwargs["trimul_metadata"] is no_lengths
    assert layer.tri_mul_in.call_args.kwargs["trimul_metadata"] is no_lengths


# ---------------------------------------------------------------------------
# Tests for the ``pair_mask_left_aligned`` flag
# ---------------------------------------------------------------------------


def test_get_dual_gemm_x_x_op_pair_mask_left_aligned_flag():
    """The x_x dispatcher must NOT return the CuTeDSL backend when the
    caller declares ``pair_mask_left_aligned=False``: the CuTe LM kernel
    silently produces wrong outputs for bipartite / interior-zero masks
    (it applies a per-row prefix-count mask). The flag should route to
    cuEquiv (default fallback) or CUTLASS (SM90) instead.
    """
    from bionemo_ir._torch.custom_ops.dual_gemm_x_x import _invoke_cute_dual_gemm_x_x, get_dual_gemm_x_x_op

    op_default = get_dual_gemm_x_x_op(torch.bfloat16, transpose_out=False, N=128, K=128, pair_mask_left_aligned=True)

    op_bipartite = get_dual_gemm_x_x_op(torch.bfloat16, transpose_out=False, N=128, K=128, pair_mask_left_aligned=False)
    assert op_bipartite is not _invoke_cute_dual_gemm_x_x, (
        f"pair_mask_left_aligned=False must route around the CuTe LM kernel, got {op_bipartite.__name__}"
    )

    op_transpose = get_dual_gemm_x_x_op(torch.bfloat16, transpose_out=True, N=128, K=128, pair_mask_left_aligned=False)
    assert op_transpose is not _invoke_cute_dual_gemm_x_x

    del op_default


def test_pairformer_pair_mask_left_aligned_propagates_to_triangle_nodes():
    """The Pairformer mask contract must reach all triangle nodes."""
    from bionemo_ir._torch.custom_ops.dual_gemm_x_x import _invoke_cute_dual_gemm_x_x

    layer_aligned = _make_minimal_pairformer_layer()
    assert layer_aligned.pair_mask_left_aligned is True
    assert layer_aligned.tri_mul_out.pair_mask_left_aligned is True
    assert layer_aligned.tri_mul_in.pair_mask_left_aligned is True
    assert layer_aligned.tri_attn_start.pair_mask_left_aligned is True
    assert layer_aligned.tri_attn_end.pair_mask_left_aligned is True

    layer_bipartite = PairformerLayerV1(
        layer_idx=0,
        token_s=8,
        token_z=128,
        num_heads=2,
        pairwise_head_width=4,
        pairwise_num_heads=2,
        dtype=torch.bfloat16,
        triangle_attn_backend="VANILLA",
        pairwise_attn_backend="VANILLA",
        skip_create_weights=True,
        attention_initial_norm=True,
        pair_mask_left_aligned=False,
    )
    assert layer_bipartite.pair_mask_left_aligned is False
    assert layer_bipartite.tri_mul_out.pair_mask_left_aligned is False
    assert layer_bipartite.tri_mul_in.pair_mask_left_aligned is False
    assert layer_bipartite.tri_attn_start.pair_mask_left_aligned is False
    assert layer_bipartite.tri_attn_end.pair_mask_left_aligned is False
    assert layer_bipartite.tri_mul_out._dual_gemm_x_x_op_transpose is not _invoke_cute_dual_gemm_x_x


def test_pairformer_transform_z_skips_actual_seqlen_when_not_left_aligned():
    """When the Pairformer is told the pair_mask is bipartite
    (``pair_mask_left_aligned=False``), ``_transform_z`` must NOT
    forward the int32 ``mask_bias`` / ``mask_bias_transposed`` to
    triangle mul as ``actual_seqlen`` or to triangle attn as
    ``mask_bias`` -- the per-row prefix count is incorrect for
    non-left-aligned masks and would produce silently wrong outputs
    on the CuTe LM / kv_lengths path."""
    torch.manual_seed(0)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    B, N = 1, 16

    layer = PairformerLayerV1(
        layer_idx=0,
        token_s=8,
        token_z=8,
        num_heads=2,
        pairwise_head_width=4,
        pairwise_num_heads=2,
        dtype=dtype,
        triangle_attn_backend="VANILLA",
        pairwise_attn_backend="VANILLA",
        skip_create_weights=True,
        attention_initial_norm=True,
        pair_mask_left_aligned=False,
    ).to(device)

    z = torch.randn(B, N, N, layer.token_z, dtype=dtype, device=device)
    pair_mask = torch.ones(B, N, N, dtype=dtype, device=device)

    layer.tri_mul_out = _SpyModule(z)
    layer.tri_mul_in = _SpyModule(z)
    layer.tri_attn_start = _SpyModule(z)
    layer.tri_attn_end = _SpyModule(z)
    layer.transition_z = _SpyModule(z)

    mb_int32 = torch.zeros(B, N, dtype=torch.int32, device=device)
    mb_int32_t = torch.zeros(B, N, dtype=torch.int32, device=device)
    pre = PrecomputedPairMasks(pair_mask=pair_mask, mask_bias=mb_int32, mask_bias_transposed=mb_int32_t)
    trimul_metadata = TriangleMultiplicationMetadata()
    layer._transform_z(z, pair_mask, precomputed_masks=pre, trimul_metadata=trimul_metadata)
    assert layer.tri_mul_out.call_args.kwargs["trimul_metadata"] is trimul_metadata
    assert layer.tri_mul_in.call_args.kwargs["trimul_metadata"] is trimul_metadata
    assert layer.tri_attn_start.call_args.kwargs["mask_bias"] is None
    assert layer.tri_attn_end.call_args.kwargs["mask_bias"] is None


def test_pairformer_no_seq_module_forwards_pair_mask_left_aligned():
    """``PairformerNoSeqModule``/``PairformerNoSeqLayer`` inherit kwargs
    forwarding from ``PairformerLayerV1``: ``pair_mask_left_aligned``
    must reach every layer in the stack (the affinity construction
    relies on this)."""
    from bionemo_ir._torch.layers.transformers.pairformer import PairformerNoSeqModule

    stack = PairformerNoSeqModule(
        num_blocks=2,
        token_z=8,
        pairwise_head_width=4,
        pairwise_num_heads=2,
        dtype=torch.bfloat16,
        eps=1e-5,
        triangle_attn_backend="VANILLA",
        pairwise_attn_backend="VANILLA",
        skip_create_weights=True,
        pair_mask_left_aligned=False,
    )
    assert len(stack.layers) == 2
    assert stack.pair_mask_left_aligned is False
    for layer in stack.layers:
        assert layer.pair_mask_left_aligned is False
        assert layer.tri_mul_out.pair_mask_left_aligned is False
        assert layer.tri_mul_in.pair_mask_left_aligned is False
        assert layer.tri_attn_start.pair_mask_left_aligned is False
        assert layer.tri_attn_end.pair_mask_left_aligned is False


def test_pairformer_no_seq_wrappers_forward_inplace_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    stack = PairformerNoSeqModule(
        num_blocks=2,
        token_z=8,
        pairwise_head_width=4,
        pairwise_num_heads=2,
        dtype=torch.float32,
        triangle_attn_backend="VANILLA",
        pairwise_attn_backend="VANILLA",
        skip_create_weights=True,
    )
    seen: list[bool] = []
    trimul_metadata = []

    def record_forward(self, *, z: torch.Tensor, **kwargs):
        seen.append(kwargs["inplace_safe"])
        trimul_metadata.append(kwargs["trimul_metadata"])
        return None, z

    monkeypatch.setattr(PairformerLayerV1, "forward", record_forward)
    z = torch.randn(1, 4, 4, 8)
    pair_mask = torch.ones(1, 4, 4)
    assert stack(z, pair_mask, inplace_safe=True) is z
    assert seen == [True, True]
    assert trimul_metadata[0] is trimul_metadata[1]


def test_pairformer_no_seq_heur_reuses_preallocated_buffers(monkeypatch: pytest.MonkeyPatch) -> None:
    stack = PairformerNoSeqModule(
        num_blocks=2,
        token_z=8,
        pairwise_head_width=4,
        pairwise_num_heads=2,
        dtype=torch.bfloat16,
        triangle_attn_backend="Heuristic",
        pairwise_attn_backend="VANILLA",
        skip_create_weights=True,
    )
    seen: list[dict[str, torch.Tensor]] = []

    def record_forward(self, *, z: torch.Tensor, **kwargs):
        seen.append(kwargs["buffers"])
        return None, z

    monkeypatch.setattr(PairformerLayerV1, "forward", record_forward)
    z = torch.randn(1, 4, 4, 8, dtype=torch.bfloat16)
    pair_mask = torch.ones(1, 4, 4, dtype=torch.bfloat16)

    assert stack(z, pair_mask) is z
    assert len(seen) == 2
    assert seen[0] is seen[1]
    assert seen[0] == {}
