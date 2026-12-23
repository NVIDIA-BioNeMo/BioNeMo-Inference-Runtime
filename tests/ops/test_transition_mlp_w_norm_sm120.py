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
"""SM120 fused Transition MLP with LayerNorm: source/CUBIN parity, layers, edge cases, and CUDA graphs."""

from __future__ import annotations

import pytest
import torch

from bionemo_ir._torch.custom_ops import transition_mlp_w_norm as w_norm
from bionemo_ir._torch.custom_ops.transition_mlp_w_norm import cutedsl as w_norm_cutedsl
from bionemo_ir._torch.custom_ops.transition_mlp_w_norm.cutedsl import TransitionMlpWNormCuTe
from tests._torch import cutedsl_test_modes, require_cubin_family, run_cutedsl_test_mode

_SOURCE = "bionemo_ir._torch.custom_ops.transition_mlp_w_norm._source"
_MODES = cutedsl_test_modes(_SOURCE)
_EPS = 1e-5
_ATOL, _RTOL = 5e-2, 2e-2

_ALL_SHAPES = (
    (64, 128, "relu"),
    (64, 256, "relu"),
    (128, 256, "relu"),
    (128, 512, "relu"),
    (256, 512, "relu"),
    (256, 1024, "relu"),
    (384, 768, "relu"),
    (64, 128, "silu_gate"),
    (64, 256, "silu_gate"),
    (128, 256, "silu_gate"),
    (128, 512, "silu_gate"),
    (256, 512, "silu_gate"),
    (256, 1024, "silu_gate"),
    (512, 1024, "silu_gate"),
    (512, 2048, "silu_gate"),
)
_DUAL_IMAGE_SHAPES = (
    (128, 512, "silu_gate"),
    (256, 1024, "silu_gate"),
    (384, 768, "relu"),
    (512, 1024, "silu_gate"),
    (512, 2048, "silu_gate"),
)


def _require_sm120() -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires an SM120 GPU")
    major, minor = torch.cuda.get_device_capability()
    if 10 * major + minor != 120:
        pytest.skip("requires an SM120 GPU")


def _make_params(width: int, hidden: int, activation: str, seed: int) -> tuple[torch.Tensor, ...]:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    blocks = 2 if activation == "silu_gate" else 1

    def rand(shape: tuple[int, ...], scale: float, offset: float = 0.0) -> torch.Tensor:
        return (offset + scale * torch.randn(shape, device="cuda", generator=gen)).to(torch.bfloat16)

    return (
        rand((width,), 0.2, 1.0),
        rand((width,), 0.1),
        rand((blocks * hidden, width), width**-0.5),
        rand((blocks * hidden,), 0.05),
        rand((width, hidden), hidden**-0.5),
        rand((width,), 0.05),
    )


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize("width,hidden,activation", _ALL_SHAPES)
def test_sm120_all_shapes_match_fp32_reference(
    mode: str, width: int, hidden: int, activation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every shipped SM120 shape passes normal, constant, masked, in-place, and persistent/small-M regimes."""
    _require_sm120()
    if mode == "cubin":
        require_cubin_family("transition_mlp_w_norm")

    def operation() -> None:
        op = w_norm.get_transition_mlp_w_norm_op(torch.bfloat16, width, hidden, activation=activation)
        if mode == "cubin" and width == 512 and op is None:
            pytest.skip(f"SM120 CUBIN pack does not yet ship C={width} H={hidden} {activation}")
        assert op is not None and op.backend.sm_version == 120
        params = _make_params(width, hidden, activation, seed=100 + width + hidden)
        pack = w_norm.pack_weights(*params, activation=activation)
        assert pack.kernel_abi == "sm120"

        for rows, residual, mask_mode, in_place, constant in (
            (1, True, "none", False, False),
            (37, True, "binary", True, False),
            (131, False, "zeros", False, False),
            (131, True, "ones", False, True),
            (264, True, "binary", False, False),
            (1000, True, "fractional", True, False),
            (2700, True, "fractional", True, False),
        ):
            if constant:
                z = torch.full((rows, width), 42.0, device="cuda", dtype=torch.bfloat16)
            else:
                z = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
            if mask_mode == "none":
                mask = None
            elif mask_mode == "ones":
                mask = torch.ones(rows, device="cuda", dtype=torch.bfloat16)
            elif mask_mode == "zeros":
                mask = torch.zeros(rows, device="cuda", dtype=torch.bfloat16)
            elif mask_mode == "binary":
                mask = (torch.rand(rows, device="cuda") > 0.35).to(torch.bfloat16)
            else:
                mask = torch.rand(rows, device="cuda").to(torch.bfloat16)

            ref = w_norm.transition_mlp_w_norm_reference(
                z, mask, *params, _EPS, activation=activation, residual=residual
            )
            z_in = z.clone()
            out = z_in if in_place else torch.empty_like(z_in)
            got = op(z_in, mask, pack, _EPS, residual=residual, out=out)
            if in_place:
                assert got.data_ptr() == z_in.data_ptr()
            if mask is not None and (mask == 0).any():
                expected_zero = z[mask == 0] if residual else torch.zeros_like(z[mask == 0])
                assert torch.equal(got[mask == 0], expected_zero)
            torch.testing.assert_close(got.float(), ref, atol=_ATOL, rtol=_RTOL)

    run_cutedsl_test_mode(mode, monkeypatch, TransitionMlpWNormCuTe, w_norm_cutedsl, operation)


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize("width,hidden,activation", _DUAL_IMAGE_SHAPES)
def test_sm120_explicit_layouts_and_cuda_graph(
    mode: str, width: int, hidden: int, activation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dual-image SM120 shapes expose both (2, 1) and (1, 1) layouts and replay identically under CUDA graphs."""
    _require_sm120()
    if mode == "cubin":
        require_cubin_family("transition_mlp_w_norm")

    def operation() -> None:
        op = w_norm.get_transition_mlp_w_norm_op(torch.bfloat16, width, hidden, activation=activation)
        if mode == "cubin" and width == 512 and op is None:
            pytest.skip(f"SM120 CUBIN pack does not yet ship C={width} H={hidden} {activation}")
        assert op is not None
        assert set(op.layouts()) == {(2, 1), (1, 1)}
        if width == 512:
            device_index = torch.cuda.current_device()
            num_sms = torch.cuda.get_device_properties(device_index).multi_processor_count
            small_rows = num_sms * 32
            large_rows = (num_sms + 1) * 32
            assert op.backend.launch_layout(width, hidden, activation, small_rows, device_index) == (1, 1)
            assert op.backend.launch_layout(width, hidden, activation, large_rows, device_index) == (2, 1)
        params = _make_params(width, hidden, activation, seed=900 + width)
        pack = w_norm.pack_weights(*params, activation=activation)

        z = torch.randn(512, width, device="cuda", dtype=torch.bfloat16)
        mask = (torch.rand(512, device="cuda") > 0.3).to(torch.bfloat16)
        ref = w_norm.transition_mlp_w_norm_reference(z, mask, *params, _EPS, activation=activation, residual=True)
        for layout in ((2, 1), (1, 1)):
            got = op(z, mask, pack, _EPS, residual=True, layout=layout)
            torch.testing.assert_close(got.float(), ref, atol=_ATOL, rtol=_RTOL)

        # Reject pair-map n_valid on SM120 (flat rows only, matching SM100).
        z4 = torch.randn(2, 8, 8, width, device="cuda", dtype=torch.bfloat16)
        assert not op.accepts(z4, None, n_valid=torch.tensor([8, 6], device="cuda", dtype=torch.int32))

        # CUDA graph capture and replay matches eager bit-for-bit.
        z_static = torch.randn(1024, width, device="cuda", dtype=torch.bfloat16)
        m_static = (torch.rand(1024, device="cuda") > 0.25).to(torch.bfloat16)
        out_static = torch.empty_like(z_static)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            op(z_static, m_static, pack, _EPS, residual=True, out=out_static)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            op(z_static, m_static, pack, _EPS, residual=True, out=out_static)
        z_new = torch.randn(1024, width, device="cuda", dtype=torch.bfloat16)
        z_static.copy_(z_new)
        graph.replay()
        torch.cuda.synchronize()
        eager = op(z_new, m_static, pack, _EPS, residual=True)
        assert torch.equal(out_static, eager)

    run_cutedsl_test_mode(mode, monkeypatch, TransitionMlpWNormCuTe, w_norm_cutedsl, operation)


@pytest.mark.parametrize("mode", _MODES)
def test_sm120_transition_layers_dispatch_fused(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """PairTransition (ReLU) and Transition (SwiGLU) dispatch to SM120 transition_mlp_w_norm."""
    _require_sm120()
    if mode == "cubin":
        require_cubin_family("transition_mlp_w_norm")
    from bionemo_ir._torch.layers.transition import PairTransition, Transition

    def _init_layer(layer: torch.nn.Module, seed: int) -> None:
        g = torch.Generator().manual_seed(seed)
        state = {}
        for name, value in layer.state_dict().items():
            if value.ndim == 2:
                sample = value.shape[1] ** -0.5 * torch.randn(value.shape, generator=g)
            elif name.endswith("norm.weight"):
                sample = 1 + 0.1 * torch.randn(value.shape, generator=g)
            else:
                sample = 0.1 * torch.randn(value.shape, generator=g)
            state[name] = sample.to(value.dtype)
        layer.load_state_dict(state)

    def operation() -> None:
        with torch.no_grad():
            called_ops: list[w_norm.TransitionMlpWNormOp] = []
            orig_launch = w_norm.TransitionMlpWNormOp.launch

            def track_launch(self: w_norm.TransitionMlpWNormOp, *args, **kwargs):
                called_ops.append(self)
                return orig_launch(self, *args, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(w_norm.TransitionMlpWNormOp, "launch", track_launch)

                pair = PairTransition(128, 4, dtype=torch.bfloat16).cuda().eval()
                _init_layer(pair, seed=101)
                assert pair._w_norm_op is not None and pair._w_norm_op.backend.sm_version == 120
                x_pair = torch.randn(1, 16, 16, 128, device="cuda", dtype=torch.bfloat16)
                m_pair = torch.ones(1, 16, 16, device="cuda", dtype=torch.bfloat16)
                out_pair = pair(x_pair, m_pair, residual=True)
                assert called_ops == [pair._w_norm_op]
                ref_pair = w_norm.transition_mlp_w_norm_reference(
                    x_pair,
                    m_pair,
                    pair.layer_norm.weight,
                    pair.layer_norm.bias,
                    pair.linear_1.weight,
                    pair.linear_1.bias,
                    pair.linear_2.weight,
                    pair.linear_2.bias,
                    pair.layer_norm.eps,
                    activation="relu",
                    residual=True,
                )
                torch.testing.assert_close(out_pair.float(), ref_pair, atol=_ATOL, rtol=_RTOL)

                called_ops.clear()
                swiglu = Transition(128, 512, dtype=torch.bfloat16).cuda().eval()
                _init_layer(swiglu, seed=102)
                assert swiglu._w_norm_op is not None and swiglu._w_norm_op.backend.sm_version == 120
                x_sw = torch.randn(1, 256, 128, device="cuda", dtype=torch.bfloat16)
                out_sw = swiglu(x_sw)
                assert called_ops == [swiglu._w_norm_op]
                ref_sw = w_norm.transition_mlp_w_norm_reference(
                    x_sw,
                    None,
                    swiglu.norm.weight,
                    swiglu.norm.bias,
                    swiglu.fused_fc2_fc1.weight,
                    swiglu.fused_fc2_fc1.bias,
                    swiglu.fc3.weight,
                    swiglu.fc3.bias,
                    swiglu.norm.eps,
                    activation="silu_gate",
                    residual=False,
                )
                torch.testing.assert_close(out_sw.float(), ref_sw, atol=_ATOL, rtol=_RTOL)

    run_cutedsl_test_mode(mode, monkeypatch, TransitionMlpWNormCuTe, w_norm_cutedsl, operation)


@pytest.mark.parametrize("mode", _MODES)
def test_sm120_swiglu_negative_gates(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Both reg and smem handoffs handle negative SwiGLU gates accurately and without NaN/Inf."""
    _require_sm120()
    if mode == "cubin":
        require_cubin_family("transition_mlp_w_norm")

    def operation() -> None:
        width, hidden = 128, 512
        op = w_norm.get_transition_mlp_w_norm_op(torch.bfloat16, width, hidden, activation="silu_gate")
        assert op is not None and op.backend.sm_version == 120
        gamma = torch.ones(width, device="cuda", dtype=torch.bfloat16)
        beta = torch.zeros(width, device="cuda", dtype=torch.bfloat16)
        w1 = torch.zeros(2 * hidden, width, device="cuda", dtype=torch.bfloat16)
        b1 = torch.zeros(2 * hidden, device="cuda", dtype=torch.bfloat16)
        # Neuron 0: moderate negative gate (silu(-6) * 64 ~= -0.949); neuron 1: deep negative gate.
        b1[0] = 64.0
        b1[hidden] = -6.0
        b1[1] = 10.0
        b1[hidden + 1] = -20.0
        w2 = torch.zeros(width, hidden, device="cuda", dtype=torch.bfloat16)
        w2[:, 0] = 1.0
        w2[:, 1] = 1.0
        b2 = torch.zeros(width, device="cuda", dtype=torch.bfloat16)
        pack = w_norm.pack_weights(gamma, beta, w1, b1, w2, b2, activation="silu_gate")

        z = torch.randn(64, width, device="cuda", dtype=torch.bfloat16)
        ref = w_norm.transition_mlp_w_norm_reference(
            z, None, gamma, beta, w1, b1, w2, b2, _EPS, activation="silu_gate", residual=False
        )
        # (2, 1) runs persistent handoff="reg"; (1, 1) runs small-M handoff="smem".
        for layout in ((2, 1), (1, 1)):
            got = op(z, None, pack, _EPS, residual=False, layout=layout)
            assert torch.isfinite(got).all()
            torch.testing.assert_close(got.float(), ref, atol=2e-2, rtol=2e-2)

    run_cutedsl_test_mode(mode, monkeypatch, TransitionMlpWNormCuTe, w_norm_cutedsl, operation)


@pytest.mark.parametrize("mode", _MODES)
def test_sm120_e4m3_transition_accuracy_edge_cases_and_graph(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """SM120 C=384, H=768 ReLU E4M3 handles zero/constant rows, masks, residual, in-place, and CUDA graphs."""
    _require_sm120()
    if mode == "cubin":
        require_cubin_family("transition_mlp_w_norm")
    from bionemo_ir._torch.layers.transition import PairTransition

    def operation() -> None:
        op_e4m3 = w_norm.get_transition_mlp_w_norm_op(torch.bfloat16, 384, 768, activation="relu", allow_e4m3=True)
        op_bf16 = w_norm.get_transition_mlp_w_norm_op(torch.bfloat16, 384, 768, activation="relu", allow_e4m3=False)
        assert op_e4m3 is not None and op_e4m3.offers_e4m3
        if not op_e4m3.runs_e4m3 and (mode == "cubin" or not w_norm_cutedsl._source_available()):
            pytest.skip("packaged transition_mlp_w_norm corpus lacks the SM120 C=384 H=768 E4M3 image")
        assert op_e4m3.runs_e4m3
        assert op_bf16 is not None and not op_bf16.offers_e4m3 and not op_bf16.runs_e4m3

        params = _make_params(384, 768, "relu", seed=777)
        gamma, beta, w1, b1, w2, b2 = params
        w1 = w1.clone()
        w2 = w2.clone()
        w1[0].zero_()
        w2[0].zero_()
        pack = w_norm.pack_weights(gamma, beta, w1, b1, w2, b2, activation="relu", ab_dtype="e4m3")
        assert pack.image.dtype == torch.float8_e4m3fn and pack.ab_dtype == "e4m3"

        for rows, residual, in_place in ((37, True, False), (512, False, False), (4096, True, True)):
            z = torch.randn(rows, 384, device="cuda", dtype=torch.bfloat16)
            z[0].zero_()
            z[1].fill_(3.25)
            mask = (torch.rand(rows, device="cuda") > 0.2).to(torch.bfloat16)
            ref = w_norm.transition_mlp_w_norm_reference(
                z, mask, gamma, beta, w1, b1, w2, b2, _EPS, activation="relu", residual=residual
            )
            z_in = z.clone()
            out = z_in if in_place else torch.empty_like(z_in)
            got = op_e4m3(z_in, mask, pack, _EPS, residual=residual, out=out)
            assert torch.isfinite(got).all()
            if in_place:
                assert got.data_ptr() == z_in.data_ptr()
            expected_zero = z[mask == 0] if residual else torch.zeros_like(z[mask == 0])
            assert torch.equal(got[mask == 0], expected_zero)
            rel_l2 = (got.float() - ref).norm().item() / max(ref.norm().item(), 1e-12)
            assert rel_l2 < 0.08

        # CUDA graph capture/replay bit-identical to eager.
        z_s = torch.randn(1024, 384, device="cuda", dtype=torch.bfloat16)
        m_s = (torch.rand(1024, device="cuda") > 0.25).to(torch.bfloat16)
        o_s = torch.empty_like(z_s)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            op_e4m3(z_s, m_s, pack, _EPS, residual=True, out=o_s)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            op_e4m3(z_s, m_s, pack, _EPS, residual=True, out=o_s)
        z_new = torch.randn(1024, 384, device="cuda", dtype=torch.bfloat16)
        z_s.copy_(z_new)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(o_s, op_e4m3(z_new, m_s, pack, _EPS, residual=True))

        # PairTransition(enable_fp8=True) routes to E4M3; enable_fp8=False stays BF16.
        with torch.no_grad():
            pt_bf16 = PairTransition(384, 2, dtype=torch.bfloat16, enable_fp8=False).cuda().eval()
            pt_fp8 = PairTransition(384, 2, dtype=torch.bfloat16, enable_fp8=True).cuda().eval()
            # ``Linear`` allocates uninitialized storage; populate finite weights before folding.
            for name, param in pt_bf16.named_parameters():
                if name.endswith("weight") and "layer_norm" in name:
                    param.fill_(1.0)
                elif name.endswith("bias") and "layer_norm" in name:
                    param.zero_()
                else:
                    param.normal_(0.0, 0.05)
            pt_bf16.post_load_weights()
            pt_fp8.load_state_dict(pt_bf16.state_dict())
            assert pt_bf16._w_norm_op is not None and not pt_bf16._w_norm_op.runs_e4m3
            assert pt_fp8._w_norm_op is not None and pt_fp8._w_norm_op.runs_e4m3
            x_p = torch.randn(1, 64, 64, 384, device="cuda", dtype=torch.bfloat16)
            m_p = torch.ones(1, 64, 64, device="cuda", dtype=torch.bfloat16)
            y_b = pt_bf16(x_p, m_p, residual=True)
            y_f = pt_fp8(x_p, m_p, residual=True)
            rel_l2 = (y_f.float() - y_b.float()).norm().item() / max(y_b.float().norm().item(), 1e-12)
            assert rel_l2 < 0.06

    run_cutedsl_test_mode(mode, monkeypatch, TransitionMlpWNormCuTe, w_norm_cutedsl, operation)
