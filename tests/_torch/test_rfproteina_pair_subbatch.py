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

"""Pair-update waves, the broadened attention fork and the trunk graph's token cap."""

import pytest
import torch

import bionemo_ir._torch.layers.transformers.local_latents_transformer as local_latents_transformer
from bionemo_ir._torch.layers.transformers.blocks import pair_subbatch_size
from bionemo_ir._torch.layers.transformers.local_latents_transformer import LocalLatentsTransformer
from bionemo_ir._torch.layers.triangle_nodes import TriangleMultiplicationMetadata
from bionemo_ir.models.rfproteina.config import RFProteinaTrunkConfig, trunk_graph_config, trunk_graph_max_tokens
from tests._torch import init_module_weights

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _trunk(pair_subbatch: int | None = None, **updates) -> LocalLatentsTransformer:
    values = {
        "graph_optimization_config": None,
        "token_dim": 128,
        "pair_dim": 64,
        "condition_dim": 32,
        "num_layers": 4,
        "num_heads": 4,
        "trimul_hidden_dim": 32,
        "recycle_enabled": True,
        "pair_subbatch": pair_subbatch,
    }
    torch.manual_seed(7)
    trunk = LocalLatentsTransformer(RFProteinaTrunkConfig(**(values | updates))).cuda().eval()
    return init_module_weights(trunk)


def _inputs(config: RFProteinaTrunkConfig, batch: int, tokens: int) -> tuple[torch.Tensor, ...]:
    """BF16 trunk inputs whose designs end at different lengths, the first one unpadded."""
    generator = torch.Generator(device="cuda").manual_seed(batch * tokens)
    options = {"device": "cuda", "dtype": torch.bfloat16, "generator": generator}
    lengths = torch.randint(tokens // 2, tokens + 1, (batch,), device="cuda", generator=generator)
    lengths[0] = tokens
    return (
        torch.randn(batch, tokens, config.token_dim, **options),
        torch.randn(batch, tokens, tokens, config.pair_dim, **options),
        torch.randn(batch, tokens, config.condition_dim, **options),
        torch.arange(tokens, device="cuda") < lengths[:, None],
    )


def _assert_waves_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """Within two BF16 ulps of ``expected``'s largest value and 5e-3 relative L2 of it.

    A wave's TriMul GEMMs run over fewer designs, for which cuBLAS may pick another algorithm and so another
    reduction order.
    """
    expected = expected.float()
    error = (actual.float() - expected).norm() / expected.norm().clamp_min(torch.finfo(torch.float32).tiny)
    assert error < 5e-3, error
    ulp = 2.0 ** (torch.frexp(expected.abs().max()).exponent.item() - 8)
    torch.testing.assert_close(actual.float(), expected, atol=2 * ulp, rtol=0)


def _block_call(
    trunk: LocalLatentsTransformer, single: torch.Tensor, pair: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """The trunk's first pair update with the masks the trunk prepares; the trunk must not pad tokens."""
    masks = trunk.prepare_masks(mask)
    return trunk.pair_update_layers[0](
        single, pair, masks.padding_mask, masks.trimul_metadata, masks.precomputed_masks, masks.precomputed_single_masks
    )


@pytest.mark.parametrize(
    ("batch", "tokens", "pair_subbatch", "expected"),
    [
        (1, 1024, None, 1),
        (8, 512, None, 8),
        (8, 1024, None, 2),
        (3, 1024, None, 2),
        (7, 64, 3, 3),
        (8, 64, 3, 3),
        (3, 67, 2, 2),
        (0, 64, None, 0),
        (0, 64, 2, 0),
        (4, 0, None, 4),
        (4, 0, 1, 4),
    ],
)
def test_pair_subbatch_size_balances_waves(batch: int, tokens: int, pair_subbatch: int | None, expected: int) -> None:
    assert pair_subbatch_size(batch, tokens, pair_subbatch) == expected


@pytest.mark.parametrize(("batch", "tokens", "pair_subbatch"), [(-1, 8, None), (2, -1, None), (2, 8, 0), (2, 8, -3)])
def test_pair_subbatch_rejects_invalid_sizes(batch: int, tokens: int, pair_subbatch: int | None) -> None:
    with pytest.raises(ValueError):
        pair_subbatch_size(batch, tokens, pair_subbatch)
    if pair_subbatch is not None:
        with pytest.raises(ValueError, match="pair_subbatch"):
            _trunk(pair_subbatch)
        with pytest.raises(ValueError, match="pair_subbatch"):
            RFProteinaTrunkConfig(pair_subbatch=pair_subbatch)


@pytest.mark.parametrize(("batch", "tokens"), [(0, 16), (2, 0)])
def test_pair_update_runs_empty_shapes(batch: int, tokens: int) -> None:
    """An empty batch or pair track runs as one wave and returns an empty pair of the input's shape."""
    trunk = _trunk(pair_subbatch=1)
    single, pair, _, mask = _inputs(trunk.config, max(batch, 1), max(tokens, 1))
    single, pair, mask = single[:batch, :tokens], pair[:batch, :tokens, :tokens], mask[:batch, :tokens]
    with torch.inference_mode():
        output = trunk.pair_update_layers[0](single, pair, mask, TriangleMultiplicationMetadata())
    assert output.shape == pair.shape and output.dtype == pair.dtype


@pytest.mark.parametrize("tokens", [64, 67, 128])
@pytest.mark.parametrize("batch", [1, 3, 4, 8])
def test_pair_update_waves_match_one_pass(batch: int, tokens: int) -> None:
    """Waves of one, two or three designs give the single-wave trunk's output; masked rows stay zero.

    A single design never splits, so it is exact; other batches are within :func:`_assert_waves_close`.
    """
    reference = _trunk()
    inputs = _inputs(reference.config, batch, tokens)
    pair_mask = inputs[3][:, :, None] & inputs[3][:, None, :]
    with torch.inference_mode():
        expected = reference.forward_features(*inputs, recycle_depth=2)
        for pair_subbatch in (1, 2, 3):
            waved = _trunk(pair_subbatch)
            waved.load_state_dict(reference.state_dict())
            single, pair = waved.forward_features(*inputs, recycle_depth=2)
            for actual, reference_value in zip((single, pair), expected, strict=True):
                if batch == 1:
                    assert torch.equal(actual, reference_value)
                _assert_waves_close(actual, reference_value)
            assert torch.count_nonzero(pair[~pair_mask]) == 0, pair_subbatch


def test_pair_update_waves_take_a_non_contiguous_pair() -> None:
    """A strided pair gives a contiguous output equal, wave by wave, to its contiguous copy's."""
    trunk = _trunk(pair_subbatch=2, enable_token_pad=False)
    single, pair, _, mask = _inputs(trunk.config, 3, 67)
    strided = torch.cat((pair, torch.zeros_like(pair)), dim=-1)[..., : pair.shape[-1]]
    assert not strided.is_contiguous()
    with torch.inference_mode():
        waved = _block_call(trunk, single, strided, mask)
        contiguous = _block_call(trunk, single, pair, mask)
        trunk.pair_update_layers[0].pair_subbatch = 3
        one_wave = _block_call(trunk, single, strided, mask)
    assert waved.is_contiguous() and one_wave.is_contiguous()
    assert torch.equal(waved, contiguous)
    _assert_waves_close(waved, one_wave)


def test_pair_update_waves_bound_peak_memory() -> None:
    """One pair update over eight designs in waves of one holds well under half the single wave's activations."""
    trunk = _trunk(token_dim=256, pair_dim=256, trimul_hidden_dim=128)
    single, pair, _, mask = _inputs(trunk.config, 8, 128)
    masks = trunk.prepare_masks(mask)
    block = trunk.pair_update_layers[0]
    peaks = {}
    with torch.inference_mode():
        for pair_subbatch in (None, 1):
            block.pair_subbatch = pair_subbatch
            block(single, pair, masks.padding_mask, masks.trimul_metadata, masks.precomputed_masks)  # warm kernels
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            output = block(single, pair, masks.padding_mask, masks.trimul_metadata, masks.precomputed_masks)
            torch.cuda.synchronize()
            # Activations beyond the input and the output the call returns.
            peaks[pair_subbatch] = torch.cuda.max_memory_allocated() - base - output.nbytes
            del output
    assert peaks[1] < 0.4 * peaks[None], peaks


@pytest.mark.parametrize(("batch", "tokens"), [(4, 64), (3, 64), (3, 67)])
def test_captured_trunk_replays_pair_update_waves(batch: int, tokens: int) -> None:
    """A captured trunk step in waves of two replays the eager waves' bits, with no eager fallback.

    It stays within :func:`_assert_waves_close` of the unsplit trunk, including an uneven last wave.
    """
    unsplit = _trunk()
    eager = _trunk(pair_subbatch=2)
    graphed = _trunk(pair_subbatch=2)
    eager.load_state_dict(unsplit.state_dict())
    graphed.load_state_dict(unsplit.state_dict())
    graphed.trunk_graph.enable(trunk_graph_config())
    inputs = _inputs(unsplit.config, batch, tokens)
    with torch.inference_mode():
        reference = unsplit(*inputs, recycle_depth=3)
        expected = eager(*inputs, recycle_depth=3)
        calls = [graphed(*inputs, recycle_depth=3) for _ in range(3)]
    tracker = graphed.trunk_graph.tracker
    assert tracker.execution_counts["replay"] > 0 and not tracker.fallback_to_eager_by_key
    for head, fields in expected.items():
        for field, value in fields.items():
            _assert_waves_close(value, reference[head][field])
            for call in calls:
                torch.testing.assert_close(call[head][field], value, atol=0, rtol=0)


@pytest.mark.parametrize(("batch", "tokens"), [(1, 128), (4, 64)])
def test_attention_fork_replays_match_one_stream(monkeypatch: pytest.MonkeyPatch, batch: int, tokens: int) -> None:
    """The captured fork, waves included, replays the single-stream bits, with its projection on the aux stream."""
    capability = torch.cuda.get_device_capability()
    monkeypatch.setattr(local_latents_transformer, "_FORK_ATTENTION_ARCHES", frozenset({capability}))
    monkeypatch.setenv("BIOIR_RFD4_FORK_ATTN", "1")
    trunk = _trunk(pair_subbatch=2, token_dim=768, pair_dim=384, num_heads=12, condition_dim=256, num_layers=2)
    trunk.trunk_graph.enable(trunk_graph_config())
    assert trunk._fork_attention
    single, pair, condition, mask = _inputs(trunk.config, batch, tokens)
    streams = []

    def observe(_module: torch.nn.Module, _args: tuple) -> None:
        if torch.cuda.is_current_stream_capturing():
            streams.append(torch.cuda.current_stream())

    hook = trunk.transformer_layers[1].mha.in_proj.register_forward_pre_hook(observe)
    results = {}
    with torch.inference_mode():
        for enabled in (False, True):
            trunk.trunk_graph.reset()
            monkeypatch.setattr(trunk, "_fork_attention", enabled)
            streams.clear()
            results[enabled] = [
                trunk.forward_features(single, pair, condition, mask, recycle_depth=2, return_pair=False)[0]
                for _ in range(3)
            ]
            tracker = trunk.trunk_graph.tracker
            (state,) = tracker.graph_state_by_key.values()
            assert len(streams) == 1 and (streams[0] != state.warmup_stream) == enabled
            assert tracker.execution_counts["replay"] > 0 and not tracker.fallback_to_eager_by_key
    hook.remove()
    for forked, plain in zip(results[True], results[False], strict=True):
        assert torch.equal(forked, plain)


def test_initial_pair_buffers_follow_the_graph_cap_and_cache() -> None:
    """Buffers exist only for shapes the graph accepts, stay bounded across shapes and go with the graphs."""
    trunk = _trunk()
    cuda = torch.device("cuda")
    assert trunk_graph_config().input_routing_config.input_acceptance_dims[0].dim_len_max == trunk_graph_max_tokens()
    with torch.inference_mode():
        assert trunk.initial_pair_buffers(1, 64, cuda) is None
        trunk.trunk_graph.enable(trunk_graph_config(max_tokens=96))
        assert trunk.initial_pair_buffers(1, 128, cuda) is None
        first = trunk.initial_pair_buffers(1, 64, cuda)
        assert first is trunk.initial_pair_buffers(1, 64, cuda)
        capacity = trunk.trunk_graph.policy.num_graphs_max_for_this_module
        for tokens in range(8, 8 * (capacity + 2), 8):
            trunk.initial_pair_buffers(1, tokens, cuda)
    assert len(trunk.trunk_graph._borrowed) == capacity
    trunk.trunk_graph.reset()
    assert trunk.trunk_graph._borrowed is None


def test_initial_pair_buffers_returns_none_when_cuda_memory_is_tight(monkeypatch: pytest.MonkeyPatch) -> None:
    """When two new pair buffers would not fit in available CUDA memory, skip allocation and fall back to eager."""
    trunk = _trunk()
    cuda = torch.device("cuda")
    trunk.trunk_graph.enable(trunk_graph_config(max_tokens=96))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device=None: (0, 0))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _device=None: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _device=None: 0)
    with torch.inference_mode():
        assert trunk.initial_pair_buffers(1, 64, cuda) is None
    assert not trunk.trunk_graph._borrowed


def test_trunk_graph_max_tokens_cpu_device_and_broadcast_helpers() -> None:
    """CPU device sizing, broadcastable _batch_rows, negative Transition chunk dim, and CUDA broadcast PairInjection."""
    from bionemo_ir._torch.custom_ops.fused_pair_injection import PairInjection
    from bionemo_ir._torch.layers.transformers.blocks import _batch_rows
    from bionemo_ir._torch.layers.transition import Transition
    from bionemo_ir._torch.utils import ChunkPolicy
    from bionemo_ir.models.rfproteina.config import TRUNK_GRAPH_MAX_TOKENS

    assert trunk_graph_max_tokens(torch.device("cpu")) == TRUNK_GRAPH_MAX_TOKENS

    bcast = torch.ones(1, 8, 8, device="cuda")
    assert _batch_rows(bcast, 2, 0, 1) is bcast

    with torch.no_grad():
        from bionemo_ir._torch.layers.transition import PairTransition

        torch.manual_seed(0)
        z = torch.randn(1, 16, 16, 32, device="cuda", dtype=torch.bfloat16)
        m2d = (torch.arange(16, device="cuda") % 2).to(torch.bfloat16).unsqueeze(-1)
        for chunk_dim in (-3, -2):
            policy = ChunkPolicy(dim=chunk_dim, chunk_size=4, min_size=8)
            for layer in (
                Transition(dim=32, hidden=64, dtype=torch.bfloat16, auto_chunk_policy=policy).cuda(),
                PairTransition(c_z=32, n=2, dtype=torch.bfloat16, auto_chunk_policy=policy).cuda(),
            ):
                for param in layer.parameters():
                    torch.nn.init.normal_(param, std=0.1)
                layer._w_norm_op = None
                dense = layer._forward_slice(z.clone(), m2d, residual=True, inplace=False)
                out_in = layer(z.clone(), mask=m2d, residual=True, inplace=True)
                out_ref = layer(z.clone(), mask=m2d, residual=True, inplace=False)
                torch.testing.assert_close(out_in, dense, rtol=0, atol=0)
                torch.testing.assert_close(out_ref, dense, rtol=0, atol=0)

        # Rank-expanding mask with negative chunk dim: mask has higher rank than z.
        pt = PairTransition(
            c_z=32,
            n=2,
            dtype=torch.bfloat16,
            auto_chunk_policy=ChunkPolicy(dim=-2, chunk_size=4, min_size=8, min_rank=3),
        ).cuda()
        for param in pt.parameters():
            torch.nn.init.normal_(param, std=0.1)
        pt._w_norm_op = None
        z3 = torch.randn(16, 16, 32, device="cuda", dtype=torch.bfloat16)
        m4 = torch.randint(0, 2, (2, 16, 16, 1), device="cuda", dtype=torch.bfloat16)
        assert pt.auto_chunk_policy is not None and pt.auto_chunk_policy.should_chunk(z3)
        torch.testing.assert_close(
            pt(z3, mask=m4, residual=True, inplace=True),
            pt._forward_slice(z3, m4, residual=True, inplace=False),
            rtol=0,
            atol=0,
        )

        pi = PairInjection(pair_dim=32, pair_write="sum", dtype=torch.bfloat16).cuda()
        pair = torch.randn(1, 8, 8, 32, device="cuda", dtype=torch.bfloat16)
        row = torch.randn(2, 8, 32, device="cuda", dtype=torch.bfloat16)
        col = torch.randn(2, 8, 32, device="cuda", dtype=torch.bfloat16)
        mask = torch.ones(2, 8, 8, 1, device="cuda", dtype=torch.bfloat16)
        out_bcast = pi(pair, row, col, mask)
        expected = (pair + row.unsqueeze(1) + col.unsqueeze(2)).masked_fill(~mask.bool(), 0)
        torch.testing.assert_close(out_bcast, expected, rtol=0, atol=0)
