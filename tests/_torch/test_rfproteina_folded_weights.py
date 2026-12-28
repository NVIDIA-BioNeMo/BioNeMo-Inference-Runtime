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
"""Tests for folded weight caching and invalidation in RFProteína transformers."""

from __future__ import annotations

import copy
import pickle
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

import bionemo_ir._torch.layers.transformers.local_latents_decoder as decoder_mod
import bionemo_ir._torch.layers.transformers.local_latents_encoder as encoder_mod
import bionemo_ir._torch.layers.transformers.local_latents_transformer as trunk_mod
from bionemo_ir._torch.layers.transformers.local_latents_decoder import RFProteinaLatentDecoder, _LinearFactory
from bionemo_ir._torch.layers.transformers.local_latents_encoder import RFProteinaLatentEncoder
from bionemo_ir._torch.layers.transformers.local_latents_transformer import LocalLatentsTransformer
from bionemo_ir.models.rfproteina.config import (
    RFProteinaDecoderConfig,
    RFProteinaEncoderConfig,
    RFProteinaTrunkConfig,
    trunk_graph_config,
)
from tests._torch import init_module_weights


def _small_trunk_config(**updates: object) -> RFProteinaTrunkConfig:
    values: dict[str, object] = {
        "graph_optimization_config": None,
        "token_dim": 32,
        "pair_dim": 16,
        "condition_dim": 8,
        "latent_dim": 4,
        "num_layers": 2,
        "num_heads": 4,
        "trimul_hidden_dim": 8,
        "pair_write": "sum",
        "recycle_enabled": False,
        "dtype": "float32",
        "pairwise_attention_backend": "SDPA",
    }
    values.update(updates)
    return RFProteinaTrunkConfig(**values)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_folded_pair_bias_and_recycle_weight_caching_and_invalidation() -> None:
    """Folded pair-bias, recycle, and one-hot tables reuse cached weights and invalidate on mutations."""
    # 1. LocalLatentsTransformer: shared pair-bias and z_cycle folded weight caching + invalidation.
    trunk_cfg = _small_trunk_config(
        token_dim=128, pair_dim=64, num_layers=4, pair_update_every=2, recycle_enabled=True, dtype="bfloat16"
    )
    trunk = LocalLatentsTransformer(trunk_cfg).cuda().eval()
    init_module_weights(trunk)

    with torch.inference_mode():
        folded1 = trunk._fold_shared_pair_bias_weights()
        assert folded1, "expected shared pair-bias groups on CUDA"
        with patch.object(trunk_mod, "build_bias_mega_weight", wraps=trunk_mod.build_bias_mega_weight) as fold_spy:
            folded2 = trunk._fold_shared_pair_bias_weights()
            fold_spy.assert_not_called()
        assert folded2 is folded1

        z1 = trunk._folded_z_cycle_weight(torch.bfloat16)
        z2 = trunk._folded_z_cycle_weight(torch.bfloat16)
        assert z2 is z1

        # In-place parameter edit invalidates via _version.
        first_group = next(iter(folded1))
        trunk.transformer_layers[first_group].mha.proj_z[-1].weight.add_(0.5)
        folded3 = trunk._fold_shared_pair_bias_weights()
        assert folded3 is not folded1
        assert not torch.equal(folded3[first_group][1], folded1[first_group][1])

        trunk.z_cycle_proj.weight.add_(0.5)
        z3 = trunk._folded_z_cycle_weight(torch.bfloat16)
        assert z3 is not z1
        torch.testing.assert_close(z3, (trunk.z_cycle_proj.weight * trunk.z_cycle_norm.weight).to(torch.bfloat16))

        # load_state_dict, post_load_weights, and _apply all drop caches.
        trunk.load_state_dict(trunk.state_dict())
        assert trunk._shared_pair_bias_cache is None and trunk._z_cycle_weight_cache is None
        trunk._fold_shared_pair_bias_weights()
        trunk._folded_z_cycle_weight(torch.bfloat16)
        trunk.post_load_weights()
        assert trunk._shared_pair_bias_cache is None and trunk._z_cycle_weight_cache is None
        trunk._fold_shared_pair_bias_weights()
        trunk.to("cuda")
        assert trunk._shared_pair_bias_cache is None

    # 2. RFProteinaLatentDecoder: pair-bias mega weight + _LinearFactory one-hot table caching.
    dec_cfg = RFProteinaDecoderConfig(
        dtype="float32",
        transformer_dtype="float32",
        use_pair_bias=True,
        precompute_bias=True,
        num_layers=2,
        token_dim=32,
        pair_dim=16,
        condition_dim=8,
        num_heads=4,
    )
    decoder = RFProteinaLatentDecoder(dec_cfg).cuda().eval()
    init_module_weights(decoder)

    with torch.inference_mode():
        w1, b1 = decoder._folded_bias_weights()
        with patch.object(decoder_mod, "build_bias_mega_weight", wraps=decoder_mod.build_bias_mega_weight) as fold_spy:
            w2, b2 = decoder._folded_bias_weights()
            fold_spy.assert_not_called()
        assert w2 is w1 and b2 is b1

        decoder.transformer_layers[0].mha.proj_z[-1].weight.add_(0.25)
        w3, _ = decoder._folded_bias_weights()
        assert w3 is not w1 and not torch.equal(w3, w1)

        decoder.load_state_dict(decoder.state_dict())
        assert decoder._bias_mega_cache is None

        widths = (decoder.sequence_separation_bins, decoder.pair_distance_bins)
        table1 = decoder.pair_rep_factory.fused_one_hot_table(widths)
        assert table1 is not None
        table2 = decoder.pair_rep_factory.fused_one_hot_table(widths)
        assert table2 is table1

        decoder.pair_rep_factory.linear_out.weight.add_(0.25)
        table3 = decoder.pair_rep_factory.fused_one_hot_table(widths)
        assert table3 is not None and table3 is not table1 and not torch.equal(table3, table1)

        decoder.pair_rep_factory.load_state_dict(decoder.pair_rep_factory.state_dict())
        assert not decoder.pair_rep_factory._fused_table_cache
        assert not decoder.pair_rep_factory._one_hot_table_cache

    # 3. RFProteinaLatentEncoder: pair-bias mega weight caching + invalidation.
    enc_cfg = RFProteinaEncoderConfig(
        dtype="float32",
        transformer_dtype="float32",
        use_pair_bias=True,
        precompute_bias=True,
        num_layers=2,
        token_dim=32,
        pair_dim=16,
        condition_dim=8,
        num_heads=4,
    )
    encoder = RFProteinaLatentEncoder(enc_cfg).cuda().eval()
    init_module_weights(encoder)

    with torch.inference_mode():
        ew1, eb1 = encoder._folded_bias_weights()
        with patch.object(encoder_mod, "build_bias_mega_weight", wraps=encoder_mod.build_bias_mega_weight) as fold_spy:
            ew2, eb2 = encoder._folded_bias_weights()
            fold_spy.assert_not_called()
        assert ew2 is ew1 and eb2 is eb1

        encoder.transformer_layers[0].mha.proj_z[-1].weight.add_(0.25)
        ew3, _ = encoder._folded_bias_weights()
        assert ew3 is not ew1 and not torch.equal(ew3, ew1)

        encoder.to("cuda")
        assert encoder._bias_mega_cache is None

        # 4. Autocast must not poison FP32 folded-bias caches for subsequent non-autocast calls.
        for mod in (decoder, encoder):
            for layer in mod.transformer_layers:
                if len(layer.mha.proj_z) > 1 and layer.mha.proj_z[0].bias is not None:
                    layer.mha.proj_z[0].bias.fill_(0.25)
            mod.post_load_weights()
            pair = torch.randn(1, 6, 6, mod.config.pair_dim, device="cuda", dtype=torch.float32)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                mod._precompute_all_biases(pair)
            non_autocast = mod._precompute_all_biases(pair)
            assert all(b.dtype == torch.float32 and torch.isfinite(b).all() for b in non_autocast)

        # 5. Cross-stream cache hits synchronize on the producer stream's completion event.
        s1 = torch.cuda.Stream()
        s2 = torch.cuda.Stream()
        trunk.post_load_weights()
        with torch.cuda.stream(s1):
            z_s1 = trunk._folded_z_cycle_weight(torch.bfloat16)
            shared_s1 = trunk._fold_shared_pair_bias_weights()
        with torch.cuda.stream(s2):
            orig_wait_event = torch.cuda.Stream.wait_event
            waits: list[torch.cuda.Event] = []

            def _record_wait(stream_self: torch.cuda.Stream, event: torch.cuda.Event) -> None:
                waits.append(event)
                orig_wait_event(stream_self, event)

            with patch.object(torch.cuda.Stream, "wait_event", _record_wait):
                z_s2 = trunk._folded_z_cycle_weight(torch.bfloat16)
                shared_s2 = trunk._fold_shared_pair_bias_weights()
            assert len(waits) == 2
        assert z_s2 is z_s1 and shared_s2 is shared_s1
        torch.cuda.synchronize()

        # 6. CUDA graph capture bypasses folded caches so in-place edits and cache eviction never stale/UAF graphs.
        policy = trunk_graph_config()
        policy.num_graphs_max_for_this_module = 2
        trunk.trunk_graph.enable(policy)
        single = torch.randn(1, 8, trunk_cfg.token_dim, device="cuda", dtype=torch.bfloat16)
        pair_in = torch.randn(1, 8, 8, trunk_cfg.pair_dim, device="cuda", dtype=torch.bfloat16)
        cond = torch.randn(1, 8, trunk_cfg.condition_dim, device="cuda", dtype=torch.bfloat16)
        mask = torch.ones(1, 8, dtype=torch.bool, device="cuda")
        for _ in range(3):
            out_base, pair_base = trunk.forward_features(single, pair_in, cond, mask, recycle_depth=2, return_pair=True)
        assert trunk.trunk_graph.tracker.execution_counts["replay"] > 0

        # Evict caches and overwrite freed memory; replaying the captured graph must stay exact.
        trunk._folded_z_cycle_weight(torch.float32)
        trunk.post_load_weights()
        _ = torch.full((64, 64), 12345.0, device="cuda", dtype=torch.bfloat16)
        out_after_evict, pair_after_evict = trunk.forward_features(
            single, pair_in, cond, mask, recycle_depth=2, return_pair=True
        )
        torch.testing.assert_close(out_after_evict, out_base, rtol=0, atol=0)
        torch.testing.assert_close(pair_after_evict, pair_base, rtol=0, atol=0)

        # In-place parameter edits must be observed immediately by replayed graphs.
        trunk.z_cycle_proj.weight.add_(1.0)
        trunk.transformer_layers[first_group].mha.proj_z[-1].weight.add_(1.0)
        out_graph, pair_graph = trunk.forward_features(single, pair_in, cond, mask, recycle_depth=2, return_pair=True)
        trunk.trunk_graph.reset()
        trunk.trunk_graph.enabled = False
        out_eager, pair_eager = trunk.forward_features(single, pair_in, cond, mask, recycle_depth=2, return_pair=True)
        torch.testing.assert_close(out_graph, out_eager, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(pair_graph, pair_eager, rtol=1e-3, atol=1e-3)
        assert not torch.allclose(pair_graph, pair_base)

        # 7. Warmed modules expose picklable state/hooks (locks & caches dropped and recreated in __setstate__).
        trunk._fold_shared_pair_bias_weights()
        trunk._folded_z_cycle_weight(torch.bfloat16)
        decoder._folded_bias_weights()
        decoder.pair_rep_factory.fused_one_hot_table(widths)
        encoder._folded_bias_weights()

        # _LinearFactory has no Triton kernel attributes, so full deepcopy and pickle round-trips work end to end.
        with torch.inference_mode(False), torch.no_grad():
            for factory_clone in (
                copy.deepcopy(decoder.pair_rep_factory),
                pickle.loads(pickle.dumps(decoder.pair_rep_factory)),
            ):
                assert not factory_clone._fused_table_cache and not factory_clone._one_hot_table_cache
                assert factory_clone.fused_one_hot_table(widths) is not None
                assert factory_clone._fused_table_cache and factory_clone._one_hot_table_cache
                factory_clone.load_state_dict(factory_clone.state_dict())
                assert not factory_clone._fused_table_cache and not factory_clone._one_hot_table_cache

        # Trunk/decoder/encoder __getstate__ drops locks and cached tensors, and post-hooks remain picklable.
        for mod, lock_attr, cache_attrs in (
            (trunk, "_folded_weights_lock", ("_shared_pair_bias_cache", "_z_cycle_weight_cache")),
            (decoder, "_bias_mega_lock", ("_bias_mega_cache",)),
            (encoder, "_bias_mega_lock", ("_bias_mega_cache",)),
        ):
            state = mod.__getstate__()
            assert lock_attr not in state
            for cache_attr in cache_attrs:
                assert state[cache_attr] is None
            pickle.loads(pickle.dumps(state["_load_state_dict_post_hooks"]))
            restored = type(mod).__new__(type(mod))
            restored.__setstate__(state)
            assert hasattr(restored, lock_attr)
            for cache_attr in cache_attrs:
                assert getattr(restored, cache_attr) is None

    # 8. Transposed-view parameter swaps (same data_ptr, _version == 0) must invalidate caches,
    # and one_hot_tables must return an immutable tuple.
    with torch.no_grad():
        trunk.z_cycle_norm.weight.fill_(1.0)
        sq = torch.arange(
            trunk_cfg.pair_dim * trunk_cfg.pair_dim, device="cuda", dtype=trunk.z_cycle_proj.weight.dtype
        ).reshape(trunk_cfg.pair_dim, trunk_cfg.pair_dim)
        trunk.z_cycle_proj.weight = nn.Parameter(sq.clone())
        z_before = trunk._folded_z_cycle_weight(torch.float32).clone()
        trunk.z_cycle_proj.weight = nn.Parameter(trunk.z_cycle_proj.weight.t())
        z_after = trunk._folded_z_cycle_weight(torch.float32)
        torch.testing.assert_close(z_after, (trunk.z_cycle_proj.weight * trunk.z_cycle_norm.weight).to(torch.float32))
        assert not torch.equal(z_after, z_before)

        lf = _LinearFactory(16, 16, torch.float32).cuda()
        lf.linear_out.weight = nn.Parameter(torch.arange(256, device="cuda", dtype=torch.float32).reshape(16, 16))
        tables_before = lf.one_hot_tables((8, 8))
        assert isinstance(tables_before, tuple)
        lf.linear_out.weight = nn.Parameter(lf.linear_out.weight.t())
        tables_after = lf.one_hot_tables((8, 8))
        expected_first = torch.cat([lf.linear_out.weight[:, :8].t(), torch.zeros(1, 16, device="cuda")])
        torch.testing.assert_close(tables_after[0], expected_first)
        assert not torch.equal(tables_after[0], tables_before[0])
