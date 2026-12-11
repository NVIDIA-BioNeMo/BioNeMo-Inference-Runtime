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
"""Unit and GPU parity tests for OpenFold2 extra-MSA compaction and B > 1 batching."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from bionemo_ir._torch.memory import MemoryEstimator, profile_for_model
from bionemo_ir._torch.modules.openfold2.confidence_utils import compact_tm_scores, compute_tm, tm_from_expected
from bionemo_ir.data.columns import SAMPLING_SEED_COLUMN
from bionemo_ir.experimental.workflows.tasks.folding.batch_adapters import (
    OpenFold2BatchAdapter,
    get_folding_batch_adapter,
)
from bionemo_ir.models.openfold2.modeling import OpenFold2, _compact_extra_msa_features


def test_openfold2_memory_profile_and_adapter_lookup() -> None:
    assert profile_for_model("openfold2_ptm_1").model_family == "openfold2"
    assert profile_for_model("alphafold2_1").model_family == "openfold2"
    assert profile_for_model("alphafold2_multimer_1").model_family == "openfold2"
    est = MemoryEstimator("openfold2_ptm_1")
    assert est.profile.model_family == "openfold2"

    assert isinstance(get_folding_batch_adapter("openfold2_ptm_1"), OpenFold2BatchAdapter)
    assert isinstance(get_folding_batch_adapter("alphafold2_1"), OpenFold2BatchAdapter)


def test_compact_extra_msa_features_rounds_and_guards_empty_columns() -> None:
    n_res = 24
    e_full = 512
    seq_mask = torch.ones(n_res)
    extra_mask = torch.zeros(e_full, n_res)
    extra_mask[:100] = 1.0
    feats = {
        "seq_mask": seq_mask,
        "extra_msa": torch.zeros(e_full, n_res, dtype=torch.long),
        "extra_msa_mask": extra_mask,
        "extra_has_deletion": torch.zeros(e_full, n_res),
        "extra_deletion_value": torch.zeros(e_full, n_res),
        "extra_deletion_matrix": torch.zeros(e_full, n_res),
    }

    # 100 live rows snaps to coarse bucket 128.
    comp = _compact_extra_msa_features(feats)
    assert comp["extra_msa"].shape == (128, n_res)
    assert comp["extra_msa_mask"].shape == (128, n_res)
    assert comp["extra_has_deletion"].shape == (128, n_res)
    assert comp["extra_deletion_matrix"].shape == (128, n_res)

    # 200 live rows snaps to coarse bucket 256.
    extra_mask_200 = torch.zeros(e_full, n_res)
    extra_mask_200[:200] = 1.0
    comp_200 = _compact_extra_msa_features({**feats, "extra_msa_mask": extra_mask_200})
    assert comp_200["extra_msa"].shape == (256, n_res)

    # Empty active residue column retains full extent so all-masked softmax matches identically.
    hole_mask = extra_mask.clone()
    hole_mask[:, 5] = 0.0
    comp_hole = _compact_extra_msa_features({**feats, "extra_msa_mask": hole_mask})
    assert comp_hole["extra_msa"].shape == (e_full, n_res)


def test_batched_tm_scores_match_unbatched_with_heterogeneous_seq_masks() -> None:
    torch.manual_seed(0)
    n_pad = 36
    n_a, n_b = 20, 32
    c_z = 8
    no_bins = 16

    head = nn.Linear(c_z, no_bins).eval()
    pair_a = torch.randn(n_a, n_a, c_z)
    pair_b = torch.randn(n_b, n_b, c_z)

    pair_batch = torch.zeros(2, n_pad, n_pad, c_z)
    pair_batch[0, :n_a, :n_a] = pair_a
    pair_batch[1, :n_b, :n_b] = pair_b

    mask_batch = torch.zeros(2, n_pad)
    mask_batch[0, :n_a] = 1.0
    mask_batch[1, :n_b] = 1.0

    with torch.inference_mode():
        ref_a = compact_tm_scores(pair_a, head, asym_id=None, no_bins=no_bins)
        ref_b = compact_tm_scores(pair_b, head, asym_id=None, no_bins=no_bins)
        got = compact_tm_scores(pair_batch, head, asym_id=None, no_bins=no_bins, residue_weights=mask_batch)

    assert got["ptm_score"].shape == (2,)
    assert got["predicted_aligned_error"].shape == (2, n_pad, n_pad)
    assert torch.allclose(got["ptm_score"][0], ref_a["ptm_score"], atol=1e-5)
    assert torch.allclose(got["ptm_score"][1], ref_b["ptm_score"], atol=1e-5)
    assert torch.allclose(got["predicted_aligned_error"][0, :n_a, :n_a], ref_a["predicted_aligned_error"], atol=1e-5)
    assert torch.allclose(got["predicted_aligned_error"][1, :n_b, :n_b], ref_b["predicted_aligned_error"], atol=1e-5)

    # Also verify direct batched tm_from_expected with interface masking.
    exp_tm = torch.rand(2, n_pad, n_pad)
    asym = torch.ones(2, n_pad, dtype=torch.long)
    asym[0, 10:n_a] = 2
    asym[1, 16:n_b] = 2
    batched_iptm = tm_from_expected(exp_tm, mask_batch, asym_id=asym, interface=True)
    ref_iptm_0 = tm_from_expected(exp_tm[0], mask_batch[0], asym_id=asym[0], interface=True)
    ref_iptm_1 = tm_from_expected(exp_tm[1], mask_batch[1], asym_id=asym[1], interface=True)
    assert batched_iptm.shape == (2,)
    assert torch.allclose(batched_iptm[0], ref_iptm_0, atol=1e-6)
    assert torch.allclose(batched_iptm[1], ref_iptm_1, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_tm_scoring_normalizes_residue_weights_in_float32(dtype: torch.dtype) -> None:
    torch.manual_seed(17)
    n_pad = 36
    n_valid = 20
    c_z = 8
    no_bins = 16

    head = nn.Linear(c_z, no_bins, dtype=dtype).eval()
    pair_unpadded = torch.randn(n_valid, n_valid, c_z, dtype=dtype)
    pair_padded = torch.zeros(n_pad, n_pad, c_z, dtype=dtype)
    pair_padded[:n_valid, :n_valid] = pair_unpadded

    mask_fp32 = torch.zeros(n_pad, dtype=torch.float32)
    mask_fp32[:n_valid] = 1.0
    mask_low = mask_fp32.to(dtype=dtype)

    asym_unpadded = torch.ones(n_valid, dtype=torch.long)
    asym_unpadded[10:] = 2
    asym_padded = torch.ones(n_pad, dtype=torch.long)
    asym_padded[:n_valid] = asym_unpadded

    with torch.inference_mode():
        compact_ref = compact_tm_scores(pair_unpadded, head, asym_id=asym_unpadded, no_bins=no_bins)
        compact_padded = compact_tm_scores(
            pair_padded, head, asym_id=asym_padded, no_bins=no_bins, residue_weights=mask_low
        )

        logits_padded = head(pair_padded)
        regular_ptm = compute_tm(logits_padded, residue_weights=mask_low, no_bins=no_bins)
        regular_iptm = compute_tm(
            logits_padded, residue_weights=mask_low, asym_id=asym_padded, interface=True, no_bins=no_bins
        )

        expected_tm = torch.rand(n_pad, n_pad, dtype=torch.float32)
        reduced_low = tm_from_expected(expected_tm, mask_low, asym_id=asym_padded, interface=True)
        reduced_fp32 = tm_from_expected(expected_tm, mask_fp32, asym_id=asym_padded, interface=True)

    assert compact_padded["ptm_score"].dtype == torch.float32
    assert regular_ptm.dtype == torch.float32
    assert torch.isfinite(compact_padded["ptm_score"]) and torch.isfinite(compact_padded["iptm_score"])
    assert torch.isfinite(regular_ptm) and torch.isfinite(regular_iptm)
    torch.testing.assert_close(compact_padded["ptm_score"], compact_ref["ptm_score"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(compact_padded["iptm_score"], compact_ref["iptm_score"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(regular_ptm, compact_padded["ptm_score"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(regular_iptm, compact_padded["iptm_score"], atol=1e-5, rtol=1e-5)
    assert torch.equal(reduced_low, reduced_fp32)


def test_openfold2_batch_adapter_collate_unbatch_and_seed_separation() -> None:
    adapter = OpenFold2BatchAdapter()
    r1 = {
        "aatype": torch.zeros(16, 4, dtype=torch.long),
        "residue_index": torch.arange(16).unsqueeze(-1).repeat(1, 4),
        "seq_mask": torch.ones(16, 4),
        "target_feat": torch.zeros(16, 22, 4),
        "msa_feat": torch.zeros(8, 16, 49, 4),
        "msa_mask": torch.ones(8, 16, 4),
        "extra_msa": torch.zeros(12, 16, 4, dtype=torch.long),
        "extra_msa_mask": torch.ones(12, 16, 4),
        "is_template_present": torch.tensor([False]),
    }
    r2 = {
        "aatype": torch.zeros(24, 4, dtype=torch.long),
        "residue_index": torch.arange(24).unsqueeze(-1).repeat(1, 4),
        "seq_mask": torch.ones(24, 4),
        "target_feat": torch.zeros(24, 22, 4),
        "msa_feat": torch.zeros(10, 24, 49, 4),
        "msa_mask": torch.ones(10, 24, 4),
        "extra_msa": torch.zeros(16, 24, 4, dtype=torch.long),
        "extra_msa_mask": torch.ones(16, 24, 4),
        "is_template_present": torch.tensor([False]),
    }

    s1 = adapter.describe_item(0, "p1", r1, {})
    s2 = adapter.describe_item(1, "p2", r2, {})
    compat_1 = s1.compatibility_key
    compat_2 = s2.compatibility_key
    assert compat_1 == compat_2
    assert adapter.max_beneficial_batch_size(s1, 8) == 8

    # Distinct sampling seeds must stay in separate compatibility groups.
    s_seeded = adapter.describe_item(2, "p3", {**r1, SAMPLING_SEED_COLUMN: 42}, {})
    assert s_seeded.compatibility_key != compat_1

    collated = adapter.collate_batch([s1, s2], target_tokens=32, target_atoms=32 * 37)
    assert collated["seq_mask"].shape == (2, 32, 4)
    assert collated["msa_feat"].shape == (2, 10, 32, 49, 4)
    assert collated["extra_msa"].shape == (2, 16, 32, 4)
    assert collated["seq_mask"][0, 16:, :].sum().item() == 0.0
    assert collated["seq_mask"][1, 24:, :].sum().item() == 0.0

    # Verify unbatch_outputs slices batch dim and trims residue-axis padding to exact item lengths.
    raw_out = {
        "final_atom_positions": torch.zeros(2, 32, 37, 3),
        "final_atom_mask": torch.ones(2, 32, 37),
        "plddt": torch.full((2, 32), 85.0),
        "ptm_score": torch.tensor([0.81, 0.92]),
        "predicted_aligned_error": torch.zeros(2, 32, 32),
        "num_recycles": torch.tensor(4),
    }
    seen_shapes: list[tuple[tuple[int, ...], tuple[int, ...], float]] = []

    def fake_post(item_batch, item_out):
        seen_shapes.append(
            (
                tuple(item_out["final_atom_positions"].shape),
                tuple(item_out["predicted_aligned_error"].shape),
                round(float(item_out["ptm_score"].item()), 2),
            )
        )
        return {"n_res": item_out["plddt"].shape[0]}

    unbatched = adapter.unbatch_outputs(collated, raw_out, [s1, s2], fake_post)
    assert seen_shapes == [((16, 37, 3), (16, 16), 0.81), ((24, 37, 3), (24, 24), 0.92)]
    assert unbatched == [{"n_res": 16}, {"n_res": 24}]

    # Compact lazy-recycle rows pack into of2_batched_items without stacking on CPU.
    lazy_r1 = {
        "of2_num_recycles": torch.tensor(4),
        "aatype": torch.zeros(16, dtype=torch.long),
        "msa": torch.zeros(20, 16),
    }
    lazy_r2 = {
        "of2_num_recycles": torch.tensor(4),
        "aatype": torch.zeros(24, dtype=torch.long),
        "msa": torch.zeros(30, 24),
    }
    ls1 = adapter.describe_item(0, "l1", lazy_r1, {})
    ls2 = adapter.describe_item(1, "l2", lazy_r2, {})
    lazy_collated = adapter.collate_batch([ls1, ls2], target_tokens=32, target_atoms=32 * 37)
    assert lazy_collated["of2_target_tokens"] == 32
    assert len(lazy_collated["of2_batched_items"]) == 2


@pytest.mark.xdist_group("openfold2-batching-cuda")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="OpenFold2 ExtraMSAStack compaction test requires CUDA")
@pytest.mark.parametrize("model_name", ["alphafold2_1", "alphafold2_multimer_1"])
def test_extra_msa_compaction_and_multimer_dead_msa_skip_are_bit_exact(model_name: str) -> None:
    torch.manual_seed(42)
    cfg = OpenFold2.get_pretrained_config(model_name)
    model = OpenFold2(config=cfg, include_load_weights=False, model_name=model_name).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name and name.endswith("weight"):
                p.fill_(1.0)
            elif "bias" in name:
                p.zero_()
            else:
                p.normal_(0, 0.02)
    for mod in model.modules():
        if hasattr(mod, "post_load_weights"):
            mod.post_load_weights()
    model = model.cuda()

    n_res, e_full, e_live = 32, 256, 80
    seq_mask = torch.ones(n_res, device="cuda")
    pair_mask = seq_mask[:, None] * seq_mask[None, :]
    z = torch.randn(n_res, n_res, cfg.input_embedder.c_z, device="cuda", dtype=torch.bfloat16) * 0.1
    extra_mask = torch.zeros(e_full, n_res, device="cuda")
    extra_mask[:e_live] = 1.0
    feats = {
        "seq_mask": seq_mask,
        "extra_msa": torch.randint(0, 22, (e_full, n_res), device="cuda"),
        "extra_msa_mask": extra_mask,
        "extra_has_deletion": torch.zeros(e_full, n_res, device="cuda"),
        "extra_deletion_value": torch.zeros(e_full, n_res, device="cuda"),
        "extra_deletion_matrix": torch.zeros(e_full, n_res, device="cuda"),
    }
    comp = _compact_extra_msa_features(feats)
    assert comp["extra_msa"].shape == (128, n_res)

    with torch.inference_mode():
        a_full = model.extra_msa_embedder(
            model.extra_msa_fn(**model.get_module_feed_dict(feats, "extra_msa_feat")).to(
                cfg.extra_msa_embedder.torch_dtype
            )
        )
        z_full = model.extra_msa_stack(
            a_full, z.clone(), msa_mask=feats["extra_msa_mask"].to(a_full), pair_mask=pair_mask.to(a_full)
        )
        a_comp = model.extra_msa_embedder(
            model.extra_msa_fn(**model.get_module_feed_dict(comp, "extra_msa_feat")).to(
                cfg.extra_msa_embedder.torch_dtype
            )
        )
        z_comp = model.extra_msa_stack(
            a_comp, z.clone(), msa_mask=comp["extra_msa_mask"].to(a_comp), pair_mask=pair_mask.to(a_comp)
        )

    assert torch.isfinite(z_full).all() and torch.isfinite(z_comp).all()
    assert torch.equal(z_full, z_comp)


@pytest.mark.xdist_group("openfold2-batching-cuda")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="OpenFold2 structure_graph test requires CUDA")
def test_openfold2_structure_graph_matches_eager_and_shares_pool() -> None:
    torch.manual_seed(7)
    cfg = OpenFold2.get_pretrained_config("openfold2_ptm_1")
    model = OpenFold2(config=cfg, include_load_weights=False, model_name="openfold2_ptm_1").eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name and name.endswith("weight"):
                p.fill_(1.0)
            elif "bias" in name:
                p.zero_()
            else:
                p.normal_(0, 0.02)
    for mod in model.modules():
        if hasattr(mod, "post_load_weights"):
            mod.post_load_weights()
    model = model.cuda()

    assert model.trunk_graph._shared_graph_pool is model.structure_graph._shared_graph_pool

    n_res = 24
    s = torch.randn(n_res, cfg.structure_module.c_s, device="cuda", dtype=torch.float32) * 0.1
    z = torch.randn(n_res, n_res, cfg.structure_module.c_z, device="cuda", dtype=torch.float32) * 0.1
    aatype = torch.randint(0, 20, (n_res,), device="cuda")
    mask = torch.ones(n_res, device="cuda", dtype=torch.float32)

    with torch.inference_mode():
        ref = model._structure_step(s, z, aatype, mask)
        got1 = model.structure_graph(s=s, z=z, aatype=aatype, mask=mask)
        got2 = model.structure_graph(s=s, z=z, aatype=aatype, mask=mask)

    assert model.structure_graph.tracker is not None
    assert model.structure_graph.tracker.execution_counts["capture"] == 1
    assert model.structure_graph.tracker.execution_counts["replay"] == 1
    for r, g1, g2 in zip(ref, got1, got2, strict=True):
        torch.testing.assert_close(g1, r, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(g2, r, atol=1e-4, rtol=1e-4)
