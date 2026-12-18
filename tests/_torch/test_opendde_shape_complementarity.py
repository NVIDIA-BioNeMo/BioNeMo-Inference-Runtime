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
"""OpenDDE shape complementarity, confidence summary, and workflow contracts (CPU)."""

from pathlib import Path

import pytest
import torch

from bionemo_ir._torch.modules.opendde import (
    OpenDDEConfidenceSummary,
    compute_shape_complementarity_fields,
    shape_comp_pred_outputs,
)
from bionemo_ir.data.utils import get_all_residue_types
from bionemo_ir.hubs import FoldingSupportMatrix as SupMat
from bionemo_ir.hubs.metadata import HF_MODEL_METADATA, load_metadata
from bionemo_ir.models.opendde import OpenDDE, OpenDDEConfig
from bionemo_ir.registry import ModelRegistry, OpenDDEFactory


def _two_chain_complex(n_res: int = 6, atoms_per_res: int = 3) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Two protein chains facing each other across a ~6 Å gap."""
    gen = torch.Generator().manual_seed(0)
    n_token = 2 * n_res
    atom_to_token_idx = torch.arange(n_token).repeat_interleave(atoms_per_res)
    n_atom = atom_to_token_idx.numel()
    asym_id = (torch.arange(n_token) >= n_res).long()
    rep = torch.zeros(n_atom, dtype=torch.long)
    rep[::atoms_per_res] = 1
    zeros = torch.zeros(n_atom, dtype=torch.long)
    feats = {
        "token_index": torch.arange(n_token),
        "atom_to_token_idx": atom_to_token_idx,
        "asym_id": asym_id,
        "distogram_rep_atom_mask": rep,
        "is_protein": torch.ones(n_atom, dtype=torch.long),
        "is_ligand": zeros,
        "is_dna": zeros,
        "is_rna": zeros,
        "ref_mask": torch.ones(n_atom, dtype=torch.long),
    }
    base = torch.stack([torch.arange(n_token) % n_res * 3.8, torch.zeros(n_token), asym_id * 6.0], -1).float()
    # Side atoms point away from the interface, so the normals face the other chain.
    away = torch.where(asym_id[:, None] == 0, torch.tensor([0.0, 0.0, -1.5]), torch.tensor([0.0, 0.0, 1.5]))
    atom = base[atom_to_token_idx] + away[atom_to_token_idx] * (torch.arange(n_atom) % atoms_per_res)[:, None]
    coordinate = atom + 0.3 * torch.randn(2, n_atom, 3, generator=gen)
    return feats, coordinate


def test_shape_comp_scores_the_interface() -> None:
    """Shape complementarity scores a two-chain interface with positive global score and cross-chain pair bounds."""
    feats, coordinate = _two_chain_complex()
    kwargs = OpenDDEConfig().shape_complementarity_config.field_kwargs()
    out = shape_comp_pred_outputs(compute_shape_complementarity_fields(coordinate, feats, feats["ref_mask"], **kwargs))
    assert out["shape_comp_token_pred"].shape == (2, 12)
    assert out["shape_comp_token_mask"].dtype == torch.bool and out["shape_comp_token_mask"].all()
    assert (out["shape_comp_global_pred"] > 0).all()
    assert (out["shape_comp_pair_topk_mean_pred"] >= out["shape_comp_pair_mean_pred"]).all()
    # Only cross-chain pairs count: at most half of all pairs.
    assert (out["shape_comp_valid_pair_frac_pred"] <= 0.5).all()


def test_shape_comp_chunking_matches_one_chunk() -> None:
    """Chunked shape complementarity pair accumulation matches unchunked computation."""
    feats, coordinate = _two_chain_complex()
    kwargs = OpenDDEConfig().shape_complementarity_config.field_kwargs()
    whole = compute_shape_complementarity_fields(coordinate, feats, **{**kwargs, "pair_chunk_size": None})
    chunked = compute_shape_complementarity_fields(coordinate, feats, **{**kwargs, "pair_chunk_size": 5})
    for key, value in whole.items():
        torch.testing.assert_close(chunked[key], value, rtol=1e-6, atol=1e-6)


def test_shape_comp_ignores_single_chain() -> None:
    """Single-chain structures produce zero shape complementarity scores and an empty interface mask."""
    feats, coordinate = _two_chain_complex()
    feats["asym_id"] = torch.zeros_like(feats["asym_id"])
    out = compute_shape_complementarity_fields(coordinate, feats)
    assert not out["shape_comp_token_mask"].any()
    assert (out["shape_comp_global"] == 0).all() and (out["shape_comp_pair_topk_mean"] == 0).all()


def test_summary_keys_and_ranking() -> None:
    """``OpenDDEConfidenceSummary`` emits expected keys, boolean ``has_clash``, and descending ranking scores."""
    feats, coordinate = _two_chain_complex()
    summ = OpenDDEConfidenceSummary(OpenDDEConfig().confidence_summary_config)
    n_token, n_atom = 12, coordinate.shape[1]
    gen = torch.Generator().manual_seed(1)
    out = summ(
        torch.randn(n_token, n_token, 96, generator=gen),
        torch.randn(2, n_atom, 50, generator=gen),
        torch.randn(2, n_token, n_token, 64, generator=gen),
        torch.randn(2, n_token, n_token, 64, generator=gen),
        coordinate,
        feats["asym_id"],
        torch.ones(n_token, dtype=torch.long),
        feats["atom_to_token_idx"],
        torch.ones(n_atom, dtype=torch.long),
        num_recycles=10,
    )
    summary = out["summary_confidence"]
    assert list(summary[0]) == [
        "plddt", "gpde", "ptm", "iptm", "chain_gpde", "chain_pair_gpde", "chain_ptm", "chain_iptm",
        "chain_pair_iptm", "chain_pair_iptm_global", "chain_plddt", "chain_pair_plddt", "has_clash",
        "disorder", "ranking_score", "num_recycles",
    ]  # fmt: skip
    assert summary[0]["has_clash"].dtype == torch.bool
    for s in summary:
        expected = 0.8 * s["iptm"] + 0.2 * s["ptm"] + 0.5 * s["disorder"] - 100 * s["has_clash"].float()
        torch.testing.assert_close(s["ranking_score"], expected)
    order = OpenDDEConfidenceSummary.ranking(summary)
    assert float(summary[order[0]]["ranking_score"]) == max(float(s["ranking_score"]) for s in summary)


def test_summary_compact_output() -> None:
    """Compact summaries omit ``num_recycles`` and keep boolean ``has_clash``."""
    feats, coordinate = _two_chain_complex()
    summ = OpenDDEConfidenceSummary(OpenDDEConfig().confidence_summary_config)
    n_token, n_atom = 12, coordinate.shape[1]
    gen = torch.Generator().manual_seed(2)
    asym_id = feats["asym_id"].long()
    atom_to_token_idx = feats["atom_to_token_idx"].long()
    is_polymer = torch.ones(n_atom, dtype=torch.long)
    token_is_ligand = summ.token_is_ligand(asym_id, atom_to_token_idx, is_polymer)
    summary, full = summ.summary_one_sample(
        contact_probs=None,
        plddt_logits=torch.randn(n_atom, 50, generator=gen),
        pae_logits=torch.randn(n_token, n_token, 64, generator=gen),
        pde_logits=None,
        coordinate=coordinate[0],
        asym_id=asym_id,
        has_frame=torch.ones(n_token, dtype=torch.long),
        atom_to_token_idx=atom_to_token_idx,
        is_polymer=is_polymer,
        token_is_ligand=token_is_ligand,
        num_recycles=10,
        return_full_data=True,
        compact_output=True,
    )
    assert set(summary) == {"ptm", "iptm", "has_clash", "ranking_score"}
    assert summary["has_clash"].dtype == torch.bool
    assert full is not None and {"atom_plddt", "token_pair_pae"} <= set(full)


def test_structural_features_maps_residue_masks() -> None:
    """Residue-sized ``token_mask`` and ``pair_mask`` are mapped to structural tokens instead of leaking."""
    from bionemo_ir._torch.layers.position_encoders import RelativePositionEncoder

    stub = OpenDDE.__new__(OpenDDE)
    torch.nn.Module.__init__(stub)
    stub.relative_position_encoding = RelativePositionEncoder(
        token_z=16, r_max=4, s_max=2, fix_sym_check=True, skip_create_weights=True
    )
    parent = torch.tensor([[0, 0, 1, 2, 2]])
    batch = {
        "parent_residue_idx": parent,
        "structural_token_index": torch.arange(5).unsqueeze(0),
        "residue_level_asym_id": torch.tensor([[0, 0, 1]]),
        "residue_level_residue_index": torch.tensor([[1, 2, 1]]),
        "residue_level_entity_id": torch.tensor([[0, 0, 1]]),
        "residue_level_sym_id": torch.tensor([[0, 0, 0]]),
        "token_mask": torch.tensor([[1.0, 1.0, 0.0]]),
        "pair_mask": torch.ones(1, 3, 3),
    }
    feats = stub.structural_features(batch)
    assert "relp" not in feats
    assert feats["token_mask"].shape == (1, 5)
    assert feats["token_mask"].tolist() == [[1.0, 1.0, 1.0, 0.0, 0.0]]
    assert feats["pair_mask"].shape == (1, 5, 5)
    assert feats["pair_mask"][0, 0, 2].item() == 1.0
    assert feats["pair_mask"][0, 0, 3].item() == 0.0

    # Without pair_mask and without residue_level_* aliases (direct caller outside OpenDDE.forward).
    direct_batch = {
        "parent_residue_idx": parent,
        "structural_token_index": torch.arange(5).unsqueeze(0),
        "asym_id": torch.tensor([[0, 0, 1]]),
        "residue_index": torch.tensor([[1, 2, 1]]),
        "entity_id": torch.tensor([[0, 0, 1]]),
        "sym_id": torch.tensor([[0, 0, 0]]),
        "token_mask": torch.tensor([[1.0, 1.0, 0.0]]),
        "relp": torch.zeros(1, 3, 3, 21),
    }
    direct_feats = stub.structural_features(direct_batch)
    assert "relp" not in direct_feats
    assert direct_feats["pair_mask"].shape == (1, 5, 5)
    assert direct_feats["pair_mask"][0, 0, 2].item() == 1.0
    assert direct_feats["pair_mask"][0, 0, 3].item() == 0.0


def test_denoiser_feature_keys_preserves_structural_pair_attn_bias() -> None:
    """``GraphRegion`` input routing retains ``structural_pair_attn_bias`` for uncached OpenDDE diffusion."""
    from bionemo_ir._torch.graph_optimization.region import _select_features
    from bionemo_ir._torch.modules.protenix._common import DENOISER_FEATURE_KEYS

    assert "structural_pair_attn_bias" in DENOISER_FEATURE_KEYS
    bias = torch.randn(1, 4, 4)
    selected = _select_features(
        {"input_feature_dict": {"structural_pair_attn_bias": bias, "unused": torch.zeros(1)}},
        {"input_feature_dict": DENOISER_FEATURE_KEYS},
    )
    assert "structural_pair_attn_bias" in selected["input_feature_dict"]
    torch.testing.assert_close(selected["input_feature_dict"]["structural_pair_attn_bias"], bias)


def test_trim_empty_atom_tail_and_shape_comp_trim_padded_batch() -> None:
    """Padded ``atom_mask`` / ``token_mask`` trim OpenDDE structural atom keys and shape-comp features cleanly."""
    from bionemo_ir.models.protenix.modeling import _trim_empty_atom_tail

    batch = {
        "atom_mask": torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0, 0.0]]),
        "atom_to_token_idx": torch.tensor([[0, 0, 1, 1, 0, 0]]),
        "atom_to_structural_token_idx": torch.tensor([[0, 1, 2, 3, 0, 0]]),
        "atom_to_structural_tokatom_idx": torch.tensor([[0, 0, 0, 0, 0, 0]]),
        "structural_distogram_rep_atom_mask": torch.tensor([[1, 1, 1, 1, 0, 0]]),
        "structural_pae_rep_atom_mask": torch.tensor([[1, 1, 1, 1, 0, 0]]),
        "ref_pos": torch.zeros(1, 6, 3),
    }
    removed = _trim_empty_atom_tail(batch, queries=32, keys=128, atom_keys=OpenDDE._TRIM_ATOM_KEYS)
    assert removed == 2
    for key in (
        "atom_mask",
        "atom_to_token_idx",
        "atom_to_structural_token_idx",
        "atom_to_structural_tokatom_idx",
        "structural_distogram_rep_atom_mask",
        "structural_pae_rep_atom_mask",
    ):
        assert batch[key].shape == (1, 4)

    feats, coord = _two_chain_complex()
    n_tok = feats["token_index"].shape[0]
    n_atom = coord.shape[1]
    padded = {
        "token_index": torch.cat([feats["token_index"], torch.zeros(2, dtype=torch.long)]),
        "asym_id": torch.cat([feats["asym_id"], torch.zeros(2, dtype=torch.long)]),
        "token_mask": torch.cat([torch.ones(n_tok), torch.zeros(2)]),
        "atom_to_token_idx": torch.cat([feats["atom_to_token_idx"], torch.zeros(3, dtype=torch.long)]),
        "distogram_rep_atom_mask": torch.cat([feats["distogram_rep_atom_mask"], torch.zeros(3, dtype=torch.long)]),
        "is_protein": torch.cat([feats["is_protein"], torch.zeros(3, dtype=torch.long)]),
        "is_ligand": torch.cat([feats["is_ligand"], torch.zeros(3, dtype=torch.long)]),
        "is_dna": torch.cat([feats["is_dna"], torch.zeros(3, dtype=torch.long)]),
        "is_rna": torch.cat([feats["is_rna"], torch.zeros(3, dtype=torch.long)]),
        "ref_mask": torch.ones(n_atom + 3, dtype=torch.long),
        "atom_mask": torch.cat([torch.ones(n_atom), torch.zeros(3)]),
    }
    trimmed = OpenDDE._trim_shape_comp_feats(padded)
    assert trimmed["token_index"].shape == (n_tok,)
    assert trimmed["atom_to_token_idx"].shape == (n_atom,)
    stub = OpenDDE.__new__(OpenDDE)
    torch.nn.Module.__init__(stub)
    stub.config = OpenDDEConfig()
    out = stub.shape_complementarity(trimmed, coord)
    assert out["shape_comp_global_pred"].shape == (coord.shape[0],)

    # atom_mask trailing zeros without token_mask (matching _trim_empty_atom_tail).
    atom_only = {k: v for k, v in padded.items() if k != "token_mask"}
    atom_only["token_index"] = feats["token_index"]
    atom_only["asym_id"] = feats["asym_id"]
    trimmed_atom_only = OpenDDE._trim_shape_comp_feats(atom_only)
    assert trimmed_atom_only["atom_to_token_idx"].shape == (n_atom,)
    assert trimmed_atom_only["atom_mask"].shape == (n_atom,)
    out_atom_only = stub.shape_complementarity(trimmed_atom_only, coord)
    assert out_atom_only["shape_comp_global_pred"].shape == (coord.shape[0],)
    # Explicit num_atoms alignment matches coordinate.shape[-2] even if atom_mask has internal zeros.
    trimmed_by_coord = OpenDDE._trim_shape_comp_feats(atom_only, num_atoms=coord.shape[-2])
    assert trimmed_by_coord["atom_to_token_idx"].shape == (n_atom,)


def test_attention_pair_bias_rejects_extra_bias_without_z() -> None:
    """``AttentionPairBias._prep_mask_bias`` rejects ``extra_bias`` when ``z`` is ``None``."""
    from bionemo_ir._torch.layers.attention import AttentionPairBias

    stub = AttentionPairBias.__new__(AttentionPairBias)
    torch.nn.Module.__init__(stub)
    stub.attn_backend = "PyTorch"
    stub.inf = 1e9
    with pytest.raises(ValueError, match="extra_bias requires a pair representation z"):
        stub._prep_mask_bias(
            s=torch.zeros(1, 4, 8),
            z=None,
            mask=torch.ones(1, 4),
            mask_bias=None,
            extra_bias=torch.zeros(1, 4, 4),
        )


def test_load_opendde_state_dict_mixed_prefix_and_invalid_type(tmp_path: Path) -> None:
    """``load_opendde_state_dict`` strips ``module.`` per key and rejects non-mapping checkpoints.

    Args:
        tmp_path: Pytest temporary directory for synthetic checkpoint files.
    """
    from bionemo_ir.models.opendde.convert import load_opendde_state_dict

    mixed = tmp_path / "mixed.pt"
    torch.save({"model": {"plain": torch.tensor([1.0]), "module.prefixed": torch.tensor([2.0])}}, mixed)
    loaded = load_opendde_state_dict(str(mixed))
    assert set(loaded) == {"plain", "prefixed"}

    colliding = tmp_path / "colliding.pt"
    torch.save({"model": {"x": torch.tensor([1.0]), "module.x": torch.tensor([2.0])}}, colliding)
    with pytest.raises(ValueError, match="Duplicate OpenDDE checkpoint key 'x'"):
        load_opendde_state_dict(str(colliding))

    bad = tmp_path / "bad.pt"
    torch.save([1, 2, 3], bad)
    with pytest.raises(ValueError, match="Expected a mapping state dict"):
        load_opendde_state_dict(str(bad))


def test_opendde_factory_registration_and_metadata(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """OpenDDE is registered in ``ModelRegistry``, uses Protenix vocabulary, and resolves fallback metadata.

    Args:
        monkeypatch: Pytest fixture used to override metadata environment variables.
        tmp_path: Pytest temporary directory for placeholder CCD conformer pickles.
    """
    assert ModelRegistry.get_factory(SupMat.OpenDDE) is OpenDDEFactory
    assert ModelRegistry.get_model_class(SupMat.OpenDDE) is OpenDDE
    assert OpenDDEFactory.vocabulary_family == SupMat.ProtenixV2
    assert get_all_residue_types(SupMat.OpenDDE) == get_all_residue_types(SupMat.ProtenixV2)
    assert OpenDDEConfig().edm_sampling_config.frame_reuse_period == "auto"

    runtime_args = OpenDDEFactory.get_default_runtime_args()
    OpenDDEFactory.validate_runtime_args(runtime_args)
    assert runtime_args["recycling_steps"] == 9
    assert runtime_args["consume_input_features"] is True

    assert SupMat.OpenDDE in HF_MODEL_METADATA
    protenix_pickle = tmp_path / "protenix.pkl"
    opendde_pickle = tmp_path / "opendde.pkl"
    protenix_pickle.write_bytes(b"p")
    opendde_pickle.write_bytes(b"o")
    monkeypatch.delenv("BIOIR_OPENDDE_CCD_MOLS_PATH", raising=False)
    monkeypatch.setenv("BIOIR_PROTENIX_CCD_MOLS_PATH", str(protenix_pickle))
    assert load_metadata(SupMat.OpenDDE)["ccd_mols_path"] == str(protenix_pickle)
    monkeypatch.setenv("BIOIR_OPENDDE_CCD_MOLS_PATH", str(opendde_pickle))
    assert load_metadata(SupMat.OpenDDE)["ccd_mols_path"] == str(opendde_pickle)


def test_opendde_local_hub_loads_wrapped_and_bare_checkpoints(tmp_path: Path) -> None:
    """Staged OpenDDE checkpoints under the local hub accept both wrapped and bare state dicts.

    Args:
        tmp_path: Pytest temporary directory for staged checkpoint files.
    """
    from bionemo_ir.hubs.local import load_local_weights

    weight = torch.tensor([1.0, 2.0])
    wrapped = tmp_path / "wrapped.pt"
    bare = tmp_path / "bare.pt"
    torch.save({"model": {"module.w": weight}}, wrapped)
    torch.save({"module.w": weight}, bare)

    for ckpt in (wrapped, bare):
        loaded = load_local_weights(SupMat.OpenDDE, cache_path=ckpt)
        assert list(loaded) == ["w"]
        torch.testing.assert_close(loaded["w"], weight)


def test_diffusion_transformer_rejects_prepared_biases_with_extra_bias() -> None:
    """Global ``DiffusionTransformer.forward`` rejects passing both ``prepared_pair_biases`` and ``extra_bias``."""
    from bionemo_ir._torch.layers.transformers.diffusion_transformer import ProtenixDiffusionTransformer

    stub = ProtenixDiffusionTransformer.__new__(ProtenixDiffusionTransformer)
    torch.nn.Module.__init__(stub)
    stub.pairwise_attention_backend = "PyTorch"
    a = torch.zeros(1, 1, 4, 8)
    s = torch.zeros(1, 1, 4, 8)
    z = torch.zeros(1, 4, 4, 8)
    mask = torch.ones(1, 4)
    prepared = [torch.zeros(1, 2, 4, 4)]
    extra = torch.zeros(1, 4, 4)
    with pytest.raises(ValueError, match="extra_bias cannot be combined with prepared_pair_biases"):
        stub.forward(a, s, z, mask, prepared_pair_biases=prepared, extra_bias=extra)


def test_ranking_places_nan_scores_after_finite_scores() -> None:
    """``OpenDDEConfidenceSummary.ranking`` sorts finite scores descending and places NaN scores last."""
    summaries = [
        {"ranking_score": torch.tensor(float("nan"))},
        {"ranking_score": torch.tensor(-1.5)},
        {"ranking_score": torch.tensor(0.8)},
        {"ranking_score": torch.tensor(float("nan"))},
        {"ranking_score": torch.tensor(0.2)},
    ]
    assert OpenDDEConfidenceSummary.ranking(summaries) == [2, 4, 1, 0, 3]


def test_opendde_sample_diffusion_consumes_input_features(monkeypatch: pytest.MonkeyPatch) -> None:
    """``OpenDDE.sample_diffusion`` drops residue ``relp`` and consumed atom keys when consuming input features.

    Args:
        monkeypatch: Pytest fixture used to stub ``Protenix.sample_diffusion``.
    """
    from bionemo_ir._torch.modules.protenix._common import DIFFUSION_CONSUMED_FEATURES
    from bionemo_ir.models.protenix.modeling import Protenix

    stub = OpenDDE.__new__(OpenDDE)
    torch.nn.Module.__init__(stub)
    saw_relp_during_expand: list[bool] = []

    def fake_expand(
        batch: dict[str, torch.Tensor],
        s_inputs: torch.Tensor,
        s_trunk: torch.Tensor,
        z_trunk: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        saw_relp_during_expand.append("relp" in batch)
        return {**batch, "relp": torch.zeros(1)}, s_inputs, s_trunk, z_trunk

    class _FakeCond:
        def compress_z_trunk(self, z: torch.Tensor) -> torch.Tensor:
            return z

    class _FakeModule:
        diffusion_conditioning = _FakeCond()

    class _FakeSampler:
        diffusion_module = _FakeModule()

    stub.expand_to_structural_tokens = fake_expand
    stub.diffusion_sampler = _FakeSampler()
    captured: dict[str, object] = {}

    def fake_super_sample(
        self: Protenix,
        features: dict[str, torch.Tensor],
        s_inputs: torch.Tensor,
        s_trunk: torch.Tensor,
        z_trunk: torch.Tensor,
        **kwargs: object,
    ) -> torch.Tensor:
        captured["consume"] = kwargs["consume_input_features"]
        captured["features"] = features
        return torch.zeros(1, 1, 3)

    monkeypatch.setattr(Protenix, "sample_diffusion", fake_super_sample)
    batch = {k: torch.zeros(1) for k in DIFFUSION_CONSUMED_FEATURES}
    batch["asym_id"] = torch.zeros(1, 2, dtype=torch.long)
    stub.sample_diffusion(batch, torch.zeros(1), torch.zeros(1), torch.zeros(1), consume_input_features=True)
    assert saw_relp_during_expand == [False]
    assert captured["consume"] is True
    for k in DIFFUSION_CONSUMED_FEATURES:
        assert k not in batch
    assert "asym_id" in batch


def test_refiner_chunk_rows_tiers_and_budget() -> None:
    """``_refiner_chunk_rows`` follows v2.0.0 OSS tiers and the ``450_000_000 // N^2`` power-of-two cap above 2560."""
    from bionemo_ir.models.opendde.modeling import _REFINER_CHUNK_MIN, _refiner_chunk_rows

    assert _REFINER_CHUNK_MIN == 663
    assert _refiner_chunk_rows(663) == 512
    assert _refiner_chunk_rows(948) == 512
    assert _refiner_chunk_rows(949) == 256
    assert _refiner_chunk_rows(1341) == 256
    assert _refiner_chunk_rows(1342) == 128
    assert _refiner_chunk_rows(1896) == 128
    assert _refiner_chunk_rows(1897) == 64
    assert _refiner_chunk_rows(2560) == 64
    assert _refiner_chunk_rows(2561) == 32
    assert _refiner_chunk_rows(3750) == 32
    assert _refiner_chunk_rows(4000) == 16
    assert _refiner_chunk_rows(6000) == 8
    assert _refiner_chunk_rows(30000) == 1


def test_opendde_v2_config_widths_and_diffusion_subconfigs() -> None:
    """``OpenDDEConfig`` configures v2.0.0 widths (512 trunk/refiner, 256 diffusion pair, 5-ch distance constraint)."""
    from bionemo_ir._torch.memory.budget import DEFAULT_MODEL_MEMORY_PROFILES

    cfg = OpenDDEConfig()
    assert cfg.c_s == 512
    assert cfg.c_z == 512
    assert cfg.relative_position_encoding_config.c_z == 512
    assert cfg.trunk_config.c_s == 512
    assert cfg.trunk_config.c_z == 512
    assert cfg.trunk_config.template_embedder_config.c_z == 512
    assert cfg.trunk_config.msa_module_config.c_z == 512
    assert cfg.trunk_config.pairformer_config.token_s == 512
    assert cfg.trunk_config.pairformer_config.token_z == 512
    assert cfg.structural_refiner_config.token_s == 512
    assert cfg.structural_refiner_config.token_z == 512
    assert cfg.distogram_head_config.c_z == 512
    assert cfg.confidence_head_config.c_s == 512
    assert cfg.confidence_head_config.c_z == 512
    assert cfg.confidence_head_config.pairformer_config.token_s == 512
    assert cfg.confidence_head_config.pairformer_config.token_z == 512

    # Critical diffusion sub-config widths (c_s=512, c_z=256, c_z_trunk=512).
    diff = cfg.diffusion_module_config
    assert diff.c_s == 512
    assert diff.c_z == 256
    assert diff.diffusion_conditioning_config.c_s == 512
    assert diff.diffusion_conditioning_config.c_z == 256
    assert diff.diffusion_conditioning_config.c_z_trunk == 512
    assert diff.diffusion_conditioning_config.relpe_config.c_z == 256
    assert diff.atom_encoder_config.c_s == 512
    assert diff.atom_encoder_config.c_z == 256
    assert diff.token_transformer_config.dim_single_cond == 512
    assert diff.token_transformer_config.dim_pairwise == 256

    # Distance-constraint embedder config.
    ce = cfg.constraint_embedder_config
    assert ce is not None
    assert ce.c_constraint_z == 512
    assert ce.distance_enable is True
    assert ce.distance_c_z_input == 5

    # CUDA-graph token caps: c_z=512 trunk/conf stay capped at 512; c_z=256 diffusion inherits diffusion_graph_max_tokens().
    from bionemo_ir._torch.graph_optimization.graph_policy import diffusion_graph_max_tokens

    assert cfg.trunk_config.graph_optimization_config.input_routing_config.input_acceptance_dims[0].dim_len_max == 512
    assert (
        cfg.confidence_head_config.graph_optimization_config.input_routing_config.input_acceptance_dims[0].dim_len_max
        == 512
    )
    assert (
        diff.graph_optimization_config.input_routing_config.input_acceptance_dims[0].dim_len_max
        == diffusion_graph_max_tokens()
    )

    # Memory profile registered and calibrated for OpenDDE v2.
    assert "opendde" in DEFAULT_MODEL_MEMORY_PROFILES
    assert DEFAULT_MODEL_MEMORY_PROFILES["opendde"].weights_gb >= 2.0
    assert DEFAULT_MODEL_MEMORY_PROFILES["opendde"].pair_n2_gb >= 30.0


def test_distance_constraint_builder_and_validator() -> None:
    """``build_distance_constraint_tensor`` and ``validate_distance_constraint_tensor`` enforce the 5-ch contract."""
    from bionemo_ir._torch.modules.opendde import (
        MAX_DISTANCE_ANGSTROM,
        N_DISTANCE_CONSTRAINT_CHANNELS,
        ConstraintInputError,
        build_distance_constraint_tensor,
        validate_distance_constraint_tensor,
    )

    tensor = build_distance_constraint_tensor(
        5,
        pair_constraints=[([0, 1], [3], 4.0, 16.0)],
        site_constraints=[([2], [3, 4], 8.0)],
    )
    assert tensor.shape == (5, 5, N_DISTANCE_CONSTRAINT_CHANNELS)
    assert tensor.dtype == torch.float32
    # Symmetric pair channels (0, 1, 2).
    for i in (0, 1):
        assert tensor[i, 3, 0].item() == 1.0
        assert tensor[3, i, 0].item() == 1.0
        assert tensor[i, 3, 1].item() == pytest.approx(4.0 / MAX_DISTANCE_ANGSTROM)
        assert tensor[3, i, 1].item() == pytest.approx(4.0 / MAX_DISTANCE_ANGSTROM)
        assert tensor[i, 3, 2].item() == pytest.approx(16.0 / MAX_DISTANCE_ANGSTROM)
        assert tensor[3, i, 2].item() == pytest.approx(16.0 / MAX_DISTANCE_ANGSTROM)
    # Directed site channels (3, 4): [source=2, site={3, 4}] only, NOT transposed.
    for j in (3, 4):
        assert tensor[2, j, 3].item() == 1.0
        assert tensor[2, j, 4].item() == pytest.approx(8.0 / MAX_DISTANCE_ANGSTROM)
        assert tensor[j, 2, 3].item() == 0.0
    validate_distance_constraint_tensor(tensor)

    # Validation error cases.
    with pytest.raises(ValueError, match="must have shape"):
        validate_distance_constraint_tensor(torch.zeros(5, 5))
    with pytest.raises(ValueError, match="must have shape"):
        validate_distance_constraint_tensor(torch.zeros(3, 4, 5))
    with pytest.raises(ValueError, match="must have shape"):
        validate_distance_constraint_tensor(torch.zeros(3, 3, 4))
    with pytest.raises(TypeError, match="floating dtype"):
        validate_distance_constraint_tensor(torch.zeros(3, 3, 5, dtype=torch.int64))

    bad_nan = tensor.clone()
    bad_nan[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        validate_distance_constraint_tensor(bad_nan)

    bad_range = tensor.clone()
    bad_range[0, 3, 2] = 1.5
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        validate_distance_constraint_tensor(bad_range)

    bad_flag = tensor.clone()
    bad_flag[0, 3, 0] = 0.5
    with pytest.raises(ValueError, match="binary"):
        validate_distance_constraint_tensor(bad_flag)

    bad_inactive = torch.zeros(3, 3, 5)
    bad_inactive[0, 1, 1] = 0.2
    with pytest.raises(ValueError, match="must be zero without pair_present"):
        validate_distance_constraint_tensor(bad_inactive)

    bad_asym = tensor.clone()
    bad_asym[3, 0, 0] = 0.0
    bad_asym[3, 0, 1] = 0.0
    bad_asym[3, 0, 2] = 0.0
    with pytest.raises(ValueError, match="symmetric"):
        validate_distance_constraint_tensor(bad_asym)

    bad_site_zero = torch.zeros(3, 3, 5)
    bad_site_zero[0, 1, 3] = 1.0
    bad_site_zero[0, 1, 4] = 0.0
    with pytest.raises(ValueError, match="must be positive"):
        validate_distance_constraint_tensor(bad_site_zero)

    # Builder error cases.
    with pytest.raises(ConstraintInputError, match="at least one token"):
        build_distance_constraint_tensor(4, pair_constraints=[([], [1], 0.0, 8.0)])
    with pytest.raises(ConstraintInputError, match="outside"):
        build_distance_constraint_tensor(4, pair_constraints=[([4], [1], 0.0, 8.0)])
    with pytest.raises(ConstraintInputError, match="must lie within"):
        build_distance_constraint_tensor(4, pair_constraints=[([0], [1], 0.0, 40.0)])
    with pytest.raises(ConstraintInputError, match="less than or equal to maxDistance"):
        build_distance_constraint_tensor(4, pair_constraints=[([0], [1], 10.0, 5.0)])
    with pytest.raises(ConstraintInputError, match="must lie within"):
        build_distance_constraint_tensor(4, site_constraints=[([0], [1], 0.0)])


def test_constraint_embedder_distance_and_convert_and_init_pair_state() -> None:
    """``ProtenixConstraintEmbedder``, ``convert_constraint_embedder_torch``, and ``_init_pair_state`` support distance."""
    from bionemo_ir._torch.modules.opendde import build_distance_constraint_tensor
    from bionemo_ir._torch.modules.protenix.embedders import ProtenixConstraintEmbedder
    from bionemo_ir.models.protenix.config import ConstraintEmbedderConfig
    from bionemo_ir.models.protenix.convert import convert_constraint_embedder_torch
    from bionemo_ir.models.protenix.modeling import Protenix

    cfg = ConstraintEmbedderConfig(
        c_constraint_z=8,
        distance_enable=True,
        distance_c_z_input=5,
        skip_create_weights=True,
    )
    embedder = ProtenixConstraintEmbedder(cfg)
    assert embedder(None) is None
    with pytest.raises(KeyError, match="distance"):
        embedder({})

    # Weight conversion maps distance_z_embedder.weight cleanly.
    weight = torch.arange(40, dtype=torch.float32).reshape(8, 5)
    src = {"constraint_embedder.distance_z_embedder.weight": weight}
    converted = convert_constraint_embedder_torch(cfg, src)
    assert list(converted) == ["distance_z_embedder.weight"]
    torch.testing.assert_close(converted["distance_z_embedder.weight"], weight)
    embedder.distance_z_embedder.weight = torch.nn.Parameter(
        converted["distance_z_embedder.weight"].clone(), requires_grad=False
    )
    embedder.distance_z_embedder.register_parameter("bias", None)

    dc = build_distance_constraint_tensor(4, pair_constraints=[([0], [2], 2.0, 10.0)])
    out = embedder({"distance": dc})
    assert out is not None and out.shape == (4, 4, 8)
    expected = torch.nn.functional.linear(dc, weight)
    torch.testing.assert_close(out, expected)

    # Disabled distance_enable leaves no distance_z_embedder.
    cfg_off = ConstraintEmbedderConfig(c_constraint_z=8, distance_enable=False, skip_create_weights=True)
    embedder_off = ProtenixConstraintEmbedder(cfg_off)
    assert not hasattr(embedder_off, "distance_z_embedder")
    assert convert_constraint_embedder_torch(cfg_off, {}) == {}

    # Protenix._init_pair_state handles both flat batch["distance_constraint"] and nested constraint_feature.
    stub = Protenix.__new__(Protenix)
    torch.nn.Module.__init__(stub)
    stub.linear_no_bias_sinit = torch.nn.Linear(4, 4, bias=False)
    stub.linear_no_bias_zinit1 = torch.nn.Linear(4, 8, bias=False)
    stub.linear_no_bias_zinit2 = torch.nn.Linear(4, 8, bias=False)
    stub.linear_no_bias_token_bond = torch.nn.Linear(1, 8, bias=False)
    stub.linear_no_bias_z_cycle = torch.nn.Linear(8, 8, bias=False)
    stub.layernorm_z_cycle = torch.nn.LayerNorm(8)
    stub.constraint_embedder = embedder

    class _ZeroRPE(torch.nn.Module):
        def forward(self, **_kwargs: object) -> torch.Tensor:
            return torch.zeros(1, 4, 4, 8)

    from types import SimpleNamespace

    stub.relative_position_encoding = _ZeroRPE()
    stub.trunk = SimpleNamespace(pair_state_dtype=torch.float32)
    stub.dtype = torch.float32
    stub.config = OpenDDEConfig()
    s_inputs = torch.zeros(1, 4, 4)
    base_batch = {
        "token_bonds": torch.zeros(1, 4, 4),
        "asym_id": torch.zeros(1, 4, dtype=torch.long),
        "residue_index": torch.arange(4).unsqueeze(0),
        "entity_id": torch.zeros(1, 4, dtype=torch.long),
        "token_index": torch.arange(4).unsqueeze(0),
        "sym_id": torch.zeros(1, 4, dtype=torch.long),
    }

    dropped_flat: list[str] = []
    flat_batch = {**base_batch, "distance_constraint": dc.unsqueeze(0)}
    _, z_flat = stub._init_pair_state(s_inputs, flat_batch, lambda *names: dropped_flat.extend(names))
    assert "distance_constraint" in dropped_flat

    nested_batch = {**base_batch, "constraint_feature": {"distance": dc.unsqueeze(0)}}
    _, z_nested = stub._init_pair_state(s_inputs, nested_batch, lambda *_names: None)
    torch.testing.assert_close(z_flat, z_nested)

    _, z_none = stub._init_pair_state(s_inputs, dict(base_batch), lambda *_names: None)
    torch.testing.assert_close(z_flat - z_none, expected.unsqueeze(0))


def test_load_opendde_state_dict_format_v2_and_bf16_distance_bins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``load_opendde_state_dict`` supports format_version=2 ema/raw; ``OpenDDE.load_weights`` validates bf16 bins.

    Args:
        tmp_path: Pytest temporary directory for synthetic format-v2 checkpoint files.
        monkeypatch: Pytest fixture used to stub unrelated weight-loading steps.
    """
    from types import SimpleNamespace

    from bionemo_ir.models.opendde import modeling as opendde_modeling
    from bionemo_ir.models.opendde.convert import load_opendde_state_dict
    from bionemo_ir.models.protenix.modeling import Protenix

    root = tmp_path
    v2 = root / "v2.pt"
    torch.save(
        {
            "format_version": 2,
            "ema_model": {"module.w": torch.tensor([10.0])},
            "model": {"module.w": torch.tensor([20.0])},
        },
        v2,
    )
    torch.testing.assert_close(load_opendde_state_dict(str(v2))["w"], torch.tensor([10.0]))
    torch.testing.assert_close(load_opendde_state_dict(str(v2), weights="raw")["w"], torch.tensor([20.0]))

    bad_ver = root / "bad_ver.pt"
    torch.save({"format_version": 99, "ema_model": {}}, bad_ver)
    with pytest.raises(ValueError, match="Unsupported OpenDDE checkpoint format_version"):
        load_opendde_state_dict(str(bad_ver))

    missing_ema = root / "missing_ema.pt"
    torch.save({"format_version": 2, "model": {"w": torch.tensor([1.0])}}, missing_ema)
    with pytest.raises(ValueError, match="ema_model"):
        load_opendde_state_dict(str(missing_ema))

    with pytest.raises(ValueError, match="weights must be one of"):
        load_opendde_state_dict(str(v2), weights="other")  # type: ignore[arg-type]

    # Exercise OpenDDE.load_weights distance-bin validation directly (1e6 rounds in bf16 to 999424.0).
    stub = OpenDDE.__new__(OpenDDE)
    torch.nn.Module.__init__(stub)
    stub.model_name = "opendde"
    stub.config = SimpleNamespace(
        structural_refiner_config=SimpleNamespace(),
        confidence_head_config=SimpleNamespace(distance_bin_start=3.25, distance_bin_end=50.75, distance_bin_step=1.25),
    )
    stub.structural_token_expander = SimpleNamespace(
        dtype=torch.bfloat16, load_state_dict=lambda _sd, strict=True: None
    )
    stub.structural_token_refiner = SimpleNamespace(load_state_dict=lambda _sd, strict=True: None)
    monkeypatch.setattr(Protenix, "load_weights", lambda _self, _weights: None)
    monkeypatch.setattr(opendde_modeling, "convert_structural_token_expander_torch", lambda _w, dtype=None: {})
    monkeypatch.setattr(opendde_modeling, "convert_pairformer_stack_torch", lambda _cfg, _w, prefix="": {})

    expected_lower = torch.arange(3.25, 50.75, 1.25)
    expected_upper = torch.cat([expected_lower[1:], expected_lower.new_tensor([1e6])])
    bf16_lower = expected_lower.to(torch.bfloat16)
    bf16_upper = expected_upper.to(torch.bfloat16)
    assert float(bf16_upper[-1]) != 1e6

    stub.load_weights({"confidence_head.lower_bins": bf16_lower, "confidence_head.upper_bins": bf16_upper})

    bad_upper = bf16_upper.clone()
    bad_upper[0] = bad_upper[0] + 1.0
    with pytest.raises(ValueError, match=r"confidence_head\.upper_bins"):
        stub.load_weights({"confidence_head.lower_bins": bf16_lower, "confidence_head.upper_bins": bad_upper})

    bad_lower = bf16_lower.clone()
    bad_lower[-1] = bad_lower[-1] - 1.0
    with pytest.raises(ValueError, match=r"confidence_head\.lower_bins"):
        stub.load_weights({"confidence_head.lower_bins": bad_lower, "confidence_head.upper_bins": bf16_upper})


def test_opendde_skips_dense_relp() -> None:
    """``OpenDDE._ensure_relp`` skips materializing dense ``relp`` and keeps 1D index tensors intact."""
    stub = OpenDDE.__new__(OpenDDE)
    torch.nn.Module.__init__(stub)
    dropped: list[str] = []
    batch = {
        "asym_id": torch.tensor([[0, 0, 1, 1]]),
        "residue_index": torch.tensor([[1, 2, 1, 2]]),
        "entity_id": torch.tensor([[0, 0, 1, 1]]),
        "token_index": torch.tensor([[0, 1, 2, 3]]),
        "sym_id": torch.tensor([[0, 0, 0, 0]]),
    }
    stub._ensure_relp(batch, lambda *names: dropped.extend(names))
    assert "relp" not in batch
    assert dropped == []
    assert set(batch) == {"asym_id", "residue_index", "entity_id", "token_index", "sym_id"}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Linear allocates weights on CUDA")
def test_prepare_pair_and_relpos_match_dense_relp() -> None:
    """``prepare_pair`` and non-power-of-two ``RelativePositionEncoder`` match dense ``relp`` from 1D indices."""
    from bionemo_ir._torch.layers.position_encoders import RelativePositionEncoder
    from bionemo_ir._torch.modules.protenix.diffusion import ProtenixDiffusionConditioning
    from bionemo_ir.models.protenix.config import DiffusionConditioningConfig, RelativePositionEncodingConfig

    device = torch.device("cuda")
    batch = {
        "asym_id": torch.tensor([[0, 0, 1, 1]], device=device),
        "residue_index": torch.tensor([[1, 2, 1, 2]], device=device),
        "entity_id": torch.tensor([[0, 0, 1, 1]], device=device),
        "token_index": torch.tensor([[0, 1, 2, 3]], device=device),
        "sym_id": torch.tensor([[0, 0, 0, 0]], device=device),
    }

    torch.manual_seed(0)
    cfg = DiffusionConditioningConfig(
        c_s=16,
        c_s_inputs=16,
        c_z=16,
        c_z_trunk=24,
        c_noise_embedding=16,
        z_pair_dtype="float32",
        relpe_config=RelativePositionEncodingConfig(c_z=16, r_max=4, s_max=2, fix_sym_check=True),
    )
    cond = ProtenixDiffusionConditioning(cfg).to(device).eval()
    z_trunk = torch.randn(1, 4, 4, 24, device=device)
    dense_relp = cond.relpe.generate_relp(**batch)
    with torch.no_grad():
        expected = cond.prepare_pair(dense_relp, z_trunk)
        actual = cond.prepare_pair(None, z_trunk, relp_features=batch)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    # Non-power-of-two output width (like OpenDDE trunk c_z=384) must not enter fused_relpos_embed.
    rpe_non_pow2 = RelativePositionEncoder(token_z=24, r_max=4, s_max=2, fix_sym_check=True).to(device).eval()
    with torch.no_grad():
        expected_non_pow2 = rpe_non_pow2(relp=rpe_non_pow2.generate_relp(**batch))
        actual_non_pow2 = rpe_non_pow2(**batch)
    torch.testing.assert_close(actual_non_pow2, expected_non_pow2, atol=1e-5, rtol=1e-5)


def test_opendde_optimization_parity_config() -> None:
    """OpenDDE matches Protenix-v2/OF3 on diffusion graph scaling and EDM frame reuse while capping c_z=512 regions."""
    from bionemo_ir.models.protenix.config import DiffusionModuleConfig

    cfg = OpenDDEConfig()
    assert cfg.trunk_config.graph_optimization_config.input_routing_config.input_acceptance_dims[0].dim_len_max == 512
    assert (
        cfg.confidence_head_config.graph_optimization_config.input_routing_config.input_acceptance_dims[0].dim_len_max
        == 512
    )
    assert (
        cfg.diffusion_module_config.graph_optimization_config.input_routing_config.input_acceptance_dims[0].dim_len_max
        == DiffusionModuleConfig().graph_optimization_config.input_routing_config.input_acceptance_dims[0].dim_len_max
    )
    assert cfg.edm_sampling_config.frame_reuse_period == "auto"
    assert cfg.structural_refiner_config.enable_token_pad is True


def test_opendde_refiner_token_padding() -> None:
    """``expand_to_structural_tokens`` pads structural tokens to a multiple of 8 around ``structural_token_refiner``."""
    from types import SimpleNamespace

    stub = OpenDDE.__new__(OpenDDE)
    torch.nn.Module.__init__(stub)
    stub.config = SimpleNamespace(
        structural_refiner_config=SimpleNamespace(enable_token_pad=True, torch_dtype=torch.float32)
    )

    n_res, n_struct, c_s, c_z = 3, 5, 8, 8
    seen: dict[str, object] = {}

    def _fake_expander(_inputs, s_inputs, s, z, z_dtype=None):
        return (
            s_inputs.new_ones((1, n_struct, c_s)),
            torch.arange(n_struct * c_s, dtype=s.dtype).reshape(1, n_struct, c_s),
            torch.arange(n_struct * n_struct * c_z, dtype=z_dtype or z.dtype).reshape(1, n_struct, n_struct, c_z),
            torch.ones((1, n_struct, n_struct), dtype=s.dtype),
        )

    def _fake_refiner(s, z, token_mask, pair_mask, extra_attn_bias=None, inplace_safe=False):
        seen["s_shape"] = tuple(s.shape)
        seen["z_shape"] = tuple(z.shape)
        seen["mask_shape"] = tuple(token_mask.shape)
        seen["pair_mask_shape"] = tuple(pair_mask.shape)
        seen["bias_shape"] = tuple(extra_attn_bias.shape)
        # Padded slots must have zero mask so padded tokens cannot leak into real positions.
        assert torch.all(token_mask[:, n_struct:] == 0)
        assert torch.all(pair_mask[:, n_struct:, :] == 0)
        assert torch.all(pair_mask[:, :, n_struct:] == 0)
        return s + 1.0, z + 2.0

    def _fake_chunking(num_tokens: int) -> None:
        seen["chunk_tokens"] = num_tokens

    stub.structural_token_expander = _fake_expander
    stub.structural_token_refiner = _fake_refiner
    stub._set_refiner_chunking = _fake_chunking

    batch = {
        "asym_id": torch.zeros((1, n_res), dtype=torch.long),
        "residue_index": torch.arange(n_res, dtype=torch.long).unsqueeze(0),
        "entity_id": torch.zeros((1, n_res), dtype=torch.long),
        "sym_id": torch.zeros((1, n_res), dtype=torch.long),
        "parent_residue_idx": torch.tensor([[0, 0, 1, 2, 2]]),
        "structural_token_index": torch.arange(n_struct, dtype=torch.long).unsqueeze(0),
        "token_mask": torch.ones((1, n_res)),
    }
    s_in = torch.zeros((1, n_res, c_s))
    s = torch.zeros((1, n_res, c_s))
    z = torch.zeros((1, n_res, n_res, c_z))

    features, s_inputs_out, s_out, z_out = stub.expand_to_structural_tokens(batch, s_in, s, z)
    assert seen["s_shape"] == (1, 8, c_s)
    assert seen["z_shape"] == (1, 8, 8, c_z)
    assert seen["mask_shape"] == (1, 8)
    assert seen["pair_mask_shape"] == (1, 8, 8)
    assert seen["bias_shape"] == (1, 8, 8)
    assert seen["chunk_tokens"] == 8
    assert tuple(s_inputs_out.shape) == (1, n_struct, c_s)
    assert tuple(s_out.shape) == (1, n_struct, c_s)
    assert tuple(z_out.shape) == (1, n_struct, n_struct, c_z)
    # Diffusion consumes the unpadded structural pair attention bias.
    assert tuple(features["structural_pair_attn_bias"].shape) == (1, n_struct, n_struct)


def test_opendde_refiner_prunes_and_restores_zero_update_nodes(monkeypatch: pytest.MonkeyPatch) -> None:
    """``OpenDDE.load_weights`` prunes dead nodes in ``structural_token_refiner`` and restores them on reload."""
    from types import SimpleNamespace

    import bionemo_ir.models.opendde.modeling as opendde_modeling
    from bionemo_ir.models.protenix.modeling import Protenix, _restore, _ZeroUpdate

    class _DummyAttn(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(1))

    class _DummyLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.no_update_s = False
            self.attention = _DummyAttn()
            self.transition_s = torch.nn.Identity()
            self.tri_mul_out = torch.nn.Identity()
            self.tri_mul_in = torch.nn.Identity()
            self.tri_attn_start = torch.nn.Identity()
            self.tri_attn_end = torch.nn.Identity()
            self.transition_z = torch.nn.Identity()

    class _DummyRefiner(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = torch.nn.ModuleList([_DummyLayer(), _DummyLayer()])

    stub = OpenDDE.__new__(OpenDDE)
    torch.nn.Module.__init__(stub)
    stub.model_name = "opendde"
    stub.config = SimpleNamespace(
        skip_zero_update_nodes=True,
        structural_refiner_config=SimpleNamespace(),
        confidence_head_config=SimpleNamespace(distance_bin_start=3.25, distance_bin_end=50.75, distance_bin_step=1.25),
    )
    stub.structural_token_expander = SimpleNamespace(
        dtype=torch.bfloat16, load_state_dict=lambda _sd, strict=True: None
    )
    stub.structural_token_refiner = _DummyRefiner()
    orig_attn = stub.structural_token_refiner.layers[1].attention

    def _fake_super_load(self_obj, _weights):
        _restore(getattr(self_obj, "_truncated_nodes", []))
        self_obj._truncated_nodes = []

    monkeypatch.setattr(Protenix, "load_weights", _fake_super_load)
    monkeypatch.setattr(opendde_modeling, "convert_structural_token_expander_torch", lambda _w, dtype=None: {})

    def _fake_convert_pf(_cfg, w, prefix=""):
        # Mark all refiner weights as read, matching real convert_pairformer_stack_torch.
        for k in list(w.keys()):
            if k.startswith(f"{prefix}."):
                _ = w[k]
        return {"layers.0.attention.w": torch.ones(1), "layers.1.attention.w": torch.ones(1)}

    monkeypatch.setattr(opendde_modeling, "convert_pairformer_stack_torch", _fake_convert_pf)

    # Layer 1 has an identically zero attention output projection -> pruned to _ZeroUpdate.
    dead_weights = {
        "structural_token_refiner.blocks.0.attention_pair_bias.attention.linear_o.weight": torch.ones(2, 2),
        "structural_token_refiner.blocks.1.attention_pair_bias.attention.linear_o.weight": torch.zeros(2, 2),
    }
    stub.load_weights(dead_weights)
    assert isinstance(stub.structural_token_refiner.layers[1].attention, _ZeroUpdate)
    assert not isinstance(stub.structural_token_refiner.layers[0].attention, _ZeroUpdate)

    # Reloading with live weights restores the original attention module cleanly.
    live_weights = {
        "structural_token_refiner.blocks.0.attention_pair_bias.attention.linear_o.weight": torch.ones(2, 2),
        "structural_token_refiner.blocks.1.attention_pair_bias.attention.linear_o.weight": torch.ones(2, 2),
    }
    stub.load_weights(live_weights)
    assert stub.structural_token_refiner.layers[1].attention is orig_attn
