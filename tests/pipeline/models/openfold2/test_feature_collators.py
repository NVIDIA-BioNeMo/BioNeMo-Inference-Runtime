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

import logging
from dataclasses import dataclass

import pytest
import torch

from bionemo_ir.models.openfold2.components.feature_collators import (
    CropExtraMsa,
    DeleteExtraMsa,
    MakeFixedSize,
    MakeMaskedMsa,
    MakeMsaFeat,
    NearestNeighborClusters,
    RandomCropToSize,
    SampleMsa,
    SelectFeat,
    SummarizeClusters,
)


@dataclass
class MockConfig:
    max_msa_clusters: int = 128
    max_extra_msa: int = 1024
    max_templates: int = 4
    resample_msa_in_recycling: bool = False
    msa_cluster_features: bool = True
    is_multimer: bool = False


@pytest.fixture
def mock_config():
    return MockConfig()


@pytest.fixture
def sample_features():
    n_res = 64
    n_msa = 256
    n_templ = 4
    return {
        "msa": torch.randint(0, 22, (n_msa, n_res)),
        "deletion_matrix": torch.rand(n_msa, n_res),
        "msa_mask": torch.ones(n_msa, n_res),
        "msa_row_mask": torch.ones(n_msa),
        "aatype": torch.randint(0, 21, (n_res,)),
        "between_segment_residues": torch.zeros(n_res),
        "hhblits_profile": torch.rand(n_res, 22),
        "seq_length": torch.tensor(n_res),
        "template_aatype": torch.randint(0, 21, (n_templ, n_res)),
        "template_all_atom_mask": torch.ones(n_templ, n_res, 37),
        "template_all_atom_positions": torch.randn(n_templ, n_res, 37, 3),
        "template_mask": torch.ones(n_templ),
    }


@pytest.fixture
def context():
    return {"ensemble_seed": 42}


class TestSampleMsa:
    def test_samples_msa_to_max_clusters(self, mock_config, sample_features, context):
        collator = SampleMsa(config=mock_config, keep_extra=True)
        result = collator(sample_features, context)

        assert result["msa"].shape[0] == mock_config.max_msa_clusters

    def test_keeps_extra_msa(self, mock_config, sample_features, context):
        original_msa_count = sample_features["msa"].shape[0]
        collator = SampleMsa(config=mock_config, keep_extra=True)
        result = collator(sample_features, context)

        expected_extra = original_msa_count - mock_config.max_msa_clusters
        assert result["extra_msa"].shape[0] == expected_extra

    def test_discards_extra_msa_when_keep_extra_false(self, mock_config, sample_features, context):
        collator = SampleMsa(config=mock_config, keep_extra=False)
        result = collator(sample_features, context)

        assert "extra_msa" not in result

    def test_preserves_first_sequence(self, mock_config, sample_features, context):
        first_seq = sample_features["msa"][0].clone()
        collator = SampleMsa(config=mock_config, keep_extra=True)
        result = collator(sample_features, context)

        assert torch.equal(result["msa"][0], first_seq)


class TestMakeMaskedMsa:
    def test_creates_bert_mask(self, mock_config, sample_features, context):
        collator = MakeMaskedMsa(config=mock_config)
        result = collator(sample_features, context)

        assert "bert_mask" in result
        assert result["bert_mask"].shape == sample_features["msa"].shape

    def test_creates_true_msa(self, mock_config, sample_features, context):
        original_msa = sample_features["msa"].clone()
        collator = MakeMaskedMsa(config=mock_config)
        result = collator(sample_features, context)

        assert "true_msa" in result
        assert torch.equal(result["true_msa"], original_msa)

    def test_modifies_msa(self, mock_config, sample_features, context):
        original_msa = sample_features["msa"].clone()
        collator = MakeMaskedMsa(config=mock_config)
        result = collator(sample_features, context)

        assert not torch.equal(result["msa"], original_msa)

    def test_is_enabled_when_all_params_set(self, mock_config):
        collator = MakeMaskedMsa(config=mock_config)
        assert collator.is_enabled() is True

    def test_is_disabled_when_params_none(self, mock_config):
        collator = MakeMaskedMsa(config=mock_config, profile_prob=None)
        assert collator.is_enabled() is False


class TestNearestNeighborClusters:
    def test_creates_cluster_assignment(self, mock_config, sample_features, context):
        sample_features["extra_msa"] = torch.randint(0, 22, (512, 64))
        sample_features["extra_msa_mask"] = torch.ones(512, 64)

        collator = NearestNeighborClusters(config=mock_config)
        result = collator(sample_features, context)

        assert "extra_cluster_assignment" in result

    def test_cluster_assignment_shape(self, mock_config, sample_features, context):
        n_extra = 512
        sample_features["extra_msa"] = torch.randint(0, 22, (n_extra, 64))
        sample_features["extra_msa_mask"] = torch.ones(n_extra, 64)

        collator = NearestNeighborClusters(config=mock_config)
        result = collator(sample_features, context)

        assert result["extra_cluster_assignment"].shape[0] == n_extra

    def test_is_enabled_when_cluster_features_enabled(self, mock_config):
        collator = NearestNeighborClusters(config=mock_config)
        assert collator.is_enabled() is True

    def test_is_disabled_when_cluster_features_disabled(self):
        config = MockConfig(msa_cluster_features=False)
        collator = NearestNeighborClusters(config=config)
        assert collator.is_enabled() is False

    @pytest.mark.parametrize(
        "device",
        ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
    )
    def test_chunked_matches_original_reference(self, mock_config, context, device):
        from bionemo_ir.models.openfold2.components.common import make_one_hot

        torch.manual_seed(7)
        n_msa, n_extra, n_res = 24, 73, 40
        gap_weight = 0.25
        feats = {
            "msa": torch.randint(0, 23, (n_msa, n_res), device=device),
            "msa_mask": (torch.rand(n_msa, n_res, device=device) > 0.1).float(),
            "extra_msa": torch.randint(0, 23, (n_extra, n_res), device=device),
            "extra_msa_mask": (torch.rand(n_extra, n_res, device=device) > 0.1).float(),
        }
        # Exact original unchunked reference implementation.
        weights = torch.cat(
            [
                torch.ones(21, device=device),
                gap_weight * torch.ones(1, device=device),
                torch.zeros(1, device=device),
            ],
            0,
        )
        sample_one_hot = feats["msa_mask"][:, :, None] * make_one_hot(feats["msa"], 23)
        extra_one_hot = feats["extra_msa_mask"][:, :, None] * make_one_hot(feats["extra_msa"], 23)
        agreement = torch.matmul(
            torch.reshape(extra_one_hot, [n_extra, n_res * 23]),
            torch.reshape(sample_one_hot * weights, [n_msa, n_res * 23]).transpose(0, 1),
        )
        ref_assignment = torch.argmax(agreement, dim=1).to(torch.int64)

        got = NearestNeighborClusters(config=mock_config, gap_agreement_weight=gap_weight, chunk_size=17)(
            dict(feats), context
        )
        assert torch.equal(got["extra_cluster_assignment"], ref_assignment)

        # Empty extra_msa returns an empty int64 assignment tensor on the same device.
        empty_feats = {
            **feats,
            "extra_msa": torch.empty((0, n_res), dtype=torch.int64, device=device),
            "extra_msa_mask": torch.empty((0, n_res), dtype=torch.float32, device=device),
        }
        empty_out = NearestNeighborClusters(config=mock_config, chunk_size=17)(empty_feats, context)
        assert empty_out["extra_cluster_assignment"].shape == (0,)
        assert empty_out["extra_cluster_assignment"].dtype == torch.int64


class TestSummarizeClusters:
    def test_creates_cluster_profile(self, mock_config, sample_features, context):
        n_msa = 128
        n_extra = 512
        n_res = 64
        sample_features["msa"] = torch.randint(0, 22, (n_msa, n_res))
        sample_features["msa_mask"] = torch.ones(n_msa, n_res)
        sample_features["deletion_matrix"] = torch.rand(n_msa, n_res)
        sample_features["extra_msa"] = torch.randint(0, 22, (n_extra, n_res))
        sample_features["extra_msa_mask"] = torch.ones(n_extra, n_res)
        sample_features["extra_deletion_matrix"] = torch.rand(n_extra, n_res)
        sample_features["extra_cluster_assignment"] = torch.randint(0, n_msa, (n_extra,))

        collator = SummarizeClusters(config=mock_config)
        result = collator(sample_features, context)

        assert "cluster_profile" in result
        assert "cluster_deletion_mean" in result

    def test_cluster_profile_shape(self, mock_config, sample_features, context):
        n_msa = 128
        n_extra = 512
        n_res = 64
        sample_features["msa"] = torch.randint(0, 22, (n_msa, n_res))
        sample_features["msa_mask"] = torch.ones(n_msa, n_res)
        sample_features["deletion_matrix"] = torch.rand(n_msa, n_res)
        sample_features["extra_msa"] = torch.randint(0, 22, (n_extra, n_res))
        sample_features["extra_msa_mask"] = torch.ones(n_extra, n_res)
        sample_features["extra_deletion_matrix"] = torch.rand(n_extra, n_res)
        sample_features["extra_cluster_assignment"] = torch.randint(0, n_msa, (n_extra,))

        collator = SummarizeClusters(config=mock_config)
        result = collator(sample_features, context)

        assert result["cluster_profile"].shape == (n_msa, n_res, 23)
        assert result["cluster_deletion_mean"].shape == (n_msa, n_res)

    @pytest.mark.parametrize(
        "device",
        ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
    )
    def test_chunked_matches_original_reference(self, mock_config, context, device):
        from bionemo_ir.models.openfold2.components.common import make_one_hot, unsorted_segment_sum

        torch.manual_seed(11)
        n_msa, n_extra, n_res = 24, 73, 40
        deletion_matrix = torch.rand(n_msa, n_res, device=device)
        msa_mask = (torch.rand(n_msa, n_res, device=device) > 0.1).float()
        feats = {
            "msa": torch.randint(0, 23, (n_msa, n_res), device=device),
            "msa_mask": msa_mask,
            "deletion_matrix": deletion_matrix,
            "extra_msa": torch.randint(0, 23, (n_extra, n_res), device=device),
            "extra_msa_mask": (torch.rand(n_extra, n_res, device=device) > 0.1).float(),
            "extra_deletion_matrix": torch.rand(n_extra, n_res, device=device),
            "extra_cluster_assignment": torch.randint(0, n_msa, (n_extra,), device=device),
        }
        del_before = deletion_matrix.clone()
        mask_before = msa_mask.clone()

        # Exact original unchunked reference implementation using unsorted_segment_sum.
        assign = feats["extra_cluster_assignment"]
        extra_mask = feats["extra_msa_mask"]
        ref_counts = 1e-6 + msa_mask + unsorted_segment_sum(extra_mask, assign, n_msa)
        ref_msa_sum = unsorted_segment_sum(
            extra_mask[:, :, None] * make_one_hot(feats["extra_msa"], 23), assign, n_msa
        ) + make_one_hot(feats["msa"], 23)
        ref_profile = ref_msa_sum / ref_counts[:, :, None]
        ref_del_sum = unsorted_segment_sum(extra_mask * feats["extra_deletion_matrix"], assign, n_msa) + deletion_matrix
        ref_del_mean = ref_del_sum / ref_counts

        got = SummarizeClusters(config=mock_config, chunk_size=17)(dict(feats), context)

        torch.testing.assert_close(got["cluster_profile"], ref_profile, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(got["cluster_deletion_mean"], ref_del_mean, atol=1e-6, rtol=1e-6)
        assert torch.equal(deletion_matrix, del_before)
        assert torch.equal(msa_mask, mask_before)


class TestCropExtraMsa:
    def test_crops_extra_msa(self, mock_config, sample_features, context):
        n_extra = 2048
        sample_features["extra_msa"] = torch.randint(0, 22, (n_extra, 64))

        collator = CropExtraMsa(config=mock_config)
        result = collator(sample_features, context)

        assert result["extra_msa"].shape[0] == mock_config.max_extra_msa

    def test_is_enabled_when_max_extra_msa_set(self, mock_config):
        collator = CropExtraMsa(config=mock_config)
        assert collator.is_enabled() is True

    def test_is_disabled_when_max_extra_msa_none(self):
        config = MockConfig(max_extra_msa=None)
        collator = CropExtraMsa(config=config)
        assert collator.is_enabled() is False


class TestDeleteExtraMsa:
    def test_deletes_extra_msa_features(self, mock_config, sample_features, context):
        sample_features["extra_msa"] = torch.randint(0, 22, (512, 64))
        sample_features["extra_deletion_matrix"] = torch.rand(512, 64)
        sample_features["extra_msa_mask"] = torch.ones(512, 64)

        config = MockConfig(max_extra_msa=None)
        collator = DeleteExtraMsa(config=config)
        result = collator(sample_features, context)

        assert "extra_msa" not in result
        assert "extra_deletion_matrix" not in result
        assert "extra_msa_mask" not in result

    def test_is_enabled_when_max_extra_msa_none(self):
        config = MockConfig(max_extra_msa=None)
        collator = DeleteExtraMsa(config=config)
        assert collator.is_enabled() is True

    def test_is_disabled_when_max_extra_msa_set(self, mock_config):
        collator = DeleteExtraMsa(config=mock_config)
        assert collator.is_enabled() is False


class TestMakeMsaFeat:
    def test_creates_msa_feat(self, mock_config, sample_features, context):
        collator = MakeMsaFeat(config=mock_config)
        result = collator(sample_features, context)

        assert "msa_feat" in result
        assert "target_feat" in result

    def test_msa_feat_shape(self, mock_config, sample_features, context):
        n_msa = sample_features["msa"].shape[0]
        n_res = sample_features["msa"].shape[1]

        collator = MakeMsaFeat(config=mock_config)
        result = collator(sample_features, context)

        assert result["msa_feat"].shape[0] == n_msa
        assert result["msa_feat"].shape[1] == n_res

    def test_target_feat_shape(self, mock_config, sample_features, context):
        n_res = sample_features["aatype"].shape[0]

        collator = MakeMsaFeat(config=mock_config)
        result = collator(sample_features, context)

        assert result["target_feat"].shape[0] == n_res
        assert result["target_feat"].shape[1] == 22


class TestSelectFeat:
    def test_excludes_specified_features(self, mock_config, sample_features, context):
        exclude = ["msa", "deletion_matrix"]
        collator = SelectFeat(config=mock_config, exclude_feats=exclude)
        result = collator(sample_features, context)

        for key in exclude:
            assert key not in result

    def test_includes_only_specified_features(self, mock_config, sample_features, context):
        include = ["aatype", "seq_length"]
        collator = SelectFeat(config=mock_config, include_feats=include)
        result = collator(sample_features, context)

        assert set(result.keys()) == set(include)


class TestRandomCropToSize:
    def test_crops_templates(self, mock_config, sample_features, context):
        n_templ = 8
        sample_features["template_aatype"] = torch.randint(0, 21, (n_templ, 64))
        sample_features["template_mask"] = torch.ones(n_templ)

        collator = RandomCropToSize(config=mock_config, subsample_templates=False)
        result = collator(sample_features, context)

        assert result["template_aatype"].shape[0] == min(n_templ, mock_config.max_templates)

    def test_subsample_templates_is_seeded_and_deterministic(self, mock_config, context):
        n_templ = 8
        n_res = 64
        features = {
            "seq_length": torch.tensor(n_res),
            "template_aatype": torch.randint(0, 21, (n_templ, n_res)),
            "template_all_atom_mask": torch.ones(n_templ, n_res, 37),
            "template_all_atom_positions": torch.randn(n_templ, n_res, 37, 3),
            "template_mask": torch.ones(n_templ),
        }

        collator = RandomCropToSize(config=mock_config, subsample_templates=True)
        first = collator({k: v.clone() for k, v in features.items()}, dict(context))
        second = collator({k: v.clone() for k, v in features.items()}, dict(context))

        # The subsample branch crops within the template limit and is
        # deterministic for a fixed ensemble_seed.
        assert first["template_aatype"].shape[0] <= mock_config.max_templates
        assert torch.equal(first["template_aatype"], second["template_aatype"])
        assert torch.equal(first["template_all_atom_mask"], second["template_all_atom_mask"])

    def test_crops_multimer_templates_without_standalone_mask(self, mock_config, sample_features, context):
        mock_config.max_templates = 1
        sample_features.pop("template_mask")
        expected_atom_mask = sample_features["template_all_atom_mask"][0].clone()

        result = RandomCropToSize(config=mock_config)(sample_features, context)

        assert result["template_aatype"].shape[0] == 1
        assert torch.equal(result["template_all_atom_mask"][0], expected_atom_mask)

    @pytest.mark.parametrize("with_template_mask", [True, False], ids=["monomer", "multimer"])
    def test_handles_zero_template_rows(self, with_template_mask, context):
        n_res = 2
        features = {
            "seq_length": torch.tensor(n_res),
            "template_aatype": torch.empty((0, n_res), dtype=torch.int64),
            "template_all_atom_mask": torch.empty((0, n_res, 37)),
            "template_all_atom_positions": torch.empty((0, n_res, 37, 3)),
        }
        if with_template_mask:
            features["template_mask"] = torch.empty((0,))

        result = RandomCropToSize(config=MockConfig(max_templates=0))(features, context)

        assert all(value.shape[0] == 0 for key, value in result.items() if "template" in key)

    def test_warns_when_populated_multimer_rows_not_a_prefix(self, context, caplog):
        n_res = 2
        atom_mask = torch.zeros((4, n_res, 37))
        atom_mask[0, 0, 0] = 1
        atom_mask[2, 0, 0] = 1
        features = {
            "seq_length": torch.tensor(n_res),
            "template_aatype": torch.zeros((4, n_res), dtype=torch.int64),
            "template_all_atom_mask": atom_mask,
            "template_all_atom_positions": torch.zeros((4, n_res, 37, 3)),
        }

        with caplog.at_level(logging.WARNING):
            result = RandomCropToSize(config=MockConfig())(features, context)

        # A non-prefix layout warns and falls back to the populated count
        # instead of crashing inference.
        assert "contiguous prefix" in caplog.text
        assert result["template_aatype"].shape[0] == 2

    def test_crops_multimer_to_populated_prefix_length(self, context):
        # A padded multimer tensor whose populated rows form a length-2 prefix
        # must crop to 2 (derived from the populated rows), not the padded row
        # count of 4.
        n_res = 2
        atom_mask = torch.zeros((4, n_res, 37))
        atom_mask[0] = 1.0
        atom_mask[1] = 1.0
        features = {
            "seq_length": torch.tensor(n_res),
            "template_aatype": torch.zeros((4, n_res), dtype=torch.int64),
            "template_all_atom_mask": atom_mask,
            "template_all_atom_positions": torch.zeros((4, n_res, 37, 3)),
        }

        result = RandomCropToSize(config=MockConfig(max_templates=4))(features, context)

        assert result["template_aatype"].shape[0] == 2
        assert result["template_all_atom_mask"].shape[0] == 2


class TestMakeFixedSize:
    def test_pads_msa_features(self, mock_config, sample_features, context):
        n_msa = 64
        sample_features["msa_mask"] = torch.ones(n_msa, 64)
        sample_features["msa_row_mask"] = torch.ones(n_msa)

        collator = MakeFixedSize(config=mock_config)
        result = collator(sample_features, context)

        assert result["msa_mask"].shape[0] == mock_config.max_msa_clusters
        assert result["msa_row_mask"].shape[0] == mock_config.max_msa_clusters

    def test_pads_template_features(self, mock_config, sample_features, context):
        n_templ = 2
        sample_features["template_mask"] = torch.ones(n_templ)

        collator = MakeFixedSize(config=mock_config)
        result = collator(sample_features, context)

        assert result["template_mask"].shape[0] == mock_config.max_templates


def test_fixed_size_preserves_already_sized_tensors(mock_config: MockConfig, context: dict) -> None:
    msa_mask = torch.ones(mock_config.max_msa_clusters, 7)
    features = {"msa_mask": msa_mask}
    result = MakeFixedSize(config=mock_config)(features, context)
    assert result["msa_mask"] is msa_mask


@pytest.mark.parametrize("seed", [0, 42, 20260720])
def test_masked_categorical_preserves_seeded_samples(seed: int) -> None:
    from bionemo_ir.data.features.rng import _feature_rng, _RequestRNG
    from bionemo_ir.models.openfold2.components.common import shaped_categorical

    probs = torch.tensor([0.05] * 20 + [0.0, 0.0, 0.7]).expand(2, 7, 23)
    rng = _RequestRNG(seed)
    distribution = torch.distributions.Categorical((probs + 1e-10).reshape(-1, 23))
    expected = torch.multinomial(distribution.probs, 1, replacement=True, generator=rng.torch).reshape(2, 7)
    next_draw = torch.rand(7, generator=rng.torch)
    with _feature_rng(_RequestRNG(seed)):
        actual = shaped_categorical(probs)
        from bionemo_ir.data.features.rng import _torch_generator

        actual_draw = torch.rand(7, generator=_torch_generator())
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_draw, next_draw, rtol=0, atol=0)


@pytest.mark.parametrize("probs", [[-0.1, 1.1], [-1.0, -1.0], [float("nan"), 1.0], [float("inf"), 1.0]])
def test_masked_categorical_rejects_invalid_probabilities(probs: list[float]) -> None:
    from bionemo_ir.models.openfold2.components.common import shaped_categorical

    with pytest.raises(ValueError, match="non-negative|Simplex"):
        shaped_categorical(torch.tensor(probs))


@pytest.mark.parametrize("seed", [0, 42, 20260720])
def test_gumbel_indices_preserve_samples_and_rng(seed: int) -> None:
    from bionemo_ir.models.openfold2.components.common import gumbel_max_sample_indices, gumbel_noise

    logits = torch.linspace(-5, 5, 23).expand(2, 7, 23)
    generator = torch.Generator().manual_seed(seed)
    noise = gumbel_noise(logits.shape, logits.device, generator=generator)
    one_hot = torch.nn.functional.one_hot(torch.argmax(logits + noise, dim=-1), 23)
    expected = torch.argmax(one_hot, dim=-1)
    next_draw = torch.rand(7, generator=generator)
    generator.manual_seed(seed)
    actual = gumbel_max_sample_indices(logits, generator=generator)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(torch.rand(7, generator=generator), next_draw, rtol=0, atol=0)
