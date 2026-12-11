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

import itertools
import logging
from functools import reduce
from operator import add
from typing import Any

import numpy as np
import torch

from bionemo_ir.configs.base import BaseConfig
from bionemo_ir.data.features.rng import _torch_generator
from bionemo_ir.experimental.workflows.components import FeatureCollatorBase

from .common import (
    gumbel_argsort_sample_idx,
    gumbel_max_sample_indices,
    make_one_hot,
    shaped_categorical,
)

logger = logging.getLogger(__name__)

MSA_FEATURE_NAMES = [
    "msa",
    "deletion_matrix",
    "msa_mask",
    "msa_row_mask",
    "bert_mask",
    "true_msa",
]


class SampleMsa(FeatureCollatorBase):
    def __init__(self, config: BaseConfig | None = None, keep_extra: bool = True, **kwargs):
        super().__init__(config, **kwargs)
        self.keep_extra = keep_extra

    def __call__(self, features: dict[str, torch.Tensor], context: dict[str, Any]) -> dict[str, torch.Tensor]:
        seed = None
        if not self.config.resample_msa_in_recycling:
            seed = context.get("ensemble_seed", None)
        max_seq = self.config.max_msa_clusters
        num_seq = features["msa"].shape[0]

        g = _torch_generator()
        if seed is not None:
            g = torch.Generator(device=features["msa"].device)
            g.manual_seed(seed)

        shuffled = torch.randperm(num_seq - 1, generator=g, device=features["msa"].device) + 1
        index_order = torch.cat((torch.tensor([0], device=shuffled.device), shuffled), dim=0)
        num_sel = min(max_seq, num_seq)
        sel_seq, not_sel_seq = torch.split(index_order, [num_sel, num_seq - num_sel])

        for k in MSA_FEATURE_NAMES:
            if k in list(features.keys()):
                if self.keep_extra:
                    features["extra_" + k] = torch.index_select(features[k], 0, not_sel_seq)
                features[k] = torch.index_select(features[k], 0, sel_seq)

        return features


class MakeMaskedMsa(FeatureCollatorBase):
    def __init__(
        self,
        config: BaseConfig | None = None,
        profile_prob: float | None = 0.1,
        same_prob: float | None = 0.1,
        uniform_prob: float | None = 0.1,
        masked_msa_replace_fraction: float | None = 0.15,
        **kwargs,
    ):
        super().__init__(config, **kwargs)
        self.profile_prob = profile_prob
        self.same_prob = same_prob
        self.uniform_prob = uniform_prob
        self.masked_msa_replace_fraction = masked_msa_replace_fraction

    def is_enabled(self) -> bool:
        if (
            self.profile_prob is None
            or self.same_prob is None
            or self.uniform_prob is None
            or self.masked_msa_replace_fraction is None
        ):
            return False
        return True

    def __call__(self, features: dict[str, torch.Tensor], context: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Create data for BERT on raw MSA."""
        seed = None
        if not self.config.resample_msa_in_recycling:
            seed = context.get("ensemble_seed", None)
            seed = (seed + 1) if seed else None

        device = features["msa"].device

        # Add a random amino acid uniformly.
        random_aa = torch.tensor([0.05] * 20 + [0.0, 0.0], dtype=torch.float32, device=device)

        categorical_probs = (
            self.uniform_prob * random_aa
            + self.profile_prob * features["hhblits_profile"]
            + self.same_prob * make_one_hot(features["msa"], 22)
        )

        # Put all remaining probability on [MASK] which is a new column
        pad_shapes = list(reduce(add, [(0, 0) for _ in range(len(categorical_probs.shape))]))
        pad_shapes[1] = 1
        mask_prob = 1.0 - self.profile_prob - self.same_prob - self.uniform_prob
        assert mask_prob >= 0.0

        categorical_probs = torch.nn.functional.pad(
            categorical_probs,
            pad_shapes,
            value=mask_prob,
        )

        sh = features["msa"].shape

        g = _torch_generator()
        if seed is not None:
            g = torch.Generator(device=features["msa"].device)
            g.manual_seed(seed)

        sample = torch.rand(sh, device=device, generator=g)
        mask_position = sample < self.masked_msa_replace_fraction
        bert_msa = shaped_categorical(categorical_probs)
        bert_msa = torch.where(mask_position, bert_msa, features["msa"])

        # Mix real and masked MSA
        features["bert_mask"] = mask_position.to(torch.float32)
        features["true_msa"] = features["msa"]
        features["msa"] = bert_msa

        return features


_EXTRA_MSA_CHUNK_BYTES = 32 << 20


def _extra_msa_chunk_rows(num_extra: int, num_res: int, *, channels: int = 23) -> int:
    if num_extra <= 0:
        return 1
    row_bytes = max(1, num_res * channels * 4)
    return max(1, min(num_extra, _EXTRA_MSA_CHUNK_BYTES // row_bytes))


class NearestNeighborClusters(FeatureCollatorBase):
    def __init__(
        self,
        config: BaseConfig | None = None,
        gap_agreement_weight: float = 0.0,
        chunk_size: int | None = None,
        **kwargs,
    ):
        super().__init__(config, **kwargs)
        self.gap_agreement_weight = gap_agreement_weight
        self.chunk_size = chunk_size

    def is_enabled(self) -> bool:
        return self.config.msa_cluster_features

    def __call__(self, features: dict[str, torch.Tensor], context: dict[str, Any]) -> dict[str, torch.Tensor]:
        msa = features["msa"]
        weights = torch.cat(
            [
                torch.ones(21, device=msa.device),
                self.gap_agreement_weight * torch.ones(1, device=msa.device),
                torch.zeros(1, device=msa.device),
            ],
            0,
        )

        # Make agreement score as weighted Hamming distance
        sample_one_hot = features["msa_mask"][:, :, None] * make_one_hot(msa, 23)
        num_seq, num_res, _ = sample_one_hot.shape
        weighted_sample_t = torch.reshape(sample_one_hot * weights, [num_seq, num_res * 23]).transpose(0, 1)
        del sample_one_hot

        extra_msa = features["extra_msa"]
        extra_msa_mask = features["extra_msa_mask"]
        extra_num_seq = extra_msa.shape[0]
        assignment = torch.empty(extra_num_seq, dtype=torch.int64, device=extra_msa.device)
        chunk_rows = self.chunk_size or _extra_msa_chunk_rows(extra_num_seq, num_res)

        # Compute tf.einsum('mrc,nrc,c->mn', sample_one_hot, extra_one_hot, weights)
        # in row chunks to avoid materializing a full [extra_rows, num_res, 23] tensor.
        for start in range(0, extra_num_seq, chunk_rows):
            stop = min(start + chunk_rows, extra_num_seq)
            chunk_one_hot = make_one_hot(extra_msa[start:stop], 23).to(dtype=weighted_sample_t.dtype)
            chunk_one_hot.mul_(extra_msa_mask[start:stop, :, None])
            agreement = torch.matmul(
                torch.reshape(chunk_one_hot, [stop - start, num_res * 23]),
                weighted_sample_t,
            )
            assignment[start:stop] = torch.argmax(agreement, dim=1).to(torch.int64)
            del chunk_one_hot, agreement

        # Assign each sequence in the extra sequences to the closest MSA sample
        features["extra_cluster_assignment"] = assignment

        return features


class SummarizeClusters(FeatureCollatorBase):
    def __init__(self, config: BaseConfig | None = None, chunk_size: int | None = None, **kwargs):
        super().__init__(config, **kwargs)
        self.chunk_size = chunk_size

    def is_enabled(self) -> bool:
        return self.config.msa_cluster_features

    def __call__(self, features: dict[str, torch.Tensor], context: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Produce profile and deletion_matrix_mean within each cluster."""
        msa = features["msa"]
        num_seq, num_res = msa.shape
        extra_msa = features["extra_msa"]
        extra_mask = features["extra_msa_mask"]
        extra_del = features["extra_deletion_matrix"]
        assignment = features["extra_cluster_assignment"]
        extra_num_seq = extra_msa.shape[0]

        mask_counts = 1e-6 + features["msa_mask"]  # Include center
        msa_sum = make_one_hot(msa, 23)  # Original sequence
        del_sum = features["deletion_matrix"].clone()  # Original sequence

        chunk_rows = self.chunk_size or _extra_msa_chunk_rows(extra_num_seq, num_res)
        for start in range(0, extra_num_seq, chunk_rows):
            stop = min(start + chunk_rows, extra_num_seq)
            chunk_len = stop - start
            chunk_assign = assignment[start:stop]
            chunk_mask = extra_mask[start:stop]
            idx_2d = chunk_assign[:, None].expand(chunk_len, num_res)
            idx_3d = chunk_assign[:, None, None].expand(chunk_len, num_res, 23)

            mask_counts.scatter_add_(0, idx_2d, chunk_mask.to(dtype=mask_counts.dtype))

            chunk_one_hot = make_one_hot(extra_msa[start:stop], 23).to(dtype=msa_sum.dtype)
            chunk_one_hot.mul_(chunk_mask[:, :, None])
            msa_sum.scatter_add_(0, idx_3d, chunk_one_hot)
            del chunk_one_hot

            del_sum.scatter_add_(0, idx_2d, (chunk_mask * extra_del[start:stop]).to(dtype=del_sum.dtype))

        features["cluster_profile"] = msa_sum / mask_counts[:, :, None]
        del msa_sum

        features["cluster_deletion_mean"] = del_sum / mask_counts
        del del_sum

        return features


class CropExtraMsa(FeatureCollatorBase):
    def __init__(self, config: BaseConfig | None = None, **kwargs):
        super().__init__(config, **kwargs)

    def is_enabled(self) -> bool:
        max_extra = self.config.max_extra_msa
        return max_extra is not None and max_extra > 0

    def __call__(self, features: dict[str, torch.Tensor], context: dict[str, Any]) -> dict[str, torch.Tensor]:
        num_seq = features["extra_msa"].shape[0]
        num_sel = min(self.config.max_extra_msa, num_seq)
        select_indices = torch.randperm(num_seq, generator=_torch_generator(), device=features["extra_msa"].device)[
            :num_sel
        ]
        for k in MSA_FEATURE_NAMES:
            if "extra_" + k in features:
                features["extra_" + k] = torch.index_select(features["extra_" + k], 0, select_indices)

        return features


class DeleteExtraMsa(FeatureCollatorBase):
    def __init__(self, config: BaseConfig | None = None, **kwargs):
        super().__init__(config, **kwargs)

    def is_enabled(self) -> bool:
        return self.config.max_extra_msa is None

    def __call__(self, features: dict[str, torch.Tensor], context: dict[str, Any]) -> dict[str, torch.Tensor]:
        for k in MSA_FEATURE_NAMES:
            if "extra_" + k in features:
                del features["extra_" + k]
        return features


class MakeMsaFeat(FeatureCollatorBase):
    def __call__(self, features: dict[str, torch.Tensor], context: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Create and concatenate MSA features."""
        # Whether there is a domain break. Always zero for chains, but keeping for
        # compatibility with domain datasets.
        has_break = torch.clip(features["between_segment_residues"].to(torch.float32), 0, 1)
        aatype_1hot = make_one_hot(features["aatype"], 21)

        target_feat = [
            torch.unsqueeze(has_break, dim=-1),
            aatype_1hot,  # Everyone gets the original sequence.
        ]
        msa_1hot = make_one_hot(features["msa"], 23)
        has_deletion = torch.clip(features["deletion_matrix"], 0.0, 1.0)
        deletion_value = torch.atan(features["deletion_matrix"] / 3.0) * (2.0 / np.pi)

        msa_feat = [
            msa_1hot,
            torch.unsqueeze(has_deletion, dim=-1),
            torch.unsqueeze(deletion_value, dim=-1),
        ]

        if "cluster_profile" in features:
            deletion_mean_value = torch.atan(features["cluster_deletion_mean"] / 3.0) * (2.0 / np.pi)
            msa_feat.extend(
                [
                    features["cluster_profile"],
                    torch.unsqueeze(deletion_mean_value, dim=-1),
                ]
            )

        if "extra_deletion_matrix" in features:
            features["extra_has_deletion"] = torch.clip(features["extra_deletion_matrix"], 0.0, 1.0)
            features["extra_deletion_value"] = torch.atan(features["extra_deletion_matrix"] / 3.0) * (2.0 / np.pi)

        features["msa_feat"] = torch.cat(msa_feat, dim=-1)
        features["target_feat"] = torch.cat(target_feat, dim=-1)
        return features


class SelectFeat(FeatureCollatorBase):
    def __init__(
        self,
        config: BaseConfig | None = None,
        include_feats: list[str] | None = None,
        exclude_feats: list[str] | None = None,
        **kwargs,
    ):
        super().__init__(config, **kwargs)
        self.include_feats = include_feats
        self.exclude_feats = exclude_feats

    def __call__(self, features: dict[str, torch.Tensor], context: dict[str, Any]) -> dict[str, torch.Tensor]:
        remove_keys = set()

        if self.include_feats is not None:
            for key in features.keys():
                if key not in self.include_feats:
                    remove_keys.add(key)
        if self.exclude_feats is not None:
            for key in features.keys():
                if key in self.exclude_feats:
                    remove_keys.add(key)
        for key in remove_keys:
            del features[key]
        return features


class RandomCropToSize(FeatureCollatorBase):
    """Do only the templates cropping. Due to we consider only the inference phase"""

    def __init__(self, config: BaseConfig | None = None, subsample_templates: bool = False, **kwargs):
        super().__init__(config, **kwargs)
        self.subsample_templates = subsample_templates
        self.max_templates = self.config.max_templates

    def __call__(self, features: dict[str, torch.Tensor], context: dict[str, Any]) -> dict[str, torch.Tensor]:
        seed = context.get("ensemble_seed", None)
        if seed is not None:
            seed = seed + 1

        seq_length = features["seq_length"]
        g = _torch_generator()
        if seed is not None:
            g = torch.Generator(device=seq_length.device)
            g.manual_seed(seed)

        if "template_mask" in features:
            num_templates = features["template_mask"].shape[-1]
        elif "template_all_atom_mask" in features:
            # Multimer tensors are already padded to ``max_templates`` and the
            # model derives its own template mask from atom presence. Count only
            # populated rows so a no-template request still takes the
            # zero-template crop path. ``stable_top_k`` + trailing zero-pad make
            # the populated rows a contiguous prefix; if that invariant ever
            # breaks, warn and fall back to the populated count rather than
            # crashing inference.
            populated = features["template_all_atom_mask"].flatten(start_dim=1).any(dim=-1)
            num_templates = int(torch.count_nonzero(populated).item())
            expected = torch.arange(populated.shape[0], device=populated.device) < num_templates
            if not torch.equal(populated, expected):
                logger.warning(
                    "Populated template rows are not a contiguous prefix; cropping to the populated count %d",
                    num_templates,
                )
        elif "template_aatype" in features:
            # Retain compatibility with callers that carry only template
            # residue types and no explicit template mask.
            num_templates = features["template_aatype"].shape[0]
        else:
            num_templates = 0

        subsample_templates = self.subsample_templates and num_templates

        def _randint(lower, upper):
            return int(
                torch.randint(
                    lower,
                    upper + 1,
                    (1,),
                    device=seq_length.device,
                    generator=g,
                )[0]
            )

        if subsample_templates:
            templates_crop_start = _randint(0, num_templates)
            templates_select_indices = torch.randperm(num_templates, device=seq_length.device, generator=g)
        else:
            templates_crop_start = 0

        num_templates_crop_size = min(num_templates - templates_crop_start, self.max_templates)

        for k, v in features.items():
            if "template" not in k:
                continue
            if k == "is_template_present":
                continue
            # randomly permute the templates before cropping them.
            if subsample_templates:
                v = v[templates_select_indices]

            crop_size = num_templates_crop_size
            crop_start = templates_crop_start
            # clone the tensor, because the original tensor may be unmutable
            features[k] = v[crop_start : crop_start + crop_size].clone()

        return features


class MakeFixedSize(FeatureCollatorBase):
    """Do only the templates padding and msa padding, ignore residues padding. Due to we consider only the inference phase"""

    N_TEMPL = "n_templ"
    N_MSA_SEQ = "n_msa_seq"
    N_EXTRA_SEQ = "n_extra_seq"
    N_RES = "n_res"

    def __init__(self, config: BaseConfig | None = None, **kwargs):
        super().__init__(config, **kwargs)
        _monomer_shape_schema = {
            "template_aatype": [self.N_TEMPL, self.N_RES],
            "template_all_atom_mask": [self.N_TEMPL, self.N_RES, None],
            "template_all_atom_positions": [self.N_TEMPL, self.N_RES, None, None],
            "template_sum_probs": [self.N_TEMPL, None],
            "template_mask": [self.N_TEMPL],
            "template_pseudo_beta": [self.N_TEMPL, self.N_RES, None],
            "template_pseudo_beta_mask": [self.N_TEMPL, self.N_RES],
            "template_torsion_angles_sin_cos": [self.N_TEMPL, self.N_RES, None, None],
            "template_alt_torsion_angles_sin_cos": [self.N_TEMPL, self.N_RES, None, None],
            "template_torsion_angles_mask": [self.N_TEMPL, self.N_RES, None],
            "msa_mask": [self.N_MSA_SEQ, self.N_RES],
            "msa_row_mask": [self.N_MSA_SEQ],
            "extra_msa": [self.N_EXTRA_SEQ, self.N_RES],
            "extra_msa_mask": [self.N_EXTRA_SEQ, self.N_RES],
            "extra_msa_row_mask": [self.N_EXTRA_SEQ],
            "bert_mask": [self.N_MSA_SEQ, self.N_RES],
            "true_msa": [self.N_MSA_SEQ, self.N_RES],
            "extra_has_deletion": [self.N_EXTRA_SEQ, self.N_RES],
            "extra_deletion_value": [self.N_EXTRA_SEQ, self.N_RES],
            "msa_feat": [self.N_MSA_SEQ, self.N_RES, None],
        }
        _multimer_shape_schema = {
            "bert_mask": [self.N_MSA_SEQ, self.N_RES],
            "cluster_bias_mask": [self.N_MSA_SEQ],
            "cluster_profile": [self.N_MSA_SEQ, self.N_RES, None],
            "cluster_deletion_mean": [self.N_MSA_SEQ, self.N_RES],
            "deletion_matrix": [self.N_MSA_SEQ, self.N_RES],
            "extra_deletion_matrix": [self.N_EXTRA_SEQ, self.N_RES],
            "extra_msa": [self.N_EXTRA_SEQ, self.N_RES],
            "extra_msa_mask": [self.N_EXTRA_SEQ, self.N_RES],
            "msa": [self.N_MSA_SEQ, self.N_RES],
            "msa_feat": [self.N_MSA_SEQ, self.N_RES, None],
            "msa_mask": [self.N_MSA_SEQ, self.N_RES],
            "template_aatype": [self.N_TEMPL, self.N_RES],
            "template_all_atom_mask": [self.N_TEMPL, self.N_RES, None],
            "template_all_atom_positions": [
                self.N_TEMPL,
                self.N_RES,
                None,
                None,
            ],
            "true_msa": [self.N_MSA_SEQ, self.N_RES],
        }
        self._shape_schema = _monomer_shape_schema
        if self.config.is_multimer:
            self._shape_schema = _multimer_shape_schema

        self._pad_size_map = {
            self.N_TEMPL: self.config.max_templates,
            self.N_MSA_SEQ: self.config.max_msa_clusters,
            self.N_EXTRA_SEQ: self.config.max_extra_msa,
        }

    def __call__(self, features: dict[str, torch.Tensor], context: dict[str, Any]) -> dict[str, torch.Tensor]:
        for k, v in features.items():
            # Don't transfer this to the accelerator.
            if k == "extra_cluster_assignment":
                continue
            shape = list(v.shape)
            schema = self._shape_schema.get(k)
            if schema is None:
                continue
            msg = "Rank mismatch between shape and shape schema for"
            assert len(shape) == len(schema), f"{msg} {k}: {shape} vs {schema}"
            pad_size = [self._pad_size_map.get(s2, None) or s1 for (s1, s2) in zip(shape, schema, strict=False)]

            padding = [(0, p - v.shape[i]) for i, p in enumerate(pad_size)]
            padding.reverse()
            padding = list(itertools.chain(*padding))
            if any(padding):
                features[k] = torch.nn.functional.pad(v, padding)
                features[k] = torch.reshape(features[k], pad_size)

        return features


class MultimerSampleMsa(FeatureCollatorBase):
    def __init__(self, config: BaseConfig | None = None, inf=1e6, **kwargs):
        super().__init__(config, **kwargs)
        self.inf = inf

    def __call__(self, features: dict[str, torch.Tensor], context: dict[str, Any]) -> dict[str, torch.Tensor]:
        seed = None
        if not self.config.resample_msa_in_recycling:
            seed = context.get("ensemble_seed", None)
        max_seq = self.config.max_msa_clusters
        max_extra_msa_seq = self.config.max_extra_msa

        g = _torch_generator()
        if seed is not None:
            g = torch.Generator(device=features["msa"].device)
            g.manual_seed(seed)

        # Sample uniformly among sequences with at least one non-masked position.
        logits = (torch.clamp(torch.sum(features["msa_mask"], dim=-1), 0.0, 1.0) - 1.0) * self.inf
        # The cluster_bias_mask can be used to preserve the first row (target
        # sequence) for each chain, for example.
        if "cluster_bias_mask" not in features:
            cluster_bias_mask = torch.nn.functional.pad(
                features["msa"].new_zeros(features["msa"].shape[0] - 1), (1, 0), value=1.0
            )
        else:
            cluster_bias_mask = features["cluster_bias_mask"]

        logits += cluster_bias_mask * self.inf
        index_order = gumbel_argsort_sample_idx(logits, generator=g)
        sel_idx = index_order[:max_seq]
        extra_idx = index_order[max_seq:][:max_extra_msa_seq]

        for k in ["msa", "deletion_matrix", "msa_mask", "bert_mask"]:
            if k in features:
                features["extra_" + k] = features[k][extra_idx]
                features[k] = features[k][sel_idx]
        return features


class MultimerMakeMaskedMsa(MakeMaskedMsa):
    def __call__(self, features: dict[str, torch.Tensor], context: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Create data for BERT on raw MSA."""
        eps = 1e-6
        seed = None
        if not self.config.resample_msa_in_recycling:
            seed = context.get("ensemble_seed", None)
            seed = (seed + 1) if seed else None
        # Add a random amino acid uniformly.
        random_aa = torch.tensor([0.05] * 20 + [0.0, 0.0], dtype=torch.float32, device=features["msa"].device)

        categorical_probs = (
            self.uniform_prob * random_aa
            + self.profile_prob * features["msa_profile"]
            + self.same_prob * torch.nn.functional.one_hot(features["msa"], 22)
        )

        # Put all remaining probability on [MASK] which is a new column.
        mask_prob = 1.0 - self.profile_prob - self.same_prob - self.uniform_prob

        categorical_probs = torch.nn.functional.pad(categorical_probs, [0, 1], value=mask_prob)

        sh = features["msa"].shape
        mask_position = (
            torch.rand(sh, device=features["msa"].device, generator=_torch_generator())
            < self.masked_msa_replace_fraction
        )
        mask_position *= features["msa_mask"].to(mask_position.dtype)

        logits = torch.log(categorical_probs + eps)

        g = _torch_generator()
        if seed is not None:
            g = torch.Generator(device=features["msa"].device)
            g.manual_seed(seed)

        bert_msa = gumbel_max_sample_indices(logits, generator=g)

        bert_msa = torch.where(mask_position, bert_msa, features["msa"])
        bert_msa *= features["msa_mask"].to(bert_msa.dtype)

        # Mix real and masked MSA.
        if "bert_mask" in features:
            features["bert_mask"] *= mask_position.to(torch.float32)
        else:
            features["bert_mask"] = mask_position.to(torch.float32)
        features["true_msa"] = features["msa"]
        features["msa"] = bert_msa

        return features


class MultimerNearestNeighborClusters(FeatureCollatorBase):
    def __init__(self, config: BaseConfig | None = None, gap_agreement_weight: float = 0.0, **kwargs):
        super().__init__(config, **kwargs)
        self.gap_agreement_weight = gap_agreement_weight

    def __call__(self, features: dict[str, torch.Tensor], context: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Assign each extra MSA sequence to its nearest neighbor in sampled MSA."""
        device = features["msa_mask"].device

        # Determine how much weight we assign to each agreement. In theory, we could
        # use a full blo-sum matrix here, but right now let's just down-weight gap
        # agreement because it could be spurious.
        # Never put weight on agreeing on BERT mask.

        weights = torch.tensor(
            [1.0] * 21 + [self.gap_agreement_weight] + [0.0],
            dtype=torch.float32,
            device=device,
        )

        msa_mask = features["msa_mask"]
        msa_one_hot = torch.nn.functional.one_hot(features["msa"], 23)

        extra_mask = features["extra_msa_mask"]
        extra_one_hot = torch.nn.functional.one_hot(features["extra_msa"], 23)

        msa_one_hot_masked = msa_mask[:, :, None] * msa_one_hot
        extra_one_hot_masked = extra_mask[:, :, None] * extra_one_hot

        agreement = torch.einsum("mrc, nrc->nm", extra_one_hot_masked, weights * msa_one_hot_masked)

        cluster_assignment = torch.nn.functional.softmax(1e3 * agreement, dim=0)
        cluster_assignment *= torch.einsum("mr, nr->mn", msa_mask, extra_mask)

        cluster_count = torch.sum(cluster_assignment, dim=-1)
        cluster_count += 1.0  # We always include the sequence itself.

        msa_sum = torch.einsum("nm, mrc->nrc", cluster_assignment, extra_one_hot_masked)
        msa_sum += msa_one_hot_masked

        cluster_profile = msa_sum / cluster_count[:, None, None]

        extra_deletion_matrix = features["extra_deletion_matrix"]
        deletion_matrix = features["deletion_matrix"]

        del_sum = torch.einsum("nm, mc->nc", cluster_assignment, extra_mask * extra_deletion_matrix)
        del_sum += deletion_matrix  # Original sequence.
        cluster_deletion_mean = del_sum / cluster_count[:, None]

        features["cluster_profile"] = cluster_profile
        features["cluster_deletion_mean"] = cluster_deletion_mean

        return features


class MultimerCreateMsaFeat(FeatureCollatorBase):
    def __call__(self, features: dict[str, torch.Tensor], context: dict[str, Any]) -> dict[str, torch.Tensor]:
        msa_1hot = torch.nn.functional.one_hot(features["msa"], 23)
        deletion_matrix = features["deletion_matrix"]
        has_deletion = torch.clamp(deletion_matrix, min=0.0, max=1.0)[..., None]
        pi = torch.acos(torch.zeros(1, device=deletion_matrix.device)) * 2
        deletion_value = (torch.atan(deletion_matrix / 3.0) * (2.0 / pi))[..., None]

        deletion_mean_value = (torch.atan(features["cluster_deletion_mean"] / 3.0) * (2.0 / pi))[..., None]
        msa_feat = torch.cat(
            [msa_1hot, has_deletion, deletion_value, features["cluster_profile"], deletion_mean_value],
            dim=-1,
        )
        features["msa_feat"] = msa_feat
        return features
