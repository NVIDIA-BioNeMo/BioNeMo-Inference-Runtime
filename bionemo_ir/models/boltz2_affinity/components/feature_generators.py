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
"""Feature generators for Boltz-2 Affinity."""

from __future__ import annotations

from typing import Any

import torch

from bionemo_ir.experimental.workflows.components import FeatureGeneratorBase
from bionemo_ir.models.boltz2.components.feature_generators import (
    Boltz2ChainConstraintFeatureGenerator,
    Boltz2ContactConstraintFeatureGenerator,
    Boltz2EnsembleFeatureGenerator,
    Boltz2ResidueConstraintFeatureGenerator,
    _row,
)
from bionemo_ir.models.boltz2_affinity.const import max_msa_seqs, max_paired_seqs

from .featurizer import (
    load_dummy_templates_features,
    process_affinity_atom_features,
    process_affinity_msa_features,
    process_affinity_token_features,
)


class Boltz2AffinityTokenFeatureGenerator(FeatureGeneratorBase):
    """Build token features using upstream affinity default ``override_method='other'``."""

    def __call__(self, batch: dict[str, torch.Tensor], context: dict[str, Any]) -> dict[str, torch.Tensor]:
        del batch
        row = _row(context)
        options = row.get("inference_options") or {}
        return process_affinity_token_features(
            row["tokens"],
            row["token_bonds"],
            row["structure"],
            override_method="other",
            max_tokens=None,
            pocket_constraints=options.get("pocket_constraints"),
            contact_constraints=options.get("contact_constraints"),
        )


class Boltz2AffinityAtomFeatureGenerator(FeatureGeneratorBase):
    """Build crop-aware atom features from ``tokens`` and ``structure``."""

    def __call__(self, batch: dict[str, torch.Tensor], context: dict[str, Any]) -> dict[str, torch.Tensor]:
        row = _row(context)
        return process_affinity_atom_features(
            row["structure"],
            row["tokens"],
            row["molecules"],
            ensemble_ref_idxs=batch["ensemble_ref_idxs"],
            max_tokens=None,
        )


class Boltz2AffinityMsaFeatureGenerator(FeatureGeneratorBase):
    """Build crop-aware MSA feature tensors for the trunk."""

    def __call__(self, batch: dict[str, torch.Tensor], context: dict[str, Any]) -> dict[str, torch.Tensor]:
        del batch
        row = _row(context)
        return process_affinity_msa_features(
            row["tokens"],
            row["structure"],
            msa_parsed_per_chain=row.get("msa_parsed_per_chain"),
            paired_msa_per_chain=row.get("paired_msa_per_chain"),
            max_seqs=max_msa_seqs,
            max_paired=max_paired_seqs,
            max_tokens=None,
            affinity=False,
        )


class Boltz2AffinityProfileFeatureGenerator(FeatureGeneratorBase):
    """Build single-sequence ``profile_affinity`` and ``deletion_mean_affinity`` features."""

    def __call__(self, batch: dict[str, torch.Tensor], context: dict[str, Any]) -> dict[str, torch.Tensor]:
        del batch
        row = _row(context)
        return process_affinity_msa_features(
            row["tokens"],
            row["structure"],
            msa_parsed_per_chain=row.get("msa_parsed_per_chain"),
            paired_msa_per_chain=row.get("paired_msa_per_chain"),
            max_seqs=1,
            max_paired=1,
            max_tokens=None,
            affinity=True,
        )


class Boltz2AffinityTemplateFeatureGenerator(FeatureGeneratorBase):
    """Emit dummy template features (``Boltz2AffinityConfig`` disables ``TemplateV2Module``)."""

    def __call__(self, batch: dict[str, torch.Tensor], context: dict[str, Any]) -> dict[str, torch.Tensor]:
        del context
        num_tok = batch["token_index"].shape[0]
        feats = load_dummy_templates_features(1, num_tok)
        feats["has_templates"] = torch.tensor(False)
        return feats


class Boltz2AffinityMwFeatureGenerator(FeatureGeneratorBase):
    """Emit scalar ``affinity_mw`` tensor computed from the binder ligand."""

    def __call__(self, batch: dict[str, torch.Tensor], context: dict[str, Any]) -> dict[str, torch.Tensor]:
        del batch
        row = _row(context)
        mw = float(row.get("affinity_mw") or 0.0)
        return {"affinity_mw": torch.tensor([mw], dtype=torch.float32)}


__all__ = [
    "Boltz2AffinityAtomFeatureGenerator",
    "Boltz2AffinityMsaFeatureGenerator",
    "Boltz2AffinityMwFeatureGenerator",
    "Boltz2AffinityProfileFeatureGenerator",
    "Boltz2AffinityTemplateFeatureGenerator",
    "Boltz2AffinityTokenFeatureGenerator",
    "Boltz2ChainConstraintFeatureGenerator",
    "Boltz2ContactConstraintFeatureGenerator",
    "Boltz2EnsembleFeatureGenerator",
    "Boltz2ResidueConstraintFeatureGenerator",
]
