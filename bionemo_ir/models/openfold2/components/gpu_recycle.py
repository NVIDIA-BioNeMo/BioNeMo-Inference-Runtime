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
"""On-device lazy per-recycle MSA feature builder for OpenFold2.

Eliminates CPU pre-stacking of ``max_recycling_iters + 1`` copies of ``msa_feat``
and ``cluster_profile`` (up to 6.69 GB per multimer target) by transporting compact
raw ``uint8``/``int16`` MSA tensors across Ray/process boundaries and materializing
each recycling iteration lazily on the model's device (CPU or CUDA) only for cycles
that actually execute before early stopping.
"""

from __future__ import annotations

import os
from typing import Any

import torch

from bionemo_ir.configs.base import BaseConfig
from bionemo_ir.data.features.rng import _feature_rng

from .feature_collators import (
    CropExtraMsa,
    DeleteExtraMsa,
    MakeFixedSize,
    MakeMaskedMsa,
    MakeMsaFeat,
    MultimerCreateMsaFeat,
    MultimerMakeMaskedMsa,
    MultimerNearestNeighborClusters,
    MultimerSampleMsa,
    NearestNeighborClusters,
    RandomCropToSize,
    SampleMsa,
    SelectFeat,
    SummarizeClusters,
)

LAZY_NUM_RECYCLES_COL = "of2_num_recycles"
LAZY_ENSEMBLE_SEED_COL = "of2_ensemble_seed"
LAZY_REQUEST_SEED_COL = "of2_request_seed"
LAZY_MAX_MSA_CLUSTERS_COL = "of2_max_msa_clusters"
LAZY_META_COLS = frozenset(
    {LAZY_NUM_RECYCLES_COL, LAZY_ENSEMBLE_SEED_COL, LAZY_REQUEST_SEED_COL, LAZY_MAX_MSA_CLUSTERS_COL}
)

_ENV_VAR = "BIOIR_OF2_GPU_RECYCLE"
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})

# Compact wire dtypes: restored once on the target device before recycling starts.
_COMPACT_RESTORE_DTYPE: dict[str, torch.dtype] = {
    "msa": torch.int64,
    "msa_mask": torch.float32,
    "msa_row_mask": torch.float32,
    "bert_mask": torch.float32,
    "deletion_matrix": torch.float32,
}


def gpu_recycle_enabled() -> bool:
    """Return True when OpenFold2 lazy GPU recycling is enabled (default: True)."""
    raw = os.environ.get(_ENV_VAR)
    if raw is None:
        return True
    return raw.strip().lower() not in _FALSE_VALUES


def pack_compact_of2_features(
    batch: dict[str, torch.Tensor],
    *,
    n_iter: int,
    ensemble_seed: int,
    random_seed: int,
    max_msa_clusters: int | None = None,
) -> dict[str, torch.Tensor]:
    """Pack raw OpenFold2 pre-recycle tensors into compact wire dtypes (~250x smaller for multimer)."""
    packed: dict[str, torch.Tensor] = {}
    for key, value in batch.items():
        if not isinstance(value, torch.Tensor):
            packed[key] = value
            continue
        if key == "msa" and value.dtype != torch.uint8:
            packed[key] = value.to(torch.uint8)
        elif key in ("msa_mask", "msa_row_mask", "bert_mask") and value.dtype != torch.uint8:
            packed[key] = value.to(torch.uint8)
        elif key == "deletion_matrix" and value.is_floating_point():
            max_val = float(value.max().item()) if value.numel() else 0.0
            min_val = float(value.min().item()) if value.numel() else 0.0
            if min_val >= 0.0 and max_val <= 32767.0 and torch.equal(value, value.trunc()):
                packed[key] = value.to(torch.int16)
            else:
                packed[key] = value
        else:
            packed[key] = value

    packed[LAZY_NUM_RECYCLES_COL] = torch.tensor(int(n_iter), dtype=torch.int64)
    packed[LAZY_ENSEMBLE_SEED_COL] = torch.tensor(int(ensemble_seed), dtype=torch.int64)
    packed[LAZY_REQUEST_SEED_COL] = torch.tensor(int(random_seed), dtype=torch.int64)
    if max_msa_clusters is not None:
        packed[LAZY_MAX_MSA_CLUSTERS_COL] = torch.tensor(int(max_msa_clusters), dtype=torch.int64)
    return packed


class _DeviceRequestRNG:
    """Minimal RNG holder providing a device-matched ``torch.Generator`` for ``_feature_rng``."""

    def __init__(self, device: torch.device, torch_seed: int) -> None:
        self.torch = torch.Generator(device=device)
        self.torch.manual_seed(int(torch_seed))


class OpenFold2CycleFeaturizer:
    """Lazily materializes one OpenFold2 recycling iteration at a time on ``device``."""

    def __init__(
        self,
        config: BaseConfig,
        feed_dict: dict[str, torch.Tensor],
        device: torch.device,
        *,
        monomer_keys: list[str],
        multimer_keys: list[str],
    ) -> None:
        if LAZY_MAX_MSA_CLUSTERS_COL in feed_dict:
            req_clusters = int(feed_dict[LAZY_MAX_MSA_CLUSTERS_COL].item())
            if req_clusters > 0 and req_clusters != getattr(config, "max_msa_clusters", req_clusters):
                config = config.model_copy(update={"max_msa_clusters": req_clusters})
        self.config = config
        self.device = device
        ensemble_seed = int(feed_dict[LAZY_ENSEMBLE_SEED_COL].item()) if LAZY_ENSEMBLE_SEED_COL in feed_dict else None
        request_seed = int(feed_dict[LAZY_REQUEST_SEED_COL].item()) if LAZY_REQUEST_SEED_COL in feed_dict else 0
        self._context: dict[str, Any] = {"ensemble_seed": ensemble_seed}
        self._rng = _DeviceRequestRNG(device=device, torch_seed=request_seed + 1)

        # Unpack compact wire dtypes onto the target device once.
        self._base: dict[str, torch.Tensor] = {}
        for key, value in feed_dict.items():
            if key in LAZY_META_COLS:
                continue
            if not isinstance(value, torch.Tensor):
                self._base[key] = value
                continue
            target_dtype = _COMPACT_RESTORE_DTYPE.get(key)
            if target_dtype is not None and value.dtype != target_dtype:
                self._base[key] = value.to(device=device, dtype=target_dtype)
            elif value.device != device:
                self._base[key] = value.to(device=device)
            else:
                self._base[key] = value

        if config.is_multimer:
            self._collators = [
                MultimerSampleMsa(config=config),
                MultimerMakeMaskedMsa(config=config),
                MultimerNearestNeighborClusters(config=config),
                MultimerCreateMsaFeat(config=config),
                SelectFeat(config=config, include_feats=multimer_keys),
                RandomCropToSize(config=config),
                MakeFixedSize(config=config),
            ]
        else:
            self._collators = [
                SampleMsa(config=config),
                MakeMaskedMsa(config=config),
                NearestNeighborClusters(config=config),
                SummarizeClusters(config=config),
                CropExtraMsa(config=config),
                DeleteExtraMsa(config=config),
                MakeMsaFeat(config=config),
                SelectFeat(config=config, include_feats=monomer_keys),
                RandomCropToSize(config=config),
                MakeFixedSize(config=config),
            ]

    def next_cycle(self) -> dict[str, torch.Tensor]:
        """Build the feature dict for the next recycling iteration on ``self.device``."""
        with _feature_rng(self._rng), torch.no_grad():
            batch = dict(self._base)
            for collator in self._collators:
                if collator.is_enabled():
                    batch = collator(batch, self._context)
        return batch
