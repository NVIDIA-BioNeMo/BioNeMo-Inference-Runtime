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
"""Feature collator for Boltz-2 Affinity."""

from __future__ import annotations

from typing import Any

import torch

from bionemo_ir.models.boltz2.components.feature_collators import Boltz2FinalFeatureCollator


class Boltz2AffinityFinalFeatureCollator(Boltz2FinalFeatureCollator):
    """Collate Boltz-2 Affinity features with batch dim on tensors except scalar ``affinity_mw``."""

    def __call__(self, features: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        mw = features.pop("affinity_mw", None)
        collated = super().__call__(features, context)
        if mw is not None:
            collated["affinity_mw"] = mw if isinstance(mw, torch.Tensor) else torch.tensor([float(mw)])
        return collated
