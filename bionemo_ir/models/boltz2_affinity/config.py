# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Configuration models for Boltz-2 Affinity."""

from bionemo_ir.configs import BaseConfig
from bionemo_ir.hubs.support_matrix import ScoringSupportMatrix as ScoreSupMat
from bionemo_ir.models.boltz2.config import Boltz2Config, TrunkConfig, _Default


class AffinityModuleConfig(BaseConfig):
    token_s: int = _Default.token_s
    token_z: int = _Default.token_z
    num_dist_bins: int = 64
    max_dist: int = 22
    pairformer_num_blocks: int = 8
    pairwise_head_width: int = 32
    pairwise_num_heads: int = 4


class AffinityEnsembleConfig(AffinityModuleConfig):
    module1: AffinityModuleConfig = AffinityModuleConfig(pairformer_num_blocks=8)
    module2: AffinityModuleConfig = AffinityModuleConfig(pairformer_num_blocks=4)


class Boltz2AffinityConfig(Boltz2Config):
    # The affinity checkpoint (boltz2_aff.ckpt) has no template_module weights,
    # so keep the template module off for affinity (avoid random-init weights).
    trunk: TrunkConfig = TrunkConfig(use_templates_v2=False)
    affinity: AffinityEnsembleConfig = AffinityEnsembleConfig()
    affinity_mw_correction: bool = False


PRETRAINED_CONFIG_REGISTRY = {
    ScoreSupMat.Boltz2Affinity: Boltz2AffinityConfig,
}
