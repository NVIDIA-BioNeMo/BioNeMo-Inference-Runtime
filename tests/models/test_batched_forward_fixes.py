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
"""Regression tests for B > 1 model-layer fixes across Boltz-2, OpenFold3, and Protenix-v2."""

from __future__ import annotations

import pytest
import torch

from bionemo_ir._torch.layers.transformers.template_pair import TemplatePairStack
from bionemo_ir.models.protenix.modeling import Protenix


@pytest.mark.skipif(not torch.cuda.is_available(), reason="TemplatePairStack uses CUDA fused LayerNorm")
def test_template_pair_stack_preserves_5d_shape_for_b_gt_1() -> None:
    device = torch.device("cuda")
    stack = (
        TemplatePairStack(
            c_t=16,
            c_hidden_tri_att=8,
            c_hidden_tri_mul=16,
            no_heads=2,
            no_blocks=2,
            pair_transition_n=2,
            tri_mul_first=True,
            dtype=torch.float32,
            triangle_attn_backend="VANILLA",
        )
        .to(device)
        .eval()
    )
    t = torch.randn(2, 1, 8, 8, 16, device=device)
    mask = torch.ones(2, 1, 8, 8, device=device)
    with torch.inference_mode():
        out = stack(t=t, mask=mask)
    assert out.shape == (2, 1, 8, 8, 16)


def test_protenix_trim_confidence_helpers_slice_padded_dims() -> None:
    batch = {
        "asym_id": torch.zeros(1, 16, dtype=torch.long),
        "token_mask": torch.ones(1, 16),
        "atom_mask": torch.ones(1, 48),
        "atom_to_token_idx": torch.zeros(1, 48, dtype=torch.long),
        "pair_mask": torch.ones(1, 16, 16),
    }
    held = {
        "s_inputs": torch.zeros(1, 16, 32),
        "s": torch.zeros(1, 16, 32),
        "z": torch.zeros(1, 16, 16, 16),
    }
    tb = Protenix._trim_confidence_batch(batch, n_tok=10, n_atom=30, full_tok=16, full_atom=48)
    th = Protenix._trim_confidence_held(held, n_tok=10, full_tok=16)
    assert tb["asym_id"].shape == (1, 10)
    assert tb["atom_mask"].shape == (1, 30)
    assert tb["pair_mask"].shape == (1, 10, 10)
    assert th["s"].shape == (1, 10, 32)
    assert th["z"].shape == (1, 10, 10, 16)
