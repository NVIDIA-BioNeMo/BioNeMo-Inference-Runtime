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
"""rfd4_pair_init broadcast static pair inputs and builder deduplication."""

from dataclasses import replace

import pytest
import torch

from bionemo_ir._torch.modules.rfproteina.representation_builder import (
    CONDITION_INDEX_GROUP,
    RFProteinaRepresentationBuilder,
    StaticTrackParts,
)
from bionemo_ir.dsl_kernels.triton.rfd4_pair_init import rfd4_pair_init
from bionemo_ir.models.rfproteina.config import RFProteinaRepresentationConfig, RFProteinaTrunkConfig

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _kernel_inputs(
    batch: int,
    tokens: int,
    channels: int = 64,
    *,
    layer_norm: bool = False,
    self_conditioned: bool = False,
    seed: int = 7,
):
    torch.manual_seed(seed)
    device = torch.device("cuda")
    bins, orders, paths, num_scalars = 16, 4, 6, 5
    coords = torch.randn(batch, tokens, 3, device=device)
    classes_1 = torch.stack(
        (
            torch.randint(-1, orders, (1, tokens, tokens), device=device, dtype=torch.int32),
            torch.randint(0, paths, (1, tokens, tokens), device=device, dtype=torch.int32),
        ),
        dim=-1,
    )
    scalars_1 = torch.randn(1, tokens, tokens, num_scalars, device=device)
    mask = torch.ones(batch, tokens, device=device, dtype=torch.bool)
    mask[0, -2:] = False
    if batch > 1:
        mask[-1, -5:] = False
    edges = torch.linspace(0.2, 2.5, bins - 1, device=device)
    weights = (
        torch.randn(bins, channels, device=device) * 0.2,
        torch.randn(orders, channels, device=device) * 0.2,
        torch.randn(paths, channels, device=device) * 0.2,
        torch.randn(num_scalars, channels, device=device) * 0.2,
    )
    norm_weight = 1.0 + 0.1 * torch.randn(channels, device=device)
    norm_bias = 0.1 * torch.randn(channels, device=device) if layer_norm else None
    scale = torch.randn(batch, channels, device=device)
    bias = torch.randn(batch, channels, device=device)
    conditioned = None
    if self_conditioned:
        conditioned = (
            torch.randn(batch, tokens, 3, device=device),
            torch.tensor([float(i % 2) for i in range(batch)], device=device),
            torch.randn(bins, channels, device=device) * 0.2,
        )
    return coords, classes_1, scalars_1, mask, edges, weights, norm_weight, norm_bias, scale, bias, conditioned


@pytest.mark.parametrize("layer_norm", [False, True])
@pytest.mark.parametrize("self_conditioned", [False, True])
@pytest.mark.parametrize("padded_out", [False, True])
def test_rfd4_pair_init_broadcast_static_inputs_are_bit_identical(
    layer_norm: bool, self_conditioned: bool, padded_out: bool
) -> None:
    """Batch-0 broadcast [1, N, N, *] and stride-0 expanded static inputs match dense [B, N, N, *] exactly."""
    batch, tokens, channels = 4, 29, 64
    (
        coords,
        classes_1,
        scalars_1,
        mask,
        edges,
        weights,
        norm_weight,
        norm_bias,
        scale,
        bias,
        conditioned,
    ) = _kernel_inputs(batch, tokens, channels, layer_norm=layer_norm, self_conditioned=self_conditioned)
    classes_b = classes_1.expand(batch, -1, -1, -1).contiguous()
    scalars_b = scalars_1.expand(batch, -1, -1, -1).contiguous()

    def make_out():
        if not padded_out:
            return None
        padded = 40
        return (
            torch.full((batch, padded, padded, channels), 7.0, device=coords.device, dtype=torch.bfloat16),
            torch.full((batch, padded, padded, channels), 9.0, device=coords.device, dtype=torch.bfloat16),
        )

    out_dense = make_out()
    expected = rfd4_pair_init(
        coords,
        classes_b,
        scalars_b,
        mask,
        edges,
        weights,
        norm_weight,
        norm_bias,
        scale,
        bias,
        norm_eps=1e-5,
        adaln_eps=1e-6,
        out_dtype=torch.bfloat16,
        self_conditioning=conditioned,
        out=out_dense,
    )

    for classes_in, scalars_in in (
        (classes_1, scalars_1),
        (classes_1.expand(batch, -1, -1, -1), scalars_1.expand(batch, -1, -1, -1)),
        (classes_1, scalars_b),
        (classes_b, scalars_1),
    ):
        out_bcast = make_out()
        actual = rfd4_pair_init(
            coords,
            classes_in,
            scalars_in,
            mask,
            edges,
            weights,
            norm_weight,
            norm_bias,
            scale,
            bias,
            norm_eps=1e-5,
            adaln_eps=1e-6,
            out_dtype=torch.bfloat16,
            self_conditioning=conditioned,
            out=out_bcast,
        )
        assert torch.equal(actual, expected)
        if out_dense is not None and out_bcast is not None:
            assert torch.equal(out_bcast[0], out_dense[0])
            assert torch.equal(out_bcast[1], out_dense[1])


def test_rfd4_pair_init_heterogeneous_static_inputs_match_per_design_calls() -> None:
    """Per-design distinct classes and scalars (dense and mixed broadcast layouts) match single-design calls."""
    batch, tokens, channels = 4, 21, 64
    (
        coords,
        classes_1,
        scalars_1,
        mask,
        edges,
        weights,
        norm_weight,
        norm_bias,
        scale,
        bias,
        conditioned,
    ) = _kernel_inputs(batch, tokens, channels, layer_norm=True, self_conditioned=True)
    gen = torch.Generator(device=coords.device).manual_seed(99)
    orders, paths, num_scalars = weights[1].shape[0], weights[2].shape[0], weights[3].shape[0]
    classes_het = torch.stack(
        [
            torch.randint(-1, orders, (batch, tokens, tokens), generator=gen, device=coords.device, dtype=torch.int32),
            torch.randint(0, paths, (batch, tokens, tokens), generator=gen, device=coords.device, dtype=torch.int32),
        ],
        dim=-1,
    )
    scalars_het = torch.randn(
        batch, tokens, tokens, num_scalars, generator=gen, device=coords.device, dtype=torch.float32
    )

    for classes_in, scalars_in in (
        (classes_het, scalars_het),
        (classes_1, scalars_het),
        (classes_het, scalars_1),
    ):
        batched = rfd4_pair_init(
            coords,
            classes_in,
            scalars_in,
            mask,
            edges,
            weights,
            norm_weight,
            norm_bias,
            scale,
            bias,
            norm_eps=1e-5,
            adaln_eps=1e-6,
            out_dtype=torch.bfloat16,
            self_conditioning=conditioned,
        )
        per_design = []
        for b in range(batch):
            cond_b = (
                None if conditioned is None else (conditioned[0][b : b + 1], conditioned[1][b : b + 1], conditioned[2])
            )
            cls_b = classes_in[0:1] if classes_in.shape[0] == 1 else classes_in[b : b + 1]
            scl_b = scalars_in[0:1] if scalars_in.shape[0] == 1 else scalars_in[b : b + 1]
            per_design.append(
                rfd4_pair_init(
                    coords[b : b + 1],
                    cls_b,
                    scl_b,
                    mask[b : b + 1],
                    edges,
                    weights,
                    norm_weight,
                    norm_bias,
                    scale[b : b + 1],
                    bias[b : b + 1],
                    norm_eps=1e-5,
                    adaln_eps=1e-6,
                    out_dtype=torch.bfloat16,
                    self_conditioning=cond_b,
                )
            )
        assert torch.equal(batched, torch.cat(per_design, dim=0))


def test_rfd4_pair_init_rejects_mismatched_static_shapes() -> None:
    """Batch sizes other than 1 or B and wrong channel counts fail loudly."""
    (
        coords,
        classes_1,
        scalars_1,
        mask,
        edges,
        weights,
        norm_weight,
        norm_bias,
        scale,
        bias,
        _,
    ) = _kernel_inputs(4, 16, 32)
    kwargs = {"norm_eps": 1e-5, "adaln_eps": 1e-6, "out_dtype": torch.bfloat16}
    with pytest.raises(ValueError, match="classes must have shape"):
        rfd4_pair_init(
            coords,
            classes_1.expand(2, -1, -1, -1).contiguous(),
            scalars_1,
            mask,
            edges,
            weights,
            norm_weight,
            norm_bias,
            scale,
            bias,
            **kwargs,
        )
    with pytest.raises(ValueError, match="scalars must have shape"):
        rfd4_pair_init(
            coords,
            classes_1,
            scalars_1.expand(3, -1, -1, -1).contiguous(),
            mask,
            edges,
            weights,
            norm_weight,
            norm_bias,
            scale,
            bias,
            **kwargs,
        )
    with pytest.raises(ValueError, match="classes must have 2 channels"):
        rfd4_pair_init(
            coords,
            classes_1[..., :1],
            scalars_1,
            mask,
            edges,
            weights,
            norm_weight,
            norm_bias,
            scale,
            bias,
            **kwargs,
        )


def test_representation_builder_deduplicates_uniform_static_pair_features() -> None:
    """Uniform static target features store [1, N, N, *] in _PairFeatures while heterogeneous batches stay [B, N, N, *]."""
    device = torch.device("cuda")
    batch, tokens = 4, 21
    trunk = RFProteinaTrunkConfig(
        token_dim=32,
        pair_dim=32,
        condition_dim=16,
        latent_dim=4,
        num_layers=2,
        num_heads=4,
        dtype="bfloat16",
    )
    config = RFProteinaRepresentationConfig(
        input_schema="sequence_probability",
        latent_dim=4,
        dtype="bfloat16",
        pair_adaln_dtype="bfloat16",
    )
    builder = RFProteinaRepresentationBuilder(config, trunk).to(device).eval()

    mask = torch.ones(batch, tokens, device=device, dtype=torch.bool)
    mask[:, -3:] = False
    index_group_1 = torch.zeros(1, tokens, device=device, dtype=torch.long)
    molecule_1 = torch.zeros(1, tokens, device=device, dtype=torch.long)
    path_1 = torch.randint(0, config.token_bond_path_bins, (1, tokens, tokens), device=device, dtype=torch.long)
    bond_1 = torch.randint(0, config.num_bond_orders, (1, tokens, tokens), device=device, dtype=torch.long)
    bond_mask_1 = (bond_1 > 0).float()

    uniform_static = {
        CONDITION_INDEX_GROUP: index_group_1.expand(batch, -1).contiguous(),
        "molecule_iid": molecule_1.expand(batch, -1).contiguous(),
        "token_bond_path_length": path_1.expand(batch, -1, -1).contiguous(),
        "bond_order": bond_1.expand(batch, -1, -1).contiguous(),
        "bond_mask": bond_mask_1.expand(batch, -1, -1).contiguous(),
    }
    uniform_features = builder._pair_features(uniform_static, mask)
    assert uniform_features.classes.shape == (1, tokens, tokens, 2)
    assert uniform_features.scalars.shape == (1, tokens, tokens, 8)

    hetero_static = {k: v.clone() for k, v in uniform_static.items()}
    hetero_static["molecule_iid"][1, 0] = 1
    hetero_features = builder._pair_features(hetero_static, mask)
    assert hetero_features.classes.shape == (batch, tokens, tokens, 2)
    assert hetero_features.scalars.shape == (batch, tokens, tokens, 8)

    # Comparing batch-0 broadcast against dense per-design features must be bit-identical.
    state = {"bb_ca": torch.randn(batch, tokens, 3, device=device)}
    time = torch.randn(batch, builder.pair_condition_projection.in_features, device=device)
    dense_uniform = uniform_features._replace(
        classes=uniform_features.classes.expand(batch, -1, -1, -1).contiguous(),
        scalars=uniform_features.scalars.expand(batch, -1, -1, -1).contiguous(),
    )
    dummy = StaticTrackParts(
        valid=mask.unsqueeze(-1).bfloat16(),
        single_static=torch.empty(0, device=device),
        chirality=None,
        chiral_frames=None,
        centroid=None,
        coordinate_groups=None,
        cath=None,
        pair_features=uniform_features,
    )
    with torch.inference_mode():
        got = builder._pair(dummy, state, time, {}, False)
        want = builder._pair(replace(dummy, pair_features=dense_uniform), state, time, {}, False)
    assert torch.equal(got, want)
