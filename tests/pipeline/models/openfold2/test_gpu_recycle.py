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
"""Parity and compact wire-size tests for OpenFold2 lazy GPU recycling."""

from __future__ import annotations

import asyncio

import pytest
import torch

from bionemo_ir.data.schemas.basic import InputParsed, MSAParsed, PolymerParsed
from bionemo_ir.experimental.workflows.tasks.folding.stages.feature_generator_stage import FeatureGeneratorUDF
from bionemo_ir.experimental.workflows.tasks.folding.stages.tokenizer_stage import TokenizerUDF
from bionemo_ir.models.openfold2.components.feature_factory import (
    _MONOMER_FEATURE_KEYS,
    _MULTIMER_FEATURE_KEYS,
    FeatureFactory,
    MultimerFeatureFactory,
)
from bionemo_ir.models.openfold2.components.gpu_recycle import (
    LAZY_MAX_MSA_CLUSTERS_COL,
    LAZY_NUM_RECYCLES_COL,
    OpenFold2CycleFeaturizer,
    pack_compact_of2_features,
)
from bionemo_ir.models.openfold2.components.postprocessor import PostProcessor
from bionemo_ir.models.openfold2.components.tokenizer import MultimerTokenizer, Tokenizer
from bionemo_ir.models.openfold2.config import AlphaFold2_Multimer_1_Config, OpenFold2_PTM1_Config


def _run_prep(parsed: InputParsed, config, is_multimer: bool) -> dict[str, torch.Tensor]:
    tok_cls = MultimerTokenizer if is_multimer else Tokenizer
    fac_cls = MultimerFeatureFactory if is_multimer else FeatureFactory
    tok = tok_cls()
    cgs = {}
    for name, spec in tok.context_generator_specs.items():
        gen = spec.generator(config=config)
        gen.required_kwargs = spec.required_kwargs
        cgs[name] = gen
    transforms = [spec.transform(config=config, **spec.kwargs) for spec in tok.transform_specs]
    tok_udf = TokenizerUDF(
        compute_by_rows=True,
        drop_keys=None,
        expected_input_keys=["parsed"],
        update_row=True,
        context_generators=cgs,
        context_merger_func=tok.context_merger_func,
        transform_funcs=transforms,
    )
    tokenized = asyncio.run(tok_udf.udf_for_item({"parsed": parsed, "__record_id": "test"}))

    fac = fac_cls()
    gens = []
    for spec in fac.feature_generator_specs:
        g = spec.functor(config=config, **spec.kwargs)
        g.name = spec.name
        gens.append(g)
    cols = []
    for spec in fac.feature_collator_specs:
        c = spec.functor(config=config, **spec.kwargs)
        c.name = spec.name
        cols.append(c)
    fg_udf = FeatureGeneratorUDF(
        compute_by_rows=True,
        drop_keys=None,
        expected_input_keys=[],
        update_row=False,
        feature_generators=gens,
        features_merger_func=fac.features_merger_func,
        feature_collators=cols,
        pre_init=fac.pre_init,
        init_context={"random_seed": 42},
    )
    return asyncio.run(fg_udf.udf_for_item(tokenized))


def _tensor_bytes(feats: dict[str, torch.Tensor]) -> int:
    return sum(v.numel() * v.element_size() for v in feats.values() if isinstance(v, torch.Tensor))


@pytest.mark.parametrize("is_multimer", [False, True])
def test_compact_lazy_recycle_matches_cpu_schema_and_shrinks_payload(
    is_multimer: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    seq = "ACDEFGHIKLMNPQRSTVWY" * 2
    msa = MSAParsed(sequences=[seq] * 32, raw=[seq] * 32, descriptions=[f"s{i}" for i in range(32)])
    if is_multimer:
        parsed = InputParsed(
            input_id="multi_lazy",
            polymers=[PolymerParsed(chain_id=["A", "B"], sequence=seq, msas=[msa], paired_msas=None)],
        )
        config = AlphaFold2_Multimer_1_Config()
        config.max_recycling_iters = 5
        config.max_msa_clusters = 16
        config.max_extra_msa = 32
    else:
        parsed = InputParsed(
            input_id="mono_lazy",
            polymers=[PolymerParsed(chain_id="A", sequence=seq, msas=[msa])],
        )
        config = OpenFold2_PTM1_Config(max_recycling_iters=3, max_msa_clusters=16, max_extra_msa=32)

    monkeypatch.setenv("BIOIR_OF2_GPU_RECYCLE", "0")
    stacked = _run_prep(parsed, config, is_multimer=is_multimer)

    monkeypatch.setenv("BIOIR_OF2_GPU_RECYCLE", "1")
    compact = _run_prep(parsed, config, is_multimer=is_multimer)

    assert LAZY_NUM_RECYCLES_COL in compact
    assert int(compact[LAZY_NUM_RECYCLES_COL].item()) == config.max_recycling_iters + 1
    assert _tensor_bytes(compact) < _tensor_bytes(stacked) / 5

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    featurizer = OpenFold2CycleFeaturizer(
        config,
        compact,
        device=device,
        monomer_keys=_MONOMER_FEATURE_KEYS,
        multimer_keys=_MULTIMER_FEATURE_KEYS,
    )
    cycle0 = featurizer.next_cycle()

    # Every stacked model key must match shape and dtype on the target device.
    for key, val in stacked.items():
        if not isinstance(val, torch.Tensor):
            continue
        assert key in cycle0, f"Missing key {key} from lazy cycle output"
        assert cycle0[key].device.type == device.type
        assert cycle0[key].shape == val[..., 0].shape
        assert cycle0[key].dtype == val.dtype

    # Deterministic keys (aatype, seq_mask, residue_index, target_feat) must match bit-for-bit.
    for det_key in ("aatype", "seq_mask", "residue_index", "target_feat"):
        assert torch.equal(cycle0[det_key].cpu(), stacked[det_key][..., 0])

    # PostProcessor must handle compact 1-D residue_index / aatype / asym_id cleanly.
    n_res = compact["aatype"].shape[0]
    fake_out = {
        "plddt": torch.full((n_res,), 85.0),
        "final_atom_positions": torch.zeros((n_res, 37, 3)),
        "final_atom_mask": torch.ones((n_res, 37)),
        "ptm": torch.tensor(0.8),
    }
    folding_out = PostProcessor()(compact, fake_out)
    assert folding_out["residue_types"].shape == (n_res,)
    assert folding_out["residue_indices"].shape == (n_res,)


def test_pack_compact_of2_features_propagates_max_msa_clusters() -> None:
    packed = pack_compact_of2_features(
        {"aatype": torch.zeros(16, dtype=torch.int64)},
        n_iter=4,
        ensemble_seed=1,
        random_seed=42,
        max_msa_clusters=128,
    )
    assert LAZY_MAX_MSA_CLUSTERS_COL in packed
    assert int(packed[LAZY_MAX_MSA_CLUSTERS_COL].item()) == 128

    model_cfg = AlphaFold2_Multimer_1_Config()
    assert model_cfg.max_msa_clusters == 508
    featurizer = OpenFold2CycleFeaturizer(
        model_cfg,
        packed,
        device=torch.device("cpu"),
        monomer_keys=[],
        multimer_keys=[],
    )
    assert featurizer.config.max_msa_clusters == 128
    assert model_cfg.max_msa_clusters == 508
