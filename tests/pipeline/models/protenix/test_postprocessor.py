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

import math
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from bionemo_ir.data.features.atom import encode_atom_name_chars_one_hot
from bionemo_ir.experimental.workflows.conformance import payload_equal
from bionemo_ir.models.protenix.components.postprocessor import PostProcessor

_NAN = float("nan")


def _sampled_inputs(scores: list[float], batched: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    """Four single-atom tokens in two chains and one sample per ranking score, each sample with values of its own.

    ``batched`` gives the coordinates a leading batch axis, ``(1, S, N, 3)`` in place of ``(S, N, 3)``.
    """
    num_tokens, num_samples = 4, len(scores)
    generator = torch.Generator().manual_seed(0)
    batch = {
        "atom_mask": torch.ones(1, num_tokens),
        "token_mask": torch.ones(1, num_tokens),
        "atom_to_token_idx": torch.arange(num_tokens)[None],
        "ref_atom_name_chars": encode_atom_name_chars_one_hot(["N", "CA", "C", "O"])[None],
        "ref_element": F.one_hot(torch.full((1, num_tokens), 5), 128),
        "restype": F.one_hot(torch.zeros(1, num_tokens, dtype=torch.long), 32),
        "residue_index": torch.arange(num_tokens)[None],
        "asym_id": torch.tensor([[0, 0, 1, 1]]),
        "token_resnames": ["ALA"] * num_tokens,
        "token_mol_types": [0] * num_tokens,
    }
    coordinate = torch.randn(num_samples, num_tokens, 3, generator=generator) * 5
    output = {
        "coordinate": coordinate[None] if batched else coordinate,
        "summary_confidence": [
            {
                "ptm": torch.rand((), generator=generator),
                "iptm": torch.rand((), generator=generator),
                "has_clash": torch.tensor(0.0),
                "ranking_score": torch.tensor(score),
            }
            for score in scores
        ],
        "full_data": [
            {
                "atom_plddt": torch.rand(num_tokens, generator=generator),
                "token_pair_pae": torch.rand(num_tokens, num_tokens, generator=generator) * 30,
            }
            for _ in scores
        ],
    }
    return batch, output


def _only(output: dict[str, Any], index: int) -> dict[str, Any]:
    """``output`` restricted to sample ``index``."""
    coordinate = output["coordinate"]
    return {
        "coordinate": coordinate[:, index : index + 1] if coordinate.ndim == 4 else coordinate[index : index + 1],
        "summary_confidence": output["summary_confidence"][index : index + 1],
        "full_data": output["full_data"][index : index + 1],
    }


@pytest.mark.parametrize("batched", [False, True], ids=["coordinate-SN3", "coordinate-1SN3"])
@pytest.mark.parametrize("scores", [pytest.param([0.2], id="S1"), pytest.param([0.2, 0.9, 0.4], id="S3")])
def test_samples_are_every_sample_best_first(scores: list[float], batched: bool) -> None:
    batch, output = _sampled_inputs(scores, batched)
    postprocessor = PostProcessor()

    records = postprocessor.samples(batch, output)

    order = [0] if len(scores) == 1 else [1, 2, 0]
    assert len(records) == len(scores)
    assert payload_equal(records[0], postprocessor(batch, output))
    for record, index in zip(records, order, strict=True):
        # What __call__ returns for that sample alone.
        assert payload_equal(record, postprocessor(batch, _only(output, index)))


@pytest.mark.parametrize(
    ("scores", "order"),
    [
        pytest.param([0.5, 0.5, 0.5], [0, 1, 2], id="ties-to-the-lower-index"),
        pytest.param([0.4, 0.9, 0.9], [1, 2, 0], id="tied-best"),
        # max() skips a NaN that is not first, so the finite best leads and the NaN scores come last.
        pytest.param([0.2, _NAN, 0.4], [2, 0, 1], id="nan-after-finite"),
        # A NaN first is never beaten by max(): __call__ selects it and it stays first.
        pytest.param([_NAN, 0.3, 0.1], [0, 1, 2], id="nan-pick-stays-first"),
        pytest.param([_NAN, _NAN, 0.1], [0, 2, 1], id="nan-pick-finite-nan"),
    ],
)
def test_samples_order_breaks_ties_low_and_puts_nan_scores_last(scores: list[float], order: list[int]) -> None:
    batch, output = _sampled_inputs(scores)
    postprocessor = PostProcessor()

    records = postprocessor.samples(batch, output)

    assert len(records) == len(scores)
    assert payload_equal(records[0], postprocessor(batch, output))
    for record, index in zip(records, order, strict=True):
        assert payload_equal(record, postprocessor(batch, _only(output, index)))


@pytest.mark.parametrize("compact", [True, False])
def test_af3_ranking_uses_protenix_clash_and_optional_gpde(compact: bool) -> None:
    batch, output = _sampled_inputs([0.9, 0.7, 0.3], batched=True)
    for i, summary in enumerate(output["summary_confidence"]):
        summary.update(ptm=0.5, iptm=0.8, has_clash=float(i == 0))
        if not compact:
            summary["gpde"] = torch.tensor(2.0 + i)
    native = PostProcessor()(batch, output)
    assert "sample_index" not in native
    af3 = PostProcessor({"ranking": "af3"})
    records = af3.samples(batch, output)
    assert payload_equal(af3(batch, output), records[0])
    assert [r["sample_index"] for r in records] == [1, 2, 0]
    assert [r["ranking_score"] for r in records] == pytest.approx([0.74, 0.74, -99.26])
    assert [r["has_clash"] for r in records] == [0, 0, 1]
    if compact:
        assert all(math.isnan(r["gpde"]) for r in records)
    else:
        assert [r["gpde"] for r in records] == [3, 4, 2]
    assert output["summary_confidence"][0]["ranking_score"] == pytest.approx(0.9)


def test_af3_monomer_uses_ptm_without_overwriting_native_iptm() -> None:
    batch, output = _sampled_inputs([0.8, 0.5])
    batch["asym_id"].zero_()
    output["summary_confidence"][0].update(ptm=0.25, iptm=0.0)
    output["summary_confidence"][1].update(ptm=0.75, iptm=0.0)
    assert PostProcessor()(batch, output)["ptm"] == 0.25
    best = PostProcessor({"ranking": "af3"})(batch, output)
    assert best["sample_index"] == 1
    assert best["ranking_score"] == 0.75
    assert best["iptm"] == 0.0


def test_af3_decodes_only_the_first_winner_on_a_plddt_tie() -> None:
    batch, output = _sampled_inputs([0.9, 0.5, 0.3])
    # Averaging over atoms would favor sample 0. The fallback weights each token equally.
    batch["atom_to_token_idx"] = torch.tensor([[0, 0, 1, 2]])
    for i, summary in enumerate(output["summary_confidence"]):
        summary["ptm"] = _NAN
        output["full_data"][i]["atom_plddt"] = torch.tensor([0.9, 0.9, 0.1, 0.1] if i == 0 else [0.1, 0.1, 0.7, 0.7])
    processor = PostProcessor({"ranking": "af3"})
    with patch.object(processor, "_record", wraps=processor._record) as decode:
        best = processor(batch, output)
        decode.assert_called_once_with(batch, output, 1)
        decode.reset_mock()
        records = processor.samples(batch, output)
        assert decode.call_count == 3
    assert [record["sample_index"] for record in records] == [1, 2, 0]
    assert payload_equal(best, records[0])
