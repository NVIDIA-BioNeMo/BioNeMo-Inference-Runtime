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

from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from bionemo_ir._torch.utils.ranking import compute_gpde
from bionemo_ir.configs.base import PostProcessorConfig as BasePostProcessorConfig
from bionemo_ir.data.writers.cif_writer import CIFWriter
from bionemo_ir.experimental.workflows.conformance import payload_equal
from bionemo_ir.models.openfold3.components.common import encode_atom_name_chars_one_hot
from bionemo_ir.models.openfold3.components.feature_collators import OpenFold3FinalFeatureCollator
from bionemo_ir.models.openfold3.components.postprocessor import PostProcessor, PostProcessorConfig
from bionemo_ir.models.openfold3.const import NUM_RESTYPE_CLASSES, UNK_IDX
from tests.common.test_utils.synthetic_folding_outputs import of3_mappings


def test_atp_identity_survives_collation_postprocessing_and_cif(tmp_path: Path) -> None:
    """An atomized CCD ligand must not fall back to UNK after featurization."""
    atom_names = [
        "PG",
        "O1G",
        "O2G",
        "O3G",
        "PB",
        "O1B",
        "O2B",
        "O3B",
        "PA",
        "O1A",
        "O2A",
        "O3A",
        "O5'",
        "C5'",
        "C4'",
        "O4'",
        "C3'",
        "O3'",
        "C2'",
        "O2'",
        "C1'",
        "N9",
        "C8",
        "N7",
        "C5",
        "C6",
        "N6",
        "N1",
        "C2",
        "N3",
        "C4",
    ]
    num_tokens = len(atom_names)
    features = {
        "token_mask": torch.ones(num_tokens),
        "atom_mask": torch.ones(num_tokens),
        "atom_to_token_index": torch.arange(num_tokens),
        "ref_atom_name_chars": encode_atom_name_chars_one_hot(atom_names),
        "restype": F.one_hot(
            torch.full((num_tokens,), UNK_IDX),
            num_classes=NUM_RESTYPE_CLASSES,
        ),
        "residue_index": torch.ones(num_tokens, dtype=torch.int32),
        "asym_id": torch.ones(num_tokens, dtype=torch.int32),
    }
    context = {
        "_row": {
            "structure": {
                "token_resnames": ["ATP"] * num_tokens,
                "token_mol_types": [3] * num_tokens,
            }
        }
    }

    batch = OpenFold3FinalFeatureCollator(config=None)(features, context)
    result = PostProcessor(config=None)(
        batch,
        {"atom_positions_predicted": torch.zeros(1, num_tokens, 3)},
    )

    assert batch["token_resnames"] == ["ATP"] * num_tokens
    assert result["residue_names"] == ["ATP"] * num_tokens
    np.testing.assert_array_equal(result["mol_types"], np.full(num_tokens, 3))
    assert int(result["atom_mask"].sum()) == num_tokens

    res_type_mapping, atom_type_mapping = of3_mappings()
    writer = CIFWriter(
        output_path=str(tmp_path / "atp.cif"),
        res_type_mapping=res_type_mapping,
        atom_type_mapping=atom_type_mapping,
    )
    cif = writer.write(result)
    hetatm_lines = [line for line in cif.splitlines() if line.startswith("HETATM")]

    assert len(hetatm_lines) == num_tokens
    assert all("ATP" in line.split() for line in hetatm_lines)
    assert all("UNK" not in line.split() for line in hetatm_lines)
    assert "_chem_comp.id" in cif
    assert "ATP non-polymer" in cif
    assert "_pdbx_entity_nonpoly.comp_id" in cif
    assert "'Non-polymer ligand subunit' ATP" in cif
    assert " ATP 1 1 1 ATP " in cif


def _sampled_inputs(bins: list[int | None], confidence: str = "compact") -> tuple[dict[str, Any], dict[str, Any]]:
    """A four-atom ligand and one diffusion sample per entry of ``bins``, whose pLDDT peaks at that bin.

    The last atom of a sample peaks at the mirror bin ``49 - bin``, so that the mean, the minimum and the maximum
    over a sample's atoms rank the samples differently. A ``None`` fills the sample's pLDDT logits with NaN.
    ``confidence`` picks the pTM and PAE the head emits: ``"compact"`` reduced on its device, or ``"logits"`` for
    the postprocessor to reduce.
    """
    atom_names = ["PG", "O1G", "C1'", "N9"]
    num_tokens, num_samples = len(atom_names), len(bins)
    generator = torch.Generator().manual_seed(0)
    batch = {
        "token_mask": torch.ones(1, num_tokens),
        "atom_mask": torch.ones(1, num_tokens),
        "atom_to_token_index": torch.arange(num_tokens)[None],
        "ref_atom_name_chars": encode_atom_name_chars_one_hot(atom_names)[None],
        "restype": F.one_hot(torch.full((num_tokens,), UNK_IDX), num_classes=NUM_RESTYPE_CLASSES)[None],
        "residue_index": torch.ones(1, num_tokens, dtype=torch.int32),
        "asym_id": torch.tensor([[1, 1, 2, 2]], dtype=torch.int32),
        "token_resnames": ["ATP"] * num_tokens,
        "token_mol_types": np.full(num_tokens, 3, dtype=np.int64),
    }
    plddt_logits = torch.zeros(1, num_samples, num_tokens, 50)
    for index, peak in enumerate(bins):
        if peak is None:
            plddt_logits[0, index] = float("nan")
        else:
            plddt_logits[0, index, :-1, peak] = 20.0
            plddt_logits[0, index, -1, 49 - peak] = 20.0
    output = {
        "atom_positions_predicted": torch.randn(1, num_samples, num_tokens, 3, generator=generator) * 5,
        "plddt_logits": plddt_logits,
    }
    if confidence == "compact":
        output["pae"] = torch.rand(1, num_samples, num_tokens, num_tokens, generator=generator) * 30
        output["ptm"] = torch.rand(1, num_samples, generator=generator)
        output["iptm"] = torch.rand(1, num_samples, generator=generator)
    else:
        output["pae_logits"] = torch.randn(1, num_samples, num_tokens, num_tokens, 64, generator=generator) * 2
        output["valid_frame_mask"] = torch.ones(1, num_samples, num_tokens)
    return batch, output


def _only(output: dict[str, Any], index: int) -> dict[str, Any]:
    """``output`` restricted to sample ``index``."""
    return {key: value[:, index : index + 1] for key, value in output.items()}


@pytest.mark.parametrize("confidence", ["compact", "logits"])
@pytest.mark.parametrize("bins", [pytest.param([30], id="S1"), pytest.param([10, 40, 25], id="S3")])
def test_samples_are_every_sample_best_first(bins: list[int], confidence: str) -> None:
    batch, output = _sampled_inputs(bins, confidence)
    postprocessor = PostProcessor(config=None)

    records = postprocessor.samples(batch, output)

    order = [0] if len(bins) == 1 else [1, 2, 0]  # mean pLDDT 65.5, 50.5 and 35.5 for the three samples
    assert len(records) == len(bins)
    assert payload_equal(records[0], postprocessor(batch, output))
    for record, index in zip(records, order, strict=True):
        # What __call__ returns for that sample alone.
        assert payload_equal(record, postprocessor(batch, _only(output, index)))


@pytest.mark.parametrize(
    ("bins", "order"),
    [
        pytest.param([20, 20, 20], [0, 1, 2], id="ties-to-the-lower-index"),
        pytest.param([10, 40, 40], [1, 2, 0], id="tied-best"),
        # torch's argmax takes a NaN as the largest value, so __call__ selects that sample and it stays first.
        pytest.param([10, None, 25], [1, 2, 0], id="nan-pick-stays-first"),
        pytest.param([None, 40, None], [0, 1, 2], id="nan-after-finite"),
        pytest.param([30, None, None], [1, 0, 2], id="nan-pick-finite-nan"),
    ],
)
def test_samples_order_breaks_ties_low_and_puts_nan_scores_last(bins: list[int | None], order: list[int]) -> None:
    batch, output = _sampled_inputs(bins)
    postprocessor = PostProcessor(config=None)

    records = postprocessor.samples(batch, output)

    assert len(records) == len(bins)
    assert payload_equal(records[0], postprocessor(batch, output))
    for record, index in zip(records, order, strict=True):
        assert payload_equal(record, postprocessor(batch, _only(output, index)))


@pytest.mark.parametrize("plddt_head", [True, False], ids=["with-plddt-head", "without-plddt-head"])
def test_positions_without_a_sample_axis_are_one_record(plddt_head: bool) -> None:
    batch, output = _sampled_inputs([30])
    flat = {key: value[:, 0] for key, value in output.items() if plddt_head or key != "plddt_logits"}  # (B, ...)
    postprocessor = PostProcessor(config=None)

    records = postprocessor.samples(batch, flat)

    assert len(records) == 1
    assert payload_equal(records[0], postprocessor(batch, flat))


def test_samples_without_a_plddt_head_keep_the_sample_order() -> None:
    batch, output = _sampled_inputs([10, 40, 25])
    headless = {key: value for key, value in output.items() if key != "plddt_logits"}
    postprocessor = PostProcessor(config=None)

    records = postprocessor.samples(batch, headless)

    assert len(records) == 3  # nothing ranks the samples, and __call__ keeps the first
    assert payload_equal(records[0], postprocessor(batch, headless))
    for index, record in enumerate(records):
        assert payload_equal(record, postprocessor(batch, _only(headless, index)))


# --- AF3 ranking ---------------------------------------------------------------------------------------------------


def _af3_inputs(
    ptm: list[float], iptm: list[float], bins: list[int] | None = None, clash: list[bool] | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compact-confidence inputs whose pTM and ipTM are given, over two protein chains of two atoms each.

    ``clash[i]`` puts the atoms of sample ``i`` on top of one another, so that its two chains clash.
    """
    bins = bins or [25] * len(ptm)
    batch, output = _sampled_inputs(bins)
    batch["is_protein"] = torch.ones(1, 4, dtype=torch.int32)
    output["ptm"] = torch.tensor([ptm])
    output["iptm"] = torch.tensor([iptm])
    positions = torch.arange(4, dtype=torch.float32)[:, None].repeat(1, 3) * 10  # 17 A apart
    output["atom_positions_predicted"] = positions.expand(1, len(ptm), 4, 3).clone()
    for index, clashes in enumerate(clash or [False] * len(ptm)):
        if clashes:
            output["atom_positions_predicted"][0, index] = 0.0
    return batch, output


def _af3(**fields: Any) -> PostProcessor:
    return PostProcessor(config=PostProcessorConfig(ranking="af3", **fields))


def test_af3_ranking_orders_samples_by_ranking_score_not_plddt() -> None:
    # mean pLDDT ranks 0 > 1 > 2 (bins 40, 30, 20), the AF3 score ranks 2 > 1 > 0.
    batch, output = _af3_inputs(ptm=[0.5, 0.6, 0.7], iptm=[0.1, 0.5, 0.9], bins=[40, 30, 20])

    plddt_first = PostProcessor(config=None).samples(batch, output)
    records = _af3().samples(batch, output)

    assert all("ranking_score" not in r for r in plddt_first)  # the default adds no extras
    assert [float(np.mean(r["plddt"])) for r in plddt_first] == sorted(
        (float(np.mean(r["plddt"])) for r in plddt_first), reverse=True
    )
    assert [r["sample_index"] for r in records] == [2, 1, 0]
    expected = [0.8 * i + 0.2 * p for p, i in ((0.7, 0.9), (0.6, 0.5), (0.5, 0.1))]
    np.testing.assert_allclose([r["ranking_score"] for r in records], expected, rtol=1e-6)
    assert payload_equal(records[0], _af3()(batch, output))
    for record in records:
        assert record["has_clash"] == 0.0
        assert np.isnan(record["gpde"])  # compact outputs carry no PDE head
        assert record["ptm"] == pytest.approx(float(output["ptm"][0, record["sample_index"]]))


def test_af3_ranking_uses_each_frame_mask_and_breaks_ties_by_sample_index() -> None:
    batch, output = _sampled_inputs([35, 25, 15], confidence="logits")
    # All samples predict the same best alignment at token zero. Only sample zero lacks that frame.
    output["pae_logits"].zero_()
    output["pae_logits"][:, :, 0, :, 0] = 20
    output["valid_frame_mask"][0, 0, 0] = 0

    records = _af3().samples(batch, output)

    assert [r["sample_index"] for r in records] == [1, 2, 0]
    for name in ("ptm", "iptm", "ranking_score"):
        assert records[0][name] == records[1][name] > records[2][name]


def test_af3_ignores_padding_indices_when_checking_clashes() -> None:
    batch, output = _af3_inputs(ptm=[0.5], iptm=[0.5], clash=[True])
    batch["atom_mask"][0, -1] = 0
    batch["atom_to_token_index"][0, -1] = 99

    assert _af3()(batch, output)["has_clash"] == 1.0


def test_af3_clash_penalty_outranks_a_better_ipTM() -> None:
    batch, output = _af3_inputs(ptm=[0.9, 0.5], iptm=[0.95, 0.4], clash=[True, False])

    records = _af3().samples(batch, output)

    assert [r["sample_index"] for r in records] == [1, 0]
    assert [r["has_clash"] for r in records] == [0.0, 1.0]
    assert records[1]["ranking_score"] == pytest.approx(0.8 * 0.95 + 0.2 * 0.9 - 100.0)


def test_af3_finite_scores_rank_ahead_of_nan_even_after_a_clash_penalty() -> None:
    batch, output = _af3_inputs(
        ptm=[0.4, 0.6, float("nan")], iptm=[float("nan")] * 3, bins=[10, 20, 45], clash=[True, False, False]
    )

    records = _af3().samples(batch, output)

    assert [r["sample_index"] for r in records] == [1, 0, 2]
    assert records[0]["ranking_score"] == pytest.approx(0.6)
    assert records[1]["ranking_score"] == pytest.approx(0.4 - 100.0)
    assert np.isnan(records[2]["ranking_score"])
    assert _af3()(batch, output)["sample_index"] == 1


def test_af3_gpde_reads_pde_and_distogram_logits_when_present() -> None:
    batch, output = _af3_inputs(ptm=[0.5, 0.6], iptm=[0.5, 0.6])
    generator = torch.Generator().manual_seed(1)
    output["pde_logits"] = torch.randn(1, 2, 4, 4, 64, generator=generator)
    output["distogram_logits"] = torch.randn(1, 1, 4, 4, 32, generator=generator)

    with patch("bionemo_ir._torch.utils.ranking._ROW_BLOCK", 2), patch("torch.softmax", wraps=torch.softmax) as softmax:
        records = _af3().samples(batch, output)

    # Each two-row distogram block is reduced once, irrespective of sample count.
    assert [call.args[0].shape[0] for call in softmax.call_args_list if call.args[0].shape[-1] == 32] == [2, 2]

    assert all(np.isfinite(r["gpde"]) for r in records)
    for record in records:
        pde = output["pde_logits"][0, record["sample_index"]]
        assert record["gpde"] == pytest.approx(compute_gpde(pde, output["distogram_logits"][0, 0]))


def test_af3_is_selected_by_a_dict_config_and_rejects_unknown_rankings() -> None:
    batch, output = _af3_inputs(ptm=[0.1, 0.9], iptm=[0.1, 0.9])

    assert PostProcessor(config={"ranking": "af3"})(batch, output)["sample_index"] == 1
    assert PostProcessor(config=BasePostProcessorConfig(ranking="af3"))(batch, output)["sample_index"] == 1
    with pytest.raises(ValueError, match="ranking"):
        PostProcessor(config={"ranking": "magic"})


def test_af3_single_sample_without_a_sample_axis_is_scored() -> None:
    batch, output = _af3_inputs(ptm=[0.5], iptm=[0.5])
    flat = {key: value[:, 0] for key, value in output.items()}

    (record,) = _af3().samples(batch, flat)

    assert record["sample_index"] == 0
    assert record["ranking_score"] == pytest.approx(0.5)


def test_af3_scores_reach_the_candidates_of_a_folding_engine_that_keeps_samples_and_extras() -> None:
    """``all_samples`` + ``keep_extras`` give every sample best first, with its AF3 scores as metrics."""
    from types import SimpleNamespace

    from bionemo_ir.experimental.workflows.tasks.folding.engine import FoldingEngine, _FoldingState

    batch, output = _af3_inputs(ptm=[0.5, 0.6, 0.7], iptm=[0.1, 0.5, 0.9], clash=[False, False, True])
    engine = FoldingEngine.__new__(FoldingEngine)
    engine.config = SimpleNamespace(all_samples=True, keep_extras=True)

    candidates = engine.readout({"__record_id": "r"}, _FoldingState(_af3().samples(batch, output), None))

    assert [c.candidate_id for c in candidates] == ["r_0", "r_1", "r_2"]
    assert [c.metrics["sample_index"] for c in candidates] == [1, 0, 2]
    assert [c.metrics["has_clash"] for c in candidates] == [0.0, 0.0, 1.0]
    assert candidates[0].metrics["ranking_score"] == pytest.approx(0.8 * 0.5 + 0.2 * 0.6)
    assert "gpde" not in candidates[0].metrics  # NaN is not a finite scalar


def test_af3_nan_scores_prefer_no_clash_then_higher_plddt_and_preserve_ties() -> None:
    batch, output = _af3_inputs(
        ptm=[float("nan")] * 5, iptm=[0.5] * 5, bins=[10, 20, 30, 45, 30], clash=[False, False, False, True, False]
    )
    output["plddt_logits"][0, 0] = float("nan")  # No usable confidence, even as a fallback.

    records = _af3().samples(batch, output)

    assert [r["sample_index"] for r in records] == [2, 4, 1, 3, 0]
    assert all(np.isnan(r["ranking_score"]) for r in records)
    assert _af3()(batch, output)["sample_index"] == 2


@pytest.mark.parametrize(("has_plddt", "order"), [(False, [0, 1]), (True, [1, 0])])
def test_af3_distinguishes_display_plddt_from_a_prediction_of_50(has_plddt: bool, order: list[int]) -> None:
    batch, output = _af3_inputs(ptm=[float("nan")] * 2, iptm=[0.5] * 2, clash=[True, False])
    if has_plddt:
        output["plddt_logits"].zero_()  # Uniform probabilities give a mean of 50.
    else:
        del output["plddt_logits"]

    records = _af3().samples(batch, output)

    assert [r["sample_index"] for r in records] == order
    assert _af3()(batch, output)["sample_index"] == order[0]
    for record in records:
        assert record["has_plddt"] is has_plddt
        np.testing.assert_allclose(record["plddt"], 50.0)
        np.testing.assert_allclose(record["b_factors"], 50.0 * record["atom_mask"])


def test_af3_config_rejects_unknown_fields() -> None:
    with pytest.raises(ValueError, match="rankng"):
        PostProcessor(config={"rankng": "af3"})
    with pytest.raises(ValueError, match="rankng"):
        PostProcessorConfig(rankng="af3")
