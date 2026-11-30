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

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from bionemo_ir.data.writers.cif_writer import CIFWriter
from bionemo_ir.experimental.workflows.conformance import payload_equal
from bionemo_ir.models.openfold3.components.common import encode_atom_name_chars_one_hot
from bionemo_ir.models.openfold3.components.feature_collators import OpenFold3FinalFeatureCollator
from bionemo_ir.models.openfold3.components.postprocessor import PostProcessor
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
