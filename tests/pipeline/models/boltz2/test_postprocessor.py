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

from bionemo_ir.data.utils import get_all_atom_types, get_all_residue_types
from bionemo_ir.data.writers.cif_writer import CIFWriter
from bionemo_ir.experimental.workflows.conformance import payload_equal
from bionemo_ir.models.boltz1.components.feature_collators import Boltz1FinalFeatureCollator
from bionemo_ir.models.boltz2.components.feature_collators import Boltz2FinalFeatureCollator
from bionemo_ir.models.boltz2.components.postprocessor import PostProcessor, _extract_pair_matrix
from bionemo_ir.models.boltz2.const import chain_type_ids, token_ids, tokens
from bionemo_ir.registry import get_postprocessor

_NAN = float("nan")


def _encode_atom_names(atom_names: list[str]) -> torch.Tensor:
    codes = [[ord(char) - 32 for char in name[:4]] + [0] * (4 - len(name[:4])) for name in atom_names]
    return F.one_hot(torch.tensor(codes), num_classes=64)


def test_atp_identity_survives_shared_boltz1_boltz2_postprocessor(tmp_path: Path) -> None:
    """The shared Boltz path must use Token.res_name instead of ligand UNK restype."""
    assert Boltz1FinalFeatureCollator is Boltz2FinalFeatureCollator

    atom_names = ["PG", "O1G", "C1", "N9"]
    num_tokens = len(atom_names)
    features = {
        "atom_to_token": torch.eye(num_tokens),
        "ref_atom_name_chars": _encode_atom_names(atom_names),
        "res_type": F.one_hot(
            torch.full((num_tokens,), token_ids["UNK"]),
            num_classes=len(tokens),
        ),
        "residue_index": torch.zeros(num_tokens, dtype=torch.int64),
        "asym_id": torch.zeros(num_tokens, dtype=torch.int64),
        "mol_type": torch.full(
            (num_tokens,),
            chain_type_ids["NONPOLYMER"],
            dtype=torch.int64,
        ),
    }
    context = {"_row": {"tokens": [{"res_name": "ATP"}] * num_tokens}}

    batch = Boltz2FinalFeatureCollator(config=None)(features, context)
    result = PostProcessor(config=None)(
        batch,
        {
            "masks": torch.ones(1, num_tokens),
            "token_masks": torch.ones(1, num_tokens),
            "confidence_score": torch.zeros(1, 1),
            "coords": torch.zeros(1, 1, num_tokens, 3),
            "plddt": torch.full((1, 1, num_tokens), 50.0),
        },
    )

    assert batch["token_resnames"] == ["ATP"] * num_tokens
    assert result["residue_names"] == ["ATP"] * num_tokens
    np.testing.assert_array_equal(result["mol_types"], np.full(num_tokens, 3))
    assert int(result["atom_mask"].sum()) == num_tokens

    writer = CIFWriter(
        output_path=str(tmp_path / "atp.cif"),
        res_type_mapping=dict(enumerate(get_all_residue_types("boltz2"))),
        atom_type_mapping=dict(enumerate(get_all_atom_types("boltz2"))),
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


def test_smiles_ligand_atoms_reach_the_cif(tmp_path: Path) -> None:
    """Regression for nvbug 6932678.

    ``_build_smiles_mol`` names ligand atoms ``SYMBOL + canonical_rank``, ranked
    over the hydrogen-added molecule, so even a small ligand produces names such
    as ``C24`` that are outside the fixed ``AtomTypes`` vocabulary. The shared
    scatter used to drop every one of them, and the CIF writer then discarded
    the now-empty ligand chain — a successful run emitted a protein-only
    structure. Atoms must survive with their real names and elements.
    """
    # Names and elements as the stock SMILES builder emits them for NAG.
    atom_names = ["C24", "C22", "O16", "N23", "CL7"]
    atomic_numbers = [6, 6, 8, 7, 17]
    expected_elements = ["C", "C", "O", "N", "Cl"]
    num_tokens = len(atom_names)

    features = {
        "atom_to_token": torch.eye(num_tokens),
        "ref_atom_name_chars": _encode_atom_names(atom_names),
        # Boltz2 one-hots ref_element by atomic number directly.
        "ref_element": F.one_hot(torch.tensor(atomic_numbers), num_classes=128),
        "res_type": F.one_hot(
            torch.full((num_tokens,), token_ids["UNK"]),
            num_classes=len(tokens),
        ),
        "residue_index": torch.zeros(num_tokens, dtype=torch.int64),
        "asym_id": torch.zeros(num_tokens, dtype=torch.int64),
        "mol_type": torch.full((num_tokens,), chain_type_ids["NONPOLYMER"], dtype=torch.int64),
    }
    context = {"_row": {"tokens": [{"res_name": "NAG"}] * num_tokens}}

    batch = Boltz2FinalFeatureCollator(config=None)(features, context)
    result = PostProcessor(config=None)(
        batch,
        {
            "masks": torch.ones(1, num_tokens),
            "token_masks": torch.ones(1, num_tokens),
            "confidence_score": torch.zeros(1, 1),
            "coords": torch.arange(num_tokens * 3, dtype=torch.float32).reshape(1, 1, num_tokens, 3),
            "plddt": torch.full((1, 1, num_tokens), 50.0),
        },
    )

    assert int(result["atom_mask"].sum()) == num_tokens
    placed = result["atom_names"][result["atom_mask"] > 0]
    assert sorted(placed.tolist()) == sorted(atom_names)
    placed_elements = result["atom_elements"][result["atom_mask"] > 0]
    assert sorted(placed_elements.tolist()) == sorted(expected_elements)

    writer = CIFWriter(
        output_path=str(tmp_path / "nag.cif"),
        res_type_mapping=dict(enumerate(get_all_residue_types("boltz2"))),
        atom_type_mapping=dict(enumerate(get_all_atom_types("boltz2"))),
    )
    cif = writer.write(result)
    hetatm_lines = [line for line in cif.splitlines() if line.startswith("HETATM")]

    assert len(hetatm_lines) == num_tokens
    for name in atom_names:
        assert any(name in line.split() for line in hetatm_lines), f"{name} missing from CIF"
    # Chlorine must not be reported as carbon.
    assert any("Cl" in line.split() for line in hetatm_lines)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_pair_matrix_rounds_on_device_like_host() -> None:
    """CUDA rounding must reproduce the host ``np.round(x, 3)`` bit for bit."""
    random = torch.rand((1, 2, 200, 200), generator=torch.Generator().manual_seed(0)) * 32
    # Multiples of 0.0005 sit next to every rounding tie.
    ties = (torch.arange(2 * 200 * 200, dtype=torch.float32) / 2000).reshape(1, 2, 200, 200)
    for pae in [random, ties, -ties]:
        host = _extract_pair_matrix({"pae": pae}, "pae", 1, 180)
        device = _extract_pair_matrix({"pae": pae.cuda()}, "pae", 1, 180)
        np.testing.assert_array_equal(device, host, strict=True)


def _sampled_inputs(scores: list[float]) -> tuple[dict[str, Any], dict[str, Any]]:
    """A four-atom ligand and one diffusion sample per score, each sample with values of its own."""
    atom_names = ["PG", "O1G", "C1", "N9"]
    num_tokens, num_samples = len(atom_names), len(scores)
    generator = torch.Generator().manual_seed(0)
    batch = {
        "atom_to_token": torch.eye(num_tokens)[None],
        "ref_atom_name_chars": _encode_atom_names(atom_names)[None],
        "res_type": F.one_hot(torch.full((num_tokens,), token_ids["UNK"]), num_classes=len(tokens))[None],
        "residue_index": torch.zeros(1, num_tokens, dtype=torch.int64),
        "asym_id": torch.zeros(1, num_tokens, dtype=torch.int64),
        "mol_type": torch.full((1, num_tokens), chain_type_ids["NONPOLYMER"], dtype=torch.int64),
    }
    output = {
        "masks": torch.ones(1, num_tokens),
        "token_masks": torch.ones(1, num_tokens),
        "confidence_score": torch.tensor([scores]),
        "coords": torch.randn(1, num_samples, num_tokens, 3, generator=generator),
        "plddt": torch.rand(1, num_samples, num_tokens, generator=generator) * 100,
        "pae": torch.rand(1, num_samples, num_tokens, num_tokens, generator=generator) * 30,
        "ptm": torch.rand(1, num_samples, generator=generator),
    }
    return batch, output


def _only(output: dict[str, Any], index: int) -> dict[str, Any]:
    """``output`` restricted to sample ``index``."""
    return {
        key: value if key in ("masks", "token_masks") else value[:, index : index + 1] for key, value in output.items()
    }


@pytest.mark.parametrize("scores", [pytest.param([0.2], id="S1"), pytest.param([0.2, 0.9, 0.4], id="S3")])
def test_samples_are_every_sample_best_first(scores: list[float]) -> None:
    batch, output = _sampled_inputs(scores)
    postprocessor = PostProcessor(config=None)

    records = postprocessor.samples(batch, output)

    order = [0] if len(scores) == 1 else [1, 2, 0]
    assert [record["best_sample_idx"] for record in records] == order
    assert [record["confidence_score"] for record in records] == pytest.approx(sorted(scores, reverse=True))
    assert payload_equal(records[0], postprocessor(batch, output))
    for record, index in zip(records, order, strict=True):
        # What __call__ returns for that sample alone, but with the sample's index among the raw samples.
        expected = postprocessor(batch, _only(output, index))
        expected["n_samples"], expected["best_sample_idx"] = len(scores), index
        assert payload_equal(record, expected)


@pytest.mark.parametrize(
    ("scores", "order"),
    [
        pytest.param([0.5, 0.5, 0.5], [0, 1, 2], id="ties-to-the-lower-index"),
        pytest.param([0.4, 0.9, 0.9], [1, 2, 0], id="tied-best"),
        # torch's argmax takes a NaN as the largest value, so __call__ selects that sample and it stays first.
        pytest.param([0.2, _NAN, 0.4], [1, 2, 0], id="nan-pick-stays-first"),
        pytest.param([_NAN, 0.9, _NAN], [0, 1, 2], id="nan-after-finite"),
        pytest.param([0.3, _NAN, _NAN], [1, 0, 2], id="nan-pick-finite-nan"),
    ],
)
def test_samples_order_breaks_ties_low_and_puts_nan_scores_last(scores: list[float], order: list[int]) -> None:
    batch, output = _sampled_inputs(scores)
    postprocessor = PostProcessor(config=None)

    records = postprocessor.samples(batch, output)

    assert [record["best_sample_idx"] for record in records] == order
    assert payload_equal(records[0], postprocessor(batch, output))


@pytest.mark.parametrize("model", ["boltz-1", "boltz-2"])
@pytest.mark.parametrize("indexed", [False, True])
def test_af3_ranking_keeps_boltz_scores_and_penalizes_clashes(model: str, indexed: bool) -> None:
    batch, output = _sampled_inputs([0.9, 0.3, 0.7])
    batch["asym_id"] = torch.tensor([[2, 2, 5, 5]])
    batch["mol_type"].fill_(chain_type_ids["PROTEIN"])
    if indexed:
        del batch["atom_to_token"]
        batch["atom_to_token_idx"] = torch.tensor([[0, 1, 2, 99]])
        output["masks"][0, -1] = 0
    output["coords"].zero_()
    output["coords"][0, 1:, 2:] = 10
    output["ptm"] = torch.tensor([[0.9, 0.5, 0.5]])
    output["iptm"] = torch.tensor([[0.9, 0.6, 0.6]])
    output["complex_pde"] = torch.tensor([[4.0, 2.0, 3.0]])
    processor = get_postprocessor(model)
    native = processor()(batch, output)
    assert native["best_sample_idx"] == 0
    assert "ranking_score" not in native

    af3 = processor({"ranking": "af3"})
    ranked = af3.samples(batch, output)
    assert payload_equal(ranked[0], af3(batch, output))
    assert [r["sample_index"] for r in ranked] == [1, 2, 0]
    assert [r["best_sample_idx"] for r in ranked] == [1, 2, 0]
    assert [r["has_clash"] for r in ranked] == [0, 0, 1]
    assert [r["ranking_score"] for r in ranked] == pytest.approx([0.58, 0.58, -99.1])
    assert [r["confidence_score"] for r in ranked] == pytest.approx([0.3, 0.7, 0.9])
    assert [r["gpde"] for r in ranked] == [2.0, 3.0, 4.0]


def test_af3_distinguishes_a_boltz_monomer_from_a_zero_iptm_complex() -> None:
    batch, output = _sampled_inputs([0.8, 0.2])
    output["ptm"] = torch.tensor([[0.4, 0.7]])
    output["iptm"] = torch.zeros(1, 2)
    output["coords"].zero_()
    batch["mol_type"].fill_(chain_type_ids["PROTEIN"])
    af3 = PostProcessor({"ranking": "af3"})
    assert af3(batch, output)["ranking_score"] == pytest.approx(0.7)

    # The second chain is a ligand. It contributes an interface but cannot cause a polymer clash.
    batch["asym_id"][0, 2:] = 3
    batch["mol_type"][0, 2:] = chain_type_ids["NONPOLYMER"]
    best = af3(batch, output)
    assert best["ranking_score"] == pytest.approx(0.14)
    assert best["has_clash"] == 0


def test_af3_decodes_only_the_first_winner_on_a_plddt_tie() -> None:
    batch, output = _sampled_inputs([0.9, 0.5, 0.3])
    output["ptm"].fill_(float("nan"))
    output["plddt"][0] = torch.tensor([[60.0] * 4, [80.0] * 4, [80.0] * 4])
    processor = PostProcessor({"ranking": "af3"})
    with patch.object(processor, "_record", wraps=processor._record) as decode:
        best = processor(batch, output)
        decode.assert_called_once_with(batch, output, 1)
        decode.reset_mock()
        records = processor.samples(batch, output)
        assert decode.call_count == 3
    assert [record["sample_index"] for record in records] == [1, 2, 0]
    assert payload_equal(best, records[0])
