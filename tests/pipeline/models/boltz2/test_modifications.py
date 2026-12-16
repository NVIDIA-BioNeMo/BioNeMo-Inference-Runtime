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
"""CPU tests for modified residues and cyclic polymers of Boltz-2."""

from __future__ import annotations

import pytest
import torch
from rdkit import Chem

from bionemo_ir.data.schemas import InputRequest, MSAParsed, Polymer
from bionemo_ir.experimental.workflows.tasks.folding.stages.parser_stage import FileContentCache, ParserUDF
from bionemo_ir.models.boltz2.components.featurizer import (
    _msa_from_parsed,
    process_msa_features,
    process_token_features,
)
from bionemo_ir.models.boltz2.components.structure import build_structure_from_input
from bionemo_ir.models.boltz2.components.tokenizer_logic import tokenize_structure
from bionemo_ir.models.boltz2.const import canonical_tokens, ref_atoms, token_ids, unk_token_ids


def _named_mol(atom_names: list[str]) -> Chem.Mol:
    rw = Chem.RWMol()
    for i, name in enumerate(atom_names):
        idx = rw.AddAtom(Chem.Atom("P" if name == "P" else "O" if name.startswith("O") else "C"))
        rw.GetAtomWithIdx(idx).SetProp("name", name)
        if i > 0:
            rw.AddBond(i - 1, i, Chem.BondType.SINGLE)
    mol = rw.GetMol()
    conf = Chem.Conformer(len(atom_names))
    for i in range(len(atom_names)):
        conf.SetAtomPosition(i, (float(i), 0.1 * i, 0.0))
    conf.SetProp("name", "Ideal")
    mol.AddConformer(conf, assignId=True)
    return mol


@pytest.fixture(scope="module")
def ccd() -> dict[str, Chem.Mol]:
    mols = {tok: _named_mol(ref_atoms.get(tok, ["N", "CA", "C", "O"])) for tok in (*canonical_tokens, *ref_atoms)}
    mols["SEP"] = _named_mol(["N", "CA", "C", "O", "CB", "OG", "P", "O1P"])
    return mols


def _polymer(**kwargs) -> dict:
    return {"polymer_type": "protein", "chain_id": ["A"], "sequence": "ACSDE", **kwargs}


class TestSchema:
    def test_modifications_and_cyclic_are_set_only_when_used(self):
        assert "modifications" not in Polymer(sequence="ACD") and "cyclic" not in Polymer(sequence="ACD")
        poly = Polymer(sequence="ACSD", modifications=[{"ccd": "SEP", "position": 3}], cyclic=True)
        assert poly["modifications"] == [{"ccd": "SEP", "position": 3}] and poly["cyclic"] is True
        assert Polymer(**poly) == poly  # the parser rebuilds a polymer from its record

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"modifications": [{"ccd": "SEP", "position": 9}]}, "beyond the 5-residue chain"),
            ({"modifications": [{"ccd": "SEP", "position": 0}]}, "one-based"),
            ({"modifications": [{"ccd": "sep", "position": 1}]}, "CCD code"),
            ({"modifications": [{"ccd": "SEP", "position": 1}, {"ccd": "TPO", "position": 1}]}, "modified twice"),
            ({"modifications": [{"ccd": "SEP"}]}, "'ccd' and 'position'"),
        ],
    )
    def test_bad_modifications_are_rejected(self, kwargs, message):
        with pytest.raises(ValueError, match=message):
            Polymer(sequence="ACSDE", **kwargs)

    def test_ligands_take_neither(self):
        with pytest.raises(ValueError, match="'cyclic' applies"):
            Polymer(polymer_type="smiles_ligand", sequence="CCO", cyclic=True)
        with pytest.raises(ValueError, match="'modifications' apply"):
            Polymer(polymer_type="ccd_ligand", sequence="ATP", modifications=[{"ccd": "SEP", "position": 1}])

    def test_the_parser_carries_them(self):
        request = InputRequest(
            input_id="x",
            polymers=[Polymer(sequence="ACSD", modifications=[{"ccd": "SEP", "position": 3}], cyclic=True)],
        )
        parsed = ParserUDF.__new__(ParserUDF)._parse_input_request(request, FileContentCache())
        assert parsed["polymers"][0]["modifications"] == [{"ccd": "SEP", "position": 3}]
        assert parsed["polymers"][0]["cyclic"] is True


class TestStructure:
    def test_a_modified_residue_is_a_ligand_like_residue_of_its_component(self, ccd):
        structure, _, _ = build_structure_from_input(
            {"polymers": [_polymer(modifications=[{"ccd": "SEP", "position": 3}])]}, ccd
        )
        res = structure.residues[2]
        assert (res.name, res.is_standard, res.res_type) == ("SEP", False, unk_token_ids["PROTEIN"])
        assert [a.name for a in structure.atoms[res.atom_idx : res.atom_idx + res.atom_num]][-1] == "O1P"
        assert structure.residues[1].is_standard and structure.residues[1].name == "CYS"
        tokens, _ = tokenize_structure(structure)
        modified = [t for t in tokens if t.res_name == "SEP"]
        assert modified and all(t.modified for t in modified)

    def test_selenomethionine_is_methionine(self, ccd):
        structure, _, _ = build_structure_from_input(
            {"polymers": [_polymer(sequence="AMK", modifications=[{"ccd": "MSE", "position": 2}])]}, ccd
        )
        res = structure.residues[1]
        assert (res.name, res.is_standard, res.res_type) == ("MET", True, token_ids["MET"])

    def test_a_missing_component_is_an_error(self, ccd):
        with pytest.raises(ValueError, match="CCD missing modified residue component: 'ZZZ'"):
            build_structure_from_input({"polymers": [_polymer(modifications=[{"ccd": "ZZZ", "position": 1}])]}, ccd)

    def test_cyclic_sets_the_period_of_chain_and_tokens(self, ccd):
        structure, _, _ = build_structure_from_input(
            {"polymers": [_polymer(cyclic=True), _polymer(chain_id=["B"], sequence="LMN")]}, ccd
        )
        assert [c.cyclic_period for c in structure.chains] == [5, 0]
        tokens, bonds = tokenize_structure(structure)
        feats = process_token_features(tokens, bonds, structure)
        assert feats["cyclic_period"].tolist() == [5] * 5 + [0] * 3

    def test_noncyclic_default_is_unchanged(self, ccd):
        structure, _, _ = build_structure_from_input({"polymers": [_polymer()]}, ccd)
        assert [c.cyclic_period for c in structure.chains] == [0]


class TestMsaQuery:
    def test_the_alignments_first_row_is_the_query_even_when_a_residue_is_modified(self):
        # Residue 2 is modified, so the query row holds the unknown token there, not the file's letter.
        default_query = [token_ids["ALA"], unk_token_ids["PROTEIN"], token_ids["ASP"]]
        msa = MSAParsed(sequences=["ASD", "AGD"], raw=["ASD", "AGD"])
        rows, _, _, _ = _msa_from_parsed(msa, 3, {"A": "ALA", "S": "SER", "D": "ASP", "G": "GLY"}, default_query)
        assert rows[:, 1].tolist() == [unk_token_ids["PROTEIN"], token_ids["GLY"]]  # the file's query is not repeated

    def test_the_query_row_of_a_modified_nucleotide_is_the_unknown_protein_token(self, ccd):
        poly = {
            "polymer_type": "rna",
            "chain_id": ["R"],
            "sequence": "GCAU",
            "modifications": [{"ccd": "SEP", "position": 2}],
        }
        structure, _, _ = build_structure_from_input({"polymers": [poly]}, ccd)
        tokens, _ = tokenize_structure(structure)
        feats = process_msa_features(tokens, msa_parsed_per_chain=[None])
        modified = [i for i, t in enumerate(tokens) if t.modified]
        assert modified and all(int(feats["msa"][0, i]) == unk_token_ids["PROTEIN"] for i in modified)
        assert isinstance(feats["msa"], torch.Tensor)


class TestLeavingAtoms:
    def _ccd(self, ccd):
        mol = _named_mol(["N", "CA", "C", "O", "OXT", "CB", "OG", "P"])
        for atom in mol.GetAtoms():
            atom.SetProp("leaving_atom", "1" if atom.GetProp("name") == "OXT" else "0")
        return {**ccd, "SEP": mol}

    def _names(self, ccd, **kwargs):
        structure, _, _ = build_structure_from_input(
            {"polymers": [_polymer(modifications=[{"ccd": "SEP", "position": 3}])]}, self._ccd(ccd), **kwargs
        )
        res = structure.residues[2]
        return [a.name for a in structure.atoms[res.atom_idx : res.atom_idx + res.atom_num]]

    def test_the_leaving_atoms_of_a_modified_residue_are_dropped_by_default_as_in_oss(self, ccd):
        assert "OXT" not in self._names(ccd)

    def test_they_can_be_kept(self, ccd):
        assert "OXT" in self._names(ccd, drop_leaving_atoms=False)

    def test_the_context_generator_takes_the_choice_from_its_metadata(self):
        from bionemo_ir.models.boltz2.components.feature_context import Boltz2ContextGenerator

        assert Boltz2ContextGenerator()._drop_leaving_atoms is True
        assert Boltz2ContextGenerator(metadata={"drop_leaving_atoms": False})._drop_leaving_atoms is False
        assert Boltz2ContextGenerator(drop_leaving_atoms=False)._drop_leaving_atoms is False
