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
"""CPU tests for Boltz-2 pocket, contact and bond constraints: schema, resolution, and token features."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from rdkit import Chem

from bionemo_ir.data.schemas import BondConstraint, ContactConstraint, InputRequest, PocketConstraint, Polymer
from bionemo_ir.data.schemas.basic import InputParsed, normalize_constraints
from bionemo_ir.experimental.workflows.candidates import Candidate
from bionemo_ir.experimental.workflows.config import _default_workflow_request
from bionemo_ir.experimental.workflows.tasks.folding.stages.parser_stage import ParserUDF
from bionemo_ir.models.boltz2.components.constraints import (
    apply_bond_constraints,
    resolve_contact_options,
)
from bionemo_ir.models.boltz2.components.featurizer import (
    process_contact_feature_constraints,
    process_token_features,
)
from bionemo_ir.models.boltz2.components.structure import build_structure_from_input
from bionemo_ir.models.boltz2.components.tokenizer_logic import tokenize_structure
from bionemo_ir.models.boltz2.const import bond_type_ids, canonical_tokens, contact_conditioning_info, ref_atoms

CC = contact_conditioning_info


def _named_mol(atom_names: list[str]) -> Chem.Mol:
    rw = Chem.RWMol()
    for i, name in enumerate(atom_names):
        symbol = "N" if name.startswith("N") else "O" if name.startswith("O") else "C"
        idx = rw.AddAtom(Chem.Atom(symbol))
        rw.GetAtomWithIdx(idx).SetProp("name", name)
        if i > 0:
            rw.AddBond(i - 1, i, Chem.BondType.SINGLE)
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    conf = Chem.Conformer(len(atom_names))
    for i in range(len(atom_names)):
        conf.SetAtomPosition(i, (float(i), 0.1 * i, 0.0))
    conf.SetProp("name", "Ideal")
    mol.AddConformer(conf, assignId=True)
    return mol


@pytest.fixture(scope="module")
def ccd() -> dict[str, Chem.Mol]:
    mols = {tok: _named_mol(ref_atoms.get(tok, ["N", "CA", "C", "O"])) for tok in canonical_tokens}
    mols["LIG"] = _named_mol(["C1", "C2", "O1", "N1"])
    return mols


def _polymers() -> list[dict]:
    return [
        {"polymer_type": "protein", "chain_id": ["A"], "sequence": "ACDEFGHIK"},
        {"polymer_type": "protein", "chain_id": ["C"], "sequence": "LMNPQ"},
        {"polymer_type": "ccd_ligand", "chain_id": ["B"], "sequence": "LIG"},
    ]


def _featurize(ccd, constraints):
    """Constraints in, the token features the model reads out."""
    request = InputRequest(input_id="x", polymers=_polymers(), constraints=constraints)
    structure, _, _ = build_structure_from_input({"polymers": request["polymers"]}, ccd)
    apply_bond_constraints(structure, request.get("constraints"))
    options = resolve_contact_options(structure, request.get("constraints"))
    tokens, token_bonds = tokenize_structure(structure)
    feats = process_token_features(
        tokens,
        token_bonds,
        structure,
        pocket_constraints=options.get("pocket_constraints"),
        contact_constraints=options.get("contact_constraints"),
    )
    return structure, tokens, options, feats


def _token_of(tokens, chain_asym: int, res_idx: int | None = None, atom_idx: int | None = None) -> int:
    for i, t in enumerate(tokens):
        if t.asym_id != chain_asym:
            continue
        if res_idx is not None and t.res_idx == res_idx:
            return i
        if atom_idx is not None and t.atom_idx == atom_idx:
            return i
    raise AssertionError("token not found")


class TestSchema:
    def test_dict_and_oss_forms_normalise_alike(self):
        a = normalize_constraints(
            [
                {"constraint_type": "pocket", "binder": "B", "contacts": [{"chain_id": "A", "residue_index": 3}]},
                {
                    "constraint_type": "bond",
                    "atom1": {"chain_id": "A", "residue_index": 1, "atom_name": "N"},
                    "atom2": ["C", 2, "C"],
                },
            ]
        )
        b = normalize_constraints(
            [
                {"pocket": {"binder": "B", "contacts": [["A", 3]]}},
                {"bond": {"atom1": ["A", 1, "N"], "atom2": ["C", 2, "C"]}},
            ]
        )
        assert a == b
        assert a[0] == dict(PocketConstraint("B", [["A", 3]]))
        assert a[0]["max_distance"] == 6.0
        assert a[0]["force"] is False

    @pytest.mark.parametrize(
        ("kind", "sites"),
        [
            ("pocket", {"binder": "B", "contacts": [["A", 3]]}),
            ("contact", {"token1": ["A", 3], "token2": ["C", 2]}),
        ],
    )
    def test_named_constraints_ignore_null_fields(self, kind: str, sites: dict) -> None:
        """Arrow can fill missing fields with nulls inside a named constraint as well as around it."""
        fields = [{**sites, "max_distance": distance, "force": None} for distance in (None, 8.0)]
        named = normalize_constraints([{kind: entry, "bond": None} for entry in fields])
        assert named and named == normalize_constraints([{"constraint_type": kind, **entry} for entry in fields])
        assert [entry["max_distance"] for entry in named] == [6.0, 8.0]

    def test_no_constraints_leave_the_request_unchanged(self):
        assert "constraints" not in InputRequest(input_id="x", polymers=_polymers())
        assert "constraints" not in InputRequest(input_id="x", polymers=_polymers(), constraints=[])
        assert "constraints" not in InputParsed(input_id="x", polymers=_polymers())

    def test_request_keeps_normalised_constraints(self):
        request = InputRequest(input_id="x", polymers=_polymers(), constraints=[PocketConstraint("B", [["A", 3]])])
        assert request["constraints"][0]["binder"] == "B"
        assert InputRequest(**request) == request  # the parser rebuilds a request from its record

    @pytest.mark.parametrize(
        ("constraint", "message"),
        [
            ({"constraint_type": "angle"}, "unknown constraint_type"),
            ({"constraint_type": "pocket", "binder": "B", "contacts": []}, "at least one site"),
            ({"constraint_type": "pocket", "binder": "B", "contacts": [["A", 0]]}, "one-based"),
            ({"constraint_type": "pocket", "binder": "B", "contacts": [["A", 1]], "max_distance": 0}, "max_distance"),
            ({"constraint_type": "pocket", "binder": "Z", "contacts": [["A", 1]]}, "not a chain_id"),
            ({"constraint_type": "pocket", "binder": "B", "contacts": [["Q", 1]]}, "not a chain_id"),
            ({"constraint_type": "bond", "atom1": ["A", 1], "atom2": ["C", 2, "C"]}, "atom_name"),
            ({"constraint_type": "bond", "atom1": ["A", 1, "N"]}, "atom2"),
            (
                {"constraint_type": "contact", "token1": ["A", 1], "token2": {"chain_id": "A", "colour": 1}},
                "unknown keys",
            ),
            ({"nothing": 1}, "constraint_type"),
        ],
    )
    def test_bad_constraints_are_rejected(self, constraint, message):
        with pytest.raises(ValueError, match=message):
            InputRequest(input_id="x", polymers=_polymers(), constraints=[constraint])

    def test_rows_that_went_through_arrow_normalise_alike(self):
        """A Ray batch hands back numpy arrays, and unions the keys of mixed constraint kinds with ``None``."""
        pocket = PocketConstraint("B", [["A", 3], ["C", 2]])
        bond = BondConstraint(["A", 1, "N"], ["C", 2, "C"])
        arrow_pocket = {
            **pocket,
            "contacts": np.array([dict(c) for c in pocket["contacts"]], dtype=object),
            "atom1": None,
            "atom2": None,
        }
        arrow_bond = {**bond, "binder": None, "contacts": None, "max_distance": None, "force": None}
        polymers = np.array(
            [{**p, "chain_id": np.array(p["chain_id"], dtype=object)} for p in _polymers()], dtype=object
        )
        request = InputRequest(
            input_id="x", polymers=polymers, constraints=np.array([arrow_pocket, arrow_bond], dtype=object)
        )
        assert request["constraints"] == [dict(pocket), dict(bond)]

    def test_polymer_without_chain_id_is_chain_a(self):
        request = InputRequest(
            input_id="x",
            polymers=[Polymer(sequence="ACD")],
            constraints=[ContactConstraint(["A", 1], ["A", 3])],
        )
        assert request["constraints"][0]["token2"] == {"chain_id": "A", "residue_index": 3}


class TestPipelinePlumbing:
    def test_parser_carries_constraints_into_input_parsed(self):
        udf = ParserUDF.__new__(ParserUDF)
        request = InputRequest(input_id="x", polymers=_polymers(), constraints=[PocketConstraint("B", [["A", 3]])])
        parsed = udf._parse_input_request(request, cache=None)
        assert parsed["constraints"] == request["constraints"]
        assert "constraints" not in udf._parse_input_request(
            InputRequest(input_id="x", polymers=_polymers()), cache=None
        )

    def test_default_workflow_request_keeps_constraints(self):
        constraints = [PocketConstraint("B", [["A", 3]])]
        payload = {"polymers": _polymers(), "constraints": constraints}
        request = _default_workflow_request(Candidate(candidate_id="c", payload=payload))
        assert request["constraints"] == normalize_constraints(constraints)
        nested = {"input_request": payload}
        request = _default_workflow_request(Candidate(candidate_id="c", payload=nested))
        assert request["constraints"] == normalize_constraints(constraints)


class TestPocket:
    def test_pocket_sets_binder_and_pocket_conditioning(self, ccd):
        _, tokens, options, feats = _featurize(ccd, [PocketConstraint("B", [["A", 3], ["C", 2]], max_distance=8.0)])
        cond, thr = feats["contact_conditioning"].argmax(-1), feats["contact_threshold"]
        a3, c2 = _token_of(tokens, 0, res_idx=2), _token_of(tokens, 1, res_idx=1)
        lig = [i for i, t in enumerate(tokens) if t.asym_id == 2]
        assert options["pocket_constraints"][0]["binder"] == 2
        for b in lig:
            for p in (a3, c2):
                assert cond[b, p] == CC["BINDER>POCKET"]
                assert cond[p, b] == CC["POCKET>BINDER"]
                assert thr[b, p] == thr[p, b] == 8.0
        # Every other pair is unselected, and the diagonal blocks of the ligand too.
        mask = torch.ones_like(cond, dtype=torch.bool)
        for b in lig:
            mask[b, [a3, c2]] = False
            mask[[a3, c2], b] = False
        assert (cond[mask] == CC["UNSELECTED"]).all()
        assert (thr[mask] == 0).all()

    def test_pocket_on_ligand_atom_names_its_token(self, ccd):
        structure, tokens, options, feats = _featurize(ccd, [PocketConstraint("A", [["B", "O1"]])])
        atom_idx = next(i for i, a in enumerate(structure.atoms) if a.name == "O1")
        assert options["pocket_constraints"][0]["contacts"] == [[2, atom_idx]]
        o1 = _token_of(tokens, 2, atom_idx=atom_idx)
        cond = feats["contact_conditioning"].argmax(-1)
        binder = [i for i, t in enumerate(tokens) if t.asym_id == 0]
        assert (cond[binder, o1] == CC["BINDER>POCKET"]).all()
        assert cond[o1, binder[0]] == CC["POCKET>BINDER"]

    def test_no_constraint_is_unspecified_everywhere(self, ccd):
        _, _, options, feats = _featurize(ccd, None)
        assert options == {}
        assert (feats["contact_conditioning"].argmax(-1) == CC["UNSPECIFIED"]).all()
        assert (feats["contact_threshold"] == 0).all()
        assert feats["token_bonds"].sum() == feats["type_bonds"].gt(0).sum()

    def test_unknown_site_is_an_error(self, ccd):
        structure, _, _ = build_structure_from_input({"polymers": _polymers()}, ccd)
        with pytest.raises(ValueError, match="residue_index not in 1..9"):
            resolve_contact_options(structure, [dict(PocketConstraint("B", [["A", 10]]))])
        with pytest.raises(ValueError, match="atom 'ZZ' not found"):
            resolve_contact_options(structure, [dict(PocketConstraint("A", [["B", "ZZ"]]))])
        with pytest.raises(ValueError, match="needs an 'atom_name'"):
            resolve_contact_options(structure, [dict(PocketConstraint("A", [{"chain_id": "B", "residue_index": 1}]))])


@pytest.mark.parametrize("constrained", [False, True])
def test_compact_and_dense_contact_features_agree_with_padding(ccd, constrained: bool) -> None:
    constraints = [PocketConstraint("B", [["A", 3]]), ContactConstraint(["A", 2], ["C", 4])] if constrained else []
    structure, tokens, options, _ = _featurize(ccd, constraints)
    n = len(tokens)
    dense = process_token_features(tokens, [], structure, max_tokens=n + 2, **options)
    compact = process_token_features(tokens, [], structure, max_tokens=n + 2, compact=True, **options)
    labels = compact["contact_conditioning_idx"]
    assert labels.dtype == torch.uint8
    assert torch.equal(labels[:n, :n], dense["contact_conditioning"][:n, :n].argmax(-1))
    assert torch.equal(compact["contact_threshold"], dense["contact_threshold"])
    for matrix in (labels, dense["contact_conditioning"], dense["contact_threshold"]):
        assert not matrix[n:].any() and not matrix[:, n:].any()


class TestContact:
    def test_contact_sets_a_symmetric_pair(self, ccd):
        _, tokens, _, feats = _featurize(ccd, [ContactConstraint(["A", 2], ["C", 4], max_distance=10.0)])
        cond, thr = feats["contact_conditioning"].argmax(-1), feats["contact_threshold"]
        a2, c4 = _token_of(tokens, 0, res_idx=1), _token_of(tokens, 1, res_idx=3)
        assert cond[a2, c4] == cond[c4, a2] == CC["CONTACT"]
        assert thr[a2, c4] == thr[c4, a2] == 10.0
        assert (cond == CC["CONTACT"]).sum() == 2


class TestBond:
    def test_bond_becomes_a_covalent_token_bond(self, ccd):
        constraint = BondConstraint(["A", 9, "C"], ["C", 1, "N"])
        before, _, _, feats0 = _featurize(ccd, None)
        structure, tokens, _, feats = _featurize(ccd, [constraint])
        assert len(structure.bonds) == len(before.bonds) + 1
        bond = structure.bonds[-1]
        assert bond.type == bond_type_ids["COVALENT"]
        assert (structure.atoms[bond.atom_1].name, structure.atoms[bond.atom_2].name) == ("C", "N")
        assert (bond.chain_1, bond.chain_2) == (0, 1)
        i, j = _token_of(tokens, 0, res_idx=8), _token_of(tokens, 1, res_idx=0)
        assert feats["token_bonds"][i, j, 0] == feats["token_bonds"][j, i, 0] == 1
        # Token-bond types are bond type + 1, as OSS.
        assert feats["type_bonds"][i, j] == feats["type_bonds"][j, i] == bond_type_ids["COVALENT"] + 1
        assert feats["token_bonds"].sum() == feats0["token_bonds"].sum() + 2
        # A bond alone is not a contact condition.
        assert (feats["contact_conditioning"].argmax(-1) == CC["UNSPECIFIED"]).all()

    def test_bond_to_a_ligand_atom(self, ccd):
        structure, tokens, _, feats = _featurize(
            ccd, [BondConstraint(["A", 4, "N"], {"chain_id": "B", "atom_name": "C2"})]
        )
        c2 = next(i for i, a in enumerate(structure.atoms) if a.name == "C2")
        assert structure.bonds[-1].atom_2 == c2
        i, j = _token_of(tokens, 0, res_idx=3), _token_of(tokens, 2, atom_idx=c2)
        assert feats["token_bonds"][i, j, 0] == 1

    def test_unresolvable_bond_atoms_are_errors(self, ccd):
        structure, _, _ = build_structure_from_input({"polymers": _polymers()}, ccd)
        with pytest.raises(ValueError, match="atom 'QQ' not found"):
            apply_bond_constraints(structure, [dict(BondConstraint(["A", 1, "QQ"], ["C", 1, "N"]))])
        with pytest.raises(ValueError, match="not in 1..5"):
            apply_bond_constraints(structure, [dict(BondConstraint(["A", 1, "N"], ["C", 6, "N"]))])
        with pytest.raises(ValueError, match="to itself"):
            apply_bond_constraints(structure, [dict(BondConstraint(["A", 1, "N"], ["A", 1, "N"]))])

    def test_a_polymer_bond_atom_needs_a_residue_index(self, ccd):
        structure, _, _ = build_structure_from_input({"polymers": _polymers()}, ccd)
        with pytest.raises(ValueError, match="needs a 'residue_index'"):
            apply_bond_constraints(structure, [dict(BondConstraint(["A", "N"], ["C", 1, "N"]))])


class TestForcedPotentialFeatures:
    def test_forced_pocket_pairs_binder_atoms_with_pocket_token_atoms(self, ccd):
        structure, tokens, options, _ = _featurize(ccd, [PocketConstraint("B", [["A", 3], ["C", 2]], force=True)])
        feats = process_contact_feature_constraints(tokens, structure, options["pocket_constraints"], None)
        binder = structure.chains[2]
        n_binder = binder.atom_num
        a3, c2 = tokens[_token_of(tokens, 0, res_idx=2)], tokens[_token_of(tokens, 1, res_idx=1)]
        n_pairs = n_binder * (a3.atom_num + c2.atom_num)
        assert feats["contact_pair_index"].shape == (2, n_pairs)
        assert feats["contact_union_index"].unique().tolist() == [0, 1]  # one union per pocket token
        assert feats["contact_negation_mask"].all()
        assert (feats["contact_thresholds"] == 6.0).all()
        assert feats["contact_pair_index"][0].min() >= binder.atom_idx

    def test_forced_contact_pairs_two_tokens(self, ccd):
        structure, tokens, options, _ = _featurize(ccd, [ContactConstraint(["A", 2], ["C", 4], force=True)])
        feats = process_contact_feature_constraints(tokens, structure, None, options["contact_constraints"])
        a2, c4 = tokens[_token_of(tokens, 0, res_idx=1)], tokens[_token_of(tokens, 1, res_idx=3)]
        assert feats["contact_pair_index"].shape == (2, a2.atom_num * c4.atom_num)
        assert feats["contact_union_index"].unique().tolist() == [0]

    def test_unforced_constraints_add_no_potential_features(self, ccd):
        structure, tokens, options, _ = _featurize(ccd, [PocketConstraint("B", [["A", 3]])])
        feats = process_contact_feature_constraints(tokens, structure, options["pocket_constraints"], None)
        assert feats["contact_pair_index"].shape == (2, 0)
        assert process_contact_feature_constraints()["contact_thresholds"].numel() == 0
