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
"""The decode policy and the restore of a designed structure, against the upstream code's own results.

References (``data/PROVENANCE.md``):

* the ``decode_sample`` and ``sample_formatting`` calls of the two upstream runs, which give the policy's input and
  result for the shapes the design task produces,
* ``decode_policy_cases``, synthetic decoder outputs run through the upstream policy, which cover what those runs do
  not: token kinds, tokens without a latent, fixed residues, coordinate groups, and the logits' dtype,
* the generated design of each run and ``restore_cases``, synthetic decoded samples run through the upstream export,
  which cover residue changes, missing atoms, atom order and a chain of one residue.

Tolerances are frozen: integer, bool and string results compare exactly, and floats compare with ``atol=1e-6`` and
``rtol=1e-6``. The coordinates in a file are rounded to three decimals by the writer, so the file's values are compared
with the structure's coordinates after the same rounding.
"""

from __future__ import annotations

from pathlib import Path

import gemmi
import numpy as np
import pyarrow as pa
import pytest
import torch

from bionemo_ir.data.schemas import AnnotatedStructure
from bionemo_ir.data.schemas.amino_acid_components import STANDARD_AMINO_ACIDS, standard_component
from bionemo_ir.data.schemas.vocabulary import TOKEN_TYPE_IDS
from bionemo_ir.models.rfproteina.components import restore as restore_module
from bionemo_ir.models.rfproteina.components.restore import (
    condition_features_on_sequence,
    decode_to_atoms,
    restore_structure,
)
from tests.experimental.design.fixtures import DATA, call, load_batch, load_trace, load_tree

ATOL = 1e-6
RTOL = 1e-6
RUNS = ("unconditional", "partial")
_TYPED = ("chain_id", "res_id", "ins_code", "res_name", "atom_name", "element", "hetero", "occupancy", "b_factor")
#: The annotation columns the restore step writes, in the order the upstream design code writes them.
OUTPUT_ANNOTATIONS = [
    "annotation_expsegmin_1_residue",
    "annotation_expsegmax_1_residue",
    "atomize",
    "condition_sequence_1_residue",
    "condition_coordinate_1_atom",
    "condition_index_1_residue",
    "annotation_src-coordinate-conditioned-region_1_atom",
    "annotation_src-component_1_residue",
    "annotation_src-index-group_1_atom",
    "is_unindexed_insertion",
    "condition_hbond_1_atom",
    "condition_index-group_1_token",
    "condition_InternalCoordinate_1_atom",
    "condition_CoordinateGroup_1_atom",
    "label_entity_id",
    "chain_type",
    "pdbx_formal_charge",
    "chem_comp_type",
]


def structure_from_arrays(path, permutation: np.ndarray | None = None) -> AnnotatedStructure:
    """Build the realized input structure from an upstream array dump (test-only: the reader is another module).

    Every annotation category of the dump goes into ``annotations``, bookkeeping included, so that the restore step is
    shown to ignore what the upstream writer does not write.
    """
    with np.load(path) as dump:
        arrays = {key: dump[key] for key in dump.files if key.startswith("ann/") or key == "coord"}
    if permutation is not None:
        arrays = {key: value[permutation] for key, value in arrays.items()}
    typed = {name: arrays[f"ann/{name}"] for name in _TYPED}
    annotations = {key[4:]: value for key, value in arrays.items() if key.startswith("ann/") and key[4:] not in _TYPED}
    return AnnotatedStructure(coord=arrays["coord"], **typed, annotations=annotations, source=str(path.name))


def realized_structure(name: str) -> AnnotatedStructure:
    """Return the realized input structure of an upstream run."""
    return structure_from_arrays(DATA / f"{name}_input_arrays.npz")


def with_annotation(structure: AnnotatedStructure, name: str, values: np.ndarray) -> AnnotatedStructure:
    """Return a copy of ``structure`` whose annotation ``name`` is ``values``."""
    fields = {field: getattr(structure, field) for field in (*_TYPED, "coord")}
    return AnnotatedStructure(**fields, annotations={**structure.annotations, name: values}, source=structure.source)


def with_field(structure: AnnotatedStructure, **replaced: np.ndarray) -> AnnotatedStructure:
    """Return a copy of ``structure`` with some typed fields replaced."""
    fields = {field: getattr(structure, field) for field in (*_TYPED, "coord")}
    return AnnotatedStructure(
        **{**fields, **replaced}, annotations=dict(structure.annotations), source=structure.source
    )


def protein_features(tokens: int) -> dict[str, torch.Tensor]:
    """Return the features of a protein sample of ``tokens`` residues with no condition beyond the sequence."""
    return {
        "padding_mask": torch.ones(1, tokens, dtype=torch.bool),
        "is_in_context_conditioning": torch.zeros(1, tokens, dtype=torch.bool),
        "supports_local_latent": torch.ones(1, tokens, dtype=torch.bool),
        "token_type": torch.zeros(1, tokens, dtype=torch.int32),
    }


def case_inputs(case: dict) -> tuple[AnnotatedStructure, dict[str, torch.Tensor]]:
    """Return the realized input and the batch features of a ``restore_cases`` entry."""
    base = case["input"]
    if base in ("len1", "all20"):
        return structure_from_arrays(DATA / f"restore_{base}_input_arrays.npz"), protein_features(
            case["decoded"]["residue_type"].shape[1]
        )
    permutation = case["permutation"].numpy() if "permutation" in case else None
    structure = structure_from_arrays(DATA / f"{base}_input_arrays.npz", permutation)
    if "fixed_residues" in case:
        sequence = structure.annotations["condition_sequence_1_residue"].copy()
        for token, name in case["fixed_residues"].items():
            sequence[structure.res_id == int(token) + 1] = name
        structure = with_annotation(structure, "condition_sequence_1_residue", sequence)
    return structure, load_batch(base)


def parsed_categories(text: str) -> dict[str, dict[str, list[str]]]:
    """Parse mmCIF text with gemmi into ``{category: {column: unquoted values}}``, keeping ``.`` and ``?``."""
    block = gemmi.cif.read_string(text).sole_block()
    result: dict[str, dict[str, list[str]]] = {}
    for item in block:
        if item.loop is not None:
            tags = item.loop.tags
        elif item.pair is not None:
            tags = [item.pair[0]]
        else:
            continue
        category = tags[0].split(".")[0].removeprefix("_")
        table = block.get_mmcif_category(f"_{category}.", raw=True)
        result[category] = {
            column: [v if v in (".", "?") else gemmi.cif.as_string(v) for v in values]
            for column, values in table.items()
        }
    return result


def read_zst(path) -> str:
    with pa.input_stream(pa.py_buffer(Path(path).read_bytes()), compression="zstd") as stream:
        return stream.read().decode()


def assert_decoded_equal(actual: dict[str, torch.Tensor], expected: dict[str, torch.Tensor]) -> None:
    """Compare a decode result with a reference: keys, dtypes and shapes, exact for int and bool, frozen for float."""
    assert sorted(actual) == sorted(expected)
    for key, want in expected.items():
        got = actual[key]
        assert got.dtype == want.dtype and got.shape == want.shape, (key, got.dtype, got.shape, want.dtype, want.shape)
        if want.dtype.is_floating_point:
            torch.testing.assert_close(got, want, atol=ATOL, rtol=RTOL)
        else:
            assert torch.equal(got, want), key


# ---------------------------------------------------------------------------------------------------------------------
# The vocabulary tables the policy indexes
# ---------------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def policy_cases() -> dict:
    return load_tree(DATA / "decode_policy_cases.npz")


def test_the_class_names_and_token_kinds_are_the_upstream_ones(policy_cases: dict) -> None:
    names = restore_module._class_names()
    assert list(names) == policy_cases["class_names"]
    groups = dict(zip(names, restore_module._vocabulary().groups, strict=True))
    assert groups == {name: policy_cases["class_groups"][name] for name in names}
    assert restore_module._NUM_TOKEN_KINDS == max(policy_cases["token_type_ids"].values()) + 1
    assert restore_module._PROTEIN_KIND == policy_cases["token_type_ids"]["aa"]


def test_the_allowed_residue_classes_per_token_kind_are_the_upstream_ones(policy_cases: dict) -> None:
    assert torch.equal(restore_module._allowed_residue_types(), policy_cases["tables"]["allowed_residue_types"])


def test_the_legal_atom_slots_per_class_are_the_upstream_ones_except_for_unknown(policy_cases: dict) -> None:
    upstream = policy_cases["tables"]["legal_slots"]
    mine = restore_module._legal_slots()
    differing = [restore_module._class_names()[c] for c in (upstream != mine).any(dim=1).nonzero().flatten().tolist()]
    # The vendored row of the unknown residue lists no atoms, and the upstream resource lists N, CA, C and O. Either is
    # accepted until that row is corrected; no other class may differ.
    assert differing in ([], ["UNK"])
    unknown = restore_module._class_names().index("UNK")
    assert set(mine[unknown].nonzero().flatten().tolist()) <= set(upstream[unknown].nonzero().flatten().tolist())


def test_every_decoded_atom_of_an_amino_acid_is_defined_by_its_component() -> None:
    vocabulary = restore_module._vocabulary()
    for index, name in enumerate(restore_module._class_names()):
        if name not in STANDARD_AMINO_ACIDS:
            continue
        placed = {vocabulary.atom_slots[index][slot] for slot in vocabulary.atom37_occupancy()[index]}
        defined = {atom.name for atom in standard_component(name).atoms}
        assert placed <= defined, (name, placed - defined)


def test_the_class_indices_equal_the_residue_types_of_the_batch() -> None:
    structure = realized_structure("partial")
    starts = np.flatnonzero(np.r_[True, structure.res_id[1:] != structure.res_id[:-1]])
    names = restore_module._class_names()
    expected = load_batch("partial")["residue_type"][0].tolist()
    assert [names.index(str(name)) for name in structure.res_name[starts]] == expected


# ---------------------------------------------------------------------------------------------------------------------
# The decode policy
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("run", RUNS)
def test_the_policy_reproduces_the_formatting_of_each_run(run: str) -> None:
    trace, batch = load_trace(run), load_batch(run)
    formatted = call(trace, "sample_formatting")
    assert formatted["ret_mode"] == "coors37_n_aatype"
    # The recorded decoder result is the one the numerical decoder returned after the substitution, so the policy
    # applied to it must give the recorded result of the formatting call.
    actual = decode_to_atoms(call(trace, "decode_sample")["result"], batch, formatted["sequence_logits"])
    assert_decoded_equal(actual, formatted["result"])


@pytest.mark.parametrize("run", RUNS)
def test_the_substitution_gives_every_designable_token_the_predicted_residue(run: str) -> None:
    trace, batch = load_trace(run), load_batch(run)
    logits = call(trace, "sample_formatting")["sequence_logits"]
    conditioned = condition_features_on_sequence(batch, logits)
    sequence = conditioned["condition_sequence_1_residue"]
    mask_class = restore_module._class_names().index("<M>")
    assert not (sequence == mask_class).any()
    # Every token is protein and free, so the substitution is the arg-max of the logits allowed for protein.
    allowed = restore_module._allowed_residue_types()[0]
    expected = logits.masked_fill(~allowed, torch.finfo(logits.dtype).min).argmax(dim=-1)
    assert torch.equal(sequence, expected)
    # Nothing else changes, and the input is left alone.
    assert all(conditioned[key] is batch[key] for key in batch if key != "condition_sequence_1_residue")
    assert (batch["condition_sequence_1_residue"] == mask_class).all()


CASE_NAMES = (
    "protein_conditioned",
    "protein_decoder_sequence",
    "protein_fixed_residues",
    "mixed_kinds",
    "tokens_without_latent",
    "coordinate_groups",
    "no_token_type",
    "float_logits",
)


@pytest.mark.parametrize("name", CASE_NAMES)
def test_the_policy_reproduces_the_upstream_result_on_synthetic_decoder_output(policy_cases: dict, name: str) -> None:
    case = policy_cases["cases"][name]
    actual = decode_to_atoms(
        case["predictions"],
        case["features"],
        case["sequence_logits"],
        condition_on_sequence=case["condition_on_sequence"],
        backbone=case["backbone"],
    )
    assert_decoded_equal(actual, case["expected"])
    if case["condition_on_sequence"]:
        conditioned = condition_features_on_sequence(case["features"], case["sequence_logits"])
        assert torch.equal(conditioned["condition_sequence_1_residue"], case["expected_sequence"])


def test_the_policy_covers_what_it_claims_to(policy_cases: dict) -> None:
    """The reference cases must exercise each branch, or the equality above proves less than it says."""
    cases = policy_cases["cases"]
    expected = {name: case["expected"] for name, case in cases.items()}
    assert (expected["tokens_without_latent"]["residue_type"] == -1).any()
    assert (expected["mixed_kinds"]["residue_type"] == -1).any()
    classes = restore_module._vocabulary().groups
    assert {classes[c] for c in expected["mixed_kinds"]["residue_type"].flatten().tolist() if c >= 0} >= {
        "aa",
        "rna",
        "dna",
    }
    fixed = cases["protein_fixed_residues"]
    kept = fixed["features"]["condition_sequence_1_residue"] != restore_module._class_names().index("<M>")
    assert kept.any() and torch.equal(
        fixed["expected"]["residue_type"][kept & fixed["predictions"]["emit_mask"]],
        fixed["features"]["condition_sequence_1_residue"][kept & fixed["predictions"]["emit_mask"]],
    )
    assert (cases["coordinate_groups"]["features"]["condition_CoordinateGroup_1_atom"] >= 0).any()
    assert cases["protein_decoder_sequence"]["condition_on_sequence"] is False
    assert cases["float_logits"]["sequence_logits"].dtype == torch.float32
    assert cases["protein_conditioned"]["sequence_logits"].dtype == torch.bfloat16


def test_a_token_without_a_latent_needs_the_sampled_backbone(policy_cases: dict) -> None:
    case = policy_cases["cases"]["tokens_without_latent"]
    with pytest.raises(ValueError, match="backbone"):
        decode_to_atoms(case["predictions"], case["features"], case["sequence_logits"])


def test_conditioning_on_the_sequence_needs_logits_over_every_class(policy_cases: dict) -> None:
    case = policy_cases["cases"]["protein_conditioned"]
    with pytest.raises(ValueError, match="sequence logits"):
        decode_to_atoms(case["predictions"], case["features"], None)
    with pytest.raises(ValueError, match="147 classes"):
        decode_to_atoms(case["predictions"], case["features"], case["sequence_logits"][..., :33])


def test_the_policy_names_a_missing_feature(policy_cases: dict) -> None:
    case = policy_cases["cases"]["protein_conditioned"]
    features = {key: value for key, value in case["features"].items() if key != "supports_local_latent"}
    with pytest.raises(ValueError, match="supports_local_latent"):
        condition_features_on_sequence(features, case["sequence_logits"])
    with pytest.raises(ValueError, match="padding_mask"):
        decode_to_atoms(case["predictions"], {}, None, condition_on_sequence=False)


def test_a_token_kind_outside_the_table_is_refused(policy_cases: dict) -> None:
    case = policy_cases["cases"]["protein_conditioned"]
    features = {**case["features"], "token_type": case["features"]["token_type"] + 20}
    with pytest.raises(ValueError, match="token_type"):
        condition_features_on_sequence(features, case["sequence_logits"])


def test_the_policy_leaves_its_inputs_alone(policy_cases: dict) -> None:
    case = policy_cases["cases"]["tokens_without_latent"]
    before = {
        "predictions": {key: value.clone() for key, value in case["predictions"].items()},
        "features": {key: value.clone() for key, value in case["features"].items()},
        "logits": case["sequence_logits"].clone(),
    }
    decode_to_atoms(case["predictions"], case["features"], case["sequence_logits"], backbone=case["backbone"])
    assert all(torch.equal(case["predictions"][key], before["predictions"][key]) for key in before["predictions"])
    assert all(torch.equal(case["features"][key], before["features"][key]) for key in before["features"])
    assert torch.equal(case["sequence_logits"], before["logits"])


# ---------------------------------------------------------------------------------------------------------------------
# The restore of the structure, column by column against the written file
# ---------------------------------------------------------------------------------------------------------------------


def assert_structure_matches_file(structure: AnnotatedStructure, text: str) -> list[str]:
    """Compare every ``_atom_site`` column of a file with the structure, and return the columns compared."""
    site = parsed_categories(text)["atom_site"]
    count = structure.n_atoms
    assert all(len(values) == count for values in site.values())

    def column(name: str) -> np.ndarray:
        return np.array(site[name])

    def expect_strings(name: str, expected: np.ndarray) -> None:
        assert column(name).tolist() == np.asarray(expected).astype(str).tolist(), name

    def expect_floats(name: str, expected: np.ndarray) -> None:
        got = column(name).astype(np.float64)
        np.testing.assert_allclose(got, np.asarray(expected, dtype=np.float64), atol=ATOL, rtol=RTOL, equal_nan=True)

    expect_strings("label_atom_id", structure.atom_name)
    expect_strings("auth_atom_id", structure.atom_name)
    expect_strings("label_comp_id", structure.res_name)
    expect_strings("label_asym_id", structure.chain_id)
    expect_strings("label_seq_id", structure.res_id)
    expect_strings("type_symbol", structure.element)
    expect_strings("group_PDB", np.where(structure.hetero, "HETATM", "ATOM"))
    expect_strings("pdbx_PDB_ins_code", np.where(structure.ins_code == "", ".", structure.ins_code))
    expect_floats("occupancy", structure.occupancy)
    expect_floats("B_iso_or_equiv", structure.b_factor)
    for axis, label in enumerate(("Cartn_x", "Cartn_y", "Cartn_z")):
        # The file holds the coordinate rounded to three decimals.
        expect_floats(label, np.round(structure.coord, 3)[:, axis])
    compared = []
    for name, values in structure.annotations.items():
        if name in ("chem_comp_type", "chain_type"):
            continue  # the type of a component and the kind of a chain, neither of which is an atom column
        if values.ndim == 1 and name in site:
            # A formal charge is an integer in the structure and the file prints no charge as ``?``.
            expect_strings(
                name, np.where(values == 0, "?", np.char.mod("%+d", values)) if name == "pdbx_formal_charge" else values
            )
            compared.append(name)
    return compared


@pytest.mark.parametrize("run", RUNS)
def test_restore_reproduces_every_atom_site_column_of_the_generated_design(run: str) -> None:
    trace, batch = load_trace(run), load_batch(run)
    decoded = decode_to_atoms(
        call(trace, "decode_sample")["result"], batch, call(trace, "sample_formatting")["sequence_logits"]
    )
    structure = restore_structure(decoded, batch, realized_structure(run))
    compared = assert_structure_matches_file(structure, read_zst(DATA / f"{run}_generated.cif.zst"))
    assert compared == [
        name
        for name in OUTPUT_ANNOTATIONS
        if name
        not in ("condition_coordinate_1_atom", "condition_InternalCoordinate_1_atom", "chem_comp_type", "chain_type")
    ]
    block = parsed_categories(read_zst(DATA / f"{run}_generated.cif.zst"))
    for name in ("condition_coordinate_1_atom", "condition_InternalCoordinate_1_atom"):
        got = np.stack([np.array(block[name][f"val{k}"], dtype=np.float64) for k in range(3)], axis=1)
        np.testing.assert_allclose(structure.annotations[name], got, atol=ATOL, rtol=RTOL, equal_nan=True)


RESTORE_CASES = (
    "unc_all20",
    "unc_sparse",
    "part_same",
    "part_mutate",
    "part_shrink",
    "perm_shrink",
    "perm_mutate",
    "part_fixed",
    "len1_lys",
    "all20_same",
    "all20_mutate",
)


@pytest.mark.parametrize("name", RESTORE_CASES)
def test_restore_reproduces_every_atom_site_column_of_the_upstream_export(name: str) -> None:
    case = load_tree(DATA / "restore_cases.npz")["cases"][name]
    structure, features = case_inputs(case)
    designed = restore_structure(case["decoded"], features, structure)
    assert_structure_matches_file(designed, read_zst(DATA / f"restore_{name}.cif.zst"))


def test_the_restore_cases_cover_what_they_claim_to() -> None:
    """A case that never reaches a branch proves nothing about it: check each one reaches its own."""
    cases = load_tree(DATA / "restore_cases.npz")["cases"]
    classes = restore_module._class_names()

    def residues(name: str) -> list[str]:
        return [classes[c] for c in cases[name]["decoded"]["residue_type"][0].tolist()]

    assert set(residues("unc_all20")) == set(STANDARD_AMINO_ACIDS)
    oxygen = cases["unc_all20"]["decoded"]["atom_mask"][0, :, 36]
    assert oxygen.sum() == 3 and cases["len1_lys"]["decoded"]["atom_mask"][0, 0, 36]
    # The unchanged sample keeps the input's sequence; the mutated one changes some residues and the shrunk one only
    # to residues with fewer atoms.
    same = residues("part_same")
    assert residues("part_mutate") != same and residues("part_shrink") != same
    assert {name for name, old in zip(residues("part_shrink"), same, strict=True) if name != old} <= {"GLY", "ALA"}
    assert cases["perm_shrink"]["permutation"].shape == cases["perm_mutate"]["permutation"].shape
    assert cases["part_fixed"]["fixed_residues"]


def residue_orders(structure: AnnotatedStructure) -> list[tuple[list[str], list[str]]]:
    """Return, per residue, its atom names as held and in the dictionary's order."""
    result = []
    for residue in np.unique(structure.res_id):
        selected = structure.res_id == residue
        names = structure.atom_name[selected].tolist()
        listed = [a.name for a in standard_component(str(structure.res_name[selected][0])).atoms]
        result.append((names, [name for name in listed if name in names]))
    return result


def test_restore_keeps_the_input_atom_order_unless_a_residue_gains_an_atom() -> None:
    """The upstream export reorders atoms to the dictionary's order only after an insertion."""
    cases = load_tree(DATA / "restore_cases.npz")["cases"]
    structure, features = case_inputs(cases["perm_shrink"])
    kept = restore_structure(cases["perm_shrink"]["decoded"], features, structure)
    # No residue gains an atom, so the shuffled order of the input survives.
    assert any(held != listed for held, listed in residue_orders(kept))
    structure, features = case_inputs(cases["perm_mutate"])
    ordered = restore_structure(cases["perm_mutate"]["decoded"], features, structure)
    assert all(held == listed for held, listed in residue_orders(ordered))


def test_restore_keeps_atom_ids_only_when_no_residue_gained_an_atom() -> None:
    cases = load_tree(DATA / "restore_cases.npz")["cases"]
    structure, features = case_inputs(cases["part_same"])
    same = restore_structure(cases["part_same"]["decoded"], features, structure)
    assert np.array_equal(same.annotations["atom_id"], structure.annotations["atom_id"][structure.atom_name != "OXT"])
    structure, features = case_inputs(cases["part_mutate"])
    assert "atom_id" not in restore_structure(cases["part_mutate"]["decoded"], features, structure).annotations


def test_a_structure_without_atom_numbers_is_numbered_by_position_when_no_residue_gained_an_atom() -> None:
    """Upstream's realization numbers atoms by position, so a structure that lacks the numbers gets the same output."""
    cases = load_tree(DATA / "restore_cases.npz")["cases"]
    for name in ("part_same", "part_shrink", "all20_same"):
        structure, features = case_inputs(cases[name])
        assert np.array_equal(structure.annotations["atom_id"], np.arange(structure.n_atoms))
        bare = AnnotatedStructure(
            **{f: getattr(structure, f) for f in (*_TYPED, "coord")},
            annotations={k: v for k, v in structure.annotations.items() if k != "atom_id"},
        )
        with_numbers = restore_structure(cases[name]["decoded"], features, structure)
        without = restore_structure(cases[name]["decoded"], features, bare)
        assert np.array_equal(without.annotations["atom_id"], with_numbers.annotations["atom_id"])


#: Columns the output has only when the input has them.
OPTIONAL_ANNOTATIONS = (
    "condition_coordinate_1_atom",
    "condition_index_1_residue",
    "condition_hbond_1_atom",
    "condition_index-group_1_token",
)


def test_restore_writes_an_optional_condition_column_only_when_the_input_has_it() -> None:
    cases = load_tree(DATA / "restore_cases.npz")["cases"]
    structure, features = case_inputs(cases["all20_mutate"])
    assert not any(name in structure.annotations for name in OPTIONAL_ANNOTATIONS)
    designed = restore_structure(cases["all20_mutate"]["decoded"], features, structure)
    assert list(designed.annotations) == [
        name for name in OUTPUT_ANNOTATIONS if name not in OPTIONAL_ANNOTATIONS or name in structure.annotations
    ]
    # Dropping every optional column from a full input gives the same short output.
    structure, features = case_inputs(cases["part_mutate"])
    short = AnnotatedStructure(
        **{f: getattr(structure, f) for f in (*_TYPED, "coord")},
        annotations={k: v for k, v in structure.annotations.items() if k not in OPTIONAL_ANNOTATIONS},
    )
    designed = restore_structure(cases["part_mutate"]["decoded"], features, short)
    assert list(designed.annotations) == [name for name in OUTPUT_ANNOTATIONS if name not in OPTIONAL_ANNOTATIONS]


@pytest.mark.parametrize("run", RUNS)
def test_restore_writes_the_columns_of_the_upstream_export_and_no_bookkeeping(run: str) -> None:
    trace, batch = load_trace(run), load_batch(run)
    decoded = decode_to_atoms(
        call(trace, "decode_sample")["result"], batch, call(trace, "sample_formatting")["sequence_logits"]
    )
    structure = realized_structure(run)
    assert "token_id" in structure.annotations and "chain_type" in structure.annotations  # bookkeeping on the input
    designed = restore_structure(decoded, batch, structure)
    assert list(designed.annotations) == OUTPUT_ANNOTATIONS
    assert designed.categories == {}
    assert designed.coord.dtype == np.float32 and designed.coord.shape == (designed.n_atoms, 3)


def test_padding_tokens_do_not_change_the_restored_structure(partial_run: tuple) -> None:
    decoded, batch, structure = partial_run
    pad = 3

    def padded(value: torch.Tensor, fill: float | bool) -> torch.Tensor:
        extra = torch.full((1, pad, *value.shape[2:]), fill, dtype=value.dtype)
        return torch.cat([value, extra], dim=1)

    wide_decoded = {
        "coors": padded(decoded["coors"], 7.0),
        "atom_mask": padded(decoded["atom_mask"], True),
        "residue_type": padded(decoded["residue_type"], 5),
        "padding_mask": padded(decoded["padding_mask"], False),
    }
    wide_batch = {
        key: padded(value, False if value.dtype == torch.bool else 0)
        if torch.is_tensor(value) and value.shape[1:2] == (100,)
        else value
        for key, value in batch.items()
    }
    plain = restore_structure(decoded, batch, structure)
    wide = restore_structure(wide_decoded, wide_batch, structure)
    assert plain.atom_name.tolist() == wide.atom_name.tolist()
    assert np.array_equal(plain.coord, wide.coord)
    assert all(
        np.array_equal(plain.annotations[k], wide.annotations[k], equal_nan=plain.annotations[k].dtype.kind == "f")
        for k in plain.annotations
    )


def test_restore_leaves_the_input_structure_alone() -> None:
    run = "partial"
    trace, batch = load_trace(run), load_batch(run)
    decoded = decode_to_atoms(
        call(trace, "decode_sample")["result"], batch, call(trace, "sample_formatting")["sequence_logits"]
    )
    structure = realized_structure(run)
    before = {name: value.copy() for name, value in structure.annotations.items()}
    coord = structure.coord.copy()
    restore_structure(decoded, batch, structure)
    assert np.array_equal(structure.coord, coord)
    assert all(
        np.array_equal(structure.annotations[name], value, equal_nan=value.dtype.kind == "f")
        for name, value in before.items()
    )


def test_restore_takes_the_conditioned_sequence_the_input_states() -> None:
    cases = load_tree(DATA / "restore_cases.npz")["cases"]
    case = cases["part_fixed"]
    structure, features = case_inputs(case)
    designed = restore_structure(case["decoded"], features, structure)
    for token, name in case["fixed_residues"].items():
        residue = designed.res_id == int(token) + 1
        assert set(designed.annotations["condition_sequence_1_residue"][residue]) == {name}
        assert set(designed.res_name[residue]) == {name}
    free = ~np.isin(designed.res_id, [int(t) + 1 for t in case["fixed_residues"]])
    assert set(designed.annotations["condition_sequence_1_residue"][free]) == {"<M>"}


# ---------------------------------------------------------------------------------------------------------------------
# What restore refuses
# ---------------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def partial_run() -> tuple[dict, dict, AnnotatedStructure]:
    trace, batch = load_trace("partial"), load_batch("partial")
    decoded = decode_to_atoms(
        call(trace, "decode_sample")["result"], batch, call(trace, "sample_formatting")["sequence_logits"]
    )
    return decoded, batch, realized_structure("partial")


def _with_terminal_oxygen(decoded: dict, structure: AnnotatedStructure, tokens: tuple[int, ...]) -> dict:
    """Return ``decoded`` with the terminal oxygen placed on each of ``tokens``."""
    placed = {key: value.clone() for key, value in decoded.items()}
    starts = restore_module._token_starts(structure)
    vocabulary = restore_module._vocabulary()
    for token in tokens:
        name = str(structure.res_name[starts[token]])
        slot = vocabulary.atom_slots[restore_module._class_names().index(name)].index("OXT")
        placed["atom_mask"][0, token, slot] = True
    return placed


def column_with(structure: AnnotatedStructure, name: str, index: int, value) -> AnnotatedStructure:
    values = structure.annotations[name].copy()
    values[index] = value
    return with_annotation(structure, name, values)


def test_the_unmodified_inputs_are_accepted(partial_run: tuple) -> None:
    decoded, batch, structure = partial_run
    assert restore_structure(decoded, batch, structure).n_atoms == 832


def _unindexed(
    decoded: dict, batch: dict, structure: AnnotatedStructure, token: int
) -> tuple[dict, dict, AnnotatedStructure]:
    """Return the run with one whole residue unindexed, in the input and in the batch alike."""
    starts = restore_module._token_starts(structure)
    stops = np.append(starts[1:], structure.n_atoms)
    index = structure.annotations["condition_index_1_residue"].copy()
    index[starts[token] : stops[token]] = False
    in_context = {**batch, "is_in_context_conditioning": batch["is_in_context_conditioning"].clone()}
    in_context["is_in_context_conditioning"][0, token] = True
    return decoded, in_context, with_annotation(structure, "condition_index_1_residue", index)


def test_restore_drops_an_unindexed_residue_and_keeps_the_rest(partial_run: tuple) -> None:
    """An unindexed region is in-context conditioning, so the design does not contain it."""
    decoded, batch, structure = partial_run
    whole = restore_structure(decoded, batch, structure)
    starts = restore_module._token_starts(structure)
    designed = restore_structure(*_unindexed(decoded, batch, structure, 5))
    assert designed.n_atoms < whole.n_atoms
    assert len(restore_module._token_starts(designed)) == len(starts) - 1
    dropped = int(structure.res_id[starts[5]])
    assert dropped not in set(designed.res_id.tolist())
    kept = whole.res_id != dropped
    assert np.array_equal(designed.res_name, whole.res_name[kept])
    assert np.array_equal(designed.atom_name, whole.atom_name[kept])
    assert np.allclose(designed.coord, whole.coord[kept], equal_nan=True)


def test_restore_refuses_an_input_whose_index_disagrees_with_the_batch(partial_run: tuple) -> None:
    decoded, batch, structure = partial_run
    _, in_context, unindexed = _unindexed(decoded, batch, structure, 5)
    with pytest.raises(ValueError, match="in-context"):
        restore_structure(decoded, batch, unindexed)
    with pytest.raises(ValueError, match="in-context"):
        restore_structure(decoded, in_context, structure)


def test_restore_refuses_a_residue_that_is_indexed_in_part(partial_run: tuple) -> None:
    decoded, batch, structure = partial_run
    changed = column_with(structure, "condition_index_1_residue", 5, False)
    with pytest.raises(ValueError, match="inside a token"):
        restore_structure(decoded, batch, changed)


def test_restore_refuses_an_input_that_is_in_context_throughout(partial_run: tuple) -> None:
    decoded, batch, structure = partial_run
    index = np.zeros_like(structure.annotations["condition_index_1_residue"])
    in_context = {**batch, "is_in_context_conditioning": batch["is_in_context_conditioning"].clone()}
    in_context["is_in_context_conditioning"][0, batch["padding_mask"][0]] = True
    with pytest.raises(ValueError, match="no residue"):
        restore_structure(decoded, in_context, with_annotation(structure, "condition_index_1_residue", index))


def test_restore_refuses_an_unindexed_insertion_from_an_earlier_design(partial_run: tuple) -> None:
    decoded, batch, structure = partial_run
    with pytest.raises(NotImplementedError, match="insertion"):
        restore_structure(decoded, batch, column_with(structure, "is_unindexed_insertion", 7, True))
    with pytest.raises(NotImplementedError, match="insertion"):
        restore_structure(decoded, batch, column_with(structure, "annotation_src-index-group_1_atom", 7, 1))
    # Indexed coordinate-conditioned provenance labels from an earlier design round-trip cleanly (reset & recomputed).
    round_tripped = restore_structure(
        decoded, batch, column_with(structure, "annotation_src-coordinate-conditioned-region_1_atom", 7, "A3")
    )
    assert round_tripped.n_atoms > 0
    # Float residue-level sequence-probability columns containing NaNs round-trip cleanly without duplication.
    prob_col = "condition_sequence-probability-ALA_1_residue"
    with_probs = with_annotation(structure, prob_col, np.full(structure.n_atoms, np.nan, dtype=np.float32))
    batch_with_probs = {**batch, prob_col: batch[prob_col].clone()}
    batch_with_probs[prob_col][0, 0] = 0.7
    restored_probs = restore_structure(decoded, batch_with_probs, with_probs)
    assert prob_col in restored_probs.annotations
    assert restored_probs.annotations[prob_col].shape == (restored_probs.n_atoms,)
    assert float(restored_probs.annotations[prob_col][0]) == pytest.approx(0.7)
    # Carried float residue-level annotations with NaNs do not fail _per_residue equality.
    custom_col = "condition_custom_float_1_residue"
    with_custom = with_annotation(structure, custom_col, np.full(structure.n_atoms, np.nan, dtype=np.float32))
    restored_custom = restore_structure(decoded, batch, with_custom)
    assert custom_col in restored_custom.annotations and np.isnan(restored_custom.annotations[custom_col]).all()


def test_restore_refuses_atomized_residues(partial_run: tuple) -> None:
    decoded, batch, structure = partial_run
    with pytest.raises(NotImplementedError, match="atomized"):
        restore_structure(decoded, batch, column_with(structure, "atomize", 0, True))


#: The atom37 slot of the alpha carbon, which every residue occupies.
_CA_SLOT = 1


def _with_internal_group(batch: dict, tokens: tuple[int, ...], group: int = 1) -> dict:
    """Return the batch with the CA of each token placed inside coordinate group ``group``."""
    internal = batch["condition_InternalCoordinate_1_atom"].clone()
    groups = batch["condition_CoordinateGroup_1_atom"].clone()
    for offset, token in enumerate(tokens):
        internal[0, token, _CA_SLOT] = torch.tensor([float(offset), 2.0 * offset, 0.0])
        groups[0, token, _CA_SLOT] = group
    return {
        **batch,
        "condition_InternalCoordinate_1_atom": internal,
        "condition_CoordinateGroup_1_atom": groups,
    }


def test_restore_fits_a_group_of_internal_coordinates_onto_the_design(partial_run: tuple) -> None:
    """An internal coordinate states where an atom sits inside its group, not in the frame of the structure.

    The group as a whole is fitted onto the design's coordinates with one rigid transform, which is what upstream's
    ``insert_internal_coord_conditioned_groups`` does, and the fit is what the staged coordinates hold.
    """
    decoded, batch, structure = partial_run
    tokens = (2, 4, 6, 8)
    designed = restore_structure(decoded, _with_internal_group(batch, tokens), structure)
    staged = designed.annotations["annotation_coords-with-insertion_1_atom"]
    stated = np.isfinite(designed.annotations["condition_InternalCoordinate_1_atom"]).all(axis=-1)
    assert int(stated.sum()) == len(tokens)
    assert (designed.annotations["condition_CoordinateGroup_1_atom"][stated] == 1).all()
    # A fit is rigid, so it keeps every distance inside the group and leaves every other atom alone.
    assert np.allclose(staged[~stated], designed.coord[~stated], equal_nan=True)
    seats = staged[stated].astype(np.float64)
    offsets = np.array([[float(i), 2.0 * i, 0.0] for i in range(len(tokens))])
    for i in range(len(tokens)):
        for j in range(len(tokens)):
            assert np.isclose(np.linalg.norm(seats[i] - seats[j]), np.linalg.norm(offsets[i] - offsets[j]), atol=1e-5)
    # The fitted atoms also name the component they came from, as an absolutely placed one does.
    assert set(designed.annotations["annotation_src-coordinate-conditioned-region_1_atom"][stated]) != {"."}


def test_restore_refuses_a_group_too_small_to_fit(partial_run: tuple) -> None:
    decoded, batch, structure = partial_run
    with pytest.raises(ValueError, match="needs three"):
        restore_structure(decoded, _with_internal_group(batch, (2, 4)), structure)


def test_an_absolute_coordinate_condition_is_carried_from_the_batch(partial_run: tuple) -> None:
    """A fixed coordinate reaches the output in the frame of the batch, and puts its atom in a coordinate group.

    The structure's own column is not read: it states the condition in the frame of the input file, while the output
    lives in the frame the centring left the coordinates in. ``test_restore_conditioned.py`` pins both against the
    structure upstream restores for a real motif input.
    """
    decoded, batch, structure = partial_run
    coordinates = batch["condition_coordinate_1_atom"].clone()
    groups = batch["condition_CoordinateGroup_1_atom"].clone()
    coordinates[0, 2, 1] = torch.tensor([1.0, 2.0, 3.0])
    groups[0, 2, 1] = 0
    conditioned = {
        **batch,
        "condition_coordinate_1_atom": coordinates,
        "condition_CoordinateGroup_1_atom": groups,
    }
    design = restore_structure(decoded, conditioned, structure)
    fixed = np.isfinite(design.annotations["condition_coordinate_1_atom"]).all(axis=-1)
    assert int(fixed.sum()) == 1
    assert design.atom_name[fixed].tolist() == ["CA"]
    np.testing.assert_allclose(design.annotations["condition_coordinate_1_atom"][fixed][0], [1.0, 2.0, 3.0])
    assert design.annotations["condition_CoordinateGroup_1_atom"][fixed].tolist() == [0]
    assert set(design.annotations["condition_CoordinateGroup_1_atom"][~fixed].tolist()) == {-1}
    # The input's own column stays out of it; only the batch decides.
    unconditioned = restore_structure(decoded, batch, structure)
    assert not np.isfinite(unconditioned.annotations["condition_coordinate_1_atom"]).any()


def test_a_condition_restore_has_no_rule_for_is_carried_from_the_input(partial_run: tuple) -> None:
    """A hotspot, a solvent-exposure bin, an interaction, a CATH label: the output states what the input states.

    Restore does nothing with these; upstream's export leaves them on its array with the input's values, so restore
    carries them. A per-residue condition is held to one value per residue, and a per-atom one travels atom by atom.
    ``test_restore_conditioned.py`` pins them against 48 real benchmark inputs that carry one.
    """
    decoded, batch, structure = partial_run
    hotspot = np.zeros(structure.n_atoms, dtype=bool)
    hotspot[4] = True
    rasa = np.zeros(structure.n_atoms, dtype=np.int64)
    rasa[4] = 3
    label = np.full(structure.n_atoms, "2.60.40.x")
    carried = with_annotation(
        with_annotation(
            with_annotation(structure, "condition_hotspot_1_atom", hotspot), "condition_rasa-binned_1_atom", rasa
        ),
        "condition_cath-label_1_residue",
        label,
    )
    design = restore_structure(decoded, batch, carried)
    assert int(design.annotations["condition_hotspot_1_atom"].sum()) == 1
    assert design.annotations["condition_hotspot_1_atom"][4]
    assert design.annotations["condition_rasa-binned_1_atom"][4] == 3
    assert int((design.annotations["condition_rasa-binned_1_atom"] != 0).sum()) == 1
    assert set(design.annotations["condition_cath-label_1_residue"].tolist()) == {"2.60.40.x"}
    # The hydrogen-bond condition is one of these: it used to be refused, and is now carried like the rest.
    bonded = restore_structure(decoded, batch, column_with(structure, "condition_hbond_1_atom", 4, 1))
    assert bonded.annotations["condition_hbond_1_atom"][4] == 1


def test_a_condition_of_one_value_per_residue_must_not_vary_inside_one(partial_run: tuple) -> None:
    """A residue-level condition states one value for the residue, so two values in it have no residue value."""
    decoded, batch, structure = partial_run
    label = np.full(structure.n_atoms, "2.60.40.x")
    label[4] = "1.x.x.x"
    with pytest.raises(ValueError, match="varies within a residue"):
        restore_structure(decoded, batch, with_annotation(structure, "condition_cath-label_1_residue", label))


def test_restore_refuses_a_condition_of_several_values_per_atom(partial_run: tuple) -> None:
    """Restore carries a condition of one value per atom. A pair annotation indexes atoms and cannot be carried."""
    decoded, batch, structure = partial_run
    pair = np.zeros((structure.n_atoms, 2), dtype=np.int64)
    with pytest.raises(NotImplementedError, match="condition_basepair_2_residue has 2 per atom"):
        restore_structure(decoded, batch, with_annotation(structure, "condition_basepair_2_residue", pair))


@pytest.mark.parametrize("name", ["NAG", "UNK"])
def test_restore_refuses_residues_it_has_no_layout_for(partial_run: tuple, name: str) -> None:
    """A glycan and the unknown residue are classes of the vocabulary that restore does not lay out.

    The vendored table gives the unknown residue no atoms where the upstream resource gives it four, and no design
    of this task holds a glycan. A nucleotide and a modified amino acid are laid out and are restored; a residue the
    vocabulary does not name at all is a ligand, which is several tokens of one residue and so cannot be made by
    renaming a residue of this fixture. ``test_restore_conditioned.py`` pins all three against upstream.
    """
    decoded, batch, structure = partial_run
    residue_names = structure.res_name.astype("<U8")
    residue_names[structure.res_id == 5] = name
    with pytest.raises(NotImplementedError, match=f"'{name}'"):
        restore_structure(decoded, batch, with_field(structure, res_name=residue_names))


def test_restore_names_an_expandable_segment_that_was_not_realized(partial_run: tuple) -> None:
    decoded, batch, structure = partial_run
    residue_names = structure.res_name.astype("<U8")
    residue_names[structure.res_id == 5] = "100-100"
    with pytest.raises(ValueError, match="not realized"):
        restore_structure(decoded, batch, with_field(structure, res_name=residue_names))


def test_a_chain_of_one_residue_beside_a_chain_of_many_keeps_its_oxygen(partial_run: tuple) -> None:
    """The count of residues is per chain, as upstream's ``polymer_terminal_oxygen_mask`` is.

    The decoder is told to place a terminal oxygen on the last residue of each chain. The chain of many residues
    loses it, because there the oxygen ends a polymer; the chain of one is a free amino acid and keeps it.
    """
    decoded, batch, structure = partial_run
    chains = structure.chain_id.astype("<U2")
    chains[structure.res_id == 100] = "B"
    placed = _with_terminal_oxygen(decoded, structure, (49, 99))
    design = restore_structure(placed, batch, with_field(structure, chain_id=chains))
    free = design.chain_id == "B"
    assert len(set(design.res_id[free].tolist())) == 1
    assert "OXT" in design.atom_name[free].tolist()
    assert "OXT" not in design.atom_name[~free].tolist()


def test_restore_refuses_a_batch_and_tokens_it_cannot_place(partial_run: tuple) -> None:
    decoded, batch, structure = partial_run
    doubled = {key: torch.cat([value, value]) for key, value in decoded.items()}
    with pytest.raises(NotImplementedError, match="one sample"):
        restore_structure(doubled, batch, structure)
    ligand = {**batch, "supports_local_latent": batch["supports_local_latent"].clone()}
    ligand["supports_local_latent"][0, 9] = False
    with pytest.raises(NotImplementedError, match="without a latent"):
        restore_structure(decoded, ligand, structure)
    glycan = {**batch, "token_type": batch["token_type"].clone()}
    glycan["token_type"][0, 9] = TOKEN_TYPE_IDS["glycan"]
    with pytest.raises(NotImplementedError, match=r"token types \[5\]"):
        restore_structure(decoded, glycan, structure)


@pytest.mark.parametrize(
    ("residue_type", "error", "match"),
    [
        (0, ValueError, "mask residue"),
        (-1, NotImplementedError, "not decoded to a residue"),
        (134, NotImplementedError, "glycan"),
        (32, NotImplementedError, "atomized"),
        (21, NotImplementedError, "UNK"),
    ],
)
def test_restore_refuses_a_decoded_token_that_is_not_an_amino_acid(
    partial_run: tuple, residue_type: int, error: type[Exception], match: str
) -> None:
    decoded, batch, structure = partial_run
    changed = {key: value.clone() for key, value in decoded.items()}
    changed["residue_type"][0, 6] = residue_type
    with pytest.raises(error, match=match):
        restore_structure(changed, batch, structure)


def test_restore_checks_the_decoded_sample_against_the_structure(partial_run: tuple) -> None:
    decoded, batch, structure = partial_run
    shorter = {key: value[:, :99] for key, value in decoded.items()}
    short_batch = {
        key: value[:, :99] if torch.is_tensor(value) and value.shape[1:2] == (100,) else value
        for key, value in batch.items()
    }
    with pytest.raises(ValueError, match="100 tokens"):
        restore_structure(shorter, short_batch, structure)
    with pytest.raises(ValueError, match="disagree"):
        restore_structure(decoded, {**batch, "padding_mask": ~batch["padding_mask"]}, structure)
    illegal = {key: value.clone() for key, value in decoded.items()}
    unoccupied = int((~restore_module._legal_slots()[int(decoded["residue_type"][0, 4])]).nonzero()[0])
    illegal["atom_mask"][0, 4, unoccupied] = True
    with pytest.raises(ValueError, match=f"slot {unoccupied}"):
        restore_structure(illegal, batch, structure)
    empty = {key: value.clone() for key, value in decoded.items()}
    empty["atom_mask"][0, 4] = False
    with pytest.raises(ValueError, match="no atoms"):
        restore_structure(empty, batch, structure)
    missing = {key: value for key, value in decoded.items() if key != "coors"}
    with pytest.raises(ValueError, match="coors"):
        restore_structure(missing, batch, structure)


def test_restore_refuses_a_residue_level_column_that_varies_within_a_residue(partial_run: tuple) -> None:
    decoded, batch, structure = partial_run
    # Residue 2 holds nine atoms; one of them states another sequence condition.
    first = np.flatnonzero(structure.res_id == 2)[0]
    with pytest.raises(ValueError, match="condition_sequence_1_residue"):
        restore_structure(decoded, batch, column_with(structure, "condition_sequence_1_residue", first + 1, "GLU"))
    with pytest.raises(ValueError, match="several source components"):
        restore_structure(decoded, batch, column_with(structure, "annotation_src-component_1_residue", first, "B7"))
    names = structure.atom_name.copy()
    names[first + 1] = names[first]
    with pytest.raises(ValueError, match="repeats an atom name"):
        restore_structure(decoded, batch, with_field(structure, atom_name=names))


@pytest.mark.parametrize("extras", [{}, {"insertion_logits": torch.empty(1, 100, 100)}])
def test_postprocessor_restores_batched_rows_with_independent_owning_buffers(
    partial_run: tuple,
    extras: dict[str, torch.Tensor],
) -> None:
    from bionemo_ir.models.rfproteina.components.restore import RFProteinaPostProcessor

    decoded, batch, structure = partial_run

    class _FakeModel:
        def decode_batch(self, batch_features, state):
            del state
            bsz = batch_features["padding_mask"].shape[0]
            coors_nm = (decoded["coors"] / 10.0).expand(bsz, -1, -1, -1).clone()
            coors_nm[1] = coors_nm[1] + 0.1
            logits = torch.where(decoded["atom_mask"], 5.0, -5.0).expand(bsz, -1, -1).clone()
            return {
                "coors_nm": coors_nm,
                "emit_mask": batch_features["padding_mask"].clone(),
                "aatype_max": decoded["residue_type"].expand(bsz, -1).clone(),
                "atom_presence_logits": logits,
            }

    post = RFProteinaPostProcessor(condition_on_sequence=False)
    bb_ca = torch.stack([batch["coords"][0, :, 1], batch["coords"][0, :, 1] + 0.1], dim=0)
    local_latents = torch.zeros(2, batch["padding_mask"].shape[1], 4)
    result = post(
        _FakeModel(),
        {"structure": structure, "features": batch},
        {"bb_ca": bb_ca, "local_latents": local_latents},
        extras,
    )
    assert "_batched_rows" in result
    rows = result["_batched_rows"]
    assert len(rows) == 2
    assert rows[0]["structure"] is not rows[1]["structure"]
    assert not np.shares_memory(rows[0]["coords_ca"], rows[1]["coords_ca"])
    assert np.allclose(rows[1]["coords_ca"] - rows[0]["coords_ca"], 1.0, atol=1e-4)


def test_a_one_or_two_atom_motif_is_fitted_before_its_rmsd() -> None:
    fixed = torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], dtype=torch.float64)
    moved = fixed + torch.tensor([10.0, 0.0, 0.0], dtype=torch.float64)

    assert restore_module._kabsch_rmsd(moved[:1], fixed[:1]) == pytest.approx(0.0, abs=1e-9)
    assert restore_module._kabsch_rmsd(moved, fixed) == pytest.approx(0.0, abs=1e-6)


def test_sparse_insertion_scopes_and_coordinate_groups(partial_run: tuple) -> None:
    """Only atom-level values are restricted to matched atoms, and disjoint groups coexist."""
    design = restore_structure(*partial_run)
    count = int(restore_module._token_starts(design)[1])
    assert count > 2
    sequence = "condition_sequence_1_residue"
    probability = "condition_sequence-probability-ALA_1_residue"
    hotspot = "condition_hotspot_1_atom"
    group = "condition_CoordinateGroup_1_atom"
    fixed = "condition_coordinate_1_atom"
    design.annotations[sequence][:count] = "<M>"
    design.annotations[group][:count] = -1
    design.annotations[group][0] = 0
    design.annotations[fixed][:count] = np.nan
    design.annotations[fixed][0] = design.coord[0]
    incoming = np.full((2, 3), np.nan)
    incoming[1] = design.coord[1]
    motif = restore_module._Motif(
        names=design.atom_name[:2],
        elements=design.element[:2],
        coord=design.coord[:2],
        values={
            sequence: design.res_name[:2],
            probability: np.full(2, 0.5),
            hotspot: np.array([True, False]),
            fixed: incoming,
        },
        group=np.array([-1, 0]),
        index_group=1,
        component="A1",
        res_name=str(design.res_name[0]),
        sequence_conditioned=True,
        is_atomized=False,
    )
    placed = restore_module._place_motifs(design, [motif], {0: 0}).annotations
    assert (placed[sequence][:count] == design.res_name[0]).all()
    assert (placed[probability][:count] == 0.5).all()
    assert placed[hotspot][0] and not placed[hotspot][1:count].any()
    assert placed[group][:2].tolist() == [0, 0]

    with pytest.raises(restore_module.ConditionConflictError, match="coordinate group"):
        restore_module._place_motifs(design, [motif._replace(group=np.array([1, 0]))], {0: 0})
    design.annotations[sequence][count - 1] = "XXX"
    with pytest.raises(restore_module.ConditionConflictError, match=sequence):
        restore_module._place_motifs(design, [motif], {0: 0})


def test_metrics_only_measure_emitted_atoms() -> None:
    """An in-context reference slot cannot contribute to either decoded-atom metric."""
    coords = torch.zeros(1, 4, 1, 3)
    coords[0, 0, 0, 0] = 10
    coords[0, 3, 0, 0] = 10
    atoms = {"coors": coords, "atom_mask": torch.ones(1, 4, 1, dtype=torch.bool)}
    features = {
        "condition_coordinate_1_atom": coords.clone(),
        "token_type": torch.tensor([[0, 0, 3, 3]]),
        "is_in_context_conditioning": torch.tensor([[False, True, False, False]]),
        "supports_local_latent": torch.tensor([[True, False, False, False]]),
    }
    features["condition_coordinate_1_atom"][0, 1, 0, 0] = 50
    metrics = restore_module.local_design_metrics(atoms, features, torch.ones(4, dtype=torch.bool))
    assert metrics[restore_module.MOTIF_RMSD_KEY] == pytest.approx(0.0, abs=1e-6)
    assert metrics[restore_module.LIGAND_CONTACT_KEY] == 0.5


def test_contact_blocks_cover_both_axes_and_keep_the_strict_cutoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """Include a match in the final block and a pair right at the cutoff."""
    monkeypatch.setattr(restore_module, "_CONTACT_BLOCK", 2)
    coords = torch.zeros(1, 6, 1, 3)
    coords[0, :, 0, 0] = torch.tensor([0.0, 20.0, 40.0, 4.5, 60.0, 41.0])
    atoms = {"coors": coords, "atom_mask": torch.ones(1, 6, 1, dtype=torch.bool)}
    features = {"token_type": torch.tensor([[0, 0, 0, 3, 3, 3]])}
    metrics = restore_module.local_design_metrics(atoms, features, torch.ones(6, dtype=torch.bool))
    assert metrics[restore_module.LIGAND_CONTACT_KEY] == pytest.approx(1 / 3)


def test_atomized_ligand_accepts_per_token_index_groups() -> None:
    """Atomized ligand atoms are distinct tokens and may carry distinct ``condition_index-group_1_token`` values."""
    from bionemo_ir.data.schemas.design import AnnotatedStructure

    ligand = AnnotatedStructure(
        chain_id=np.array(["B", "B", "B"]),
        res_id=np.array([1, 1, 1]),
        ins_code=np.array(["", "", ""]),
        res_name=np.array(["L:0", "L:0", "L:0"]),
        atom_name=np.array(["C1", "O1", "N1"]),
        element=np.array(["C", "O", "N"]),
        coord=np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [0.0, 1.4, 0.0]], dtype=np.float32),
        hetero=np.array([True, True, True]),
        occupancy=np.ones(3, dtype=np.float32),
        b_factor=np.zeros(3, dtype=np.float32),
        annotations={
            "condition_index-group_1_token": np.array([2, 9, 10], dtype=np.int64),
            "condition_atomize_1_residue": np.array([True, True, True]),
        },
    )
    tokens = restore_module._tokenize(ligand)
    assert tokens.count == 3
    assert tokens.per_token(
        ligand.annotations["condition_index-group_1_token"], "condition_index-group_1_token"
    ).tolist() == [
        2,
        9,
        10,
    ]


def test_local_design_metrics_subdivides_internal_coordinate_groups() -> None:
    """Internal-coordinate motifs with multiple independent groups report atom-weighted per-group RMSD."""
    g1 = torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 1.5, 0.0], [1.5, 1.5, 0.5]])
    g2 = torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [2.0, 2.0, 0.5]])
    target = torch.zeros(1, 2, 4, 3)
    target[0, 0] = g1
    target[0, 1] = g2
    # Translate group 2 rigidly by +25 A relative to group 1: per-group RMSD stays 0.
    decoded = target.clone()
    decoded[0, 1] = g2 + torch.tensor([25.0, -10.0, 5.0])
    atoms = {"coors": decoded, "atom_mask": torch.ones(1, 2, 4, dtype=torch.bool)}
    features = {
        "condition_coordinate_1_atom": torch.full_like(target, float("nan")),
        "condition_InternalCoordinate_1_atom": target,
        "condition_CoordinateGroup_1_atom": torch.tensor([[[1, 1, 1, 1], [2, 2, 2, 2]]]),
    }
    metrics = restore_module.local_design_metrics(atoms, features, torch.ones(2, dtype=torch.bool))
    assert metrics[restore_module.MOTIF_RMSD_KEY] == pytest.approx(0.0, abs=1e-5)
