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
"""Design metric selection, naming and annotation handling across input formats."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from biotite.structure import AtomArray, BondList

from bionemo_ir.data.parsers.annotated_structure import read_annotated_structure
from bionemo_ir.data.schemas import MetricsRequest, ProviderStatus
from bionemo_ir.data.schemas.design import AnnotatedStructure, residue_starts
from bionemo_ir.experimental.workflows import get_metrics_provider
from bionemo_ir.experimental.workflows.tasks.design import DesignMetricsProvider, compute_design_metrics
from bionemo_ir.experimental.workflows.tasks.design.condition_metrics import annotation_view, sequence_conditioned_mask
from bionemo_ir.experimental.workflows.tasks.design.metrics import _clash_metrics, to_atom_array

DATA = Path(__file__).parent / "data"


def _structure(name: str) -> AnnotatedStructure:
    return read_annotated_structure(DATA / name)


def _with_residue(structure: AnnotatedStructure, residue: int, name: str) -> AnnotatedStructure:
    """Return ``structure`` with the ``residue``-th residue renamed, which keeps every condition column."""
    starts = residue_starts(structure.chain_id, structure.res_id, structure.ins_code, structure.res_name)
    stops = np.append(starts[1:], structure.n_atoms)
    res_name = np.array(structure.res_name)
    res_name[starts[residue] : stops[residue]] = name
    return dataclasses.replace(structure, res_name=res_name)


def test_structure_metric_names_select_and_rename_only_requested_keys() -> None:
    """Caller-supplied names apply to both structure and reference fields."""
    structure = _structure("partial_generated.cif.zst")
    reference = _structure("partial_input.cif.zst")
    names = {"ca_count": "size", "ca_rmsd_to_input": "comparison.rmsd", "unavailable": "absent"}
    provider = DesignMetricsProvider(structure_metric_names=names)
    measured = compute_design_metrics(structure, reference)

    assert provider.measure(structure, reference) == {
        "size": measured["ca_count"],
        "comparison.rmsd": measured["ca_rmsd_to_input"],
    }
    assert provider.measure(structure) == {"size": measured["ca_count"]}


def test_renaming_preserves_other_families_and_does_not_change_default_metrics() -> None:
    """A caller's field mapping applies only to that provider's structural measurements."""
    structure = _structure("unconditional_generated.cif.zst")
    provider = DesignMetricsProvider(
        families=["structure", "sequence"], structure_metric_names={"ala_fraction": "composition.ala"}
    )
    selected = provider.measure(structure)
    default = DesignMetricsProvider().measure(structure)

    assert selected["composition.ala"] == default["ala_fraction"]
    assert "sequence_adherence.n_violations" in selected
    assert "ala_fraction" not in selected and "composition.ala" not in default


def test_a_single_chain_has_the_same_secondary_structure_as_its_chain_of_interest() -> None:
    structure = _structure("unconditional_generated.cif.zst")
    provider = DesignMetricsProvider(families=["structure", "secondary_structure"])
    metrics = provider.measure(structure)
    raw = provider.measure(to_atom_array(structure))
    standalone = DesignMetricsProvider(families=["secondary_structure"]).measure(structure)

    for key in ("helix_fraction", "sheet_fraction", "loop_fraction", "num_ss_elements"):
        coi = f"sse_distribution.{key}_coi"
        assert raw[coi] == metrics[coi] == standalone[coi] == metrics[key]


def test_clashes_exclude_only_pairs_with_two_absolute_positions() -> None:
    atoms = AtomArray(2)
    atoms.coord = np.array([[0, 0, 0], [1, 0, 0]], dtype=np.float32)
    atoms.res_id[:] = [1, 2]
    atoms.res_name[:] = "ALA"
    atoms.atom_name[:] = "CA"
    atoms.chain_id[:] = "A"
    atoms.set_annotation("condition_CoordinateGroup_1_atom", np.array([1, 2]))
    groups = annotation_view(atoms)
    assert _clash_metrics(to_atom_array(groups))["frac_atoms_clashing_1p5A"] == 1.0

    for fixed, expected in [(1, 1.0), (2, 0.0)]:
        positions = atoms.coord.copy()
        positions[fixed:] = np.nan
        atoms.set_annotation("condition_coordinate_1_atom", positions)
        assert _clash_metrics(atoms)["frac_atoms_clashing_1p5A"] == expected
        assert _clash_metrics(to_atom_array(annotation_view(atoms)))["frac_atoms_clashing_1p5A"] == expected


def test_aligned_rmsd_keeps_upstream_float32_operation_order() -> None:
    """A small perturbation exposes the rounding change between Biotite 1.6 and 2.0."""
    reference = AtomArray(5)
    reference.res_name[:] = "ALA"
    reference.atom_name[:] = "CA"
    reference.res_id[:] = np.arange(5)
    reference.coord = np.array(
        [[2.14, -5.1, -2.3], [4.1, 1.4, 0.7], [-2.7, 0.17, -0.92], [3.24, 2.01, -1.19], [5.7, 0.45, 2.7]],
        dtype=np.float32,
    )
    predicted = reference.copy()
    predicted.coord[0, 1] += 0.003
    predicted.coord[3, 2] -= 0.002

    values = DesignMetricsProvider(families=["reference"]).measure(predicted, reference)
    # Measured on the same arrays with the public reference's Biotite 1.6.0.
    assert values["ca_rmsd_to_input"] == pytest.approx(0.001433440949767828, abs=1e-9)


def test_sequence_identity_compares_only_protein_chains() -> None:
    reference = AtomArray(4)
    reference.res_name[:] = ["ALA", "GLY", "DA", "DT"]
    reference.chain_id[:] = ["A", "A", "B", "B"]
    reference.res_id[:] = [1, 2, 1, 2]
    predicted = reference.copy()
    predicted.res_name[1] = "SER"
    provider = DesignMetricsProvider(families=["reference"])

    for sample in (predicted, predicted[:2]):
        assert provider.measure(sample, reference) == {"sequence_identity_to_input": 0.5}
    assert provider.measure(predicted[2:], reference[2:]) == {}
    assert provider.measure(predicted[:1], reference) == {}


@pytest.mark.parametrize(
    ("column", "values"),
    [
        ("is_protein", ["true", "false"]),
        ("chain_type", ["polypeptide(L)", "non-polymer"]),
        ("chain_type", [6, 10]),
    ],
)
def test_protein_annotations_take_precedence_over_residue_names(column: str, values: list) -> None:
    reference = AtomArray(2)
    reference.res_name[:] = ["GLY", "ALA"]
    reference.chain_id[:] = ["A", "B"]
    reference.set_annotation(column, np.array(values))
    predicted = reference.copy()
    predicted.res_name[0] = "UNK"
    provider = DesignMetricsProvider(families=["reference"])

    expected = {"sequence_identity_to_input": 0.0}
    assert provider.measure(predicted, reference) == expected

    def annotated(atoms: AtomArray) -> AnnotatedStructure:
        return dataclasses.replace(annotation_view(atoms), annotations={column: atoms.get_annotation(column)})

    assert provider.measure(annotated(predicted), annotated(reference)) == expected


def test_clashes_respect_insertion_codes() -> None:
    """Different insertion codes identify distinct residues even at the same chain and number."""
    atoms = AtomArray(2)
    atoms.coord = np.array([[0, 0, 0], [1, 0, 0]], dtype=np.float32)
    atoms.hetero[:] = True
    atoms.ins_code[1] = "A"
    values = _clash_metrics(atoms)
    assert values["frac_atoms_clashing_inter_residue_ligand_ligand_1p5A"] == 1.0
    assert values["frac_atoms_clashing_intra_residue_ligand_1p5A"] == 0.0


@pytest.mark.parametrize(("hetero", "kind"), [(False, "polymer_ligand"), (True, "ligand_ligand")])
def test_clashes_distinguish_names_with_the_same_number(hetero: bool, kind: str) -> None:
    """Two different residue names can share a chain, number and insertion code."""
    atoms = AtomArray(2)
    atoms.coord = np.array([[0, 0, 0], [1, 0, 0]], dtype=np.float32)
    atoms.hetero[:] = [hetero, True]
    atoms.res_name[:] = ["LIG" if hetero else "ALA", "ALT"]
    values = _clash_metrics(atoms)
    assert values[f"frac_atoms_clashing_inter_residue_{kind}_1p5A"] == 1.0
    assert values["frac_atoms_clashing_intra_residue_ligand_1p5A"] == 0.0


def test_clashes_are_split_by_ligand_and_polymer() -> None:
    metrics = compute_design_metrics(_structure("sm_binder_sam_generated.cif.zst"))

    total = metrics["frac_atoms_clashing_1p5A"]
    parts = [
        metrics[f"frac_atoms_clashing_{part}_1p5A"]
        for part in (
            "intra_residue_polymer",
            "intra_residue_ligand",
            "inter_residue_polymer_polymer",
            "inter_residue_polymer_ligand",
            "inter_residue_ligand_ligand",
        )
    ]
    assert max(parts) <= total
    assert metrics["frac_atoms_clashing_intra_residue_ligand_1p5A"] > 0


def test_a_request_without_sequence_conditions_reports_no_adherence_ratio() -> None:
    metrics = DesignMetricsProvider(families=["sequence"]).measure(_structure("unconditional_generated.cif.zst"))

    assert metrics["sequence_adherence.n_violations"] == 0.0
    assert "sequence_adherence.sequence_adherence" not in metrics
    assert metrics["sequence_probability_adherence.n_zero_conditions"] == 0.0
    assert "sequence_probability_adherence.zero_adherence" not in metrics


def test_changing_a_fixed_residue_is_a_sequence_violation() -> None:
    structure = _structure("mcsa37_fixed_ligand_m0096.cif.zst")
    provider = DesignMetricsProvider(families=["sequence"])
    kept = provider.measure(structure)
    assert kept["sequence_adherence.n_violations"] == 0.0
    assert kept["sequence_adherence.sequence_adherence"] == 1.0

    starts = residue_starts(structure.chain_id, structure.res_id, structure.ins_code, structure.res_name)
    fixed = int(np.flatnonzero(sequence_conditioned_mask(structure)[starts])[0])
    current = str(structure.res_name[starts[fixed]])
    mutated = _with_residue(structure, fixed, "GLY" if current != "GLY" else "ALA")
    metrics = provider.measure(mutated)

    assert metrics["sequence_adherence.n_violations"] == 1.0
    assert metrics["sequence_adherence.sequence_adherence"] < 1.0


def test_a_residue_a_zero_condition_forbids_counts_as_a_probability_violation() -> None:
    structure = _structure("de_novo_9dcz_generated.cif.zst")
    provider = DesignMetricsProvider(families=["sequence"])
    before = provider.measure(structure)
    zeros = before["sequence_probability_adherence.n_zero_conditions"]
    assert zeros > 0

    starts = residue_starts(structure.chain_id, structure.res_id, structure.ins_code, structure.res_name)
    forbidden = next(
        (index, token)
        for index in range(len(starts))
        for token in ("ALA", "GLY", "LEU")
        if structure.annotations.get(f"condition_sequence-probability-{token}_1_residue") is not None
        and np.asarray(structure.annotations[f"condition_sequence-probability-{token}_1_residue"])[starts[index]] == 0.0
        and structure.res_name[starts[index]] != token
    )
    after = provider.measure(_with_residue(structure, *forbidden))

    assert after["sequence_probability_adherence.n_zero_violations"] == (
        before["sequence_probability_adherence.n_zero_violations"] + 1
    )
    assert after["sequence_probability_adherence.zero_adherence"] < 1.0


def test_the_provider_resolves_by_name_and_answers_a_request() -> None:
    """Batch and direct calls agree on metric selection and names."""
    provider = get_metrics_provider(
        "design", families=["structure", "local"], structure_metric_names={"ca_count": "size"}
    )
    assert isinstance(provider, DesignMetricsProvider)
    structure = _structure("unconditional_generated.cif.zst")
    local = {"custom": 1.5}
    ok, unsupported = provider.evaluate(
        [
            MetricsRequest("a", structure=structure, metadata={"local_metrics": local}),
            MetricsRequest("b", sequence="AAA"),
        ]
    )

    assert ok.status == ProviderStatus.OK
    assert ok.metrics == provider.measure(structure, local=local)
    assert set(ok.metrics) == {"size", "custom"}
    assert unsupported.status == ProviderStatus.UNSUPPORTED


def _two_chains() -> AnnotatedStructure:
    return _structure("sm_binder_sam_generated.cif.zst")


def test_atomworks_receives_per_atom_conditions(monkeypatch: pytest.MonkeyPatch) -> None:
    """The design provider passes the per-atom condition column to the data tool."""
    from bionemo_ir.data.tools import atomworks_metrics

    structure = _two_chains()
    name = "condition_rasa-binned_1_atom"
    values = np.ones(structure.n_atoms, dtype=int)
    structure = dataclasses.replace(structure, annotations={name: values})

    def read_column(atoms: AtomArray) -> dict[str, float]:
        np.testing.assert_array_equal(atoms.get_annotation(name), values)
        return {"example": 1.0}

    monkeypatch.setattr(atomworks_metrics, "atomworks_available", lambda: True)
    monkeypatch.setattr(atomworks_metrics, "rasa_adherence_metrics", read_column)
    request = MetricsRequest("a", structure=structure)
    [response] = get_metrics_provider("design", families=["rasa"]).evaluate([request])
    assert response.metrics == {"example": 1.0}


@pytest.mark.parametrize(
    ("column", "values"),
    [
        ("condition_CoordinateGroup_1_atom", np.array([0, 0, -1, -1])),
        ("condition_CoordinateGroup_1_atom", np.array(["0", "0", ".", "?"])),
        ("condition_coordinate_1_atom", np.array(["1.0", "0.0", ".", "?"])),
        ("condition_sequence_1_residue", np.array(["ALA", "ALA", ".", "?"])),
    ],
)
def test_native_chain_selection_uses_public_conditions(
    monkeypatch: pytest.MonkeyPatch, column: str, values: np.ndarray
) -> None:
    """Interaction and secondary structure measurements agree on the unfixed chain."""
    from bionemo_ir.data.tools import atomworks_metrics
    from bionemo_ir.experimental.workflows.tasks.design import metrics

    atoms = AtomArray(4)
    atoms.chain_id[:] = ["A", "A", "B", "B"]
    atoms.res_name[:] = "ALA"
    atoms.bonds = BondList(4, np.array([[0, 1, 1], [2, 3, 1]]))
    atoms.set_annotation(column, values)
    original = atoms.get_annotation_categories()
    selected = []

    def interactions(array: AtomArray, *, chain: str) -> dict[str, float]:
        np.testing.assert_array_equal(array.bonds.as_array(), atoms.bonds.as_array())
        selected.append(chain)
        return {}

    def secondary_structure(array: AtomArray) -> dict[str, float]:
        selected.append(array.chain_id[0])
        return {}

    monkeypatch.setattr(atomworks_metrics, "atomworks_available", lambda: True)
    monkeypatch.setattr(atomworks_metrics, "interchain_interaction_metrics", interactions)
    monkeypatch.setattr(metrics, "_sse_metrics", secondary_structure)
    provider = DesignMetricsProvider(families=["interchain_interactions", "secondary_structure"])
    provider.measure(atoms)
    assert selected == ["B", "B"]
    assert atoms.get_annotation_categories() == original
    atoms.set_annotation("_is_seq_conditioned", np.array([False, False, True, True]))
    assert metrics._chain_of_interest(atoms) == "A"


def test_numeric_strings_match_numeric_accessibility_conditions(monkeypatch: pytest.MonkeyPatch) -> None:
    """CIF missing markers leave rows unconditioned and malformed columns produce no value."""
    sasa = pytest.importorskip("atomworks.ml.transforms.sasa")
    monkeypatch.setattr(sasa, "calculate_atomwise_rasa", lambda *_: np.array([0.0, 0.3, 0.3, 0.3]))
    provider = DesignMetricsProvider(families=["rasa"])

    def measure(values: np.ndarray) -> dict[str, float]:
        atoms = AtomArray(len(values))
        atoms.set_annotation("condition_rasa-binned_1_atom", values)
        return provider.measure(atoms)

    expected = measure(np.array([1, 0, 0, 0]))
    assert expected == {"rasa_adherence.buried_conditioning_adherence": 1.0}
    assert measure(np.array(["1", "0", ".", "?"])) == expected
    assert measure(np.array(["1", "bad", ".", "?"])) == {}
    assert measure(np.array(["", "0", ".", "?"])) == {}


@pytest.mark.parametrize(
    ("family", "column", "key"),
    [
        (
            "sequence",
            "condition_sequence-probability-ALA_1_residue",
            "sequence_probability_adherence.n_zero_conditions",
        ),
        ("hotspot", "condition_hotspot_1_atom", "hotspot_obedience.hotspot_obedience"),
        ("secondary_structure", "condition_secondary-structure_1_residue", "sse_accuracy.n_conditioned_atoms"),
        ("centroid", "condition_ChainCentroid_1_chain", "centroid_conditioning_adherence.centroid_conditioning_mae"),
    ],
)
def test_condition_columns_treat_text_markers_like_nan(
    family: str, column: str, key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing entries are unconstrained and malformed columns leave other measurements intact."""
    from bionemo_ir.experimental.workflows.tasks.design import metrics

    monkeypatch.setattr(metrics, "_sse_symbols", lambda array: np.full(array.array_length(), "a"))
    atoms = AtomArray(4)
    atoms.chain_id[:] = ["A", "B", "B", "B"]
    atoms.res_name[:] = "ALA"
    atoms.res_id[:] = np.arange(4)
    atoms.coord[:] = [[0, 0, 0], [0, 0, 1], [10, 0, 0], [20, 0, 0]]
    provider = DesignMetricsProvider(families=[family])
    absent = provider.measure(atoms)

    def measure(values: list[float] | list[str]) -> dict[str, float]:
        column_values = np.asarray(values)
        if family == "centroid":
            column_values = np.repeat(column_values[:, None], 3, axis=1)
        atoms.set_annotation(column, column_values)
        return provider.measure(atoms)

    expected = measure([1.0, 0.0, np.nan, np.nan])
    assert key in expected
    assert measure(["1", "0", ".", "?"]) == expected
    assert measure(["bad", "0", ".", "?"]) == absent
    assert measure([np.nan] * 4) == absent


def test_metric_conversion_uses_the_structures_formal_charges() -> None:
    """Component defaults apply only when both explicit charge columns are absent."""
    atoms = AtomArray(2)
    atoms.res_name[:] = "LYS"
    atoms.atom_name[:] = ["CA", "NZ"]
    structure = annotation_view(atoms)
    for columns, expected in (
        ({}, [0, 1]),
        ({"pdbx_formal_charge": np.array(["?", "-1"])}, [0, -1]),
        ({"pdbx_formal_charge": np.array([np.nan, -1.0])}, [0, -1]),
        ({"charge": np.array([1, 0]), "pdbx_formal_charge": np.array([0, -1])}, [1, 0]),
    ):
        source = dataclasses.replace(structure, annotations=columns)
        converted = to_atom_array(source, include_bonds=False)
        np.testing.assert_array_equal(converted.get_annotation("_formal_charge"), expected)


def test_native_array_keeps_annotations_and_bonds_across_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check the annotator's transfer keys and the original identities returned by the adapter."""
    interactions = pytest.importorskip("atomworks.ml.transforms.interactions")
    atoms = AtomArray(3)
    atoms.chain_id[:] = ["A", "A", "B"]
    atoms.res_name[:] = "ALA"
    atoms.res_id[:] = 10
    atoms.ins_code[1] = "A"
    atoms.atom_name[:] = "CA"
    atoms.bonds = BondList(3, np.array([[0, 1, 1]]))
    atoms.set_annotation("charge", np.array([0, 1, 0]))
    atoms.set_annotation("condition_pistack_1_atom", np.array([1, np.nan, np.nan]))
    atoms.set_annotation("condition_hydrophobic_1_atom", np.full(3, np.nan))
    original_categories = atoms.get_annotation_categories()
    seen = []

    def record_input(self: object, data: dict[str, AtomArray]) -> dict[str, AtomArray]:
        array = data["atom_array"]
        seen.append(array)
        assert array.res_id[0] != array.res_id[1]
        np.testing.assert_array_equal(array.bonds.as_array(), atoms.bonds.as_array())
        np.testing.assert_array_equal(array.charge, atoms.charge)
        array.set_annotation("interaction_pistacking", np.array([1, 1, 0]))
        array.set_annotation("interaction_hydrophobic", np.array([0, 0, 0]))
        return data

    monkeypatch.setattr(interactions.AnnotateInteractions, "forward", record_input)
    [response] = DesignMetricsProvider(families=["interchain_interactions"]).evaluate(
        [MetricsRequest(request_id="a", structure=atoms)]
    )
    assert response.status == ProviderStatus.OK
    assert response.metrics["interchain_interactions.pistack_residue_count_coi"] == 2
    assert response.metrics["interchain_interactions.pistack_conditioning_adherence"] == 1.0
    assert "interchain_interactions.hydrophobic_conditioning_adherence" not in response.metrics
    assert np.isnan(atoms.get_annotation("condition_hydrophobic_1_atom")).all()
    [annotated] = seen
    assert annotated.res_id.tolist() == atoms.res_id.tolist() == [10, 10, 10]
    assert atoms.get_annotation_categories() == original_categories


def test_native_array_exposes_condition_columns_to_the_design_family() -> None:
    """A native array and its annotated counterpart report the same condition counts."""
    structure = _structure("unconditional_generated.cif.zst")
    atoms = to_atom_array(structure)
    target = np.array(structure.res_name, copy=True)
    target[0] = "ALA" if target[0] != "ALA" else "GLY"
    atoms.set_annotation("condition_sequence_1_residue", target)
    measured = DesignMetricsProvider(families=["sequence"]).measure(atoms)
    assert measured["sequence_adherence.n_violations"] == 1


def test_a_hotspot_is_obeyed_when_a_binder_atom_is_within_4p5_angstroms() -> None:
    structure = _two_chains()
    target = np.asarray(structure.chain_id) == "B"
    hotspot = np.zeros(structure.n_atoms)
    hotspot[np.flatnonzero(target)[:4]] = 1
    base = {**structure.annotations, "condition_hotspot_1_atom": hotspot}

    far = structure.coord.copy()
    far[target] += 500.0
    near = structure.coord.copy()
    first = np.flatnonzero(target)[:4]
    binder = np.flatnonzero(~target)[0]
    near[first] = structure.coord[binder] + np.array([1.0, 0.0, 0.0])

    provider = DesignMetricsProvider(families=["hotspot"])
    obeyed = provider.measure(dataclasses.replace(structure, coord=near, annotations=base))
    ignored = provider.measure(dataclasses.replace(structure, coord=far, annotations=base))

    assert obeyed["hotspot_obedience.hotspot_obedience"] == 1.0
    assert ignored["hotspot_obedience.hotspot_obedience"] == 0.0
    assert provider.measure(structure) == {}


def test_the_centroid_error_is_the_distance_to_the_target() -> None:
    structure = _two_chains()
    chain = np.asarray(structure.chain_id) == "A"
    centroid = np.nanmean(structure.coord[chain], axis=0)
    target = np.full((structure.n_atoms, 3), np.nan)
    target[chain] = centroid + np.array([3.0, 4.0, 0.0])
    stated = dataclasses.replace(
        structure, annotations={**structure.annotations, "condition_ChainCentroid_1_chain": target}
    )

    metrics = DesignMetricsProvider(families=["centroid"]).measure(stated)

    assert metrics["centroid_conditioning_adherence.centroid_conditioning_mae"] == pytest.approx(5.0, abs=1e-3)


def test_structure_and_reference_can_be_requested_independently() -> None:
    """An available reference only contributes when the caller selects its family."""
    reference = _structure("partial_input.cif.zst")
    given = _structure("partial_generated.cif.zst")
    comparison = DesignMetricsProvider(families=["reference"]).measure(given, reference)
    structure = DesignMetricsProvider(families=["structure"]).measure(given, reference)

    assert set(comparison) == {"ca_rmsd_to_input", "sequence_identity_to_input"}
    assert comparison.keys().isdisjoint(structure)
    assert structure | comparison == compute_design_metrics(given, reference)


def test_local_metrics_skip_unrequested_structure_work(monkeypatch: pytest.MonkeyPatch) -> None:
    """Local metrics pass through without running the structural suite or filtering by name."""
    structure = _structure("unconditional_generated.cif.zst")
    monkeypatch.setattr(
        "bionemo_ir.experimental.workflows.tasks.design.metrics.compute_design_metrics",
        lambda *_: pytest.fail("unexpected design metric computation"),
    )
    local = {"model.count": 1, "mapping.missing": 2.0, "invalid": float("nan")}
    assert DesignMetricsProvider(families=["local"]).measure(structure, local=local) == {
        "model.count": 1.0,
        "mapping.missing": 2.0,
    }


def test_only_finite_local_values_override_structural_metrics() -> None:
    """A missing local value preserves the existing measurement with the same name."""
    structure = _structure("unconditional_generated.cif.zst")
    local = {"ca_count": 42.0, "ala_fraction": float("nan"), "invalid": float("inf")}
    metrics = DesignMetricsProvider(families=["structure", "local"]).measure(structure, local=local)

    assert metrics["ca_count"] == 42.0
    assert metrics["ala_fraction"] == compute_design_metrics(structure)["ala_fraction"]
    assert "invalid" not in metrics


def test_the_centroid_error_reads_the_target_of_a_stated_atom() -> None:
    structure = _two_chains()
    chain = np.asarray(structure.chain_id) == "A"
    centroid = np.nanmean(structure.coord[chain], axis=0)
    target = np.full((structure.n_atoms, 3), np.nan)
    last = np.flatnonzero(chain)[-1]
    target[last] = centroid + np.array([3.0, 4.0, 0.0])
    stated = dataclasses.replace(
        structure, annotations={**structure.annotations, "condition_ChainCentroid_1_chain": target}
    )

    metrics = DesignMetricsProvider(families=["centroid"]).measure(stated)

    assert metrics["centroid_conditioning_adherence.centroid_conditioning_mae"] == pytest.approx(5.0, abs=1e-3)


def _with_secondary_structure(structure: AnnotatedStructure, state: int) -> AnnotatedStructure:
    """Return ``structure`` with every atom's secondary-structure condition set to ``state`` (1 helix, 2 sheet, 3 loop)."""
    column = np.full(structure.n_atoms, state, dtype=np.int64)
    return dataclasses.replace(
        structure, annotations={**structure.annotations, "condition_secondary-structure_1_residue": column}
    )


def test_secondary_structure_accuracy_is_the_share_of_atoms_that_kept_their_conditioned_state() -> None:
    structure = _structure("unconditional_generated.cif.zst")
    provider = DesignMetricsProvider(families=["secondary_structure"])
    plain = provider.measure(structure)

    assert not [name for name in plain if name.startswith("sse_accuracy.")]
    for state, name in ((1, "helix"), (2, "sheet"), (3, "loop")):
        metrics = provider.measure(_with_secondary_structure(structure, state))
        # Every atom asks for one state, so the overall share and that state's recall are the same number.
        assert metrics["sse_accuracy.overall_accuracy"] == metrics[f"sse_accuracy.{name}_recall"]
        assert metrics["sse_accuracy.n_conditioned_atoms"] > 0
        # The states no atom asks for have no recall.
        others = {"helix", "sheet", "loop"} - {name}
        assert not [key for key in metrics if key.startswith("sse_accuracy.") and key.split(".")[1][:-7] in others]
    helix = provider.measure(_with_secondary_structure(structure, 1))
    loop = provider.measure(_with_secondary_structure(structure, 3))
    sheet = provider.measure(_with_secondary_structure(structure, 2))
    # P-SEA gives every compared atom one of the three states, so the three shares add up to one.
    total = sum(m["sse_accuracy.overall_accuracy"] for m in (helix, sheet, loop))
    assert total == pytest.approx(1.0)


def test_motif_rmsd_subdivides_independent_coordinate_groups() -> None:
    """Two internal coordinate groups translated rigidly apart still score ~0 motif and sc_motif RMSD."""
    from bionemo_ir.data.parsers.annotated_structure import MASKED
    from bionemo_ir.data.schemas.design import residue_starts
    from bionemo_ir.experimental.workflows.tasks.design.metrics import compute_refolding_metrics

    structure = _structure("unconditional_generated.cif.zst")
    starts = residue_starts(structure.chain_id, structure.res_id, structure.ins_code, structure.res_name)
    stops = np.append(starts[1:], structure.n_atoms)
    n_res = len(starts)
    assert n_res >= 12

    # Assign residues 0..3 to group 1, residues 6..9 to group 2, and leave the rest masked/unconditioned.
    groups = np.full(structure.n_atoms, -1, dtype=np.int64)
    res_names = np.full(structure.n_atoms, MASKED, dtype=structure.res_name.dtype)
    for r in range(4):
        groups[starts[r] : stops[r]] = 1
        res_names[starts[r] : stops[r]] = structure.res_name[starts[r] : stops[r]]
    for r in range(6, 10):
        groups[starts[r] : stops[r]] = 2
        res_names[starts[r] : stops[r]] = structure.res_name[starts[r] : stops[r]]

    # Match upstream motif_indexed_internal_coords layout: placeholder zero reference.coord with real
    # per-group motif coordinates stored in condition_InternalCoordinate_1_atom.
    internal_coords = np.full_like(structure.coord, np.nan)
    internal_coords[groups >= 0] = structure.coord[groups >= 0]
    placeholder_coords = np.zeros_like(structure.coord)
    placeholder_coords[groups == -1] = np.nan
    reference = dataclasses.replace(
        structure,
        res_name=res_names,
        coord=placeholder_coords,
        annotations={
            **structure.annotations,
            "condition_CoordinateGroup_1_atom": groups,
            "condition_InternalCoordinate_1_atom": internal_coords,
        },
    )

    # Shift group 2 rigidly by +25 A in the design (and refold) relative to group 1.
    shifted_coords = structure.coord.copy()
    shifted_coords[groups == 2] += np.array([25.0, -10.0, 5.0], dtype=shifted_coords.dtype)
    designed = dataclasses.replace(
        structure,
        coord=shifted_coords,
        annotations={**structure.annotations, "condition_CoordinateGroup_1_atom": groups},
    )

    design_metrics = compute_design_metrics(designed, reference)
    assert design_metrics["motif_ca_rmsd"] == pytest.approx(0.0, abs=1e-4)
    assert design_metrics["motif_backbone_rmsd"] == pytest.approx(0.0, abs=1e-4)
    assert design_metrics["motif_allatom_rmsd"] == pytest.approx(0.0, abs=1e-4)

    refold_metrics = compute_refolding_metrics(designed, structure)
    assert refold_metrics["sc_motif_ca_rmsd"] == pytest.approx(0.0, abs=1e-4)
    assert refold_metrics["sc_motif_backbone_rmsd"] == pytest.approx(0.0, abs=1e-4)


def test_unmasked_reference_keeps_global_coords_for_ca_rmsd_to_input() -> None:
    """An unmasked reference carrying group-local internal coordinates still scores ca_rmsd_to_input on global coords."""
    structure = _structure("unconditional_generated.cif.zst")
    local_targets = structure.coord.copy()
    local_targets[:10] += np.array([30.0, -15.0, 10.0], dtype=local_targets.dtype)
    reference = dataclasses.replace(
        structure,
        annotations={**structure.annotations, "condition_InternalCoordinate_1_atom": local_targets},
    )
    metrics = compute_design_metrics(structure, reference)
    assert metrics["ca_rmsd_to_input"] == pytest.approx(0.0, abs=1e-5)
