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
"""A design that was measured once is not measured again for its row.

A scorer measures a design when it scores it, and the adapter measures it again when it builds the row. Both hand
the metrics suite the same structure objects, so the second measurement repeats the first. These tests count real
measurements to show the repeat is gone, and that reuse is exact: it follows the identity of the structures, never
their values, so no other structure can be handed a stale answer.
"""

from __future__ import annotations

import dataclasses
import gc
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from biotite.structure import AtomArray

from bionemo_ir.data.parsers.annotated_structure import read_annotated_structure
from bionemo_ir.data.schemas.design import AnnotatedStructure
from bionemo_ir.experimental.workflows.candidates import Candidate, CandidateSet
from bionemo_ir.experimental.workflows.scorers import MetricsScorer
from bionemo_ir.experimental.workflows.tasks.design import DesignMetricsProvider, compute_design_metrics
from bionemo_ir.experimental.workflows.tasks.design import metrics as metrics_module
from bionemo_ir.experimental.workflows.tasks.design.adapter import DesignAdapter
from bionemo_ir.experimental.workflows.tasks.design.metrics import _MeasuredStructures, to_atom_array

DATA = Path(__file__).parent / "data"


def _structure(name: str = "unconditional_generated.cif.zst") -> AnnotatedStructure:
    """Return a new structure object each call, so two calls are equal in value and distinct in identity."""
    return read_annotated_structure(DATA / name)


@pytest.fixture
def measurements(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count full structural passes independently of reference comparisons."""
    seen: list[int] = []
    real = metrics_module._measure

    def counting(atoms: AtomArray) -> dict[str, float]:
        seen.append(1)
        return real(atoms)

    monkeypatch.setattr(metrics_module, "_measure", counting)
    return seen


@pytest.fixture
def comparisons(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Count the comparisons performed for distinct structure and reference pairs."""
    compare = Mock(wraps=metrics_module._reference_comparison_metrics)
    monkeypatch.setattr(metrics_module, "_reference_comparison_metrics", compare)
    return compare


def test_a_structure_measured_twice_is_measured_once(measurements: list[int]) -> None:
    structure = _structure()
    first = compute_design_metrics(structure)
    second = compute_design_metrics(structure)
    assert len(measurements) == 1
    assert first == second and first is not second


def test_reference_and_local_families_skip_structure_measurement(measurements: list[int], comparisons: Mock) -> None:
    """The selected families need neither the full structural suite nor a bond graph."""
    structure = _structure("partial_generated.cif.zst")
    reference = _structure("partial_input.cif.zst")
    provider = DesignMetricsProvider(families=["reference", "local"])
    local = {"example": 2.0, "missing": float("nan")}
    selected = provider.measure(structure, reference, local=local)
    assert not measurements
    assert set(selected) == {"ca_rmsd_to_input", "sequence_identity_to_input", "example"}
    assert selected["example"] == 2.0
    assert provider.measure(structure, local=local) == {"example": 2.0}

    default = DesignMetricsProvider().measure(structure, reference, local=local)
    assert "example" not in default
    assert selected["ca_rmsd_to_input"] == default["ca_rmsd_to_input"]
    assert selected["sequence_identity_to_input"] == default["sequence_identity_to_input"]
    assert len(measurements) == 1
    assert comparisons.call_count == 1


def test_design_metric_families_are_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unavailable optional backend and an empty selection both skip array conversion."""
    from bionemo_ir.data.tools import atomworks_metrics

    structure = _structure()
    monkeypatch.setattr(atomworks_metrics, "atomworks_available", lambda: False)
    monkeypatch.setattr(metrics_module, "_as_atom_array", lambda *_a, **_kw: pytest.fail("unexpected conversion"))
    assert DesignMetricsProvider(families=[]).measure(structure) == {}
    assert DesignMetricsProvider(families=["interchain_interactions", "rasa"]).measure(structure) == {}
    with pytest.raises(ValueError, match="unknown design metric families"):
        DesignMetricsProvider(families=["unknown"])


def test_a_returned_dict_is_the_callers_own(measurements: list[int]) -> None:
    structure = _structure()
    first = compute_design_metrics(structure)
    first["ca_count"] = -1.0
    first.clear()
    assert compute_design_metrics(structure)["ca_count"] > 0
    assert len(measurements) == 1


def test_reuse_follows_identity_not_value(measurements: list[int]) -> None:
    first, copy = _structure(), _structure()
    assert first is not copy
    compute_design_metrics(first)
    compute_design_metrics(copy)
    assert len(measurements) == 2


def test_a_different_reference_is_a_different_question(measurements: list[int], comparisons: Mock) -> None:
    structure = _structure("partial_generated.cif.zst")
    reference_a, reference_b = _structure("partial_input.cif.zst"), _structure("partial_input.cif.zst")
    alone = compute_design_metrics(structure)
    against_a = compute_design_metrics(structure, reference_a)
    against_b = compute_design_metrics(structure, reference_b)
    assert len(measurements) == 1
    assert comparisons.call_count == 2
    assert "ca_rmsd_to_input" not in alone and "ca_rmsd_to_input" in against_a
    assert against_a == against_b

    assert compute_design_metrics(structure, reference_a) == against_a
    assert compute_design_metrics(structure) == alone
    assert len(measurements) == 1
    assert comparisons.call_count == 2


@pytest.mark.parametrize("row_first", [False, True])
def test_scorer_and_row_share_structure_across_reference_selections(
    measurements: list[int], comparisons: Mock, row_first: bool
) -> None:
    """Only the row asks for the comparison, regardless of which consumer runs first."""
    structure = _structure("partial_generated.cif.zst")
    reference = _structure("partial_input.cif.zst")
    candidate = Candidate("c0", payload={"structure": structure, "input_structure": reference})
    scorer = MetricsScorer("m", DesignMetricsProvider(families=["structure"]))
    adapter = DesignAdapter()
    if row_first:
        adapter.entry_metrics(candidate)
    [scored] = scorer.score([candidate]).metrics
    row = adapter.entry_metrics(candidate)
    assert scored["m.ca_count"] == row["ca_count"]
    assert "m.ca_rmsd_to_input" not in scored and "ca_rmsd_to_input" in row
    assert len(measurements) == comparisons.call_count == 1


def test_mutable_reference_is_compared_again(measurements: list[int], comparisons: Mock) -> None:
    """Always compare a mutable reference again while reusing the output's structural metrics."""
    structure = _structure("partial_generated.cif.zst")
    reference = to_atom_array(_structure("partial_input.cif.zst"), include_bonds=False)
    assert "ca_rmsd_to_input" in compute_design_metrics(structure, reference)
    reference.coord[:] = np.nan
    assert "ca_rmsd_to_input" not in compute_design_metrics(structure, reference)
    assert len(measurements) == 1
    assert comparisons.call_count == 2


def test_a_biotite_array_is_always_measured(measurements: list[int]) -> None:
    array = to_atom_array(_structure())
    compute_design_metrics(array)
    compute_design_metrics(array)
    assert len(measurements) == 2


def test_a_freed_objects_address_is_not_mistaken_for_a_new_structure() -> None:
    memo = _MeasuredStructures(capacity=8)
    gone, present = _structure(), _structure("partial_generated.cif.zst")
    dead_reference = weakref.ref(gone)
    del gone
    gc.collect()
    assert dead_reference() is None

    # What a reused address looks like: an entry under the live structure's key that points at a dead object.
    memo._entries[memo._key(present, None)] = (dead_reference, None, {"stale": 1.0})
    assert memo.get(present, None) is None


def test_an_entry_never_keeps_a_structure_alive() -> None:
    memo = _MeasuredStructures(capacity=8)
    structure = _structure()
    held = weakref.ref(structure)
    memo.put(structure, None, {"x": 1.0})
    del structure
    gc.collect()
    assert held() is None


def test_the_memory_is_bounded_and_forgets_the_oldest_first() -> None:
    memo = _MeasuredStructures(capacity=3)
    structures = [_structure() for _ in range(5)]
    for index, structure in enumerate(structures):
        memo.put(structure, None, {"index": float(index)})
    assert [memo.get(s, None) for s in structures[:2]] == [None, None]
    assert [memo.get(s, None) for s in structures[2:]] == [{"index": 2.0}, {"index": 3.0}, {"index": 4.0}]


def _atoms_structure(
    atoms: list[tuple[str, int, str, str, str, tuple[float, float, float], bool]],
    *,
    annotations: dict[str, np.ndarray] | None = None,
    categories: dict[str, dict[str, list[str]]] | None = None,
) -> AnnotatedStructure:
    n = len(atoms)
    return AnnotatedStructure(
        chain_id=np.array([a[0] for a in atoms]),
        res_id=np.array([a[1] for a in atoms], dtype=np.int64),
        ins_code=np.full(n, ""),
        res_name=np.array([a[2] for a in atoms]),
        atom_name=np.array([a[3] for a in atoms]),
        element=np.array([a[4] for a in atoms]),
        coord=np.array([a[5] for a in atoms], dtype=np.float32),
        hetero=np.array([a[6] for a in atoms], dtype=bool),
        occupancy=np.ones(n, dtype=np.float32),
        b_factor=np.zeros(n, dtype=np.float32),
        annotations=annotations or {},
        categories=categories or {},
    )


def test_to_atom_array_builds_bonds_for_rna_ncaa_cif_ligand_struct_conn_and_fallback() -> None:
    # Build a multi-entity AnnotatedStructure containing:
    # - Chain A: two RNA residues (A, U) with O3'-P phosphodiester bond
    # - Chain B: NCAA MLY followed by ALA with peptide C-N bond
    # - Chain C: non-CCD custom ligand "X;L" whose bonds come from chem_comp_bond + struct_conn to B:2:CA
    # - Chain D: unknown residue "ZZZ" without CCD or chem_comp_bond -> distance fallback
    atoms = [
        # Chain A, res 1 (A): C3', O3' (bonded in CCD, dist 1.43 A)
        ("A", 1, "A", "C3'", "C", (0.0, 0.0, 0.0), False),
        ("A", 1, "A", "O3'", "O", (1.43, 0.0, 0.0), False),
        # Chain A, res 2 (U): P, O5' (O3'-P phosphodiester = 1.60 A, P-O5' = 1.60 A)
        ("A", 2, "U", "P", "P", (3.03, 0.0, 0.0), False),
        ("A", 2, "U", "O5'", "O", (4.63, 0.0, 0.0), False),
        # Chain B, res 1 (MLY - NCAA in CCD): CA, C (bonded in CCD, 1.52 A)
        ("B", 1, "MLY", "CA", "C", (20.0, 0.0, 0.0), False),
        ("B", 1, "MLY", "C", "C", (21.52, 0.0, 0.0), False),
        # Chain B, res 2 (ALA): N, CA (peptide C-N = 1.33 A, N-CA = 1.46 A)
        ("B", 2, "ALA", "N", "N", (22.85, 0.0, 0.0), False),
        ("B", 2, "ALA", "CA", "C", (24.31, 0.0, 0.0), False),
        # Chain C, res 1 (custom non-CCD ligand "X;L"): C1, O1 (1.25 A via chem_comp_bond)
        ("C", 1, "X;L", "C1", "C", (25.81, 0.0, 0.0), True),
        ("C", 1, "X;L", "O1", "O", (27.06, 0.0, 0.0), True),
        # Chain D, res 1 (unknown "ZZZ"): C1, C2 (1.40 A -> distance fallback)
        ("D", 1, "ZZZ", "C1", "C", (50.0, 0.0, 0.0), True),
        ("D", 1, "ZZZ", "C2", "C", (51.40, 0.0, 0.0), True),
    ]
    structure = _atoms_structure(
        atoms,
        categories={
            "chem_comp_bond": {
                "comp_id": ["X;L"],
                "atom_id_1": ["C1"],
                "atom_id_2": ["O1"],
                "value_order": ["DOUB"],
                "pdbx_aromatic_flag": ["N"],
            },
            "struct_conn": {
                "conn_type_id": ["covale"],
                "ptnr1_label_asym_id": ["B"],
                "ptnr1_label_seq_id": ["2"],
                "ptnr1_label_atom_id": ["CA"],
                "ptnr2_label_asym_id": ["C"],
                "ptnr2_label_seq_id": ["."],
                "ptnr2_auth_seq_id": ["1"],
                "ptnr2_label_atom_id": ["C1"],
            },
        },
    )
    arr = to_atom_array(structure)
    assert arr.bonds is not None
    pairs = {(int(r[0]), int(r[1])) for r in arr.bonds.as_array()}
    assert (0, 1) in pairs  # RNA A C3'-O3'
    assert (1, 2) in pairs  # RNA phosphodiester O3'-P
    assert (2, 3) in pairs  # RNA U P-O5'
    assert (4, 5) in pairs  # NCAA MLY CA-C
    assert (5, 6) in pairs  # MLY-ALA peptide C-N
    assert (6, 7) in pairs  # ALA N-CA
    assert (7, 8) in pairs  # struct_conn B:2:CA -> C:.:C1
    assert (8, 9) in pairs  # chem_comp_bond X;L C1=O1
    assert (10, 11) in pairs  # distance fallback ZZZ C1-C2

    metrics = compute_design_metrics(structure)
    assert metrics["frac_atoms_clashing_1p5A"] == 0.0


def test_plip_interchain_hbond_hydrophobic_and_coi_metrics() -> None:
    # Chain A (designed unconditioned protein, so COI = Chain A):
    # - Res 1 SER: N-CA-C-O + CB-OG (OG is a rotatable tetrahedral donor)
    # - Res 2 ALA: N-CA-C-O + CB (CB is bonded only to CA -> hydrophobic C)
    # Chain B (sequence-conditioned target protein):
    # - Res 1 ALA: acceptor O at tetrahedral 109.5 deg from CB-OG, dist 2.9 A (D-H...A ~ 180 deg)
    # - Res 2 ALA: hydrophobic CB 3.7 A from A:2:CB (valid hydrophobic contact <= 4.0 A)
    atoms = [
        # Chain A, res 1 SER
        ("A", 1, "SER", "N", "N", (-1.46, 0.0, 0.0), False),
        ("A", 1, "SER", "CA", "C", (0.0, 0.0, 0.0), False),
        ("A", 1, "SER", "C", "C", (0.5, 1.43, 0.0), False),
        ("A", 1, "SER", "O", "O", (0.5, 2.66, 0.0), False),
        ("A", 1, "SER", "CB", "C", (0.5, -0.75, 1.2), False),
        ("A", 1, "SER", "OG", "O", (1.9, -0.75, 1.2), False),
        # Chain A, res 2 ALA
        ("A", 2, "ALA", "N", "N", (1.0, 1.43, 1.2), False),
        ("A", 2, "ALA", "CA", "C", (10.0, 0.0, 0.0), False),
        ("A", 2, "ALA", "C", "C", (10.5, 1.43, 0.0), False),
        ("A", 2, "ALA", "O", "O", (10.5, 2.66, 0.0), False),
        ("A", 2, "ALA", "CB", "C", (10.0, -1.52, 0.0), False),
        # Chain B, res 1 ALA (acceptor O at tetrahedral 109.5 deg from CB-OG, dist 2.9 A -> D-H...A ~ 180 deg)
        ("B", 1, "ALA", "N", "N", (5.5, 4.0, 1.2), False),
        ("B", 1, "ALA", "CA", "C", (5.5, 2.6, 1.2), False),
        ("B", 1, "ALA", "C", "C", (3.8, 2.6, 1.2), False),
        ("B", 1, "ALA", "O", "O", (2.87, 1.98, 1.2), False),
        # Chain B, res 2 ALA (hydrophobic CB at (10.0, -5.22, 0.0), 3.7 A from A:2:CB)
        ("B", 2, "ALA", "N", "N", (12.0, -6.8, 0.0), False),
        ("B", 2, "ALA", "CA", "C", (10.5, -6.6, 0.0), False),
        ("B", 2, "ALA", "C", "C", (10.5, -8.1, 0.0), False),
        ("B", 2, "ALA", "O", "O", (10.5, -9.3, 0.0), False),
        ("B", 2, "ALA", "CB", "C", (10.0, -5.22, 0.0), False),
    ]
    seq_cond = np.array(["<M>" if a[0] == "A" else a[2] for a in atoms])
    structure = _atoms_structure(atoms, annotations={"condition_sequence_1_residue": seq_cond})
    metrics = compute_design_metrics(structure)
    assert metrics["interchain_hbond_count"] == 1.0
    assert metrics["hbond_atom_count_coi"] == 1.0
    assert metrics["hbond_atom_pair_count_coi"] == 1.0
    assert metrics["interchain_hydrophobic_count"] == 1.0
    assert metrics["hydrophobic_atom_count_coi"] == 1.0
    assert metrics["hydrophobic_atom_pair_count_coi"] == 1.0

    # Moving the same acceptor to collinear 180 deg behind CB-OG (D-H...A < 100 deg) rejects the H-bond.
    bad_coord = structure.coord.copy()
    bad_coord[14] = (4.8, -0.75, 1.2)
    bad_geom = dataclasses.replace(structure, coord=bad_coord)
    assert compute_design_metrics(bad_geom)["interchain_hbond_count"] == 0.0


def test_concurrent_callers_agree(measurements: list[int]) -> None:
    structure = _structure()
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: compute_design_metrics(structure), range(32)))
    assert all(result == results[0] for result in results)
    assert 1 <= len(measurements) <= 8


def _scored(structures: list[AnnotatedStructure]) -> list[Candidate]:
    """Score candidates the way a search does: the built-in metrics provider as a scorer named ``design``."""
    candidates = [Candidate(f"c{i}", payload={"structure": s}) for i, s in enumerate(structures)]
    result = MetricsScorer("design", DesignMetricsProvider()).score(candidates)
    return [c.with_metrics(m) for c, m in zip(candidates, result.metrics, strict=True)]


def test_a_scored_design_is_not_measured_again_for_its_rows(measurements: list[int]) -> None:
    structures = [_structure(), _structure("partial_generated.cif.zst")]
    scored = _scored(structures)
    assert len(measurements) == 2

    adapter = DesignAdapter()
    several = adapter.to_row({}, CandidateSet("t", scored, considered=2), elapsed=0.0)
    [one] = [adapter.to_row({}, CandidateSet("t", [c], considered=1), elapsed=0.0) for c in scored[:1]]
    reported = adapter.result_metrics(one)
    assert len(measurements) == 2, "building both kinds of row repeated a measurement"

    # Reusing the measurement changes nothing a row reports: the bare suite and the scorer's own keys.
    entry = several["__candidates__"][0]["metrics"]
    assert {"ca_count", "helix_fraction"} <= entry.keys() and {
        "design.ca_count",
        "design.helix_fraction",
    } <= entry.keys()
    assert reported == entry


def test_an_unscored_design_is_measured_once_wherever_its_row_is_read(measurements: list[int]) -> None:
    candidate = Candidate("c0", payload={"structure": _structure()})
    adapter = DesignAdapter()
    row = adapter.to_row({}, CandidateSet("t", [candidate], considered=1), elapsed=0.0)
    adapter.result_metrics(row)
    adapter.result_metrics(row)
    assert len(measurements) == 1
