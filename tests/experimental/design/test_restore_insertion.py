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
"""Placing an unindexed motif onto the design, against the upstream export of the same sample and logits.

``test_restore_conditioned.py`` restores a design without the insertion head's logits, so an unindexed motif stays
unmapped. This file supplies the logits, which is what an inference run does: upstream reads them into a token
mapping (``build_predicted_insertion_mapping``) and places each unindexed motif onto the generated token it names
(``annotate_unindexed_insertion``).

The logits are a seeded draw, saved in the reference beside the restored arrays, so both sides read the very same
matrix (``data/make_insertion_refs.py``). The stand-in design decodes every designable token to glutamine, which
holds the motifs of the three ``mcsa`` cases by name or by element; ``motif_unindexed_1bcf`` has motifs no single
residue holds, so upstream drops its mapping and the case pins that path.

``mcsa1j79_unindexed_tip`` is the input of the NIM's enzyme sample, the request the whole mapping answers. Its
conditioned coordinates sit one constant translation away from upstream's, which is **older than the mapping**:
restoring it with no logits at all leaves the same translation on the same atoms, to the last digit
(``NOTES_RESTORE.md``). The case is compared here all the same, with that one translation named and asserted, as
the source-component difference is.

The references come from the upstream design code (``PROVENANCE.md``, section "An unindexed motif placed on the
design").
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

from bionemo_ir.data.schemas import AnnotatedStructure
from bionemo_ir.data.schemas.design import residue_starts
from bionemo_ir.models.rfproteina.components.features import featurize
from bionemo_ir.models.rfproteina.components.restore import restore_design
from tests.experimental.design.data.make_decoded_samples import decoded_sample
from tests.experimental.design.fixtures import DATA
from tests.experimental.design.test_restore_conditioned import (
    CHAIN_TYPE_NAMES,
    INTERNAL_COLUMNS,
    JOIN_DROPPED,
    NOT_WRITTEN,
    TYPED,
    UPSTREAM_NAME,
    difference,
    partition,
    realized,
)

#: The residue a designable token decodes to here, which ``make_decoded_samples.py --designed`` was run with.
DESIGNED = "GLN"
#: The cases, and what each one pins.
CASES = {
    "mcsa37_no_ligand_m0110": "three unindexed motifs of one residue each, with no ligand",
    "mcsa37_m0110": "the same three motifs beside three bonded ligand chains",
    "mcsa1j79_unindexed_tip": "the NIM enzyme sample: one motif of two side chain atoms, beside two ligands",
    "motif_unindexed_1bcf": "32 unindexed motifs the design cannot take, so upstream drops the whole mapping",
}
#: Where upstream applies the mapping; the last case is the one it drops.
APPLIED = ("mcsa37_no_ligand_m0110", "mcsa37_m0110", "mcsa1j79_unindexed_tip")
#: The columns that state a coordinate the request fixes, which the translation below moves.
COORDINATE_COLUMNS = (
    "condition_coordinate_1_atom",
    "annotation_coords-with-insertion_1_atom",
    "condition_InternalCoordinate_1_atom",
)
#: How far upstream's conditioned coordinates sit from restore's, per case, in the units of the file.
#: Measured, not chosen: ``mcsa1j79_unindexed_tip`` is 0.23611, 0.02637, 1.29270 away on every conditioned atom,
#: and restoring it with no logits at all gives the same vector on the same atoms, so the mapping does not cause
#: it. Every other case is exactly zero.
TRANSLATION_TOLERANCE = 1e-5

#: Restore writes the source component once per residue; upstream's array of a mapped design states it under the
#: per-atom spelling alone, so the two are compared against each other.
SOURCE_COMPONENT = "annotation_src-component_1_residue"
COLUMN_NAME = {**UPSTREAM_NAME, SOURCE_COMPONENT: "annotation_src-component_1_atom"}


def reference(name: str) -> dict[str, np.ndarray]:
    """Return the upstream arrays of ``name``: the restored structure, the logits it read and the mapping it made."""
    with np.load(DATA / f"{name}_insertion.npz") as dump:
        return {key.removeprefix("ann/"): dump[key] for key in dump.files}


def restored(name: str, logits: np.ndarray) -> tuple:
    """Restore the stand-in design of ``name`` with BioIR, giving it the same insertion logits upstream read."""
    structure = realized(name)
    features = featurize(structure, centering="residue_weighted")
    decoded = decoded_sample(features, DESIGNED)
    return restore_design(decoded, features, structure, torch.from_numpy(logits))


def _expected_sequence(expected: dict[str, np.ndarray], reference_name: str) -> np.ndarray:
    """Expand the upstream values on matched atoms to their entire inserted residue.

    Metrics read one value per residue. Preserve every stated reference value, filling only missing entries
    within the same insertion. All other atoms retain their original reference values.
    """
    values = expected[reference_name].copy()
    starts = residue_starts(expected["chain_id"], expected["res_id"], expected["ins_code"], expected["res_name"])
    for start, stop in zip(starts, np.append(starts[1:], len(values)), strict=True):
        if not expected["is_unindexed_insertion"][start]:
            continue
        row = values[start:stop]
        stated = row != "<M>" if reference_name == "condition_sequence_1_residue" else np.isfinite(row)
        if stated.any():
            assert np.unique(row[stated]).size == 1
            row[~stated] = row[stated][0]
    return values


@pytest.mark.parametrize("name", list(CASES))
def test_the_design_with_its_motifs_placed_is_the_upstream_one(name: str) -> None:
    """Compare every atom, typed field and column, accounting for documented annotation differences.

    A column upstream writes that restore does not is a failure too, as in ``test_restore_conditioned.py``.
    """
    expected = reference(name)
    actual, _ = restored(name, expected["insertion_logits"])
    assert actual.n_atoms == len(expected["coord"]), "the design has a different number of atoms"
    conditioned = _conditioned(expected)
    failures = []
    for field in ("coord", *TYPED):
        if field in JOIN_DROPPED and field not in expected:
            continue
        detail = difference(getattr(actual, field), expected[field])
        if detail:
            failures.append(f"{field}: {detail}")
    if not np.array_equal(partition(actual.chain_id), partition(expected["chain_id"])):
        failures.append("chain_id: a different partition of the atoms into chains")
    for column, values in sorted(actual.annotations.items()):
        reference_name = COLUMN_NAME.get(column, column)
        if reference_name not in expected:
            if column not in JOIN_DROPPED and column not in INTERNAL_COLUMNS:
                failures.append(f"{column}: upstream writes no such column")
            continue
        if column == SOURCE_COMPONENT:
            # Upstream's mapping path concatenates the design and the unindexed region, and the join leaves the
            # source component at its default on every residue the design wrote: its own no-mapping path keeps the
            # label there ("180-180", the realized segment), and so does restore, which the writer and the service's
            # provenance columns read. Where upstream still states a label, the two must agree.
            stated = expected[reference_name].astype(str) != "."
            if not np.array_equal(values.astype(str)[stated], expected[reference_name].astype(str)[stated]):
                failures.append(f"{column}: a label upstream states is different")
            continue
        if column in COORDINATE_COLUMNS:
            # An atom whose coordinate the request fixes may sit one constant translation away from upstream's,
            # which ``test_the_conditioned_coordinates_differ_by_one_translation_at_most`` measures and names. The
            # column is compared with that translation added back on those atoms alone, so a value that moved on
            # its own, or an unconditioned atom that moved at all, still fails.
            moved = np.asarray(values, dtype=np.float64).copy()
            moved[conditioned] += _translation(values, expected[reference_name], conditioned)
            detail = difference(moved, expected[reference_name])
            if detail:
                failures.append(f"{column}: {detail}")
            continue
        if column == "chain_type":
            spelled = np.array(
                [CHAIN_TYPE_NAMES.get(int(kind), str(kind)) for kind in expected[reference_name].tolist()]
            )
            if not np.array_equal(values.astype(str), spelled):
                failures.append("chain_type: a different kind of chain")
            continue
        if reference_name == "condition_sequence_1_residue" or reference_name.startswith(
            "condition_sequence-probability-"
        ):
            detail = difference(values, _expected_sequence(expected, reference_name))
        else:
            detail = difference(values, expected[reference_name])
        if detail:
            failures.append(f"{column}: {detail}")
    written = set(actual.annotations) | {COLUMN_NAME.get(c, c) for c in actual.annotations}
    for column in sorted(expected):
        if column.startswith(("condition_", "annotation_")) and column not in written | NOT_WRITTEN:
            failures.append(f"{column}: upstream writes it, restore does not")
    assert not failures, f"[{name}] " + "\n".join(failures)


def _conditioned(expected: dict[str, np.ndarray]) -> np.ndarray:
    """Return which atoms upstream states a fixed coordinate for: absolutely, or inside a coordinate group."""
    masks = [
        np.isfinite(np.asarray(expected[column], dtype=np.float64)).all(axis=-1)
        for column in ("condition_coordinate_1_atom", "condition_InternalCoordinate_1_atom")
        if column in expected
    ]
    return np.logical_or.reduce(masks) if masks else np.zeros(len(expected["coord"]), dtype=bool)


def _translation(actual: np.ndarray, expected: np.ndarray, conditioned: np.ndarray) -> np.ndarray:
    """Return how far upstream's fixed coordinates sit from restore's, averaged over the atoms that state one."""
    actual, expected = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    both = conditioned & np.isfinite(actual).all(axis=-1) & np.isfinite(expected).all(axis=-1)
    return (expected[both] - actual[both]).mean(axis=0) if both.any() else np.zeros(3)


@pytest.mark.parametrize("name", list(CASES))
def test_the_conditioned_coordinates_differ_by_one_translation_at_most(name: str) -> None:
    """Upstream's fixed coordinates are restore's, moved by one vector shared by every atom that states one.

    For every case but ``mcsa1j79_unindexed_tip`` the vector is zero. For that one it is not, and it is not the
    mapping's doing: restoring the same sample with no logits at all leaves the same vector on the same atoms
    (``NOTES_RESTORE.md``). What this test holds is that the difference stays one rigid translation of the atoms
    whose coordinate the request fixes -- no atom moves on its own, and no other atom moves at all -- and that it
    is the same translation in every column that states such a coordinate.
    """
    expected = reference(name)
    actual, _ = restored(name, expected["insertion_logits"])
    conditioned = _conditioned(expected)
    seen = []
    for column in COORDINATE_COLUMNS:
        key = COLUMN_NAME.get(column, column)
        if key not in expected or column not in actual.annotations:
            continue
        mine = np.asarray(actual.annotations[column], dtype=np.float64)
        theirs = np.asarray(expected[key], dtype=np.float64)
        both = np.isfinite(mine).all(axis=-1) & np.isfinite(theirs).all(axis=-1)
        free = both & ~conditioned
        if free.any():
            apart = np.abs(theirs[free] - mine[free]).max()
            assert apart < TRANSLATION_TOLERANCE, (
                f"{name} {column}: an atom whose coordinate the request does not fix moved by {apart}"
            )
        held = both & conditioned
        if not held.any():
            continue
        offsets = theirs[held] - mine[held]
        spread = offsets.std(axis=0)
        assert (spread < TRANSLATION_TOLERANCE).all(), (
            f"{name} {column}: the difference is not one translation, it spreads by {spread}"
        )
        seen.append(offsets.mean(axis=0))
    for offset in seen[1:]:
        assert np.allclose(offset, seen[0], atol=TRANSLATION_TOLERANCE), (
            f"{name}: the columns disagree on the translation: {seen}"
        )
    if name == "mcsa1j79_unindexed_tip":
        # The one case that is not zero, measured against upstream and recorded rather than tolerated blindly.
        assert seen, "the case states no fixed coordinate any more, so it no longer pins the translation"
        assert np.allclose(seen[0], [0.23611, 0.02637, 1.29270], atol=1e-4), f"the known translation changed: {seen[0]}"
    else:
        for offset in seen:
            assert np.allclose(offset, 0.0, atol=TRANSLATION_TOLERANCE), f"{name}: an unexpected translation {offset}"


@pytest.mark.parametrize("name", list(CASES))
def test_the_logits_are_read_into_the_mapping_upstream_makes(name: str) -> None:
    """The token each motif is assigned to is upstream's, motif for motif.

    The mapping is compared on its own, because upstream's own soft-fail drops a mapping it cannot apply and the
    structure then says nothing about which tokens were chosen.
    """
    from bionemo_ir.models.rfproteina.components.restore import (
        _batch_generated,
        _generated_tokens,
        _insertion_mapping,
        _tokenize,
    )

    expected = reference(name)
    structure = realized(name)
    features = featurize(structure)
    padding = features["padding_mask"][0].numpy().astype(bool)
    tokens = _tokenize(structure)
    generated = _generated_tokens(structure, tokens)
    in_batch = _batch_generated(features, padding, generated)
    mapping = _insertion_mapping(torch.from_numpy(expected["insertion_logits"]), features, padding, in_batch)
    # Upstream names a motif by its token id, which counts the generated tokens first; here a motif is numbered by
    # its place among the unindexed tokens, and a target by its place among the generated ones. The two orders are
    # the same, so subtracting the generated count from upstream's source ids lines them up.
    offset = int(in_batch.sum())
    assert {
        int(key) - offset: int(value)
        for key, value in zip(expected["mapping_source"].tolist(), expected["mapping_target"].tolist(), strict=True)
    } == mapping


@pytest.mark.parametrize("name", list(CASES))
def test_the_insertion_metrics_are_the_ones_upstream_reports(name: str) -> None:
    """Both counts equal upstream's own ``UnindexedInsertionMappingMetric`` for the same design and mapping.

    The reference holds what upstream's metric measured of its own restored array, so this compares numbers, not
    the shape of the answer: a motif left unmapped and a mapped token whose residue is not the motif's are counted
    exactly as upstream counts them, on the applied path and on the dropped one.
    """
    expected = reference(name)
    design, metrics = restored(name, expected["insertion_logits"])
    assert metrics["unindexed_insertion_mapping.n_unmapped_tokens"] == float(expected["metric_n_unmapped_tokens"])
    assert metrics["unindexed_insertion_mapping.n_sequence_mismatches"] == float(
        expected["metric_n_sequence_mismatches"]
    )
    placed = np.asarray(design.annotations["is_unindexed_insertion"], dtype=bool)
    assert np.array_equal(placed, np.asarray(expected["is_unindexed_insertion"], dtype=bool))
    if name in APPLIED:
        assert placed.any(), "no motif was placed, and upstream placed every one"
    else:
        assert not placed.any(), "a motif was placed, and upstream dropped the mapping"


@pytest.mark.parametrize("name", list(CASES))
def test_the_tokens_are_grouped_into_the_chains_upstream_groups_them_into(name: str) -> None:
    """``chain_iid`` splits the tokens exactly as the chain of upstream's own mapping array does.

    The assignment runs per chain, so only the partition matters, not what the chains are called. Upstream names
    them with the letters of the file and BioIR with the index of the chain; the reference records upstream's, and
    the two induce the same partition on every case here, the two of several chains included.
    """
    from bionemo_ir.models.rfproteina.components.restore import _batch_generated, _generated_tokens, _tokenize

    expected = reference(name)
    upstream = expected["full_array_chain_id"].astype(str)
    structure = realized(name)
    features = featurize(structure)
    padding = features["padding_mask"][0].numpy().astype(bool)
    tokens = _tokenize(structure)
    in_batch = _batch_generated(features, padding, _generated_tokens(structure, tokens))
    chain = features["chain_iid"][0].numpy()[padding]
    # Upstream's array lists the generated tokens first and the unindexed ones after them.
    mine = chain[np.concatenate([np.flatnonzero(in_batch), np.flatnonzero(~in_batch)])]
    assert len(mine) == len(upstream)
    assert np.array_equal(upstream[:, None] == upstream[None, :], mine[:, None] == mine[None, :]), (
        f"{name}: a different partition of the tokens into chains"
    )


# -- an unindexed token the mapping does not cover -------------------------------------------------------------


def _with_unindexed_ligand() -> AnnotatedStructure:
    """Return ``mcsa37_m0110`` with its ``DAL`` ligand left unindexed, in an index group of its own.

    Upstream cannot be asked what this should produce: ``expand_unindexed_motifs`` refuses to unindex a non-polymer
    (``assert motif.is_polymer.all()``), so the input never reaches its export. BioIR's featurizer accepts it, so
    restore has to answer for it.
    """
    structure = realized("mcsa37_m0110")
    index = np.array(structure.annotations["condition_index_1_residue"], copy=True)
    groups = np.array(structure.annotations["condition_index-group_1_token"], copy=True)
    ligand = structure.res_name.astype(str) == "DAL"
    assert ligand.any(), "the case lost the ligand it is about"
    index[ligand] = False
    groups[ligand] = int(groups.max()) + 1
    return dataclasses.replace(
        structure,
        annotations={
            **structure.annotations,
            "condition_index_1_residue": index,
            "condition_index-group_1_token": groups,
        },
    )


@pytest.mark.parametrize("with_logits", [False, True], ids=["no logits", "with logits"])
def test_an_unindexed_ligand_atom_restores_and_is_never_placed(with_logits: bool) -> None:
    """One atom of a ligand left unindexed restores as it did before the mapping existed, and is reported unmapped.

    It reaches the model as the class that stands for a single atom, so reading it as its own residue class used to
    make restore raise on an input that restored before. It is never placed on the design: upstream refuses to
    unindex a non-polymer at all, so there is no behaviour to copy, and inventing one would be a guess.
    """
    structure = _with_unindexed_ligand()
    features = featurize(structure)
    decoded = decoded_sample(features, DESIGNED)
    tokens = int(features["padding_mask"].shape[1])
    logits = None
    if with_logits:
        logits = torch.from_numpy(np.random.default_rng(17).standard_normal((tokens, tokens)).astype(np.float32))
    design, metrics = restore_design(decoded, features, structure, logits)

    ligand_tokens = 6  # the six atoms of DAL, each a token of its own
    placed = np.asarray(design.annotations["is_unindexed_insertion"], dtype=bool)
    assert design.n_atoms > 0
    assert metrics["unindexed_insertion_mapping.n_unmapped_tokens"] >= ligand_tokens
    if with_logits:
        # The three residue motifs of the case are still placed; only the ligand atoms are left out.
        assert placed.any()
        assert metrics["unindexed_insertion_mapping.n_unmapped_tokens"] == ligand_tokens
    else:
        assert not placed.any()


def test_an_unmappable_ligand_atom_is_not_counted_as_a_sequence_mismatch() -> None:
    """A token no target was sought for is unmapped, not a mismatch.

    The mismatch count says the model put the wrong residue where a motif was asked for. That cannot be said of a
    token the mapping never offered, and the stack's suite 02 reads the count as a hard gate, so counting a ligand
    atom there would fail a request on ``bioir`` that the release refuses outright. The three residue motifs of
    the case still answer for themselves: the count is theirs alone.
    """
    structure = _with_unindexed_ligand()
    features = featurize(structure)
    tokens = int(features["padding_mask"].shape[1])
    logits = torch.from_numpy(np.random.default_rng(17).standard_normal((tokens, tokens)).astype(np.float32))
    _, metrics = restore_design(decoded_sample(features, DESIGNED), features, structure, logits)

    # The same request on the case without the ligand unindexed: the residue motifs are the same three.
    plain = realized("mcsa37_m0110")
    plain_features = featurize(plain)
    plain_logits = torch.from_numpy(
        np.random.default_rng(17)
        .standard_normal((int(plain_features["padding_mask"].shape[1]),) * 2)
        .astype(np.float32)
    )
    _, without = restore_design(decoded_sample(plain_features, DESIGNED), plain_features, plain, plain_logits)

    mismatches = "unindexed_insertion_mapping.n_sequence_mismatches"
    assert metrics[mismatches] == without[mismatches], "the ligand atoms were counted as mismatched identities"
    assert metrics["unindexed_insertion_mapping.n_unmapped_tokens"] == 6, "the ligand atoms are still unmapped"


def test_what_the_input_costs_the_mapping_is_said_once_per_request(caplog) -> None:
    """The warning is a fact about the input, so a batch of rows says it once rather than once per row.

    ``RFProteinaPostProcessor`` passes ``warn=row == 0`` for exactly this reason; here the flag itself is pinned.
    """
    import logging

    structure = _with_unindexed_ligand()
    features = featurize(structure)
    decoded = decoded_sample(features, DESIGNED)
    tokens = int(features["padding_mask"].shape[1])
    logits = torch.from_numpy(np.random.default_rng(17).standard_normal((tokens, tokens)).astype(np.float32))

    with caplog.at_level(logging.WARNING, logger="bionemo_ir.models.rfproteina.components.restore"):
        restore_design(decoded, features, structure, logits, warn=True)
    spoken = [record for record in caplog.records if "one atom of a ligand" in record.message]
    assert len(spoken) == 1, f"the first row said it {len(spoken)} times"

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="bionemo_ir.models.rfproteina.components.restore"):
        restore_design(decoded, features, structure, logits, warn=False)
    assert not [record for record in caplog.records if "one atom of a ligand" in record.message], (
        "a later row of the same batch repeated it"
    )


@pytest.mark.parametrize("omitted", ["ZZ9", "OXT"])
def test_a_motif_excludes_atoms_omitted_by_the_featurizer(omitted: str) -> None:
    """Drop terminal oxygen on multi-residue chains and atoms with no slot.

    The featurizer drops OXT on polymer chains. A caller supplying its own batch may also omit an atom
    without a slot. Neither should be matched to a target atom.
    """
    from bionemo_ir.models.rfproteina.components.restore import (
        _batch_generated,
        _generated_tokens,
        _motifs,
        _tokenize,
    )

    structure = realized("mcsa37_no_ligand_m0110")
    features = featurize(structure)
    padding = features["padding_mask"][0].numpy().astype(bool)
    tokens = _tokenize(structure)
    generated = _generated_tokens(structure, tokens)
    in_batch = _batch_generated(features, padding, generated)

    motif_token = int(np.flatnonzero(~generated)[0])
    names = structure.atom_name.astype(object).copy()
    names[int(tokens.stops[motif_token]) - 1] = omitted
    renamed = dataclasses.replace(structure, atom_name=np.asarray(names, dtype=structure.atom_name.dtype))

    before = _motifs(structure, tokens, generated, in_batch, features, padding)
    after = _motifs(renamed, tokens, generated, in_batch, features, padding)
    assert len(after[0].names) == len(before[0].names) - 1, "the slot-less atom was kept"
    assert omitted not in after[0].names.tolist()
    for motif in after:
        assert np.isfinite(motif.coord).all(), "a motif atom travels without a coordinate"


def test_redundant_atomization_of_an_indexed_ligand_survives_restore() -> None:
    """A ligand already has one token per atom."""
    structure = realized("mcsa37_m0110")
    ligand = structure.res_name == "DAL"
    flagged = dataclasses.replace(structure, annotations={**structure.annotations, "atomize": ligand})
    features = featurize(flagged)
    design, _ = restore_design(decoded_sample(features, DESIGNED), features, flagged)
    assert (design.res_name == "DAL").sum() == ligand.sum() > 0


@pytest.mark.parametrize("shape", [(2,), (3, 3), (4, 5), (5, 5), (0, 4, 4), (2, 4, 4)])
def test_insertion_shape_is_checked_before_masking(shape: tuple[int, ...], caplog: pytest.LogCaptureFixture) -> None:
    """Validate both axes against the padded token count before removing any padding."""
    from bionemo_ir.models.rfproteina.components.restore import _insertion_mapping

    padding = np.array([True, False, True, True])
    generated = np.array([True, True, False])
    assert _insertion_mapping(torch.zeros(shape), {}, padding, generated) == {}
    assert "no insertion mapping" in caplog.text


def test_insertion_mapping_preserves_padded_positions() -> None:
    from bionemo_ir.models.rfproteina.components.restore import _insertion_mapping

    scores = torch.zeros(1, 4, 4)
    scores[0, 3, 2] = 1
    assert _insertion_mapping(scores, {}, np.array([True, False, True, True]), np.array([True, True, False])) == {0: 1}
