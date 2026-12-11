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
"""Turn the decoder's output into atoms, and the atoms into the input's layout.

Two steps run on the host once the sampler has finished.

:func:`decode_to_atoms` applies the decode policy to the numerical decoder's predictions. The design model predicts a
sequence on its own track, and the decoder may be told to build atoms for that sequence instead of the one its own
readout prefers; :func:`condition_features_on_sequence` makes that substitution, and the caller runs it *before* the
numerical decoder. The policy then picks the atoms the decoder reports as present, limits them to the slots the
chosen residue has, and marks tokens that carry no latent.

:func:`restore_structure` places the decoded residues back into the realized input structure. Atoms the input already
holds keep their annotations and take the new coordinates; a residue whose type changed loses the atoms the new type
lacks and gains the others from the dictionary's definition of the residue. The result lists the columns the upstream
design code writes, so :func:`bionemo_ir.data.writers.design_cif.design_cif_text` prints it as that code does.

An unindexed region of the input is in-context conditioning rather than part of the design, so restore drops it as
upstream's export does. A ligand is covered: the model reads it one atom at a time, so each of its atoms is a token
of its own, and the design states where that atom goes and nothing else. So are a nucleotide and a modified amino
acid, which are residues of the model's vocabulary with an atom37 layout of their own. A glycan and the unknown
residue raise :class:`NotImplementedError`.
"""

from __future__ import annotations

import atexit
import dataclasses
import functools
import itertools
import os
import threading
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, NamedTuple

import numpy as np
import torch

from bionemo_ir.data.schemas import AnnotatedStructure
from bionemo_ir.data.schemas.amino_acid_components import (
    ONE_LETTER,
    Component,
    dictionary_component,
    standard_component,
)
from bionemo_ir.data.schemas.design import residue_starts
from bionemo_ir.data.schemas.vocabularies import aa_rna_dna_glycan_ncaa
from bionemo_ir.data.schemas.vocabulary import ATOM37_SIZE, TOKEN_TYPE_IDS, ResidueVocabulary, residue_vocabulary

#: Residue classes of the vocabulary the design model is trained on.
_NUM_CLASSES = 147
#: Token kinds the allowed-residue table distinguishes.
_NUM_TOKEN_KINDS = max(TOKEN_TYPE_IDS.values()) + 1
_PROTEIN_KIND = TOKEN_TYPE_IDS["aa"]
#: Token kind of one atom of a ligand, which the model reads as an atom rather than as a residue.
_ATOMIZED_KIND = TOKEN_TYPE_IDS["atomized"]
#: Atom37 slot a token keeps for its reference atom, and the one slot an atom of a ligand occupies.
_REFERENCE_SLOT = 1
#: Elements the featurizer drops before it builds a token, as the upstream pipeline drops them while it loads a file.
_HYDROGEN_LIKE = ("H", "H2", "D", "T")
_ANGSTROMS_PER_NM = 10.0
#: Value of ``condition_CoordinateGroup_1_atom`` for an atom in no coordinate group.
_NO_COORDINATE_GROUP = -1
#: Coordinate group ``0`` holds the atoms the input places absolutely; a higher one places them inside the group.
_ABSOLUTE_COORDINATE_GROUP = 0
#: The residue name of a designable position, and of a residue the model cannot name.
_MASKED = "<M>"
_UNKNOWN = "UNK"
#: The oxygen that ends a chain: ``OXT`` on a protein, ``OP3`` on a nucleic acid. Upstream's
#: ``polymer_terminal_oxygen_mask`` drops the one that matches the kind of the chain.
_TERMINAL_OXYGEN = "OXT"
_NUCLEIC_TERMINAL_OXYGEN = "OP3"
#: Vocabulary groups of a residue the design writes, and the kind of chain each makes.
_NUCLEIC_GROUPS = ("rna", "dna")
#: Vocabulary groups a token of the design may belong to. A glycan and the unknown residue are left out: the
#: vendored table lays out neither the way the upstream resource does.
_RESTORED_GROUPS = ("aa", "rna", "dna", "ncaa")
#: Token kinds of a residue the design writes.
_RESTORED_KINDS = tuple(TOKEN_TYPE_IDS[group] for group in _RESTORED_GROUPS)
#: What kind of chain a token sits on, which the writer reads and never prints. Upstream keeps the same statement in
#: ``chain_type`` and derives the entity type and the sequence of the chain from it.
_CHAIN_TYPE = "chain_type"
_PROTEIN_CHAIN = "polypeptide(L)"
_NUCLEIC_CHAIN = "polyribonucleotide"
_DNA_CHAIN = "polydeoxyribonucleotide"
_LIGAND_CHAIN = "non-polymer"

# Keys of the batch features the policy reads.
_PADDING = "padding_mask"
_IN_CONTEXT = "is_in_context_conditioning"
_SUPPORTS_LATENT = "supports_local_latent"
_TOKEN_TYPE = "token_type"
_SEQUENCE = "condition_sequence_1_residue"
_COORDINATE_GROUP = "condition_CoordinateGroup_1_atom"
_COORDINATES = "condition_coordinate_1_atom"
_INTERNAL_COORDINATES = "condition_InternalCoordinate_1_atom"
#: Where the design should put the centre of a chain. The batch states it in the frame the centring left, as it
#: states a fixed coordinate, and under the name the registry gives it; a file may state it under the older one.
_CHAIN_CENTROID = "condition_ChainCentroid_1_chain"
_CHAIN_CENTROID_ALIAS = "condition_ChainCentroid_1_atom"

# Annotation columns of a structure that restore reads, writes or knows to be inert.
_INDEX = "condition_index_1_residue"
_ATOMIZE = "atomize"
_SOURCE_COMPONENT = "annotation_src-component_1_residue"
_SOURCE_COMPONENT_ALIAS = "annotation_src-component_1_atom"
_SOURCE_REGION = "annotation_src-coordinate-conditioned-region_1_atom"
_SOURCE_INDEX_GROUP = "annotation_src-index-group_1_atom"
#: The design's coordinates with the fixed motif put back, which upstream's metrics read and its writer prints.
_COORDINATES_WITH_INSERTION = "annotation_coords-with-insertion_1_atom"
_UNINDEXED_INSERTION = "is_unindexed_insertion"
_INDEX_GROUP = "condition_index-group_1_token"
_SEQUENCE_PROBABILITY_PREFIX = "condition_sequence-probability-"
#: Conditions restore has no rule of its own for: it carries each one from the input, in this order, which is the
#: order upstream's writer puts them in. A condition outside the list is carried too, after these.
_CARRIED_COLUMNS = (
    "condition_hotspot_1_atom",
    "condition_hbond_1_atom",
    "condition_pistack_1_atom",
    "condition_pication_1_atom",
    "condition_saltbridge_1_atom",
    "condition_hydrophobic_1_atom",
    "condition_metal-coord_1_atom",
    "condition_rasa-binned_1_atom",
)
#: The carried conditions that follow the index group rather than coming before it.
_LATE_CARRIED_COLUMNS = (
    "condition_secondary-structure_1_residue",
    "condition_cath-label_1_residue",
)
#: The carried condition that follows the coordinate group, which is last of all.
_LAST_CARRIED_COLUMNS = ("condition_na-ss-state_1_residue",)
#: The two conditions upstream's writer puts right after the sequence condition, before the source labels.
_EARLY_CARRIED_COLUMNS = ("condition_n-terminus_1_residue", "condition_c-terminus_1_residue")
_EXPANDABLE_MIN = "annotation_expsegmin_1_residue"
_EXPANDABLE_MAX = "annotation_expsegmax_1_residue"
_ENTITY = "label_entity_id"
_CHARGE = "charge"
_FORMAL_CHARGE = "pdbx_formal_charge"
_CHEM_COMP_TYPE = "chem_comp_type"
#: The one category of the input file that reaches the design: its crystal cell.
_CELL = "cell"
_ATOM_ID = "atom_id"
#: Says that the design has no B factors at all, which the writer reads and never prints. Upstream drops the column
#: from both sides before it joins an unindexed region back on, so its file states none.
_B_FACTOR_DROPPED = "b_factor_dropped"
#: ``_atom_site`` columns the writer derives from the atoms. A structure may carry them; restore does not copy them.
_DERIVED_COLUMNS = frozenset(
    {
        "label_alt_id",
        "auth_seq_id",
        "auth_comp_id",
        "auth_asym_id",
        "auth_atom_id",
        "atom_array_index",
        "pdbx_PDB_model_num",
        "id",
    }
)
_HANDLED_COLUMNS = frozenset(
    {
        _INDEX,
        _ATOMIZE,
        _SEQUENCE,
        _SOURCE_COMPONENT,
        _SOURCE_COMPONENT_ALIAS,
        _SOURCE_REGION,
        _SOURCE_INDEX_GROUP,
        _UNINDEXED_INSERTION,
        _INDEX_GROUP,
        _EXPANDABLE_MIN,
        _EXPANDABLE_MAX,
        _COORDINATES,
        _COORDINATES_WITH_INSERTION,
        _INTERNAL_COORDINATES,
        _COORDINATE_GROUP,
        _CHAIN_CENTROID,
        _CHAIN_CENTROID_ALIAS,
        _ENTITY,
        _CHARGE,
        _FORMAL_CHARGE,
        _CHEM_COMP_TYPE,
        _CHAIN_TYPE,
        _ATOM_ID,
        _B_FACTOR_DROPPED,
        *_DERIVED_COLUMNS,
    }
)
_NON_POLYMER = "NON-POLYMER"
_UNKNOWN_CHEM_TYPE = "L-PEPTIDE LINKING"


@functools.cache
def _vocabulary() -> ResidueVocabulary:
    vocabulary = residue_vocabulary(_NUM_CLASSES)
    if vocabulary is None:
        raise ValueError(f"this build ships no residue vocabulary of {_NUM_CLASSES} classes")
    return vocabulary


@functools.cache
def _component(name: str) -> Component:
    """Return the chemistry of a residue the design writes: the table of the twenty, else the dictionary.

    A modified amino acid and a nucleotide are residues of the model's vocabulary with an atom37 layout of their
    own, and the dictionary states their atoms and bonds as it states a ligand's.
    """
    if name in ONE_LETTER:
        return standard_component(name)
    component = dictionary_component(name)
    if component is None:
        raise NotImplementedError(f"the chemical component dictionary does not name the residue {name!r}")
    return component


@functools.cache
def _class_names() -> tuple[str, ...]:
    """Residue name of each class; the vocabulary keeps the names in its rows, not in a field."""
    return tuple(row.split()[1] for row in aa_rna_dna_glycan_ncaa.RESIDUES)


@functools.cache
def _legal_slots() -> torch.Tensor:
    """Which atom37 slots each residue class occupies, ``[classes, 37]`` bool.

    The table is the vocabulary's. Its row for ``UNK`` lists no atoms, while the upstream resource gives that class the
    backbone slots; a design that decodes a residue as ``UNK`` therefore differs until the row is corrected.
    """
    vocabulary = _vocabulary()
    table = torch.zeros(vocabulary.num_residue_types, 37, dtype=torch.bool)
    for index, slots in enumerate(vocabulary.atom37_occupancy()):
        table[index, list(slots)] = True
    return table


@functools.cache
def _allowed_residue_types() -> torch.Tensor:
    """Which residue classes each token kind may decode as, ``[kinds, classes]`` bool."""
    table = torch.zeros(_NUM_TOKEN_KINDS, _vocabulary().num_residue_types, dtype=torch.bool)
    for kind, classes in enumerate(_vocabulary().allowed_residue_types(_NUM_TOKEN_KINDS)):
        table[kind, list(classes)] = True
    return table


def _require(features: Mapping[str, torch.Tensor], *keys: str) -> None:
    missing = [key for key in keys if key not in features]
    if missing:
        raise ValueError(f"the features lack {missing}; the decode policy reads {list(keys)}")


def _emit_mask(features: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Tokens the decoder builds atoms for: present, not in-context, and able to carry a latent."""
    return features[_PADDING] & ~features[_IN_CONTEXT] & features[_SUPPORTS_LATENT]


def condition_features_on_sequence(
    features: Mapping[str, torch.Tensor], sequence_logits: torch.Tensor | None
) -> dict[str, torch.Tensor]:
    """Replace the sequence condition of each designable token by the residue the sampler's sequence track predicts.

    The decoder reads ``condition_sequence_1_residue`` as the residue to build atoms for. A token whose condition is
    the mask residue is free; here it takes the arg-max of its logits, restricted to the residue classes its token
    kind may decode as. Tokens that the input fixed keep their residue, and tokens that carry no latent are left
    alone. Run this before the numerical decoder, then pass the same ``features`` to :func:`decode_to_atoms`.

    Args:
        features: Batch features with ``padding_mask``, ``is_in_context_conditioning``, ``supports_local_latent`` and
            ``condition_sequence_1_residue``, each ``[batch, tokens]``; ``token_type`` ``[batch, tokens]`` restricts
            the classes when present.
        sequence_logits: Logits of the last sampler step, ``[batch, tokens, 147]``, of any floating dtype.

    Returns:
        A copy of ``features`` with the substituted ``condition_sequence_1_residue``.

    Raises:
        ValueError: If a required feature is missing, the logits are absent, or the logits are not over 147 classes.
    """
    _require(features, _PADDING, _IN_CONTEXT, _SUPPORTS_LATENT, _SEQUENCE)
    if sequence_logits is None:
        raise ValueError("conditioning on the predicted sequence needs the sequence logits, and the run has none")
    if sequence_logits.shape[-1] != _NUM_CLASSES:
        raise ValueError(
            f"conditioning on the predicted sequence needs logits over {_NUM_CLASSES} classes, got "
            f"{sequence_logits.shape[-1]}"
        )
    logits = sequence_logits
    if _TOKEN_TYPE in features:
        kinds = features[_TOKEN_TYPE].long()
        if int(kinds.min()) < 0 or int(kinds.max()) >= _NUM_TOKEN_KINDS:
            raise ValueError(
                f"token_type must lie in [0, {_NUM_TOKEN_KINDS}), got {int(kinds.min())}..{int(kinds.max())}"
            )
        allowed = _allowed_residue_types().to(logits.device)[kinds]
        logits = logits.masked_fill(~allowed, torch.finfo(logits.dtype).min)
    predicted = logits.argmax(dim=-1)
    sequence = features[_SEQUENCE]
    free = _emit_mask(features) & (sequence == _class_names().index(_MASKED))
    conditioned = dict(features)
    conditioned[_SEQUENCE] = torch.where(free, predicted, sequence)
    return conditioned


def decode_to_atoms(
    predictions: Mapping[str, torch.Tensor],
    features: Mapping[str, torch.Tensor],
    sequence_logits: torch.Tensor | None,
    *,
    condition_on_sequence: bool = True,
    backbone: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Apply the decode policy to the numerical decoder's predictions.

    The policy, in order:

    1. The residue of a token is the sequence condition when the token has one, else the decoder's own arg-max. With
       ``condition_on_sequence`` every designable token has one: the sampler's predicted residue.
    2. An atom is present when the decoder's presence logit is positive and the slot belongs to the chosen residue. The
       alpha carbon is always present, and a coordinate-conditioned atom is present when the residue allows its slot.
    3. Coordinates of absent atoms and of tokens without a latent are zero, and the tokens without a latent keep the
       sampled backbone as their alpha carbon, with residue type ``-1``.
    4. Coordinates convert from nanometers to ångströms.

    Args:
        predictions: Output of the numerical decoder run on the features of :func:`condition_features_on_sequence`:
            ``coors_nm`` ``[batch, tokens, 37, 3]``, ``emit_mask`` ``[batch, tokens]`` bool, ``aatype_max``
            ``[batch, tokens]`` int and ``atom_presence_logits`` ``[batch, tokens, 37]``.
        features: The batch features the sampler ran on, before any substitution.
        sequence_logits: Logits of the last sampler step, ``[batch, tokens, 147]``. Unused when
            ``condition_on_sequence`` is false.
        condition_on_sequence: Whether the decoder built atoms for the sampler's predicted sequence.
        backbone: Sampled backbone ``[batch, tokens, 3]`` in nanometers. Needed only when a token has no latent.

    Returns:
        ``coors`` ``[batch, tokens, 37, 3]`` float in ångströms, ``atom_mask`` ``[batch, tokens, 37]`` bool,
        ``residue_type`` ``[batch, tokens]`` int64 with ``-1`` outside the emitted tokens, and ``padding_mask``.

    Raises:
        ValueError: If a feature is missing, the logits do not fit, or a token without a latent has no backbone.
    """
    _require(features, _PADDING)
    seen = condition_features_on_sequence(features, sequence_logits) if condition_on_sequence else features
    emit = predictions["emit_mask"]
    residue_type = predictions["aatype_max"]
    if _SEQUENCE in seen:
        sequence = seen[_SEQUENCE]
        residue_type = torch.where((sequence != _class_names().index(_MASKED)) & emit, sequence, residue_type)
    legal = _legal_slots().to(residue_type.device)[residue_type.clamp_min(0)]
    present = predictions["atom_presence_logits"] > 0
    present[..., 1] = True
    if _COORDINATE_GROUP in seen:
        present = present | (seen[_COORDINATE_GROUP] >= 0)
    atom_mask = legal & present & emit[..., None]
    coords_nm = predictions["coors_nm"] * emit[..., None, None] * atom_mask[..., None]
    residue_type = (residue_type * emit).long()

    padding = features[_PADDING]
    no_latent = ~emit & padding
    if bool(no_latent.any()):
        if backbone is None:
            raise ValueError("a token has no latent, so its position comes from the sampled backbone; pass `backbone`")
        atom_mask[..., 1] |= no_latent
        coords_nm = coords_nm.clone()
        coords_nm[..., 1, :] = torch.where(no_latent[..., None], backbone, coords_nm[..., 1, :])
    return {
        "coors": coords_nm * _ANGSTROMS_PER_NM,
        "atom_mask": atom_mask,
        "residue_type": torch.where(emit, residue_type, torch.full_like(residue_type, -1)),
        "padding_mask": padding,
    }


def _token_starts(structure: AnnotatedStructure) -> np.ndarray:
    """Return the index of the first atom of every residue; a new residue starts where its identity changes."""
    return residue_starts(structure.chain_id, structure.res_id, structure.ins_code, structure.res_name)


def _check_realized(structure: AnnotatedStructure) -> None:
    """Reject an expandable segment that was never realized, before its placeholder is read as a residue."""
    for name in sorted({str(name) for name in structure.res_name.tolist()}):
        if "-" in name and name.replace("-", "").isdigit():
            raise ValueError(f"the residue {name!r} is an expandable segment that is not realized; realize it first")


def _atomized_atoms(structure: AnnotatedStructure) -> np.ndarray:
    """Return, per atom, whether its residue reaches the model one atom at a time.

    Every residue the model's vocabulary does not name is a ligand, an ion or a water, and the featurizer gives each
    of its atoms a token of its own. The rule is the featurizer's, so the two agree on what a token is.
    """
    return ~np.isin(structure.res_name.astype(str), np.array(_class_names()))


def _without_hydrogens(structure: AnnotatedStructure) -> AnnotatedStructure:
    """Return the structure without the atoms the featurizer drops before it builds a token.

    The upstream pipeline removes hydrogens while it loads a file, so neither the batch nor the array upstream
    restores holds one. A ligand is where they turn up: the four scored inputs that state them all carry one.
    """
    keep = ~np.isin(structure.element.astype(str), _HYDROGEN_LIKE)
    return structure if keep.all() else _only(structure, keep)


class _Tokens(NamedTuple):
    """How the atoms of the input group into the tokens of the batch, in the batch's order.

    A residue is one token, except that each atom of a ligand is a token of its own, which is what the featurizer
    does and what the upstream pipeline does before it. ``residue`` says which residue a token belongs to, so a
    column the input states per residue is read once per residue and then spread over its tokens.
    """

    starts: np.ndarray  #: first atom of each token
    stops: np.ndarray  #: one past the last atom of each token
    residue: np.ndarray  #: index of the residue each token belongs to
    is_atomized: np.ndarray  #: per token, whether it is one atom of a ligand rather than a whole residue
    residue_starts: np.ndarray  #: first atom of each residue
    residue_stops: np.ndarray  #: one past the last atom of each residue

    @property
    def count(self) -> int:
        return len(self.starts)

    def per_residue(self, values: np.ndarray, name: str) -> np.ndarray:
        """Return a residue-level column once per token; it must not vary inside a residue."""
        return _per_residue(values, self.residue_starts, self.residue_stops, name)[self.residue]

    def only(self, keep: np.ndarray) -> _Tokens:
        """Return the layout of the tokens ``keep`` selects, renumbered as if the others were never there."""
        counts = (self.stops - self.starts)[keep]
        stops = np.cumsum(counts)
        residue = self.residue[keep]
        kept_residues, residue = np.unique(residue, return_inverse=True)
        atom_counts = (self.residue_stops - self.residue_starts)[kept_residues]
        residue_stops = np.cumsum(atom_counts)
        return _Tokens(
            starts=np.append(0, stops[:-1]).astype(np.int64),
            stops=stops.astype(np.int64),
            residue=residue.astype(np.int64),
            is_atomized=self.is_atomized[keep],
            residue_starts=np.append(0, residue_stops[:-1]).astype(np.int64),
            residue_stops=residue_stops.astype(np.int64),
        )


def _tokenize(structure: AnnotatedStructure) -> _Tokens:
    """Group the atoms of the input into the tokens of the batch."""
    atomized = _atomized_atoms(structure)
    residue_starts_ = _token_starts(structure)
    residue_stops = np.append(residue_starts_[1:], structure.n_atoms)
    starts, residue = [], []
    for index, (start, stop) in enumerate(zip(residue_starts_.tolist(), residue_stops.tolist(), strict=True)):
        if atomized[start]:
            starts.extend(range(start, stop))
            residue.extend([index] * (stop - start))
        else:
            starts.append(start)
            residue.append(index)
    starts = np.array(starts, dtype=np.int64)
    return _Tokens(
        starts=starts,
        stops=np.append(starts[1:], structure.n_atoms).astype(np.int64),
        residue=np.array(residue, dtype=np.int64),
        is_atomized=atomized[starts],
        residue_starts=residue_starts_,
        residue_stops=residue_stops,
    )


def _column(structure: AnnotatedStructure, name: str) -> np.ndarray | None:
    return structure.annotations.get(name)


def _per_residue(values: np.ndarray, starts: np.ndarray, stops: np.ndarray, name: str) -> np.ndarray:
    """Return the value of a residue-level column for each residue; it must not vary within a residue."""
    first = values[starts]
    repeated = np.repeat(first, stops - starts, axis=0)
    equal = (
        np.array_equal(values, repeated, equal_nan=True)
        if values.dtype.kind == "f"
        else np.array_equal(values, repeated)
    )
    if not equal:
        raise ValueError(f"the annotation {name!r} varies within a residue, so it has no residue-level value")
    return first


def _source_components(values: np.ndarray | None, starts: np.ndarray, stops: np.ndarray) -> np.ndarray:
    """Return the source component of each residue: its one value other than ``.``, or ``.`` when it has none."""
    result = np.full(len(starts), ".", dtype="U10" if values is None else values.dtype)
    if values is None:
        return result
    for residue, (start, stop) in enumerate(zip(starts.tolist(), stops.tolist(), strict=True)):
        found = {str(value) for value in values[start:stop].tolist()} - {"."}
        if len(found) > 1:
            raise ValueError(f"residue {residue} has several source components: {sorted(found)}")
        if found:
            result[residue] = found.pop()
    return result


def _generated_tokens(structure: AnnotatedStructure, tokens: _Tokens) -> np.ndarray:
    """Return a mask over the input's tokens: which ones the design generates.

    A residue the input leaves unindexed is in-context conditioning rather than a token of the design. The model
    reads it, the design does not contain it, and upstream's export drops it before it restores anything
    (``process_single_sample_to_atom_array`` splits on ``C_IDX``). Mapping such a region back onto a generated token
    needs the insertion head's logits, which this module is not given; without them upstream leaves the
    unindexed-region columns at their defaults, which is what restore writes.

    Raises:
        ValueError: If a residue has some atoms indexed and some not. A token is indexed as a whole; upstream
            rejects the same input.
    """
    index = _column(structure, _INDEX)
    if index is None:
        return np.ones(tokens.count, dtype=bool)
    spans = list(zip(tokens.starts.tolist(), tokens.stops.tolist(), strict=True))
    whole = np.array([bool(index[start:stop].all()) for start, stop in spans])
    part = np.array([bool(index[start:stop].any()) for start, stop in spans])
    if not np.array_equal(whole, part):
        raise ValueError(f"the annotation {_INDEX!r} holds both values inside a token, and a token is indexed whole")
    # A ligand is several tokens of one residue, and the residue-level columns are read per residue, so a residue
    # must be wholly generated or wholly in-context. Upstream states the same rule one level finer, per token.
    per_residue = [whole[tokens.residue == residue] for residue in range(len(tokens.residue_starts))]
    if any(values.any() != values.all() for values in per_residue):
        raise ValueError(f"the annotation {_INDEX!r} holds both values inside a residue of several tokens")
    return whole


def _only(structure: AnnotatedStructure, keep: np.ndarray) -> AnnotatedStructure:
    """Return the structure restricted to the atoms ``keep`` selects, in the same order."""
    fields = {
        field.name: getattr(structure, field.name)[keep]
        for field in dataclasses.fields(structure)
        if field.name not in ("annotations", "categories", "source")
    }
    annotations = {name: values[keep] for name, values in structure.annotations.items()}
    return dataclasses.replace(structure, annotations=annotations, **fields)


def _check_structure(structure: AnnotatedStructure, tokens: _Tokens) -> None:
    """Reject the conditions and kinds of residue this module does not restore.

    A ligand is covered: its residue keeps the name, the atoms and the annotations the input gives it, and only its
    coordinates are the design's. So are a nucleotide and a modified amino acid, which are residues of the model's
    vocabulary with an atom37 layout of their own. A residue the vocabulary names and lays out as neither, such as a
    glycan or the unknown residue, is not.
    """
    named = {
        str(n)
        for n, atomized in zip(structure.res_name[tokens.starts], tokens.is_atomized, strict=True)
        if not atomized
    }
    for name in sorted(named - {_MASKED}):
        if name == _UNKNOWN:
            # The vendored table gives the unknown residue no atoms where the upstream resource gives it four, so a
            # token of it would hold a different structure on each side.
            raise NotImplementedError(f"restore does not cover the unknown residue {name!r}")
        if _group_of(name) in _RESTORED_GROUPS and (name in ONE_LETTER or dictionary_component(name) is not None):
            continue
        raise NotImplementedError(
            f"restore covers amino acids, nucleotides and ligands, the structure holds the residue {name!r}"
        )
    for name in sorted(structure.annotations):
        if not name.startswith(("condition_", "annotation_")) or name in _HANDLED_COLUMNS:
            continue
        # A condition of several values per atom is carried only where the registry names it, such as the chain
        # centroid, whose value is a point. An unnamed one indexes atoms in pairs, and the design's atoms are not
        # the input's.
        if structure.annotations[name].ndim != 1 and name not in _CARRIED_COLUMNS:
            raise NotImplementedError(
                f"restore carries a condition of one value per atom, and {name} has "
                f"{structure.annotations[name].shape[1]} per atom"
            )
    atomize = _column(structure, _ATOMIZE)
    if atomize is not None and atomize.any():
        raise NotImplementedError("restore does not cover atomized residues")
    insertion = _column(structure, _UNINDEXED_INSERTION)
    src_group = _column(structure, _SOURCE_INDEX_GROUP)
    if (insertion is not None and insertion.any()) or (src_group is not None and (src_group >= 0).any()):
        raise NotImplementedError("restore does not cover an unindexed insertion mapped from an earlier design")


def _batch_generated(features: Mapping[str, torch.Tensor], padding: np.ndarray, generated: np.ndarray) -> np.ndarray:
    """Return, per batch token, whether it is one the design generates.

    The batch is not the input's order when the input leaves part of itself unindexed. Upstream cuts those residues
    out of the chain and appends them as in-context conditioning, one piece per index group, so the batch reads
    *the indexed tokens in file order, then the pieces*. The pieces are dropped here, so only the first part has to
    line up, and it does: both sides list the tokens the design generates in the order the file gives them.

    Raises:
        ValueError: If the batch and the input disagree on how many tokens the design generates.
    """
    if _IN_CONTEXT not in features:
        return np.ones(int(padding.sum()), dtype=bool)
    in_batch = ~features[_IN_CONTEXT][0].cpu().numpy()[padding].astype(bool)
    if int(in_batch.sum()) != int(generated.sum()):
        raise ValueError(
            f"the batch generates {int(in_batch.sum())} tokens and the input states {int(generated.sum())} indexed "
            "tokens; the two disagree on which tokens are in-context conditioning"
        )
    return in_batch


def _check_features(
    features: Mapping[str, torch.Tensor],
    padding: np.ndarray,
    in_batch: np.ndarray,
    generated: np.ndarray,
    is_atomized: np.ndarray,
) -> None:
    """Reject the batch conditions this module does not restore, and a batch that disagrees with the input.

    The checks that name a kind of token read the generated tokens alone, because the rest are in-context
    conditioning that the design does not contain. ``in_batch`` selects those tokens in the batch's order and
    ``generated`` the same tokens in the input's.
    """
    if _PADDING in features and not np.array_equal(features[_PADDING][0].cpu().numpy().astype(bool), padding):
        raise ValueError("the features and the decoded sample disagree on which tokens are present")

    def tokens(key: str) -> np.ndarray:
        return features[key][0].cpu().numpy()[padding]

    if _SUPPORTS_LATENT in features:
        # One atom of a ligand carries no latent: the model places it from the backbone it sampled, and the decoder
        # builds no residue for it. Every other token of the design has one.
        latent = tokens(_SUPPORTS_LATENT).astype(bool)
        if not np.array_equal(latent[in_batch], ~is_atomized[generated]):
            raise NotImplementedError(
                "restore covers a token without a latent only when it is one atom of a ligand; the batch and the "
                "input disagree on which tokens those are"
            )
    if _TOKEN_TYPE in features:
        kinds = tokens(_TOKEN_TYPE)
        other = sorted({int(kind) for kind in kinds[in_batch]} - set(_RESTORED_KINDS) - {_ATOMIZED_KIND})
        if other:
            raise NotImplementedError(
                f"restore covers protein, nucleotide and ligand tokens, the batch has token types {other}"
            )
        if not np.array_equal(kinds[in_batch] == _ATOMIZED_KIND, is_atomized[generated]):
            raise ValueError("the batch and the input disagree on which tokens are one atom of a ligand")


def _decoded_tokens(decoded: Mapping[str, torch.Tensor]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the padding mask of the one sample, and the coordinates, atom mask and residue class of its tokens."""
    missing = [key for key in ("coors", "atom_mask", "residue_type", "padding_mask") if key not in decoded]
    if missing:
        raise ValueError(f"the decoded atoms lack {missing}")
    if decoded["padding_mask"].shape[0] != 1:
        raise NotImplementedError(f"restore covers one sample, got a batch of {decoded['padding_mask'].shape[0]}")
    padding = decoded["padding_mask"][0].cpu().numpy().astype(bool)
    coords = decoded["coors"][0].cpu().numpy()[padding]
    atom_mask = decoded["atom_mask"][0].cpu().numpy().astype(bool)[padding]
    residue_type = decoded["residue_type"][0].cpu().numpy()[padding].astype(np.int64)
    return padding, coords, atom_mask, residue_type


def _decoded_residues(residue_type: np.ndarray, structure: AnnotatedStructure, tokens: _Tokens) -> list[str]:
    """Name the residue of each token, and reject a class that is not one of the twenty standard amino acids.

    One atom of a ligand decodes to no residue at all. The design states where the atom goes and nothing else, so
    the token keeps the name its input residue has; upstream says the same thing by requiring the class ``-1`` and
    then setting it to ``<A>``, the class that stands for a single atom.
    """
    names, groups = _class_names(), _vocabulary().groups
    input_names = structure.res_name[tokens.starts].astype(str).tolist()
    result = []
    for token, cls in enumerate(residue_type.tolist()):
        if tokens.is_atomized[token]:
            if cls != -1:
                raise ValueError(
                    f"token {token} is one atom of the ligand {input_names[token]!r} and decoded to the residue "
                    f"class {cls}; a ligand atom is not designed and carries no class"
                )
            result.append(input_names[token])
            continue
        if not 0 <= cls < _NUM_CLASSES:
            raise NotImplementedError(f"token {token} has residue class {cls}: it was not decoded to a residue")
        if names[cls] == _MASKED:
            raise ValueError(f"token {token} decoded to the mask residue; a design must not hold mask tokens")
        if groups[cls] not in _RESTORED_GROUPS:
            raise NotImplementedError(
                f"token {token} decoded to {names[cls]!r} ({groups[cls]}); restore covers amino acids, nucleotides "
                "and modified amino acids"
            )
        if names[cls] == _UNKNOWN or (names[cls] not in ONE_LETTER and dictionary_component(names[cls]) is None):
            raise NotImplementedError(
                f"token {token} decoded to {names[cls]!r}; the chemical component dictionary does not state its atoms"
            )
        result.append(names[cls])
    return result


def _generated_atoms(
    token: int, name: str, atom_mask: np.ndarray, cls: int, in_polymer: bool, oxygen: str = _TERMINAL_OXYGEN
) -> dict[str, int]:
    """Return the atoms the decoder placed in a token, as ``{atom name: slot}`` in slot order.

    The terminal oxygen is dropped from a chain of several residues, as the upstream export does.
    """
    slots = _vocabulary().atom_slots[cls]
    legal = set(_vocabulary().atom37_occupancy()[cls])
    defined = {atom.name for atom in _component(name).atoms}
    atoms: dict[str, int] = {}
    for slot in np.flatnonzero(atom_mask).tolist():
        if slot not in legal:
            raise ValueError(f"token {token} ({name}) has an atom in slot {slot}, which the residue does not occupy")
        if slots[slot] not in defined:
            raise ValueError(f"token {token} ({name}) has the atom {slots[slot]!r}, which its definition lacks")
        if in_polymer and slots[slot] == oxygen:
            continue
        atoms[slots[slot]] = slot
    if not atoms:
        raise ValueError(f"token {token} ({name}) has no atoms after decoding")
    return atoms


class _Atom(NamedTuple):
    """One atom of the output: the input atom it continues, the token it belongs to, and where its coordinates are."""

    source: int  # index of the input atom, or -1 for an atom created from the residue's definition
    token: int
    name: str
    slot: int  # atom37 slot of the decoded coordinates


def _ligand_atom(token: int, name: str, atom_name: str, atom_mask: np.ndarray) -> None:
    """Reject a decoded ligand atom that is not the one atom in slot 1 that the model places there.

    Upstream checks the same thing on the sample: an atomized token has its alpha-carbon slot occupied and every
    other slot empty, because the one atom of the token sits in the slot a residue keeps for its reference atom.
    """
    slots = np.flatnonzero(atom_mask).tolist()
    if slots != [_REFERENCE_SLOT]:
        raise ValueError(
            f"token {token} is the atom {atom_name!r} of the ligand {name!r}, which the design places in slot "
            f"{_REFERENCE_SLOT} alone; the decoded sample occupies the slots {slots}"
        )


def _place_atoms(
    structure: AnnotatedStructure,
    tokens: _Tokens,
    new_names: Sequence[str],
    residue_type: np.ndarray,
    atom_mask: np.ndarray,
) -> tuple[list[_Atom], bool]:
    """Decide, token by token, which input atoms continue and which atoms are created.

    Returns:
        The atoms, and whether any residue gained an atom.
    """
    starts, stops = tokens.starts, tokens.stops
    polymer = _is_polymer_token(structure, tokens)
    oxygens = _terminal_oxygen_names(structure, tokens)
    old_names = structure.res_name[starts].astype(str).tolist()
    atom_names = structure.atom_name.astype(str).tolist()
    atoms: list[_Atom] = []
    gained = False
    for token, new in enumerate(new_names):
        if tokens.is_atomized[token]:
            # The one atom of the token keeps its name and its annotations; only its coordinate is the design's.
            _ligand_atom(token, new, atom_names[starts[token]], atom_mask[token])
            atoms.append(_Atom(int(starts[token]), token, atom_names[starts[token]], _REFERENCE_SLOT))
            continue
        polymeric = bool(polymer[token])
        oxygen = str(oxygens[token])
        placed = _generated_atoms(token, new, atom_mask[token], int(residue_type[token]), polymeric, oxygen)
        held = [
            (index, atom_names[index])
            for index in range(starts[token], stops[token])
            if not (polymeric and atom_names[index] == oxygen)
        ]
        held_names = {name for _, name in held}
        if len(held_names) != len(held):
            raise ValueError(f"residue {token} of the structure repeats an atom name: {[n for _, n in held]}")
        if new == old_names[token] and held_names == set(placed):
            atoms.extend(_Atom(index, token, name, placed[name]) for index, name in held)
            continue
        atoms.extend(_Atom(index, token, name, placed[name]) for index, name in held if name in placed)
        created = [a.name for a in _component(new).atoms if a.name in placed and a.name not in held_names]
        atoms.extend(_Atom(-1, token, name, placed[name]) for name in created)
        gained = gained or bool(created)
    return (_in_dictionary_order(atoms, new_names, tokens.is_atomized) if gained else atoms), gained


@functools.cache
def _group_of(name: str) -> str:
    """Return the vocabulary group of a residue name, or ``""`` when the vocabulary does not name it."""
    names, groups = _class_names(), _vocabulary().groups
    return groups[names.index(name)] if name in names else ""


def _stated_entity_types(structure: AnnotatedStructure) -> dict[str, str]:
    """Return the entity type the input states for each entity id, from its own ``_entity`` category."""
    for name, columns in structure.categories.items():
        if name.removeprefix("_").removesuffix(".") != "entity" or not {"id", "type"} <= set(columns):
            continue
        return dict(zip(columns["id"], columns["type"], strict=True))
    return {}


def _chain_kinds(structure: AnnotatedStructure, tokens: _Tokens) -> np.ndarray:
    """Return, per token, what kind of chain it sits on: a protein, a nucleic acid or no polymer at all.

    The kind is a property of the request, not of the design: upstream carries ``chain_type`` from the input, so a
    chain the request states as RNA stays RNA however its tokens decode, and a free amino acid the request states as
    a non-polymer entity stays one. The input says it in two ways, and both are read: its ``_entity`` category types
    the entity a chain belongs to, and the residues themselves say whether a polymer is a protein or a nucleic acid.
    """
    chain = structure.chain_id.astype(str)
    names = structure.res_name.astype(str)
    stated = _stated_entity_types(structure)
    entity = _column(structure, _ENTITY)
    kinds = {}
    for atom in tokens.residue_starts.tolist():
        number = chain[atom]
        group = _group_of(names[atom])
        if group in _NUCLEIC_GROUPS:
            kinds[number] = _NUCLEIC_CHAIN if group == "rna" else _DNA_CHAIN
        elif number not in kinds:
            kinds[number] = _PROTEIN_CHAIN
        if entity is not None and stated.get(str(entity[atom])) == _LIGAND_CHAIN:
            kinds[number] = _LIGAND_CHAIN
    atomized_chain = np.isin(chain[tokens.starts], chain[tokens.starts][tokens.is_atomized])
    return np.where(
        atomized_chain, _LIGAND_CHAIN, np.array([kinds[number] for number in chain[tokens.starts].tolist()])
    )


def _is_polymer_token(structure: AnnotatedStructure, tokens: _Tokens) -> np.ndarray:
    """Return, per token, whether it ends a polymer, so that its terminal oxygen goes.

    The oxygen is the end of a chain of more than one residue. A chain of one residue is a free amino acid and keeps
    it, and a ligand is no polymer at all. The count is per chain and over residues rather than tokens, as upstream's
    ``polymer_terminal_oxygen_mask`` is, so a free amino acid beside a protein chain keeps its oxygen while the chain
    loses one.
    """
    chain = structure.chain_id.astype(str)
    chains, residues_per_chain = np.unique(chain[tokens.residue_starts], return_counts=True)
    return np.isin(chain[tokens.starts], chains[residues_per_chain > 1]) & ~tokens.is_atomized


def _terminal_oxygen_names(structure: AnnotatedStructure, tokens: _Tokens) -> np.ndarray:
    """Return, per token, the name of the oxygen its chain would lose: ``OXT`` on a protein, ``OP3`` on a nucleic acid."""
    kinds = _chain_kinds(structure, tokens)
    return np.where(np.isin(kinds, (_NUCLEIC_CHAIN, _DNA_CHAIN)), _NUCLEIC_TERMINAL_OXYGEN, _TERMINAL_OXYGEN)


def _terminal_oxygens(structure: AnnotatedStructure, tokens: _Tokens) -> np.ndarray:
    """Return, per input atom, whether it is the terminal oxygen that a polymer chain loses."""
    polymer = np.repeat(_is_polymer_token(structure, tokens), tokens.stops - tokens.starts)
    names = np.repeat(_terminal_oxygen_names(structure, tokens), tokens.stops - tokens.starts)
    return polymer & (structure.atom_name.astype(str) == names)


def _in_dictionary_order(atoms: list[_Atom], names: Sequence[str], is_atomized: np.ndarray) -> list[_Atom]:
    """Order each residue's atoms as the dictionary lists them; atoms it does not list follow, in their order.

    A ligand is left alone: it is one atom per token, and the dictionary of the twenty amino acids does not name it.
    """
    listed_names = {name for name, atomized in zip(names, is_atomized.tolist(), strict=True) if not atomized}
    position = {name: {a.name: i for i, a in enumerate(_component(name).atoms)} for name in listed_names}
    ordered: list[_Atom] = []
    for _, group in itertools.groupby(atoms, key=lambda atom: atom.token):
        residue = list(group)
        if is_atomized[residue[0].token]:
            ordered.extend(residue)
            continue
        listed = position[names[residue[0].token]]
        ordered.extend(sorted(residue, key=lambda atom: (atom.name not in listed, listed.get(atom.name, 0))))
    return ordered


def _formal_charge_text(charge: int) -> str:
    return f"{charge:+d}" if charge else "?"


def _input_charges(structure: AnnotatedStructure) -> np.ndarray:
    """Return the formal charge of each input atom, from ``charge`` or ``pdbx_formal_charge``; zero when absent."""
    numbers = _column(structure, _CHARGE)
    if numbers is not None:
        return numbers.astype(np.int64)
    text = _column(structure, _FORMAL_CHARGE)
    if text is None:
        return np.zeros(structure.n_atoms, dtype=np.int64)
    return np.array(
        [0 if value in ("?", ".", "") else int(value) for value in text.astype(str).tolist()], dtype=np.int64
    )


def _stated_chem_types(structure: AnnotatedStructure) -> dict[str, str]:
    """Return the component type the input states for each component, from its own ``_chem_comp`` category."""
    for name, columns in structure.categories.items():
        if name.removeprefix("_").removesuffix(".") != "chem_comp" or not {"id", "type"} <= set(columns):
            continue
        return dict(zip(columns["id"], columns["type"], strict=True))
    return {}


def _input_chem_types(structure: AnnotatedStructure, is_atomized: np.ndarray) -> np.ndarray:
    """Return the component type of each input atom's residue, from ``chem_comp_type`` or the residue's name.

    A ligand takes the type the input states for its component, which upstream registers while it reads the file and
    carries on its array: the ``GSH`` of one input reads ``NON-POLYMER`` where the dictionary says ``PEPTIDE-LIKE``.
    Without a stated type it takes the dictionary's, which is how a sugar reads ``D-SACCHARIDE, ALPHA LINKING``
    rather than ``NON-POLYMER``, and a component neither names is a non-polymer, as the request drew it.
    """
    given = _column(structure, _CHEM_COMP_TYPE)
    if given is not None:
        return given.astype(str)
    stated = _stated_chem_types(structure)

    def of(name: str, atomized: bool) -> str:
        if atomized:
            if name in stated:
                return stated[name]
            component = dictionary_component(name)
            return _NON_POLYMER if component is None else component.chem_type
        if name == _MASKED:
            return _NON_POLYMER
        if name in stated:
            return stated[name]
        component = dictionary_component(name)
        return component.chem_type if component is not None else _UNKNOWN_CHEM_TYPE

    names = structure.res_name.astype(str).tolist()
    return np.array([of(name, atomized) for name, atomized in zip(names, is_atomized.tolist(), strict=True)])


def restore_structure(
    decoded: Mapping[str, torch.Tensor], features: Mapping[str, torch.Tensor], structure: AnnotatedStructure
) -> AnnotatedStructure:
    """Place the decoded residues back into the realized input structure.

    Each token is one residue of the input, in order, except that each atom of a ligand is a token of its own: the
    model reads a residue its vocabulary does not name one atom at a time. Such a token keeps the atom the input
    gave it and takes only its coordinate from the design. For a token the decoder gave a residue and a set of
    atoms:

    * When the residue name and the atom names equal the input's, the input atoms keep their order and annotations and
      take the new coordinates.
    * Otherwise the residue is renamed, atoms the decoder did not place are removed, atoms the input already holds keep
      their annotations and take the new coordinates, and atoms the input lacks are created from the dictionary's
      definition of the residue, with the residue's values for every residue-level column. When any residue gained
      atoms, every residue's atoms are then put in the dictionary's order.

    An unindexed region never reaches the result. The model reads it as in-context conditioning; the design does not
    contain it, and only the insertion head's logits, which restore is not given, could map it onto a generated token.
    Upstream leaves the unindexed-region columns at their defaults without them, and so does restore.

    A chain of several residues loses its terminal oxygen, on the input side as well. The result carries the columns
    the upstream design code writes and nothing else: the expandable-segment bounds reset to ``-1``, the unindexed
    columns at their defaults, and the residue-level conditions as the input states them. The columns
    ``condition_coordinate_1_atom``, ``condition_index_1_residue``, ``condition_hbond_1_atom``,
    ``condition_index-group_1_token`` and ``condition_InternalCoordinate_1_atom`` appear only when the input has them.
    Annotation columns the structure carries that are not conditions, such as bookkeeping a reader derives, are not
    copied.

    Args:
        decoded: Output of :func:`decode_to_atoms` for one sample.
        features: The batch features the run used.
        structure: The realized input structure, with a residue per token, in the order of the batch. A residue the
            input leaves unindexed is in-context conditioning and is dropped, as upstream's export drops it.

    Returns:
        The designed structure. Its ``annotations`` also hold ``label_entity_id``, ``pdbx_formal_charge`` (integers)
        and ``chem_comp_type``, which the writer reads, and ``atom_id`` when the input has it and no residue gained an
        atom. ``categories`` is empty; the writer derives the entity and component categories from the atoms.

    Raises:
        NotImplementedError: If the input or the batch holds a glycan, the unknown residue, a token without a
            latent that is not one atom of a ligand, or more than one sample.
        ValueError: If the decoded tokens and the structure's tokens disagree, the batch and the input disagree on
            which tokens are in-context, a decoded atom lies in a slot its residue does not occupy, or a
            residue-level column varies within a residue.
    """
    padding, coords, atom_mask, residue_type = _decoded_tokens(decoded)
    _check_realized(structure)
    structure = _without_hydrogens(structure)
    tokens = _tokenize(structure)
    if tokens.count != len(residue_type):
        raise ValueError(f"the structure has {tokens.count} tokens, the decoded sample {len(residue_type)}")
    generated = _generated_tokens(structure, tokens)
    in_batch = _batch_generated(features, padding, generated)
    _check_features(features, padding, in_batch, generated, tokens.is_atomized)
    if not generated.any():
        raise ValueError("every token of the input is in-context conditioning, so the design has no residue")
    if not generated.all():
        structure = _only(structure, np.repeat(generated, tokens.stops - tokens.starts))
        tokens = tokens.only(generated)
    if not in_batch.all():
        coords, atom_mask, residue_type = coords[in_batch], atom_mask[in_batch], residue_type[in_batch]
    _check_structure(structure, tokens)
    new_names = _decoded_residues(residue_type, structure, tokens)
    atoms, gained = _place_atoms(structure, tokens, new_names, residue_type, atom_mask)
    states_centroid = _CHAIN_CENTROID in structure.annotations or _CHAIN_CENTROID_ALIAS in structure.annotations
    conditioned = _coordinate_conditioning(features, padding, in_batch, states_centroid)
    _check_no_conditioned_atom_is_dropped(structure, atoms, tokens, conditioned)
    return _assemble(atoms, gained, coords, new_names, structure, tokens, conditioned, not generated.all())


class _Conditioning(NamedTuple):
    """The coordinate condition of the batch, by token and atom37 slot, in the frame the centring left it in."""

    coordinate: np.ndarray  # [tokens, 37, 3] float, NaN where the input fixes no coordinate
    #: ``condition_InternalCoordinate_1_atom``: where an atom sits inside its group, NaN where it is in none.
    internal: np.ndarray  # [tokens, 37, 3] float
    group: np.ndarray  # [tokens, 37] int, -1 where the atom is in no coordinate group
    #: ``condition_sequence-probability-<residue>_1_residue`` per token, empty when the input fixes no residue.
    probabilities: dict[str, np.ndarray]
    #: ``condition_ChainCentroid_1_chain`` per token, absent when the input states no centroid.
    centroid: np.ndarray | None

    def at(self, token: np.ndarray, slot: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.coordinate[token, slot], self.internal[token, slot], self.group[token, slot]

    @property
    def any(self) -> bool:
        return bool(np.isfinite(self.coordinate).any())


def _coordinate_conditioning(
    features: Mapping[str, torch.Tensor], padding: np.ndarray, in_batch: np.ndarray, states_centroid: bool
) -> _Conditioning:
    """Return the coordinate condition of the one sample, over the tokens the design generates.

    The condition is read from the batch rather than from the input structure, because the batch states it in the
    frame the centring left the coordinates in, which is the frame the decoded coordinates are in too. An in-context
    token is dropped with the rest of its region, so only the generated tokens are kept, in the batch's order.
    """
    tokens = int(in_batch.sum())
    coordinate = np.full((tokens, ATOM37_SIZE, 3), np.nan)
    internal = np.full((tokens, ATOM37_SIZE, 3), np.nan)
    group = np.full((tokens, ATOM37_SIZE), _NO_COORDINATE_GROUP, dtype=np.int64)
    if _COORDINATES in features:
        coordinate = features[_COORDINATES][0].cpu().numpy().astype(np.float64)[padding][in_batch]
    if _INTERNAL_COORDINATES in features:
        internal = features[_INTERNAL_COORDINATES][0].cpu().numpy().astype(np.float64)[padding][in_batch]
    if _COORDINATE_GROUP in features:
        group = features[_COORDINATE_GROUP][0].cpu().numpy().astype(np.int64)[padding][in_batch]
    # The sequence probabilities are the one-hot of a residue the input fixes, and NaN where it fixes none. Upstream
    # derives them from the sequence condition the same way, and writes them only when the input fixes a residue.
    # Whether the pipeline derived them at all is a property of the whole input, so an input that fixes a residue
    # only in an in-context region still carries the columns, with NaN on every token the design generates.
    probabilities = {
        key: value[0].cpu().numpy().astype(np.float32)[padding]
        for key, value in features.items()
        if key.startswith(_SEQUENCE_PROBABILITY_PREFIX)
    }
    if not any(bool(np.isfinite(value).any()) for value in probabilities.values()):
        probabilities = {}
    probabilities = {key: value[in_batch] for key, value in probabilities.items()}
    # The chain centroid travels with the coordinates, so the batch states it in the frame the centring left them
    # in, and under the registry's name even when the file states the older one.
    centroid = None
    if states_centroid and _CHAIN_CENTROID in features:
        centroid = features[_CHAIN_CENTROID][0].cpu().numpy().astype(np.float64)[padding][in_batch]
    return _Conditioning(coordinate, internal, group, probabilities, centroid)


def _check_no_conditioned_atom_is_dropped(
    structure: AnnotatedStructure,
    atoms: list[_Atom],
    tokens: _Tokens,
    conditioned: _Conditioning,
) -> None:
    """Reject a design whose residues drop an atom the input fixed the coordinate of.

    The atom's position is part of the request, so a design without it has lost the motif. Upstream raises the same
    way, in ``copy_generated_coordinates_to_input``.
    """
    if not conditioned.any:
        return
    kept = {(atom.token, atom.slot) for atom in atoms}
    lost = [
        (token, slot)
        for token in range(tokens.count)
        for slot in np.flatnonzero(np.isfinite(conditioned.coordinate[token]).all(axis=-1)).tolist()
        if (token, slot) not in kept
    ]
    if lost:
        names = [str(structure.atom_name[tokens.starts[token]]) for token, _ in lost[:4]]
        raise ValueError(
            f"the design drops {len(lost)} atoms whose coordinates the input fixes, such as residue {lost[0][0]} "
            f"slot {lost[0][1]} (near {names[0]!r}); it cannot hold the motif the request states"
        )


def _carried(
    given: Mapping[str, np.ndarray],
    tokens: _Tokens,
    token: np.ndarray,
    continued: np.ndarray,
    base: np.ndarray,
    names: Sequence[str] = (),
) -> dict[str, np.ndarray]:
    """Return the conditions restore has no rule of its own for, carried from the input.

    A condition the model reads but restore does nothing with -- a hotspot, a CATH label, a solvent-exposure bin, an
    interaction, a chain centroid, a terminus -- reaches the output with the value the input states, because that is
    what upstream's export leaves on its array. A condition of one value per residue is held to one value per
    residue, as upstream's ``get_residue_level_annotations`` is; a per-atom condition travels atom by atom, and an
    atom the design created takes the value of its own residue where the column is residue-level and the column's
    empty value otherwise.

    ``names`` selects and orders the columns to carry, which the caller does to place each group where upstream's
    writer puts it. Without it the function carries :data:`_LATE_CARRIED_COLUMNS` and then every other condition it
    has no rule for, sorted by name, which is a guess for a column no upstream file places.
    """
    if names:
        present = [name for name in names if name in given]
    else:
        present = [name for name in _LATE_CARRIED_COLUMNS if name in given]
        present += sorted(
            name
            for name in given
            if name.startswith(("condition_", "annotation_"))
            and not name.startswith(_SEQUENCE_PROBABILITY_PREFIX)
            and name not in _HANDLED_COLUMNS
            and name not in _EARLY_CARRIED_COLUMNS
            and name not in _CARRIED_COLUMNS
            and name not in _LAST_CARRIED_COLUMNS
            and name not in present
        )
    carried: dict[str, np.ndarray] = {}
    for name in present:
        values = given[name]
        if name.endswith(("_1_residue", "_1_token", "_1_chain")):
            carried[name] = tokens.per_residue(values, name)[token]
            continue
        atoms = values[base]
        if not continued.all():
            atoms = atoms.copy()
            atoms[~continued] = _empty_value(values.dtype)
        carried[name] = atoms
    return carried


def _empty_value(dtype: np.dtype) -> Any:
    """Return what a condition of this dtype says when it says nothing: the value a created atom takes."""
    if dtype.kind == "f":
        return np.nan
    if dtype.kind in "US":
        return "."
    return dtype.type(0)


def _superimposed(mobile: np.ndarray, fixed: np.ndarray) -> np.ndarray:
    """Return ``mobile`` moved onto ``fixed`` by the rigid transform that minimizes the distance between them.

    The Kabsch fit biotite's ``superimpose`` performs: centre both sets, take the singular value decomposition of
    their covariance, and flip the last axis when the rotation would be a reflection.
    """
    mobile_centre, fixed_centre = mobile.mean(axis=0), fixed.mean(axis=0)
    left, _, right = np.linalg.svd((mobile - mobile_centre).T @ (fixed - fixed_centre))
    rotation = left @ right
    if np.linalg.det(rotation) < 0:
        left[:, -1] *= -1
        rotation = left @ right
    return (mobile - mobile_centre) @ rotation + fixed_centre


def _staged_coordinates(
    design: np.ndarray,
    coordinate: np.ndarray,
    internal: np.ndarray,
    group: np.ndarray,
    is_fixed: np.ndarray,
    is_internal: np.ndarray,
) -> np.ndarray:
    """Return the design's coordinates with the conditioned motif put back, as upstream stages them for its metrics.

    An atom the request places absolutely takes the place the request names. An atom the request places only inside
    its own group has no absolute place of its own, so the whole group is fitted onto the design's coordinates with
    one rigid transform and the atom takes its seat in that fit (upstream's
    ``insert_internal_coord_conditioned_groups``). Every other atom keeps the design's coordinate.

    Raises:
        ValueError: If a group of fewer than three atoms would have to be fitted; a rigid transform is not
            determined by fewer.
    """
    staged = np.where(is_fixed[:, None], coordinate, design)
    for value in np.unique(group[is_internal]).tolist():
        members = is_internal & (group == value)
        if int(members.sum()) < 3:
            raise ValueError(
                f"coordinate group {value} states the position of {int(members.sum())} atoms inside the group, and a "
                "rigid fit onto the design needs three"
            )
        staged[members] = _superimposed(internal[members], design[members])
    return staged.astype(np.float32)


def _assemble(
    atoms: list[_Atom],
    gained: bool,
    coords: np.ndarray,
    new_names: Sequence[str],
    structure: AnnotatedStructure,
    tokens: _Tokens,
    conditioned: _Conditioning,
    unindexed: bool,
) -> AnnotatedStructure:
    """Build the output structure from the atoms: continued atoms from the input, created ones from the definition."""
    source = np.array([atom.source for atom in atoms])
    token = np.array([atom.token for atom in atoms])
    slot = np.array([atom.slot for atom in atoms])
    atom_name = np.array([atom.name for atom in atoms])
    count = len(atoms)
    continued = source >= 0
    created = np.flatnonzero(~continued)
    base = np.where(continued, source, 0)
    res_name = np.array(new_names)[token]
    made = [
        next(a for a in _component(str(res_name[i])).atoms if a.name == str(atom_name[i])) for i in created.tolist()
    ]

    element = structure.element[base].astype(object)
    element[created] = [atom.element for atom in made]
    charge = np.where(continued, _input_charges(structure)[base], 0)
    charge[created] = [atom.charge for atom in made]
    atomized_atom = np.repeat(tokens.is_atomized, tokens.stops - tokens.starts)
    chem_type = _input_chem_types(structure, atomized_atom)[base].astype(object)
    chem_type[created] = [_component(str(res_name[i])).chem_type for i in created.tolist()]

    def per_token(name: str, default: np.ndarray) -> np.ndarray:
        values = _column(structure, name)
        return default if values is None else tokens.per_residue(values, name)

    sequence = per_token(_SEQUENCE, np.full(tokens.count, _MASKED))
    # The identity of a ligand atom and of a modified amino acid is fixed whatever the input says, which is what the
    # featurizer tells the model and what upstream's array names, as it names a position the input fixes.
    own_names = structure.res_name[tokens.starts].astype(str)
    fixed = tokens.is_atomized | np.array([_group_of(name) == "ncaa" for name in own_names.tolist()])
    sequence = np.where(fixed, own_names, sequence.astype(str))
    entity = per_token(_ENTITY, np.ones(tokens.count, dtype=np.int64))
    group = per_token(_INDEX_GROUP, np.zeros(tokens.count, dtype=np.int64)).astype(np.int64)
    component_values = _column(structure, _SOURCE_COMPONENT)
    if component_values is None:
        component_values = _column(structure, _SOURCE_COMPONENT_ALIAS)
    # The source component is read per residue, not per token: upstream broadcasts it residue-wise for exactly this
    # reason, since the atoms of a ligand are tokens of their own and the residue states one component for them all.
    component = _source_components(component_values, tokens.residue_starts, tokens.residue_stops)[tokens.residue]

    # The columns follow the registry's order. Four are present only when the input has them, as upstream's are; the
    # others are always set, either reset (the bounds, the unindexed columns) or carried (the rest).
    given = structure.annotations
    annotations: dict[str, np.ndarray] = {
        _EXPANDABLE_MIN: np.full(count, -1, dtype=np.int64),
        _EXPANDABLE_MAX: np.full(count, -1, dtype=np.int64),
        _ATOMIZE: tokens.is_atomized[token],
        _SEQUENCE: sequence[token],
        # The two terminus flags sit here, between the sequence condition and the source labels, which is where
        # upstream's writer puts them.
        **_carried(given, tokens, token, continued, base, names=_EARLY_CARRIED_COLUMNS),
    }
    condition_coordinate, condition_internal, condition_group = conditioned.at(token, slot)
    design_coordinate = coords[token, slot].astype(np.float32)
    if _COORDINATES in given:
        annotations[_COORDINATES] = condition_coordinate
    fixed = np.isfinite(condition_coordinate).all(axis=-1)
    internal = np.isfinite(condition_internal).all(axis=-1) & (condition_group > _ABSOLUTE_COORDINATE_GROUP)
    if fixed.any() or internal.any():
        # The design's coordinates with the motif put back where the request fixes it. Upstream stages the same array
        # for its motif metrics, and writes it for a design that carries a coordinate condition. An atom whose
        # position the request states only inside its group takes the group's own fit, below.
        annotations[_COORDINATES_WITH_INSERTION] = _staged_coordinates(
            design_coordinate, condition_coordinate, condition_internal, condition_group, fixed, internal
        )
    elif unindexed:
        # Nothing is fixed, but the column still appears: upstream sets it on the unindexed region it joins back on,
        # and the join gives the generated side the column at its NaN default.
        annotations[_COORDINATES_WITH_INSERTION] = np.full((count, 3), np.nan, dtype=np.float32)
    if _INDEX in given:
        annotations[_INDEX] = np.ones(count, dtype=bool)
    # An atom whose coordinate the input fixes names the component it came from, so that a later run can tell the
    # motif from what was designed around it. Upstream merges the same ids in `_merge_indexed_coord_conditioning_into_src`.
    region = np.where(fixed | internal, component[token], ".")
    annotations |= {
        _SOURCE_REGION: region,
        _SOURCE_COMPONENT: component[token],
        _SOURCE_INDEX_GROUP: np.full(count, -1, dtype=np.int64),
        _UNINDEXED_INSERTION: np.zeros(count, dtype=bool),
    }
    annotations |= _carried(given, tokens, token, continued, base, names=_CARRIED_COLUMNS)
    if _INDEX_GROUP in given:
        annotations[_INDEX_GROUP] = group[token]
    # Everything else the input states follows the index group, which is where upstream's writer puts it.
    annotations |= _carried(given, tokens, token, continued, base)
    annotations |= {
        _INTERNAL_COORDINATES: np.where(internal[:, None], condition_internal, np.nan),
        _COORDINATE_GROUP: condition_group,
        **{name: values[token] for name, values in conditioned.probabilities.items()},
        **({} if conditioned.centroid is None else {_CHAIN_CENTROID: conditioned.centroid[token]}),
        _ENTITY: entity[token],
        **_carried(given, tokens, token, continued, base, names=_LAST_CARRIED_COLUMNS),
        _CHAIN_TYPE: _chain_kinds(structure, tokens)[token],
        _FORMAL_CHARGE: charge.astype(np.int64),
        _CHEM_COMP_TYPE: chem_type.astype(str),
    }
    if unindexed:
        # Upstream removes `atom_id` and `b_factor` from both sides before it joins the unindexed region back on
        # (`_INSERTION_MAPPING_IGNORED_ANNOTATIONS`), so its design holds neither and its file states neither.
        annotations[_B_FACTOR_DROPPED] = np.ones(count, dtype=bool)
    elif not gained:
        # No atom was inserted, so the atoms keep the numbers the input gave them. Upstream's realization numbers atoms
        # by position, which stands in for a structure that carries no numbers, and it numbers them after it has
        # dropped the terminal oxygens. With one chain the dropped oxygen is the last atom and the two agree; with
        # several it sits in the middle and shifts every atom of a later chain.
        numbers = given.get(_ATOM_ID)
        if numbers is None:
            numbers = np.cumsum(~_terminal_oxygens(structure, tokens)) - 1
        annotations[_ATOM_ID] = numbers[base]
    first = tokens.starts[token]
    return AnnotatedStructure(
        chain_id=structure.chain_id[first],
        res_id=structure.res_id[first],
        ins_code=structure.ins_code[first],
        res_name=res_name.astype(str),
        atom_name=atom_name,
        element=element.astype(str),
        coord=design_coordinate,
        hetero=np.where(continued, structure.hetero[base], False).astype(bool),
        occupancy=np.where(continued, structure.occupancy[base], 1.0).astype(np.float64),
        b_factor=np.where(continued, structure.b_factor[base], np.nan).astype(np.float64),
        annotations=annotations,
        categories=(
            _crystal_cell(structure)
            | _own_components(structure, res_name.astype(str))
            | _residue_links(
                structure,
                res_name.astype(str),
                structure.res_id[first],
                structure.chain_id[first],
                atomized_atom[base],
                annotations[_CHAIN_TYPE],
            )
        ),
        source=f"restored from {structure.source}" if structure.source else "restored",
    )


#: The columns of a ``_cell``, in the order the upstream writer prints them: three lengths, then three angles.
_CELL_COLUMNS = ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma")


def _cell_round_trip(lengths: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """Return a unit cell as it reads back after a turn through the box vectors, in single precision.

    Upstream keeps no cell. It keeps the three vectors that span it, in single precision, and its writer derives the
    lengths and the angles back from them (biotite's ``vectors_from_unitcell`` and ``unitcell_from_vectors``). The
    turn is not exact, so the file states a cell slightly different from the input's, and restore makes the same
    turn rather than copying the input's text.
    """
    alpha, beta, gamma = np.deg2rad(angles)
    length_a, length_b, length_c = lengths
    row_b = np.array([length_b * np.cos(gamma), length_b * np.sin(gamma), 0.0])
    x = length_c * np.cos(beta)
    y = length_c * (np.cos(alpha) - np.cos(beta) * np.cos(gamma)) / np.sin(gamma)
    row_c = np.array([x, y, np.sqrt(length_c * length_c - x * x - y * y)])
    box = np.array([[length_a, 0.0, 0.0], row_b, row_c], dtype=np.float32)
    a, b, c = box
    norms = np.linalg.norm(box, axis=1)
    back = np.degrees(
        [
            np.arccos(np.dot(b, c) / (norms[1] * norms[2])),
            np.arccos(np.dot(a, c) / (norms[0] * norms[2])),
            np.arccos(np.dot(a, b) / (norms[0] * norms[1])),
        ]
    )
    return np.concatenate([norms, back]).astype(np.float32)


#: Categories that state the chemistry of a component the dictionary does not name, such as a ligand drawn as SMILES.
_COMPONENT_CATEGORIES = ("chem_comp_atom", "chem_comp_bond")


def _own_components(structure: AnnotatedStructure, res_names: np.ndarray) -> dict[str, dict[str, list[str]]]:
    """Return the input's own ``chem_comp_atom`` and ``chem_comp_bond`` rows for the components it alone defines.

    Upstream registers the rows of every component a file states while it reads the file, and that registration wins
    over the dictionary when its writer prints the component back. So the rows the input states for a ligand are the
    rows the design states, whether or not the dictionary names the same component -- the two agree to the digit
    except where the file states a signed zero the dictionary does not. A ligand the input draws rather than names,
    such as the ``L;G`` of a SMILES request, is in no dictionary at all, so its rows are its only source.
    """
    wanted = set(res_names.tolist()) - set(ONE_LETTER) - {_MASKED}
    carried: dict[str, dict[str, list[str]]] = {}
    if not wanted:
        return carried
    for name, columns in structure.categories.items():
        category = name.removeprefix("_").removesuffix(".")
        if category not in _COMPONENT_CATEGORIES or "comp_id" not in columns:
            continue
        keep = [index for index, comp in enumerate(columns["comp_id"]) if comp in wanted]
        if keep:
            carried[category] = {column: [values[index] for index in keep] for column, values in columns.items()}
    stated = {str(comp) for columns in carried.values() for comp in columns.get("comp_id", [])}
    missing = {name for name in wanted - stated if dictionary_component(name) is None}
    if missing:
        raise NotImplementedError(
            f"the component {sorted(missing)} is in no dictionary and the input states no chem_comp_atom rows for it"
        )
    return carried


#: The category that states a bond between two residues, which the writer prints for a design that holds one.
_STRUCT_CONN = "struct_conn"
#: Its columns that name the residue on each side of a link.
_LINK_PARTNERS = (("ptnr1_label_comp_id", "ptnr1_label_seq_id"), ("ptnr2_label_comp_id", "ptnr2_label_seq_id"))
#: Its columns, in the order the upstream writer states them.
_LINK_COLUMNS = (
    "id",
    "conn_type_id",
    "pdbx_value_order",
    "ptnr1_label_asym_id",
    "ptnr2_label_asym_id",
    "ptnr1_label_comp_id",
    "ptnr2_label_comp_id",
    "ptnr1_label_seq_id",
    "ptnr2_label_seq_id",
    "ptnr1_label_atom_id",
    "ptnr2_label_atom_id",
    "pdbx_ptnr1_PDB_ins_code",
    "pdbx_ptnr2_PDB_ins_code",
    "ptnr1_transformation_id",
    "ptnr2_transformation_id",
)
#: The two atoms a residue links to the next one by: the peptide bond of a protein, the phosphodiester of a nucleic
#: acid. A link at a residue outside the standard alphabet of its chain is written out rather than implied.
_PROTEIN_BACKBONE = ("C", "N")
_NUCLEIC_BACKBONE = ("O3'", "P")
#: The residues whose chemistry already states the bond between two of them, so that no link is written.
_STANDARD_MONOMERS = frozenset({*ONE_LETTER, "A", "C", "G", "U", "DA", "DC", "DG", "DT"})


def _residue_links(
    structure: AnnotatedStructure,
    res_names: np.ndarray,
    res_ids: np.ndarray,
    chain_ids: np.ndarray,
    is_atomized: np.ndarray,
    kinds: np.ndarray,
) -> dict[str, dict[str, list[str]]]:
    """Return the ``struct_conn`` rows of the design: every bond between two of its residues that is not implied.

    Upstream writes no such category of its own. Its design carries the bonds of its input, and biotite prints a
    link between two residues that the chemistry of a component does not already state. Two of those arise here:

    * a bond the input states between residues, such as the three ligands of one input bonded to one another. It is
      carried where both of its residues are still residues of the design under the names it names, so a link that
      restates a peptide bond to a placeholder is dropped, as the placeholder is designed away.
    * the backbone bond at a residue outside the standard twenty and the standard nucleotides, such as a methylated
      lysine. The link along a chain of standard residues is implied by their chemistry and is not written; the one
      at a modified residue is not, so biotite prints it as a covalent bond.
    """
    links = next(
        (
            columns
            for name, columns in structure.categories.items()
            if name.removeprefix("_").removesuffix(".") == _STRUCT_CONN
        ),
        None,
    )
    if links is None or not all(column in links for pair in _LINK_PARTNERS for column in pair):
        return {}
    ligands = {
        (str(name), str(number))
        for name, number, atomized in zip(
            res_names.tolist(), res_ids.astype(str).tolist(), is_atomized.tolist(), strict=True
        )
        if atomized
    }
    residues = {
        (str(name), str(number)) for name, number in zip(res_names.tolist(), res_ids.astype(str).tolist(), strict=True)
    }
    rows = []
    for row in range(len(next(iter(links.values())))):
        partners = [(str(links[comp][row]), str(links[number][row])) for comp, number in _LINK_PARTNERS]
        if all(partner in residues for partner in partners) and any(partner in ligands for partner in partners):
            rows.append(row)
    kept = {column: [values[row] for row in rows] for column, values in links.items()} if rows else {}
    derived = _backbone_links(res_names, res_ids, chain_ids, is_atomized, kinds, list(kept) or _LINK_COLUMNS)
    for column in derived:
        kept.setdefault(column, [])
        kept[column] = kept[column] + derived[column]
    if not kept or not next(iter(kept.values())):
        return {}
    if "id" in kept:
        kept["id"] = [str(number) for number in range(1, len(next(iter(kept.values()))) + 1)]
    return {_STRUCT_CONN: kept}


def _backbone_links(
    res_names: np.ndarray,
    res_ids: np.ndarray,
    chain_ids: np.ndarray,
    is_atomized: np.ndarray,
    kinds: np.ndarray,
    columns: Sequence[str],
) -> dict[str, list[str]]:
    """Return a row per backbone bond at a residue the standard alphabet of its chain does not name."""
    rows: dict[str, list[str]] = {column: [] for column in columns}
    starts = residue_starts(chain_ids, res_ids, np.full(len(res_ids), ""), res_names)
    for first, second in zip(starts[:-1].tolist(), starts[1:].tolist(), strict=True):
        if is_atomized[first] or is_atomized[second] or chain_ids[first] != chain_ids[second]:
            continue
        if int(res_ids[second]) - int(res_ids[first]) != 1:
            continue
        names = (str(res_names[first]), str(res_names[second]))
        if all(name in _STANDARD_MONOMERS for name in names):
            continue  # the chemistry of two standard residues already states the bond between them
        atoms = _NUCLEIC_BACKBONE if str(kinds[first]) in (_NUCLEIC_CHAIN, _DNA_CHAIN) else _PROTEIN_BACKBONE
        row = {
            "id": "0",
            "conn_type_id": "covale",
            "pdbx_value_order": "sing",
            "ptnr1_label_asym_id": str(chain_ids[first]),
            "ptnr2_label_asym_id": str(chain_ids[second]),
            "ptnr1_label_comp_id": names[0],
            "ptnr2_label_comp_id": names[1],
            "ptnr1_label_seq_id": str(res_ids[first]),
            "ptnr2_label_seq_id": str(res_ids[second]),
            "ptnr1_label_atom_id": atoms[0],
            "ptnr2_label_atom_id": atoms[1],
            "pdbx_ptnr1_PDB_ins_code": ".",
            "pdbx_ptnr2_PDB_ins_code": ".",
            "ptnr1_transformation_id": "1",
            "ptnr2_transformation_id": "1",
        }
        for column in rows:
            rows[column].append(row.get(column, "."))
    return rows if any(rows.values()) else {column: [] for column in columns}


def _crystal_cell(structure: AnnotatedStructure) -> dict[str, dict[str, list[str]]]:
    """Return the design's ``_cell`` category, the one category of the input file that reaches the design.

    Upstream carries the crystal cell on the atom array as its box, so its writer prints a ``_cell`` for an input
    that states one. The chemistry of a component the dictionary does not name travels too (:func:`_own_components`).
    Nothing else of the input file does: the other categories the reader keeps, such as ``_struct_conn`` or
    ``_rfd_design``, describe the input rather than the design.
    """
    for name, columns in structure.categories.items():
        if name.removeprefix("_").removesuffix(".") != _CELL:
            continue
        if set(columns) != set(_CELL_COLUMNS):
            raise NotImplementedError(f"a crystal cell states {_CELL_COLUMNS}, the input states {sorted(columns)}")
        values = np.array([float(columns[column][0]) for column in _CELL_COLUMNS])
        text = _cell_round_trip(values[:3], values[3:]).astype(str)
        return {_CELL: {column: [value] for column, value in zip(_CELL_COLUMNS, text.tolist(), strict=True)}}
    return {}


def _residue_sequence(structure: AnnotatedStructure) -> str:
    """Return the one-letter sequence of the design, with ``X`` for a residue outside the twenty.

    A ligand, a nucleotide and a modified amino acid are each one residue of the structure and one ``X`` here, as a
    file spells a residue its chain's alphabet does not name.
    """
    return "".join(ONE_LETTER.get(str(name), "X") for name in structure.res_name[_token_starts(structure)])


def leading_batch_size(mapping: Mapping[str, Any]) -> int:
    """Return the leading dimension of the first non-scalar tensor in ``mapping``, or ``1``."""
    return next(
        (int(value.shape[0]) for value in mapping.values() if torch.is_tensor(value) and value.ndim > 0),
        1,
    )


def expand_batch_features(features: Mapping[str, torch.Tensor], batch_size: int) -> dict[str, torch.Tensor]:
    """Broadcast batch-1 feature tensors along axis 0 to ``batch_size`` rows using zero-copy views."""
    if isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    current = int(features[_PADDING].shape[0])
    if current == batch_size:
        return dict(features)
    if current != 1:
        raise ValueError(f"cannot expand features of batch size {current} to {batch_size} rows")
    return {
        key: (
            value.expand(batch_size, *value.shape[1:])
            if torch.is_tensor(value) and value.ndim > 0 and value.shape[0] == 1
            else value
        )
        for key, value in features.items()
    }


def _restore_row(
    row_atoms: Mapping[str, torch.Tensor],
    features: Mapping[str, torch.Tensor],
    structure: AnnotatedStructure,
    padding: torch.Tensor,
) -> dict[str, Any]:
    restored = restore_structure(row_atoms, features, structure)
    coords_ca = row_atoms["coors"][0, padding, 1].detach().cpu().float().numpy().copy()
    return {
        "structure": restored,
        "input_structure": structure,
        "sequence": _residue_sequence(restored),
        "coords_ca": coords_ca,
    }


_RESTORE_POOL_LOCK = threading.Lock()
_RESTORE_POOL: tuple[int, ThreadPoolExecutor] | None = None


def _shutdown_restore_pool() -> None:
    global _RESTORE_POOL
    with _RESTORE_POOL_LOCK:
        if _RESTORE_POOL is not None:
            _RESTORE_POOL[1].shutdown(wait=False)
            _RESTORE_POOL = None


atexit.register(_shutdown_restore_pool)


def _restore_cpu_pool() -> ThreadPoolExecutor:
    """Return a process-local lazy thread pool for CPU structure restoration."""
    global _RESTORE_POOL
    pid = os.getpid()
    if _RESTORE_POOL is not None and _RESTORE_POOL[0] == pid:
        return _RESTORE_POOL[1]
    with _RESTORE_POOL_LOCK:
        if _RESTORE_POOL is None or _RESTORE_POOL[0] != pid:
            workers = min(8, max(2, os.cpu_count() or 2))
            _RESTORE_POOL = (pid, ThreadPoolExecutor(max_workers=workers, thread_name_prefix="bioir-rfp-restore"))
        return _RESTORE_POOL[1]


class RFProteinaPostProcessor:
    """Decode model tensor state outputs back into :class:`AnnotatedStructure` when requested."""

    restore_row = staticmethod(_restore_row)

    def __init__(self, *, condition_on_sequence: bool = True) -> None:
        self.condition_on_sequence = condition_on_sequence

    def decode_atoms(
        self,
        model: Any,
        features: Mapping[str, torch.Tensor],
        state: Mapping[str, torch.Tensor],
        extras: Mapping[str, Any],
    ) -> dict[str, torch.Tensor]:
        """Run sequence conditioning, model decoding, and atom decoding for a batch of features."""
        seq_logits = extras.get("sequence_logits")
        cond_seq = self.condition_on_sequence and seq_logits is not None
        seen = condition_features_on_sequence(features, seq_logits) if cond_seq else features
        predictions = model.decode_batch(seen, state)
        backbone = state["bb_ca"].detach().cpu() if "bb_ca" in state and torch.is_tensor(state["bb_ca"]) else None
        return decode_to_atoms(
            predictions,
            seen,
            None,
            condition_on_sequence=False,
            backbone=backbone,
        )

    def __call__(
        self,
        model: Any,
        batch: Mapping[str, Any],
        state: Mapping[str, torch.Tensor],
        extras: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        if "features" in batch and isinstance(batch.get("structure"), AnnotatedStructure):
            features = batch["features"]
            structure = batch["structure"]
            batch_size = leading_batch_size(state)
            expanded_features = expand_batch_features(features, batch_size)
            decoded_atoms = self.decode_atoms(model, expanded_features, state, extras)
            padding = decoded_atoms["padding_mask"][0].detach().cpu().bool()
            if batch_size == 1:
                return _restore_row(decoded_atoms, features, structure, padding)
            row_slices = [
                {key: value[row : row + 1] for key, value in decoded_atoms.items()} for row in range(batch_size)
            ]
            if batch_size >= 4:
                rows = list(
                    _restore_cpu_pool().map(lambda sl: _restore_row(sl, features, structure, padding), row_slices)
                )
            else:
                rows = [_restore_row(sl, features, structure, padding) for sl in row_slices]
            return {"_batched_rows": rows}
        return model.decode_batch(batch, state)


PostProcessor = RFProteinaPostProcessor

__all__ = [
    "PostProcessor",
    "RFProteinaPostProcessor",
    "condition_features_on_sequence",
    "decode_to_atoms",
    "expand_batch_features",
    "leading_batch_size",
    "restore_structure",
]
