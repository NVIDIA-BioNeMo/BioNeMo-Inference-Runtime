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
"""Featurize a realized design input into the model batch of the latent-flow design model.

:func:`featurize` ports the upstream data pipeline for the one case this workflow runs: protein chains of residues,
each residue one token. It reads a structure that
:func:`~bionemo_ir.data.parsers.annotated_structure.realize_segments` returned, either the placeholder residues of an
expandable segment (unconditional design) or the atoms of a real structure (partial design), and returns the 78 tensors
of the collated upstream batch with a leading batch dimension of 1. The three text entries of that batch, ``example_id``,
``task`` and ``dataset_name``, name the request and are not features; :func:`batch_identity` builds them.

What the upstream pipeline does, in the order this module does it:

1. Drop hydrogens and the terminal ``OXT`` of each polymer chain of more than one residue.
2. Make each residue a token, except that each atom of a ligand is a token of its own. A placeholder is one atom with
   no coordinate; the pipeline sets its coordinate to zero.
3. Put each atom in its atom37 slot, by residue and atom name, as the residue vocabulary lays the slots out. An
   atomized token holds its one atom in slot 1.
4. Centre the coordinates on a weighted mean, where a residue weighs ``max(heavy, present) / present`` for ``heavy``
   heavy atoms in the vocabulary row without ``OXT`` and ``present`` atoms in the file, an atom of a ligand weighs
   one and a placeholder weighs what an amino acid of the proteome weighs. The mean runs over the atoms whose
   coordinate the input fixes, and over every atom when it fixes none; an atom with no coordinate of its own stays
   out of it either way.
5. Take the residues the index condition leaves unplaced out of the chain and put them back at the end, one piece per
   index group, as in-context conditioning.
6. Build the bond graph: the bonds inside a residue, from the vendored table for a standard residue and from the
   input's own component tables for a ligand, and a peptide bond between consecutive residues or placeholders. Count
   the bonds on each atom by type, and derive the pair features from the graph.
7. Read the stereochemistry of each ligand, which says which way round its centres are.
8. Read the conditions the input states, and fill every other condition feature with its default.

Supported input and what is rejected, each with an error that names the cause:

* One or more chains. Within a chain, residue numbers rise, by one between neighbours and by more across a gap. A
  gap is not a break: the residues it separates are not bonded, and the bond-path features count the residues it
  stands for, as they do for a gap an unindexed motif leaves behind. The all-atom motif inputs are discontiguous
  that way by design. Backbone atoms ``C`` and ``N`` are present on every residue that has a neighbour, and ``CA``
  on every explicit residue; a missing link atom raises. Nothing joins two chains: no bond, no bond path and no shared index group. Each chain is one molecule and carries
  its own ``chain_iid`` and ``molecule_iid``; chains that hold the same sequence of residues share a
  ``molecule_entity_id``, except that a chain whose sequence the input does not fix takes a private one. The tokens
  keep the order the file lists them in, while the entity and the default index group of a chain are numbered over
  the chains in the order their identifiers sort, as upstream numbers them. The atoms of a chain have to be
  contiguous, and a file that interleaves two chains raises.
* Residues are the twenty standard amino acids, the modified amino acids the vocabulary lays out, placeholders
  named ``<M>`` with atom ``UNK``, and ligands, which stand side by side. A ``<M>`` residue that realization did not
  make raises :class:`NotImplementedError`. A chain of one residue is a free amino acid and keeps its terminal
  oxygen; only a chain of more than one loses it, where the oxygen ends a polymer.
* A modified amino acid, such as ``MLY``, is a token like any other residue: it keeps the atom37 layout the
  vocabulary gives it, its own residue class and the token type ``ncaa``, and it is held to what it is whether or
  not the input states a sequence condition. Its bonds come from the input's ``chem_comp_bond`` rows, as a ligand's
  do, since the vendored table states only the twenty.
* A ligand, an ion or a water is every residue the model's vocabulary does not name, and reaches the model
  atomized: one token per atom, of the class ``<A>``, with the atom in atom37 slot 1 and its element, charge and
  coordinate there. Its tokens are held to what they are, whether or not the input states a sequence condition,
  since the model designs a protein sequence and has nothing to put in a ligand's place. The bonds between its atoms
  are the ones its input states in ``chem_comp_bond``; a ligand of several atoms whose bonds the input leaves out
  raises. A bond an atom of a metal takes part in is a coordination bond, whatever the input calls it. A residue the
  vocabulary names but does not lay out as one of the twenty, such as a modified residue, a glycan or a nucleic
  acid, keeps an atom37 layout of its own and raises.
* The stereochemistry of a ligand is a fact about its component, not about the request: the batch states it in
  ``chirality``, ``chiral_frame_atoms``, ``chiral_slot_owner`` and ``tetrahedral_vertices``. The component tables of
  the input state the ideal conformer each centre is read from, and the dictionary snapshot biotite bundles stands
  in for a component the input does not describe. See
  :mod:`~bionemo_ir.models.rfproteina.components.chirality`.
* ``condition_sequence_1_residue`` fixes a residue to the name the structure already carries, or holds ``<M>`` where
  the model designs it. A fixed token carries the one-hot of its residue in the sequence probabilities and exposes the
  elements of its atoms; a designed one carries NaN and no element. A condition naming another residue raises.
* ``condition_coordinate_1_atom``, ``condition_CoordinateGroup_1_atom`` and ``condition_InternalCoordinate_1_atom``
  are read atom by atom into their atom37 slots. An atom that has no slot, such as a placeholder, cannot carry any of
  them, and one set there raises. ``condition_coordinate_1_atom`` fixes an absolute coordinate, which centring moves
  into the frame of the structure and which puts the atom in coordinate group ``0``; a file that states a group must
  agree with it.
* ``condition_index_1_residue`` is ``False`` on a residue whose place in the chain the input does not state. Such a
  residue is an unindexed motif: it leaves the designed chain and comes back at the end as in-context conditioning,
  one piece per ``condition_index-group_1_token`` group, each renumbered past the chain so that no two pieces are
  neighbours. The condition has to be the same on every atom of a residue, and an index group has to be wholly
  indexed or wholly not; a request where no residue is indexed designs nothing and raises. An unindexed residue may
  state only the few atoms of a motif, such as the tip of a side chain, and need not state its reference atom ``CA``;
  an indexed one has to. Taking a piece out closes the gap it leaves, unless the gap lies between two regions the
  input gave and neither can grow, in which case the design keeps it and the bond-path features count the residues it
  stands for.
* ``condition_hotspot_1_atom`` marks the atoms of a target that the design has to touch. It is read atom by atom
  into the atom37 slot of its atom, like a coordinate condition, and an atom with no slot cannot carry one.
* ``condition_cath-label_1_residue`` names the CATH fold of a residue, such as ``2.60.40.10``, with ``x`` at a level
  the request leaves open. The batch holds the class, architecture and topology ids of the code: its place in the
  table of each level that the released weights were trained with. A level that names no code of its table, which
  the null label ``x.x.x.x`` and an unseen code both do, reaches the model as ``-1``.
* ``condition_rasa-binned_1_atom`` bins how exposed to solvent an atom is: unspecified, buried, intermediate or
  exposed. It is read atom by atom into the atom37 slot of its atom, like a hotspot, and a value outside the four
  bins raises.
* ``condition_ChainCentroid_1_chain`` states where the centroid of a chain should end up. It holds one value per
  chain, written on every atom of the chain, and the batch keeps the value of each token's first atom. The centring
  moves the targets into the frame of the structure, by the centre the coordinates moved by where the input fixes a
  coordinate and by the weighted mean of the targets otherwise. The condition is all or nothing: a target on some
  atoms and not others raises. The commit this module follows renamed the column from
  ``condition_ChainCentroid_1_atom``, which the benchmark inputs still state and which the reader accepts.
* The six interaction conditions -- ``condition_hbond_1_atom``, ``condition_pistack_1_atom``,
  ``condition_pication_1_atom``, ``condition_saltbridge_1_atom``, ``condition_hydrophobic_1_atom`` and
  ``condition_metal-coord_1_atom`` -- name the part an atom plays in a contact the design has to make. Each is read
  atom by atom into the atom37 slot of its atom, like a hotspot, and a value outside the ones its condition defines
  raises.
* ``condition_secondary-structure_1_residue`` holds one state per residue -- none, helix, sheet, loop or not a
  protein -- written on every atom of it, and the batch keeps the value of each token's first atom.
* ``condition_basepair_2_residue`` names two residues the design holds to be a base pair, and
  ``condition_na-ss-state_1_residue`` holds each residue to be paired or to be an unpaired loop. A pair reaches
  ``na_ss_pair`` where both its atoms are the first atom of their token, as upstream reads it, and a loop states its
  whole row and column of ``na_ss_pair_mask``: every pair it could have made and does not.
* ``condition_distance_2_atom`` and the two terminus flags reach no feature of this model, as they reach none
  upstream, so they are read and dropped. Another pair annotation, an unlisted ``condition_*`` column, an
  ``atomize`` flag on a residue of the vocabulary or alternate locations raises :class:`NotImplementedError`.
* ``atomize`` flags the atoms of a residue to be read one atom at a time. Upstream ORs it into the decision that
  already atomizes every residue outside the vocabulary, so on a ligand it adds nothing, and this module builds only
  that case. ``is_unindexed_insertion`` marks the atoms of a design that an unindexed motif was placed on, an output
  of upstream's insertion step that no input feature reads, so it is read and dropped.
* A ``struct_conn`` category states the bonds between residues that no component describes. A link whose two atoms
  the input states is built as a bond, which is how a ligand bonds to another ligand or to a chain; a link that
  restates a peptide bond adds nothing, which is what the motif inputs state; a link this module cannot place
  raises. Two chains a bond joins are one molecule, and a coordination bond joins none.
* The bonds of a standard residue come from the Chemical Component Dictionary table this package vendors. A
  ``chem_comp_bond`` category in the file must state the same bonds between the heavy atoms of each standard residue
  it covers, since the upstream parser prefers the file's rows; one that differs raises
  :class:`NotImplementedError`. Only the bonds between atoms the structure carries are compared, because only those
  can enter the graph.
* The pair features read the bond graph. Two tokens are bonded when a bond joins an atom of one to an atom of the
  other; ``token_bond_path_length`` is the shortest hop count between them, with a kept residue gap counting the
  residues it stands for; and ``canonical_polymer_ordering`` orients the backbone links, which the bond maps then
  leave out. Across two index groups every one of them is blank.
* An atom the structure never resolved keeps its NaN coordinate, as upstream's does: the slot stays inside
  ``atom37_mask``, ``coords`` holds the NaN there, ``is_resolved_mask`` is false for the token, and the atom leaves
  the mean the coordinates are centred on. A NaN therefore reaches a consumer that reads ``coords`` by the mask;
  ``is_resolved_mask`` is the signal that says so.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import Final

import numpy as np
import torch
from scipy.sparse.csgraph import csgraph_from_dense, shortest_path

from bionemo_ir._extras import pipeline_extra
from bionemo_ir.data.parsers.annotated_structure import MASKED
from bionemo_ir.data.schemas.amino_acid_components import standard_component

with pipeline_extra():
    from biotite.structure import info as biotite_info
from bionemo_ir.data.schemas.design import AnnotatedStructure
from bionemo_ir.data.schemas.vocabularies import aa_rna_dna_glycan_ncaa
from bionemo_ir.data.schemas.vocabulary import ATOM37_SIZE, residue_vocabulary
from bionemo_ir.models.rfproteina.components import cath_labels, chirality

#: Residue classes of the vocabulary the design model reads, and the number of bond types in ``incident_bond_type_counts``.
_NUM_CLASSES: Final = 147
_NUM_BOND_TYPES: Final = 10

#: Bond types of the dictionary's table, as the integer codes of ``incident_bond_type_counts``.
_SINGLE: Final = 1
_DOUBLE: Final = 2
_BOND_TYPE_OF_ORDER: Final = {
    ("SING", "N"): 1,
    ("DOUB", "N"): 2,
    ("TRIP", "N"): 3,
    ("QUAD", "N"): 4,
    ("SING", "Y"): 5,
    ("DOUB", "Y"): 6,
    ("TRIP", "Y"): 7,
    ("AROM", "Y"): 9,
}

#: Weight of a placeholder residue in the mean the coordinates are centred on. A placeholder stands for a residue
#: whose name the request leaves open, so upstream weighs it by the heavy atoms an amino acid of the proteome has:
#: the UniProt residue frequencies against the heavy-atom count of each of the twenty, terminal atoms left out.
_PLACEHOLDER_WEIGHT: Final = 7.781578157815781

#: How :func:`featurize` centres the coordinates: by the share of its residue each atom stands for (the upstream
#: development branch), or by the plain mean of the atoms (the public release, which the RFD4 NIM runs).
RESIDUE_WEIGHTED: Final = "residue_weighted"
ATOM_MEAN: Final = "atom_mean"
CENTERINGS: Final = (RESIDUE_WEIGHTED, ATOM_MEAN)

#: Elements whose bonds the model reads as coordination rather than as a shared pair of electrons. Upstream retypes
#: every bond an atom of one of them takes part in, so a metal is its own molecule.
_METALS: Final = frozenset(
    "LI NA K RB CS FR BE MG CA SR BA RA SC TI V CR MN FE CO NI CU ZN Y ZR NB MO TC RU RH PD AG CD HF TA W RE OS IR "
    "PT AU HG AL GA IN SN TL PB BI LA CE PR ND PM SM EU GD TB DY HO ER TM YB LU AC TH PA U NP PU AM CM BK CF ES FM "
    "MD NO LR".split()
)
_COORDINATION: Final = 8

#: Bond order the model reads from each bond type: a quadruple and a bond the dictionary calls aromatic without
#: saying which Kekulé form report a single bond, and a coordination bond is a class of its own.
_BOND_ORDER: Final = np.array([1, 1, 2, 3, 1, 1, 2, 3, 4, 1], dtype=np.int16)

#: Bond types a pair of tokens reports as aromatic: the three Kekulé forms and the unresolved one.
_AROMATIC_BONDS: Final = (5, 6, 7, 9)

#: Element symbols in order of atomic number, so that the place of a symbol is the atomic number of its atom. A
#: standard residue holds only C, N, O and S; a ligand holds whatever the dictionary says, metals included.
_ELEMENT_SYMBOLS: Final = (
    "H, He, Li, Be, B, C, N, O, F, Ne, Na, Mg, Al, Si, P, S, Cl, Ar, K, Ca, Sc, Ti, V, Cr, Mn, Fe, Co, Ni, Cu, Zn, "
    "Ga, Ge, As, Se, Br, Kr, Rb, Sr, Y, Zr, Nb, Mo, Tc, Ru, Rh, Pd, Ag, Cd, In, Sn, Sb, Te, I, Xe, Cs, Ba, La, Ce, "
    "Pr, Nd, Pm, Sm, Eu, Gd, Tb, Dy, Ho, Er, Tm, Yb, Lu, Hf, Ta, W, Re, Os, Ir, Pt, Au, Hg, Tl, Pb, Bi, Po, At, Rn, "
    "Fr, Ra, Ac, Th, Pa, U, Np, Pu, Am, Cm, Bk, Cf, Es, Fm, Md, No, Lr, Rf, Db, Sg, Bh, Hs, Mt, Ds, Rg, Cn, Nh, Fl, "
    "Mc, Lv, Ts, Og"
).split(", ")

#: Atomic number of each element, by the symbol in upper case, as a file may state it either way.
_ATOMIC_NUMBER: Final = {symbol.upper(): number for number, symbol in enumerate(_ELEMENT_SYMBOLS, start=1)}
_HYDROGEN_LIKE: Final = ("H", "H2", "D", "T")

#: Residue class and token type of an atomized token, one atom of a ligand, and the token type of a protein residue.
_ATOMIZED_CLASS: Final = "<A>"
_PROTEIN_TOKEN: Final = 0
_ATOMIZED_TOKEN: Final = 3
_NCAA_TOKEN: Final = 6

#: Token type of each vocabulary group, the alphabet the model reads a token in.
_TOKEN_TYPES: Final = {"aa": _PROTEIN_TOKEN, "rna": 1, "dna": 2, "atomized": _ATOMIZED_TOKEN, "ncaa": _NCAA_TOKEN}

#: Atom37 slot an atomized token puts its one atom in.
_ATOMIZED_SLOT: Final = 1

#: Per-atom interaction conditions, each with the values it may take, the first being "no condition". The integer ones
#: are upstream's enums: a hydrogen bond is none, donor, acceptor or both; a pi-cation contact none, aromatic, cation
#: or both; a salt bridge none, positive or negative; a metal coordination none, metal or coordinating. Pi-stacking
#: and hydrophobic contact are flags, read as 0 and 1 and cast back by the schema.
_INTERACTIONS: Final[dict[str, tuple[int, ...]]] = {
    "condition_hbond_1_atom": (0, 1, 2, 3),
    "condition_pistack_1_atom": (0, 1),
    "condition_pication_1_atom": (0, 1, 2, 3),
    "condition_saltbridge_1_atom": (0, 1, 2),
    "condition_hydrophobic_1_atom": (0, 1),
    "condition_metal-coord_1_atom": (0, 1, 2),
}
#: Secondary-structure condition, one state per residue: none, helix, sheet, loop and not a protein.
_SECONDARY_STRUCTURE: Final = "condition_secondary-structure_1_residue"
_SECONDARY_STRUCTURE_STATES: Final = (0, 1, 2, 3, 4)
#: Conditions upstream reads from a file but no released model has an input for. The batch carries none of them, so
#: their value reaches nothing, and they are dropped as upstream drops them: the terminus flags, and the pair
#: distance of ``atomworks``, which only its plotting code reads.
_UNUSED_CONDITIONS: Final = ("condition_n-terminus_1_residue", "condition_c-terminus_1_residue")
_UNUSED_PAIR_CONDITIONS: Final = ("condition_distance_2_atom",)
#: Chain-centroid condition. The upstream commit this module follows names the batch key ``..._1_chain``, since the
#: value is one per chain, and keeps ``..._1_atom``, the name of the public tag, as an alias the reader accepts. The
#: benchmark inputs state the column under the old name.
_CENTROID: Final = "condition_ChainCentroid_1_chain"
_CENTROID_ALIAS: Final = "condition_ChainCentroid_1_atom"

#: Columns this module reads rather than requires to hold their default.
#: Column that names the residue each atom came from, as ``chain`` and residue number, before realization renumbered
#: anything. A ``struct_conn`` link names its two residues the same way.
_SRC_COMPONENT: Final = "annotation_src-component_1_residue"

_SEQUENCE: Final = "condition_sequence_1_residue"
_INDEX: Final = "condition_index_1_residue"
_INDEX_GROUP: Final = "condition_index-group_1_token"
_COORDINATE: Final = "condition_coordinate_1_atom"
_COORDINATE_GROUP: Final = "condition_CoordinateGroup_1_atom"
_INTERNAL_COORDINATE: Final = "condition_InternalCoordinate_1_atom"
_HOTSPOT: Final = "condition_hotspot_1_atom"
_CATH: Final = "condition_cath-label_1_residue"
_RASA: Final = "condition_rasa-binned_1_atom"

#: Bins of ``condition_rasa-binned_1_atom``: unspecified, buried, intermediate and exposed.
_RASA_BINS: Final = (0, 1, 2, 3)
_NUCLEIC_ACIDS: Final = frozenset({"A", "C", "G", "U", "N", "DA", "DC", "DG", "DT", "DN"})

#: The two atoms a residue links by, the one it leaves and the one its neighbour enters. A protein residue links by
#: its peptide bond and a nucleic acid by its phosphodiester bond; a placeholder states no atom of its own.
_BACKBONE_LINK: Final = {"protein": ("C", "N"), "nucleic": ("O3'", "P"), "placeholder": ("UNK", "UNK")}

#: The NA secondary structure a residue is held to: unspecified, paired with another residue, or an unpaired loop.
_BASE_PAIR: Final = "condition_basepair_2_residue"
_NA_STATE: Final = "condition_na-ss-state_1_residue"
_NA_STATES: Final = (0, 1, 2)
_NA_LOOP: Final = 2

_READ_CONDITIONS: Final = (
    _SEQUENCE,
    _INDEX,
    _INDEX_GROUP,
    _COORDINATE,
    _COORDINATE_GROUP,
    _INTERNAL_COORDINATE,
    _HOTSPOT,
    _CATH,
    _RASA,
    _CENTROID,
    _CENTROID_ALIAS,
    _SECONDARY_STRUCTURE,
    _NA_STATE,
    *_INTERACTIONS,
    *_UNUSED_CONDITIONS,
)

#: Values of ``condition_CoordinateGroup_1_atom``: no coordinate condition, and an absolute one.
_UNKNOWN_COORDS: Final = -1
_ABSOLUTE_COORDS: Final = 0
_SEQUENCE_PROBABILITY_PREFIX: Final = "condition_sequence-probability-"


#: Tensors of the batch, in the dtype the upstream schema casts them to. The sequence-probability conditions are added
#: below, one per residue of the standard polymer alphabets.
_SPECS: Final[dict[str, torch.dtype]] = {
    "centroid_of_atoms_without_coordinate_conditioning": torch.float32,
    "residue_type": torch.int64,
    "condition_sequence_1_residue": torch.int64,
    "token_type": torch.int32,
    "tok_idx": torch.int16,
    "chain_iid": torch.int16,
    "molecule_iid": torch.int16,
    "molecule_entity_id": torch.int16,
    "supports_local_latent": torch.bool,
    "is_in_context_conditioning": torch.bool,
    "is_resolved_mask": torch.bool,
    "insertion_source_idx": torch.int32,
    "loss_weight": torch.float32,
    "coord_cond_mask": torch.bool,
    "condition_secondary-structure_1_residue": torch.int16,
    "condition_index-group_1_token": torch.int16,
    "na_ss_state": torch.int16,
    "na_ss_state_mask": torch.bool,
    "condition_cath-label_1_residue": torch.int32,
    "condition_ChainCentroid_1_chain": torch.float32,
    "chirality": torch.float32,
    "chiral_frame_atoms": torch.int64,
    "chiral_slot_owner": torch.int64,
    "tetrahedral_vertices": torch.int64,
    "coords": torch.float32,
    "element": torch.int16,
    "ground_truth_element": torch.int16,
    "charge": torch.int16,
    "incident_bond_type_counts": torch.int16,
    "atom37_mask": torch.bool,
    "condition_coordinate_1_atom": torch.float32,
    "condition_InternalCoordinate_1_atom": torch.float32,
    "condition_index_1_residue": torch.bool,
    "condition_CoordinateGroup_1_atom": torch.int16,
    "condition_hotspot_1_atom": torch.bool,
    "condition_rasa-binned_1_atom": torch.int16,
    "condition_hbond_1_atom": torch.int16,
    "condition_pistack_1_atom": torch.bool,
    "condition_pication_1_atom": torch.int16,
    "condition_saltbridge_1_atom": torch.int16,
    "condition_hydrophobic_1_atom": torch.bool,
    "condition_metal-coord_1_atom": torch.int16,
    "bond_mask": torch.bool,
    "bond_order": torch.int16,
    "is_aromatic": torch.bool,
    "na_ss_pair": torch.int16,
    "na_ss_pair_mask": torch.bool,
    "token_bond_path_length": torch.int16,
    "canonical_polymer_ordering": torch.int8,
}


@dataclass(frozen=True)
class _Vocabulary:
    """The residue vocabulary of the design model, with the lookups the featurizer needs."""

    names: tuple[str, ...]
    index: dict[str, int]
    slots: dict[tuple[str, str], int]
    heavy_atoms: dict[str, int]
    group: dict[str, str]  #: the vocabulary group each residue belongs to: ``aa``, ``ncaa``, ``rna`` and the rest
    standard: frozenset[str]
    sequence_probability: tuple[str, ...]

    @property
    def atomized(self) -> int:
        """Class of an atomized token, the one class that stands for a single atom rather than a residue."""
        return self.index[_ATOMIZED_CLASS]


@cache
def _vocabulary() -> _Vocabulary:
    """Read the 147-class vocabulary: residue names from its table, atom slots from its schema."""
    vocabulary = residue_vocabulary(_NUM_CLASSES)
    if vocabulary is None:
        raise ValueError(f"this build ships no {_NUM_CLASSES}-class residue vocabulary")
    names = tuple(row.split()[1] for row in aa_rna_dna_glycan_ncaa.RESIDUES)
    if len(names) != vocabulary.num_residue_types:
        raise ValueError("the vocabulary table and schema disagree on the number of residue classes")
    slots: dict[tuple[str, str], int] = {}
    heavy: dict[str, int] = {}
    group_of: dict[str, str] = {}
    standard = []
    for name, group, atoms in zip(names, vocabulary.groups, vocabulary.atom_slots, strict=True):
        heavy[name] = sum(atom not in ("-", "OXT", "OP3") for atom in atoms)
        group_of[name] = group
        if group == "aa" and name != "UNK":
            standard.append(name)
        slots.update({(name, atom): slot for slot, atom in enumerate(atoms) if atom != "-"})
    polymer = {name for name, group in zip(names, vocabulary.groups, strict=True) if group in ("aa", "rna", "dna")}
    polymer -= {"UNK", "N", "DN"}
    return _Vocabulary(
        names=names,
        index={name: position for position, name in enumerate(names)},
        slots=slots,
        heavy_atoms=heavy,
        group=group_of,
        standard=frozenset(standard),
        sequence_probability=tuple(name for name in names if name in polymer),
    )


@cache
def _sequence_probability_keys() -> dict[str, str]:
    """Map each canonical polymer residue name to its sequence-probability annotation column."""
    return {name: f"{_SEQUENCE_PROBABILITY_PREFIX}{name}_1_residue" for name in _vocabulary().sequence_probability}


@cache
def _batch_keys() -> dict[str, torch.dtype]:
    """Every tensor of the batch with its dtype: the fixed specs and one probability per standard polymer residue."""
    keys = dict(_SPECS)
    keys.update(dict.fromkeys(_sequence_probability_keys().values(), torch.float32))
    keys["padding_mask"] = torch.bool
    return keys


@cache
def _residue_bonds(res_name: str) -> dict[tuple[str, str], int]:
    """Return the dictionary's bonds inside one residue as ``{(atom, atom): bond type}``."""
    return {
        (bond.atom_1, bond.atom_2): _BOND_TYPE_OF_ORDER[(bond.order, "Y" if bond.aromatic else "N")]
        for bond in standard_component(res_name).bonds
    }


@dataclass(frozen=True)
class _Chain:
    """The atoms of the request, after hydrogens and the terminal oxygens are dropped, grouped into tokens.

    ``chain`` numbers the chains from zero in the order the file lists them, so a feature a chain owns, such as
    ``chain_iid``, reads it rather than assuming there is one.
    """

    origin: str
    names: tuple[str, ...]  #: the identifier of each chain, by chain number
    index: np.ndarray
    res_name: np.ndarray
    atom_name: np.ndarray
    coord: np.ndarray
    occupancy: np.ndarray
    charge: np.ndarray
    is_stub: np.ndarray
    is_atomized: np.ndarray  #: per atom, whether its residue is a ligand, whose every atom is a token of its own
    res_id: np.ndarray
    chain: np.ndarray
    is_expandable: np.ndarray
    starts: np.ndarray
    token: np.ndarray

    @property
    def residue_starts(self) -> np.ndarray:
        """First atom of each residue. A ligand is one residue and many tokens, so this is coarser than ``starts``."""
        changed = (
            (self.res_id[1:] != self.res_id[:-1])
            | (self.chain[1:] != self.chain[:-1])
            | (self.res_name[1:] != self.res_name[:-1])
        )
        return np.flatnonzero(np.concatenate([[True], changed]))

    @property
    def n_tokens(self) -> int:
        return len(self.starts)

    @property
    def n_chains(self) -> int:
        return int(self.chain.max()) + 1

    @property
    def rank(self) -> np.ndarray:
        """Per chain number, the place its identifier takes among the sorted identifiers.

        Upstream numbers a chain's molecule, and with it the index group and the entity the chain falls into, over the
        sorted identifiers, while it leaves the tokens in the order the file lists them. The two differ whenever a
        file lists its chains out of order, so the features that number a chain read this rather than the file order.
        """
        return np.argsort(np.argsort(np.array(self.names)))

    @property
    def stops(self) -> np.ndarray:
        return np.append(self.starts[1:], len(self.token))

    @property
    def counts(self) -> np.ndarray:
        return self.stops - self.starts

    def reordered(self, order: np.ndarray) -> _Chain:
        """Return this chain with its tokens in the given order, keeping the atoms of each token together."""
        atoms = np.concatenate(
            [np.arange(start, stop) for start, stop in zip(self.starts[order], self.stops[order], strict=True)]
        )
        counts = self.counts[order]
        return _Chain(
            origin=self.origin,
            names=self.names,
            index=self.index[atoms],
            res_name=self.res_name[atoms],
            atom_name=self.atom_name[atoms],
            coord=self.coord[atoms],
            occupancy=self.occupancy[atoms],
            charge=self.charge[atoms],
            is_stub=self.is_stub[atoms],
            is_atomized=self.is_atomized[atoms],
            res_id=self.res_id[atoms],
            chain=self.chain[atoms],
            is_expandable=self.is_expandable[atoms],
            starts=np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64),
            token=np.repeat(np.arange(len(order)), counts),
        )


@dataclass(frozen=True)
class _Layout:
    """How the tokens of a request reach the model, once an unindexed motif has left the designed chain.

    An unindexed motif states a shape without saying where in the chain it goes. Upstream takes those residues out of
    the chain the model designs and puts them back at the end as in-context conditioning: one piece per index group,
    renumbered past the chain so that no piece touches another. The rest of the batch reads this layout.
    """

    chain: _Chain  #: the atoms, tokens reordered into the designed chain followed by the in-context pieces
    is_in_context: np.ndarray  #: per token, whether it is conditioning rather than a token the model designs
    is_atomized: np.ndarray  #: per token, whether it is one atom of a ligand rather than a whole residue
    index_group: np.ndarray  #: per token, the index group of the batch, the in-context ones renumbered past the chain
    position: np.ndarray  #: per token, the residue number the bond-path features count from
    edges: np.ndarray  #: ``[bonds, 2]`` of ``(upstream token, downstream token)`` for the links between residues
    gaps: np.ndarray  #: ``[gaps, 2]`` of adjacent tokens a kept residue gap separates, which a bond path still joins


def batch_identity(example_id: str) -> dict[str, list[str]]:
    """Return the three text entries of the upstream batch, which name the request and are not features.

    Args:
        example_id: Name of the request; the upstream run uses the stem of the input file.

    Returns:
        ``example_id`` and ``task``, both ``[example_id]``, and ``dataset_name``, ``["unknown"]``.
    """
    return {"example_id": [example_id], "task": [example_id], "dataset_name": ["unknown"]}


def upstream_instance_permutations(
    stream: np.random.RandomState, n_chains: int, n_molecules: int
) -> tuple[np.ndarray, np.ndarray]:
    """Draw the permutations of the chains and of the molecules that upstream draws for a structure.

    Upstream seeds the legacy NumPy stream with the request seed. For the first structure of a run it draws from it,
    in this order, one integer that seeds the realization of the expandable segments (only when there is a segment),
    one that seeds the chirality feature, a random permutation of the chains and one of the molecules. Those
    permutations are the ``chain_iid`` and ``molecule_iid`` of the structure. They are not cosmetic: the model draws
    its per-molecule noise offsets in the order of ``molecule_iid``, so two runs that number the molecules differently
    start the same chain from different noise.

    Args:
        stream: The stream, positioned after the realization of the segments.
        n_chains: Chains of the structure.
        n_molecules: Molecules of the structure.

    Returns:
        The permutation of the chains and the permutation of the molecules, each indexed by sorted identifier.
    """
    stream.randint(0, 2**32)  # seeds the chirality feature
    return stream.permutation(n_chains), stream.permutation(n_molecules)


def featurize(
    structure: AnnotatedStructure,
    *,
    path_length_cutoff: int | None = 64,
    stream: np.random.RandomState | None = None,
    centering: str = RESIDUE_WEIGHTED,
) -> dict[str, torch.Tensor]:
    """Build the model batch of a realized structure, with a leading batch dimension of 1.

    The module docstring lists what is supported and what raises. The result holds the 78 tensors the upstream collate
    produces, in the dtype of its schema, and equals the upstream batch for the same input.

    Args:
        structure: A realized structure: explicit protein residues, or the placeholders of
            :func:`~bionemo_ir.data.parsers.annotated_structure.realize_segments`.
        path_length_cutoff: Largest bond-graph distance that ``token_bond_path_length`` reports exactly; a farther
            connected pair reports ``path_length_cutoff + 1``. ``None`` reports every distance. The model bundle fixes
            it, and the released bundle trained with 64.
        stream: The legacy NumPy stream as upstream leaves it after it realizes the segments. Given, ``chain_iid`` and
            ``molecule_iid`` are the permutations upstream draws from it (:func:`upstream_instance_permutations`),
            which is what the model's per-molecule noise follows. Without it they number the chains and molecules in
            the order the file lists them, which defines the same partitions.
        centering: How the coordinates are centred (:data:`CENTERINGS`): ``"residue_weighted"`` weighs an atom by the
            share of its residue it stands for, as the upstream development branch does; ``"atom_mean"`` is the plain
            mean of the atoms, as the public release the RFD4 NIM runs does.

    Returns:
        Tensors of shape ``[1, tokens, ...]`` by name.

    Raises:
        ValueError: The structure is not realized, or breaks a rule the model needs, such as a chain break.
        NotImplementedError: The structure uses something outside the supported case.
    """
    batch, _ = featurize_with_center(
        structure, path_length_cutoff=path_length_cutoff, stream=stream, centering=centering
    )
    return batch


def featurize_with_center(
    structure: AnnotatedStructure,
    *,
    path_length_cutoff: int | None,
    stream: np.random.RandomState | None,
    centering: str,
) -> tuple[dict[str, torch.Tensor], np.ndarray]:
    """Return the model tensors and their origin so restoration can retain full-precision input annotations."""
    if centering not in CENTERINGS:
        raise ValueError(f"centering must be one of {CENTERINGS}, got {centering!r}")
    _check_conditions(structure)
    _check_bond_table(structure)
    layout = _layout(structure, _clean_chain(structure))
    chain = layout.chain
    vocabulary = _vocabulary()
    n = chain.n_tokens
    first = chain.starts
    slot = _atom37_slots(chain, layout.is_in_context)
    has_slot = slot >= 0
    token_of = chain.token[has_slot]
    slot_of = slot[has_slot]

    bonds = _bonds(structure, layout)

    conditioned_coord = _conditioned_coordinate(structure, chain)
    is_coordinate_conditioned = np.isfinite(conditioned_coord).all(axis=-1)
    center = _center(chain, vocabulary, is_coordinate_conditioned, centering)
    centered = chain.coord - center
    resolved = (chain.occupancy > 0) & np.isfinite(chain.coord).all(axis=-1)
    atomic_number = _atomic_numbers(structure, chain)

    arrays: dict[str, np.ndarray] = {}

    def atom37(
        name: str, per_atom: np.ndarray | None, pad: float | bool | int, dtype: type, trailing: tuple[int, ...] = ()
    ) -> None:
        out = np.full((n, ATOM37_SIZE, *trailing), pad, dtype=dtype)
        if per_atom is not None:
            out[token_of, slot_of] = per_atom[has_slot]
        arrays[name] = out

    def constant(name: str, shape: tuple[int, ...], value: float | bool | int, dtype: type) -> None:
        arrays[name] = np.full(shape, value, dtype=dtype)

    # Token-level features.
    free = centered[~is_coordinate_conditioned]
    arrays["centroid_of_atoms_without_coordinate_conditioning"] = (
        np.nanmean(free, axis=0) if len(free) else np.full(3, np.nan)
    )
    # Every atom of a ligand is a token of the one class that stands for an atom rather than a residue.
    atomized = layout.is_atomized
    modified = np.array([vocabulary.group.get(name) == "ncaa" for name in chain.res_name[first]], dtype=bool)
    arrays["residue_type"] = np.where(
        atomized,
        vocabulary.atomized,
        np.array([vocabulary.index.get(name, vocabulary.atomized) for name in chain.res_name[first]], dtype=np.int64),
    )
    # A ligand is held to what it is whether or not the input says so, since the model designs a protein sequence and
    # has nothing to put in a ligand's place. Upstream fixes every token outside the amino-acid and RNA alphabets.
    fixed = _fixed_sequence(structure, chain) | atomized | modified
    arrays["condition_sequence_1_residue"] = np.where(fixed, arrays["residue_type"], vocabulary.index[MASKED])
    arrays["token_type"] = _token_types(chain, vocabulary, atomized, modified)
    arrays["tok_idx"] = np.arange(n, dtype=np.int64)
    # Upstream draws a random permutation of the chains and of the molecules. Without a seed only the partitions these
    # ids induce are defined, and the ids number the chains in the order the file lists them.
    token_chain = chain.chain[first].astype(np.int64)
    molecule = _molecules(chain, bonds)
    arrays["chain_iid"] = token_chain
    arrays["molecule_iid"] = molecule[token_chain]
    if stream is not None:
        molecule_rank = _molecule_rank(chain, molecule)
        chain_draw, molecule_draw = upstream_instance_permutations(stream, chain.n_chains, len(set(molecule.tolist())))
        arrays["chain_iid"] = chain_draw[chain.rank][token_chain]
        arrays["molecule_iid"] = molecule_draw[molecule_rank[token_chain]]
    arrays["molecule_entity_id"] = _entities(chain, fixed, molecule)
    arrays["supports_local_latent"] = ~layout.is_in_context & ~atomized
    arrays["is_in_context_conditioning"] = layout.is_in_context.copy()
    arrays["is_resolved_mask"] = np.logical_and.reduceat(resolved, first)
    constant("insertion_source_idx", (n,), -1, np.int32)
    constant("loss_weight", (n,), 1.0, np.float32)
    arrays["coord_cond_mask"] = is_coordinate_conditioned[first]
    arrays[_SECONDARY_STRUCTURE] = _secondary_structure(structure, chain)
    arrays["condition_index-group_1_token"] = layout.index_group
    state = _enumerated_per_token(structure, chain, _NA_STATE, _NA_STATES)
    arrays["na_ss_state"] = state.astype(np.int16)
    arrays["na_ss_state_mask"] = state != 0
    arrays[_CATH] = _cath_labels(structure, chain)
    arrays[_CENTROID] = _chain_centroids(structure, chain, vocabulary, center, is_coordinate_conditioned, centering)
    arrays.update(_stereochemistry(structure, chain, bonds))

    # Atom37 features.
    atom37("coords", centered, 0.0, np.float64, (3,))
    # Only a token whose sequence the input fixes exposes the elements of its atoms; the others stay unknown.
    atom37("element", np.where(fixed[chain.token], atomic_number, -1), -1, np.int16)
    atom37("ground_truth_element", atomic_number, 0, np.int16)
    atom37("charge", chain.charge, 0, np.int16)
    arrays["incident_bond_type_counts"] = _incident_bond_types(chain, bonds, slot)
    arrays["atom37_mask"] = np.zeros((n, ATOM37_SIZE), dtype=bool)
    arrays["atom37_mask"][token_of, slot_of] = True
    atom37(
        _COORDINATE,
        np.where(is_coordinate_conditioned[:, None], conditioned_coord - center, np.nan),
        np.nan,
        np.float32,
        (3,),
    )
    internal = _column(structure, chain, _INTERNAL_COORDINATE, np.nan, (3,))
    groups = _coordinate_groups(structure, chain, is_coordinate_conditioned)
    hotspot = _column(structure, chain, _HOTSPOT, False).astype(bool)
    rasa = _enumerated(structure, chain, _RASA, _RASA_BINS)
    interactions = {name: _enumerated(structure, chain, name, values) for name, values in _INTERACTIONS.items()}
    _check_slotted(
        chain,
        has_slot,
        {
            _INDEX: layout.is_in_context[chain.token],
            _COORDINATE: is_coordinate_conditioned,
            _INTERNAL_COORDINATE: ~np.isnan(internal).all(-1),
            _COORDINATE_GROUP: groups >= 0,
            _HOTSPOT: hotspot,
            _RASA: rasa != 0,
            **{name: value != 0 for name, value in interactions.items()},
        },
    )
    atom37(_INTERNAL_COORDINATE, internal, np.nan, np.float32, (3,))
    atom37(_INDEX, ~_index_condition(structure, chain), True, bool)
    atom37(_COORDINATE_GROUP, groups, -1, np.int16)
    atom37(_HOTSPOT, hotspot, False, bool)
    atom37(_RASA, rasa, 0, np.int16)
    for name, value in interactions.items():
        atom37(name, value, 0, np.int16)

    # Pair features.
    arrays.update(_pair_features(layout, bonds, path_length_cutoff))
    arrays.update(_base_pairs(structure, chain, state))

    # Sequence probabilities: canonical one-hot where fixed (validating agreement with any input column),
    # and input float32 probabilities (or NaN) where unconditioned.
    arrays.update(_sequence_probabilities(structure, chain, vocabulary, arrays["residue_type"], fixed))
    constant("padding_mask", (n,), True, bool)

    return _to_batch(arrays), center


def _to_batch(arrays: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    """Cast each array to the dtype of its key, add the batch dimension, and check the key set."""
    keys = _batch_keys()
    if arrays.keys() != keys.keys():
        raise ValueError(f"featurize built {sorted(arrays.keys() ^ keys.keys())} differently from the schema")
    return {name: torch.from_numpy(np.ascontiguousarray(arrays[name])).to(dtype)[None] for name, dtype in keys.items()}


def _check_conditions(structure: AnnotatedStructure) -> None:
    """Raise unless every condition of the structure is supported."""
    source = structure.source
    for category in structure.categories:
        if category.startswith(("condition_", "annotation_")) and category not in _UNUSED_PAIR_CONDITIONS + (
            _BASE_PAIR,
        ):
            raise NotImplementedError(f"{source}: the pair annotation {category!r} is not supported")
    _check_struct_conn(structure)
    known_seq_prob = frozenset(_sequence_probability_keys().values())
    for name, value in structure.annotations.items():
        if name.startswith(_SEQUENCE_PROBABILITY_PREFIX):
            if name not in known_seq_prob:
                raise NotImplementedError(f"{source}: the condition column {name!r} is not supported")
            if value.dtype.kind != "f":
                raise ValueError(f"{source}: {name} must hold float values, got {value.dtype}")
        elif name in _READ_CONDITIONS:
            continue
        elif name.startswith("condition_"):
            raise NotImplementedError(f"{source}: the condition column {name!r} is not supported")
    for name in ("atomize", "is_unindexed_insertion"):
        column = structure.annotations.get(name)
        flawed = column is not None and (
            column.ndim != 1 or column.dtype.kind not in "biu" or not np.isin(column, (0, 1)).all()
        )
        if flawed:
            raise ValueError(f"{source}: {name} must be one flag per atom, 0 or 1 or a boolean")
    altloc = structure.annotations.get("label_alt_id")
    if altloc is not None and not np.isin(altloc, (".", "?", "")).all():
        raise NotImplementedError(f"{source}: alternate locations are not supported")


def _check_struct_conn(structure: AnnotatedStructure) -> None:
    """Raise unless every ``struct_conn`` link is one this module can place in the bond graph.

    A link either restates a bond the structure already has or adds one. The motif inputs list one ``covale`` row per
    backbone link, because a segment's single atom carries no chemistry the parser could link it by, and
    :func:`_bonds` builds exactly those from the residue order. A link whose two atoms the input states is built as a
    bond; anything else would leave the graph saying something the file does not, so it raises.
    """
    for link in _links(structure):
        if link.kind != "covale":
            raise NotImplementedError(
                f"{structure.source}: struct_conn states a {link.kind} link {link}; only a covalent one is supported"
            )
        if link.ends is None and not link.restates_a_backbone_bond:
            raise NotImplementedError(
                f"{structure.source}: struct_conn links {link}, whose two atoms this input does not both state"
            )


@dataclass(frozen=True)
class _Link:
    """One ``struct_conn`` row: what it joins, and where its two atoms sit when the input states both."""

    kind: str
    ends: tuple[int, int] | None  #: the two atoms of the unrealized structure, or ``None``
    labels: tuple[str, str]  #: the residue each end names, as the source labels name it
    atoms: tuple[str, str]

    def __str__(self) -> str:
        return f"{self.labels[0]}:{self.atoms[0]}-{self.labels[1]}:{self.atoms[1]}"

    @property
    def restates_a_backbone_bond(self) -> bool:
        """Whether the link is the bond between two neighbouring residues, which the residue order already builds.

        A realized segment stands for residues the input never named, so a link into one of them cannot be placed by
        name. The bond is there all the same.
        """
        chains = [label.rstrip("0123456789-") for label in self.labels]
        numbers = [label[len(where) :] for label, where in zip(self.labels, chains, strict=True)]
        if chains[0] != chains[1] or not all(number.lstrip("-").isdigit() for number in numbers):
            return False
        return (
            int(numbers[1]) - int(numbers[0]) == 1 and self.atoms[0] in ("C", "UNK") and self.atoms[1] in ("N", "UNK")
        )


def _links(structure: AnnotatedStructure) -> list[_Link]:
    """Return every ``struct_conn`` row, with the atoms it joins where the input states both.

    A residue is named as the source labels name it, its chain and its residue number, so that realizing a segment,
    which renumbers the residues after it, does not move a link.
    """
    table = structure.categories.get("struct_conn")
    if table is None:
        return []
    columns = ("conn_type_id", "ptnr1_label_asym_id", "ptnr2_label_asym_id", "ptnr1_label_seq_id")
    columns += ("ptnr2_label_seq_id", "ptnr1_label_atom_id", "ptnr2_label_atom_id")
    if not set(columns) <= table.keys():
        raise NotImplementedError(f"{structure.source}: struct_conn lacks one of {columns}")
    source = structure.annotations.get(_SRC_COMPONENT)
    links = []
    for kind, chain_1, chain_2, first, second, atom_1, atom_2 in zip(*(table[name] for name in columns), strict=True):
        labels, atoms = (f"{chain_1}{first}", f"{chain_2}{second}"), (atom_1, atom_2)
        ends = None
        if source is not None:
            found = [
                np.flatnonzero((source == label) & (structure.atom_name == atom))
                for label, atom in zip(labels, atoms, strict=True)
            ]
            if all(len(end) == 1 for end in found):
                ends = (int(found[0][0]), int(found[1][0]))
        links.append(_Link(kind=kind, ends=ends, labels=labels, atoms=atoms))
    return links


def _check_bond_table(structure: AnnotatedStructure) -> None:
    """Raise unless the file's own ``chem_comp_bond`` rows, if any, agree with the dictionary for the heavy atoms.

    The upstream parser prefers the rows a file states over the dictionary, and this module always uses the dictionary,
    so a file that redefines a residue's bonds would give different features without a sign.
    """
    table = structure.categories.get("chem_comp_bond")
    if table is None:
        return
    columns = ("comp_id", "atom_id_1", "atom_id_2", "value_order", "pdbx_aromatic_flag")
    if not set(columns) <= table.keys():
        raise NotImplementedError(f"{structure.source}: chem_comp_bond lacks one of {columns}")
    stated: dict[str, dict[frozenset[str], int]] = {}
    for residue, first, second, order, aromatic in zip(*(table[name] for name in columns), strict=True):
        # Register the residue even when every row of it is a hydrogen bond, so a file that states no heavy-atom
        # bond for it is compared against the dictionary rather than silently taking the dictionary's bonds.
        bonds = stated.setdefault(residue, {})
        if not first.startswith("H") and not second.startswith("H"):
            bonds[frozenset((first, second))] = _BOND_TYPE_OF_ORDER.get((order.upper(), aromatic), 0)
    for residue in sorted(set(structure.res_name.tolist()) & stated.keys() & _vocabulary().standard):
        # Only the bonds between atoms the structure carries can enter the graph, so only those are compared. A chain
        # states no OXT but its last residue, and the dictionary's C-OXT bond is no disagreement where there is no OXT.
        present = set(structure.atom_name[structure.res_name == residue].tolist())
        dictionary = {
            frozenset(pair): kind
            for pair, kind in _residue_bonds(residue).items()
            if not pair[0].startswith("H") and not pair[1].startswith("H") and present.issuperset(pair)
        }
        if {pair: kind for pair, kind in stated[residue].items() if present.issuperset(pair)} != dictionary:
            raise NotImplementedError(
                f"{structure.source}: chem_comp_bond redefines the bonds of {residue}; a topology that differs from "
                "the dictionary is not supported"
            )


def _chain_numbers(structure: AnnotatedStructure) -> tuple[np.ndarray, list[str]]:
    """Return the chain of each atom as an index from zero, and the identifier of each chain, in file order.

    The tokens reach the model in file order, which is what upstream does, so the chains keep the order the file
    lists them in. Their atoms have to come one after another: a file that interleaves two chains would make the
    atoms of one residue of one chain no longer adjacent, which the rest of this module reads them as.
    """
    chain_id = structure.chain_id
    starts = np.concatenate([[True], chain_id[1:] != chain_id[:-1]])
    listed = chain_id[starts].tolist()
    if len(set(listed)) != len(listed):
        raise NotImplementedError(f"{structure.source}: the atoms of chain {listed} are not contiguous")
    return np.cumsum(starts) - 1, listed


def _clean_chain(structure: AnnotatedStructure) -> _Chain:
    """Check the residues, drop hydrogens and the terminal oxygens, and group the atoms into tokens."""
    source = structure.source
    vocabulary = _vocabulary()
    if structure.n_atoms == 0:
        raise ValueError(f"{source}: the structure has no atoms")
    chain_number, chain_names = _chain_numbers(structure)
    segment = structure.annotations.get("annotation_expsegmin_1_residue")
    is_segment = np.zeros(structure.n_atoms, dtype=bool) if segment is None else segment != -1
    stub = structure.res_name == MASKED
    if (is_segment & ~stub).any():
        raise ValueError(f"{source}: an expandable segment is not realized; call realize_segments first")
    if (stub & ~is_segment).any() or (stub & (structure.atom_name != "UNK")).any():
        raise ValueError(f"{source}: a <M> residue must be a placeholder atom named UNK of a realized segment")
    for name in sorted(set(structure.res_name.tolist()) - {MASKED} - vocabulary.standard):
        if name in _NUCLEIC_ACIDS:
            continue
        if vocabulary.group.get(name) == "ncaa":
            continue  # a modified amino acid keeps an atom37 layout of its own, which the vocabulary lays out
        if name in vocabulary.index:
            raise NotImplementedError(
                f"{source}: residue {name!r} is a class of the vocabulary that is not one of the 20 standard amino "
                "acids or the modified ones; a glycan or an unknown residue is not supported"
            )
    # Every residue the vocabulary does not name is a ligand, an ion or a water, which the model reads one atom at a
    # time: each of its atoms is a token of its own, of the class <A>, holding that atom in atom37 slot 1. Upstream ORs
    # the input's ``atomize`` flag into the same decision, so the flag adds nothing for such a residue and decides
    # only for one the vocabulary names, which this module does not build one atom at a time.
    atomized = ~np.isin(structure.res_name, vocabulary.names)
    asked = _atomize_flag(structure) & ~atomized
    if asked.any():
        raise NotImplementedError(
            f"{source}: atomize on {sorted(set(structure.res_name[asked].tolist()))[:5]}, residues of the vocabulary, "
            "is not supported: the bonds, path lengths and stereochemistry of an atomized standard residue differ from "
            "the ones of a residue token, and only a ligand is built atom by atom"
        )

    keep = ~np.isin(structure.element, _HYDROGEN_LIKE)
    res_ids = structure.res_id
    within_chain = chain_number[1:] == chain_number[:-1]
    residue_start = np.concatenate([[True], (res_ids[1:] != res_ids[:-1]) | ~within_chain])
    if (np.diff(res_ids)[within_chain] < 0).any():
        raise ValueError(f"{source}: residue numbers must not decrease")
    # Only a polymer chain of more than one residue loses its terminal oxygen; a lone residue keeps it, which is
    # unsupported. A ligand is not a polymer and keeps every atom the file gives it.
    residues_per_chain = np.bincount(chain_number[residue_start], minlength=chain_number[-1] + 1)
    keep &= ~((structure.atom_name == "OXT") & (residues_per_chain[chain_number] > 1) & ~atomized)
    source_index = np.flatnonzero(keep)
    if len(source_index) == 0:
        raise ValueError(f"{source}: no atoms remain after hydrogens are removed")

    res_id = res_ids[source_index]
    is_atomized = atomized[source_index]
    # Number the chains again over the atoms that are kept, so a chain the filter empties leaves no gap in the numbers.
    kept_chains, atom_chain = np.unique(chain_number[source_index], return_inverse=True)
    chain_names = [chain_names[number] for number in kept_chains.tolist()]
    res_name = structure.res_name[source_index]
    new_residue = np.concatenate([[True], (res_id[1:] != res_id[:-1]) | (atom_chain[1:] != atom_chain[:-1])])
    residue_starts = np.flatnonzero(new_residue)
    if (res_name != np.repeat(res_name[residue_starts], np.diff(np.append(residue_starts, len(res_name))))).any():
        raise ValueError(f"{source}: a residue number carries more than one residue name")
    # A residue is one token, except that each atom of a ligand is a token of its own.
    start = new_residue | is_atomized
    starts = np.flatnonzero(start)
    token = np.cumsum(start) - 1

    coord = structure.coord[source_index].astype(np.float32)
    stub = stub[source_index]
    atoms_per_token = np.diff(np.append(starts, len(token)))
    if (atoms_per_token[stub[starts]] != 1).any():
        raise ValueError(f"{source}: a placeholder residue must be one atom")
    # The upstream pipeline sets a placeholder's coordinate to zero; a real atom needs one of its own.
    coord[stub] = 0.0
    return _Chain(
        origin=source,
        names=tuple(chain_names),
        index=source_index,
        res_name=res_name,
        atom_name=structure.atom_name[source_index],
        coord=coord,
        occupancy=structure.occupancy[source_index],
        charge=structure.formal_charges()[source_index],
        is_stub=stub,
        is_atomized=is_atomized,
        res_id=res_id,
        chain=atom_chain,
        is_expandable=is_segment[source_index],
        starts=starts,
        token=token,
    )


def _atomic_numbers(structure: AnnotatedStructure, chain: _Chain) -> np.ndarray:
    """Return the atomic number of each kept atom, 0 for a placeholder; reject a symbol that names no element."""
    out = np.zeros(len(chain.token), dtype=np.int64)
    for position, symbol in enumerate(structure.element[chain.index].tolist()):
        if chain.is_stub[position]:
            continue
        number = _ATOMIC_NUMBER.get(symbol.upper())
        if number is None:
            raise ValueError(f"{structure.source}: element {symbol!r} names no element of the periodic table")
        out[position] = number
    return out


def _atom37_slots(chain: _Chain, unindexed: np.ndarray) -> np.ndarray:
    """Return the atom37 slot of each atom, ``-1`` for a placeholder; raise for an atom the residue does not have.

    An atomized token holds its one atom in slot 1, the slot a residue token keeps for its reference atom, whatever
    the atom is called. An indexed residue has to state that atom, ``CA`` for a protein. An unindexed one need not,
    since it stands for the few atoms of a motif, such as the side chain tip of a catalytic residue, and upstream
    asks for the reference atom of the indexed residues only.

    Args:
        chain: The cleaned chain.
        unindexed: ``[tokens]`` flags for tokens outside the numbered chain.
    """
    slots = _vocabulary().slots
    out = np.full(len(chain.token), -1, dtype=np.int64)
    missing = []
    for position, (residue, atom) in enumerate(zip(chain.res_name.tolist(), chain.atom_name.tolist(), strict=True)):
        if chain.is_stub[position]:
            continue
        if chain.is_atomized[position]:
            out[position] = _ATOMIZED_SLOT
            continue
        found = slots.get((residue, atom))
        if found is None:
            missing.append(f"{residue}:{atom}")
        else:
            out[position] = found
    if missing:
        raise ValueError(f"{chain.origin}: atoms cannot be represented in atom37: {', '.join(missing[:5])}")
    keyed = np.flatnonzero(out >= 0)
    pairs = chain.token[keyed] * ATOM37_SIZE + out[keyed]
    if len(set(pairs.tolist())) != len(pairs):
        raise ValueError(f"{chain.origin}: a residue has two atoms with the same name")
    explicit = ~chain.is_stub[chain.starts] & ~chain.is_atomized[chain.starts] & ~unindexed
    if (np.logical_or.reduceat(out == 1, chain.starts)[explicit] == 0).any():
        raise ValueError(f"{chain.origin}: a residue lacks its reference atom CA")
    return out


def _bonds(structure: AnnotatedStructure, layout: _Layout) -> np.ndarray:
    """Return ``[bonds, 3]`` rows of ``atom, atom, bond type``: the bonds inside each residue and the links with both endpoints.

    A standard residue takes its bonds from the dictionary table this package vendors. A ligand takes them from the
    ``chem_comp_bond`` rows its input states, which is the only statement of its chemistry the file makes and which
    the upstream parser prefers too.
    """
    chain = layout.chain
    rows: list[tuple[int, int, int]] = []
    names = chain.atom_name.tolist()
    residues = chain.residue_starts
    where: list[dict[str, int]] = []
    for start, stop in zip(residues.tolist(), np.append(residues[1:], len(names)).tolist(), strict=True):
        atoms = {names[position]: position for position in range(start, stop)}
        where.append(atoms)
        if chain.is_stub[start]:  # a placeholder is one atom and has no bond inside it
            continue
        residue = chain.res_name[start].item()
        if residue in _vocabulary().standard:
            inside = _residue_bonds(residue)
        else:
            inside = _component_bonds(structure, residue, stop - start)
        for (first, second), kind in inside.items():
            if first in atoms and second in atoms:
                rows.append((*sorted((atoms[first], atoms[second])), kind))
    # The links between residues run between tokens, and a token of a polymer residue is the residue; its first atom
    # names the residue the link leaves or enters.
    token_residue = np.searchsorted(residues, chain.starts, side="right") - 1
    leaving = [_BACKBONE_LINK[_polymer_of(chain, start)][0] for start in residues.tolist()]
    entering = [_BACKBONE_LINK[_polymer_of(chain, start)][1] for start in residues.tolist()]
    for upstream, downstream in layout.edges.tolist():
        before, after = int(token_residue[upstream]), int(token_residue[downstream])
        first, second = leaving[before], entering[after]
        if first not in where[before] or second not in where[after]:
            if layout.is_in_context[upstream]:
                # A sparse piece states the residue offset even when it omits the linking atoms.
                continue
            raise ValueError(
                f"{chain.origin}: the chain breaks: a residue lacks the backbone atom {first} or {second} that "
                "links it to its neighbour"
            )
        rows.append((where[before][first], where[after][second], _SINGLE))
    rows += _struct_conn_rows(structure, chain, rows)
    bonds = np.array(rows, dtype=np.int64).reshape(-1, 3)
    # A bond an atom of a metal takes part in is a coordination bond, whatever the component calls it.
    metal = np.isin(np.char.upper(structure.element[chain.index].astype(str)), list(_METALS))
    bonds[metal[bonds[:, 0]] | metal[bonds[:, 1]], 2] = _COORDINATION
    return bonds


def _polymer_of(chain: _Chain, start: int) -> str:
    """Return which backbone a residue links along: ``placeholder``, ``nucleic`` or ``protein``."""
    if chain.is_stub[start]:
        return "placeholder"
    return "nucleic" if chain.res_name[start].item() in _NUCLEIC_ACIDS else "protein"


def _stereochemistry(structure: AnnotatedStructure, chain: _Chain, bonds: np.ndarray) -> dict[str, np.ndarray]:
    """Return the four stereochemistry features of the request, one row per token.

    Only a ligand carries them: a protein residue is one token whose atom37 layout already says where each of its
    atoms sits. Which of a ligand's centres are stereogenic is a fact about its component, which the input states as
    an ideal conformer, and :mod:`~bionemo_ir.models.rfproteina.components.chirality` reads it from there. The
    arrangement of the centre's neighbours in the request then says which way round the centre is.
    """
    first = chain.starts
    names = frozenset(chain.res_name[chain.is_atomized].tolist())
    if not names:
        n = chain.n_tokens
        return {
            "chirality": np.zeros((n, chirality.WIDTH), dtype=np.float32),
            "chiral_frame_atoms": np.full((n, chirality.BLOCKS, 8), -1, dtype=np.int64),
            "chiral_slot_owner": np.full((n, chirality.BLOCKS), -1, dtype=np.int64),
            "tetrahedral_vertices": np.full((n, 4), -1, dtype=np.int64),
        }
    components = _components(structure, names)
    neighbours: dict[int, list[int]] = {}
    for one, other, _ in bonds.tolist():
        neighbours.setdefault(one, []).append(other)
        neighbours.setdefault(other, []).append(one)
    double = {frozenset((one, other)) for one, other, kind in bonds.tolist() if kind == _DOUBLE}

    centers: list[tuple[int, str]] = []
    double_bonds: list[tuple[int, int]] = []
    residues = chain.residue_starts
    for start, stop in zip(residues.tolist(), np.append(residues[1:], len(chain.token)).tolist(), strict=True):
        if not chain.is_atomized[start]:
            continue
        stereo = chirality.stereochemistry(components[chain.res_name[start].item()])
        where = {chain.atom_name[position]: position for position in range(start, stop)}
        centers += [(where[atom], geometry) for atom, geometry in stereo.centers.items() if atom in where]
        double_bonds += [
            (where[one], where[other])
            for one, other in stereo.double_bonds
            if one in where and other in where and frozenset((where[one], where[other])) in double
        ]
    per_atom = chirality.features(
        chain.coord.astype(np.float64), chain.token, chain.is_atomized, neighbours, centers, double_bonds
    )
    return {name: value[first] for name, value in per_atom.items()}


@cache
def _component(
    name: str,
    atoms: tuple[str, ...],
    elements: tuple[str, ...],
    charges: tuple[int, ...],
    ideal: tuple[tuple[float, float, float], ...],
    bonds: tuple[tuple[str, str, int], ...],
) -> chirality.Component:
    """Return one ligand component, with its atoms numbered as its table lists them.

    A bond an atom of a metal takes part in is a coordination bond here as it is in the bond graph, whatever the
    component calls it. RDKit reads a coordination bond as dative and a dative bond holds no stereochemistry, which
    is what keeps the four nitrogens around a metal from reading as the vertices of a centre.
    """
    position = {atom: number for number, atom in enumerate(atoms)}
    numbers = tuple(_ATOMIC_NUMBER[symbol.upper()] for symbol in elements)
    metal = {atom for atom, symbol in zip(atoms, elements, strict=True) if symbol.upper() in _METALS}
    bonds = tuple(
        (first, second, _COORDINATION if first in metal or second in metal else kind) for first, second, kind in bonds
    )
    return chirality.Component(
        name=name,
        atoms=atoms,
        elements=numbers,
        charges=charges,
        ideal=ideal,
        bonds=tuple(
            (position[first], position[second], kind)
            for first, second, kind in bonds
            if first in position and second in position
        ),
    )


def _components(structure: AnnotatedStructure, names: frozenset[str]) -> dict[str, chirality.Component]:
    """Return the chemistry of each named ligand component: its atoms, its bonds and its ideal conformer.

    The input states it where it can, in ``chem_comp_atom``, and that is the only source for a component the
    dictionary does not name. For a component the input leaves out, the dictionary snapshot biotite bundles stands
    in, which is the snapshot the upstream pipeline reads for a component of its own dictionary.
    """
    atom_table = structure.categories.get("chem_comp_atom", {})
    columns = ("comp_id", "atom_id", "type_symbol", "charge")
    coordinates = ("pdbx_model_Cartn_x_ideal", "pdbx_model_Cartn_y_ideal", "pdbx_model_Cartn_z_ideal")
    listed: dict[str, dict[str, list]] = {
        name: {"atoms": [], "elements": [], "charges": [], "ideal": []} for name in names
    }
    if set(columns + coordinates) <= atom_table.keys():
        for component, atom, element, charge, *position in zip(
            *(atom_table[name] for name in columns + coordinates), strict=True
        ):
            if component not in listed:
                continue
            listed[component]["atoms"].append(atom)
            listed[component]["elements"].append(element)
            listed[component]["charges"].append(int(charge) if charge.lstrip("+-").isdigit() else 0)
            listed[component]["ideal"].append(
                tuple(float(value) if value not in (".", "?") else np.nan for value in position)
            )
    out = {}
    for name in sorted(names):
        rows = listed[name]
        if not rows["atoms"]:
            out[name] = _dictionary_component(structure.source, name)
            continue
        out[name] = _component(
            name,
            tuple(rows["atoms"]),
            tuple(rows["elements"]),
            tuple(rows["charges"]),
            tuple(rows["ideal"]),
            tuple((first, second, kind) for (first, second), kind in _component_bonds(structure, name, 1).items()),
        )
    return out


@cache
def _dictionary_component(source: str, name: str) -> chirality.Component:
    """Return one component as the dictionary snapshot biotite bundles states it, ideal conformer and all."""
    try:
        component = biotite_info.residue(name)
    except KeyError:
        component = None
    if component is None:
        raise NotImplementedError(
            f"{source}: the input states no chem_comp_atom row for {name!r} and the chemical component dictionary "
            "does not name it, so which of its centres are stereogenic cannot be read"
        )
    charges = component.charge if "charge" in component.get_annotation_categories() else np.zeros(len(component))
    atoms = tuple(component.atom_name.tolist())
    return _component(
        name,
        atoms,
        tuple(component.element.tolist()),
        tuple(int(charge) for charge in charges),
        tuple(map(tuple, component.coord.astype(float).tolist())),
        tuple((atoms[one], atoms[other], int(kind)) for one, other, kind in component.bonds.as_array()),
    )


def _struct_conn_rows(
    structure: AnnotatedStructure, chain: _Chain, built: list[tuple[int, int, int]]
) -> list[tuple[int, int, int]]:
    """Return the bonds a ``struct_conn`` link adds, which is a bond the chemistry of a component cannot state.

    A link between two ligands, or between a ligand and a residue of a chain, is the only place a file says they are
    bonded. A link that restates a bond already built adds nothing. :func:`_check_struct_conn` has already rejected
    every link this cannot place.
    """
    kept = np.full(structure.n_atoms, -1, dtype=np.int64)
    kept[chain.index] = np.arange(len(chain.index))
    already = {frozenset(pair) for pair, _ in ((row[:2], row[2]) for row in built)}
    rows = []
    for link in _links(structure):
        if link.ends is None:
            continue
        one, other = (int(kept[end]) for end in link.ends)
        if one < 0 or other < 0 or one == other or frozenset((one, other)) in already:
            continue
        rows.append((*sorted((one, other)), _SINGLE))
        already.add(frozenset((one, other)))
    return rows


def _component_bonds(structure: AnnotatedStructure, residue: str, n_atoms: int) -> dict[tuple[str, str], int]:
    """Return the bonds of one ligand component, as its input's ``chem_comp_bond`` rows state them.

    A component of one atom, such as an ion, states no bond and needs none. A larger one that the file does not
    describe raises: its bonds are a feature of the batch, and nothing else in the input says what they are.
    """
    table = structure.categories.get("chem_comp_bond", {})
    columns = ("comp_id", "atom_id_1", "atom_id_2", "value_order", "pdbx_aromatic_flag")
    bonds: dict[tuple[str, str], int] = {}
    if set(columns) <= table.keys():
        for component, first, second, order, aromatic in zip(*(table[name] for name in columns), strict=True):
            if component != residue:
                continue
            kind = _BOND_TYPE_OF_ORDER.get((order.upper(), aromatic.upper()))
            if kind is None:
                raise NotImplementedError(
                    f"{structure.source}: chem_comp_bond states the bond order {order!r} with the aromatic flag "
                    f"{aromatic!r} for {residue!r}, which names no bond type of the model"
                )
            bonds[(first, second)] = kind
    if not bonds and n_atoms > 1:
        raise NotImplementedError(
            f"{structure.source}: the input states no chem_comp_bond row for the {n_atoms} atoms of {residue!r}; "
            "a ligand reaches the model as its atoms and the bonds between them, and the file is their only source"
        )
    return bonds


def _layout(structure: AnnotatedStructure, chain: _Chain) -> _Layout:
    """Return how the tokens of ``chain`` reach the model once its unindexed residues have left the designed chain.

    ``condition_index_1_residue`` is False on a residue whose place in the chain the input does not state. Upstream
    cuts such a residue out of the chain and appends a copy as in-context conditioning, one piece per index group, each
    renumbered past the end of the chain so that no two pieces are neighbours. At inference the original is not kept,
    so the result is the tokens of the request in a new order: the designed chain first, then the pieces.

    Cutting a piece out leaves a gap. Upstream closes it, and rejoins the residues it left adjacent, unless the gap
    lies between two regions the input gave and neither can grow; then the design keeps the gap. A gap that stays is
    not a break: the bond-path features count the residues that are missing, so two residues an unclosed gap separates
    are as far apart as the residue numbers say.
    """
    counts = chain.counts
    unindexed_atom = _index_condition(structure, chain)
    is_unindexed = unindexed_atom[chain.starts]
    if (unindexed_atom != np.repeat(is_unindexed, counts)).any():
        raise ValueError(f"{chain.origin}: {_INDEX} differs between the atoms of one residue")
    groups = _index_groups(structure, chain, is_unindexed)
    for group in np.unique(groups):
        if len(np.unique(is_unindexed[groups == group])) > 1:
            raise ValueError(
                f"{chain.origin}: index group {int(group)} holds both indexed and unindexed residues; an index group "
                "stands for one set of known offsets, so it is wholly one or the other"
            )
    res_id = chain.res_id[chain.starts].astype(np.int64)
    expandable = chain.is_expandable[chain.starts]
    token_chain = chain.chain[chain.starts]
    if is_unindexed.all():
        raise NotImplementedError(f"{chain.origin}: every residue is unindexed, so the request designs nothing")

    # Which cut-out runs close up. A run at either end of its chain has nothing to rejoin; one between two regions
    # closes only when a neighbour is an expandable segment, which says the input did not mean the gap.
    heads = np.flatnonzero(np.concatenate([[True], token_chain[1:] != token_chain[:-1]]))
    closes = is_unindexed.copy()
    for low, high in zip(heads.tolist(), heads[1:].tolist() + [len(token_chain)], strict=True):
        for start, stop in _runs(is_unindexed[low:high]):
            start, stop = start + low, stop + low
            if low < start and stop < high and not (expandable[start - 1] or expandable[stop]):
                closes[start:stop] = False
    # Each chain counts its own closed residues, so one chain's gaps do not shift the next chain's numbering.
    closed = np.cumsum(closes) - closes
    position = res_id - (closed - closed[heads][token_chain])

    # The pieces follow the chain, in index-group order, renumbered past their own chain and past each other. Each
    # chain counts from its own highest residue number, as upstream renumbers a piece it moves.
    indexed = np.flatnonzero(~is_unindexed)
    order = [indexed]
    free = {number: int(res_id[token_chain == number].max()) + 1 for number in np.unique(token_chain).tolist()}
    for group in np.unique(groups[is_unindexed]):
        members = np.flatnonzero(is_unindexed & (groups == group))
        for number in np.unique(token_chain[members]).tolist():
            piece = members[token_chain[members] == number]
            offset = free[number] - int(res_id[piece].min())
            position[piece] = res_id[piece] + offset
            free[number] = int(res_id[piece].max()) + offset + 2
        order.append(members)
    order = np.concatenate(order)
    position, groups, is_unindexed = position[order], groups[order], is_unindexed[order]
    token_chain = token_chain[order]

    # Renumber the pieces' index groups past the chain's, as upstream does, so the two cannot be confused.
    if is_unindexed.any():
        groups = groups + np.where(
            is_unindexed, int(groups[~is_unindexed].max()) - int(groups[is_unindexed].min()) + 1, 0
        )

    # A link joins two adjacent polymer tokens of one piece of one chain. It is a bond when they are neighbouring
    # residues, and the residues a kept gap stands for when they are not; tokens of different chains or pieces are not
    # joined at all, and an atomized token is joined only by the bonds its component states.
    is_atomized = chain.is_atomized[chain.starts][order]
    together = ~(is_unindexed[:-1] ^ is_unindexed[1:]) & ~(is_unindexed[1:] & (groups[:-1] != groups[1:]))
    together &= (token_chain[:-1] == token_chain[1:]) & ~is_atomized[:-1] & ~is_atomized[1:]
    step = np.diff(position)
    bonded = together & (step == 1)
    implied = together & (step > 1) & (groups[:-1] == groups[1:])
    edges = np.stack([np.flatnonzero(bonded), np.flatnonzero(bonded) + 1], axis=-1)
    gaps = np.stack([np.flatnonzero(implied), np.flatnonzero(implied) + 1], axis=-1)
    return _Layout(
        chain=chain.reordered(order),
        is_in_context=is_unindexed,
        is_atomized=is_atomized,
        index_group=groups,
        position=position,
        edges=edges.reshape(-1, 2),
        gaps=gaps.reshape(-1, 2),
    )


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """Return ``(start, stop)`` of every run of True in ``flags``."""
    edges = np.diff(np.concatenate([[0], flags.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist(), strict=True))


def _atomize_flag(structure: AnnotatedStructure) -> np.ndarray:
    """Return, per atom of the input, whether the input asks for its residue to be read one atom at a time."""
    column = structure.annotations.get("atomize")
    if column is None:
        return np.zeros(structure.n_atoms, dtype=bool)
    return column.astype(bool)


def _index_condition(structure: AnnotatedStructure, chain: _Chain) -> np.ndarray:
    """Return, per kept atom, whether the input leaves its place in the chain open."""
    column = structure.annotations.get(_INDEX)
    if column is None:
        return np.zeros(len(chain.token), dtype=bool)
    if column.dtype != bool:
        raise NotImplementedError(f"{chain.origin}: {_INDEX} must be a boolean column, got {column.dtype}")
    return ~column[chain.index]


def _atom_weights(chain: _Chain, vocabulary: _Vocabulary) -> np.ndarray:
    """Return the weight upstream gives each atom in a mean: ``max(heavy, present) / present`` of its residue.

    The weight stands for the residue an atom speaks for, so that a mean over atoms is a mean over residues. An atom
    of a ligand speaks for itself and weighs one. A placeholder stands for a residue whose name the request does not
    state, and weighs what an amino acid of the proteome weighs, :data:`_PLACEHOLDER_WEIGHT`.
    """
    present = chain.counts[chain.token].astype(np.float64)
    heavy = np.array(
        [
            1 if atomized else vocabulary.heavy_atoms[name]
            for name, atomized in zip(chain.res_name, chain.is_atomized, strict=True)
        ],
        dtype=np.float64,
    )
    weight = np.where(chain.is_atomized, 1.0, np.maximum(heavy, present) / present)
    return np.where(chain.is_stub, _PLACEHOLDER_WEIGHT, weight)


def _center(
    chain: _Chain, vocabulary: _Vocabulary, is_coordinate_conditioned: np.ndarray, centering: str = RESIDUE_WEIGHTED
) -> np.ndarray:
    """Return the weighted mean the upstream pipeline centres the coordinates on.

    The mean runs over the atoms whose coordinates the input fixes, so that those coordinates and the structure share
    one frame; over every atom when the input fixes none. An atom the structure never resolved has no coordinate and
    stays out of the mean, as upstream leaves it out; its weight still counts it among its residue's atoms.
    """
    anchor = is_coordinate_conditioned if is_coordinate_conditioned.any() else np.ones(len(chain.coord), dtype=bool)
    if centering == ATOM_MEAN:
        # The public release both accumulates and subtracts the mean in the coordinates' native float32.
        return np.nanmean(chain.coord[anchor], axis=0)
    weight = _atom_weights(chain, vocabulary)
    anchor = anchor & np.isfinite(chain.coord).all(axis=-1)
    return np.average(chain.coord[anchor], axis=0, weights=weight[anchor])


def _chain_centroids(
    structure: AnnotatedStructure,
    chain: _Chain,
    vocabulary: _Vocabulary,
    center: np.ndarray,
    is_coordinate_conditioned: np.ndarray,
    centering: str = RESIDUE_WEIGHTED,
) -> np.ndarray:
    """Return ``[tokens, 3]`` of the chain-centroid condition, in the frame the centring leaves the structure in.

    The condition states where the centroid of a chain should end up. It is one value per chain, written on every
    atom of the chain, and the batch keeps the value of a token's first atom. Upstream moves the targets into the
    frame of the structure the way it moves the coordinates: by the centre the coordinates were moved by when the
    input fixes a coordinate, and otherwise by the weighted mean of the targets themselves, which leaves the targets
    centred on their own. The public release (``atom_mean``) always moves them by the centre of the coordinates, which
    is the mean of every atom when the input fixes no coordinate. It holds the condition to all or nothing, so a target
    on some atoms and not others raises.
    """
    column = structure.annotations.get(_CENTROID, structure.annotations.get(_CENTROID_ALIAS))
    if column is None:
        return np.full((chain.n_tokens, 3), np.nan, dtype=np.float32)
    targets = column[chain.index].astype(np.float64)
    finite = np.isfinite(targets)
    if not finite.all():
        if finite.any():
            raise ValueError(
                f"{chain.origin}: the chain-centroid condition is set on {int(finite.any(axis=-1).sum())} of "
                f"{len(targets)} atoms; upstream holds it to every atom of every chain or none"
            )
        return np.full((chain.n_tokens, 3), np.nan, dtype=np.float32)
    if is_coordinate_conditioned.any() or centering == ATOM_MEAN:
        origin = center
    else:
        origin = np.average(targets, axis=0, weights=_atom_weights(chain, vocabulary))
    return (targets - origin)[chain.starts].astype(np.float32)


def _conditioned_coordinate(structure: AnnotatedStructure, chain: _Chain) -> np.ndarray:
    """Return ``condition_coordinate_1_atom`` over the kept atoms, NaN where the input fixes no coordinate.

    The upstream condition is set or unset per atom, never on one axis alone, so a row that mixes a number with a NaN
    is rejected rather than read as either.
    """
    coord = _column(structure, chain, _COORDINATE, np.nan, (3,)).astype(np.float64)
    finite = np.isfinite(coord)
    if (finite.any(axis=-1) != finite.all(axis=-1)).any():
        raise ValueError(f"{chain.origin}: {_COORDINATE} must be finite on all three axes of an atom, or on none")
    return coord


def _coordinate_groups(
    structure: AnnotatedStructure, chain: _Chain, is_coordinate_conditioned: np.ndarray
) -> np.ndarray:
    """Return the coordinate group of each kept atom, with the group of an absolute condition derived where absent.

    Group ``0`` means "the input fixes this atom's absolute coordinate" and stands for exactly the atoms that
    ``condition_coordinate_1_atom`` names, which upstream enforces whichever of the two columns the file states. A
    group above ``0`` means the input fixes the atom's place within that group only; ``-1`` means neither.
    """
    stated = structure.annotations.get(_COORDINATE_GROUP)
    if stated is None:
        return np.where(is_coordinate_conditioned, _ABSOLUTE_COORDS, _UNKNOWN_COORDS)
    groups = stated[chain.index]
    if not np.array_equal(groups == _ABSOLUTE_COORDS, is_coordinate_conditioned):
        raise ValueError(
            f"{chain.origin}: {_COORDINATE_GROUP} is {_ABSOLUTE_COORDS} on {int((groups == 0).sum())} atoms while "
            f"{_COORDINATE} is set on {int(is_coordinate_conditioned.sum())}; group 0 is the absolute condition"
        )
    return groups


def _check_slotted(chain: _Chain, has_slot: np.ndarray, stated: dict[str, np.ndarray]) -> None:
    """Raise when a per-atom condition is set on an atom that has no atom37 slot, where the batch could not hold it."""
    for name, is_set in stated.items():
        lost = is_set & ~has_slot
        if lost.any():
            position = int(np.flatnonzero(lost)[0])
            raise NotImplementedError(
                f"{chain.origin}: {name} is set on {int(lost.sum())} atoms with no atom37 slot, first the "
                f"{chain.atom_name[position]!r} of {chain.res_name[position]!r}; the batch has nowhere to hold it"
            )


def _column(
    structure: AnnotatedStructure,
    chain: _Chain,
    name: str,
    absent: float | int,
    trailing: tuple[int, ...] = (),
) -> np.ndarray:
    """Return the per-atom values of a condition column over the kept atoms, or the absent value where the file has none."""
    column = structure.annotations.get(name)
    if column is None:
        return np.full((len(chain.token), *trailing), absent)
    return column[chain.index]


def _fixed_sequence(structure: AnnotatedStructure, chain: _Chain) -> np.ndarray:
    """Return, for each token, whether the input fixes its residue.

    ``condition_sequence_1_residue`` names the residue a token is held to, or ``<M>`` where the model designs it. The
    name it states has to be the residue the structure already carries, because the coordinates, the atom37 slots and
    the bonds all come from that residue. A condition naming another residue would describe a structure this module
    does not build, so it raises rather than being ignored.
    """
    column = structure.annotations.get(_SEQUENCE)
    if column is None:
        return np.zeros(chain.n_tokens, dtype=bool)
    stated = column[chain.index]
    if (stated != np.repeat(stated[chain.starts], np.diff(np.append(chain.starts, len(chain.token))))).any():
        raise ValueError(f"{chain.origin}: {_SEQUENCE} differs between the atoms of one residue")
    per_token = stated[chain.starts]
    fixed = per_token != MASKED
    wrong = fixed & (per_token != chain.res_name[chain.starts])
    if wrong.any():
        position = int(np.flatnonzero(wrong)[0])
        raise NotImplementedError(
            f"{chain.origin}: {_SEQUENCE} fixes token {position} to {per_token[position]!r} while the structure "
            f"carries {chain.res_name[chain.starts][position]!r}; a condition that renames a residue is not supported"
        )
    return fixed


def _sequence_probabilities(
    structure: AnnotatedStructure,
    chain: _Chain,
    vocabulary: _Vocabulary,
    residue_type: np.ndarray,
    fixed: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return the 28 per-token sequence-probability arrays, matching upstream canonicalization.

    For a fixed residue, ``condition_sequence_1_residue`` is authoritative: canonical polymer residues carry a one-hot
    distribution and residues outside the 28-class alphabet (DNA, modified amino acids, ligands) carry all zeros.
    Any finite probability stated in the input for a fixed token must agree with that distribution. On an
    unconditioned token, finite input probabilities pass through as ``float32`` and unset entries stay ``NaN``.
    """
    counts = chain.counts
    out: dict[str, np.ndarray] = {}
    conflicts: list[str] = []
    for name, key in _sequence_probability_keys().items():
        expected = np.where(residue_type == vocabulary.index[name], 1.0, 0.0).astype(np.float32)
        column = structure.annotations.get(key)
        if column is None:
            out[key] = np.where(fixed, expected, np.nan).astype(np.float32)
            continue
        stated_atoms = column[chain.index].astype(np.float32)
        first_vals = np.repeat(stated_atoms[chain.starts], counts)
        if not np.allclose(stated_atoms, first_vals, equal_nan=True):
            raise ValueError(f"{chain.origin}: {key} differs between the atoms of one residue")
        per_token = stated_atoms[chain.starts]
        is_set = np.isfinite(per_token)
        if np.isinf(per_token).any() or (is_set & ((per_token < 0.0) | (per_token > 1.0))).any():
            raise ValueError(f"{chain.origin}: {key} values must lie in [0, 1] or be NaN")
        conflict = fixed & is_set & ~np.isclose(per_token, expected)
        if conflict.any():
            conflicts.append(f"{name}: {int(conflict.sum())} residue(s)")
        out[key] = np.where(fixed, expected, per_token).astype(np.float32)
    if conflicts:
        raise ValueError(
            f"{chain.origin}: sequence-probability conditioning conflicts with {_SEQUENCE} exact identities: "
            + ", ".join(conflicts)
        )
    return out


def _molecules(chain: _Chain, bonds: np.ndarray) -> np.ndarray:
    """Return the molecule of each chain: the chains a bond outside a coordination bond joins are one molecule.

    A chain is a molecule of its own unless something is bonded to it. A ligand bonded to another ligand, or to a
    residue of a chain, is part of its molecule, which is what ``struct_conn`` states. A coordination bond does not
    join two molecules, which is how upstream leaves a metal a molecule of its own.
    """
    molecule = np.arange(chain.n_chains)
    joining = bonds[bonds[:, 2] != _COORDINATION]
    for one, other in chain.chain[joining[:, :2]].tolist():
        if molecule[one] != molecule[other]:
            molecule[molecule == molecule[other]] = molecule[one]
    return molecule


def _molecule_rank(chain: _Chain, molecule: np.ndarray) -> np.ndarray:
    """Return, per chain number, the place its molecule takes among the sorted molecule identifiers.

    Upstream numbers the molecules in the order it finds their connected components, which this takes to be over the
    sorted chain identifiers, and then sorts those numbers as text, which differs from numeric order only past ten
    molecules. The numbering was checked against the NIM's own batches for up to five molecules.
    """
    first_rank: dict[int, int] = {}
    for number in np.argsort(chain.rank).tolist():
        first_rank.setdefault(int(molecule[number]), len(first_rank))
    by_text = sorted(first_rank.values(), key=str)
    place = {number: at for at, number in enumerate(by_text)}
    return np.array([place[first_rank[int(molecule[number])]] for number in range(chain.n_chains)], dtype=np.int64)


def _entities(chain: _Chain, fixed: np.ndarray, molecule: np.ndarray) -> np.ndarray:
    """Return ``molecule_entity_id``: which molecules the model may treat as copies of one another.

    Upstream gives one entity to the molecules whose residues and bonds are isomorphic, which for a molecule of this
    scope means the same sequence of residue names. It then overrides that at inference: a chain holding one residue
    whose sequence the input does not fix cannot be a copy of anything, so it takes a private entity, numbered after
    the entities the structure itself has. Both numberings run over the chains in the order their identifiers sort,
    as upstream numbers them, whatever order the file lists the chains in. Only equality of the ids is a feature.
    """
    token_chain = chain.chain[chain.starts]
    residues = chain.res_name[chain.starts]
    by_name = np.argsort(chain.rank).tolist()
    numbered: dict[tuple[str, ...], int] = {}
    of_molecule: dict[int, int] = {}
    entity = np.zeros(chain.n_chains, dtype=np.int64)
    for number in by_name:
        members = [other for other in by_name if molecule[other] == molecule[number]]
        sequence = tuple(name for other in members for name in residues[token_chain == other].tolist())
        of_molecule.setdefault(int(molecule[number]), numbered.setdefault(sequence, len(numbered)))
        entity[number] = of_molecule[int(molecule[number])]
    free = len(numbered)
    for number in by_name:
        if not fixed[token_chain == number].all():
            entity[number] = free
            free += 1
    return entity[token_chain].astype(np.int16)


def _enumerated(structure: AnnotatedStructure, chain: _Chain, name: str, values: tuple[int, ...]) -> np.ndarray:
    """Return a per-atom condition of a few values over the kept atoms, ``0`` where the file states none.

    ``condition_rasa-binned_1_atom`` bins how exposed to solvent an atom is, and the interaction conditions name the
    part an atom plays in a contact. The model reads each value as a number or an index, so one outside its set would
    reach it as a condition that does not exist, and raises instead. A bool condition is read as ``0`` and ``1``.
    """
    column = _column(structure, chain, name, 0)
    if column.dtype.kind not in "biu":
        raise ValueError(f"{chain.origin}: {name} holds {column.dtype} values, not integers")
    stated = column.astype(np.int64)
    unknown = ~np.isin(stated, np.asarray(values, dtype=np.int64))
    if unknown.any():
        raise ValueError(
            f"{chain.origin}: {name} holds {sorted(set(stated[unknown].tolist()))}, outside its values "
            f"{[int(value) for value in values]}"
        )
    return stated


def _enumerated_per_token(
    structure: AnnotatedStructure, chain: _Chain, name: str, values: tuple[int, ...]
) -> np.ndarray:
    """Return a condition of a few values that belongs to a residue, one entry per token.

    The value is written on every atom of its residue, and the batch keeps the value of each token's first atom, as
    upstream does. A residue whose atoms disagree raises rather than one of them being picked.
    """
    stated = _enumerated(structure, chain, name, values)
    if (stated != np.repeat(stated[chain.starts], chain.counts)).any():
        raise ValueError(f"{chain.origin}: {name} differs between the atoms of one residue")
    return stated[chain.starts]


def _secondary_structure(structure: AnnotatedStructure, chain: _Chain) -> np.ndarray:
    """Return ``condition_secondary-structure_1_residue`` per token: none, helix, sheet, loop or not a protein."""
    return _enumerated_per_token(structure, chain, _SECONDARY_STRUCTURE, _SECONDARY_STRUCTURE_STATES)


def _token_types(chain: _Chain, vocabulary: _Vocabulary, atomized: np.ndarray, modified: np.ndarray) -> np.ndarray:
    """Return the token type of each token: which alphabet the model reads it in.

    The type is the vocabulary group the residue belongs to, except that each atom of a ligand is an atomized token
    of its own. A placeholder stands for a residue of the chain it was cut from, which is a protein chain in every
    input this module has been compared against.
    """
    groups = [
        "atomized" if is_atomized else vocabulary.group.get(name, "unknown")
        for name, is_atomized in zip(chain.res_name[chain.starts].tolist(), atomized.tolist(), strict=True)
    ]
    types = np.array([_TOKEN_TYPES.get(group, _PROTEIN_TOKEN) for group in groups], dtype=np.int32)
    return np.where(modified, _NCAA_TOKEN, types)


def _base_pairs(structure: AnnotatedStructure, chain: _Chain, state: np.ndarray) -> dict[str, np.ndarray]:
    """Return ``na_ss_pair`` and its mask: which two residues the input holds to be a base pair.

    ``condition_basepair_2_residue`` is a pair annotation, one row per pair of atoms, and upstream keeps a row whose
    two atoms are both the first atom of their token. A residue the input marks as an unpaired loop states the
    whole of its row and column instead: that is upstream's explicit negative, every pair it could have made and
    does not.
    """
    n = chain.n_tokens
    pair = np.zeros((n, n), dtype=np.int16)
    mask = np.zeros((n, n), dtype=bool)
    table = structure.categories.get(_BASE_PAIR)
    if table is not None:
        token_of_atom = np.full(structure.n_atoms, -1, dtype=np.int64)
        token_of_atom[chain.index[chain.starts]] = np.arange(n)
        for first, second in zip(table.get("idx0", []), table.get("idx1", []), strict=True):
            one, other = token_of_atom[int(first)], token_of_atom[int(second)]
            if one >= 0 and other >= 0:
                pair[one, other] = 1
                mask[one, other] = True
    loops = np.flatnonzero(state == _NA_LOOP)
    mask[loops, :] = True
    mask[:, loops] = True
    return {"na_ss_pair": pair, "na_ss_pair_mask": mask}


def _cath_labels(structure: AnnotatedStructure, chain: _Chain) -> np.ndarray:
    """Return ``[tokens, 3]`` class, architecture and topology ids of ``condition_cath-label_1_residue``.

    A CATH code such as ``2.60.40.10`` names a fold at four levels, and the model reads the first three as class
    ids. The id is the code's place in the table the released weights were trained with
    (:mod:`~bionemo_ir.models.rfproteina.components.cath_labels`); a level the request leaves open, which the code
    writes as ``x``, names no entry of its table and reaches the model as ``-1``, no conditioning at that level. An
    unseen code does the same, which is what upstream does with it.
    """
    column = structure.annotations.get(_CATH)
    if column is None:
        return np.full((chain.n_tokens, 3), -1, dtype=np.int32)
    stated = column[chain.index]
    if (stated != np.repeat(stated[chain.starts], chain.counts)).any():
        raise ValueError(f"{chain.origin}: {_CATH} differs between the atoms of one residue")
    labels = np.full((chain.n_tokens, 3), -1, dtype=np.int32)
    for position, code in enumerate(stated[chain.starts].tolist()):
        labels[position] = _cath_ids(code)
    return labels


@cache
def _cath_ids(code: str) -> tuple[int, int, int]:
    """Return the class, architecture and topology id of one CATH code, ``-1`` where its table names no such code."""
    levels = code.split(".")
    tables = (cath_labels.CLASSES, cath_labels.ARCHITECTURES, cath_labels.TOPOLOGIES)
    return tuple(_cath_table(table).get(".".join(levels[: depth + 1]), -1) for depth, table in enumerate(tables))


@cache
def _cath_table(codes: tuple[str, ...]) -> dict[str, int]:
    """Return the id of each code of one CATH level, which is its place in the table."""
    return {code: number for number, code in enumerate(codes)}


def _index_groups(structure: AnnotatedStructure, chain: _Chain, is_unindexed: np.ndarray) -> np.ndarray:
    """Return the index group of each token, the file's value where it states one.

    A group collects the residues whose offsets from one another the input states. Where the file names none, each
    chain is one group, numbered as the chains are, and each run of unindexed residues within a chain is a group of
    its own, numbered after the chains.
    """
    group = structure.annotations.get(_INDEX_GROUP)
    if group is None:
        token_chain = chain.chain[chain.starts]
        groups = chain.rank[token_chain].astype(np.int64)
        run_start = np.concatenate(
            [[True], (token_chain[1:] != token_chain[:-1]) | (is_unindexed[1:] != is_unindexed[:-1])]
        )
        runs = np.cumsum(run_start) - 1
        if is_unindexed.any():
            _, numbered = np.unique(runs[is_unindexed], return_inverse=True)
            groups[is_unindexed] = numbered + chain.n_chains
        return groups
    stated = group[chain.index]
    counts = chain.counts
    if (stated != np.repeat(stated[chain.starts], counts)).any():
        raise ValueError(f"{chain.origin}: {_INDEX_GROUP} differs between the atoms of one residue")
    return stated[chain.starts].astype(np.int64)


def _incident_bond_types(chain: _Chain, bonds: np.ndarray, slot: np.ndarray) -> np.ndarray:
    """Count the bonds of each atom37 slot by bond type, over atoms that have a slot."""
    counts = np.zeros((chain.n_tokens, ATOM37_SIZE, _NUM_BOND_TYPES), dtype=np.int16)
    for end in (0, 1):
        atoms = bonds[:, end]
        valid = slot[atoms] >= 0
        np.add.at(counts, (chain.token[atoms[valid]], slot[atoms[valid]], bonds[valid, 2]), 1)
    return counts


def _pair_features(layout: _Layout, bonds: np.ndarray, cutoff: int | None) -> dict[str, np.ndarray]:
    """Return the token-pair features of a request, from the bonds between the atoms of different tokens.

    Two tokens are bonded when a bond joins an atom of one to an atom of the other, which inside a polymer chain is
    the backbone link and inside a ligand is the chemistry of its component. The bond, order and aromaticity maps
    then drop the backbone links again: the upstream pipeline keeps them for the bonds a polymer chain does not
    already state, since the path length and the polymer ordering carry those. The ordering marks each backbone link
    ``+1`` at ``[downstream, upstream]`` and ``-1`` at the transpose, and only between polymer residues of one kind.

    The path length is the shortest bond-graph hop count, capped by ``cutoff``; a kept residue gap counts the
    residues it stands for, as upstream counts them by filling the gap with that many residues before it searches.
    Two tokens in different index groups have no known offset between them, so every feature here is blank across
    that boundary, and so is a pair no path joins.
    """
    chain = layout.chain
    n = chain.n_tokens
    token = chain.token
    pairs = token[bonds[:, :2]]
    between = pairs[:, 0] != pairs[:, 1]
    first, second, kind = pairs[between, 0], pairs[between, 1], bonds[between, 2]

    bond_mask = np.zeros((n, n), dtype=bool)
    bond_mask[first, second] = bond_mask[second, first] = True
    order = np.full((n, n), np.iinfo(np.int16).max, dtype=np.int16)
    np.minimum.at(order, (first, second), _BOND_ORDER[kind])
    np.minimum.at(order, (second, first), _BOND_ORDER[kind])
    order = np.where(order < np.iinfo(np.int16).max, order, np.int16(0))
    aromatic = np.zeros((n, n), dtype=bool)
    is_aromatic_bond = np.isin(kind, _AROMATIC_BONDS)
    aromatic[first[is_aromatic_bond], second[is_aromatic_bond]] = True
    aromatic[second[is_aromatic_bond], first[is_aromatic_bond]] = True

    group = layout.index_group
    same_group = group[:, None] == group[None, :]
    polymer = ~layout.is_atomized
    polymer_pair = np.outer(polymer, polymer)

    # The backbone links of the chain, which the ordering states and the bond maps then leave out.
    up, down = layout.edges[:, 0], layout.edges[:, 1]
    gaps = layout.gaps
    missing = ~bond_mask[up, down]
    if missing.any():
        gaps = np.concatenate([gaps, layout.edges[missing]])
    ordering = np.zeros((n, n), dtype=np.int8)
    ordering[down, up] = 1
    ordering[up, down] = -1
    ordering[~(polymer_pair & same_group & bond_mask)] = 0
    suppress = np.zeros((n, n), dtype=bool)
    suppress[up, down] = suppress[down, up] = True
    suppress &= polymer_pair
    suppress |= ~same_group
    np.fill_diagonal(suppress, True)
    bond_mask[suppress] = False
    order[suppress] = 0
    aromatic[suppress] = False

    distance = _path_lengths(
        np.concatenate([np.stack([first, second], axis=-1), gaps]),
        np.concatenate([np.ones(len(first), dtype=np.int64), np.abs(np.diff(layout.position[gaps], axis=-1)).ravel()]),
        n,
        cutoff,
    )
    distance[~same_group] = 0
    np.fill_diagonal(distance, 0)
    return {
        "bond_mask": bond_mask,
        "bond_order": order,
        "is_aromatic": aromatic,
        "na_ss_pair": np.zeros((n, n), dtype=np.int16),
        "na_ss_pair_mask": np.zeros((n, n), dtype=bool),
        "token_bond_path_length": distance,
        "canonical_polymer_ordering": ordering,
    }


def _path_lengths(edges: np.ndarray, weights: np.ndarray, n: int, cutoff: int | None) -> np.ndarray:
    """Return the shortest bond-graph hop count between every pair of tokens, ``0`` where no path joins them.

    A kept residue gap is one edge of as many hops as the residues it stands for, which is what upstream gets by
    filling the gap with those residues and searching the filled graph. A pair farther than ``cutoff`` reports
    ``cutoff + 1``.
    """
    dense = np.full((n, n), np.inf)
    # Two tokens several bonds apart are one hop apart, so the shortest edge is the one that counts.
    np.minimum.at(dense, (edges[:, 0], edges[:, 1]), weights.astype(float))
    np.minimum.at(dense, (edges[:, 1], edges[:, 0]), weights.astype(float))
    found = shortest_path(csgraph_from_dense(dense, null_value=np.inf), method="D", directed=False)
    connected = np.isfinite(found) & (found > 0)
    out = np.zeros((n, n), dtype=np.int16)
    within = connected if cutoff is None else connected & (found <= cutoff)
    out[within] = found[within].astype(np.int16)
    if cutoff is not None:
        out[connected & ~within] = cutoff + 1
    return out


__all__ = [
    "ATOM_MEAN",
    "CENTERINGS",
    "RESIDUE_WEIGHTED",
    "batch_identity",
    "featurize",
    "upstream_instance_permutations",
]
