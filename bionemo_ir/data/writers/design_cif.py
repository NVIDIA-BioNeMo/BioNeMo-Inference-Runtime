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
"""Write a designed structure as an annotated mmCIF.

The file keeps the layout the upstream design code writes, so a tool that reads one reads the other. Its categories
come in this order:

* ``_entry``, ``_entity``, ``_entity_poly``, ``_entity_poly_seq`` and ``_chem_comp``, which the atoms determine,
* ``_struct_conn``, when the design holds a bond between two residues that the chemistry of a component does not
  already state, then ``_chem_comp_bond``, which closes the file instead when no residue of the design holds more
  than one atom and the design therefore holds no bond at all,
* ``_atom_site``, whose columns are the standard ones in the upstream order, then each scalar annotation in the
  order the structure holds it, then ``atom_array_index`` and the coordinates,
* each other entry of :attr:`AnnotatedStructure.categories`, such as the ``_cell`` of a design whose input states a
  crystal cell, then one category per multi-component annotation, such as ``_condition_coordinate_1_atom``, in the
  ``idx0``/``val<k>`` form the upstream code uses,
* ``_chem_comp_atom``, which holds the dictionary's ideal geometry of every residue present.

Values print the way the upstream writer prints them. Coordinates round to three decimals, and every other number
prints as the shortest text that reads back unchanged. The structure may supply a standard ``_atom_site`` column under
its own name, such as ``label_entity_id`` or ``pdbx_formal_charge``, and that replaces the derived one. Formal charges
may be integers, which print as ``?`` for zero and as a signed number otherwise. Two annotations
are not columns of their own. ``chem_comp_type`` names the ``_chem_comp.type`` of each residue. ``atom_id`` numbers the
atoms: it supplies ``_atom_site.id`` right after ``auth_atom_id``, where the upstream writer puts it, in place of the
count from 1 that closes the loop without it. ``b_factor_dropped`` says the design has no B factors at all, so the
loop states no ``B_iso_or_equiv`` column; a design that leaves part of its input unindexed is such a design, because
the join upstream makes there drops the column from both sides. The reader marks a missing column with
``b_factor_absent``. The writer keeps it absent until the caller supplies a value.

One deviation from the upstream writer is deliberate. It stamps ``_entry`` with the author's login and the wall-clock
time, so two runs of the same design differ in their first lines. Here ``_entry`` carries those fields only when the
caller passes them.

The writer covers a chain of any residue whose chemistry it can read: one of the twenty, a residue of the chemical
component dictionary such as a nucleotide, a modified amino acid or a ligand, or a component the structure carries
its own ``chem_comp_atom`` rows for. A residue none of the three names raises :class:`NotImplementedError`.
"""

from __future__ import annotations

import dataclasses
import gzip
import os
import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from bionemo_ir._extras import pipeline_extra
from bionemo_ir.data.schemas import AnnotatedStructure
from bionemo_ir.data.schemas.amino_acid_components import (
    ONE_LETTER,
    Component,
    ComponentAtom,
    ComponentBond,
    dictionary_component,
    standard_component,
)
from bionemo_ir.data.schemas.design import residue_starts

#: Residues per line of the one-letter sequences in ``_entity_poly``.
_SEQUENCE_WIDTH = 80

#: ``_atom_site`` columns a structure may supply under their standard name instead of the derived one.
_OVERRIDABLE_COLUMNS = (
    "label_alt_id",
    "label_entity_id",
    "auth_seq_id",
    "auth_comp_id",
    "auth_asym_id",
    "auth_atom_id",
    "pdbx_formal_charge",
    "atom_array_index",
    "pdbx_PDB_model_num",
    "id",
)

#: The annotation that names each residue's ``_chem_comp.type``. It is not an ``_atom_site`` column.
_CHEM_COMP_TYPE = "chem_comp_type"

#: The annotation that marks an atom of a ligand, which is a token of its own and no part of a polymer.
_ATOMIZE = "atomize"

#: ``_chem_comp_atom`` columns of the ideal conformer, which a structure that states its own component carries.
_IDEAL_COLUMNS = ("pdbx_model_Cartn_x_ideal", "pdbx_model_Cartn_y_ideal", "pdbx_model_Cartn_z_ideal")

#: Columns a ``_chem_comp_atom`` category must hold for the writer to read a component out of it.
_COMPONENT_ATOM_COLUMNS = frozenset(
    {"comp_id", "atom_id", "type_symbol", "charge", "pdbx_aromatic_flag", "pdbx_leaving_atom_flag", *_IDEAL_COLUMNS}
)

#: What a component outside the dictionary is called when the structure does not say.
_NON_POLYMER = "NON-POLYMER"

#: The annotation that numbers the atoms. When present it supplies ``_atom_site.id``, placed after ``auth_atom_id``.
_ATOM_ID = "atom_id"

#: The annotation that says the design has no B factors, so ``_atom_site`` states no ``B_iso_or_equiv`` column.
_B_FACTOR_DROPPED = "b_factor_dropped"
_B_FACTOR_ABSENT = "b_factor_absent"

#: The annotation that says what kind of chain each atom sits on, in the spelling ``_entity_poly.type`` uses. It is
#: not a column of its own: the entity categories are built from it.
_CHAIN_TYPE = "chain_type"
_PROTEIN_CHAIN = "polypeptide(L)"
_LIGAND_CHAIN = "non-polymer"
#: The residues a polymer entity calls standard, which is what ``_entity_poly.nstd_monomer`` answers about.
_STANDARD_MONOMERS = frozenset({*ONE_LETTER, "A", "C", "G", "U", "DA", "DC", "DG", "DT"})
#: One-letter code of a nucleotide, and the letter a residue outside the standard ones takes in each kind of chain.
_NUCLEOTIDE_LETTER = {"A": "A", "C": "C", "G": "G", "U": "U", "DA": "A", "DC": "C", "DG": "G", "DT": "T"}
_UNKNOWN_LETTER = {_PROTEIN_CHAIN: "X"}

#: The category that states a bond between two residues. The upstream writer puts it before the atoms, with the
#: categories that describe the chemistry, rather than after them with the annotations.
_STRUCT_CONN = "struct_conn"

#: Categories this module derives from the atoms; the structure's own copies of them are not written.
_DERIVED_CATEGORIES = frozenset(
    {"entry", "entity", "entity_poly", "entity_poly_seq", "chem_comp", "chem_comp_bond", "chem_comp_atom", "atom_site"}
)


#: A value that begins with one of these, or with a reserved word, is read as syntax unless it is quoted.
_SYNTAX_PREFIXES = ("_", "#", "$", "[", "]")
_RESERVED_PREFIXES = ("data_", "save_", "loop_", "stop_", "global_")


def _needs_quotes(value: str) -> bool:
    """Return whether a value, written bare, would be read as something other than itself."""
    return value.startswith(_SYNTAX_PREFIXES) or value.lower().startswith(_RESERVED_PREFIXES)


def _escape(value: str) -> str:
    """Quote a value the way a PDBx reader expects, with a multi-line value as a text field."""
    if "\n" in value or ("'" in value and '"' in value):
        return "\n;" + value + "\n;\n"
    if len(value) == 0:
        return "''"
    if "'" in value:
        return f'"{value}"'
    if '"' in value or " " in value or "\t" in value or _needs_quotes(value):
        return f"'{value}'"
    return value


def _escape_column(values: np.ndarray) -> np.ndarray:
    """Quote the values of a column that need it, which is rare, without visiting the others."""
    needs = np.char.str_len(values) == 0
    for special in ("\n", "'", '"', " ", "\t"):
        needs |= np.char.find(values, special) >= 0
    lowered = np.char.lower(values)
    for prefix in _SYNTAX_PREFIXES:
        needs |= np.char.startswith(values, prefix)
    for prefix in _RESERVED_PREFIXES:
        needs |= np.char.startswith(lowered, prefix)
    if not needs.any():
        return values
    escaped = values.astype(object)
    escaped[needs] = [_escape(value) for value in values[needs].tolist()]
    return escaped.astype(str)


def _strings(array: np.ndarray, name: str) -> np.ndarray:
    """Return the text of a column, the way each value of the array prints."""
    if array.dtype == object:
        raise ValueError(f"column {name!r} holds Python objects; use bool, integer, float or unicode values")
    return array.astype(str)


def _formal_charges(values: np.ndarray) -> np.ndarray:
    """Return the text of a formal-charge column: ``?`` for no charge and a signed integer otherwise."""
    if values.dtype.kind not in "iu":
        return _strings(values, "pdbx_formal_charge")
    return np.where(values == 0, "?", np.char.mod("%+d", values))


def _single(category: str, items: Mapping[str, str]) -> str:
    """Serialize a one-row category as ``_category.column   value`` lines."""
    keys = [f"_{category}.{column}" for column in items]
    width = max(len(key) for key in keys) + 3
    lines = [(key.ljust(width) + _escape(value)).strip() for key, value in zip(keys, items.values(), strict=True)]
    return "\n".join([*lines, ""])


def _looped(category: str, columns: Mapping[str, np.ndarray]) -> str:
    """Serialize a category as a ``loop_`` of fixed-width columns.

    A value that holds a line break, such as the wrapped sequence of an ``_entity_poly`` row, becomes a text field on
    lines of its own. The column keeps its width, so a row whose value is short still pads to it; that is what
    biotite's writer does, and the upstream design files of several entities read that way.
    """
    header = [f"_{category}.{column} " for column in columns]
    rows = None
    for values in columns.values():
        escaped = _escape_column(values)
        padded = np.char.ljust(escaped, int(np.char.str_len(escaped).max()) + 1)
        rows = padded if rows is None else np.char.add(rows, padded)
    body = [] if rows is None else np.char.rstrip(rows).tolist()
    return "\n".join(["loop_", *header, *body, ""])


def _category(category: str, columns: Mapping[str, np.ndarray]) -> str:
    """Serialize a category, as one ``name value`` list for a single row and as a loop for more."""
    lengths = {name: len(values) for name, values in columns.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"the columns of _{category} differ in length: {lengths}")
    if next(iter(lengths.values())) == 1:
        return _single(category, {name: str(values[0]) for name, values in columns.items()})
    return _looped(category, columns)


def _residue_starts(structure: AnnotatedStructure) -> np.ndarray:
    """Return the index of the first atom of every residue, refusing a structure with no atoms to write."""
    if structure.n_atoms == 0:
        raise ValueError("a structure without atoms cannot be written")
    return residue_starts(structure.chain_id, structure.res_id, structure.ins_code, structure.res_name)


def _chain_types(structure: AnnotatedStructure, starts: np.ndarray) -> np.ndarray:
    """Return, per residue, the kind of chain it sits on, in the spelling ``_entity_poly.type`` uses.

    The structure says it in ``chain_type``, which restore reads off the request. Without it a residue the twenty
    name sits on a protein chain and a ligand on none, which is what a structure built by hand means.
    """
    stated = structure.annotations.get(_CHAIN_TYPE)
    if stated is not None:
        return _strings(stated, _CHAIN_TYPE)[starts]
    ligand = _is_ligand(structure, starts)
    return np.where(ligand, _LIGAND_CHAIN, _PROTEIN_CHAIN)


def _one_letter(name: str, chain_type: str, canonical: bool) -> str:
    """Return the one-letter code of a residue on a chain of this kind, as the upstream writer spells it.

    A residue the chain's alphabet does not name reads ``X`` on a protein chain and ``N`` on a nucleic-acid one. The
    canonical sequence of a modified residue reads the letter of the residue the dictionary calls its parent, so a
    methylated lysine reads ``K`` where the other sequence reads ``X``.
    """
    if name in ONE_LETTER and chain_type == _PROTEIN_CHAIN:
        return ONE_LETTER[name]
    if name in _NUCLEOTIDE_LETTER and chain_type != _PROTEIN_CHAIN:
        return _NUCLEOTIDE_LETTER[name]
    unknown = _UNKNOWN_LETTER.get(chain_type, "N")
    if not canonical:
        return unknown
    component = dictionary_component(name)
    parent = component.parent if component is not None else ""
    if chain_type == _PROTEIN_CHAIN:
        return ONE_LETTER.get(parent, unknown)
    return _NUCLEOTIDE_LETTER.get(parent, unknown)


def _is_ligand(structure: AnnotatedStructure, starts: np.ndarray) -> np.ndarray:
    """Return, per residue, whether it is a ligand rather than a residue of a polymer.

    The ``atomize`` annotation says it: restore sets it on every atom of a residue the model read one atom at a
    time, which is every residue outside its vocabulary.
    """
    values = structure.annotations.get(_ATOMIZE)
    if values is None:
        return np.zeros(len(starts), dtype=bool)
    return values[starts].astype(bool)


def _check_scope(structure: AnnotatedStructure, starts: np.ndarray) -> tuple[list[str], np.ndarray]:
    """Reject what the writer does not cover; return the residue names in order and the entity id of every atom."""
    names = [str(name) for name in structure.res_name[starts]]
    # The chemistry of every residue has to come from somewhere: the table of the twenty, the dictionary, or the
    # rows the structure carries for a component it alone defines.
    # Check standard 20 AAs and structure-stated components BEFORE touching Biotite's CCD
    # (which deserializes a ~1 s binary table on first dictionary_component() call).
    unresolved = set(names) - set(ONE_LETTER) - set(_stated_components(structure))
    unknown = sorted(name for name in unresolved if dictionary_component(name) is None)
    if unknown:
        raise NotImplementedError(
            f"the design writer reads a residue from the twenty, from the chemical component dictionary or from the "
            f"structure's own rows, and none of the three names {unknown}"
        )
    if "label_entity_id" not in structure.annotations:
        chains = _strings(structure.chain_id, "chain_id")
        # Without a stated entity, every chain is an entity of its own, numbered in the order the chains appear.
        order = {chain: str(number) for number, chain in enumerate(dict.fromkeys(chains.tolist()), start=1)}
        return names, np.array([order[chain] for chain in chains.tolist()])
    return names, _strings(structure.annotations["label_entity_id"], "label_entity_id")


def _entity_categories(
    structure: AnnotatedStructure, starts: np.ndarray, names: list[str], entity: np.ndarray
) -> list[str]:
    """Serialize ``_entity``, ``_entity_poly`` and ``_entity_poly_seq``, one entity at a time.

    Chains are grouped into entities as the upstream writer's ``_build_entity_categories`` groups them: a chain takes
    the entity of its first residue, the entities come in sorted order, and each one lists its chains in the order
    they appear in the structure. The sequence and the residue numbers of an entity are those of its first chain,
    which is what upstream calls the representative. An entity that is no polymer -- a ligand, or a free residue the
    request states as one -- states its row in ``_entity`` and nothing else.
    """
    chain_of_residue = _strings(structure.chain_id, "chain_id")[starts]
    entity_of_residue = entity[starts]
    kinds = _chain_types(structure, starts)
    chains: dict[str, str] = {}  # chain -> entity, in the order the chains appear
    for chain, value in zip(chain_of_residue.tolist(), entity_of_residue.tolist(), strict=True):
        chains.setdefault(chain, value)
    members: dict[str, list[str]] = {}
    for chain, value in chains.items():
        members.setdefault(value, []).append(chain)
    num = _strings(structure.res_id[starts], "res_id")
    rows, poly, poly_seq = [], [], {"entity_id": [], "hetero": [], "mon_id": [], "num": []}
    for value in sorted(members):
        representative = chain_of_residue == members[value][0]
        kind = str(kinds[representative][0])
        if kind == _LIGAND_CHAIN:
            rows.append({"id": value, "type": _LIGAND_CHAIN, "pdbx_description": "."})
            continue
        residues = [name for name, keep in zip(names, representative.tolist(), strict=True) if keep]

        def wrapped(canonical: bool, residues: list[str] = residues, kind: str = kind) -> str:
            sequence = "".join(_one_letter(name, kind, canonical) for name in residues)
            return "\n".join(sequence[i : i + _SEQUENCE_WIDTH] for i in range(0, len(sequence), _SEQUENCE_WIDTH))

        rows.append({"id": value, "type": "polymer", "pdbx_description": "."})
        poly.append(
            {
                "entity_id": value,
                "type": kind,
                "nstd_linkage": "no",
                "nstd_monomer": "no" if set(residues) <= _STANDARD_MONOMERS else "yes",
                "pdbx_seq_one_letter_code": wrapped(False),
                "pdbx_seq_one_letter_code_can": wrapped(True),
                "pdbx_strand_id": ",".join(members[value]),
                "pdbx_target_identifier": "?",
            }
        )
        kept = int(representative.sum())
        poly_seq["entity_id"].extend([value] * kept)
        poly_seq["hetero"].extend(["n"] * kept)
        poly_seq["mon_id"].extend(name for name, keep in zip(names, representative.tolist(), strict=True) if keep)
        poly_seq["num"].extend(num[representative].tolist())
    if not poly:
        raise NotImplementedError("the design writer covers a design that holds at least one polymer chain")
    blocks = [_category("entity", {key: np.array([row[key] for row in rows]) for key in rows[0]})]
    if len(poly) == 1:
        blocks.append(_single("entity_poly", poly[0]))
    else:
        blocks.append(_category("entity_poly", {key: np.array([row[key] for row in poly]) for key in poly[0]}))
    blocks.append(_category("entity_poly_seq", {key: np.array(values) for key, values in poly_seq.items()}))
    return blocks


def _stated_components(structure: AnnotatedStructure) -> dict[str, Component]:
    """Return the components the structure states the chemistry of itself, by name.

    A ligand the request draws rather than names is in no dictionary, so the structure carries its
    ``chem_comp_atom`` and ``chem_comp_bond`` rows and they are the only source of its atoms and bonds.
    """
    categories = {_category_name(name): columns for name, columns in structure.categories.items()}
    atom_rows = categories.get("chem_comp_atom")
    if atom_rows is None or not _COMPONENT_ATOM_COLUMNS <= set(atom_rows):
        # A category of that name without the columns a component needs states no component; the writer derives
        # every component it writes from the dictionary instead, and such a category is dropped as upstream drops it.
        return {}
    bond_rows = categories.get("chem_comp_bond", {})
    stated: dict[str, Component] = {}
    for name in dict.fromkeys(atom_rows["comp_id"]):
        rows = [index for index, comp in enumerate(atom_rows["comp_id"]) if comp == name]
        atoms = tuple(
            ComponentAtom(
                name=str(atom_rows["atom_id"][index]),
                element=str(atom_rows["type_symbol"][index]),
                charge=int(atom_rows["charge"][index]),
                aromatic=atom_rows["pdbx_aromatic_flag"][index] == "Y",
                leaving=atom_rows["pdbx_leaving_atom_flag"][index] == "Y",
                ideal=tuple(float(atom_rows[column][index]) for column in _IDEAL_COLUMNS),
            )
            for index in rows
        )
        bonds = tuple(
            ComponentBond(
                atom_1=str(bond_rows["atom_id_1"][index]),
                atom_2=str(bond_rows["atom_id_2"][index]),
                order=str(bond_rows["value_order"][index]),
                aromatic=bond_rows["pdbx_aromatic_flag"][index] == "Y",
            )
            for index, comp in enumerate(bond_rows.get("comp_id", ()))
            if comp == name
        )
        stated[str(name)] = Component(str(name), "X", _NON_POLYMER, atoms, bonds)
    return stated


def _components(names: list[str], structure: AnnotatedStructure) -> list[Component]:
    """Return the component of each residue name present, in the order the upstream writer lists them.

    A standard amino acid comes from the table of the twenty, which a design writes whatever its input held. Any
    other residue is a ligand: its chemistry is the structure's own rows where it carries them, since upstream
    registers the rows a file states and prints those back, and the dictionary's otherwise.
    """
    stated = _stated_components(structure)
    components = []
    for name in sorted(set(names)):
        if name in ONE_LETTER:
            components.append(standard_component(name))
        else:
            components.append(stated.get(name) or dictionary_component(name))
    return components


def _chem_comp(components: list[Component], structure: AnnotatedStructure, starts: np.ndarray, names: list[str]) -> str:
    """Serialize ``_chem_comp``, one row per residue name present, in the order of the names.

    The type of a name is the ``chem_comp_type`` annotation on the first atom of its first residue when the
    structure carries one, and the dictionary's type otherwise. A residue that took a new name keeps the type of the
    residue it replaced, so the two can differ.
    """
    components = sorted(components, key=lambda component: component.name)
    count = len(components)
    types = []
    for component in components:
        if _CHEM_COMP_TYPE in structure.annotations:
            first_atom = starts[names.index(component.name)]
            types.append(str(structure.annotations[_CHEM_COMP_TYPE][first_atom]))
        else:
            types.append(component.chem_type)
    return _category(
        "chem_comp",
        {
            "id": np.array([c.name for c in components]),
            "name": np.array([c.name for c in components]),
            "type": np.array(types),
            "formula": np.full(count, "?"),
            "mon_nstd_parent_comp_id": np.full(count, "?"),
            "pdbx_synonyms": np.full(count, "?"),
            "formula_weight": np.full(count, "?"),
        },
    )


def _chem_comp_bond(components: list[Component]) -> str:
    """Serialize ``_chem_comp_bond``, the bonds of every residue present."""
    rows = [(c.name, b) for c in components for b in c.bonds]
    return _category(
        "chem_comp_bond",
        {
            "comp_id": np.array([name for name, _ in rows]),
            "atom_id_1": np.array([b.atom_1 for _, b in rows]),
            "atom_id_2": np.array([b.atom_2 for _, b in rows]),
            "value_order": np.array([b.order for _, b in rows]),
            "pdbx_aromatic_flag": np.array(["Y" if b.aromatic else "N" for _, b in rows]),
        },
    )


def _chem_comp_atom(components: list[Component]) -> str:
    """Serialize ``_chem_comp_atom``, the atoms and ideal geometry of every residue present.

    The ideal coordinates print as the double that holds the dictionary's single-precision value, which is how the
    upstream code reads them.
    """
    rows = [(c.name, a) for c in components for a in c.atoms]
    ideal = np.array([[float(np.float32(x)) for x in a.ideal] for _, a in rows])
    return _category(
        "chem_comp_atom",
        {
            "comp_id": np.array([name for name, _ in rows]),
            "atom_id": np.array([a.name for _, a in rows]),
            "type_symbol": np.array([a.element for _, a in rows]),
            "charge": np.array([a.charge for _, a in rows]).astype(str),
            "pdbx_aromatic_flag": np.array(["Y" if a.aromatic else "N" for _, a in rows]),
            "pdbx_leaving_atom_flag": np.array(["Y" if a.leaving else "N" for _, a in rows]),
            "pdbx_model_Cartn_x_ideal": ideal[:, 0].astype(str),
            "pdbx_model_Cartn_y_ideal": ideal[:, 1].astype(str),
            "pdbx_model_Cartn_z_ideal": ideal[:, 2].astype(str),
        },
    )


def _atom_site(structure: AnnotatedStructure, entity: np.ndarray) -> tuple[str, dict[str, np.ndarray]]:
    """Serialize ``_atom_site`` and return it with the multi-component annotations still to write."""
    count = structure.n_atoms
    given = structure.annotations
    not_extra = (*_OVERRIDABLE_COLUMNS, _CHEM_COMP_TYPE, _ATOM_ID, _B_FACTOR_DROPPED, _B_FACTOR_ABSENT, _CHAIN_TYPE)
    # The reader fills a missing column with NaNs. A caller can supply B factors after reading the file.
    omit_b_factor = _B_FACTOR_DROPPED in given or (
        _B_FACTOR_ABSENT in given and structure.b_factor.dtype.kind == "f" and np.isnan(structure.b_factor).all()
    )
    scalar = {name: value for name, value in given.items() if value.ndim == 1 and name not in not_extra}
    multi = {name: value for name, value in given.items() if value.ndim > 1 and name != _CHEM_COMP_TYPE}
    deep = {name: value.shape for name, value in multi.items() if value.ndim != 2}
    if deep:
        raise ValueError(f"an annotation holds at most two dimensions, the structure has {deep}")

    def standard(name: str, derived: np.ndarray) -> np.ndarray:
        return _strings(given[name], name) if name in given else derived

    atom_name = _strings(structure.atom_name, "atom_name")
    comp_id = _strings(structure.res_name, "res_name")
    asym_id = _strings(structure.chain_id, "chain_id")
    seq_id = _strings(structure.res_id, "res_id")
    ins_code = _strings(structure.ins_code, "ins_code")
    columns: dict[str, np.ndarray] = {
        "group_PDB": np.where(structure.hetero, "HETATM", "ATOM"),
        "type_symbol": _strings(structure.element, "element"),
        "label_atom_id": atom_name,
        "label_alt_id": standard("label_alt_id", np.full(count, ".")),
        "label_comp_id": comp_id,
        "label_asym_id": asym_id,
        "label_entity_id": standard("label_entity_id", entity),
        "label_seq_id": seq_id,
        "pdbx_PDB_ins_code": np.where(ins_code == "", ".", ins_code),
        "auth_seq_id": standard("auth_seq_id", seq_id),
        "auth_comp_id": standard("auth_comp_id", comp_id),
        "auth_asym_id": standard("auth_asym_id", asym_id),
        "auth_atom_id": standard("auth_atom_id", atom_name),
        **({"id": _strings(given[_ATOM_ID], _ATOM_ID)} if _ATOM_ID in given else {}),
        **({} if omit_b_factor else {"B_iso_or_equiv": _strings(structure.b_factor, "b_factor")}),
        "occupancy": _strings(structure.occupancy, "occupancy"),
        "pdbx_formal_charge": _formal_charges(given["pdbx_formal_charge"])
        if "pdbx_formal_charge" in given
        else np.full(count, "?"),
    }
    for name, value in scalar.items():
        columns[name] = _strings(value, name)
    columns["atom_array_index"] = standard("atom_array_index", np.arange(count).astype(str))
    rounded = np.round(structure.coord, 3)
    for axis, label in enumerate(("Cartn_x", "Cartn_y", "Cartn_z")):
        columns[label] = _strings(rounded[:, axis], label)
    columns["pdbx_PDB_model_num"] = standard("pdbx_PDB_model_num", np.full(count, "1"))
    if "id" not in columns:
        columns["id"] = standard("id", np.arange(1, count + 1).astype(str))
    return _category("atom_site", columns), multi


def _annotation_category(name: str, values: np.ndarray) -> str:
    """Serialize a multi-component annotation as the ``idx0``/``val<k>`` category the upstream code writes."""
    columns = {"idx0": np.arange(values.shape[0]).astype(str)}
    for k in range(values.shape[1]):
        columns[f"val{k}"] = _strings(values[:, k], name)
    return _category(name, columns)


def _category_name(name: str) -> str:
    """Return a category name without the leading underscore or trailing dot a PDBx tag has."""
    return name.removeprefix("_").removesuffix(".")


def _verbatim_category(name: str, columns: Mapping[str, list[str]]) -> str:
    """Serialize a category the structure carries as lists of strings."""
    return _category(
        _category_name(name),
        {column.rpartition(".")[2]: np.array(values, dtype=str) for column, values in columns.items()},
    )


_SEGMENT_LABEL = re.compile(r"\d+-\d+")
_SOURCE_COMPONENT = "annotation_src-component_1_residue"
_SOURCE_COMPONENT_PER_ATOM = "annotation_src-component_1_atom"
_INDEX = "condition_index_1_residue"
_COORDINATE = "condition_coordinate_1_atom"
_SEQUENCE = "condition_sequence_1_residue"


def _legacy_source_components(
    structure: AnnotatedStructure, labels: np.ndarray, input_structure: AnnotatedStructure | None
) -> np.ndarray:
    """Keep the legacy source label only if an original atom carries it into the output residue."""
    text = np.asarray(labels, dtype=str).copy()
    source_atoms: dict[str, set[str]] = {}
    if input_structure is not None:
        sources = input_structure.annotations.get(_SOURCE_COMPONENT)
        if sources is not None:
            for label, atom in zip(sources.tolist(), input_structure.atom_name.tolist(), strict=True):
                source_atoms.setdefault(label, set()).add(atom)

    starts = _residue_starts(structure)
    for start, stop in zip(starts, np.append(starts[1:], structure.n_atoms), strict=True):
        label = text[start]
        # The legacy writer broadcasts a retained atom's label to the residue. Newly inserted
        # atoms start with a dot, as do all atoms of a realized segment.
        if _SEGMENT_LABEL.fullmatch(label) or (
            label in source_atoms and source_atoms[label].isdisjoint(structure.atom_name[start:stop])
        ):
            text[start:stop] = "."
    return text


def legacy_design_annotations(
    structure: AnnotatedStructure, input_structure: AnnotatedStructure | None = None
) -> AnnotatedStructure:
    """Return a copy with the annotation conventions of older design files.

    The source component is named ``annotation_src-component_1_atom``. An input that states a condition through the
    legacy mask column (``mask_index_1_residue``, ``mask_coordinate_1_atom``) has that condition written out as the
    older release wrote it, with ``condition_index_1_residue`` after the sequence condition and an all-NaN
    ``condition_coordinate_1_atom`` when no coordinate is fixed.

    Args:
        structure: The generated structure.
        input_structure: The original input, if available, to recover legacy mask and column defaults.
    """
    legacy = input_structure.annotations if input_structure is not None else {}
    renamed: dict[str, np.ndarray] = {}
    for name, value in structure.annotations.items():
        if name == _SOURCE_COMPONENT:
            value = _legacy_source_components(structure, value, input_structure)
        renamed[_SOURCE_COMPONENT_PER_ATOM if name == _SOURCE_COMPONENT else name] = value
        if name == _SEQUENCE and _INDEX not in structure.annotations and "mask_index_1_residue" in legacy:
            renamed[_INDEX] = np.full(structure.n_atoms, True)
    if _INDEX not in renamed and "mask_index_1_residue" in legacy:
        # No sequence condition to follow: the index condition still states the legacy mask.
        renamed[_INDEX] = np.full(structure.n_atoms, True)
    if _B_FACTOR_ABSENT in legacy and _B_FACTOR_DROPPED not in renamed:
        renamed[_B_FACTOR_DROPPED] = np.ones(structure.n_atoms, dtype=bool)
        # A plain structure, which names no entities of its own the way a design file does: the older release numbers
        # them from zero by the order of the chain identifiers.
        if "label_entity_id" not in renamed:
            _, renamed["label_entity_id"] = np.unique(np.asarray(structure.chain_id, dtype=str), return_inverse=True)
    if _COORDINATE not in renamed and "mask_coordinate_1_atom" in legacy:
        # The coordinate condition is written before the other multi-component conditions.
        items = list(renamed.items())
        first = next((i for i, (_, value) in enumerate(items) if value.ndim > 1), len(items))
        items.insert(first, (_COORDINATE, np.full((structure.n_atoms, 3), np.nan)))
        renamed = dict(items)
    return dataclasses.replace(structure, annotations=renamed)


def design_cif_text(
    structure: AnnotatedStructure,
    *,
    entry_id: str = "design",
    author: str = "unknown_user",
    date: str | None = None,
    time: str | None = None,
    include_entities: bool = True,
) -> str:
    """Return a designed structure as annotated mmCIF text.

    Args:
        structure: Protein chains of standard amino acids, with its annotations. ``annotations`` may carry
            ``label_entity_id`` and ``pdbx_formal_charge``, which the file states per atom; other columns of the
            standard ``_atom_site`` layout are derived unless the structure supplies them under their name.
        entry_id: Name of the data block and the ``_entry.id`` value.
        author: ``_entry.author`` value.
        date: ``_entry.date`` value, such as ``2026-11-17``. Written only when given.
        time: ``_entry.time`` value, such as ``15:18:57``. Written only when given.
        include_entities: Write the entity categories in addition to the per-atom entity IDs.

    Returns:
        The file's text.

    Raises:
        ValueError: If ``entry_id`` is empty or holds whitespace, the structure has no atoms, or a column holds Python
            objects.
        NotImplementedError: If the structure holds a residue that is not one of the twenty standard amino acids.
    """
    if not entry_id or any(character.isspace() for character in entry_id):
        raise ValueError(f"entry_id names the data block, so it must be non-empty without whitespace, got {entry_id!r}")
    starts = _residue_starts(structure)
    names, entity = _check_scope(structure, starts)
    components = _components(names, structure)
    entry = {"id": entry_id, "author": author}
    if date is not None:
        entry["date"] = date
    if time is not None:
        entry["time"] = time
    # A design whose every residue is one atom holds no bond, so the upstream writer has no category to fill in
    # place and appends ``_chem_comp_bond`` at the end instead of writing it with the chemistry. A design of
    # placeholders alone is such a design: each of its tokens kept the one atom the request gave it.
    bonded = bool((np.diff(np.append(starts, structure.n_atoms)) > 1).any())
    atom_site, multi = _atom_site(structure, entity)
    blocks = [
        _single("entry", entry),
        *(_entity_categories(structure, starts, names, entity) if include_entities else []),
        _chem_comp(components, structure, starts, names),
        *(
            _verbatim_category(name, columns)
            for name, columns in structure.categories.items()
            if _category_name(name) == _STRUCT_CONN
        ),
        *([_chem_comp_bond(components)] if bonded else []),
        atom_site,
        *(
            _verbatim_category(name, columns)
            for name, columns in structure.categories.items()
            if _category_name(name) not in _DERIVED_CATEGORIES
            and _category_name(name) not in multi
            and _category_name(name) != _STRUCT_CONN
        ),
        *(_annotation_category(name, values) for name, values in multi.items()),
        _chem_comp_atom(components),
        *([] if bonded else [_chem_comp_bond(components)]),
    ]
    return f"data_{entry_id}\n#\n" + "".join(f"{block}#\n" for block in blocks)


def _entry_name(path: Path) -> str:
    """Name a data block after the file, without its compression suffix."""
    for suffix in (".zst", ".gz"):
        if path.name.endswith(suffix):
            return path.name.removesuffix(suffix)
    return path.name


def write_cif_text_atomic(text: str, path: str | os.PathLike[str]) -> Path:
    """Write mmCIF ``text`` to ``path`` atomically, compressing ``.gz`` or ``.zst`` by suffix."""
    target = Path(path)
    data = text.encode()
    if target.name.endswith(".zst"):
        with pipeline_extra():
            import pyarrow as pa

        data = pa.Codec("zstd", compression_level=3).compress(data, asbytes=True)
    elif target.name.endswith(".gz"):
        data = gzip.compress(data, compresslevel=9, mtime=0)
    target.parent.mkdir(parents=True, exist_ok=True)
    staged = target.with_name(f".{target.name}.{os.getpid()}.part")
    try:
        staged.write_bytes(data)
        staged.replace(target)
    finally:
        staged.unlink(missing_ok=True)
    return target


def write_design_cif(
    structure: AnnotatedStructure,
    path: str | os.PathLike[str],
    *,
    entry_id: str | None = None,
    author: str = "unknown_user",
    date: str | None = None,
    time: str | None = None,
) -> Path:
    """Write a designed structure as an annotated mmCIF file.

    The file is staged beside its target and moved into place, so a failed write leaves no partial file. A path that
    ends in ``.zst`` or ``.gz`` is compressed; the compressed bytes keep their suffix.

    Args:
        structure: The designed structure; see :func:`design_cif_text`.
        path: Output path ending in ``.cif``, ``.cif.gz`` or ``.cif.zst``. Missing directories are created.
        entry_id: Name of the data block. Defaults to the file name without its compression suffix.
        author: ``_entry.author`` value.
        date: ``_entry.date`` value, written only when given.
        time: ``_entry.time`` value, written only when given.

    Returns:
        The path written.

    Raises:
        ValueError: If the path does not end in ``.cif``, ``.cif.gz`` or ``.cif.zst``, or the structure is invalid.
        NotImplementedError: If the structure is out of scope; see :func:`design_cif_text`.
    """
    target = Path(path)
    plain = _entry_name(target)
    if not plain.endswith(".cif"):
        raise ValueError(f"the path must end in .cif, .cif.gz or .cif.zst, got {target.name!r}")
    text = design_cif_text(
        structure, entry_id=entry_id if entry_id is not None else plain, author=author, date=date, time=time
    )
    return write_cif_text_atomic(text, target)


__all__ = ["design_cif_text", "legacy_design_annotations", "write_cif_text_atomic", "write_design_cif"]
