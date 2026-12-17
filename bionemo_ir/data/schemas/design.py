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
"""Design inputs: the request a design workflow takes and the annotated structure it reads and writes.

An annotated structure is an mmCIF whose ``_atom_site`` loop carries extra columns that state what to
keep fixed and what to design, such as ``condition_sequence_1_residue``. A design workflow reads one,
realizes its expandable segments into tokens, featurizes it for the model, and writes the designed
structure back in the same form.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

#: Prefix for insertion mapping counts in a design's local metrics.
INSERTION_METRIC_FAMILY = "unindexed_insertion_mapping"


class DesignRequest(BaseModel):
    """One design problem: an annotated structure, or the shorthand for a single unconditioned chain.

    Exactly one of ``structure_path``, ``structure_text`` and ``length`` is set.

    Attributes:
        input_id: Unique name of the request; it names the output files.
        structure_path: Annotated mmCIF file (``.cif``, ``.cif.gz`` or ``.cif.zst``).
        structure_text: The same content as inline text.
        length: Shorthand for one protein chain of this many residues with no conditions.
        conditions: Conditions stated by selection expressions over the structure
            (see :func:`bionemo_ir.data.parsers.condition_spec.apply_condition_spec`); the reader applies them.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    input_id: str = Field(min_length=1, description="Unique name of the request; it names the output files.")
    structure_path: str | None = Field(default=None, description="Annotated mmCIF file (.cif, .cif.gz or .cif.zst).")
    structure_text: str | None = Field(default=None, description="The same content as inline mmCIF text.")
    length: int | None = Field(
        default=None, ge=1, description="Shorthand for one protein chain of this many residues with no conditions."
    )

    conditions: dict[str, dict] | None = Field(
        default=None, description="Conditions stated by selection expressions: name -> {'true': [{'select': ...}]}."
    )

    @model_validator(mode="after")
    def _exactly_one_source(self) -> DesignRequest:
        given = [name for name in ("structure_path", "structure_text", "length") if getattr(self, name) is not None]
        if len(given) != 1:
            raise ValueError(f"set exactly one of structure_path, structure_text and length, got {given or 'none'}")
        return self


@dataclass(frozen=True)
class AnnotatedStructure:
    """Atom-level arrays of an annotated mmCIF, in file order. No AtomWorks object is involved.

    Every per-atom array has ``n_atoms`` rows. ``annotations`` holds each other per-atom ``_atom_site``
    column (``condition_*``, ``annotation_*`` and so on) under its column name, typed as the file
    states it: ``bool``, integer, float or unicode. A coordinate is NaN where it is unresolved.

    Attributes:
        chain_id: Chain of each atom.
        res_id: Residue number of each atom.
        ins_code: Insertion code of each atom; empty when none.
        res_name: Residue name of each atom, such as ``SER``, ``<M>`` for a designable residue, or ``100-100``
            for an expandable segment that is not realized yet.
        atom_name: Atom name of each atom.
        element: Element symbol of each atom.
        coord: Coordinates in ångströms, ``[n_atoms, 3]``.
        hetero: Whether the atom belongs to a ``HETATM`` record.
        occupancy: Occupancy of each atom.
        b_factor: B factor of each atom.
        annotations: Every other per-atom column, by name. A multi-component column, such as
            ``condition_coordinate_1_atom``, is a ``[n_atoms, k]`` array.
        categories: Every other mmCIF category, verbatim, as ``{category: {column: values}}``.
        source: Where the structure came from, for provenance.
    """

    chain_id: np.ndarray
    res_id: np.ndarray
    ins_code: np.ndarray
    res_name: np.ndarray
    atom_name: np.ndarray
    element: np.ndarray
    coord: np.ndarray
    hetero: np.ndarray
    occupancy: np.ndarray
    b_factor: np.ndarray
    annotations: dict[str, np.ndarray] = field(default_factory=dict)
    categories: dict[str, dict[str, list[str]]] = field(default_factory=dict)
    source: str = ""

    def __post_init__(self) -> None:
        count = self.coord.shape[0]
        if self.coord.ndim != 2 or self.coord.shape[1] != 3:
            raise ValueError(f"coord must have shape [n_atoms, 3], got {tuple(self.coord.shape)}")
        columns = {
            "chain_id": self.chain_id,
            "res_id": self.res_id,
            "ins_code": self.ins_code,
            "res_name": self.res_name,
            "atom_name": self.atom_name,
            "element": self.element,
            "hetero": self.hetero,
            "occupancy": self.occupancy,
            "b_factor": self.b_factor,
            **self.annotations,
        }
        wrong = {name: tuple(array.shape) for name, array in columns.items() if array.shape[0] != count}
        if wrong:
            raise ValueError(f"every per-atom array needs {count} rows, got {wrong}")

    @property
    def n_atoms(self) -> int:
        """Return the number of atoms."""
        return int(self.coord.shape[0])

    def formal_charges(self) -> np.ndarray:
        """Return integer charges from the numeric annotation, the mmCIF column, or component defaults."""
        numbers = self.annotations.get("charge")
        if numbers is None:
            numbers = self.annotations.get("pdbx_formal_charge")
        if numbers is None:
            from bionemo_ir.data.schemas.amino_acid_components import default_formal_charges

            return default_formal_charges(self.res_name, self.atom_name)
        if numbers.dtype.kind in "USO":
            text = numbers.astype(str)
            numbers = np.where(np.isin(text, ("?", ".", "")), "0", text)
        elif numbers.dtype.kind == "f":
            numbers = np.where(np.isfinite(numbers), numbers, 0)
        return numbers.astype(np.int64, copy=False)


def numeric_annotation(values: np.ndarray | None, *, missing: float) -> np.ndarray | None:
    """Read a numeric annotation from an annotated structure or a Biotite array.

    Args:
        values: Numeric values or text from an extra CIF column.
        missing: Replacement for non-finite numbers, empty strings and the CIF markers ``.`` and ``?``.

    Returns:
        Numeric values with missing entries replaced, or ``None`` for an absent or malformed column.
    """
    if values is None or values.dtype.kind in "iub":
        return values
    if values.dtype.kind in "USO":
        try:
            text = np.char.strip(values.astype(str))
            values = np.where(np.isin(text, ("", ".", "?")), "nan", text).astype(np.float64)
        except ValueError:
            return None
    if values.dtype.kind != "f":
        return None
    finite = np.isfinite(values)
    return values if finite.all() else np.where(finite, values, missing)


def residue_starts(chain_id: np.ndarray, res_id: np.ndarray, ins_code: np.ndarray, res_name: np.ndarray) -> np.ndarray:
    """Return the index of the first atom of every residue, for atoms in file order.

    A new residue starts where its identity changes: its chain, number, insertion code or name. The columns
    come either from an :class:`AnnotatedStructure` or from a Biotite ``AtomArray``, which name them alike.

    Args:
        chain_id: Chain of each atom.
        res_id: Residue number of each atom.
        ins_code: Insertion code of each atom.
        res_name: Residue name of each atom.

    Returns:
        The first atom index of each residue; empty for no atoms.
    """
    count = len(chain_id)
    if count == 0:
        return np.zeros(0, dtype=np.int64)
    changed = np.zeros(count, dtype=bool)
    changed[0] = True
    for values in (chain_id, res_id, ins_code, res_name):
        changed[1:] |= values[1:] != values[:-1]
    return np.flatnonzero(changed)


def is_annotated_or_atom_array(value: object) -> bool:
    """Return whether ``value`` is an :class:`AnnotatedStructure` or a Biotite ``AtomArray``.

    Checks ``biotite.structure.AtomArray`` through ``sys.modules`` so callers do not import Biotite just to test an
    object: an ``AtomArray`` instance cannot exist unless ``biotite.structure`` is already loaded, and an
    ``AtomArrayStack`` returns ``False``.
    """
    if isinstance(value, AnnotatedStructure):
        return True
    atom_array = getattr(sys.modules.get("biotite.structure"), "AtomArray", None)
    return atom_array is not None and isinstance(value, atom_array)


__all__ = [
    "INSERTION_METRIC_FAMILY",
    "AnnotatedStructure",
    "DesignRequest",
    "is_annotated_or_atom_array",
    "numeric_annotation",
    "residue_starts",
]
