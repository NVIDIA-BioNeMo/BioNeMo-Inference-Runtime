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
"""Read an annotated mmCIF into an :class:`~bionemo_ir.data.schemas.design.AnnotatedStructure` and realize its segments.

An annotated mmCIF is an ordinary mmCIF whose ``_atom_site`` loop carries extra per-atom columns, such as
``condition_sequence_1_residue``, and whose multi-component columns, such as ``condition_coordinate_1_atom``, sit in
categories of their own. :func:`read_annotated_structure` keeps everything the file says. :func:`realize_segments`
turns an expandable segment, a residue named ``min-max`` that stands for a stretch of unknown length, into that many
placeholder residues, which is the step the design model needs before it can featurize an input.

How a file maps onto :class:`AnnotatedStructure`:

* The typed fields come from the label columns, as the upstream design code reads them: ``label_asym_id`` is the chain,
  ``label_seq_id`` the residue number, ``label_comp_id`` the residue name and ``label_atom_id`` the atom name. A column
  falls back to its ``auth_*`` twin when the label column is absent, and an atom whose ``label_seq_id`` is ``.`` or
  ``?``, such as a ligand or a water, takes its ``auth_seq_id``. ``type_symbol`` is the element, ``group_PDB`` the
  hetero flag, ``pdbx_PDB_ins_code`` the insertion code (empty for ``.`` and ``?``), ``occupancy`` and
  ``B_iso_or_equiv`` the floats of the same name, and ``Cartn_x``, ``Cartn_y`` and ``Cartn_z`` the float32 coordinates.
* Every other ``_atom_site`` column lands in ``annotations`` under its own name, including the ``auth_*`` columns that
  did not supply a typed field, ``id``, ``label_alt_id``, ``label_entity_id`` and ``pdbx_formal_charge``.
* A category made of ``idx0`` and ``val0`` to ``val<k>`` columns is a multi-component per-atom annotation. It lands in
  ``annotations`` under the category name, scattered by ``idx0``: an ``[n_atoms]`` array for one ``val`` column and
  ``[n_atoms, k + 1]`` for more. An atom the category does not list holds ``nan`` in a float column and the default of
  the annotation in an integer or boolean one, as upstream fills it; a sparse column of an annotation with no known
  default raises.
* Every other category lands in ``categories`` without its leading underscore, as ``{column: [text, ...]}``. The text of
  a value has its quotes and ``;`` delimiters removed. ``.`` and ``?`` stay as written.

A column of values is typed the way the file states it. A column of ``True`` and ``False`` is ``bool``. A column of
integers is ``int64``. A column of numbers is ``float64`` with ``nan`` for ``.``, ``?`` and ``nan``. Anything else is
unicode, with ``.`` and ``?`` kept as written, so ``annotation_src-component_1_atom`` reads ``.`` where the file does.
One column is read by its meaning: ``pdbx_formal_charge`` is ``int64`` and ``?`` counts as zero charge.
"""

from __future__ import annotations

import gzip
import os
import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from bionemo_ir._extras import pipeline_extra
from bionemo_ir.data.schemas.design import AnnotatedStructure

with pipeline_extra():
    from gemmi import cif

#: Residue name of a realized expandable-segment placeholder, and of a residue the model designs.
MASKED = "<M>"

_SEG_MIN = "annotation_expsegmin_1_residue"
_SEG_MAX = "annotation_expsegmax_1_residue"
_SRC_COMPONENT = "annotation_src-component_1_residue"
_SRC_COMPONENT_ALIAS = "annotation_src-component_1_atom"
_UNKNOWN_ELEMENT = "X"

# Coordinates need NaN for missing rows even when every listed value is written as an integer.
_COORDINATE_COLUMNS = {
    "condition_coordinate_1_atom",
    "condition_InternalCoordinate_1_atom",
    "condition_ChainCentroid_1_chain",
    "condition_ChainCentroid_1_atom",
}

#: Categories a realized segment makes stale, because they list the residues the segment stood for.
_RESIDUE_LISTING_CATEGORIES = ("entity_poly", "entity_poly_seq")

#: What an atom holds that a sparse category does not list, for the integer and boolean annotations a design input
#: states sparsely. Each is the default of the annotation upstream, which scatters the listed rows into it.
_UNLISTED_VALUE: dict[str, bool | int] = {
    "atomize": False,
    "is_unindexed_insertion": False,
    "annotation_src-index-group_1_atom": -1,
    "condition_n-terminus_1_residue": True,
    "condition_c-terminus_1_residue": True,
    "condition_index_1_residue": True,
    "condition_hotspot_1_atom": False,
    "condition_pistack_1_atom": False,
    "condition_hydrophobic_1_atom": False,
    "condition_CoordinateGroup_1_atom": -1,
    **{
        f"condition_{name}": 0
        for name in (
            "rasa-binned_1_atom",
            "hbond_1_atom",
            "pication_1_atom",
            "saltbridge_1_atom",
            "metal-coord_1_atom",
            "secondary-structure_1_residue",
            "na-ss-state_1_residue",
        )
    },
}

_INT = re.compile(r"[+-]?[0-9]+")
_FLOAT = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|[+-]?(?:nan|inf|infinity)", re.IGNORECASE)
_NULL = frozenset({".", "?"})
_GZIP_MAGIC = b"\x1f\x8b"
_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"

#: The annotated mmCIF a request for ``length`` residues stands for: one segment, no condition. The ``_entry``
#: category and the benchmark bookkeeping a hand-written file may carry are left out, as they describe a file.
_UNCONDITIONAL_TEMPLATE = """\
data_unconditional
#
_atom_site.group_PDB                         HETATM
_atom_site.type_symbol                       X
_atom_site.label_atom_id                     UNK
_atom_site.label_alt_id                      .
_atom_site.label_comp_id                     {name}
_atom_site.label_asym_id                     A
_atom_site.label_entity_id                   0
_atom_site.label_seq_id                      1
_atom_site.pdbx_PDB_ins_code                 .
_atom_site.auth_seq_id                       1
_atom_site.auth_comp_id                      {name}
_atom_site.auth_asym_id                      A
_atom_site.auth_atom_id                      UNK
_atom_site.B_iso_or_equiv                    nan
_atom_site.occupancy                         0.0
_atom_site.pdbx_formal_charge                ?
_atom_site.Cartn_x                           nan
_atom_site.Cartn_y                           nan
_atom_site.Cartn_z                           nan
_atom_site.pdbx_PDB_model_num                1
_atom_site.id                                1
_atom_site.annotation_expsegmin_1_residue    {length}
_atom_site.annotation_expsegmax_1_residue    {length}
_atom_site.condition_sequence_1_residue      <M>
_atom_site.condition_index_1_residue         True
_atom_site.annotation_src-component_1_atom   .
_atom_site.condition_hbond_1_atom            0
_atom_site.condition_index-group_1_token     0
_atom_site.atom_array_index                  0
#
_condition_coordinate_1_atom.idx0   0
_condition_coordinate_1_atom.val0   nan
_condition_coordinate_1_atom.val1   nan
_condition_coordinate_1_atom.val2   nan
#
_entity.id                 0
_entity.type               polymer
_entity.pdbx_description   .
#
_entity_poly.entity_id                      0
_entity_poly.type                           polypeptide(L)
_entity_poly.nstd_linkage                   no
_entity_poly.nstd_monomer                   yes
_entity_poly.pdbx_seq_one_letter_code       X
_entity_poly.pdbx_seq_one_letter_code_can   X
_entity_poly.pdbx_strand_id                 A
_entity_poly.pdbx_target_identifier         ?
#
_entity_poly_seq.entity_id   0
_entity_poly_seq.hetero      n
_entity_poly_seq.mon_id      {name}
_entity_poly_seq.num         1
#
_chem_comp.id                        {name}
_chem_comp.name                      {name}
_chem_comp.type                      NON-POLYMER
_chem_comp.formula                   ?
_chem_comp.mon_nstd_parent_comp_id   ?
_chem_comp.pdbx_synonyms             ?
_chem_comp.formula_weight            ?
#
_chem_comp_atom.comp_id                    {name}
_chem_comp_atom.atom_id                    UNK
_chem_comp_atom.type_symbol                X
_chem_comp_atom.charge                     0
_chem_comp_atom.pdbx_aromatic_flag         N
_chem_comp_atom.pdbx_leaving_atom_flag     N
_chem_comp_atom.pdbx_model_Cartn_x_ideal   nan
_chem_comp_atom.pdbx_model_Cartn_y_ideal   nan
_chem_comp_atom.pdbx_model_Cartn_z_ideal   nan
#
"""

#: Typed fields and the columns they come from, label column first.
_CHAIN_COLUMNS = ("label_asym_id", "auth_asym_id")
_RES_ID_COLUMNS = ("label_seq_id", "auth_seq_id")
_RES_NAME_COLUMNS = ("label_comp_id", "auth_comp_id")
_ATOM_NAME_COLUMNS = ("label_atom_id", "auth_atom_id")
_AXES = ("Cartn_x", "Cartn_y", "Cartn_z")


def read_annotated_structure(source: str | os.PathLike[str] | bytes) -> AnnotatedStructure:
    """Read an annotated mmCIF.

    The mapping of columns to fields, and the typing of values, are described in the module docstring.

    Args:
        source: A path ending in ``.cif``, ``.cif.gz`` or ``.cif.zst``, the text of a file, or its bytes, which may be
            gzip or zstd compressed. A string holding a line break is text; any other string is a path.

    Returns:
        The structure, with atoms in file order and ``source`` set to the path, ``<text>`` or ``<bytes>``.

    Raises:
        ValueError: The text is not a single-block mmCIF, has no ``_atom_site`` atoms, or holds a value the typed
            fields cannot take, such as a coordinate that is not a number.
        NotImplementedError: The file holds more than one model, which the design workflows do not take.
    """
    text, origin = _load_text(source)
    try:
        document = cif.read_string(text)
    except ValueError as error:
        raise ValueError(f"{origin}: not a valid mmCIF: {error}") from error
    if len(document) != 1:
        raise ValueError(f"{origin}: expected one data block, found {len(document)}")
    return _structure_from_block(document.sole_block(), origin)


def unconditional_structure(length: int) -> AnnotatedStructure:
    """Return the structure that ``DesignRequest(length=length)`` stands for.

    It is one expandable segment of exactly ``length`` residues on chain ``A`` with no condition, the same atoms,
    annotations and entity categories as the benchmark input that names ``length-length`` as its only residue. It has no
    ``entry`` category, because that one describes a file.

    Args:
        length: Number of residues to design, at least 1.

    Returns:
        The structure to realize and design from noise.

    Raises:
        ValueError: ``length`` is below 1.
    """
    if length < 1:
        raise ValueError(f"length must be at least 1, got {length}")
    text = _UNCONDITIONAL_TEMPLATE.format(name=f"{length}-{length}", length=length)
    return _structure_from_block(cif.read_string(text).sole_block(), f"<unconditional length={length}>")


def has_segments(structure: AnnotatedStructure) -> bool:
    """Return whether :func:`realize_segments` has a segment to expand, which is when upstream draws a length."""
    if _SEG_MIN not in structure.annotations and _SEG_MAX not in structure.annotations:
        return False
    low, _ = _segment_bounds(structure)
    return bool(((low != -1) & (structure.res_name != MASKED)).any())


def realize_segments(
    structure: AnnotatedStructure, rng: np.random.Generator | None = None, *, draw_fixed: bool = False
) -> AnnotatedStructure:
    """Expand every expandable segment of a structure into placeholder residues, and label every residue's source.

    The upstream design code does the same two things in this order. First each residue gets a source label in
    ``annotation_src-component_1_residue``: ``min-max`` for a segment, else the chain and residue number, as in ``A17``.
    Then a segment of ``min-max`` becomes ``n`` residues of one atom each, where ``n`` is ``min`` if ``min`` equals
    ``max`` and ``rng.integers(min, max + 1)`` otherwise. A placeholder copies every column of the segment atom except:
    its residue name is ``<M>`` and its element ``X``; and its residue number counts up from the segment's own, as
    upstream numbers it. Its coordinate stays NaN. The categories that list the residues of the structure,
    ``entity_poly`` and ``entity_poly_seq``, no longer describe it and are dropped; the others are kept.
    ``chem_comp``, ``chem_comp_atom`` and ``chem_comp_bond`` state the chemistry of a component rather than the
    residues of the structure, so they survive. They are the only statement a file makes of a ligand's atoms, bonds
    and component type, and a design states the same chemistry back.

    A structure may hold several segments, each beside explicit residues, as the benchmark inputs do. A segment is one
    atom standing for a whole residue. Realizing one of ``n`` residues pushes the residue numbers of every later atom of
    its chain up by ``n - 1``, which is how upstream renumbers them, so the chain stays consecutive. A segment whose
    ``min`` is zero can realize as no residue at all, and then only leaves the structure. Three columns that
    count rather than describe follow the new atoms: ``atom_array_index`` is the index in the array again, a placeholder
    takes an ``id`` above every ``id`` the file states, and a placeholder's ``auth_seq_id`` is its own residue number.
    The atoms of an explicit residue keep the ``id`` and ``auth_seq_id`` the file gives them.

    A fixed length needs no random draw, and none is made. Segments that need one are drawn in file order. The upstream
    design code draws a range from a generator it seeds from the legacy global NumPy stream:
    ``numpy.random.default_rng(numpy.random.randint(0, 2**32))`` called at the start of each structure, after whatever
    the dataset pipeline drew before it. This function takes the generator explicitly, so
    ``realize_segments(s, numpy.random.default_rng(numpy.random.RandomState(seed).randint(0, 2**32)))`` gives the length
    the upstream code gives for the first structure of a run seeded ``seed``, and no other draw order is reproduced.
    Upstream draws for a fixed-length segment too, so a structure that mixes fixed and range segments draws in another
    order than upstream does, unless ``draw_fixed`` makes every segment draw, which reproduces the order.

    Args:
        structure: A structure read by :func:`read_annotated_structure` or built by :func:`unconditional_structure`.
        rng: Generator that draws the length of a segment whose ``min`` differs from its ``max``.
        draw_fixed: Also draw for a segment whose ``min`` equals its ``max``, discarding the value, as upstream does.

    Returns:
        A new structure. One with no segment comes back with its source labels set and nothing else changed.

    Raises:
        ValueError: A segment states a negative ``min`` or a ``max`` below its ``min``, ``rng`` is missing for a range,
            or a segment is not one atom standing alone as its residue.
    """
    if _SEG_MIN in structure.annotations or _SEG_MAX in structure.annotations:
        low, high = _segment_bounds(structure)
    else:
        low = high = np.full(structure.n_atoms, -1, dtype=np.int64)
    sentinel = (low != -1) & (structure.res_name != MASKED)
    labels = _source_labels(structure, low, high)
    if not sentinel.any():
        return _with_labels(structure, labels)
    _check_segments_stand_alone(structure, sentinel)
    lengths = _segment_lengths(structure, low, high, sentinel, rng, draw_fixed)
    return _expand_segments(_with_labels(structure, labels), sentinel, lengths)


def _load_text(source: str | os.PathLike[str] | bytes) -> tuple[str, str]:
    """Return the text of ``source`` and a short name for error messages."""
    if isinstance(source, bytes):
        return _decode(source, "<bytes>"), "<bytes>"
    if isinstance(source, str) and "\n" in source:
        return source, "<text>"
    path = Path(source)
    name = path.name
    if name.endswith(".bcif"):
        raise ValueError(f"{path}: binary CIF is not supported")
    return _decode(path.read_bytes(), str(path)), str(path)


def _decode(data: bytes, origin: str) -> str:
    """Decompress ``data`` when its magic number says gzip or zstd, and decode it as UTF-8."""
    if data.startswith(_GZIP_MAGIC):
        data = gzip.decompress(data)
    elif data.startswith(_ZSTD_MAGIC):
        data = _decompress_zstd(data)
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"{origin}: not UTF-8 text: {error}") from error


def _decompress_zstd(data: bytes) -> bytes:
    """Decompress a zstd frame."""
    with pipeline_extra():
        import pyarrow as pa

    with pa.input_stream(pa.py_buffer(data), compression="zstd") as stream:
        return stream.read()


#: Flag conditions that the older dialect states by their mask alone, as upstream's condition aliases do.
_MASK_IS_CONDITION = ("hotspot", "pistack", "hydrophobic")


def _legacy_conditions(annotations: dict[str, np.ndarray], coord: np.ndarray, res_name: np.ndarray) -> None:
    """State the conditions an older file gives through ``mask_<condition>`` columns as ``condition_<condition>`` ones.

    The older dialect marks an atom whose condition applies with a ``True`` mask and states the condition itself in
    the atom's own fields: the residue name is the sequence condition, and the coordinate is the coordinate condition. A
    flag condition (hotspot, pi-stack, hydrophobic) has no value beyond the mask, so the mask is the condition.
    An explicit condition takes precedence over its mask. Preserve an index mask even when every residue is indexed,
    since upstream also exports that column on the restored structure.
    """

    def mask(name: str) -> np.ndarray | None:
        value = annotations.get(name)
        if value is None or value.ndim != 1:
            return None
        return np.asarray([str(item).lower() in ("true", "1") for item in value.tolist()], dtype=bool)

    fixed = mask("mask_coordinate_1_atom")
    if fixed is not None and fixed.any() and "condition_coordinate_1_atom" not in annotations:
        values = np.where(fixed[:, None], coord, np.nan)
        annotations["condition_coordinate_1_atom"] = values.astype(np.float64)
    named = mask("mask_sequence_1_residue")
    if named is not None and named.any() and "condition_sequence_1_residue" not in annotations:
        annotations["condition_sequence_1_residue"] = np.where(named, res_name, MASKED).astype(str)
    indexed = mask("mask_index_1_residue")
    if indexed is not None and "condition_index_1_residue" not in annotations:
        annotations["condition_index_1_residue"] = indexed
    for kind in _MASK_IS_CONDITION:
        flagged = mask(f"mask_{kind}_1_atom")
        if flagged is not None and flagged.any() and f"condition_{kind}_1_atom" not in annotations:
            annotations[f"condition_{kind}_1_atom"] = flagged


def _structure_from_block(block: cif.Block, origin: str) -> AnnotatedStructure:
    """Build the structure a data block holds."""
    columns = block.get_mmcif_category("_atom_site.", raw=True)
    if not columns:
        raise ValueError(f"{origin}: the file has no _atom_site atoms")
    count = len(next(iter(columns.values())))
    models = set(columns.get("pdbx_PDB_model_num", ()))
    if len(models) > 1:
        raise NotImplementedError(f"{origin}: the file holds {len(models)} models; only one is supported")

    used: set[str] = set()
    chain_id = _text_field(columns, _CHAIN_COLUMNS, used, origin)
    res_id = _residue_numbers(columns, used, origin)
    res_name = _text_field(columns, _RES_NAME_COLUMNS, used, origin)
    atom_name = _text_field(columns, _ATOM_NAME_COLUMNS, used, origin)
    element = _text_field(columns, ("type_symbol",), used, origin)
    ins_code = _ins_code(columns, count)
    used.add("pdbx_PDB_ins_code")
    hetero = np.array([token == "HETATM" for token in columns["group_PDB"]]) if "group_PDB" in columns else None
    used.add("group_PDB")
    occupancy = _float_field(columns, "occupancy", 1.0, count, origin)
    b_factor = _float_field(columns, "B_iso_or_equiv", np.nan, count, origin)
    used.update({"occupancy", "B_iso_or_equiv"})
    coord = np.stack([_float_array(_need(columns, axis, origin), axis, origin) for axis in _AXES], axis=1)
    used.update(_AXES)

    annotations: dict[str, np.ndarray] = {}
    for name, tokens in columns.items():
        if name not in used:
            annotations[name] = _charge(tokens, origin) if name == "pdbx_formal_charge" else _typed_column(tokens)

    categories: dict[str, dict[str, list[str]]] = {}
    for category in _category_names(block):
        if category == "atom_site":
            continue
        values = block.get_mmcif_category(f"_{category}.", raw=True)
        if _is_multi_component(values):
            annotations[category] = _multi_component(category, values, count, origin)
        else:
            categories[category] = {column: [_text(token) for token in tokens] for column, tokens in values.items()}

    # Legacy masks take their targets from the stored coordinates, including their float32 rounding.
    coord = coord.astype(np.float32)
    _legacy_conditions(annotations, coord, res_name)
    if "B_iso_or_equiv" not in columns:
        # Not a column of the file, so a host that writes files as the file it read does can leave it out too.
        annotations["b_factor_absent"] = np.ones(count, dtype=bool)
    return AnnotatedStructure(
        chain_id=chain_id,
        res_id=res_id,
        ins_code=ins_code,
        res_name=res_name,
        atom_name=atom_name,
        element=element,
        coord=coord,
        hetero=hetero if hetero is not None else np.zeros(count, dtype=bool),
        occupancy=occupancy,
        b_factor=b_factor,
        annotations=annotations,
        categories=categories,
        source=origin,
    )


def _text(token: str) -> str:
    """Return the text of a raw token: its quotes and ``;`` delimiters removed, ``.`` and ``?`` as written."""
    return token if token in _NULL else cif.as_string(token)


def _need(columns: Mapping[str, list[str]], name: str, origin: str) -> list[str]:
    """Return a column the structure cannot do without."""
    if name not in columns:
        raise ValueError(f"{origin}: _atom_site.{name} is missing")
    return columns[name]


def _pick(columns: Mapping[str, list[str]], names: tuple[str, ...], used: set[str], origin: str) -> list[str]:
    """Return the first of ``names`` that the file holds and mark it as consumed."""
    for name in names:
        if name in columns:
            used.add(name)
            return columns[name]
    raise ValueError(f"{origin}: _atom_site.{' or _atom_site.'.join(names)} is missing")


def _text_field(columns: Mapping[str, list[str]], names: tuple[str, ...], used: set[str], origin: str) -> np.ndarray:
    return np.array([_text(token) for token in _pick(columns, names, used, origin)], dtype=str)


def _residue_numbers(columns: Mapping[str, list[str]], used: set[str], origin: str) -> np.ndarray:
    """Return the residue numbers: ``label_seq_id``, with ``auth_seq_id`` for an atom whose label is ``.`` or ``?``.

    A polymer atom has a label sequence number and a ligand or water does not, so a file that holds both reads, and the
    featurizer then rejects the atoms that are not protein residues.
    """
    primary = next((name for name in _RES_ID_COLUMNS if name in columns), None)
    if primary is None:
        raise ValueError(f"{origin}: _atom_site.{' or _atom_site.'.join(_RES_ID_COLUMNS)} is missing")
    used.add(primary)
    tokens = list(columns[primary])
    if primary == "label_seq_id" and "auth_seq_id" in columns:
        tokens = [auth if token in _NULL else token for token, auth in zip(tokens, columns["auth_seq_id"], strict=True)]
    bad = {token for token in set(tokens) if _INT.fullmatch(token) is None}
    if bad:
        raise ValueError(f"{origin}: residue numbers must be integers, got {sorted(bad)[:3]}")
    return np.array([int(token) for token in tokens], dtype=np.int64)


def _ins_code(columns: Mapping[str, list[str]], count: int) -> np.ndarray:
    if "pdbx_PDB_ins_code" not in columns:
        return np.full(count, "", dtype="<U1")
    return np.array(["" if token in _NULL else _text(token) for token in columns["pdbx_PDB_ins_code"]], dtype=str)


def _float_field(columns: Mapping[str, list[str]], name: str, default: float, count: int, origin: str) -> np.ndarray:
    if name not in columns:
        return np.full(count, default, dtype=np.float64)
    return _float_array(columns[name], name, origin)


def _float_array(tokens: list[str], name: str, origin: str, *, category: str = "atom_site") -> np.ndarray:
    """Parse a column that must be numbers; ``.`` and ``?`` read as NaN."""
    parsed: dict[str, float] = {}
    for token in set(tokens):
        if token in _NULL:
            parsed[token] = np.nan
        elif _FLOAT.fullmatch(token):
            parsed[token] = float(token)
        else:
            raise ValueError(f"{origin}: _{category}.{name} holds {token!r}, which is not a number")
    return np.array([parsed[token] for token in tokens], dtype=np.float64)


def _charge(tokens: list[str], origin: str) -> np.ndarray:
    """Parse ``pdbx_formal_charge``: signed integers, with ``.`` and ``?`` meaning no charge."""
    bad = {token for token in set(tokens) if token not in _NULL and _INT.fullmatch(token) is None}
    if bad:
        raise ValueError(f"{origin}: _atom_site.pdbx_formal_charge holds {sorted(bad)[:3]}, which are not integers")
    return np.array([0 if token in _NULL else int(token) for token in tokens], dtype=np.int64)


def _kind(token: str) -> str:
    """Classify a raw token as ``null``, ``bool``, ``int``, ``float`` or ``str``; a quoted token is a string."""
    if token in _NULL:
        return "null"
    if token[:1] in ("'", '"', ";"):
        return "str"
    if token in ("True", "False"):
        return "bool"
    if _INT.fullmatch(token):
        return "int"
    if _FLOAT.fullmatch(token):
        return "float"
    return "str"


def _typed_column(tokens: list[str]) -> np.ndarray:
    """Type a column of raw tokens the way the file states it."""
    kinds = {token: _kind(token) for token in set(tokens)}
    present = set(kinds.values()) - {"null"}
    has_null = "null" in kinds.values()
    if present == {"bool"} and not has_null:
        return np.array([token == "True" for token in tokens], dtype=bool)
    if present == {"int"} and not has_null:
        return np.array([int(token) for token in tokens], dtype=np.int64)
    if present and present <= {"int", "float"}:
        return np.array([np.nan if kinds[token] == "null" else float(token) for token in tokens], dtype=np.float64)
    return np.array([_text(token) for token in tokens], dtype=str)


def _category_names(block: cif.Block) -> list[str]:
    """Return the categories of a block in file order, without the leading underscore."""
    names: dict[str, None] = {}
    for item in block:
        tags = [item.pair[0]] if item.pair else (list(item.loop.tags) if item.loop else [])
        for tag in tags:
            category, dot, _ = tag.partition(".")
            if not dot:
                raise ValueError(f"{tag!r} is not a category item: expected _category.column")
            names[category.removeprefix("_")] = None
    return list(names)


def _is_multi_component(values: Mapping[str, list[str]]) -> bool:
    """Whether a category is ``idx0`` plus ``val0`` to ``val<k>``: a per-atom annotation with several components."""
    if "idx0" not in values or "val0" not in values:
        return False
    return all(name == "idx0" or re.fullmatch(r"val[0-9]+", name) for name in values)


def _is_boolean_category(category: str) -> bool:
    """Whether upstream types a category as boolean: a legacy mask, or an annotation whose default is a bool."""
    return category.startswith("mask_") or isinstance(_UNLISTED_VALUE.get(category), bool)


def _boolean_column(tokens: list[str]) -> np.ndarray:
    """Read a column of a boolean category as upstream does: a value is true only when it is written ``True``.

    Upstream types the column from the annotation and compares the text of each value with ``True``, so the ``1`` of
    a file that marks atoms with integers reads as false, and the annotation holds nothing. The inputs that state a
    mask or ``atomize`` that way are served on that reading, so this reader matches it rather than choose another.
    """
    return np.array([token == "True" for token in tokens], dtype=bool)


def _unlisted_value(category: str) -> bool | int | None:
    """Return what an atom holds that a sparse integer or boolean category does not list, or ``None`` if unknown.

    Upstream scatters the listed rows into the annotation's own default, and the default is a fact about the
    annotation, not about the file, so it is stated here for each one that a design input gives sparsely. A float
    column has no such table: its gap is ``nan``.
    """
    if category.startswith("mask_"):
        return False  # a legacy mask marks the atoms its condition applies to
    return _UNLISTED_VALUE.get(category)


def _multi_component(category: str, values: Mapping[str, list[str]], count: int, origin: str) -> np.ndarray:
    """Scatter the ``val`` columns of a category into an array by its ``idx0`` column.

    The array is ``[n_atoms]`` for one ``val`` column and ``[n_atoms, k]`` for ``k`` of them, as upstream reads it.
    """
    names = [name for name in values if name != "idx0"]
    if names != [f"val{k}" for k in range(len(names))]:
        raise ValueError(f"{origin}: _{category} must hold idx0 and val0 to val<k> in order, got {list(values)}")
    index = _typed_column(values["idx0"])
    if (
        index.dtype != np.int64
        or len(set(index.tolist())) != len(index)
        or (len(index) and (index.min() < 0 or index.max() >= count))
    ):
        raise ValueError(f"{origin}: _{category}.idx0 must list distinct atom indices in [0, {count})")
    if category in _COORDINATE_COLUMNS:
        columns = [_float_array(values[name], name, origin, category=category) for name in names]
    else:
        read = _boolean_column if _is_boolean_category(category) else _typed_column
        columns = [read(values[name]) for name in names]
    stacked = np.stack(columns, axis=1)
    if np.array_equal(index, np.arange(count)):
        return _one_component(stacked)
    if len(index) == count:
        # Every atom is covered, only in another order, so no value is missing and no dtype has to carry a gap.
        full = np.empty_like(stacked)
        full[index] = stacked
        return _one_component(full)
    if stacked.dtype.kind == "f":
        gap: float | bool | int | None = np.nan
    else:
        gap = _unlisted_value(category) if stacked.dtype.kind in "biu" else None
    if gap is None:
        raise ValueError(
            f"{origin}: _{category} covers {len(index)} of {count} atoms and is not a float column, so the value of "
            "the atoms it leaves out is not known"
        )
    full = np.full((count, stacked.shape[1]), gap, dtype=stacked.dtype)
    full[index] = stacked
    return _one_component(full)


def _one_component(stacked: np.ndarray) -> np.ndarray:
    """Return a one-column ``[n_atoms, 1]`` array as ``[n_atoms]``, and any other array unchanged."""
    return stacked[:, 0] if stacked.shape[1] == 1 else stacked


def _segment_bounds(structure: AnnotatedStructure) -> tuple[np.ndarray, np.ndarray]:
    """Return the per-atom ``min`` and ``max`` of the segments, ``-1`` where an atom is in none."""
    if _SEG_MIN not in structure.annotations or _SEG_MAX not in structure.annotations:
        raise ValueError(f"{structure.source}: {_SEG_MIN} and {_SEG_MAX} must come together")
    low, high = structure.annotations[_SEG_MIN], structure.annotations[_SEG_MAX]
    if low.dtype != np.int64 or high.dtype != np.int64:
        raise ValueError(f"{structure.source}: {_SEG_MIN} and {_SEG_MAX} must be integer columns")
    if not np.array_equal(low != -1, high != -1):
        raise ValueError(f"{structure.source}: {_SEG_MIN} and {_SEG_MAX} must mark the same atoms")
    return low, high


def _residue_starts(structure: AnnotatedStructure) -> np.ndarray:
    """Return the first atom of each residue: where the chain, residue number or insertion code changes."""
    if structure.n_atoms == 0:
        return np.zeros(0, dtype=np.int64)
    change = (
        (structure.chain_id[1:] != structure.chain_id[:-1])
        | (structure.res_id[1:] != structure.res_id[:-1])
        | (structure.ins_code[1:] != structure.ins_code[:-1])
    )
    return np.concatenate([[0], np.flatnonzero(change) + 1])


def _source_labels(structure: AnnotatedStructure, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Label each atom with its residue's source: ``min-max`` for a segment, else the chain and residue number."""
    starts = _residue_starts(structure)
    stops = np.append(starts[1:], structure.n_atoms)
    labels = np.empty(structure.n_atoms, dtype=object)
    for start, stop in zip(starts.tolist(), stops.tolist(), strict=True):
        if low[start] != -1:
            labels[start:stop] = f"{low[start]}-{high[start]}"
        else:
            labels[start:stop] = f"{structure.chain_id[start]}{structure.res_id[start]}"
    return labels.astype(str)


def _with_labels(structure: AnnotatedStructure, labels: np.ndarray) -> AnnotatedStructure:
    """Return a copy whose source labels are ``labels``, and the atom-level alias of the column in step."""
    annotations = {name: value.copy() for name, value in structure.annotations.items()}
    annotations[_SRC_COMPONENT] = labels
    if _SRC_COMPONENT_ALIAS in annotations:
        annotations[_SRC_COMPONENT_ALIAS] = labels.copy()
    return _replace(
        structure,
        chain_id=structure.chain_id.copy(),
        res_id=structure.res_id.copy(),
        ins_code=structure.ins_code.copy(),
        res_name=structure.res_name.copy(),
        atom_name=structure.atom_name.copy(),
        element=structure.element.copy(),
        coord=structure.coord.copy(),
        hetero=structure.hetero.copy(),
        occupancy=structure.occupancy.copy(),
        b_factor=structure.b_factor.copy(),
        annotations=annotations,
        categories={
            name: {column: list(values) for column, values in table.items()}
            for name, table in structure.categories.items()
        },
    )


def _replace(structure: AnnotatedStructure, **changes: object) -> AnnotatedStructure:
    """Return a structure equal to ``structure`` but for the named fields."""
    fields = {
        "chain_id": structure.chain_id,
        "res_id": structure.res_id,
        "ins_code": structure.ins_code,
        "res_name": structure.res_name,
        "atom_name": structure.atom_name,
        "element": structure.element,
        "coord": structure.coord,
        "hetero": structure.hetero,
        "occupancy": structure.occupancy,
        "b_factor": structure.b_factor,
        "annotations": structure.annotations,
        "categories": structure.categories,
        "source": structure.source,
    }
    fields.update(changes)
    return AnnotatedStructure(**fields)


def _check_segments_stand_alone(structure: AnnotatedStructure, sentinel: np.ndarray) -> None:
    """Raise unless each segment atom is a residue of its own, which is what a segment stands for."""
    starts = _residue_starts(structure)
    stops = np.append(starts[1:], structure.n_atoms)
    for start, stop in zip(starts.tolist(), stops.tolist(), strict=True):
        marked = int(sentinel[start:stop].sum())
        if marked and (marked != 1 or stop - start != 1):
            raise ValueError(
                f"{structure.source}: an expandable segment must be one atom standing alone as its residue; the "
                f"residue at atom {start} holds {stop - start} atoms, {marked} of them segments"
            )


def _segment_lengths(
    structure: AnnotatedStructure,
    low: np.ndarray,
    high: np.ndarray,
    sentinel: np.ndarray,
    rng: np.random.Generator | None,
    draw_fixed: bool = False,
) -> np.ndarray:
    """Return the number of placeholder residues each atom becomes: one for an explicit atom, ``n`` for a segment.

    ``n`` can be zero, which the ``motif_indexed`` benchmark inputs ask for with a ``0-38`` segment. The segment atom
    then stands for no residue at all and leaves the structure, as it does upstream.
    """
    lengths = np.ones(structure.n_atoms, dtype=np.int64)
    for position in np.flatnonzero(sentinel).tolist():
        first, last = int(low[position]), int(high[position])
        if first < 0 or last < first:
            raise ValueError(f"{structure.source}: segment {first}-{last} must satisfy 0 <= min <= max")
        if first == last:
            if draw_fixed and rng is not None:
                rng.integers(first, last + 1)  # the draw upstream makes; the length is fixed
            lengths[position] = first
        elif rng is None:
            raise ValueError(
                f"{structure.source}: segment {first}-{last} is a range; pass a numpy.random.Generator to draw it"
            )
        else:
            lengths[position] = int(rng.integers(first, last + 1))
    return lengths


def _realized_res_ids(structure: AnnotatedStructure, lengths: np.ndarray) -> np.ndarray:
    """Return the residue number of every realized atom, with each chain renumbered around its segments.

    A segment of ``n`` residues takes the segment atom's own number and the ``n - 1`` numbers above it, and every later
    atom of the same chain moves up by ``n - 1``. Upstream shifts the atoms that follow the segment in the array and
    share its chain, so the shift accumulates along the file.
    """
    shift: dict[str, int] = {}
    out: list[np.ndarray] = []
    for position, length in enumerate(lengths.tolist()):
        chain = structure.chain_id[position].item()
        offset = shift.get(chain, 0)
        out.append(structure.res_id[position] + offset + np.arange(length, dtype=np.int64))
        shift[chain] = offset + length - 1
    return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)


def _first_copy(lengths: np.ndarray) -> np.ndarray:
    """Return, for each realized atom, whether it is the first copy of the atom of the file it comes from."""
    out = np.zeros(int(lengths.sum()), dtype=bool)
    # An atom that stands for no residue has no copy at all, so only the atoms that do have one mark a start.
    out[(np.cumsum(lengths) - lengths)[lengths > 0]] = True
    return out


def _expand_segments(structure: AnnotatedStructure, sentinel: np.ndarray, lengths: np.ndarray) -> AnnotatedStructure:
    """Replace every segment atom of ``structure`` by the placeholder residues it stands for."""
    res_id = _realized_res_ids(structure, lengths)
    count = int(lengths.sum())

    def repeat(array: np.ndarray) -> np.ndarray:
        return np.repeat(array, lengths, axis=0)

    placeholder = repeat(sentinel)
    res_name = np.where(placeholder, MASKED, repeat(structure.res_name))
    element = np.where(placeholder, _UNKNOWN_ELEMENT, repeat(structure.element))
    annotations = {name: repeat(value) for name, value in structure.annotations.items()}
    if "atom_array_index" in annotations:
        annotations["atom_array_index"] = np.arange(count, dtype=annotations["atom_array_index"].dtype)
    if "id" in annotations:
        # Upstream keeps the segment atom as the first placeholder of its segment, so that one keeps the identifier the
        # file gives it, as every explicit atom does. Only the placeholders beside it are new and need a free one.
        added = placeholder & ~_first_copy(lengths)
        given = structure.annotations["id"]
        fresh = int(given.max()) + 1 if len(given) else 1
        identifiers = annotations["id"].copy()
        identifiers[added] = fresh + np.arange(int(added.sum()), dtype=identifiers.dtype)
        annotations["id"] = identifiers
    if "auth_seq_id" in annotations:
        author = annotations["auth_seq_id"].copy()
        author[placeholder] = res_id[placeholder]
        annotations["auth_seq_id"] = author
    categories = {
        name: dict(value) for name, value in structure.categories.items() if name not in _RESIDUE_LISTING_CATEGORIES
    }
    return AnnotatedStructure(
        chain_id=repeat(structure.chain_id),
        res_id=res_id,
        ins_code=repeat(structure.ins_code),
        res_name=res_name,
        atom_name=repeat(structure.atom_name),
        element=element,
        coord=repeat(structure.coord),
        hetero=repeat(structure.hetero),
        occupancy=repeat(structure.occupancy),
        b_factor=repeat(structure.b_factor),
        annotations=annotations,
        categories=categories,
        source=structure.source,
    )


__all__ = ["MASKED", "has_segments", "read_annotated_structure", "realize_segments", "unconditional_structure"]
