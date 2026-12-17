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
"""Conditions stated by selection expressions instead of by columns of the file.

A request can hand a plain structure and a block of conditions, such as::

    {"C_CRD": {"true": [{"select": "chain_id == 'L' and res_id < 10"}]}}

Each ``select`` is a boolean expression over the per-atom columns of the structure (``chain_id``, ``res_id``,
``res_name``, ``atom_name``, ``element``, ``hetero``). The atoms any of a condition's ``true`` selections picks have
the condition; the rest do not. :func:`apply_condition_spec` states the conditions under the names of the annotated
dialect: ``C_CRD`` fixes the coordinate of each selected atom, ``C_SEQ`` fixes the residue of each selected atom and
leaves the others to be designed, and ``C_HOT`` marks hotspot atoms.

Expressions are parsed, never evaluated by Python: a name outside the columns, a call or an attribute is refused.
"""

from __future__ import annotations

import ast
import dataclasses
import operator
from collections.abc import Mapping, Sequence

import numpy as np

from bionemo_ir.data.schemas.design import AnnotatedStructure, residue_starts

MASKED = "<M>"
_COLUMNS = ("chain_id", "res_id", "res_name", "atom_name", "element", "hetero")
_COMPARE = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}
_SUPPORTED = ("C_CRD", "C_SEQ", "C_HOT")
_Scalar = str | int | float | bool
_Block = Mapping[str, Sequence[Mapping[str, str]]]


def select_atoms(structure: AnnotatedStructure, expression: str) -> np.ndarray:
    """Return the boolean mask of the atoms ``expression`` selects.

    Args:
        structure: Structure whose atom columns are available in the expression.
        expression: Boolean combination of comparisons against literals.

    Raises:
        ValueError: The expression is not a boolean combination of comparisons of the structure's columns with
            constants.
    """
    columns = {name: np.asarray(getattr(structure, name)) for name in _COLUMNS}
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as error:
        raise ValueError(f"cannot parse the selection {expression!r}: {error}") from error
    result = _evaluate(tree.body, columns, expression)
    mask = np.asarray(result)
    if mask.dtype != bool or mask.shape != (structure.n_atoms,):
        raise ValueError(f"the selection {expression!r} does not select atoms")
    return mask


def _literal(node: ast.AST, source: str) -> _Scalar:
    if isinstance(node, ast.Constant) and isinstance(node.value, str | int | float | bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd):
        operand = node.operand
        if isinstance(operand, ast.Constant) and type(operand.value) in (int, float):
            return -operand.value if isinstance(node.op, ast.USub) else operand.value
    raise ValueError(f"the selection {source!r} holds {type(node).__name__}, which is not supported")


def _evaluate(node: ast.AST, columns: Mapping[str, np.ndarray], source: str) -> _Scalar | np.ndarray:
    if isinstance(node, ast.BoolOp):
        values = [_evaluate(value, columns, source) for value in node.values]
        combine = np.logical_and if isinstance(node.op, ast.And) else np.logical_or
        out = values[0]
        for value in values[1:]:
            out = combine(out, value)
        return out
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return np.logical_not(_evaluate(node.operand, columns, source))
    if isinstance(node, ast.Compare):
        left = _evaluate(node.left, columns, source)
        out = None
        for op, right_node in zip(node.ops, node.comparators, strict=True):
            right = _evaluate(right_node, columns, source)
            if isinstance(op, ast.In | ast.NotIn):
                hit = np.isin(left, np.asarray(right))
                part = hit if isinstance(op, ast.In) else ~hit
            elif type(op) in _COMPARE:
                part = _COMPARE[type(op)](left, right)
            else:
                raise ValueError(f"the selection {source!r} uses an operator that is not supported")
            out = part if out is None else np.logical_and(out, part)
            left = right
        return out
    if isinstance(node, ast.Name):
        if node.id not in columns:
            raise ValueError(f"the selection {source!r} names {node.id!r}, which is not one of {sorted(columns)}")
        return columns[node.id]
    if isinstance(node, ast.List | ast.Tuple):
        return np.asarray([_literal(item, source) for item in node.elts])
    return _literal(node, source)


def _selected(structure: AnnotatedStructure, block: _Block) -> np.ndarray:
    mask = np.zeros(structure.n_atoms, dtype=bool)
    for entry in block.get("true") or ():
        mask |= select_atoms(structure, str(entry["select"]))
    return mask


def apply_condition_spec(structure: AnnotatedStructure, conditions: Mapping[str, _Block]) -> AnnotatedStructure:
    """Return ``structure`` with the conditions a block of selection expressions states.

    Args:
        structure: The structure the selections read.
        conditions: Condition name (``C_CRD``, ``C_SEQ`` or ``C_HOT``) to ``{"true": [{"select": expression}, ...]}``.

    Raises:
        ValueError: A condition is unsupported, a selection is invalid, or ``C_SEQ`` selects an expandable
            segment. A segment has no residue identity to fix before expansion.
    """
    unknown = sorted(set(conditions) - set(_SUPPORTED))
    if unknown:
        raise ValueError(f"unsupported conditions {unknown}; supported: {list(_SUPPORTED)}")
    annotations = dict(structure.annotations)
    if "C_CRD" in conditions:
        fixed = _selected(structure, conditions["C_CRD"])
        annotations["condition_coordinate_1_atom"] = np.where(fixed[:, None], structure.coord, np.nan).astype(
            np.float64
        )
    if "C_SEQ" in conditions:
        named = _selected(structure, conditions["C_SEQ"])
        starts = residue_starts(structure.chain_id, structure.res_id, structure.ins_code, structure.res_name)
        named = np.repeat(np.logical_or.reduceat(named, starts), np.diff(np.append(starts, structure.n_atoms)))
        minimum = annotations.get("annotation_expsegmin_1_residue")
        if minimum is not None:
            selected_segments = named & (minimum != -1) & (structure.res_name != MASKED)
            if selected_segments.any():
                segment = str(structure.res_name[selected_segments][0])
                raise ValueError(f"C_SEQ cannot fix expandable segment {segment!r}")
        annotations["condition_sequence_1_residue"] = np.where(named, structure.res_name, MASKED).astype(str)
    if "C_HOT" in conditions:
        annotations["condition_hotspot_1_atom"] = _selected(structure, conditions["C_HOT"])
    return dataclasses.replace(structure, annotations=annotations)


__all__ = ["apply_condition_spec", "select_atoms"]
