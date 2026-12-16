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
"""The extras of a folding output: what a postprocessor adds beyond the structure and its fixed scores.

A postprocessor returns a :class:`~bionemo_ir.data.schemas.FoldingOutput`, which is a ``dict``, and may set further
keys on it: a model-specific score, a per-sample index, a nested table. This module names those keys the *extras* of
the output, without listing them: an extra is every key that is not a field of ``FoldingOutput``. A workflow built with
``FoldingEngineSpec(keep_extras=True)`` carries them to the caller, so the runtime needs no model's names.
"""

from __future__ import annotations

import inspect
import json
import math
from collections.abc import Collection, Mapping
from typing import Any

import numpy as np
from pydantic_core import to_json

from bionemo_ir.data.schemas import FoldingOutput

#: The key of a candidate's payload that holds the extras of its output.
EXTRAS_PAYLOAD_KEY = "extras"
#: The flat-row column that carries the extras as a JSON string, so Arrow types it the same for every row.
EXTRAS_COLUMN = "__extras__"

_FIELDS = frozenset(inspect.signature(FoldingOutput.__init__).parameters) - {"self"}
#: Internal timings are not model results.
_ENGINE_KEYS = frozenset({"model_inference_time"})


def output_extras(output: Any) -> dict[str, Any]:
    """Return the extras of a folding output: its keys that are not ``FoldingOutput`` fields.

    Args:
        output: A folding output; anything that is not a mapping has no extras.
    """
    if not isinstance(output, Mapping):
        return {}
    return {key: value for key, value in output.items() if key not in _FIELDS and key not in _ENGINE_KEYS}


def scalar_extras(output: Any) -> dict[str, float]:
    """Return the finite scalar extras of ``output`` as floats, the ones a program can rank on."""
    return {
        str(key): float(value)
        for key, value in output_extras(output).items()
        if isinstance(value, int | float | np.integer | np.floating)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    }


def _jsonable(value: Any) -> Any:
    """Return a JSON-encodable stand-in for an array, tensor, mapping or NumPy scalar."""
    if hasattr(value, "detach"):  # a torch tensor, without importing torch
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError(f"an extra of type {type(value).__name__} cannot be written as JSON")


def extras_json(output: Any, *, exclude: Collection[str] = ()) -> str | None:
    """Return the extras of ``output`` as a JSON string, at full precision, or ``None`` when it has none.

    Arrays become nested lists, and a NaN stays ``NaN``, as in the writer's ``scores``.

    Args:
        output: A folding output with optional model-specific fields.
        exclude: Extra fields already delivered separately, for instance as files.

    Raises:
        TypeError: An extra is not a number, string, list, mapping, array or tensor.
    """
    extras = output_extras(output)
    for key in exclude:
        extras.pop(key, None)
    if not extras:
        return None

    # Use Pydantic's native number encoder for large pair matrices. Converting to Python
    # numbers first preserves the exact float32 values, including non-finite scores.
    def encode(value: Any) -> str:
        if isinstance(value, np.ndarray) and value.ndim >= 2 and value.dtype.kind in "iuf":
            return to_json(value.tolist(), inf_nan_mode="constants").decode()
        return json.dumps(value, default=_jsonable)

    return "{" + ", ".join(f"{json.dumps(key)}: {encode(value)}" for key, value in extras.items()) + "}"
