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
"""Load the upstream reference fixtures: nested tensor trees stored without a pickle.

``torch.save`` writes a pickle, and ``*.pt`` is ignored by this repository, so a reference captured from the upstream
run is stored as an ``.npz`` of flat arrays plus a JSON skeleton that says where each array belongs and which dtype it
had. :func:`save_tree` writes that pair and :func:`load_tree` rebuilds the tree. ``bfloat16`` has no NumPy dtype, so it
travels as ``uint16`` and is viewed back.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

DATA = Path(__file__).parent / "data"
_TENSOR = "__tensor__"


def _flatten(obj: Any, path: str, arrays: dict[str, np.ndarray]) -> Any:
    if torch.is_tensor(obj):
        tensor = obj.detach().cpu()
        dtype = str(tensor.dtype).removeprefix("torch.")
        arrays[path] = (tensor.view(torch.uint16) if tensor.dtype is torch.bfloat16 else tensor).numpy()
        return {_TENSOR: path, "dtype": dtype}
    if isinstance(obj, dict):
        return {str(key): _flatten(value, f"{path}/{key}", arrays) for key, value in obj.items()}
    if isinstance(obj, tuple | list):
        return [_flatten(value, f"{path}/{index}", arrays) for index, value in enumerate(obj)]
    if obj is None or isinstance(obj, bool | int | float | str):
        return obj
    return f"<{type(obj).__name__}>"


def _rebuild(node: Any, arrays: np.lib.npyio.NpzFile) -> Any:
    if isinstance(node, dict):
        if _TENSOR in node:
            array = torch.from_numpy(arrays[node[_TENSOR]])
            dtype = getattr(torch, node["dtype"])
            return array.view(dtype) if dtype is torch.bfloat16 else array
        return {key: _rebuild(value, arrays) for key, value in node.items()}
    if isinstance(node, list):
        return [_rebuild(value, arrays) for value in node]
    return node


def save_tree(path: Path, tree: Any) -> None:
    """Write ``tree`` as ``path`` (an ``.npz`` of arrays) and ``path.with_suffix('.json')``."""
    arrays: dict[str, np.ndarray] = {}
    skeleton = _flatten(tree, "", arrays)
    path.with_suffix(".json").write_text(json.dumps(skeleton, indent=1, sort_keys=True))
    np.savez_compressed(path, **arrays)


def load_tree(path: Path) -> Any:
    """Return the tree :func:`save_tree` wrote to ``path``."""
    skeleton = json.loads(path.with_suffix(".json").read_text())
    with np.load(path) as arrays:
        return _rebuild(skeleton, arrays)


def load_trace(name: str) -> dict:
    """Return the recorded calls, draw order and RNG states of the upstream run ``name``."""
    return load_tree(DATA / f"{name}_trace.npz")


def load_batch(name: str) -> dict:
    """Return the collated model batch of the upstream run ``name``."""
    return load_tree(DATA / f"{name}_batch.npz")


def call(trace: dict, kind: str, index: int = 0) -> dict:
    """Return the ``index``-th recorded call of a kind, such as ``sample_schedule``."""
    calls = [entry for entry in trace["calls"] if entry["kind"] == kind]
    if index >= len(calls):
        raise KeyError(f"the trace holds {len(calls)} {kind!r} calls, asked for index {index}")
    return calls[index]
