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
"""Per-request settings of a workflow: how ``Workflow.run(..., overrides=...)`` rides on a row.

A request's overrides are data on its row, not state on a live object, so the stage that reads them gets them whichever
backend ran the stages before it, including Ray. Each is a JSON string: Arrow types a string column the same for every
row, and a row without an override has no column at all.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable, Mapping
from typing import Any

from bionemo_ir.data.columns import RUNTIME_ARGS_COLUMN, SAMPLING_SEED_ARG

#: The override that merges arguments over an engine's ``runtime_args``.
RUNTIME_ARGS_OVERRIDE = "runtime_args"


def validate_runtime_args_override(
    runtime_args: Any,
    *,
    model_source: str,
    forward: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Validate per-request ``runtime_args`` against the shared rules and optional ``forward`` signature.

    Raises:
        ValueError: ``runtime_args`` is not a mapping, sets ``sampling_seed``, or names an argument ``forward``
            cannot accept.
    """
    if not isinstance(runtime_args, Mapping):
        raise ValueError(f"runtime_args must be a mapping, got {type(runtime_args).__name__}")
    if not runtime_args:
        return {}
    if SAMPLING_SEED_ARG in runtime_args:
        raise ValueError(f"runtime_args cannot set {SAMPLING_SEED_ARG!r}: name the request's seed in random_seeds")
    if forward is not None:
        params = list(inspect.signature(forward).parameters.values())
        if not any(param.kind is inspect.Parameter.VAR_KEYWORD for param in params):
            # Drop unbound ``self`` (when inspecting a class) and the leading batch argument.
            if params and params[0].name == "self":
                params = params[1:]
            if params and params[0].kind in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            ):
                params = params[1:]
            allowed = {
                param.name
                for param in params
                if param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
            }
            unknown = sorted(set(runtime_args) - allowed)
            if unknown:
                raise ValueError(f"the {model_source} forward takes no runtime_args {unknown}")
    return dict(runtime_args)


def encode_override(name: str, value: Any) -> str:
    """Return ``value`` as the JSON string a row carries for override ``name``.

    Raises:
        ValueError: ``value`` is not JSON, so it could not reach a stage on another process.
    """
    try:
        return json.dumps(value, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(f"override {name!r} must be JSON-serializable: {error}") from error


def row_runtime_args(row: Mapping[str, Any]) -> dict[str, Any]:
    """Return the per-request ``runtime_args`` a row carries, or ``{}`` for a row that carries none."""
    raw = row.get(RUNTIME_ARGS_COLUMN) if isinstance(row, Mapping) else None
    return {} if raw is None else dict(json.loads(raw) if isinstance(raw, str) else raw)
