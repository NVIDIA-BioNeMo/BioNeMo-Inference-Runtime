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

"""Deprecation decorator and lazy module-proxy helpers for ``bionemo_ir.pipeline``."""

from __future__ import annotations

import functools
import importlib
import inspect
import os
import sys
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

_SKIP_PREFIXES = tuple({f"{Path(__file__).parent}{os.sep}", f"{Path(__file__).resolve().parent}{os.sep}"})


def warn_deprecated(reason: str) -> None:
    """Emit a :class:`DeprecationWarning` attributed to the first caller outside ``bionemo_ir.pipeline``."""
    warnings.warn(reason, DeprecationWarning, skip_file_prefixes=_SKIP_PREFIXES)


def deprecated[T](reason: str) -> Callable[[T], T]:
    """Mark a function or class as deprecated, emitting a :class:`DeprecationWarning` on use.

    Preserves the wrapped callable's signature, metadata, type identity, ``isinstance`` /
    ``issubclass`` checks, and Pydantic model validation. Wrapping ``__new__`` also fires
    when Pydantic constructs copies or unpickles instances.
    """

    def decorator(obj: T) -> T:
        if isinstance(obj, type):
            orig_new = obj.__new__
            if (
                "__signature__" not in obj.__dict__
                and orig_new is object.__new__
                and obj.__init__ is not object.__init__
            ):
                obj.__signature__ = inspect.signature(obj)

            @functools.wraps(orig_new)
            def _new(cls: type, /, *args: Any, **kwargs: Any) -> Any:
                warn_deprecated(reason)
                if orig_new is object.__new__ and cls.__init__ is not object.__init__:
                    return orig_new(cls)
                return orig_new(cls, *args, **kwargs)

            obj.__new__ = staticmethod(_new)
            obj.__deprecated__ = reason
            return obj

        @functools.wraps(obj)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            warn_deprecated(reason)
            return obj(*args, **kwargs)

        wrapper.__deprecated__ = reason
        return wrapper

    return decorator


def deprecated_module_proxy(
    legacy_name: str,
    target_name: str,
    *,
    aliases: Mapping[str, str] | None = None,
    extra: Mapping[str, Any] | None = None,
    allowed: Sequence[str] | None = None,
) -> tuple[Callable[[str], Any], Callable[[], list[str]]]:
    """Build PEP 562 ``(__getattr__, __dir__)`` hooks proxying ``legacy_name`` to ``target_name``.

    Imports ``target_name`` lazily on first attribute lookup and emits a
    :class:`DeprecationWarning` pointing at the caller.
    """
    reason = f"'{legacy_name}' is deprecated; import from '{target_name}' instead."
    allowed_set = frozenset(allowed) if allowed is not None else None
    target_cache: ModuleType | None = None

    def _load_target() -> ModuleType:
        nonlocal target_cache
        if target_cache is None:
            target_cache = importlib.import_module(target_name)
        return target_cache

    def _is_dunder(name: str) -> bool:
        return name.startswith("__") and name.endswith("__")

    def _exported_names() -> list[str]:
        if allowed_set is not None:
            return sorted(allowed_set)
        target = _load_target()
        target_names = getattr(target, "__all__", None)
        if target_names is None:
            names = {name for name in dir(target) if not name.startswith("_")}
        else:
            names = set(target_names)
        if aliases:
            names.update(aliases)
        if extra:
            names.update(extra)
        return sorted(names)

    def __getattr__(name: str) -> Any:
        if name == "__all__":
            return _exported_names()
        if _is_dunder(name):
            raise AttributeError(f"module {legacy_name!r} has no attribute {name!r}")
        if allowed_set is not None and name not in allowed_set:
            raise AttributeError(f"module {legacy_name!r} has no attribute {name!r}")
        if extra is not None and name in extra:
            warn_deprecated(f"'{legacy_name}.{name}' is deprecated and has no direct replacement in '{target_name}'.")
            return extra[name]
        target_attr = aliases.get(name, name) if aliases else name
        target = _load_target()
        try:
            value = getattr(target, target_attr)
        except AttributeError:
            raise AttributeError(f"module {legacy_name!r} has no attribute {name!r}") from None
        if target_attr != name:
            warn_deprecated(
                f"'{legacy_name}.{name}' is deprecated; import '{target_attr}' from '{target_name}' instead."
            )
        else:
            warn_deprecated(reason)
        return value

    def __dir__() -> list[str]:
        legacy_mod = sys.modules.get(legacy_name)
        loaded_public = (
            {name for name in vars(legacy_mod) if not name.startswith("_")} if legacy_mod is not None else set()
        )
        if allowed_set is not None:
            return sorted(allowed_set | loaded_public)
        target = _load_target()
        target_names = getattr(target, "__all__", None)
        if target_names is None:
            names = {name for name in dir(target) if not _is_dunder(name)}
        else:
            names = set(target_names)
        if aliases:
            names.update(aliases)
        if extra:
            names.update(extra)
        return sorted(names | loaded_public)

    return __getattr__, __dir__
