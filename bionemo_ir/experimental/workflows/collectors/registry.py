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

"""Serializable collector specs and the open ``kind`` registry.

Mirrors :mod:`bionemo_ir.experimental.workflows.programs.specs`: built-in
collectors load lazily by name, and external plugins register their own
:class:`CollectorSpecBase` subclasses with :func:`register_collector_spec` when
listed in ``WorkflowConfig.plugins``.
"""

from __future__ import annotations

import importlib
from abc import abstractmethod
from collections.abc import Mapping
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, SerializeAsAny

from .contracts import Collector


def _reject_bool(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("expected an integer, got bool")
    return value


_NonBoolInt = Annotated[int, BeforeValidator(_reject_bool)]


class CollectorSpecBase(BaseModel):
    """Base of every serializable collector plugin specification.

    A subclass declares ``kind`` as a ``Literal`` string with that string as its
    default, implements :meth:`build`, and registers with
    :func:`register_collector_spec`.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: str
    enabled: bool = Field(default=True, description="Whether this collector runs.")
    cache: bool = Field(
        default=True,
        description="Whether this collector uses the stage cache when configured.",
    )
    max_concurrency: _NonBoolInt | None = Field(
        default=None,
        ge=1,
        description="Optional per-collector concurrency cap overriding stages.collector.max_concurrency.",
    )

    def check(self) -> None:
        """Optional driver-side validation called by ``WorkflowConfig`` once plugins are imported."""

    @abstractmethod
    def build(self) -> Collector:
        """Construct the :class:`Collector` instance on the worker."""


class _KindSpecRegistry[BaseT: BaseModel]:
    """Open ``kind``-dispatched Pydantic spec registry with optional lazy built-ins."""

    def __init__(
        self,
        base_cls: type[BaseT],
        *,
        label: str,
        article: str = "a",
        plugin_hint: str,
        builtins: Mapping[str, str] | None = None,
    ) -> None:
        self.base_cls = base_cls
        self.label = label
        self.article = article
        self.plugin_hint = plugin_hint
        self.builtins: dict[str, str] = dict(builtins or {})
        self.specs: dict[str, type[BaseT]] = {}

    def register[SpecT: BaseModel](self, spec_cls: type[SpecT]) -> type[SpecT]:
        if not issubclass(spec_cls, self.base_cls):
            raise TypeError(f"{spec_cls.__name__} must subclass {self.base_cls.__name__}")
        field = spec_cls.model_fields.get("kind")
        kind = None if field is None else field.default
        if not isinstance(kind, str) or not kind:
            raise ValueError(f"{spec_cls.__name__} must declare kind: Literal['name'] = 'name'")
        existing = self.specs.get(kind)
        if existing is not None and existing is not spec_cls:
            raise ValueError(f"{self.label} kind {kind!r} is already registered by {existing.__name__}")
        self.specs[kind] = spec_cls
        return spec_cls

    def kinds(self) -> list[str]:
        return sorted({*self.specs, *self.builtins})

    def resolve_cls(self, kind: str) -> type[BaseT] | None:
        if kind not in self.specs and kind in self.builtins:
            module_path, _, attr = self.builtins[kind].partition(":")
            self.register(getattr(importlib.import_module(module_path), attr))
        return self.specs.get(kind)

    def resolve(self, value: Any) -> BaseT:
        if isinstance(value, self.base_cls):
            return value
        if isinstance(value, str):
            value = {"kind": value}
        if isinstance(value, Mapping):
            kind = value.get("kind")
            spec_cls = self.resolve_cls(kind) if isinstance(kind, str) else None
            if spec_cls is None:
                raise ValueError(f"unknown {self.label} kind {kind!r}; known: {self.kinds()}. {self.plugin_hint}")
            return spec_cls.model_validate(dict(value))
        raise ValueError(
            f"expected {self.article} {self.label} spec, kind string, or mapping with a 'kind', "
            f"got {type(value).__name__}"
        )


#: Built-in collector specs imported lazily on first lookup.
_BUILTIN_COLLECTOR_SPECS: dict[str, str] = {
    "msa": "bionemo_ir.experimental.workflows.collectors.msa:MsaCollectorSpec",
    "templates": "bionemo_ir.experimental.workflows.collectors.templates:TemplateCollectorSpec",
}
_COLLECTOR_REGISTRY = _KindSpecRegistry(
    CollectorSpecBase,
    label="collector",
    plugin_hint="A third-party collector registers when imported: name its module in WorkflowConfig.plugins",
    builtins=_BUILTIN_COLLECTOR_SPECS,
)
_COLLECTOR_SPECS: dict[str, type[CollectorSpecBase]] = _COLLECTOR_REGISTRY.specs


def register_collector_spec[SpecT: CollectorSpecBase](spec_cls: type[SpecT]) -> type[SpecT]:
    """Register a :class:`CollectorSpecBase` subclass under its ``kind``.

    Use as a class decorator. Registering the same class twice is a no-op.

    Raises:
        ValueError: ``spec_cls`` declares no non-empty string default for ``kind``,
            or another class already holds that kind.
    """
    return _COLLECTOR_REGISTRY.register(spec_cls)


def collector_kinds() -> list[str]:
    """Return the sorted collector kinds a workflow configuration can name."""
    return _COLLECTOR_REGISTRY.kinds()


def _resolve_collector_spec(value: Any) -> CollectorSpecBase:
    """Turn a string shorthand or mapping into the registered ``CollectorSpecBase`` subclass."""
    return _COLLECTOR_REGISTRY.resolve(value)


#: Every collector a workflow configuration can name, dispatched by ``kind``.
CollectorSpec = Annotated[SerializeAsAny[CollectorSpecBase], BeforeValidator(_resolve_collector_spec)]


__all__ = [
    "CollectorSpec",
    "CollectorSpecBase",
    "collector_kinds",
    "register_collector_spec",
]
