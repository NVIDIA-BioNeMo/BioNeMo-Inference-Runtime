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

"""Shared internal helpers for built-in collectors (pure core, zero runtime/model imports)."""

from __future__ import annotations

import threading
from abc import abstractmethod
from collections.abc import Callable, Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from bionemo_ir.data.clients.colabfold import ColabFoldClient, ColabFoldConfig
from bionemo_ir.data.clients.transport import ConfigurationError, is_setup_error
from bionemo_ir.logger import logger

from .contracts import Collector, CollectorContext

_ASCII_UPPER = str.maketrans("abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def normalize_protein_sequence(sequence: str) -> str:
    """Upper-case ASCII letters in a protein sequence without Unicode length-changing folds."""
    return sequence.translate(_ASCII_UPPER)


def record_input_id(record: Any) -> Any:
    """Return ``input_id`` from a mapping or object request record."""
    if isinstance(record, Mapping):
        return record.get("input_id")
    return getattr(record, "input_id", None)


def protein_polymers(record: Any) -> list[dict[str, Any]]:
    """Return protein polymer mappings with a non-empty sequence from a request record."""
    polymers = record.get("polymers") if isinstance(record, Mapping) else getattr(record, "polymers", None)
    if not polymers:
        return []
    return [
        p
        for p in polymers
        if isinstance(p, Mapping) and (p.get("polymer_type") or "protein") == "protein" and p.get("sequence")
    ]


class LazyResource[T]:
    """Thread-safe lazy builder/closer for an owned or caller-supplied backend resource."""

    def __init__(
        self,
        label: str,
        *,
        instance: T | None = None,
        factory: Callable[[], T] | None = None,
    ) -> None:
        if (instance is None) == (factory is None):
            raise ValueError(f"{label} requires either an instance or a factory")
        self._label = label
        self._instance: T | None = instance
        self._factory = factory
        self._owned = False
        self._lock = threading.Lock()

    def get(self) -> T:
        """Return the resource, building it lazily under lock on first access."""
        if self._instance is not None:
            return self._instance
        with self._lock:
            if self._instance is not None:
                return self._instance
            assert self._factory is not None
            try:
                self._instance = self._factory()
                self._owned = True
            except ConfigurationError:
                raise
            except Exception as exc:  # noqa: BLE001 — any build error is a setup failure
                raise ConfigurationError(f"cannot build the {self._label}: {type(exc).__name__}: {exc}") from exc
            return self._instance

    def close(self) -> None:
        """Close the resource if owned by this wrapper and release its reference."""
        with self._lock:
            instance = self._instance
            if self._owned and instance is not None:
                close = getattr(instance, "close", None)
                if callable(close):
                    close()
                self._instance = None
                self._owned = False


class SourceSpecBase(BaseModel):
    """Base for Level-2 backend source specs (MSA sources, template sources)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: str

    def check(self) -> None:
        """Validate source configuration before worker execution."""

    @abstractmethod
    def build(self, context: CollectorContext | None = None) -> Any:
        """Construct the backend instance on the worker."""


class ColabFoldSourceMixin(ColabFoldConfig):
    """Shared ColabFold source fields and worker construction for MSA and template specs."""

    kind: Literal["colabfold"] = "colabfold"
    share_archive: bool = Field(
        default=True,
        description="Share downloaded ColabFold /ticket/msa archives with other collectors in the same worker.",
    )

    def build(self, context: CollectorContext | None = None) -> ColabFoldClient:
        cfg = ColabFoldConfig(**self.model_dump(exclude={"kind", "share_archive"}))
        archive_store = context.shared if (context is not None and self.share_archive) else None
        return ColabFoldClient(cfg, archive_store=archive_store)


class SourceCollector[BackendT](Collector):
    """Base for built-in collectors backed by a lazy Level-2 source spec or live backend."""

    def __init__(
        self,
        label: str,
        *,
        source: BackendT | None,
        source_spec: SourceSpecBase | None,
        default_spec: Callable[[], SourceSpecBase],
    ) -> None:
        if source is not None and source_spec is not None:
            raise ValueError("pass either 'source' or 'source_spec', not both")
        if source is None and source_spec is None:
            source_spec = default_spec()
        self._context: CollectorContext | None = None
        self._source_res: LazyResource[BackendT] = LazyResource(
            label,
            instance=source,
            factory=(lambda: source_spec.build(self._context)) if source_spec is not None else None,
        )

    def setup(self, context: CollectorContext) -> None:
        super().setup(context)
        self._context = context

    def teardown(self) -> None:
        self._source_res.close()
        self._context = None
        super().teardown()


def handle_collector_error(
    on_error: str,
    record: Any,
    what: str,
    error: Exception,
    *,
    fallback_note: str,
) -> None:
    """Raise on ``fail`` or setup errors; otherwise warn and let the caller apply its fallback."""
    if on_error == "fail" or is_setup_error(error):
        raise RuntimeError(f"{what} failed for input {record_input_id(record)!r}: {error}") from error
    logger.warning("%s failed for input %r; %s: %s", what, record_input_id(record), fallback_note, error)
