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

"""Built-in ``"templates"`` collector plugin and its Level-2 open template source registry."""

from __future__ import annotations

import datetime
import sys
import threading
import weakref
from abc import abstractmethod
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Any, Literal

from pydantic import BeforeValidator, Field, SerializeAsAny

from bionemo_ir.data.clients.rcsb import (
    StructureSource,
    StructureSourceConfig,
    inspect_mmcif_metadata,
    polymer_label_chain_ids,
)
from bionemo_ir.data.clients.transport import (
    HttpError,
    TemplateHit,
    TemplateSearchBackend,
    is_searchable,
)
from bionemo_ir.data.schemas.basic import Template
from bionemo_ir.logger import logger

from ._common import (
    ColabFoldSourceMixin,
    SourceCollector,
    SourceSpecBase,
    handle_collector_error,
    normalize_protein_sequence,
    protein_polymers,
)
from .contracts import CollectJob, CollectorContext, SharedStore
from .registry import CollectorSpecBase, _KindSpecRegistry, _NonBoolInt, register_collector_spec

TEMPLATES = "templates"

StructureSourceSpec = StructureSourceConfig

# An entry the server says is gone will not come back, so its hit is skipped for good.
_GONE_STATUS = frozenset({404, 410})
_STRUCTURE_CACHE_SIZE = 64
_STRUCTURE_CACHE_BYTES = 256 * 1024**2
_TEMPLATE_FETCH_WORKERS = 4


def _shutdown_pools(pools: list[ThreadPoolExecutor]) -> None:
    while pools:
        pools.pop().shutdown(wait=True)


class TemplateSourceSpecBase(SourceSpecBase):
    """Base of every serializable template search source registered with :func:`register_template_source`."""

    @abstractmethod
    def build(self, context: CollectorContext | None = None) -> TemplateSearchBackend:
        """Construct the :class:`TemplateSearchBackend` instance on the worker."""


_TEMPLATE_SOURCE_REGISTRY = _KindSpecRegistry(
    TemplateSourceSpecBase,
    label="template source",
    plugin_hint="A third-party template source registers via @register_template_source when its plugin module is imported",
)
_TEMPLATE_SOURCE_SPECS: dict[str, type[TemplateSourceSpecBase]] = _TEMPLATE_SOURCE_REGISTRY.specs


def register_template_source[SpecT: TemplateSourceSpecBase](spec_cls: type[SpecT]) -> type[SpecT]:
    """Register a :class:`TemplateSourceSpecBase` subclass under its ``kind``."""
    return _TEMPLATE_SOURCE_REGISTRY.register(spec_cls)


def template_source_kinds() -> list[str]:
    """Return the sorted registered template source kinds."""
    return _TEMPLATE_SOURCE_REGISTRY.kinds()


TemplateSourceSpec = Annotated[
    SerializeAsAny[TemplateSourceSpecBase], BeforeValidator(_TEMPLATE_SOURCE_REGISTRY.resolve)
]


@register_template_source
class ColabFoldTemplateSourceSpec(ColabFoldSourceMixin, TemplateSourceSpecBase):
    """MMseqs2 ColabFold template search source settings."""


@register_collector_spec
class TemplateCollectorSpec(CollectorSpecBase):
    """Serializable spec for the built-in ``"templates"`` collector."""

    kind: Literal["templates"] = "templates"
    source: TemplateSourceSpec = Field(
        default_factory=ColabFoldTemplateSourceSpec,
        description="Template search backend spec or shorthand ('colabfold' or registered plugin kind).",
    )
    structures: StructureSourceConfig = Field(
        default_factory=StructureSourceConfig,
        description="mmCIF structure download settings (defaults to RCSB).",
    )
    max_templates: _NonBoolInt = Field(default=4, ge=1, description="Maximum templates attached per protein polymer.")
    max_template_date: datetime.date | None = Field(
        default=None,
        description="Drop template entries released after this date.",
    )
    on_error: Literal["fail", "skip"] = Field(
        default="fail",
        description="'fail' fails the request; 'skip' continues without templates on transient errors.",
    )

    def check(self) -> None:
        self.source.check()

    def build(self) -> TemplateCollector:
        return TemplateCollector(
            source_spec=self.source,
            structures=self.structures,
            max_templates=self.max_templates,
            max_template_date=self.max_template_date,
            on_error=self.on_error,
        )


def _resolve_chain_id(labels: set[str], author_chain_id: str) -> str | None:
    if not labels:
        raise ValueError(f"author chain {author_chain_id!r} holds no polymer")
    return author_chain_id if labels == {author_chain_id} else None


def template_chain_id(mmcif: str, author_chain_id: str) -> str | None:
    """Return the ``Template.chain_id`` that names one author chain for every model.

    OpenFold2, OpenFold3, and Protenix read ``chain_id`` as the author chain;
    Boltz-2 reads it as the label chain. The ID is safe only when both agree;
    otherwise ``None`` lets each model pick the chain by alignment.

    Raises:
        ValueError: The author chain holds no polymer.
    """
    return _resolve_chain_id(polymer_label_chain_ids(mmcif, author_chain_id), author_chain_id)


class _GoneStructure:
    """Negative-cache sentinel for PDB entries permanently unavailable or invalid."""

    __slots__ = ("reason",)

    def __init__(self, reason: str) -> None:
        self.reason = reason


class _CachedStructure:
    """Cached mmCIF text parsed once across all date checks and author-chain lookups."""

    __slots__ = ("_chain_labels", "_lock", "_parsed", "_release_date", "mmcif")

    def __init__(self, mmcif: str) -> None:
        self.mmcif = mmcif
        self._lock = threading.Lock()
        self._parsed = False
        self._release_date: datetime.date | None = None
        self._chain_labels: dict[str, set[str]] = {}

    def inspect(self, author_chain_id: str, *, max_date: datetime.date | None) -> tuple[bool, str | None]:
        """Validate optional date cutoff and resolve ``Template.chain_id``, parsing mmCIF once."""
        if not self._parsed:
            with self._lock:
                if not self._parsed:
                    self._release_date, self._chain_labels = inspect_mmcif_metadata(self.mmcif)
                    self._parsed = True
        if max_date is not None and (self._release_date is None or self._release_date > max_date):
            return False, None
        return True, _resolve_chain_id(self._chain_labels.get(author_chain_id, set()), author_chain_id)


def _structure_size(entry: _CachedStructure | _GoneStructure) -> int:
    if isinstance(entry, _GoneStructure):
        return 64
    text = entry.mmcif
    return len(text) if text.isascii() else sys.getsizeof(text)


class TemplateCollector(SourceCollector[TemplateSearchBackend]):
    """Adds template mmCIF structures to protein polymers that have none.

    A template search backend returns hits as PDB chains. The collector downloads
    each hit's mmCIF and keeps the first ``max_templates`` hits passing the
    optional ``max_template_date`` cutoff. Never replaces caller-supplied templates.

    Hits that can never serve (HTTP 404/410, invalid PDB ID, release date past
    cutoff, corrupt mmCIF, or author chain without polymer) are skipped with a
    warning so the next hit takes their place. Transient download errors fail the
    job instead of caching a degraded template list.
    """

    name = "templates"

    def __init__(
        self,
        source: TemplateSearchBackend | None = None,
        *,
        source_spec: TemplateSourceSpecBase | None = None,
        structures: StructureSourceConfig | StructureSource | None = None,
        max_templates: int = 4,
        max_template_date: datetime.date | None = None,
        on_error: Literal["fail", "skip"] = "fail",
    ) -> None:
        if max_templates < 1:
            raise ValueError(f"max_templates must be positive, got {max_templates}")
        super().__init__(
            "template search backend",
            source=source,
            source_spec=source_spec,
            default_spec=ColabFoldTemplateSourceSpec,
        )
        self.structure_source = structures if isinstance(structures, StructureSource) else StructureSource(structures)
        self.max_templates = max_templates
        self.max_template_date = max_template_date
        self.on_error = on_error
        self._local_structures = SharedStore(max_entries=_STRUCTURE_CACHE_SIZE, max_bytes=_STRUCTURE_CACHE_BYTES)
        self._fetch_lock = threading.Lock()
        self._pool_box: list[ThreadPoolExecutor] = []
        self._pool_finalizer = weakref.finalize(self, _shutdown_pools, self._pool_box)

    def _get_fetch_pool(self) -> ThreadPoolExecutor:
        with self._fetch_lock:
            if not self._pool_box:
                workers = max(1, min(self.max_templates - 1, _TEMPLATE_FETCH_WORKERS - 1))
                self._pool_box.append(ThreadPoolExecutor(max_workers=workers, thread_name_prefix="bioir-tpl-fetch"))
            return self._pool_box[0]

    def teardown(self) -> None:
        with self._fetch_lock:
            pools = list(self._pool_box)
            self._pool_box.clear()
        _shutdown_pools(pools)
        super().teardown()
        self._local_structures.clear()

    @property
    def search(self) -> TemplateSearchBackend:
        """Return the active template search backend, building it lazily if needed."""
        return self._source_res.get()

    def _structure_store(self) -> SharedStore:
        if self._context is None:
            return self._local_structures
        return self._context.shared.substore(
            ("rcsb_pool", self.structure_source.config.url),
            max_entries=_STRUCTURE_CACHE_SIZE,
            max_bytes=_STRUCTURE_CACHE_BYTES,
        )

    def cache_identity(self) -> Mapping[str, Any]:
        return {
            "search": self.search.name,
            **self.search.identity(),
            "structures": self.structure_source.config.url,
            "max_templates": self.max_templates,
            "max_template_date": self.max_template_date.isoformat() if self.max_template_date else None,
        }

    def _load_structure(self, pdb_id: str) -> _CachedStructure | _GoneStructure:
        try:
            return _CachedStructure(self.structure_source.mmcif(pdb_id))
        except ValueError as exc:
            return _GoneStructure(str(exc))
        except HttpError as exc:
            if exc.status not in _GONE_STATUS:
                raise
            return _GoneStructure(str(exc))

    def _template(self, hit: TemplateHit) -> dict[str, Any] | None:
        entry = self._structure_store().get_or_fetch(
            hit.pdb_id.lower(),
            lambda: self._load_structure(hit.pdb_id),
            size_bytes=_structure_size,
        )
        if isinstance(entry, _GoneStructure):
            logger.warning("Skipping template %s_%s: %s", hit.pdb_id, hit.chain_id, entry.reason)
            return None
        try:
            accepted, chain_id = entry.inspect(hit.chain_id, max_date=self.max_template_date)
        except ImportError:
            raise
        except Exception as exc:  # noqa: BLE001 — bad hit skipped so the next hit can take its place
            logger.warning("Skipping template %s_%s: %s", hit.pdb_id, hit.chain_id, exc)
            return None
        if not accepted:
            return None
        return {"pdb_id": hit.pdb_id, "chain_id": chain_id, "content": entry.mmcif}

    def plan(self, record: Any) -> list[CollectJob]:
        jobs = [
            CollectJob(TEMPLATES, seq)
            for polymer in protein_polymers(record)
            if not polymer.get("templates")
            and is_searchable(seq := normalize_protein_sequence(str(polymer["sequence"])))
        ]
        return list(dict.fromkeys(jobs))

    def fetch(self, job: CollectJob) -> list[dict[str, Any]]:
        if job.kind != TEMPLATES:
            raise ValueError(f"unknown template job kind: {job.kind!r}")
        hits = list(self.search.search_templates(str(job.key)))
        templates: list[dict[str, Any]] = []
        cursor = 0
        total_hits = len(hits)
        while cursor < total_hits and len(templates) < self.max_templates:
            needed = self.max_templates - len(templates)
            wave_size = min(needed, _TEMPLATE_FETCH_WORKERS, total_hits - cursor)
            wave = hits[cursor : cursor + wave_size]
            cursor += wave_size
            if len(wave) == 1:
                template = self._template(wave[0])
                if template is not None:
                    templates.append(template)
                continue
            pool = self._get_fetch_pool()
            futures = [pool.submit(self._template, hit) for hit in wave[1:]]
            wave_results: list[tuple[dict[str, Any] | None, BaseException | None]] = []
            try:
                wave_results.append((self._template(wave[0]), None))
            except BaseException as exc:  # noqa: BLE001 — drain wave futures before re-raising in hit order
                wave_results.append((None, exc))
            for fut in futures:
                try:
                    wave_results.append((fut.result(), None))
                except BaseException as exc:  # noqa: BLE001 — preserve deterministic hit-order exception
                    wave_results.append((None, exc))
            for template, error in wave_results:
                if error is not None:
                    raise error
                if template is not None:
                    templates.append(template)
        return templates

    def is_valid_cached(self, job: CollectJob, value: Any) -> bool:
        del job
        return isinstance(value, list) and all(
            isinstance(item, dict) and "content" in item and "chain_id" in item for item in value
        )

    def apply(self, record: Any, results: Mapping[CollectJob, Any | Exception]) -> Any:
        for polymer in protein_polymers(record):
            sequence = normalize_protein_sequence(str(polymer["sequence"]))
            if polymer.get("templates") or not is_searchable(sequence):
                continue
            result = results[CollectJob(TEMPLATES, sequence)]
            if isinstance(result, Exception):
                handle_collector_error(
                    self.on_error,
                    record,
                    f"Template search for chain {polymer.get('chain_id')}",
                    result,
                    fallback_note="continuing without templates",
                )
                continue
            if result:
                polymer["templates"] = [Template(content=t["content"], chain_id=t["chain_id"]) for t in result]
        return record


__all__ = [
    "TEMPLATES",
    "ColabFoldTemplateSourceSpec",
    "StructureSourceSpec",
    "TemplateCollector",
    "TemplateCollectorSpec",
    "TemplateSourceSpec",
    "TemplateSourceSpecBase",
    "template_chain_id",
    "template_source_kinds",
    "register_template_source",
]
