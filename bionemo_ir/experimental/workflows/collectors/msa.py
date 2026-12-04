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

"""Built-in ``"msa"`` collector plugin and its Level-2 open MSA source registry."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping
from typing import Annotated, Any, Literal

from pydantic import BeforeValidator, Field, SerializeAsAny

from bionemo_ir.data.clients.msa_nim import MsaNimClient, MsaNimConfig
from bionemo_ir.data.clients.transport import (
    MsaBackend,
    is_searchable,
    query_of,
    query_only_a3m,
)
from bionemo_ir.data.schemas.basic import MSARecord
from bionemo_ir.logger import logger

from ._common import (
    ColabFoldSourceMixin,
    SourceCollector,
    SourceSpecBase,
    handle_collector_error,
    normalize_protein_sequence,
    protein_polymers,
    record_input_id,
)
from .contracts import JSON_CODEC, TEXT_CODEC, CacheCodec, CollectJob, CollectorContext
from .registry import CollectorSpecBase, _KindSpecRegistry, register_collector_spec

UNPAIRED = "unpaired"
PAIRED = "paired"


class MsaSourceSpecBase(SourceSpecBase):
    """Base of every serializable MSA source spec registered with :func:`register_msa_source`.

    A third-party plugin subclasses this with ``kind: Literal["name"] = "name"``,
    implements :meth:`build`, and decorates the class with :func:`register_msa_source`.
    """

    @abstractmethod
    def build(self, context: CollectorContext | None = None) -> MsaBackend:
        """Construct the :class:`MsaBackend` instance on the worker."""


_MSA_SOURCE_REGISTRY = _KindSpecRegistry(
    MsaSourceSpecBase,
    label="MSA source",
    article="an",
    plugin_hint="A third-party MSA source registers via @register_msa_source when its plugin module is imported",
)
_MSA_SOURCE_SPECS: dict[str, type[MsaSourceSpecBase]] = _MSA_SOURCE_REGISTRY.specs


def register_msa_source[SpecT: MsaSourceSpecBase](spec_cls: type[SpecT]) -> type[SpecT]:
    """Register an :class:`MsaSourceSpecBase` subclass under its ``kind``."""
    return _MSA_SOURCE_REGISTRY.register(spec_cls)


def msa_source_kinds() -> list[str]:
    """Return the sorted registered MSA source kinds."""
    return _MSA_SOURCE_REGISTRY.kinds()


MsaSourceSpec = Annotated[SerializeAsAny[MsaSourceSpecBase], BeforeValidator(_MSA_SOURCE_REGISTRY.resolve)]


@register_msa_source
class MsaNimSourceSpec(MsaNimConfig, MsaSourceSpecBase):
    """NVIDIA MSA Search NIM source settings."""

    kind: Literal["msa_nim"] = "msa_nim"

    def build(self, context: CollectorContext | None = None) -> MsaNimClient:
        del context
        return MsaNimClient(MsaNimConfig(**self.model_dump(exclude={"kind"})))


@register_msa_source
class ColabFoldMsaSourceSpec(ColabFoldSourceMixin, MsaSourceSpecBase):
    """MMseqs2 ColabFold API server source settings."""


@register_collector_spec
class MsaCollectorSpec(CollectorSpecBase):
    """Serializable spec for the built-in ``"msa"`` collector."""

    kind: Literal["msa"] = "msa"
    source: MsaSourceSpec = Field(
        default_factory=MsaNimSourceSpec,
        description="MSA backend source spec or shorthand ('msa_nim', 'colabfold', or registered plugin kind).",
    )
    paired: bool = Field(default=True, description="Whether to fetch paired MSAs for multi-chain protein complexes.")
    on_error: Literal["fail", "query_only"] = Field(
        default="fail",
        description="'fail' fails the request; 'query_only' falls back to query-only MSA on transient errors.",
    )

    def check(self) -> None:
        self.source.check()

    def build(self) -> MsaCollector:
        return MsaCollector(source_spec=self.source, paired=self.paired, on_error=self.on_error)


def _paired_sequences(job: CollectJob) -> tuple[str, ...]:
    if not isinstance(job.key, tuple):
        raise ValueError(f"paired MSA job key must be a tuple of sequences, got {type(job.key).__name__}")
    return tuple(str(seq) for seq in job.key)


def _checked_a3m(a3m: object, sequence: str) -> str:
    """Return ``a3m`` when it is text that opens with the query, so a bad reply never reaches a request."""
    if not isinstance(a3m, str) or not a3m or a3m.isspace():
        raise ValueError(f"the backend returned no A3M text for a sequence of {len(sequence)} residues")
    if query_of(a3m) != sequence:
        raise ValueError(f"the A3M does not start with the searched sequence of {len(sequence)} residues")
    return a3m


def _validate_msa_result(job: CollectJob, value: Any) -> str | list[str]:
    if job.kind == UNPAIRED:
        return _checked_a3m(value, str(job.key))
    if job.kind == PAIRED:
        sequences = _paired_sequences(job)
        if not isinstance(value, list | tuple) or len(value) != len(sequences):
            got = len(value) if isinstance(value, list | tuple) else type(value).__name__
            raise ValueError(f"the backend returned {got} paired MSA(s) for {len(sequences)} sequences")
        return [_checked_a3m(a3m, seq) for a3m, seq in zip(value, sequences, strict=True)]
    raise ValueError(f"unknown MSA job kind: {job.kind!r}")


class MsaCollector(SourceCollector[MsaBackend]):
    """Adds unpaired and paired MSAs to protein polymers that have none.

    Never replaces an MSA already provided by the caller. Non-protein polymers
    (RNA, DNA, ligands) and records without ``polymers`` are left untouched.

    Args:
        source: Live :class:`MsaBackend` instance (mutually exclusive with ``source_spec``).
        source_spec: Serializable :class:`MsaSourceSpecBase` built lazily on the worker.
        paired: Whether to request paired MSAs when a record has at least two
            distinct searchable protein chains and none already carry ``paired_msas``.
        on_error: ``"fail"`` fails the affected request on search error;
            ``"query_only"`` substitutes a query-only unpaired MSA (and skips paired)
            on transient or bad-reply errors while still failing setup/auth errors.
    """

    name = "msa"

    def __init__(
        self,
        source: MsaBackend | None = None,
        *,
        source_spec: MsaSourceSpecBase | None = None,
        paired: bool = True,
        on_error: Literal["fail", "query_only"] = "fail",
    ) -> None:
        super().__init__(
            "MSA backend",
            source=source,
            source_spec=source_spec,
            default_spec=MsaNimSourceSpec,
        )
        self.paired = paired
        self.on_error = on_error

    @property
    def backend(self) -> MsaBackend:
        """Return the active MSA backend, building it lazily from ``source_spec`` if needed."""
        return self._source_res.get()

    def cache_identity(self) -> Mapping[str, Any]:
        return {"backend": self.backend.name, **self.backend.identity()}

    def cache_codec(self, job: CollectJob) -> CacheCodec:
        return TEXT_CODEC if job.kind == UNPAIRED else JSON_CODEC

    def _paired_job(self, proteins: list[dict[str, Any]]) -> CollectJob | None:
        if not self.paired or any(p.get("paired_msas") for p in proteins):
            return None
        sequences = tuple(dict.fromkeys(normalize_protein_sequence(str(p["sequence"])) for p in proteins))
        if len(sequences) < 2 or not all(is_searchable(seq) for seq in sequences):
            return None
        return CollectJob(PAIRED, sequences)

    def plan(self, record: Any) -> list[CollectJob]:
        proteins = protein_polymers(record)
        jobs = [
            CollectJob(UNPAIRED, seq)
            for polymer in proteins
            if not polymer.get("msas") and is_searchable(seq := normalize_protein_sequence(str(polymer["sequence"])))
        ]
        paired = self._paired_job(proteins)
        if paired is not None:
            jobs.append(paired)
        return list(dict.fromkeys(jobs))

    def fetch(self, job: CollectJob) -> str | list[str]:
        # A bad reply raises here so it follows on_error and is never cached.
        if job.kind == UNPAIRED:
            raw = self.backend.unpaired(str(job.key))
        elif job.kind == PAIRED:
            raw = self.backend.paired(_paired_sequences(job))
        else:
            raise ValueError(f"unknown MSA job kind: {job.kind!r}")
        return _validate_msa_result(job, raw)

    def is_valid_cached(self, job: CollectJob, value: Any) -> bool:
        if job.kind == PAIRED and not isinstance(value, list):
            return False
        try:
            _validate_msa_result(job, value)
        except ValueError:
            return False
        return True

    def apply(self, record: Any, results: Mapping[CollectJob, Any | Exception]) -> Any:
        proteins = protein_polymers(record)
        for polymer in proteins:
            if polymer.get("msas"):
                continue
            sequence = normalize_protein_sequence(str(polymer["sequence"]))
            a3m = query_only_a3m(sequence)
            if is_searchable(sequence):
                result = results[CollectJob(UNPAIRED, sequence)]
                if isinstance(result, Exception):
                    handle_collector_error(
                        self.on_error,
                        record,
                        f"MSA search for chain {polymer.get('chain_id')}",
                        result,
                        fallback_note="continuing with a query-only MSA",
                    )
                else:
                    a3m = str(result)
            else:
                logger.warning(
                    "Chain %s of input %r holds non-standard residues; using a query-only MSA",
                    polymer.get("chain_id"),
                    record_input_id(record),
                )
            polymer["msas"] = [MSARecord(content=a3m)]

        paired_job = self._paired_job(proteins)
        if paired_job is None:
            return record
        result = results[paired_job]
        if isinstance(result, Exception):
            handle_collector_error(
                self.on_error,
                record,
                "Paired MSA search",
                result,
                fallback_note="continuing without paired MSAs",
            )
            return record
        by_sequence = dict(zip(_paired_sequences(paired_job), result, strict=True))
        for polymer in proteins:
            polymer["paired_msas"] = [
                MSARecord(content=by_sequence[normalize_protein_sequence(str(polymer["sequence"]))])
            ]
        return record


__all__ = [
    "PAIRED",
    "UNPAIRED",
    "ColabFoldMsaSourceSpec",
    "MsaCollector",
    "MsaCollectorSpec",
    "MsaNimSourceSpec",
    "MsaSourceSpec",
    "MsaSourceSpecBase",
    "msa_source_kinds",
    "register_msa_source",
]
