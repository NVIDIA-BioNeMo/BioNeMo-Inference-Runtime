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

"""Client for a ColabFold MMseqs2 server (unpaired MSAs, paired MSAs, and PDB70 templates).

Supports both the public ``api.colabfold.com`` server and a self-hosted
``mmseqs-server``. When an optional ``archive_store`` is attached (for example
from ``CollectorContext.shared``), MSA and template searches sharing the same
server configuration reuse the ``.tar.gz`` result from one ``/ticket/msa`` call.
"""

from __future__ import annotations

import gzip
import io
import sys
import tarfile
import urllib.parse
from collections.abc import Sequence
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from .transport import (
    DEFAULT_MAX_RESPONSE_BYTES,
    BoundedReader,
    Clock,
    HttpTransport,
    MsaBackend,
    Sleep,
    TemplateHit,
    TemplateSearchBackend,
    UrlOpen,
    check_searchable,
    join_a3ms,
    query_of,
)

HOSTED_COLABFOLD_URL = "https://api.colabfold.com"

UNIREF_FILE = "uniref.a3m"
ENV_FILE = "bfd.mgnify30.metaeuk30.smag30.a3m"
PAIR_FILE = "pair.a3m"
TEMPLATE_FILE = "pdb70.m8"

# ColabFold names the queries of one ticket 101, 102, ...
_FIRST_QUERY_ID = 101
_BUSY = frozenset({"UNKNOWN", "RATELIMIT"})
_WAITING = frozenset({"UNKNOWN", "PENDING", "RUNNING"})
_HTTP_TIMEOUT_S = 120


class ArchiveStore(Protocol):
    """Minimal key-value interface used to share ColabFold archives across collectors."""

    def get(self, key: object) -> object | None: ...

    def put(self, key: object, value: object, *, size_bytes: int | None = None) -> None: ...


class ColabFoldConfig(BaseModel):
    """Connection and search settings for a ColabFold MMseqs2 server."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    url: str = Field(
        default=HOSTED_COLABFOLD_URL,
        description="Base URL of the ColabFold server. Point it at a self-hosted `mmseqs-server` for batch work.",
    )
    use_env: bool = Field(
        default=True,
        description="Also search the environmental databases (BFD, MGnify, MetaEuk, SMAG) for unpaired MSAs.",
    )
    use_filter: bool = Field(default=True, description="Apply the server's diversity filter to unpaired MSAs.")
    pairing_strategy: Literal["greedy", "complete"] = Field(
        default="greedy",
        description="`greedy` pairs any subset of chains; `complete` keeps only rows that pair all chains.",
    )
    user_agent: str = Field(
        default="bionemo-ir",
        description="User-Agent sent to the server. The public server asks clients to name themselves.",
    )
    max_response_bytes: PositiveInt = Field(
        default=DEFAULT_MAX_RESPONSE_BYTES,
        description="Most bytes of one HTTP response, the compressed result included. A larger body fails the search.",
    )
    max_members: PositiveInt = Field(
        default=64,
        description="Most files in a result archive. A real result holds about four.",
    )
    max_member_bytes: PositiveInt = Field(
        default=512 * 1024**2,
        description="Most decompressed bytes of one file in the result archive. A larger file fails the search.",
    )
    max_total_bytes: PositiveInt = Field(
        default=1024**3,
        description="Most decompressed bytes of all files in the result archive together.",
    )
    timeout_s: PositiveInt = Field(
        default=1800,
        description="Seconds one search may take in all: queueing, requests, retry waits, and the download.",
    )
    retries: PositiveInt = Field(default=6, description="Attempts for a request answered 429 or 5xx.")
    poll_interval_s: float = Field(default=5.0, gt=0, description="Seconds between status polls.")


def split_blocks(text: str) -> dict[int, str]:
    """Split a ColabFold A3M file into blocks keyed by query number.

    MMseqs2 ends each block with a NUL byte, and each block opens with the
    query's numeric name, such as ``>101``.

    Raises:
        RuntimeError: If a block does not open with a numeric name.
    """
    chunks_by_id: dict[int, list[str]] = {}
    for chunk in text.split("\x00"):
        chunk = chunk.lstrip("\n")
        if not chunk or chunk.isspace():
            continue
        nl = chunk.find("\n")
        header = chunk if nl == -1 else chunk[:nl]
        name = header[1:].strip()
        if not chunk.startswith(">") or not name.isdigit():
            raise RuntimeError(f"ColabFold block opens with {chunk[:40]!r}, expected a numeric query name")
        if not chunk.endswith("\n"):
            chunk += "\n"
        chunks_by_id.setdefault(int(name), []).append(chunk)
    return {qid: parts[0] if len(parts) == 1 else "".join(parts) for qid, parts in chunks_by_id.items()}


def parse_m8(text: str, query_id: int) -> list[TemplateHit]:
    """Read the hits of one query from a BLAST-tab (``.m8``) file, in file order.

    ColabFold writes ``query target fident alnlen mismatch gapopen qstart qend
    tstart tend evalue bits ...``, with targets named ``<pdb>_<chain>``.
    Duplicate targets keep their first, best row.
    """
    hits: dict[tuple[str, str], TemplateHit] = {}
    for line in text.splitlines():
        fields = line.split("\t")
        if len(fields) < 11 or fields[0].strip() != str(query_id):
            continue
        pdb_id, sep, chain_id = fields[1].rpartition("_")
        if not sep or not pdb_id or not chain_id:
            continue
        key = (pdb_id.lower(), chain_id)
        if key not in hits:
            hits[key] = TemplateHit(key[0], chain_id, identity=float(fields[2]), e_value=float(fields[10]))
    return list(hits.values())


# A real result holds four plain files and no extension headers. Names and attributes need only a few KB.
_MAX_TAR_METADATA_BYTES = 64 * 1024
_TAR_EXTENSIONS = frozenset(
    {tarfile.XHDTYPE, tarfile.XGLTYPE, tarfile.SOLARIS_XHDTYPE, tarfile.GNUTYPE_LONGNAME, tarfile.GNUTYPE_LONGLINK}
)


class _GuardedTarInfo(tarfile.TarInfo):
    """Refuses a PAX or GNU extension header over 64 KiB before tarfile reads and copies its body."""

    def _proc_member(self, tarfile_):  # noqa: ANN001, ANN201 — tarfile's hook
        if self.type in _TAR_EXTENSIONS and self.size > _MAX_TAR_METADATA_BYTES:
            raise RuntimeError(f"archive header of {self.size} bytes is over the limit of {_MAX_TAR_METADATA_BYTES}")
        return super()._proc_member(tarfile_)


class ColabFoldClient(MsaBackend, TemplateSearchBackend):
    """Blocking client for a ColabFold MMseqs2 server.

    Searches unpaired MSAs, paired MSAs, and PDB70 template hits.

    Args:
        config: Connection and search settings.
        urlopen: Replacement for ``urllib.request.urlopen``, for tests.
        sleep: Replacement for ``time.sleep``, for tests.
        clock: Replacement for ``time.monotonic``, for tests.
        archive_store: Optional shared bounded store so MSA and template searches
            hitting the same server reuse one ``/ticket/msa`` download.
    """

    name = "colabfold"

    def __init__(
        self,
        config: ColabFoldConfig | None = None,
        urlopen: UrlOpen | None = None,
        sleep: Sleep | None = None,
        clock: Clock | None = None,
        archive_store: ArchiveStore | None = None,
    ) -> None:
        self.config = config or ColabFoldConfig()
        self._archive_store = archive_store
        self._http = HttpTransport(
            "ColabFold server", self.config.retries, urlopen, sleep, clock, self.config.max_response_bytes
        )

    def identity(self) -> dict[str, object]:
        c = self.config
        return {"url": c.url, "use_env": c.use_env, "use_filter": c.use_filter, "pairing_strategy": c.pairing_strategy}

    def _archive_key(self, sequence: str, *, member: str | None = None) -> tuple[object, ...]:
        c = self.config
        if member is None:
            return ("colabfold_archive", c.url.rstrip("/"), c.use_env, c.use_filter, sequence)
        return ("colabfold_member", member, c.url.rstrip("/"), c.use_env, c.use_filter, sequence)

    def _msa_files(self) -> list[str]:
        return [UNIREF_FILE, ENV_FILE] if self.config.use_env else [UNIREF_FILE]

    def _url(self, path: str) -> str:
        return self.config.url.rstrip("/") + path

    def _headers(self) -> dict[str, str]:
        return {"User-Agent": self.config.user_agent}

    def _submit(self, endpoint: str, sequences: Sequence[str], mode: str, deadline: float) -> str:
        query = "".join(f">{_FIRST_QUERY_ID + i}\n{s}\n" for i, s in enumerate(sequences))
        data = urllib.parse.urlencode({"q": query, "mode": mode}).encode()
        headers = {**self._headers(), "Content-Type": "application/x-www-form-urlencoded"}
        while True:
            response = self._http.send(
                self._url(endpoint),
                timeout_s=_HTTP_TIMEOUT_S,
                deadline=deadline,
                data=data,
                headers=headers,
                method="POST",
            )
            reply = response.json()
            status = reply.get("status")
            if status in _BUSY:
                self._http.pause(self.config.poll_interval_s, deadline, "submission")
                continue
            if status == "MAINTENANCE":
                raise RuntimeError("ColabFold server is under maintenance")
            if status == "ERROR":
                raise RuntimeError(f"ColabFold server rejected the {mode} search: {reply}")
            if reply.get("id"):
                return str(reply["id"])
            raise RuntimeError(f"unexpected ColabFold submission reply: {reply}")

    def _wait(self, ticket: str, deadline: float) -> None:
        while True:
            response = self._http.send(
                self._url(f"/ticket/{ticket}"),
                timeout_s=_HTTP_TIMEOUT_S,
                deadline=deadline,
                headers=self._headers(),
            )
            status = response.json().get("status")
            if status == "COMPLETE":
                return
            if status not in _WAITING:
                raise RuntimeError(f"ColabFold ticket {ticket} ended with status {status!r}")
            self._http.pause(self.config.poll_interval_s, deadline, f"ticket {ticket}")

    def _read_archive(
        self,
        body: bytes,
        ticket: str,
        names: Sequence[str],
        deadline: float,
        *,
        optional_names: Sequence[str] = (),
    ) -> dict[str, str]:
        """Read the files in ``names`` (and any present in ``optional_names``) from a result archive.

        Files are read by exact name and never extracted to disk. Every
        decompressed byte, headers included, passes through a counter before
        tarfile sees it, so no archive can expand past ``max_total_bytes``.
        """
        c = self.config
        what = f"ColabFold result for ticket {ticket}"
        required = set(names)
        wanted = required | set(optional_names)
        files: dict[str, str] = {}
        with gzip.GzipFile(fileobj=io.BytesIO(body)) as unzipped:
            stream = BoundedReader(unzipped, c.max_total_bytes, what, lambda: self._http.time_left(deadline, what))
            with tarfile.open(fileobj=stream, mode="r|", tarinfo=_GuardedTarInfo, bufsize=1 << 20) as archive:
                for count, member in enumerate(archive, start=1):
                    if count > c.max_members:
                        raise RuntimeError(f"{what} holds more than {c.max_members} files")
                    if member.name not in wanted:
                        continue
                    if not member.isreg():
                        raise RuntimeError(f"{what}: {member.name} is not a regular file")
                    if member.size > c.max_member_bytes:
                        raise RuntimeError(
                            f"{what}: {member.name} is {member.size} bytes, over the limit of {c.max_member_bytes}"
                        )
                    extracted = archive.extractfile(member)
                    if extracted is None:
                        raise RuntimeError(f"{what}: cannot read {member.name}")
                    files[member.name] = extracted.read(member.size).decode()
                    if len(files) == len(wanted):
                        break
        for name in names:
            if name not in files:
                raise RuntimeError(f"{what} has no {name}")
        return files

    def _run_ticket(
        self,
        endpoint: str,
        sequences: Sequence[str],
        mode: str,
        names: Sequence[str],
        *,
        optional_names: Sequence[str] = (),
    ) -> dict[str, str]:
        """Run one ticket and return the requested files from its result."""
        deadline = self._http.deadline(self.config.timeout_s)
        ticket = self._submit(endpoint, sequences, mode, deadline)
        self._wait(ticket, deadline)
        response = self._http.send(
            self._url(f"/result/download/{ticket}"),
            timeout_s=_HTTP_TIMEOUT_S,
            deadline=deadline,
            headers={**self._headers(), "Accept-Encoding": "identity"},
        )
        return self._read_archive(response.body, ticket, names, deadline, optional_names=optional_names)

    @staticmethod
    def _text_bytes(text: str) -> int:
        return len(text) if text.isascii() else sys.getsizeof(text)

    def _msa_ticket_files(
        self,
        sequence: str,
        required: Sequence[str],
        optional: Sequence[str],
    ) -> dict[str, str]:
        """Fetch ``/ticket/msa`` files for one sequence, reusing the shared archive store when available."""
        store = self._archive_store
        if store is None:
            return self._run_ticket("/ticket/msa", [sequence], self._unpaired_mode(), required)

        substore = getattr(store, "substore", None)
        m8_store = substore("colabfold_m8", max_entries=1024, max_bytes=32 * 1024**2) if callable(substore) else store
        key = self._archive_key(sequence)
        m8_key = self._archive_key(sequence, member=TEMPLATE_FILE)

        def _lookup_cached() -> dict[str, str] | None:
            if len(required) == 1 and required[0] == TEMPLATE_FILE:
                cached_m8 = m8_store.get(m8_key)
                if isinstance(cached_m8, str):
                    return {TEMPLATE_FILE: cached_m8}
            cached = store.get(key)
            if isinstance(cached, dict) and all(name in cached for name in required):
                return cached
            return None

        if (hit := _lookup_cached()) is not None:
            return hit

        def _fetch() -> dict[str, str]:
            if (rechecked := _lookup_cached()) is not None:
                return rechecked
            files = self._run_ticket(
                "/ticket/msa",
                [sequence],
                self._unpaired_mode(),
                required,
                optional_names=optional,
            )
            # Keep pdb70.m8 in a dedicated sub-store so multi-MB A3M archives in a batch cannot evict it.
            if TEMPLATE_FILE in files:
                m8 = files[TEMPLATE_FILE]
                m8_store.put(m8_key, m8, size_bytes=self._text_bytes(m8))
            size_bytes = sum(self._text_bytes(text) for text in files.values())
            store.put(key, files, size_bytes=size_bytes)
            return files

        coalesce = getattr(store, "coalesce", None)
        if callable(coalesce):
            files = coalesce(key, _fetch)
            if isinstance(files, dict) and all(name in files for name in required):
                return files
        return _fetch()

    def _extract_blocks(self, files: dict[str, str], sequences: Sequence[str], names: Sequence[str]) -> list[list[str]]:
        per_file = [split_blocks(files[name]) for name in names]
        out: list[list[str]] = []
        for i, sequence in enumerate(sequences):
            blocks: list[str] = []
            for name, by_id in zip(names, per_file, strict=True):
                block = by_id.get(_FIRST_QUERY_ID + i)
                if block is None or query_of(block) != sequence:
                    raise RuntimeError(f"ColabFold {name} has no block for input {i}")
                blocks.append(block)
            out.append(blocks)
        return out

    def _unpaired_mode(self) -> str:
        c = self.config
        # The mode names ColabFold's own client sends: env, all, env-nofilter, nofilter.
        if c.use_filter:
            return "env" if c.use_env else "all"
        return "env-nofilter" if c.use_env else "nofilter"

    def unpaired(self, sequence: str) -> str:
        """Search one protein chain and return its unpaired A3M.

        With ``use_env``, the UniRef and environmental hits are merged into
        one A3M that holds the query once, as ColabFold does.

        Raises:
            ValueError: If the sequence holds a residue MMseqs2 rejects.
        """
        check_searchable([sequence])
        names = self._msa_files()
        files = self._msa_ticket_files(sequence, required=names, optional=[TEMPLATE_FILE])
        (blocks,) = self._extract_blocks(files, [sequence], names)
        return join_a3ms(blocks)

    def paired(self, sequences: Sequence[str]) -> list[str]:
        """Search several protein chains together and return one paired A3M per input.

        Raises:
            ValueError: If a sequence holds a residue MMseqs2 rejects.
        """
        check_searchable(sequences)
        # Pairing searches UniRef only, as ColabFold's own batch runner does.
        mode = f"pair{self.config.pairing_strategy}"
        files = self._run_ticket("/ticket/pair", sequences, mode, [PAIR_FILE])
        return [blocks[0] for blocks in self._extract_blocks(files, sequences, [PAIR_FILE])]

    def search_templates(self, sequence: str) -> list[TemplateHit]:
        """Return PDB70 hits for one protein chain, best first.

        When an ``archive_store`` is attached and an unpaired MSA search for the
        same sequence and ColabFold configuration already ran, ``pdb70.m8`` is
        read directly from the shared archive without sending a second ticket.

        Raises:
            ValueError: If the sequence holds a residue MMseqs2 rejects.
        """
        check_searchable([sequence])
        files = self._msa_ticket_files(sequence, required=[TEMPLATE_FILE], optional=self._msa_files())
        return parse_m8(files[TEMPLATE_FILE], _FIRST_QUERY_ID)


__all__ = [
    "ENV_FILE",
    "HOSTED_COLABFOLD_URL",
    "PAIR_FILE",
    "TEMPLATE_FILE",
    "UNIREF_FILE",
    "ArchiveStore",
    "ColabFoldClient",
    "ColabFoldConfig",
    "parse_m8",
    "split_blocks",
]
