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

"""Hardened stdlib HTTP transport, backend interfaces, and sequence/A3M helpers."""

from __future__ import annotations

import contextlib
import datetime
import email.utils
import gzip
import http.client
import io
import json
import os
import re
import socket
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

# MMseqs2 accepts only these residues. Both the NIM and ColabFold reject others.
STANDARD_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")

_RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
# urllib.request.Request.add_header() stores header names via str.capitalize().
_CREDENTIAL_HEADERS = ("Authorization", "Proxy-authorization")
_DEFAULT_PORTS = {"http": 80, "https": 443}

# The longest a single wait between attempts may last, whatever the server asks for.
MAX_RETRY_WAIT_S = 300.0
# Bytes read from a body at a time. The size limit and the deadline are checked between reads.
_READ_CHUNK_BYTES = 1 << 20
# An error body is read only for the message, so it is cut short.
_ERROR_BODY_BYTES = 300
# Default cap on one response body. See the ``max_response_bytes`` field of each config.
DEFAULT_MAX_RESPONSE_BYTES = 256 * 1024**2

UrlOpen = Callable[..., Any]
Sleep = Callable[[float], None]
Clock = Callable[[], float]


class MsaBackend(ABC):
    """A service that searches protein sequences and returns A3M alignments.

    Every A3M returned must start with the query record, whose aligned sequence
    equals the searched sequence. ``identity()`` must return JSON-serializable
    values describing the settings that affect search output.
    """

    name: ClassVar[str]

    @abstractmethod
    def unpaired(self, sequence: str) -> str:
        """Search one protein sequence and return its unpaired A3M."""

    @abstractmethod
    def paired(self, sequences: Sequence[str]) -> list[str]:
        """Search several protein sequences together.

        Returns:
            One paired A3M per input, in input order. Row ``i`` of every A3M
            comes from the same organism.
        """

    @abstractmethod
    def identity(self) -> Mapping[str, object]:
        """Return the settings that change a search result. The cache keys on them."""


@dataclass(frozen=True)
class TemplateHit:
    """One structure that aligns to a query sequence.

    Attributes:
        pdb_id: PDB entry ID, such as ``"12as"``.
        chain_id: Author chain ID (``auth_asym_id``) of the aligned chain.
        identity: Sequence identity of the alignment, from 0 to 1.
        e_value: E-value of the alignment.
    """

    pdb_id: str
    chain_id: str
    identity: float
    e_value: float


class TemplateSearchBackend(ABC):
    """A service that finds PDB chains whose sequence aligns to a query."""

    name: ClassVar[str]

    @abstractmethod
    def search_templates(self, sequence: str) -> list[TemplateHit]:
        """Return hits for one protein sequence, best first."""

    @abstractmethod
    def identity(self) -> Mapping[str, object]:
        """Return the settings that change a search result. The cache keys on them."""


def is_searchable(sequence: str) -> bool:
    """Return whether MMseqs2 accepts every residue of a protein sequence."""
    return bool(sequence) and set(sequence) <= STANDARD_AMINO_ACIDS


def check_searchable(sequences: Sequence[str]) -> None:
    """Raise ``ValueError`` when a sequence holds a residue MMseqs2 rejects."""
    for sequence in sequences:
        if not is_searchable(sequence):
            raise ValueError("sequence holds residues outside the 20 standard amino acids")


def query_only_a3m(sequence: str) -> str:
    """Return a one-row A3M holding only the query."""
    return f">query\n{sequence}\n"


_FIRST_RECORD_RE = re.compile(r"(?m)^>[^\r\n]*(?:\r\n|\r|\n)([^\r\n]*)")
_NEXT_RECORD_RE = re.compile(r"(?:\r\n|\r|\n)(?=>)")
_ASCII_A3M_STRIP = str.maketrans("", "", "abcdefghijklmnopqrstuvwxyz-")


def query_of(a3m: str) -> str:
    """Return the query of an A3M: the first record with gaps and insertions removed."""
    match = _FIRST_RECORD_RE.search(a3m)
    if match is None:
        return ""
    seq = match.group(1)
    if seq.isascii():
        return seq.translate(_ASCII_A3M_STRIP)
    return "".join(c for c in seq if not c.islower()).replace("-", "")


def drop_first_record(a3m: str) -> str:
    """Return an A3M without its first record, the query."""
    match = _NEXT_RECORD_RE.search(a3m)
    return a3m[match.end() :] if match is not None else ""


def join_a3ms(parts: Sequence[str], *, check_query: bool = False) -> str:
    """Join multiple A3Ms for the same query into one, keeping the query record once."""
    if len(parts) == 1:
        return parts[0]
    if check_query and len({query_of(part) for part in parts}) != 1:
        raise ValueError("the databases of the MSA search response answer different queries")
    return "".join((parts[0], *(drop_first_record(part) for part in parts[1:])))


def clean_a3m(a3m: str) -> str:
    """Strip MMseqs2 block terminators and end the text with a newline.

    MMseqs2 ends each block with a NUL byte. OpenFold2 reads it as a residue and
    raises ``KeyError: '\\x00'``; OpenFold3 fails later on a shape mismatch.
    """
    text = a3m.replace("\x00", "")
    return text if text.endswith("\n") else text + "\n"


class HttpError(RuntimeError):
    """An HTTP error response that the transport did not retry, or retried until it gave up.

    Attributes:
        status: The HTTP status code.
    """

    def __init__(self, message: str, status: int) -> None:
        super().__init__(message)
        self.status = status


class ConfigurationError(ValueError):
    """A backend cannot work as configured, for example its API key is not set.

    Retrying or falling back cannot fix it, so ``on_error`` does not apply.
    """


# Statuses that mean the credentials or the address are wrong, not that one query was rejected.
_SETUP_STATUS = frozenset({401, 403, 404, 405, 407})


def is_setup_error(error: BaseException) -> bool:
    """Return whether ``error`` shows a wrong setup, such as a missing key, rejected key, missing extra, or wrong URL.

    A server that turns away one sequence (HTTP 400 or 422) is not a setup error.
    """
    return isinstance(error, ConfigurationError | ImportError) or (
        isinstance(error, HttpError) and error.status in _SETUP_STATUS
    )


def _retry_after(value: str | None) -> float | None:
    """Return the seconds a ``retry-after`` header asks for, or None when absent or unreadable.

    The header holds delta-seconds or an HTTP date. A date in the past gives 0.
    """
    if not value:
        return None
    value = value.strip()
    if value.isdigit():
        return float(value)
    try:
        date = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if date.tzinfo is None:
        date = date.replace(tzinfo=datetime.UTC)
    return max(0.0, date.timestamp() - time.time())


def _origin(url: str) -> tuple[str, str, int | None]:
    parts = urllib.parse.urlsplit(url)
    scheme = parts.scheme.lower()
    return scheme, (parts.hostname or "").lower(), parts.port or _DEFAULT_PORTS.get(scheme)


class _SameOriginRedirects(urllib.request.HTTPRedirectHandler):
    """Follows redirects, but never carries credentials to another origin.

    urllib keeps the ``Authorization`` header on a redirect, even to another
    host. A redirect that changes scheme, host, or port raises when the
    request carries credentials. Requests without credentials follow as usual.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001, ANN201 — urllib's signature
        carries_credentials = any(req.has_header(name) for name in _CREDENTIAL_HEADERS)
        if carries_credentials and _origin(newurl) != _origin(req.full_url):
            old, new = _origin(req.full_url), _origin(newurl)
            raise RuntimeError(
                f"refusing to follow a redirect from {old[0]}://{old[1]} to {new[0]}://{new[1]}: "
                "the request carries credentials"
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class _Watchdog:
    """Shuts down the sockets of one request when its time is up, so any blocked read fails at once.

    A request owns its sockets, so the shutdown never reaches another one. Only the owner closes them.
    """

    current = threading.local()

    def __init__(self, seconds: float | None) -> None:
        self.fired = False
        self._socks: list[socket.socket] = []
        self._lock = threading.Lock()
        self._timer = None if seconds is None else threading.Timer(seconds, self._fire)

    def __enter__(self) -> _Watchdog:
        self.current.dog = self
        if self._timer is not None:
            self._timer.daemon = True
            self._timer.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.current.dog = None
        if self._timer is not None:
            self._timer.cancel()

    def add(self, sock: socket.socket) -> None:
        with self._lock:
            self._socks.append(sock)
            if self.fired:
                self._shutdown(sock)

    def _fire(self) -> None:
        with self._lock:
            self.fired = True
            for sock in self._socks:
                self._shutdown(sock)

    @staticmethod
    def _shutdown(sock: socket.socket) -> None:
        with contextlib.suppress(OSError):
            sock.shutdown(socket.SHUT_RDWR)


def _watched(connection: type[http.client.HTTPConnection]) -> type[http.client.HTTPConnection]:
    class Watched(connection):
        def connect(self) -> None:
            super().connect()
            if dog := getattr(_Watchdog.current, "dog", None):
                dog.add(self.sock)

    return Watched


_WATCHED_HTTP, _WATCHED_HTTPS = _watched(http.client.HTTPConnection), _watched(http.client.HTTPSConnection)

_SSL_CONTEXT_LOCK = threading.Lock()
_SSL_CONTEXT_CACHE: tuple[tuple[str | None, str | None], ssl.SSLContext] | None = None


def _default_ssl_context() -> ssl.SSLContext:
    """Reuse one default SSLContext per CA env config instead of re-reading the OS CA bundle per request."""
    global _SSL_CONTEXT_CACHE
    env_key = (os.environ.get("SSL_CERT_FILE"), os.environ.get("SSL_CERT_DIR"))
    cached = _SSL_CONTEXT_CACHE
    if cached is not None and cached[0] == env_key:
        return cached[1]
    with _SSL_CONTEXT_LOCK:
        cached = _SSL_CONTEXT_CACHE
        if cached is not None and cached[0] == env_key:
            return cached[1]
        ctx = ssl.create_default_context()
        _SSL_CONTEXT_CACHE = (env_key, ctx)
        return ctx


class _WatchedHandler(urllib.request.HTTPHandler, urllib.request.HTTPSHandler):
    """Opens connections that register their sockets with the request's watchdog."""

    def http_open(self, req):  # noqa: ANN001, ANN201 — urllib's signature
        return self.do_open(_WATCHED_HTTP, req)

    def https_open(self, req):  # noqa: ANN001, ANN201 — urllib's signature
        return self.do_open(_WATCHED_HTTPS, req, context=_default_ssl_context())


_DEFAULT_OPENER = urllib.request.build_opener(_SameOriginRedirects, _WatchedHandler)


def _stream_read(source: Any) -> Callable[[int], bytes]:
    return getattr(source, "read1", None) or source.read


class BoundedReader(io.RawIOBase):
    """Reads a stream and raises past ``limit`` bytes, or when ``check`` raises before a read.

    Every byte passes through it before the caller sees it, so archive metadata
    counts too. Each read returns what the source has ready, so ``check`` runs
    between the pieces of a slow body.
    """

    def __init__(self, source: Any, limit: int, what: str, check: Callable[[], object]) -> None:
        self._read = _stream_read(source)
        self.limit, self.what, self.check, self.size = limit, what, check, 0

    def readable(self) -> bool:
        return True

    def _next(self, n: int) -> bytes:
        self.check()
        data = self._read(n)
        self.size += len(data)
        if self.size > self.limit:
            raise RuntimeError(f"{self.what} is larger than the limit of {self.limit} bytes")
        return data

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            return self.readall()
        return self._next(size)

    def readinto(self, buffer: Any) -> int:
        data = self._next(len(buffer))
        buffer[: len(data)] = data
        return len(data)

    def readall(self) -> bytes:
        chunks: list[bytes] = []
        while chunk := self._next(_READ_CHUNK_BYTES):
            chunks.append(chunk)
        if not chunks:
            return b""
        return chunks[0] if len(chunks) == 1 else b"".join(chunks)


@dataclass(frozen=True)
class HttpResponse:
    """Status, headers, and body of one HTTP response."""

    status: int
    headers: Mapping[str, str]
    body: bytes

    def json(self) -> Any:
        """Decode the body as JSON."""
        return json.loads(self.body)


class HttpTransport:
    """Sends HTTP requests and retries the ones a busy server turns away.

    Retries HTTP 429 and 5xx (honouring ``retry-after``) and connection errors.
    Any other HTTP error raises at once. Refuses to forward credentials to
    another origin on redirect.

    A caller that passes ``deadline`` to :meth:`send` sets one ``clock()`` limit
    for every attempt, wait, and body read of an operation. A server's
    ``retry-after`` is clamped to ``MAX_RETRY_WAIT_S`` and to the time left.

    Args:
        service: Name used in error messages.
        retries: Attempts per request.
        urlopen: Replacement for the opener, for tests.
        sleep: Replacement for ``time.sleep``, for tests.
        clock: Replacement for ``time.monotonic``, for tests.
        max_response_bytes: Most body bytes to read. A larger body raises.
    """

    def __init__(
        self,
        service: str,
        retries: int,
        urlopen: UrlOpen | None = None,
        sleep: Sleep | None = None,
        clock: Clock | None = None,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    ) -> None:
        self.service = service
        self.retries = retries
        self.urlopen = urlopen or _DEFAULT_OPENER.open
        self.sleep = sleep or time.sleep
        self.clock = clock or time.monotonic
        self.max_response_bytes = max_response_bytes

    def deadline(self, seconds: float) -> float:
        """Return the ``clock()`` value ``seconds`` from now."""
        return self.clock() + seconds

    def _timeout_error(self, what: str) -> RuntimeError:
        return RuntimeError(f"{self.service} {what} ran out of time")

    def time_left(self, deadline: float | None, what: str) -> float | None:
        """Return the seconds left before ``deadline`` (None without one). Raises if it has passed."""
        if deadline is None:
            return None
        left = deadline - self.clock()
        if left <= 0:
            raise self._timeout_error(what)
        return left

    def pause(self, wait: float, deadline: float | None, what: str) -> None:
        """Sleep ``wait`` seconds, cut to the cap and to the time left. Raises if none is left."""
        left = self.time_left(deadline, what)
        wait = min(wait, MAX_RETRY_WAIT_S)
        self.sleep(wait if left is None else min(wait, left))

    @staticmethod
    def _header_get(headers: Mapping[str, str] | None, name: str) -> str | None:
        if not headers:
            return None
        value = headers.get(name)
        if value is not None or not isinstance(headers, dict):
            return value
        target = name.lower()
        for k, v in headers.items():
            if k.lower() == target:
                return v
        return None

    def _read_body(self, response: Any, deadline: float | None, url: str) -> bytes:
        headers = response.headers or {}
        declared_raw = self._header_get(headers, "content-length")
        declared = int(declared_raw) if declared_raw and declared_raw.isdigit() else None
        if declared is not None and declared > self.max_response_bytes:
            raise RuntimeError(
                f"{self.service} {url} sends {declared} bytes, over the limit of {self.max_response_bytes}"
            )
        what = f"{self.service} {url}"

        def _check() -> float | None:
            return self.time_left(deadline, url)

        body = BoundedReader(response, self.max_response_bytes, what, _check).readall()
        if declared is not None and len(body) != declared:
            raise http.client.IncompleteRead(body, declared - len(body))
        encoding = (self._header_get(headers, "content-encoding") or "").strip().lower()
        if body and encoding in ("gzip", "x-gzip"):
            with gzip.GzipFile(fileobj=io.BytesIO(body)) as unzipped:
                body = BoundedReader(unzipped, self.max_response_bytes, what, _check).readall()
        return body

    def send(
        self,
        url: str,
        *,
        timeout_s: float,
        deadline: float | None = None,
        data: bytes | None = None,
        headers: Mapping[str, str] | None = None,
        method: str | None = None,
    ) -> HttpResponse:
        """Send one request and return the response.

        Args:
            url: Address to request.
            timeout_s: Seconds one connection or read may block. Cut to the time left.
            deadline: ``clock()`` value after which the call gives up. None sets no limit.
            data: Request body.
            headers: Request headers.
            method: HTTP method.

        Raises:
            HttpError: On an HTTP error that is not retried or still fails on the last attempt.
            RuntimeError: When every attempt fails, the deadline passes, or the body exceeds the size limit.
        """
        req_headers = dict(headers or {})
        if not any(k.lower() == "accept-encoding" for k in req_headers):
            req_headers["Accept-Encoding"] = "gzip"
        for attempt in range(self.retries):
            last = attempt == self.retries - 1
            left = self.time_left(deadline, url)
            request = urllib.request.Request(url, data=data, headers=req_headers, method=method)
            with _Watchdog(left) as dog:
                try:
                    with self.urlopen(request, timeout=timeout_s if left is None else min(timeout_s, left)) as response:
                        result = HttpResponse(
                            response.status, response.headers or {}, self._read_body(response, deadline, url)
                        )
                    # A shutdown looks like a normal EOF in some framings, so never accept a body that ended late.
                    if dog.fired:
                        raise self._timeout_error(url)
                    self.time_left(deadline, url)
                    return result
                except urllib.error.HTTPError as e:
                    detail = ""
                    try:
                        with contextlib.suppress(OSError, http.client.HTTPException):
                            detail = _stream_read(e)(_ERROR_BODY_BYTES).decode("utf-8", "replace")
                    finally:
                        e.close()
                    if e.code not in _RETRY_STATUS or last:
                        raise HttpError(f"{self.service} {url} -> HTTP {e.code}: {detail}", e.code) from None
                    wait = _retry_after(e.headers.get("retry-after") if e.headers else None)
                    self.pause(min(30 * 2**attempt, 300) if wait is None else wait, deadline, url)
                except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as e:
                    if dog.fired:
                        raise self._timeout_error(url) from None
                    if last:
                        raise RuntimeError(f"{self.service} {url} failed after {self.retries} attempts: {e}") from e
                    self.pause(min(10 * 2**attempt, 120), deadline, url)
        raise RuntimeError(f"{self.service} {url} failed after {self.retries} attempts")


__all__ = [
    "DEFAULT_MAX_RESPONSE_BYTES",
    "MAX_RETRY_WAIT_S",
    "STANDARD_AMINO_ACIDS",
    "BoundedReader",
    "Clock",
    "ConfigurationError",
    "HttpError",
    "HttpResponse",
    "HttpTransport",
    "MsaBackend",
    "Sleep",
    "TemplateHit",
    "TemplateSearchBackend",
    "UrlOpen",
    "check_searchable",
    "clean_a3m",
    "drop_first_record",
    "is_searchable",
    "is_setup_error",
    "join_a3ms",
    "query_of",
    "query_only_a3m",
]
