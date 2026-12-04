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

"""Content-addressed disk cache and deterministic cache-key helpers for collectors."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from bionemo_ir.logger import logger

from .contracts import CollectJob


def _normalize_canonical(value: Any) -> Any:
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, tuple):
        return {"__tuple__": [_normalize_canonical(item) for item in value]}
    if isinstance(value, list):
        return {"__list__": [_normalize_canonical(item) for item in value]}
    if isinstance(value, Mapping):
        if not all(isinstance(k, str) for k in value):
            raise TypeError("canonical_json mapping keys must be strings")
        return {"__mapping__": {k: _normalize_canonical(value[k]) for k in sorted(value)}}
    if isinstance(value, frozenset | set):
        encoded = [_normalize_canonical(item) for item in value]
        encoded.sort(key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":")))
        return {"__set__": encoded}
    raise TypeError(f"value of type {type(value).__name__} is not canonical-JSON serializable")


def canonical_json(value: Any) -> str:
    """Return a deterministic JSON string for ``value`` with unambiguous container tags."""
    return json.dumps(_normalize_canonical(value), sort_keys=True, separators=(",", ":"))


def job_cache_key(collector_name: str, identity: Mapping[str, Any], job: CollectJob) -> str:
    """Return a SHA-256 hex digest uniquely naming ``job`` under ``collector_name`` and ``identity``."""
    blob = canonical_json(
        {
            "collector": collector_name,
            "identity": dict(identity),
            "kind": job.kind,
            "key": job.key,
        }
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class DiskCollectorCache:
    """Atomic two-level content-addressed disk cache storing raw bytes per key and extension.

    Args:
        directory: Cache root directory. ``None`` keeps the cache disabled.
    """

    def __init__(self, directory: str | Path | None) -> None:
        self.directory = Path(directory) if directory is not None else None

    @property
    def enabled(self) -> bool:
        """Return whether the cache writes to and reads from disk."""
        return self.directory is not None

    @staticmethod
    def _path(directory: Path, key: str, extension: str) -> Path:
        clean_ext = extension.lstrip(".") or "bin"
        return directory / key[:2] / f"{key}.{clean_ext}"

    def get(self, key: str, *, extension: str = "bin") -> bytes | None:
        """Return the stored bytes, or ``None`` when the cache is off, misses, or cannot be read."""
        if self.directory is None:
            return None
        path = self._path(self.directory, key, extension)
        try:
            return path.read_bytes()
        except FileNotFoundError:
            return None
        except OSError as exc:
            logger.warning("Ignoring unreadable collector cache entry %s: %s: %s", path, type(exc).__name__, exc)
            return None

    def put(self, key: str, data: bytes, *, extension: str = "bin") -> None:
        """Store ``data`` atomically so concurrent readers never observe partial files."""
        if self.directory is None:
            return
        path = self._path(self.directory, key, extension)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".bioir_", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise


__all__ = ["DiskCollectorCache", "canonical_json", "job_cache_key"]
