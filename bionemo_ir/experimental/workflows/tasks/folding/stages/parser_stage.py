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

import hashlib
import logging
from collections import OrderedDict
from io import StringIO
from pathlib import Path
from typing import Any

from bionemo_ir.data.parsers.a3m import parse_a3m_content
from bionemo_ir.data.path import resolve_input_path
from bionemo_ir.data.schemas import InputRequest, MSARecord, Polymer, PolymerType, Template
from bionemo_ir.data.schemas.basic import InputParsed, MSAParsed, PolymerParsed, TemplateParsed
from bionemo_ir.experimental.workflows.components import numpy_to_dict
from bionemo_ir.experimental.workflows.stage import StatefulStage, StatefulStageUDF

logger = logging.getLogger(__name__)


class FileContentCache:
    """Bounded LRU cache for file content with deduplication by content hash.

    This cache provides two levels of caching:
    1. Path-based: Maps file paths to content hashes (avoids re-reading files)
    2. Content-based: Maps content hashes to actual content (deduplicates identical content)

    Limits total entries and cached characters to bound memory on long-lived workers.
    """

    def __init__(
        self,
        allowed_root: str | Path | None = None,
        *,
        max_entries: int = 1024,
        max_chars: int = 128 * 1024 * 1024,
    ):
        self._allowed_root = Path(allowed_root).resolve() if allowed_root is not None else None
        self._warned_unrestricted = False
        self._max_entries = max_entries
        self._max_chars = max_chars
        self._total_chars = 0
        # Maps content hash -> actual content (LRU ordered)
        self._content_by_hash: OrderedDict[str, str] = OrderedDict()
        # Maps file path -> content hash (LRU ordered)
        self._hash_by_path: OrderedDict[str, str] = OrderedDict()

    @staticmethod
    def _compute_hash(content: str) -> str:
        """Compute a hash for the given content."""
        return hashlib.md5(content.encode("utf-8")).hexdigest()

    def _evict_if_needed(self) -> None:
        while self._content_by_hash and (
            len(self._content_by_hash) > self._max_entries or self._total_chars > self._max_chars
        ):
            evicted_hash, evicted_content = self._content_by_hash.popitem(last=False)
            self._total_chars -= len(evicted_content)
            stale_paths = [p for p, h in self._hash_by_path.items() if h == evicted_hash]
            for stale_path in stale_paths:
                del self._hash_by_path[stale_path]
        while len(self._hash_by_path) > self._max_entries:
            self._hash_by_path.popitem(last=False)

    def get_by_path(self, path: str) -> str | None:
        """Get cached content for a file path."""
        content_hash = self._hash_by_path.get(path)
        if content_hash is not None:
            content = self._content_by_hash.get(content_hash)
            if content is not None:
                self._hash_by_path.move_to_end(path)
                self._content_by_hash.move_to_end(content_hash)
                return content
            del self._hash_by_path[path]
        return None

    def cache_content(self, content: str, path: str | None = None) -> str:
        """Cache content by its hash, optionally associating with a path."""
        content_hash = self._compute_hash(content)

        if content_hash in self._content_by_hash:
            self._content_by_hash.move_to_end(content_hash)
            cached_content = self._content_by_hash[content_hash]
        else:
            if len(content) <= self._max_chars:
                self._content_by_hash[content_hash] = content
                self._total_chars += len(content)
                self._evict_if_needed()
            cached_content = content

        if path is not None:
            if content_hash in self._content_by_hash:
                self._hash_by_path[path] = content_hash
                self._hash_by_path.move_to_end(path)
                self._evict_if_needed()
            else:
                self._hash_by_path.pop(path, None)

        return cached_content

    def get_or_load(self, path: str) -> str:
        """Get cached content or load from file and cache it."""
        if self._allowed_root is None and not self._warned_unrestricted:
            logger.warning("Parser file reads are unrestricted; configure input_root for confinement.")
            self._warned_unrestricted = True
        resolved_path = str(resolve_input_path(path, self._allowed_root))
        cached = self.get_by_path(resolved_path)
        if cached is not None:
            return cached

        with open(resolved_path) as f:
            content = f.read()

        return self.cache_content(content, path=resolved_path)

    def get_or_cache_content(self, content: str) -> str:
        """Get cached version of content or cache it."""
        return self.cache_content(content)

    def clear(self) -> None:
        """Clear all cached content."""
        self._content_by_hash.clear()
        self._hash_by_path.clear()
        self._total_chars = 0

    @property
    def stats(self) -> dict[str, int]:
        """Return cache statistics."""
        return {
            "unique_contents": len(self._content_by_hash),
            "cached_paths": len(self._hash_by_path),
        }


_MSA_STRIP_TABLES: dict[PolymerType, dict[int, None]] = {}


class ParserUDF(StatefulStageUDF):
    """Parser UDF that converts InputRequest to InputParsed.

    This UDF includes a file content cache to avoid repeated disk reads
    when the same MSA or template file is referenced multiple times.
    The cache persists across multiple udf_for_item calls within the
    same UDF instance (i.e., within the same Ray actor).
    """

    def __init__(self, *args, input_root: str | Path | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        # Instance-level cache for file content
        self._file_cache = FileContentCache(allowed_root=input_root)

    def _parse_msa(self, msa_data, cache: FileContentCache) -> MSAParsed:
        """Parse MSA data and return MSAParsed object.

        Uses cache for both file paths and content deduplication.
        Parses the A3M/MSA content into MSAParsed structure.

        Args:
            msa_data: MSARecord or dict with MSA data.
            cache: File content cache for deduplication.

        Returns:
            MSAParsed: Parsed MSA with sequences, raw, and descriptions.
        """
        if isinstance(msa_data, dict):
            msa = MSARecord(**msa_data)
        elif isinstance(msa_data, MSARecord):
            msa = msa_data
        else:
            raise ValueError(f"Unsupported MSA data type: {type(msa_data)}")

        content = msa.get("content")
        if content is not None:
            content = cache.get_or_cache_content(content)
        else:
            path = msa.get("path")
            if path is not None:
                content = cache.get_or_load(path)
            else:
                raise ValueError("MSARecord has no content or path")

        msa_format = msa.get("format", "a3m")
        if msa_format == "a3m":
            return parse_a3m_content(StringIO(content))
        else:
            # TODO: Add support for other MSA formats (e.g., sto, fasta, clustal)
            raise ValueError(f"Unsupported MSA format: '{msa_format}'. Currently only 'a3m' format is supported.")

    def _parse_template(self, template_data, cache: FileContentCache) -> TemplateParsed:
        """Parse template data and return TemplateParsed object with content loaded.

        Uses cache for both file paths and content deduplication.
        If same content is provided multiple times (even inline),
        it will be deduplicated.

        Args:
            template_data: Template or dict with template data.
            cache: File content cache for deduplication.
        """
        if isinstance(template_data, dict):
            template = Template(**template_data)
        elif isinstance(template_data, Template):
            template = template_data
        else:
            raise ValueError(f"Unsupported template data type: {type(template_data)}")

        # Get content - use cache for both file loading and content deduplication
        content = template.get("content")
        if content is not None:
            # Inline content provided - deduplicate by hash
            content = cache.get_or_cache_content(content)
        else:
            path = template.get("path")
            if path is not None:
                # Load from file with caching
                content = cache.get_or_load(path)
            else:
                raise ValueError("Template has no content or path")

        return TemplateParsed(content=content, format=template.get("format", "cif"), chain_id=template.get("chain_id"))

    @staticmethod
    def _validate_msa_rows(polymer, msas_parsed: list) -> None:
        """Check every parsed MSA row against the polymer's alphabet.

        Checks ``raw``, which still carries the lower-case insertions that the
        aligned rows drop, so a stray symbol is caught wherever it sits.
        """
        polymer_type = polymer.get("polymer_type")
        if polymer_type is None:
            return
        polymer_type = PolymerType(polymer_type)
        allowed = Polymer.msa_row_alphabet(polymer_type)
        if allowed is None:
            return
        strip_table = _MSA_STRIP_TABLES.get(polymer_type)
        if strip_table is None:
            strip_table = str.maketrans("", "", "".join(allowed))
            _MSA_STRIP_TABLES[polymer_type] = strip_table
        chain_id = polymer.get("chain_id")
        for msa in msas_parsed:
            raw_rows = msa.get("raw") or []
            if not raw_rows:
                continue
            # Single C-speed pass rejects only when an out-of-alphabet character exists;
            # on mismatch, fall back to per-row validation for exact row/column diagnostics.
            if all(isinstance(s, str) for s in raw_rows) and not "".join(raw_rows).translate(strip_table):
                continue
            for row, sequence in enumerate(raw_rows, start=1):
                Polymer.validate_msa_row(polymer_type, chain_id, row, sequence)

    def _parse_polymer(self, polymer_data, cache: FileContentCache) -> PolymerParsed:
        """Parse a single polymer and return PolymerParsed object.

        Args:
            polymer_data: Polymer or dict with polymer data.
            cache: File content cache for the current item.
        """
        if isinstance(polymer_data, dict):
            polymer = Polymer(**polymer_data)
        elif isinstance(polymer_data, Polymer):
            polymer = polymer_data
        else:
            raise ValueError(f"Unsupported polymer data type: {type(polymer_data)}")

        # Parse MSAs with cache
        msas_parsed = None
        msas = polymer.get("msas")
        if msas:
            msas_parsed = [self._parse_msa(msa, cache) for msa in msas]
            self._validate_msa_rows(polymer, msas_parsed)

        # Parse paired MSAs with cache
        paired_msas_parsed = None
        paired_msas = polymer.get("paired_msas")
        if paired_msas:
            paired_msas_parsed = [self._parse_msa(msa, cache) for msa in paired_msas]
            self._validate_msa_rows(polymer, paired_msas_parsed)

        # Parse templates with cache
        templates_parsed = None
        templates = polymer.get("templates")
        if templates:
            templates_parsed = [self._parse_template(t, cache) for t in templates]

        return PolymerParsed(
            polymer_type=polymer.get("polymer_type"),
            chain_id=polymer.get("chain_id"),
            sequence=polymer.get("sequence"),
            msas=msas_parsed,
            paired_msas=paired_msas_parsed,
            templates=templates_parsed,
            modifications=polymer.get("modifications"),
            cyclic=bool(polymer.get("cyclic")),
        )

    def _parse_input_request(
        self, input: InputRequest, cache: FileContentCache, record_id: str | None = None
    ) -> InputParsed:
        """Parse the entire input request and return InputParsed object.

        Args:
            input: InputRequest to parse.
            cache: File content cache for the current item.
            record_id: Row identifier, used to name the request when it carries
                no ``input_id`` of its own.
        """
        polymers = input.get("polymers", [])
        # Deserialize numpy arrays to Python dicts
        # This because ray stage will be serialized by pyarrow
        polymers = numpy_to_dict(polymers)
        input_id = input.get("input_id")
        try:
            polymers_parsed: list[PolymerParsed] = [self._parse_polymer(p, cache) for p in polymers]
        except ValueError as e:
            # Name the offending request: the stage reports one error per row and
            # a batch of inputs otherwise gives no way to tell which one failed.
            # input_id is optional, so fall back to the row id rather than
            # printing "Input None", which names nothing at all.
            label = input_id if input_id is not None else record_id
            raise ValueError(f"Input {label!r}: {e}" if label is not None else str(e)) from e

        raw_distance_constraint = input.get("distance_constraint")
        distance_constraint = numpy_to_dict(raw_distance_constraint) if raw_distance_constraint is not None else None
        return InputParsed(
            input_id=input_id,
            polymers=polymers_parsed,
            constraints=input.get("constraints"),
            distance_constraint=distance_constraint,
        )

    async def udf_for_item(self, row: dict[str, Any]) -> dict[str, Any]:
        """Process a single row and return parsed result.

        Uses instance-level file cache to avoid repeated disk reads
        when the same file is referenced multiple times across rows.
        """
        record = InputRequest(**row["record"])
        # Use the instance-level cache (persists across items in same actor)
        parsed = self._parse_input_request(record, self._file_cache, record_id=row.get(self.RECORD_ID_IN_BATCH_COLUMN))
        return {"parsed": parsed}

    def on_row_error(self, row: dict[str, Any], error: Exception) -> dict[str, Any]:
        return {"parsed": None}


class ParserStage(StatefulStage):
    """
    A stage that parses the input.
    """

    fn: type[StatefulStageUDF] = ParserUDF

    def get_required_input_keys(self) -> dict[str, str]:
        """The required input keys of the stage and their descriptions."""
        return {"record": "A record of the input. See bionemo_ir.data.schemas.InputRequest for details."}
