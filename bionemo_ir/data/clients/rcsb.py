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

"""Download mmCIF structures from RCSB or a mirror, and read the fields templates need."""

from __future__ import annotations

import datetime
import io
import re
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from bionemo_ir._extras import pipeline_extra

from .transport import DEFAULT_MAX_RESPONSE_BYTES, Clock, HttpTransport, Sleep, UrlOpen

if TYPE_CHECKING:
    from biotite.structure.io.pdbx import CIFBlock

RCSB_MMCIF_URL = "https://files.rcsb.org/download/{pdb_id}.cif"

# Four-character IDs and the extended `pdb_0000xxxx` form.
_PDB_ID = re.compile(r"^(?:[0-9][A-Za-z0-9]{3}|pdb_[0-9]{4}[A-Za-z0-9]{4})$")
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_ATOM_SITE_CHUNK_BYTES = 262_144
_CIF_STOP_KEYWORDS = ("loop_", "data_", "save_", "stop_", "global_")


def _tokenize_cif_line(line: str) -> list[str] | None:
    """Tokenize one single-line CIF record, or return None on comments or ambiguous quoting."""
    if "#" in line:
        return None
    if "'" not in line and '"' not in line:
        return line.split()
    tokens: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        while i < n and line[i].isspace():
            i += 1
        if i >= n:
            break
        ch = line[i]
        if ch == "'" or ch == '"':
            quote = ch
            i += 1
            start = i
            while i < n:
                end_q = line.find(quote, i)
                if end_q == -1:
                    return None
                if end_q + 1 == n or line[end_q + 1].isspace():
                    tokens.append(line[start:end_q])
                    i = end_q + 1
                    break
                i = end_q + 1
            else:
                return None
        else:
            start = i
            while i < n and not line[i].isspace():
                i += 1
            tokens.append(line[start:i])
    return tokens


def _single_block_bounds(mmcif: str) -> tuple[int, int] | None:
    """Return ``(body_start, body_end)`` for a single-block mmCIF, or None to trigger fallback."""
    if mmcif.startswith("data_"):
        block_start = mmcif.find("\n")
        if block_start == -1:
            return len(mmcif), len(mmcif)
    else:
        pos0 = mmcif.find("\ndata_")
        if pos0 == -1:
            return None
        block_start = mmcif.find("\n", pos0 + 1)
        if block_start == -1:
            return len(mmcif), len(mmcif)
    if mmcif.find("\ndata_", block_start) != -1:
        return None
    return block_start, len(mmcif)


def _locate_category(mmcif: str, prefix: str, start: int, end: int) -> tuple[int, bool] | None:
    """Locate a line-anchored category header inside ``mmcif[start:end]``.

    Returns ``(-1, False)`` when the category is absent, ``(line_start, is_loop)``
    when found cleanly, or ``None`` when non-standard layout requires Biotite fallback.
    """
    idx = mmcif.find("\n" + prefix, start, end)
    if idx == -1:
        return None if prefix in mmcif[start:end] else (-1, False)
    prev_nl = mmcif.rfind("\n", start, idx)
    prev_line = mmcif[prev_nl + 1 : idx].strip() if prev_nl >= start else mmcif[start:idx].strip()
    return idx + 1, prev_line == "loop_"


def _fast_release_date_in_bounds(mmcif: str, start: int, end: int) -> tuple[bool, datetime.date | None]:
    """Extract earliest ``revision_date`` in ``mmcif[start:end]``, returning ``(ok, date)``."""
    located = _locate_category(mmcif, "_pdbx_audit_revision_history.", start, end)
    if located is None:
        return False, None
    cat_start, is_loop = located
    if cat_start == -1:
        return True, None

    cat_end = mmcif.find("\n#", cat_start, end)
    if cat_end == -1:
        cat_end = end
    chunk = mmcif[cat_start:cat_end]
    if "\n;" in chunk:
        return False, None

    dates: list[datetime.date] = []
    lines = chunk.splitlines()
    if is_loop:
        tags: list[str] = []
        k = 0
        n = len(lines)
        while k < n and lines[k].startswith("_pdbx_audit_revision_history."):
            tag_parts = lines[k].split()
            if len(tag_parts) != 1 or "#" in lines[k]:
                return False, None
            tags.append(tag_parts[0])
            k += 1
        try:
            date_col = tags.index("_pdbx_audit_revision_history.revision_date")
        except ValueError:
            date_col = -1
        ncols = len(tags)
        while k < n:
            line = lines[k]
            k += 1
            if not line or line.isspace():
                continue
            stripped = line.lstrip() if line[0] in (" ", "\t") else line
            c0 = stripped[0]
            if c0 == "#" or c0 == "_" or (c0 in ("l", "d", "s", "g") and stripped.startswith(_CIF_STOP_KEYWORDS)):
                break
            if c0 == ";":
                return False, None
            if date_col >= 0:
                parts = _tokenize_cif_line(stripped)
                if parts is None or len(parts) != ncols:
                    return False, None
                raw_date = parts[date_col]
                if _ISO_DATE.fullmatch(raw_date):
                    dates.append(datetime.date.fromisoformat(raw_date))
    else:
        for line in lines:
            if not line or line.isspace():
                continue
            if not line.startswith("_pdbx_audit_revision_history."):
                break
            parts = _tokenize_cif_line(line)
            if parts is None or len(parts) != 2:
                return False, None
            if parts[0] == "_pdbx_audit_revision_history.revision_date" and _ISO_DATE.fullmatch(parts[1]):
                dates.append(datetime.date.fromisoformat(parts[1]))

    if mmcif.find("\n_pdbx_audit_revision_history.", cat_end, end) != -1:
        return False, None
    return True, (min(dates) if dates else None)


def _fast_polymer_chains_in_bounds(mmcif: str, start: int, end: int) -> tuple[bool, dict[str, set[str]]]:
    """Extract polymer ``{auth_asym_id: {label_asym_id, ...}}`` in ``mmcif[start:end]``."""
    located = _locate_category(mmcif, "_atom_site.", start, end)
    if located is None:
        return False, {}
    cat_start, is_loop = located
    if cat_start == -1:
        return True, {}
    if not is_loop:
        return False, {}

    atom_end = mmcif.find("\n#", cat_start, end)
    if atom_end == -1:
        atom_end = end
    if mmcif.find("\n;", cat_start, atom_end) != -1:
        return False, {}

    pos = cat_start
    tags: list[str] = []
    while pos < atom_end:
        nl = mmcif.find("\n", pos, atom_end)
        line_end = atom_end if nl == -1 else nl
        line = mmcif[pos:line_end]
        if line.startswith("_atom_site."):
            tag_parts = line.split()
            if len(tag_parts) != 1 or "#" in line:
                return False, {}
            tags.append(tag_parts[0])
            pos = line_end + 1
        else:
            break

    try:
        auth_col = tags.index("_atom_site.auth_asym_id")
        label_col = tags.index("_atom_site.label_asym_id")
        seq_col = tags.index("_atom_site.label_seq_id")
    except ValueError:
        return False, {}

    ncols = len(tags)
    by_author: dict[str, set[str]] = {}
    last_auth: str | None = None
    last_label: str | None = None
    done = False

    while pos < atom_end and not done:
        chunk_end = min(pos + _ATOM_SITE_CHUNK_BYTES, atom_end)
        if chunk_end < atom_end:
            nl = mmcif.find("\n", chunk_end, atom_end)
            chunk_end = atom_end if nl == -1 else nl
        for line in mmcif[pos:chunk_end].splitlines():
            if not line:
                continue
            c0 = line[0]
            if c0 == " " or c0 == "\t":
                line = line.lstrip()
                if not line:
                    continue
                c0 = line[0]
            if c0 == "#" or c0 == "_" or (c0 in ("l", "d", "s", "g") and line.startswith(_CIF_STOP_KEYWORDS)):
                done = True
                break
            if c0 == ";":
                return False, {}
            parts = line.split()
            if len(parts) != ncols or "#" in line:
                toks = _tokenize_cif_line(line)
                if toks is None or len(toks) != ncols:
                    return False, {}
                parts = toks
                seq_id = parts[seq_col]
                if seq_id == "." or seq_id == "?":
                    continue
                auth = parts[auth_col]
                label = parts[label_col]
            else:
                seq_id = parts[seq_col]
                if seq_id == "." or seq_id == "?":
                    continue
                auth = parts[auth_col]
                label = parts[label_col]
                if auth[0] in ("'", '"') or label[0] in ("'", '"') or seq_id[0] in ("'", '"'):
                    toks = _tokenize_cif_line(line)
                    if toks is None or len(toks) != ncols:
                        return False, {}
                    seq_id = toks[seq_col]
                    if seq_id == "." or seq_id == "?":
                        continue
                    auth = toks[auth_col]
                    label = toks[label_col]
            if auth != last_auth or label != last_label:
                last_auth = auth
                last_label = label
                by_author.setdefault(auth, set()).add(label)
        pos = chunk_end + 1

    if mmcif.find("\n_atom_site.", atom_end, end) != -1:
        return False, {}
    return True, by_author


def _fast_mmcif_metadata(mmcif: str) -> tuple[datetime.date | None, dict[str, set[str]]] | None:
    bounds = _single_block_bounds(mmcif)
    if bounds is None:
        return None
    start, end = bounds
    ok_date, rdate = _fast_release_date_in_bounds(mmcif, start, end)
    if not ok_date:
        return None
    ok_chains, chains = _fast_polymer_chains_in_bounds(mmcif, start, end)
    if not ok_chains:
        return None
    return rdate, chains


class StructureSourceConfig(BaseModel):
    """Where template or target mmCIF structures are downloaded from."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    url: str = Field(
        default=RCSB_MMCIF_URL,
        description="mmCIF URL with `{pdb_id}`. Point it at a local mirror to avoid RCSB rate limits.",
    )
    max_response_bytes: PositiveInt = Field(
        default=DEFAULT_MAX_RESPONSE_BYTES,
        description="Most bytes of one download. A larger file fails the download. "
        "The largest PDB entries are a few hundred MB as mmCIF text.",
    )
    timeout_s: PositiveInt = Field(
        default=120,
        description="Seconds one download may take in all, retry waits included.",
    )
    retries: PositiveInt = Field(default=4, description="Attempts for a download answered 429 or 5xx.")


class StructureSource:
    """Downloads mmCIF text by PDB ID.

    Args:
        config: Download settings.
        urlopen: Replacement for ``urllib.request.urlopen``, for tests.
        sleep: Replacement for ``time.sleep``, for tests.
        clock: Replacement for ``time.monotonic``, for tests.
    """

    def __init__(
        self,
        config: StructureSourceConfig | None = None,
        urlopen: UrlOpen | None = None,
        sleep: Sleep | None = None,
        clock: Clock | None = None,
    ) -> None:
        self.config = config or StructureSourceConfig()
        self._http = HttpTransport(
            "Structure download", self.config.retries, urlopen, sleep, clock, self.config.max_response_bytes
        )

    def mmcif(self, pdb_id: str) -> str:
        """Return the mmCIF text of one entry.

        Raises:
            ValueError: If ``pdb_id`` is not a valid PDB ID (guards against arbitrary URLs).
            HttpError: On a non-retried or exhausted HTTP error.
            RuntimeError: If the download fails or times out.
        """
        if not _PDB_ID.match(pdb_id):
            raise ValueError(f"not a PDB ID: {pdb_id!r}")
        url = self.config.url.format(pdb_id=pdb_id.upper())
        deadline = self._http.deadline(self.config.timeout_s)
        return self._http.send(url, timeout_s=self.config.timeout_s, deadline=deadline).body.decode()


def parse_mmcif_block(mmcif: str) -> CIFBlock:
    """Parse one mmCIF string into its primary Biotite ``CIFBlock``."""
    with pipeline_extra():
        from biotite.structure.io.pdbx import CIFFile

    return CIFFile.read(io.StringIO(mmcif)).block


def release_date_from_block(block: CIFBlock) -> datetime.date | None:
    """Return the first release date from a parsed ``CIFBlock``, or None when absent."""
    if "pdbx_audit_revision_history" not in block:
        return None
    dates = block["pdbx_audit_revision_history"]["revision_date"].as_array(str)
    parsed = [datetime.date.fromisoformat(d) for d in dates if _ISO_DATE.fullmatch(d)]
    return min(parsed) if parsed else None


def polymer_label_chain_ids_from_block(block: CIFBlock, author_chain_id: str) -> set[str]:
    """Return polymer ``label_asym_id`` values for one author chain from a parsed ``CIFBlock``."""
    atom_site = block["atom_site"]
    authors = atom_site["auth_asym_id"].as_array(str)
    labels = atom_site["label_asym_id"].as_array(str)
    seq_ids = atom_site["label_seq_id"].as_array(str)
    mask = (authors == author_chain_id) & (seq_ids != ".") & (seq_ids != "?")
    return {str(label) for label in labels[mask].tolist()}


def polymer_label_chain_ids_by_author_from_block(block: CIFBlock) -> dict[str, set[str]]:
    """Return ``{auth_asym_id: {label_asym_id, ...}}`` for all polymer atoms in ``block``."""
    if "atom_site" not in block:
        return {}
    atom_site = block["atom_site"]
    authors = atom_site["auth_asym_id"].as_array(str)
    labels = atom_site["label_asym_id"].as_array(str)
    seq_ids = atom_site["label_seq_id"].as_array(str)
    mask = (seq_ids != ".") & (seq_ids != "?")
    if not mask.any():
        return {}
    auth_m = authors[mask]
    label_m = labels[mask]
    # Emit row 0 plus every index where (auth, label) changes to stay O(num_chains) in Python.
    keep = (auth_m[1:] != auth_m[:-1]) | (label_m[1:] != label_m[:-1])
    by_author: dict[str, set[str]] = {str(auth_m[0]): {str(label_m[0])}}
    for auth, label in zip(auth_m[1:][keep].tolist(), label_m[1:][keep].tolist(), strict=True):
        by_author.setdefault(str(auth), set()).add(str(label))
    return by_author


def inspect_mmcif_metadata(mmcif: str) -> tuple[datetime.date | None, dict[str, set[str]]]:
    """Return ``(release_date, {auth_asym_id: {label_asym_id, ...}})`` for one mmCIF string.

    Scans only ``_pdbx_audit_revision_history`` and ``_atom_site`` on standard
    single-block mmCIF files, falling back to Biotite's full ``CIFFile`` parser
    on non-standard CIF syntax.
    """
    fast = _fast_mmcif_metadata(mmcif)
    if fast is not None:
        return fast
    block = parse_mmcif_block(mmcif)
    return release_date_from_block(block), polymer_label_chain_ids_by_author_from_block(block)


def release_date(mmcif: str) -> datetime.date | None:
    """Return the first release date of an entry, or None when the file has none.

    AlphaFold2 and ColabFold use the earliest ``revision_date`` of
    ``pdbx_audit_revision_history`` as the release date.
    """
    bounds = _single_block_bounds(mmcif)
    if bounds is not None:
        ok, rdate = _fast_release_date_in_bounds(mmcif, *bounds)
        if ok:
            return rdate
    return release_date_from_block(parse_mmcif_block(mmcif))


def polymer_label_chain_ids(mmcif: str, author_chain_id: str) -> set[str]:
    """Return the label chain IDs (``label_asym_id``) of the polymer atoms in one author chain.

    Waters and ligands share the author chain of their protein but get label
    IDs of their own. They carry no ``label_seq_id``, so they are left out.
    The result is empty when the author chain holds no polymer.
    """
    bounds = _single_block_bounds(mmcif)
    if bounds is not None:
        located = _locate_category(mmcif, "_atom_site.", *bounds)
        if located is not None and located[0] != -1:
            ok, by_author = _fast_polymer_chains_in_bounds(mmcif, *bounds)
            if ok:
                return set(by_author.get(author_chain_id, ()))
    return polymer_label_chain_ids_from_block(parse_mmcif_block(mmcif), author_chain_id)


__all__ = [
    "RCSB_MMCIF_URL",
    "StructureSource",
    "StructureSourceConfig",
    "inspect_mmcif_metadata",
    "parse_mmcif_block",
    "polymer_label_chain_ids",
    "polymer_label_chain_ids_by_author_from_block",
    "polymer_label_chain_ids_from_block",
    "release_date",
    "release_date_from_block",
]
