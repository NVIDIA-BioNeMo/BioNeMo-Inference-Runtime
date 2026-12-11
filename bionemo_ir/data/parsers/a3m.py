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

import string
from io import StringIO
from pathlib import Path
from typing import TextIO

import numpy as np
import torch

from bionemo_ir._extras import pipeline_extra
from bionemo_ir.data.features.msa import a3m_columns
from bionemo_ir.data.schemas.basic import MSAParsed
from bionemo_ir.logger import logger

with pipeline_extra():
    from Bio import SeqIO

_DELETION_TABLE = str.maketrans("", "", string.ascii_lowercase)


def generate_deletion_matrix(sequences: list[str]) -> torch.Tensor:
    if not sequences:
        return np.array([])
    _, deletions, counts = a3m_columns(sequences)
    first_len = int(counts[0])
    if bool((counts == first_len).all()):
        return deletions.reshape(len(sequences), first_len)
    # Ragged fallback preserves the per-row warning log and exact legacy behavior.
    deletion_matrix = []
    len_vec = None
    for i, msa_sequence in enumerate(sequences):
        deletion_vec = []
        deletion_count = 0
        for j in msa_sequence:
            if j.islower():
                deletion_count += 1
            else:
                deletion_vec.append(deletion_count)
                deletion_count = 0
        if len_vec is None:
            len_vec = len(deletion_vec)
        elif len(deletion_vec) != len_vec:
            logger.warning(f"Length of deletion vector is not consistent: {len(deletion_vec)} != {len_vec}, {i}")
        deletion_matrix.append(deletion_vec)
    ret = np.array(deletion_matrix)
    return ret


def _try_fast_parse_a3m(text: str, preserve_comments: bool) -> MSAParsed | None:
    """Fast ASCII A3M parser matching ``Bio.SeqIO.parse(..., 'fasta')`` without SeqRecord overhead.

    Returns ``None`` on inputs with non-ASCII characters, unusual whitespace inside
    sequences, or pre-header noise so the caller falls back to ``Bio.SeqIO.parse``.
    """
    if not text.isascii():
        return None
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")

    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()

    comments: list[str] | None = [] if preserve_comments else None
    # Fast path for the overwhelmingly common single-line-per-sequence, comment-free A3M.
    if lines and lines[0].startswith(">") and "#" not in text and (len(lines) & 1) == 0:
        headers = lines[0::2]
        seqs_raw = lines[1::2]
        if all(h.startswith(">") for h in headers) and not any(
            (not s or s[0] == ">" or " " in s or "\t" in s) for s in seqs_raw
        ):
            descriptions = [h[1:].strip() for h in headers]
            aligned = "\n".join(seqs_raw).translate(_DELETION_TABLE).split("\n")
            return MSAParsed(sequences=aligned, raw=seqs_raw, descriptions=descriptions, comments=comments)

    # General single-pass line scanner supporting comments and wrapped/multiline FASTA sequences.
    descriptions = []
    raw: list[str] = []
    cur_parts: list[str] | None = None
    for line in lines:
        stripped_left = line.lstrip()
        if stripped_left.startswith("#"):
            if comments is not None:
                comments.append(line.strip())
            continue
        if line.startswith(">"):
            if cur_parts is not None:
                raw.append("".join(cur_parts))
            descriptions.append(line[1:].strip())
            cur_parts = []
        elif cur_parts is not None:
            # Remove only spaces and horizontal tabs (matching Biopython FASTA); preserve
            # control characters like \v or \f so downstream alphabet validation still rejects them.
            cleaned = line.strip(" \t")
            if " " in cleaned or "\t" in cleaned:
                cleaned = cleaned.replace(" ", "").replace("\t", "")
            if cleaned:
                cur_parts.append(cleaned)
        else:
            # Any non-comment line (including blank/whitespace-only lines) before the first '>'
            # header falls back to Bio.SeqIO.parse so Biopython's exact error semantics are preserved.
            return None
    if cur_parts is not None:
        raw.append("".join(cur_parts))
    aligned = "\n".join(raw).translate(_DELETION_TABLE).split("\n") if raw else []
    return MSAParsed(sequences=aligned, raw=raw, descriptions=descriptions, comments=comments)


def parse_a3m_content(content: StringIO | TextIO, preserve_comments: bool = False) -> MSAParsed:
    """Parse A3M format MSA content.

    This parser filters out comment lines before parsing the FASTA-like content.
    Comment lines are identified as lines where lstrip().startswith("#") returns True.
    These lines are removed before calling Bio.SeqIO.parse to ensure compatibility
    with standard FASTA parsing.

    Args:
        content: A3M file content as StringIO or TextIO object
        preserve_comments: If True, collect and return comment lines in the result.
                          Default is False for backward compatibility.

    Returns:
        MSAParsed: Dictionary-like object containing:
            - sequences: aligned sequences (lowercase deletions removed)
            - raw: original sequences with lowercase letters (deletion info)
            - descriptions: sequence descriptions
            - comments: list of comment lines (only if preserve_comments=True)

    Note:
        Lines that match lstrip().startswith("#") are considered comments and
        are removed before FASTA parsing. If preserve_comments=True, these lines
        are collected (with leading/trailing whitespace stripped) and made available
        in the returned MSAParsed object.
    """
    raw_text = content if isinstance(content, str) else content.read()
    fast = _try_fast_parse_a3m(raw_text, preserve_comments=preserve_comments)
    if fast is not None:
        return fast

    # Non-ASCII fallback: preserve exact Bio.SeqIO.parse behavior.
    filtered_lines = []
    comment_lines = [] if preserve_comments else None

    for line in StringIO(raw_text):
        if line.lstrip().startswith("#"):
            if preserve_comments:
                comment_lines.append(line.strip())
        else:
            filtered_lines.append(line)

    seqio_stream = StringIO("".join(filtered_lines))
    fasta_sequences = SeqIO.parse(seqio_stream, "fasta")
    sequences = []
    descriptions = []
    for fasta in fasta_sequences:
        sequences.append(str(fasta.seq))
        descriptions.append(fasta.description)
    aligned_sequences = [s.translate(_DELETION_TABLE) for s in sequences]
    return MSAParsed(sequences=aligned_sequences, raw=sequences, descriptions=descriptions, comments=comment_lines)


def read_a3m(file_path: str | Path, preserve_comments: bool = False) -> MSAParsed:
    """Read and parse an A3M format MSA file.

    Args:
        file_path: Path to the A3M file
        preserve_comments: If True, collect and return comment lines in the result.
                          Default is False for backward compatibility.

    Returns:
        MSAParsed: Parsed MSA data with sequences, descriptions, and optionally comments.
    """
    with open(file_path) as f:
        return parse_a3m_content(f, preserve_comments=preserve_comments)


__all__ = ["MSAParsed", "generate_deletion_matrix", "parse_a3m_content", "read_a3m"]
