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
"""Differential parity tests for pure-NumPy/Python A3M parsing, validation, and OF2 MSA encoding."""

from __future__ import annotations

import string
from io import StringIO

import numpy as np
import pytest
from Bio import SeqIO

from bionemo_ir.data.parsers.a3m import generate_deletion_matrix, parse_a3m_content
from bionemo_ir.data.schemas.basic import MSAParsed, Polymer
from bionemo_ir.experimental.workflows.tasks.folding.stages.parser_stage import ParserUDF
from bionemo_ir.models.openfold2 import const as rc
from bionemo_ir.models.openfold2.components.feature_context import FeatureContextGenerator
from bionemo_ir.models.openfold2.config import OpenFold2Config

_DEL_TABLE = str.maketrans("", "", string.ascii_lowercase)


def _reference_seqio_parse(text: str, preserve_comments: bool) -> MSAParsed:
    filtered_lines = []
    comment_lines = [] if preserve_comments else None
    for line in StringIO(text):
        if line.lstrip().startswith("#"):
            if preserve_comments:
                comment_lines.append(line.strip())
        else:
            filtered_lines.append(line)
    raw = []
    descs = []
    for rec in SeqIO.parse(StringIO("".join(filtered_lines)), "fasta"):
        raw.append(str(rec.seq))
        descs.append(rec.description)
    aligned = [s.translate(_DEL_TABLE) for s in raw]
    return MSAParsed(sequences=aligned, raw=raw, descriptions=descs, comments=comment_lines)


def _reference_deletion_matrix(sequences: list[str]) -> np.ndarray:
    rows = []
    for seq in sequences:
        vec = []
        count = 0
        for ch in seq:
            if ch.islower():
                count += 1
            else:
                vec.append(count)
                count = 0
        rows.append(vec)
    return np.array(rows)


@pytest.mark.parametrize("preserve_comments", [False, True])
@pytest.mark.parametrize(
    "text",
    [
        ">q1 desc here\nACDEFG\n>s1\nAabCD-efG\n>s2\n-CDEFG\n",
        "#100\t1\n  # indented comment\n>q1\nACDE\nFG\n>s1\nAabC\nD-G\n",
        ">q1\r\nACDEFG\r\n>s1\r\nAabCDEFG\r\n",
        ">q1\nA C D E\n>s1\nA\tC\tD\tE\n",
        "",
        "# only comment\n",
        ">q1\nACDEFG\n>empty\n\n>s2\n--DEFG\n",
        ">non_ascii_desc_é\nACDEFG\n>s1\nAabCDEFG\n",
    ],
)
def test_parse_a3m_content_matches_seqio_exactly(text: str, preserve_comments: bool) -> None:
    got = parse_a3m_content(StringIO(text), preserve_comments=preserve_comments)
    ref = _reference_seqio_parse(text, preserve_comments=preserve_comments)
    assert got["descriptions"] == ref["descriptions"]
    assert got["raw"] == ref["raw"]
    assert got["sequences"] == ref["sequences"]
    assert got["comments"] == ref["comments"]


def test_generate_deletion_matrix_matches_reference_including_leading_and_trailing_insertions() -> None:
    seqs = ["ACDEFG", "abAcdCD-eFGxy", "---ab---", "aAbCcDdEeFfG"]
    got = generate_deletion_matrix(seqs)
    ref = _reference_deletion_matrix(seqs)
    assert np.array_equal(got, ref)
    assert generate_deletion_matrix([]).size == 0


def test_validate_msa_rows_fast_path_accepts_valid_and_preserves_exact_error() -> None:
    poly = Polymer(polymer_type="protein", chain_id="A", sequence="ACDEFG")
    valid = parse_a3m_content(StringIO(">q\nACDEFG\n>s1\nAabCD-G\n"))
    ParserUDF._validate_msa_rows(poly, [valid])

    bad = parse_a3m_content(StringIO(">q\nACDEFG\n>s1\nACD1FG\n"))
    with pytest.raises(ValueError, match="MSA row 2 of chain 'A': '1' at position 4"):
        ParserUDF._validate_msa_rows(poly, [bad])

    # Control characters like vertical tab must survive A3M parsing and be rejected by validation.
    vtab = parse_a3m_content(StringIO("# comment\n>q\nAC\x0b\n"))
    assert vtab["raw"] == ["AC\x0b"]
    with pytest.raises(ValueError, match="MSA row 1 of chain 'A'"):
        ParserUDF._validate_msa_rows(poly, [vtab])


@pytest.mark.parametrize("text", ["ACDE\n>hit\nFGHI\n", "\n>hit\nAC\n", "   \n>hit\nAC\n"])
def test_parse_a3m_content_falls_back_for_data_before_first_header(text: str) -> None:
    try:
        ref = _reference_seqio_parse(text, preserve_comments=False)
    except ValueError:
        with pytest.raises(ValueError):
            parse_a3m_content(StringIO(text))
    else:
        got = parse_a3m_content(StringIO(text))
        assert got["raw"] == ref["raw"]
        assert got["descriptions"] == ref["descriptions"]


@pytest.mark.parametrize("avoid_duplicated", [True, False])
def test_of2_make_msa_features_vectorized_matches_reference(avoid_duplicated: bool) -> None:
    text = ">q\nACDEFG\n>s1\nAabCDEFG\n>s2\nAcdC-EFG\n>s3\nAefC-EFG\n>s4\n-CDEFG\n"
    parsed = parse_a3m_content(StringIO(text))
    gen = FeatureContextGenerator(config=OpenFold2Config())
    got = gen.make_msa_features(parsed, avoid_duplicated=avoid_duplicated)

    # Reference implementation
    seen: set[str] = set()
    ref_msa = []
    ref_del = []
    dm = _reference_deletion_matrix(parsed["raw"])
    for idx, seq in enumerate(parsed["sequences"]):
        if avoid_duplicated and seq in seen:
            continue
        seen.add(seq)
        ref_msa.append([rc.HHBLITS_AA_TO_ID[c] for c in seq])
        ref_del.append(dm[idx])

    assert np.array_equal(got["msa"], np.array(ref_msa, dtype=np.int32))
    assert np.array_equal(got["deletion_matrix_int"], np.array(ref_del, dtype=np.int32))
    assert np.array_equal(got["num_alignments"], np.full(6, len(ref_msa), dtype=np.int32))
