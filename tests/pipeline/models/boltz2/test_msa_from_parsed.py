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
"""Boltz-2 A3M rows decode like the per-character loop."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from bionemo_ir.models.boltz2.components.featurizer import _msa_from_parsed
from bionemo_ir.models.boltz2.const import prot_letter_to_token, token_ids

RAW = ["ACD", "KaLbM", "AC", "ccPQRd", "A-CD", "ıſé", "AéCD", "ÄCD", "ACßD", "KLM", "WYV", "xxWYVx"]


def _token(char: str) -> int:
    return token_ids.get(prot_letter_to_token.get(char.upper(), "UNK"), token_ids["UNK"])


def _reference(raw: list[str], width: int) -> tuple[list[list[int]], list[list[int]], list[str]]:
    rows, dels, keys, visited = [], [], [], set()
    for s in raw:
        key = s.replace("-", "").upper()
        if key in visited:
            continue
        visited.add(key)
        row, counts, run = [], [], 0
        for char in s:
            if char.islower():
                run += 1
            else:
                row.append(_token(char))
                counts.append(run)
                run = 0
        if len(row) == width:
            rows.append(row)
            dels.append(counts)
            keys.append(key)
    return rows, dels, keys


def test_rows_match_per_character_reference() -> None:
    msa, deletion, paired, keys = _msa_from_parsed({"sequences": RAW, "raw": RAW}, 3, prot_letter_to_token)
    rows, dels, ref_keys = _reference(RAW, 3)
    assert msa[1:].tolist() == rows
    assert torch.equal(deletion[1:], torch.tensor(dels, dtype=torch.float32))
    assert keys[1:] == ref_keys
    assert paired.shape == msa.shape


@pytest.mark.parametrize("limit", [0, 1, 2, 5, 100])
def test_limit_keeps_the_unlimited_prefix(limit: int) -> None:
    parsed = {"sequences": RAW, "raw": RAW}
    full = _msa_from_parsed(parsed, 3, prot_letter_to_token, visited=set())
    capped = _msa_from_parsed(parsed, 3, prot_letter_to_token, visited=set(), limit=limit)
    n = 1 + min(limit, full[0].shape[0] - 1)
    for a, b in zip(full[:3], capped[:3], strict=True):
        assert torch.equal(a[:n], b)
    assert capped[3] == full[3][:n]


def test_zero_residue_rows() -> None:
    msa, deletion, _, _ = _msa_from_parsed({"sequences": ["", "a", "bb"]}, 0, prot_letter_to_token, default_query=[])
    # The canonical query row, and the two rows after the file's own query row.
    assert msa.shape == (3, 0) and deletion.shape == (3, 0)
    assert np.array_equal(msa.numpy(), np.zeros((3, 0), dtype=np.int64))


def test_context_generator_keeps_the_first_rows_of_a_deep_alignment() -> None:
    from bionemo_ir.models.boltz2.components.feature_context import Boltz2ContextGenerator

    msa = {"sequences": list("ABCDEF"), "raw": list("abcdef"), "descriptions": list("123456"), "comments": None}
    limited = Boltz2ContextGenerator(max_msa_seqs=4)._limit_depth(msa)
    assert limited["sequences"] == list("ABCD") and limited["raw"] == list("abcd")
    assert limited["descriptions"] == list("1234") and limited["comments"] is None
    assert Boltz2ContextGenerator(metadata={"max_msa_seqs": 4})._limit_depth(msa)["sequences"] == list("ABCD")
    # No limit, a shallow alignment, and no alignment pass through untouched.
    assert Boltz2ContextGenerator()._limit_depth(msa) is msa
    assert Boltz2ContextGenerator(max_msa_seqs=10)._limit_depth(msa) is msa
    assert Boltz2ContextGenerator(max_msa_seqs=4)._limit_depth(None) is None


@pytest.mark.parametrize("entry", [{"raw": ["AC"]}, {"raw": ["AC"], "sequences": None}])
def test_depth_limit_preserves_query_fallback_without_sequences(entry: dict) -> None:
    from bionemo_ir.models.boltz2.components.feature_context import Boltz2ContextGenerator

    generator = Boltz2ContextGenerator(max_msa_seqs=1)
    msa = generator._limit_depth(generator._load_msa_entry([entry]))
    assert msa is entry
    query = [token_ids["ALA"], token_ids["CYS"]]
    rows = _msa_from_parsed(msa, 2, prot_letter_to_token, default_query=query)[0]
    assert rows.tolist() == [query]


def test_the_first_row_is_the_query_only_when_asked_to_treat_it_so() -> None:
    query = [token_ids["ALA"], token_ids["UNK"], token_ids["ASP"]]
    msa = {"sequences": ["ASD", "AGD"], "raw": ["ASD", "AGD"]}
    # The query holds an unknown token where the file has S, so by letters the file's row 0 is a different sequence.
    kept = _msa_from_parsed(msa, 3, prot_letter_to_token, default_query=query)[0]
    assert kept.shape[0] == 2  # canonical query, and row 1: the file's row 0 is the query
    keep_all = _msa_from_parsed(msa, 3, prot_letter_to_token, default_query=query, first_row_is_query=False)[0]
    assert keep_all.shape[0] == 3  # row 0 stays, as its letters differ from the canonical query


@pytest.mark.parametrize("depth", [0, -1])
def test_context_generator_rejects_a_nonpositive_msa_depth(depth: int) -> None:
    from bionemo_ir.models.boltz2.components.feature_context import Boltz2ContextGenerator

    with pytest.raises(ValueError, match="max_msa_seqs"):
        Boltz2ContextGenerator(max_msa_seqs=depth)
