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
"""Pin every expandable segment of a structure file to its lower bound, so that its realized length is not drawn.

Usage: ``python pin_segment_lengths.py SRC DST.cif.zst``. ``SRC`` is a ``.cif``, ``.cif.gz`` or ``.cif.zst``.

A segment ``a-b`` becomes ``a-a`` in every row of ``_atom_site``, in the two segment-bound columns of that row, and in
every other line that names the segment (``struct_conn`` partner names, ``_rfd_design.sampled_contig``). Upstream draws
the length from a range, BioIR draws its own, and the two draws cannot match, so a golden batch needs a fixed length.
A file with no range segment is only recompressed.
"""

import gzip
import io
import re
import sys
from pathlib import Path

import zstandard

_BOUNDS = ("annotation_expsegmin_1_residue", "annotation_expsegmax_1_residue")


def pin(text: str) -> str:
    lines = text.split("\n")
    columns: list[str] = []
    ranges: dict[str, str] = {}
    in_atoms = False
    for line in lines:
        if line.startswith("_atom_site."):
            columns.append(line.split(".")[1].strip())
            in_atoms = True
        elif in_atoms and line.startswith(("ATOM", "HETATM")):
            tokens = line.split()
            for token in tokens:
                low, _, high = token.partition("-")
                if low.isdigit() and high.isdigit() and low != high:
                    ranges[token] = f"{low}-{low}"
        elif in_atoms and line.startswith("#"):
            in_atoms = False
    out = []
    in_atoms = False
    for line in lines:
        if line.startswith(("ATOM", "HETATM")) and ranges:
            tokens = line.split()
            hit = [i for i, token in enumerate(tokens) if token in ranges]
            if hit:
                low = ranges[tokens[hit[0]]].split("-")[0]
                tokens = [ranges.get(token, token) for token in tokens]
                for name in _BOUNDS:
                    tokens[columns.index(name)] = low
                line = " ".join(tokens)
        else:
            for old, new in ranges.items():
                line = re.sub(rf"(?<![\d-]){old}(?![\d-])", new, line)
        out.append(line)
    return "\n".join(out)


def main() -> None:
    source, target = Path(sys.argv[1]), Path(sys.argv[2])
    raw = source.read_bytes()
    if source.name.endswith(".zst"):
        raw = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(raw)).read()
    elif source.name.endswith(".gz"):
        raw = gzip.decompress(raw)
    target.write_bytes(zstandard.ZstdCompressor(level=19).compress(pin(raw.decode()).encode()))


if __name__ == "__main__":
    main()
