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
"""Write per-atom condition columns into the ``_atom_site`` loop of an mmCIF file.

Usage: ``python add_condition_columns.py rasa-hotspot SRC.cif DST.cif`` writes the probe
``all20_rasa_hotspot.cif``: a RASA bin that cycles over the four values and a hotspot on every seventh heavy atom,
both zero on a hydrogen. ``python add_condition_columns.py centroid SRC.cif DST.cif`` writes
``de_novo_9cc5_centroid.cif``: a chain-centroid condition on every atom of the two chains of
``de_novo_proteins/9CC5``, each the mean of its own chain's coordinates moved by ``(1, 2, 3)``.

Every benchmark input with a RASA or chain-centroid condition also holds a ligand, so these probes are the only
inputs that pin those two conditions against upstream; see ``PROVENANCE.md``.
"""

import sys
from pathlib import Path


def add(text: str, columns: dict) -> str:
    """Return ``text`` with one column per entry of ``columns``, each filled by ``fn(atom_index, tokens, header)``."""
    lines = text.split("\n")
    out: list[str] = []
    header: list[str] = []
    in_loop = False
    index = 0
    for line in lines:
        if line.startswith("_atom_site."):
            header.append(line.split(".", 1)[1].strip())
            in_loop = True
        elif in_loop and line.startswith(("ATOM", "HETATM")):
            tokens = line.split()
            line = " ".join(tokens + [str(fill(index, tokens, header)) for fill in columns.values()])
            index += 1
        elif in_loop and line.startswith("#"):
            in_loop = False
        out.append(line)
    last = max(number for number, line in enumerate(out) if line.startswith("_atom_site."))
    for offset, name in enumerate(columns):
        out.insert(last + 1 + offset, f"_atom_site.{name}")
    return "\n".join(out)


def chain_centroid(text: str) -> str:
    """Return ``text`` with a ``condition_ChainCentroid_1_atom`` category: each chain's own mean, moved by (1, 2, 3)."""
    lines = text.split("\n")
    header: list[str] = []
    in_loop = False
    chains: list[str] = []
    coords: dict[str, list[tuple[float, float, float]]] = {}
    for line in lines:
        if line.startswith("_atom_site."):
            header.append(line.split(".", 1)[1].strip())
            in_loop = True
        elif in_loop and line.startswith(("ATOM", "HETATM")):
            tokens = line.split()
            chain = tokens[header.index("label_asym_id")]
            chains.append(chain)
            values = [tokens[header.index(f"Cartn_{axis}")] for axis in "xyz"]
            if all(value not in ("nan", ".", "?") for value in values):
                coords.setdefault(chain, []).append(tuple(float(value) for value in values))
    everywhere = [point for points in coords.values() for point in points]

    def centroid(points: list) -> list[float]:
        axes = zip(*points, strict=True)
        return [round(sum(axis) / len(axis) + offset, 4) for offset, axis in zip((1.0, 2.0, 3.0), axes, strict=True)]

    # A chain of placeholders has no coordinate of its own, and the condition is all or nothing, so it takes the mean
    # over every atom that has one.
    centroids = {chain: centroid(coords.get(chain, everywhere)) for chain in set(chains)}
    rows = [
        "loop_",
        "_condition_ChainCentroid_1_atom.idx0",
        "_condition_ChainCentroid_1_atom.val0",
        "_condition_ChainCentroid_1_atom.val1",
        "_condition_ChainCentroid_1_atom.val2",
    ]
    for index, chain in enumerate(chains):
        x, y, z = centroids[chain]
        rows.append(f"{index} {x} {y} {z}")
    return text.rstrip("\n") + "\n#\n" + "\n".join(rows) + "\n#\n"


def main() -> None:
    mode, source, target = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    if mode == "centroid":
        target.write_text(chain_centroid(source.read_text()))
        return

    def rasa(index: int, tokens: list[str], header: list[str]) -> int:
        return 0 if tokens[header.index("type_symbol")] in ("H", "D") else index % 4

    def hotspot(index: int, tokens: list[str], header: list[str]) -> str:
        heavy = tokens[header.index("type_symbol")] not in ("H", "D")
        return "True" if heavy and index % 7 == 0 else "False"

    columns = {"condition_rasa-binned_1_atom": rasa, "condition_hotspot_1_atom": hotspot}
    target.write_text(add(source.read_text(), columns))


if __name__ == "__main__":
    main()
