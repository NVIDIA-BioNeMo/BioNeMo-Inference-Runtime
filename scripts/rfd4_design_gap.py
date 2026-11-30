#!/usr/bin/env python3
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

"""Reproduce: how far BioIR's RFD4 design pipeline runs each accuracy benchmark input.

Calls the stages a BioIR-native design run would use on every scored input of the 19
accuracy subsets, and reports where each one stops. No GPU: nothing loads a model.

    --stage featurize   read, realize_segments, featurize (the default)
    --stage restore     the above, then decode_to_atoms and restore_structure
    --stage write       the above, then design_cif_text

The restore stage stands a design in for the model: every token keeps the atoms the
input gave it, every designable token decodes to one residue, and the sampled
coordinates are the input's own. That is the shape of a real design, so the step runs
the same code a run would.

    PYTHONPATH=<BioIR tree> python rfd4_design_gap.py --benchmarks <RFD4-Proteina>/data/benchmarks
    PYTHONPATH=<BioIR tree> python rfd4_design_gap.py --benchmarks ... --stage restore

The restore stage builds its stand-in design with
``tests/experimental/design/data/make_decoded_samples.py`` of the BioIR tree, which is
why that tree has to be on the path.
    python rfd4_design_gap.py --benchmarks ... --one ppi_bb_only/pdl1   # single input

Inputs ship with RFD4-Proteina v0.0.3:
    git clone --branch v0.0.3 https://github.com/RosettaCommons/RFD4-Proteina.git
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from bionemo_ir.data.parsers.annotated_structure import read_annotated_structure, realize_segments
from bionemo_ir.data.writers.design_cif import design_cif_text
from bionemo_ir.models.rfproteina.components.features import featurize
from bionemo_ir.models.rfproteina.components.restore import restore_structure
from tests.experimental.design.data.make_decoded_samples import decoded_sample

# The 19 subsets the accuracy suite scores.
SUBSETS = (
    "centroid_conditioning",
    "de_novo_proteins",
    "interchain_interaction_conditioning",
    "mcsa_37",
    "mcsa_37_fixed_ligand",
    "mcsa_37_no_ligand",
    "monomer",
    "monomer_helical",
    "monomer_ig",
    "motif_data_aa",
    "motif_indexed",
    "motif_indexed_internal_coords",
    "motif_unindexed",
    "paper_model_rasa_inference",
    "ppi_all_atom",
    "ppi_bb_only",
    "pseudoknot",
    "sm_binder",
    "ss_conditioned_proteina",
)

# Present in the tree but not scored by the suite, so excluded to match its count of 251.
EXCLUDED = frozenset(
    {
        "ss_conditioned_proteina/2o5n_ppi_3d_conditioned",
        "ss_conditioned_proteina/2o5n_ppi_3d_conditioned_from_train",
        "ss_conditioned_proteina/3wzs_light_2d_and_seq_conditioned",
        "ss_conditioned_proteina/6e7s_unconditioned",
    }
)


def _name(path: Path) -> str:
    n = path.name
    for suffix in (".zst", ".gz"):
        if n.endswith(suffix):
            n = n[: -len(suffix)]
    return n.removesuffix(".cif")


def collect(root: Path) -> dict[str, Path]:
    """Every scored input, keyed `<subset>/<input>`. Subsets sit flat or one level deep."""
    found: dict[str, Path] = {}
    for subset in SUBSETS:
        dirs = [d for d in (root / subset, *root.glob(f"*/{subset}")) if d.is_dir()]
        if not dirs:
            raise SystemExit(f"subset {subset!r} not found under {root}")
        for f in sorted(dirs[0].glob("*.cif*")) + sorted(dirs[0].glob("*/*.cif*")):
            key = f"{subset}/{_name(f)}"
            if key not in EXCLUDED:
                found[key] = f
    return found


def probe(path: Path, stage_wanted: str = "featurize") -> tuple[str, str]:
    """Return (stage_or_OK, first line of the error)."""
    stage = "read"
    try:
        structure = read_annotated_structure(path)
        stage = "realize_segments"
        structure = realize_segments(structure, rng=np.random.default_rng(0))
        stage = "featurize"
        features = featurize(structure)
        if stage_wanted in ("restore", "write"):
            stage = "decode_to_atoms"
            decoded = decoded_sample(features)
            stage = "restore"
            design = restore_structure(decoded, features, structure)
            if stage_wanted == "write":
                stage = "write"
                design_cif_text(design)
        return "OK", ""
    except Exception as exc:  # noqa: BLE001 - the exception type is the result
        return f"{stage}:{type(exc).__name__}", str(exc).split("\n")[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmarks", required=True, type=Path, help="RFD4-Proteina/data/benchmarks")
    ap.add_argument(
        "--stage",
        choices=("featurize", "restore", "write"),
        default="featurize",
        help="last stage to run; 'restore' adds decode_to_atoms and restore_structure, 'write' adds design_cif_text",
    )
    ap.add_argument("--one", help="probe a single '<subset>/<input>' and print its error")
    ap.add_argument("--json", type=Path, help="write per-input results here")
    args = ap.parse_args()

    inputs = collect(args.benchmarks)

    if args.one:
        if args.one not in inputs:
            raise SystemExit(f"{args.one!r} not found; try e.g. ppi_bb_only/pdl1")
        stage, message = probe(inputs[args.one], args.stage)
        print(f"{args.one}\n  {stage}\n  {message}")
        return

    results = {key: probe(path, args.stage) for key, path in sorted(inputs.items())}
    passed = sum(1 for stage, _ in results.values() if stage == "OK")
    print(f"PASS {passed} of {len(results)} through {args.stage}")
    messages = Counter(m for s_, m in results.values() if s_ != "OK")
    for message, count in messages.most_common(12):
        print(f"  {count:4}  {message[:110]}")
    print("by stage:", dict(Counter(s.split(":")[0] for s, _ in results.values() if s != "OK")))
    print("by exception:", dict(Counter(s for s, _ in results.values() if s != "OK")))
    per = defaultdict(Counter)
    for key, (stage, _) in results.items():
        per[key.split("/")[0]][stage] += 1
    for subset in sorted(per):
        print(f"  {subset:<38} {dict(per[subset])}")
    if args.json:
        args.json.write_text(json.dumps({k: {"stage": s, "error": m} for k, (s, m) in results.items()}, indent=1))
        print("wrote", args.json)


if __name__ == "__main__":
    main()
