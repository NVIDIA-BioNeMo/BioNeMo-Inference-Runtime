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
"""Write the decoded sample that a design of a benchmark input would produce, for the restore comparison.

A real design needs a GPU and a checkpoint. The restore step does not read either: it reads the residues the model
decoded, the atoms it placed and where it placed them. This script stands a design in for the model -- every token
keeps the atoms the input gave it, every token whose residue the input leaves open decodes to one residue, and the
coordinates are the input's own -- and runs the real decode policy on it. The result is the input of both
:func:`~bionemo_ir.models.rfproteina.components.restore.restore_structure` and the upstream export, so a comparison
of the two is a comparison of the restore step alone.

Usage, in a BioIR environment::

    python make_decoded_samples.py OUT_DIR NAME=INPUT_PATH ...

``INPUT_PATH`` is a pinned benchmark input (see ``pin_segment_lengths.py``). The output is ``<name>_decoded.npz``,
which ``make_restore_refs.py`` then reads from the upstream tree.
"""

import sys
from pathlib import Path

import numpy as np
import torch

from bionemo_ir.data.parsers.annotated_structure import read_annotated_structure, realize_segments
from bionemo_ir.models.rfproteina.components import restore
from bionemo_ir.models.rfproteina.components.features import featurize

#: The residue a designable token decodes to. Glycine occupies the fewest slots, so no decoded atom is invented.
DESIGNED = "GLY"


def decoded_sample(features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Return the decoded atoms of the stand-in design for ``features``."""
    names = restore._class_names()
    sequence = features["condition_sequence_1_residue"]
    predictions = {
        "coors_nm": features["coords"].float() / 10.0,
        "emit_mask": features["padding_mask"]
        & ~features["is_in_context_conditioning"]
        & features["supports_local_latent"],
        "aatype_max": torch.where(
            sequence == names.index("<M>"), torch.full_like(sequence, names.index(DESIGNED)), sequence
        ),
        "atom_presence_logits": torch.where(features["atom37_mask"], 1.0, -1.0),
    }
    backbone = features["coords"][..., 1, :].float() / 10.0
    return restore.decode_to_atoms(predictions, features, None, condition_on_sequence=False, backbone=backbone)


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for spec in sys.argv[2:]:
        name, path = spec.split("=", 1)
        structure = realize_segments(read_annotated_structure(Path(path)), rng=np.random.default_rng(0))
        decoded = decoded_sample(featurize(structure))
        np.savez_compressed(out / f"{name}_decoded.npz", **{key: value.numpy() for key, value in decoded.items()})
        print(name, {key: tuple(value.shape) for key, value in decoded.items()})


if __name__ == "__main__":
    main()
