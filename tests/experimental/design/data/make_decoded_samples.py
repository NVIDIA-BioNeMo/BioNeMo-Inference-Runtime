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

``--designed RES`` writes ``<name>_decoded_insertion.npz`` instead: the same stand-in, except that a designable
token decodes to ``RES``, with every atom that residue occupies, rather than to glycine. An unindexed motif can
only be placed on a token whose residue holds its atoms, by name or by element, and glycine holds none beyond the
backbone, so the glycine stand-in can show only the path where upstream drops the mapping.
``make_insertion_refs.py`` reads this one, with ``GLN``, which holds every motif of the three ``mcsa`` cases.
"""

import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch

from bionemo_ir.data.parsers.annotated_structure import read_annotated_structure, realize_segments
from bionemo_ir.models.rfproteina.components import restore
from bionemo_ir.models.rfproteina.components.features import featurize

#: The residue a designable token decodes to. Glycine occupies the fewest slots, so no decoded atom is invented.
DESIGNED = "GLY"


def decoder_predictions(features: Mapping[str, torch.Tensor], designed: str = DESIGNED) -> dict[str, torch.Tensor]:
    """Return fixed predictions for the workflow and the upstream export fixtures.

    Args:
        features: The batch of the input.
        designed: The residue a token the input leaves open decodes to, with the atoms that residue occupies.
    """
    names = restore._class_names()
    sequence = features["condition_sequence_1_residue"]
    open_token = sequence == names.index("<M>")
    aatype = torch.where(open_token, torch.full_like(sequence, names.index(designed)), sequence)
    # Glycine occupies no slot the input does not already give a token, so the atoms are the input's, which is what
    # every reference made with the default was built from. A larger residue has to state the slots it occupies,
    # or the token would decode to a residue whose atoms are missing.
    present = features["atom37_mask"]
    if designed != DESIGNED:
        occupied = torch.zeros_like(features["atom37_mask"])
        for slot in restore._vocabulary().atom37_occupancy()[names.index(designed)]:
            occupied[..., int(slot)] = True
        present = torch.where(open_token[..., None], occupied, present)
    return {
        "coors_nm": features["coords"].float() / 10.0,
        "emit_mask": features["padding_mask"]
        & ~features["is_in_context_conditioning"]
        & features["supports_local_latent"],
        "aatype_max": aatype,
        "atom_presence_logits": torch.where(present, 1.0, -1.0),
    }


def decoded_sample(features: dict[str, torch.Tensor], designed: str = DESIGNED) -> dict[str, torch.Tensor]:
    """Apply the decode policy to the fixed predictions.

    Args:
        features: The batch of the input.
        designed: The residue for tokens the input leaves open.
    """
    predictions = decoder_predictions(features, designed)
    backbone = predictions["coors_nm"][..., 1, :]
    return restore.decode_to_atoms(predictions, features, None, condition_on_sequence=False, backbone=backbone)


def main() -> None:
    arguments = sys.argv[1:]
    designed = DESIGNED
    if "--designed" in arguments:
        at = arguments.index("--designed")
        designed = arguments[at + 1]
        del arguments[at : at + 2]
    out = Path(arguments[0])
    out.mkdir(parents=True, exist_ok=True)
    for spec in arguments[1:]:
        name, path = spec.split("=", 1)
        structure = realize_segments(read_annotated_structure(Path(path)), rng=np.random.default_rng(0))
        decoded = decoded_sample(featurize(structure), designed)
        suffix = "_decoded" if designed == DESIGNED else "_decoded_insertion"
        np.savez_compressed(out / f"{name}{suffix}.npz", **{key: value.numpy() for key, value in decoded.items()})
        print(name, {key: tuple(value.shape) for key, value in decoded.items()})


if __name__ == "__main__":
    main()
