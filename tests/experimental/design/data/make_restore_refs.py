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
"""Restore a decoded sample with the upstream design code, and save the structure it produces.

This is the output-side counterpart of ``make_conditioned_refs.py``. It takes a decoded sample that BioIR produced
(``<name>_decoded.npz``, written by ``make_decoded_samples.py``), runs the upstream export on it, and saves the
restored ``AtomArray`` as ``<name>_restored.npz``: ``coord`` and one ``ann/<category>`` array per annotation. The
comparison is therefore of the restore step alone -- both sides start from the same decoded atoms.

Usage, from the upstream checkout, with the interpreter of its environment::

    CLUSTER=local PROJECT_ROOT=<upstream> DATA_PATH=<any dir> PYTHONPATH=<upstream>/src \
        python make_restore_refs.py OUT_DIR NAME=INPUT_PATH ...

``INPUT_PATH`` must be the same pinned file the decoded sample was made from, so that both sides realize the same
segment lengths. The upstream steps are ``process_single_sample_to_atom_array`` and ``annotate_unindexed_insertion``,
which is what an inference run calls before it writes the design.
"""

import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from rfproteina.datapipes.collate import collate_batch
from rfproteina.datapipes.pipeline import build_design_validation_pipeline
from rfproteina.inference_utils.datasets import DesignProblemDataset
from rfproteina.transforms.unindexing import annotate_unindexed_insertion
from rfproteina.utils.structure_export import process_single_sample_to_atom_array


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    seed = int(os.environ.get("SEED", "11"))
    for spec in sys.argv[2:]:
        name, path = spec.split("=", 1)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        pipeline = build_design_validation_pipeline(metrics_tags=None, path_length_search_cutoff=64)
        sample = DesignProblemDataset([path], transform=pipeline, num_replicates=1)[0]
        atom_array = dict(batch := collate_batch([sample], schema=_SCHEMA))["atom_array"]
        del batch
        if isinstance(atom_array, list):
            atom_array = atom_array[0]
        with np.load(out / f"{name}_decoded.npz") as dump:
            decoded = {key: torch.from_numpy(dump[key]) for key in dump.files}
        result = process_single_sample_to_atom_array(
            coords=decoded["coors"][0],
            residue_type=decoded["residue_type"][0],
            padding_mask=decoded["padding_mask"][0],
            input_atom_array=atom_array,
            atom_mask=decoded["atom_mask"][0],
        )
        full = result["full_array_with_unindexed"]
        restored = annotate_unindexed_insertion(
            full if full is not None else result["generated_atom_array"], result["predicted_insertion_mapping"]
        )
        arrays = {"coord": restored.coord}
        for category in restored.get_annotation_categories():
            values = restored.get_annotation(category)
            arrays[f"ann/{category}"] = values.astype(str) if values.dtype == object else values
        np.savez_compressed(out / f"{name}_restored.npz", **arrays)
        print(name, restored.array_length(), "atoms,", len(arrays) - 1, "annotations")


_SCHEMA = "rfproteina.datapipes.schema.proteina.ProteinaDataSample"

if __name__ == "__main__":
    main()
