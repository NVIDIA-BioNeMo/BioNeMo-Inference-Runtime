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
"""Restore a decoded sample *with* insertion logits, and save the structure upstream produces.

``make_restore_refs.py`` restores a sample without the insertion head's logits, so an unindexed motif stays
unmapped. This script is the same steps with the logits supplied, which is what an inference run does: upstream reads
them into a token mapping (``build_predicted_insertion_mapping``) and places each unindexed motif onto the generated
token it names (``annotate_unindexed_insertion``).

A real design needs a GPU and a checkpoint, and the mapping step reads neither; it reads the logits as a score
matrix. The logits are therefore built here rather than sampled from a model, and ``<name>_insertion.npz`` holds the
matrix beside the restored arrays, so the test reads the very matrix this run used and the comparison is of the
mapping and the placement alone.

The matrix is a seeded draw, so the head points each motif at an arbitrary token of its chain, which is what the
fixture wants: nothing about the placement should depend on which token the head chose. Whether the mapping can then
be applied is a property of the design. The three ``mcsa`` cases decode to glutamine, which holds every one of their
motifs by name or by element, and upstream applies the mapping; ``motif_unindexed_1bcf`` has motifs no single
residue holds, and upstream drops it, which pins the soft-fail path.

Usage, from the upstream checkout, with the interpreter of its environment::

    CLUSTER=local PROJECT_ROOT=<upstream> DATA_PATH=<any dir> PYTHONPATH=<upstream>/src \
        python make_insertion_refs.py OUT_DIR NAME=INPUT_PATH ...

``INPUT_PATH`` must be the same pinned file the decoded sample was made from, so that both sides realize the same
segment lengths. The decoded sample is ``<name>_decoded_insertion.npz``, which
``make_decoded_samples.py --designed GLN`` writes: a design of glycines holds no motif's atoms, so the mapping
could never be applied to one.

Besides the restored structure the reference holds what the mapping step was given and what upstream made of it:
the logits, the mapping, the chain of every token of the array the mapping is read over, and the two counts
upstream's ``UnindexedInsertionMappingMetric`` reports for the result.
"""

import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from atomworks.ml.utils.token import get_token_starts
from rfproteina.datapipes.collate import collate_batch
from rfproteina.datapipes.pipeline import build_design_validation_pipeline
from rfproteina.inference_utils.datasets import DesignProblemDataset
from rfproteina.metrics.unindexed_insertion_metric import UnindexedInsertionMappingMetric
from rfproteina.transforms.unindexing import annotate_unindexed_insertion
from rfproteina.utils.structure_export import process_single_sample_to_atom_array

#: The generator the logits are drawn from.
LOGITS_SEED = 17


def insertion_logits(tokens: int, seed: int = LOGITS_SEED) -> torch.Tensor:
    """Return the ``[tokens, tokens]`` stand-in insertion logits, drawn the same way on both sides."""
    return torch.from_numpy(np.random.default_rng(seed).standard_normal((tokens, tokens)).astype(np.float32))


def main() -> None:
    arguments = sys.argv[1:]
    out = Path(arguments[0])
    out.mkdir(parents=True, exist_ok=True)
    seed = int(os.environ.get("SEED", "11"))
    for spec in arguments[1:]:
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
        with np.load(out / f"{name}_decoded_insertion.npz") as dump:
            decoded = {key: torch.from_numpy(dump[key]) for key in dump.files}
        logits = insertion_logits(int(decoded["padding_mask"].shape[1]))
        result = process_single_sample_to_atom_array(
            coords=decoded["coors"][0],
            residue_type=decoded["residue_type"][0],
            padding_mask=decoded["padding_mask"][0],
            input_atom_array=atom_array,
            atom_mask=decoded["atom_mask"][0],
            insertion_logits=logits,
        )
        mapping = result["predicted_insertion_mapping"]
        full = result["full_array_with_unindexed"]
        restored = annotate_unindexed_insertion(full if full is not None else result["generated_atom_array"], mapping)
        # The mapping itself is saved beside the structure, so the test pins how the logits were read as well as
        # what the placement did with the result. Its keys are upstream's token ids; the test reads the order.
        # The metric upstream reports for the result, which the test compares against BioIR's own counts.
        measured = UnindexedInsertionMappingMetric().compute(
            predicted_atom_array=restored,
            full_array_with_unindexed=full,
            predicted_insertion_mapping=mapping,
        )
        # The chain of every token of the array the mapping is read over, generated first and unindexed after, so
        # the test can check that BioIR groups the tokens into chains the same way.
        chains = full[get_token_starts(full)].chain_id if full is not None else np.empty(0, dtype=str)
        arrays = {
            "coord": restored.coord,
            "insertion_logits": logits.numpy(),
            "mapping_source": np.array(sorted(mapping), dtype=np.int64),
            "mapping_target": np.array([mapping[key] for key in sorted(mapping)], dtype=np.int64),
            "metric_n_unmapped_tokens": np.float64(measured["n_unmapped_tokens"]),
            "metric_n_sequence_mismatches": np.float64(measured["n_sequence_mismatches"]),
            "full_array_chain_id": np.asarray(chains).astype(str),
        }
        for category in restored.get_annotation_categories():
            values = restored.get_annotation(category)
            arrays[f"ann/{category}"] = values.astype(str) if values.dtype == object else values
        np.savez_compressed(out / f"{name}_insertion.npz", **arrays)
        print(name, restored.array_length(), "atoms,", len(mapping), "mapped,", measured)


_SCHEMA = "rfproteina.datapipes.schema.proteina.ProteinaDataSample"

if __name__ == "__main__":
    main()
