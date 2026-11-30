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
"""Run the upstream design data pipeline on inputs and save each collated batch (CPU, no model).

Usage, from the upstream checkout, with the interpreter of its environment::

    CLUSTER=local PROJECT_ROOT=<upstream> DATA_PATH=<any dir> PYTHONPATH=<upstream>/src \
        python make_conditioned_refs.py OUT_DIR NAME=INPUT_PATH[:TAG,TAG] ...

``NAME`` is the file stem the input must have, so that ``example_id`` is ``NAME``. The tags are the ``metrics_tags``
of the benchmark's own config (``configs/datasets/val/``); only ``na_ss_conditioning`` changes the batch. The batch is
the one ``generate.py`` collates: the validation pipeline with the bond-path cutoff 64, the released bundle's, and
``collate_batch`` with ``ProteinaDataSample``. Seed 11 as in ``PROVENANCE.md``; no key of these batches depends on it.
"""

import importlib.util
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from rfproteina.datapipes.collate import collate_batch
from rfproteina.datapipes.pipeline import build_design_validation_pipeline
from rfproteina.inference_utils.datasets import DesignProblemDataset

# ``tests`` is also a package of the upstream tree, so the fixture module is loaded by path.
_spec = importlib.util.spec_from_file_location("design_fixtures", Path(__file__).parent.parent / "fixtures.py")
_fixtures = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fixtures)


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    seed = int(os.environ.get("SEED", "11"))
    for spec in sys.argv[2:]:
        name, rest = spec.split("=", 1)
        path, _, tags = rest.partition(":")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        pipeline = build_design_validation_pipeline(
            metrics_tags=tags.split(",") if tags else None, path_length_search_cutoff=64
        )
        sample = DesignProblemDataset([path], transform=pipeline, num_replicates=1)[0]
        batch = collate_batch([sample], schema="rfproteina.datapipes.schema.proteina.ProteinaDataSample")
        keep = {
            k: v for k, v in dict(batch).items() if torch.is_tensor(v) or isinstance(v, str | int | float | bool | list)
        }
        for key in ("atom_array", "metrics_tags"):
            keep.pop(key, None)
        _fixtures.save_tree(out / f"{name}_batch.npz", keep)
        print(name, len(keep), "keys")


if __name__ == "__main__":
    main()
