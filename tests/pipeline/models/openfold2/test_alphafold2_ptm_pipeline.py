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

"""``alphafold2_{k}_ptm`` loaded from a JAX ``.npz`` through ``build_workflow``, on a GPU."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from bionemo_ir import EXAMPLES_DIR
from bionemo_ir.experimental.workflows import ExecutionSpec, WorkflowConfig, build_workflow
from bionemo_ir.experimental.workflows.tasks.folding import FoldingEngineSpec, FoldingStagesSpec
from bionemo_ir.experimental.workflows.tasks.folding.stages.configs import (
    FeatureGeneratorStageConfig,
    WriterStageConfig,
)
from bionemo_ir.hubs import resolve_local_checkpoint_path
from examples.folding.run_demo import load_requests
from tests.common.test_utils.seeding import DEFAULT_SEED, seed_everything


@pytest.mark.parametrize(
    ("model_source", "sample"),
    [("alphafold2_1_ptm", "T1047s1_with_template.json"), ("alphafold2_3_ptm", "T1031.json")],
)
def test_ptm_npz_gives_ptm_and_pae(model_source: str, sample: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    checkpoint = resolve_local_checkpoint_path(model_source)
    env = f"{model_source.upper()}_CKPT"
    if checkpoint is None or checkpoint.suffix != ".npz":
        pytest.skip(f"Set {env} to the matching .npz file")
    config = WorkflowConfig(
        engine=FoldingEngineSpec(model_source=model_source),
        stages=FoldingStagesSpec(
            feature_generator=FeatureGeneratorStageConfig(init_context={"random_seed": DEFAULT_SEED}),
            writer=WriterStageConfig(output_path=None, format="pdb"),
        ),
        execution=ExecutionSpec(backend="inline"),
    )
    (request,) = load_requests(EXAMPLES_DIR / "data" / "samples" / "monomers" / sample)
    n = len(request["polymers"][0]["sequence"])

    def predict(path: Path) -> tuple[dict[str, np.ndarray], str]:
        # A missing path would let the hub fall back to another checkpoint.
        assert path.is_file(), path
        monkeypatch.setenv(env, str(path))
        seed_everything()
        with build_workflow(config) as workflow:
            (result,) = workflow.run([request])
        assert not result.error, result.error
        (candidate,) = result.candidates
        scores = json.loads(candidate.payload["scores"])
        metrics = {key: np.asarray(scores[key]) for key in ("ptm", "plddt", "pae", "max_pae")}
        return metrics, candidate.payload["output_raw"]

    scores, pdb = predict(checkpoint)
    assert "ATOM" in pdb
    assert 0.0 < scores["ptm"] < 1.0
    assert scores["pae"].shape == (n, n)
    assert scores["plddt"].shape == (n,)
    assert all(np.isfinite(value).all() for value in scores.values())

    reference = checkpoint.with_suffix(".pt")
    if reference.is_file():
        expected, expected_pdb = predict(reference)
        for key in scores:
            np.testing.assert_allclose(scores[key], expected[key], rtol=0, atol=1e-3, err_msg=key)
        assert pdb == expected_pdb
