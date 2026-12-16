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
"""Compare AF3 ranking with an optional OpenFold3 NIM checkout on identical inputs."""

import logging
import os
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from bionemo_ir.models.openfold3.components import postprocessor
from bionemo_ir.models.openfold3.components.common import encode_atom_name_chars_one_hot
from bionemo_ir.models.openfold3.const import NUM_RESTYPE_CLASSES

NIM_REPO = os.environ.get("OPENFOLD3_NIM_REPO")
pytestmark = pytest.mark.skipif(not NIM_REPO, reason="set OPENFOLD3_NIM_REPO to a checkout of openfold3-nim")


def _two_chain_inputs(seed: int) -> tuple[dict, dict]:
    """Five samples with a forced clash between the two protein chains in sample one."""
    rng = torch.Generator().manual_seed(seed)
    n, samples = 80, 5
    atoms = ["N", "CA", "C", "O"]
    n_atoms = n * len(atoms)
    batch = {
        "token_mask": torch.ones(1, n),
        "atom_mask": torch.ones(1, n_atoms),
        "atom_to_token_index": torch.arange(n).repeat_interleave(len(atoms))[None],
        "num_atoms_per_token": torch.full((1, n), len(atoms), dtype=torch.int32),
        "ref_atom_name_chars": encode_atom_name_chars_one_hot(atoms * n)[None],
        "restype": F.one_hot(torch.full((1, n), 3), num_classes=NUM_RESTYPE_CLASSES),
        "residue_index": torch.arange(n // 2, dtype=torch.int32).repeat(2)[None],
        "asym_id": torch.tensor([[1, 2]], dtype=torch.int32).repeat_interleave(n // 2, dim=1),
        "is_protein": torch.ones(1, n, dtype=torch.int32),
        "token_resnames": ["ALA"] * n,
        "token_mol_types": torch.zeros(n, dtype=torch.int64).numpy(),
    }
    positions = torch.randn(1, samples, n_atoms, 3, generator=rng)
    positions[:, :, n_atoms // 2 :] += 60
    positions[:, 1, n_atoms // 2 :] = positions[:, 1, : n_atoms // 2] + 0.3
    # The NIM reuses sample zero's frame mask. Keep masks identical here and test distinct masks in BioIR separately.
    output = {
        "atom_positions_predicted": positions,
        "plddt_logits": torch.randn(1, samples, n_atoms, 50, generator=rng),
        "pae_logits": torch.randn(1, samples, n, n, 64, generator=rng) * 3,
        "pde_logits": torch.randn(1, samples, n, n, 64, generator=rng) * 3,
        "distogram_logits": torch.randn(1, 1, n, n, 64, generator=rng) * 3,
        "valid_frame_mask": (torch.rand(1, 1, n, generator=rng) > 0.1).float().expand(1, samples, n),
    }
    return batch, output


@pytest.mark.parametrize("seed", range(4))
def test_af3_ranking_matches_nim(monkeypatch: pytest.MonkeyPatch, seed: int) -> None:
    # The NIM imports the inner decoder from the old BioIR package layout.
    monkeypatch.setitem(sys.modules, "bionemo_ir.pipeline.models.openfold3.postprocessor", postprocessor)
    monkeypatch.setitem(sys.modules, "api.logger", SimpleNamespace(create_logger=logging.getLogger))
    nim = runpy.run_path(str(Path(NIM_REPO) / "api" / "of3_postprocessor.py"))

    batch, output = _two_chain_inputs(seed)
    expected = nim["MultiSamplePostProcessor"]()(batch, output)["samples"]
    actual = postprocessor.PostProcessor(config={"ranking": "af3"}).samples(batch, output)
    assert [r["sample_index"] for r in actual] == [r["sample_index"] for r in expected]
    for got, want in zip(actual, expected, strict=True):
        for name in ("ranking_score", "has_clash", "gpde", "ptm", "iptm"):
            assert got[name] == pytest.approx(want[name], rel=1e-4, abs=1e-4, nan_ok=True), name
