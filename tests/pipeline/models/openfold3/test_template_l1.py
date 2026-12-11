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

"""L1 regression tests for the OpenFold3 direct-CIF template featurization.

Seven fixtures under ``examples/data/samples/templates/``, each exercising
a distinct featurization case:

  7tpu  multi-template top-k + rejection + score-ordered slotting
  8k7x  modified-residue non-standard branch + entity_poly MSE->'M'
  7qsj  altloc="occupancy" distogram/unit-vector value divergence
  8c4d  partial-coverage template retained by aligned-subset keep/drop
  7r6r  mixed molecule types (protein + 2x DNA): pair mask
  8clz  non-standard branch on a symmetric 2-chain dimer
  5xgo  12-chain multichain: asym_id ordering + pair mask at scale

The pairwise tensors are O(n_tokens^2), so a compact signature is committed
instead of the raw tensors: the discrete per-token tensors in full plus stable
reductions of the pairwise ones.

The golden is generated from the current implementation. Its template selection
matches the shipped P2 baseline (OpenFold3 0.4.3 at submodule revision
``0bb17be5``) with the recorded template-gap-row fix applied.
Regenerate after an intentional change with::

    python tests/pipeline/models/openfold3/test_template_l1.py --regen-golden
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[3]
FIXTURE_DIR = _REPO / "examples" / "data" / "samples" / "templates"
GOLDEN_PATH = _HERE / "data" / "template_l1_golden.pt"

TARGETS = ["7tpu", "8k7x", "7qsj", "8c4d", "7r6r", "8clz", "5xgo"]
_UV_ATOL = 1e-2  # tolerance on the summed unit-vector reduction (deterministic)

_PT_MAP = {
    "protein": "PROTEIN",
    "rna": "RNA",
    "dna": "DNA",
    "ccd_ligand": "CCD_LIGAND",
    "smiles_ligand": "SMILES_LIGAND",
}


def _build_template_features(target: str) -> dict[str, torch.Tensor]:
    """Load a fixture JSON (path-based templates + MSA) and run the OF3 structure
    + template feature generators, returning the five ``template_*`` tensors.

    The MSA is loaded for a realistic input shape; template features are
    MSA-independent, so it does not affect the golden."""
    from io import StringIO

    from bionemo_ir.data.parsers import parse_a3m_content
    from bionemo_ir.data.schemas.basic import InputParsed, PolymerParsed, PolymerType, TemplateParsed
    from bionemo_ir.models.openfold3.components.feature_context import OpenFold3ContextGenerator
    from bionemo_ir.models.openfold3.components.feature_generators import (
        StructureFeatureGenerator,
        TemplateFeatureGenerator,
    )

    doc = json.loads((FIXTURE_DIR / f"{target}.json").read_text())[0]
    polymers = []
    for p in doc["polymers"]:
        templates = None
        if p.get("templates"):
            # Resolve path -> file content, exactly as the parser stage does.
            templates = [
                TemplateParsed(
                    content=(FIXTURE_DIR / e["path"]).read_text(),
                    format=e.get("format", "cif"),
                    chain_id=e.get("chain_id"),
                )
                for e in p["templates"]
            ]
        msas = None
        if p.get("msas"):
            a3m = (FIXTURE_DIR / p["msas"]).read_text()
            msas = [parse_a3m_content(StringIO(a3m))]
        # Each fixture polymer is a single chain, so take its scalar chain_id.
        cid = p["chain_id"]
        polymers.append(
            PolymerParsed(
                polymer_type=getattr(PolymerType, _PT_MAP[p["polymer_type"]]),
                chain_id=cid[0] if isinstance(cid, list) else cid,
                sequence=p.get("sequence"),
                msas=msas,
                paired_msas=None,
                templates=templates,
            )
        )

    parsed = InputParsed(input_id=target, polymers=polymers)
    row = OpenFold3ContextGenerator(config=None)(parsed)
    ctx = {"_row": row}
    sf = StructureFeatureGenerator(config=None, name="s")({}, ctx)
    trt = TemplateFeatureGenerator(config=None, name="t")({"token_index": sf["token_index"]}, ctx)
    if "template_distogram" not in trt:
        from bionemo_ir.models.openfold3.components.gpu_template import materialize_of3_template_pair_features

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        mat = materialize_of3_template_pair_features(
            {**{k: v.to(device) for k, v in trt.items()}, "asym_id": sf["asym_id"].to(device)}
        )
        trt["template_distogram"] = mat["template_distogram"].cpu()
        trt["template_unit_vector"] = mat["template_unit_vector"].cpu()
    trt["_n_tokens"] = torch.tensor(int(sf["token_index"].shape[0]))
    return trt


def _compact(feats: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Reduce the five template tensors to a small, CI-stable golden signature."""
    restype = feats["template_restype"]  # [T, N, 32] one-hot int
    assert torch.equal(restype.sum(-1), torch.ones_like(restype[..., 0])), (
        "template_restype expected one-hot over the class axis"
    )
    dg = feats["template_distogram"]  # [T, N, N, n_bins] one-hot
    valid = dg.sum(-1) > 0  # [T, N, N] valid pair mask
    uv = feats["template_unit_vector"]  # [T, N, N, 3] float
    return {
        "n_tokens": feats["_n_tokens"].to(torch.int64),
        "restype_argmax": restype.argmax(-1).to(torch.int16),
        "pseudo_beta_mask": feats["template_pseudo_beta_mask"].to(torch.bool),
        "backbone_frame_mask": feats["template_backbone_frame_mask"].to(torch.bool),
        "distogram_bin_hist": dg.reshape(-1, dg.shape[-1]).sum(0).to(torch.int64),
        "distogram_valid_pairs": valid.sum().to(torch.int64),
        "unit_vector_nonzero": (uv != 0).sum().to(torch.int64),
        "unit_vector_sum": uv.reshape(-1, 3).sum(0).to(torch.float64),
    }


def _assert_matches_golden(sig: dict, gold: dict, target: str) -> None:
    exact = [
        "n_tokens",
        "restype_argmax",
        "pseudo_beta_mask",
        "backbone_frame_mask",
        "distogram_bin_hist",
        "distogram_valid_pairs",
        "unit_vector_nonzero",
    ]
    for k in exact:
        assert torch.equal(sig[k], gold[k]), f"{target}: {k} mismatch vs golden"
    assert torch.allclose(sig["unit_vector_sum"], gold["unit_vector_sum"], atol=_UV_ATOL, rtol=0.0), (
        f"{target}: unit_vector_sum drift > {_UV_ATOL}"
    )


@pytest.mark.skipif(not GOLDEN_PATH.exists(), reason="golden not generated")
@pytest.mark.parametrize("target", TARGETS)
def test_template_l1_matches_golden(target: str) -> None:
    # weights_only=True: the golden is a tensor-only dict; avoid unpickling.
    golden = torch.load(GOLDEN_PATH, map_location="cpu", weights_only=True)
    assert target in golden, f"{target} missing from golden"
    sig = _compact(_build_template_features(target))
    _assert_matches_golden(sig, golden[target], target)


def test_no_template_placeholder_uses_one_equivalent_slot() -> None:
    from bionemo_ir.models.openfold3.components.feature_generators import TemplateFeatureGenerator
    from bionemo_ir.models.openfold3.const import GAP_IDX, NUM_RESTYPE_CLASSES

    n_tokens = 11
    features = TemplateFeatureGenerator(config=None, name="t")(
        {"token_index": torch.arange(n_tokens)},
        {"_row": {"templates_per_chain": {}}},
    )

    assert {value.shape[0] for value in features.values()} == {1}
    assert features["template_restype"].shape == (1, n_tokens, NUM_RESTYPE_CLASSES)
    expected_restype = torch.full((1, n_tokens), GAP_IDX)
    assert torch.equal(features["template_restype"].argmax(dim=-1), expected_restype)
    if "template_distogram" not in features:
        from bionemo_ir.models.openfold3.components.gpu_template import materialize_of3_template_pair_features

        features = materialize_of3_template_pair_features(
            {**features, "asym_id": torch.zeros(n_tokens, dtype=torch.int32)}
        )
    for name in (
        "template_pseudo_beta_mask",
        "template_backbone_frame_mask",
        "template_distogram",
        "template_unit_vector",
    ):
        assert torch.count_nonzero(features[name]).item() == 0


@pytest.mark.parametrize("distinct", [None, "query", "content", "chain"])
def test_template_selection_cache_is_request_local(distinct: str | None, monkeypatch: pytest.MonkeyPatch) -> None:
    from bionemo_ir.models.openfold3.components import template_logic
    from bionemo_ir.models.openfold3.components.feature_generators import TemplateFeatureGenerator
    from bionemo_ir.models.openfold3.const import MOL_TYPE_PROTEIN

    calls = []
    parses = []

    def select(**kwargs: object) -> None:
        calls.append(kwargs)

    def extract(content: str, fmt: str) -> dict[str, template_logic.ChainTemplateData]:
        parses.append((content, fmt))
        return {}

    monkeypatch.setattr(template_logic, "select_template_for_cif", select)
    monkeypatch.setattr(template_logic, "extract_template_chains", extract)
    template_a = {"content": "first", "chain_id": "X"}
    template_b = {
        "content": "second" if distinct == "content" else "first",
        "chain_id": "Y" if distinct == "chain" else "X",
    }
    row = {
        "templates_per_chain": {"A": [template_a], "B": [template_b]},
        "template_query_seq": {"A": "AAAAA", "B": "GGGGG" if distinct == "query" else "AAAAA"},
        "structure": {
            "token_chain_ids": ["A"] * 5 + ["B"] * 5,
            "token_res_ids": list(range(1, 6)) * 2,
            "token_mol_types": [MOL_TYPE_PROTEIN] * 10,
        },
    }
    generator = TemplateFeatureGenerator(config=None, name="t")
    batch = {"token_index": torch.arange(10)}
    first = generator(batch, {"_row": row})
    expected_calls = 1 if distinct is None else 2
    assert len(calls) == expected_calls
    expected_parses = 2 if distinct == "content" else 1
    assert len(parses) == expected_parses
    second = generator(batch, {"_row": row})
    assert len(calls) == expected_calls * 2
    assert len(parses) == expected_parses * 2
    for key in first:
        assert torch.equal(first[key], second[key])


def _regen_golden() -> None:
    golden = {}
    for t in TARGETS:
        golden[t] = _compact(_build_template_features(t))
        print(
            f"  {t}: n_tokens={int(golden[t]['n_tokens'])} "
            f"pb_mask_nz={int(golden[t]['pseudo_beta_mask'].sum())} "
            f"disto_pairs={int(golden[t]['distogram_valid_pairs'])}"
        )
    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(golden, GOLDEN_PATH)
    sz = GOLDEN_PATH.stat().st_size / 1024
    print(f"wrote {GOLDEN_PATH} ({sz:.1f} KB)")


if __name__ == "__main__":
    import sys

    if "--regen-golden" in sys.argv:
        _regen_golden()
    else:
        print(__doc__)


@pytest.mark.parametrize("active", [[], [0], [0, 2], [0, 1, 2, 3]])
def test_empty_template_slots(active: list[int]) -> None:
    import numpy as np

    from bionemo_ir.models.openfold3.components.feature_generators import _pad_template_slots

    values = torch.arange(len(active) * 6, dtype=torch.float32).reshape(len(active), 2, 3)
    before = values.clone()
    result = _pad_template_slots(values, np.asarray(active, dtype=int), 4)
    assert result.shape == (4, 2, 3)
    assert torch.equal(values, before)
    assert torch.equal(result[active], values)
    missing = sorted(set(range(4)) - set(active))
    assert torch.count_nonzero(result[missing]) == 0
    assert not torch.signbit(result[missing]).any()
    assert result.device.type == "cpu" and not result.requires_grad
