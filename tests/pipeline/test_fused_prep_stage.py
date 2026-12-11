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
"""Tests for Ray CPU prep stage fusion (Parser + Tokenizer + FeatureGenerator in one actor)."""

from __future__ import annotations

import pickle

import pytest
import torch

from bionemo_ir.data.columns import INFERENCE_ERROR_COLUMN, STAGE_TIMING_COLUMN
from bionemo_ir.data.schemas import InputRequest, MSARecord, Polymer
from bionemo_ir.experimental.workflows import ExecutionSpec
from bionemo_ir.experimental.workflows.processor.base import SerialProcessor, _run_async, build_stage_udf
from bionemo_ir.experimental.workflows.stage import unpack_pipeline_row
from bionemo_ir.experimental.workflows.tasks.folding import FoldingAdapter, FoldingEngineSpec, FoldingStagesSpec
from bionemo_ir.experimental.workflows.tasks.folding.stages.fused_prep_stage import FusedPrepStage


def test_ray_prep_stages_fuses_by_default_and_respects_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = FoldingAdapter()
    engine = FoldingEngineSpec(model_source="openfold2_ptm_1")
    stages = FoldingStagesSpec()

    monkeypatch.setenv("BIOIR_FUSE_RAY_PREP", "1")
    fused = list(adapter.prep_stages(engine, stages, ExecutionSpec(backend="ray")))
    assert len(fused) == 1
    assert isinstance(fused[0], FusedPrepStage)

    monkeypatch.setenv("BIOIR_FUSE_RAY_PREP", "0")
    unfused = list(adapter.prep_stages(engine, stages, ExecutionSpec(backend="ray")))
    assert len(unfused) == 3

    # Inline / pipelined stay 3 separate stages (already zero-pickle in-process).
    monkeypatch.setenv("BIOIR_FUSE_RAY_PREP", "1")
    inline = list(adapter.prep_stages(engine, stages, ExecutionSpec(backend="inline")))
    assert len(inline) == 3


def test_fused_prep_stage_matches_unfused_output_timings_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = FoldingAdapter()
    engine = FoldingEngineSpec(model_source="openfold2_ptm_1")
    stages = FoldingStagesSpec(
        tokenizer={"init_context": {"random_seed": 123}},
        feature_generator={"init_context": {"random_seed": 123}},
    )

    monkeypatch.setenv("BIOIR_FUSE_RAY_PREP", "0")
    unfused_stages = list(adapter.prep_stages(engine, stages, ExecutionSpec(backend="ray")))
    monkeypatch.setenv("BIOIR_FUSE_RAY_PREP", "1")
    [fused_stage] = list(adapter.prep_stages(engine, stages, ExecutionSpec(backend="ray")))

    # Must be picklable for Ray worker dispatch.
    fused_stage = pickle.loads(pickle.dumps(fused_stage))

    seq = "ACDEFGHIKLMNPQRSTVWY"
    req_ok = InputRequest(
        input_id="ok_target",
        polymers=[Polymer(chain_id="A", sequence=seq, msas=[MSARecord(content=f">q\n{seq}\n>h1\n{seq}\n")])],
    )
    req_bad = InputRequest(
        input_id="bad_target",
        polymers=[Polymer(chain_id="A", sequence=seq, msas=[MSARecord(content=f">q\n{seq}\n>bad\nAC*EF\n")])],
    )
    batch_in = SerialProcessor._rows_to_columnar(
        [
            {"record": dict(req_ok), "__record_id": "ok_target"},
            {"record": dict(req_bad), "__record_id": "bad_target"},
        ]
    )

    # Run unfused (with Ray-style pickling enabled on each stage).
    cur = batch_in
    for st in unfused_stages:
        udf = build_stage_udf(st)
        udf.pickle_packed_rows = True
        udf.prepare()
        cur = _run_async(SerialProcessor._run_udf(udf, cur))
    unfused_rows = [unpack_pipeline_row(r) for r in SerialProcessor._columnar_to_rows(cur)]

    # Run fused (with Ray-style pickling enabled on the single stage output).
    fused_udf = build_stage_udf(fused_stage)
    fused_udf.pickle_packed_rows = True
    fused_out = _run_async(SerialProcessor._run_udf(fused_udf, batch_in))
    fused_rows = [unpack_pipeline_row(r) for r in SerialProcessor._columnar_to_rows(fused_out)]

    # Row 0: bit-identical tensors + all 3 per-stage timings preserved.
    ok_u, ok_f = unfused_rows[0], fused_rows[0]
    assert ok_f[INFERENCE_ERROR_COLUMN]["error_msg"] is None
    assert set(ok_f[STAGE_TIMING_COLUMN]) == {"ParserUDF", "TokenizerUDF", "FeatureGeneratorUDF"}
    for key, val in ok_u.items():
        if isinstance(val, torch.Tensor):
            assert torch.equal(ok_f[key], val), f"Mismatch on tensor {key}"

    # Row 1: exact error isolation preserved.
    assert fused_rows[1][INFERENCE_ERROR_COLUMN]["error_msg"] == unfused_rows[1][INFERENCE_ERROR_COLUMN]["error_msg"]
    assert "bad_target" in fused_rows[1][INFERENCE_ERROR_COLUMN]["error_msg"]
