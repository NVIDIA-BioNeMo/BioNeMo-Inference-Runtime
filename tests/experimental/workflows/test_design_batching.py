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
"""Unit tests for RFProteina B>1 design batching, deferred restore, and batched BeamSearch."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from bionemo_ir._torch.memory.budget import MemoryEstimator, VRAMBudget, profile_for_model
from bionemo_ir.data.schemas import DesignRequest
from bionemo_ir.experimental.workflows.batching import (
    BatchableEngine,
    BatchPlanner,
    OfflineBatchConfig,
    estimate_request_length,
)
from bionemo_ir.experimental.workflows.tasks.design.batch_adapters import (
    RFProteinaBatchAdapter,
    get_design_batch_adapter,
    materialize_deferred_restore,
)
from bionemo_ir.experimental.workflows.tasks.design.engine import DesignEngine, DesignState


def _mock_rfp_row(n_tokens: int, seed: int | None = 42) -> dict:
    return {
        "features": {
            "padding_mask": torch.ones(1, n_tokens, dtype=torch.bool),
            "bond_mask": torch.ones(1, n_tokens, n_tokens, dtype=torch.bool),
            "condition_coordinate_1_atom": torch.zeros(1, n_tokens, 37, 3, dtype=torch.float32),
            "condition_CoordinateGroup_1_atom": torch.zeros(1, n_tokens, 37, dtype=torch.int16),
            "condition_index-group_1_token": torch.zeros(1, n_tokens, dtype=torch.int16),
            "within_index_group_res_idx": torch.arange(n_tokens, dtype=torch.long).unsqueeze(0),
            "condition_index_1_residue": torch.zeros(1, n_tokens, 37, dtype=torch.bool),
            "condition_sequence-probability-ALA_1_residue": torch.ones(1, n_tokens, dtype=torch.float32),
            "centroid_of_atoms_without_coordinate_conditioning": torch.zeros(1, 3, dtype=torch.float32),
        },
        "structure": None,
        "example_id": f"ex_{n_tokens}_{seed}",
        "random_seed": seed,
    }


def test_rfproteina_memory_profile_and_request_length_estimate() -> None:
    profile = profile_for_model("rfproteina")
    assert profile.model_family == "rfproteina"
    assert estimate_request_length(DesignRequest(input_id="d1", length=180)) == 180


def test_rfproteina_batch_adapter_sentinel_padding_and_token_alignment() -> None:
    adapter = RFProteinaBatchAdapter()
    assert get_design_batch_adapter("rfproteina") is not None

    cfg = OfflineBatchConfig(max_batch_size=16, window_size=16)
    s1 = adapter.describe_item(0, "a", _mock_rfp_row(100, seed=1), {})
    s2 = adapter.describe_item(1, "b", _mock_rfp_row(100, seed=2), {})
    s3 = adapter.describe_item(2, "c", _mock_rfp_row(110, seed=3), {})

    # Distinct seeds share one compatibility key for RFProteina.
    assert len({spec.compatibility_key for spec in (s1, s2, s3)}) == 1
    # Equal lengths keep exact length (0% padding); mixed lengths align up to a multiple of 16.
    assert adapter.resolve_target_tokens([s1, s2], 128, cfg) == 100
    assert adapter.resolve_target_tokens([s1, s3], 128, cfg) == 112

    collated = adapter.collate_batch([s1, s3], target_tokens=112, target_atoms=112 * 14)
    feats = collated["features"]
    assert feats["padding_mask"].shape == (2, 112)
    assert feats["padding_mask"][0, :100].all() and not feats["padding_mask"][0, 100:].any()
    assert feats["padding_mask"][1, :110].all() and not feats["padding_mask"][1, 110:].any()
    assert feats["bond_mask"].shape == (2, 112, 112)
    assert not feats["bond_mask"][0, 100:, :].any() and not feats["bond_mask"][0, :, 100:].any()
    assert math.isnan(float(feats["condition_coordinate_1_atom"][0, 100, 0, 0]))
    assert math.isnan(float(feats["condition_sequence-probability-ALA_1_residue"][0, 100]))
    assert int(feats["condition_CoordinateGroup_1_atom"][0, 100, 0]) == -1
    assert (feats["condition_index-group_1_token"][0, 100:] == -1).all()
    assert (feats["condition_index-group_1_token"][1, 110:] == -1).all()
    assert feats["within_index_group_res_idx"].shape == (2, 112)
    assert bool(feats["condition_index_1_residue"][0, 100, 0]) is True
    assert feats["centroid_of_atoms_without_coordinate_conditioning"].shape == (2, 3)


def test_rfproteina_planner_packs_sub_batches_of_16() -> None:
    adapter = RFProteinaBatchAdapter()
    cfg = OfflineBatchConfig(max_batch_size=16, window_size=16)
    budget = VRAMBudget(budget_gb=80.0, reserve_gb=2.0, total_vram_bytes=80 << 30)
    est = MemoryEstimator("rfproteina", weights_bytes=1 << 30)
    planner = BatchPlanner(cfg, est, budget, adapter=adapter)

    specs = [adapter.describe_item(i, f"d{i}", _mock_rfp_row(150, seed=i), {}) for i in range(16)]
    plans = planner.plan_window(specs)
    assert len(plans) == 1
    assert plans[0].batch_size == 16
    assert plans[0].target_tokens == 150


def test_design_engine_satisfies_batchable_engine_and_state_stack_roundtrip() -> None:
    engine = object.__new__(DesignEngine)
    engine.model_name = "rfproteina"
    assert isinstance(engine, BatchableEngine)

    st1 = DesignState(value={"bb_ca": torch.ones(1, 8, 3)}, step=10, clean_prediction={"bb_ca": torch.zeros(1, 8, 3)})
    st2 = DesignState(
        value={"bb_ca": torch.full((1, 8, 3), 2.0)}, step=10, clean_prediction={"bb_ca": torch.ones(1, 8, 3)}
    )
    stacked = DesignState.stack([st1, st2])
    assert stacked.step == 10
    assert stacked.value["bb_ca"].shape == (2, 8, 3)
    assert torch.equal(stacked.select([0]).value["bb_ca"], st1.value["bb_ca"])
    assert torch.equal(stacked.select([1]).value["bb_ca"], st2.value["bb_ca"])


def test_deferred_unbatch_outputs_detaches_moves_to_cpu_and_clones_storage() -> None:
    from bionemo_ir.experimental.workflows.tasks.design.batch_adapters import DEFERRED_RESTORE_KEY

    adapter = RFProteinaBatchAdapter()
    spec_a = adapter.describe_item(0, "a", _mock_rfp_row(6, seed=1), {})
    spec_b = adapter.describe_item(1, "b", _mock_rfp_row(8, seed=2), {})
    collated = adapter.collate_batch([spec_a, spec_b], target_tokens=8, target_atoms=8 * 14)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    coords = torch.randn(2, 8, 37, 3, device=device, requires_grad=True)
    padding_mask = torch.ones(2, 8, dtype=torch.bool, device=device)
    outputs = adapter.unbatch_outputs(
        collated,
        {"decoded_atoms": {"coords": coords, "padding_mask": padding_mask}},
        [spec_a, spec_b],
        postprocessor=None,
        defer_restore=True,
    )

    for payload, expected_tokens in zip(outputs, (6, 8), strict=True):
        deferred = payload[DEFERRED_RESTORE_KEY]
        row_coords = deferred["row_atoms"]["coords"]
        assert row_coords.device.type == "cpu"
        assert not row_coords.requires_grad
        assert row_coords.shape == (1, expected_tokens, 37, 3)
        assert row_coords.untyped_storage().nbytes() == row_coords.numel() * row_coords.element_size()
        row_padding = deferred["padding"]
        assert row_padding.device.type == "cpu"
        assert row_padding.untyped_storage().nbytes() == row_padding.numel() * row_padding.element_size()


@pytest.mark.parametrize("deferred", [False, True])
def test_batched_restore_keeps_coordinate_centers_with_their_rows(deferred: bool) -> None:
    adapter = RFProteinaBatchAdapter()
    centers = [(0.125, 1.25, -3.5), (0.5, 0.0, -1.0)]
    items = [
        adapter.describe_item(i, str(i), {**_mock_rfp_row(n), "coordinate_center": centers[i]}, {})
        for i, n in enumerate((3, 5))
    ]
    batch = adapter.collate_batch(items, target_tokens=8, target_atoms=8 * 14)
    decoded = {"padding_mask": batch["features"]["padding_mask"]}
    processor = SimpleNamespace(decode_atoms=Mock(return_value=decoded), restore_row=Mock(return_value={}))
    rows = adapter.decode_and_unbatch(None, batch, {}, {}, items, processor, defer_restore=deferred)
    if deferred:
        for row in rows:
            materialize_deferred_restore(row)
    assert [call.kwargs["coordinate_center"] for call in processor.restore_row.call_args_list] == centers


@pytest.mark.parametrize("deferred", [False, True])
def test_batched_restore_receives_each_rows_unpadded_pair_data(deferred: bool) -> None:
    """Both restoration paths receive independent square slices for unequal row lengths."""
    adapter = RFProteinaBatchAdapter()
    items = [adapter.describe_item(i, str(i), _mock_rfp_row(n), {}) for i, n in enumerate((3, 5))]
    batch = adapter.collate_batch(items, target_tokens=8, target_atoms=8 * 14)
    decoded = {"padding_mask": batch["features"]["padding_mask"]}
    restore = Mock(return_value={})
    processor = SimpleNamespace(decode_atoms=Mock(return_value=decoded), restore_row=restore)
    logits = torch.arange(128.0).reshape(2, 8, 8)
    original = logits.clone()
    rows = adapter.decode_and_unbatch(
        None, batch, {}, {"insertion_logits": logits}, items, processor, defer_restore=deferred
    )
    if deferred:
        assert not restore.called
        logits.zero_()
        for row in rows:
            materialize_deferred_restore(row)
    for idx, (call, n) in enumerate(zip(restore.call_args_list, (3, 5), strict=True)):
        actual = call.kwargs["insertion_logits"]
        torch.testing.assert_close(actual, original[idx, :n, :n])
        if deferred:
            assert actual.untyped_storage().nbytes() == actual.numel() * actual.element_size()

    for extras in ({}, {"insertion_logits": torch.empty(2, 8, 4)}):
        restore.reset_mock()
        rows = adapter.decode_and_unbatch(None, batch, {}, extras, items, processor, defer_restore=deferred)
        if deferred:
            for row in rows:
                materialize_deferred_restore(row)
        assert restore.call_count == 2
        assert all(len(c.args) == 4 and not c.kwargs for c in restore.call_args_list)


def test_design_engine_execute_batch_records_shared_lead_seed_in_provenance() -> None:
    from bionemo_ir.experimental.workflows.contracts import Task
    from bionemo_ir.experimental.workflows.programs.common import assign_task

    class _FakeModel:
        device = torch.device("cpu")

        def __init__(self) -> None:
            self.seen_generators: list[torch.Generator | None] = []

        def schedule(self) -> tuple[None, tuple[int, ...]]:
            return (None, (1,))

        def plan_steps(self) -> int:
            return 4

        def sample_reference(self, batch: dict, generator: torch.Generator | None, rows: int = 1) -> dict:
            self.seen_generators.append(generator)
            return {"bb_ca": torch.zeros(rows, 8, 3)}

        def advance(
            self, batch: dict, state: dict, seg: tuple[int, int], sched: object, generator: object, clean: object
        ):
            self.seen_generators.append(generator)
            return state, None, {}

        def decode_batch(self, batch: dict, state: dict) -> dict:
            return {"batch_size": int(state["bb_ca"].shape[0])}

    class _SimpleBatchAdapter:
        def collate_batch(self, items, *, target_tokens, target_atoms, target_msa=None):
            return {
                "features": {},
                "_seeds": [item.row.get("random_seed") for item in items],
            }

        def unbatch_outputs(self, collated, decoded, items, postprocessor):
            return [{"idx": idx} for idx in range(len(items))]

    adapter = RFProteinaBatchAdapter()
    simple_adapter = _SimpleBatchAdapter()

    # Seeded lead row: both rows record the shared lead seed (101), not row 1's unused seed (202).
    seeded_model = _FakeModel()
    engine = DesignEngine(seeded_model, model_name="rfproteina")
    spec_a = adapter.describe_item(0, "a", _mock_rfp_row(8, seed=101), {})
    spec_b = adapter.describe_item(1, "b", _mock_rfp_row(8, seed=202), {})
    outputs = engine.execute_batch([spec_a, spec_b], simple_adapter, target_tokens=8, target_atoms=8 * 14)
    assert all(gen is not None and gen.initial_seed() == 101 for gen in seeded_model.seen_generators)
    for out, row_seed in zip(outputs, (101, 202), strict=True):
        [cand] = engine.readout_output({}, out, seed=row_seed)
        assert "_batch_seed" not in cand.payload
        assert cand.provenance["seed"] == 101
        [assigned] = assign_task([cand], Task(task_id="t", batch={}, provenance={"seed": row_seed}))
        assert assigned.seed == 101

    # Unseeded lead row: generator stays None and provenance does not falsely attribute row 1's seed.
    unseeded_model = _FakeModel()
    unseeded_engine = DesignEngine(unseeded_model, model_name="rfproteina")
    spec_none = adapter.describe_item(0, "a", _mock_rfp_row(8, seed=None), {})
    spec_other = adapter.describe_item(1, "b", _mock_rfp_row(8, seed=303), {})
    unseeded_outputs = unseeded_engine.execute_batch(
        [spec_none, spec_other], simple_adapter, target_tokens=8, target_atoms=8 * 14
    )
    assert all(gen is None for gen in unseeded_model.seen_generators)
    for out, row_seed in zip(unseeded_outputs, (None, 303), strict=True):
        [cand] = unseeded_engine.readout_output({}, out, seed=row_seed)
        assert cand.provenance["seed"] is None
        [assigned] = assign_task([cand], Task(task_id="t", batch={}, provenance={"seed": 303}))
        assert assigned.seed is None


def test_defer_restore_disabled_when_scorers_are_configured() -> None:
    from bionemo_ir.experimental.workflows.config import ExecutionSpec
    from bionemo_ir.experimental.workflows.contracts import ScoreResult
    from bionemo_ir.experimental.workflows.programs.specs import SinglePassSpec
    from bionemo_ir.experimental.workflows.stage import ProgramStageUDF
    from bionemo_ir.experimental.workflows.tasks.design.adapter import (
        DesignAdapter,
        DesignEngineSpec,
        DesignStagesSpec,
    )

    design_adapter = DesignAdapter()
    engine_spec = DesignEngineSpec(model_source="rfproteina")
    stages_spec = DesignStagesSpec()
    exec_spec = ExecutionSpec(batching=OfflineBatchConfig(max_batch_size=4))

    binding_no_scorers = design_adapter.engine_binding(engine_spec, stages_spec, exec_spec)
    assert binding_no_scorers.engine_args["defer_restore"] is True
    assert (
        design_adapter.engine_binding(engine_spec, stages_spec, exec_spec, has_scorers=True).engine_args[
            "defer_restore"
        ]
        is False
    )

    class _DummyModel:
        def plan_steps(self) -> int:
            return 1

        def schedule(self) -> tuple[None, tuple[int, ...]]:
            return (None, (1,))

    class _DummyScorerSpec:
        def build_managed(self, name: str):
            del name

            class _Scorer:
                def score(self, candidates):
                    return ScoreResult(metrics=[{"ok": 1.0} for _ in candidates])

            return _Scorer(), None

    stage_args = {
        **binding_no_scorers.engine_args,
        "engine_kwargs": {"model": _DummyModel()},
    }
    udf = ProgramStageUDF(
        adapter=design_adapter,
        engine_args=stage_args,
        program=SinglePassSpec(),
        scorers={"struct": _DummyScorerSpec()},
        compute_by_rows=True,
        drop_keys=None,
        expected_input_keys=None,
        update_row=False,
    )
    assert udf.engine is not None
    assert udf.engine.defer_restore is False


def test_writer_stage_merges_design_metrics_with_existing_metrics_precedence(tmp_path, monkeypatch) -> None:
    import asyncio

    import numpy as np

    from bionemo_ir.data.columns import CANDIDATES_COLUMN
    from bionemo_ir.data.schemas.design import AnnotatedStructure
    from bionemo_ir.experimental.workflows.tasks.design import batch_adapters as design_ba
    from bionemo_ir.experimental.workflows.tasks.design import metrics as design_metrics
    from bionemo_ir.experimental.workflows.tasks.design.stages.writer_stage import DesignWriterUDF

    fake_struct = AnnotatedStructure(
        chain_id=np.array(["A"], dtype="U4"),
        res_id=np.array([1], dtype=np.int32),
        ins_code=np.array([""], dtype="U4"),
        res_name=np.array(["ALA"], dtype="U4"),
        atom_name=np.array(["CA"], dtype="U4"),
        element=np.array(["C"], dtype="U4"),
        coord=np.zeros((1, 3), dtype=np.float32),
        hetero=np.array([False], dtype=bool),
        occupancy=np.array([1.0], dtype=np.float32),
        b_factor=np.array([0.0], dtype=np.float32),
    )

    monkeypatch.setattr(
        design_ba,
        "materialize_deferred_restore",
        lambda payload: {"structure": fake_struct, "input_structure": None},
    )
    monkeypatch.setattr(
        design_metrics,
        "compute_design_metrics",
        lambda struct, ref=None: {"computed_only": 1.5, "shared_key": 2.0},
    )

    writer = DesignWriterUDF(output_dir=str(tmp_path))
    row = {
        "example_id": "ex0",
        CANDIDATES_COLUMN: [
            {
                "candidate_id": "ex0_0",
                "payload": {design_ba.DEFERRED_RESTORE_KEY: {"row_atoms": {}}},
                "metrics": {"existing_only": 9.0, "shared_key": 7.0},
                "provenance": {},
            }
        ],
    }
    out = asyncio.run(writer.udf_for_item(row))
    entry_metrics = out[CANDIDATES_COLUMN][0]["metrics"]
    assert entry_metrics == {"computed_only": 1.5, "shared_key": 7.0, "existing_only": 9.0}
