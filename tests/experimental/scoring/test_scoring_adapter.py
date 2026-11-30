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
"""Model-agnostic tests for ``ScoringAdapter``, ``ScoringEngine``, stages, and ``EngineScorerSpec``."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from bionemo_ir.data.schemas import FoldingOutput, ScoringOutput, ScoringRequest
from bionemo_ir.experimental.workflows import (
    BestOfNSpec,
    Candidate,
    Capabilities,
    CascadeSpec,
    CascadeStepSpec,
    EngineScorerSpec,
    ExecutionSpec,
    RescoreSpec,
    SinglePassSpec,
    Task,
    WorkflowConfig,
    build_workflow,
)
from bionemo_ir.experimental.workflows.tasks.design import DesignEngineSpec
from bionemo_ir.experimental.workflows.tasks.scoring import (
    ScoringAdapter,
    ScoringEngine,
    ScoringEngineSpec,
    ScoringStagesSpec,
)
from bionemo_ir.registry import GenerativeRegistry, ScoringRegistry


class _ToyVariantScorer:
    """Synthetic sequence/variant scorer demonstrating non-structural scoring inputs."""

    def featurize(self, item: Any, *, context: Mapping[str, Any] | None = None) -> dict[str, Any]:
        del context
        if isinstance(item, ScoringRequest):
            data = item.model_dump()
        else:
            data = dict(item)
        seq = str(data.get("sequence") or (data.get("model_extra") or {}).get("sequence") or "AAA")
        variant = str((data.get("options") or {}).get("variant", "WT"))
        return {"sequence": seq, "variant": variant, "length": len(seq)}

    def evaluate(self, prepared: Mapping[str, Any]) -> Mapping[str, Any]:
        shift = 0.0 if prepared["variant"] == "WT" else -0.75
        return ScoringOutput(
            scores={"delta_loglik": shift, "seq_len": float(prepared["length"])},
            variant=prepared["variant"],
        )


class _ToyPoseScorer:
    """Synthetic 3D pose/confidence scorer operating on candidate coordinates or structures."""

    def featurize(self, item: Any, *, context: Mapping[str, Any] | None = None) -> dict[str, Any]:
        del context
        if isinstance(item, ScoringRequest):
            raw = item.model_dump()
        else:
            raw = dict(item)
        cond = raw.get("__conditioning__") or raw.get("conditioning") or {}
        target_shift = float(cond.get("target_shift", 0.0)) if isinstance(cond, Mapping) else 0.0
        coords = raw.get("atom_positions")
        if coords is None and isinstance(raw.get("structure"), Mapping):
            coords = raw["structure"].get("atom_positions")
        if coords is None:
            coords = raw.get("coords_ca", np.zeros((3, 3), dtype=np.float32))
        arr = np.asarray(coords, dtype=np.float32)
        return {"mean_norm": float(np.linalg.norm(arr)) + target_shift, "structure": raw.get("structure")}

    def evaluate(self, prepared: Mapping[str, Any]) -> Mapping[str, float]:
        val = float(prepared["mean_norm"])
        return {"pose_score": -val, "rmsd_lt_2a_prob": 1.0 / (1.0 + val)}


class _ToyPoseFactory:
    @classmethod
    def get_supported_model_names(cls) -> list[str]:
        return ["toy-pose-scorer"]

    @classmethod
    def capabilities(cls, engine_kwargs=None, runtime_args=None) -> dict[str, Any]:
        del engine_kwargs, runtime_args
        return {"context_rng": False}

    @classmethod
    def validate_args(cls, engine_kwargs=None, runtime_args=None) -> None:
        if (runtime_args or {}).get("bad_arg"):
            raise ValueError("bad_arg rejected by factory")

    @classmethod
    def get_featurizer(cls, engine_kwargs=None, runtime_args=None):
        del engine_kwargs, runtime_args
        scorer = _ToyPoseScorer()
        return lambda item, example_id, context=None: {
            **scorer.featurize(item, context=context),
            "example_id": example_id,
        }

    @classmethod
    def create_model(cls, *, engine_kwargs=None, runtime_args=None, device=None, model_source=None):
        del engine_kwargs, runtime_args, device
        return _ToyPoseScorer()


class _ToyDesignModel:
    def plan_steps(self) -> int:
        return 2

    def schedule(self) -> dict[str, Any]:
        return {"steps": 2}

    def encode_state(self, batch: Mapping[str, Any], generator) -> dict[str, Any]:
        del generator
        return {"x": batch.get("x", np.zeros((2, 3), dtype=np.float32))}

    def sample_reference(self, batch: Mapping[str, Any], generator) -> dict[str, Any]:
        del batch
        import torch

        draw = float(torch.rand(1, generator=generator).item()) if generator is not None else 0.5
        return {"coords_ca": np.full((3, 3), draw, dtype=np.float32)}

    def corrupt(self, batch, clean, step, schedule, generator):
        del batch, step, schedule, generator
        return clean

    def advance(self, batch, state, segment, schedule, generator, clean_prediction):
        del batch, segment, schedule, generator, clean_prediction
        return state, state, {}

    def decode(self, batch, state, extras):
        del batch, extras
        return {"coords_ca": state["coords_ca"]}


@pytest.fixture
def registered_toy_scorers(monkeypatch: pytest.MonkeyPatch):
    saved_scoring = dict(ScoringRegistry._factories)
    saved_gen = dict(GenerativeRegistry._factories)
    ScoringRegistry.register("toy-pose-scorer", _ToyPoseFactory)

    class _ToyGenFactory:
        @classmethod
        def get_supported_model_names(cls):
            return ["toy-design-for-scoring"]

        @classmethod
        def capabilities(cls, engine_kwargs=None, runtime_args=None):
            del engine_kwargs, runtime_args
            return {
                "segmentable": True,
                "branchable": True,
                "partial": False,
                "carries_aux_state": True,
                "context_rng": True,
                "state_kind": "euclidean",
            }

        @classmethod
        def create_model(cls, *, engine_kwargs=None, runtime_args=None, device=None, model_source=None):
            del engine_kwargs, runtime_args, device
            return _ToyDesignModel()

    GenerativeRegistry.register("toy-design-for-scoring", _ToyGenFactory)
    try:
        yield
    finally:
        ScoringRegistry._factories.clear()
        ScoringRegistry._factories.update(saved_scoring)
        GenerativeRegistry._factories.clear()
        GenerativeRegistry._factories.update(saved_gen)


@pytest.mark.parametrize("backend", ["inline", "pipelined"])
def test_scoring_adapter_runs_variant_and_writes_json(tmp_path: Path, backend: str) -> None:
    out_dir = tmp_path / "scores"
    cfg = WorkflowConfig(
        engine=ScoringEngineSpec(
            model_source="toy-variant-scorer",
            device="cpu",
            engine_kwargs={"model": _ToyVariantScorer()},
        ),
        stages=ScoringStagesSpec(
            writer={"output_dir": str(out_dir), "filename_template": "var_{input_id}.json"},
        ),
        execution=ExecutionSpec(backend=backend),
    )
    req = ScoringRequest(input_id="v1", sequence="MVKT", options={"variant": "A10V"})
    with build_workflow(cfg) as wf:
        [cs] = wf.run([req])

    assert cs.error is None
    assert len(cs.candidates) == 1
    assert cs.candidates[0].metrics == {"delta_loglik": -0.75, "seq_len": 4.0}
    disk = json.loads((out_dir / "v1" / "var_v1.json").read_text())
    assert disk == {"delta_loglik": -0.75, "seq_len": 4.0}


@pytest.mark.parametrize("backend", ["inline", "pipelined"])
def test_what_a_scoring_output_holds_beyond_its_scores_reaches_the_candidate_when_asked(backend: str) -> None:
    def run(keep_extras: bool) -> Candidate:
        model = _ToyVariantScorer()
        evaluate = model.evaluate
        model.evaluate = lambda prepared: ScoringOutput(  # type: ignore[method-assign]
            scores=dict(evaluate(prepared).get_scores()),
            embeddings={"affinity_embedding": np.arange(4, dtype=np.float32).reshape(1, 4)},
            variant=prepared["variant"],
        )
        cfg = WorkflowConfig(
            engine=ScoringEngineSpec(
                model_source="toy-variant-scorer", device="cpu", engine_kwargs={"model": model}, keep_extras=keep_extras
            ),
            execution=ExecutionSpec(backend=backend),
        )
        with build_workflow(cfg) as wf:
            [result] = wf.run([ScoringRequest(input_id="v1", sequence="MVKT", options={"variant": "A10V"})])
        assert result.error is None
        [candidate] = result.candidates
        return candidate

    plain, kept = run(False), run(True)

    assert "extras" not in plain.payload, "by default only the scalar scores come back"
    assert kept.metrics == plain.metrics == {"delta_loglik": -0.75, "seq_len": 4.0}
    extras = kept.payload["extras"]
    assert set(extras) == {"embeddings", "variant"}, "the scores, and their top-level copies, are not extras"
    assert extras["variant"] == "A10V"
    np.testing.assert_array_equal(extras["embeddings"]["affinity_embedding"], np.arange(4).reshape(1, 4))


def test_the_extras_of_a_scoring_engine_are_a_setting_of_the_engine() -> None:
    spec = ScoringEngineSpec(model_source="toy-variant-scorer", device="cpu", engine_kwargs={"model": object()})
    stages, execution = ScoringStagesSpec(), ExecutionSpec(backend="inline")
    assert "keep_extras" not in ScoringAdapter().engine_binding(spec, stages, execution).engine_args
    keeping = spec.model_copy(update={"keep_extras": True})
    assert ScoringAdapter().engine_binding(keeping, stages, execution).engine_args["keep_extras"] is True
    [writer] = ScoringAdapter().post_stages(keeping, stages, execution)
    assert writer.fn_constructor_kwargs.get("pack_output") is True


def test_scoring_writer_keeps_extras_arrow_safe_for_ray(tmp_path: Path) -> None:
    """When keep_extras=True, ScoringWriterUDF packs output so 2D array extras convert cleanly to PyArrow."""
    import asyncio

    import pyarrow as pa

    from bionemo_ir.experimental.workflows.stage import unpack_pipeline_row

    spec = ScoringEngineSpec(
        model_source="toy-variant-scorer",
        device="cpu",
        engine_kwargs={"model": _ToyVariantScorer()},
        keep_extras=True,
    )
    adapter = ScoringAdapter()
    [writer_stage] = adapter.post_stages(
        spec, ScoringStagesSpec(writer={"output_dir": str(tmp_path)}), ExecutionSpec(backend="inline")
    )
    ctor = writer_stage.get_dataset_map_batches_kwargs(batch_size=1)["fn_constructor_kwargs"]
    udf = writer_stage.fn(**ctor)

    embedding = np.arange(4, dtype=np.float32).reshape(1, 4)
    row = {
        "__record_id": "v1",
        "scores": {"delta_loglik": -0.75},
        "metrics": {"delta_loglik": -0.75},
        "extras": {"embeddings": {"affinity_embedding": embedding}, "variant": "A10V"},
        "__candidates__": [
            {
                "candidate_id": "0",
                "payload": {
                    "scores": {"delta_loglik": -0.75},
                    "extras": {"embeddings": {"affinity_embedding": embedding}, "variant": "A10V"},
                },
                "metrics": {"delta_loglik": -0.75},
                "provenance": {"seed": 7},
                "conditioning": {},
            }
        ],
    }

    async def _run() -> list[dict[str, Any]]:
        return [batch async for batch in udf({"__record_id": ["v1"], "__data__": [row]})]

    [out_batch] = asyncio.run(_run())
    table = pa.Table.from_pydict(out_batch)
    [unpacked] = [unpack_pipeline_row(r) for r in table.to_pylist()]
    cs = adapter.from_row(unpacked, "v1")
    assert cs.candidates[0].metrics == {"delta_loglik": -0.75}
    np.testing.assert_array_equal(cs.candidates[0].payload["extras"]["embeddings"]["affinity_embedding"], embedding)
    assert cs.candidates[0].payload["extras"]["variant"] == "A10V"


def test_the_keys_a_configuration_drops_reach_the_scoring_stages(tmp_path: Path) -> None:
    spec = ScoringEngineSpec(
        model_source="toy-variant-scorer", device="cpu", engine_kwargs={"model": _ToyVariantScorer()}
    )
    stages = ScoringStagesSpec(
        reader={"drop_keys": ["record"]}, writer={"output_dir": str(tmp_path), "drop_keys": ["x"]}
    )
    adapter, execution = ScoringAdapter(), ExecutionSpec(backend="inline")
    [reader] = adapter.prep_stages(spec, stages, execution)
    [writer] = adapter.post_stages(spec, stages, execution)

    assert reader.drop_keys == ["record"]
    assert writer.drop_keys == ["__candidates__", "__info__", "x"], "the writer still drops what Arrow cannot hold"
    [plain] = adapter.post_stages(spec, ScoringStagesSpec(writer={"output_dir": str(tmp_path)}), execution)
    assert plain.drop_keys == ["__candidates__", "__info__"]


@pytest.mark.parametrize("backend", ["inline", "pipelined"])
def test_a_scoring_result_keeps_the_seed_it_ran_under(tmp_path: Path, backend: str) -> None:
    cfg = WorkflowConfig(
        engine=ScoringEngineSpec(
            model_source="toy-variant-scorer", device="cpu", engine_kwargs={"model": _ToyVariantScorer()}
        ),
        stages=ScoringStagesSpec(writer={"output_dir": str(tmp_path)}),
        execution=ExecutionSpec(backend=backend),
    )
    req = ScoringRequest(input_id="v1", sequence="MVKT", options={"variant": "A10V"})
    with build_workflow(cfg) as wf:
        [named] = wf.run([req], random_seeds=[17])
        [drawn] = wf.run([req])

    assert named.candidates[0].provenance == {"seed": 17}, "the writer's flat row keeps the seed as a column"
    assert isinstance(drawn.candidates[0].provenance["seed"], int) and drawn.candidates[0].provenance["seed"] != 17
    assert "provenance" not in named.candidates[0].payload and "random_seed" not in named.candidates[0].payload


def test_scoring_adapter_registered_factory_and_input_root_confinement(
    tmp_path: Path, registered_toy_scorers: None
) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside.cif"
    outside.write_text("data_test\n")

    cfg = WorkflowConfig(
        engine=ScoringEngineSpec(model_source="toy-pose-scorer", device="cpu"),
        stages=ScoringStagesSpec(reader={"input_root": str(allowed)}, writer=False),
        execution=ExecutionSpec(backend="inline", should_continue_on_error=True),
    )
    bad_req = ScoringRequest(input_id="escape", structure_path=str(outside))
    ok_req = ScoringRequest(
        input_id="inside",
        structure=FoldingOutput(
            atom_positions=np.ones((2, 37, 3), dtype=np.float32),
            residue_types=np.zeros(2, dtype=np.int64),
            atom_mask=np.ones((2, 37), dtype=np.float32),
            residue_indices=np.array([1, 2], dtype=np.int64),
        ),
    )
    with build_workflow(cfg) as wf:
        bad_cs, ok_cs = wf.run([bad_req, ok_req])

    assert bad_cs.error is not None and "escapes input_root" in bad_cs.error
    assert ok_cs.error is None and "rmsd_lt_2a_prob" in ok_cs.candidates[0].metrics


def test_scoring_adapter_validation_errors(registered_toy_scorers: None) -> None:
    with pytest.raises(ValidationError, match="keep=1"):
        WorkflowConfig(
            engine=ScoringEngineSpec(model_source="toy-pose-scorer", device="cpu"),
            program=BestOfNSpec(n=2, metric="pose_score", keep=2),
        )
    with pytest.raises(ValidationError, match="bad_arg"):
        WorkflowConfig(
            engine=ScoringEngineSpec(model_source="toy-pose-scorer", device="cpu", runtime_args={"bad_arg": True}),
        )
    with pytest.raises(ValidationError, match="filename_template"):
        WorkflowConfig(
            engine=ScoringEngineSpec(model_source="toy-pose-scorer", device="cpu"),
            stages={"writer": {"filename_template": "../escape.json"}},
        )
    with pytest.raises(ValidationError, match="requires 'engine' or 'engines'"):
        WorkflowConfig(adapter="scoring", program=SinglePassSpec())


def test_engine_scorer_spec_with_registered_model_source_inside_best_of_n(registered_toy_scorers: None) -> None:
    cfg = WorkflowConfig(
        engine=DesignEngineSpec(model_source="toy-design-for-scoring", device="cpu"),
        program=BestOfNSpec(n=3, metric="pose.pose_score"),
        scorers={
            "pose": EngineScorerSpec(
                kind="engine",
                model_source="toy-pose-scorer",
                family="scoring",
                device="cpu",
            )
        },
        stages={"writer": False},
        execution=ExecutionSpec(backend="inline"),
    )
    with build_workflow(cfg) as wf:
        [cs] = wf.run([{"input_id": "d0"}], random_seeds=[9])
    assert cs.error is None
    assert "pose.pose_score" in cs.candidates[0].metrics
    assert "pose.rmsd_lt_2a_prob" in cs.candidates[0].metrics


def test_engine_scorer_spec_rejects_ambiguous_or_missing_source() -> None:
    with pytest.raises(ValidationError, match="exactly one"):
        EngineScorerSpec()
    with pytest.raises(ValidationError, match="exactly one"):
        EngineScorerSpec(engine=ScoringEngine(_ToyVariantScorer()), model_source="toy-pose-scorer")


def test_rescore_program_with_scoring_engine_and_cascade(registered_toy_scorers: None) -> None:
    # Cascade: design generator -> ScoringEngine via ScoringAdapter
    cfg = WorkflowConfig(
        adapter="design",
        engines={
            "gen": DesignEngineSpec(model_source="toy-design-for-scoring", device="cpu"),
            "score": ScoringEngineSpec(model_source="toy-pose-scorer", device="cpu"),
        },
        program=CascadeSpec(
            steps=[
                CascadeStepSpec(name="sample", program=SinglePassSpec(), engine="gen"),
                CascadeStepSpec(name="evaluate", program=SinglePassSpec(), engine="score"),
            ]
        ),
        stages={"writer": False},
        execution=ExecutionSpec(backend="inline"),
    )
    with build_workflow(cfg) as wf:
        [cs] = wf.run([{"input_id": "cas0"}], random_seeds=[3])
    assert cs.error is None
    assert "pose_score" in cs.candidates[0].metrics
    assert "rmsd_lt_2a_prob" in cs.candidates[0].metrics

    # Rescore via ScoringEngine directly
    engine = ScoringEngine(_ToyPoseScorer())
    assert engine.capabilities == Capabilities()
    [res] = (
        RescoreSpec()
        .build()
        .run(
            tasks=[
                Task(
                    "t",
                    {},
                    candidates=[Candidate("c0", payload={"coords_ca": np.ones((3, 3), dtype=np.float32)})],
                    conditioning={"target_shift": 1.0},
                )
            ],
            engines=None,
            scorers={
                "pose": EngineScorerSpec(
                    engine=engine,
                    to_batch=lambda c: {**c.payload, "conditioning": c.conditioning},
                ).build_managed("pose")[0]
            },
            rng=None,  # type: ignore[arg-type]
        )
    )
    assert "pose.pose_score" in res.candidates[0].metrics


def test_scoring_reader_propagates_internal_type_error_from_context_featurizer() -> None:
    import asyncio

    from bionemo_ir.experimental.workflows.tasks.scoring.stages.reader_stage import ScoringReaderUDF

    calls = 0

    def broken_featurizer(
        payload: dict[str, Any], example_id: str, *, context: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        raise TypeError("internal featurizer bug")

    reader = ScoringReaderUDF(featurizer=broken_featurizer, drop_keys=[], expected_input_keys=[])
    with pytest.raises(TypeError, match="internal featurizer bug"):
        asyncio.run(reader.udf_for_item({"record": {"input_id": "s1"}, "random_seed": 5}))
    assert calls == 1, "context-aware featurizers must not be retried without context on internal TypeError"


def test_ray_cpu_driver_defers_missing_scoring_device_to_worker_and_reserves_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from bionemo_ir.experimental.workflows.tasks.scoring import adapter as scoring_adapter_mod

    adapter = ScoringAdapter()
    spec = ScoringEngineSpec(model_source="toy-pose-scorer")
    stages = ScoringStagesSpec()
    exec_ray = ExecutionSpec(backend="ray")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    binding = adapter.engine_binding(spec, stages, exec_ray)
    assert binding.engine_args["device"] is None
    assert binding.map_batches_kwargs["num_gpus"] == 1.0

    cpu_binding = adapter.engine_binding(
        ScoringEngineSpec(model_source="toy-pose-scorer", device="cpu"), stages, exec_ray
    )
    assert cpu_binding.engine_args["device"] == "cpu"
    assert cpu_binding.map_batches_kwargs["num_gpus"] == 0

    seen: dict[str, Any] = {}

    class _FakeFactory:
        @staticmethod
        def create_model(*, engine_kwargs: Any, device: str | None, model_source: str) -> Any:
            del engine_kwargs, model_source
            seen["model_device"] = device
            return _ToyPoseScorer()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(scoring_adapter_mod, "_registered_factory", lambda _name: _FakeFactory)
    engine = adapter.create_engine(binding.engine_args)
    assert seen["model_device"] == "cuda"
    assert engine.device == torch.device("cuda")


class _StepsModel:
    """A scoring model that reports the ``steps`` it was called with; the engine also hands it the request's seed."""

    def __call__(self, batch: Mapping[str, Any], steps: int = 1, sampling_seed: int | None = None) -> dict[str, float]:
        del batch, sampling_seed
        return {"steps": float(steps)}


@pytest.mark.parametrize("backend", ["inline", "pipelined"])
def test_each_scoring_request_runs_the_model_with_its_own_runtime_args(backend: str) -> None:
    cfg = WorkflowConfig(
        engine=ScoringEngineSpec(
            model_source="toy-steps-scorer",
            device="cpu",
            engine_kwargs={"model": _StepsModel()},
            runtime_args={"steps": 2},
        ),
        execution=ExecutionSpec(backend=backend),
    )
    requests = [ScoringRequest(input_id=name, sequence="MVKT") for name in ("a", "b", "c")]
    with build_workflow(cfg) as wf:
        plain, bigger, smaller = wf.run(
            requests, overrides=[None, {"runtime_args": {"steps": 7}}, {"runtime_args": {"steps": 1}}]
        )
        [again] = wf.run(requests[:1])

    assert [c.candidates[0].metrics["steps"] for c in (plain, bigger, smaller, again)] == [2.0, 7.0, 1.0, 2.0]
    assert "__runtime_args__" not in bigger.candidates[0].payload, "an override is not part of the result"


def test_a_scoring_override_is_checked_by_the_models_factory(registered_toy_scorers: None) -> None:
    cfg = WorkflowConfig(engine=ScoringEngineSpec(model_source="toy-pose-scorer", device="cpu"))
    adapter = ScoringAdapter()

    assert adapter.request_columns(cfg, {"runtime_args": {"anything": 1}}) == {"__runtime_args__": '{"anything": 1}'}
    assert adapter.request_columns(cfg, {"runtime_args": None}) == {}
    assert adapter.request_columns(cfg, {"runtime_args": {}}) == {}
    with pytest.raises(ValueError, match="bad_arg rejected by factory"):
        adapter.request_columns(cfg, {"runtime_args": {"bad_arg": True}})
    with pytest.raises(ValueError, match="name the request's seed in random_seeds"):
        adapter.request_columns(cfg, {"runtime_args": {"sampling_seed": 7}})
    with pytest.raises(ValueError, match=r"takes no per-request override \['writer_format'\]; it takes 'runtime_args'"):
        adapter.request_columns(cfg, {"writer_format": "pdb"})
    with pytest.raises(ValueError, match="runtime_args must be a mapping"):
        adapter.request_columns(cfg, {"runtime_args": 3})

    # Forward-signature checks reject unknown kwargs and batch/self params on direct and registered models.
    steps_cfg = WorkflowConfig(
        engine=ScoringEngineSpec(model_source="toy-steps-scorer", device="cpu", engine_kwargs={"model": _StepsModel()})
    )
    with pytest.raises(ValueError, match=r"forward takes no runtime_args \['step'\]"):
        adapter.request_columns(steps_cfg, {"runtime_args": {"step": 2}})
    with pytest.raises(ValueError, match=r"forward takes no runtime_args \['batch'\]"):
        adapter.request_columns(steps_cfg, {"runtime_args": {"batch": 1}})

    eval_cfg = WorkflowConfig(
        engine=ScoringEngineSpec(
            model_source="toy-variant-scorer", device="cpu", engine_kwargs={"model": _ToyVariantScorer()}
        )
    )
    with pytest.raises(ValueError, match="uses evaluate\\(\\) and takes no runtime_args"):
        adapter.request_columns(eval_cfg, {"runtime_args": {"steps": 2}})
    assert adapter.request_columns(eval_cfg, {"runtime_args": {}}) == {}

    affinity_cfg = WorkflowConfig(engine=ScoringEngineSpec(model_source="boltz-2-affinity", device="cpu"))
    assert adapter.request_columns(affinity_cfg, {"runtime_args": {"diffusion_samples": 2}}) == {
        "__runtime_args__": '{"diffusion_samples": 2}'
    }
    with pytest.raises(ValueError, match=r"forward takes no runtime_args \['diffusion_sample'\]"):
        adapter.request_columns(affinity_cfg, {"runtime_args": {"diffusion_sample": 2}})
    with pytest.raises(ValueError, match="name the request's seed in random_seeds"):
        adapter.request_columns(affinity_cfg, {"runtime_args": {"sampling_seed": 5}})

    rescore_cfg = WorkflowConfig(adapter="scoring", program=RescoreSpec())
    with pytest.raises(ValueError, match="requires a scoring engine"):
        adapter.request_columns(rescore_cfg, {"runtime_args": {"steps": 2}})
