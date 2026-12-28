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
"""CPU tests for the model-agnostic design adapter, stages, metrics, and multi-model support."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from biotite.structure import AtomArray
from pydantic import ValidationError

from bionemo_ir.data.parsers.annotated_structure import read_annotated_structure, realize_segments
from bionemo_ir.data.schemas import MetricsRequest, OracleResponse, OracleStatus, ProviderStatus
from bionemo_ir.data.schemas.design import AnnotatedStructure, DesignRequest
from bionemo_ir.experimental.workflows import (
    BeamCheckpointSpec,
    BeamSearchSpec,
    BestOfNSpec,
    CallableMetricsProvider,
    CallableOracleProvider,
    Capabilities,
    CapabilityError,
    CascadeSpec,
    CascadeStepSpec,
    ExecutionSpec,
    HeadScorerSpec,
    MetricsScorerSpec,
    OracleScorerSpec,
    PartialSpec,
    RewardTerm,
    RoundsSpec,
    SinglePassSpec,
    WorkflowConfig,
    adapters,
    build_workflow,
    get_adapter,
    stage_seconds,
)
from bionemo_ir.experimental.workflows.processor import PipelinedSerialProcessor, SerialProcessor
from bionemo_ir.experimental.workflows.tasks.design import (
    DesignAdapter,
    DesignEngineSpec,
    DesignMetricsProvider,
    DesignReaderStage,
    DesignStagesSpec,
    DesignWriterStage,
    compute_ca_geometry_metrics,
    compute_design_metrics,
    compute_refolding_metrics,
    design_refolding_metrics,
)
from bionemo_ir.models.rfproteina.components.features import batch_identity, featurize
from bionemo_ir.models.rfproteina.components.restore import RFProteinaPostProcessor
from tests.experimental.design.data.make_decoded_samples import decoder_predictions
from tests.experimental.design.fixtures import DATA, call, load_batch, load_trace
from tests.experimental.design.test_writer import parsed_categories, read_zst


class _ReplayModel:
    """Replay upstream predictions or the fixed decoder inputs used for conditioned export fixtures."""

    def __init__(self, run: str = "unconditional") -> None:
        self.trace = load_trace(run) if run in ("unconditional", "partial") else None
        self.batch: Mapping[str, object] = {}
        self.seeds_seen: list[int | None] = []
        self.advance_segments: list[tuple[int, int]] = []
        self.encode_calls = 0
        self.corrupt_calls = 0

    def featurize(
        self, structure: AnnotatedStructure, example_id: str = "design", *, context: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        return {
            "structure": structure,
            "features": featurize(structure, path_length_cutoff=64),
            "example_id": example_id,
            **batch_identity(example_id),
        }

    def plan_steps(self) -> int:
        return 60

    def schedule(self) -> range:
        return range(self.plan_steps() + 1)

    def encode_state(self, batch: Mapping[str, Any], generator: torch.Generator | None) -> Any:
        del batch
        self.encode_calls += 1
        self.seeds_seen.append(None if generator is None else generator.initial_seed())
        return {"bb_ca": torch.zeros(1, 100, 3), "local_latents": torch.zeros(1, 100, 32)}

    def sample_reference(self, batch: Mapping[str, Any], generator: torch.Generator | None) -> Any:
        self.seeds_seen.append(None if generator is None else generator.initial_seed())
        if self.trace is None:
            return {"bb_ca": batch["features"]["coords"][..., 1, :].float() / 10.0}
        return {"bb_ca": torch.zeros(1, 100, 3), "local_latents": torch.zeros(1, 100, 32)}

    def corrupt(
        self, batch: Mapping[str, Any], clean: Any, step: int, schedule: Any, generator: torch.Generator | None
    ) -> Any:
        del batch, clean, step, schedule
        self.corrupt_calls += 1
        self.seeds_seen.append(None if generator is None else generator.initial_seed())
        return {"bb_ca": torch.zeros(1, 100, 3), "local_latents": torch.zeros(1, 100, 32)}

    def advance(
        self,
        batch: Mapping[str, Any],
        state: Any,
        segment: tuple[int, int],
        schedule: Any,
        generator: torch.Generator | None,
        clean_prediction: Any | None,
    ) -> tuple[Any, Any, Mapping[str, Any]]:
        del schedule, clean_prediction
        self.batch = batch
        self.advance_segments.append(segment)
        self.seeds_seen.append(None if generator is None else generator.initial_seed())
        if self.trace is None:
            return state, state, {}
        fmt = call(self.trace, "sample_formatting")
        if generator is not None:
            offset = float(torch.rand((), generator=generator).item()) * 1e-4
            moved = {k: v + offset for k, v in state.items()}
        else:
            moved = fmt["x"]
        return moved, fmt["x"], {"sequence_logits": fmt["sequence_logits"]}

    def decode_batch(
        self, features: Mapping[str, torch.Tensor], state: Mapping[str, torch.Tensor]
    ) -> Mapping[str, torch.Tensor]:
        del state
        if self.trace is None:
            return decoder_predictions(features)
        return call(self.trace, "decode_sample")["result"]

    def decode(self, batch: Mapping[str, Any], state: Any, extras: Mapping[str, Any]) -> Mapping[str, Any]:
        return RFProteinaPostProcessor()(self, batch, state, extras)


class _ToyBinderBackboneModel:
    """Second design model archetype: multi-chain, non-partial, target-prep dict, no 78-key schema."""

    capabilities = Capabilities(
        segmentable=True,
        branchable=True,
        partial=False,
        carries_aux_state=True,
        context_rng=True,
        state_kind="euclidean",
    )

    def plan_steps(self) -> int:
        return 8

    def schedule(self) -> list[float]:
        return [i / 8.0 for i in range(9)]

    def encode_state(self, batch: Mapping[str, Any], generator: torch.Generator | None) -> Any:
        raise NotImplementedError("this model has no encoder")

    def sample_reference(self, batch: Mapping[str, Any], generator: torch.Generator | None) -> Any:
        n_binder = int(batch["binder_len"])
        return torch.randn((1, n_binder, 3), generator=generator)

    def corrupt(
        self, batch: Mapping[str, Any], clean: Any, step: int, schedule: Any, generator: torch.Generator | None
    ) -> Any:
        raise NotImplementedError("this model has no partial corruption")

    def advance(
        self,
        batch: Mapping[str, Any],
        state: Any,
        segment: tuple[int, int],
        schedule: Any,
        generator: torch.Generator | None,
        clean_prediction: Any | None,
    ) -> tuple[Any, Any, Mapping[str, Any]]:
        del batch, schedule, clean_prediction
        start, end = segment
        step_noise = 0.01 * torch.randn(state.shape, generator=generator) if generator is not None else 0.0
        target = torch.stack(
            [
                torch.arange(state.shape[1], dtype=torch.float32) * 3.8,
                torch.zeros(state.shape[1]),
                torch.zeros(state.shape[1]),
            ],
            dim=1,
        )[None]
        alpha = end / 8.0
        moved = (1.0 - alpha) * state + alpha * target + step_noise * (end - start)
        return moved, target, {}

    def decode(self, batch: Mapping[str, Any], state: Any, extras: Mapping[str, Any]) -> Mapping[str, Any]:
        del extras
        binder_ca = state[0].detach().cpu().numpy().astype(np.float32)
        target_ca = np.asarray(batch["target_ca"], dtype=np.float32)
        # Emit two-chain AtomArray (target chain A + designed binder chain B) with backbone N/CA/C atoms.
        n_t, n_b = len(target_ca), len(binder_ca)
        total = n_t + n_b
        arr = AtomArray(total)
        arr.chain_id = np.array(["A"] * n_t + ["B"] * n_b)
        arr.res_id = np.concatenate([np.arange(1, n_t + 1), np.arange(1, n_b + 1)])
        arr.ins_code = np.full(total, "")
        arr.res_name = np.full(total, "ALA")
        arr.atom_name = np.full(total, "CA")
        arr.element = np.full(total, "C")
        arr.hetero = np.zeros(total, dtype=bool)
        arr.coord = np.concatenate([target_ca, binder_ca], axis=0)
        return {"structure": arr, "coords_ca": arr.coord, "sequence": "A" * n_b}


def _config(
    *,
    program: Any = None,
    backend: str = "inline",
    run: str = "unconditional",
    rng_mode: str = "keyed",
    scorers: dict[str, Any] | None = None,
    stages: dict[str, Any] | None = None,
    model: Any = None,
    featurizer: Any = None,
    capabilities: Capabilities | None = None,
) -> WorkflowConfig:
    mdl = model if model is not None else _ReplayModel(run)
    ek: dict[str, Any] = {"model": mdl}
    if featurizer is not None:
        ek["featurizer"] = featurizer
    elif hasattr(mdl, "featurize"):
        ek["featurizer"] = mdl.featurize
    if capabilities is not None:
        ek["capabilities"] = capabilities
    elif hasattr(mdl, "capabilities"):
        ek["capabilities"] = mdl.capabilities
    sections: dict[str, Any] = {
        "adapter": "design",
        "engine": DesignEngineSpec(
            model_source="synthetic-design",
            device="cpu",
            rng_mode=rng_mode,
            engine_kwargs=ek,
        ),
        "execution": ExecutionSpec(backend=backend, should_continue_on_error=True),
    }
    if program is not None:
        sections["program"] = program
    if scorers is not None:
        sections["scorers"] = scorers
    if stages is not None:
        sections["stages"] = stages
    return WorkflowConfig(**sections)


def test_design_adapter_is_registered_and_validates_sections() -> None:
    assert "design" in adapters()
    assert type(get_adapter("design")) is DesignAdapter
    cfg = _config()
    assert isinstance(cfg.engine, DesignEngineSpec)
    assert isinstance(cfg.stages, DesignStagesSpec)

    with pytest.raises(ValidationError, match="stages.reader cannot be False"):
        _config(stages={"reader": False})
    with pytest.raises(ValidationError, match="stages.engine cannot be False"):
        _config(stages={"engine": False})
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        _config(stages={"writer": {"unknown_key": 1}})
    with pytest.raises(ValidationError, match="unknown_key"):
        _config(stages={"writer": {"layout": "rfd4_nim", "unknown_key": 1}})
    with pytest.raises(ValidationError, match="layout"):
        _config(stages={"writer": {"layout": "invalid"}})
    # A design row carries several candidates, so a program may keep more than one.
    assert _config(program=BestOfNSpec(n=2, keep=2, metric="ca_rg")).program.keep == 2
    assert _config(program=PartialSpec(t=0.5, members=2)).program.members == 2
    # Multi-beam BeamSearchSpec is valid on DesignAdapter.
    multi_beam = _config(program=BeamSearchSpec(checkpoints=[30], beam_width=2, n_branch=2, metric="ca_rg"))
    assert multi_beam.program.beam_width == 2


def test_capability_checks_fail_before_loading_weights() -> None:
    bad = WorkflowConfig(
        adapter="design",
        engine=DesignEngineSpec(
            model_source="no-partial",
            device="cpu",
            engine_kwargs={
                "model_factory": lambda: (_ for _ in ()).throw(AssertionError("should not load")),
                "capabilities": Capabilities(segmentable=True, branchable=True, partial=False),
            },
        ),
        program=PartialSpec(t=0.5),
    )
    with pytest.raises(CapabilityError, match="partial"):
        build_workflow(bad)


def _assert_workflow_cif(path: Path, run: str, input_id: str) -> None:
    """Check the workflow's file header and compare every structure column with upstream."""
    text = path.read_text()
    assert text.startswith(f"data_{input_id}.cif\n")
    actual = parsed_categories(text)
    expected = parsed_categories(read_zst(DATA / f"{run}_generated.cif.zst"))
    assert actual.pop("entry") == {"id": [f"{input_id}.cif"], "author": ["unknown_user"]}
    expected.pop("entry")
    assert list(actual) == list(expected)
    for category, fields in expected.items():
        assert list(actual[category]) == list(fields), category
        for field, values in fields.items():
            got = actual[category][field]
            # The model batch stores these coordinates as float32. Upstream retains input precision in annotations.
            if category in {"condition_coordinate_1_atom", "annotation_coords-with-insertion_1_atom"} and field in {
                "val0",
                "val1",
                "val2",
            }:
                np.testing.assert_allclose(
                    np.asarray(got, dtype=float),
                    np.asarray(values, dtype=float),
                    atol=1e-6,
                    rtol=1e-6,
                    err_msg=f"{category}.{field}",
                )
            else:
                assert got == values, f"{category}.{field}"


@pytest.mark.parametrize(
    "run",
    [
        "unconditional",
        "partial",
        pytest.param("motif_indexed_1qjg", id="motif"),
        pytest.param("ppi_bb_only_trka", id="ppi"),
        pytest.param("mcsa37_m0110", id="enzyme"),
        pytest.param("dna_7m5w_structure_context", id="dna"),
        pytest.param("pseudoknot_w05", id="rna"),
    ],
)
@pytest.mark.parametrize("backend", ["inline", "pipelined"])
def test_design_workflow_matches_upstream(tmp_path: Path, run: str, backend: str) -> None:
    """Check the registered workflow against upstream batches and exports without sampling new predictions.

    Args:
        tmp_path: Destination for the workflow's mmCIF output.
        run: Upstream trace or conditioned export fixture.
        backend: Workflow execution backend.
    """
    source = {"unconditional": "unconditional_spec", "partial": "partial_input"}.get(run, run)
    reference = load_batch(run)
    input_id = reference["example_id"][0]
    model = _ReplayModel(run)
    cfg = WorkflowConfig(
        adapter="design",
        engine=DesignEngineSpec(
            model_source="rfproteina",
            device="cpu",
            rng_mode="rfd4",
            engine_kwargs={"model": model},
            # Golden replay fixtures were recorded against upstream dev commit 3bb289f1 (residue_weighted).
            runtime_args={"centering": "residue_weighted"},
        ),
        program=PartialSpec(t=0.5) if run == "partial" else SinglePassSpec(),
        stages={"reader": {"segment_seed": "upstream"}, "writer": {"output_dir": str(tmp_path)}},
        execution=ExecutionSpec(backend=backend),
    )
    with build_workflow(cfg) as wf:
        expected_proc = SerialProcessor if backend == "inline" else PipelinedSerialProcessor
        assert type(wf.as_processor()) is expected_proc
        stage_types = [type(stage).__name__ for stage in wf.as_processor().stages.values()]
        assert stage_types == ["DesignReaderStage", "ProgramStage", "DesignWriterStage"]

        req = DesignRequest(input_id=input_id, structure_path=str(DATA / f"{source}.cif.zst"))
        [result] = wf.run([req], random_seeds=[11])

    assert result.error is None
    for key in ("example_id", "task", "dataset_name"):
        assert model.batch[key] == reference.pop(key)
    torch.testing.assert_close(model.batch["features"], reference, atol=1e-6, rtol=1e-6, equal_nan=True)
    [candidate] = result.candidates
    payload = candidate.payload
    assert isinstance(payload["structure"], AnnotatedStructure)
    _assert_workflow_cif(Path(payload["designed_structure_path"]), run, input_id)

    if run == "partial":
        assert model.encode_calls == 1 and model.corrupt_calls == 1
        assert model.advance_segments == [(30, 60)]
        assert candidate.metrics["sequence_identity_to_input"] == pytest.approx(0.85, abs=1e-6)
        assert candidate.metrics["ca_rmsd_to_input"] > 0.0
    else:
        assert model.encode_calls == model.corrupt_calls == 0
        assert model.advance_segments == [(0, 60)]

    if model.trace is not None:
        assert payload["coords_ca"].shape == (100, 3)
        assert candidate.metrics["ca_count"] == 100.0
        assert 3.5 <= candidate.metrics["ca_bond_length_mean"] <= 4.1
        assert "frac_atoms_clashing_1p5A" in candidate.metrics
        assert "bond_length.frac_unreasonable" in candidate.metrics
        assert "helix_fraction" in candidate.metrics
        assert "protruding_helix.present" in candidate.metrics


@pytest.mark.parametrize("backend", ["inline", "pipelined"])
def test_public_workflow_keeps_full_precision_coordinate_annotations(backend: str) -> None:
    """The model consumes float32 while the public CIF stores the original targets minus the same origin."""
    name = "dna_7m5w_structure_context"
    model = _ReplayModel(name)
    config = WorkflowConfig(
        adapter="design",
        engine=DesignEngineSpec(
            model_source="rfproteina",
            device="cpu",
            rng_mode="rfd4",
            runtime_args={"centering": "atom_mean"},
            engine_kwargs={"model": model},
        ),
        stages={"reader": {"segment_seed": "upstream"}, "writer": {"legacy_annotations": True, "output_dir": None}},
        execution=ExecutionSpec(backend=backend),
    )
    request = DesignRequest(input_id=name, structure_path=str(DATA / f"{name}.cif.zst"))
    with build_workflow(config) as workflow:
        [result] = workflow.run([request], random_seeds=[11])
    assert result.error is None
    [candidate] = result.candidates
    original = candidate.payload["input_structure"]
    written = read_annotated_structure(candidate.payload["cif_text"].encode())
    key = "condition_coordinate_1_atom"
    fixed = np.isfinite(original.annotations[key]).all(axis=-1)
    center = np.nanmean(original.coord[fixed], axis=0)
    expected = original.annotations[key][fixed] - center
    assert not np.array_equal(expected, expected.astype(np.float32))
    actual = written.annotations[key]
    np.testing.assert_array_equal(actual[np.isfinite(actual).all(axis=-1)], expected)


@pytest.mark.parametrize("writer", [{"include_entities": False, "legacy_annotations": True}, {"layout": "rfd4_nim"}])
def test_design_writer_options_reach_workflow_artifacts(tmp_path: Path, writer: dict[str, object]) -> None:
    """The workflow carries both the independent controls and the earlier combined setting."""
    cfg = _config(stages={"writer": {"output_dir": str(tmp_path), **writer}}, rng_mode="rfd4")
    request = DesignRequest(input_id="replay", structure_path=str(DATA / "unconditional_spec.cif.zst"))
    with build_workflow(cfg) as workflow:
        [result] = workflow.run([request])
    assert result.error is None
    [candidate] = result.candidates
    categories = parsed_categories(Path(candidate.payload["designed_structure_path"]).read_text())
    assert not {"entity", "entity_poly", "entity_poly_seq"} & categories.keys()
    assert "annotation_src-component_1_atom" in categories["atom_site"]
    assert "annotation_src-component_1_residue" in candidate.payload["structure"].annotations


def test_second_multichain_binder_model_works_through_generalized_design_adapter(tmp_path: Path) -> None:
    """A second design model with its own target dict schema and multi-chain AtomArray output runs E2E."""
    binder_model = _ToyBinderBackboneModel()

    def target_featurizer(
        record: Mapping[str, Any], example_id: str, *, context: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        target_ca = np.stack(
            [
                np.arange(record["target_len"], dtype=np.float32) * 3.8,
                np.full(record["target_len"], 10.0),
                np.zeros(record["target_len"]),
            ],
            axis=1,
        )
        return {"example_id": example_id, "binder_len": record["binder_len"], "target_ca": target_ca}

    cfg = _config(
        program=BestOfNSpec(n=2, keep=1, metric="m.ca_rg"),
        scorers={"m": MetricsScorerSpec(provider="design")},
        stages={"writer": {"output_dir": str(tmp_path), "format": "cif"}},
        model=binder_model,
        featurizer=target_featurizer,
    )
    with build_workflow(cfg) as wf:
        [res] = wf.run([{"input_id": "binder_0", "target_len": 4, "binder_len": 6}], random_seeds=[5])

    assert res.error is None
    cand = res.candidates[0]
    assert isinstance(cand.payload["structure"], AtomArray)
    assert cand.metrics["ca_count"] == 10.0
    assert "frac_atoms_clashing_inter_chain_1p5A" in cand.metrics
    cif_path = Path(cand.payload["designed_structure_path"])
    assert cif_path.is_file()
    cats = parsed_categories(cif_path.read_text())
    assert set(cats["atom_site"]["label_asym_id"]) == {"A", "B"}

    # Non-partial binder model must reject Partial at build time.
    with pytest.raises(CapabilityError, match="partial"):
        build_workflow(
            _config(
                program=PartialSpec(t=0.5),
                model=binder_model,
                featurizer=target_featurizer,
            )
        )


def test_random_seeds_route_to_compat_and_keyed_rng_plans() -> None:
    model_compat = _ReplayModel("unconditional")
    with build_workflow(_config(rng_mode="compat", model=model_compat)) as wf:
        wf.run([DesignRequest(input_id="u1", length=100)], random_seeds=[11])
    assert model_compat.seeds_seen == [11, 11]

    model_keyed = _ReplayModel("unconditional")
    with build_workflow(_config(rng_mode="keyed", model=model_keyed)) as wf:
        wf.run([DesignRequest(input_id="u1", length=100)], random_seeds=[11])
    assert len(model_keyed.seeds_seen) == 2 and all(seed is not None and seed != 11 for seed in model_keyed.seeds_seen)


def test_an_unseeded_design_request_draws_a_seed_and_replays_under_it() -> None:
    def run(seeds: list[int | None] | None) -> tuple[Any, _ReplayModel]:
        model = _ReplayModel("unconditional")
        with build_workflow(_config(rng_mode="compat", model=model)) as wf:
            [result] = wf.run([DesignRequest(input_id="u1", length=100)], random_seeds=seeds)
        return result, model

    first, model = run(None)
    seed = first.candidates[0].provenance["seed"]
    assert seed != 0 and model.seeds_seen == [seed, seed], "the draw is the seed the model sampled under"

    again, replay = run([seed])
    assert replay.seeds_seen == model.seeds_seen
    assert np.array_equal(first.candidates[0].payload["coords_ca"], again.candidates[0].payload["coords_ca"])
    assert run(None)[0].candidates[0].provenance["seed"] != seed


def test_design_metric_selection_round_trips_through_workflow_config() -> None:
    """A registered scorer can select families and name its outputs without a model-specific provider."""
    spec = MetricsScorerSpec(
        provider="design",
        provider_kwargs={"families": ["structure", "sequence"], "structure_metric_names": {"ca_count": "length"}},
    )
    cfg = _config(
        program=BestOfNSpec(n=2, keep=1, metric="m.length"),
        scorers={"m": MetricsScorerSpec.model_validate_json(spec.model_dump_json())},
    )
    with build_workflow(cfg) as wf:
        [result] = wf.run([DesignRequest(input_id="d0", length=100)], random_seeds=[7])

    assert result.error is None
    metrics = result.candidates[0].metrics
    assert metrics["m.length"] == metrics["ca_count"] == 100.0
    assert "m.sequence_adherence.n_violations" in metrics
    assert "m.ca_count" not in metrics and "m.ca_rg" not in metrics
    assert "m.sse_distribution.helix_fraction_coi" not in metrics


def test_design_metrics_provider_scores_best_of_n_beam_search_cascade_and_rounds() -> None:
    req = DesignRequest(input_id="d0", length=100)
    custom = CallableMetricsProvider.per_request(
        "custom_phys",
        lambda r: {"ala_bonus": 10.0 * compute_design_metrics(r.structure).get("ala_fraction", 0.0)},
    )
    scorers = {
        "metrics": MetricsScorerSpec(provider="design"),
        "phys": MetricsScorerSpec(provider=custom),
    }

    with build_workflow(_config(program=BestOfNSpec(n=2, keep=1, metric="phys.ala_bonus"), scorers=scorers)) as wf:
        [best] = wf.run([req], random_seeds=[7])
    assert "metrics.ca_rg" in best.candidates[0].metrics
    assert "phys.ala_bonus" in best.candidates[0].metrics

    with build_workflow(
        _config(
            program=BeamSearchSpec(checkpoints=[30], beam_width=1, n_branch=2, metric="metrics.ca_rg", lookahead=False),
            scorers=scorers,
        )
    ) as wf:
        [beam] = wf.run([req], random_seeds=[7])
    assert beam.candidates[0].metrics["ca_count"] == 100.0

    with build_workflow(
        _config(
            program=CascadeSpec(
                steps=(
                    CascadeStepSpec(name="draft", program=SinglePassSpec()),
                    CascadeStepSpec(name="refine", program=PartialSpec(t=0.5), scorer_names=("metrics",)),
                )
            ),
            scorers=scorers,
        )
    ) as wf:
        [cascaded] = wf.run([req], random_seeds=[7])
    assert "metrics.ca_bond_length_mean" in cascaded.candidates[0].metrics

    with build_workflow(
        _config(
            program=RoundsSpec(
                program=SinglePassSpec(),
                max_rounds=2,
                metric="metrics.ca_count",
                threshold=50.0,
                keep=1,
            ),
            scorers={**scorers, "head": HeadScorerSpec(source="metrics.ca_count")},
        )
    ) as wf:
        [rounded] = wf.run([req], random_seeds=[7])
    assert rounded.candidates[0].metrics["ca_count"] == 100.0


def test_design_metrics_are_model_agnostic_for_ca_only_and_partial_structures() -> None:
    ca_coords = np.stack([np.arange(10, dtype=np.float64) * 3.8, np.zeros(10), np.zeros(10)], axis=1)
    ca_metrics = compute_ca_geometry_metrics(ca_coords)
    assert ca_metrics["ca_count"] == 10.0
    assert ca_metrics["ca_bond_length_mean"] == pytest.approx(3.8)
    assert ca_metrics["ca_bond_outlier_frac"] == 0.0
    assert ca_metrics["ca_clash_frac"] == 0.0

    [ca_only_resp, unsup_resp] = DesignMetricsProvider().evaluate(
        [MetricsRequest("ca_only", coords_ca=ca_coords), MetricsRequest("empty")]
    )
    assert ca_only_resp.status is ProviderStatus.OK and ca_only_resp.metrics["ca_count"] == 10.0
    assert unsup_resp.status is ProviderStatus.UNSUPPORTED

    partial_in = realize_segments(read_annotated_structure(DATA / "partial_input.cif.zst"))
    partial_out = read_annotated_structure(DATA / "partial_generated.cif.zst")
    metrics = compute_design_metrics(partial_out, reference=partial_in)
    assert metrics["sequence_identity_to_input"] == pytest.approx(0.85, abs=1e-6)
    assert metrics["ca_rmsd_to_input"] > 0.0
    assert metrics["frac_atoms_clashing_1p5A"] < 0.01
    assert metrics["bond_length.frac_unreasonable"] == pytest.approx(0.0)


def test_design_beam_search_supports_multi_beam_rollouts_and_oracle_refolding(tmp_path: Path) -> None:
    """BeamSearch(beam_width=2) with clean prediction + oracle refold writes all kept structures."""

    req = DesignRequest(input_id="d_multi", length=100)

    def fake_oracle(requests):
        # Refold returns the designed structure's own coordinates with an added 0.25A shift -> sc_ca_rmsd ~ 0.0.
        responses = []
        for r in requests:
            seq = r.structure.sequence
            n_res = len(seq)
            # Reconstruct minimal valid 1-atom-per-res CIF via generic AtomArray with CA shifted rigidly.
            arr = AtomArray(n_res)
            arr.chain_id = np.full(n_res, "A")
            arr.res_id = np.arange(1, n_res + 1)
            arr.ins_code = np.full(n_res, "")
            arr.res_name = np.full(n_res, "ALA")
            arr.atom_name = np.full(n_res, "CA")
            arr.element = np.full(n_res, "C")
            arr.hetero = np.zeros(n_res, dtype=bool)
            arr.coord = r.structure.encoded.coordinates[:, 1, :] + np.array([1.0, 0.0, 0.0])
            from bionemo_ir.experimental.workflows.tasks.design.stages.writer_stage import _generic_cif_text

            cif_raw = _generic_cif_text(arr, r.request_id)
            responses.append(
                OracleResponse(
                    r.request_id,
                    OracleStatus.OK,
                    metrics={"plddt_mean": 0.88, "ptm": 0.81},
                    output={"output_raw": cif_raw, "format": "cif", "scores": '{"plddt": [0.88]}'},
                )
            )
        return responses

    cfg = _config(
        program=BeamSearchSpec(
            checkpoints={
                20: BeamCheckpointSpec(
                    scorer_names=("metrics",),
                    use_clean_prediction=True,
                    rewards={"metrics.ca_rg": RewardTerm(weight=1.0)},
                ),
                60: BeamCheckpointSpec(
                    scorer_names=("metrics", "oracle"),
                    rewards={
                        "oracle.sc_ca_rmsd": RewardTerm(weight=-1.0),
                        "oracle.plddt_0_100": RewardTerm(weight=0.01),
                    },
                ),
            },
            beam_width=2,
            n_branch=2,
            save_rollouts=True,
        ),
        scorers={
            "metrics": MetricsScorerSpec(provider="design"),
            "oracle": OracleScorerSpec(
                provider=CallableOracleProvider("mock_folding", fake_oracle),
                score_response=design_refolding_metrics,
            ),
        },
        stages={"writer": {"output_dir": str(tmp_path), "format": "cif"}},
    )
    with build_workflow(cfg) as wf:
        [res] = wf.run([req], random_seeds=[7])

    assert res.error is None
    # 2 final beam members + 2 non-surviving step-60 rollouts = 4 total candidates (step 20 clean predictions never saved).
    assert len(res.candidates) == 4
    assert len({c.candidate_id for c in res.candidates}) == 4
    assert len({c.payload["designed_structure_path"] for c in res.candidates}) == 4
    assert all(Path(c.payload["designed_structure_path"]).is_file() for c in res.candidates)
    assert res.candidates[0].metrics["oracle.plddt_0_100"] == pytest.approx(88.0)
    assert res.candidates[0].metrics["oracle.sc_ca_rmsd"] == pytest.approx(0.0, abs=1e-4)
    assert "search.reward" in res.candidates[0].metrics


def test_workflow_config_rejects_clean_prediction_with_oracle_before_loading(tmp_path: Path) -> None:
    def fail_if_called(requests):
        raise AssertionError("oracle provider should not run")

    with pytest.raises(ValueError, match="external/oracle scorers"):
        _config(
            program=BeamSearchSpec(
                checkpoints={20: BeamCheckpointSpec(scorer_names=("oracle",), use_clean_prediction=True)},
                beam_width=1,
                n_branch=2,
            ),
            scorers={"oracle": OracleScorerSpec(provider=CallableOracleProvider("mock", fail_if_called))},
            stages={"writer": {"output_dir": str(tmp_path), "format": "cif"}},
        )


def test_motif_rmsd_and_interchain_metrics_compute_cleanly() -> None:
    partial_in = realize_segments(read_annotated_structure(DATA / "partial_input.cif.zst"))
    partial_out = read_annotated_structure(DATA / "partial_generated.cif.zst")
    # Mark first 80 residues as masked scaffold and last 20 as fixed motif in reference.
    res_names = partial_in.res_name.copy()
    from bionemo_ir.experimental.workflows.tasks.design.metrics import _as_atom_array, _atom_array_residue_starts

    starts = _atom_array_residue_starts(_as_atom_array(partial_in))
    res_names[: starts[80]] = "<M>"
    motif_ref = AnnotatedStructure(
        chain_id=partial_in.chain_id,
        res_id=partial_in.res_id,
        ins_code=partial_in.ins_code,
        res_name=res_names,
        atom_name=partial_in.atom_name,
        element=partial_in.element,
        coord=partial_in.coord,
        hetero=partial_in.hetero,
        occupancy=partial_in.occupancy,
        b_factor=partial_in.b_factor,
        annotations=partial_in.annotations,
        categories=partial_in.categories,
    )
    motif_metrics = compute_design_metrics(partial_out, reference=motif_ref)
    assert motif_metrics["motif_ca_rmsd"] >= 0.0
    assert motif_metrics["motif_backbone_rmsd"] >= 0.0
    assert motif_metrics["motif_allatom_rmsd"] >= 0.0
    assert compute_refolding_metrics(partial_out, partial_out)["sc_backbone_rmsd"] == pytest.approx(0.0, abs=1e-5)


def test_the_keys_a_configuration_drops_reach_the_design_stages() -> None:
    adapter = get_adapter("design")
    spec = DesignEngineSpec(model_source="synthetic-design", device="cpu", engine_kwargs={"model": _ReplayModel()})
    execution = ExecutionSpec(backend="inline")
    stages = DesignStagesSpec(
        reader={"drop_keys": ["record"]},
        writer={"drop_keys": ["input_structure"], "include_entities": False, "legacy_annotations": True},
    )
    [reader] = adapter.prep_stages(spec, stages, execution)
    [writer] = adapter.post_stages(spec, stages, execution)
    assert reader.drop_keys == ["record"] and writer.drop_keys == ["input_structure"]
    assert writer.fn_constructor_kwargs["include_entities"] is False
    assert writer.fn_constructor_kwargs["legacy_annotations"] is True

    [default_reader] = adapter.prep_stages(spec, DesignStagesSpec(), execution)
    assert default_reader.drop_keys is None, "nothing is dropped unless the configuration says so"


def test_reader_and_writer_stage_config_validation(tmp_path: Path) -> None:
    reader = DesignReaderStage.create(input_root=str(tmp_path))
    assert reader.fn_constructor_kwargs["input_root"] == str(tmp_path)
    writer = DesignWriterStage.create(output_dir=str(tmp_path), format="cif.zst")
    assert writer.fn_constructor_kwargs["format"] == "cif.zst"

    adapter = get_adapter("design")
    spec = DesignEngineSpec(model_source="synthetic-design", device="cpu", engine_kwargs={"model": _ReplayModel()})
    stages = DesignStagesSpec()
    exec_ray = ExecutionSpec(backend="ray", concurrency=2, batch_size=4)
    prep = adapter.prep_stages(spec, stages, exec_ray)
    binding = adapter.engine_binding(spec, stages, exec_ray)
    post = adapter.post_stages(spec, stages, exec_ray)
    from ray.data import ActorPoolStrategy

    assert isinstance(prep[0].map_batches_kwargs["compute"], ActorPoolStrategy)
    assert isinstance(binding.map_batches_kwargs["compute"], ActorPoolStrategy)
    assert binding.map_batches_kwargs["num_gpus"] == 0
    assert isinstance(post[0].map_batches_kwargs["compute"], ActorPoolStrategy)


def test_ray_cpu_driver_defers_missing_design_device_to_worker_and_reserves_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from bionemo_ir.experimental.workflows import adapter as adapter_mod
    from bionemo_ir.experimental.workflows.tasks.design import adapter as design_adapter_mod

    adapter = get_adapter("design")
    spec = DesignEngineSpec(model_source="synthetic-design")
    stages = DesignStagesSpec()
    exec_ray = ExecutionSpec(backend="ray")

    # CPU-only driver: device=None stays unresolved for the worker and still reserves the stage's GPU.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    binding = adapter.engine_binding(spec, stages, exec_ray)
    assert binding.engine_args["device"] is None
    assert binding.map_batches_kwargs["num_gpus"] == 1.0

    # Custom stage num_gpus is preserved; explicit CPU opts out of GPU reservation.
    half_gpu_binding = adapter.engine_binding(spec, DesignStagesSpec(engine={"num_gpus": 0.5}), exec_ray)
    assert half_gpu_binding.map_batches_kwargs["num_gpus"] == 0.5
    cpu_binding = adapter.engine_binding(
        DesignEngineSpec(model_source="synthetic-design", device="cpu"), stages, exec_ray
    )
    assert cpu_binding.engine_args["device"] == "cpu"
    assert cpu_binding.map_batches_kwargs["num_gpus"] == 0

    # On a GPU worker, create_engine and rng_plan resolve the deferred device=None to "cuda".
    seen: dict[str, Any] = {}

    class _FakeFactory:
        @staticmethod
        def create_model(*, engine_kwargs: Any, runtime_args: Any, device: str | None, model_source: str) -> Any:
            del engine_kwargs, runtime_args, model_source
            seen["model_device"] = device
            return _ReplayModel()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(design_adapter_mod, "_registered_factory", lambda _name: _FakeFactory)
    adapter.create_engine(binding.engine_args)
    assert seen["model_device"] == "cuda"

    orig_for_seed = adapter_mod.RngPlan.for_seed

    def _capture_for_seed(seed: int, *, mode: str = "keyed", device: str = "cpu") -> Any:
        seen["rng_device"] = device
        return orig_for_seed(seed, mode=mode, device="cpu")

    monkeypatch.setattr(adapter_mod.RngPlan, "for_seed", staticmethod(_capture_for_seed))
    adapter.rng_plan({"random_seed": 7}, SinglePassSpec().build(), binding.engine_args)
    assert seen["rng_device"] == "cuda"


def _write_synthetic_rfproteina_checkpoints(
    tmp_path: Path, *, with_lora: bool = True, with_sequence_readout: bool = True
) -> tuple[Path, Path]:
    """Write minimal shape-valid OSS flow and autoencoder checkpoints wider than pretrained defaults."""
    from bionemo_ir.models.rfproteina.config import RFProteinaRepresentationConfig

    tmp_path.mkdir(parents=True, exist_ok=True)
    token_dim, pair_dim, condition_dim, latent_dim, num_layers, num_heads = 32, 16, 16, 16, 2, 4
    rep_cfg = RFProteinaRepresentationConfig(
        input_schema="sequence_probability",
        latent_dim=latent_dim,
        num_token_kinds=7,
    )
    qkv_base = torch.ones(3 * token_dim, token_dim)
    flow_state: dict[str, torch.Tensor] = {
        "nn.transformer_layers.0.mhba.mha.to_bias.weight": torch.empty(num_heads, pair_dim),
        "nn.transformer_layers.0.mhba.mha.q_layer_norm.weight": torch.empty(token_dim),
        "nn.transformer_layers.0.mhba.adaln.to_gamma.0.weight": torch.empty(token_dim, condition_dim),
        "nn.transformer_layers.0.transition.transition.linear_out.weight": torch.empty(token_dim, 4 * token_dim),
        "nn.transition_c_1.linear_out.weight": torch.empty(condition_dim, 2 * condition_dim),
        "nn.s_cycle_proj.weight": torch.empty(token_dim, token_dim),
        "nn.local_latents_linear.1.weight": torch.empty(latent_dim, token_dim),
        "nn.insertion_q_proj.weight": torch.empty(token_dim, token_dim),
        "nn.init_repr_factory.linear_out.weight": torch.empty(token_dim, rep_cfg.single_input_dim),
        "nn.init_repr_factory.feat_creators.2.embedding.weight": torch.empty(7, 32),
        "nn.init_repr_factory.feat_creators.16.embedding.weight": torch.empty(11, 16),
        "nn.cond_factory.linear_out.weight": torch.empty(condition_dim, rep_cfg.condition_input_dim),
        "nn.pair_repr_builder.init_repr_factory.linear_out.weight": torch.empty(pair_dim, rep_cfg.pair_input_dim),
        "nn.pair_repr_builder.cond_factory.linear_out.weight": torch.empty(pair_dim, rep_cfg.pair_condition_input_dim),
    }
    if with_sequence_readout:
        flow_state["nn.sequence_readout.1.weight"] = torch.empty(147, token_dim)
    if with_lora:
        flow_state["nn.transformer_layers.0.mhba.mha.to_qkv.base_layer.weight"] = qkv_base
        flow_state["nn.transformer_layers.0.mhba.mha.to_qkv.lora_A.default.weight"] = torch.ones(4, token_dim)
        flow_state["nn.transformer_layers.0.mhba.mha.to_qkv.lora_B.default.weight"] = torch.full(
            (3 * token_dim, 4), 0.5
        )
    else:
        flow_state["nn.transformer_layers.0.mhba.mha.to_qkv.weight"] = qkv_base
    for layer in range(num_layers):
        flow_state[f"nn.transformer_layers.{layer}.mhba.mha.to_g.weight"] = torch.empty(token_dim, token_dim)
    flow_state["nn.pair_update_layers.0.tri_mult_out.linear_a_p.weight"] = torch.empty(16, pair_dim)
    flow_state["nn.pair_update_layers.0.transition_out.linear_1.weight"] = torch.empty(2 * pair_dim, pair_dim)

    dec_token_dim, dec_cond_dim = 48, 16
    ae_state: dict[str, torch.Tensor] = {
        "decoder.transformer_layers.0.mhba.mha.to_qkv.weight": torch.empty(3 * dec_token_dim, dec_token_dim),
        "decoder.transformer_layers.0.mhba.adaln.to_gamma.0.weight": torch.empty(dec_token_dim, dec_cond_dim),
        "decoder.transformer_layers.0.transition.transition.linear_out.weight": torch.empty(
            dec_token_dim, 4 * dec_token_dim
        ),
        "decoder.transition_c_1.linear_out.weight": torch.empty(dec_cond_dim, 2 * dec_cond_dim),
        "decoder.init_repr_factory.feat_creators.2.embedding.weight": torch.empty(7, 32),
        "decoder.init_repr_factory.feat_creators.3.embedding.weight": torch.empty(147, 147),
        "decoder.init_repr_factory.linear_out.weight": torch.empty(dec_token_dim, 3 + latent_dim + 32 + 147),
        "decoder.logit_linear.1.weight": torch.empty(147, dec_token_dim),
        "decoder.atom_presence_linear.1.weight": torch.empty(37, dec_token_dim),
    }

    flow_path = tmp_path / "flow-ema.ckpt"
    ae_path = tmp_path / "ae-ema.ckpt"
    torch.save({"state_dict": flow_state}, flow_path)
    torch.save({"state_dict": ae_state}, ae_path)
    return flow_path, ae_path


def _stub_rfproteina_loaders(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Stub tensor-copy checkpoint loaders while keeping state loading, LoRA merge, and config derivation live."""
    from bionemo_ir._torch.modules.rfproteina.contracts import RFProteinaConversionReport
    from bionemo_ir.models.rfproteina import modeling as rfproteina_modeling

    seen: dict[str, Any] = {}

    def fake_trunk(module: Any, state: Any, strict: bool, lora_alpha: float | None) -> RFProteinaConversionReport:
        seen["trunk_state"] = state
        seen["trunk_lora_alpha"] = lora_alpha
        return RFProteinaConversionReport(("trunk",), (), ())

    def fake_rep(module: Any, state: Any, strict: bool, lora_alpha: float | None) -> RFProteinaConversionReport:
        seen["rep_state"] = state
        return RFProteinaConversionReport(("rep",), (), ())

    def fake_dec(module: Any, state: Any, strict: bool) -> RFProteinaConversionReport:
        seen["dec_state"] = state
        return RFProteinaConversionReport(("dec",), (), ())

    monkeypatch.setattr(rfproteina_modeling, "load_rfproteina_trunk_checkpoint", fake_trunk)
    monkeypatch.setattr(rfproteina_modeling, "load_rfproteina_representation_builder_checkpoint", fake_rep)
    monkeypatch.setattr(rfproteina_modeling, "load_rfproteina_decoder_checkpoint", fake_dec)
    return seen


@pytest.mark.skipif(not torch.cuda.is_available(), reason="RFProteina trunk Linear layers allocate on CUDA")
def test_rfproteina_from_checkpoints_infers_non_default_architecture_and_lora(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from bionemo_ir.models.rfproteina import RFProteina

    flow_path, ae_path = _write_synthetic_rfproteina_checkpoints(tmp_path, with_lora=True)
    seen = _stub_rfproteina_loaders(monkeypatch)

    model = RFProteina.from_checkpoints(
        flow_path,
        ae_path,
        device="cpu",
        lora_alpha=8.0,
        use_rslora=True,
        cuda_graphs=False,
        reference_by_mode={"bb_ca": {"zero_com_noise": True, "stochastic_centering_scale": 0.25}},
    )

    assert model.config.trunk.latent_dim == 16
    assert model.config.decoder.latent_dim == 16
    assert model.config.decoder.num_residue_types == 147
    assert model.config.trunk.use_sequence_readout is True
    assert model.config.representation.input_schema == "sequence_probability"
    assert model.config.representation.noise_align_chirality is True
    assert model.config.representation.noise_align_chirality_translate is False
    assert model.config.simulation.bb_ca.reference.stochastic_centering_scale == pytest.approx(0.25)
    assert model.encoder is None
    assert model._autoencoder_checkpoint_path == ae_path
    assert isinstance(seen["trunk_state"], Mapping) and seen["trunk_lora_alpha"] is None
    assert isinstance(seen["dec_state"], Mapping)
    # Base=1.0, B=0.5 (shape 96x4), A=1.0 (shape 4x32), rank=4, rsLoRA scaling=8/sqrt(4)=4 -> delta = 4*(4*0.5) = 8.0.
    merged_qkv = seen["trunk_state"]["nn.transformer_layers.0.mhba.mha.to_qkv.weight"]
    torch.testing.assert_close(merged_qkv, torch.full_like(merged_qkv, 9.0))

    override_model = RFProteina.from_checkpoints(
        flow_path,
        ae_path,
        device="cpu",
        lora_alpha=8.0,
        cuda_graphs=False,
        noise_align_chirality=False,
        noise_align_chirality_translate=True,
    )
    assert override_model.config.representation.noise_align_chirality is False
    assert override_model.config.representation.noise_align_chirality_translate is True

    ref_model = RFProteina.from_checkpoints(
        flow_path,
        ae_path,
        device="cpu",
        lora_alpha=8.0,
        cuda_graphs=False,
        reference_config={"noise_align_chirality": False, "noise_align_chirality_translate": True},
    )
    assert ref_model.config.representation.noise_align_chirality is False
    assert ref_model.config.representation.noise_align_chirality_translate is True

    with pytest.raises(ValueError, match="not both"):
        RFProteina.from_checkpoints(
            flow_path,
            ae_path,
            device="cpu",
            lora_alpha=8.0,
            cuda_graphs=False,
            noise_align_chirality=True,
            reference_config={"noise_align_chirality": False},
        )

    with pytest.raises(ValueError, match="unmerged PEFT LoRA"):
        RFProteina.from_checkpoints(flow_path, ae_path, device="cpu", lora_alpha=None, cuda_graphs=False)

    no_seq_flow, no_seq_ae = _write_synthetic_rfproteina_checkpoints(
        tmp_path / "no_seq", with_lora=False, with_sequence_readout=False
    )
    no_seq_model = RFProteina.from_checkpoints(no_seq_flow, no_seq_ae, device="cpu", cuda_graphs=False)
    assert no_seq_model.config.trunk.use_sequence_readout is False
    assert no_seq_model.sampler.condition_decoder_on_sequence_prediction is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="RFProteina trunk Linear layers allocate on CUDA")
def test_design_workflow_builds_rfproteina_from_checkpoints_via_factory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from bionemo_ir.models.rfproteina import RFProteina

    flow_path, ae_path = _write_synthetic_rfproteina_checkpoints(tmp_path, with_lora=True)
    _stub_rfproteina_loaders(monkeypatch)

    cfg = WorkflowConfig(
        adapter="design",
        engine=DesignEngineSpec(
            model_source="rfproteina",
            device="cpu",
            engine_kwargs={
                "checkpoint_path": str(flow_path),
                "autoencoder_checkpoint_path": str(ae_path),
                "lora_alpha": 16.0,
                "use_rslora": True,
                "cuda_graphs": False,
                "noise_align_chirality": True,
                "reference_by_mode": {"bb_ca": {"zero_com_noise": True, "stochastic_centering_scale": 0.2}},
            },
        ),
        program=SinglePassSpec(),
        stages=DesignStagesSpec(writer=False),
        execution=ExecutionSpec(backend="inline"),
    )
    with build_workflow(cfg) as wf:
        udf = wf.as_processor().get_stage_udf("ProgramStage")
        assert isinstance(udf.engine.model, RFProteina)
        assert udf.engine.model.config.trunk.latent_dim == 16
        assert udf.engine.model.config.decoder.num_residue_types == 147
        assert udf.engine.model.config.representation.noise_align_chirality is True
        assert udf.engine.model.config.simulation.bb_ca.reference.stochastic_centering_scale == pytest.approx(0.2)


def test_design_workflow_reports_stage_seconds() -> None:
    cfg = _config(program=SinglePassSpec())
    with build_workflow(cfg) as wf:
        [res] = wf.run([DesignRequest(input_id="timing_check", length=100)], random_seeds=[7])
    assert res.error is None
    timing = res.info["timing"]
    assert stage_seconds(timing, "DesignEngine") >= 0.0
    assert stage_seconds(timing, "DesignReaderUDF") >= 0.0
    with pytest.raises(KeyError, match="DesignEngine"):
        stage_seconds(timing, "MissingStage")


def test_rfproteina_factory_forwards_checkpoint_options_to_from_checkpoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from bionemo_ir.models.rfproteina import RFProteina
    from bionemo_ir.models.rfproteina.factory import RFProteinaFactory

    captured: dict[str, Any] = {}

    def fake_from_checkpoints(
        cls: Any,
        checkpoint_path: Any = None,
        autoencoder_checkpoint_path: Any = None,
        **kwargs: Any,
    ) -> _ReplayModel:
        captured["checkpoint_path"] = checkpoint_path
        captured["autoencoder_checkpoint_path"] = autoencoder_checkpoint_path
        captured["kwargs"] = kwargs
        return _ReplayModel()

    monkeypatch.setattr(RFProteina, "from_checkpoints", classmethod(fake_from_checkpoints))

    with pytest.raises(ValueError, match="checkpoint-only engine_kwargs"):
        RFProteinaFactory.validate_args({"bundle_path": "/tmp/bundle", "noise_align_chirality": True}, {})

    engine_kwargs = {
        "checkpoint_path": "/tmp/flow-ema.ckpt",
        "autoencoder_checkpoint_path": "/tmp/ae-ema.ckpt",
        "lora_alpha": 32.0,
        "use_rslora": True,
        "cuda_graphs": False,
        "max_graphs": 3,
        "max_tokens": 511,
        "noise_align_chirality": True,
        "noise_align_chirality_translate": False,
        "reference_by_mode": {"bb_ca": {"zero_com_noise": True}},
    }
    cfg = WorkflowConfig(
        adapter="design",
        engine=DesignEngineSpec(model_source="rfproteina", device="cpu", engine_kwargs=engine_kwargs),
        program=SinglePassSpec(),
        stages=DesignStagesSpec(writer=False),
        execution=ExecutionSpec(backend="inline"),
    )
    with build_workflow(cfg) as wf:
        udf = wf.as_processor().get_stage_udf("ProgramStage")
        assert isinstance(udf.engine.model, _ReplayModel)

    assert captured["checkpoint_path"] == "/tmp/flow-ema.ckpt"
    assert captured["autoencoder_checkpoint_path"] == "/tmp/ae-ema.ckpt"
    assert captured["kwargs"]["lora_alpha"] == 32.0
    assert captured["kwargs"]["use_rslora"] is True
    assert captured["kwargs"]["cuda_graphs"] is False
    assert captured["kwargs"]["max_graphs"] == 3
    assert captured["kwargs"]["max_tokens"] == 511
    assert captured["kwargs"]["noise_align_chirality"] is True
    assert captured["kwargs"]["noise_align_chirality_translate"] is False
    assert captured["kwargs"]["reference_by_mode"] == {"bb_ca": {"zero_com_noise": True}}
    assert captured["kwargs"]["reference_config"] is None


def test_the_writer_stage_sends_a_design_of_several_chains_to_the_annotated_writer() -> None:
    """The stage falls back to the generic writer, which drops every condition column, only when it has to.

    It used to fall back for more than one chain or entity, and then for a residue outside the twenty. The annotated
    writer now covers both, and a ligand, a nucleotide and a modified amino acid with them, so only a residue whose
    chemistry no dictionary and no row of the structure states falls back.
    """
    from bionemo_ir.experimental.workflows.tasks.design.stages.writer_stage import _supports_annotated_cif_writer
    from tests.experimental.design.test_writer import designed_case

    one_chain = designed_case("part_same")
    assert _supports_annotated_cif_writer(one_chain)
    chains = one_chain.chain_id.astype("<U2")
    chains[one_chain.res_id > 50] = "B"
    several = dataclasses.replace(
        one_chain,
        chain_id=chains,
        annotations={
            **one_chain.annotations,
            "label_entity_id": np.where(one_chain.res_id > 50, "9", "0"),
        },
    )
    assert _supports_annotated_cif_writer(several)
    # A residue the dictionary names is written with its conditions; one that names nothing at all is not.
    assert _supports_annotated_cif_writer(dataclasses.replace(one_chain, res_name=np.full(one_chain.n_atoms, "MSE")))
    assert not _supports_annotated_cif_writer(
        dataclasses.replace(one_chain, res_name=np.full(one_chain.n_atoms, "<M>"))
    )
    empty = AnnotatedStructure(
        **{f: getattr(one_chain, f)[:0] for f in ("chain_id", "res_id", "ins_code", "res_name", "atom_name")},
        element=one_chain.element[:0],
        coord=one_chain.coord[:0],
        hetero=one_chain.hetero[:0],
        occupancy=one_chain.occupancy[:0],
        b_factor=one_chain.b_factor[:0],
    )
    assert not _supports_annotated_cif_writer(empty)


def test_the_metrics_a_model_measured_on_its_decoded_sample_reach_the_candidate() -> None:
    row = {
        "local_metrics": {"design_motif_allatom_rmsd.rmsd": 0.5, "bad": float("nan")},
        "metrics": {"design_motif_allatom_rmsd.rmsd": 0.75},
    }

    metrics = DesignAdapter().result_metrics({"local_metrics": row["local_metrics"]})
    assert metrics == {"design_motif_allatom_rmsd.rmsd": 0.5}
    assert DesignAdapter().result_metrics(row)["design_motif_allatom_rmsd.rmsd"] == 0.75


def test_a_stated_none_centering_means_the_default_rather_than_an_error() -> None:
    """``validate_args`` reads a stated ``None`` as "not stated", so the featurizer must read it the same way.

    ``dict.get(key, default)`` hands back the ``None`` the caller wrote, so a request that states
    ``centering=None`` once passed validation and then failed inside ``featurize``.
    """
    from bionemo_ir.models.rfproteina.factory import RFProteinaFactory as factory

    factory.validate_args(runtime_args={"centering": None})

    assert factory.get_featurizer(runtime_args={"centering": None}).centering == "atom_mean"
    assert factory.get_featurizer(runtime_args={}).centering == "atom_mean"
    assert factory.get_featurizer(runtime_args=None).centering == "atom_mean"
    assert factory.get_featurizer(runtime_args={"centering": "residue_weighted"}).centering == "residue_weighted"


def test_compute_refolding_metrics_reports_ppi_binder_target_aligned_motif_and_ipae() -> None:
    import io
    import json

    from biotite.structure.io import pdbx

    from bionemo_ir.data.parsers.annotated_structure import read_annotated_structure
    from bionemo_ir.data.schemas import OracleResponse, OracleStatus
    from bionemo_ir.experimental.workflows import Candidate
    from bionemo_ir.experimental.workflows.tasks.design.metrics import to_atom_array

    data_dir = Path(__file__).resolve().parent / "data"

    # 1) Multi-chain PPI: shift binder (chain A) by +4.0 A relative to target (chain B)
    ppi_des = read_annotated_structure(data_dir / "ppi_bb_only_trka_generated.cif.zst")
    ppi_ref = to_atom_array(ppi_des, include_bonds=False).copy()
    ppi_ref.coord[ppi_ref.chain_id == "A"] += np.array([4.0, 0.0, 0.0])
    ppi_metrics = compute_refolding_metrics(ppi_des, ppi_ref)
    assert ppi_metrics["sc_binder_ca_rmsd"] == pytest.approx(0.0, abs=1e-4)
    assert ppi_metrics["sc_binder_backbone_rmsd"] == pytest.approx(0.0, abs=1e-4)
    assert ppi_metrics["sc_target_aligned_binder_ca_rmsd"] == pytest.approx(4.0, abs=1e-3)
    assert ppi_metrics["sc_target_aligned_binder_backbone_rmsd"] == pytest.approx(4.0, abs=1e-3)
    assert "sc_motif_ca_rmsd" not in ppi_metrics

    # 2) Motif scaffold: perturb unconditioned scaffold, keep conditioned motif exact
    from bionemo_ir.experimental.workflows.tasks.design import condition_metrics

    motif_des = read_annotated_structure(data_dir / "motif_indexed_1qjg_generated.cif.zst")
    motif_ref = to_atom_array(motif_des, include_bonds=False).copy()
    is_motif = np.asarray(
        condition_metrics.coordinate_conditioned_mask(condition_metrics.annotation_view(motif_des)),
        dtype=bool,
    )
    assert 0 < int(is_motif.sum()) < len(is_motif)
    motif_ref.coord[~is_motif] += np.array([3.0, -2.0, 1.0])
    motif_metrics = compute_refolding_metrics(motif_des, motif_ref)
    assert motif_metrics["sc_motif_ca_rmsd"] == pytest.approx(0.0, abs=1e-4)
    assert motif_metrics["sc_motif_backbone_rmsd"] == pytest.approx(0.0, abs=1e-4)
    assert motif_metrics["sc_ca_rmsd"] > 0.2

    # 3) Protein + ligand: fallback still computes protein scRMSD even if ligand residue is absent in refold
    sam_des = read_annotated_structure(data_dir / "sm_binder_sam_generated.cif.zst")
    sam_ref_protein_only = to_atom_array(sam_des, include_bonds=False)
    sam_ref_protein_only = sam_ref_protein_only[~sam_ref_protein_only.hetero]
    sam_metrics = compute_refolding_metrics(sam_des, sam_ref_protein_only)
    assert sam_metrics["sc_ca_rmsd"] == pytest.approx(0.0, abs=1e-4)
    assert sam_metrics["sc_backbone_rmsd"] == pytest.approx(0.0, abs=1e-4)

    # 4) Interface PAE (ipae / min_ipae) on protein + SAM ligand (polymer residue + heavy ligand atom tokens)
    sam_full = to_atom_array(sam_des, include_bonds=False)
    cif_file = pdbx.CIFFile()
    pdbx.set_structure(cif_file, sam_full)
    buf = io.StringIO()
    cif_file.write(buf)
    cif_text = buf.getvalue()

    n_prot_res = len(set(sam_full.res_id[~sam_full.hetero].tolist()))
    n_lig_heavy = int((sam_full.hetero & (sam_full.element != "H")).sum())
    n_tokens = n_prot_res + n_lig_heavy
    pae = np.full((n_tokens, n_tokens), 2.0, dtype=np.float64)
    pae[:n_prot_res, n_prot_res:] = 7.5
    pae[n_prot_res:, :n_prot_res] = 7.5
    pae[0, n_prot_res] = 3.25
    response = OracleResponse(
        request_id="sam_0",
        status=OracleStatus.OK,
        metrics={"plddt_mean": 0.85, "plddt_max": 0.95},
        output={"format": "cif", "output_raw": cif_text, "scores": json.dumps({"pae": pae.tolist()})},
    )
    extra = design_refolding_metrics(Candidate("sam_0", payload={"structure": sam_des}), response)
    assert extra["plddt_0_100"] == pytest.approx(85.0)
    assert extra["min_ipae"] == pytest.approx(3.25)
    assert 3.25 < extra["ipae"] < 7.5
    assert extra["sc_backbone_rmsd"] == pytest.approx(0.0, abs=1e-4)
