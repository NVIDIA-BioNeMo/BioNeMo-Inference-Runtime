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
"""Consolidated batch providers: ``MetricsProvider``, ``CompositeMetricsProvider``, registry, and ``MetricsScorer``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pytest
import torch

from bionemo_ir.data.resolvers import OracleResolutionError
from bionemo_ir.data.schemas import (
    FoldingOutput,
    MetricsRequest,
    MetricsResponse,
    OracleResponse,
    OracleStatus,
    ProviderResponse,
    ProviderStatus,
)
from bionemo_ir.experimental.workflows import (
    BatchProvider,
    BeamCheckpoint,
    BeamCheckpointSpec,
    BeamSearch,
    BeamSearchSpec,
    BestOfN,
    CallableMetricsProvider,
    Candidate,
    Cascade,
    CascadeStep,
    CompositeMetricsProvider,
    CostModel,
    ExecutionSpec,
    MetricsProvider,
    MetricsScorer,
    MetricsScorerSpec,
    OracleProvider,
    OracleScorer,
    Rescore,
    ResourceProfile,
    RewardTerm,
    RngPlan,
    SinglePass,
    SinglePassSpec,
    Task,
    WorkflowConfig,
    build_workflow,
    default_metrics_request,
    get_metrics_provider,
    metrics_providers,
    register_metrics_provider,
)
from bionemo_ir.experimental.workflows.providers import is_external_provider, resolve_provider
from bionemo_ir.experimental.workflows.scorers import ProviderScorer
from tests.experimental.workflows.toy_engines import ToyEuclideanEngine


def _lookahead_free_config(scorers: Mapping[str, MetricsScorerSpec], scorer_name: str) -> WorkflowConfig:
    """Return a beam search whose one clean-prediction checkpoint selects ``scorer_name``."""
    return WorkflowConfig(
        adapter="design",
        engine={"family": "design", "model_source": "rfproteina"},
        program=BeamSearchSpec(
            checkpoints={20: BeamCheckpointSpec(scorer_names=(scorer_name,), use_clean_prediction=True)},
            beam_width=1,
            n_branch=1,
        ),
        scorers=dict(scorers),
    )


class _LifecycleMetricsProvider(MetricsProvider):
    """Custom provider recording setup, teardown, and batch sizes."""

    def __init__(
        self,
        provider_name: str = "custom_energy",
        *,
        external: bool = False,
        fail_setup: bool = False,
        fail_teardown: bool = False,
    ) -> None:
        self._name = provider_name
        self.setup_calls = 0
        self.teardown_calls = 0
        self.batch_sizes: list[int] = []
        self._fail_setup = fail_setup
        self._fail_teardown = fail_teardown
        self.cost = CostModel(relative_cost=0.5, batched=True)
        self.resources = ResourceProfile(num_gpus=0.0, num_cpus=2.0, external_process=external)

    @property
    def name(self) -> str:
        return self._name

    def setup(self) -> None:
        self.setup_calls += 1
        if self._fail_setup:
            raise RuntimeError("setup failed")

    def teardown(self) -> None:
        self.teardown_calls += 1
        if self._fail_teardown:
            raise RuntimeError("teardown failed")

    def run(self, requests: Sequence[MetricsRequest]) -> Sequence[MetricsResponse]:
        self.batch_sizes.append(len(requests))
        return [
            MetricsResponse(
                req.request_id,
                ProviderStatus.OK,
                metrics={"neg_norm": -float(torch.linalg.vector_norm(req.structure))},
            )
            for req in requests
        ]


def test_oracle_and_metrics_providers_share_the_consolidated_base_and_schemas() -> None:
    assert OracleStatus is ProviderStatus
    assert issubclass(OracleProvider, BatchProvider)
    assert issubclass(MetricsProvider, BatchProvider)
    assert issubclass(OracleResponse, ProviderResponse)
    assert issubclass(MetricsResponse, ProviderResponse)
    assert issubclass(OracleScorer, ProviderScorer)
    assert issubclass(MetricsScorer, ProviderScorer)

    with pytest.raises(ValueError, match="request_id"):
        MetricsRequest("")
    with pytest.raises(ValueError, match=r"\[N, 3\]"):
        MetricsRequest("r0", coords_ca=np.zeros((4, 2)))


def test_metrics_provider_validates_reorders_and_supports_context_manager() -> None:
    requests = [MetricsRequest("first", sequence="AAA"), MetricsRequest("second", sequence="GGGG")]
    provider = CallableMetricsProvider(
        "seq_len",
        lambda batch: [
            MetricsResponse(batch[1].request_id, ProviderStatus.OK, {"len": float(len(batch[1].sequence or ""))}),
            MetricsResponse(batch[0].request_id, ProviderStatus.OK, {"len": float(len(batch[0].sequence or ""))}),
        ],
    )
    with provider as active:
        responses = active(requests)

    assert [r.request_id for r in responses] == ["first", "second"]
    assert [r.metrics["len"] for r in responses] == [3.0, 4.0]
    assert provider.evaluate([]) == ()

    with pytest.raises(ValueError, match="metrics request IDs must be unique"):
        provider.evaluate([MetricsRequest("dup"), MetricsRequest("dup")])

    wrong_type = CallableMetricsProvider(
        "wrong_type",
        lambda batch: [OracleResponse(batch[0].request_id, OracleStatus.OK)],  # type: ignore[list-item]
    )
    with pytest.raises(TypeError, match="MetricsResponse"):
        wrong_type.evaluate(requests[:1])

    missing = CallableMetricsProvider(
        "missing", lambda batch: [MetricsResponse(batch[0].request_id, ProviderStatus.OK)]
    )
    with pytest.raises(ValueError, match="missing=.*second"):
        missing.evaluate(requests)

    dup_resp = CallableMetricsProvider(
        "dup_resp",
        lambda batch: [
            MetricsResponse(batch[0].request_id, ProviderStatus.OK),
            MetricsResponse(batch[0].request_id, ProviderStatus.OK),
        ],
    )
    with pytest.raises(ValueError, match="metrics response IDs must be unique"):
        dup_resp.evaluate(requests)

    with pytest.raises(ValueError, match="must not be empty"):
        CallableMetricsProvider("", lambda batch: [])


def test_callable_metrics_provider_per_request_wraps_mapping_and_explicit_responses() -> None:
    def score_one(req: MetricsRequest) -> Mapping[str, float] | MetricsResponse:
        if req.sequence is None:
            return MetricsResponse(req.request_id, ProviderStatus.UNSUPPORTED, error="missing sequence")
        return {"length": float(len(req.sequence)), "gly_count": float(req.sequence.count("G"))}

    provider = CallableMetricsProvider.per_request("seq_stats", score_one)
    ok, unsup = provider.evaluate([MetricsRequest("a", sequence="MGAG"), MetricsRequest("b")])

    assert ok.status is ProviderStatus.OK and dict(ok.metrics) == {"length": 4.0, "gly_count": 2.0}
    assert unsup.status is ProviderStatus.UNSUPPORTED and unsup.error == "missing sequence"

    bad = CallableMetricsProvider.per_request("bad", lambda req: 1.0)  # type: ignore[arg-type, return-value]
    with pytest.raises(TypeError, match="Mapping or MetricsResponse"):
        bad.evaluate([MetricsRequest("a")])


def test_composite_metrics_provider_merges_metrics_statuses_resources_and_lifecycle() -> None:
    first = _LifecycleMetricsProvider("first")
    second = CallableMetricsProvider.per_request(
        "second",
        lambda req: (
            MetricsResponse(req.request_id, ProviderStatus.UNSUPPORTED, error="not multi-chain")
            if req.request_id == "r1"
            else MetricsResponse(
                req.request_id,
                ProviderStatus.OK,
                metrics={"energy": -12.5},
                artifacts={"log": f"/tmp/{req.request_id}.log"},
            )
        ),
        cost=CostModel(relative_cost=1.5, batched=True),
        resources=ResourceProfile(num_gpus=1.0, num_cpus=4.0, memory_gb=2.0, external_process=True),
    )

    suite = CompositeMetricsProvider("suite", [first, second], prefix_by_name=True)
    assert suite.cost == CostModel(relative_cost=2.0, batched=True)
    assert suite.resources == ResourceProfile(num_gpus=1.0, num_cpus=4.0, memory_gb=2.0, external_process=True)

    reqs = [
        MetricsRequest("r0", structure=torch.tensor([3.0, 4.0])),
        MetricsRequest("r1", structure=torch.tensor([0.0, 2.0])),
    ]
    with suite:
        assert first.setup_calls == 1 and first.teardown_calls == 0
        r0, r1 = suite.evaluate(reqs)
    assert first.teardown_calls == 1
    assert first.batch_sizes == [2]

    assert r0.status is ProviderStatus.OK
    assert r0.metrics == {"first.neg_norm": -5.0, "second.energy": -12.5}
    assert r0.artifacts == {"second.log": "/tmp/r0.log"}
    # r1 still succeeds because first returned OK even though second marked it UNSUPPORTED.
    assert r1.status is ProviderStatus.OK
    assert r1.metrics == {"first.neg_norm": -2.0}

    # When every child returns non-OK, the most severe status wins (FAILED > TIMEOUT > UNSUPPORTED > SKIPPED).
    all_bad = CompositeMetricsProvider(
        "all_bad",
        [
            CallableMetricsProvider.per_request(
                "skip", lambda req: MetricsResponse(req.request_id, ProviderStatus.SKIPPED, error="policy")
            ),
            CallableMetricsProvider.per_request(
                "timeout", lambda req: MetricsResponse(req.request_id, ProviderStatus.TIMEOUT, error="5s")
            ),
            CallableMetricsProvider.per_request(
                "fail", lambda req: MetricsResponse(req.request_id, ProviderStatus.FAILED, error="boom")
            ),
        ],
    )
    [resp] = all_bad.evaluate([MetricsRequest("x")])
    assert resp.status is ProviderStatus.FAILED
    assert "fail: boom" in (resp.error or "") and "timeout: 5s" in (resp.error or "")

    # Partial setup failure rolls back already-started children.
    ok_child = _LifecycleMetricsProvider("ok_child")
    bad_child = _LifecycleMetricsProvider("bad_child", fail_setup=True)
    failing_suite = CompositeMetricsProvider("failing", [ok_child, bad_child])
    with pytest.raises(RuntimeError, match="setup failed"):
        failing_suite.setup()
    assert ok_child.setup_calls == 1 and ok_child.teardown_calls == 1

    # Duplicate names rejected when prefix_by_name=True.
    with pytest.raises(ValueError, match="duplicate child"):
        CompositeMetricsProvider(
            "dup", [_LifecycleMetricsProvider("same"), _LifecycleMetricsProvider("same")], prefix_by_name=True
        )


def test_composite_teardown_closes_every_child_in_reverse_order_and_surfaces_errors() -> None:
    first = _LifecycleMetricsProvider("first")
    second = _LifecycleMetricsProvider("second", fail_teardown=True)
    suite = CompositeMetricsProvider("suite", [first, second])

    suite.teardown()  # never set up: nothing to close
    assert first.teardown_calls == 0 and second.teardown_calls == 0

    suite.setup()
    with pytest.raises(RuntimeError, match="teardown failed"):
        suite.teardown()
    # `second` closes first and fails, yet `first` is still torn down.
    assert first.teardown_calls == 1 and second.teardown_calls == 1

    suite.teardown()  # already torn down: a second call closes nothing
    assert first.teardown_calls == 1 and second.teardown_calls == 1


def test_resolve_provider_returns_instances_calls_factories_and_checks_the_kind() -> None:
    provider = _LifecycleMetricsProvider("p")
    assert resolve_provider(MetricsProvider, provider) is provider
    assert resolve_provider(MetricsProvider, lambda: provider) is provider
    assert resolve_provider(MetricsProvider, lambda scale: _LifecycleMetricsProvider(f"x{scale}"), scale=2).name == "x2"

    with pytest.raises(TypeError, match="expected a OracleProvider, got _LifecycleMetricsProvider"):
        resolve_provider(OracleProvider, provider)
    with pytest.raises(TypeError, match="expected a MetricsProvider, got str"):
        resolve_provider(MetricsProvider, lambda: "not_a_provider")  # type: ignore[arg-type, return-value]


def test_metrics_provider_registry_supports_builtins_classes_and_factories(isolated_registry: None) -> None:
    assert "design" in metrics_providers()
    builtin = get_metrics_provider("design")
    assert isinstance(builtin, MetricsProvider) and builtin.name == "design"

    class _ClassAttrProvider(MetricsProvider):
        name = "test_class_attr_provider"

        def __init__(self, scale: float = 1.0) -> None:
            self.scale = scale

        def run(self, requests: Sequence[MetricsRequest]) -> Sequence[MetricsResponse]:
            return [MetricsResponse(r.request_id, ProviderStatus.OK, {"val": self.scale}) for r in requests]

    assert register_metrics_provider("test_class_attr_provider", _ClassAttrProvider) is _ClassAttrProvider
    # Idempotent re-registration succeeds; conflicting registration raises.
    assert register_metrics_provider("test_class_attr_provider", _ClassAttrProvider) is _ClassAttrProvider
    with pytest.raises(ValueError, match="already registered"):
        register_metrics_provider("test_class_attr_provider", lambda: _LifecycleMetricsProvider("other"))

    inst = get_metrics_provider("test_class_attr_provider", scale=3.5)
    assert isinstance(inst, _ClassAttrProvider) and inst.scale == 3.5
    assert "test_class_attr_provider" in metrics_providers()

    @register_metrics_provider("test_decorator_provider")
    def _make_provider(bias: float = 0.0) -> MetricsProvider:
        return CallableMetricsProvider.per_request("test_decorator_provider", lambda req: {"bias": bias})

    built = get_metrics_provider("test_decorator_provider", bias=2.0)
    [resp] = built.evaluate([MetricsRequest("r0")])
    assert resp.metrics == {"bias": 2.0}

    with pytest.raises(ValueError, match="unknown metrics provider"):
        get_metrics_provider("definitely_not_registered")
    with pytest.raises(ValueError, match="non-empty"):
        register_metrics_provider("", _ClassAttrProvider)
    with pytest.raises(TypeError, match="callable"):
        register_metrics_provider("not_callable", "nope")  # type: ignore[call-overload]


def test_is_external_provider_reads_declared_resources_without_building(isolated_registry: None) -> None:
    class _External(MetricsProvider):
        name = "external"
        resources = ResourceProfile(external_process=True)

        def __init__(self) -> None:
            raise AssertionError("is_external_provider must not build the provider")

        def run(self, requests: Sequence[MetricsRequest]) -> Sequence[MetricsResponse]:
            raise NotImplementedError

    register_metrics_provider("test_external", _External)
    assert is_external_provider("test_external")
    assert is_external_provider(_External)
    assert is_external_provider(_LifecycleMetricsProvider("instance", external=True))

    assert not is_external_provider("design")
    assert not is_external_provider(_LifecycleMetricsProvider("instance"))
    # A bare factory function declares nothing, so it reads as in-process.
    assert not is_external_provider(lambda: _LifecycleMetricsProvider("factory", external=True))


def test_default_metrics_request_handles_design_folding_and_generic_payloads() -> None:
    ca = np.zeros((4, 3), dtype=np.float32)
    payload = {"structure": "STRUCT", "input_structure": "REF", "sequence": "ACDE", "coords_ca": ca, "extra": 7}
    design_req = default_metrics_request(
        Candidate("c0", payload=payload, metrics={"confidence": 0.7}, task_id="t0", conditioning={"target": "B"})
    )
    assert design_req.request_id == "t0_c0"
    assert design_req.metrics == {"confidence": 0.7}, "a provider can rank its batch by what the candidate already has"
    assert design_req.structure == "STRUCT"
    assert design_req.reference == "REF"
    assert design_req.sequence == "ACDE"
    assert design_req.coords_ca is ca
    assert design_req.conditioning == {"target": "B"}
    # Metadata hands a provider the whole payload, as a copy it cannot use to edit the candidate.
    assert design_req.metadata == payload
    assert design_req.metadata is not payload

    folding_out = FoldingOutput(
        atom_positions=np.zeros((2, 37, 3), dtype=np.float32),
        residue_types=np.zeros(2, dtype=np.int64),
        atom_mask=np.ones((2, 37), dtype=np.float32),
        residue_indices=np.arange(1, 3, dtype=np.int64),
    )
    fold_req = default_metrics_request(Candidate("f0", payload=folding_out))
    assert fold_req.request_id == "f0"  # no task id: the candidate id alone
    assert fold_req.structure is folding_out

    raw_req = default_metrics_request(Candidate("raw0", payload=torch.tensor([1.0, 2.0]), metrics={"score": 1.0}))
    assert torch.is_tensor(raw_req.structure) and raw_req.metrics == {"score": 1.0}


def test_metrics_scorer_batches_filters_skips_resolution_errors_and_refines() -> None:
    batches_seen: list[list[str]] = []

    def batch_eval(requests: Sequence[MetricsRequest]) -> list[MetricsResponse]:
        batches_seen.append([r.request_id for r in requests])
        out: list[MetricsResponse] = []
        for req in requests:
            if req.request_id == "fail":
                out.append(MetricsResponse(req.request_id, ProviderStatus.FAILED, {"energy": 1.0}, error="bad"))
            else:
                out.append(
                    MetricsResponse(
                        req.request_id,
                        ProviderStatus.OK,
                        metrics={"energy": -4.25, "nan": float("nan"), "flag": True},  # type: ignore[dict-item]
                        output=f"RELAXED_{req.request_id}",
                    )
                )
        return out

    def to_req(candidate: Candidate) -> MetricsRequest:
        if candidate.candidate_id == "unresolvable":
            raise OracleResolutionError("unsupported entity")
        return MetricsRequest(candidate.candidate_id, structure=candidate.payload)

    provider = CallableMetricsProvider("phys", batch_eval)
    scorer = MetricsScorer(
        "energy",
        provider,
        to_req,
        refine=True,
        score_response=lambda c, resp: {"bonus": 1.0 if resp.metrics.get("energy", 0.0) < 0 else 0.0},
    )
    candidates = [
        Candidate("ok_struct", payload={"structure": "RAW", "sequence": "AAA"}),
        Candidate("unresolvable", payload={"structure": "BAD"}),
        Candidate("fail", payload={"structure": "ERR"}),
    ]
    result = scorer.score(candidates)

    assert batches_seen == [["ok_struct", "fail"]]
    assert result.metrics == [{"energy.energy": -4.25, "energy.bonus": 1.0}, {}, {}]
    assert result.candidates is not None
    # Non-mapping output updates payload["structure"] while keeping sibling keys ("sequence").
    assert result.candidates[0].payload == {"structure": "RELAXED_ok_struct", "sequence": "AAA"}
    assert result.candidates[0].provenance["energy.metrics"] == "phys"
    assert result.candidates[1] == candidates[1]
    assert result.candidates[2] == candidates[2]

    with pytest.raises(TypeError, match="MetricsProvider"):
        MetricsScorer("m", lambda reqs: [])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must not be empty"):
        MetricsScorer("", provider)


def test_metrics_scorer_drives_best_of_n_beam_search_and_cascade_refinement() -> None:
    provider = _LifecycleMetricsProvider("energy")
    scorer = MetricsScorer("energy", provider)

    # BestOfN batches all N candidates into one provider.evaluate call.
    [best] = BestOfN(n=4, metric="energy.neg_norm").run(
        [Task("t0", {"members": 1})],
        ToyEuclideanEngine(),
        {"energy": scorer},
        RngPlan.keyed(seed=3),
    )
    assert provider.batch_sizes == [4]
    assert best.candidates[0].metrics["energy.neg_norm"] == pytest.approx(best.candidates[0].metrics["score"])

    # In-process MetricsProvider is allowed on lookahead=False clean-prediction beam checkpoints.
    provider.batch_sizes.clear()
    [beam] = BeamSearch(
        checkpoints={
            2: BeamCheckpoint(
                scorer_names=("energy",),
                rewards={"energy.neg_norm": RewardTerm(weight=1.0)},
                lookahead=False,
            ),
            4: BeamCheckpoint(
                scorer_names=("energy",),
                rewards={"energy.neg_norm": RewardTerm(weight=1.0)},
            ),
        },
        beam_width=1,
        n_branch=2,
    ).run([Task("t0", {"members": 1})], ToyEuclideanEngine(num_steps=4), {"energy": scorer}, RngPlan.keyed(seed=1))
    assert provider.batch_sizes == [2, 2]
    assert "energy.neg_norm" in beam.candidates[0].metrics

    # External MetricsProvider (external_process=True) is rejected on lookahead=False checkpoints.
    external_scorer = MetricsScorer("ext", _LifecycleMetricsProvider("ext", external=True))
    with pytest.raises(ValueError, match="external/oracle scorers"):
        BeamSearch(
            checkpoints={2: BeamCheckpoint(scorer_names=("ext",), lookahead=False, rewards={})},
            beam_width=1,
            n_branch=1,
        ).run([Task("t0", {"members": 1})], ToyEuclideanEngine(num_steps=4), {"ext": external_scorer}, RngPlan.keyed(0))

    # Cascade threads a refined payload from a refining MetricsScorer into a downstream Rescore step.
    relax = MetricsScorer(
        "relax",
        CallableMetricsProvider.per_request(
            "relax",
            lambda req: MetricsResponse(
                req.request_id, ProviderStatus.OK, {"relaxed": 1.0}, output=req.structure * 0.5
            ),
        ),
        refine=True,
    )
    measure = MetricsScorer("after", _LifecycleMetricsProvider("after"))
    [cascaded] = Cascade(
        [
            CascadeStep("sample", SinglePass(), scorer_names=("relax",)),
            CascadeStep("score", Rescore(), scorer_names=("after",)),
        ]
    ).run(
        [Task("t0", {"members": 1})],
        ToyEuclideanEngine(),
        {"relax": relax, "after": measure},
        RngPlan.keyed(seed=2),
    )
    kept = cascaded.candidates[0]
    assert kept.metrics["relax.relaxed"] == 1.0
    assert kept.metrics["after.neg_norm"] == pytest.approx(-float(torch.linalg.vector_norm(kept.payload)))


def test_metrics_scorer_spec_roundtrips_through_json_and_validates_its_provider() -> None:
    # A registered name keeps the whole configuration serializable.
    config = WorkflowConfig(
        adapter="design",
        engine={"family": "design", "model_source": "rfproteina"},
        program=BeamSearchSpec(
            checkpoints={
                20: BeamCheckpointSpec(
                    scorer_names=("design",),
                    use_clean_prediction=True,
                    rewards={"design.helix_fraction": RewardTerm(weight=1.0)},
                ),
            },
            beam_width=1,
            n_branch=2,
        ),
        scorers={"design": MetricsScorerSpec(provider="design")},
        execution=ExecutionSpec(backend="inline"),
    )
    assert WorkflowConfig.model_validate_json(config.model_dump_json()) == config

    with pytest.raises(ValueError, match="unknown metrics provider 'no_such_provider'"):
        WorkflowConfig(
            adapter="design",
            engine={"family": "design", "model_source": "rfproteina"},
            scorers={"x": MetricsScorerSpec(provider="no_such_provider")},
        )
    with pytest.raises(ValueError, match="provider_kwargs"):
        MetricsScorerSpec(provider=_LifecycleMetricsProvider("p"), provider_kwargs={"x": 1})


def test_metrics_scorer_spec_rejects_external_providers_on_lookahead_free_checkpoints(
    isolated_registry: None,
) -> None:
    class _RegisteredExternal(MetricsProvider):
        name = "test_registered_external"
        resources = ResourceProfile(external_process=True)

        def run(self, requests: Sequence[MetricsRequest]) -> Sequence[MetricsResponse]:
            return [MetricsResponse(r.request_id, ProviderStatus.OK) for r in requests]

    register_metrics_provider("test_registered_external", _RegisteredExternal)
    external_instance = _LifecycleMetricsProvider("ext", external=True)

    # The declared resources decide, whether the spec names a provider, holds an instance, or holds a class.
    for provider in ("test_registered_external", external_instance, _RegisteredExternal):
        with pytest.raises(ValueError, match="external/oracle scorers"):
            _lookahead_free_config({"ext": MetricsScorerSpec(provider=provider)}, "ext")

    # Resources on the spec override the provider's declaration, in either direction.
    _lookahead_free_config({"ext": MetricsScorerSpec(provider=external_instance, resources=ResourceProfile())}, "ext")
    with pytest.raises(ValueError, match="external/oracle scorers"):
        _lookahead_free_config(
            {
                "local": MetricsScorerSpec(
                    provider=_LifecycleMetricsProvider("local"), resources=ResourceProfile(external_process=True)
                )
            },
            "local",
        )


def test_metrics_scorer_spec_tears_the_provider_down_when_scorer_construction_fails() -> None:
    provider = _LifecycleMetricsProvider("rollback")
    with pytest.raises(ValueError, match="must not be empty"):
        MetricsScorerSpec(provider=provider).build_managed("")
    assert provider.setup_calls == 1 and provider.teardown_calls == 1

    with pytest.raises(TypeError, match="expected a MetricsProvider, got str"):
        MetricsScorerSpec(provider=lambda: "not_a_provider").build_managed("bad")  # type: ignore[arg-type, return-value]


@pytest.mark.parametrize("backend", ["inline", "pipelined"])
def test_metrics_scorer_spec_sets_the_provider_up_and_down_with_the_workflow(backend: str) -> None:
    from bionemo_ir.data.schemas.design import DesignRequest
    from tests.experimental.design.test_design_adapter import _ReplayModel

    live_provider = _LifecycleMetricsProvider("live")
    model = _ReplayModel("unconditional")
    config = WorkflowConfig(
        adapter="design",
        engine={
            "family": "design",
            "model_source": "synthetic-design",
            "device": "cpu",
            "engine_kwargs": {"model": model, "featurizer": model.featurize},
        },
        program=SinglePassSpec(),
        scorers={
            "custom": MetricsScorerSpec(
                provider=live_provider,
                to_request=lambda c: MetricsRequest(c.request_id, structure=torch.tensor([3.0, 4.0])),
            )
        },
        execution=ExecutionSpec(backend=backend, should_continue_on_error=True),
    )

    with build_workflow(config) as wf:
        [res] = wf.run([DesignRequest(input_id="d0", length=100)], random_seeds=[11])
        assert live_provider.setup_calls == 1 and live_provider.teardown_calls == 0
    assert live_provider.teardown_calls == 1
    assert res.candidates[0].metrics["custom.neg_norm"] == pytest.approx(-5.0)
    # The adapter's built-in design metrics stay present alongside the custom provider's.
    assert res.candidates[0].metrics["ca_count"] == 100.0
