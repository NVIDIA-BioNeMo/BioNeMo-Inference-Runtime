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

"""Scorers: head metrics, score engines, metrics providers, and structure oracles."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from numbers import Real
from typing import Any, ClassVar

import numpy as np

from bionemo_ir.data.columns import RANDOM_SEED_COLUMN
from bionemo_ir.data.resolvers import OracleResolutionError
from bionemo_ir.data.schemas import (
    MetricsRequest,
    MetricsResponse,
    OracleRequest,
    OracleResponse,
    ProviderRequest,
    ProviderResponse,
    ProviderStatus,
)
from bionemo_ir.experimental.workflows.candidates import Candidate
from bionemo_ir.experimental.workflows.contracts import (
    CostModel,
    InitMode,
    ResourceProfile,
    RngContext,
    ScoreResult,
    Segment,
    Task,
)
from bionemo_ir.experimental.workflows.engines import ScoreEngine
from bionemo_ir.experimental.workflows.providers import BatchProvider, MetricsProvider, OracleProvider
from bionemo_ir.experimental.workflows.rng import NULL_CONTEXT, RngPlan


class HeadScorer:
    """Re-expose a metric an engine head already produced under a new name.

    Args:
        source: Metric to read from each candidate.
        name: Scorer name, and the metric name it writes.
        cost: Optional cost hint.
        resources: Optional resource hint.
    """

    def __init__(
        self,
        source: str,
        name: str | None = None,
        *,
        cost: CostModel | None = None,
        resources: ResourceProfile | None = None,
    ) -> None:
        self.source = source
        self.name = source if name is None else name
        if not self.name:
            raise ValueError("scorer name must not be empty")
        self.cost = cost or CostModel(relative_cost=0.0, batched=True)
        self.resources = resources or ResourceProfile(num_gpus=0.0, num_cpus=1.0)

    def score(self, candidates: Sequence[Candidate]) -> ScoreResult:
        """Return ``{name: value}`` per candidate; a missing metric scores ``-inf``."""
        return ScoreResult(metrics=[{self.name: float(c.metrics.get(self.source, float("-inf")))} for c in candidates])


def _payload(candidate: Candidate) -> Any:
    return candidate.payload


class EngineScorer:
    """Score candidates by evaluating each one with a :class:`ScoreEngine`.

    Each candidate becomes the engine's input through ``to_batch``. The engine runs its whole plan under a
    context keyed on the candidate's ``seed`` provenance (the program stage records it) and the scorer's name, so a
    model that draws while it evaluates gives the same metrics for the same candidate; a candidate without a seed
    runs under :data:`NULL_CONTEXT`, which leaves the process randomness alone. The metrics of the readout come
    back as ``{name}.{metric}``.

    Args:
        name: Scorer name and metric prefix.
        engine: The score engine that evaluates.
        to_batch: Builds the engine input for a candidate; its payload by default.
        refine: Replace each candidate's payload when the engine readout returns one.
        cost: Optional cost hint.
        resources: Optional resource hint.

    Raises:
        TypeError: ``engine`` is not a :class:`ScoreEngine`.
        ValueError: ``name`` is empty.
    """

    def __init__(
        self,
        name: str,
        engine: ScoreEngine,
        to_batch: Callable[[Candidate], Mapping[str, Any]] = _payload,
        *,
        refine: bool = False,
        cost: CostModel | None = None,
        resources: ResourceProfile | None = None,
    ) -> None:
        if not name:
            raise ValueError("scorer name must not be empty")
        if not isinstance(engine, ScoreEngine):
            raise TypeError(f"EngineScorer needs a ScoreEngine, got {type(engine).__name__}")
        self.name = name
        self.engine = engine
        self.to_batch = to_batch
        self.refine = refine
        self.cost = cost or CostModel(relative_cost=1.0, batched=False)
        self.resources = resources or ResourceProfile()

    def _context(self, candidate: Candidate) -> RngContext:
        if candidate.seed is None:
            return NULL_CONTEXT
        return RngPlan.keyed(candidate.seed, self.engine.device or "cpu").context(
            "score", self.name, candidate.request_id
        )

    def score(self, candidates: Sequence[Candidate]) -> ScoreResult:
        """Return ``{name}.{metric}`` (and refined candidates if enabled) aligned with ``candidates``."""
        results: list[dict[str, float]] = []
        refined: list[Candidate] = []
        for index, candidate in enumerate(candidates):
            batch = self.to_batch(candidate)
            if candidate.seed is not None and isinstance(batch, Mapping) and batch.get(RANDOM_SEED_COLUMN) is None:
                batch = {
                    **batch,
                    RANDOM_SEED_COLUMN: candidate.seed,
                }  # a featurizer draws from the candidate's seed too
            task = Task(task_id=candidate.task_id or str(index), batch=batch, conditioning=candidate.conditioning)
            prepared = self.engine.prepare(task.batch)
            ctx = self._context(candidate)
            state = self.engine.init_state(prepared, InitMode("noise"), ctx)
            state = self.engine.advance(prepared, state, Segment(0, self.engine.plan(task).num_steps), ctx)
            metrics: dict[str, float] = {}
            readout = self.engine.readout(prepared, state)
            for scored in readout:
                metrics.update(scored.metrics)
            results.append({f"{self.name}.{key}": float(value) for key, value in metrics.items()})
            if self.refine:
                if readout and readout[0].payload is not None:
                    refined.append(
                        replace(
                            candidate,
                            payload=readout[0].payload,
                            provenance={**candidate.provenance, **readout[0].provenance},
                        )
                    )
                else:
                    refined.append(candidate)
        return ScoreResult(metrics=results, candidates=refined if self.refine else None)


def default_metrics_request(candidate: Candidate) -> MetricsRequest:
    """Build a :class:`MetricsRequest` from ``candidate``'s payload and conditioning.

    A mapping payload supplies ``structure`` (or the payload itself when it holds ``atom_positions``),
    ``reference`` (``input_structure``, else ``reference``), a string ``sequence`` and an array
    ``coords_ca``; ``metadata`` carries the whole payload for providers that read other fields. Any
    other payload is the structure. ``metrics`` carries the candidate's metrics so far.
    """
    payload = candidate.payload
    conditioning = dict(candidate.conditioning)
    metrics = dict(candidate.metrics)
    if not isinstance(payload, Mapping):
        return MetricsRequest(candidate.request_id, structure=payload, conditioning=conditioning, metrics=metrics)
    if "structure" in payload:
        structure = payload["structure"]
    else:
        structure = payload if "atom_positions" in payload else None
    reference = payload.get("input_structure")
    if reference is None:
        reference = payload.get("reference")
    sequence = payload.get("sequence")
    coords_ca = payload.get("coords_ca")
    return MetricsRequest(
        candidate.request_id,
        structure=structure,
        reference=reference,
        sequence=sequence if isinstance(sequence, str) else None,
        coords_ca=coords_ca if isinstance(coords_ca, np.ndarray) else None,
        conditioning=conditioning,
        metrics=metrics,
        metadata=dict(payload),
    )


def _finite_scalars(values: Mapping[str, float], prefix: str) -> dict[str, float]:
    """Return ``{prefix + key: float(value)}`` for the finite real numbers in ``values``; ``bool`` is not one."""
    return {
        f"{prefix}{key}": float(value)
        for key, value in values.items()
        # Plain floats, the usual case, skip the slower ``Real`` ABC check.
        if (type(value) is float or (isinstance(value, Real) and not isinstance(value, bool))) and math.isfinite(value)
    }


class ProviderScorer[ReqT: ProviderRequest, RespT: ProviderResponse]:
    """Score candidates in one batch with a :class:`BatchProvider`.

    Shared implementation of :class:`OracleScorer` and :class:`MetricsScorer`. Builds one request per
    candidate (skipping any candidate whose ``to_request`` raises
    :class:`~bionemo_ir.data.resolvers.OracleResolutionError`), calls ``provider.evaluate`` once for the
    batch, prefixes the finite numeric metrics of ``OK`` responses with ``{name}.``, applies the
    optional ``score_response``, and updates candidate payloads when ``refine=True``.

    The scorer neither sets up nor tears down ``provider``: hold it open around the run, as in
    ``with provider:``.

    Args:
        name: Scorer name and metric prefix.
        provider: The provider that evaluates; each subclass accepts only its own provider type.
        to_request: Builds the request for a candidate.
        refine: Update each ``OK`` candidate's payload from its response.
        score_response: Optional callback computing extra metrics from ``(candidate, response)``.
        cost: Cost hint; the provider's when omitted.
        resources: Resource hint; the provider's when omitted.

    Raises:
        TypeError: ``provider`` is not an instance of the scorer's provider type.
        ValueError: ``name`` is empty.
    """

    _provider_type: ClassVar[type[BatchProvider]] = BatchProvider
    _provenance_suffix: ClassVar[str] = "provider"

    def __init__(
        self,
        name: str,
        provider: BatchProvider[ReqT, RespT],
        to_request: Callable[[Candidate], ReqT],
        *,
        refine: bool = False,
        score_response: Callable[[Candidate, RespT], Mapping[str, float]] | None = None,
        cost: CostModel | None = None,
        resources: ResourceProfile | None = None,
    ) -> None:
        if not name:
            raise ValueError("scorer name must not be empty")
        if not isinstance(provider, self._provider_type):
            raise TypeError(
                f"{type(self).__name__} needs a {self._provider_type.__name__}, got {type(provider).__name__}"
            )
        self.name = name
        self.provider = provider
        self.to_request = to_request
        self.refine = refine
        self.score_response = score_response
        self.cost = cost if cost is not None else provider.cost
        self.resources = resources if resources is not None else provider.resources

    def _refined_payload(self, candidate: Candidate, response: RespT) -> object | None:
        del candidate
        return response.output

    def score(self, candidates: Sequence[Candidate]) -> ScoreResult:
        """Return ``{name}.{metric}`` (and refined candidates if enabled) aligned with ``candidates``.

        A candidate the provider did not score gets no metrics, and its provenance records ``{name}.status`` and, when
        the provider said why, ``{name}.error``, so a failure is visible on the candidate instead of silent.
        """
        requests: dict[int, ReqT] = {}
        unresolved: dict[int, str] = {}
        for index, candidate in enumerate(candidates):
            try:
                requests[index] = self.to_request(candidate)
            except OracleResolutionError as error:
                unresolved[index] = str(error)
        responses = dict(zip(requests, self.provider.evaluate(list(requests.values())), strict=True))
        metrics = [self._metrics(candidates[index], responses.get(index)) for index in range(len(candidates))]
        failures = [
            self._failure(ProviderStatus.UNSUPPORTED, unresolved[index])
            if index in unresolved
            else self._failure(responses[index].status, responses[index].error)
            for index in range(len(candidates))
        ]
        provenance = failures if any(failures) else None
        if not self.refine:
            return ScoreResult(metrics=metrics, provenance=provenance)
        refined: list[Candidate] = []
        for index, candidate in enumerate(candidates):
            response = responses.get(index)
            if response is not None and response.status is ProviderStatus.OK:
                payload = self._refined_payload(candidate, response)
                if payload is not None:
                    refined.append(
                        replace(
                            candidate,
                            payload=payload,
                            provenance={
                                **candidate.provenance,
                                f"{self.name}.{self._provenance_suffix}": self.provider.name,
                            },
                        )
                    )
                    continue
            refined.append(candidate)
        return ScoreResult(metrics=metrics, candidates=refined, provenance=provenance)

    def _failure(self, status: ProviderStatus, error: str | None) -> dict[str, str]:
        """Return what a candidate records when it went unscored: ``{name}.status`` and, if known, ``{name}.error``."""
        if status is ProviderStatus.OK:
            return {}
        failure = {f"{self.name}.status": status.value}
        if error:
            failure[f"{self.name}.error"] = error
        return failure

    def _metrics(self, candidate: Candidate, response: RespT | None) -> dict[str, float]:
        if response is None or response.status is not ProviderStatus.OK:
            return {}
        prefix = f"{self.name}."
        out = _finite_scalars(response.metrics, prefix)
        if self.score_response is not None:
            out.update(_finite_scalars(self.score_response(candidate, response), prefix))
        return out


class OracleScorer(ProviderScorer[OracleRequest, OracleResponse]):
    """Score candidates with an :class:`OracleProvider`, one request per candidate.

    The provider gets one batch per call and checks it, so the requests need distinct ids, such as
    ``candidate.candidate_id``, or the task and candidate ids together when scoring across tasks.
    An ``OK`` response scores with its finite numeric metrics, reported as ``{name}.{metric}``. A
    candidate gets no metrics, so selectors rank it last, when its response has any other status
    or when ``to_request`` raises :class:`~bionemo_ir.data.resolvers.OracleResolutionError`
    because a resolver cannot represent it; that candidate never reaches the provider. When
    ``refine=True``, an ``OK`` response carrying ``folding_output`` or ``output`` also updates
    that candidate's payload for downstream stages. The scorer neither sets up nor tears down the
    provider: hold it open around the run, as in ``with provider:``.

    Args:
        name: Scorer name and metric prefix.
        provider: The oracle provider that evaluates.
        to_request: Builds the oracle request for a candidate.
        refine: Replace each ``OK`` candidate's payload with the oracle's ``folding_output`` or
            ``output`` when present.
        score_response: Optional callback computing extra metrics from ``(candidate, OracleResponse)``.
        cost: Optional cost hint.
        resources: Optional resource hint.

    Raises:
        TypeError: ``provider`` is not an :class:`OracleProvider`.
        ValueError: ``name`` is empty.
    """

    _provider_type = OracleProvider
    _provenance_suffix = "oracle"

    def _refined_payload(self, candidate: Candidate, response: OracleResponse) -> object | None:
        del candidate
        return response.folding_output if response.folding_output is not None else response.output


class MetricsScorer(ProviderScorer[MetricsRequest, MetricsResponse]):
    """Score candidates in one batch with a :class:`MetricsProvider`.

    Defaults ``to_request`` to :func:`default_metrics_request`, which extracts ``structure``,
    ``reference`` (from ``input_structure`` or ``reference``), ``sequence``, ``coords_ca``, and
    ``conditioning`` from each candidate. When ``refine=True`` and an ``OK`` response carries
    ``output``, a mapping output replaces ``candidate.payload`` while a non-mapping structure
    output updates ``candidate.payload["structure"]`` when the candidate payload is a mapping
    holding ``"structure"``.

    Args:
        name: Scorer name and metric prefix.
        provider: The metrics provider that evaluates.
        to_request: Builds the metrics request for a candidate; :func:`default_metrics_request` by
            default.
        refine: Update candidate payloads when an ``OK`` response includes ``output``.
        score_response: Optional callback computing extra metrics from ``(candidate, MetricsResponse)``.
        cost: Optional cost hint (inherits ``provider.cost`` when omitted).
        resources: Optional resource hint (inherits ``provider.resources`` when omitted).

    Raises:
        TypeError: ``provider`` is not a :class:`MetricsProvider`.
        ValueError: ``name`` is empty.
    """

    _provider_type = MetricsProvider
    _provenance_suffix = "metrics"

    def __init__(
        self,
        name: str,
        provider: MetricsProvider,
        to_request: Callable[[Candidate], MetricsRequest] = default_metrics_request,
        *,
        refine: bool = False,
        score_response: Callable[[Candidate, MetricsResponse], Mapping[str, float]] | None = None,
        cost: CostModel | None = None,
        resources: ResourceProfile | None = None,
    ) -> None:
        super().__init__(
            name,
            provider,
            to_request,
            refine=refine,
            score_response=score_response,
            cost=cost,
            resources=resources,
        )

    def _refined_payload(self, candidate: Candidate, response: MetricsResponse) -> object | None:
        if response.output is None:
            return None
        if (
            not isinstance(response.output, Mapping)
            and isinstance(candidate.payload, Mapping)
            and "structure" in candidate.payload
        ):
            return {**candidate.payload, "structure": response.output}
        return response.output


__all__ = [
    "EngineScorer",
    "HeadScorer",
    "MetricsScorer",
    "OracleScorer",
    "ProviderScorer",
    "default_metrics_request",
]
