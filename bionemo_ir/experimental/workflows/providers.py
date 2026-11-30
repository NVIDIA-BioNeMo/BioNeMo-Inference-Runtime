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
"""Batch providers: the shared lifecycle and validation contract for oracle and metrics providers.

Both :class:`OracleProvider` and :class:`MetricsProvider` share :class:`BatchProvider`, which
owns ``setup`` / ``teardown``, the context-manager protocol, and :meth:`BatchProvider.evaluate`
(unique request/response ID checks, response type validation, and request-order restoration).

- :class:`OracleProvider` evaluates :class:`~bionemo_ir.data.schemas.OracleRequest` batches for
  external or workflow-backed structure oracles (such as ``WorkflowOracle``).
- :class:`MetricsProvider` evaluates :class:`~bionemo_ir.data.schemas.MetricsRequest` batches for
  built-in or user-defined structural, physical, energetic, or sequence metrics (including GPU
  batched scorers and optional structure-refining evaluators).

Providers run standalone (``with provider: provider.evaluate(requests)``) or inside workflow
programs through :class:`~bionemo_ir.experimental.workflows.scorers.OracleScorer` and
:class:`~bionemo_ir.experimental.workflows.scorers.MetricsScorer`.
"""

from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from types import TracebackType
from typing import ClassVar, Self, overload

from bionemo_ir.data.schemas import (
    MetricsRequest,
    MetricsResponse,
    OracleRequest,
    OracleResponse,
    ProviderRequest,
    ProviderResponse,
    ProviderStatus,
)
from bionemo_ir.experimental.workflows.contracts import CostModel, ResourceProfile

_STATUS_SEVERITY: dict[ProviderStatus, int] = {
    ProviderStatus.FAILED: 0,
    ProviderStatus.TIMEOUT: 1,
    ProviderStatus.UNSUPPORTED: 2,
    ProviderStatus.SKIPPED: 3,
}


class BatchProvider[ReqT: ProviderRequest, RespT: ProviderResponse](ABC):
    """Lifecycle and validated batch-evaluation contract shared by oracle and metrics providers.

    Subclasses implement :attr:`name` and :meth:`run`. Consumers call :meth:`evaluate`, which
    validates request and response IDs, checks response types, and restores request order. Every
    request must produce an explicit response, including failures and unsupported inputs.

    A scorer takes its ``cost`` and ``resources`` hints from the provider unless the caller passes
    its own. A provider that crosses a process or service boundary sets
    ``resources = ResourceProfile(external_process=True)``.
    """

    _response_type: ClassVar[type[ProviderResponse]] = ProviderResponse
    cost: CostModel = CostModel(relative_cost=1.0, batched=True)
    resources: ResourceProfile = ResourceProfile()

    @property
    @abstractmethod
    def name(self) -> str:
        """Return a stable provider name for diagnostics and cache keys."""

    def setup(self) -> None:
        """Allocate optional provider resources."""
        return None

    def teardown(self) -> None:
        """Release optional provider resources."""
        return None

    @abstractmethod
    def run(self, requests: Sequence[ReqT]) -> Sequence[RespT]:
        """Evaluate a batch of requests.

        Args:
            requests: Requests with unique ``request_id`` values.

        Returns:
            Exactly one response per request. Response order is unrestricted.
        """

    def evaluate(self, requests: Sequence[ReqT]) -> tuple[RespT, ...]:
        """Run and validate a request batch, returning responses in request order."""
        kind = self._response_type.__name__.removesuffix("Response").lower()
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"{kind} provider name must be a non-empty string")
        ordered_requests = tuple(requests)
        if not ordered_requests:
            return ()
        request_ids = [request.request_id for request in ordered_requests]
        if len(set(request_ids)) != len(request_ids):
            raise ValueError(f"{kind} request IDs must be unique within a batch")

        responses = tuple(self.run(ordered_requests))
        for response in responses:
            if not isinstance(response, self._response_type):
                raise TypeError(
                    f"{kind} provider must return {self._response_type.__name__}, got {type(response).__name__}"
                )
        response_ids = [response.request_id for response in responses]
        if len(set(response_ids)) != len(response_ids):
            raise ValueError(f"{kind} response IDs must be unique within a batch")
        missing = sorted(set(request_ids) - set(response_ids))
        unexpected = sorted(set(response_ids) - set(request_ids))
        if missing or unexpected:
            raise ValueError(f"{kind} responses do not match requests: missing={missing}, unexpected={unexpected}")

        by_id = {response.request_id: response for response in responses}
        return tuple(by_id[request_id] for request_id in request_ids)

    def __call__(self, requests: Sequence[ReqT]) -> tuple[RespT, ...]:
        """Alias :meth:`evaluate` for provider composition."""
        return self.evaluate(requests)

    def __enter__(self) -> Self:
        """Set up resources for a context-managed provider."""
        self.setup()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Tear down resources after a context-managed provider."""
        del exc_type, exc_value, traceback
        self.teardown()


def resolve_provider[ProviderT: BatchProvider](
    kind: type[ProviderT], source: ProviderT | Callable[..., ProviderT], /, **kwargs: object
) -> ProviderT:
    """Return ``source`` when it is a provider, else call it as a factory with ``kwargs``.

    Raises:
        TypeError: The provider or factory result is not a ``kind``.
    """
    provider = source if isinstance(source, BatchProvider) else source(**kwargs)
    if not isinstance(provider, kind):
        raise TypeError(f"expected a {kind.__name__}, got {type(provider).__name__}")
    return provider


# Oracle providers ---------------------------------------------------------------------------------


class OracleProvider(BatchProvider[OracleRequest, OracleResponse]):
    """Lifecycle and batch contract shared by structure-oracle providers."""

    _response_type = OracleResponse
    cost = CostModel(relative_cost=10.0, batched=True)
    resources = ResourceProfile(external_process=True)


OracleCallable = Callable[[Sequence[OracleRequest]], Sequence[OracleResponse]]


class CallableOracleProvider(OracleProvider):
    """Run a user batch callable behind the validated oracle-provider contract."""

    def __init__(
        self,
        name: str,
        function: OracleCallable,
        *,
        cost: CostModel | None = None,
        resources: ResourceProfile | None = None,
    ) -> None:
        if not name:
            raise ValueError("oracle provider name must not be empty")
        self._name = name
        self._function = function
        if cost is not None:
            self.cost = cost
        if resources is not None:
            self.resources = resources

    @property
    def name(self) -> str:
        """Return the configured provider name."""
        return self._name

    def run(self, requests: Sequence[OracleRequest]) -> Sequence[OracleResponse]:
        """Delegate a request batch to the user callable."""
        return self._function(requests)


# Metrics providers --------------------------------------------------------------------------------


class MetricsProvider(BatchProvider[MetricsRequest, MetricsResponse]):
    """Lifecycle and batch contract shared by built-in and custom metrics providers.

    A provider runs in-process by default, so it may score both rollout and ``lookahead=False``
    beam checkpoints. A provider backed by an external service or process declares
    ``resources = ResourceProfile(external_process=True)``.
    """

    _response_type = MetricsResponse
    cost = CostModel(relative_cost=0.1, batched=True)


MetricsCallable = Callable[[Sequence[MetricsRequest]], Sequence[MetricsResponse]]
MetricsItemCallable = Callable[[MetricsRequest], Mapping[str, float] | MetricsResponse]
MetricsProviderFactory = Callable[..., MetricsProvider]


class CallableMetricsProvider(MetricsProvider):
    """Run a user callable behind the validated metrics-provider contract.

    Accepts a batch callable ``Sequence[MetricsRequest] -> Sequence[MetricsResponse]`` directly,
    or use :meth:`per_request` to wrap a single-request metric function
    ``MetricsRequest -> Mapping[str, float] | MetricsResponse``.
    """

    def __init__(
        self,
        name: str,
        function: MetricsCallable,
        *,
        cost: CostModel | None = None,
        resources: ResourceProfile | None = None,
    ) -> None:
        if not name:
            raise ValueError("metrics provider name must not be empty")
        self._name = name
        self._function = function
        if cost is not None:
            self.cost = cost
        if resources is not None:
            self.resources = resources

    @classmethod
    def per_request(
        cls,
        name: str,
        function: MetricsItemCallable,
        *,
        cost: CostModel | None = None,
        resources: ResourceProfile | None = None,
    ) -> CallableMetricsProvider:
        """Wrap a per-request metric function as a validated :class:`MetricsProvider`."""

        def _batch(requests: Sequence[MetricsRequest]) -> list[MetricsResponse]:
            responses: list[MetricsResponse] = []
            for request in requests:
                result = function(request)
                if isinstance(result, MetricsResponse):
                    responses.append(result)
                elif isinstance(result, Mapping):
                    responses.append(MetricsResponse(request.request_id, ProviderStatus.OK, metrics=dict(result)))
                else:
                    raise TypeError(
                        "per_request metrics function must return Mapping or MetricsResponse, "
                        f"got {type(result).__name__}"
                    )
            return responses

        return cls(name, _batch, cost=cost, resources=resources)

    @property
    def name(self) -> str:
        """Return the configured provider name."""
        return self._name

    def run(self, requests: Sequence[MetricsRequest]) -> Sequence[MetricsResponse]:
        """Delegate a request batch to the user callable."""
        return self._function(requests)


class CompositeMetricsProvider(MetricsProvider):
    """Compose multiple :class:`MetricsProvider` instances under one lifecycle and batch call.

    Every child provider evaluates the same request batch. Metrics from each ``OK`` child
    response merge in provider order (later providers overwrite colliding keys unless
    ``prefix_by_name=True`` prefixes each child's keys with ``{child.name}.``). A request stays
    ``OK`` whenever at least one child returns ``OK``; if every child returns a non-``OK`` status,
    the most severe status (``FAILED > TIMEOUT > UNSUPPORTED > SKIPPED``) is returned.

    Args:
        name: Stable name for the composite provider.
        providers: Non-empty sequence of child :class:`MetricsProvider` instances.
        prefix_by_name: Prefix each child's metrics and artifacts with ``{child.name}.``.
        cost: Optional cost hint overriding the aggregated child cost.
        resources: Optional resource hint overriding the aggregated child resources.
    """

    def __init__(
        self,
        name: str,
        providers: Sequence[MetricsProvider],
        *,
        prefix_by_name: bool = False,
        cost: CostModel | None = None,
        resources: ResourceProfile | None = None,
    ) -> None:
        if not name:
            raise ValueError("metrics provider name must not be empty")
        children = tuple(providers)
        if not children:
            raise ValueError("CompositeMetricsProvider requires at least one provider")
        for child in children:
            if not isinstance(child, MetricsProvider):
                raise TypeError(f"CompositeMetricsProvider requires MetricsProvider items, got {type(child).__name__}")
        if prefix_by_name:
            names = [child.name for child in children]
            if len(set(names)) != len(names):
                raise ValueError(f"duplicate child metrics provider names with prefix_by_name=True: {names}")
        self._name = name
        self._providers = children
        self._prefix_by_name = prefix_by_name
        self._unwind: ExitStack | None = None
        self.cost = cost or CostModel(
            relative_cost=sum(child.cost.relative_cost for child in children),
            batched=all(child.cost.batched for child in children),
        )
        self.resources = resources or ResourceProfile(
            num_gpus=max(child.resources.num_gpus for child in children),
            num_cpus=max(child.resources.num_cpus for child in children),
            memory_gb=sum(child.resources.memory_gb for child in children),
            external_process=any(child.resources.external_process for child in children),
        )

    @property
    def name(self) -> str:
        """Return the composite provider name."""
        return self._name

    @property
    def providers(self) -> tuple[MetricsProvider, ...]:
        """Return the child providers in evaluation order."""
        return self._providers

    def setup(self) -> None:
        """Set up the child providers in order; a failing child tears down the ones already set up."""
        with ExitStack() as stack:
            for child in self._providers:
                stack.enter_context(child)
            self._unwind = stack.pop_all()

    def teardown(self) -> None:
        """Tear down the child providers in reverse order; a no-op unless :meth:`setup` succeeded."""
        unwind, self._unwind = self._unwind, None
        if unwind is not None:
            unwind.close()

    def run(self, requests: Sequence[MetricsRequest]) -> Sequence[MetricsResponse]:
        """Evaluate every child provider and merge per-request responses."""
        child_batches = [(child, child.evaluate(requests)) for child in self._providers]
        merged: list[MetricsResponse] = []
        for index, request in enumerate(requests):
            metrics: dict[str, float] = {}
            artifacts: dict[str, str] = {}
            output: object | None = None
            any_ok = False
            failures: list[tuple[ProviderStatus, str]] = []
            for child, responses in child_batches:
                response = responses[index]
                if response.status is ProviderStatus.OK:
                    any_ok = True
                    prefix = f"{child.name}." if self._prefix_by_name else ""
                    for key, value in response.metrics.items():
                        metrics[f"{prefix}{key}"] = value
                    for key, path in response.artifacts.items():
                        artifacts[f"{prefix}{key}"] = path
                    if response.output is not None:
                        output = response.output
                else:
                    detail = response.error or response.status.value
                    failures.append((response.status, f"{child.name}: {detail}"))

            if any_ok:
                merged.append(
                    MetricsResponse(
                        request.request_id,
                        ProviderStatus.OK,
                        metrics=metrics,
                        output=output,
                        artifacts=artifacts,
                    )
                )
            else:
                worst = min(failures, key=lambda item: _STATUS_SEVERITY[item[0]])[0]
                merged.append(
                    MetricsResponse(
                        request.request_id,
                        worst,
                        error="; ".join(detail for _, detail in failures),
                    )
                )
        return merged


# Metrics provider registry ------------------------------------------------------------------------

#: Built-in metrics providers imported on first lookup.
_BUILTIN_METRICS_PROVIDERS: dict[str, str] = {
    "design": "bionemo_ir.experimental.workflows.tasks.design.metrics:DesignMetricsProvider",
}
_METRICS_REGISTRY: dict[str, MetricsProviderFactory] = {}


@overload
def register_metrics_provider[FactoryT: MetricsProviderFactory](name: str, /) -> Callable[[FactoryT], FactoryT]: ...


@overload
def register_metrics_provider[FactoryT: MetricsProviderFactory](name: str, factory: FactoryT, /) -> FactoryT: ...


def register_metrics_provider(
    name: str, factory: MetricsProviderFactory | None = None, /
) -> MetricsProviderFactory | Callable[[MetricsProviderFactory], MetricsProviderFactory]:
    """Register a :class:`MetricsProvider` class or factory under ``name``, directly or as a decorator.

    ``register_metrics_provider("my_metrics", MyProvider)`` registers ``MyProvider``;
    ``@register_metrics_provider("my_metrics")`` registers the class or factory function it
    decorates and returns it unchanged. ``MetricsScorerSpec(provider="my_metrics")`` then builds
    the provider, so a JSON or YAML configuration can name it.

    Raises:
        ValueError: ``name`` is empty, or already names a different factory.
        TypeError: ``factory`` is not callable.
    """
    if not name:
        raise ValueError("metrics provider name must be a non-empty string")
    if factory is None:
        return lambda fn: register_metrics_provider(name, fn)
    if not callable(factory):
        raise TypeError(f"metrics provider factory must be callable, got {type(factory).__name__}")
    existing = _METRICS_REGISTRY.get(name)
    if existing is not None and existing is not factory:
        raise ValueError(f"metrics provider {name!r} is already registered by {existing!r}")
    _METRICS_REGISTRY[name] = factory
    return factory


def _resolve_metrics_provider_factory(name: str) -> MetricsProviderFactory:
    if name not in _METRICS_REGISTRY and name in _BUILTIN_METRICS_PROVIDERS:
        module_path, _, attr = _BUILTIN_METRICS_PROVIDERS[name].partition(":")
        register_metrics_provider(name, getattr(importlib.import_module(module_path), attr))
    factory = _METRICS_REGISTRY.get(name)
    if factory is None:
        raise ValueError(f"unknown metrics provider {name!r}; known: {metrics_providers()}")
    return factory


def get_metrics_provider(name: str, **kwargs: object) -> MetricsProvider:
    """Instantiate a registered :class:`MetricsProvider` by ``name``, loading built-ins lazily."""
    return resolve_provider(MetricsProvider, _resolve_metrics_provider_factory(name), **kwargs)


def metrics_providers() -> list[str]:
    """Return the sorted names of registered and built-in metrics providers."""
    return sorted({*_METRICS_REGISTRY, *_BUILTIN_METRICS_PROVIDERS})


def is_external_provider(source: str | MetricsProvider | MetricsProviderFactory) -> bool:
    """Return whether a provider, factory, or registered name declares ``external_process`` resources.

    Reads the declared ``resources`` without building the provider, so a factory function that sets
    them in ``__init__`` reads as in-process here; a beam search still checks the built scorer.
    """
    target = _resolve_metrics_provider_factory(source) if isinstance(source, str) else source
    resources = getattr(target, "resources", None)
    return isinstance(resources, ResourceProfile) and resources.external_process


__all__ = [
    "BatchProvider",
    "CallableMetricsProvider",
    "CallableOracleProvider",
    "CompositeMetricsProvider",
    "MetricsCallable",
    "MetricsItemCallable",
    "MetricsProvider",
    "MetricsProviderFactory",
    "OracleCallable",
    "OracleProvider",
    "get_metrics_provider",
    "is_external_provider",
    "metrics_providers",
    "register_metrics_provider",
    "resolve_provider",
]
