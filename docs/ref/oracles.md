---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
{}
---

# Custom structure oracles

BioIR exposes a dependency-light mechanism for calling a user-supplied
structure oracle. An oracle provider is independent of beam search: callers
can use the same provider for search rewards, best-of-N selection, post-hoc
scoring, benchmarks, or dataset curation.

The provider contract belongs to the experimental workflow package, so it may
change without a deprecation period. That package also ships
`WorkflowOracle`, a provider that refolds requests with a BioIR folding
workflow; refer to [Workflows](workflows.md#oracles). Custom providers own
their model, service, container, files, retries, and resource allocation. No
OSS oracle code is imported or modified.

## Architecture

The public mechanism has four parts:

- `OracleProvider` is the provider base class and lifecycle contract.
- `OracleRequest` and `OracleResponse` are the batch boundary.
- residue and atom resolvers translate source-model integer vocabularies into
  canonical identities without guessing from vocabulary size.
- `OracleScorer` wraps a provider as a workflow `Scorer`, so a program can
  rank its candidates with the oracle.

The data contracts and resolvers live beside BioIR's existing molecular
schemas. Providers live in the workflow package, separate from `_torch`, model
implementations, and the data pipeline. `OracleProvider` and `MetricsProvider`
share one lifecycle (`BatchProvider`), one status and response base
(`ProviderStatus`, `ProviderResponse`), and one scorer wrapper
(`ProviderScorer`). A metrics provider computes cheap in-process metrics
instead of running a model; see
[Workflows — Metrics providers](workflows.md#metrics-providers):

```text
bionemo_ir/data/
  resolvers.py
  schemas/
    basic.py
    oracle.py
    provider.py
bionemo_ir/experimental/workflows/
  providers.py
  scorers.py
  tasks/folding/oracle.py
```

Import the schemas from `bionemo_ir.data.schemas` and the resolvers from
`bionemo_ir.data.resolvers`; both are stable. Import `OracleProvider`,
`CallableOracleProvider`, and `OracleScorer` from
`bionemo_ir.experimental.workflows`. Applications translate model outputs into
requests and interpret the returned metrics.

## Provider contract

Subclass `OracleProvider` and implement `name` and `run`:

```python
from collections.abc import Sequence

from bionemo_ir.data.schemas import (
    OracleRequest,
    OracleResponse,
    OracleStatus,
)
from bionemo_ir.experimental.workflows import OracleProvider


class MyOracleProvider(OracleProvider):
    @property
    def name(self) -> str:
        return "my_structure_oracle"

    def run(
        self,
        requests: Sequence[OracleRequest],
    ) -> Sequence[OracleResponse]:
        responses = []
        for request in requests:
            try:
                result = my_oracle_client.fold(
                    sequence=request.structure.sequence,
                    request_id=request.request_id,
                )
            except TimeoutError as error:
                responses.append(
                    OracleResponse(
                        request_id=request.request_id,
                        status=OracleStatus.TIMEOUT,
                        error=str(error),
                    )
                )
                continue

            responses.append(
                OracleResponse(
                    request_id=request.request_id,
                    status=OracleStatus.OK,
                    metrics={
                        "my_oracle.plddt": result.plddt,
                        "my_oracle.ptm": result.ptm,
                    },
                    output=result,
                )
            )
        return responses
```

Consumers call `provider.evaluate(requests)`, not `run` directly.
`evaluate` requires unique request IDs, requires exactly one response per
request, rejects unexpected IDs, and restores request order. A provider may
return responses in any order.

`setup()` and `teardown()` are optional lifecycle hooks. The provider is also
a context manager:

```python
with MyOracleProvider() as provider:
    responses = provider.evaluate(requests)
```

For a function that already accepts and returns batches, use
`CallableOracleProvider`:

```python
from bionemo_ir.experimental.workflows import CallableOracleProvider

provider = CallableOracleProvider("my_structure_oracle", my_oracle_function)
```

The function has the same batch contract as `run`.

Applications may split requests into batches. Providers should make each
response depend on its request, not on batch order or batch size.

## Request and response data

`OracleRequest.structure` contains both the source encoding and resolved
identities:

- `encoded.coordinates`: `[tokens, atom_slots, 3]` NumPy array in ångströms;
- `encoded.atom_mask`: `[tokens, atom_slots]`;
- `encoded.residue_type_indices`: the source residue IDs;
- `encoded.atom_type_indices`: the source atom IDs;
- `encoded.source_token_indices`: positions in the original model output;
- optional token-type and chain indices;
- `residues`: one `ResidueIdentity` per included token;
- `atoms`: one `AtomIdentity` for every occupied atom slot.

Resolved identities reuse the shared `ResType`, `AtomType`, and
`PolymerType` schemas from `bionemo_ir.data.schemas`. `component_id` and
`atom_name` are derived from those canonical types instead of being a second,
oracle-specific vocabulary.

`request.structure.sequence` constructs a one-letter sequence. It raises when
any resolved residue lacks `one_letter_code`; providers supporting ligands or
other non-sequence entities should consume the resolved records directly.

`OracleResponse.metrics` contains scalar metric names and values. Consumers
should use only metrics from `OracleStatus.OK` responses. `input_request`
optionally carries the shared `InputRequest` schema on a request, and
`folding_output` optionally carries the shared `FoldingOutput` schema on a
response. `WorkflowOracle` folds a request's `input_request` when it has one,
and no BioIR provider fills `folding_output` yet. `OracleRequest.seed` is the
seed of the candidate behind the request (`OracleScorer` fills it from
`Candidate.seed`): `WorkflowOracle` refolds under it, so a refold is replayable,
and a provider that draws may use it. `output` remains available
for a custom provider-native prediction,
while `artifacts` maps names to paths or URIs for post-hoc consumers.

Providers must return an explicit status (`OracleStatus`, which aliases the
shared `ProviderStatus`) for every request:

- `OK`: metrics may participate in a reward;
- `UNSUPPORTED`: the provider or resolver cannot represent the input;
- `FAILED`: evaluation failed;
- `TIMEOUT`: evaluation exceeded its time limit;
- `SKIPPED`: an external policy deliberately skipped it.

## Residue and atom resolvers

Source integer vocabularies are not inferred from their width. In particular,
RFProteína's 20-class and unified 33-class outputs have different index
origins, and a custom checkpoint may use another ordering.

An application constructing requests should supply both a
`ResidueTypeResolver` and `AtomTypeResolver`:

```python
from bionemo_ir.data.resolvers import MappingAtomTypeResolver, MappingResidueTypeResolver
from bionemo_ir.data.schemas import (
    AtomIdentity,
    AtomTypes,
    PolymerType,
    ResidueIdentity,
    ResTypes,
)

residue_resolver = MappingResidueTypeResolver(
    {
        1: ResidueIdentity(1, ResTypes.A, "A", PolymerType.PROTEIN),
        2: ResidueIdentity(2, ResTypes.R, "R", PolymerType.PROTEIN),
        # Supply the complete vocabulary used by this model.
    }
)
atom_resolver = MappingAtomTypeResolver(
    {
        0: AtomIdentity(0, AtomTypes.N, "N"),
        1: AtomIdentity(1, AtomTypes.CA, "C"),
        # Supply every occupied source atom index.
    }
)
```

Mapping resolvers support more specific keys:

- `(token_type_index, residue_type_index)` overrides a plain residue index;
- `(component_id, atom_type_index)` overrides a plain atom index.

For contextual mappings, use `CallableResidueTypeResolver` and
`CallableAtomTypeResolver`, or implement the resolver protocols directly.
Resolvers receive the complete `EncodedStructure`, token position, and, for
atoms, atom slot and resolved residue. This is required for atomized ligands:
all ligand tokens may occupy atom slot 1 while their identities come from
metadata such as `element`, `charge`, or `molecule_iid`.

A resolver should raise `OracleResolutionError` for an unsupported source
index. Applications can report that row as `UNSUPPORTED` without calling
the provider. Other exceptions indicate implementation errors.

## Use in a workflow program

`OracleScorer` makes any provider a workflow `Scorer`. It builds one request
per candidate, evaluates them as one batch, and reports the metrics of each
`OK` response under the scorer's name, such as `refold.ptm`:

```python
from bionemo_ir.data.schemas import OracleRequest
from bionemo_ir.experimental.workflows import OracleScorer


def to_request(candidate):
    request_id = f"{candidate.task_id}_{candidate.candidate_id}" if candidate.task_id else candidate.candidate_id
    return OracleRequest(request_id, resolve(candidate.payload))


scorer = OracleScorer("refold", provider, to_request)
with provider:
    result = scorer.score(candidates)
```

A program takes the scorer in its `scorers` mapping, so
`BestOfN(n=8, metric="refold.ptm")` keeps the member the oracle ranks best. When
`refine=True` is passed, `OracleScorer` also replaces each `OK` candidate's
payload with the oracle's `folding_output` (or `output`) so a downstream funnel
stage sees the refined pose. The provider validates each batch, so request IDs
must be distinct: `BestOfN`, `Partial`, and `BeamSearch` prefix `candidate_id`
with `task_id`, whereas `SinglePass` and `Rescore` keep the candidate's own ID,
so cross-task `to_request` functions should key by
`f"{candidate.task_id}_{candidate.candidate_id}"`. A candidate gets no metrics,
so selectors rank it last, in two cases:

- its response has a status other than `OK`;
- `to_request` raises `OracleResolutionError` because a resolver cannot
  represent it. The provider never sees that candidate.

The scorer keeps only finite numeric metrics. It neither sets up nor tears
down the provider, so hold the provider open for the whole run.

## Use outside search

Applications build `OracleRequest` objects and call the provider directly:

```python
responses = provider.evaluate(requests)
successful = [
    response
    for response in responses
    if response.status is OracleStatus.OK
]
```

Caching, retries, and structure-comparison metrics are not part of the
current mechanism.

## Approximate options

Approximate speed options, such as Protenix, OpenFold3 and Boltz-2
[frame-aware prediction reuse](sampling.md#frame-aware-prediction-reuse),
are judged on paired lDDT and DockQ against the exact rollout of the same
input and seed, not on bit equality. Frame reuse is on by default for Protenix
and OpenFold3, so a comparison against their upstream rollout sets
`frame_reuse_period = 0`.
