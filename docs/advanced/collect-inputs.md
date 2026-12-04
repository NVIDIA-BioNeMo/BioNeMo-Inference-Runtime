---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
{}
---

# Fill MSAs and Templates with Collectors

A structure model needs a multiple sequence alignment (MSA) for each protein
chain, and some models also read templates. You can supply those files
yourself, or let BioNeMo Inference Runtime (BioIR) fetch them through
*collectors*. When `WorkflowConfig.collectors` is non-empty, `build_workflow`
prepends an optional `CollectorStage` before `prep_stages` to fill missing
external inputs. Use it when you have bare sequences or when you want to pull
domain data from external services across folding, design, or scoring
workflows.

To turn on MSA collection with the defaults, add `"msa"` to `collectors`:

```python
from bionemo_ir.experimental.workflows import WorkflowConfig
from bionemo_ir.experimental.workflows.tasks.folding import FoldingEngineSpec

config = WorkflowConfig(
    engine=FoldingEngineSpec(model_source="boltz-2"),
    collectors=("msa",),
)
```

`"msa"` uses the defaults: the NVIDIA MSA Search NIM, paired MSAs, no templates,
and no disk cache. The hosted NIM needs an API key in an environment variable;
refer to [Use the MSA Search NIM](#use-the-msa-search-nim). For a source that
needs no key, refer to
[Fill MSAs from ColabFold](#fill-msas-from-colabfold).

Collectors are off by default (`collectors=()`). Built-in collectors never
replace inputs you already supply: a protein polymer that has `msas` keeps
them, a request that already carries `paired_msas` gets no paired search, and a
protein polymer with non-empty `templates` gets no template search. RNA, DNA,
and ligand polymers are left unchanged. `CollectorStage` runs before
`ParserStage` in the [end-to-end pipeline][pipeline] and works on `pipelined`,
`inline`, and `ray` backends.

```mermaid
flowchart LR
    REQ["Requests<br/>(bare sequences or partial inputs)"] --> CS

    subgraph CS["CollectorStage (ordered plugins)"]
        direction LR
        C1["1. msa<br/>unpaired + paired"] --> C2["2. templates<br/>hits + mmCIF"] --> C3["3. custom<br/>@register_collector_spec"]
    end

    CS --> PREP["adapter.prep_stages()<br/>Parser → Tokenizer → Featurizer"]
    PREP --> MODEL["ProgramStage<br/>Engine + Scorers"]
    MODEL --> POST["adapter.post_stages()<br/>Writer"]
```

[pipeline]: ../ref/architecture.md#workflow-1-the-end-to-end-folding-pipeline

## Configure Collectors and the Collector Stage

Each entry in `WorkflowConfig.collectors` is a `CollectorSpec`: a short string
(`"msa"`, `"templates"`), a mapping with a `kind` key, or a typed spec
(`MsaCollectorSpec`, `TemplateCollectorSpec`, or a custom `CollectorSpecBase`).
Unknown fields raise a validation error.

Settings shared by all collectors live on `stages.collector`
(`CollectorStageConfig`), which every `StagesSpec` inherits:

- `enabled`: set `stages.collector = False` to disable collection even when
  `collectors` is configured.
- `batch_size` (default `32`): window size for cross-row deduplication and
  streaming. On `pipelined`, completed rows stream immediately into CPU prep
  and GPU inference while slower network searches finish. On `ray`,
  `CollectorStage` keeps this batch size even when `execution.batch_size=1`.
- `max_concurrency` (default `8`): remote fetches in flight per worker.
- `cache_dir`: directory for atomic on-disk caching. `None` keeps caching off.
- `compute`, `num_cpus`, `memory`: standard Ray worker placement fields.

Built-in collectors inspect protein polymers only:

- **Unpaired MSAs (`"msa"`).** Each protein polymer without `msas` gets one
  search. A sequence containing residues outside the 20 standard amino acids
  receives a query-only MSA and a warning, because remote search servers reject
  it.
- **Paired MSAs (`"msa"`, `paired=True`).** When no protein polymer has
  `paired_msas` and the request has at least two distinct protein sequences,
  one paired search covers them all. The collector skips paired search when any
  protein sequence is unsearchable, because OpenFold2 multimer requires paired
  MSAs on every protein chain or on none.
- **Templates (`"templates"`).** A polymer with `templates=None` or an empty
  list gets searched and populated with downloaded mmCIF structures.

Identical searches across rows in a window run once.

## Fill MSAs from ColabFold

The public ColabFold server needs no API key. The following configuration fills
both MSAs and templates and caches them on disk:

```python
from bionemo_ir.experimental.workflows import (
    CollectorStageConfig,
    ExecutionSpec,
    MsaCollectorSpec,
    TemplateCollectorSpec,
    WorkflowConfig,
)
from bionemo_ir.experimental.workflows.tasks.folding import (
    FoldingEngineSpec,
    FoldingStagesSpec,
)

config = WorkflowConfig(
    engine=FoldingEngineSpec(model_source="boltz-2"),
    collectors=(
        MsaCollectorSpec(source="colabfold"),
        TemplateCollectorSpec(
            source="colabfold",
            max_templates=2,
            max_template_date="2020-12-31",
        ),
    ),
    stages=FoldingStagesSpec(
        collector=CollectorStageConfig(cache_dir="output/collector_cache"),
    ),
    execution=ExecutionSpec(backend="pipelined"),
)
```

When both `"msa"` and `"templates"` use `"colabfold"` in the same worker, they
share one `/ticket/msa` archive download through `CollectorContext.shared`
instead of submitting a second ticket:

```mermaid
sequenceDiagram
    participant Stage as CollectorStageUDF
    participant MSA as MsaCollector (colabfold)
    participant Shared as CollectorContext.shared
    participant TPL as TemplateCollector (colabfold)
    participant CF as ColabFold Server
    participant RCSB as RCSB / Mirror

    Stage->>MSA: fetch unpaired(seq)
    MSA->>Shared: lookup archive(seq) — miss
    MSA->>CF: POST /ticket/msa (uniref, env, pdb70.m8)
    CF-->>MSA: .tar.gz archive
    MSA->>Shared: store archive + small pdb70.m8 key
    MSA-->>Stage: unpaired A3M

    Stage->>TPL: fetch templates(seq)
    TPL->>Shared: lookup pdb70.m8(seq) — hit (no 2nd ticket)
    Shared-->>TPL: pdb70.m8 hits
    TPL->>RCSB: GET {pdb_id}.cif (coalesced per PDB ID)
    RCSB-->>TPL: mmCIF text (parsed once, date + chain filtered)
    TPL-->>Stage: filtered templates
```

[`examples/quickstart/boltz2_collectors.py`][collectors-example] is a complete
script that folds a bare sequence with Boltz-2. Run it from the repository root
after the [quickstart][quickstart] works:

```bash
python examples/quickstart/boltz2_collectors.py
```

The public ColabFold server is shared and rate limited. Use it for small tests,
and point `url` at your own `mmseqs-server` for batch workloads.

[collectors-example]: ../../examples/quickstart/boltz2_collectors.py
[quickstart]: ../quickstart.md

## Use the MSA Search NIM

`"msa_nim"` is the default source for `MsaCollectorSpec`. The hosted endpoint
runs on `health.api.nvidia.com`. Set `api_key_env` to the environment variable
that holds an NVIDIA API key with access to the hosted MSA Search NIM
(default `NGC_API_KEY`; free keys are available at
[build.nvidia.com][build-nvidia]). The client reads the variable only when
sending a request, so secrets never enter a pickled stage or the cache.

```python
from bionemo_ir.experimental.workflows import MsaCollectorSpec, MsaNimSourceSpec

msa_collector = MsaCollectorSpec(
    source=MsaNimSourceSpec(api_key_env="MSA_NIM_API_KEY"),
)
```

If the variable is unset, the search fails with
`MSA Search NIM needs an API key in $<NAME>`. Set `api_key_env=None` for a
self-hosted NIM that needs no key, and set `url` to lift the hosted endpoint's
101-row limit on unpaired MSAs. With multiple `databases`, the client merges
their hits in the listed order and keeps the query record once.

[build-nvidia]: https://build.nvidia.com/

## Add Templates

Add `"templates"` (or `TemplateCollectorSpec`) to `WorkflowConfig.collectors`.
The collector searches for matching PDB chains, downloads each hit's mmCIF
file, and keeps the first `max_templates` structures that pass the date cutoff.

Three details need care:

- **`max_template_date`.** Structures released after this date are skipped. For
  benchmarks, set a cutoff earlier than the target's release date so the target
  cannot serve as its own template. Structures with no release date are also
  dropped when a cutoff is set.
- **Boltz-2.** Boltz-2 ignores templates unless you enable its template module
  via
  `engine_kwargs={"config": Boltz2Config(trunk=TrunkConfig(use_templates_v2=True))}`.
- **`chain_id`.** `Template.chain_id` denotes `label_asym_id` in Boltz-2 and
  `auth_asym_id` in OpenFold2, OpenFold3, and Protenix. The collector sets
  `chain_id` only when both names agree for the hit; otherwise it leaves
  `chain_id=None` so each model aligns to the best chain.

By default, structures download from RCSB. Point `structures` at a local mirror
to avoid RCSB rate limits:

```python
from bionemo_ir.experimental.workflows import (
    StructureSourceSpec,
    TemplateCollectorSpec,
)

templates = TemplateCollectorSpec(
    structures=StructureSourceSpec(url="https://mirror.example/{pdb_id}.cif"),
)
```

A hit that can never serve is skipped with a warning, and the next hit takes
its place. That covers missing entries (HTTP 404 or 410), entries past
`max_template_date`, unreadable files, and chains without polymers. A transient
download failure (server error or dropped connection) fails the search so a
truncated list is never cached.

Each worker shares one bounded in-memory structure pool (up to 64 entries and
256 MiB of text), and concurrent threads requesting the same PDB ID share one
download.

## Choose a Built-in Source

`MsaCollectorSpec.source` accepts `"msa_nim"`, `"colabfold"`, or any source
registered with `register_msa_source`. `TemplateCollectorSpec.source` accepts
`"colabfold"` or any source registered with `register_template_source`.

| Source      | Collector(s)       | Auth                  | Notes                                          |
| ----------- | ------------------ | --------------------- | ---------------------------------------------- |
| `msa_nim`   | `msa`              | API key on hosted NIM | Default for `msa`.                             |
| `colabfold` | `msa`, `templates` | None on public server | Default for `templates`; shares `/ticket/msa`. |

Refer to [`msa_nim.py`][msa-nim-py] and [`colabfold.py`][colabfold-py] for all
client settings.

[msa-nim-py]: ../../bionemo_ir/data/clients/msa_nim.py
[colabfold-py]: ../../bionemo_ir/data/clients/colabfold.py

## Extend with Custom Collectors and Sources

BioIR exposes two extension points, both loaded dynamically across local and
Ray workers through `WorkflowConfig.plugins`:

- **Custom collector (`register_collector_spec`).** Subclass `Collector` and
  `CollectorSpecBase` when you need a new data source or custom enrichment
  logic (for example, ligand SMILES lookup, custom structure databases, or
  scoring metadata). Implement `plan`, `fetch` (or `afetch_batch` for bulk
  or async I/O), `apply`, and `cache_identity`. Refer to
  [Workflows — Writing a collector][writing-collector] for a complete example.
- **Custom MSA or template source (`register_msa_source` /
  `register_template_source`).** Subclass `MsaBackend` or
  `TemplateSearchBackend` from `bionemo_ir.data.clients` and register a
  `MsaSourceSpecBase` or `TemplateSourceSpecBase` when you only want to swap
  the remote server while reusing BioIR's polymer inspection, validation, and
  mmCIF handling.

```python
from collections.abc import Sequence
from typing import Literal

from bionemo_ir.data.clients import MsaBackend
from bionemo_ir.experimental.workflows import (
    MsaSourceSpecBase,
    register_msa_source,
)


class InternalMsaBackend(MsaBackend):
    name = "internal_msa"

    def __init__(self, url: str) -> None:
        self.url = url

    def unpaired(self, sequence: str) -> str:
        """Return an A3M whose first record equals ``sequence``."""
        ...

    def paired(self, sequences: Sequence[str]) -> list[str]:
        """Return one paired A3M per input sequence, in input order."""
        ...

    def identity(self) -> dict[str, object]:
        return {"url": self.url}


@register_msa_source
class InternalMsaSourceSpec(MsaSourceSpecBase):
    kind: Literal["internal_msa"] = "internal_msa"
    url: str

    def build(self, context=None) -> MsaBackend:
        return InternalMsaBackend(self.url)
```

List the module that registers the class in `WorkflowConfig.plugins` so every
worker imports it before constructing the stage. Built-in reply validation
still applies: empty replies, non-text replies, A3Ms whose first record does
not match the query sequence, and paired replies of the wrong length are
rejected, follow `on_error`, and are never cached.

[writing-collector]: ../ref/workflows.md#writing-a-collector

## Cache, Concurrency, and Streaming

Set `stages.collector.cache_dir` to store results atomically on disk under a
two-level SHA-256 key derived from the collector name, `cache_identity()`, and
`CollectJob`. Unpaired MSAs store raw text via `TEXT_CODEC`, while paired MSAs
and template payloads use `JSON_CODEC` (custom collectors may also use
`BYTES_CODEC`). Timeouts, retries, `on_error`, and API keys are excluded from
the cache key.

A failed fetch is never cached. A cache entry that is unreadable, malformed, or
rejected by `is_valid_cached` counts as a miss: BioIR logs a warning, fetches
again, and replaces the entry. A cache write failure logs a warning without
discarding a valid search result.

`stages.collector.max_concurrency` (default `8`) caps fetches in flight per
worker. Concurrent threads requesting the same job coalesce onto one fetch. On
`pipelined`, rows finish and enter CPU preparation and GPU execution as soon as
their jobs complete, preserving original request order without blocking on
slower requests in the same window.

```mermaid
flowchart TB
    WIN["Window of up to batch_size rows (default 32)"] --> PLAN["plan(row) across window<br/>deduplicate CollectJob(kind, key)"]
    PLAN --> CACHE{"DiskCollectorCache<br/>hit + is_valid_cached?"}
    CACHE -->|"hit (bypasses remote semaphore)"| APPLY["apply(row, results)"]
    CACHE -->|"miss"| SEM["Acquire semaphore<br/>(max_concurrency)"]
    SEM --> FLIGHT{"SingleFlight<br/>already in flight?"}
    FLIGHT -->|"follower waits"| APPLY
    FLIGHT -->|"owner"| FETCH["fetch(job) in worker pool<br/>release semaphore"]
    FETCH --> PUT["Atomic disk cache write<br/>(on success only)"]
    PUT --> APPLY
    APPLY -->|"stream each finished row"| PRO["CPU prep (prologue)<br/>Parser → Tokenizer → Featurizer"]
    PRO --> GPU["GPU ProgramStage<br/>(original request order preserved)"]
    GPU --> EPI["Writer (epilogue)"]
```

## Handle Errors

`on_error` controls how each built-in collector handles transient search
failures:

- `MsaCollectorSpec.on_error`: `"fail"` (default) fails the row; `"query_only"`
  writes a query-only unpaired MSA and skips paired MSAs.
- `TemplateCollectorSpec.on_error`: `"fail"` (default) fails the row; `"skip"`
  continues without templates.

A failed row carries `__inference_error__` and does not abort healthy rows in
the batch. Setup errors bypass `on_error` so misconfiguration cannot silently
produce query-only predictions: a missing API key variable, a missing optional
extra such as `biotite`, a collector that fails validation, or an HTTP 401,
403, 404, 405, or 407 response from a search service always fails the affected
row. (An HTTP 404 or 410 from a structure mirror only skips that template hit,
as described in [Add Templates](#add-templates).)

```mermaid
flowchart TD
    ERR["Fetch or download error"] --> KIND{"Error category?"}
    KIND -->|"Setup / auth / missing extra<br/>(missing key, ImportError, search 401/403/404/405/407)"| FAIL["Fail affected row<br/>(__inference_error__, never cached)"]
    KIND -->|"Template hit unusable<br/>(structure 404/410, past cutoff, bad mmCIF)"| NEXT["Warn and skip hit<br/>try next PDB hit"]
    KIND -->|"Transient search or bad reply<br/>(timeout, 5xx, 400/422, mismatched A3M)"| POLICY{"on_error setting?"}
    POLICY -->|"fail (default)"| FAIL
    POLICY -->|"query_only (msa)<br/>skip (templates)"| FALLBACK["Warn and continue with fallback<br/>(never cached)"]
```

## Limits and Safety

The data clients bound what an untrusted remote server can make BioIR spend:

- **Time.** Each search obeys one deadline (`timeout_s`) covering every HTTP
  request, retry wait, poll, and body read, enforced by a socket watchdog. DNS
  lookups sit outside the deadline.
- **Size.** Responses above `max_response_bytes` fail. ColabFold `.tar.gz`
  archives are inspected in memory without extraction and bounded by member
  count, member size, and header size.
- **Credentials.** Any redirect that changes scheme, host, or port is refused
  when the request carries an `Authorization` header.

## Next Steps

- Refer to [Workflows — Data collectors][workflows-collectors] for runtime
  mechanics and `stage_timing_s` keys.
- Refer to [Input Requests][input-requests] for `Polymer`, `MSARecord`, and
  `Template` fields.
- Refer to [Config Architecture][configs] for how `WorkflowConfig` sections
  resolve.

[workflows-collectors]: ../ref/workflows.md#data-collectors
[input-requests]: ../ref/api.md#input-requests
[configs]: ../ref/config.md#workflow-configs
