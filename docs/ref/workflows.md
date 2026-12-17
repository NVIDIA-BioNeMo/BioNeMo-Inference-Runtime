---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
{}
---

# Workflows

> **Experimental.** The workflow runtime lives in
> `bionemo_ir.experimental.workflows`. Its API can change without a deprecation
> period, and it moves out of `experimental` once the API settles.

A **Workflow** is what you run, nest as a scorer, wrap as an oracle, or serve.
It composes two parts:

- A **Program** (`SinglePass`, `BestOfN`, `BeamSearch`, `Partial`, `Rescore`,
  `Cascade`, `Rounds`) owns policy only (no I/O) and drives named **Engines**,
  **Scorers**, and **Selectors**.
- A **Processor** runs an engine through `prep -> model -> post`:
  `prep` (parse, tokenize, featurize), `model` (`Program` over `Engine`,
  including postprocess/restore so scorers see decoded candidates), and `post`
  (trailing writer stages).

`bionemo_ir.experimental.workflows` defines the contracts that connect them. It
imports no model code, so one program runs on any engine whose declared
capabilities satisfy it.

## Layers

The workflow code has three layers, and each imports only the ones above it:

- The core, `bionemo_ir.experimental.workflows`, holds the contracts, the engine
  kinds, the consolidated batch providers (`providers`), the scorers and the
  random-number plans. Its `programs` package holds the programs with their
  selectors and serializable specs, its `collectors` package holds the
  domain-agnostic collector contracts, cache, registry and built-in `"msa"` and
  `"templates"` collectors, and its `components` module holds the contracts of
  a model's data pipeline: tokenizer, feature factory, postprocessor and
  `ModelComponentsFactory`.
- The runtime runs a program on the inference pipeline, and it knows no domain.
  It splits cleanly by responsibility: `stage` holds the stage machinery,
  `CollectorStage`, and the `ProgramStage` model slot, `processor` (`base`,
  `pipelined`, `utils`) holds the executors, `adapter` holds `ProcessorAdapter`
  and its registry, `config` holds `WorkflowConfig`, `ScorerSpec`, and section
  models (importing `adapter`, never the reverse), and `workflow` holds
  `build_workflow`, `Workflow` and `WorkflowScorer`.
- A task package, such as `bionemo_ir.experimental.workflows.tasks.folding`,
  `bionemo_ir.experimental.workflows.tasks.design`, or
  `bionemo_ir.experimental.workflows.tasks.scoring`, supplies one domain: its
  engine, the stages around it and how requests map to rows.

The model packages in `bionemo_ir.models` implement the component contracts,
and each model's own `modeling.py` runs under a task engine directly. They and
`bionemo_ir.registry`
(`ModelRegistry`, `GenerativeRegistry`, and `ScoringRegistry`) are the only
stable code that imports the experimental package, and they import only its
`components` module. Each model's data pipeline lives next to its network, in
`bionemo_ir.models.<model>.components`. `bionemo_ir.pipeline` stays only as a
deprecated compatibility proxy for `bionemo_ir.experimental.workflows`, and
internal BioIR code never imports it.

## Contracts

```mermaid
flowchart TB
    P["Program<br/>policy"] --> E["Engines<br/>plan, advance, readout"]
    P --> S["Scorer<br/>candidates to metrics/refinements"]
    P --> X["Selector<br/>which members continue"]
    E --> T["State<br/>clone, select, serialize"]
    S -.-> SE["ScoreEngine"]
```

- `Engine` is the abstract base class of every engine, and it has five calls.
  `plan` returns the integration schedule for a task. `prepare` computes what
  stays fixed for an input. `init_state` builds the first state from noise,
  from a corrupted input, or from a given state. `advance` runs one segment of
  the plan and returns a new state without modifying the old one. `readout`
  decodes a state into candidates.
- `Capabilities` says what an engine can do. `segmentable` means `advance` can
  run any slice `[start, end)` and resume from the result. `branchable` means a
  state can be cloned and the copies advanced independently. `batched` means a
  state can hold several rows ([Rows](#rows)). `carries_aux_state`
  means `readout(..., what="clean")` returns an auxiliary clean prediction.
  `context_rng` means the engine draws its randomness from the context a program
  passes. Programs declare `requires` (or `requires_engines` for multi-engine
  programs), and `check_capabilities` rejects a bad pairing before any work
  runs.
- `State` is opaque to programs. They clone it, take a subset, and serialize it.
  They never average states, because a rotation or a torsion angle has no
  meaningful arithmetic mean. Cutting a plan at any step and resuming must give
  the result of not cutting it, under one context.
- `Scorer` turns candidates into `ScoreResult(metrics, candidates=None,
  provenance=None)`. A scorer may return only scalar metrics or also refined
  candidates (such as a cofold pose or physically relaxed structure) when
  `refine=True`. A candidate a scorer could not score gets no metrics, and its
  `provenance` entry says why (`{name}.status`, `{name}.error`). Each scorer
  declares `CostModel` and `ResourceProfile` hints for funnel budgeting and
  placement. A score engine, a metrics provider, a workflow, or an oracle
  provider sits behind it through `EngineScorer`, `MetricsScorer`,
  `Workflow.as_scorer`, or `OracleScorer`.
- `Candidate` is one result. It carries the id of its task, the task's
  conditioning record, so a scorer can refold a design against its own target
  without knowing which task produced it, and its `provenance`, which holds the
  seed of the run ([Random numbers](#random-numbers)). `Task.provenance` carries
  what the run records about itself, and programs copy it onto the candidates
  they name with `lineage` and `assign_task`, as they copy the conditioning.
  A `CandidateSet` is what a program returns for a task: the kept candidates,
  how many it `considered`, an `error` when the task failed, and `info`, facts
  about the run that no candidate holds, such as the trail of a population
  search. `Cascade` and `Rounds` do not forward the `info` of their steps.
- `Selector` keeps a subset of scored members: `select(scores, weights, ctx)`
  returns `Parents`, the indices to keep (duplicates allowed), their `weights`
  (`None` when the kept members are equally weighted) and an `info` mapping of
  what the selector measured. `TopKSelector` keeps the best `k` and breaks ties
  to the lower index. `MultinomialSelector` draws with replacement, and
  `StratifiedResampler` resamples inside groups of rows.
- `Program` is the abstract base class of every program. A subclass declares
  the capabilities it `requires` (or `requires_engines`) and implements
  `run(tasks, engines, scorers, rng)`, accepting a single `Engine`, a named
  `Mapping[str, Engine]`, or `None`.

## Engine kinds

Every engine subclasses `Engine`, so programs drive each kind the same way:

- A `FoldingEngine` predicts a structure with a registered folding model. It
  lives in the folding task package; see [Folding](#folding).
- A `GenerativeEngine` samples new candidates, such as a diffusion or flow
  model over structures. It starts from noise, or from a corrupted input when
  it declares `partial`. Declaring `segmentable` and `branchable` lets search
  programs stop, branch and resume it.
- A `ScoreEngine` evaluates the input it is given. A subclass implements
  `evaluate`, and the base class runs it as a one-step plan inside
  [`global_streams`](#engines-that-draw-from-the-process) on the context it
  receives, so a model that draws while it evaluates (a diffusion head, dropout)
  draws from that context. Such a subclass declares
  `Capabilities(context_rng=True)`, because the default declares none and
  `check_engine` fails an engine whose seed matters but says it does not.

An `EngineScorer` puts a score engine behind the `Scorer` contract. It builds
the engine's input from each candidate, runs the engine, and reports its
metrics under the scorer's name:

```python
from bionemo_ir.experimental.workflows import BestOfN, EngineScorer, RngPlan, Task

scorer = EngineScorer(
    "energy", score_engine, to_batch=lambda c: {"coords": c.payload}
)
sets = BestOfN(n=8, metric="energy.score").run(
    [Task("input_0", batch)],
    generative_engine,
    {"energy": scorer},
    RngPlan.keyed(seed=0),
)
```

## Programs

| Program            | What it does                                                 | Engine needs  |
| ------------------ | ------------------------------------------------------------ | ------------- |
| `SinglePass`       | Initializes once, advances the whole plan, reads out, scores | none          |
| `BestOfN`          | Runs N independent members, scores them, keeps the best      | `context_rng` |
| `Partial`          | Corrupts the input to time `t`, runs the rest of the plan    | `partial`     |
| `BeamSearch`       | Branches, scores and prunes trajectories at checkpoints      | see below     |
| `PopulationSearch` | Steers the rows of one state: beam search, FK steering, SMC  | see below     |
| `Cascade`          | Threads kept (and refined) candidates through ordered steps  | per step      |
| `Rounds`           | Repeats an inner program up to `max_rounds` with early stop  | inner + RNG   |
| `Rescore`          | Scores structures that already exist                         | no engine     |

`BeamSearch` needs `segmentable`, `branchable`, and `context_rng`, and it also
needs `carries_aux_state` when any checkpoint disables `lookahead`. It starts
`beam_width` trajectories from noise. At each checkpoint in `checkpoints`, every
kept trajectory branches `n_branch` times (unless that checkpoint sets its own
`n_branch`). Each child advances to the checkpoint step and is scored either on
a rollout to the end of the plan or, with `lookahead=False`
(`use_clean_prediction=True`), on the engine's clean prediction. Per-checkpoint
`rewards` (`RewardTerm` weight, `clip`, and `normalize_by`) sum into
`search.reward`. Equal scores favor the lower branch index, then the lower
parent rank. Omitting `rewards` gives every child zero reward, so the first
branch of each parent survives.

A checkpoint at the end of the plan is optional: omitting it completes each
survivor once without extra branching or a final `search.reward`. Nonfinal
`continuation_criteria` (`ThresholdSpec`) stop a task only when every selected
survivor fails, and `save_rollouts=True` keeps non-surviving completed rollouts
that pass `save_criteria` (excluding clean predictions and final-beam members).
Candidate ids record the path, `{task}_{replica}_{checkpoint}_{branch}...`.
`Partial` reads its start step from the engine's plan (`Plan.step_at`), so an
engine with an uneven time grid maps `t` itself; more than one member also
needs `context_rng`. The plan of a `DesignEngine` is evenly spaced, so a hosted
model whose grid is uneven, or one that serves a window axis, overrides `plan`
in an engine subclass (`get_engine_class`).

`PopulationSearch` steers the rows of one state, so it needs `segmentable`,
`branchable`, `batched` and `context_rng`, and `carries_aux_state` for
`lookahead="clean"`. It advances the rows to a decision step, scores them, lets
a selector choose the parents, and applies the choice with `State.select`.
Three algorithms differ in parameters only:

- Beam search is `selector={"kind": "top_k"}` on a list of `steps`, and keeps
  the `rows` best.
- FK steering is `{"kind": "multinomial", "temperature": ...}` on `steps`. It
  draws the parents with replacement, with probability proportional to
  `exp(score / temperature)`.
- SMC is `{"kind": "stratified", "group_size": ..., "ess_threshold": ...}` with
  `lookahead="clean"`, `score="difference"` and a `window`. The scores are log
  weights, a group of rows resamples when its effective sample size falls below
  the threshold, and the decision at the plan's end always resamples.

`steps` lists the decision steps. The plan's end is always a decision, so a
list that stops short gets it appended (`steps=[100, 200, 300]` on a 400-step
plan decides at 400 too, which branches and selects as any other decision), and
one that goes beyond it is an error. A
`window=(start, end)` on an `axis` decides instead at every step whose value on
`Plan.data[axis]` lies in it, and at the plan's end; an engine that serves a
window publishes `num_steps + 1` values under that key (BioEmu's is
`"diffusion_time"`). `rows` sets the initial
population (the engine reads it from the task when it is `None`) and
`n_branch` branches every row before each advance. A `rollout` lookahead scores
a copy advanced to the end of the plan, and `clean` scores the clean prediction
the state carries. With `score="level"` the selector sees each row's metric.
With `"difference"` it sees running log weights, which add each decision's
reward and subtract the previous one's, so a gap between decisions leaves the
full reward; a selector that returns `weights=None` says the kept rows are
equally weighted again, and the log weights restart from zero.

The result lists the survivors, decoded again as one batch and scored, then
with `keep_lookahead` every evaluated row and with `save_intermediates` the
decoded branches. Candidate ids and `provenance["tag"]` record the lineage.
`CandidateSet.info["trail"]` holds one entry per decision: its `step`, whether
the parents differ from the rows (`moved`), and what the selector measured,
such as the `ess` of a resampler. Each decision draws from the keys
`(task, "init")`, `(task, k, "advance")`, `(task, k, "lookahead")` and
`(task, k, "select")`, so a keyed run depends on its keys alone. The spec
accepts the three selectors above. A fourth is a Python object with
`select(scores, weights, ctx)` that returns `Parents` (its `info` carries what
it measured), passed to `PopulationSearch(selector, metric, ...)`.

`SinglePass` keeps every candidate its state holds. With `metric` it returns
them best first, and `keep` cuts the list to the best ones.

`Cascade` composes ordered `CascadeStep` policies across named engines and
subsets of scorers, forwarding refined payloads and accumulated metrics from
step to step. Four rules keep a funnel honest:

- A step applies the workflow scorers it names in `scorer_names` and no others,
  so an analysis that needs a folded structure runs at the step that folds, and
  a relaxation that costs a minute per member runs once. A step that ranks by a
  scorer's metric (`BestOfN(metric="m.ca_rg")`) must name that scorer, and
  `WorkflowConfig` rejects a step that does not. A `BeamSearch` checkpoint
  differs: it scores with every scorer of its step unless it lists some.
- A kept child is named after the task that made it. `SinglePass` leaves every
  child `0`, so the cascade names it `{parent}_{child}`; the children of two
  parents then never share an id, or an RNG key in the next step.
- A step after the first that adds a metric an earlier step set replaces it,
  and the cascade logs the replacement once per step. `metric_prefix` writes the
  step's metrics as `{prefix}.{name}` instead.
- The next step receives the kept candidate's payload as its whole batch. A step
  that also needs what the original task carried, such as an embedding, sets
  `to_task`. A `CascadeStepSpec` names that hand-off by a string registered with
  `register_task_mapper`, and validation rejects a name nothing registered.

`Rounds` repeats an inner program per task under round-scoped RNG
plans until `threshold` / `accept` criteria reach `min_accepted` or `max_rounds`
finishes; when `max_rounds > 1`, engine-driving rounds require `context_rng`.

A folding model needs only `SinglePass` or `BestOfN`: its diffusion loop runs
inside one `forward`, so it declares no segment or branch capability. A program
that needs both, such as a search over checkpoints, is refused for such an
engine before any work runs.

## Rows

A state may hold several rows, one per member. An ensemble sampler, a docking
model that draws ten poses at once and a search that branches and resamples
all work this way, because one call that advances ten rows costs about as much
as one that advances a single row.

- An engine that holds rows declares `Capabilities(batched=True)`. Its
  `init_state` honors `InitMode.rows`, and reads the count from its task when
  that is `None`, as an ensemble size a request asks for; the key is
  `Task.batch["members"]` by convention. `advance` steps every
  row in one call, and `readout` returns one candidate per row.
- `State.select(rows)` picks, reorders and duplicates rows. A search branches a
  state with `state.select([0, 0, 1, 1])` and resamples it the same way.
- A candidate owns its storage. A tensor that is a view of a batch tensor
  pickles the whole batch, so a state of 1,000 rows read out as views pickles
  1,000 copies of it. Clone each row's tensors in `readout`.
- `lineage` names a state's candidates `{task}_{label}_{row}` when a state holds
  several rows. `SinglePass` keeps the engine's ids. `BestOfN` may keep more
  candidates than it draws, and then it also requires `batched`; it still draws
  its members one state after another, so it does not batch them. To batch the
  draws, run a `PopulationSearch` with one decision at the plan's end
  (`steps=[plan_end]`, `rows=n`, a `top_k` selector): the `n` rows advance in
  one call and the best are kept, at the price of one shared stream, which
  gives up replaying one member alone.
- A program that drives the rows requires `batched` and passes
  `InitMode("noise", rows=n)`. `check_capabilities` then refuses an engine that
  holds one member per state before any work runs.

`DesignEngine` serves a model that holds rows without a subclass. When the
program names a count, the engine passes it on as
`model.sample_reference(batch, generator, rows=count)`; the model reads the
count from its batch otherwise. A model that defines
`split_rows(decoded, prepared)` returns one payload per row, and `readout` makes
one candidate of each (`"0"`, `"1"`, ...). A model without `split_rows` reads
out its whole state as one candidate. A model that defines `prepare(batch)` gets
the featurized batch once per task and returns what every later call receives,
such as the batch on its device; without it the featurized batch is what the
program holds. Both hooks are found by name, so a model that wants neither
needs no engine subclass. The engine draws from the generator it is handed and
opens no `global_streams` block, because a block must not wrap a CUDA graph
capture; a model that draws from the process wraps its own calls, or an engine
subclass from `get_engine_class` does.

## Folding

`FoldingEngine`, in `bionemo_ir.experimental.workflows.tasks.folding`, runs a
registered folding model through `ProgramStage` and the `Engine` contract.
Its plan has one step: `prepare` has nothing to compute, and the one segment
calls `execute` (which runs the postprocessor inside the model slot). Selection
among diffusion samples stays inside the model, where the confidence head scores
them and the postprocessor keeps the best structure. The engine declares neither
`segmentable` nor `branchable`.

A member's only state is its sampling seed. Under `SinglePass` each request
keeps its own seed. `BestOfN` gives each member a seed drawn from a keyed plan
rooted at the request's seed, runs one forward per member, and keeps the member
with the best confidence to maximize (`plddt_mean`, `ptm`, or `iptm`; `max_pae`
is also exposed as a metric, though lower PAE is better). pLDDT keeps the
model's own scale (0 to 1 for Boltz-1 and Boltz-2, 0 to 100 for the others), so
rank members of one model only. `BestOfN` needs a model whose `forward` takes a
sampling seed: Boltz-1, Boltz-2, OpenFold-3 and Protenix. AlphaFold-2 and
OpenFold-2 are deterministic and refuse it.

A request keeps as many structures as its program keeps, and the writer writes
each one (layout: [Processor adapters](#processor-adapters)). The writer cannot
be switched off: `stages.writer.enabled=False` is rejected, because the writer
renders the structure text a candidate returns. To write no file, leave
`output_path` unset, as in `WriterStageConfig(output_path=None, format="cif")`,
which is the default. The writer then renders each structure to the candidate's
`payload["output_raw"]`, in the first of its formats, and keeps `scores`, and
writes nothing to disk. A service that answers from the candidates sets it so.
`BestOfN(n=4, metric="ptm", keep=2)` runs four forwards and keeps the best two.
`SinglePass` keeps one, because an engine that reads one structure per forward
gives it one candidate, so `validate` refuses `SinglePass(keep=3)` instead of
keeping one silently.

A forward computes several diffusion samples (Protenix's five; Boltz-1/2 and
OpenFold-3 take `diffusion_samples`), and each postprocessor keeps the best.
`FoldingEngineSpec(all_samples=True)` makes every sample a candidate instead:
the engine reads them out best first as `<id>_<rank>`, with `sample_rank` in
their provenance, and `SinglePass()` keeps all of them while
`SinglePass(metric="ptm", keep=3)` keeps the best three, for the cost of one
trunk. The flag is off by default, so a default workflow keeps the best sample
and writes what it always did. The model side is
`PostProcessorBase.samples(batch, output)`, which lists the task output of every
sample, best first (`samples(...)[0]` equals the call); a postprocessor of a
model without samples, such as AlphaFold-2, keeps the default, a list of its one
output.

### Extras of the output

A postprocessor may set keys on the `FoldingOutput` it returns beyond the
structure fields: a model's own score, the index of its diffusion sample, a
nested table. Boltz-2 sets `confidence_score`, the `complex_*` scores,
`pair_chains_iptm`, `pde` and `best_sample_idx` this way, and the OpenFold-3
postprocessor adds `gpde`, `has_clash`, `ranking_score` and `sample_index` when
configured with `postprocessor_config={"ranking": "af3"}`. By default the
runtime keeps the fixed confidences (`ptm`, `iptm`, `max_pae`, `plddt_mean`)
and the scores the writer encodes, and drops these *extras*, so a caller never
sees them.

`FoldingEngineSpec(keep_extras=True)` carries them to the caller without the
runtime knowing a name. An extra is every key of the output that is not a
`FoldingOutput` field (`model_inference_time`, which the engine adds, is not
one). Then, for each kept candidate:

- `payload["extras"]` holds all of them. The writer encodes them at full
  precision in a `__extras__` JSON string, so an array comes back as nested
  lists and a NaN stays `NaN`. An extra that JSON cannot hold (not a number,
  string, list, mapping, array or tensor) fails the write with its type.
- `metrics` also holds the finite scalars among them, which a program can rank
  on (`SinglePass(metric="ranking_score", keep=3)`). A fixed confidence wins a
  name an extra shares.

With `all_samples=True` every sample is a candidate and carries its own
extras, so a per-sample score needs no state on the postprocessor. The flag is
off by default, so a default workflow returns what it always did.

### Per-sample files

Configure output once on the writer stage of `build_workflow`. Each kept
candidate has its own files. This example keeps all samples and saves the
pair matrices once, outside the JSON payload.

```python
from bionemo_ir.experimental.workflows import WorkflowConfig, build_workflow
from bionemo_ir.experimental.workflows.tasks.folding import FoldingEngineSpec, FoldingStagesSpec
from bionemo_ir.experimental.workflows.tasks.folding.stages.configs import WriterStageConfig

config = WorkflowConfig(
    engine=FoldingEngineSpec(model_source="boltz-2", all_samples=True, keep_extras=True),
    stages=FoldingStagesSpec(
        writer=WriterStageConfig(
            output_path="predictions",
            format="cif",
            write_full_pae=True,
            write_full_pde=True,
            write_confidence_summary=True,
            inline_pair_matrices=False,
        )
    ),
)
with build_workflow(config) as workflow:
    results = workflow.run(requests)
```

The writer lists the files it created in the candidate's
`payload["artifact_paths"]` JSON string. The `pae` and `pde` paths point to
float32 NPZ files, with the matrix stored under the same key. A model that
omits a matrix produces no file for it. The `confidence` path points to a
JSON summary of finite scores, workflow metrics and available chain tables.

By default the writer also returns PAE in `scores` and, with
`keep_extras=True`, PDE in `extras`. With `inline_pair_matrices=False`, a saved
PAE becomes `null` in `scores` and a saved PDE is omitted from `extras`.
A matrix stays inline when its file is disabled or `output_path` is unset.

By default a single structure uses the request ID. Multiple structures use
their candidate IDs inside a request directory. To choose different names,
pass `file_names` to `WriterStageConfig`. For example, this writer saves
`demo/demo_model_0.cif`, `demo/confidence_demo_model_0.json` and the two
available matrices for the highest-ranked candidate of request `demo`.

```python
writer = WriterStageConfig(
    output_path="predictions",
    format="cif",
    file_names={
        "request_subdir": True,
        "structure": "{input_id}_model_{rank}",
        "scores": None,
        "confidence": "confidence_{stem}",
        "pae": "pae_{stem}",
        "pde": "pde_{stem}",
    },
    write_full_pae=True,
    write_full_pde=True,
    write_confidence_summary=True,
    confidence_fields={"ptm": "pTM", "iptm": "ipTM", "ranking_score": "rank_score"},
)
```

Pass this writer to `FoldingStagesSpec(writer=writer)`. The structure template
accepts `{input_id}`, `{candidate_id}` and `{rank}`, the zero-based position
after the program ranks and keeps candidates. In the other templates,
`{stem}` is the resulting structure name without its extension. The writer
adds extensions for each format. Use single names without directory
separators. In a shared directory, include an ID in the structure name
and `{stem}` in each sidecar name. `request_subdir=True` keeps even a single
candidate in its request directory. `"scores": None` skips the separate
scores file. The writer checks for duplicate paths within a request before
writing any files.

`confidence_fields` controls only the confidence JSON. Pass a list such as
`["ptm", "iptm", "chains_ptm"]` to retain those names, or map source names
to output names as above. The writer accepts scalar model scores, workflow
metrics and nested numeric tables. It omits missing and non-finite values.
Omit `confidence_fields` to include all available numeric fields and tables.
A finite model score takes precedence over a metric with the same name.
These options leave the returned `scores`, `extras` and candidate metrics
unchanged.

Set `cif_atom_order="token"` to follow the producer's atom order within
each residue when available. PDB output always keeps canonical slot order.

Boltz rounds pair matrices to three decimals by default. Set
`engine_kwargs={"postprocessor_config": {"pair_matrix_decimals": None}}`
on the folding engine to save the original float32 values.

`build_workflow`, described next, drives `FoldingEngine` through
`FoldingAdapter` and `ProgramStage`.

## Design

`DesignEngine`, in `bionemo_ir.experimental.workflows.tasks.design`, drives any
generative design model implementing the `GenerativeModel` protocol directly in
its `modeling.py` (such as `RFProteina` in
`bionemo_ir.models.rfproteina.modeling`) through the five `Engine` calls. The
design task itself owns no model schema, vocabulary, or modality assumptions:

- `DesignReaderStage` reads `DesignRequest` inputs (`length`,
  `structure_path`, or `structure_text`) via
  `bionemo_ir.data.parsers.annotated_structure` (or target mappings) and calls
  the registered model factory's featurizer.
- `DesignEngine` drives the model directly (`plan_steps`, `schedule`,
  `sample_reference`, `encode`/`encode_state`, `corrupt`, and `advance`, where
  `RFProteina.advance` delegates to `partial_simulation`) and applies the
  model's postprocessor/restore step (`RFProteinaPostProcessor` in
  `bionemo_ir.models.rfproteina.components`).
- `DesignWriterStage` writes designed structures through
  `bionemo_ir.data.writers.design_cif` for single-chain annotated mmCIFs or a
  standard mmCIF writer for multi-chain `AtomArray` outputs. When a program
  keeps multiple candidates per task (`BeamSearch` with `beam_width > 1` or
  `save_rollouts=True`), each candidate writes
  `<record_id>/<candidate_id>_generated.<ext>`. A lone candidate is named after
  its request, whatever its candidate id (`0`, `mcts_final`), like the folding
  writer's.
- `DesignMetricsProvider`, registered under `"design"`, is the built-in
  `MetricsProvider` for C-alpha geometry, heavy-atom bond lengths, steric
  clashes, interchain interactions, secondary structure, protruding helices,
  residue composition, motif RMSDs (`motif_ca_rmsd`, `motif_backbone_rmsd`,
  `motif_allatom_rmsd`), and reference comparison (`ca_rmsd_to_input`,
  `sequence_identity_to_input`) across design models. Users add their own
  metrics beside it through `MetricsScorerSpec`; refer to
  [Metrics providers](#metrics-providers). `design_refolding_metrics` bridges
  `OracleScorer` and `WorkflowOracle` to add `plddt_0_100`, `sc_ca_rmsd`, and
  `sc_backbone_rmsd`.

`DesignAdapter` registers under `"design"` and supports `SinglePass`,
`Partial`, `BestOfN`, `BeamSearch`, `Cascade`, and `Rounds`. Refer to
`examples/programs/design_samples.py` for a runnable CLI over `RFProteina`.

## Scoring

`ScoringEngine`, in `bionemo_ir.experimental.workflows.tasks.scoring`, drives
any forward-scoring `nn.Module` (such as `Boltz2Affinity` in
`bionemo_ir.models.boltz2_affinity.modeling`) or callable through the
`ScoreEngine` contract (`prepare`, `evaluate`, `readout`). The scoring task
holds no assumptions about molecular affinity, ligand chemistry, sequence
variants, or docking poses:

- `ScoringReaderStage` accepts `ScoringRequest` inputs (`polymers`,
  `structure_path`, `structure_text`, `structure`, `options`), confines
  `structure_path` under `input_root` when set, and delegates featurization to
  the factory returned by `ScoringRegistry`.
- `ScoringEngine` executes `model(device_batch, **runtime_args)` and its
  postprocessor (for example `Boltz2Affinity` + `PostProcessor`) as a
  `ScoreEngine`, preserving upstream structure payloads across `Cascade` steps.
- `ScoringWriterStage` optionally writes finite scalar scores to JSON files
  under a configured directory.
- `ScoringEngineSpec(keep_extras=True)` keeps what the model's output holds
  beyond its scalar scores, such as the `embeddings` of a `ScoringOutput`
  (Boltz-2 affinity returns arrays of shape `(1, 384)`), in
  `candidate.payload["extras"]`, as they are. The scores stay the metrics.
  Without the flag the engine keeps the scalar scores alone.

Per-request settings of `boltz-2-affinity` ride on `runtime_args`
(`Workflow.run(..., overrides={"runtime_args": {...}})`): `num_sampling_steps`
and `diffusion_samples` set the affinity sampling, and
`affinity_mw_correction=True` adds the molecular-weight correction to
`affinity_pred_value` for that request. Without it the engine follows
`engine_kwargs["affinity_mw_correction"]`. The model returns the ensemble value
and the two ensemble members (`affinity_pred_value`, `affinity_pred_value1`,
`affinity_pred_value2`, and the `affinity_probability_binary*` pair) as scores,
and the three `affinity_embedding*` arrays as extras. `affinity_pic50`,
`(6 - affinity_pred_value) * 1.364`, is a score too.

`ScoringAdapter` registers under `"scoring"`. `EngineScorerSpec` also accepts a
registered scoring `model_source` directly, so `BestOfN`, `Rescore`, or
`Cascade` can score folding or design candidates with `boltz-2-affinity` or
any future registered scorer. Refer to `examples/programs/scoring_samples.py`
for a runnable CLI across `single_pass`, `best_of_n`, and `cascade`.

## Building a workflow

`build_workflow` builds a runnable workflow from a `WorkflowConfig`.
`WorkflowConfig` lives in `bionemo_ir.experimental.workflows.config` and
`build_workflow` in `bionemo_ir.experimental.workflows.workflow`; both re-export
from the package.

```python
from bionemo_ir.experimental.workflows import WorkflowConfig, build_workflow

config = WorkflowConfig.model_validate(
    {
        "engine": {"family": "folding", "model_source": "boltz-2"},
        "stages": {"writer": {"output_path": "out", "format": "cif"}},
    }
)
with build_workflow(config) as workflow:
    results = workflow.run(requests)
best = results[0].candidates[0]
```

A `WorkflowConfig` is strict (`extra="forbid"`) and holds:

- `adapter`: processor adapter name (defaults to `engine.family` or
  `"folding"`).
- `engine` or `engines`: single engine spec, or a mapping of named `EngineSpec`
  objects for multi-engine programs such as `Cascade`.
- `program`: the program each request runs, chosen by `kind`: the shipped
  `single_pass`, `best_of_n`, `partial`, `beam_search`, `population_search`,
  `rescore`, `cascade` and `rounds`, or a kind registered with
  `register_program_spec`.
- `scorers`: named `ScorerSpec` entries (`head`, `engine`, `metrics`, `oracle`,
  `workflow`) built once inside `ProgramStage` on the worker and closed with the
  workflow.
- `collectors`: ordered `CollectorSpec` entries (`"msa"`, `"templates"`, or
  custom plugins registered with `register_collector_spec`) that populate
  missing external inputs before `adapter.prep_stages(...)`.
- `stages`: settings of the stages around the model slot, defined by the
  adapter. Every `StagesSpec` inherits `collector` (`CollectorStageConfig`:
  `batch_size=32`, `max_concurrency=8`, `cache_dir`, and Ray resource fields).
  Folding also has `parser`, `tokenizer`, `feature_generator`, `engine` (slot
  resources) and `writer` stages in `FoldingStagesSpec`.
- `execution`: the executor (`pipelined`, `inline`, or `ray`).
- `plugins`: modules to import before the configuration resolves names, and in
  the worker of every stage before it builds ([Plugins](#plugins)).

`build_workflow` checks the program against every engine's declared capabilities
before any weights load. When enabled collectors are configured and
`stages.collector` is enabled, the builder prepends one `CollectorStage` before
`adapter.prep_stages(...)`. The runtime then places one `ProgramStage` model
slot between `adapter.prep_stages(...)` and `adapter.post_stages(...)`, so
exactly one model slot holds by construction.

`Workflow.run` returns one `CandidateSet` per request. Its candidate carries the
output row as payload and the adapter's metrics of that row as metrics; for
folding these are the finite numeric scores, plus `plddt_mean` when `plddt` is
present. The set reports how many candidates the program `considered`, and its
`info["timing"]` holds the run's timings when its rows carry them: `time_taken`
(the model slot's seconds), `model_inference_time` (the engine's own forward,
with `profile_inference`), and `stage_timing_s` (seconds per stage). They
belong to the run, so they are there for one kept candidate or several, and a
program's own `info["timing"]` wins the name.

`stage_timing_s` is keyed by the class name of each stage's UDF, not by the
stage name, and the model slot by its adapter's `timing_key`:

- collector (when enabled): `CollectorStageUDF`
- folding: `ParserUDF`, `TokenizerUDF`, `FeatureGeneratorUDF`, `FoldingEngine`,
  `WriterUDF`
- scoring: `ScoringReaderUDF`, `ScoringEngine`, `ScoringWriterUDF`
- design: `DesignReaderUDF`, `DesignEngine`, `DesignWriterUDF`

A lookup with a default, such as `stage_timing_s.get("ParserStage", 0.0)`,
turns a wrong guess into zero seconds and no error. Use
`stage_seconds(info["timing"], "ParserUDF", "TokenizerUDF")`
(`bionemo_ir.experimental.workflows`) instead: it sums the stages
and raises `KeyError`, listing the keys that exist, for a name that is not one.
The folding model slot's key (`FoldingEngine`) holds the engine's forward time
when the engine times itself (`profile_inference`), which is also
`model_inference_time`, and the slot's own seconds otherwise. Read one of the
two, not both.

Each candidate keeps the `conditioning` of its task, so a later workflow can
score it against its target. The folding and scoring writers are the exception:
they write flat rows for Ray, which keep the seed and draw mode of the first
candidate and no conditioning, and the folding writer lists several candidates
as a JSON string (see [Processor adapters](#processor-adapters)). A request that
fails in a stage gives an empty set whose `error` says why. A request that fails
in the program gives such a set only when `execution.should_continue_on_error`
is set; otherwise the program stage raises `ProgramStageError`. `as_processor`
returns the row-based processor for callers that pass rows or a Ray dataset.
`as_scorer` makes the workflow a scorer for another program: it builds a request
from each candidate, runs the workflow, and reports the scores under the
scorer's name, such as `refold.ptm` or `refold.plddt_mean` (with optional
`refine=True` to pass refined structures downstream). Build a scoring workflow
with `should_continue_on_error` and the `inline` (recommended) or `pipelined`
backend, because it runs inside its caller.

### Migrating from `build_processor`

The legacy `bionemo_ir.pipeline.processor.engine_proc` API
(`EngineProcessorConfig` and `build_processor`) is deprecated and emits
`DeprecationWarning`. Callers that still import `bionemo_ir.pipeline` keep
their existing signatures through lazy compatibility proxies backed by
`build_workflow(config.to_workflow_config()).as_processor()`. For the field and
import mapping to `WorkflowConfig` and `bionemo_ir.experimental.workflows`,
refer to the
[API reference](api.md#deprecated-build_processor-compatibility-layer).

### Per-request settings

The configuration fixes the engine's `runtime_args` and the writer's formats
when the workflow is built, but a service often takes them per request: the
number of diffusion samples, the sampling steps, the output format.
`Workflow.run(requests, overrides=...)` takes them. `overrides` is one mapping
for every request, or a sequence with one mapping (or `None`) per request:

```python
workflow.run(
    [request_a, request_b],
    overrides=[{"runtime_args": {"diffusion_samples": 3}, "writer_format": "pdb"}, None],
)
```

The names an adapter takes are its `request_overrides`. Folding takes
`runtime_args`, which are merged over the engine's for that request's forward,
and `writer_format` (`"pdb"`, `"cif"` or a list), which replaces the writer's
formats for it. Scoring takes `runtime_args`. A name the adapter does not take
is an error that lists the ones it does.

An override is data on the request's row, not state on a live object, so it
reaches the stage that reads it on every backend, `ray` included, and each
request keeps its own. Nothing changes the workflow's configuration, so a
request without an override runs as built, and one workflow holds one copy of
the model for any mix of settings.

`Workflow.run` checks every override before any request runs, and raises
`ValueError` for:

- a name the adapter does not take, or a value that is not JSON;
- a `runtime_args` name the model's `forward` does not take, or one its factory
  rejects (`validate_runtime_args`, or `validate_args` for a scoring model);
- `sampling_seed`, which a request names in `random_seeds`;
- a `runtime_args` value that changes how the request is featurized, such as
  OpenFold-2's `recycling_steps`. The feature stages are built once, so the
  value belongs in `FoldingEngineSpec.runtime_args`.

An override reaches the engine that the request's row reaches. A `Cascade` step
that runs on the previous step's payload keeps its own `runtime_args`.

## Data collectors

A workflow can fetch external inputs on demand before `prep_stages` run.
Each entry in `WorkflowConfig.collectors` is a serializable `CollectorSpec`
that runs in order inside a single `CollectorStage`. When `collectors` is
empty or `stages.collector` is `False`, `build_workflow` adds no collector
stage. For step-by-step setup of MSA Search NIM, ColabFold, template cutoffs,
and error policies, refer to
[Fill MSAs and Templates with Collectors](../advanced/collect-inputs.md).

```python
from bionemo_ir.experimental.workflows import WorkflowConfig, build_workflow

config = WorkflowConfig.model_validate(
    {
        "engine": {"family": "folding", "model_source": "boltz-2"},
        "collectors": [
            {"kind": "msa", "source": "colabfold"},
            {"kind": "templates", "source": "colabfold", "max_templates": 4},
        ],
        "stages": {
            "collector": {"cache_dir": "/tmp/bioir-cache", "max_concurrency": 8}
        },
        "execution": {"backend": "pipelined"},
    }
)
```

Two built-in collectors ship with the runtime:

- `"msa"` (`MsaCollectorSpec`): fills missing unpaired and paired protein MSAs
  without replacing alignments the caller supplied. Its `source` accepts
  `"msa_nim"` (default, NVIDIA MSA Search NIM reading `NGC_API_KEY`),
  `"colabfold"` (MMseqs2 ColabFold API), or any source registered with
  `register_msa_source`.
- `"templates"` (`TemplateCollectorSpec`): searches for template PDB chains
  (default `source="colabfold"` or any source registered with
  `register_template_source`) and downloads mmCIF files from RCSB (or a custom
  mirror in `structures`). Set `max_template_date` to drop structures released
  after a benchmark cutoff.

Every collector runs under the same stage rules across `inline`, `pipelined`,
and `ray` backends:

- **Deduplication and coalescing**: `CollectorStageUDF` plans all rows in a
  window together, deduplicates identical `CollectJob(kind, key)` lookups, and
  coalesces concurrent threads requesting the same job.
- **Windowed streaming**: on `pipelined`, `PipelinedSerialProcessor` runs
  `CollectorStage` over windows of `stages.collector.batch_size` (default `32`)
  and streams each finished row into `prep -> model -> post` immediately,
  overlapping network waits with GPU execution while preserving request order.
  On `ray`, `CollectorStage` keeps its own `batch_size` instead of inheriting
  `execution.batch_size=1`.
- **Codec-aware caching**: when `stages.collector.cache_dir` is set, results
  are stored atomically under a SHA-256 key derived from the collector name,
  `cache_identity()`, and `CollectJob`. Unpaired MSAs store raw text
  (`TEXT_CODEC`), while structured results use `JSON_CODEC` or `BYTES_CODEC`.
- **Shared worker store**: `CollectorContext.shared` (`SharedStore`) lets
  collectors in the same worker share bounded in-memory data. When both
  `"msa"` and `"templates"` use `"colabfold"`, one `/ticket/msa` download
  serves both without submitting a second ticket.
- **Error isolation**: a setup or authentication failure (missing API key or
  HTTP 401/403/404/405/407) always fails the affected row, bypassing `on_error`
  fallbacks (`"query_only"` or `"skip"`), and failed or mismatched replies are
  never cached.

## Processor adapters

A `ProcessorAdapter` supplies what is specific to one domain (`prep -> model ->
post`), so the runtime needs none of it. On the driver it declares each engine's
capabilities, validates the configuration, builds `prep_stages` and
`post_stages`, and provides an `EngineBinding` for the model slot. On each
engine worker it creates engines and maps every row to a task and the program's
result back to a row. An adapter registers itself with `register_adapter` under
the name that `engine.family` / `WorkflowConfig.adapter` uses, and `adapters()`
lists the known names.

The base adapter packs a program's result into a row, whatever the number of
kept candidates. `__candidates__` lists every one as a
`{candidate_id, payload, metrics, provenance, conditioning}` entry (the method
`candidate_entry` builds one, for a stage that writes a row of its own), the
first candidate's payload also sits at the top level of the row where a writer
reads it, and the row carries `__considered__`, the candidates'
`__conditioning__` and the set's `info` as `__info__`. A stage passes these
columns on when it does not write them itself, and `Workflow.run` reads them
back through `from_row`, the inverse of the packing, so a candidate keeps its
id, metrics, provenance and conditioning. Its `unpack_candidates` fills
`Task.candidates` for a row that lists candidates, which is what a `Rescore`
step reads. A row of one candidate is also its own payload: what a writer adds
to the row reaches `Candidate.payload`, and what it leaves out stays.

The flat writers, the folding and scoring writers, hand Ray Arrow columns only,
which cannot hold the payloads of a candidate list or a conditioning record.
They keep what a replay needs as scalar columns of the first candidate:
`random_seed` (the seed of the run), `rng_mode` (how its plan drew) and
`sampling_seed` (the seed the engine ran under), named by
`bionemo_ir.data.columns` and `PROVENANCE_COLUMNS`. `from_row` reads them back
as the candidate's `provenance["seed"]`, `["rng_mode"]` and `["sampling_seed"]`.
A flat row has no conditioning record, so its candidate has none.

The folding writer writes every structure the program kept. With the
[default file names](#per-sample-files), a request that kept
one is named after it (`<id>.<ext>` and `<id>_scores.json`), whatever the id of
its candidate. One that kept several gets a directory, best first:
`<id>/<candidate id>.<ext>` and `<id>/<candidate id>_scores.json`, each file
what a lone write of that structure produces. The writer refuses candidates that
repeat an id. The row keeps the first candidate's columns on top and, for two or
more, adds `__candidates__` as a JSON string with one
`{candidate_id, provenance, payload}` entry per structure, where the payload
holds the columns of a lone row (`output_path`, `output_paths`, `format`,
`output_raw`, `scores`, `__program_metrics__`). `Workflow.run` hands back one
candidate for each. Changing `keep` moves a request's files between the two
layouts and leaves the old ones where they were. How many structures a request
keeps is the program's decision ([Folding](#folding)).

## Oracles

`WorkflowOracle` implements the [`OracleProvider`](oracles.md) contract over a
folding workflow, so a search or evaluation loop can refold its candidates with
any registered folding model. Pass a `WorkflowConfig` to have the provider build
and own the workflow, or a built `Workflow` to share one.

```python
from bionemo_ir.experimental.workflows import ExecutionSpec, WorkflowConfig
from bionemo_ir.experimental.workflows.tasks.folding import FoldingEngineSpec, WorkflowOracle

config = WorkflowConfig(
    engine=FoldingEngineSpec(model_source="boltz-2"),
    execution=ExecutionSpec(backend="inline"),
)
with WorkflowOracle(config) as oracle:
    responses = oracle.evaluate(requests)
```

Each request becomes one pipeline request. The provider uses the request's
`input_request` when it has one. Otherwise it builds one protein chain per
source chain from the resolved structure, with a query-only MSA, because a
design has no alignment. A request it cannot build, such as a DNA chain under
the default builder, is `UNSUPPORTED`. A request the workflow fails on is
`FAILED` with the pipeline's error, because the provider runs its workflow with
`should_continue_on_error`. A successful response carries the numeric scores as
`metrics`, the output row as `output` and any written files as `artifacts`.

To rank a program's candidates with this or any other provider inside
`WorkflowConfig`, pass `OracleScorerSpec(provider=WorkflowOracle(config), ...)`,
or wrap it directly in `OracleScorer`; refer to
[Custom structure oracles](oracles.md#use-in-a-workflow-program). `as_scorer`
and `WorkflowScorerSpec` remain the direct route when each candidate maps to a
pipeline request without needing a resolved structure.

## Metrics providers

A `MetricsProvider` computes metrics for a batch of candidates in the caller's
process. It shares the `BatchProvider` lifecycle and batch validation with
`OracleProvider`; refer to
[Oracles — Provider contract](oracles.md#provider-contract). `MetricsRequest`
carries a candidate's structure, optional reference structure, sequence,
C-alpha coordinates, conditioning record and the metrics it has so far, so a
metric need not convert them into a protein-only vocabulary and a provider that
refines only its best candidates can rank its batch.

A candidate a provider could not score carries no metrics, so selectors rank it
last. Its provenance says why: `{name}.status` (`failed`, `timeout`, `skipped`
or `unsupported`) and, when the provider gave one, `{name}.error`.

A metrics provider runs standalone
(`with provider: provider.evaluate(requests)`) or inside any workflow program
through `MetricsScorer` and `MetricsScorerSpec`:

- **Built-in default:** `MetricsScorerSpec(provider="design")` resolves
  `DesignMetricsProvider` from the metrics-provider registry
  (`metrics_providers()`), so the workflow configuration stays
  JSON-serializable.
- **Selecting design metrics.** Set `provider_kwargs["families"]` to the
  families to measure. The default is `["structure", "reference"]`. Select
  `sequence`, `secondary_structure`, `hotspot` or `centroid` to evaluate
  condition annotations. `secondary_structure` also reports the distribution for
  the chain of interest. `interchain_interactions` and `rasa` use AtomWorks and
  omit unavailable values. `local` includes finite values from the candidate's
  `local_metrics`, which take precedence on a name collision. An empty list
  selects no metrics.

  The optional `structure_metric_names` mapping selects and renames keys from
  `structure` and `reference`. Other families keep their names. This example
  publishes `length` alongside sequence adherence metrics. The same options work
  in a workflow and in a direct call on a single structure.

  ```python
  from bionemo_ir.experimental.workflows import MetricsScorerSpec
  from bionemo_ir.experimental.workflows.tasks.design import DesignMetricsProvider

  options = {
      "families": ["structure", "sequence"],
      "structure_metric_names": {"ca_count": "length"},
  }
  scorer = MetricsScorerSpec(provider="design", provider_kwargs=options)
  provider = DesignMetricsProvider(**options)
  metrics = provider.measure(structure)
  ```

  Translate application tags into families in the caller. To control which local
  values the provider receives, select `local` and pass a filtered mapping to
  `measure(..., local=...)`. In a workflow, a custom
  `MetricsScorerSpec.to_request` can supply that mapping in
  `MetricsRequest.metadata["local_metrics"]`.
- **Custom batch provider:** subclass `MetricsProvider` and implement `name`
  and `run(requests) -> Sequence[MetricsResponse]`, with optional `setup()` and
  `teardown()` hooks for GPU buffers, forcefield tables, or external clients.
  A provider runs in-process by default, so it scores both rollouts and
  `lookahead=False` beam checkpoints. A provider that crosses a process or
  service boundary sets `resources = ResourceProfile(external_process=True)`.
- **Quick custom function:** wrap a batch callable with
  `CallableMetricsProvider(name, fn)` or a single-request callable with
  `CallableMetricsProvider.per_request(name, fn)`.
  `examples/programs/design_samples.py` wraps a `hydrophobic_fraction`
  function this way.
- **Composition and registration:** combine several providers under one
  lifecycle with `CompositeMetricsProvider`, or register a provider by name with
  `@register_metrics_provider("my_metrics")` so YAML and JSON configs can
  reference `MetricsScorerSpec(provider="my_metrics")`. Set `refine=True` when
  a provider returns a relaxed or modified structure on
  `MetricsResponse.output`.

```python
from collections.abc import Sequence

from bionemo_ir.data.schemas import MetricsRequest, MetricsResponse, ProviderStatus
from bionemo_ir.experimental.workflows import MetricsProvider, MetricsScorerSpec


class CustomEnergyProvider(MetricsProvider):
    name = "custom_energy"

    def run(self, requests: Sequence[MetricsRequest]) -> Sequence[MetricsResponse]:
        return [
            MetricsResponse(req.request_id, ProviderStatus.OK, metrics={"score": 0.0})
            for req in requests
        ]


scorers = {
    "design": MetricsScorerSpec(provider="design"),
    "energy": MetricsScorerSpec(provider=CustomEnergyProvider()),
}
```

## Random numbers

A program takes every random context from an `RngPlan`, one context per key it
documents, such as `(task_id, member)` for each `BestOfN` member. The plan's
mode decides what a key means:

- `RngPlan.compat(ctx)` returns the one shared context whatever the key, so
  draws follow the program's documented order. A parity gate against a
  reference implementation uses this mode.
- `RngPlan.keyed(seed)` returns a fresh context per key, seeded from the root
  seed and the key. A result then depends on its key only, not on the order or
  batching of tasks, and one member can be replayed alone: a keyed `SinglePass`
  reproduces `BestOfN`'s first member.

`NULL_PLAN` is compat mode over `NULL_CONTEXT`, the context that draws nothing.
An engine handed it keeps the randomness its input carries, such as a request's
own sampling seed. The program stage gives it to a program that draws nothing,
except where a request's seed keys the plan (below). Each program's docstring
lists its draws. Tests pin the compat order and check that keyed draws keep the
distribution of compat draws.

Every request has a seed, chosen in this order: the entry of
`Workflow.run(requests, random_seeds=...)` for the request; the `seed` the
request carries itself (`ProcessorAdapter.record_seed`, which reads a mapping's
or an object's `seed` the way `record_id` reads `input_id`); the default seed
its configuration pins (folding: `init_context={"random_seed": N}` on the
feature generator stage, through `ProcessorAdapter.configured_seed`); and
otherwise a fresh seed drawn from the operating system, so unseeded runs differ
from run to run, and a cache keyed on the seed, such as OpenFold-3's conformer
cache, no longer hits across unseeded requests: pin the seed to keep reusing it.
A replay passes the first, so it wins over a request that carries a seed of its
own.

The seed sits in the row's `random_seed` column, and a row that reaches a stage
without one (a caller of `as_processor`) is seeded by the first stage that needs
it (`ProcessorAdapter.request_seed`, `ensure_seed`). A request's seed is its
`__sampling_seed` column or, failing that, its `random_seed`. The adapter's
`rng_plan` turns it into a plan:

- A program that needs `context_rng` always gets a plan rooted at the seed. One
  that draws nothing gets a plan rooted at it too, so a keyed `SinglePass`
  replays `BestOfN`'s first member, unless the domain's engine reads the
  request's own seed from its row, as folding and scoring do: it sets
  `ProcessorAdapter.seed_keys_plan = False` and gets `NULL_PLAN`.
- The model slot's `EngineBinding.engine_args` choose the mode
  (`rng_mode`: `keyed` or `compat`) and the generators' `device`.
  `RngPlan.for_seed(seed, mode, device)` builds the same plan by hand.

The program stage gives the task the seed its run is rooted at and how its plan
draws (`ProcessorAdapter.run_provenance`), and the program copies both onto
every candidate it names: `provenance["seed"]` and `provenance["rng_mode"]`
(`SEED_PROVENANCE`, `RNG_MODE_PROVENANCE`, and `Candidate.seed` reads the seed).
A scorer inside the run therefore sees them, and a cascade step after the first
inherits them from its origin task. A key that the engine set itself wins. Under
`NULL_PLAN` the task records the request's seed and no mode. A drawn seed is
recorded like a given one, so running the request again with
`random_seeds=[candidate.seed]` reproduces the candidate on the same hardware. A
replay reads both back, because the seed alone does not say how the keys derive
from it. `EngineScorer` keys the draws of each evaluation on the candidate's
`seed`, the scorer's name and the candidate's request id, and puts the seed in
the batch as `random_seed` when the batch names none, so a score engine whose
model or featurizer draws gives the same metrics for the same candidate under
any process seed; a candidate without a seed is evaluated under `NULL_CONTEXT`.
`WorkflowScorer` runs each request under the seed of its candidate, and
`WorkflowOracle` refolds an `OracleRequest` under its `seed` (`OracleScorer`
fills it from the candidate), so a refold is replayable.

A model's featurizer runs before the engine, and the pipelined backend
prepares the next request while the engine samples. A featurizer therefore
draws from the request's seed, not from a process-global stream. The design and
scoring readers call `featurizer(item, example_id, context=context)`, where
`context` is `{"random_seed": seed}`, the request's seed, so two featurizations
of one request agree and a drawn seed reaches the featurizer. `DesignEngine`
featurizes a structure it is handed directly without a context when its batch
names no seed, since an engine outside a workflow has no request to take one
from.

### Engines that draw from the process

Code written against `torch.randn`, `np.random` or `random` draws from the
process, and so do the dropout masks inside a network. A plan cannot key those
draws, and without a bridge the same keyed seed gives different results under
two process seeds. An engine that wraps such code runs it in `global_streams`:

```python
from bionemo_ir.experimental.workflows import global_streams

def advance(self, prepared, state, segment, ctx):
    with global_streams(ctx):
        return self._upstream_step(prepared, state, segment)
```

While the block runs, Python's `random`, NumPy's global stream, torch's default
CPU generator and the default generator of the context's device draw from the
context's streams. They are seeded the way `seed_everything(ctx.seed)` seeds
the globals, so a reference implementation that seeds its globals with a seed is
reproduced draw for draw. On exit the advanced streams go back to the context,
which a second block continues, and the process state is restored. Under
`NULL_CONTEXT` the block changes nothing.

`context_streams(ctx)` gives the same streams without touching the process:
`.torch(device)` (the context's own generator on its device), `.numpy()` and
`.python()`. Use it when the code takes a generator argument. `cuda` and
`cuda:0` name one device, as `cpu` and `cpu:0` do, so the spelling of a device
never starts a second stream. `NULL_CONTEXT` draws nothing and is shared by the
process, so it owns no streams and `context_streams` refuses it.

A block reaches Python's `random`, NumPy's global stream and torch's default
generators. It cannot reach a generator that seeds itself from the operating
system: `np.random.default_rng()` without a seed, `random.SystemRandom`,
`secrets`, `os.urandom`, or a library that draws entropy inside the call. Seed
those from the context yourself, for example
`np.random.default_rng(context_streams(ctx).python().getrandbits(64))`.
A bare context for an engine-level call is
`RngPlan.for_seed(seed, "compat", device).shared`.

A block opened on a context that already has one open draws on the outer block's
streams and changes nothing, so an engine may open a block inside its caller's.
The swap is process-wide, so blocks serialize on a lock, and a thread that draws
from the globals outside a block is not protected. The default `pipelined`
backend runs the CPU stages on threads beside the engine, so a featurizer that
draws from the globals while a block is open would draw from the context's
streams: seed it from the request instead (above). Saving and restoring the four
states costs about 0.3 ms, so wrap a segment, not each layer. Do not capture a
CUDA graph inside one.

### What replay needs

A keyed run replays only an engine that is deterministic given its streams:

- CUDA scatter and `index_add_` reductions are atomic, so two runs of one seed
  can differ until `torch.use_deterministic_algorithms(True)` is on.
- A constant estimated by Monte Carlo at import time differs per process, which
  breaks a replay on another Ray worker.
- An engine that integrates in chunks drawing from one shared stream cannot cut
  its plan anywhere. Keep the chunk draw order only when parity with a reference
  needs it, and say so in its docstring.

## Example

```python
from bionemo_ir.experimental.workflows import BestOfN, HeadScorer, RngPlan, Task

program = BestOfN(n=8, metric="confidence")
sets = program.run(
    [Task("input_0", batch)],
    engine,  # any Engine whose capabilities include context_rng
    {"confidence": HeadScorer("plddt", "confidence")},
    RngPlan.keyed(seed=0),
)
best = sets[0].candidates[0]
```

## Extending the runtime

Every piece below registers at import, with no edit to BioIR. Put the
registrations in one module (a plugin) so that a configuration can name it
([Plugins](#plugins)).

### Writing an engine

Subclass the kind that fits, implement its calls, and declare `Capabilities`.
Keep every value that changes during sampling inside the state object: a value
held on the engine itself is shared by every branch and breaks `branchable`.
`check_engine` in `bionemo_ir.experimental.workflows.conformance` checks the
rest, which no type checker sees:

```python
from bionemo_ir.experimental.workflows.conformance import check_engine

check_engine(lambda: MyEngine(model), Task("t", batch))
```

It runs the checks that the declared capabilities enable, on CPU, from noise,
under keyed contexts of its own. A plan cut at any step resumes to the result of
an uncut one. `advance` leaves its input state alone. A clone and a `select`
share no storage with their source. `InitMode.rows` is honored. A read-out holds
unique candidates that own their storage. A keyed context replays under any
process seeds, and `context_rng` is declared exactly when the seed matters.
Results must match bitwise; `rtol` and `atol` allow a tolerance for an engine
whose float sums depend on where a plan is cut. `device` puts the contexts'
generators where the engine's model draws (CUDA for a model that draws there). A
decoder whose result for a row depends on the other rows of its batch (a batch
norm, a row-dependent padding) fails `select_semantics`, which selects as many
rows as the state holds and compares each read-out row with its read-out in the
whole batch: pass `skip=["select_semantics"]` or a tolerance. One
`ConformanceError` names every failed check, and an exception inside a check
counts as a failure of it, so `pytest.raises(ConformanceError)` also passes for
an engine that crashes: match the check's name. The toy engines in
`tests/experimental/workflows`, whose states are Euclidean, manifold-valued (a
rotation and a torsion) and phase-space-valued (positions and velocities), show
states that are not plain tensors.

- Draw from the context a program passes, or wrap upstream code that draws from
  the process in [`global_streams`](#engines-that-draw-from-the-process).
- Compute what stays fixed for an input in `prepare`, once, and carry it in the
  prepared object. A trunk that every segment reuses belongs there, not in a
  cache on the model.
- Hold several members in one state when the model batches them
  ([Rows](#rows)), and read one candidate out per row.
- Say what the engine cannot do. A folding model that samples inside one
  `forward` declares no `segmentable` and no `branchable`, and
  `check_capabilities` refuses a search before any weights load.

### Writing a program

A program is a `Program` subclass with a spec, so that a configuration can name
it. Declare `requires`, implement `run`, and register the spec:

```python
from typing import Literal

from bionemo_ir.experimental.workflows import (
    CandidateSet,
    Capabilities,
    InitMode,
    Program,
    ProgramSpecBase,
    Segment,
    apply_scorers,
    lineage,
    register_program_spec,
    resolve_engine,
)


class Repeat(Program):
    requires = Capabilities(context_rng=True)

    def __init__(self, times):
        self.times = times

    def run(self, tasks, engines, scorers, rng):
        engine = resolve_engine(engines)
        results = []
        for task in tasks:
            prepared = engine.prepare(task.batch)
            members = []
            for member in range(self.times):
                ctx = rng.context(task.task_id, member)
                state = engine.init_state(prepared, InitMode("noise"), ctx)
                state = engine.advance(prepared, state, Segment(0, engine.plan(task).num_steps), ctx)
                members += lineage(task, str(member), engine.readout(prepared, state), {"member": member})
            results.append(CandidateSet(task.task_id, apply_scorers(members, scorers)))
        return results


@register_program_spec
class RepeatSpec(ProgramSpecBase):
    kind: Literal["repeat"] = "repeat"
    times: int

    def build(self):
        return Repeat(self.times)
```

A configuration then says `{"program": {"kind": "repeat", "times": 3}}`. The
spec validates, dumps and loads like a shipped one, and nests inside `Cascade`
and `Rounds` specs. A spec declares its `kind` as a `Literal` string with that
string as its default, implements `build`, and holds that kind alone.
Registration is per process, so a worker that loads a dumped configuration needs
the plugin that registered it.

A spec may extend a shipped one. It declares its own `kind`, adds fields, and
builds on the parent's `build`, so it restates nothing:

```python
@register_program_spec
class StagedCascadeSpec(CascadeSpec):
    kind: Literal["staged_cascade"] = "staged_cascade"
    store_dir: str | None = None

    def build(self):
        return StagedCascade(super().build().steps, self.store_dir)
```

Use `NonBoolInt` for an integer field that must refuse `True` and `False`.

- Name candidates with `lineage` (or `assign_task`) and score them with
  `apply_scorers` or `score_groups`, so ids, metrics and the run's provenance
  (its seed) follow the shipped convention; a candidate built any other way
  records no seed.
- Take every random context from the plan, one key per draw you document.
- A program that acts at chosen steps checks them with `check_steps(steps,
  name=..., minimum=...)`, which `BeamSearch` and `PopulationSearch` use, so a
  bad list is refused in the same words.
- A search or a funnel that needs the engine per step declares
  `requires_engines`. A program that needs no engine sets
  `requires_engines = {}`, as `Rescore` does.

### Selecting across requests

A workflow runs its program once per request, so no program inside it sees two
requests. To keep the best candidates of a whole run, pool what `Workflow.run`
returns and run a zero-engine program once:

```python
sets = workflow.run(requests)                      # one CandidateSet per request
pool = [c for s in sets for c in s.candidates]     # each carries its task_id
(final,) = MyFilter(budget=30).run(
    [Task("run", candidates=pool)], None, {}, RngPlan.keyed(0)
)
```

- `MyFilter` is a `Program` with `requires = Capabilities()` and
  `requires_engines = {}`, as `Rescore` has. It reads `task.candidates` and
  returns `CandidateSet(task_id, kept, considered=len(pool))`.
- Candidate ids repeat across requests. Key files and tables by
  `Candidate.request_id`, which is `{task_id}_{id}`.
- A request that failed gives an empty set with an `error`: list those before
  you reduce.
- A step of a `Cascade` sees one request's pool. Use that for a per-request
  filter, such as a pool read from a run directory.
- To summarize instead of select, return the members and one summary candidate
  whose `provenance["kind"]` says so.
- Register the program with `register_program_spec`, so that a configuration
  names it and it nests in a `Cascade`.

The runtime has no workflow-level reduce and no selector over sets. A reduce
built on `Workflow.run` would hold every set in the driver, which a run of
millions of candidates cannot; it needs streamed results and a partial reduce
on each worker first.

### Writing an adapter

Most models need none. A model registers a factory with its task's registry
([below](#registering-a-model-without-an-adapter)), and the shipped adapter of
that task runs it. Write an adapter when the request, the prep stages or the
output of a domain differ. Subclass `ProcessorAdapter` and implement
`capabilities`, `engine_binding` and `create_engine`; override the rest only
where the domain differs:

- `prep_stages` and `post_stages` build the stages before and after the model
  slot. `StagesSpec` validates a stage section for you: declare `stage_configs`
  (section name to config class) and `required_stages` on the subclass, and an
  override a stage does not have is an error that names it.
- `to_task` maps a row to the `Task` a program runs. The base carries the row's
  `__conditioning__` as `Task.conditioning`, which a scorer later reads as the
  target, and the candidates the row lists as `Task.candidates`. Override it to
  build the task's batch another way.
- `rng_plan` is the base's ([Random numbers](#random-numbers)). Set
  `seed_keys_plan = False` only when the engine reads the request's seed itself.
- `to_row` packs a result as [Processor adapters](#processor-adapters)
  describes, and the base does it for every domain. Override
  `row_fields(result, entries)` for the columns a writer or `result_metrics`
  reads, `entry_metrics` when a candidate's metrics need more than
  `Candidate.metrics`, `timing_key` to name the model slot's timing and
  `model_seconds` when the engine times itself.
- `record_id` returns the id of a request: a mapping or an object with an
  `input_id`. A request schema is the adapter's own, and a mapping reaches the
  featurizer as it is. `record_seed` returns the integer `seed` a request
  carries, or `None`, and `configured_seed(config)` the default seed a
  configuration pins; `Workflow.run` ranks them after the caller's seed
  ([Random numbers](#random-numbers)).
- `request_overrides` lists the names `Workflow.run(..., overrides=...)` takes
  ([Per-request settings](#per-request-settings)), and `override_columns(config,
  overrides)` validates one request's and returns the row columns that carry
  them. A stage that replaces its row keeps `OVERRIDE_COLUMNS` (in
  `bionemo_ir.data.columns`) as it keeps the result columns; list one in
  `carried_override_columns` when a stage after the model slot reads it. An
  engine reads its `runtime_args` with `row_runtime_args(row)` from
  `bionemo_ir.experimental.workflows.overrides`.
- `validate_engine(engine)` rejects an engine configuration the adapter cannot
  run. `WorkflowConfig` calls it for every engine, each on the adapter of its
  own family, and `EngineScorerSpec` calls it for the engine it wraps.
- `validate(engine, program, ...)` rejects a workflow the adapter cannot run. It
  receives the primary engine, or `None` for a program that drives no engine,
  such as `Rescore`, and returns then, since the configuration itself rejects a
  program that needs an engine and has none.

`resolve_device`, `cpu_stage_defaults`, `engine_stage_binding` (the model slot's
Ray resources, from the `device` in its engine arguments),
`coerce_capabilities`, `factory_hook` and `StageConfigBase` are the helpers the
shipped adapters share. A stage is a `StatefulStage` that runs a
`StatefulStageUDF`, with `EngineStageConfig`, `resolve_stage_config` and
`build_cpu_stage_map_kwargs` to size it; all are exported.
`tests/experimental/workflows/test_runtime.py` shows adapters built around toy
engines.

### Registering a model without an adapter

A model registers a factory with the registry of its task, and the shipped
adapter of that task calls the factory's hooks. Every built-in factory under
`bionemo_ir/models/*/factory.py` subclasses `ModelComponentsFactory`. An
out-of-tree model registers from a [plugin](#plugins) by subclassing
`ModelComponentsFactory` or supplying a duck-typed class. Every hook is
optional unless noted.

A design model uses `GenerativeRegistry.register_factory`:

- `get_supported_model_names()` (required): the names the factory serves. One
  factory may serve several names.
- `create_model(*, engine_kwargs, runtime_args, device, model_source)`: builds
  the model. `model_source` is the name that was asked for, so one factory can
  tell its checkpoints apart. No other hook receives it.
- `capabilities(engine_kwargs, runtime_args)`: an engine's capabilities, as a
  `Capabilities` or a mapping, before any weights load.
- `validate_args(engine_kwargs, runtime_args)`: rejects a bad configuration
  when it validates.
- `get_featurizer(engine_kwargs, runtime_args)`: returns
  `featurizer(item, example_id, *, context=None)`
  ([Random numbers](#random-numbers)).
- `build_postprocessor(*, engine_kwargs, runtime_args)`.
- `get_engine_class()`: an engine class that replaces the task's, built with
  the task engine's constructor arguments, for a model whose engine differs from
  the task's beyond what the hooks above express (a trunk computed in `prepare`,
  say). A model whose state holds rows needs none: it takes `rows` in
  `sample_reference` and may define `split_rows` ([Rows](#rows)). Only a model
  outside the tree can name an engine class, because stable code, which
  includes every model package, imports no workflow task.

A scoring model uses `ScoringRegistry.register_factory`, with the same
`get_supported_model_names`, `capabilities`, `validate_args`, `get_featurizer`
and `get_engine_class`, and these differences:

- `create_model(*, engine_kwargs, device, model_source)` takes no
  `runtime_args`.
- `get_postprocessor()` returns the postprocessor class, and
  `get_default_runtime_args()` the runtime arguments it fills in.

A folding model uses `ModelRegistry.register_factory` with a
`ModelComponentsFactory`. It implements `get_model_class`, `get_tokenizer`,
`get_feature_factory` and `get_postprocessor`, and may add
`get_default_runtime_args`, `validate_runtime_args`, `vocabulary_family`
([below](#a-derived-folding-model)) and `get_engine_class`. The postprocessor of
a model that computes several samples in one forward also defines
`samples(batch, output)`, the folding output of every sample, best first
(`samples(...)[0]` equals the call), which `all_samples` reads; a subclass that
overrides `__call__` overrides `samples` too.

### A derived folding model

A fine-tune or a retrained variant of a shipped folding model reuses its
tokenizer, features and postprocessor. Under its own name it also needs:

- `vocabulary_family` on its factory: the shipped model whose residue and atom
  vocabulary it shares. The vocabulary otherwise follows the model name.
- `bionemo_ir.hubs.local.register_checkpoint(name, LocalCheckpoint(...))`: the
  environment variable and layout of its checkpoint.
- `bionemo_ir.hubs.metadata.register_metadata(name, files)`: the metadata
  files its data pipeline reads. Metadata is not inherited, so a name without
  files gets none: register them even when they equal the base model's.

### Writing a collector

Subclass `Collector` and `CollectorSpecBase`, then decorate the spec with
`register_collector_spec` inside a plugin module named in
`WorkflowConfig.plugins`:

```python
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from bionemo_ir.experimental.workflows import (
    CollectJob,
    Collector,
    CollectorContext,
    CollectorSpecBase,
    register_collector_spec,
)


class LigandDbCollector(Collector):
    name = "ligand_db"

    def __init__(self, endpoint: str) -> None:
        self.endpoint = endpoint

    def setup(self, context: CollectorContext) -> None:
        self._shared = context.shared

    def cache_identity(self) -> Mapping[str, Any]:
        return {"endpoint": self.endpoint}

    def plan(self, record: Any) -> Sequence[CollectJob]:
        code = record.get("ligand_id") if isinstance(record, Mapping) else None
        return [CollectJob("smiles", code)] if code else ()

    def fetch(self, job: CollectJob) -> str:
        return lookup_smiles(self.endpoint, str(job.key))

    def apply(self, record: Any, results: Mapping[CollectJob, Any | Exception]) -> Any:
        code = record.get("ligand_id")
        if code:
            result = results[CollectJob("smiles", code)]
            if isinstance(result, Exception):
                raise result
            record["smiles"] = result
        return record


@register_collector_spec
class LigandDbSpec(CollectorSpecBase):
    kind: Literal["ligand_db"] = "ligand_db"
    endpoint: str

    def build(self) -> Collector:
        return LigandDbCollector(self.endpoint)
```

Override `afetch_batch(jobs, *, max_concurrency, limiter=None)` instead of
`fetch(job)` when a backend supports bulk queries or native async I/O, and
acquire `limiter` around each concurrent remote operation so overlapping batches
share the worker concurrency cap. To swap only the search
server behind BioIR's built-in `"msa"` or `"templates"` collectors without
rewriting polymer logic, register a `MsaSourceSpecBase` with
`register_msa_source` or a `TemplateSourceSpecBase` with
`register_template_source`.

### Plugins

A plugin is a module that registers what a model, collector, or program needs
when it is imported: factories, adapters, collector specs, collector source
specs, program specs, task mappers and metrics providers.
`WorkflowConfig.plugins` lists them. The configuration imports them before it
resolves its adapter, collectors, program kind and providers, so a scorer spec
built in Python may name a provider a plugin registers, and a stage UDF imports
them in the process that constructs it, whether that is a Ray worker or a
pipelined process worker. An entry names a module, not a path: the module must
be importable where it loads (`PYTHONPATH`, an installed package, or a Ray
`worker_process_setup_hook` that sets `sys.path`). Registration is per process,
so a configuration dumped to a file loads only where its plugin is importable.

Importing a plugin runs its code, so a configuration file that names plugins is
as trusted as a script: load one only from a source you trust. Every stage
worker imports the plugin, so keep the import light: register the factory and
spec at import, and import the model, its dependencies and upstream code inside
`create_model` and `create_engine`. A plugin that imports a heavy stack at the
top (6 to 16 seconds measured for three of them) pays it once per worker.

### A model that needs a new task

Add a task package under `workflows/tasks` only when a second model of that task
would share it: stages, adapters, the engine contract, step arithmetic and
request schemas. A model's own schedules, vocabularies, presets, feature
builders, decode policy and restore rules stay in its model package behind its
factory.

Until a second model shares it, write the task's pieces next to the model and
register its adapter. A docking model is the example: the engine holds the poses
of a complex as the rows of one state, the reader parses a protein and a ligand,
the writer writes poses, and a confidence network scores them as a
`MetricsProvider`, which receives the whole batch of poses in one call. A
scorer that wraps a `ScoreEngine` runs one candidate per call, so a network that
needs a batch is a provider.

### What no program reads yet

`CostModel` and `ResourceProfile` are declarative. The only hint a program reads
is `ResourceProfile.external_process`, which `BeamSearch` uses to refuse an
external scorer at a checkpoint that does not roll out. No executor places or
budgets work by the others yet, so a scorer that declares `num_gpus` or
`relative_cost` is not scheduled differently.
