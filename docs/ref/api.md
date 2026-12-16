---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
{}
---

# BioNeMo Inference Runtime Python API

This is the public Python API for structure prediction with BioNeMo Inference
Runtime (BioIR). It covers the two supported ways to run a model:

1. **`build_workflow`** — parse sequences and MSAs, featurize, run inference,
   and write PDB/CIF. This is the production entry point.
2. **Model constructor + `forward`** — construct an `nn.Module`, load weights,
   and call it on a feature dict you already have.

A runnable wrapper around (1) lives at
[`examples/folding/run_demo.py`](../../examples/folding/run_demo.py).
Supported models, GPUs, and fused kernels:
[Support Matrix](support-matrix.md).

`import bionemo_ir` registers every model factory. Model packages resolve their
exports lazily, so importing one model class or building a pipeline loads only
that model's code rather than every model family.

## When to Use Which API

| Goal                                                                                              | API                                                 |
| ------------------------------------------------------------------------------------------------- | --------------------------------------------------- |
| Sequences / MSAs → PDB or CIF, including Ray multi-GPU                                            | [`build_workflow`](#build_workflow)                 |
| Inference on a feature dict you already have (custom dataloader, composing models) — not training | [Model constructor](#model-constructor-and-forward) |
| Swap a Pairformer / DiT / Evoformer in *your* architecture, or port pairwise memory optimizations | [Custom architectures](#custom-architectures)       |

Tokenizer and feature-factory objects from the registry are **pipeline specs**,
not callables. They are wired by `build_workflow`. There is no
`tokenizer(request)` / `features.generate_features(...)` helper on the public
surface; going from an [`InputRequest`](#input-requests) to a feature dict is
what the workflow processor is for.

## Input Requests

Each folding prediction takes an [`InputRequest`][inputrequest]:

```python
from bionemo_ir.data.schemas import InputRequest, MSARecord, Polymer

SEQUENCE = (
    "ACKIENIKYKGKEVESKLGSQLIDIFNDLDRAKEEYDKLSSPEFIAKFGDWINDEVERNVNEDGEPLLIQDVRQDSSKHYFFILKNGERFDLLTR"
)

request = InputRequest(
    input_id="T1031",
    polymers=[
        Polymer(
            polymer_type="protein",
            chain_id=["A1"],
            sequence=SEQUENCE,
            msas=[MSARecord(content=f">T1031\n{SEQUENCE}\n")],
            paired_msas=[],
            templates=None,
        ),
    ],
)
```

[`Polymer`][polymer] fields:

| Field          | Type                       | Meaning                                                                                                              |
| -------------- | -------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| `polymer_type` | `str`                      | `"protein"`, `"rna"`, `"dna"`, `"ccd_ligand"`, or `"smiles_ligand"`                                                  |
| `chain_id`     | `str` or `list[str]`       | 1–4 alphanumeric characters per id. A list of ids on one polymer is a homo-oligomer (same sequence, several chains)  |
| `sequence`     | `str`                      | 1-letter protein/NA sequence; CCD code or `_`-joined CCD list (`"ATP"`, `"ATP_FAD"`); or a SMILES string             |
| `msas`         | `list[MSARecord]`          | Unpaired a3m (path, inline `content`, or both)                                                                       |
| `paired_msas`  | `list[MSARecord]`          | Paired a3m, same `MSARecord` as `msas`. One file per chain; pairing is by row index (refer to the following)         |
| `templates`    | `list[Template]` or `None` | Protein-only. `format` is `"cif"` or `"pdb"`. Pass hits you have, or enable [data collectors][collectors]            |

A protein polymer without `msas`, `paired_msas`, or `templates` can populate
them automatically with optional [data collectors][collectors].

[`MSARecord`][msarecord] / [`Template`][template] take either `path` or inline
`content`, plus `format` (`"a3m"` for MSAs; `"cif"` or `"pdb"` for templates).
A `path` is read as given unless `ParserStageConfig.input_root` is set; then
the resolved path must sit under that directory. Template `chain_id` selects
which chain of a multi-chain CIF or PDB to use; `None` auto-selects.

Paired MSAs are ordinary A3M (`format="a3m"`), not CSV and not a concatenated
multi-chain alignment. Each protein polymer gets its own file covering
**that chain only**. Row 0 is the query; row *k* on every chain is one pairing
group, so the files must have the same number of records (AF2 multimer
enforces this). Example (chain A; chain B has the same headers and row
count, sequences aligned to B):

```text
>query
SNAELFNLESRVEIEKSLTQMEDVLKALQMKLWEAESKLSFATCKS
>tr1
-DKELFNLESRVEIEKSLKQMEDVLKALQTKLWEVESKLSFTSCKS
```

Lowercase letters are deletions (standard A3M). Bundled files look like
[`7sfy_0_paired.a3m`](../../examples/data/samples/heterooligomers/msas/7sfy_0_paired.a3m)
and
[`7sfy_1_paired.a3m`](../../examples/data/samples/heterooligomers/msas/7sfy_1_paired.a3m)
(one paired A3M per chain, same row count).

The declarative JSON used under `examples/data/samples/` is the same shape.
A string `msas` path is accepted by `examples/folding/run_demo.py` and resolved
relative to the JSON file; the Python schema wants `list[MSARecord]`.

```json
[
  {
    "input_id": "T1031",
    "polymers": [
      {
        "polymer_type": "protein",
        "chain_id": ["A1"],
        "sequence": "ACKIENIKYKGKEVESKLGSQLIDIFNDLDRAKEEYDKLSSPEFIAKFGDWINDEVERNVNEDGEPLLIQDVRQDSSKHYFFILKNGERFDLLTR",
        "msas": "msas/T1031.a3m",
        "paired_msas": null,
        "templates": null
      }
    ]
  }
]
```

Templates are protein-only. `format` is `"cif"` or `"pdb"`. Pass hits you
already have, or let [data collectors][collectors] fetch them. `chain_id`
selects which chain of a multi-chain CIF or PDB to use; omit it (or `null`) to
auto-select. Bundled sample:
[`T1047s1_with_template.json`](../../examples/data/samples/monomers/T1047s1_with_template.json)
with
[`8wle_A.cif`](../../examples/data/samples/monomers/templates/8wle_A.cif).

```python
from bionemo_ir.data.schemas import Template

templated = InputRequest(
    input_id="T1047s1_with_template",
    polymers=[
        Polymer(
            polymer_type="protein",
            chain_id=["A1"],
            sequence="MQKNAAHTYAISSLLVLSLTGCAWIPSTPLVQGATSAQPVPGPTPVANGSIFQSAQPINYGYQPLFEDRRPRNIGDTLTIVLQENVSASKSSSANASRDGKTNFGFDTVPRYLQGLFGNARADVEASGGNTFNGKGGANASNTFSGTLTVTVDQVLVNGNLHVVGEKQIAINQGTEFIRFSGVVNPRTISGSNTVPSTQVADARIEYVGNGYINEAQNMGWLQRFFLNLSPM",
            msas=[MSARecord(path="msa.a3m", format="a3m")],
            templates=[
                Template(path="templates/8wle_A.cif", format="cif", chain_id="A"),
            ],
        ),
    ],
)
```

```json
[
  {
    "input_id": "T1047s1_with_template",
    "polymers": [
      {
        "polymer_type": "protein",
        "chain_id": ["A1"],
        "sequence": "MQKNAAHTYAISSLLVLSLTGCAWIPSTPLVQGATSAQPVPGPTPVANGSIFQSAQPINYGYQPLFEDRRPRNIGDTLTIVLQENVSASKSSSANASRDGKTNFGFDTVPRYLQGLFGNARADVEASGGNTFNGKGGANASNTFSGTLTVTVDQVLVNGNLHVVGEKQIAINQGTEFIRFSGVVNPRTISGSNTVPSTQVADARIEYVGNGYINEAQNMGWLQRFFLNLSPM",
        "msas": "msas/T1047s1.a3m",
        "paired_msas": null,
        "templates": [
          {
            "path": "templates/8wle_A.cif",
            "format": "cif",
            "chain_id": "A"
          }
        ]
      }
    ]
  }
]
```

RNA, DNA, and ligands are Boltz-1/2, OpenFold3, and Protenix only (AF2 / OF2
are protein-only). Ligand chains carry no MSA. Nucleic-acid chains carry none
either, except Protenix RNA chains with `ProtenixConfig.use_rna_msa=True`
(off by default, as in the release). A CCD ligand
uses `polymer_type="ccd_ligand"` and a CCD code in `sequence` (`"ATP"` or
`"ATP_FAD"`). Bundled complexes:
[`examples/data/samples/rna_dna_ligand/`](../../examples/data/samples/rna_dna_ligand/).

```python
rna = InputRequest(
    input_id="rna_demo",
    polymers=[
        Polymer(
            polymer_type="rna",
            chain_id=["A"],
            sequence="UUGGGUUCCCUCACCCCAAUCAUAAAAA",
        ),
    ],
)

dna = InputRequest(
    input_id="dna_demo",
    polymers=[
        Polymer(
            polymer_type="dna",
            chain_id=["A"],
            sequence="CGTACGATCGTA",
        ),
    ],
)

# Protein + custom SMILES ligand. Protein still needs an unpaired MSA.
smiles = InputRequest(
    input_id="smiles_demo",
    polymers=[
        Polymer(
            polymer_type="protein",
            chain_id=["A"],
            sequence="MYTVKPGDTMWKIAVKYQIGISEIIAANPQIKNPNLIYPGQKINIPNILEHHHHHH",
            msas=[MSARecord(path="msa.a3m", format="a3m")],
        ),
        Polymer(
            polymer_type="smiles_ligand",
            chain_id=["B"],
            sequence="N[C@@H](Cc1ccc(O)cc1)C(=O)O",
        ),
    ],
)
```

### Modified residues and cyclic polymers

For Boltz-2, `Polymer` accepts `modifications=[{"ccd": "SEP", "position": 5}]`
and `cyclic=True` on protein, RNA and DNA chains. Positions are one-based.
The structure uses the CCD component at that position and the MSA keeps the
original letter. Boltz-2 treats MSE as methionine. It removes leaving groups
from modified residues by default. Set `metadata["drop_leaving_atoms"] = False`
to retain them. A cyclic chain sets `cyclic_period` to its length.

`Boltz2ContextGenerator` reads each alignment in full by default. To limit
the number of input rows, including the query, pass `max_msa_seqs` to the
constructor or set `metadata["max_msa_seqs"]`. The constructor argument
takes precedence. The Boltz-2 NIM defaults to 4096 input rows.
The featurizer has a separate limit of 8192 rows. `boltz-2-affinity`
ignores `max_msa_seqs` and reads the full alignment.

Templates require `trunk.use_templates_v2=True`. Otherwise the model warns
once and ignores the templates.

Boltz-2 normally reuses the GPU allocator's cached blocks between diffusion
and confidence scoring. For long inputs, set
`Boltz2Config(release_diffusion_cache=True)` to return unused blocks to the
driver before scoring. This can reduce reserved memory at the cost of an
allocator synchronization. The option has no effect during graph capture.

### Boltz-2 constraints

Boltz-2 folding and affinity scoring read the optional `constraints` list
on `InputRequest`. Use one-based residue indices for polymers and
`atom_name` for ligand atoms.

- `PocketConstraint(binder, contacts, max_distance=6.0, force=False)`: the
  `binder` chain should sit within `max_distance` angstrom of every contact.
  Each contact is `{"chain_id": "A", "residue_index": 88}` for a polymer
  residue or `{"chain_id": "B", "atom_name": "C1"}` for a ligand atom.
- `ContactConstraint(token1, token2, max_distance=6.0, force=False)`: two sites
  in the contact form above.
- `BondConstraint(atom1, atom2)`: a covalent bond between two atoms, each
  `{"chain_id": "A", "residue_index": 97, "atom_name": "SG"}`. A ligand atom
  needs no `residue_index`.

```python
from bionemo_ir.data.schemas import InputRequest, PocketConstraint, Polymer

request = InputRequest(
    input_id="pocket_demo",
    polymers=[
        Polymer(chain_id="A", sequence="ACDEFGHIK"),
        Polymer(polymer_type="ccd_ligand", chain_id="B", sequence="BNZ"),
    ],
    constraints=[
        PocketConstraint(binder="B", contacts=[{"chain_id": "A", "residue_index": r} for r in (3, 5, 7)]),
    ],
)
```

The request also accepts dictionaries such as
`{"constraint_type": "pocket", "binder": "B", "contacts": [...]}`, or the OSS
YAML shape `{"pocket": {"binder": "B", "contacts": [["A", 88]]}}`.
`InputRequest` checks the types and that every named chain is a `chain_id` of
`polymers`. Residue and atom names resolve when the structure is built, and an
unknown one fails the request with its name.

A pocket or a contact sets `contact_conditioning` and `contact_threshold`, and a
bond sets `token_bonds` and `type_bonds`, both as OSS Boltz-2 does. `force` adds
the atom pairs of the contact potential. It acts only when the engine runs with
steering (`runtime_args={"steering_args": BoltzSteeringParams()}`).
`boltz-2-affinity` applies the same constraints to its own trunk, with `force`
off because the affinity run never steers.

Same shape in JSON (`smiles_demo.json` / `R1117v2.json` in that sample
dir; there is no bundled DNA JSON — DNA is the RNA shape with ACGT):

```json
[
  {
    "input_id": "rna_demo",
    "polymers": [
      {
        "polymer_type": "rna",
        "chain_id": ["A"],
        "sequence": "UUGGGUUCCCUCACCCCAAUCAUAAAAA",
        "msas": null,
        "paired_msas": null,
        "templates": null
      }
    ]
  },
  {
    "input_id": "dna_demo",
    "polymers": [
      {
        "polymer_type": "dna",
        "chain_id": ["A"],
        "sequence": "CGTACGATCGTA",
        "msas": null,
        "paired_msas": null,
        "templates": null
      }
    ]
  },
  {
    "input_id": "smiles_demo",
    "polymers": [
      {
        "polymer_type": "protein",
        "chain_id": ["A"],
        "sequence": "MYTVKPGDTMWKIAVKYQIGISEIIAANPQIKNPNLIYPGQKINIPNILEHHHHHH",
        "msas": [{"path": "msas/T1152_0.a3m", "format": "a3m"}],
        "paired_msas": null,
        "templates": null
      },
      {
        "polymer_type": "smiles_ligand",
        "chain_id": ["B"],
        "sequence": "N[C@@H](Cc1ccc(O)cc1)C(=O)O",
        "msas": null,
        "paired_msas": null,
        "templates": null
      }
    ]
  }
]
```

Per-model coverage (monomer / MSA / templates / nucleic acids / ligands):
[support matrix — models and data pipeline](support-matrix.md#models-and-data-pipeline).

## `build_workflow`

`build_workflow(config)` in `bionemo_ir.experimental.workflows` compiles a
`WorkflowConfig` into a runnable `Workflow` backed by a five-stage pipeline,
with an optional [collector stage][collectors] in front:

```text
[Collector] → Parser → Tokenizer → Feature generator → ProgramStage (FoldingEngine) → Writer
```

`execution.backend` selects `"pipelined"` (default, overlapping CPU prep threads
with the calling GPU thread), `"inline"` (single-threaded in-process serial
execution), or `"ray"` (distributed Ray Data).

Metadata (Boltz CCD + mols) and per-model `runtime_args` are filled in
automatically if you omit them. Protenix CCD metadata resolves from local
staging only; refer to [Protenix metadata](model-weights.md#protenix-metadata).
User-supplied keys win over registry defaults.

### Hello World (Serial)

The sequence is the bundled T1031 monomer (same as
[`examples/folding/run_demo.py`](../../examples/folding/run_demo.py)). The
unpaired MSA is inlined as the query so the example runs without extra files;
pass `MSARecord(path=...)` for a real a3m. `ExecutionSpec(backend="inline")`
runs every stage sequentially in process. Other Boltz-2 `runtime_args` come
from the registry; only the sampling-step override is shown.

```python
import json

from bionemo_ir.data.schemas import InputRequest, MSARecord, Polymer
from bionemo_ir.experimental.workflows import ExecutionSpec, WorkflowConfig, build_workflow
from bionemo_ir.experimental.workflows.tasks.folding import FoldingEngineSpec, FoldingStagesSpec
from bionemo_ir.experimental.workflows.tasks.folding.stages.configs import (
    FeatureGeneratorStageConfig,
    WriterStageConfig,
)

SEQUENCE = (
    "ACKIENIKYKGKEVESKLGSQLIDIFNDLDRAKEEYDKLSSPEFIAKFGDWINDEVERNVNEDGEPLLIQDVRQDSSKHYFFILKNGERFDLLTR"
)

request = InputRequest(
    input_id="T1031",
    polymers=[
        Polymer(
            polymer_type="protein",
            chain_id=["A1"],
            sequence=SEQUENCE,
            msas=[MSARecord(content=f">T1031\n{SEQUENCE}\n")],
        )
    ],
)

config = WorkflowConfig(
    engine=FoldingEngineSpec(
        model_source="boltz-2",
        runtime_args={"num_sampling_steps": 50},
    ),
    stages=FoldingStagesSpec(
        feature_generator=FeatureGeneratorStageConfig(init_context={"random_seed": 42}),
        writer=WriterStageConfig(output_path="output", format="cif"),
    ),
    execution=ExecutionSpec(backend="inline"),
)
with build_workflow(config) as workflow:
    [result] = workflow.run([request])
row = result.candidates[0].payload
scores = json.loads(row["scores"])

print(row["output_path"])  # output/T1031.cif
print(scores["ptm"], round(sum(scores["plddt"]) / len(scores["plddt"]), 2))
```

Callers passing raw row dicts or an existing Ray `Dataset` can retrieve the
row-level processor with `workflow.as_processor()`. Each input row has:

| Key           | Required    | Meaning                                                                                                |
| ------------- | ----------- | ------------------------------------------------------------------------------------------------------ |
| `record`      | yes         | `InputRequest` — itself a `dict`, so `request["input_id"]` reads the id — or a dict with the same keys |
| `__record_id` | recommended | Becomes the output filename stem (`output/{id}.cif`)                                                   |
| `random_seed` | no          | Per-request seed passed to preprocessing hooks; overrides the stage default                            |

`SerialProcessor.__call__` takes `list[dict]` and returns `list[dict]`.

### Ray (Multi-GPU Replicas)

Ray is the recommended executor for **large inference on a GPU cluster**. Staged
`map_batches` overlaps parser / tokenizer / featurizer / writer with GPU
forwards, so pre- and post-processing latency is hidden behind the engine.
The default `"pipelined"` backend automatically overlaps CPU preparation on a
worker thread with inference on the calling thread, without Ray. Device
outputs buffer for the entire call; writer work starts after all device
batches succeed. `stage_timing_s` holds each stage's own wall time; those
values no longer add up to the request's wall time.

```python
import ray
from bionemo_ir.experimental.workflows import ExecutionSpec, WorkflowConfig, build_workflow
from bionemo_ir.experimental.workflows.tasks.folding import FoldingEngineSpec, FoldingStagesSpec
from bionemo_ir.experimental.workflows.tasks.folding.stages.configs import (
    EngineStageConfig,
    FeatureGeneratorStageConfig,
    ParallelismMode,
    ParserStageConfig,
    TokenizerStageConfig,
    WriterStageConfig,
)

config = WorkflowConfig(
    engine=FoldingEngineSpec(model_source="boltz-2"),
    stages=FoldingStagesSpec(
        parser=ParserStageConfig(compute=4),
        tokenizer=TokenizerStageConfig(compute=4, num_cpus=2),
        feature_generator=FeatureGeneratorStageConfig(
            compute=8, num_cpus=4, init_context={"random_seed": 42}
        ),
        engine=EngineStageConfig(
            parallelism_mode=ParallelismMode.REPLICA,
            compute=4,          # number of engine actors
            num_gpus=1.0,       # GPUs reserved per actor
            num_cpus=4,
        ),
        writer=WriterStageConfig(compute=4, output_path="output", format="cif"),
    ),
    execution=ExecutionSpec(backend="ray"),
)
with build_workflow(config) as workflow:  # calls ray.init() if needed
    results = workflow.run(requests)
    # Or feed an existing Ray Dataset directly:
    # out_rows = list(workflow.as_processor()(ray.data.from_items(rows)).materialize().iter_rows())
```

`EngineStageConfig.compute * num_gpus` must not exceed visible GPUs, or
`build_workflow` raises `ValueError`. When `EngineStageConfig.compute` is
omitted under Ray, BioIR sizes one engine actor per `num_gpus` across all
visible GPUs.

### `WorkflowConfig` and `FoldingEngineSpec`

`WorkflowConfig` splits model, stage, program, and execution settings cleanly.
Pass only documented fields (`extra="forbid"`).

| Section      | Key fields                                                                                | Role                                                                              |
| ------------ | ----------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| `engine`     | `model_source` (required `FoldingSupportMatrix` key)                                      | Selects registered folding model, tokenizer, and feature factory                  |
|              | `engine_kwargs` (`{}`), `runtime_args` (`{}`)                                             | Passed to `FoldingEngine` and merged over factory runtime defaults                |
|              | `compact_confidence` (`True`)                                                             | Model-specific confidence reduction; preserves pipeline scores and maps           |
|              | `all_samples` (`False`)                                                                   | Read out every diffusion sample, best first, not the best one alone               |
|              | `metadata` (`None`), `metadata_loader` (`None`)                                           | `{ccd_path, mol_dir, …}` dict or loader; auto-loaded when omitted                 |
| `collectors` | `tuple[CollectorSpec, ...]` (`()`)                                                        | Ordered collector specs (`"msa"`, `"templates"`, or plugins; [guide][collectors]) |
| `stages`     | `collector`, `parser`, `tokenizer`, `feature_generator`, `engine`, `writer`               | Stage-specific configs and Ray worker placement                                   |
| `execution`  | `backend` (`"pipelined"`, `"inline"`, `"ray"`), `prefetch` (`2`), `batch_size` (`1`)      | Executor selection and CPU stage sizing                                           |
|              | `concurrency` (`1`), `max_concurrent_batches` (`8`), `should_continue_on_error` (`False`) | Worker pool sizing and error-reporting policy                                     |
|              | `runtime_env` (`None`), `accelerator_type` (`None`), `max_pending_requests` (`None`)      | Ray runtime env, accelerator label, and per-engine queue bound                    |

`compact_confidence=True` (the pipeline default) copies the resolved model
config and sets `compact_output=True` on every supported model, keeping the
fields that the built-in postprocessor reads. Setting `compact_confidence=False`
leaves the supplied model config unchanged, and direct model constructors also
retain their raw defaults. Custom factories without a compact configuration
retain their existing behavior.

- OpenFold2 and AlphaFold2 stream PAE/TM projections and skip distogram,
  masked-MSA, and resolved heads. Multimer scores and optional TM heads retain
  their model-specific behavior.
- Boltz-1 and Boltz-2 stream PAE/PDE projections. They retain PDE, contact-based
  errors, and ligand, protein, and chain-pair TM scores.
- OpenFold3 streams PAE projections and skips PDE, distogram, and resolved
  heads. Batched confidence configurations retain raw outputs. Per-sample
  compact inference preserves coordinate-dtype quantization and pLDDT-based
  sample selection. [AF3 ranking](#af3-sample-ranking) works with compact
  outputs, but its `gpde` needs `compact_confidence=False` because it reads the
  PDE and distogram heads.
- Protenix drops trunk archives, skips unused distogram, PDE, and resolved
  heads, and omits unused chain summaries while keeping pLDDT, PAE, global
  pTM/ipTM, and clash checks for sample ranking.
- Boltz-2 affinity inherits Boltz-2 confidence reduction. Run it through the
  `scoring` adapter ([Workflows — Scoring](workflows.md#scoring)).

The streamed OF2, OF3, and Boltz paths require uncaptured inference; confidence
graph capture retains raw execution. Row projection shapes and reduction devices
can change the last bits; compact output does not promise bitwise-identical
confidence values.

`engine_kwargs` keys consumed by the folding engine:

| Key                    | Meaning                                                                                                                       |
| ---------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `config`               | Override the pretrained `BaseConfig` (otherwise `ModelCls.get_pretrained_config(model_source)`)                               |
| `accelerated_configs`  | `dict[str, AcceleratedConfig]` applied by `model.optimize(...)` at engine construction                                        |
| `profile_inference`    | If `True`, CUDA-sync around the forward and attach `model_inference_time` (seconds) on the row. Useful on serial; skip on Ray |
| `device`               | `DeviceConfig` (default `"auto"` → CUDA if available)                                                                         |
| `postprocessor_config` | Postprocessor options as a dictionary or Pydantic config                                                                      |

Stage configs (`ParserStageConfig`, `TokenizerStageConfig`,
`FeatureGeneratorStageConfig`, `EngineStageConfig`, `WriterStageConfig`) all
share `compute`, `num_cpus`, `memory`, `batch_size`, `drop_keys`. Extra fields:

- **Parser:** `input_root`. Optional directory that must contain every MSA and
  template `path`. Set this when processing paths from untrusted callers.
  Default `None` leaves local paths unrestricted for trusted CLI and library
  callers.
- **Tokenizer / feature generator:** `init_context`. Set
  `init_context={"random_seed": N}` on the **feature-generator** stage to
  provide a default seed for every row. A row-level `random_seed` overrides
  this default. The tokenizer falls back to the feature-stage context, and its
  resolved seed is carried into feature generation so both stages stay aligned.
  Built-in feature pipelines use request-owned RNGs and leave global RNG
  state untouched.
- **Writer:** `output_path`, `format` (`"pdb"`, `"cif"`, or `["pdb", "cif"]`).
- **Engine:** `parallelism_mode=ParallelismMode.REPLICA`, `num_gpus` (default
  `1.0`).

All five folding stages always run; `enabled=False` or `False` on those fields
is rejected by `FoldingStagesSpec`. The optional `collector` stage
(`CollectorStageConfig`) runs only when `WorkflowConfig.collectors` has enabled
entries and `stages.collector` is not disabled. Refer to
[Fill MSAs and Templates with Collectors][collectors].

### AF3 sample ranking

OpenFold3 ranks by mean per-atom pLDDT by default. Boltz-1 and Boltz-2 use
their native `confidence_score`. Protenix uses the `ranking_score` from its
confidence head, including any configured weights.

To apply the same AF3 scoring rule to any of these models, pass
`ranking="af3"` through the folding engine. For example, this configuration
returns all Boltz-2 samples in ranked order with their metrics.

```python
from bionemo_ir.experimental.workflows.tasks.folding import FoldingEngineSpec

engine = FoldingEngineSpec(
    model_source="boltz-2",
    runtime_args={"diffusion_samples": 3},
    engine_kwargs={"postprocessor_config": {"ranking": "af3"}},
    all_samples=True,
    keep_extras=True,
)
```

The score is `0.8 * ipTM + 0.2 * pTM - 100 * has_clash`. It omits the
disorder term. A single chain or an unavailable ipTM uses pTM alone.
A zero ipTM for a complex remains valid.

Samples with finite AF3 scores rank first, even after a clash penalty.
If the AF3 score is missing, samples with a finite mean per-token pLDDT
rank next. Clash-free samples lead this group, and higher pLDDT wins
among samples with the same clash status. Samples with neither value
rank last. Ties keep the original sample order.

With `keep_extras=True`, candidates expose the finite values of
`sample_index`, `ranking_score`, `has_clash`, and `gpde`. The zero-based
`sample_index` identifies the original diffusion sample. The contact-weighted
distance error (`gpde`) is a diagnostic and does not affect ordering.
Each model retains its own contact definition and molecule masks.

- Boltz uses `complex_pde`, which excludes padded and self pairs. Both
  confidence modes retain it along with `confidence_score`.
- OpenFold3 and Protenix require `compact_confidence=False` for gPDE.
  Compact records carry NaN, so the candidate metrics omit `gpde`.
- Protenix reuses its clash flag. It includes mixed chains that contain
  polymer atoms. OpenFold3 and Boltz require every present atom in a
  chain to belong to a polymer.

### Runtime Args

`build_workflow` starts from `get_default_runtime_args(model_source)` and
overlays `engine.runtime_args`. Only pass keys the model's `forward` accepts.

#### Boltz-1 / Boltz-2

```python
model(feed_dict, recycling_steps=3, num_sampling_steps=200,
      diffusion_samples=1, max_parallel_samples=None, steering_args=None,
      sampling_seed=None)
```

Boltz1, Boltz2, OpenFold3, and Protenix pass the resolved request seed to model
sampling. A non-`None` `runtime_args["sampling_seed"]` overrides that seed for
inference only. OpenFold3 and Protenix also use it for MSA subsampling across
recycles.

#### OpenFold3

Same Boltz-style names, mapped inside `forward`:

| `runtime_args` key   | OpenFold3 meaning                     |
| -------------------- | ------------------------------------- |
| `recycling_steps`    | `num_cycles = recycling_steps + 1`    |
| `num_sampling_steps` | `no_rollout_steps` (diffusion length) |
| `diffusion_samples`  | `no_rollout_samples`                  |

You can also pin sample count at construction:
`OpenFold3(model_name="openfold3", diffusion_samples=N)`.

#### Protenix

Same Boltz-style names; `num_cycles = recycling_steps + 1`. The pipeline
defaults are `recycling_steps=9`, `num_sampling_steps=200`, and
`diffusion_samples=5`; the writer keeps the sample with the highest ranking
score. The pipeline also sets `consume_input_features=True` with
`keep_input_features` naming the postprocessor's inputs; a direct `forward`
call may pass both the same way.

#### OpenFold2 / AlphaFold2

```python
model(feed_dict, recycling_steps=None)
```

If `recycling_steps` is omitted, the recycle count is the last axis of
`aatype` (sized `max_recycling_iters + 1` by the feature factory). Pass
`runtime_args={"recycling_steps": N}` to cap it. Do not pass Boltz sampling
keys to OpenFold2.

### CUDA Graphs

Folding models capture the computation they repeat as CUDA graph regions
and replay it, removing per-kernel launch overhead (largest win on short
sequences). Each model's `GRAPH_REGIONS` maps region roles to module paths:

- Boltz-2, OpenFold3, and Protenix (`protenix-v2`): `trunk` (one trunk
  recycle), `diffusion_module` (one denoising step), and
  `confidence_pairformer` (the confidence head's Pairformer, once per
  sample).
- Boltz-1: `diffusion_module`.
- OpenFold2 / AlphaFold2: `trunk` (embeddings, templates, extra MSA, and
  Evoformer of one recycle), from recycle 1; recycle 0 runs eagerly.

Pretrained configs carry a `graph_optimization_config` policy for every
listed region, so each region captures by default, in pipelines and in direct
model use. To run eagerly instead:

- Whole model: call `config.disable_cuda_graphs()` before constructing the
  model; a pipeline takes that config as `engine_kwargs["config"]`.
- One region: before construction, set `graph_optimization_config = None` on
  the config that holds its policy, for example Boltz-2's `config.trunk`.
- One call: run it inside `with eager_graphs():`, imported from
  `bionemo_ir._torch.graph_optimization`.
- Live model: set `model.get_submodule(model.GRAPH_REGIONS[role]).enabled`
  to `False`. An inline processor exposes its live model as
  `processor.get_stage_udf("ProgramStage").engine.model`.

```python
from bionemo_ir.models.boltz2 import Boltz2

config = Boltz2.get_pretrained_config("boltz-2")
config.disable_cuda_graphs()
engine_kwargs = {"config": config}
```

Regions key graphs by exact input shape, up to a token limit; larger inputs
run eagerly. The limit is 1024 tokens, except for a diffusion region on a
device with at least 64 GiB, where it is 2048. Token padding keeps trunk and
confidence graphs few: those regions see the token count after
[token padding](token-padding.md) to a multiple of 8, so token counts in the
same 8-token window share a graph when their other input shapes, such as MSA
depth, match. The diffusion region sees the true count, as does OpenFold2's
trunk region, which pads inside the recycle. A region captures on its first
eligible call, which takes extra time, and replays on later calls with the
same shape.
Trunk and confidence regions keep up to four shapes within an estimated 4 GiB
per region; the diffusion region keeps one. Captures are not checked against
eager output unless a policy sets `verify_capture=True`
([Configuration](config.md)). A shape whose capture fails, fails an enabled
check, or lacks free GPU memory runs eagerly. The confidence Pairformer runs
eagerly for a single-sample request and when OpenFold3's
`auxiliary_heads_config.memory_efficient_mode` is off. Regions also run eagerly
with gradients enabled or inputs off CUDA. Loading a state dict or moving the
model with `.to()` drops its graphs. Protenix releases cached graphs that cannot
serve a request's token count before allocating that request's activations.

### Outputs

The writer is the terminal stage (`update_row=False`). Each output row:

| Key                    | Type          | Meaning                                                                          |
| ---------------------- | ------------- | -------------------------------------------------------------------------------- |
| `output_path`          | `str \| None` | Path of the primary format                                                       |
| `output_paths`         | `str`         | JSON object mapping format → path, for example `'{"cif": "output/demo.cif"}'`    |
| `format`               | `str`         | Primary format                                                                   |
| `output_raw`           | `str \| None` | File contents of the primary format                                              |
| `scores`               | `str`         | JSON object. Always `json.loads(row["scores"])` before use                       |
| `__record_id`          | `str \| None` | Echo of the input id                                                             |
| `model_inference_time` | `float`       | Present when `profile_inference=True`                                            |
| `__inference_error__`  | `dict`        | `{error_msg, traceback}` when `should_continue_on_error=True` and the row failed |

`scores` holds the standard pLDDT, pTM, ipTM, PAE and maximum PAE fields.
Set `FoldingEngineSpec(keep_extras=True)` to receive model-specific outputs
such as `confidence_score` and `pde` in the candidate's `payload["extras"]`.

By default the writer saves `{id}_scores.json` next to the structure when
`output_path` is set. Use `WriterStageConfig.file_names` to customize file names
or skip this file. Use `confidence_fields` to select or rename fields in a
separate confidence summary. See
[Per-sample files](workflows.md#per-sample-files).

A workflow row adds `__considered__`, `__program_metrics__` and the seed columns
`random_seed`, `rng_mode` and `sampling_seed`. A request whose program kept
several structures (`BestOfN` with `keep` above 1) gets a directory,
`{id}/{candidate_id}.{ext}`, and `__candidates__`, a JSON list with one entry
per structure; the columns above describe the best one. The layout and the entry
fields are in [Workflows](workflows.md#processor-adapters).

### Errors

With the default `should_continue_on_error=False`, a failed forward inside
`workflow.as_processor()` or `workflow.run()` raises `ProgramStageError` from
`bionemo_ir.experimental.workflows` wrapping `FoldingPredictionError` or the
underlying model error in `__cause__`.

```python
from bionemo_ir.experimental.workflows import ProgramStageError

try:
    results = workflow.run(requests)
except ProgramStageError as exc:
    raise (exc.__cause__ or exc) from None
```

### Deprecated `build_processor` Compatibility Layer

`build_processor` and `EngineProcessorConfig` in
`bionemo_ir.pipeline.processor.engine_proc` are deprecated and emit
`DeprecationWarning` on use. Existing callers from release `0.3.0rc0` keep
working without signature changes, because `build_processor(config)` translates
`config` via `config.to_workflow_config()` and delegates to
`build_workflow(...).as_processor()`. When `executor_backend` is `None`, it
returns `PipelinedSerialProcessor` (`backend="pipelined"`, `prefetch=2`); when
`executor_backend` is `"ray"`, it returns `Processor` (`backend="ray"`).

New code should migrate to `WorkflowConfig` and `build_workflow` in
`bionemo_ir.experimental.workflows`. Each section of `EngineProcessorConfig`
maps directly to a `WorkflowConfig` section:

- `model_source`, `engine_kwargs`, `runtime_args`, `compact_confidence`,
  `metadata`, and `metadata_loader` move into `FoldingEngineSpec`
  (`config.engine`).
- `parser_stage`, `tokenizer_stage`, `feature_generator_stage`, `engine_stage`,
  and `writer_stage` move into `FoldingStagesSpec` (`config.stages`).
- `executor_backend`, `batch_size`, `concurrency`, `accelerator_type`,
  `runtime_env`, `max_pending_requests`, `max_concurrent_batches`, and
  `should_continue_on_error` move into `ExecutionSpec` (`config.execution`).

Legacy imports under `bionemo_ir.pipeline` also remain available as lazy
compatibility proxies that emit `DeprecationWarning`:

- `bionemo_ir.pipeline` and `bionemo_ir.pipeline.engine` proxy to
  `bionemo_ir.experimental.workflows.tasks.folding` and its `engine` module.
- `bionemo_ir.pipeline.base` proxies to
  `bionemo_ir.experimental.workflows.components`.
- `bionemo_ir.pipeline.processor` (`base`, `pipelined`, `utils`) proxies to
  `bionemo_ir.experimental.workflows.processor`.
- `bionemo_ir.pipeline.stages.base` proxies to
  `bionemo_ir.experimental.workflows.stage`.
- `bionemo_ir.pipeline.stages` and its stage submodules (including `configs`,
  where `_StageConfigBase` aliases `StageConfigBase`) proxy to
  `bionemo_ir.experimental.workflows.tasks.folding.stages`.

## Model Constructor and `forward`

Use this at **inference** when you already have a feature dict (custom
dataloader, composing models) and want a plain `nn.Module`. This is not a
training API.

### Registry

```python
import bionemo_ir  # registers factories
from bionemo_ir.registry import (
    get_model_class,
    get_tokenizer,
    get_feature_factory,
    get_postprocessor,
    get_default_runtime_args,
    load_metadata,
)

ModelCls = get_model_class("boltz-2")
```

| Helper                                | Returns                                                           |
| ------------------------------------- | ----------------------------------------------------------------- |
| `get_model_class(name)`               | `type[nn.Module]`                                                 |
| `get_tokenizer(name)`                 | `TokenizerBase` spec (used by the processor, not called directly) |
| `get_feature_factory(name)`           | `FeatureFactoryBase` spec (same)                                  |
| `get_postprocessor(name)`             | `type[PostProcessorBase]`                                         |
| `get_default_runtime_args(name)`      | `dict`                                                            |
| `load_metadata(name, cache_dir=None)` | `{ccd_path, mol_dir, …}` or `{}`                                  |

Unknown names raise `ValueError` listing registered keys.

### Constructing a Model

Import the class (`from bionemo_ir.models.boltz2 import Boltz2`) or
get it from [`get_model_class`](#registry): `get_model_class("boltz-2")` is
`Boltz2`. Then construct it.

All folding classes accept keyword arguments `config`, `model_name`, and
`include_load_weights` (OpenFold3 also accepts `diffusion_samples`). **Pass
`model_name=` explicitly** for AlphaFold2 / OpenFold2 variants:
`OpenFold2()` defaults to `openfold2_ptm_1`, not to the key you looked up.

```python
import os
from bionemo_ir.models.boltz2 import Boltz2
from bionemo_ir.models.openfold2 import OpenFold2
from bionemo_ir.models.openfold3 import OpenFold3
from bionemo_ir.models.protenix import Protenix

os.environ["ALPHAFOLD2_1_CKPT"] = "/checkpoints/alphafold2_1.pt"
af2 = OpenFold2(model_name="alphafold2_1").cuda().eval()

# AlphaFold2 JAX parameters load directly, with the pTM head on (pTM and PAE in the output).
os.environ["ALPHAFOLD2_1_PTM_CKPT"] = "/checkpoints/params_model_1_ptm.npz"
af2p = OpenFold2(model_name="alphafold2_1_ptm").cuda().eval()

os.environ["ALPHAFOLD2_MULTIMER_1_CKPT"] = "/checkpoints/alphafold2_multimer_1.pt"
af2m = OpenFold2(model_name="alphafold2_multimer_1").cuda().eval()

b2 = Boltz2(model_name="boltz-2").cuda().eval()

of3 = OpenFold3(model_name="openfold3").cuda().eval()

px = Protenix(model_name="protenix-v2").cuda().eval()
```

`from bionemo_ir.models.boltz1 import Boltz1` follows the same pattern
as `Boltz2`.

`include_load_weights=True` (default on Boltz / OpenFold2 / OpenFold3 /
Protenix) builds from `ModelCls.get_pretrained_config(model_name)` and loads
weights through the hub resolver. Pass `include_load_weights=False` for an empty
module you will load yourself (`model.load_weights(state_dict)`).

Pass `config=` to override dtypes, attention backends, recycle counts, and
similar. Default triangle / pairwise backends:
[support matrix — fused kernels](support-matrix.md#fused-kernels).

### Calling `forward`

```python
from bionemo_ir.registry import get_default_runtime_args, get_postprocessor

runtime_args = get_default_runtime_args("boltz-2")
# feats: dict[str, Tensor] already on CUDA, batch dim present
with torch.inference_mode():
    raw = model(feats, **runtime_args)

folding_output = get_postprocessor("boltz-2")()(feats, raw)
```

Post-processor signature is `__call__(batch, raw_output) → FoldingOutput`,
not `(raw, request, output_dir=...)`.

### `FoldingOutput`

[`FoldingOutput`][foldingoutput] (`bionemo_ir.data.schemas`) is a
`dict` the post-processor returns. Access fields as
`folding_output["atom_positions"]`. Coordinates use the 37-atom protein
layout the PDB/CIF writers expect. Confidence keys are `None` when the
model does not produce them.

| Field             | Shape                         | Required | Meaning                                                           |
| ----------------- | ----------------------------- | -------- | ----------------------------------------------------------------- |
| `atom_positions`  | `(num_res, num_atom_type, 3)` | yes      | Cartesian coordinates (Å)                                         |
| `residue_types`   | `(num_res,)`                  | yes      | Residue type as int (0–20, 20 = X)                                |
| `atom_mask`       | `(num_res, num_atom_type)`    | yes      | 1.0 if the atom is present                                        |
| `residue_indices` | `(num_res,)`                  | yes      | PDB residue numbers                                               |
| `b_factors`       | `(num_res, num_atom_type)`    | no       | Temperature factors                                               |
| `chain_indices`   | `(num_res,)`                  | no       | Chain index (multimer)                                            |
| `plddt`           | `(num_res,)`                  | no       | Per-residue confidence, 0–100                                     |
| `ptm`             | scalar                        | no       | Predicted TM-score, 0–1                                           |
| `iptm`            | scalar                        | no       | Interface pTM, 0–1 (multimer)                                     |
| `pae`             | `(num_res, num_res)`          | no       | Predicted aligned error (Å)                                       |
| `max_pae`         | scalar                        | no       | PAE cap used for normalization                                    |
| `residue_names`   | `(num_res,)` list of `str`    | no       | CCD/PDB codes (`"ALA"`, `"SAH"`, `"DA"`). Needed for ligands / NA |
| `mol_types`       | `(num_res,)`                  | no       | 0 = protein, 1 = RNA, 2 = DNA, 3 = ligand                         |

`get_scores()` returns JSON-able `plddt` / `ptm` / `iptm` / `pae` /
`max_pae` (the writer's `scores` payload). Boltz-2 also stores extras such
as `confidence_score` and `complex_plddt` as additional dict keys; they
are not constructor arguments.

To write a file from a `FoldingOutput` without the processor:

```python
from bionemo_ir.data.utils import get_all_atom_types, get_all_residue_types
from bionemo_ir.data.writers import CIFWriter

res_types = get_all_residue_types("boltz-2")
atom_types = get_all_atom_types("boltz-2")
writer = CIFWriter(
    res_type_mapping=dict(enumerate(res_types)),
    atom_type_mapping=dict(enumerate(atom_types)),
    output_path="output/demo.cif",
)
writer.write(folding_output)
```

### `optimize()` on a Live Module

Graph regions need no `optimize()` call. `optimize` mutates the module in
place and returns `self`; a pipeline engine passes
`engine_kwargs["accelerated_configs"]`, when set, to it.

```python
from bionemo_ir.models.boltz2 import Boltz2

model = Boltz2(model_name="boltz-2").cuda().eval()
model.get_submodule(model.GRAPH_REGIONS["trunk"]).enabled = False
model.optimize()  # enables the trunk region again
```

Without an argument, `optimize` re-enables every graph region that has a policy.
A mapping such as `{"trunk": AcceleratedConfig(backend="torch")}` enables the
regions it names, by role or region path; `{}` does nothing. To replace a
region's policy, pass `default=BaseConfig(graph_optimization_config=...)`. A
key that names no region raises `ValueError`, and nothing is enabled. A
submodule inside a region, such as the diffusion token transformer inside
`diffusion_module`, is captured as part of the region.

If you previously passed module keys such as `token_transformer` or
`structure_pairformer`, replace them with the enclosing region's role or path.
For example, a Boltz-2 token transformer is inside `diffusion_module`:

```python
from bionemo_ir.configs import AcceleratedConfig

model.optimize({"diffusion_module": AcceleratedConfig(backend="torch")})
```

The region captures the full denoising step, not just the token transformer.
Check `model.GRAPH_REGIONS` for the roles available on your model. Former module
keys and paths that do not name a region now raise `ValueError`.

## Custom Architectures

### Reusable inference blocks

`bionemo_ir._torch.layers.transformers.blocks` exposes
`ConditionedTransformerBlock`, `PairUpdateBlock`, `precompute_trimul_metadata`,
and `with_cuda_graph`. These operate on caller-supplied tensors:

- Attention: `block(single, pair, condition, mask)` returns `[B, N, C]`.
  Pair bias is optional; `pair=None` uses SDPA mask-only attention.
- Pair update: precompute one TriMul metadata object per stack, then call
  `block(single, pair, mask, trimul_metadata)`. It returns `[B, N, N, P]`.
  Triangle multiplication is optional, and pair injection supports sum and
  Hadamard writes.
- `mask` is boolean `[B, N]`, with `True` for valid tokens. Interior gaps and
  fully masked samples are supported. Invalid outputs are zero.

Construct blocks with explicit dimensions and dtype, load their parameters,
and call them inside `torch.no_grad()` or `torch.inference_mode()`. They do not
support backward passes.

`with_cuda_graph(block)` verifies and replays an exact-shape CUDA graph while
refreshing tensor values, including masks. Reset its graph before changing
weights or moving the captured block to another device.

The calling model owns checkpoint mapping, feature semantics, recycling,
sampling, and output formatting. BioIR's RFProteína model composes these blocks
internally; external model adapters can use the same boundary directly.

### Other transformer families

If you already have a trained PyTorch model and want BioIR's optimized
Pairformer, diffusion transformer, or Evoformer in place of your module — not
the full folding pipeline — construct the layer, remap weights, and swap it
in. That path does not use `build_workflow`.

For the walkthrough, refer to
[Accelerate a Custom Model](../advanced/accelerate-custom-model.md). The
[module onboarding example](../../examples/module_onboarding/) holds a worked
RF3 Pairformer conversion: config, adapter, weight remap, and swap.

The same custom-module path can take the **pairwise memory optimizations**
already used in BioIR (Boltz, OpenFold, Protenix): bf16 pair tensors, shorter
`[N,N,*]` lifetimes, never-materialize, and row-chunking. The playbook is the
[scan-mem-opt-patterns skill](../../.agents/skills/scan-mem-opt-patterns/SKILL.md).
Use it when the swapped layer still OOMs at large `N` or
`diffusion_samples > 1`.

Layers (under `bionemo_ir._torch.layers.transformers`):

| Layer                                                         | Typical source module       |
| ------------------------------------------------------------- | --------------------------- |
| `PairformerModule`                                            | Pairformer / recycler stack |
| `BoltzDiffusionTransformer` / `OpenFold3DiffusionTransformer` | Diffusion token transformer |
| `EvoformerStack`                                              | Evoformer                   |

A typical conversion:

1. Map your hyperparameters onto the matching BioIR `*Config`
   (`PairformerConfig`, `DiffusionTransformerConfig`, `EvoformerStackConfig`
   from `bionemo_ir.configs`).
2. Remap `state_dict` keys into the BioIR layout (QKV / KV fusion, AdaLN
   gain+bias fusion, gate+input fusion, name renames such as
   `tri_mul_outgoing → tri_mul_out`).
3. Write a thin `nn.Module` adapter if signatures differ (mask polarity,
   extra sample/batch axes, `bool` vs `float` valid-masks).
4. Replace the original submodule on a live model.
5. Compare block-level then stack-level numerics against the original.
6. Optionally capture a swapped block in a CUDA graph with
   `with_cuda_graph(block)`.

Fused kernels on supported SKUs:
[support matrix — fused kernels](support-matrix.md#fused-kernels).

## Related

- Config architecture (model tree vs pipeline stages):
  [Config Architecture](config.md)
- Support matrix (models, GPUs, fused kernels):
  [Support Matrix](support-matrix.md)
- Demo CLI: [`examples/folding/run_demo.py`](../../examples/folding/run_demo.py)
- Sample JSON / MSA: [`examples/data/samples/`](../../examples/data/samples)
- Module onboarding (swap Pairformer / DiT / Evoformer into *your* model):
  [Accelerate a Custom Model](../advanced/accelerate-custom-model.md)
- New model end to end (data pipeline and registry):
  [Port a Data Pipeline](../advanced/port-data-pipeline.md)
- Pairwise memory optimizations (port BioIR patterns onto *your* module):
  [scan-mem-opt-patterns skill](../../.agents/skills/scan-mem-opt-patterns/SKILL.md)

[inputrequest]: ../../bionemo_ir/data/schemas/basic.py
[polymer]: ../../bionemo_ir/data/schemas/basic.py
[msarecord]: ../../bionemo_ir/data/schemas/basic.py
[template]: ../../bionemo_ir/data/schemas/basic.py
[foldingoutput]: ../../bionemo_ir/data/schemas/basic.py
[collectors]: ../advanced/collect-inputs.md
