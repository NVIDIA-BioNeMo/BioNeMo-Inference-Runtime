---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
{}
---

# Programs

Run folding, design, and scoring models through the experimental workflow
runtime described in [Workflows](../../docs/ref/workflows.md). `fold_samples.py`
builds a folding workflow with `build_workflow`, `design_samples.py` builds a
design workflow over `DesignAdapter`, and `scoring_samples.py` builds a scoring
or fold-and-score workflow over `ScoringAdapter`.

> **Experimental.** `bionemo_ir.experimental.workflows` can change without a
> deprecation period. For folding CLI examples, refer to the
> [folding example](../folding/README.md).

## Folding (`fold_samples.py`)

### Single pass

`single_pass` runs one forward per request with the request's own seed. It
writes the same structures and scores as `examples/folding/run_demo.py` for the
same model, sample and seed:

```bash
python examples/programs/fold_samples.py \
    --model-source boltz-2 \
    --input examples/data/samples/monomers/T1031.json \
    --output-dir output
```

`--input` takes several files, and one workflow folds them all. The samples in
`examples/data/samples/templates` carry structural templates:

```bash
python examples/programs/fold_samples.py \
    --model-source openfold3 \
    --input examples/data/samples/templates/*.json \
    --output-dir output --keep-going
```

### Best of N

`best_of_n` runs N forwards per request, each with its own sampling seed, and
writes the member with the best confidence, or the best `--keep` of them:

```bash
python examples/programs/fold_samples.py \
    --model-source boltz-2 \
    --program best_of_n --n 4 --metric plddt_mean \
    --input examples/data/samples/monomers/T1031.json \
    --output-dir output
```

The member seeds come from a plan rooted at the request's seed, so a rerun
reproduces the same members and writes the same structure. `--metric` picks
`plddt_mean`, `ptm` or `iptm`. pLDDT keeps each model's own scale, so compare
members of one model only. With `--keep 3`, the three best members are written,
best first, each from its own forward.

`best_of_n` needs a model whose forward takes a sampling seed: Boltz-1, Boltz-2,
OpenDDE, OpenFold-3 and Protenix. AlphaFold-2 and OpenFold-2 are deterministic,
so `build_workflow` refuses them before any weights load.

### Samples of one forward

Boltz-1, Boltz-2, OpenDDE, OpenFold-3 and Protenix compute several diffusion
samples in one forward (`--diffusion-samples`; Protenix and OpenDDE default to
five) and keep the best by the model's own confidence. `--all-samples` reads
every sample out instead, and `single_pass` ranks them by `--metric` for the
cost of one trunk:

```bash
python examples/programs/fold_samples.py \
    --model-source boltz-2 --diffusion-samples 5 \
    --all-samples --metric ptm --keep 3 \
    --input examples/data/samples/monomers/T1031.json \
    --output-dir output
```

The three best samples by `--metric` are written best first as
`<input_id>/<input_id>_<n>.cif`, where `<n>` is the sample's place in the
model's own order (`T1031_2` is its third), so a file keeps its name when
`--metric` changes. With `--keep 1` the request keeps one structure, as above.

### Collecting MSAs and templates

Pass `--msa-collector colabfold` to fetch missing protein MSAs from the public
ColabFold server before parsing, or `--msa-collector msa_nim` to query the
NVIDIA MSA Search NIM. Add `--template-collector colabfold` to collect PDB
templates in the same pass; when both collectors use ColabFold, they reuse one
`/ticket/msa` archive download. Pass `--collector-cache-dir` to cache results
on disk across reruns, and `--colabfold-url` to point at a self-hosted
`mmseqs-server`.

Collectors never overwrite inputs that a sample already supplies, so pass
`--drop-msas` when you want to fetch fresh MSAs for a bundled sample in
`examples/data/samples`:

```bash
python examples/programs/fold_samples.py \
    --model-source boltz-2 \
    --input examples/data/samples/monomers/T1031.json \
    --msa-collector colabfold --drop-msas \
    --collector-cache-dir output/collector_cache \
    --output-dir output
```

Refer to
[Fill MSAs and Templates with Collectors](../../docs/advanced/collect-inputs.md)
for caching, paired MSAs, date cutoffs for templates, and error policies.

### Output

Each request writes `<input_id>.cif` and `<input_id>_scores.json` to
`--output-dir`. With `--keep` above 1 it writes a directory instead:
`<input_id>/<member>.cif` and `<input_id>/<member>_scores.json` for each kept
member, such as `T1031_2`. The script prints one line per request with the
structure path and the scalar scores (`plddt_mean` among them), or one per kept
member. With `--keep-going`, a failed request prints its error and the others
continue.

Some models need local setup first. AlphaFold-2, OpenFold-2, Protenix and
OpenDDE load local checkpoints only, OpenFold-3's weights are gated on Hugging
Face, and Protenix/OpenDDE read their CCD metadata from local staging only;
refer to [Model weights](../../docs/ref/model-weights.md) and its
[Protenix metadata](../../docs/ref/model-weights.md#protenix-metadata) section.

## Design (`design_samples.py`)

`design_samples.py` runs `rfproteina` (or another model registered in
`GenerativeRegistry`) through `DesignAdapter` using either a `--length`
shorthand for unconditional design or `--input` annotated mmCIF files. Pass
either `--bundle` (or `RFPROTEINA_BUNDLE`) or raw checkpoints with
`--checkpoint` and `--autoencoder-checkpoint`. Search programs (`best_of_n`,
`beam_search`, `population_search`) score candidates with the built-in
`"design"` `MetricsProvider` (`MetricsScorerSpec(provider="design")`) and with
`hydrophobic_fraction`, a user-defined metric the script defines; refer to
[Custom metrics](#custom-metrics).

### Unconditional and partial design

```bash
# Unconditional 100-residue design from a local bundle
python examples/programs/design_samples.py \
    --bundle /path/to/rfd4_bundle \
    --length 100 --seed 11 --output-dir output

# Partial-trajectory redesign (remaining 50% of 60 steps)
python examples/programs/design_samples.py \
    --bundle /path/to/rfd4_bundle \
    --program partial --partial-fraction 0.5 \
    --input tests/experimental/design/data/partial_input.cif.zst \
    --seed 11 --output-dir output
```

### Inverse folding

Pass `--inverse-folding` with `--input` to keep the input backbone fixed via
resampled forward marginals while designing sequence and sidechains. Because
`--inverse-folding` is a sampler option rather than a separate program, it
composes with `single_pass`, `partial`, `best_of_n`, `beam_search`, and
`population_search`:

```bash
# Fixed-backbone inverse folding (single pass)
python examples/programs/design_samples.py \
    --bundle /path/to/rfd4_bundle \
    --inverse-folding \
    --input tests/experimental/design/data/partial_input.cif.zst \
    --seed 11 --output-dir output

# Beam search over inverse-folded sequences
python examples/programs/design_samples.py \
    --bundle /path/to/rfd4_bundle \
    --inverse-folding \
    --program beam_search --checkpoints 30 60 --beam-width 2 --n-branch 2 \
    --no-lookahead --metric sequence_identity_to_input \
    --input tests/experimental/design/data/partial_input.cif.zst \
    --seed 11 --output-dir output
```

### Best of N, beam search, and population search

```bash
python examples/programs/design_samples.py \
    --bundle /path/to/rfd4_bundle \
    --program best_of_n --n 4 --metric helix_fraction \
    --length 100 --seed 11 --output-dir output

# Reward-guided beam search with clean-prediction pruning at step 20
# and Boltz-2 WorkflowOracle refolding at step 60 (or --oracle openfold3 / opendde)
python examples/programs/design_samples.py \
    --bundle /path/to/rfd4_bundle \
    --program beam_search --checkpoints 20 60 --beam-width 2 --n-branch 2 \
    --no-lookahead --final-oracle-only --save-rollouts \
    --oracle boltz-2 --oracle-sampling-steps 20 \
    --oracle-metric sc_backbone_rmsd --oracle-reward-weight -1.0 \
    --length 100 --seed 11 --output-dir output

# Partial-diffusion beam search saving intermediate states for later resume
python examples/programs/design_samples.py \
    --bundle /path/to/rfd4_bundle \
    --program beam_search --partial-fraction 0.5 --checkpoints 45 60 \
    --beam-width 1 --n-branch 2 --no-lookahead --save-states-dir states \
    --input tests/experimental/design/data/partial_input.cif.zst \
    --seed 11 --output-dir output

# Resume beam search from a saved state at step 45
python examples/programs/design_samples.py \
    --bundle /path/to/rfd4_bundle \
    --program beam_search --checkpoints 60 --beam-width 1 --n-branch 2 \
    --resume-from states/partial_input_step45_beam0.pt \
    --input tests/experimental/design/data/partial_input.cif.zst \
    --seed 11 --output-dir output

# Batched top-K population search over one state
python examples/programs/design_samples.py \
    --bundle /path/to/rfd4_bundle \
    --program population_search --checkpoints 30 60 --beam-width 2 --n-branch 2 \
    --no-lookahead --metric helix_fraction \
    --length 100 --seed 11 --output-dir output
```

When a run keeps one candidate per request, it writes
`<input_id>/<input_id>_generated.<format>` under `--output-dir`. When beam or
population search keeps multiple members or rollouts, it writes
`<input_id>/<candidate_id>_generated.<format>` for each kept candidate and
prints C-alpha geometry (`ca_rg`, `ca_bond_length_mean`), secondary-structure
fraction, clash fraction, interchain contacts (`contacts`, `hbonds`,
`hydrophobic_pairs` on multi-chain designs), motif/input comparisons
(`motif_backbone_rmsd`, `sequence_identity_to_input`, `ca_rmsd_to_input`), the
custom `hydrophobic` fraction, and oracle refolding scores (`oracle_plddt`,
`oracle_ptm`, `sc_bb_rmsd`, `sc_ca_rmsd`).

### Custom metrics

A custom metric is a function from one `MetricsRequest`, which carries the
candidate's `structure`, `reference`, `sequence` and `coords_ca`, to a mapping
of finite scalars. `design_samples.py` defines `hydrophobic_fraction`, the
fraction of `AVILMFW` residues in the designed sequence, and wraps it as a
provider next to the built-in one:

```python
scorers["custom"] = MetricsScorerSpec(
    provider=CallableMetricsProvider.per_request("hydrophobic_fraction", hydrophobic_fraction)
)
```

The scorer name prefixes each metric, so every search candidate carries
`custom.hydrophobic_fraction`. Pass it to `--metric` to optimize it, or edit
the function to measure something else:

```bash
python examples/programs/design_samples.py \
    --bundle /path/to/rfd4_bundle \
    --program beam_search --checkpoints 20 60 --beam-width 2 --n-branch 2 \
    --metric custom.hydrophobic_fraction --save-rollouts \
    --length 100 --seed 11 --output-dir output
```

For batched or stateful metrics, such as GPU kernels, force fields or external
services, subclass `MetricsProvider` instead; refer to
[Metrics providers](../../docs/ref/workflows.md#metrics-providers).

## Scoring (`scoring_samples.py`)

`scoring_samples.py` runs `boltz-2-affinity` (or another model registered in
`ScoringRegistry`) through `ScoringAdapter` as a standalone pass, an
`EngineScorerSpec` ranking folded complexes under `BestOfN`, or a two-step
`Cascade` (`fold -> score`).

### Single pass

Score a protein-ligand JSON sample or an existing PDB/mmCIF complex directly:

```bash
python examples/programs/scoring_samples.py \
    --input examples/data/samples/rna_dna_ligand/T1152.json \
    --structure examples/data/samples/gt/T1152.cif \
    --binder C --output-dir output
```

### Best of N and cascade (fold then score)

Rank `N` predicted complex folds from `boltz-2` by predicted binding affinity,
or fold first and score the resulting structure in one `Cascade`:

```bash
python examples/programs/scoring_samples.py \
    --program best_of_n --n 2 --metric affinity_probability_binary \
    --input examples/data/samples/rna_dna_ligand/T1152.json \
    --binder C --output-dir output

python examples/programs/scoring_samples.py \
    --program cascade \
    --input examples/data/samples/rna_dna_ligand/T1152.json \
    --binder C --output-dir output
```

`single_pass` writes `<input_id>/<input_id>_scores.json` under `--output-dir`;
`best_of_n` and `cascade` write `<input_id>.cif` and `<input_id>_scores.json`.
