---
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
{}
---

# Fixture provenance

Every file here comes from running the upstream design code, never from BioIR's
own output. The upstream checkout is read-only: commit
`3bb289f120f3d2d16ad24d3827275b36423e2cf2`, branch
`refactor/bioir-numerical-engine` (2026-11-12). The two inputs are
`unconditional` (one protein chain of 100 residues, no conditions) and `partial`
(the generated design of the first run, redesigned over the last half of the
trajectory).

Settings of every run: seed 11, batch size 1, one replicate,
`recycle_strategy=thinking_medium` (180 trunk passes over 60 steps), the default
sampler (`generation/inference_base.yaml`), the BioIR numerical backend for the
model calls, H100 96 GB `GPU-549bcd68` at `6B:00.0`, weights from the local HF
bundle. The partial run adds
`generation.args.partial_trajectory_fraction_steps=0.5`.

| File                         | Content                                                                                | Produced by            |
| ---------------------------- | -------------------------------------------------------------------------------------- | ---------------------- |
| `unconditional_spec.cif.zst` | the upstream benchmark input `monomer/monomer-short.cif.zst`, verbatim                 | copy                   |
| `partial_input.cif.zst`      | the `unconditional` run's generated design (`monomer-short_generated.cif`)             | copy, compressed       |
| `*_input_arrays.npz`         | the realized input `AtomArray` after the design pipeline: `coord` and `ann/<category>` | `dump_arrays.py`       |
| `*_batch.pt`                 | the collated batch handed to `predict_step` (tensors and simple values)                | `capture_reference.py` |
| `*_trace.pt`                 | arguments and results of the intercepted calls, draw order, CUDA RNG states            | `capture_reference.py` |
| `*_generated.cif.zst`        | the design the upstream run wrote                                                      | copy, compressed       |

`*_trace.pt` keys: `calls` (in call order), `draws` (op, call site, shape and
dtype of every CUDA draw), `first_draws` (values of the first six),
`cuda_state_entry` and `cuda_state_exit`, `meta`. A call is
`{kind, args?, result?, ...}` with kinds `encode_sample`, `add_clean_samples`,
`recycle_depths`, `sample_schedule`, `sample_noise`, `corrupt_batch`,
`partial_simulation`, `decode_sample` and `sample_formatting`.

Commands (scripts in `workdir/rfd4/design_family/scripts/`, run in the kit
environment with `env_oss.sh`):

```bash
run_capture.sh TREE OUT monomer_short <upstream>/data/benchmarks/monomer/monomer-short.cif.zst --backend bioir
run_capture.sh TREE OUT partial_f05 partial_input_monomer_short.cif --backend bioir \
    -o generation.args.partial_trajectory_fraction_steps=0.5
dump_arrays.py INPUT OUT.npz
```

`TREE` is a BioIR tree at `e8a88400a4` with the local kernel library. Upstream
and BioIR draw the same random numbers in the same order: 146 draws for
`unconditional`, 63 for `partial`, and the CUDA state at entry is a fresh
seed-11 state.

## Added for the reader, realization and featurizer tests

Every reference below comes from the same upstream checkout
(`3bb289f120f3d2d16ad24d3827275b36423e2cf2`; atomworks 3.0.4, biotite 1.6.0),
run on the CPU with `env_oss.sh` and no model. The two new inputs are written by
a script, not by upstream, and are inputs only: the batch beside each is what
upstream's data pipeline makes of them. Scripts are in the `scratch/F/`
directory of the design-family work area.

| File                                                                                                                                             | Content                                                                                                                                                                                                                                                                                 | Produced by                                                                               |
| ------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| `partial_all20_input.cif.zst`                                                                                                                    | synthetic single-chain real structure: each of the 20 amino acids twice, hydrogens on residues 1-3, terminal `OXT`, four residues with a missing atom, occupancy 0 and 0.5 on one atom each, charges +1, -1 and `?`, `auth_seq_id` with gaps and insertion codes, no annotation columns | `make_all20.py`                                                                           |
| `unconditional_n37_spec.cif.zst`, `unconditional_n1_spec.cif.zst`                                                                                | `unconditional_spec` with the segment `37-37` and `1-1` in place of `100-100`                                                                                                                                                                                                           | text substitution, compressed                                                             |
| `partial_all20_batch.npz/.json`, `unconditional_n37_batch.npz/.json`, `unconditional_n1_batch.npz/.json`                                         | the collated model batch of each new input, seed 11, in the tree format of `fixtures.py`                                                                                                                                                                                                | `make_refs.py`                                                                            |
| `unconditional_realized_arrays.npz`, `partial_realized_arrays.npz`, `partial_all20_realized_arrays.npz`, `unconditional_n37_realized_arrays.npz` | the `AtomArray` right after `AddSrcComponentAnnotation` and `RealizeExpandableSegments`: `coord` and `ann/<category>`. Unlike `*_input_arrays.npz` this is before the later transforms, so placeholder coordinates are NaN and no derived column exists                                 | `make_refs.py`                                                                            |
| `range_lengths.json`                                                                                                                             | the length upstream realizes for a `50-150` segment of the benchmark spec, drawn from the legacy global NumPy stream after `numpy.random.seed(s)` and from `numpy.random.default_rng(s)`, for six seeds                                                                                 | `make_refs.py --ranges`                                                                   |
| `partial_all20_cutoff10_batch.npz/.json`                                                                                                         | the batch of `partial_all20_input.cif.zst` with the bond-path cutoff 10 in place of the released bundle's 64; only `token_bond_path_length` differs from `partial_all20_batch`                                                                                                          | `make_refs.py --batch-only -o +generation.dataset.transform.path_length_search_cutoff=10` |

```bash
make_all20.py partial_all20_input.cif        # BioIR venv, needs only biotite
make_refs.py --out OUT partial_all20=partial_all20_input.cif unconditional_n37=unconditional_n37_spec.cif \
    --ranges unconditional_range50_150_spec.cif
make_refs.py --out OUT --batch-only unconditional_n1=unconditional_n1_spec.cif
make_refs.py --out OUT --realized-only unconditional=unconditional_spec.cif.zst partial=partial_input.cif.zst
make_refs.py --out OUT --batch-only -o +generation.dataset.transform.path_length_search_cutoff=10 \
    partial_all20_cutoff10=partial_all20_input.cif
```

`make_refs.py` runs from the upstream checkout, with the interpreter that
`env_oss.sh` sets up. The `50-150` spec is `unconditional_spec` with that
segment in place of `100-100`.

## Reference results of the decode policy, the restore step and the writer

Produced by the upstream code of the same commit and environment, on the CPU
with `env_oss.sh` and no model. The two runs above hold one protein shape and
one fate for every residue, so these cases feed the same upstream functions
input they do not hold: other token kinds, tokens without a latent, fixed
residues, coordinate groups, atoms missing, residues that change, and a chain of
one residue. Each result is upstream's, never BioIR's. Scripts are in
`workdir/rfd4/design_family/scratch/agent_r/`.

| File                                                              | Content                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | Produced by                   |
| ----------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------- |
| `decode_policy_cases.npz/.json`                                   | eight synthetic decoder outputs (predictions, batch features, last-step sequence logits, backbone) with the result of upstream's `_format_sample_local_latents` on each and the sequence condition it handed to the decoder; and the tables the policy indexes: legal atom37 slots per class `[147, 37]`, allowed classes per token kind `[7, 147]`, class names and groups. The cases never decode the unknown residue, whose slots the vendored vocabulary and the upstream resource state differently                                   | `make_decode_policy_cases.py` |
| `restore_cases.npz/.json`                                         | eleven synthetic decoded samples (`coors`, `atom_mask`, `residue_type`, `padding_mask`), each with the input it belongs to: `unc_all20`, `unc_sparse` (the unconditional input), `part_same`, `part_mutate`, `part_shrink`, `part_fixed` (the partial input; `part_fixed` fixes three residues in the sequence condition), `perm_shrink`, `perm_mutate` (the partial input with the atoms of every residue shuffled, as `permutation`), `len1_lys` (one placeholder residue), `all20_same`, `all20_mutate` (`partial_all20_input.cif.zst`) | `make_restore_cases.py`       |
| `restore_<case>.cif.zst`                                          | the CIF upstream's export wrote for each case: `process_single_sample_to_atom_array`, `annotate_unindexed_insertion` and `to_cif_file` with `id="design"`, date `2000-01-01` and time `00:00:00`                                                                                                                                                                                                                                                                                                                                           | `make_restore_cases.py`       |
| `restore_len1_input_arrays.npz`, `restore_all20_input_arrays.npz` | the realized input array at the stage of `*_input_arrays.npz`, compressed, for the one-residue input and for `partial_all20_input.cif.zst`                                                                                                                                                                                                                                                                                                                                                                                                 | `make_restore_cases.py`       |

```bash
make_decode_policy_cases.py OUT_STEM
make_restore_cases.py DATA_DIR
```

Both run from the upstream checkout, with the interpreter that `env_oss.sh` sets
up. `make_restore_cases.py` reads `dump_batch.py` from the scripts directory
above and decompresses the inputs it needs from this directory.

## Conditioned inputs

Eleven inputs of the RFD4 benchmark that carry conditions, with the batch that
the upstream data pipeline collates from each. They test `featurize` on what
the unconditioned inputs above do not hold (`test_features_conditioned.py`).
BioIR implemented them one at a time; a comparison that is still red names the
capability it waits on.

**Upstream.** The batches come from the same commit as every file above,
`3bb289f120f3d2d16ad24d3827275b36423e2cf2`. That commit is not fetchable from
the public `RosettaCommons/RFD4-Proteina` remote, and the branch name above is
not recorded for it. It was found in a detached checkout of the private
`baker-laboratory/RFD4-Proteina-dev` repository. The Python environment is the
one of a public checkout (atomworks 3.0.4, biotite 1.6.0, torch 2.14.1), the
versions named above. Running the generator on the unconditioned input
`unconditional_spec` reproduces `unconditional_batch.npz` exactly.

**The public tag is not equivalent.** The benchmark pack measures the public tag
`v0.0.3`, so the same eight inputs of the first round were also run through it.
The inputs are byte-identical in both trees, but the batches are not:

- `v0.0.3` names the chain-centroid key `condition_ChainCentroid_1_atom`. The
  commit above, and the table of `test_features.py`, name it
  `condition_ChainCentroid_1_chain`. A `v0.0.3` batch fails the key-set check
  of the level-1 tests for every input.
- `interchain_sam_hbond` differs in `coords` and
  `centroid_of_atoms_without_coordinate_conditioning` by up to 0.16 Å, and
  `de_novo_9dd4` by up to 8e-6. The other six agree within the frozen
  tolerance. The cause was not investigated.

Where a `v0.0.3` result is needed, regenerate the batches with the commands
below against that tag and compare. Do not read the files here as `v0.0.3`.

**Segment lengths are pinned.** A range segment such as `50-120` is drawn from
a range. Upstream draws its length with its own random generator and BioIR with
another, so the two cannot agree. `pin_segment_lengths.py` sets each segment to
its lower bound, in every place the file names it, and upstream ran on the
pinned file. Without the pin, `realize_segments` could not be compared. The
pinned file is a different input from the benchmark's: its length is the
lower bound, not a draw. Five of the first eight (`mcsa37_*`, `sm_binder_sam`,
`pseudoknot_w05`, `de_novo_9dd4`) have no range and are only recompressed.

Settings: seed 11, CPU, no model, bond-path cutoff 64. Two keys are
stochastic: `chain_iid` and `molecule_iid`. Upstream draws them with
`np.random.permutation` on the global NumPy stream, so they change with the
seed when an input has several chains. Seed 12 changed no key of these
batches. Seed 13 changed `molecule_iid` of `ppi_bb_only_trka` and nothing else.
Every other key was stable across the seeds tried (11 and 12 for all eight
inputs, 13 for `ppi_bb_only_trka`). `metrics_tags` are those of the
benchmark's own config; only `na_ss_conditioning` changes the batch.

Each input, the family it stands for (counts are of the 251 scored inputs), the
conditions its batch holds, and why it was chosen:

- `mcsa37_m0096` (`mcsa/mcsa_37/M0096_1chm`; `mcsa_37*` is 111 inputs). A
  segment of 180 residues beside three explicit residues with fixed
  coordinates, an index condition (`condition_index_1_residue`), one ligand,
  coordinate groups. The smallest `mcsa_37` input that has all of them.
- `mcsa37_fixed_ligand_m0096` (`mcsa/mcsa_37_fixed_ligand/M0096_1chm`). The
  same protein with the ligand coordinates fixed too: more coordinate groups
  and fixed atoms. Isolates what `mcsa_37_fixed_ligand` adds.
- `ppi_bb_only_bbf14` (`ppi/ppi_bb_only/13_BBF14`). A 70-residue binder
  segment beside a 111-residue target chain, with coordinate conditions and the
  file's own index groups, and no hotspot. It is the smallest `ppi` input that
  several chains alone make pass, so it is the one that pins the two-chain
  batch: per-chain `chain_iid`, `molecule_iid`, `molecule_entity_id` and index
  group, and no bond, bond path or polymer ordering across the boundary. Its
  target chain fixes its sequence and so keeps the entity the structure gives
  it, while the segment chain takes a private one.
- `ppi_bb_only_trka` (`ppi/ppi_bb_only/33_TrkA`; `ppi_*` is 48 inputs). A
  50-residue segment beside a 101-residue target chain, hotspots, backbone
  coordinates, one index group. The smallest `ppi` input. It is 33 KB, above
  the other fixtures, because the target chain is real.
- `sm_binder_sam` (`small_molecule_binder/sm_binder/SAM`; `sm_binder` is 4
  inputs). A segment of 150 residues beside a ligand, with nothing else: the
  least that a binder needs.
- `interchain_sam_hbond` (`adherence/interchain_interaction_conditioning/`
  `sam_hbond_donor_acceptor`; 6 inputs). A segment beside a ligand with an
  interchain hydrogen-bond condition, the atom-level condition of the family.
- `motif_internal_coords_1qjg`
  (`motif_scaffolding/motif_indexed_internal_coords/` `1QJG_AA`; the `motif_*`
  families are 38 inputs). Four segments between three indexed motif residues,
  conditioned by internal coordinates.
- `motif_indexed_1qjg` (`motif_scaffolding/motif_indexed/1QJG_AA`;
  `motif_indexed` is 15 inputs). The same protein as
  `motif_internal_coords_1qjg` with the three motif residues held by absolute
  coordinates instead of internal ones. It isolates
  `condition_coordinate_1_atom`, which also sets the coordinate group 0 and
  moves the centring onto the conditioned atoms.
- `motif_unindexed_1bcf` (`motif_scaffolding/motif_unindexed/1BCF_AA`;
  `motif_unindexed` is 15 inputs, and 124 of the 251 carry an unindexed motif).
  One segment of 144 residues with four unindexed motif chunks of 8 residues
  after it, each its own index group. The upstream batch shows what an
  unindexed motif becomes: the motif tokens leave the designed chain and come
  back at the end as in-context conditioning.
- `pseudoknot_w05` (`rna/pseudoknot/W05`; 2 inputs). RNA with base pairs. It
  stops in `featurize`, not in `realize_segments`: it has no segment.
- `de_novo_9cc5_centroid` (synthetic, not a benchmark input). The two real
  chains of `structure_prediction/de_novo_proteins/9CC5` with a chain-centroid
  condition written in by `add_condition_columns.py`: each chain conditioned on
  the mean of its own coordinates moved by `(1, 2, 3)`. Both
  `centroid_conditioning` inputs, the only scored inputs with the condition,
  also hold a ligand, so no real input can pin it until atomized tokens land.
  The input has no coordinate condition, as those two do not either.
- `all20_rasa_hotspot` (synthetic, not a benchmark input). The
  `partial_all20_input.cif.zst` chain with two per-atom conditions written into
  its `_atom_site` loop by `add_condition_columns.py`: a RASA bin cycling over
  the four values and a hotspot on every seventh heavy atom, 247 and 48 atoms
  of the batch. All three `paper_model_rasa_inference` inputs, the only scored
  inputs with a RASA condition, also hold the ligand `IAI`, so no real input
  can pin that condition until atomized tokens land. This probe does.
- `mcsa37_m0110` (`mcsa/mcsa_37/M0110_1C0P`). Three ligands bonded to one
  another by `struct_conn` covale links, which makes them one molecule of
  three chains. It is the only family in the scored inputs whose
  `molecule_iid` and `molecule_entity_id` do not follow the chains. The file
  has no range segment and is only recompressed.
- `centroid_heme_b`
  (`centroid_conditioning/heme_b_single_chain_annotated`; 2 inputs). A segment
  of 100 residues beside two ligands: a haem, whose iron coordinates the four
  nitrogens of its ring, and a second component the dictionary does not name,
  which only the file's own `chem_comp_atom` and `chem_comp_bond` tables
  describe. It carries a chain-centroid condition, so it is the first real
  input to pin one, and it is the only fixture that holds placeholders beside
  real atoms with no coordinate condition, which is what pins the weight a
  placeholder takes in the centring mean. The file has no range segment and is
  only recompressed.
- `monomer_ig_monomer_short` (`monomer_ig/monomer-short`; `monomer_ig` is 1
  input and `monomer_helical` 3). One segment of 100 residues whose every
  residue carries the CATH label `2.60.40.x`, an immunoglobulin fold. It is the
  only input of the four with a label below the class level, so it pins all
  three class ids. The file has no range segment and is only recompressed.
- `motif_data_aa_1bcf_aa` (`motif_scaffolding/motif_data_aa/1bcf_aa`;
  `motif_data_aa` is 12 inputs). Four runs of eight all-atom motif residues of
  one chain, numbered as they are in the native structure, so the chain is
  discontiguous by design. It holds no condition at all and no segment, and it
  pins what a kept gap in the residue numbers does to the bonds and the
  bond-path features. The file has no range segment and is only recompressed.
- `de_novo_9dd4` (`structure_prediction/de_novo_proteins/9DD4`; 17 inputs).
  Several chains, ligands and `struct_conn`, and a `chem_comp_bond` table. It
  also stops in `featurize`. Its batch holds no condition: the gap is the
  structure, not a condition.

Not chosen: `ss_conditioned_proteina` (one scored input, 32 KB, secondary
structure plus a pair annotation), `motif_indexed` and `motif_unindexed`
(`motif_internal_coords_1qjg` carries their modes), `mcsa_37_no_ligand` (the
`mcsa37_m0096` protein without its ligand, so it adds no mode) and the
remaining 47 `ppi_*` inputs (the same modes, a larger target).

| File                                               | Content                                                                       | Produced by                 |
| -------------------------------------------------- | ----------------------------------------------------------------------------- | --------------------------- |
| `<case>.cif.zst`                                   | the benchmark input with its segments pinned, stem as the case name           | `pin_segment_lengths.py`    |
| `<case>_batch.npz/.json`                           | the collated model batch of that input, in the tree format of `fixtures.py`   | `make_conditioned_refs.py`  |

The cases: `mcsa37_m0096`, `mcsa37_fixed_ligand_m0096`, `ppi_bb_only_trka`,
`sm_binder_sam`, `interchain_sam_hbond`, `motif_internal_coords_1qjg`,
`pseudoknot_w05`, `de_novo_9dd4`, `motif_indexed_1qjg`, `motif_unindexed_1bcf`,
`ppi_bb_only_bbf14`, `motif_data_aa_1bcf_aa`, `monomer_ig_monomer_short`,
`all20_rasa_hotspot`, `de_novo_9cc5_centroid`, `centroid_heme_b`,
`mcsa37_m0110`.

The last seven were generated with no `metrics_tags` at all, because no tag but
`na_ss_conditioning` changes a batch and none of them is RNA. Regenerating
`motif_internal_coords_1qjg` that way reproduces the committed fixture exactly,
which is the check that the two environments agree.

```bash
pin_segment_lengths.py <upstream>/data/benchmarks/ppi/ppi_bb_only/33_TrkA.cif.zst ppi_bb_only_trka.cif.zst
zstd -d ppi_bb_only_trka.cif.zst
CLUSTER=local PROJECT_ROOT=<upstream> DATA_PATH=<any dir> PYTHONPATH=<upstream>/src \
    make_conditioned_refs.py OUT \
    ppi_bb_only_trka=ppi_bb_only_trka.cif:design,3d_coordinate_conditioning,hotspot_conditioning,ppi_refolding

pin_segment_lengths.py <upstream>/data/benchmarks/ppi/ppi_bb_only/13_BBF14.cif.zst ppi_bb_only_bbf14.cif.zst
zstd -d ppi_bb_only_bbf14.cif.zst
CLUSTER=local PROJECT_ROOT=<upstream> DATA_PATH=<any dir> PYTHONPATH=<upstream>/src \
    make_conditioned_refs.py OUT ppi_bb_only_bbf14=ppi_bb_only_bbf14.cif
```

```bash
# all20.cif is partial_all20_input.cif.zst unpacked; 9cc5.cif is de_novo_proteins/9CC5, pinned and unpacked
add_condition_columns.py rasa-hotspot all20.cif all20_rasa_hotspot.cif
add_condition_columns.py centroid 9cc5.cif de_novo_9cc5_centroid.cif
CLUSTER=local PROJECT_ROOT=<upstream> DATA_PATH=<any dir> PYTHONPATH=<upstream>/src \
    make_conditioned_refs.py OUT all20_rasa_hotspot=all20_rasa_hotspot.cif \
    de_novo_9cc5_centroid=de_novo_9cc5_centroid.cif
```

The chain-centroid condition was also checked on the coordinate-conditioned
branch, which no committed fixture covers: the same `centroid` command on the
unpacked `ppi_bb_only_bbf14.cif.zst`, run through `make_conditioned_refs.py`,
matches `featurize` on every key.

## Checked but not committed: the five unresolved-atom inputs

The five scored inputs with a real atom that has no coordinate --
`ppi_all_atom/il7ra`, `ppi_bb_only/il7ra`, `ppi_all_atom/pdl1`,
`ppi_bb_only/pdl1` and
`ss_conditioned_proteina/3wzs_light_2d_and_seq_conditioned_from_train` -- were
run through `pin_segment_lengths.py` and `make_conditioned_refs.py` with the
commands above, no `metrics_tags`, and compared key by key against `featurize`.
All five match. No file is committed: the four `ppi_*` inputs are the families
`ppi_bb_only_trka` and `ppi_bb_only_bbf14` already stand for, and the NaN they
carry is stated in `NOTES.md` instead.

## Restore on benchmark inputs

The output side of the section above: for a scored benchmark input, the
structure the upstream design code restores from a decoded sample, compared
against `restore_structure` in `test_restore_conditioned.py`.

A real design needs a GPU and a checkpoint, and the restore step reads neither.
`make_decoded_samples.py` stands a design in for the model: every token keeps
the atoms the input gave it, every token whose residue the input leaves open
decodes to glycine, and the coordinates are the input's own. It runs the real
decode policy on that, so the result is a decoded sample of the shape a run
produces. Both sides then start from that one sample, and the comparison is of
the restore step alone.

| File                  | Content                                                                                           | Produced by               |
| --------------------- | ------------------------------------------------------------------------------------------------- | ------------------------- |
| `<case>_decoded.npz`  | the decoded sample of the stand-in design: `coors`, `atom_mask`, `residue_type`, `padding_mask`   | `make_decoded_samples.py` |
| `<case>_restored.npz` | the structure upstream's export restores from it: `coord` and one `ann/<category>` per annotation | `make_restore_refs.py`    |

Only `<case>_restored.npz` is committed; the decoded sample is rebuilt from the
input by the first script, which is also what the test calls. The upstream steps
are `process_single_sample_to_atom_array` and `annotate_unindexed_insertion`,
which is what an inference run calls before it writes the design.

```bash
# <case>.cif.zst is the pinned input already committed for the featurize comparison
python make_decoded_samples.py OUT <case>=<case>.cif.zst          # BioIR venv
zstd -d <case>.cif.zst
CLUSTER=local PROJECT_ROOT=<upstream> DATA_PATH=<any dir> PYTHONPATH=<upstream>/src \
    make_restore_refs.py OUT <case>=<case>.cif                     # upstream venv
```

The cases: `de_novo_9cc6`, `ppi_bb_only_bbf14`, `ppi_bb_only_trka`,
`monomer_ig_monomer_short`, `motif_indexed_1qjg`, `motif_unindexed_1bcf`,
`mcsa37_no_ligand_m0110`, `motif_internal_coords_1qjg`, `mcsa37_m0110`,
`sm_binder_sam`, `centroid_heme_b`, `mcsa37_m0717` and `pseudoknot_w05`.
`mcsa37_m0717` is `mcsa/mcsa_37/M0717_1x7d`, pinned the same way as the rest: a
free ornithine, which is a residue the vocabulary names and the twenty do not,
on a chain the request states as a non-polymer entity. `pseudoknot_w05` was
already committed for the featurize comparison and is the RNA case.
`de_novo_9dcz` is `structure_prediction/de_novo_proteins/9DCZ`, pinned the same
way, and is committed for its file alone: it fixes `MLY` at 24 positions of two
chains. The three before them hold a ligand, and their inputs were already
committed for the featurize comparison:
`mcsa37_m0110` bonds three ligand chains to one another beside an unindexed
motif, `sm_binder_sam` is a binder around one 27-atom ligand, and
`centroid_heme_b` draws its ligand as SMILES, so the input states the only
`chem_comp_atom` and `chem_comp_bond` rows that name it.
`de_novo_9cc6.cif.zst` is `structure_prediction/de_novo_proteins/9CC6`, which
has no expandable segment and is only recompressed.
`mcsa37_no_ligand_m0110.cif.zst` is `mcsa/mcsa_37_no_ligand/M0110_1c0p` pinned
the same way as the rest, and is new with the restore of an unindexed region;
`motif_unindexed_1bcf.cif.zst` was already committed for the featurize
comparison.

The last two inputs leave part of themselves unindexed. Upstream drops four
columns from both sides before it joins that region back on
(`_INSERTION_MAPPING_IGNORED_ANNOTATIONS`: `atom_id`, `b_factor`,
`coord_to_be_noised` and `original_global_index`), so its restored array holds
no value for them and the comparison skips them. Its own log says what the
reference is: `Did not map any unindexed regions to generated tokens`.

## An unindexed motif placed on the design

The section above restores a design without the insertion head's logits, so an
unindexed motif stays unmapped. With the logits an inference run maps each
unindexed token onto a generated one and moves the motif there. For the same
cases, `<case>_insertion.npz` holds the structure upstream's export produces
that way, compared against `restore_design` in `test_restore_insertion.py`.

- `make_insertion_refs.py` writes `<case>_insertion.npz` with the restored
  structure, `insertion_logits` and the mapping arrays `mapping_source` and
  `mapping_target`.

The logits are a seeded draw, saved in the reference, so both sides read the
very same matrix. The decoded sample is the stand-in of
`make_decoded_samples.py --designed GLN`: glutamine holds the motifs of the
`mcsa` cases by name or by element, where the default glycine holds none beyond
the backbone and upstream could only ever drop the mapping. It is rebuilt by
the test and not committed, as the plain decoded sample is not.

```bash
python make_decoded_samples.py --designed GLN OUT <case>=<case>.cif.zst       # BioIR venv
zstd -d <case>.cif.zst
CLUSTER=local PROJECT_ROOT=<upstream> DATA_PATH=<any dir> PYTHONPATH=<upstream>/src \
    python make_insertion_refs.py OUT <case>=<case>.cif                       # upstream venv
```

The cases are `mcsa37_no_ligand_m0110`, `mcsa37_m0110` and
`mcsa1j79_unindexed_tip`, where upstream applies the mapping, and
`motif_unindexed_1bcf`, whose 32 motifs no single residue holds, so upstream
drops the mapping and the case pins that path. `mcsa1j79_unindexed_tip` is the
input of the NIM's enzyme sample; its fixed coordinates sit one measured
translation from restore's, which predates this comparison and is asserted
rather than tolerated (`NOTES_RESTORE.md`).

`pin_segment_lengths.py` runs in any environment with `zstandard`.
`make_conditioned_refs.py` runs from the upstream tree with the interpreter of
its environment, and decompressed inputs. Both are in this directory. The
other tags are in `configs/datasets/val/` of the upstream tree.

## Two sample requests of the RFD4 NIM

`mcsa1j79_unindexed_tip` and `ss3wzs_sparse_masks` are the annotated mmCIF of
`sample_requests/01_annotated_cif_enzyme.json` and
`sample_requests/25_secondary_structure_conditioning.json` of the NIM
(`rfd4-nim`, branch `1.1.0`), taken from the request's `file.content`
verbatim and compressed. Their batches come from the commit above, with
`make_conditioned_refs.py` and no tag, so they state what upstream builds from
the input, not what the NIM sampler does with it. The first holds an unindexed
aspartate that states its two tip atoms and no `CA`. The second states
`_atomize`, `_mask_sequence_1_residue`, `_mask_n-terminus_1_residue` and
`_mask_c-terminus_1_residue` as sparse integer categories. Upstream reads the
integer `1` of a boolean annotation as false, so none of them marks an atom;
the 37-atom ligand is atomized because no vocabulary names it.

## The file of a benchmark design

`de_novo_9cc6_generated.cif.zst` is the file upstream writes for the restored
design above, through atomworks' `to_cif_file`, which is what an inference run
writes. It is the writer's case of several chains: two chains in two entities,
so the entity categories are loops rather than single rows, and a wrapped
sequence becomes a text field inside one. Its input also states a crystal cell.

```bash
# after <case>_decoded.npz, in the upstream venv, with the same environment as above
to_cif_file(annotate_unindexed_insertion(...), "<case>_generated.cif",
            id="design", date="2000-01-01", time="00:00:00")
```

`pseudoknot_w05_generated.cif.zst` and `de_novo_9dcz_generated.cif.zst` are the
same file for the nucleic-acid and the modified-amino-acid cases: an RNA chain
whose residues the design replaces, and a chain whose `MLY` positions make the
entity non-standard and every backbone bond at them a `_struct_conn` row.

`sm_binder_sam_generated.cif.zst` is the same file for the ligand case: one
non-polymer entity beside the binder's polymer entity, and the ligand's atoms
and bonds printed from the dictionary. It is written by the command above and
keeps the `_entry.author` the run stamped.

`_entry.author` is the login of whoever ran it. The committed multi-chain file
states `unknown_user` instead, which is the writer's own default; nothing else
is edited.

## Workflow comparisons

`test_design_workflow_matches_upstream` runs the registered RFProteína
workflow inline and pipelined with seed 11. It compares the batch the model
receives, including the chain and molecule IDs, and the mmCIF the writer
saves. The unconditional and partial cases replay the recorded predictions
above. The other five use the fixed predictions from
`make_decoded_samples.py` to test the data pipeline independently of model
sampling.

The motif, PPI, enzyme and RNA inputs are `motif_indexed_1qjg`,
`ppi_bb_only_trka`, `mcsa37_m0110` and `pseudoknot_w05`. The enzyme case
uses the export without insertion logits. The DNA input
`dna_7m5w_structure_context.cif.zst` comes from
`data/benchmarks/dna_binder/dna_binder_denovo_val/7m5w_structure_context.cif`
at the public RFD4-Proteina revision
`9b9177c3bcd083cb9f6d0d022e948e3169b86b93`. `pin_segment_lengths.py` fixes
the segment lengths and preserves the legacy mask columns.

The DNA batch and the four new `*_generated.cif.zst` files use the same
upstream revision as the other reference batches, `3bb289f120f3`, with
AtomWorks 3.0.4 and Biotite 1.6.0. The batch follows
`make_conditioned_refs.py` without a metric tag. The files use the restored
arrays described above and AtomWorks' `to_cif_file`. The comparison checks
the block name and entry against the request ID and writer defaults. Only the
coordinate values in `condition_coordinate_1_atom` and
`annotation_coords-with-insertion_1_atom` use the existing absolute and
relative tolerances of `1e-6`. The printed atom coordinates and all other
columns must match exactly.

A separate replay against the public revision `9b9177c3bcd0` used its
centering and annotation conventions and accounted for the chain-centroid
key rename described above. All seven cases matched on the printed atom
coordinates. Three differences remain against that revision on both backends.
The public code averages in float32, while BioIR uses float64. The largest
absolute differences in the partial and DNA batches were `3.14e-6` and
`1.03e-6`, respectively. For the fixed RNA predictions, no input atom
names survive the substitution. The public exporter writes `.` in the
per-atom source column, while BioIR retains the residue source labels.
