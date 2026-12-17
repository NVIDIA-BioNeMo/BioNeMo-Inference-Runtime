---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
{}
---

# Notes: decode policy, restore and writer

This is the data-out half of the design slice: what the host does after the
sampler and the numerical decoder have run. It covers protein chains, however
many, with the conditions the design task states, and an unindexed region of
the input. Every claim below rests on a result that the upstream design code
produced (`data/PROVENANCE.md`).

## Files

- `bionemo_ir/models/rfproteina/components/restore.py`:
  `condition_features_on_sequence`, `decode_to_atoms`, `restore_structure`.
- `bionemo_ir/data/writers/design_cif.py`: `design_cif_text`,
  `write_design_cif`.
- `bionemo_ir/data/schemas/amino_acid_components.py`: one file beyond the brief.
  It holds the dictionary's atoms, ideal geometry and bonds of the twenty amino
  acids (`standard_component`). The writer prints `_chem_comp_atom` and
  `_chem_comp_bond` from it, and restore takes the order and the values of
  created atoms from it. A table of 387 atoms and 373 bonds does not belong
  inside a writer, and no other BioIR module holds it.
- `tests/experimental/design/test_restore.py`, `test_writer.py`, and the
  reference artifacts listed in `PROVENANCE.md`.

## What was ported, from where

All names are the upstream's. The model class and package are left unnamed on
purpose.

- The sample formatting of the design model (`_format_sample_local_latents`):
  the substitution of the sequence condition becomes
  `condition_features_on_sequence`; the rest becomes `decode_to_atoms`.
- The autoencoder's `decode_predictions`: the residue-type policy, the atom
  selection from the presence logits and the legal-slot mask become steps 1 and
  2 of `decode_to_atoms`.
- `get_allowed_residue_type_mask`, `get_atom_mask` and `compute_ae_masks`:
  derived from `ResidueVocabulary` (`allowed_residue_types`, `atom37_occupancy`)
  and from the features. Tests compare both tables with upstream's.
- The structure export (`process_single_sample_to_atom_array`),
  `copy_generated_coordinates_to_input`,
  `_broadcast_src_component_residue_wise`, `annotate_unindexed_insertion` and
  the expandable-segment defaults: `restore_structure`.
- `atom_array_from_encoding`, `polymer_terminal_oxygen_mask` and biotite's
  `standardize_order`: `_generated_atoms` and `_in_dictionary_order`.
- atomworks' `to_cif_file` with biotite's `set_structure` and
  `CIFCategory.serialize`, and the builders of `_entity*`, `_chem_comp`,
  `_chem_comp_atom` and `_chem_comp_bond`: `design_cif.py`. It is a rewrite on
  numpy, not a call.

## Contracts

`decode_to_atoms`:

```python
decode_to_atoms(predictions, features, sequence_logits, *,
                condition_on_sequence=True, backbone=None)
```

- `predictions` is the numerical decoder's result for the substituted features:
  `coors_nm`, `emit_mask`, `aatype_max`, `atom_presence_logits`.
- `features` are the batch features before any substitution. The policy reads
  `padding_mask`, `is_in_context_conditioning`, `supports_local_latent`,
  `condition_sequence_1_residue`, and when present `token_type` and
  `condition_CoordinateGroup_1_atom`.
- The lead runs `condition_features_on_sequence(features, logits)` first, hands
  the result to the numerical decoder, then calls `decode_to_atoms` with the
  original features. The function substitutes again, which is cheap and keeps
  the call self-contained.
- `backbone` (the sampled `bb_ca`, nanometers) is needed only when a token has
  no latent. The brief's signature has no state argument, so this is an added
  optional keyword.
- The result has `coors` in ångströms, `atom_mask`, `residue_type` (`-1` outside
  the emitted tokens) and `padding_mask`.

`restore_structure(decoded, features, structure)` takes the realized input, one
residue per token in batch order, and returns an `AnnotatedStructure` with
`categories == {}`. `design_cif_text` derives the entity and component
categories from the atoms.

The output columns are the ones upstream writes. Restore reads these input
annotations: the conditions listed below, and `label_entity_id`, `charge` or
`pdbx_formal_charge`, `chem_comp_type`, `atom_id`.

- Always written, in registry order: the two segment bounds (reset to `-1`),
  `atomize`, `condition_sequence_1_residue` (the input's residue value),
  `annotation_src-coordinate-conditioned-region_1_atom`,
  `annotation_src-component_1_residue` (the input's one value other than `.`),
  `annotation_src-index-group_1_atom`, `is_unindexed_insertion`,
  `condition_InternalCoordinate_1_atom`, `condition_CoordinateGroup_1_atom`.
- Written only when the input has them, as upstream does:
  `condition_coordinate_1_atom`, `condition_index_1_residue`,
  `condition_hbond_1_atom`, `condition_index-group_1_token`.
- Written for the writer: `label_entity_id`, `pdbx_formal_charge` (integers),
  `chem_comp_type`, and `atom_id` when no residue gained an atom.
- Written for the writer: `b_factor_dropped`, when the design leaves part of
  its input unindexed and upstream's join therefore drops the B factors.
- Not copied: every annotation that is not a condition, such as `token_id`,
  `chain_type` or `molecule_iid`. Upstream's writer does not write them either.
  A condition column that restore does not handle is an error, not a drop.

## Upstream behavior that restore reproduces

The reference case in brackets exercises each point. A patched port failed the
tests for the policy tables, the terminal oxygen, the dictionary order (both
directions), the three-decimal rounding and the component type.

- A chain of several residues loses `OXT` on both sides: the decoded atoms and
  the input atoms. A chain of one keeps it (`unc_all20`, `len1_lys`).
- A residue whose name and atom names equal the input's keeps its atoms, order
  and annotations and takes the new coordinates (`part_same`). Any other residue
  is renamed. Atoms the decoder did not place are removed, atoms both have keep
  the input's annotations, and atoms only the decoder placed are created from
  the dictionary, with `hetero` false, occupancy 1, B factor NaN and the
  dictionary's element and charge (`part_mutate`).
- Created atoms follow the kept ones, and the atoms of every residue are
  reordered to the dictionary's order only when some residue gained an atom
  (`perm_shrink` and `perm_mutate`). Without a gain, a shuffled input order
  survives.
- A residue that only loses atoms, such as `GLU` to `GLY`, keeps the input
  atoms' `chem_comp_type`. The first residue of a name sets that name's
  `_chem_comp.type`, so the partial fixture's `GLY` reads `L-PEPTIDE LINKING`
  (`part_mutate`).
- Without a gain, `atom_id` survives and the loop's `id` column moves behind
  `auth_atom_id`, counting from zero with gaps (`part_same`, `all20_same`). With
  a gain, `id` counts from 1 at the end of the loop.
- Residue-level columns come from the input residue, so a fixed residue keeps
  its sequence condition (`part_fixed`).
- Three decimals: `np.round` on the stored dtype, then the shortest text of the
  number, so `-0.0004` prints `-0.0` and `12.0` prints `12.0`.

## What is rejected, and where

All raise `NotImplementedError` unless noted, and name the condition.

- Restore, on the structure: a glycan and the unknown residue `UNK`, the two
  classes of the vocabulary whose atom37 layout the vendored table does not
  state as the upstream resource does (a segment name such as `100-100` raises
  `ValueError`: realize it first); an
  unindexed insertion or a coordinate-conditioned region from an earlier design;
  a condition of more than one value per atom. `ValueError` for a residue-level
  condition that varies inside a residue, for a residue indexed only in part,
  and for an input that is in-context throughout.
- Restore, on the batch: a token without a latent that is not one atom of a
  ligand, a token type other than protein, nucleotide, modified amino acid or
  atomized, a batch of more than one sample. `ValueError` when the batch and the
  input disagree on which tokens are in-context.
- Restore, on the design: `ValueError` when it drops an atom whose coordinate
  the input fixes, and when a coordinate group of fewer than three atoms would
  have to be fitted onto it.
- Restore, on the decoded sample: a class that is `<M>` (`ValueError`), not
  decoded (`-1`), not an amino acid, or `UNK`. `ValueError` for an atom in a
  slot the residue lacks, a token without atoms, a token count that differs from
  the structure's, a feature mask that disagrees with the sample's, a
  residue-level column that varies within a residue, several source components
  in one residue, and a repeated atom name.
- Writer: a residue whose chemistry neither the table of the twenty, nor the
  dictionary, nor the structure's own rows state -- `<M>` and an unrealized
  segment among them -- and a design of no polymer chain at all. `ValueError`
  for no atoms, an empty or space-bearing `entry_id`, a column of Python
  objects, an annotation of more than two dimensions, a path that does not end
  in `.cif`, `.cif.gz` or `.cif.zst`.
- Policy: `ValueError` for absent sequence logits when conditioning, logits over
  other than 147 classes, a missing feature, a token type outside `[0, 7)`, and
  a token without a latent when `backbone` is not given.

## Several chains

Restore covered one chain. Two things in it read the chain:

- **The terminal oxygen.** It is the end of a polymer, so it goes from a chain
  of more than one residue and stays on a chain of one. The count is now per
  chain, as upstream's `polymer_terminal_oxygen_mask` is, so a free amino acid
  beside a protein chain keeps its oxygen while the chain loses one.
- **The atom numbers.** An input that states no `atom_id` of its own has its
  atoms numbered by position, and upstream numbers them *after* it drops those
  oxygens. With one chain the dropped oxygen is the last atom and the two
  agree; with several it sits in the middle, so every atom of a later chain
  moves down by one. Three of the seven `de_novo_proteins` inputs show it.

Nothing else did. Residues are already grouped by chain, and every column is
read per residue.

Verified against the upstream restored structure of **11 real benchmark inputs
with several chains**: seven `de_novo_proteins` and the four `ppi_*` inputs that
several chains alone make pass (`13_BBF14` and `14_CrSAS6`, each in
`ppi_all_atom` and `ppi_bb_only`). Every atom, field and column matches.
`de_novo_9cc6`, which states no atom numbers, and `ppi_bb_only_bbf14`, whose
target chain fixes its coordinates, are committed as the fixtures.

The writer still refuses more than one chain, so a design of several chains can
be restored and not yet written. That is the next capability of `design_cif.py`,
not of restore.

## A condition restore has no rule for

A hotspot, a CATH label, a solvent-exposure bin, one of the six interaction
conditions, a chain centroid, a terminus flag: restore does nothing with any of
them, and used to refuse every `condition_*` or `annotation_*` column it did not
name. Upstream's export leaves them on its array with the input's values, so
restore now carries each one:

- A column whose name ends `_1_residue`, `_1_token` or `_1_chain` states one
  value per residue. It is read as one, which raises when it varies inside a
  residue, and written on every atom of that residue.
- Any other column travels atom by atom. An atom the design created takes its
  residue's value where the column is residue-level, and the column's empty
  value otherwise: NaN for a float, `.` for text, zero for the rest.
- A column of more than one value per atom is refused. A pair annotation such as
  `condition_basepair_2_residue` indexes atoms, and the design's atoms are not
  the input's; the reader keeps those in `categories` rather than `annotations`,
  so no scored input reaches the check.

`condition_hbond_1_atom` was one of the refused columns and is now carried like
the rest, rather than reset to zero.

The order the columns are written in is the one upstream's writer uses, read off
the files it writes. With 103 of those files in hand the order is now a
topological sort of them rather than a reading of three: the hotspot, the six
interaction conditions and the solvent-exposure bin come first, then
`condition_index-group_1_token`, then the secondary structure, the CATH label
and the nucleic-acid state. The two terminus flags sit earlier still, right
after the sequence condition. Only the order among the interaction conditions
is a guess, since no file states two of them.

Verified against the upstream restored structure of **48 real benchmark inputs
that carry such a condition**: 42 `ppi_*` with hotspots, four with a CATH label
and two with both. `ppi_bb_only_trka` (hotspots) and `monomer_ig_monomer_short`
(a CATH label) are committed as the fixtures.

### The created-atom default is still not verified

No comparison has an atom the design creates: the stand-in design keeps the
atoms the input gave each token, and a real design creates one only when it
renames a residue to a larger one. What a created atom's condition should be
therefore rests on reading upstream's template path, not on a batch. The two
real engine runs below did not create one either.

## A fixed coordinate

`condition_coordinate_1_atom` states where an atom of the motif has to sit, and
`condition_CoordinateGroup_1_atom` puts it in group `0`, the absolute group.
Restore used to refuse both. It now carries them into the output, which is what
upstream's export leaves on its own array, with three rules:

- **The values come from the batch, not from the structure.** The structure's
  column states the condition in the frame of the input file; the batch states
  it in the frame the centring left the coordinates in, which is the frame the
  decoded coordinates are in. Reading the batch is therefore the only way the
  condition and the coordinate it talks about agree, and it needs no second
  copy of the centring.
- **A conditioned atom names its source region.** `annotation_src-coordinate-`
  `conditioned-region_1_atom` takes the source component of its residue on an
  atom the input fixed, and stays `.` elsewhere. That is upstream's
  `_merge_indexed_coord_conditioning_into_src`, which runs for an indexed motif
  with no unindexed token at all.
- **A design that drops a fixed atom is refused.** Upstream raises the same way
  in `copy_generated_coordinates_to_input`: an inventory without the atom cannot
  hold the motif the request states.

The 28 `condition_sequence-probability-*_1_residue` columns come with it. They
are not in the input file; upstream's pipeline derives them from the sequence
condition and they survive into the restored array, so restore carries them from
the batch, present only when the input fixes a residue.

Verified against the upstream restored structure of **19 real benchmark
inputs**: all 15 `motif_indexed` inputs, the three `monomer` inputs and
`motif_data_aa/1bcf_aa`. Every atom, every typed field and every column matches,
and no column upstream writes is missing. `motif_indexed_1qjg` is committed as
the fixture of the family.

## An unindexed region

A region the input leaves unindexed is in-context conditioning: the model reads
it, and the design does not contain it. Restore refused every such input, on
the reading that mapping the region back onto a generated token needs the
insertion head's logits, which this module is not given.

**The structure needs no such thing.** Upstream's
`process_single_sample_to_atom_array` splits the input on the index condition
before it restores anything, and restores the indexed side alone. The head's
logits feed only the two extra results, `full_array_with_unindexed` and
`predicted_insertion_mapping`; the parameter `insertion_logits` defaults to
`None`, and without it `annotate_unindexed_insertion` runs with an empty
mapping and leaves the unindexed-region columns (`SA_CRDSRC`, `SA_IDXGRPSRC`,
`SA_UII`) at their defaults, saying so in its own log: `Did not map any
unindexed regions to generated tokens`. `make_restore_refs.py` has always taken
that path, so the oracle for these inputs was already well defined.

Two things were measured rather than assumed.

- **The batch does not reorder the tokens.** For all 15 `motif_unindexed`
  inputs, the batch's `is_in_context_conditioning` over the non-padding tokens
  equals the input's unindexed residues, residue for residue, in order.
  Upstream assumes the same: it indexes `non_padding_indices` with a mask built
  from the array's token order.
- **An unindexed token carries no latent.** For the 52 inputs that the
  capability unlocks, `~supports_local_latent` over the non-padding tokens
  equals `is_in_context_conditioning` exactly. That is why the capability
  unlocks 52 rather than 0: dropping the unindexed tokens drops the tokens
  without a latent with them.

Restore therefore drops the unindexed residues from the input and the decoded
sample together, checks that the batch agrees on which tokens are in-context,
and restores the rest. A residue indexed only in part is a `ValueError`, as it
is upstream. An input that is in-context throughout is a `ValueError` too: it
states no design.

### Placing the region back on the design

Restore now takes the logits too, and with them it does what an inference run
does. `_insertion_mapping` reads them as upstream's
`build_predicted_insertion_mapping` does: per chain, the assignment of
unindexed tokens to distinct generated tokens that maximizes the sum of the
logits. `_place_motifs` is `annotate_unindexed_insertion`: over the mapped
token it sets `is_unindexed_insertion` and the source index group, and onto the
atoms the motif's atoms land on it copies every one-body condition the motif
states, the motif's coordinate group, its source component as the source
region, and its fixed coordinates as the staged ones. Which atom lands where is
upstream's rule: by name, then by element, closest first.

Two paths, both pinned in `test_restore_insertion.py` against the upstream
export of the same sample and the same logits:

- the mapping is **applied** (`mcsa37_no_ligand_m0110`, `mcsa37_m0110`,
  `mcsa1j79_unindexed_tip`), and
- the mapping **cannot be applied** and the whole region is left unannotated
  (`motif_unindexed_1bcf`), which upstream does on any `ValueError` and says in
  its log: `Could not apply the insertion mapping`.

A mapped token that already states a copied condition with another value is a
`ConditionConflictError` on both sides, and deliberately not a `ValueError`:
the request contradicts itself, so the sample fails rather than quietly losing
its motif.

An unindexed token the mapping does not cover is left unmapped rather than
placed. Upstream refuses to unindex a non-polymer at all
(`expand_unindexed_motifs`: `assert motif.is_polymer.all()`), so one atom of a
ligand never reaches its export and there is no behaviour to copy. BioIR's
featurizer accepts such an input, so restore keeps restoring it as it did
before the mapping existed, logs what it skipped once per request, and the
metric counts the token unmapped. It is **not** counted as a sequence
mismatch: that count says the model put the wrong residue where a motif was
asked for, which cannot be said of a token no target was ever sought for.
`test_an_unindexed_ligand_atom_restores_and_is_never_placed` and
`test_an_unmappable_ligand_atom_is_not_counted_as_a_sequence_mismatch` pin
both halves, with logits and without.

The comparison checks three differences from upstream.

- **Sequence columns on inserted residues.** Upstream can leave sequence
  conditions and probabilities unset on unmatched atoms. BioIR fills each
  stated value across its inserted residue so reading the first atom gives
  the same answer as reading any other. The test preserves every stated
  reference value and checks that only missing values in that residue change.
- **The source component of a designed residue.** Upstream's mapping path
  concatenates the design with the unindexed region, and the join leaves
  `annotation_src-component_*` at its default on every residue the design
  wrote, although its own no-mapping path keeps the realized segment's label
  there. Restore keeps the label, which the writer and the service's provenance
  columns read. Where upstream still states a label the two agree, and the test
  asserts exactly that.
- **The fixed coordinates of `mcsa1j79_unindexed_tip`.** For the input of the
  NIM's enzyme sample, upstream's conditioned coordinates sit one constant
  translation from restore's — `0.23611, 0.02637, 1.29270`, the same vector on
  every atom whose coordinate the request fixes, to the last digit. **It is not
  the mapping's doing.** Restoring the same sample with no logits at all leaves
  the same vector on the same atoms, so it is older than this change and the
  featurize comparison, which passes on the batch's own
  `condition_coordinate_1_atom` for this input, does not see it either. The
  case is compared here all the same, with that translation named and
  asserted: every other atom must match exactly, the moved ones must move
  together, and every other case's translation must be zero.

The 28 sequence-probability columns moved with it. Whether the pipeline derived
them at all is a property of the whole input, so an input that fixes a residue
only inside an in-context region still carries them, NaN on every generated
token. Deciding their presence after the split wrote none, and all 52 inputs
failed on exactly that.

### What the comparison cannot see

Upstream drops four columns from both sides before it joins the unindexed
region back on (`_INSERTION_MAPPING_IGNORED_ANNOTATIONS`: `atom_id`,
`b_factor`, `coord_to_be_noised`, `original_global_index`), so its restored
array holds no value for them at all and the comparison skips them. Restore
keeps `atom_id` and `b_factor`, because the writer reads them.

Verified against the upstream restored structure of **all 52 inputs the
capability unlocks**: 37 `mcsa_37_no_ligand` and 15 `motif_unindexed`. Every
atom, every typed field and every column matches.
`motif_unindexed_1bcf` and `mcsa37_no_ligand_m0110` are committed as the
fixtures.

## A motif placed inside its own group

An internal coordinate states where an atom sits relative to the others of its
coordinate group rather than in the frame of the structure. Restore carries the
condition from the batch, as it carries the absolute one, and stages the motif
the way upstream's `insert_internal_coord_conditioned_groups` does: each group
is fitted onto the design's own coordinates with one rigid transform, and the
fit lands in `annotation_coords-with-insertion_1_atom`. The design's own
coordinates are untouched.

The fit is the Kabsch one biotite's `superimpose` performs, written out in
numpy: centre both sets, take the singular value decomposition of their
covariance, flip the last axis when the rotation would be a reflection. A group
of fewer than three atoms is refused, because a rigid fit is not determined by
fewer.

An atom placed that way also names its source component in
`annotation_src-coordinate-conditioned-region_1_atom`. Upstream's
`_merge_indexed_coord_conditioning_into_src` includes `C_CRDGRP.is_internal`
atoms beside the absolutely placed ones, so the two kinds get the same label.

Verified against the upstream restored structure of **all eight
`motif_indexed_internal_coords` inputs**, which are every scored input that
carries one. Every atom, every typed field and every column matches, within the
frozen float tolerance. `motif_internal_coords_1qjg` is committed as the
fixture.

## The staged coordinates

`annotation_coords-with-insertion_1_atom` was listed as a column restore does
not write and need not, "a metric input rather than part of the structure".
Upstream's writer does write it, so a design file without it differs from
upstream's. Restore now writes it, and the comparison no longer excludes it.

It is the design's own coordinates with the conditioned motif put back: an atom
the request places absolutely takes the place the request names, an atom placed
inside its group takes its seat in that group's fit, and every other atom keeps
the design's coordinate. It is written when the design carries a coordinate
condition, and also when the input leaves part of itself unindexed: upstream
sets it on the unindexed region before the join, and the join gives the
generated side the column at its NaN default.

## Several chains, in the file

The writer refused more than one chain or entity. It now groups the chains into
entities as upstream's `_build_entity_categories` does, which was read off that
function rather than guessed:

- a chain takes the entity of its first residue;
- the entities come in sorted order of their id;
- each entity lists its chains in `pdbx_strand_id`, comma-joined, in the order
  the chains appear in the structure;
- the sequence and the residue numbers of an entity are its **first** chain's,
  which upstream calls the representative.

Three things followed from reaching those files.

- **A loop can carry a line break.** The writer refused one, on the reading
  that only a single-row category can hold a text field. The wrapped sequence
  of an `_entity_poly` row of several entities is exactly such a value, and
  biotite writes it as a text field on lines of its own, with the column still
  padded to its full width. The refusal is gone; the value reads back
  unchanged.
- **A crystal cell travels with the design.** Upstream keeps no cell: it keeps
  the three vectors that span it, in single precision, and derives the lengths
  and angles back from them when it writes. The turn is not exact, so the file
  states a cell slightly different from the input's -- `98.029` comes back
  `98.02899`. Restore makes the same turn. The cell is the **only** category of
  the input file that reaches the design: `_struct_conn`, `_rfd_design` and the
  rest describe the input, and upstream writes none of them.
- **The categories a structure carries come before the annotation
  categories**, which is where upstream puts the cell. They used to come after.

The writer stage of the workflow mirrored the old scope and fell back to
biotite's generic writer, which keeps the atoms and drops every condition
column. Only a residue outside the twenty standard amino acids falls back now.

Verified against the file upstream's `to_cif_file` writes for **all 55 scored
inputs of several chains** that restore covers: 24 `ppi_all_atom`, 24
`ppi_bb_only` and seven `de_novo_proteins`. Every category, every column and
every value matches on seven of them, byte for byte; the other 48 differ in one
way only, below. `de_novo_9cc6_generated.cif.zst` is committed as the fixture:
two chains in two entities, a text-field sequence, and a crystal cell.

### The one difference from the upstream file

`condition_coordinate_1_atom` agrees with upstream's to about seven digits and
no further: `13.281432151794434` against `13.281431868995549`. Restore reads
the condition from the batch, where it is `float32`, because the batch states
it in the frame the centring left the coordinates in. Upstream keeps it in
`float64` throughout. The structure's own column is `float64` and exact, but it
is in the frame of the input file; the two differ by one translation, which is
the centring, and recovering that translation from the batch recovers it only
to `float32` as well. Closing the gap means repeating the centring in double
precision, which is a second copy of a step restore deliberately does not own.

The difference is inside the frozen comparison tolerance (`atol=rtol=1e-6`), so
the structure comparison passes; it is visible only in the text of the file.
Nothing else differs: the 48 files match upstream in every category, every
column and every other value.

## Tolerances

Frozen before the first comparison. Integer, bool and string results compare
exactly. Floats compare with `atol=1e-6` and `rtol=1e-6`; the policy's results
happen to be bit-identical to upstream's, and the file text is identical. The
file holds coordinates rounded to three decimals, so the file is compared with
the structure's rounded coordinates.

## Evidence

- Both runs: `decode_to_atoms` on the recorded decoder result equals the
  recorded `sample_formatting` result in every key. `restore_structure` and
  `design_cif_text` equal the generated CIF byte for byte once the `_entry`
  stamp of the file is passed in, and category by category through `gemmi`.
- Eight synthetic decoder outputs through upstream's policy: all four result
  keys and the substituted sequence agree, including token kinds, tokens without
  a latent, fixed residues, coordinate groups, and `bfloat16` and `float32`
  logits.
- Eleven synthetic decoded samples through upstream's export: every `_atom_site`
  column, the entity, `_chem_comp`, `_chem_comp_bond`, `_chem_comp_atom` and
  `_condition_*` categories agree. They cover all twenty residues, missing
  atoms, mutations, the shuffled order, fixed residues, a chain of one, and a
  real structure with occupancies 0 and 0.5, charges and B factors.
- Run once, not in the suite: the reader and the realization of the other module
  (`read_annotated_structure`, `realize_segments`) feed `restore_structure` and
  give the same two files.

## Findings for the lead

- The vendored vocabulary row `aa UNK` lists no atoms. The upstream resource
  lists `N CA C - O`. A decoder that picks `UNK` therefore yields a token
  without atoms here and with four atoms upstream. The reference cases avoid the
  class, and
  `test_the_legal_atom_slots_per_class_are_the_upstream_ones_except_for_unknown`
  accepts either row. Correct the row in `aa_rna_dna_glycan_ncaa.py`. Restore
  refuses a decoded `UNK` either way.
- `ResidueVocabulary` keeps no residue names. Restore reads them from the second
  field of each vocabulary row.
- `zstandard` is installed only through the `atomworks` test group.
  `write_design_cif` imports it for `.cif.zst`, and the reader needs it too, so
  it belongs in the runtime dependencies.
- `_entry` carries the author and the date and time only when asked. Upstream
  stamps the login and the wall clock, which makes two runs of the same design
  differ.
- Two upstream results look accidental. The no-gain `id` column starts at 0 and
  sits early in the loop, and a mutated residue keeps its predecessor's
  component type. Both are reproduced because the target is equality. Restore
  decides both in `_assemble`, and the writer places `id` in `_atom_site`;
  change them there if they should not survive.
- The writer quotes a value that starts with `#`, `$`, `[` or `]`, or with a
  reserved word, which biotite leaves bare and a reader then misreads. No value
  of a design file starts that way, so the output is unchanged.
- The `categories` of a structure pass through the writer after the
  multi-component annotations. The shape of that field is the reader's choice;
  the writer accepts a leading underscore or a trailing dot on a category name
  and a category prefix on a column.

## A ligand

A ligand, an ion or a water is every residue the model's vocabulary does not
name, and the model reads it one atom at a time: **each of its atoms is a token
of its own**. The batch therefore holds more tokens than the input holds
residues, which the one-residue-per-token correspondence restore was built on
does not cover. Restore now groups the atoms into tokens the way the featurizer
does -- one token per residue, except that an atomized residue is one token per
atom -- and reads a column the input states per residue once per residue, as
upstream's `_broadcast_src_component_residue_wise` does.

What a ligand token carries, each read off upstream's restored array:

- **Nothing of it is designed.** The decoder builds no residue for it: its class
  is `-1`, which upstream checks for and then sets to `<A>`, and its one atom
  sits in atom37 slot 1. Restore keeps the atom the input gave it -- its name,
  its element, its charge, its annotations -- and takes only its coordinate from
  the design. That is upstream's case 1 in
  `copy_generated_coordinates_to_input`, a single-atom token copied directly.
- **It carries no latent.** `supports_local_latent` is false on exactly the
  atomized tokens, so `decode_to_atoms` already placed such a token from the
  sampled backbone. Restore now accepts a token without a latent when it is
  atomized, and only then.
- **`atomize` is true on its atoms**, where restore used to write false
  throughout and refuse an input that said otherwise.
- **Its sequence condition names its own component**, not the mask residue. The
  identity of a ligand is fixed whether or not the request says so.
- **Its component type is the input's**, from the `_chem_comp` category the file
  states, then the dictionary's, then `NON-POLYMER`. The `GSH` of one input
  reads `NON-POLYMER` where the dictionary says `PEPTIDE-LIKE`, and a sugar
  reads `D-SACCHARIDE, ALPHA LINKING` rather than `NON-POLYMER`. Carrying it
  needed one change outside restore: `realize_segments` kept dropping
  `chem_comp` as a category that lists residues, and it states the chemistry of
  a component, so it now survives as `chem_comp_atom` and `chem_comp_bond` do.
- **A hydrogen never reaches the design.** The featurizer drops hydrogens before
  it builds a token, as the upstream pipeline drops them while it loads a file,
  so restore drops them too. Four scored inputs state them, all on a ligand.
- **The terminal oxygen rule skips it.** Upstream's
  `polymer_terminal_oxygen_mask` excludes an atomized atom, so a ligand keeps
  every atom its file gives it.

### The batch is not always in the input's order

The batch puts the in-context pieces **last**: upstream cuts an unindexed region
out of the chain and appends it, one piece per index group. With a ligand the
difference shows, because the ligand chains sit between the designed chain and
the motif in the file and after both in the batch. All 74 inputs that have both
failed on it.

Only the generated tokens have to line up, and they do: both sides list them in
the order the file gives them. Restore therefore selects the decoded tokens by
the batch's own `is_in_context_conditioning` and the input's residues by its
index condition, and checks that the two counts agree. The earlier reading --
that the batch does not reorder the tokens -- held for the 52 protein-only
inputs because there the pieces are already last.

### What the file states

Three things the writer had to learn, each read off the file upstream writes:

- **A ligand chain is a non-polymer entity.** It states its `_entity` row and no
  `_entity_poly` or `_entity_poly_seq` row, which is upstream's
  `_build_entity_categories` for a chain that is not a polymer.
- **Its atoms and bonds come from the dictionary**, through the new
  `dictionary_component`, which reads the wwPDB snapshot biotite bundles row by
  row: the atoms in the dictionary's order with its ideal conformer, the model
  one where it states no ideal one, NaN where it states neither, and each bond
  written from the atom that comes first. Those are the rows upstream prints,
  which it reads from the same snapshot through its own template.
- **A component the dictionary does not name is the input's own.** A ligand
  drawn as SMILES, such as the `L;G` of the centroid inputs, is in no
  dictionary; upstream registers the rows the file states while it reads it and
  prints them back. Restore carries the `chem_comp_atom` and `chem_comp_bond`
  rows of every ligand for that reason, and the writer prefers them to the
  dictionary, which is what the registration does upstream. They agree to the
  digit where both exist, except where a file states a signed zero.
- **A bond between two residues is a `_struct_conn` row**, written before
  `_chem_comp_bond` and the atoms. Upstream writes no such category of its own:
  its design carries the bonds of its input and biotite prints the ones the
  chemistry of a component does not already state. Restore carries the input's
  rows where both partners are still residues of the design and one of them is a
  ligand, and renumbers them from 1. A row that restates a peptide bond is not
  carried, and neither is one whose residues the design no longer holds.

### Where the categories go

Two more facts about the file came out of comparing 103 of upstream's own.

- **`_struct_conn` comes before `_chem_comp_bond`** and the atoms, with the
  categories that state chemistry.
- **`_chem_comp_bond` closes the file** when no residue of the design holds more
  than one atom. Such a design has no bond at all, so biotite writes no category
  for the upstream writer to fill in place and the post-hoc one lands at the end
  instead. A design of placeholders alone is such a design, which is why the
  files of `monomer`, `monomer_ig`, `motif_unindexed` and `mcsa_37_no_ligand`
  differ from the rest.

### A design without B factors

Upstream drops `atom_id` and `b_factor` from both sides before it joins an
unindexed region back on, so **its file states neither** -- no `_atom_site.id`
column of its own and no `B_iso_or_equiv` at all. Restore kept both, on the
reading that the writer reads them, and the written file of such an input was
never compared until now; 31 of the ligand files differ on exactly that. Restore
now says so with `b_factor_dropped`, an annotation the writer reads and never
prints, as it reads `atom_id` and `chem_comp_type`. An all-NaN B factor cannot
stand in for it: the centroid inputs have one and upstream writes the column.

### What is verified

Ten protein-only inputs, one per family, were restored and written again to
check that the shared changes left them alone: all ten match the upstream
structure, and their files match except for the float32 digits below. Their
files had never been compared before -- the earlier round compared the 55
multi-chain ones -- and three of the facts above came from them.

Against the upstream restored structure of **all 92 scored inputs a ligand
unlocks**: every atom, every typed field and every column matches on all 92.
Against the file upstream's `to_cif_file` writes for the same 92: 91 match in
every category, every column and every value except the `condition_coordinate`
and `condition_ChainCentroid` digits below, and 17 match byte for byte. The one
other difference is `ss_conditioned_proteina/3wzs`, whose file also states
`condition_distance_2_atom`, a pair annotation that indexes atoms; upstream
carries it from the input and restore does not, because the design's atoms are
not the input's.

`mcsa37_m0110`, `sm_binder_sam` and `centroid_heme_b` are committed as the
fixtures, with `sm_binder_sam_generated.cif.zst` as the written file.

### The float32 differences

`condition_ChainCentroid_1_chain` now reads from the batch for the same reason
`condition_coordinate_1_atom` does: the centroid travels with the coordinates,
so only the batch states it in the frame the design is in, and only the batch
states it under the name the registry gives it. The batch is `float32` and
upstream keeps `float64`, so the text of the file agrees to about seven digits
and no further, inside the frozen comparison tolerance.

`annotation_coords-with-insertion_1_atom` differs in its last digits for the
internal-coordinate case, the same way: the rigid fit runs in double precision
here and upstream stores the result as `float32`, so the two agree to about
seven digits. It is inside the frozen tolerance.

## A nucleotide and a modified amino acid

The last six inputs stop on a token kind: two `pseudoknot` inputs are RNA, and
four hold a modified amino acid -- `MLY` in two `de_novo_proteins` inputs and a
free `ORN` in the two `mcsa_37` inputs for `1X7D`. Both are residues of the
model's vocabulary with an atom37 layout of their own, so restore needed one
rule rather than two: a token may be any class the vocabulary lays out, and the
atoms of a residue outside the twenty come from the dictionary, as a ligand's
do. The identity of a modified amino acid is fixed whatever the request says,
which is what the featurizer tells the model, so its sequence condition names
the residue as a ligand's names its component.

Only one thing is new in the structure: **the oxygen that ends a nucleic-acid
chain is `OP3`**, not `OXT`, which is upstream's `polymer_terminal_oxygen_mask`
reading the kind of the chain.

### The kind of a chain is the request's, not the design's

A design is free to decode an RNA position to anything the model allows, and
the stand-in design here decodes every free token to glycine. Upstream still
writes `polyribonucleotide`, because `chain_type` travels from the input rather
than being re-derived. Restore therefore states the kind of each chain in the
`chain_type` annotation, which the writer reads and never prints, and takes it
from the request in two steps: the input's own `_entity` category types the
entity a chain belongs to, so a free ornithine the request states as a
non-polymer entity stays one, and the residues say whether a polymer is a
protein or a nucleic acid. Upstream keeps the same fact as the id of its
`ChainType` enum, so the comparison spells its 3, 6, 7 and 8 out.

### What the file states

- **The sequence of an entity is spelled for the kind of its chain.** A residue
  outside the standard alphabet reads `X` on a protein chain and `N` on a
  nucleic-acid one, and the canonical sequence reads the letter of the residue
  the dictionary calls its parent, so `MLY` reads `X` and `K`. An entity holding
  such a residue states `nstd_monomer yes`.
- **A backbone bond at a modified residue is written out.** The chemistry of two
  standard residues already states the bond between them, so biotite prints
  nothing; the bond at an `MLY` is not stated anywhere, so it prints a
  `_struct_conn` row of `covale sing` between the `C` of one residue and the `N`
  of the next. A nucleic-acid chain would link `O3'` to `P`. Restore derives
  those rows beside the ones it carries from the input.

### What is verified

Against the upstream restored structure of **all six inputs**: every atom, every
typed field and every column matches. Against the file upstream writes for the
same six: the two `pseudoknot` files and both `de_novo_proteins` files match
byte for byte, and the two `1X7D` files differ only in the float32 digits of the
coordinate condition. `mcsa37_m0717` is committed as the fixture of a modified
residue the request states as a non-polymer entity, `pseudoknot_w05` of an RNA
chain and `de_novo_9dcz` of a modified residue inside a chain, the last two with
the file upstream writes.

## How far restore gets, and what is left

`scripts/rfd4_design_gap.py --stage write` runs read, realize, featurize,
`decode_to_atoms`, `restore_structure` and `design_cif_text` on every one of the
251 scored RFD4 accuracy inputs, with the stand-in design of
`data/make_decoded_samples.py`. It reports **251 of 251**, restored and written,
up from 153 of each. Nothing of the scored set is left: every input the
featurizer reads, restore restores and the writer prints.

**Count every blocker of an input, not the first.** Ranking by the first one is
misleading: the ligand was worth 92 of the 98 that stopped, and the nucleotide
and the modified amino acid were worth nothing on their own, because every
input that carries one carries a ligand as well.

108 of the designs were compared against the structure upstream's own export
restores from the same decoded sample, and all 108 match: the 92 a ligand
unlocks, the six the last capability unlocks, and ten protein-only ones, one per
family, that check the shared changes left the earlier work alone. 109 of the
files were compared with the file upstream writes: 27 match byte for byte and
108 match in every category, column and value but the float32 digits above.

## Not verified

- A structure of non-standard residues or of ligands: out of scope and refused.
- Restore on an input whose atoms differ from the realized layout that upstream
  builds (hydrogens, `OXT`, alternate locations). The upstream pipeline removes
  hydrogens and `OXT` and numbers atoms by position before the export; restore
  assumes the realization did the same, and numbers atoms by position when
  `atom_id` is absent.
- `UNK` as a decoded residue (see above) and a decoded residue outside the
  twenty.
- Ties in the arg-max over the sequence logits. No reference case holds a tie
  among emitted tokens, so the choice between equal maxima rests on
  `torch.argmax`, which returns the first.
- Insertion codes. Restore copies them from the input, but no upstream reference
  holds one: the realization of the only input that has them dropped them.

## One real run, end to end

A third benchmark input, `sm_binder/SAM`, went through the real design engine on
an H100 after the ligand work: read, featurize, sample, restore, write, with the
same checkpoints and 60 steps. It wrote **1242 atoms**: a binder of 150 residues
on one chain and the 27 atoms of the SAM ligand on another, which the design
places and does not redraw. The file is the annotated one, with both entities,
the ligand's component rows from the dictionary and every condition column. The
geometry is sane: CA bond length 3.83 A with no outlier, no clashing CA, 141
contacts between the binder and the ligand, and the motif backbone 1.39 A from
where the request puts it.

Two things the run found that no sweep could. The sequence the postprocessor
reports spelled every residue with the table of the twenty and raised on the
ligand; it now spells a residue outside them `X`. The writer stage still sent a
design holding any residue outside the twenty to the generic writer, which drops
every condition column, so the first run wrote a plain file; it now falls back
only for a residue whose chemistry nothing states.

Two benchmark inputs went through the real design engine on an H100 --
read, featurize, sample, restore, write -- with the stage-pr842 checkpoints and
`SinglePassSpec` over 60 steps. `motif_unindexed_1bcf` wrote 96 CA atoms, its 32
unindexed motif residues dropped as in-context conditioning; `de_novo_9cc6`
wrote 1098 atoms over two chains, through the annotated writer, with the entity
loops, the text-field sequence and the crystal cell. Both designs have sane
geometry: CA bond length 3.81 A, no clashing atoms.

The released loader could not be used as it stands.
`RFProteina.from_checkpoints` builds `get_pretrained_config()`, the September
2026 z12 architecture, and the stage-pr842 checkpoints are a different model
(`latent_dim` 32 against 12, no `trimul_bias`, a sequence readout), so it
raises. The run built the model with `from_reference_state_dicts`, which infers
every width, and handed it to the workflow through
`engine_kwargs={"model": ...}`, which the design adapter accepts. Nothing else
was replaced: the featurizer, the postprocessor, the restore and the writer
stage are the factory's own. That mismatch is older than this branch and belongs
to the loader, not to the design slice.

## Run

```bash
CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest -q -p no:cacheprovider \
    tests/experimental/design/test_restore.py tests/experimental/design/test_writer.py
```
