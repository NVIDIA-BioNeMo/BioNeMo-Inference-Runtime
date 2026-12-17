---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
{}
---

# Level 1 notes: reading, realizing and featurizing a design input

These notes cover the data-in half of the design family:
`bionemo_ir/data/parsers/annotated_structure.py` (reader, realization) and
`bionemo_ir/models/rfproteina/components/features.py` (features). The
tests are `test_reader.py` and `test_features.py`.

## What is compared with what

- `featurize` against the batch that the upstream data pipeline collated from
  the same input, for five inputs: the two benchmark inputs (`unconditional`,
  `partial`), a 37-residue and a 1-residue segment, and a synthetic real
  chain with all 20 amino acids (`partial_all20`). A sixth comparison uses
  the same chain with the bond-path cutoff 10.
- `featurize` against the upstream batch of the conditioned benchmark inputs
  (`test_features_conditioned.py`, `data/PROVENANCE.md`, section "Conditioned
  inputs"). All of them pass; `CASES[name].reason` names the capability a red
  one waits on.
- `realize_segments` against the upstream `AtomArray` right after its
  realization step (`*_realized_arrays.npz`), and against the array after the
  whole pipeline (`*_input_arrays.npz`) for the two benchmark inputs.
- The length draw of a range segment against `range_lengths.json`.
- `read_annotated_structure` against the realized array of the partial input,
  and against itself across every source form: path, text, bytes, gzip and
  zstd.

Every reference comes from upstream code. `data/PROVENANCE.md` records the
command, the inputs and the upstream commit of each new one.

## How the reader maps a file

The module docstring of `annotated_structure.py` is the full statement. In
short:

- The typed fields come from the label columns, as upstream reads them:
  `label_asym_id`, `label_seq_id`, `label_comp_id` and `label_atom_id`. An atom
  whose `label_seq_id` is `.`, such as a water, takes its `auth_seq_id`.
- Every other `_atom_site` column goes to `annotations` under its own name,
  typed as the file states it: `True` and `False` read as bool, integers as
  int64, numbers as float64 (`.`, `?` and `nan` read as NaN) and the rest as
  text with `.` and `?` kept. `pdbx_formal_charge` is read by its meaning, so
  `?` is zero.
- A category of `idx0` and `val0` to `val<k>` is a multi-component per-atom
  annotation. It goes to `annotations` under the category name as an
  `[n_atoms, k + 1]` array, so `condition_coordinate_1_atom` is `[n, 3]`.
- Every other category goes to `categories` without its underscore. A pair
  annotation such as `condition_distance_2_atom` stays there too, and the
  featurizer rejects it.

## Tolerances

Frozen before the first comparison, in `test_features.py`:

- Integer, bool and text keys compare exactly.
- A float key must satisfy `|actual - expected| <= 1e-6 + 1e-6 * |expected|`,
  with NaN equal to NaN and the NaN positions equal.

No tolerance changed. Every float key of every input is in fact bitwise equal,
including the centroid of the partial input, which is 1e-13 noise that the
same arithmetic order reproduces.

## Every key

The table in `test_features.py` classifies all 81 keys: 78 tensors and the 3
text entries. Every key is reproduced exactly for the supported input. Two keys
are random upstream and carry their reason.

- Stochastic, with a reason: `chain_iid` and `molecule_iid`. Upstream draws a
  random permutation of the chains and molecules on the global NumPy stream, so
  the fixtures fix only the partition the ids induce, and the conditioned
  comparison checks that. Without a stream, this module numbers both in the
  order the file lists the chains. With the stream a reader leaves
  (`featurize(..., stream=...)`), it replays the draw: one integer for the
  chirality feature, then `permutation(n_chains)` and `permutation(n_molecules)`
  (`upstream_instance_permutations`). The partition alone is not enough to
  match a run: the model draws its per-molecule noise offsets in the order of
  `molecule_iid`, so a different numbering starts a chain from different noise.
  One chain has one permutation, the identity, so both are zero for every
  unconditioned input here.
- Request: `example_id`, `task` and `dataset_name`. They name the request, are
  not features, and are not tensors. `batch_identity(example_id)` builds them.
- Mask: `padding_mask`, all true for a batch of one.
- Sequence: `residue_type` (vocabulary class of each residue name),
  `condition_sequence_1_residue` (the mask class everywhere),
  `supports_local_latent` and `token_type`.
- Index: `tok_idx`, `molecule_entity_id` (chains that hold the same sequence
  of residues share an entity, except that a chain whose sequence the input
  does not fix takes a private one, numbered after the entities the structure
  has), `condition_index-group_1_token` and `insertion_source_idx`.
- Geometry: `coords`, `centroid_of_atoms_without_coordinate_conditioning` and
  `is_resolved_mask`.
- Atom37 layout: `atom37_mask`, `ground_truth_element`, `charge` and
  `element`.
- Bonds: `incident_bond_type_counts`, `bond_mask`, `bond_order`,
  `is_aromatic`, `token_bond_path_length` and `canonical_polymer_ordering`.
- Protein constants: `chirality`, `chiral_frame_atoms`, `chiral_slot_owner`,
  `tetrahedral_vertices` and the four `na_ss_*` keys. Upstream encodes
  stereochemistry only for atomized tokens, and a protein residue is never
  atomized.
- Defaults: the other condition keys, `loss_weight`, `coord_cond_mask`,
  `is_in_context_conditioning`, and the 28 `condition_sequence-probability-*`
  keys, which are NaN.

## Settings the batch depends on

- Bond-path cutoff: 64, the value the released bundle trained with
  (`path_length_search_cutoff` in the upstream training config). It is the
  `path_length_cutoff` argument of `featurize`. The bundle fixes it, so the
  adapter should pass the bundle's value. The cutoff 10 batch confirms the
  semantics: a connected pair beyond the cutoff reports `cutoff + 1`.
- Seed: the supported input draws no random number in the data pipeline
  except the two identity permutations above, and none in `featurize`.
- Bond source: the 20 residues' bonds come from the Chemical Component
  Dictionary snapshot that biotite 1.6.0 bundles. biotite is a pinned BioIR
  dependency. The upstream parser reads the file's own `chem_comp_bond` rows
  when it has them (the partial input) and the same snapshot otherwise
  (`partial_all20`); both give the same bonds. `featurize` checks that a
  file's rows agree with the snapshot for the heavy atoms of each residue
  they cover, and raises when they differ.

## The category list of a realized structure

`realize_segments` returns the typed fields and the `_atom_site` columns of the
file. A realized structure holds exactly the columns of its file, plus the
source labels, so the list depends on the input. The test freezes it for each
case and fails when a column appears or goes missing.

Claimed, equal to the upstream array of the same name (`pdbx_formal_charge` is
upstream's `charge`):

- the nine typed fields other than `coord`, and `coord`;
- `label_alt_id`, `label_entity_id`, `pdbx_formal_charge`;
- `annotation_expsegmin_1_residue`, `annotation_expsegmax_1_residue`,
  `annotation_src-component_1_residue` and its atom-level alias;
- `atomize`, `is_unindexed_insertion`, `annotation_src-index-group_1_atom` and
  `annotation_src-coordinate-conditioned-region_1_atom`;
- every `condition_*` column the file states.

These are the columns that the featurizer reads and that upstream writes into
its output CIF. The writer fills a default for any of them that a structure
lacks.

The test checks a file column that upstream drops or renumbers by a rule:

- `auth_comp_id`, `auth_asym_id`, `auth_atom_id` and `pdbx_PDB_model_num` are
  never read upstream. The reader keeps them as the file states them.
- `auth_seq_id`, `id` and `atom_array_index` count with the atoms after a
  segment is realized. Upstream leaves the segment's value on every
  placeholder and numbers `atom_id` from 0.

Left out, because a later upstream step derives them from the structure and
the featurizer re-derives what it needs, which the batch then proves:
`chain_type`, `chain_entity`, `chain_iid`, `molecule_*`, `pn_unit_*`,
`transformation_id`, `is_polymer`, `is_protein`, `is_*backbone`,
`is_standard_*`, `is_nucleic_acid`, `atomic_number`, `chem_comp_type`,
`token_id`, `token_type`, `supports_local_latent`, `chiral_type`,
`is_ligand`, `is_covalent_modification`, `stereogenic_bond_atoms`,
`should_show_atom_name`, `insertion_source_idx`, `is_unindexed_source`,
`within_chain_source_res_idx`, `coord_to_be_noised`, `altloc_id` (a copy of
`label_alt_id`) and `_expseg_uid`.

Two differences between the realized array and the final array of the two
benchmark inputs are stated in `test_reader.py`: the coordinates of the
placeholders (NaN after realization, zero after `FeaturizeExpandedSegments`)
and the derived columns above.

## Several chains

Each chain is one molecule: it owns a `chain_iid`, a `molecule_iid` and, where
the file states none, an index group, and nothing joins it to the next chain —
no bond, no bond path and no entry in `canonical_polymer_ordering`. Residue
numbers restart per chain, so the chain-break check and the terminal-oxygen
drop are per chain too.

`molecule_entity_id` groups chains the model may treat as copies. Upstream
gives one entity to the chains whose residue graphs are isomorphic, which for a
protein chain of this scope is the same sequence of residue names, and then
overrides that at inference: a chain holding a residue whose sequence the input
does not fix takes a private entity, numbered after the entities the structure
has.

Upstream leaves the tokens in file order but numbers a chain's molecule, and
with it its entity and its default index group, over the *sorted* chain
identifiers. The two orders differ in 32 of the `mcsa_37*` inputs, which list
their chains `A, C, B`. A probe settles it: renaming chain `A` of
`de_novo_proteins/9CC5` to `Z` leaves the upstream token order alone and swaps
the two chains' molecule, entity and index-group numbers. `_Chain.rank` is that
sorted place, and the features that number a chain read it. Interleaving two
chains still raises, because the rest of the module reads the atoms of one
residue as adjacent.

Verified against the upstream batch of eleven protein-only multi-chain
benchmark inputs (seven `de_novo_proteins`, two `ppi_all_atom`, two
`ppi_bb_only`) and the renamed probe above. Eleven of the twelve match every
key; `de_novo_proteins/9CCE` stops earlier, on a residue-number gap inside one
chain, which is a capability of its own. `ppi_bb_only_bbf14` is committed as
the fixture of the family.

Not verified: several chains together with an unindexed motif. The layout code
generalizes to it — a cut-out run closes within its own chain and the pieces
follow every chain — but no scored benchmark input has both without also having
a ligand, so no upstream batch pins it.

## Hotspots

A hotspot names an atom of a target that the designed binder has to touch.
`condition_hotspot_1_atom` is a per-atom bool, and upstream moves it into the
atom37 slot of its atom with every other per-atom condition. The featurizer
reads it the same way, so the only rule it adds is the one the slots impose: an
atom with no slot, such as a placeholder, cannot carry a hotspot, and one set
there raises rather than being dropped.

Verified against the upstream batch of 30 real `ppi_*` benchmark inputs, all
the hotspot inputs whose other features BioIR already supports: every key
matches. `ppi_bb_only_trka` is the committed fixture of the family and was red
on exactly this capability. The other 14 hotspot inputs stop later, 10 on a
residue-number gap and 4 on a real atom without a coordinate.

## A gap in the residue numbers

A residue number may rise by more than one inside a chain. The featurizer used
to reject that as a chain break, and seven of the twelve `motif_data_aa`
inputs, whose all-atom motif residues carry the numbers they have in the native
structure, stopped there.

A gap is the case the layout already describes for a cut-out unindexed motif:
the two residues it separates are not bonded, carry no entry in
`canonical_polymer_ordering`, and are as far apart in `token_bond_path_length`
as their numbers say. Allowing the gap is the whole change; nothing else in the
module reads a residue number as a count of tokens.

Verified against the upstream batch of 19 real benchmark inputs with a gap:
seven `motif_data_aa`, two `de_novo_proteins` (`9CCE`, `9CCF`) and ten `ppi_*`
targets whose structure is missing a loop. Every key matches on all 19.
`motif_data_aa/1bcf_aa` is committed as the fixture of the family: four runs of
eight residues, gaps between them, and no condition at all.

## The CATH label

`condition_cath-label_1_residue` names the CATH fold of a residue as a code of
four levels, such as `2.60.40.10`, with `x` at a level the request leaves open.
The model reads the first three levels as class ids, and the id of a code is
its place in the table of its level. The tables are the upstream bundle's
`data/cath_label_mapping.pkl`, which the released weights were trained with;
BioIR carries them as a literal in
`bionemo_ir/models/rfproteina/components/cath_labels.py`, as it carries a
residue vocabulary, since they are part of the checkpoint's contract and a
pickle is not a thing to load at runtime.

A level that names no code of its table reaches the model as `-1`, no
conditioning at that level. The null label `x.x.x.x` is that case at every
level, which is why the unconditioned batch holds `-1` three times. An unseen
code is the same case, and this follows upstream rather than raising: upstream
looks the code up with a default and a code outside the table is one the
trained embedding has no row for.

Verified against the upstream batch of all four real inputs that carry a CATH
label: three `monomer_helical`, whose label is `1.x.x.x`, and `monomer_ig`,
whose label is `2.60.40.x`. Every key matches. `monomer_ig/monomer-short` is
committed as the fixture of the family.

## The RASA condition

`condition_rasa-binned_1_atom` says how exposed to solvent an atom is, in four
bins: unspecified, buried, intermediate and exposed. It is a per-atom integer
and reaches the batch the way a hotspot does, in the atom37 slot of its atom.
The model reads the bin as a number rather than as a class, so a value outside
the four would be a solvent exposure that does not exist; it raises.

Verified against the upstream batch of `all20_rasa_hotspot`, a synthetic probe
that writes a RASA bin and a hotspot onto the atoms of `partial_all20_input`
(247 and 48 atoms). Every key matches. No real input can do this yet: all three
`paper_model_rasa_inference` inputs, the only scored inputs with the condition,
also hold the ligand `IAI`, so they now stop on that instead. The probe is the
second, independent check of the hotspot too.

## The chain-centroid condition

`condition_ChainCentroid_1_chain` states where the centroid of a chain should
end up. The value is one per chain, written on every atom of that chain, and
the batch keeps the value of each token's first atom. Upstream moves the
targets into the frame of the structure with the coordinates: by the centre the
coordinates moved by when the input fixes a coordinate, and by the weighted
mean of the targets themselves otherwise, which leaves the targets centred on
their own. The condition is all or nothing per example, which upstream states
as an invariant, so a target on some atoms and not others raises.

### Which key name is right

The featurizer writes `condition_ChainCentroid_1_chain` and reads the input
column under that name or under `condition_ChainCentroid_1_atom`. A previous
agent flagged the two names as a possible latent bug. The pinned upstream
settles it:

- In the commit every fixture comes from (`3bb289f1`), `ChainCentroid` is
  `level = Level.CHAIN`, so its `full_name`, which is the batch key, is
  `condition_ChainCentroid_1_chain`. That commit lists
  `condition_ChainCentroid_1_atom` among the condition's `aliases`, which is
  how a file that states the old column name still reads.
- In the public tag `v0.0.3` the same class is `level = Level.ATOM` and has no
  such alias, so there the batch key is `condition_ChainCentroid_1_atom`.
- The benchmark inputs, which ship with `v0.0.3`, state the column under the
  old name. Both `centroid_conditioning` inputs do.

BioIR accepts both spellings in files but only the chain spelling in tensor
batches. A frontend that collates a `v0.0.3` batch must translate the atom
key before passing it to the model. The validator rejects the old key
instead of silently dropping the centroid.

### What is verified

Two synthetic probes, each run through the same upstream pipeline as every
fixture, since both scored `centroid_conditioning` inputs also hold a ligand
and now stop on that:

- `de_novo_9cc5_centroid`: `de_novo_proteins/9CC5`, two real chains, each
  conditioned on the mean of its own coordinates moved by `(1, 2, 3)`. It has
  no coordinate condition, like the two real inputs, so it pins the branch that
  centres the targets on their own weighted mean. Committed as the fixture.
- `bbf14_centroid`: the committed `ppi_bb_only_bbf14` input with the same
  condition added. It fixes coordinates, so it pins the other branch, where the
  targets move by the centre the coordinates moved by. Not committed; the
  command is in `PROVENANCE.md`.

Every key matches on both.

## An atomized ligand

Every residue the model's 147-class vocabulary does not name is a ligand, an
ion or a water, and reaches the model *atomized*: one token per atom, of the
class `<A>` and the token type `atomized`, holding that atom in atom37 slot 1.
That is what upstream's `AtomizeByCCDName` does with every residue outside
`LOCAL_LATENT_RESIDUES`, which is the vocabulary without `<A>` and `<G>`.

What an atomized token adds to the batch:

- Its element, charge and coordinate sit in slot 1. The element may be any of
  the periodic table, so the old rule that an element outside C, N, O and S
  raises is gone; a symbol that names no element still raises.
- It is sequence-conditioned whether or not the input says so. Upstream fixes
  the identity of every token outside the amino-acid and RNA alphabets, so a
  ligand token carries `<A>` rather than the mask class, exposes its element,
  and carries zero in all 28 sequence probabilities rather than NaN.
- Its bonds come from the `chem_comp_bond` rows of the input. A component the
  dictionary does not name, such as the `L;2` of the `centroid_conditioning`
  inputs, has no other source, and every multi-atom ligand of the 251 scored
  inputs states its rows; one that does not raises. `realize_segments` had to
  stop dropping that category, which is the commit before this one.
- A bond an atom of a metal takes part in is a coordination bond, whatever the
  input calls it. Upstream retypes them while it reads the file, and the haem
  iron of `centroid_heme_b` is the fixture that shows it.
- Its stereochemistry reaches the batch in `chirality`, `chiral_frame_atoms`,
  `chiral_slot_owner` and `tetrahedral_vertices`. Which centres are
  stereogenic is a fact about the component, not about the request: RDKit
  assigns the tags from the ideal conformer, as upstream does. The conformer
  comes from the input's `chem_comp_atom` rows where it has them, and from the
  dictionary snapshot biotite bundles where it does not (the four
  `de_novo_proteins` inputs state bonds but no atoms).

Two features the ligand work had to correct, both of which no protein-only
input could reach:

- A placeholder weighs 7.781578157815781 in the mean the coordinates are
  centred on, not one. Upstream weighs a residue by the heavy atoms it has,
  and a residue whose name the request leaves open by the heavy atoms an amino
  acid of the proteome has (the UniProt frequencies against the twenty
  counts). The weight only shows when an input holds placeholders beside real
  atoms *and* fixes no coordinate, which of the 251 scored inputs only the two
  `centroid_conditioning` ones do.
- An unindexed piece is renumbered past the highest residue number **of its own
  chain**, not of the structure. Upstream keeps one next-free number per chain.
  With a ligand numbered 404 on a chain of its own, the two differ.

The pair features are now built from the bond graph rather than from residue
numbers: two tokens are bonded when a bond joins an atom of one to an atom of
the other, and `token_bond_path_length` is a shortest-path search over that
graph, where a kept residue gap is one edge of as many hops as the residues it
stands for. That is upstream's `fill_res_id_gaps`, which splices that many
residues in before it searches. For a protein-only chain the two agree, which
is why the old code could read the numbers directly.

### What is verified

Upstream batches were generated for all 89 scored inputs that stopped on a
ligand name or a `struct_conn` link, and compared key by key: **85 match every
key**. The four that do not hold a modified amino acid, which is the next
section, and they match too once it lands.

`mcsa37_m0096`, `mcsa37_fixed_ligand_m0096` and `sm_binder_sam` were red on
this and are now green. `centroid_heme_b` is committed as the new fixture of
the family.

## A modified amino acid, and a chain of one residue

A residue the vocabulary names but the twenty do not, such as `MLY` or `ORN`,
is a token like any other: the atom37 layout is the vocabulary's own, the
residue class is its own, the token type is `ncaa`, and its identity is fixed
whether or not the input states a sequence condition, as a ligand's is. Its
bonds come from the input's `chem_comp_bond` rows, since the vendored table
states only the twenty. `canonical_polymer_ordering` treats it as a protein
residue, which is what upstream does before it compares token types.

A chain of one residue was rejected, with the note that upstream keeps its
terminal oxygen and that the rest of that batch was unverified. The free
ornithine of `mcsa_37/M0717_1X7D` verifies it: the oxygen keeps slot 36 and
every other key matches. Only a chain of more than one residue loses the
oxygen, which is upstream's `polymer_terminal_oxygen_mask` exactly.

Four inputs turn on this: two `de_novo_proteins` with `MLY` and the two
`mcsa_37` ones for `1X7D`. All four match every key, which brings the ligand
family to **89 of 89**.

## A link the chemistry of a component cannot state

`struct_conn` holds the bonds a file states between residues. Until now every
link had to restate a peptide bond, and the two `mcsa_37` inputs for `1C0P`,
which bond three ligands to one another, stopped there. A link whose two atoms
the input states is now built as a bond, and a link this module cannot place —
one naming an atom the input does not state, outside a backbone restatement —
still raises rather than being dropped.

Two chains a bond joins are one *molecule*. That is what the two inputs pin:
their three ligand chains share one `molecule_iid` and one
`molecule_entity_id`, while each is a `chain_iid` of its own. A coordination
bond does not join two molecules, which is how a metal stays a molecule of its
own. Both inputs match every key, and `mcsa37_m0110` is committed as the
fixture of the family.

### Not verified

- A ligand inside a polymer chain. `tetrahedral_vertices` asks upstream's
  `is_ligand`, which is a property of the chain, and this module reads "the
  residue is atomized" instead. Every ligand of the 251 inputs is on a chain
  of its own, so the two agree on all of them.
- A ligand bonded to a *protein* residue. The two `struct_conn` covale inputs
  bond three ligands to one another, not to the chain, so a link that reaches
  into a polymer residue is built by the same code but pinned by no batch.
- A stereogenic centre whose coordinates the input fixes or states as internal
  coordinates. Upstream prefers those coordinates over the structure's own
  when every atom of the centre carries them; this module always reads the
  structure's. The two agree on every input compared, including the
  `mcsa_37_fixed_ligand` family, because a fixed coordinate is the structure's
  coordinate moved by the centring, and the feature reads only directions.
- A component whose `chem_comp_bond` rows disagree with the dictionary. The
  check that compares them covers the 20 standard residues only; for a ligand
  the file is taken at its word. The rows of all 63 ligand components of the
  scored inputs agree with the biotite snapshot where it names them.
- An input that states the `atomize` column itself. It still raises: upstream
  would honour it, and no scored input states it.

## The six interaction conditions

`condition_hbond_1_atom`, `condition_pistack_1_atom`,
`condition_pication_1_atom`, `condition_saltbridge_1_atom`,
`condition_hydrophobic_1_atom` and `condition_metal-coord_1_atom` name the part
an atom plays in a contact the design has to make: a hydrogen bond it donates or
accepts, a ring it stacks or binds a cation with, the sign of a salt bridge, a
hydrophobic contact, and whether it is a metal or coordinates one. Each is a
per-atom value, each reaches the batch in the atom37 slot of its atom exactly as
a hotspot does, and the whole family is one piece of code with one table of the
values each condition defines. The model reads a value as a class of its own, so
one the condition does not define would reach an embedding row that was never
trained; it raises.

`condition_secondary-structure_1_residue` is read the same way, one state per
residue kept from the token's first atom. The two terminus flags and
`condition_distance_2_atom`, the pair distance of `atomworks`, reach no feature
of this model and none upstream either -- no entry of the schema holds them --
so they are read and dropped rather than rejected.

Verified against the upstream batch of all six real
`interchain_interaction_conditioning` inputs, one per condition, and the
`ss_conditioned_proteina` input that states the pair distance: every key
matches on the six. `interchain_sam_hbond` was red on exactly this and is now
green.

The sixth input, `vitamin_b12_metalcoord_metal`, needed a second fix that the
condition only made reachable. Its cobalt binds the four nitrogens of a corrin
ring, and this module read those bonds as the component states them, single,
so RDKit called the cobalt a square-planar centre and wrote the four nitrogens
as its vertices. Upstream never sees that: its parser retypes a bond at a metal
to a coordination bond while it reads the file, `atom_array_to_rdkit` maps a
coordination bond to a dative one, and RDKit holds no stereochemistry on a
dative bond. The component the stereochemistry is read from now carries the same
retyping the bond graph already carried. A haem iron was unaffected, because the
porphyrin nitrogens are aromatic and the aromatic-ring-on-a-metal rule already
caught them; a corrin ring is not aromatic.

## RNA, and the base pairs of a pseudoknot

A nucleic acid is a token like any other. The vocabulary lays out its atoms (the
reference atom in slot 1 is `C1'`, and `OP3` is the terminal oxygen as `OXT` is
a protein's), the token type is the vocabulary group it belongs to, and the only
rule it adds is the backbone it links along: the phosphodiester bond `O3'` to
`P` rather than the peptide bond `C` to `N`. Which two atoms a residue links by
is now a property of the residue, which is the whole of the nucleic-acid change
to the layout; the bonds inside a residue already came from the input's
`chem_comp_bond` rows, and the pair features already read the bond graph.

`condition_basepair_2_residue` is a pair annotation, one row per pair of atoms.
A row reaches `na_ss_pair` where both of its atoms are the first atom of their
token, which is upstream's own rule, and the entry it writes is directed, as the
file lists it. `condition_na-ss-state_1_residue` holds each residue to be
unspecified, paired, or an unpaired loop; a loop states its whole row and column
of `na_ss_pair_mask`, which is upstream's explicit negative: every pair that
residue could have made and does not.

Verified against the upstream batch of both `pseudoknot` inputs, generated with
the `na_ss_conditioning` metrics tag their benchmark config states, since that
tag is the one thing that changes the batch. Both match every key, including the
2698 and 42838 entries of the pair mask. `pseudoknot_w05` was red on this and is
now green, and is the committed fixture of the family.

### Not verified

- A DNA chain, and a nucleic acid beside a protein chain. No scored input has
  either; both read the same code, and `dna` is a token type of the table the
  same way `rna` is.
- A placeholder inside a nucleic-acid chain. A realized segment takes the
  protein token type, which is what every input compared has, and an RNA
  segment would need the mask residue to take the type of the chain it was cut
  from.
- A base pair stated between two residues of different chains, and a pair
  annotation whose atom index names an atom the input drops. The first is read
  by the same code; the second is dropped, as upstream drops it, but no input
  states one.

## Deviations from upstream behavior

- The structure keeps insertion codes. Upstream blanks them while it loads a
  file, and no feature reads them. Residues are numbered by `label_seq_id`, as
  upstream does, so author numbering with gaps and insertion codes is fine.
- Several expandable segments, or a segment beside explicit residues, raise
  `NotImplementedError`. Upstream also rejects two adjacent segments, with the
  invariant `index_group_molecule_must_be_connected`: the placeholders of two
  segments are not bonded. A segment beside explicit residues was not run
  upstream.
- The reader keeps every column of the file. Upstream loads only the columns
  it registers and drops the rest.
- A range segment takes an explicit `numpy.random.Generator`. See the next
  section for upstream's stream.

## How upstream draws the length of a range segment

Upstream draws `rng.integers(min, max + 1)` once per segment, in atom order. A
fixed length draws nothing, because NumPy does not consume a bit when the
range holds one value. Without an `rng` argument, upstream seeds one with
`numpy.random.default_rng(numpy.random.randint(0, 2**32))`, so the draw comes
from the legacy global NumPy stream, after whatever the dataset pipeline
drew before it for earlier samples. That stream is not reproducible per
sample, and a data-loader worker reseeds it.

`realize_segments(structure, rng)` draws the same `rng.integers`, so
`default_rng(s)` gives the length of upstream's `default_rng(s)`, and
`default_rng(RandomState(s).randint(0, 2**32))` gives the length upstream
draws for the first sample after `numpy.random.seed(s)`. Six seeds of each
are in `range_lengths.json`. No other draw order is reproduced.

## An atom the structure never resolved

`ppi_all_atom/il7ra`, `ppi_bb_only/il7ra`, `ppi_all_atom/pdl1`,
`ppi_bb_only/pdl1` and
`ss_conditioned_proteina/3wzs_light_2d_and_seq_conditioned_from_train` hold real
atoms with no coordinate: side chains of real residues -- `ARG` up to `NH2`,
`LYS` up to `NZ` -- that the deposited structure never resolved. They are not
placeholders, which this module zeroes before it reads a coordinate.

The featurizer used to reject them, which blocked all five. It now does what
upstream does, which is to keep the NaN:

- The atom keeps its atom37 slot, so the slot stays **inside** `atom37_mask` and
  the coordinate in `coords` stays NaN. In the upstream batch of the four
  `ppi_*` inputs there are 47, 47, 15 and 15 such slots, and none outside the
  mask.
- The token holding it is `is_resolved_mask` false, which it already was: that
  mask is the conjunction over the token's atoms of a positive occupancy and a
  finite coordinate.
- The atom leaves the weighted mean the coordinates are centred on, which is
  upstream's `CenterOnCoordinateConditionedAtoms` (`coord_mask &= isfinite`).
  Its weight still counts it among its residue's atoms, since the weight is the
  residue's heavy-atom count. This is the one line of behaviour the five inputs
  needed beyond dropping the check; without it the centre of an input that fixes
  no coordinate is NaN, and `3wzs` is such an input.
- Upstream does not call the input invalid. Its inference invariant
  `check_coordinates_not_nan` checks only the slots that are coordinate-
  conditioned or atomized, and none of these is; the comment there says a NaN is
  legitimate at inference.

**A NaN therefore travels in `coords` where `atom37_mask` says the slot is
occupied.** A consumer that reads `coords` without the mask sees it, and so does
one that reads the mask: the mask is true there. Upstream has the same property
and feeds the NaN into its own encoder -- `Atom37NanometersCoorsSeqFeat`
multiplies the coordinates by `atom37_mask`, which is true on exactly these
slots, so the NaN survives; the released autoencoder config
`nn_ae/nn_130m_unified.yaml` lists that feature (`x1_a37coors_nm`); and
inference runs the encoder, since `search/vanilla.py` calls `add_clean_samples`
on the batch. Reproducing upstream was chosen over the two alternatives an
earlier agent weighed, dropping the atom or zeroing its coordinate, because only
this one can be checked against an upstream batch. `is_resolved_mask` is the
signal a consumer should read.

Verified against the upstream batch of all five inputs, generated from the
pinned files by the documented command: every key matches, including the NaN
positions of `coords` and the centroid. The sweep is now 251 of 251.

## What is rejected, and where

`featurize` raises `NotImplementedError` for:

- a glycan, the unknown residue `UNK` or any other residue the vocabulary names
  but lays out neither as one of the twenty, nor as a nucleic acid, nor as a
  modified amino acid; a ligand or a modified residue of several atoms whose
  bonds the input does not state; a component whose stereochemistry no table
  describes;
- a condition that is not at its default: a sequence probability, `atomize`, an
  unindexed insertion, an unlisted `condition_*` column, or a pair condition
  other than the base pairs and the pair distance;
- a condition on an atom with no atom37 slot, such as a placeholder: a
  coordinate, internal-coordinate, coordinate-group, index, hotspot or RASA
  condition;
- alternate locations, a `struct_conn` link this module cannot place, and a
  `chem_comp_bond` category that redefines the bonds of a standard residue it
  covers.

It raises `ValueError` for an unrealized segment, an empty structure, a residue
number that decreases, a chain break (a residue without the `C` or `N` that
links it to its neighbour), a residue without `CA`, an atom that has no atom37
slot, a repeated atom name and a symbol that names no element.

`realize_segments` raises `NotImplementedError` for several segments or a
segment beside other atoms, and `ValueError` for a range without a generator,
a segment shorter than one residue, or segment columns that disagree.

`read_annotated_structure` raises `NotImplementedError` for a file of several
models, and `ValueError` for text that is not a single-block mmCIF, a missing
`_atom_site` loop or column, and a value a typed field cannot take.

## Not verified

- The Python 3.14 branch that reads zstd with the standard library. The
  tests run on 3.12 with the `zstandard` package, which is a dependency of
  the test group but not of the runtime. A `.cif.zst` input needs it there.
- A real structure with features beyond those of `partial_all20_input`, such
  as a deposited file with many categories. The reader keeps them in
  `categories`, and the featurizer rejects `struct_conn`.
- A vocabulary difference that does not touch these inputs: the BioIR table
  gives the unknown residue `UNK` no atoms, while the upstream table gives it
  `N`, `CA`, `C` and `O`. The featurizer rejects `UNK`.
- The RASA condition on a scored input beyond the three
  `paper_model_rasa_inference` inputs, which now pass and which the ligand work
  made reachable. The chain-centroid condition is pinned by `centroid_heme_b`, a
  real input, as well as by the two synthetic probes.
- A complete CATH code. Both real labels stop above the topology level
  (`1.x.x.x` and `2.60.40.x`), so the topology id of a four-level code is
  checked against the table by a unit test and never against an upstream batch.
- The error for a chain-centroid condition on some atoms and not others. It
  reads upstream's `check_centroid_conditioning_all_or_nothing_violations`
  invariant, which no run here reached, since no fixture breaks it.
- How upstream numbers a private entity, on a structure whose own entity
  metadata disagrees with its chains. A probe that renamed the second half of
  `partial_all20_input` to a chain `B` gave upstream one `molecule_entity` for
  both chains, so its private entity ids started at 1 while BioIR counted two
  residue sequences and started at 2. The partition was the same, and all 49
  real inputs compared so far agree on the values, so this may be an artefact
  of a file whose `_entity_poly` block still describes one chain. The probe is
  not committed; `add_condition_columns.py` no longer writes it.
