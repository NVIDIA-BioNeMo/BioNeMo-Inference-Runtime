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

# OpenDDE

OpenDDE 2.0.0 is a 1.021B-parameter structure-prediction and binder-design
model forked from Protenix v2. Its residue trunk (input embedder, template and
MSA modules, pairformer) runs at wider single and pair channels
(`c_s=512`, `c_z=512`) and includes a 5-channel distance-constraint embedder
for `pair` and `site` spatial conditioning. After the trunk it expands each
residue token into **structural tokens**: protein backbone and side chain,
nucleic-acid backbone and base, and one token per ligand atom. A pairformer
refiner updates the structural single and pair (`c_s=512`, `c_z=512`),
diffusion conditioning compresses the pair from 512 to 256 channels
(`c_z_pair_diffusion=256`), and diffusion runs on structural tokens with an
extra structural-token attention bias. The distogram and confidence heads stay
on residue tokens, and OpenDDE predicts shape complementarity scores for every
sample.

BioIR runs OpenDDE 2.0.0 natively under the model key **`opendde`**, reusing
the Protenix modules, data pipeline, and postprocessor wherever OpenDDE matches
them.

- **Model, config, weights:** `bionemo_ir/models/opendde`
  (`OpenDDE(Protenix)`, `OpenDDEConfig`, `convert.py`).
- **OpenDDE-only modules:** `bionemo_ir/_torch/modules/opendde`
  (structural-token expander, distance constraint builder/validator, shape
  complementarity, summary).
- **Data pipeline:** `bionemo_ir/models/opendde/components`
  (structural-token tokenizer, unknown-residue backbone design sanitizer,
  distance-constraint and feature generators, factory).
- **Registration:** `OpenDDEFactory` in `bionemo_ir/models/opendde/factory.py`
  and `bionemo_ir/registry.py`, `SupMat.OpenDDE`.

## Running It

Select the model with `FoldingEngineSpec(model_source="opendde")`
(`SupMat.OpenDDE`) in `build_workflow`, or construct `OpenDDE()` directly.
Requests take the same `InputRequest` as `protenix-v2`, plus two v2.0.0
capabilities:

- **Distance constraints:** pass an optional `distance_constraint` dict on
  `InputRequest` with `pair` (`left`, `right`, `max_distance`, and optional
  `min_distance`) and/or `site` (`source`, `site`, `max_distance`) entries.
  Selectors reference 1-based input `entity`, optional 1-based `copy`, and
  optional 1-based residue `positions`.
- **Binder backbone design:** pass unknown residues (`X` in protein sequences,
  `N` or `X` in RNA/DNA sequences) alongside target chains (and optional
  `distance_constraint` hotspots). The pipeline automatically reduces masked
  polymer residues to idealized generic backbone atoms (`UNK` 4 atoms, `N` 12
  atoms, `DN` 11 atoms), anchors distogram representative atoms on `CA`/`C1'`,
  and clears MSA and template identity at masked positions.

The postprocessor is Protenix's, so it shares the same writer contract
(`return_full_data=True`, `consume_input_features=True`).

## Weights and Metadata

OpenDDE 2.0.0 checkpoints (`opendde_v2.pt` for general folding / distance
constraints, `opendde_v2_co.pt` for *de novo* binder backbone design) are
distributed under the **OpenDDE-v2 Community License** (not Apache-2.0); refer
to upstream <https://github.com/aurekaresearch/OpenDDE> for licence terms.

OpenDDE has no `HF_CHECKPOINTS` entry. Stage the release checkpoint and point
**`OPENDDE_CKPT`** at it (or stage it under `<checkpoint root>/opendde/`). The
loader reads `torch.load(..., weights_only=True)` and handles bare state dicts,
unversioned `{"model": ...}` checkpoints, and `format_version == 2`
checkpoints (selecting `"ema_model"` by default, or `"model"` when
`weights="raw"`), stripping any leading `module.` prefix.
`models/opendde/convert.py` maps each tensor by name and shape. Loading fails
if a tensor is converted twice or not at all.

The pipeline uses the same CCD conformer pickle as Protenix v2
(`components.cif.rdkit_mol.pkl`). Set `BIOIR_OPENDDE_CCD_MOLS_PATH` (or pass
`FoldingEngineSpec.metadata["ccd_mols_path"]`) to configure it for OpenDDE
only. When `BIOIR_OPENDDE_CCD_MOLS_PATH` is unset,
`BIOIR_PROTENIX_CCD_MOLS_PATH` applies. Refer to
[Model Weights](model-weights.md#protenix-metadata).

## Defaults

The defaults follow the release's inference configuration:

| Setting              | Default                                                                               |
| -------------------- | ------------------------------------------------------------------------------------- |
| Cycles               | 10 (`runtime_args.recycling_steps=9`)                                                 |
| Sampling steps       | 200 (`num_sampling_steps`, `frame_reuse_period=0`)                                    |
| Diffusion samples    | 5 (`diffusion_samples`)                                                               |
| MSA rows per recycle | 1280, valid rows first (`msa_module_config.sample_cutoff`, `sample_valid_first=True`) |

On every recycle the MSA module keeps `min(N_msa, 1280)` rows in a random
order, with valid rows ahead of the rest. This matches the release's
`subsample_msa_feature_dict_valid_first`. Unlike `protenix-v2`, it does not
sample a random number of rows.

## Precision

Precision matches BioIR's Protenix:

- **bf16:** the trunk pairformer, the structural-token refiner, the
  diffusion token transformer and the atom transformers, and the confidence
  head's pairformer. They use the triangle and pairwise attention backends
  selected automatically for bf16.
- **fp32:** the atom attention encoder and decoder around their bf16
  transformers, the diffusion conditioning, and the distogram and
  confidence heads. Shape complementarity is computed in fp32 from the
  sampled coordinates. The diffusion conditioning compresses the trunk
  pair from 512 to 256 channels in fp32, in 128-row chunks above
  1024 tokens.

## Known Limits

- **Batch size 1.** `OpenDDE.forward` runs one structure per call. A larger
  batch raises an error rather than dropping items.
- **No covalent bonds between entities.** `InputRequest` does not carry
  covalent bonds between entities, so a covalently bound ligand, for
  example, is predicted without its bond.
- **v2.0.0 weights only.** `OpenDDEConfig` targets the 512-channel v2.0.0
  architecture (`opendde_v2.pt` / `opendde_v2_co.pt`); v1.2.0 384-channel
  checkpoints are not supported.
