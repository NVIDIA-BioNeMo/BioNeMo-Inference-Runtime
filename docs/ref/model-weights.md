---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
{}
---

# Model Weights

Checkpoints are not committed here. A model resolves them in `__init__` when
`include_load_weights=True` (the default for every family), so a
miss fails at engine startup, not mid-inference.

Weights keep their **upstream** licences, and each upstream repo page is
authoritative. Boltz and Protenix also need chemical-component metadata —
refer to [Metadata assets](#metadata-assets).

## Notice and Disclaimer

The following notice applies to separately downloaded model checkpoints and
metadata assets.

**NOTICE AND DISCLAIMER:** This software automatically retrieves, accesses or
interacts with external materials. Those retrieved materials are not distributed
with this software and are governed solely by separate terms, conditions and
licenses. You are solely responsible for finding, reviewing and complying with
all applicable terms, conditions, and licenses, and for verifying the security,
integrity and suitability of any retrieved materials for your specific use case.
This software is provided "AS IS", without warranty of any kind. The author
makes no representations or warranties regarding any retrieved materials, and
assumes no liability for any losses, damages, liabilities or legal consequences
from your use or inability to use this software or any retrieved materials. Use
this software and the retrieved materials at your own risk.

## Sources

`HF_CHECKPOINTS` in `hubs/hf.py` is the source of truth:

| Family     | Model keys                              | Upstream repo                | File                                         |
| ---------- | --------------------------------------- | ---------------------------- | -------------------------------------------- |
| Boltz-1    | `boltz-1`                               | `boltz-community/boltz-1`    | `boltz1_conf.ckpt`                           |
| Boltz-2    | `boltz-2`                               | `boltz-community/boltz-2`    | `boltz2_conf.ckpt`                           |
| Boltz-2    | `boltz-2-affinity`                      | `boltz-community/boltz-2`    | `boltz2_aff.ckpt`                            |
| OpenFold2  | every `openfold2_*` key                 | `nz/OpenFold`                | `finetuning_*.pt` (incl. `no_templ` / `ptm`) |
| OpenFold3  | `openfold3`                             | `OpenFold/OpenFold3`         | `checkpoints/of3-p2-155k.pt`                 |
| Protenix   | `protenix-v2`                           | none                         | local file only                              |
| OpenDDE    | `opendde`                               | none                         | local file only (`OPENDDE_CKPT`)             |
| AlphaFold2 | `alphafold2_*`, `alphafold2_multimer_*` | none                         | local file only                              |

- **OpenFold2 Hub downloads come from a third-party mirror.** `nz/OpenFold` is
  not `aqlaboratory/openfold`. `scripts/fetch_weights.sh` pulls the same
  parameters from OpenFold's own S3 bucket and checks them against the same
  digests, or [stage the files yourself](#staging-and-overrides).
- **AlphaFold2 and Protenix have no `HF_CHECKPOINTS` entry**, so those keys
  resolve locally only. With nothing staged, `load_hf_weights` raises
  `ValueError` naming the `<MODEL>_CKPT` variable to set. Refer to
  [AlphaFold2 parameters](#alphafold2-parameters).
- **Protenix-v2 weights are proprietary.** The upstream README states they
  are not released under an open-source licence, and the publisher URL
  refuses anonymous downloads. Obtain `protenix-v2.pt` from the Protenix
  authors (<https://github.com/bytedance/Protenix>), then set
  `PROTENIX_V2_CKPT` or stage it under `<checkpoint root>/protenix-v2/`.
- **`protenix-v2` loads weights through its native pipeline factory.**
  Direct construction also loads weights by default; use
  `include_load_weights=False` when supplying converted weights yourself.

Every Hub download is **pinned to a commit** (`HF_REVISIONS` in
`hubs/integrity.py`), so an upstream re-upload changes nothing until BioIR
moves the pin. Each file is also checked against its SHA-256
(`CHECKPOINT_SHA256`) before it is loaded, and a file with no recorded digest
is refused. A `repo_id` you pass yourself resolves that repo's default branch,
and the digest check still applies. Local files are not checked.

## Staging With fetch_weights.sh

`scripts/fetch_weights.sh` downloads checkpoints from their upstream publishers
and symlinks them into the probe directory, so pytest and the examples resolve
them with no `*_CKPT` set. This is the normal way to get weights; the manual
route is [Staging and overrides](#staging-and-overrides).

```bash
scripts/fetch_weights.sh                    # everything the source covers
scripts/fetch_weights.sh --model boltz      # one family
scripts/fetch_weights.sh --model boltz-2    # one checkpoint
scripts/fetch_weights.sh --help
```

`--source` selects where they come from. The default `auto` uses NVIDIA's
internal NGC mirror when `BIOIR_NGC_ORG`, `BIOIR_NGC_TEAM`, and NGC credentials
are all present, and the public upstreams otherwise — so outside NVIDIA it is
exactly `--source public` and never needs credentials. `--source ngc` forces the
mirror and fails when it is unusable; `--source none` stages nothing and only
reports what already resolves.

What the public source covers, per family — the per-file list is the
`PUBLIC_URLS` table in the script, not restated here to avoid drift:

| Family     | Source                                          | Licence                      |
| ---------- | ----------------------------------------------- | ---------------------------- |
| OpenFold2  | `openfold.s3.amazonaws.com`                     | CC BY 4.0                    |
| Boltz      | HuggingFace `boltz-community`, plus metadata    | MIT                          |
| OpenFold3  | HuggingFace `OpenFold/OpenFold3` (**gated**)    | Apache-2.0                   |
| Protenix   | none; stage your own file                       | Proprietary                  |
| OpenDDE    | none; stage your own file                       | OpenDDE-v2 Community License |
| AlphaFold2 | stage monomer `.npz` or converted `.pt` weights | CC BY 4.0                    |

Downloads are resumable and skipped when already present. Hugging Face URLs
name the same commits as `HF_REVISIONS`, and every file is checked against its
SHA-256 when it downloads and again each time it is staged. A download that
does not match is deleted and fails the run; a cached file that no longer
matches, or that has no pinned digest, fails staging until you delete it.
Anything that cannot be fetched is reported and skipped, never fatal — so a run
with no credentials completes, and the tests whose weights are missing skip
themselves.

OpenFold3 is gated and needs `HF_TOKEN`. See [Authentication](#downloads).
For AlphaFold2, [download the parameters separately](#alphafold2-parameters).

## Resolution Order

`load_weights` (`hubs/checkpoint.py`) tries local, then Hugging Face. Local
order (`hubs/local.py`):

1. Explicit `cache_path` (Python-only; the pipeline never sets it).
2. The model's `<MODEL>_CKPT` env var, **if it names an existing file**. A bad
   path is warned and ignored — resolution continues (a typo can silently fall
   through to a download).
3. In `<checkpoint root>/<model key>/`, the loader checks `*.pt` first, then
   `*.ckpt`. For AlphaFold2 monomers it also checks `*.npz` last. The first
   file in alphabetical order wins within each format.

A miss returns `None` and Hub is tried. `hub="local"` / `hub="hf"` restrict to
one side; the pipeline uses the default (both). A key absent from
`LOCAL_CHECKPOINTS` raises `KeyError` up front.

## Cache Layout

Under `BIOIR_CACHE` (default `~/.cache/bionemo_ir`):

| Path                           | Purpose                                                         |
| ------------------------------ | --------------------------------------------------------------- |
| `checkpoints/<model key>/`     | staged checkpoints (`BIOIR_CHECKPOINTS` relocates the root)     |
| `metadata/<override env name>` | staged metadata (`BIOIR_METADATA` relocates)                    |
| `model_cache/`                 | raw downloads before staging (`MODEL_CACHE_DIR` relocates)      |
| `<model key>/`                 | Hub-downloaded metadata for that model (and extracted archives) |

Hub **checkpoint** downloads go to `~/.cache/hf` (hardcoded `cache_dir` in
`hubs/hf.py`) — `HF_HOME` / `HF_HUB_CACHE` do not move them.

## Staging and Overrides

```bash
export BIOIR_CHECKPOINTS=/shared/bionemo-ir/checkpoints
mkdir -p "$BIOIR_CHECKPOINTS/boltz-2"
cp boltz2_conf.ckpt "$BIOIR_CHECKPOINTS/boltz-2/"
```

Model keys are the `FoldingSupportMatrix` strings — refer to
[support matrix][support]. Extension matters; file name does not.

```bash
export BIOIR_METADATA=/shared/bionemo-ir/metadata
ln -s /shared/assets/ccd.pkl "$BIOIR_METADATA/BOLTZ_CCD_PATH"
ln -s /shared/assets/mols    "$BIOIR_METADATA/BOLTZ_MOL_DIR"
```

Each key has one `<MODEL>_CKPT` in `LOCAL_CHECKPOINTS` (`hubs/local.py`) —
**do not invent names from the key.** Uppercase + `-` → `_` + `_CKPT` works for
OpenFold2/3, AlphaFold2, and Protenix, but **not** Boltz: `boltz-1` →
`BOLTZ1_CKPT`, `boltz-2` → `BOLTZ2_CKPT`, `boltz-2-affinity` →
`BOLTZ2_AFFINITY_CKPT`.

```bash
BOLTZ2_CKPT=/data/boltz2_conf.ckpt python examples/folding/run_demo.py
```

Metadata overrides are `BOLTZ_CCD_PATH` and `BOLTZ_MOL_DIR`. Unlike checkpoint
vars they are **not** validated — a bad path fails later inside the model.

## What the Loader Does per Family

Local and Hub paths use the same family handlers:

| Family                 | Handling                                                                                        |
| ---------------------- | ----------------------------------------------------------------------------------------------- |
| Boltz-1/2              | `torch.load` under `safe_globals` (omegaconf), then `["state_dict"]`                            |
| OpenFold3              | `torch.load` under `safe_globals`, then `["ema"]["params"]` when present                        |
| Protenix               | `torch.load`, then `["model"]`, strip a leading `module.` prefix                                |
| OpenDDE                | `torch.load`, `format_version == 2` (`"ema_model"` / `"model"`) or `["model"]`, strip `module.` |
| OpenFold2 / AlphaFold2 | `torch.load(weights_only=True)` or `.npz` for AlphaFold2 monomers                               |

After load, each family's `convert.py` remaps upstream names — refer to
[architecture][architecture].

## Using a Checkpoint You Modified

Point `<MODEL>_CKPT` at your file (or pass a state dict to
`load_weights(weights)` with `include_load_weights=False`). Layout must still
match upstream key names and shapes. Local files are **never** digest-checked —
verification is Hub-download only.

## Verifying Resolution

```bash
python -c "
from bionemo_ir.hubs import load_metadata, load_weights
print(len(load_weights('boltz-2')), 'entries resolved')
print(load_metadata('boltz-2'))
"
```

Logs which branch ran at `INFO` (`BIOIR_LOG_LEVEL`). For an offline
pre-flight, pass `local_files_only=True` (not exposed by the pipeline).

## Downloads

**Interrupted.** Partial Hub transfers stay as `.incomplete` and are not linked
into the snapshot; re-run to finish. Refer to the
[Hugging Face cache guide][hf-cache].

**Authentication.** BioNeMo Inference Runtime (BioIR) does no token handling —
that is all `huggingface_hub`. OpenFold3 is gated and an anonymous request gets
`401`. Registering is free: create a HuggingFace account, accept the terms on
[`OpenFold/OpenFold3`][of3-hf], then export `HF_TOKEN` (or
`HUGGING_FACE_HUB_TOKEN` / `hf auth login`).

```bash
export HF_TOKEN=hf_...
```

`fetch_weights.sh` reads only `HF_TOKEN` and passes it to HuggingFace downloads.
The library's own Hub fallback accepts any of the three. Without a token the
OpenFold3 tests skip with `GatedRepoError` in the skip reason; nothing else in
the suite needs it. Alternatively stage the file and set `OPENFOLD3_CKPT` so
resolution never hits the Hub. The grant is per account — CI needs its own.

## Metadata Assets

Boltz needs a CCD pickle and a molecule directory, resolved separately from the
checkpoint through `HF_MODEL_METADATA` in `hubs/metadata.py`. Protenix uses
the same resolver but never downloads; refer to
[Protenix metadata](#protenix-metadata).

| Key        | Asset      | Repo                      | File       | Override         |
| ---------- | ---------- | ------------------------- | ---------- | ---------------- |
| `ccd_path` | CCD pickle | `boltz-community/boltz-1` | `ccd.pkl`  | `BOLTZ_CCD_PATH` |
| `mol_dir`  | molecules  | `boltz-community/boltz-2` | `mols.tar` | `BOLTZ_MOL_DIR`  |

Identical for `boltz-1`, `boltz-2`, and `boltz-2-affinity` (CCD from Boltz-1,
`mols.tar` from Boltz-2 — including for Boltz-1). Downloads use the pinned
commits and are digest-checked; `mols.tar` is then extracted, which is skipped
when the target already exists. Order: override → staged entry → download.
Molecule files load through an unpickler that accepts only RDKit molecules
and NumPy arrays, so a substituted file cannot run code.

### Protenix metadata

The native Protenix pipeline reads CCD topology from Biotite's bundled CCD
and reference conformers from the release `components.cif.rdkit_mol.pkl`. No
pinned Hub mirror exists, so BioIR resolves the pickle locally only:
`FoldingEngineSpec.metadata["ccd_mols_path"]`, then
`BIOIR_PROTENIX_CCD_MOLS_PATH`, then an entry of that name in the metadata
probe directory. `build_workflow` raises `FileNotFoundError` when it is
missing. Fetch and check it once:

```bash
dir="${BIOIR_METADATA:-${BIOIR_CACHE:-$HOME/.cache/bionemo_ir}/metadata}"
mkdir -p "$dir/protenix" && cd "$dir/protenix"
curl -fLO https://protenix.tos-cn-beijing.volces.com/common/components.cif.rdkit_mol.pkl
echo "d1cfb71f5993a3ebea7c47877022d7f597bbfbaf86e28a4770e957da6c50cd35  components.cif.rdkit_mol.pkl" |
  sha256sum -c -
ln -sfn "$PWD/components.cif.rdkit_mol.pkl" "$dir/BIOIR_PROTENIX_CCD_MOLS_PATH"
```

Each worker hashes the pickle and reuses per-component files under
`$BIOIR_CACHE/protenix-v2/mols-<digest>/`; the first worker to see a pickle
creates them. Workers then load only the components a request uses.
`BIOIR_PROTENIX_CCD_MOLS_PATH` may also name such a directory directly. A
pickle whose SHA-256 differs from the v2.0.0 release (`PROTENIX_MOLS_SHA256` in
`hubs/metadata.py`) still loads but logs a warning, since a different pickle
changes ligand features. The pickle and each component file load through the
same restricted unpickler as the Boltz molecules. OpenDDE uses the same pickle:
it checks `BIOIR_OPENDDE_CCD_MOLS_PATH` first, then falls back to
`BIOIR_PROTENIX_CCD_MOLS_PATH`.

## AlphaFold2 Parameters

BioIR reads DeepMind's monomer `.npz` files directly. Download the parameters
from [AlphaFold][af2]. The 2022-12-06 parameter archive uses CC BY 4.0.
For other releases, check the licence included in the archive.

Match the model number and the `_ptm` suffix. For example, use
`params_model_3.npz` with `alphafold2_3` and `params_model_3_ptm.npz` with
`alphafold2_3_ptm`. To run the pTM model with the standard folding demo,
start in the repository root.

```bash
curl -O https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar
mkdir -p params
tar -xf alphafold_params_2022-12-06.tar -C params/
export ALPHAFOLD2_3_PTM_CKPT="$PWD/params/params_model_3_ptm.npz"
python examples/folding/run_demo.py --model-source alphafold2_3_ptm \
    --input examples/data/samples/monomers/T1031.json
```

You can also stage the file under `$BIOIR_CHECKPOINTS/alphafold2_3_ptm/`.
Use the matching `ALPHAFOLD2_<N>_CKPT` or `ALPHAFOLD2_<N>_PTM_CKPT` to select
a specific file when both formats are present.

Multimer models still require converted `.pt` files. Run the converter in a
separate environment with upstream `openfold` installed. Keep the original
filename because the converter reads the model version from it.

```bash
python examples/folding/openfold2/jax_to_pt.py \
    --jax_path params/params_model_1_multimer_v3.npz \
    --config_preset model_1_multimer_v3 --output_dir converted/
ALPHAFOLD2_DIR=converted scripts/fetch_weights.sh --model alphafold2
```

For an optional parity check, convert the monomer weights in the OpenFold
environment. Save the reference next to the original `.npz`.

```bash
python examples/folding/openfold2/jax_to_pt.py \
    --jax_path "$ALPHAFOLD2_3_PTM_CKPT" --config_preset model_3_ptm \
    --output_dir params/
```

Back in the BioIR environment, keep `ALPHAFOLD2_3_PTM_CKPT` set to the
`.npz`. The tests compare the tensors and GPU workflow outputs against
`params_model_3_ptm.pt`.

```bash
python -m pytest tests/hubs/test_jax_params.py \
    tests/pipeline/models/openfold2/test_alphafold2_ptm_pipeline.py
```

## Related

- [Architecture][architecture] — where weight loading sits in the engine.
- [API reference][api] — constructing a model and calling `load_weights`.
- [Support matrix][support] — model keys and what each accepts.

[af2]: https://github.com/google-deepmind/alphafold
[api]: api.md
[architecture]: architecture.md
[hf-cache]: https://huggingface.co/docs/huggingface_hub/en/guides/manage-cache
[of3-hf]: https://huggingface.co/OpenFold/OpenFold3
[support]: support-matrix.md
