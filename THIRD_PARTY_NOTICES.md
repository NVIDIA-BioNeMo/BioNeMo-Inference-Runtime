---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
{}
---

# Third-Party Notices

BioNeMo Inference Runtime (BioIR) uses the third-party software listed below.
Each component remains governed by its own license. The Apache License 2.0 for
NVIDIA-authored BioIR code does not replace those terms.

Dependency constraints remain authoritative in the project manifests. The
release SBOM records the resolved dependency versions. This notice records a
version or revision only when it identifies source copied into BioIR, code
compiled into a distributed artifact, or a pinned reference submodule.

The root [`LICENSE`][bioir-license] contains Apache-2.0. Other reusable license
texts are under [`LICENSES/`][licenses]. Component-specific license and notice
files distributed by an upstream package remain authoritative for that package.

## Separately Downloaded Materials

The following notice applies to separately downloaded components, including
runtime dependencies, model checkpoints, and chemical metadata.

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

## Distributed Source and Derived Code

- **OpenFold and AlphaFold source excerpts**
  - Version: source excerpts; no upstream release pin
  - Copyright: AlQuraishi Laboratory and DeepMind Technologies Limited
  - License: Apache-2.0; see [`LICENSE`][bioir-license]
  - Source: [OpenFold][openfold] and [AlphaFold][alphafold]
  - Distribution: adapted files ship in the public source tree and wheel
  - Modifications: integration with BioIR data structures, optimized layers,
    checkpoint conversion, and output handling

- **OpenFold3 source excerpts**
  - Version: OpenFold3 v0.3.1, commit `aeac5fddc16da43523a9c1094b814e679b158b5b`
  - Copyright: AlQuraishi Laboratory; see each file header for additional
    copyright lines
  - License: Apache-2.0; see [`LICENSE`][bioir-license]
  - Source: [OpenFold3 v0.3.1][openfold3-0-3-1]
  - Files:
    - `bionemo_ir/_torch/layers/relpos.py`
    - `bionemo_ir/_torch/layers/sequence_local_atom.py` (token and atom
      aggregation functions)
    - `bionemo_ir/_torch/layers/transformers/msa_module.py`
    - `bionemo_ir/_torch/modules/openfold3/confidence.py`
    - `bionemo_ir/_torch/modules/openfold3/diffusion_module.py`
    - `bionemo_ir/_torch/modules/openfold3/embedders.py`
    - `bionemo_ir/_torch/modules/openfold3/sequence_local_atom_attention.py`
    - `bionemo_ir/_torch/modules/openfold3/utils/atomize_utils.py`
    - `bionemo_ir/_torch/modules/openfold3/utils/residues.py`
    - `bionemo_ir/_torch/modules/openfold3/utils/token_atom_constants.py`
    - `tests/common/test_utils/openfold3/atom_attention_block_utils.py` (test
      helper adapted from `openfold3/core/utils/atom_attention_block_utils.py`)
  - Distribution: the `bionemo_ir/` files ship in the public source tree and
    wheel; the `tests/` helper ships in the public source tree only
  - Modifications: integration with BioIR data structures, optimized layers,
    and batched execution. The copied files were not updated when the
    OpenFold3 reference submodule moved to 0.4.3; see Reference Submodules.

- **Boltz source excerpt**
  - Version: source excerpt; no upstream release pin
  - Copyright: (c) 2024 Jeremy Wohlwend, Gabriele Corso, Saro Passaro
  - License: MIT; see [`LICENSES/MIT.txt`][mit]
  - Source: [Boltz atom attention helpers][boltz-encoders]
  - Distribution: `create_indexing_matrix` and `query_to_keys` ship in
    `bionemo_ir/_torch/layers/sequence_local_atom.py`, in the public source
    tree and the wheel. That file's header carries this copyright line.
    `THIRD_PARTY_NOTICES.md` ships in the wheel and the sdist.
    [`LICENSES/MIT.txt`][mit] is the shared permission text and does not
    name these authors
  - Modifications: renamed functions, type annotations, and support for a
    multiplicity dimension

- **Ray source excerpt**
  - Version: Ray 2.53.0 source excerpt
  - Copyright: Ray Authors
  - License: Apache-2.0; see [`LICENSE`][bioir-license]
  - Source: [Ray pipeline stage][ray-stage]
  - Distribution: adapted code ships in
    `bionemo_ir/experimental/workflows/stage.py`

- **vLLM source excerpt**
  - Version: source excerpt; no upstream release pin
  - Copyright: vLLM contributors
  - License: Apache-2.0; see [`LICENSE`][bioir-license]
  - Source: [vLLM][vllm]
  - Distribution: adapted code ships in
    `bionemo_ir/dsl_kernels/triton/fused_swiglu.py`

- **PyTorch3D source excerpt**
  - Version: source excerpt; no upstream release pin
  - Copyright: Meta Platforms, Inc. and affiliates
  - License: BSD-3-Clause; see
    [`LICENSES/BSD-3-Clause.txt`][bsd-3-clause]
  - Source: [PyTorch3D][pytorch3d]
  - Distribution: copied code ships in
    `bionemo_ir/_torch/layers/random_augmentation.py`; adapted arithmetic also
    ships in `bionemo_ir/dsl_kernels/triton/quaternion_rotation.py`

- **Quack source excerpt**
  - Version: source excerpt; no upstream release pin
  - Copyright: Wentao Guo, Ted Zadouri, and Tri Dao
  - License: Apache-2.0; see [`LICENSE`][bioir-license]
  - Source: [Quack cache implementation][quack]
  - Distribution: adapted code ships in
    `bionemo_ir/dsl_kernels/cute_cache.py`; adapted CuTe DSL code is compiled
    into the distributed CUBIN packs

- **FlashAttention CuTe DSL source excerpt**
  - Version: source excerpt; no upstream release pin
  - Copyright: Tri Dao and FlashAttention contributors
  - License: BSD-3-Clause; see
    [`LICENSES/BSD-3-Clause.txt`][bsd-3-clause]
  - Source: [FlashAttention CuTe DSL][flash-attention-cute]
  - Distribution: adapted CuTe DSL code is compiled into the distributed CUBIN
    packs

- **cuEquivariance source excerpt**
  - Version: source excerpt from the cuEquivariance implementation
  - Copyright: NVIDIA Corporation and affiliates
  - License: Apache-2.0; see [`LICENSE`][bioir-license]
  - Source: [cuEquivariance][cuequivariance]
  - Distribution: adapted code ships in
    `bionemo_ir/dsl_kernels/triton/fused_ln_proj_moveaxis_pad.py` and
    `bionemo_ir/dsl_kernels/triton/fused_layer_norm_transpose.py`

- **Uplifting Biomolecular Modeling triangle-attention kernel**
  - Version: commit `f4f62fa6592ae4938d49b1757bea0cfeff9f468e`
  - Copyright: Anthropic, PBC and contributors
  - License: Apache-2.0; see [`LICENSE`][bioir-license]
  - Source: [Uplifting Biomolecular Modeling][uplifting-biomolecular-modeling]
  - Distribution: adapted SM90 D=32 CUDA/CuTe source ships in
    `cpp/kernels/claude_kit_triangle_attention_sm90_D32/`
  - Modifications: replaced the max-free hot pass and its SAFE recompute
    with a single-pass online softmax, made the kernel persistent, replaced
    the general key-mask staging contract with BioIR's left-aligned
    `actual_s_kv` contract, added BioIR output/LSE and launcher integration,
    and zeroed fully padded rows; the directory's `NOTICE.md` lists them all
  - The copied `fa3_utils.h` excerpt retains its FlashAttention-3
    BSD-3-Clause copyright and license notice

- **CUTLASS-derived CuTe DSL source**
  - Version: source excerpts associated with nvidia-cutlass-dsl 4.5.2
  - Copyright: NVIDIA Corporation and affiliates
  - License: BSD-3-Clause or NVIDIA Software License, as marked per source file
  - Source: [CUTLASS][cutlass] and [CuTe DSL license][cutlass-dsl-license]
  - Distribution: BSD-3-Clause files may ship; proprietary CuTe DSL source is
    removed from public artifacts before release

- **CCCL clangd configuration**
  - Version: source excerpt; no upstream release pin
  - Copyright: NVIDIA Corporation and affiliates
  - License: Apache-2.0; see [`LICENSE`][bioir-license]
  - Source: [CCCL][cccl]
  - Distribution: copied editor configuration ships in the public source tree
    as `.clangd`; it is not part of the wheel

- **TensorRT-LLM source excerpt**
  - Version: source excerpt; no upstream release pin
  - Copyright: NVIDIA Corporation and affiliates
  - License: Apache-2.0; see [`LICENSE`][bioir-license]
  - Source: [TensorRT-LLM][tensorrt-llm]
  - Distribution: adapted layout code ships in
    `bionemo_ir/_torch/layers/linear.py`

## Compiled into BioIR

- **nanobind**
  - Version: 2.10.2
  - Copyright: Wenzel Jakob and contributors
  - License: BSD-3-Clause; see
    [`LICENSES/BSD-3-Clause.txt`][bsd-3-clause]
  - Source and license: [nanobind 2.10.2][nanobind]
  - Distribution: statically compiled into BioIR extension modules
  - Modifications: none

- **NVIDIA CUDA Runtime**
  - Copyright: NVIDIA Corporation
  - License: NVIDIA CUDA Toolkit End User License Agreement
  - Terms: [CUDA runtime license][cuda-eula]
  - Distribution: `libcudart_static.a` is linked into the extension for
    ClaudeKit; the CUDA driver remains external
  - Modifications: none

## Runtime Dependencies

These direct runtime dependencies are downloaded separately by the recipient's
package installer and are not included in the BioIR source distribution or
wheel. Their package-provided license and notice files remain authoritative.

- **torch**
  - Copyright: PyTorch contributors
  - License: compound upstream license bundle, including Apache-2.0,
    BSD-2-Clause, BSD-3-Clause, BSL-1.0, MIT, and LLVM exceptions
  - Source and license: [PyTorch][pytorch]
  - Notice: preserve the `LICENSE`, `NOTICE`, and third-party license files from
    the installed distribution

- **cuequivariance**
  - Copyright: NVIDIA Corporation and affiliates
  - License: Apache-2.0; see [`LICENSE`][bioir-license]
  - Source and license: [cuEquivariance][cuequivariance]

- **triton**
  - Copyright: OpenAI and Triton contributors
  - License: MIT; see [`LICENSES/MIT.txt`][mit]
  - Source and license: [Triton][triton]

- **biopython**
  - Copyright: Biopython contributors
  - License: Biopython License Agreement; some files are dual-licensed under
    BSD-3-Clause
  - License: [`LICENSES/Biopython-License-Agreement.txt`][biopython-license]
  - Source: [Biopython][biopython]

- **ray**
  - Copyright: Ray Authors
  - License: Apache-2.0; see [`LICENSE`][bioir-license]
  - Source and license: [Ray][ray]

- **urllib3**
  - Copyright: Andrey Petrov and contributors
  - License: MIT; see [`LICENSES/MIT.txt`][mit]
  - Source and license: [urllib3][urllib3]

- **aiohttp**
  - Copyright: aio-libs contributors
  - License: Apache-2.0 AND MIT; preserve the license files from the installed
    distribution
  - Source and license: [aiohttp][aiohttp]

- **certifi**
  - Copyright: Mozilla Foundation and certifi contributors
  - License: MPL-2.0; see [`LICENSES/MPL-2.0.txt`][mpl-2]
  - Source and license: [certifi][certifi]

- **filelock**
  - Copyright: Bernát Gábor and contributors
  - License: MIT; see [`LICENSES/MIT.txt`][mit]
  - Source and license: [filelock][filelock]

- **msgpack**
  - Copyright: MessagePack contributors
  - License: Apache-2.0; see [`LICENSE`][bioir-license]
  - Source and license: [msgpack-python][msgpack]

- **Pillow**
  - Copyright: Secret Labs AB, Fredrik Lundh, and Pillow contributors
  - License: MIT-CMU; preserve the package-provided license
  - Source and license: [Pillow][pillow]

- **pyasn1**
  - Copyright: Ilya Etingof and contributors
  - License: BSD-2-Clause; see [`LICENSES/BSD-2-Clause.txt`][bsd-2-clause]
  - Source and license: [pyasn1][pyasn1]

- **opentelemetry-api**
  - Copyright: OpenTelemetry Authors
  - License: Apache-2.0; see [`LICENSE`][bioir-license]
  - Source and license: [OpenTelemetry Python][opentelemetry-api]

- **opentelemetry-proto**
  - Copyright: OpenTelemetry Authors
  - License: Apache-2.0; see [`LICENSE`][bioir-license]
  - Source and license: [OpenTelemetry Python][opentelemetry-api]

- **fsspec**
  - Copyright: Martin Durant and fsspec contributors
  - License: BSD-3-Clause; see
    [`LICENSES/BSD-3-Clause.txt`][bsd-3-clause]
  - Source and license: [filesystem_spec][fsspec]

- **multidict**
  - Copyright: aio-libs contributors
  - License: Apache-2.0; see [`LICENSE`][bioir-license]
  - Source and license: [multidict][multidict]

- **setuptools**
  - Copyright: Python Packaging Authority and contributors
  - License: MIT; see [`LICENSES/MIT.txt`][mit]
  - Source and license: [setuptools][setuptools]
  - Use: wheel runtime dependency and build backend

- **virtualenv**
  - Copyright: The virtualenv developers
  - License: MIT; see [`LICENSES/MIT.txt`][mit]
  - Source and license: [virtualenv][virtualenv]

- **uvloop**
  - Copyright: MagicStack Inc. and uvloop contributors
  - License: MIT OR Apache-2.0; BioIR records the MIT option
  - License: [`LICENSES/MIT.txt`][mit]
  - Source: [uvloop][uvloop]

- **modelcif**
  - Copyright: ModelCIF contributors
  - License: MIT; see [`LICENSES/MIT.txt`][mit]
  - Source and license: [python-modelcif][modelcif]

- **rdkit**
  - Copyright: RDKit contributors
  - License: BSD-3-Clause; see
    [`LICENSES/BSD-3-Clause.txt`][bsd-3-clause]
  - Source and license: [RDKit][rdkit]

- **biotite**
  - Copyright: Biotite contributors
  - License: BSD-3-Clause; see
    [`LICENSES/BSD-3-Clause.txt`][bsd-3-clause]
  - Source and license: [Biotite][biotite]

- **atomworks**
  - Copyright: Institute for Protein Design, University of Washington
  - License: BSD-3-Clause; see
    [`LICENSES/BSD-3-Clause.txt`][bsd-3-clause]
  - Source and license: [AtomWorks][atomworks]

- **huggingface-hub**
  - Copyright: Hugging Face and contributors
  - License: Apache-2.0; see [`LICENSE`][bioir-license]
  - Source and license: [Hugging Face Hub][huggingface-hub]

- **PyYAML**
  - Copyright: Kirill Simonov and Ingy döt Net
  - License: MIT; see [`LICENSES/MIT.txt`][mit]
  - Source and license: [PyYAML][pyyaml]

- **lru-dict**
  - Copyright: Amit Dev and contributors
  - License: MIT; see [`LICENSES/MIT.txt`][mit]
  - Source and license: [lru-dict][lru-dict]

- **kalign-python**
  - Copyright: Timo Lassmann and contributors
  - License: Apache-2.0; see [`LICENSE`][bioir-license]
  - Source and license: [Kalign][kalign]

- **scipy**
  - Copyright: SciPy developers
  - License: BSD-3-Clause with bundled third-party notices
  - Source and license: [SciPy][scipy]
  - Notice: preserve the package-provided license bundle from the installed
    distribution

- **gemmi**
  - Copyright: Global Phasing Ltd.
  - License: MPL-2.0 OR LGPL-3.0-or-later; BioIR records the MPL-2.0 option
  - License: [`LICENSES/MPL-2.0.txt`][mpl-2]
  - Source: [Gemmi][gemmi]
  - Distribution: obtained independently by recipients; not included in the
    BioIR source distribution or wheel

- **einops**
  - Copyright: Alex Rogozhnikov and contributors
  - License: MIT; see [`LICENSES/MIT.txt`][mit]
  - Source and license: [einops][einops]

- **numpy**
  - Copyright: NumPy Developers
  - License: BSD-3-Clause with bundled third-party notices
  - Source and license: [NumPy][numpy]
  - Notice: preserve the package-provided license bundle from the installed
    distribution

- **pydantic**
  - Copyright: Pydantic contributors
  - License: MIT; see [`LICENSES/MIT.txt`][mit]
  - Source and license: [Pydantic][pydantic]

- **safetensors**
  - Copyright: Hugging Face and contributors
  - License: Apache-2.0; see [`LICENSE`][bioir-license]
  - Source and license: [safetensors][safetensors]

## NVIDIA-Licensed Runtime Dependencies

These NVIDIA packages are included in the component inventory but are not
third-party OSS. Their package-specific NVIDIA terms control their use and
distribution.

- **cuda-python** — LicenseRef-NVIDIA-SOFTWARE-LICENSE;
  [package and terms][cuda-python]
- **cuequivariance-ops-cu13** — LicenseRef-NVIDIA-MATH-LIBRARIES-SDK;
  [package][cueq-ops-cu13]
- **cuequivariance-ops-torch-cu13** —
  LicenseRef-NVIDIA-MATH-LIBRARIES-SDK; [package][cueq-ops-torch-cu13]

## Build Submodules

These pinned submodules provide build-time source dependencies. The headers
are not shipped, but the compiled object code is included in BioIR.

- **CUTLASS**
  - Version: 4.5.2
  - Commit: `db1c288993354c88e551c40c19a8fb93a774a241`
  - Copyright: NVIDIA Corporation and affiliates
  - License: BSD-3-Clause
  - Source and license: [CUTLASS commit][cutlass-commit]
  - Distribution: `cpp/kernels/claude_kit_triangle_attention_sm90_D32/`
    compiles against the C++ headers in `3rdparty/cutlass`; the resulting
    object code ships

## Reference Submodules

The following pinned submodules support parity and reference tests. They do not
ship in the BioIR wheel or runtime container.

- **OpenFold3**
  - Commit: `0bb17be5199846e806b6347b6e17c6249c88ff1b`
  - Version: OpenFold3 v0.4.3
  - Copyright: AlQuraishi Laboratory and contributors
  - License: Apache-2.0; see [`LICENSE`][bioir-license]
  - Source and license: [OpenFold3 commit][openfold3]
  - Use: parity and reference tests. The source excerpts listed under
    Distributed Source and Derived Code are copied from v0.3.1, not this
    commit.

- **Protenix**
  - Commit: `2475421477ab414b571149ad4a875c390ff8a35d`
  - Copyright: ByteDance and Protenix contributors
  - License: Apache-2.0; see [`LICENSE`][bioir-license]
  - Source and license: [Protenix commit][protenix]

- **RFD4-Proteina**
  - Commit: `9b9177c3bcd083cb9f6d0d022e948e3169b86b93`
  - Copyright: Institute for Protein Design, University of Washington
  - License: BSD-3-Clause; see [`LICENSES/BSD-3-Clause.txt`][bsd-3-clause]
  - Source and license: [RFD4-Proteina v0.0.2][rfd4-proteina]

## Build and Development Dependencies

These tools are used to build or test BioIR. They do not ship in the wheel or
runtime container unless an artifact-specific SBOM states otherwise.

- **CMake** — BSD-3-Clause; [source and license][cmake]
- **prek** — MIT; [source and license][prek]
- **pytest** — MIT; [source and license][pytest]
- **pytest-cov** — MIT; [source and license][pytest-cov]
- **pytest-xdist** — MIT; [source and license][pytest-xdist]

## Base Images

- **NVIDIA PyTorch container** — selected in `docker/Dockerfile`; used only for
  build and development stages
- **NVIDIA CUDA container** — selected in `docker/Dockerfile`; used when a
  recipient builds the runtime image

The image-provided OSS notices and license files must remain in derivative
images. The release SBOM, rather than this repository inventory, records the
resolved operating-system and base-image package closure.

[aiohttp]: https://raw.githubusercontent.com/aio-libs/aiohttp/master/LICENSE.txt
[alphafold]: https://github.com/google-deepmind/alphafold
[bioir-license]: LICENSE
[biopython]: https://github.com/biopython/biopython
[biopython-license]: LICENSES/Biopython-License-Agreement.txt
[biotite]: https://github.com/biotite-dev/biotite
[boltz-encoders]: https://github.com/jwohlwend/boltz/blob/main/src/boltz/model/modules/encoders.py
[bsd-2-clause]: LICENSES/BSD-2-Clause.txt
[bsd-3-clause]: LICENSES/BSD-3-Clause.txt
[cccl]: https://github.com/NVIDIA/cccl
[certifi]: https://raw.githubusercontent.com/certifi/python-certifi/master/LICENSE
[cmake]: https://github.com/Kitware/CMake
[cuda-python]: https://pypi.org/project/cuda-python/
[cueq-ops-cu13]: https://pypi.org/project/cuequivariance-ops-cu13/
[cueq-ops-torch-cu13]: https://pypi.org/project/cuequivariance-ops-torch-cu13/
[cuequivariance]: https://github.com/NVIDIA/cuEquivariance
[cutlass]: https://github.com/NVIDIA/cutlass
[cutlass-commit]: https://github.com/NVIDIA/cutlass/tree/db1c288993354c88e551c40c19a8fb93a774a241
[cutlass-dsl-license]: https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/license.html
[einops]: https://github.com/arogozhnikov/einops
[filelock]: https://raw.githubusercontent.com/tox-dev/filelock/main/LICENSE
[flash-attention-cute]: https://github.com/Dao-AILab/flash-attention/tree/main/flash_attn/cute
[fsspec]: https://github.com/fsspec/filesystem_spec
[gemmi]: https://github.com/project-gemmi/gemmi
[huggingface-hub]: https://github.com/huggingface/huggingface_hub
[kalign]: https://github.com/TimoLassmann/kalign
[licenses]: LICENSES
[lru-dict]: https://github.com/amitdev/lru-dict
[mit]: LICENSES/MIT.txt
[modelcif]: https://github.com/ihmwg/python-modelcif
[mpl-2]: LICENSES/MPL-2.0.txt
[multidict]: https://github.com/aio-libs/multidict
[nanobind]: https://github.com/wjakob/nanobind/tree/v2.10.2
[openfold]: https://github.com/aqlaboratory/openfold
[openfold3]: https://github.com/aqlaboratory/openfold-3/tree/0bb17be5199846e806b6347b6e17c6249c88ff1b
[openfold3-0-3-1]: https://github.com/aqlaboratory/openfold-3/tree/aeac5fddc16da43523a9c1094b814e679b158b5b
[opentelemetry-api]: https://raw.githubusercontent.com/open-telemetry/opentelemetry-python/main/LICENSE
[prek]: https://github.com/j178/prek
[protenix]: https://github.com/bytedance/Protenix/tree/2475421477ab414b571149ad4a875c390ff8a35d
[rfd4-proteina]: https://github.com/RosettaCommons/RFD4-Proteina/tree/9b9177c3bcd083cb9f6d0d022e948e3169b86b93
[numpy]: https://github.com/numpy/numpy
[pydantic]: https://github.com/pydantic/pydantic
[pytest]: https://github.com/pytest-dev/pytest
[pytest-cov]: https://github.com/pytest-dev/pytest-cov
[pytest-xdist]: https://github.com/pytest-dev/pytest-xdist
[pytorch]: https://github.com/pytorch/pytorch
[pytorch3d]: https://github.com/facebookresearch/pytorch3d
[pyyaml]: https://github.com/yaml/pyyaml
[quack]: https://github.com/Dao-AILab/quack/blob/c8ec3170057987da0ec99883736f381ea1937cf3/quack/cache/jit.py
[ray]: https://github.com/ray-project/ray
[ray-stage]: https://github.com/ray-project/ray/blob/ray-2.53.0/python/ray/llm/_internal/batch/stages/base.py
[rdkit]: https://github.com/rdkit/rdkit
[atomworks]: https://github.com/RosettaCommons/atomworks
[safetensors]: https://github.com/huggingface/safetensors
[scipy]: https://github.com/scipy/scipy
[setuptools]: https://github.com/pypa/setuptools
[tensorrt-llm]: https://github.com/NVIDIA/TensorRT-LLM
[triton]: https://github.com/triton-lang/triton
[uplifting-biomolecular-modeling]: https://github.com/anthropics/uplifting-biomolecular-modeling/tree/f4f62fa6592ae4938d49b1757bea0cfeff9f468e
[urllib3]: https://github.com/urllib3/urllib3
[uvloop]: https://github.com/MagicStack/uvloop
[virtualenv]: https://github.com/pypa/virtualenv
[vllm]: https://github.com/vllm-project/vllm
[cuda-eula]: https://docs.nvidia.com/cuda/eula/index.html
[msgpack]: https://github.com/msgpack/msgpack-python
[pillow]: https://github.com/python-pillow/Pillow
[pyasn1]: https://github.com/pyasn1/pyasn1
