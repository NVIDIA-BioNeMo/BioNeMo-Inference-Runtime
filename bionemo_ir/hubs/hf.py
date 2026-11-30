# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import io
from collections import namedtuple
from pathlib import Path
from typing import Any

from bionemo_ir.hubs.integrity import HF_REVISIONS, verify_checkpoint_sha256
from bionemo_ir.hubs.local import (
    BOLTZ_MODEL_NAMES,
    LOCAL_CHECKPOINTS,
    _load_boltz_state_dict,
    _load_of3_state_dict,
    _load_to_cpu,
)
from bionemo_ir.hubs.support_matrix import FoldingSupportMatrix as SupMat
from bionemo_ir.hubs.support_matrix import ScoringSupportMatrix as ScoreSupMat
from bionemo_ir.logger import logger


def hf_hub_download(*args: Any, **kwargs: Any) -> str:
    """``huggingface_hub.hf_hub_download``, imported on first download.

    Importing the hub client takes about 0.3 s, which every process paid,
    though most load staged checkpoints and never reach the hub.
    """
    from huggingface_hub import hf_hub_download as download

    return download(*args, **kwargs)


HFCheckpoint = namedtuple("HFCheckpoint", ["repo_id", "filename", "weights_only", "state_dict_key"])

HF_CHECKPOINTS = {
    SupMat.Boltz1: HFCheckpoint(
        repo_id="boltz-community/boltz-1",
        filename="boltz1_conf.ckpt",
        weights_only=True,
        state_dict_key="state_dict",
    ),
    SupMat.Boltz2: HFCheckpoint(
        repo_id="boltz-community/boltz-2",
        filename="boltz2_conf.ckpt",
        weights_only=True,
        state_dict_key="state_dict",
    ),
    ScoreSupMat.Boltz2Affinity: HFCheckpoint(
        repo_id="boltz-community/boltz-2",
        filename="boltz2_aff.ckpt",
        weights_only=True,
        state_dict_key="state_dict",
    ),
    SupMat.OpenFold2_FT2: HFCheckpoint(
        repo_id="nz/OpenFold",
        filename="finetuning_2.pt",
        weights_only=True,
        state_dict_key=None,
    ),
    SupMat.OpenFold2_FT3: HFCheckpoint(
        repo_id="nz/OpenFold",
        filename="finetuning_3.pt",
        weights_only=True,
        state_dict_key=None,
    ),
    SupMat.OpenFold2_FT4: HFCheckpoint(
        repo_id="nz/OpenFold",
        filename="finetuning_4.pt",
        weights_only=True,
        state_dict_key=None,
    ),
    SupMat.OpenFold2_FT5: HFCheckpoint(
        repo_id="nz/OpenFold",
        filename="finetuning_5.pt",
        weights_only=True,
        state_dict_key=None,
    ),
    SupMat.OpenFold2_NoTempl1: HFCheckpoint(
        repo_id="nz/OpenFold",
        filename="finetuning_no_templ_1.pt",
        weights_only=True,
        state_dict_key=None,
    ),
    SupMat.OpenFold2_NoTempl2: HFCheckpoint(
        repo_id="nz/OpenFold",
        filename="finetuning_no_templ_2.pt",
        weights_only=True,
        state_dict_key=None,
    ),
    SupMat.OpenFold2_NoTempl_PTM1: HFCheckpoint(
        repo_id="nz/OpenFold",
        filename="finetuning_no_templ_ptm_1.pt",
        weights_only=True,
        state_dict_key=None,
    ),
    SupMat.OpenFold2_PTM1: HFCheckpoint(
        repo_id="nz/OpenFold",
        filename="finetuning_ptm_1.pt",
        weights_only=True,
        state_dict_key=None,
    ),
    SupMat.OpenFold2_PTM2: HFCheckpoint(
        repo_id="nz/OpenFold",
        filename="finetuning_ptm_2.pt",
        weights_only=True,
        state_dict_key=None,
    ),
    SupMat.OpenFold3: HFCheckpoint(
        repo_id="OpenFold/OpenFold3",
        filename="checkpoints/of3-p2-155k.pt",
        weights_only=True,
        state_dict_key=None,
    ),
}


def load_state_dict_from_hf(
    repo_id: str,
    filename: str,
    weights_only: bool = False,
    state_dict_key: str | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    return_raw: bool = False,
    name: str | None = None,
) -> io.BytesIO | dict[str, Any]:
    """Load a state dict from the Hugging Face Hub.

    A default repo is fetched at its pinned commit in ``HF_REVISIONS``. Every
    file is checked against ``CHECKPOINT_SHA256`` before it is returned or
    deserialized, so a file without a recorded digest is refused.
    """
    if cache_dir is None:
        cache_dir = Path.home() / ".cache" / "hf"
    cached_file = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        revision=HF_REVISIONS.get(repo_id),
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    verify_checkpoint_sha256(cached_file, filename)
    if return_raw:
        return cached_file
    logger.debug(f"Loading state dict from {cached_file}")
    if name in BOLTZ_MODEL_NAMES:
        state_dict = _load_boltz_state_dict(cached_file)
    elif name == SupMat.OpenFold3:
        state_dict = _load_of3_state_dict(cached_file)
    else:
        state_dict = _load_to_cpu(cached_file, weights_only=weights_only)
    if state_dict_key is not None:
        state_dict = state_dict[state_dict_key]
    return state_dict


def load_hf_weights(
    name: str,
    return_raw: bool = False,
    local_files_only: bool = False,
    cache_path: str | Path | None = None,
    repo_id: str | Path | None = None,
) -> io.BytesIO | dict[str, Any]:
    """Load a checkpoint from the Hugging Face Hub"""
    if name not in HF_CHECKPOINTS:
        env = LOCAL_CHECKPOINTS[name].env if name in LOCAL_CHECKPOINTS else "its *_CKPT variable"
        raise ValueError(f"{name} has no Hugging Face download; stage the checkpoint and set {env}")
    checkpoint = HF_CHECKPOINTS[name]
    default_repo_id = checkpoint.repo_id
    if repo_id is None:
        repo_id = default_repo_id
    return load_state_dict_from_hf(
        repo_id=repo_id,
        filename=checkpoint.filename,
        weights_only=checkpoint.weights_only,
        state_dict_key=checkpoint.state_dict_key,
        local_files_only=local_files_only,
        cache_dir=cache_path,
        return_raw=return_raw,
        name=name,
    )
