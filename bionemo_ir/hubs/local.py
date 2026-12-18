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
import logging
import os
import pickle
import platform
import zipfile
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from pathlib import Path

from bionemo_ir.hubs.support_matrix import FoldingSupportMatrix as SupMat
from bionemo_ir.hubs.support_matrix import GenerativeSupportMatrix as GenSupMat
from bionemo_ir.hubs.support_matrix import ScoringSupportMatrix as ScoreSupMat
from bionemo_ir.runtime.threading import clamped_torch_threads

logger = logging.getLogger(__name__)

BOLTZ_MODEL_NAMES = frozenset(
    {
        SupMat.Boltz1,
        SupMat.Boltz2,
        ScoreSupMat.Boltz2Affinity,
    }
)
PROTENIX_MODEL_NAMES = frozenset(
    {
        SupMat.ProtenixV2,
    }
)


@dataclass(frozen=True)
class LocalCheckpoint:
    env: str | list[str]
    weights_only: bool
    state_dict_key: str | None


LOCAL_CHECKPOINTS = {
    SupMat.Boltz1: LocalCheckpoint(
        env="BOLTZ1_CKPT",
        weights_only=True,
        state_dict_key="state_dict",
    ),
    SupMat.Boltz2: LocalCheckpoint(
        env="BOLTZ2_CKPT",
        weights_only=True,
        state_dict_key="state_dict",
    ),
    ScoreSupMat.Boltz2Affinity: LocalCheckpoint(
        env="BOLTZ2_AFFINITY_CKPT",
        weights_only=True,
        state_dict_key="state_dict",
    ),
    SupMat.OpenFold2_FT2: LocalCheckpoint(
        env="OPENFOLD2_FINETUNING_2_CKPT",
        weights_only=True,
        state_dict_key=None,
    ),
    SupMat.OpenFold2_FT3: LocalCheckpoint(
        env="OPENFOLD2_FINETUNING_3_CKPT",
        weights_only=True,
        state_dict_key=None,
    ),
    SupMat.OpenFold2_FT4: LocalCheckpoint(
        env="OPENFOLD2_FINETUNING_4_CKPT",
        weights_only=True,
        state_dict_key=None,
    ),
    SupMat.OpenFold2_FT5: LocalCheckpoint(
        env="OPENFOLD2_FINETUNING_5_CKPT",
        weights_only=True,
        state_dict_key=None,
    ),
    SupMat.OpenFold2_NoTempl1: LocalCheckpoint(
        env="OPENFOLD2_NO_TEMPL_1_CKPT",
        weights_only=True,
        state_dict_key=None,
    ),
    SupMat.OpenFold2_NoTempl2: LocalCheckpoint(
        env="OPENFOLD2_NO_TEMPL_2_CKPT",
        weights_only=True,
        state_dict_key=None,
    ),
    SupMat.OpenFold2_NoTempl_PTM1: LocalCheckpoint(
        env="OPENFOLD2_NO_TEMPL_PTM_1_CKPT",
        weights_only=True,
        state_dict_key=None,
    ),
    SupMat.OpenFold2_PTM1: LocalCheckpoint(
        env="OPENFOLD2_PTM_1_CKPT",
        weights_only=True,
        state_dict_key=None,
    ),
    SupMat.OpenFold2_PTM2: LocalCheckpoint(
        env="OPENFOLD2_PTM_2_CKPT",
        weights_only=True,
        state_dict_key=None,
    ),
    **{
        name: LocalCheckpoint(env=f"{name.upper()}_CKPT", weights_only=True, state_dict_key=None)
        for name in SupMat.ALPHAFOLD2_MONOMERS
    },
    SupMat.AlphaFold2_Multimer_1: LocalCheckpoint(
        env="ALPHAFOLD2_MULTIMER_1_CKPT",
        weights_only=True,
        state_dict_key=None,
    ),
    SupMat.AlphaFold2_Multimer_2: LocalCheckpoint(
        env="ALPHAFOLD2_MULTIMER_2_CKPT",
        weights_only=True,
        state_dict_key=None,
    ),
    SupMat.AlphaFold2_Multimer_3: LocalCheckpoint(
        env="ALPHAFOLD2_MULTIMER_3_CKPT",
        weights_only=True,
        state_dict_key=None,
    ),
    SupMat.AlphaFold2_Multimer_4: LocalCheckpoint(
        env="ALPHAFOLD2_MULTIMER_4_CKPT",
        weights_only=True,
        state_dict_key=None,
    ),
    SupMat.AlphaFold2_Multimer_5: LocalCheckpoint(
        env="ALPHAFOLD2_MULTIMER_5_CKPT",
        weights_only=True,
        state_dict_key=None,
    ),
    SupMat.OpenFold3: LocalCheckpoint(
        env="OPENFOLD3_CKPT",
        weights_only=True,
        state_dict_key=None,
    ),
    SupMat.ProtenixV2: LocalCheckpoint(
        env="PROTENIX_V2_CKPT",
        weights_only=True,
        state_dict_key="model",
    ),
    SupMat.OpenDDE: LocalCheckpoint(
        env="OPENDDE_CKPT",
        weights_only=True,
        state_dict_key="model",
    ),
    GenSupMat.RFProteina: LocalCheckpoint(
        env=["RFPROTEINA_LDM_CKPT", "RFPROTEINA_AE_CKPT"],
        weights_only=True,
        state_dict_key="state_dict",
    ),
}


def _checkpoint_env(checkpoint: LocalCheckpoint, index: int = 0) -> str:
    """Return one environment name; index zero is the primary checkpoint."""
    envs = [checkpoint.env] if isinstance(checkpoint.env, str) else checkpoint.env
    try:
        return envs[index]
    except IndexError as exc:
        raise ValueError(f"Checkpoint does not define environment index {index}") from exc


def local_checkpoint_dir() -> Path:
    """Root scanned for staged checkpoints: ``BIOIR_CHECKPOINTS``
    or ``<CACHE_DIR>/checkpoints``, where pre-downloaded checkpoints may be
    placed to avoid a network fetch."""
    override = os.getenv("BIOIR_CHECKPOINTS")
    if override:
        return Path(override)
    import bionemo_ir

    return bionemo_ir.CACHE_DIR / "checkpoints"


def resolve_cached_checkpoint(name: str) -> str | None:
    """Return the first supported checkpoint staged for this model, if any."""
    model_dir = local_checkpoint_dir() / name
    if not model_dir.is_dir():
        return None
    extensions = (".pt", ".ckpt")
    if name in SupMat.ALPHAFOLD2_MONOMERS:
        extensions += (".npz",)
    for ext in extensions:
        matches = sorted(p for p in model_dir.glob(f"*{ext}") if p.is_file())
        if matches:
            return str(matches[0])
    return None


def _resolve_checkpoint_path(checkpoint_path: str | Path | None, env_name: str, cache_name: str) -> Path | None:
    if checkpoint_path is not None:
        return Path(checkpoint_path)
    filepath = os.getenv(env_name) or resolve_cached_checkpoint(cache_name)
    return Path(filepath) if filepath else None


def register_checkpoint(name: str, checkpoint: LocalCheckpoint) -> None:
    """Register where the local checkpoint of ``name`` comes from, for a model that is not one of the shipped names.

    ``name`` is then a key of :data:`LOCAL_CHECKPOINTS`, so :func:`resolve_local_checkpoint_path` reads its
    environment variable and the staged cache like it does for a shipped model. Registering the same checkpoint
    again is a no-op.

    Raises:
        ValueError: ``name`` already holds a different checkpoint.
    """
    existing = LOCAL_CHECKPOINTS.get(name)
    if existing is not None and existing != checkpoint:
        raise ValueError(f"a local checkpoint is already registered for {name!r}: {existing}")
    LOCAL_CHECKPOINTS[name] = checkpoint


def _registered_checkpoint(name: str) -> LocalCheckpoint:
    try:
        return LOCAL_CHECKPOINTS[name]
    except KeyError:
        raise ValueError(
            f"no local checkpoint is registered for {name!r}; call register_checkpoint (registered: "
            f"{sorted(LOCAL_CHECKPOINTS)})"
        ) from None


def resolve_local_checkpoint_path(
    name: str,
    checkpoint_path: str | Path | None = None,
    repo_id: str | Path | None = None,
) -> Path | None:
    """Resolve a local checkpoint filepath for a registered model name."""
    checkpoint = LOCAL_CHECKPOINTS.get(name)
    if checkpoint is None:
        return Path(checkpoint_path) if checkpoint_path is not None else None
    env_name = repo_id if repo_id is not None else _checkpoint_env(checkpoint)
    return _resolve_checkpoint_path(checkpoint_path, str(env_name), name)


def resolve_rfproteina_checkpoint(checkpoint_path: str | Path | None = None) -> Path | None:
    """Resolve the RFProteina LDM checkpoint from an explicit path or
    ``RFPROTEINA_LDM_CKPT``, then the staged cache."""
    return resolve_local_checkpoint_path(GenSupMat.RFProteina, checkpoint_path=checkpoint_path)


def resolve_rfproteina_autoencoder_checkpoint(checkpoint_path: str | Path | None = None) -> Path | None:
    """Resolve the RFProteina partial-autoencoder checkpoint from an explicit
    path, ``RFPROTEINA_AE_CKPT``, or the staged cache.

    The autoencoder ships separately from the LDM velocity checkpoint and
    carries the encoder and decoder that map structures to and from latents.
    """
    checkpoint = LOCAL_CHECKPOINTS[GenSupMat.RFProteina]
    return _resolve_checkpoint_path(checkpoint_path, _checkpoint_env(checkpoint, index=1), "rfproteina-ae")


class Dummy:
    def __init__(self, *args, **kwargs):
        pass


def host_allows_checkpoint_mmap() -> bool:
    """Whether mapping checkpoint files directly is safe and fast on this host.

    On Linux ``aarch64`` (Grace Hopper / Grace Blackwell NVLink-C2C ATS), mapping
    unpopulated ``MAP_PRIVATE`` file pages and copying them to CUDA triggers a
    4 KB ATS page-fault storm (~24 MB/s, 46x-487x slower than reading into RAM).
    Set ``BIOIR_CHECKPOINT_MMAP=0|1`` to override auto-detection.
    """
    override = os.getenv("BIOIR_CHECKPOINT_MMAP")
    if override is not None:
        normalized = override.strip().lower()
        if normalized in {"0", "false", "no", "off"}:
            return False
        if normalized in {"1", "true", "yes", "on"}:
            return True
    return not (platform.system() == "Linux" and platform.machine() == "aarch64")


def should_use_checkpoint_mmap(path: str | Path) -> bool:
    """Whether ``torch.load(..., mmap=True)`` is safe and fast for *path* on this host."""
    return host_allows_checkpoint_mmap() and zipfile.is_zipfile(path)


def _load_to_cpu(path: str | Path, **kwargs: object) -> object:
    """``torch.load`` onto the CPU, mapping a zip checkpoint where host ATS allows it."""
    import torch

    return torch.load(path, map_location="cpu", mmap=should_use_checkpoint_mmap(path), **kwargs)


def _load_of3_state_dict(local_checkpoint: str):
    import torch

    unsafe_globals = [
        (Dummy, "openfold3.projects.of3_all_atom.model.OpenFold3"),
        (Dummy, "ml_collections.config_dict.config_dict.ConfigDict"),
        (Dummy, "ml_collections.config_dict.config_dict.FieldReference"),
        (Dummy, "ml_collections.config_dict.config_dict._Op"),
        (Dummy, "_operator.add"),
        int,
        bool,
        float,
        str,
        tuple,
        list,
        dict,
    ]
    with torch.serialization.safe_globals(unsafe_globals):
        state_dict = _load_to_cpu(local_checkpoint, weights_only=True)
        if "ema" in state_dict:
            if "params" in state_dict["ema"]:
                state_dict = state_dict["ema"]["params"]
    return state_dict


def _load_boltz_state_dict(local_checkpoint: str):
    import torch

    unsafe_globals = [
        (Dummy, "omegaconf.base.ContainerMetadata"),
        (Dummy, "omegaconf.base.Metadata"),
        (Dummy, "omegaconf.dictconfig.DictConfig"),
        (Dummy, "omegaconf.listconfig.ListConfig"),
        (Dummy, "omegaconf.nodes.AnyNode"),
        (Dummy, "typing.Any"),
        OrderedDict,
        defaultdict,
        int,
        bool,
        float,
        str,
        tuple,
        list,
        dict,
    ]
    with torch.serialization.safe_globals(unsafe_globals):
        return _load_to_cpu(local_checkpoint, weights_only=True)


def _load_protenix_state_dict(local_checkpoint: str):
    try:
        checkpoint = _load_to_cpu(local_checkpoint, weights_only=True)
    except (RuntimeError, ValueError, pickle.UnpicklingError) as exc:
        raise RuntimeError(
            "Failed to load Protenix checkpoint safely (unsafe or incompatible pickle contents)."
        ) from exc
    state_dict = checkpoint["model"]
    sample_key = next(iter(state_dict))
    if sample_key.startswith("module."):
        state_dict = {k[len("module.") :]: v for k, v in state_dict.items()}
    return state_dict


def _resolve_local_checkpoint(
    name: str,
    cache_path: str | Path | None = None,
    repo_id: str | None = None,
) -> tuple[str | Path | None, str]:
    """The local file :func:`load_local_weights` would read for *name*, if any.

    Returns the path and the environment variable consulted, so a caller can
    name the one that went unset. Split out so that asking whether a checkpoint
    resolves does not mean loading it (the test suite's
    ``test_utils.checkpoints.checkpoint_available``).

    *repo_id* overrides which environment variable is read here, and names a
    HuggingFace repo in :func:`hubs.load_hf_weights`. Either way it is a name,
    never a path: a `Path` would be read as an env var and silently miss.
    """
    default_repo_id = _checkpoint_env(_registered_checkpoint(name))
    if cache_path is not None:
        return cache_path, default_repo_id
    if repo_id is not None:
        default_repo_id = repo_id
    filepath = os.getenv(default_repo_id)
    if filepath and not Path(filepath).is_file():
        logger.warning(f"Ignoring invalid local checkpoint path from {default_repo_id}: {filepath}")
        filepath = None
    if not filepath:  # unset, empty, or invalid path
        # Fall back to a checkpoint staged in the local cache before
        # giving up to the HuggingFace hub.
        filepath = resolve_cached_checkpoint(name)
        if filepath is not None:
            logger.info(f"Using staged local checkpoint for {name}: {filepath}")
    return filepath, default_repo_id


@clamped_torch_threads()
def load_local_weights(
    name: str,
    return_raw: bool = False,
    local_files_only: bool = False,
    cache_path: str | Path | None = None,
    repo_id: str | None = None,
) -> io.BytesIO | dict[str]:
    """Load a checkpoint from the local filesystem"""
    checkpoint = _registered_checkpoint(name)
    state_dict_key = checkpoint.state_dict_key
    weights_only = checkpoint.weights_only
    filepath, default_repo_id = _resolve_local_checkpoint(name, cache_path, repo_id)
    if not filepath:
        logger.info(f"Not found local checkpoint for {name}, using default repo id {default_repo_id}")
        return None
    filepath = str(filepath)
    logger.info(f"Loading {name} from local filesystem {filepath}")
    if return_raw:
        return open(filepath, "rb")
    if filepath.endswith(".npz"):
        if name not in SupMat.ALPHAFOLD2_MONOMERS:
            raise ValueError(f"{name} does not support .npz checkpoints")
        from bionemo_ir.models.openfold2.convert import load_alphafold2_jax_params

        return load_alphafold2_jax_params(filepath)
    if name == SupMat.OpenFold3:
        state_dict = _load_of3_state_dict(filepath)
    elif name in BOLTZ_MODEL_NAMES:
        state_dict = _load_boltz_state_dict(filepath)
        if state_dict_key is not None:
            state_dict = state_dict[state_dict_key]
    elif name in PROTENIX_MODEL_NAMES:
        state_dict = _load_protenix_state_dict(filepath)
    elif name == SupMat.OpenDDE:
        from bionemo_ir.models.opendde.convert import load_opendde_state_dict

        state_dict = load_opendde_state_dict(filepath)
    elif name == GenSupMat.RFProteina:
        # Lightning metadata in these checkpoints fails weights-only unpickling;
        # this loader rebuilds the tensors and imports no other global.
        from bionemo_ir.models.rfproteina.convert import load_rfproteina_checkpoint_state

        state_dict = load_rfproteina_checkpoint_state(filepath)
    else:
        # Always land on CPU: a checkpoint saved from GPU otherwise restores
        # onto CUDA, which fails outright on a CPU-only host and silently
        # consumes VRAM everywhere else. The caller moves the weights.
        state_dict = _load_to_cpu(filepath, weights_only=weights_only)
        if state_dict_key is not None:
            state_dict = state_dict[state_dict_key]
    return state_dict
