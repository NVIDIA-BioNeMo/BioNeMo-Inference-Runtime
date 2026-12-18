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
"""Model metadata registry and helpers for downloading / preparing assets."""

import logging
import os
import tarfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bionemo_ir.hubs.hf import hf_hub_download
from bionemo_ir.hubs.integrity import HF_REVISIONS, verify_sha256
from bionemo_ir.hubs.support_matrix import FoldingSupportMatrix as SupMat
from bionemo_ir.hubs.support_matrix import ScoringSupportMatrix as ScoreSupMat

logger = logging.getLogger(__name__)

BOLTZ_CCD_SHA256 = "2d3b2f03a3c5665944adba51e33263511e51b21c9cd05d902f9c4b7c1e58d2f4"
BOLTZ_MOLS_SHA256 = "39e076d96dbec6b4e86982bbda16f3a53a2a60c9bdc17828d88f6f9a0c7d1fd7"
# Protenix v2.0.0 release components.cif.rdkit_mol.pkl.
PROTENIX_MOLS_SHA256 = "d1cfb71f5993a3ebea7c47877022d7f597bbfbaf86e28a4770e957da6c50cd35"

# ---------------------------------------------------------------------------
# Shared utility helpers
# ---------------------------------------------------------------------------


def download_hf_file(
    repo_id: str,
    filename: str,
    cache_dir: str | Path,
    local_files_only: bool = False,
) -> str:
    """Download a single file from HuggingFace Hub. Returns the local path.

    A repo listed in ``HF_REVISIONS`` is fetched at its pinned commit.
    """
    return hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        revision=HF_REVISIONS.get(repo_id),
        cache_dir=str(cache_dir),
        local_files_only=local_files_only,
    )


def extract_archive(
    archive_path: str | Path,
    extract_to: str | Path,
) -> Path:
    """Extract a tar archive into *extract_to* and return the extraction root.

    If the archive contains a single top-level directory, that directory path
    is returned (e.g. ``extract_to/mols``).  Otherwise ``extract_to`` itself
    is returned.  Extraction is skipped when the target already exists.
    """
    extract_to = Path(extract_to)
    with tarfile.open(str(archive_path), "r:*") as tar:
        top_entries = {m.name.split("/")[0] for m in tar.getmembers()}
        if len(top_entries) == 1:
            result_dir = extract_to / top_entries.pop()
        else:
            result_dir = extract_to

        if result_dir.exists() and any(result_dir.iterdir()):
            logger.debug(f"Archive already extracted at {result_dir}, skipping")
            return result_dir

        logger.info(f"Extracting {archive_path} to {extract_to}")
        extract_to.mkdir(parents=True, exist_ok=True)
        tar.extractall(path=extract_to, filter="data")

    return result_dir


def resolve_from_env(env_var: str) -> str | None:
    """Return the value of an environment variable, or None."""
    return os.getenv(env_var)


def metadata_cache_dir() -> Path:
    """Root scanned for staged metadata assets: ``BIOIR_METADATA``
    or ``<CACHE_DIR>/metadata``, where pre-downloaded assets may be placed to
    avoid a network fetch."""
    override = os.getenv("BIOIR_METADATA")
    if override:
        return Path(override)
    import bionemo_ir

    return bionemo_ir.CACHE_DIR / "metadata"


def resolve_cached_metadata(env: str) -> str | None:
    """Path of a metadata asset staged at ``<metadata_dir>/<env>`` (a file or
    directory, and often a symlink to one), else None. The
    staged target already matches what the ``env`` override would point to — the
    raw file for plain assets, the extracted dir for archives — so it is returned
    as-is with no further prepare step."""
    staged = metadata_cache_dir() / env
    if staged.exists():
        return str(staged)
    return None


def get_model_cache_dir(
    model_name: str,
    cache_dir: str | Path | None = None,
) -> Path:
    """Return (and create) the per-model cache directory."""
    if cache_dir is not None:
        d = Path(cache_dir)
    else:
        import bionemo_ir

        d = bionemo_ir.CACHE_DIR / model_name
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# Built-in prepare functions
# ---------------------------------------------------------------------------


def _prepare_plain_file(downloaded_path: str, cache_dir: Path) -> str:
    """No-op prepare: just return the downloaded path as-is."""
    return downloaded_path


def _prepare_tar_archive(downloaded_path: str, cache_dir: Path) -> str:
    """Extract a tar archive into *cache_dir* and return the result directory."""
    return str(extract_archive(downloaded_path, cache_dir))


# ---------------------------------------------------------------------------
# MetadataFile & per-model registry
# ---------------------------------------------------------------------------


@dataclass
class MetadataFile:
    """Describes a single metadata asset needed by a model.

    Attributes:
        metadata_key: Dict key in the returned metadata (e.g. "ccd_path").
        repo_id: HuggingFace repo to download from; ``None`` resolves
            locally only.
        filename: File name inside the repo.
        env: Environment variable for local override.
        fallback_envs: Environment variables (and staged names) tried after ``env``.
        sha256: Expected SHA-256 digest for Hub downloads.
        prepare: Callable ``(downloaded_path, cache_dir) -> resolved_path``
            that transforms the raw download into whatever the model expects.
            Defaults to returning the downloaded file path unchanged.
    """

    metadata_key: str
    repo_id: str | None
    filename: str
    env: str
    sha256: str | None = None
    prepare: Callable[[str, Path], str] = field(default=_prepare_plain_file)
    fallback_envs: tuple[str, ...] = ()


HF_MODEL_METADATA: dict[str, list[MetadataFile]] = {
    # No pinned Hub mirror exists, so this resolves from local staging only.
    SupMat.ProtenixV2: [
        MetadataFile(
            metadata_key="ccd_mols_path",
            repo_id=None,
            filename="components.cif.rdkit_mol.pkl",
            env="BIOIR_PROTENIX_CCD_MOLS_PATH",
        ),
    ],
    # OpenDDE shares Protenix's CCD conformer pickle; BIOIR_OPENDDE_* overrides, else falls back.
    SupMat.OpenDDE: [
        MetadataFile(
            metadata_key="ccd_mols_path",
            repo_id=None,
            filename="components.cif.rdkit_mol.pkl",
            env="BIOIR_OPENDDE_CCD_MOLS_PATH",
            fallback_envs=("BIOIR_PROTENIX_CCD_MOLS_PATH",),
        ),
    ],
    SupMat.Boltz1: [
        MetadataFile(
            metadata_key="ccd_path",
            repo_id="boltz-community/boltz-1",
            filename="ccd.pkl",
            env="BOLTZ_CCD_PATH",
            sha256=BOLTZ_CCD_SHA256,
        ),
        # Boltz-1 reuses the Boltz-2 mols.tar: the inherited
        # Boltz2ContextGenerator.__call__ path always loads per-CCD-residue
        # molecule pickles via _get_molecules(mol_names), regardless of model.
        MetadataFile(
            metadata_key="mol_dir",
            repo_id="boltz-community/boltz-2",
            filename="mols.tar",
            env="BOLTZ_MOL_DIR",
            sha256=BOLTZ_MOLS_SHA256,
            prepare=_prepare_tar_archive,
        ),
    ],
    SupMat.Boltz2: [
        MetadataFile(
            metadata_key="ccd_path",
            repo_id="boltz-community/boltz-1",
            filename="ccd.pkl",
            env="BOLTZ_CCD_PATH",
            sha256=BOLTZ_CCD_SHA256,
        ),
        MetadataFile(
            metadata_key="mol_dir",
            repo_id="boltz-community/boltz-2",
            filename="mols.tar",
            env="BOLTZ_MOL_DIR",
            sha256=BOLTZ_MOLS_SHA256,
            prepare=_prepare_tar_archive,
        ),
    ],
    ScoreSupMat.Boltz2Affinity: [
        MetadataFile(
            metadata_key="ccd_path",
            repo_id="boltz-community/boltz-1",
            filename="ccd.pkl",
            env="BOLTZ_CCD_PATH",
            sha256=BOLTZ_CCD_SHA256,
        ),
        MetadataFile(
            metadata_key="mol_dir",
            repo_id="boltz-community/boltz-2",
            filename="mols.tar",
            env="BOLTZ_MOL_DIR",
            sha256=BOLTZ_MOLS_SHA256,
            prepare=_prepare_tar_archive,
        ),
    ],
}

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def register_metadata(name: str, files: list[MetadataFile]) -> None:
    """Register the metadata files of ``name``, for a model that is not one of the shipped names.

    :func:`load_metadata` then resolves them for ``name`` like it does for a shipped model. Registering the same
    files again is a no-op.

    Raises:
        ValueError: ``name`` already holds different files.
    """
    existing = HF_MODEL_METADATA.get(name)
    if existing is not None and existing != files:
        raise ValueError(f"metadata files are already registered for {name!r}")
    HF_MODEL_METADATA[name] = list(files)


def load_metadata(
    model_name: str,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Resolve metadata from env overrides, staged files, then HuggingFace.

    Each ``MetadataFile`` entry carries its own ``prepare`` callable, so the
    logic for turning a raw download into a usable path is fully customisable
    per-file.

    Returns a dict mapping metadata keys (e.g. "ccd_path", "mol_dir") to
    local filesystem paths.
    """
    if model_name not in HF_MODEL_METADATA:
        return {}

    resolved_cache_dir = get_model_cache_dir(model_name, cache_dir)

    metadata: dict[str, Any] = {}
    for meta_file in HF_MODEL_METADATA[model_name]:
        envs = (meta_file.env, *meta_file.fallback_envs)
        env, local_path = next(
            ((env, path) for env in envs if (path := resolve_from_env(env)) is not None), (meta_file.env, None)
        )
        if local_path is not None:
            logger.info(f"Using local {meta_file.metadata_key} from env {env}: {local_path}")
            metadata[meta_file.metadata_key] = local_path
            continue

        # Fall back to an asset staged in the local cache before giving up
        # to the HuggingFace hub.
        staged = next((path for env in envs if (path := resolve_cached_metadata(env)) is not None), None)
        if staged is not None:
            logger.info(f"Using staged local {meta_file.metadata_key} for {model_name}: {staged}")
            metadata[meta_file.metadata_key] = staged
            continue

        if meta_file.repo_id is None:
            env_hint = " or ".join(envs)
            raise FileNotFoundError(f"{model_name} metadata {meta_file.filename} missing: set {env_hint}")

        logger.info(f"Downloading {meta_file.metadata_key} from {meta_file.repo_id}/{meta_file.filename}")
        downloaded = download_hf_file(
            meta_file.repo_id,
            meta_file.filename,
            resolved_cache_dir,
            local_files_only,
        )
        if meta_file.sha256 is not None:
            verify_sha256(downloaded, meta_file.sha256)
        metadata[meta_file.metadata_key] = meta_file.prepare(downloaded, resolved_cache_dir)

    return metadata
