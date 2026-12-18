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
"""OpenDDE checkpoint -> BioIR weight conversion.

OpenDDE keeps protenix-v2's module names for every module it shares with it, so
those convert with :mod:`bionemo_ir.models.protenix.convert`.
"""

from __future__ import annotations

import pickle
from collections.abc import Mapping
from typing import Literal

import torch

from bionemo_ir.hubs.local import should_use_checkpoint_mmap

CHECKPOINT_FORMAT_VERSION = 2
_CHECKPOINT_WEIGHT_SETS = frozenset({"ema", "raw"})


def load_opendde_state_dict(path: str, *, weights: Literal["ema", "raw"] = "ema") -> dict[str, torch.Tensor]:
    """Load an OpenDDE checkpoint state dict with any leading ``module.`` prefix stripped.

    Supports all three upstream checkpoint containers (``opendde/utils/checkpoint.py``):
    1. Bare state dict ``{key: tensor}``.
    2. Unversioned release checkpoint ``{"model": {...}}`` (``opendde_v2.pt``, ``opendde_v2_co.pt``).
    3. Versioned finetuning checkpoint (``format_version == 2``), selecting ``ema_model`` for
       ``weights="ema"`` and ``model`` for ``weights="raw"``.

    Args:
        path: Filesystem path to the ``.pt`` OpenDDE checkpoint.
        weights: Weight set to extract from ``format_version == 2`` checkpoints: ``"ema"`` selects
            ``ema_model`` and ``"raw"`` selects ``model``.

    Returns:
        Normalized ``{parameter_name: tensor}`` state dict with any leading ``module.`` prefix
        removed.
    """
    if weights not in _CHECKPOINT_WEIGHT_SETS:
        allowed = ", ".join(sorted(_CHECKPOINT_WEIGHT_SETS))
        raise ValueError(f"OpenDDE checkpoint weights must be one of: {allowed}; got {weights!r}")
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=should_use_checkpoint_mmap(path))
    except (RuntimeError, ValueError, pickle.UnpicklingError) as exc:
        raise RuntimeError("Failed to load the OpenDDE checkpoint safely (unsafe or incompatible pickle).") from exc
    if not isinstance(checkpoint, Mapping):
        raise ValueError(
            f"Expected a mapping state dict in OpenDDE checkpoint {path!r}, got {type(checkpoint).__name__}"
        )
    format_version = checkpoint.get("format_version")
    if format_version is not None:
        if format_version != CHECKPOINT_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported OpenDDE checkpoint format_version: expected {CHECKPOINT_FORMAT_VERSION}, "
                f"got {format_version!r}"
            )
        state_key = "ema_model" if weights == "ema" else "model"
        state_dict = checkpoint.get(state_key)
        if not isinstance(state_dict, Mapping):
            raise ValueError(
                f"OpenDDE checkpoint {path!r} does not contain the requested {weights!r} weight set ({state_key!r})"
            )
    elif "model" in checkpoint:
        state_dict = checkpoint["model"]
        if not isinstance(state_dict, Mapping):
            raise ValueError(
                f"Expected a mapping under 'model' in OpenDDE checkpoint {path!r}, got {type(state_dict).__name__}"
            )
    else:
        state_dict = checkpoint
    normalized: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        clean_key = key.removeprefix("module.")
        if clean_key in normalized:
            raise ValueError(f"Duplicate OpenDDE checkpoint key {clean_key!r} after stripping 'module.' prefix")
        normalized[clean_key] = value
    return normalized


def _take(weights: dict[str, torch.Tensor], used: set[str], key: str) -> torch.Tensor:
    if key in used:
        raise ValueError(f"OpenDDE weight {key!r} converted twice")
    used.add(key)
    return weights[key]


def _check_all_used(weights: dict[str, torch.Tensor], used: set[str], what: str) -> None:
    unused = sorted(set(weights) - used)
    if unused:
        raise ValueError(f"{what}: OpenDDE weights not converted: {unused}")


def convert_structural_token_expander_torch(
    weights: dict[str, torch.Tensor], prefix: str = "structural_token_expander", dtype: torch.dtype = torch.bfloat16
) -> dict[str, torch.Tensor]:
    """Convert ``StructuralTokenExpander`` (``pair_projection_mode="full"``) weights to BioIR.

    Every weight under ``prefix`` is used once: the 49 ``pair_block_proj.{k}`` linears stack in ``k`` order.
    The single MLP and the pair projections take ``dtype``; embeddings and bias scalars stay fp32.

    Args:
        weights: Source OpenDDE checkpoint state dict mapping parameter names to tensors.
        prefix: Key prefix scoping the structural token expander parameters (stripped with a
            trailing ``"."`` when non-empty; use ``""`` for already-stripped keys).
        dtype: Destination dtype for the single split MLP and stacked pair block projection
            weights (embeddings and attention-bias scalars remain ``torch.float32``).

    Returns:
        Converted state dict ready for ``OpenDDEStructuralTokenExpander.load_state_dict(..., strict=True)``.
    """
    from bionemo_ir._torch.modules.opendde.structural_tokens import N_ROLES

    head = f"{prefix}." if prefix else ""
    own = {key[len(head) :]: value for key, value in weights.items() if key.startswith(head)}
    used: set[str] = set()
    out = {
        "single_split_mlp.0.weight": _take(own, used, "single_split_mlp.0.weight").to(dtype),
        "single_split_mlp.0.bias": _take(own, used, "single_split_mlp.0.bias").to(dtype),
        "single_split_mlp.1.weight": _take(own, used, "single_split_mlp.1.weight").to(dtype),
        "single_split_mlp.3.weight": _take(own, used, "single_split_mlp.3.weight").to(dtype),
        "pair_block_proj": torch.stack(
            [_take(own, used, f"pair_block_proj.{k}.weight") for k in range(N_ROLES * N_ROLES)]
        ).to(dtype),
    }
    for name in (
        "single_input_role_embedding",
        "single_role_embedding",
        "same_parent_embedding",
        "same_residue_twin_embedding",
        "prev_bb_chain_embedding",
        "next_bb_chain_embedding",
        "role_pair_type_embedding",
    ):
        out[f"{name}.weight"] = _take(own, used, f"{name}.weight").float()
    for name in (
        "attn_bias_same_parent",
        "attn_bias_same_residue_twin",
        "attn_bias_prev_bb_chain",
        "attn_bias_next_bb_chain",
        "attn_bias_role_pair_type",
    ):
        out[name] = _take(own, used, name).float()
    _check_all_used(own, used, prefix or "structural_token_expander")
    return out
