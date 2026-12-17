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
"""Model-specific :class:`BatchAdapter` implementations for generative design models."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from bionemo_ir.data.columns import RANDOM_SEED_COLUMN, SAMPLING_SEED_COLUMN
from bionemo_ir.data.schemas.design import AnnotatedStructure
from bionemo_ir.experimental.workflows.batching.config import OfflineBatchConfig
from bionemo_ir.experimental.workflows.batching.contracts import BatchAdapter, BatchItemSpec
from bionemo_ir.experimental.workflows.batching.utils import (
    align_up,
    freeze_compat_value,
    isolate_item_call,
    resolve_by_prefix,
    shared_cpu_pool,
    token_batch_cap,
)
from bionemo_ir.registry import GenerativeRegistry

_logger = logging.getLogger(__name__)

#: Payload key carrying lightweight GPU-decoded tensors for deferred CPU restore in DesignWriterStage.
DEFERRED_RESTORE_KEY = "_deferred_restore"

_PAIR_FEATURE_KEYS: frozenset[str] = frozenset(
    {
        "bond_mask",
        "bond_order",
        "canonical_polymer_ordering",
        "is_aromatic",
        "na_ss_pair",
        "na_ss_pair_mask",
        "token_bond_path_length",
    }
)
_GLOBAL_FEATURE_KEYS: frozenset[str] = frozenset({"centroid_of_atoms_without_coordinate_conditioning"})
_PAD_VALUE_BY_KEY: dict[str, Any] = {
    "condition_coordinate_1_atom": float("nan"),
    "condition_InternalCoordinate_1_atom": float("nan"),
    "condition_ChainCentroid_1_chain": float("nan"),
    "condition_ChainCentroid_1_atom": float("nan"),
    "condition_CoordinateGroup_1_atom": -1,
    "condition_cath-label_1_residue": -1,
    "condition_index-group_1_token": -1,
    "insertion_source_idx": -1,
    "chiral_slot_owner": -1,
    "condition_index_1_residue": True,
}
_SEQUENCE_PROB_PREFIX = "condition_sequence-probability-"
_RFPROTEINA_TOKEN_BATCH_TIERS: tuple[tuple[int, int], ...] = ((384, 16), (512, 8))
_RFPROTEINA_TOKEN_ALIGN = 16


def _pad_fill_value(key: str, dtype: torch.dtype) -> Any:
    if key in _PAD_VALUE_BY_KEY:
        val = _PAD_VALUE_BY_KEY[key]
        return val if not (isinstance(val, float) and not dtype.is_floating_point) else 0
    if key.startswith(_SEQUENCE_PROB_PREFIX) and dtype.is_floating_point:
        return float("nan")
    return False if dtype == torch.bool else 0


def _pad_feature_tensor(tensor: torch.Tensor, key: str, target_tokens: int) -> torch.Tensor:
    if key in _GLOBAL_FEATURE_KEYS or tensor.ndim < 2:
        return tensor
    if key in _PAIR_FEATURE_KEYS and tensor.ndim >= 3:
        cur_n, cur_m = int(tensor.shape[1]), int(tensor.shape[2])
        if cur_n == target_tokens and cur_m == target_tokens:
            return tensor
        out = torch.full(
            (tensor.shape[0], target_tokens, target_tokens, *tensor.shape[3:]),
            _pad_fill_value(key, tensor.dtype),
            dtype=tensor.dtype,
            device=tensor.device,
        )
        out[:, :cur_n, :cur_m] = tensor
        return out
    cur_n = int(tensor.shape[1])
    if cur_n == target_tokens:
        return tensor
    out = torch.full(
        (tensor.shape[0], target_tokens, *tensor.shape[2:]),
        _pad_fill_value(key, tensor.dtype),
        dtype=tensor.dtype,
        device=tensor.device,
    )
    out[:, :cur_n] = tensor
    return out


def _resolve_postprocessor(model_family: str) -> Any:
    """Build a model's default postprocessor through the generative registry."""
    factory = GenerativeRegistry.get_factory(model_family)
    return factory.build_postprocessor()


def materialize_deferred_restore(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Run deferred ``restore_structure`` on CPU and return a canonical design payload."""
    deferred = payload.get(DEFERRED_RESTORE_KEY)
    if deferred is None:
        return dict(payload)
    restore_fn = deferred.get("restore_fn")
    if restore_fn is None:
        model_family = str(deferred.get("model_family") or "rfproteina")
        restore_fn = _resolve_postprocessor(model_family).restore_row
    restored = restore_fn(
        deferred["row_atoms"],
        deferred["features"],
        deferred["structure"],
        deferred["padding"],
        **deferred.get("restore_kwargs", {}),
    )
    return {**{k: v for k, v in payload.items() if k != DEFERRED_RESTORE_KEY}, **restored}


class RFProteinaBatchAdapter:
    """True ``B > 1`` batching adapter for :class:`RFProteina` generative design models."""

    model_family = "rfproteina"

    def describe_item(
        self,
        index: int,
        record_id: str,
        row: Mapping[str, Any],
        merged_runtime_args: Mapping[str, Any],
    ) -> BatchItemSpec:
        features = row.get("features")
        if not isinstance(features, Mapping) or "padding_mask" not in features:
            return BatchItemSpec(
                index=index,
                record_id=record_id,
                num_tokens=0,
                num_atoms=0,
                num_msa=1,
                num_templates=0,
                diffusion_samples=1,
                compatibility_key=(self.model_family, "unfeaturized", index),
                runtime_args=dict(merged_runtime_args),
                row=row,
                allow_batching=False,
            )
        num_tokens = int(features["padding_mask"].shape[-1])
        compat_key = (
            self.model_family,
            bool(merged_runtime_args.get("inverse_folding", False)),
            freeze_compat_value(merged_runtime_args),
        )
        return BatchItemSpec(
            index=index,
            record_id=record_id,
            num_tokens=num_tokens,
            num_atoms=num_tokens * 14,
            num_msa=1,
            num_templates=0,
            diffusion_samples=1,
            compatibility_key=compat_key,
            runtime_args=dict(merged_runtime_args),
            row=row,
            allow_batching=True,
        )

    def max_beneficial_batch_size(self, spec: BatchItemSpec, configured_max: int) -> int:
        return token_batch_cap(
            spec.num_tokens,
            configured_max,
            _RFPROTEINA_TOKEN_BATCH_TIERS,
            allow_batching=spec.allow_batching,
            default=4,
        )

    def min_beneficial_batch_size(self, spec: BatchItemSpec) -> int:
        del spec
        return 2

    def resolve_target_tokens(
        self,
        batch: Sequence[BatchItemSpec],
        default_tokens: int,
        config: OfflineBatchConfig,
    ) -> int:
        del default_tokens, config
        max_len = max(item.num_tokens for item in batch)
        if all(item.num_tokens == max_len for item in batch):
            return max_len
        return align_up(max_len, _RFPROTEINA_TOKEN_ALIGN)

    def collate_batch(
        self,
        items: Sequence[BatchItemSpec],
        *,
        target_tokens: int,
        target_atoms: int,
        target_msa: int | None = None,
    ) -> dict[str, Any]:
        del target_atoms, target_msa
        if not items:
            raise ValueError("cannot collate an empty design batch")

        feature_dicts = [item.row["features"] for item in items]
        common_keys = set(feature_dicts[0].keys())
        for fmap in feature_dicts[1:]:
            common_keys &= set(fmap.keys())

        all_exact = all(item.num_tokens == target_tokens for item in items)
        batched_features: dict[str, torch.Tensor] = {}
        for key in common_keys:
            tensors = [fmap[key] for fmap in feature_dicts]
            if not all(torch.is_tensor(t) for t in tensors):
                continue
            if all_exact:
                batched_features[key] = torch.cat(tensors, dim=0)
            else:
                batched_features[key] = torch.cat([_pad_feature_tensor(t, key, target_tokens) for t in tensors], dim=0)

        return {
            "features": batched_features,
            "_structures": [item.row.get("structure") for item in items],
            "_raw_features": feature_dicts,
            "_num_tokens": [item.num_tokens for item in items],
            "_seeds": [
                item.row.get(SAMPLING_SEED_COLUMN)
                if item.row.get(SAMPLING_SEED_COLUMN) is not None
                else item.row.get(RANDOM_SEED_COLUMN)
                for item in items
            ],
            "_example_ids": [str(item.row.get("example_id") or item.record_id) for item in items],
        }

    def decode_and_unbatch(
        self,
        model: Any,
        batched_input: Mapping[str, Any],
        final_state: Mapping[str, torch.Tensor],
        extras: Mapping[str, Any],
        items: Sequence[BatchItemSpec],
        postprocessor: Any,
        *,
        defer_restore: bool = False,
    ) -> list[Any]:
        """Run batched AE decode + atom decoding and slice into per-item (or deferred) payloads."""
        features = batched_input["features"]
        active_postprocessor = (
            postprocessor
            if postprocessor is not None and hasattr(postprocessor, "decode_atoms")
            else _resolve_postprocessor(self.model_family)
        )
        decoded_atoms = active_postprocessor.decode_atoms(model, features, final_state, extras)
        return self.unbatch_outputs(
            batched_input,
            {"decoded_atoms": decoded_atoms, "insertion_logits": extras.get("insertion_logits")},
            items,
            active_postprocessor,
            defer_restore=defer_restore,
        )

    def unbatch_outputs(
        self,
        batched_input: Mapping[str, Any],
        raw_output: Any,
        items: Sequence[BatchItemSpec],
        postprocessor: Any,
        *,
        all_samples: bool = False,
        defer_restore: bool = False,
    ) -> list[Any]:
        del all_samples
        decoded_atoms: Mapping[str, torch.Tensor] = raw_output["decoded_atoms"]
        structures: list[Any] = batched_input["_structures"]
        raw_features: list[Mapping[str, torch.Tensor]] = batched_input["_raw_features"]
        num_tokens_list: list[int] = batched_input["_num_tokens"]
        restore_fn = getattr(postprocessor, "restore_row", None)
        logits = raw_output.get("insertion_logits")
        if logits is not None:
            tokens = decoded_atoms["padding_mask"].shape[1]
            expected = (len(num_tokens_list), tokens, tokens)
            if len(num_tokens_list) == 1 and logits.shape == (tokens, tokens):
                logits = logits.unsqueeze(0)
            if logits.shape != expected:
                _logger.warning("Ignoring insertion logits with shape %s, expected %s", tuple(logits.shape), expected)
                logits = None

        def restore_kwargs(index: int) -> dict[str, Any]:
            center = items[index].row.get("coordinate_center")
            kwargs = {"coordinate_center": center} if center is not None else {}
            if logits is None:
                return kwargs
            n = num_tokens_list[index]
            row = logits[index, :n, :n]
            if defer_restore:
                # A deferred row must not keep the entire padded batch alive.
                row = row.detach().to(device="cpu", copy=True)
            return {**kwargs, "insertion_logits": row}

        entries: list[tuple[dict[str, torch.Tensor], Mapping[str, torch.Tensor], AnnotatedStructure, torch.Tensor]] = []
        for idx, n_tok in enumerate(num_tokens_list):
            row_atoms = {
                key: (
                    value[idx : idx + 1, :n_tok]
                    if value.ndim >= 2 and value.shape[1] >= n_tok
                    else value[idx : idx + 1]
                )
                for key, value in decoded_atoms.items()
            }
            padding = row_atoms["padding_mask"][0].detach().cpu().bool()
            entries.append((row_atoms, raw_features[idx], structures[idx], padding))

        if defer_restore:
            return [
                {
                    DEFERRED_RESTORE_KEY: {
                        "row_atoms": {
                            key: (tensor.detach().cpu().clone() if torch.is_tensor(tensor) else tensor)
                            for key, tensor in row_atoms.items()
                        },
                        "features": feats,
                        "structure": struct,
                        "padding": padding.clone(),
                        "restore_kwargs": restore_kwargs(idx),
                        "model_family": self.model_family,
                        **({"restore_fn": restore_fn} if restore_fn is not None else {}),
                    },
                    "input_structure": struct,
                }
                for idx, (row_atoms, feats, struct, padding) in enumerate(entries)
            ]

        if restore_fn is None:
            restore_fn = _resolve_postprocessor(self.model_family).restore_row

        def _restore_one(idx: int) -> Any:
            return isolate_item_call(lambda: restore_fn(*entries[idx], **restore_kwargs(idx)))

        if len(entries) >= 4:
            return list(shared_cpu_pool().map(_restore_one, range(len(entries))))
        return [_restore_one(idx) for idx in range(len(entries))]


_DESIGN_BATCH_ADAPTERS: dict[str, BatchAdapter] = {
    "rfproteina": RFProteinaBatchAdapter(),
}
_DESIGN_ADAPTER_PREFIXES: tuple[tuple[tuple[str, ...], str], ...] = ((("rfproteina", "rfd4"), "rfproteina"),)


def get_design_batch_adapter(model_name: str | None) -> BatchAdapter | None:
    """Return the registered design :class:`BatchAdapter` for ``model_name``, or ``None``."""
    return resolve_by_prefix(model_name, _DESIGN_BATCH_ADAPTERS, _DESIGN_ADAPTER_PREFIXES)


__all__ = [
    "DEFERRED_RESTORE_KEY",
    "RFProteinaBatchAdapter",
    "get_design_batch_adapter",
    "materialize_deferred_restore",
]
