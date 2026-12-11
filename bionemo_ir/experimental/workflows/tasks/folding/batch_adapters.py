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
"""Model-specific :class:`BatchAdapter` implementations for Boltz-2, OpenFold3, and Protenix-v2.

Each adapter extracts canonical shape and compatibility metadata from featurized rows,
zero-pads heterogeneous compatible requests onto a shared ``(B, target_tokens, target_atoms)``
batch with masks preserved, and slices raw batched model outputs back into per-item inputs
for each family's existing postprocessor.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from bionemo_ir.data.columns import RANDOM_SEED_COLUMN, SAMPLING_SEED_COLUMN, STAGE_TIMING_COLUMN
from bionemo_ir.data.features.template_transfer import TEMPLATE_TRANSFER_COLUMN
from bionemo_ir.experimental.workflows.batching.config import OfflineBatchConfig
from bionemo_ir.experimental.workflows.batching.contracts import BatchAdapter, BatchItemSpec
from bionemo_ir.experimental.workflows.batching.planner import snap_to_bucket
from bionemo_ir.experimental.workflows.batching.utils import (
    align_up as _align_up_atoms,
)
from bionemo_ir.experimental.workflows.batching.utils import (
    freeze_compat_value as _freeze_compat_value,
)
from bionemo_ir.experimental.workflows.batching.utils import (
    isolate_item_call,
    resolve_by_prefix,
    token_batch_cap,
)


def _is_model_feature_key(key: str) -> bool:
    return not key.startswith("__") and key not in (STAGE_TIMING_COLUMN, RANDOM_SEED_COLUMN, TEMPLATE_TRANSFER_COLUMN)


def _to_tensor(value: Any) -> torch.Tensor | None:
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, np.ndarray) and value.dtype != object:
        arr = np.asarray(value, order="C")
        if not arr.flags.writeable:
            arr = arr.copy()
        return torch.from_numpy(arr)
    return None


def _pad_tensor_to_shape(tensor: torch.Tensor, target_shape: tuple[int, ...]) -> torch.Tensor:
    """Right-pad ``tensor`` with zeros to ``target_shape`` (dim 0 is batch size 1)."""
    if tuple(tensor.shape) == target_shape:
        return tensor
    pads: list[int] = []
    # torch.nn.functional.pad expects pairs from last dim to first dim.
    for cur, tgt in zip(reversed(tensor.shape), reversed(target_shape), strict=True):
        diff = tgt - cur
        if diff < 0:
            raise ValueError(f"cannot pad shape {tuple(tensor.shape)} to smaller target {target_shape}")
        pads.extend([0, diff])
    return F.pad(tensor, pads, value=0)


def _slice_nested_batch_item(value: Any, batch_idx: int, batch_size: int) -> Any:
    """Recursively slice tensors whose leading axis equals ``batch_size`` down to ``[batch_idx : batch_idx + 1]``."""
    if isinstance(value, torch.Tensor):
        if value.ndim >= 1 and value.shape[0] == batch_size:
            return value[batch_idx : batch_idx + 1]
        return value
    if isinstance(value, Mapping):
        return {k: _slice_nested_batch_item(v, batch_idx, batch_size) for k, v in value.items()}
    if isinstance(value, list):
        return [_slice_nested_batch_item(v, batch_idx, batch_size) for v in value]
    if isinstance(value, tuple):
        return tuple(_slice_nested_batch_item(v, batch_idx, batch_size) for v in value)
    return value


def _collate_by_axis_rules(
    items: Sequence[BatchItemSpec],
    *,
    target_tokens: int,
    target_atoms: int,
    token_axes_by_key: Mapping[str, tuple[int, ...]],
    atom_axes_by_key: Mapping[str, tuple[int, ...]],
    target_msa: int | None = None,
    msa_row_keys: frozenset[str] = frozenset(),
    non_tensor_keys: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Pad and concatenate a list of ``B = 1`` item feature dicts into one ``B = len(items)`` batch."""
    if not items:
        raise ValueError("cannot collate an empty batch")
    if len(items) == 1:
        item = items[0]
        row = item.row
        exact_pair_shape = target_tokens <= item.num_tokens and target_atoms <= item.num_atoms
        if exact_pair_shape and (target_msa or 0) <= item.num_msa:
            return {k: v for k, v in row.items() if _is_model_feature_key(k)}
        # Apply requested bucket padding to singleton batches while leaving unpadded keys untouched.
        padded_single: dict[str, Any] = {}
        for key, value in row.items():
            if not _is_model_feature_key(key):
                continue
            if key in non_tensor_keys or (exact_pair_shape and key not in msa_row_keys):
                padded_single[key] = value
                continue
            t = _to_tensor(value)
            if t is None or t.ndim == 0 or t.shape[0] != 1:
                padded_single[key] = value
                continue
            target_dims = list(t.shape)
            if target_msa is not None and key in msa_row_keys and len(target_dims) > 1:
                target_dims[1] = max(target_dims[1], target_msa)
            for ax in token_axes_by_key.get(key, ()):
                if ax < len(target_dims):
                    target_dims[ax] = max(target_dims[ax], target_tokens)
            for ax in atom_axes_by_key.get(key, ()):
                if ax < len(target_dims):
                    target_dims[ax] = max(target_dims[ax], target_atoms)
            target_shape = tuple(target_dims)
            padded_single[key] = value if tuple(t.shape) == target_shape else _pad_tensor_to_shape(t, target_shape)
        return padded_single

    common_keys = set(items[0].row.keys())
    for item in items[1:]:
        common_keys &= set(item.row.keys())

    batched: dict[str, Any] = {}
    for key in common_keys:
        if not _is_model_feature_key(key):
            continue
        if key in non_tensor_keys:
            batched[key] = [item.row[key] for item in items]
            continue

        tensors = [_to_tensor(item.row[key]) for item in items]
        if any(t is None for t in tensors):
            batched[key] = [item.row[key] for item in items]
            continue

        typed_tensors = [t for t in tensors if t is not None]
        first = typed_tensors[0]
        if first.ndim == 0:
            batched[key] = torch.stack(typed_tensors, dim=0)
            continue

        # Ensure every tensor has leading batch dim == 1 before padding & concatenation.
        if not all(t.ndim == first.ndim and t.shape[0] == 1 for t in typed_tensors):
            batched[key] = [item.row[key] for item in items]
            continue

        target_dims = [max(int(t.shape[d]) for t in typed_tensors) for d in range(first.ndim)]
        if target_msa is not None and key in msa_row_keys and len(target_dims) > 1:
            target_dims[1] = max(target_dims[1], target_msa)
        for ax in token_axes_by_key.get(key, ()):
            if ax < len(target_dims):
                target_dims[ax] = max(target_dims[ax], target_tokens)
        for ax in atom_axes_by_key.get(key, ()):
            if ax < len(target_dims):
                target_dims[ax] = max(target_dims[ax], target_atoms)
        target_dims[0] = 1
        target_shape = tuple(target_dims)

        padded = [_pad_tensor_to_shape(t, target_shape) for t in typed_tensors]
        batched[key] = torch.cat(padded, dim=0).contiguous()
    return batched


_SHALLOW_MSA_THRESHOLD = 512


def _msa_tier(num_msa: int) -> int:
    """Separate shallow (<=512) from deep (>512) MSAs so low-MSA targets are not padded to 8k+ rows."""
    return 1 if num_msa > _SHALLOW_MSA_THRESHOLD else 0


def _run_postprocessor_isolated(
    postprocessor: Any,
    item_batch: Mapping[str, Any],
    item_out: Any,
    *,
    all_samples: bool = False,
) -> Any:
    """Run postprocessing for one item while isolating non-fatal per-item errors from siblings."""
    return isolate_item_call(
        lambda: postprocessor.samples(item_batch, item_out) if all_samples else postprocessor(item_batch, item_out)
    )


def _unbatch_standard(
    batched_input: Mapping[str, Any],
    raw_output: Any,
    items: Sequence[BatchItemSpec],
    postprocessor: Any,
    *,
    all_samples: bool,
    non_tensor_keys: frozenset[str],
) -> list[Any]:
    batch_size = len(items)
    results: list[Any] = []
    for b, item in enumerate(items):
        item_batch: dict[str, Any] = {}
        for k, v in batched_input.items():
            if k not in non_tensor_keys:
                item_batch[k] = _slice_nested_batch_item(v, b, batch_size)
        for k in non_tensor_keys:
            if k in item.row:
                item_batch[k] = item.row[k]
        item_out = _slice_nested_batch_item(raw_output, b, batch_size)
        results.append(_run_postprocessor_isolated(postprocessor, item_batch, item_out, all_samples=all_samples))
    return results


# ---------------------------------------------------------------------------
# Boltz-2 BatchAdapter
# ---------------------------------------------------------------------------

_BOLTZ2_TOKEN_AXES: dict[str, tuple[int, ...]] = {
    "affinity_token_mask": (1,),
    "asym_id": (1,),
    "atom_to_token": (2,),
    "contact_conditioning": (1, 2),
    "contact_conditioning_idx": (1, 2),
    "contact_threshold": (1, 2),
    "cyclic_period": (1,),
    "deletion_mean": (1,),
    "deletion_value": (2,),
    "disto_center": (1,),
    "disto_coords_ensemble": (2,),
    "entity_id": (1,),
    "frame_resolved_mask": (2,),
    "frames_idx": (2,),
    "has_deletion": (2,),
    "method_feature": (1,),
    "modified": (1,),
    "mol_type": (1,),
    "msa": (2,),
    "msa_mask": (2,),
    "msa_paired": (2,),
    "profile": (1,),
    "query_to_template": (2,),
    "res_type": (1,),
    "residue_index": (1,),
    "sym_id": (1,),
    "template_ca": (2,),
    "template_cb": (2,),
    "template_frame_rot": (2,),
    "template_frame_t": (2,),
    "template_mask": (2,),
    "template_mask_cb": (2,),
    "template_mask_frame": (2,),
    "template_restype": (2,),
    "token_bonds": (1, 2),
    "token_disto_mask": (1,),
    "token_index": (1,),
    "token_pad_mask": (1,),
    "token_resolved_mask": (1,),
    "token_to_rep_atom": (1,),
    "token_to_rep_atom_idx": (1,),
    "type_bonds": (1, 2),
    "visibility_ids": (2,),
}

_BOLTZ2_ATOM_AXES: dict[str, tuple[int, ...]] = {
    "atom_backbone_feat": (1,),
    "atom_backbone_feat_idx": (1,),
    "atom_pad_mask": (1,),
    "atom_resolved_mask": (1,),
    "atom_to_token": (1,),
    "atom_to_token_idx": (1,),
    "bfactor": (1,),
    "coords": (2,),
    "plddt": (1,),
    "ref_atom_name_chars": (1,),
    "ref_atom_name_chars_idx": (1,),
    "ref_charge": (1,),
    "ref_chirality": (1,),
    "ref_element": (1,),
    "ref_element_idx": (1,),
    "ref_pos": (1,),
    "ref_space_uid": (1,),
    "token_to_rep_atom": (2,),
}

_BOLTZ2_MSA_ROW_KEYS = frozenset({"msa", "msa_mask", "msa_paired", "deletion_value", "has_deletion"})
_BOLTZ2_NON_TENSOR_KEYS = frozenset({"token_resnames"})


class Boltz2BatchAdapter:
    """True ``B > 1`` batching adapter for Boltz-2 folding models."""

    model_family = "boltz-2"

    def describe_item(
        self,
        index: int,
        record_id: str,
        row: Mapping[str, Any],
        merged_runtime_args: Mapping[str, Any],
    ) -> BatchItemSpec:
        tok_mask = _to_tensor(row.get("token_pad_mask"))
        atom_mask = _to_tensor(row.get("atom_pad_mask"))
        msa = _to_tensor(row.get("msa"))
        num_tokens = int(tok_mask.shape[-1]) if tok_mask is not None else 0
        num_atoms = int(atom_mask.shape[-1]) if atom_mask is not None else 0
        num_msa = int(msa.shape[-2]) if msa is not None and msa.ndim >= 2 else 1

        has_templates_raw = row.get("has_templates", False)
        has_templates = (
            bool(torch.as_tensor(has_templates_raw).any().item()) if has_templates_raw is not None else False
        )
        num_templates = 0
        if has_templates:
            tm = _to_tensor(row.get("template_mask"))
            if tm is not None and tm.ndim >= 2:
                num_templates = int((tm.reshape(-1, tm.shape[-1]).sum(dim=-1) > 0).sum().item())
            else:
                num_templates = 1

        cyclic = _to_tensor(row.get("cyclic_period"))
        has_cyclic = bool((cyclic > 0).any().item()) if cyclic is not None else False
        has_steering = merged_runtime_args.get("steering_args") is not None
        diffusion_samples = int(merged_runtime_args.get("diffusion_samples", 1) or 1)

        # Compatibility key prevents mixing different scientific settings, seeds, or template/cyclic branches,
        # and keeps shallow-MSA targets (<=512 rows) from being padded up to 8192 rows inside deep-MSA batches.
        compat_args = {k: v for k, v in merged_runtime_args.items() if k != "max_parallel_samples"}
        row_seed = row.get(SAMPLING_SEED_COLUMN)
        msa_tier = _msa_tier(num_msa)
        compat_key = (
            self.model_family,
            has_templates,
            has_cyclic,
            has_steering,
            msa_tier,
            row_seed,
            _freeze_compat_value(compat_args),
        )
        return BatchItemSpec(
            index=index,
            record_id=record_id,
            num_tokens=num_tokens,
            num_atoms=num_atoms,
            num_msa=num_msa,
            num_templates=num_templates,
            diffusion_samples=diffusion_samples,
            compatibility_key=compat_key,
            runtime_args=dict(merged_runtime_args),
            row=row,
            # Boltz-2 steering potentials index [0]; keep steering isolated at B=1.
            allow_batching=not has_steering,
        )

    _TOKEN_BATCH_TIERS: tuple[tuple[int, int], ...] = ((512, 8),)

    def max_beneficial_batch_size(self, spec: BatchItemSpec, configured_max: int) -> int:
        return token_batch_cap(
            spec.num_tokens, configured_max, self._TOKEN_BATCH_TIERS, allow_batching=spec.allow_batching
        )

    def min_beneficial_batch_size(self, spec: BatchItemSpec) -> int:
        del spec
        return 2

    def resolve_target_atoms(
        self,
        batch: Sequence[BatchItemSpec],
        default_atoms: int,
        config: OfflineBatchConfig,
    ) -> int:
        if config.atom_bucket_step:
            return _align_up_atoms(max(item.num_atoms for item in batch), config.atom_bucket_step)
        return default_atoms

    def resolve_target_msa(
        self,
        batch: Sequence[BatchItemSpec],
        config: OfflineBatchConfig,
    ) -> int | None:
        if not config.msa_buckets:
            return None
        return snap_to_bucket(max(item.num_msa for item in batch), config.msa_buckets)

    def collate_batch(
        self,
        items: Sequence[BatchItemSpec],
        *,
        target_tokens: int,
        target_atoms: int,
        target_msa: int | None = None,
    ) -> dict[str, Any]:
        return _collate_by_axis_rules(
            items,
            target_tokens=target_tokens,
            target_atoms=target_atoms,
            token_axes_by_key=_BOLTZ2_TOKEN_AXES,
            atom_axes_by_key=_BOLTZ2_ATOM_AXES,
            non_tensor_keys=_BOLTZ2_NON_TENSOR_KEYS,
            msa_row_keys=_BOLTZ2_MSA_ROW_KEYS,
            target_msa=target_msa,
        )

    def unbatch_outputs(
        self,
        batched_input: Mapping[str, Any],
        raw_output: Any,
        items: Sequence[BatchItemSpec],
        postprocessor: Any,
        *,
        all_samples: bool = False,
    ) -> list[Any]:
        return _unbatch_standard(
            batched_input,
            raw_output,
            items,
            postprocessor,
            all_samples=all_samples,
            non_tensor_keys=_BOLTZ2_NON_TENSOR_KEYS,
        )


# ---------------------------------------------------------------------------
# OpenFold3 BatchAdapter
# ---------------------------------------------------------------------------

_OF3_TOKEN_AXES: dict[str, tuple[int, ...]] = {
    "asym_id": (1,),
    "deletion_mean": (1,),
    "deletion_value": (2,),
    "entity_id": (1,),
    "has_deletion": (2,),
    "is_atomized": (1,),
    "is_dna": (1,),
    "is_ligand": (1,),
    "is_protein": (1,),
    "is_rna": (1,),
    "msa": (2,),
    "msa_mask": (2,),
    "num_atoms_per_token": (1,),
    "profile": (1,),
    "residue_index": (1,),
    "restype": (1,),
    "start_atom_index": (1,),
    "sym_id": (1,),
    "template_backbone_frame_coords": (2,),
    "template_backbone_frame_mask": (2,),
    "template_distogram": (2, 3),
    "template_pseudo_beta_coords": (2,),
    "template_pseudo_beta_mask": (2,),
    "template_restype": (2,),
    "template_unit_vector": (2, 3),
    "token_bonds": (1, 2),
    "token_index": (1,),
    "token_mask": (1,),
}

_OF3_ATOM_AXES: dict[str, tuple[int, ...]] = {
    "atom_mask": (1,),
    "atom_to_token_index": (1,),
    "ref_atom_name_chars": (1,),
    "ref_charge": (1,),
    "ref_element": (1,),
    "ref_mask": (1,),
    "ref_pos": (1,),
    "ref_space_uid": (1,),
}

_OF3_NON_TENSOR_KEYS = frozenset({"token_mol_types", "token_resnames"})


class OpenFold3BatchAdapter:
    """True ``B > 1`` batching adapter for OpenFold3 P2 folding models."""

    model_family = "openfold3"

    def describe_item(
        self,
        index: int,
        record_id: str,
        row: Mapping[str, Any],
        merged_runtime_args: Mapping[str, Any],
    ) -> BatchItemSpec:
        tok_mask = _to_tensor(row.get("token_mask"))
        atom_mask = _to_tensor(row.get("atom_mask"))
        msa = _to_tensor(row.get("msa"))
        num_tokens = int(tok_mask.shape[-1]) if tok_mask is not None else 0
        num_atoms = int(atom_mask.shape[-1]) if atom_mask is not None else 0
        num_msa = int(msa.shape[-3]) if msa is not None and msa.ndim >= 4 else 1

        tm = _to_tensor(row.get("template_backbone_frame_mask"))
        num_templates = 0
        if tm is not None and tm.ndim >= 2:
            num_templates = int((tm.reshape(-1, tm.shape[-1]).sum(dim=-1) > 0).sum().item())

        diffusion_samples = int(merged_runtime_args.get("diffusion_samples", 1) or 1)
        row_seed = row.get(SAMPLING_SEED_COLUMN)
        compat_key = (
            self.model_family,
            num_templates > 0,
            _msa_tier(num_msa),
            row_seed,
            _freeze_compat_value(merged_runtime_args),
        )
        return BatchItemSpec(
            index=index,
            record_id=record_id,
            num_tokens=num_tokens,
            num_atoms=num_atoms,
            num_msa=num_msa,
            num_templates=num_templates,
            diffusion_samples=diffusion_samples,
            compatibility_key=compat_key,
            runtime_args=dict(merged_runtime_args),
            row=row,
            allow_batching=True,
        )

    def max_beneficial_batch_size(self, spec: BatchItemSpec, configured_max: int) -> int:
        tiers = ((256, 8), (512, 4 if spec.diffusion_samples <= 2 else 2))
        return token_batch_cap(spec.num_tokens, configured_max, tiers, allow_batching=spec.allow_batching)

    def min_beneficial_batch_size(self, spec: BatchItemSpec) -> int:
        del spec
        return 2

    def resolve_target_msa(
        self,
        batch: Sequence[BatchItemSpec],
        config: OfflineBatchConfig,
    ) -> int | None:
        del config
        return max(item.num_msa for item in batch) if len(batch) > 1 else None

    def collate_batch(
        self,
        items: Sequence[BatchItemSpec],
        *,
        target_tokens: int,
        target_atoms: int,
        target_msa: int | None = None,
    ) -> dict[str, Any]:
        # OpenFold3 broadcasts token features to atoms via sum(num_atoms_per_token), so the
        # collated atom axis must equal max(item.num_atoms) exactly (window padding happens internally).
        exact_atoms = max(item.num_atoms for item in items)
        return _collate_by_axis_rules(
            items,
            target_tokens=target_tokens,
            target_atoms=exact_atoms,
            token_axes_by_key=_OF3_TOKEN_AXES,
            atom_axes_by_key=_OF3_ATOM_AXES,
            non_tensor_keys=_OF3_NON_TENSOR_KEYS,
        )

    def unbatch_outputs(
        self,
        batched_input: Mapping[str, Any],
        raw_output: Any,
        items: Sequence[BatchItemSpec],
        postprocessor: Any,
        *,
        all_samples: bool = False,
    ) -> list[Any]:
        return _unbatch_standard(
            batched_input,
            raw_output,
            items,
            postprocessor,
            all_samples=all_samples,
            non_tensor_keys=_OF3_NON_TENSOR_KEYS,
        )


# ---------------------------------------------------------------------------
# Protenix-v2 BatchAdapter
# ---------------------------------------------------------------------------

_PROTENIX_TOKEN_AXES: dict[str, tuple[int, ...]] = {
    "asym_id": (1,),
    "deletion_mean": (1,),
    "deletion_value": (2,),
    "entity_id": (1,),
    "has_deletion": (2,),
    "has_frame": (1,),
    "msa": (2,),
    "msa_mask": (2,),
    "pair_mask": (1, 2),
    "esm_token_embedding": (1,),
    "profile": (1,),
    "relp": (1, 2),
    "residue_index": (1,),
    "restype": (1,),
    "sym_id": (1,),
    "template_aatype": (2,),
    "template_backbone_frame_mask": (2, 3),
    "template_distogram": (2, 3),
    "template_pseudo_beta_mask": (2, 3),
    "template_unit_vector": (2, 3),
    "token_bonds": (1, 2),
    "token_index": (1,),
    "token_mask": (1,),
}

_PROTENIX_ATOM_AXES: dict[str, tuple[int, ...]] = {
    "atom_mask": (1,),
    "atom_to_tokatom_idx": (1,),
    "atom_to_token_idx": (1,),
    "distogram_rep_atom_mask": (1,),
    "is_ligand": (1,),
    "ref_atom_name_chars": (1,),
    "ref_charge": (1,),
    "ref_element": (1,),
    "ref_mask": (1,),
    "ref_pos": (1,),
    "ref_space_uid": (1,),
}

_PROTENIX_NON_TENSOR_KEYS = frozenset({"chain_ids", "token_mol_types", "token_resnames"})


class ProtenixBatchAdapter:
    """True ``B > 1`` batching adapter for Protenix-v2 folding models."""

    model_family = "protenix-v2"

    def describe_item(
        self,
        index: int,
        record_id: str,
        row: Mapping[str, Any],
        merged_runtime_args: Mapping[str, Any],
    ) -> BatchItemSpec:
        tok_mask = _to_tensor(row.get("token_mask"))
        atom_mask = _to_tensor(row.get("atom_mask"))
        msa = _to_tensor(row.get("msa"))
        num_tokens = int(tok_mask.shape[-1]) if tok_mask is not None else 0
        num_atoms = int(atom_mask.shape[-1]) if atom_mask is not None else 0
        num_msa = int(msa.shape[-2]) if msa is not None and msa.ndim >= 2 else 1

        tm = _to_tensor(row.get("template_pseudo_beta_mask"))
        num_templates = 0
        if tm is not None and tm.ndim >= 3:
            num_templates = int((tm.reshape(-1, tm.shape[-2] * tm.shape[-1]).sum(dim=-1) > 0).sum().item())

        diffusion_samples = int(merged_runtime_args.get("diffusion_samples", 5) or 5)
        row_seed = row.get(SAMPLING_SEED_COLUMN)
        msa_tier = _msa_tier(num_msa)
        compat_key = (
            self.model_family,
            num_templates > 0,
            msa_tier,
            row_seed,
            _freeze_compat_value(merged_runtime_args),
        )
        return BatchItemSpec(
            index=index,
            record_id=record_id,
            num_tokens=num_tokens,
            num_atoms=num_atoms,
            num_msa=num_msa,
            num_templates=num_templates,
            diffusion_samples=diffusion_samples,
            compatibility_key=compat_key,
            runtime_args=dict(merged_runtime_args),
            row=row,
            allow_batching=True,
        )

    def max_beneficial_batch_size(self, spec: BatchItemSpec, configured_max: int) -> int:
        tiers = ((256, 8), (450, 4)) if spec.diffusion_samples <= 2 else ((256, 8),)
        return token_batch_cap(spec.num_tokens, configured_max, tiers, allow_batching=spec.allow_batching)

    def min_beneficial_batch_size(self, spec: BatchItemSpec) -> int:
        del spec
        return 2

    def resolve_target_msa(
        self,
        batch: Sequence[BatchItemSpec],
        config: OfflineBatchConfig,
    ) -> int | None:
        del config
        return max(item.num_msa for item in batch) if len(batch) > 1 else None

    def collate_batch(
        self,
        items: Sequence[BatchItemSpec],
        *,
        target_tokens: int,
        target_atoms: int,
        target_msa: int | None = None,
    ) -> dict[str, Any]:
        if not items:
            raise ValueError("cannot collate an empty batch")
        padded = len(items) > 1 or target_tokens > items[0].num_tokens or (target_msa or 0) > items[0].num_msa
        prepared = []
        for item in items:
            row = item.row
            if padded and "msa" in row and "msa_mask" not in row:
                msa = torch.as_tensor(row["msa"])
                token_mask = _to_tensor(row.get("token_mask"))
                mask = (
                    torch.ones_like(msa, dtype=torch.bool)
                    if token_mask is None
                    else token_mask.bool()[:, None].expand_as(msa)
                )
                row = {**row, "msa_mask": mask}
            if (len(items) > 1 or target_atoms > item.num_atoms) and "ref_space_uid" in row and "pad_info" in row:
                # Window metadata describes a particular atom grid. Rebuild it from the batched references.
                row = {k: v for k, v in row.items() if k not in ("pad_info", "d_lm", "v_lm")}
            prepared.append(item if row is item.row else replace(item, row=row))
        return _collate_by_axis_rules(
            prepared,
            target_tokens=target_tokens,
            target_atoms=target_atoms,
            target_msa=target_msa,
            msa_row_keys=frozenset({"msa", "msa_mask", "has_deletion", "deletion_value"}),
            token_axes_by_key=_PROTENIX_TOKEN_AXES,
            atom_axes_by_key=_PROTENIX_ATOM_AXES,
            non_tensor_keys=_PROTENIX_NON_TENSOR_KEYS,
        )

    def unbatch_outputs(
        self,
        batched_input: Mapping[str, Any],
        raw_output: Any,
        items: Sequence[BatchItemSpec],
        postprocessor: Any,
        *,
        all_samples: bool = False,
    ) -> list[Any]:
        if not isinstance(raw_output, Mapping):
            return _unbatch_standard(
                batched_input,
                raw_output,
                items,
                postprocessor,
                all_samples=all_samples,
                non_tensor_keys=_PROTENIX_NON_TENSOR_KEYS,
            )
        if "batch_outputs" in raw_output:
            outputs = raw_output["batch_outputs"]
        elif len(items) == 1:
            outputs = [raw_output]
        else:
            outputs = [_slice_nested_batch_item(raw_output, b, len(items)) for b in range(len(items))]
        results = []
        for b, (item, output) in enumerate(zip(items, outputs, strict=True)):
            # Raw tensor returns (e.g. a confidence-only forward) retain the planned axes.
            output = dict(output)
            for key in ("coordinate", "plddt_logits", "resolved_logits"):
                if key in output:
                    output[key] = output[key][..., : item.num_atoms, :]
            for key in ("s", "s_inputs"):
                if key in output:
                    output[key] = output[key][..., : item.num_tokens, :]
            for key in ("z", "distogram_logits", "pae_logits", "pde_logits"):
                if key in output:
                    output[key] = output[key][..., : item.num_tokens, : item.num_tokens, :]
            if "contact_probs" in output:
                output["contact_probs"] = output["contact_probs"][..., : item.num_tokens, : item.num_tokens]
            item_batch = {key: item.row[key] for key in _PROTENIX_NON_TENSOR_KEYS if key in item.row}
            for key, value in batched_input.items():
                if key in _PROTENIX_NON_TENSOR_KEYS:
                    continue
                value = _slice_nested_batch_item(value, b, len(items))
                if isinstance(value, torch.Tensor):
                    if key in ("msa", "msa_mask", "has_deletion", "deletion_value"):
                        value = value[:, : item.num_msa]
                    for axis in _PROTENIX_TOKEN_AXES.get(key, ()):
                        value = value.narrow(axis, 0, item.num_tokens)
                    for axis in _PROTENIX_ATOM_AXES.get(key, ()):
                        value = value.narrow(axis, 0, item.num_atoms)
                item_batch[key] = value
            results.append(_run_postprocessor_isolated(postprocessor, item_batch, output, all_samples=all_samples))
        return results


# ---------------------------------------------------------------------------
# OpenFold2 / AlphaFold2 BatchAdapter
# ---------------------------------------------------------------------------

# Residue-dim axes for unbatched legacy-stacked OpenFold2 tensors (trailing dim is recycle count R).
_OF2_STACKED_RES_AXES: dict[str, tuple[int, ...]] = {
    "aatype": (0,),
    "all_atom_mask": (0,),
    "all_atom_positions": (0,),
    "asym_id": (0,),
    "atom14_alt_gt_exists": (0,),
    "atom14_alt_gt_positions": (0,),
    "atom14_atom_exists": (0,),
    "atom14_atom_is_ambiguous": (0,),
    "atom14_gt_exists": (0,),
    "atom14_gt_positions": (0,),
    "atom37_atom_exists": (0,),
    "backbone_rigid_mask": (0,),
    "backbone_rigid_tensor": (0,),
    "bert_mask": (1,),
    "between_segment_residues": (0,),
    "chi_angles_sin_cos": (0,),
    "chi_mask": (0,),
    "entity_id": (0,),
    "extra_deletion_matrix": (1,),
    "extra_deletion_value": (1,),
    "extra_has_deletion": (1,),
    "extra_msa": (1,),
    "extra_msa_mask": (1,),
    "msa_feat": (1,),
    "msa_mask": (1,),
    "pseudo_beta": (0,),
    "pseudo_beta_mask": (0,),
    "residue_index": (0,),
    "residx_atom14_to_atom37": (0,),
    "residx_atom37_to_atom14": (0,),
    "rigidgroups_alt_gt_frames": (0,),
    "rigidgroups_group_exists": (0,),
    "rigidgroups_group_is_ambiguous": (0,),
    "rigidgroups_gt_exists": (0,),
    "rigidgroups_gt_frames": (0,),
    "seq_mask": (0,),
    "sym_id": (0,),
    "target_feat": (0,),
    "template_aatype": (1,),
    "template_all_atom_mask": (1,),
    "template_all_atom_positions": (1,),
    "template_alt_torsion_angles_sin_cos": (1,),
    "template_pseudo_beta": (1,),
    "template_pseudo_beta_mask": (1,),
    "template_torsion_angles_mask": (1,),
    "template_torsion_angles_sin_cos": (1,),
    "true_msa": (1,),
}

_OF2_RES_OUTPUT_AXES: dict[str, tuple[int, ...]] = {
    "final_atom_positions": (0,),
    "final_atom_mask": (0,),
    "final_affine_tensor": (0,),
    "plddt": (0,),
    "predicted_aligned_error": (0, 1),
    "single": (0,),
    "pair": (0, 1),
    "msa": (1,),
    "asym_id": (0,),
}


class OpenFold2BatchAdapter:
    """True ``B > 1`` batching adapter for OpenFold2 / AlphaFold2 monomer and multimer models.

    Supports both compact lazy GPU-recycle rows (``of2_num_recycles``) and legacy pre-stacked
    rows. Empirical GB300 scaling shows 1.3-2.5x throughput gains over ``B = 1`` on short and
    medium targets (``N <= 384``), while ``N > 384`` saturates GPU compute at ``B = 1``.
    """

    model_family = "openfold2"

    def describe_item(
        self,
        index: int,
        record_id: str,
        row: Mapping[str, Any],
        merged_runtime_args: Mapping[str, Any],
    ) -> BatchItemSpec:
        is_lazy = "of2_num_recycles" in row
        if is_lazy:
            aatype = _to_tensor(row.get("aatype"))
            msa = _to_tensor(row.get("msa"))
            num_tokens = int(aatype.shape[-1]) if aatype is not None else 0
            num_msa = int(msa.shape[0]) if msa is not None and msa.ndim >= 2 else 1
            num_recycles = int(torch.as_tensor(row["of2_num_recycles"]).item())
        else:
            seq_mask = _to_tensor(row.get("seq_mask"))
            msa_mask = _to_tensor(row.get("msa_mask"))
            num_tokens = int(seq_mask.shape[-2]) if seq_mask is not None and seq_mask.ndim >= 2 else 0
            num_msa = int(msa_mask.shape[-3]) if msa_mask is not None and msa_mask.ndim >= 3 else 1
            num_recycles = int(seq_mask.shape[-1]) if seq_mask is not None and seq_mask.ndim >= 2 else 4

        is_multimer = "asym_id" in row
        tp_raw = row.get("is_template_present")
        has_templates = bool(torch.as_tensor(tp_raw).any().item()) if tp_raw is not None else False
        num_templates = 0
        if has_templates:
            tm = _to_tensor(row.get("template_mask"))
            if tm is not None and tm.numel() > 0:
                num_templates = int((tm.reshape(-1) > 0).sum().item())
            else:
                num_templates = 1

        row_seed = row.get(SAMPLING_SEED_COLUMN)
        compat_key = (
            self.model_family,
            is_multimer,
            is_lazy,
            has_templates,
            num_recycles,
            _msa_tier(num_msa),
            row_seed,
            _freeze_compat_value(merged_runtime_args),
        )
        return BatchItemSpec(
            index=index,
            record_id=record_id,
            num_tokens=num_tokens,
            num_atoms=num_tokens * 37,
            num_msa=num_msa,
            num_templates=num_templates,
            diffusion_samples=1,
            compatibility_key=compat_key,
            runtime_args=dict(merged_runtime_args),
            row=row,
            allow_batching=True,
        )

    def max_beneficial_batch_size(self, spec: BatchItemSpec, configured_max: int) -> int:
        tiers = ((256, 8), (384, 4 if spec.num_msa <= _SHALLOW_MSA_THRESHOLD else 2))
        return token_batch_cap(spec.num_tokens, configured_max, tiers, allow_batching=spec.allow_batching)

    def min_beneficial_batch_size(self, spec: BatchItemSpec) -> int:
        del spec
        return 2

    def collate_batch(
        self,
        items: Sequence[BatchItemSpec],
        *,
        target_tokens: int,
        target_atoms: int,
        target_msa: int | None = None,
    ) -> dict[str, Any]:
        del target_atoms
        if not items:
            raise ValueError("cannot collate an empty batch")
        if len(items) == 1 and target_tokens <= items[0].num_tokens:
            return {k: v for k, v in items[0].row.items() if _is_model_feature_key(k)}

        # Compact lazy GPU-recycle path: transfer tiny per-item dicts and materialize+stack on GPU.
        if "of2_num_recycles" in items[0].row:
            item_dicts = [{k: v for k, v in item.row.items() if _is_model_feature_key(k)} for item in items]
            return {"of2_batched_items": item_dicts, "of2_target_tokens": int(target_tokens)}

        # Legacy stacked path: pad unbatched [..., R] tensors to target_tokens and stack along dim 0.
        common_keys = set(items[0].row.keys())
        for item in items[1:]:
            common_keys &= set(item.row.keys())

        batched: dict[str, Any] = {}
        for key in common_keys:
            if not _is_model_feature_key(key):
                continue
            tensors = [_to_tensor(item.row[key]) for item in items]
            if any(t is None for t in tensors):
                batched[key] = [item.row[key] for item in items]
                continue
            typed = [t for t in tensors if t is not None]
            first = typed[0]
            if first.ndim == 0:
                batched[key] = torch.stack(typed, dim=0)
                continue
            target_dims = [max(int(t.shape[d]) for t in typed) for d in range(first.ndim)]
            for ax in _OF2_STACKED_RES_AXES.get(key, ()):
                if ax < len(target_dims):
                    target_dims[ax] = max(target_dims[ax], target_tokens)
            target_shape = tuple(target_dims)
            padded = [_pad_tensor_to_shape(t, target_shape) for t in typed]
            batched[key] = torch.stack(padded, dim=0).contiguous()
        return batched

    def unbatch_outputs(
        self,
        batched_input: Mapping[str, Any],
        raw_output: Any,
        items: Sequence[BatchItemSpec],
        postprocessor: Any,
        *,
        all_samples: bool = False,
    ) -> list[Any]:
        del batched_input, all_samples
        batch_size = len(items)
        results: list[Any] = []
        for b, item in enumerate(items):
            n_true = item.num_tokens
            item_batch = {k: v for k, v in item.row.items() if _is_model_feature_key(k)}
            item_out: dict[str, Any] = {}
            for k, v in raw_output.items():
                if not isinstance(v, torch.Tensor):
                    item_out[k] = v
                    continue
                if v.ndim >= 1 and v.shape[0] == batch_size and k != "num_recycles":
                    sliced = v[b]
                else:
                    sliced = v
                # Trim residue-axis padding so each item's FoldingOutput matches its exact length.
                for ax in _OF2_RES_OUTPUT_AXES.get(k, ()):
                    if ax < sliced.ndim and sliced.shape[ax] > n_true:
                        sliced = sliced.narrow(ax, 0, n_true)
                item_out[k] = sliced
            results.append(_run_postprocessor_isolated(postprocessor, item_batch, item_out))
        return results


_FOLDING_BATCH_ADAPTERS: dict[str, BatchAdapter] = {
    "boltz-2": Boltz2BatchAdapter(),
    "openfold2": OpenFold2BatchAdapter(),
    "openfold3": OpenFold3BatchAdapter(),
    "protenix-v2": ProtenixBatchAdapter(),
}


_FOLDING_ADAPTER_PREFIXES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("boltz-2",), "boltz-2"),
    (("openfold2", "alphafold2"), "openfold2"),
    (("openfold3",), "openfold3"),
    (("protenix",), "protenix-v2"),
)


def get_folding_batch_adapter(model_name: str) -> BatchAdapter | None:
    """Return the registered :class:`BatchAdapter` for ``model_name``, or ``None`` for ``B = 1`` fallback."""
    return resolve_by_prefix(model_name, _FOLDING_BATCH_ADAPTERS, _FOLDING_ADAPTER_PREFIXES)


__all__ = [
    "Boltz2BatchAdapter",
    "OpenFold2BatchAdapter",
    "OpenFold3BatchAdapter",
    "ProtenixBatchAdapter",
    "get_folding_batch_adapter",
]
