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
"""Pre-prep length estimation and VRAM-budgeted compatible batch planning."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from bionemo_ir._torch.memory.budget import MemoryEstimator, RequestMemoryFeatures, VRAMBudget
from bionemo_ir._torch.utils.auto_chunk import CHUNK_TIER_LADDER, select_chunk_overrides
from bionemo_ir.experimental.workflows.batching.config import OfflineBatchConfig
from bionemo_ir.experimental.workflows.batching.contracts import BatchAdapter, BatchItemSpec, BatchPlan
from bionemo_ir.experimental.workflows.batching.utils import align_up as _align_up


def estimate_request_length(request: Any) -> int:
    """Estimate sequence length directly from an unparsed request for pre-prep clustering.

    Works on :class:`~bionemo_ir.data.schemas.InputRequest` objects and plain dicts without
    reading MSA or template files, so large campaigns can cluster similar lengths before CPU
    featurization allocates feature tensors.
    """
    polymers = getattr(request, "polymers", None)
    if polymers is None and isinstance(request, Mapping):
        polymers = request.get("polymers")
    is_polymer_seq = isinstance(polymers, Sequence) and not isinstance(polymers, str | bytes | bytearray)
    if polymers is None or (is_polymer_seq and not polymers):
        design_len = getattr(request, "length", None)
        if design_len is None and isinstance(request, Mapping):
            design_len = request.get("length")
        if isinstance(design_len, int) and not isinstance(design_len, bool) and design_len > 0:
            return design_len
        return 0
    if not is_polymer_seq:
        return 0
    total = 0
    for polymer in polymers:
        if isinstance(polymer, Mapping):
            seq = polymer.get("sequence")
            chain_id = polymer.get("chain_id")
            ptype = polymer.get("polymer_type", "protein")
        elif any(hasattr(polymer, attr) for attr in ("sequence", "chain_id", "polymer_type")):
            seq = getattr(polymer, "sequence", None)
            chain_id = getattr(polymer, "chain_id", None)
            ptype = getattr(polymer, "polymer_type", "protein")
        else:
            return 0
        copies = len(chain_id) if isinstance(chain_id, list | tuple) else 1
        if str(ptype).lower() in ("protein", "rna", "dna") and isinstance(seq, str):
            total += len(seq) * max(copies, 1)
        else:
            # Small-molecule ligands contribute roughly 10-30 heavy-atom tokens.
            total += 16 * max(copies, 1)
    return total


def quadratic_padding_overhead(item_lengths: Sequence[int], padded_length: int) -> float:
    """Compute quadratic ``N^2`` padding waste fraction ``1 - sum(n_i^2) / (B * N_pad^2)``."""
    if not item_lengths or padded_length <= 0:
        return 0.0
    total_padded = len(item_lengths) * (padded_length**2)
    useful = sum(min(n, padded_length) ** 2 for n in item_lengths)
    return max(0.0, 1.0 - useful / total_padded)


def snap_to_bucket(length: int, buckets: tuple[int, ...]) -> int:
    """Return the smallest configured bucket >= ``length``, or ``length`` when above all buckets."""
    for b in buckets:
        if length <= b:
            return b
    return length


class BatchPlanner:
    """Group compatible requests into VRAM-admitted, padding-bounded execution batches.

    Args:
        config: Offline batch configuration.
        estimator: Calibrated peak-memory estimator for the active model.
        vram_budget: Worker VRAM budget controller.
        adapter: Optional model-specific :class:`BatchAdapter`. When ``None``, every item plans
            at ``B = 1`` while retaining VRAM admission, length ordering, and dynamic chunking.
    """

    def __init__(
        self,
        config: OfflineBatchConfig,
        estimator: MemoryEstimator,
        vram_budget: VRAMBudget,
        adapter: BatchAdapter | None = None,
    ) -> None:
        self.config = config
        self.estimator = estimator
        self.vram_budget = vram_budget
        self.adapter = adapter

    def plan_window(
        self,
        items: Sequence[BatchItemSpec],
        *,
        graph_pool_bytes: int = 0,
        live_free_bytes: int | None = None,
    ) -> list[BatchPlan]:
        """Partition ``items`` into an ordered list of VRAM-admitted :class:`BatchPlan` objects.

        Items are grouped by ``compatibility_key``, sorted by ascending token length inside each
        group so similarly sized inputs pack tightly, and greedily admitted up to the largest
        ``B`` that satisfies ``max_batch_size``, ``max_padding_overhead``, and ``vram_budget``.
        """
        if not items:
            return []

        groups: dict[tuple[Any, ...], list[BatchItemSpec]] = defaultdict(list)
        for item in items:
            groups[item.compatibility_key].append(item)

        # Order groups by their shortest item so the worker steps smoothly through size regimes.
        ordered_groups = sorted(groups.values(), key=lambda g: min(x.num_tokens for x in g))
        plans: list[BatchPlan] = []

        for group in ordered_groups:
            sorted_items = sorted(group, key=lambda x: (x.num_tokens, x.num_atoms, x.index))
            cursor = 0
            while cursor < len(sorted_items):
                plan, consumed = self._pack_from(
                    sorted_items,
                    cursor,
                    graph_pool_bytes=graph_pool_bytes,
                    live_free_bytes=live_free_bytes,
                )
                plans.append(plan)
                cursor += consumed
        return plans

    def _effective_max_batch_size(self, lead: BatchItemSpec) -> int:
        if self.adapter is None or not lead.allow_batching:
            return 1
        if self.config.batching_max_tokens is not None and lead.num_tokens > self.config.batching_max_tokens:
            return 1
        return max(
            1, min(self.config.max_batch_size, self.adapter.max_beneficial_batch_size(lead, self.config.max_batch_size))
        )

    def _target_shape(self, batch: Sequence[BatchItemSpec]) -> tuple[int, int]:
        max_tokens = max(item.num_tokens for item in batch)
        max_atoms = max(item.num_atoms for item in batch)
        if len(batch) > 1:
            lengths = [item.num_tokens for item in batch]
            bucket_tokens = snap_to_bucket(max_tokens, self.config.token_buckets)
            if quadratic_padding_overhead(lengths, bucket_tokens) <= self.config.max_padding_overhead:
                target_tokens = bucket_tokens
            else:
                # Bucket anchor overshoots padding budget; fall back to 32-token alignment so
                # equal- or near-equal-length items still pack instead of dropping to B = 1.
                target_tokens = _align_up(max_tokens, 32)
        elif self.config.enable_bucket_padding_b1:
            target_tokens = snap_to_bucket(max_tokens, self.config.token_buckets)
        else:
            target_tokens = max_tokens
        resolve_tokens = getattr(self.adapter, "resolve_target_tokens", None) if self.adapter is not None else None
        if callable(resolve_tokens):
            target_tokens = int(resolve_tokens(batch, target_tokens, self.config))
        # Sequence-local atom attention windows expect atom axis aligned to 32.
        target_atoms = _align_up(max_atoms, 32) if len(batch) > 1 else max_atoms
        resolve_atoms = getattr(self.adapter, "resolve_target_atoms", None) if self.adapter is not None else None
        if callable(resolve_atoms):
            target_atoms = int(resolve_atoms(batch, target_atoms, self.config))
        return target_tokens, target_atoms

    def _target_msa(self, batch: Sequence[BatchItemSpec]) -> int | None:
        resolve_msa = getattr(self.adapter, "resolve_target_msa", None) if self.adapter is not None else None
        if callable(resolve_msa):
            return resolve_msa(batch, self.config)
        return None

    def _predict_bytes(
        self,
        batch: Sequence[BatchItemSpec],
        *,
        target_tokens: int,
        target_atoms: int,
        graph_pool_bytes: int,
        chunk_size: int | None = None,
    ) -> int:
        lead = batch[0]
        features = RequestMemoryFeatures(
            model_name=self.estimator.model_name,
            num_tokens=target_tokens,
            batch_size=len(batch),
            num_atoms=target_atoms,
            num_msa=self._target_msa(batch) or max(item.num_msa for item in batch),
            num_templates=max(item.num_templates for item in batch),
            diffusion_samples=lead.diffusion_samples,
            chunk_size=chunk_size,
        )
        return self.estimator.estimate_total_bytes(features, graph_pool_bytes=graph_pool_bytes)

    def _pack_from(
        self,
        sorted_items: Sequence[BatchItemSpec],
        start: int,
        *,
        graph_pool_bytes: int,
        live_free_bytes: int | None,
    ) -> tuple[BatchPlan, int]:
        lead = sorted_items[start]
        max_b = self._effective_max_batch_size(lead)

        chosen: list[BatchItemSpec] = [lead]
        lead_tokens, lead_atoms = self._target_shape(chosen)
        lead_pred = self._predict_bytes(
            chosen,
            target_tokens=lead_tokens,
            target_atoms=lead_atoms,
            graph_pool_bytes=graph_pool_bytes,
        )

        # Greedily append subsequent compatible items while per-member batch limits, padding waste,
        # and VRAM budget hold.
        effective_max_b = max_b
        for offset in range(1, min(max_b, len(sorted_items) - start)):
            candidate_item = sorted_items[start + offset]
            effective_max_b = min(effective_max_b, self._effective_max_batch_size(candidate_item))
            if len(chosen) + 1 > effective_max_b:
                break
            candidate = [*chosen, candidate_item]
            cand_tokens, cand_atoms = self._target_shape(candidate)
            pad_overhead = quadratic_padding_overhead([x.num_tokens for x in candidate], cand_tokens)
            if pad_overhead > self.config.max_padding_overhead:
                break
            cand_pred = self._predict_bytes(
                candidate,
                target_tokens=cand_tokens,
                target_atoms=cand_atoms,
                graph_pool_bytes=graph_pool_bytes,
            )
            decision = self.vram_budget.can_admit(cand_pred, live_free_bytes=live_free_bytes)
            if not decision.admitted:
                break
            chosen = candidate
            lead_tokens, lead_atoms, lead_pred = cand_tokens, cand_atoms, cand_pred

        if len(chosen) > 1 and self.adapter is not None:
            min_b = getattr(self.adapter, "min_beneficial_batch_size", None)
            if callable(min_b) and len(chosen) < int(min_b(lead)):
                chosen = [lead]
                lead_tokens, lead_atoms = self._target_shape(chosen)
                lead_pred = self._predict_bytes(
                    chosen,
                    target_tokens=lead_tokens,
                    target_atoms=lead_atoms,
                    graph_pool_bytes=graph_pool_bytes,
                )

        pad_overhead = quadratic_padding_overhead([x.num_tokens for x in chosen], lead_tokens)
        decision = self.vram_budget.can_admit(lead_pred, live_free_bytes=live_free_bytes)

        chunk_overrides = None
        use_cuda_graphs = True
        oversized = False
        reason = decision.reason
        plan_graph_pool_bytes = max(0, int(graph_pool_bytes))

        if decision.admitted:
            if self.config.dynamic_chunking and decision.needs_chunking:
                chunk_overrides = select_chunk_overrides(
                    predicted_bytes=lead_pred,
                    budget_bytes=decision.budget_bytes,
                    num_tokens=lead_tokens,
                    batch_size=len(chosen),
                )
        else:
            # Single item exceeded unchunked budget: try dynamic chunking + eager mode before marking oversized.
            use_cuda_graphs = False
            if self.config.dynamic_chunking:
                for tier_idx, tier_chunk in enumerate(CHUNK_TIER_LADDER):
                    chunked_pred = self._predict_bytes(
                        chosen,
                        target_tokens=lead_tokens,
                        target_atoms=lead_atoms,
                        graph_pool_bytes=0,
                        chunk_size=tier_chunk,
                    )
                    chunked_decision = self.vram_budget.can_admit(chunked_pred, live_free_bytes=live_free_bytes)
                    chunk_overrides = select_chunk_overrides(
                        predicted_bytes=chunked_pred,
                        budget_bytes=chunked_decision.budget_bytes,
                        num_tokens=lead_tokens,
                        batch_size=1,
                        tier_index=tier_idx,
                    )
                    lead_pred = chunked_pred
                    plan_graph_pool_bytes = 0
                    decision = chunked_decision
                    reason = (
                        f"admitted_with_chunk_{tier_chunk}" if chunked_decision.admitted else chunked_decision.reason
                    )
                    if chunked_decision.admitted:
                        break
            if not decision.admitted:
                oversized = True
                reason = f"oversized: {decision.reason}"

        return (
            BatchPlan(
                items=tuple(chosen),
                target_tokens=lead_tokens,
                target_atoms=lead_atoms,
                target_msa=self._target_msa(chosen),
                padding_overhead=round(pad_overhead, 4),
                predicted_bytes=lead_pred,
                budget_bytes=decision.budget_bytes,
                graph_pool_bytes=plan_graph_pool_bytes,
                chunk_overrides=chunk_overrides,
                use_cuda_graphs=use_cuda_graphs,
                oversized=oversized,
                admission_reason=reason,
            ),
            len(chosen),
        )


__all__ = [
    "BatchPlanner",
    "estimate_request_length",
    "quadratic_padding_overhead",
    "snap_to_bucket",
]
