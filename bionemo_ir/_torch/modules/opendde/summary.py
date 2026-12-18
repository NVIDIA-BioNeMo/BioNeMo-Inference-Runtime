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
"""OpenDDE confidence summary (``opendde/model/sample_confidence.py``).

OpenDDE's scores are protenix's (``0.8 iptm + 0.2 ptm + 0.5 disorder - 100 has_clash``), so the math is
:class:`ProtenixConfidenceSummary`'s. OpenDDE's per-sample dict differs only in form: ``has_clash`` is the
clash calculator's boolean and full summaries preserve OpenDDE's key order with ``num_recycles`` last.
"""

from typing import Any

import torch

from bionemo_ir._torch.modules.protenix.summary import ChainIndex, ProtenixConfidenceSummary

_FULL_KEY_ORDER = (
    "plddt",
    "gpde",
    "ptm",
    "iptm",
    "chain_gpde",
    "chain_pair_gpde",
    "chain_ptm",
    "chain_iptm",
    "chain_pair_iptm",
    "chain_pair_iptm_global",
    "chain_plddt",
    "chain_pair_plddt",
    "has_clash",
    "disorder",
    "ranking_score",
    "num_recycles",
)


class OpenDDEConfidenceSummary(ProtenixConfidenceSummary):
    """:class:`ProtenixConfidenceSummary` with OpenDDE's ``summary_confidence`` dtypes and key order."""

    @torch.no_grad()
    def summary_one_sample(
        self,
        contact_probs: torch.Tensor | None,
        plddt_logits: torch.Tensor,
        pae_logits: torch.Tensor,
        pde_logits: torch.Tensor | None,
        coordinate: torch.Tensor,
        asym_id: torch.Tensor,
        has_frame: torch.Tensor,
        atom_to_token_idx: torch.Tensor,
        is_polymer: torch.Tensor,
        token_is_ligand: torch.Tensor,
        num_recycles: int,
        return_full_data: bool = True,
        chain_index: ChainIndex | None = None,
        compact_output: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Compute summary and optional full confidence outputs for one diffusion sample.

        Delegates metric calculation to :meth:`ProtenixConfidenceSummary.summary_one_sample`, then
        casts ``has_clash`` to ``bool`` and restores OpenDDE's canonical key ordering.

        Args:
            contact_probs: Optional token contact probabilities of shape ``[N_token, N_token]``.
            plddt_logits: Per-atom pLDDT logits of shape ``[N_atom, b_plddt]``.
            pae_logits: Pairwise aligned error logits of shape ``[N_token, N_token, b_pae]``.
            pde_logits: Optional pairwise distance error logits of shape ``[N_token, N_token, b_pde]``.
            coordinate: Sample atom coordinates of shape ``[N_atom, 3]``.
            asym_id: Token chain IDs of shape ``[N_token]``.
            has_frame: Token frame availability flags of shape ``[N_token]``.
            atom_to_token_idx: Mapping from atom index to token index of shape ``[N_atom]``.
            is_polymer: Polymer atom mask of shape ``[N_atom]``.
            token_is_ligand: Ligand token mask of shape ``[N_token]``.
            num_recycles: Number of trunk recycling iterations used for the prediction.
            return_full_data: Whether to include per-atom/token arrays in the second tuple element.
            chain_index: Optional precomputed chain index shared across diffusion samples.
            compact_output: When True, retain only pipeline scores, pLDDT, and PAE.

        Returns:
            Tuple ``(summary, full_data)`` formatted with OpenDDE's dtypes and key order.
        """
        summary, full = super().summary_one_sample(
            contact_probs=contact_probs,
            plddt_logits=plddt_logits,
            pae_logits=pae_logits,
            pde_logits=pde_logits,
            coordinate=coordinate,
            asym_id=asym_id,
            has_frame=has_frame,
            atom_to_token_idx=atom_to_token_idx,
            is_polymer=is_polymer,
            token_is_ligand=token_is_ligand,
            num_recycles=num_recycles,
            return_full_data=return_full_data,
            chain_index=chain_index,
            compact_output=compact_output,
        )
        summary["has_clash"] = summary["has_clash"].bool()
        if "num_recycles" in summary:
            ordered = {k: summary[k] for k in _FULL_KEY_ORDER if k in summary}
            for k, v in summary.items():
                if k not in ordered:
                    ordered[k] = v
            summary = ordered
        return summary, full

    @staticmethod
    def ranking(summaries: list[dict[str, Any]]) -> list[int]:
        """Sample indices from the highest ``ranking_score`` down (OpenDDE's dumper order)."""
        scores = torch.stack([torch.as_tensor(s["ranking_score"]).float().cpu() for s in summaries])
        nan = torch.isnan(scores)
        order = torch.argsort(scores.masked_fill(nan, 0.0), descending=True, stable=True)
        return order[torch.sort(nan[order].to(torch.uint8), stable=True).indices].tolist()
