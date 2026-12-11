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


import torch

from bionemo_ir._torch.utils.confidence import pair_expectations


def compute_plddt(logits: torch.Tensor) -> torch.Tensor:
    num_bins = logits.shape[-1]
    bin_width = 1.0 / num_bins
    bounds = torch.arange(start=0.5 * bin_width, end=1.0, step=bin_width, device=logits.device)
    probs = torch.nn.functional.softmax(logits, dim=-1)
    pred_lddt_ca = torch.sum(
        probs * bounds.view(*((1,) * len(probs.shape[:-1])), *bounds.shape),
        dim=-1,
    )
    return pred_lddt_ca * 100


def _calculate_bin_centers(boundaries: torch.Tensor):
    step = boundaries[1] - boundaries[0]
    bin_centers = boundaries + step / 2
    bin_centers = torch.cat([bin_centers, (bin_centers[-1] + step).unsqueeze(-1)], dim=0)
    return bin_centers


def compute_tm(
    logits: torch.Tensor,
    residue_weights: torch.Tensor | None = None,
    asym_id: torch.Tensor | None = None,
    interface: bool = False,
    max_bin: int = 31,
    no_bins: int = 64,
    eps: float = 1e-8,
    **kwargs,
) -> torch.Tensor:
    if residue_weights is None:
        residue_weights = logits.new_ones(logits.shape[-2], dtype=torch.float32)
    else:
        residue_weights = residue_weights.to(device=logits.device, dtype=torch.float32)

    boundaries = torch.linspace(0, max_bin, steps=(no_bins - 1), device=logits.device)

    bin_centers = _calculate_bin_centers(boundaries)
    clipped_n = max(torch.sum(residue_weights), 19)

    d0 = 1.24 * (clipped_n - 15) ** (1.0 / 3) - 1.8

    probs = torch.nn.functional.softmax(logits, dim=-1)

    tm_per_bin = 1.0 / (1 + (bin_centers**2) / (d0**2))
    predicted_tm_term = torch.sum(probs * tm_per_bin, dim=-1)

    return tm_from_expected(predicted_tm_term, residue_weights, asym_id, interface, eps)


def tm_from_expected(
    predicted_tm_term: torch.Tensor,
    residue_weights: torch.Tensor,
    asym_id: torch.Tensor | None = None,
    interface: bool = False,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Reduce expected TM terms using OF2 residue weights and alignment selection."""
    residue_weights = residue_weights.to(device=predicted_tm_term.device, dtype=torch.float32)

    if predicted_tm_term.ndim == 3:
        # Batched [B, N, N]: reduce each batch item independently so padded items get exact per-item TM scores.
        batch_size = predicted_tm_term.shape[0]
        scores = []
        for b in range(batch_size):
            w_b = residue_weights[b] if residue_weights.ndim >= 2 else residue_weights
            asym_b = asym_id[b] if (asym_id is not None and asym_id.ndim >= 2) else asym_id
            scores.append(tm_from_expected(predicted_tm_term[b], w_b, asym_b, interface=interface, eps=eps))
        return torch.stack(scores, dim=0)

    n = residue_weights.shape[-1]
    pair_mask = residue_weights.new_ones((n, n), dtype=torch.int32)
    if interface and (asym_id is not None):
        if len(asym_id.shape) > 1:
            assert len(asym_id.shape) <= 2
            batch_size = asym_id.shape[0]
            pair_mask = residue_weights.new_ones((batch_size, n, n), dtype=torch.int32)
        pair_mask *= (asym_id[..., None] != asym_id[..., None, :]).to(dtype=pair_mask.dtype)

    predicted_tm_term = predicted_tm_term * pair_mask

    pair_residue_weights = pair_mask * (residue_weights[..., None, :] * residue_weights[..., :, None])
    denom = eps + torch.sum(pair_residue_weights, dim=-1, keepdims=True)
    normed_residue_mask = pair_residue_weights / denom
    per_alignment = torch.sum(predicted_tm_term * normed_residue_mask, dim=-1)

    weighted = per_alignment * residue_weights

    # Guard: `weighted` can be empty (no valid residue pairs after masking)
    # or all-NaN on degenerate inputs. `torch.max` on an empty tensor returns
    # -inf and `.nonzero()` yields zero indices, so `[0]` raises IndexError.
    # Return 0.0 (neutral pTM) instead of crashing the whole prediction.
    if weighted.numel() == 0 or not torch.isfinite(weighted).any():
        return weighted.new_zeros(())

    argmax = (weighted == torch.max(weighted)).nonzero()[0]
    return per_alignment[tuple(argmax)]


def compact_tm_scores(
    pair: torch.Tensor,
    head: torch.nn.Module,
    asym_id: torch.Tensor | None,
    no_bins: int,
    residue_weights: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Stream OF2 PAE and TM expectations without retaining logits or probabilities."""
    if pair.ndim == 4:
        # Batched [B, N, N, C]: compute per-item d0 from each item's valid residue count.
        batch_size = pair.shape[0]
        per_item = [
            compact_tm_scores(
                pair[b],
                head,
                asym_id[b] if (asym_id is not None and asym_id.ndim >= 2) else asym_id,
                no_bins,
                residue_weights=(
                    residue_weights[b]
                    if (residue_weights is not None and residue_weights.ndim >= 2)
                    else residue_weights
                ),
            )
            for b in range(batch_size)
        ]
        out: dict[str, torch.Tensor] = {
            "predicted_aligned_error": torch.stack([r["predicted_aligned_error"] for r in per_item], dim=0),
            "max_predicted_aligned_error": per_item[0]["max_predicted_aligned_error"],
            "ptm_score": torch.stack([r["ptm_score"] for r in per_item], dim=0),
        }
        if "iptm_score" in per_item[0]:
            out["iptm_score"] = torch.stack([r["iptm_score"] for r in per_item], dim=0)
        return out

    if residue_weights is None:
        residue_weights = pair.new_ones(pair.shape[-2], dtype=torch.float32)
    else:
        residue_weights = residue_weights.to(device=pair.device, dtype=torch.float32)
    boundaries = torch.linspace(0, 31, steps=no_bins - 1, device=pair.device)
    centers = _calculate_bin_centers(boundaries)
    clipped_n = max(torch.sum(residue_weights), 19)
    d0 = 1.24 * (clipped_n - 15) ** (1.0 / 3) - 1.8
    tm_weights = 1.0 / (1 + (centers**2) / (d0**2))
    pae, expected_tm = pair_expectations(pair, lambda block, start, stop: head(block), (centers, tm_weights))
    result = {
        "predicted_aligned_error": pae,
        "max_predicted_aligned_error": centers[-1],
        "ptm_score": tm_from_expected(expected_tm, residue_weights),
    }
    if asym_id is not None:
        result["iptm_score"] = tm_from_expected(expected_tm, residue_weights, asym_id, interface=True)
    return result


def _calculate_expected_aligned_error(
    alignment_confidence_breaks: torch.Tensor,
    aligned_distance_error_probs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    bin_centers = _calculate_bin_centers(alignment_confidence_breaks)
    return (
        torch.sum(aligned_distance_error_probs * bin_centers, dim=-1),
        bin_centers[-1],
    )


def compute_predicted_aligned_error(
    logits: torch.Tensor,
    max_bin: int = 31,
    no_bins: int = 64,
    **kwargs,
) -> dict[str, torch.Tensor]:
    """Computes aligned confidence metrics from logits.

    Args:
      logits: [*, num_res, num_res, num_bins] the logits output from
        PredictedAlignedErrorHead.
      max_bin: Maximum bin value
      no_bins: Number of bins
    Returns:
      aligned_confidence_probs: [*, num_res, num_res, num_bins] the predicted
        aligned error probabilities over bins for each residue pair.
      predicted_aligned_error: [*, num_res, num_res] the expected aligned distance
        error for each pair of residues.
      max_predicted_aligned_error: [*] the maximum predicted error possible.
    """
    boundaries = torch.linspace(0, max_bin, steps=(no_bins - 1), device=logits.device)

    aligned_confidence_probs = torch.nn.functional.softmax(logits, dim=-1)
    (
        predicted_aligned_error,
        max_predicted_aligned_error,
    ) = _calculate_expected_aligned_error(
        alignment_confidence_breaks=boundaries,
        aligned_distance_error_probs=aligned_confidence_probs,
    )

    return {
        "aligned_confidence_probs": aligned_confidence_probs,
        "predicted_aligned_error": predicted_aligned_error,
        "max_predicted_aligned_error": max_predicted_aligned_error,
    }
