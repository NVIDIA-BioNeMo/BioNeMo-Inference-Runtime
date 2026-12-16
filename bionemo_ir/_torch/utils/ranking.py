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
"""AF3 scoring, polymer clashes and contact-weighted PDE across folding models.

Confidence heads supply their own contact probabilities and masks. The logits
decoder uses the AF3 bin ranges. Postprocessors rank samples after
applying the model's polymer and atom masks.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np
import torch

from .auto_chunk import iter_chunks
from .confidence import bin_centers

if TYPE_CHECKING:
    from bionemo_ir.data.schemas import FoldingOutput

PTM_WEIGHT = 0.2
IPTM_WEIGHT = 0.8
CLASH_WEIGHT = 100.0
PDE_BIN_MIN, PDE_BIN_MAX = 0.0, 32.0
DISTOGRAM_BIN_MIN, DISTOGRAM_BIN_MAX = 2.0, 22.0
CONTACT_DISTANCE = 8.0
_ROW_BLOCK = 256
_ATOM_BLOCK = 2048


def compute_ranking_score[Score: (float, torch.Tensor)](
    ptm: Score,
    iptm: Score | None,
    has_clash: Score,
    *,
    ptm_weight: float = PTM_WEIGHT,
    iptm_weight: float = IPTM_WEIGHT,
    clash_penalty: float = CLASH_WEIGHT,
    disorder_term: Score | float = 0.0,
) -> Score:
    """Combine confidence scores without moving tensors to the host.

    Args:
        ptm: Global pTM, as a float or a tensor of per-sample scores.
        iptm: Interface pTM of the same shape. None or a scalar NaN indicates a missing interface.
            Tensor scores retain the confidence head's NaN behavior.
        has_clash: Binary clash flag of the same shape.
        ptm_weight: Weight of pTM for complexes.
        iptm_weight: Weight of ipTM for complexes.
        clash_penalty: Penalty for a clashing sample.
        disorder_term: Weighted disorder contribution, if the model supplies one.
    """
    if iptm is None or (not isinstance(iptm, torch.Tensor) and math.isnan(iptm)):
        score = ptm
    else:
        score = iptm_weight * iptm + ptm_weight * ptm
    return score + disorder_term - clash_penalty * has_clash


def pde_sums(pde: torch.Tensor, weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the weighted error and weight sums for a block of token pairs.

    Args:
        pde: Predicted distance errors, shaped [..., rows, tokens].
        weights: Masked contact probabilities for the same token pairs. Batch axes may broadcast.
    """
    return (pde * weights).sum(dim=(-2, -1)), weights.sum(dim=(-2, -1))


def contact_weighted_pde(pde: torch.Tensor, weights: torch.Tensor, *, eps: float = 0.0) -> torch.Tensor:
    """Return one contact-weighted distance error per sample.

    Args:
        pde: Per-pair errors, shaped [..., tokens, tokens].
        weights: Contact probabilities for these pairs, including any model-specific mask.
        eps: Denominator offset. Zero preserves a NaN for an empty selection.
    """
    weighted, total = pde_sums(pde, weights)
    return weighted / (total + eps)


def compute_gpde(pde_logits: torch.Tensor, distogram_logits: torch.Tensor) -> float:
    """Compute contact-weighted PDE in angstroms from AF3-style logits.

    The PDE head covers 0–32 Å and the distogram covers 2–22 Å. Contact probability
    sums bins ending at or below 8 Å. Both expectations run in FP32 in row blocks.

    Args:
        pde_logits: ``[N, N, 64]`` PDE logits of the sample.
        distogram_logits: ``[N, N, 64]`` distogram logits, shared by every sample.

    Raises:
        ValueError: The two tensors do not cover the same token pairs.
    """
    return compute_gpde_per_sample(pde_logits.unsqueeze(0), distogram_logits)[0]


def compute_gpde_per_sample(pde_logits: torch.Tensor, distogram_logits: torch.Tensor) -> list[float]:
    """Compute gPDE in diffusion order, sharing each block of contact weights across samples.

    Args:
        pde_logits: PDE logits shaped ``[samples, tokens, tokens, bins]``.
        distogram_logits: Shared distogram logits shaped ``[tokens, tokens, bins]``.
    """
    if pde_logits.shape[1:-1] != distogram_logits.shape[:-1]:
        raise ValueError(
            f"PDE logits {tuple(pde_logits.shape)} and distogram logits {tuple(distogram_logits.shape)} differ"
        )
    device = pde_logits.device
    centers = bin_centers(PDE_BIN_MIN, PDE_BIN_MAX, pde_logits.shape[-1]).to(device)
    upper_edges = torch.linspace(DISTOGRAM_BIN_MIN, DISTOGRAM_BIN_MAX, distogram_logits.shape[-1] + 1)[1:]
    n_contact_bins = int((upper_edges <= CONTACT_DISTANCE).sum())
    weighted = torch.zeros(pde_logits.shape[0], dtype=torch.float32, device=device)
    total = torch.zeros((), dtype=torch.float32, device=device)
    for start, length in iter_chunks(pde_logits.shape[1], _ROW_BLOCK):
        rows = slice(start, start + length)
        distogram = distogram_logits[rows].to(device=device, dtype=torch.float32)
        contact = torch.softmax(distogram, dim=-1)[..., :n_contact_bins].sum(dim=-1)
        total += contact.sum()
        for index, sample in enumerate(pde_logits):
            pde = (torch.softmax(sample[rows].float(), dim=-1) * centers).sum(dim=-1)
            weighted[index] += (pde * contact).sum()
    return (weighted / (total + 1e-8)).tolist()


def polymer_chain_clashes(
    positions: torch.Tensor,
    chain_atoms: Sequence[torch.Tensor],
    *,
    threshold: float = 1.1,
    violation_abs: int = 100,
    violation_frac: float = 0.5,
) -> torch.Tensor:
    """Flag samples where a pair of polymer chains exceeds either AF3 clash limit.

    Args:
        positions: Atom coordinates [..., atoms, 3] in angstroms.
        chain_atoms: One 1D index tensor per eligible chain, on the coordinates' device.
        threshold: Count atom pairs closer than this distance in angstroms.
        violation_abs: Maximum allowed number of clashing pairs.
        violation_frac: Maximum allowed count relative to the smaller chain's size.
    """
    result = positions.new_zeros(positions.shape[:-2], dtype=torch.bool)
    if len(chain_atoms) < 2:
        return result.float()
    members = [positions.index_select(-2, atoms) for atoms in chain_atoms]
    for first, second in combinations(members, 2):
        limit = min(violation_abs, violation_frac * min(first.size(-2), second.size(-2)))
        count = sum(
            (torch.cdist(block, second) < threshold).sum(dim=(-2, -1)) for block in first.split(_ATOM_BLOCK, dim=-2)
        )
        result |= count > limit
    return result.float()


def compute_has_clash(
    atom_positions: torch.Tensor,
    atom_mask: torch.Tensor,
    chain_of_atom: torch.Tensor,
    polymer_of_atom: torch.Tensor,
    *,
    threshold: float = 1.1,
    violation_abs: int = 100,
    violation_frac: float = 0.5,
) -> float:
    """Return 1.0 when two distinct polymer chains clash, else 0.0.

    A chain is a polymer chain only if every present atom belongs to a polymer token.

    Args:
        atom_positions: ``[N_atom, 3]`` coordinates of one sample.
        atom_mask: ``[N_atom]`` which atoms exist.
        chain_of_atom: ``[N_atom]`` integer chain id of each atom.
        polymer_of_atom: ``[N_atom]`` whether each atom belongs to a protein, RNA or DNA token.
        threshold: Distance under which two atoms clash, in angstrom.
        violation_abs: Clashing pairs allowed between two chains.
        violation_frac: Fraction of the smaller chain's atoms allowed to clash.
    """
    device = atom_positions.device
    positions = atom_positions.float()
    present = atom_mask.to(device).bool()
    chains = chain_of_atom.to(device)
    polymer = polymer_of_atom.to(device).bool()
    # Exclude an entire chain if any of its present atoms is non-polymeric.
    non_polymer = set(chains[present & ~polymer].unique().tolist())
    polymer_chains = [chain for chain in chains[present].unique().tolist() if chain not in non_polymer]
    indices = [((chains == chain) & present).nonzero().flatten() for chain in polymer_chains]
    return float(
        polymer_chain_clashes(
            positions, indices, threshold=threshold, violation_abs=violation_abs, violation_frac=violation_frac
        )
    )


def _ranking_key(record: dict) -> tuple[int, float]:
    """Compare confidence values only within the same group, highest group first."""
    score = record["ranking_score"]
    if math.isfinite(score):
        return 3, score  # The AF3 score already includes the clash penalty.
    plddt = record.get("plddt") if record.get("has_plddt", True) else None
    fallback = float(np.mean(plddt)) if plddt is not None and len(plddt) else math.nan
    if not math.isfinite(fallback):
        return 0, 0.0
    return (1 if record["has_clash"] else 2), fallback


def _scored_records[Record: dict](
    records: Iterable[Record], fallback_plddt: Callable[[int], np.ndarray] | None = None
) -> Iterator[Record]:
    """Attach AF3 scores and original indices to one request's samples in diffusion order."""
    monomer = None
    for index, record in enumerate(records):
        if monomer is None:
            # All samples share a topology. A zero ipTM can mean a monomer in Boltz
            # or Protenix, but it is also a valid interface score for a complex.
            chains = record["chain_indices"]
            monomer = chains is not None and np.unique(chains).size == 1
        ptm, iptm = record["ptm"], record["iptm"]
        record["sample_index"] = index
        record["ranking_score"] = compute_ranking_score(
            ptm if ptm is not None else math.nan,
            None if monomer else iptm,
            record["has_clash"],
        )
        if fallback_plddt is not None and not math.isfinite(record["ranking_score"]):
            record["plddt"] = fallback_plddt(index)
        yield record


def best_af3[Record: dict](
    records: Iterable[Record], *, fallback_plddt: Callable[[int], np.ndarray] | None = None
) -> Record:
    """Select the first highest-scoring sample using the same rules as :func:`rank_af3`.

    Args:
        records: Decoded samples or lightweight records with chain indices, pTM, ipTM and
            clash flags in diffusion order. The winner carries its original index and AF3 score.
        fallback_plddt: Load per-token pLDDT by sample index for non-finite scores. If omitted,
            use the pLDDT already in each record.
    """
    return max(_scored_records(records, fallback_plddt), key=_ranking_key)


def rank_af3(records: Iterable[FoldingOutput]) -> list[FoldingOutput]:
    """Return samples best first, preserving the original order on ties.

    Finite AF3 scores rank first, even after a clash penalty. Among samples that
    fall back to mean per-token pLDDT, clash-free samples rank first, then higher
    pLDDT wins within each group. A display placeholder (``has_plddt=False``)
    cannot serve as a fallback. Samples with neither value rank last.

    Args:
        records: One request's samples in diffusion order, with model-specific clash flags and gPDE.
            Each record receives its original index and AF3 score. Native confidence fields are preserved.
    """
    return sorted(_scored_records(records), key=_ranking_key, reverse=True)
