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
"""Boltz2 PostProcessor: convert raw model output into :class:`FoldingOutput`.

Maps Boltz2's atom-level predictions to the standard ``FoldingOutput`` schema
used across the pipeline.  Atom coordinates are remapped from Boltz2's
variable per-token layout into the shared writer atom-type scheme
(``AtomTypes.all_types()``) so that downstream writers (``PDBWriter``,
``CIFWriter``) work without modification.
"""

from typing import Any, NamedTuple

import numpy as np
import torch
from pydantic import BaseModel, Field

from bionemo_ir._torch.utils.ranking import best_af3, polymer_chain_clashes, rank_af3
from bionemo_ir.configs.base import FoldingRankingConfig
from bionemo_ir.data.features.atom import (
    FoldingAtomLayout,
    decode_atom_name_chars,
    decode_element_symbols,
    folding_atom_layout,
    one_hot_indices,
)
from bionemo_ir.data.schemas import FoldingOutput
from bionemo_ir.data.schemas.basic import MOL_TYPE_DNA, MOL_TYPE_LIGAND, MOL_TYPE_PROTEIN, MOL_TYPE_RNA
from bionemo_ir.experimental.workflows.components import PostProcessorBase
from bionemo_ir.models.boltz2.const import chain_type_ids, tokens

# Remap Boltz2's internal chain_type_ids (PROTEIN=0, DNA=1, RNA=2, NONPOLYMER=3)
# to FoldingOutput's canonical mol-type convention (PROTEIN=0, RNA=1, DNA=2,
# LIGAND=3). The two encodings differ in the DNA / RNA slot ordering, plus
# Boltz2 calls ligands ``NONPOLYMER``.
_BOLTZ_TO_FOLDING_MOL_TYPE = np.full(max(chain_type_ids.values()) + 1, MOL_TYPE_PROTEIN, dtype=np.int64)
_BOLTZ_TO_FOLDING_MOL_TYPE[chain_type_ids["PROTEIN"]] = MOL_TYPE_PROTEIN
_BOLTZ_TO_FOLDING_MOL_TYPE[chain_type_ids["RNA"]] = MOL_TYPE_RNA
_BOLTZ_TO_FOLDING_MOL_TYPE[chain_type_ids["DNA"]] = MOL_TYPE_DNA
_BOLTZ_TO_FOLDING_MOL_TYPE[chain_type_ids["NONPOLYMER"]] = MOL_TYPE_LIGAND

# Map Boltz2 ``res_type`` argmax index → 3-letter residue name. Index 0 is
# Boltz2's "<pad>", index 1 is the gap "-"; both produce "UNK" so the CIF
# writer doesn't render bogus residue codes for padded positions.
_BOLTZ_RES_NAMES: list[str] = list(tokens)
_BOLTZ_RES_NAMES[0] = "UNK"
_BOLTZ_RES_NAMES[1] = "UNK"

# Boltz2-specific per-sample ``(B, S)`` scores, beside ``ptm`` and ``iptm``.
_EXTRA_SCORE_KEYS = (
    "confidence_score",
    "complex_plddt",
    "complex_iplddt",
    "complex_pde",
    "complex_ipde",
    "ligand_iptm",
    "protein_iptm",
)


class _Topology(NamedTuple):
    """Sample-independent atom placement and residue identity for one prediction."""

    atoms: FoldingAtomLayout
    residue_types: np.ndarray
    residue_indices: np.ndarray
    chain_indices: np.ndarray
    residue_names: list[str]
    mol_types: np.ndarray | None


def _topology(batch: dict, output: dict) -> _Topology:
    n_tokens = int(_cpu(output["token_masks"])[0].bool().sum())
    mask = _cpu(output["masks"])[0].bool().numpy()

    def feature(key: str) -> torch.Tensor | None:
        raw = batch.get(key)
        if raw is None:
            raw = batch.get(f"{key}_idx")
        return torch.as_tensor(raw)[0] if raw is not None else None

    atoms = folding_atom_layout(
        _token_per_atom(batch),
        decode_atom_name_chars(feature("ref_atom_name_chars"), mask),
        mask,
        n_tokens,
        atom_elements=decode_element_symbols(feature("ref_element"), mask),
    )
    residue_types = one_hot_indices(torch.as_tensor(batch["res_type"])[0, :n_tokens]).astype(np.int64)
    names = batch.get("token_resnames")
    if names is None or len(names) < n_tokens:
        names = [_BOLTZ_RES_NAMES[i] if 0 <= i < len(_BOLTZ_RES_NAMES) else "UNK" for i in residue_types.tolist()]
    return _Topology(
        atoms,
        residue_types,
        _cpu(batch["residue_index"])[0, :n_tokens].numpy().astype(np.int64) + 1,
        _cpu(batch["asym_id"])[0, :n_tokens].numpy().astype(np.int64),
        list(names[:n_tokens]),
        _mol_types(batch, n_tokens),
    )


class PostProcessorConfig(FoldingRankingConfig):
    """Configure sample ranking and the precision of the Boltz pair matrices."""

    pair_matrix_decimals: int | None = Field(
        default=3, description="Decimal places for PAE and PDE. None preserves the original float32 values."
    )


class PostProcessor(PostProcessorBase):
    """Convert raw Boltz2 model output into :class:`FoldingOutput`.

    The processor:
    1. Selects by native ``confidence_score`` or by the requested AF3 score.
    2. Decodes atom names from ``ref_atom_name_chars`` in the batch.
    3. Remaps flat atom coordinates into the shared writer atom-type layout
       using the decoded names so that ``PDBWriter`` / ``CIFWriter`` work
       directly.
    4. Populates standard ``FoldingOutput`` fields and appends Boltz2-specific
       confidence metrics as extra dict keys.

    ``__call__`` returns the best sample. :meth:`samples` returns every sample,
    best first, and the ``best_sample_idx`` of each record is that record's own
    index into the raw samples.
    """

    def __init__(self, config: BaseModel | dict[str, object] | None = None) -> None:
        """Configure sample selection for Boltz-1 and Boltz-2.

        Args:
            config: A Pydantic model, a dictionary of options, or None. By default, Boltz ranks by
                its native ``confidence_score``. Set ``ranking="af3"`` to use AF3 scoring.
        """
        super().__init__(PostProcessorConfig.from_config(config))

    def __call__(
        self,
        batch: dict[str, Any],
        output: dict[str, Any],
    ) -> FoldingOutput:
        topology = _topology(batch, output)
        if self.config.ranking == "af3":
            chains = topology.chain_indices
            count = output["coords"].shape[1]
            # Transfer the scalar scores for all samples in one host copy.
            raw = [_best_sample_score(output.get(key), i) for i in range(count) for key in ("ptm", "iptm")]
            values = iter(_to_floats(raw))
            scores = (
                {"chain_indices": chains, "ptm": next(values), "iptm": next(values), "has_clash": clash}
                for clash in _af3_clashes(topology, output)
            )
            best = best_af3(scores, fallback_plddt=lambda i: _sample_plddt(output, i, len(chains)))
            result = self._record(topology, output, best["sample_index"])
            for key in ("sample_index", "ranking_score", "has_clash"):
                result[key] = best[key]
            return result

        # --- Best sample selection ----------------------------------------------
        conf_score = _cpu(output["confidence_score"])  # (B, S)
        best_idx = _best_sample_index(conf_score[0])
        return self._record(topology, output, best_idx)

    def samples(
        self,
        batch: dict[str, Any],
        output: dict[str, Any],
    ) -> list[FoldingOutput]:
        """Return all samples best first, preserving the native confidence score in either mode."""
        topology = _topology(batch, output)
        if self.config.ranking == "af3":
            records = []
            for index, clash in enumerate(_af3_clashes(topology, output)):
                record = self._record(topology, output, index)
                record["has_clash"] = clash
                records.append(record)
            return rank_af3(records)

        confidence = _cpu(output["confidence_score"])[0]
        order = self.rank_samples(_best_sample_index(confidence), confidence.tolist())
        return [self._record(topology, output, index) for index in order]

    def _record(self, topology: _Topology, output: dict[str, Any], best_idx: int) -> FoldingOutput:
        """Decode one sample, keeping mutable output arrays independent across candidates."""
        atoms = topology.atoms
        n_tokens = len(topology.chain_indices)
        coords = torch.as_tensor(output["coords"])
        plddt = _sample_plddt(output, best_idx, n_tokens)

        # --- PAE / PDE ----------------------------------------------------------
        decimals = self.config.pair_matrix_decimals
        pae = _extract_pair_matrix(output, "pae", best_idx, n_tokens, decimals)
        pde = _extract_pair_matrix(output, "pde", best_idx, n_tokens, decimals)
        max_pae = float(np.max(pae)) if pae is not None else None

        # --- Scalar confidence metrics ------------------------------------------
        # Copy every score to the host at once; separate reads each synchronize.
        score_keys = ("ptm", "iptm", *_EXTRA_SCORE_KEYS)
        raw_pci = output.get("pair_chains_iptm", {})
        selected = [_best_sample_score(output.get(key), best_idx) for key in score_keys]
        selected += [_pair_chain_score(val, best_idx) for inner in raw_pci.values() for val in inner.values()]
        values = iter(_to_floats(selected))
        scores = {key: next(values) for key in score_keys}
        pair_chains_iptm = {str(c1): {str(c2): next(values) for c2 in inner} for c1, inner in raw_pci.items()}

        result = FoldingOutput(
            atom_positions=atoms.positions(coords[0, best_idx]),
            residue_types=topology.residue_types.copy(),
            atom_mask=atoms.mask.copy(),
            residue_indices=topology.residue_indices.copy(),
            b_factors=plddt[:, None] * atoms.mask,
            chain_indices=topology.chain_indices.copy(),
            plddt=plddt,
            ptm=scores["ptm"],
            iptm=scores["iptm"],
            pae=pae,
            max_pae=max_pae,
            residue_names=topology.residue_names.copy(),
            mol_types=None if topology.mol_types is None else topology.mol_types.copy(),
            atom_names=atoms.names.copy(),
            atom_elements=atoms.elements.copy(),
            atom_token_rank=atoms.atom_token_rank(),
        )

        # --- Boltz2-specific extras ---------------------------------------------
        for key in _EXTRA_SCORE_KEYS:
            result[key] = scores[key]
        result["pde"] = pde
        result["n_samples"] = coords.shape[1]
        # The record's own index into the raw samples: the best one for ``__call__``.
        result["best_sample_idx"] = best_idx
        result["pair_chains_iptm"] = pair_chains_iptm
        # The ptm of each chain with itself: the diagonal of ``pair_chains_iptm``, as OSS Boltz writes it.
        result["chains_ptm"] = {c: inner[c] for c, inner in pair_chains_iptm.items() if c in inner}

        if self.config.ranking == "af3":
            # Both Boltz heads already computed contact-weighted PDE using their own pair mask.
            result["gpde"] = scores["complex_pde"]
        return result


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _best_sample_index(confidence: torch.Tensor) -> int:
    """Index of the highest finite ``confidence_score`` of one complex; 0 when none is finite.

    Exclude non-finite scores before argmax so best-only and all-sample selection agree.
    """
    finite = torch.isfinite(confidence)
    if not bool(finite.any()):
        return 0
    return int(torch.where(finite, confidence, torch.full_like(confidence, float("-inf"))).argmax())


def _cpu(t: Any) -> torch.Tensor:
    """Move a tensor to CPU; pass through if already on CPU or not a tensor."""
    if isinstance(t, torch.Tensor):
        return t.cpu()
    return torch.as_tensor(t)


def _token_per_atom(batch: dict) -> np.ndarray:
    if "atom_to_token" in batch:
        return one_hot_indices(torch.as_tensor(batch["atom_to_token"])[0])
    return _cpu(torch.as_tensor(batch["atom_to_token_idx"])[0]).numpy().astype(np.int64)


def _mol_types(batch: dict, n_tokens: int) -> np.ndarray | None:
    if "mol_type" not in batch:
        return None
    types = _cpu(batch["mol_type"])[0, :n_tokens].numpy().astype(np.int64)
    return _BOLTZ_TO_FOLDING_MOL_TYPE[np.clip(types, 0, len(_BOLTZ_TO_FOLDING_MOL_TYPE) - 1)]


def _af3_clashes(topology: _Topology, output: dict) -> list[float]:
    """Group present polymer atoms once and transfer the samples' clash flags together."""
    if topology.mol_types is None:
        raise ValueError("Boltz AF3 ranking requires mol_type to exclude non-polymer chains")
    atoms = topology.atoms
    coords = torch.as_tensor(output["coords"])[0]
    chains = topology.chain_indices[atoms.rows]
    non_polymer = chains[topology.mol_types[atoms.rows] == MOL_TYPE_LIGAND]
    indices = [
        torch.as_tensor(atoms.indices[chains == chain], device=coords.device)
        for chain in np.setdiff1d(chains, non_polymer)
    ]
    if len(indices) < 2:
        return [0.0] * len(coords)
    # Bound distance-matrix memory to one sample even when several are returned.
    return torch.stack([polymer_chain_clashes(sample.float(), indices) for sample in coords]).tolist()


def _sample_plddt(output: dict, index: int, n_tokens: int) -> np.ndarray:
    return _cpu(torch.as_tensor(output["plddt"])[0, index, :n_tokens]).numpy()


def _best_sample_score(value: Any, best_idx: int) -> Any:
    """Select the best sample of a ``(B, S)`` score without leaving its device."""
    if isinstance(value, torch.Tensor):
        if value.dim() >= 2:
            return value[0, best_idx]
        if value.dim() == 1:
            return value[0]
    return value


def _pair_chain_score(value: Any, best_idx: int) -> Any:
    """Select the best sample of a ``pair_chains_iptm`` entry without leaving its device."""
    if isinstance(value, torch.Tensor):
        value = value.squeeze()
        return value[best_idx] if value.dim() > 0 else value
    return value


def _to_floats(values: list[Any]) -> list[float]:
    """Convert one-element scores to floats, ``None`` to NaN, in one host copy."""
    tensors = [value.reshape(()) for value in values if isinstance(value, torch.Tensor)]
    if len({(t.device, t.dtype) for t in tensors}) > 1:
        tensors = [t.to(tensors[0].device, torch.float64) for t in tensors]
    host = iter(torch.stack(tensors).tolist() if tensors else ())
    return [
        float(next(host)) if isinstance(value, torch.Tensor) else float("nan") if value is None else float(value)
        for value in values
    ]


def _extract_pair_matrix(
    output: dict,
    key: str,
    best_idx: int,
    n_tokens: int,
    decimals: int | None = 3,
) -> np.ndarray | None:
    """Extract a (N_tokens, N_tokens) pairwise matrix for the best sample, rounded to ``decimals`` (None: as is)."""
    raw = output.get(key)
    if raw is None:
        return None
    mat = torch.as_tensor(raw)[0, best_idx, :n_tokens, :n_tokens]
    if decimals is None:
        return _cpu(mat).float().numpy()
    if decimals == 3 and mat.is_cuda and mat.dtype == torch.float32:
        # Equals ``np.round(x, 3)`` for every float32 bit pattern, NaN
        # payloads aside, and leaves the host only the copy.
        return mat.round(decimals=3).cpu().numpy()
    return np.round(_cpu(mat).numpy(), decimals)
