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

"""Select Protenix's highest-ranked candidate for the shared structure writers."""

import math
from collections.abc import Iterator

import numpy as np
from pydantic import BaseModel

from bionemo_ir._torch.utils.ranking import best_af3, rank_af3
from bionemo_ir.configs.base import FoldingRankingConfig as PostProcessorConfig
from bionemo_ir.data.features.atom import (
    decode_atom_name_chars,
    decode_element_symbols,
    one_hot_indices,
    scatter_flat_atoms_to_folding_layout,
    to_numpy,
)
from bionemo_ir.data.schemas import FoldingOutput
from bionemo_ir.data.schemas.basic import MOL_TYPE_DNA, MOL_TYPE_LIGAND, MOL_TYPE_PROTEIN, MOL_TYPE_RNA
from bionemo_ir.experimental.workflows.components import PostProcessorBase

# Indexed by the model's mol-type ids (MOL_TYPES in const.py).
_FOLDING_MOL_TYPES = np.array([MOL_TYPE_PROTEIN, MOL_TYPE_DNA, MOL_TYPE_RNA, MOL_TYPE_LIGAND])
# Batch keys read below; a consuming forward must leave them in place.
INPUT_FEATURES = (
    "atom_mask",
    "token_mask",
    "atom_to_token_idx",
    "ref_atom_name_chars",
    "ref_element",
    "restype",
    "residue_index",
    "asym_id",
    "token_resnames",
    "token_mol_types",
)


class PostProcessor(PostProcessorBase):
    """Convert raw Protenix output into :class:`FoldingOutput`.

    The native path uses the confidence head's configured weights. Explicit AF3
    ranking uses the shared weights and ranks a single chain on pTM.
    """

    def __init__(self, config: BaseModel | dict[str, object] | None = None) -> None:
        """Configure sample selection for Protenix.

        Args:
            config: A Pydantic model, a dictionary of options, or None. By default, Protenix uses
                the confidence head's ``ranking_score``. Set ``ranking="af3"`` to use AF3 scoring.
        """
        super().__init__(PostProcessorConfig.from_config(config))

    def __call__(self, batch: dict, output: dict) -> FoldingOutput:
        if self.config.ranking == "af3":
            n = int(to_numpy(batch["token_mask"]).sum())
            chains = to_numpy(batch["asym_id"]).reshape(-1)[:n]
            scores = (
                {
                    "chain_indices": chains,
                    "ptm": float(summary["ptm"]),
                    "iptm": float(summary["iptm"]),
                    "has_clash": float(summary["has_clash"]),
                }
                for summary in output["summary_confidence"]
            )

            def fallback_plddt(index: int) -> np.ndarray:
                active = to_numpy(batch["atom_mask"]).reshape(-1).astype(bool)
                ownership = to_numpy(batch["atom_to_token_idx"]).reshape(-1).astype(np.int64)
                atom_plddt = to_numpy(output["full_data"][index]["atom_plddt"]) * 100
                return _token_plddt(atom_plddt, active, ownership, n)

            best = best_af3(scores, fallback_plddt=fallback_plddt)
            result = self._record(batch, output, best["sample_index"])
            result["sample_index"] = best["sample_index"]
            result["ranking_score"] = best["ranking_score"]
            return result

        summaries = output["summary_confidence"]
        best = max(range(len(summaries)), key=lambda i: float(summaries[i]["ranking_score"]))
        return self._record(batch, output, best)

    def samples(self, batch: dict, output: dict) -> list[FoldingOutput]:
        """Return every sample best first, preserving the original order on ties."""
        if self.config.ranking == "af3":
            return rank_af3(self._af3_records(batch, output))

        scores = [float(summary["ranking_score"]) for summary in output["summary_confidence"]]
        best = max(range(len(scores)), key=lambda i: scores[i])
        return [self._record(batch, output, index) for index in self.rank_samples(best, scores)]

    def _af3_records(self, batch: dict, output: dict) -> Iterator[FoldingOutput]:
        for index in range(len(output["summary_confidence"])):
            yield self._record(batch, output, index)

    def _record(self, batch: dict, output: dict, best: int) -> FoldingOutput:
        """Decode sample ``best`` of the raw output into a :class:`FoldingOutput`."""
        summaries, full = output["summary_confidence"], output["full_data"]
        coordinates = output["coordinate"]
        if coordinates.ndim == 4:
            coordinates = coordinates[0]
        active = to_numpy(batch["atom_mask"]).reshape(-1).astype(bool)
        ownership = to_numpy(batch["atom_to_token_idx"]).reshape(-1).astype(np.int64)
        n = int(to_numpy(batch["token_mask"]).sum())
        names = decode_atom_name_chars(batch["ref_atom_name_chars"][0], active)
        # ref_element one-hots atomic number minus one.
        elements = decode_element_symbols(batch["ref_element"][0], active, index_offset=1)
        scattered = scatter_flat_atoms_to_folding_layout(
            to_numpy(coordinates[best]), ownership, names, active, n, atom_elements=elements
        )
        atom_plddt = to_numpy(full[best]["atom_plddt"]) * 100
        # Same scatter, so each atom's pLDDT lands in its coordinate slot.
        b_factors = scatter_flat_atoms_to_folding_layout(
            np.repeat(atom_plddt[:, None], 3, axis=1), ownership, names, active, n
        ).positions[..., 0]
        pae = to_numpy(full[best]["token_pair_pae"])[:n, :n]
        result = FoldingOutput(
            atom_positions=scattered.positions,
            atom_mask=scattered.mask,
            residue_types=one_hot_indices(batch["restype"][0])[:n],
            residue_indices=to_numpy(batch["residue_index"]).reshape(-1)[:n],
            chain_indices=to_numpy(batch["asym_id"]).reshape(-1)[:n],
            residue_names=list(batch["token_resnames"][:n]),
            mol_types=_FOLDING_MOL_TYPES[np.asarray(batch["token_mol_types"][:n], dtype=np.int64)],
            b_factors=b_factors,
            plddt=_token_plddt(atom_plddt, active, ownership, n),
            ptm=float(summaries[best]["ptm"]),
            iptm=float(summaries[best]["iptm"]),
            pae=pae,
            max_pae=float(pae.max()),
            atom_names=scattered.names,
            atom_elements=scattered.elements,
        )
        if self.config.ranking == "af3":
            # Reuse Protenix's chain selection and its full or compact confidence summary.
            result["has_clash"] = float(summaries[best]["has_clash"])
            result["gpde"] = float(summaries[best].get("gpde", math.nan))
        return result


def _token_plddt(atom_plddt: np.ndarray, active: np.ndarray, ownership: np.ndarray, n: int) -> np.ndarray:
    """Average active atoms within each token for both ranking and the decoded structure."""
    counts = np.bincount(ownership[active], minlength=n)
    totals = np.bincount(ownership[active], weights=atom_plddt[active], minlength=n)
    return (totals / np.maximum(counts, 1)).astype(np.float32)
