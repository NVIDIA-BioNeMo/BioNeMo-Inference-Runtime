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
"""Spatial + contiguous binding-pocket cropper for Boltz-2 Affinity (no OSS imports)."""

from __future__ import annotations

import numpy as np

from bionemo_ir.models.boltz2_affinity.const import Token, TokenBond, chain_type_ids


class AffinityCropper:
    """Select up to ``max_tokens`` / ``max_atoms`` tokens centered around the affinity ligand.

    Mirrors upstream ``boltz.data.crop.affinity.AffinityCropper``:
    sorts resolved tokens by minimum distance to any ``affinity_mask`` ligand token and expands
    contiguous residue neighborhoods of size ``neighborhood_size`` on each chain until token, atom,
    or protein-token budgets are reached.
    """

    def __init__(
        self,
        neighborhood_size: int = 10,
        max_tokens_protein: int = 200,
    ) -> None:
        self.neighborhood_size = neighborhood_size
        self.max_tokens_protein = max_tokens_protein

    def crop(
        self,
        tokens: list[Token],
        token_bonds: list[TokenBond],
        *,
        max_tokens: int = 256,
        max_atoms: int | None = 2048,
    ) -> tuple[list[Token], list[TokenBond]]:
        """Crop ``tokens`` and ``token_bonds`` around the binder ligand."""
        valid_tokens = [t for t in tokens if t.resolved_mask]
        if not valid_tokens:
            raise ValueError("No valid tokens in structure")

        ligand_tokens = [t for t in valid_tokens if t.affinity_mask]
        if not ligand_tokens:
            raise ValueError("No resolved affinity ligand tokens found in structure")

        token_by_idx = {t.token_idx: t for t in tokens}
        tokens_by_chain: dict[int, list[Token]] = {}
        for t in tokens:
            tokens_by_chain.setdefault(t.asym_id, []).append(t)

        valid_coords = np.asarray([t.center_coords for t in valid_tokens], dtype=np.float64)
        ligand_coords = np.asarray([t.center_coords for t in ligand_tokens], dtype=np.float64)
        dists = np.min(
            np.sqrt(np.sum((valid_coords[:, None, :] - ligand_coords[None, :, :]) ** 2, axis=-1)),
            axis=1,
        )
        # Keep affinity ligand tokens ahead of non-ligand tokens on distance ties (such as zero
        # coordinates when no 3D structure was overlaid) so cropping never drops the binder.
        is_non_ligand = np.array([0 if t.affinity_mask else 1 for t in valid_tokens], dtype=np.int8)
        order = np.lexsort((dists, is_non_ligand))

        cropped: set[int] = set()
        total_atoms = 0
        cropped_protein: set[int] = set()
        ligand_ids = {t.token_idx for t in valid_tokens if t.mol_type == chain_type_ids["NONPOLYMER"]}

        for idx in order.tolist():
            token = valid_tokens[idx]
            chain_tokens = tokens_by_chain[token.asym_id]

            if len(chain_tokens) <= self.neighborhood_size:
                new_tokens = chain_tokens
            else:
                min_bound = token.res_idx - self.neighborhood_size
                max_bound = token.res_idx + self.neighborhood_size
                max_token_set = [t for t in chain_tokens if min_bound <= t.res_idx <= max_bound]
                new_tokens = [t for t in max_token_set if t.res_idx == token.res_idx]

                min_idx = max_idx = token.res_idx
                while len(new_tokens) < self.neighborhood_size and (min_idx > min_bound or max_idx < max_bound):
                    min_idx -= 1
                    max_idx += 1
                    new_tokens = [t for t in max_token_set if min_idx <= t.res_idx <= max_idx]

            new_indices = {t.token_idx for t in new_tokens} - cropped
            if not new_indices:
                continue
            new_atoms = sum(token_by_idx[ti].atom_num for ti in new_indices)
            next_protein_count = len(cropped_protein | (new_indices - ligand_ids))

            if (
                len(new_indices) > (max_tokens - len(cropped))
                or (max_atoms is not None and (total_atoms + new_atoms) > max_atoms)
                or next_protein_count > self.max_tokens_protein
            ):
                break

            cropped.update(new_indices)
            total_atoms += new_atoms
            cropped_protein.update(new_indices - ligand_ids)

        missing_ligand = [t.token_idx for t in ligand_tokens if t.token_idx not in cropped]
        if missing_ligand:
            raise ValueError(
                f"AffinityCropper could not retain all affinity ligand tokens "
                f"({len(ligand_tokens)} ligand tokens, max_tokens={max_tokens}, max_atoms={max_atoms})"
            )
        kept_tokens = [token_by_idx[ti] for ti in sorted(cropped)]
        kept_bonds = [tb for tb in token_bonds if tb.token_1 in cropped and tb.token_2 in cropped]
        return kept_tokens, kept_bonds
