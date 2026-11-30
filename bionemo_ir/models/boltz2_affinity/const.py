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
"""Constants and clean Python dataclasses shared with Boltz-2."""

from bionemo_ir.models.boltz2.const import (
    Atom,
    Bond,
    Chain,
    EnsembleDtype,
    Residue,
    Structure,
    Token,
    TokenBond,
    bond_type_ids,
    canonical_tokens,
    chain_type_ids,
    chain_types,
    chirality_type_ids,
    contact_conditioning_info,
    dna_letter_to_token,
    max_msa_seqs,
    max_paired_seqs,
    method_types_ids,
    nucleic_backbone_atom_index,
    num_bond_types,
    num_chain_types,
    num_elements,
    num_method_types,
    num_tokens,
    prot_letter_to_token,
    protein_backbone_atom_index,
    ref_atoms,
    res_to_center_atom_id,
    res_to_disto_atom_id,
    rna_letter_to_token,
    token_ids,
    tokens,
    unk_bond_type,
    unk_chirality_type,
    unk_token,
    unk_token_ids,
)

__all__ = [
    "Atom",
    "Bond",
    "Chain",
    "EnsembleDtype",
    "Residue",
    "Structure",
    "Token",
    "TokenBond",
    "bond_type_ids",
    "canonical_tokens",
    "chain_type_ids",
    "chain_types",
    "chirality_type_ids",
    "contact_conditioning_info",
    "dna_letter_to_token",
    "max_msa_seqs",
    "max_paired_seqs",
    "method_types_ids",
    "nucleic_backbone_atom_index",
    "num_bond_types",
    "num_chain_types",
    "num_elements",
    "num_method_types",
    "num_tokens",
    "prot_letter_to_token",
    "protein_backbone_atom_index",
    "ref_atoms",
    "res_to_center_atom_id",
    "res_to_disto_atom_id",
    "rna_letter_to_token",
    "token_ids",
    "tokens",
    "unk_bond_type",
    "unk_chirality_type",
    "unk_token",
    "unk_token_ids",
]
