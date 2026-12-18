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

"""OpenDDE chemical context: Protenix residue tokens plus their structural sub-tokens."""

from collections import OrderedDict
from collections.abc import Callable, Sequence

import numpy as np

from bionemo_ir._extras import pipeline_extra
from bionemo_ir.experimental.workflows.components import (
    ContextGeneratorSpec,
    TokenizerBase,
    TransformSpec,
    dict_context_merger,
)
from bionemo_ir.models.opendde.components.design import sanitize_unknown_residue_atoms
from bionemo_ir.models.opendde.const import (
    NO_TWIN,
    NUCLEIC_BACKBONE_ATOMS,
    NUCLEIC_BACKBONE_CENTRE,
    OTHER_BASE_CENTRE,
    PROTEIN_BACKBONE_ATOMS,
    PROTEIN_BACKBONE_CENTRE,
    PROTEIN_SIDECHAIN_CENTRE,
    PURINE_BASE_CENTRE,
    PURINES,
    PYRIMIDINE_BASE_CENTRE,
    PYRIMIDINES,
    ROLES,
)
from bionemo_ir.models.protenix.components.feature_context import ProtenixContextGenerator
from bionemo_ir.models.protenix.const import MOL_TYPES

with pipeline_extra():
    import biotite.structure as struc

_POLYMER_NAMES = {MOL_TYPES["protein"]: "protein", MOL_TYPES["dna"]: "dna", MOL_TYPES["rna"]: "rna"}


def _centre(atoms: struc.AtomArray, indices: list[int], preferred: Sequence[str]) -> int:
    names = [atoms.atom_name[i] for i in indices]
    for name in preferred:
        if name in names:
            return indices[names.index(name)]
    return indices[0]


def _split(atoms: struc.AtomArray, indices: list[int], kind: str) -> list[tuple[str, list[int], int]]:
    """Backbone and side-chain (or base) groups of one standard residue, in atom order."""
    backbone_atoms = PROTEIN_BACKBONE_ATOMS if kind == "protein" else NUCLEIC_BACKBONE_ATOMS
    backbone = [i for i in indices if atoms.atom_name[i] in backbone_atoms]
    rest = [i for i in indices if atoms.atom_name[i] not in backbone_atoms]
    name = str(atoms.res_name[indices[0]])
    # Glycine and residues without backbone atoms stay one backbone token.
    if not backbone or (kind == "protein" and name == "GLY"):
        backbone, rest = list(indices), []
    if kind == "protein":
        groups = [("protein_bb", backbone, _centre(atoms, backbone, PROTEIN_BACKBONE_CENTRE))]
        if rest:
            groups.append(("protein_sc", rest, _centre(atoms, rest, PROTEIN_SIDECHAIN_CENTRE)))
        return groups
    groups = [(f"{kind}_bb", backbone, _centre(atoms, backbone, NUCLEIC_BACKBONE_CENTRE))]
    if rest:
        preferred = PURINE_BASE_CENTRE if name in PURINES else PYRIMIDINE_BASE_CENTRE if name in PYRIMIDINES else None
        groups.append((f"{kind}_base", rest, _centre(atoms, rest, preferred or OTHER_BASE_CENTRE)))
    return groups


def structural_tokens(atoms: struc.AtomArray, tokens: list[dict]) -> list[dict]:
    """Expand residue tokens into OpenDDE's structural tokens (``AtomArrayTokenizer.tokenize_structural``).

    A standard multi-atom protein residue splits into backbone and side chain, a nucleotide into backbone and base;
    every other token stays one ``atom``-role token. Each token keeps its parent residue token and its twin.
    """
    result = []
    for parent, token in enumerate(tokens):
        indices, center = token["atoms"], token["center"]
        kind = _POLYMER_NAMES.get(int(atoms.mol_type[center]))
        if token["standard"] and len(indices) > 1 and kind is not None:
            groups = _split(atoms, indices, kind)
        else:
            groups = [("atom", list(indices), center)]
        offset = len(result)
        for position, (role, members, centre) in enumerate(groups):
            result.append(
                {
                    "atoms": members,
                    "center": centre,
                    "standard": token["standard"],
                    "role": ROLES[role],
                    "parent": parent,
                    "twin": offset + 1 - position if len(groups) == 2 else NO_TWIN,
                }
            )
    return result


class OpenDDEContextGenerator(ProtenixContextGenerator):
    """Protenix chemical context with 1-based input entity IDs, design sanitization, and structural tokens."""

    def __call__(self, parsed: dict) -> dict:
        polymers = parsed.get("polymers") or []
        normalized_chain_ids: list[list[str]] = []
        for entity_idx, polymer in enumerate(polymers, start=1):
            ids = polymer.get("chain_id")
            if isinstance(ids, str):
                chain_ids = [ids] if ids else []
            elif isinstance(ids, Sequence) and not isinstance(ids, bytes | bytearray):
                chain_ids = list(ids)
            else:
                chain_ids = []
            if not chain_ids or any(not isinstance(cid, str) or not cid for cid in chain_ids):
                raise ValueError(
                    f"OpenDDE polymer entity {entity_idx} requires a non-empty 'chain_id' "
                    f"(string or list of strings), got {ids!r}."
                )
            normalized_chain_ids.append(chain_ids)

        context = super().__call__(parsed)
        structure = context["structure"]
        atoms = structure["atoms"]
        chain_input_entity: list[int] = []
        chain_copy_id: list[int] = []
        for entity_idx, ids in enumerate(normalized_chain_ids, start=1):
            for copy_idx, _ in enumerate(ids, start=1):
                chain_input_entity.append(entity_idx)
                chain_copy_id.append(copy_idx)
        asym = np.asarray(atoms.asym, dtype=np.int64)
        atoms.set_annotation("input_entity", np.asarray(chain_input_entity, dtype=np.int64)[asym])
        atoms.set_annotation("copy_id", np.asarray(chain_copy_id, dtype=np.int64)[asym])
        atoms, tokens = sanitize_unknown_residue_atoms(atoms, structure["tokens"])
        structure["atoms"] = atoms
        structure["tokens"] = tokens
        structure["structural_tokens"] = structural_tokens(atoms, tokens)
        if parsed.get("distance_constraint") is not None:
            structure["distance_constraint"] = parsed["distance_constraint"]
        return context


class Tokenizer(TokenizerBase):
    context_generator_specs: OrderedDict[str, ContextGeneratorSpec] = OrderedDict(
        primary=ContextGeneratorSpec(name="primary", generator=OpenDDEContextGenerator, required_kwargs=["parsed"])
    )
    context_merger_func: Callable = dict_context_merger
    transform_specs: list[TransformSpec] = []
