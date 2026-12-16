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

"""Boltz2 feature computation from Structure + Tokens (no OSS imports)."""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import torch
from torch.nn.functional import one_hot

from bionemo_ir._torch.layers.random_augmentation import quaternion_to_matrix, random_rotations
from bionemo_ir._torch.utils import pad_dim
from bionemo_ir.data.features.atom import encode_atom_name_chars
from bionemo_ir.data.features.msa import a3m_columns, map_code_points, msa_profile
from bionemo_ir.data.features.rng import _python_rng, _torch_generator
from bionemo_ir.models.boltz2.components.constraints import token_site
from bionemo_ir.models.boltz2.const import (
    Structure,
    Token,
    TokenBond,
    chain_type_ids,
    contact_conditioning_info,
    method_types_ids,
    nucleic_backbone_atom_index,
    num_elements,
    num_tokens,
    protein_backbone_atom_index,
    ref_atoms,
    token_ids,
    tokens,
    unk_token_ids,
)
from bionemo_ir.models.boltz2.const import tokens as _TOKEN_NAMES  # ``tokens`` is a parameter name below


def _center_random_augmentation(
    atom_coords: torch.Tensor,
    atom_mask: torch.Tensor,
    s_trans: float = 1.0,
    augmentation: bool = True,
    centering: bool = True,
) -> torch.Tensor:
    """OSS Algorithm 19: center (optional) then random rotation + translation. Deterministic under seed."""
    if centering:
        atom_mean = (atom_coords * atom_mask[:, :, None]).sum(dim=1, keepdim=True) / (
            atom_mask[:, :, None].sum(dim=1, keepdim=True).clamp(min=1e-8)
        )
        atom_coords = atom_coords - atom_mean
    if augmentation:
        R = random_rotations(
            atom_coords.shape[0],
            dtype=atom_coords.dtype,
            device=atom_coords.device,
            generator=_torch_generator(),
        )
        atom_coords = torch.einsum("bmd,bds->bms", atom_coords, R)
        random_trans = (
            torch.randn(
                atom_coords[:, 0:1, :].shape,
                dtype=atom_coords.dtype,
                device=atom_coords.device,
                generator=_torch_generator(),
            )
            * s_trans
        )
        atom_coords = atom_coords + random_trans
    return atom_coords


def _augment_reference_conformers(
    ref_pos: torch.Tensor, resolved_mask: torch.Tensor, ref_space_uid: torch.Tensor
) -> torch.Tensor:
    """Randomly rotate and translate each residue's reference conformer (OSS Algorithm 19).

    ``ref_pos`` holds the reference conformer positions of all atoms, ``[N_atom, 3]``, and ``ref_space_uid``
    the conformer of each atom: one per residue, numbered from 0. Each conformer with a resolved atom is
    centred on the mean of its resolved atoms, rotated by a random rotation and shifted by a random
    translation; conformers without one are returned unchanged.

    The result is bit-identical to one ``_center_random_augmentation`` call per conformer, in conformer order:
    the random draws are made in that order, one ``randn`` call each, and conformers are batched by atom count,
    so each centre is summed as a per-conformer call sums it. Otherwise the same seed gives other values.
    """
    if not ref_space_uid.numel():
        return ref_pos
    # The conformers to augment: those with at least one resolved atom, in conformer order.
    n_spaces = int(ref_space_uid.max()) + 1
    resolved = torch.zeros(n_spaces, dtype=ref_pos.dtype).index_add_(0, ref_space_uid, resolved_mask) > 0
    spaces = torch.nonzero(resolved).flatten()
    if not spaces.numel():
        return ref_pos

    # Per conformer, a random quaternion then a random translation, from the request's generator.
    generator = _torch_generator()
    quaternions, translations = [], []
    for _ in range(spaces.numel()):
        quaternions.append(torch.randn((1, 4), dtype=ref_pos.dtype, generator=generator))
        translations.append(torch.randn((1, 1, 3), dtype=ref_pos.dtype, generator=generator))
    # Unit quaternions with a nonnegative real part, as ``random_quaternions`` makes them, then their
    # rotation matrices, [n_augmented, 3, 3]; the translations are [n_augmented, 1, 3]. Row i of both
    # belongs to conformer spaces[i].
    versors = torch.cat(quaternions)
    norms = torch.sqrt((versors * versors).sum(1))
    rotations = quaternion_to_matrix(versors / torch.where(versors[:, 0] < 0, -norms, norms)[:, None])
    shifts = torch.cat(translations)

    # The atoms of conformer c, in atom order: order[starts[c] : starts[c] + sizes[c]].
    sizes = torch.bincount(ref_space_uid, minlength=n_spaces)
    starts = torch.cumsum(sizes, 0) - sizes
    order = torch.argsort(ref_space_uid, stable=True)
    space_sizes = sizes[spaces]
    augmented = ref_pos.clone()
    # One batch per atom count: the conformers of that many atoms, gathered as [n_batch, size, 3].
    for size in torch.unique(space_sizes).tolist():
        # The rows in spaces, rotations and shifts of the batch's conformers, and their atoms, [n_batch, size].
        batch = torch.nonzero(space_sizes == size).flatten()
        atoms = order[starts[spaces[batch]][:, None] + torch.arange(size)]
        coords = ref_pos[atoms]
        mask = resolved_mask[atoms][:, :, None]
        # Centre each conformer on its resolved atoms, rotate it (coords @ R), translate it, and scatter back.
        centres = (coords * mask).sum(dim=1, keepdim=True) / mask.sum(dim=1, keepdim=True).clamp(min=1e-8)
        augmented[atoms] = torch.einsum("bmd,bds->bms", coords - centres, rotations[batch]) + shifts[batch]
    return augmented


def _reference_atoms(mol: Any) -> dict[str, Any]:
    """Atom data of a reference molecule: RDKit index by atom name; element, charge and chirality by index.

    ``index`` maps an atom name to its RDKit atom index, which indexes ``element``, ``charge`` and ``chirality``
    and the rows of each conformer's positions. ``conf_ids`` are the molecule's conformer ids, in RDKit order.
    ``positions`` starts empty and is filled by the caller, per conformer id, only for the conformers a residue
    is assigned.
    """
    from bionemo_ir.models.boltz2.const import chirality_type_ids, unk_chirality_type

    unk_chirality = chirality_type_ids[unk_chirality_type]
    atoms = list(mol.GetAtoms())
    return {
        "index": {atom.GetProp("name"): atom.GetIdx() for atom in atoms},
        "element": [atom.GetAtomicNum() for atom in atoms],
        "charge": [atom.GetFormalCharge() for atom in atoms],
        "chirality": [chirality_type_ids.get(str(atom.GetChiralTag()), unk_chirality) for atom in atoms],
        "conf_ids": [int(conf.GetId()) for conf in mol.GetConformers()],
        "positions": {},
    }


def _fill_nonpolymer_frames(
    tokens: list[Token],
    structure: Structure,
    coord_data: np.ndarray,
    frame_data_arr: np.ndarray,
    resolved_frame_data: list,
) -> None:
    """In-place: replace ligand-token frames with (nearest_1, self, nearest_2).

    Mirrors upstream ``compute_frames_nonpolymer``
    (``boltz/data/feature/featurizerv2.py``).
    For each ``NONPOLYMER`` chain with >=3 atoms, builds a per-atom frame from
    the chain's intra-chain pairwise distances, preferring resolved atoms.
    """
    import math as _math

    asym_id_token = np.array([t.asym_id for t in tokens], dtype=np.int64)
    coords_flat = coord_data[0]  # (n_atoms, 3) for ensemble 0

    token_idx = 0
    for chain in structure.chains:
        if chain.mol_type != chain_type_ids["NONPOLYMER"]:
            continue
        chain_tokens = asym_id_token == chain.asym_id
        n_tok = int(chain_tokens.sum())
        if n_tok < 3:
            continue
        # For NONPOLYMER chains, num_atoms == num_tokens (per-atom tokenization).
        chain_token_idxs = np.where(chain_tokens)[0]
        atom_idxs = np.array([tokens[i].atom_idx for i in chain_token_idxs], dtype=np.int64)
        chain_coords = coords_flat[atom_idxs]
        resolved = np.array(
            [structure.atoms[int(ai)].is_present for ai in atom_idxs],
            dtype=np.float32,
        )
        diff = chain_coords[:, None, :] - chain_coords[None, :, :]
        dist = np.sqrt((diff**2).sum(axis=-1))
        resolved_pair = 1.0 - (resolved[None, :] * resolved[:, None])
        resolved_pair[resolved_pair == 1.0] = _math.inf
        order = np.argsort(dist + resolved_pair, axis=1)
        # frame = (1st neighbor, self [0], 2nd neighbor) in absolute atom indices
        frame_local = np.stack([order[:, 1], order[:, 0], order[:, 2]], axis=1)
        frame_abs = atom_idxs[frame_local]  # (n_tok, 3)
        frame_data_arr[chain_token_idxs] = frame_abs
        for local_pos, ti in enumerate(chain_token_idxs):
            triplet = frame_abs[local_pos]
            resolved_frame_data[ti] = bool(
                structure.atoms[int(triplet[0])].is_present
                and structure.atoms[int(triplet[1])].is_present
                and structure.atoms[int(triplet[2])].is_present
            )
        token_idx += n_tok


def _frame_resolved_mask_oss(
    token_atoms: list,
    mol_type: int,
    res_name: str,
    atom_num: int,
    res_type: int,
) -> bool:
    """Compute frame resolved mask per token.

    Mirrors upstream ``process_atom_features``
    (``boltz/data/feature/featurizerv2.py``).
    """
    res_type_name = tokens[res_type] if res_type < len(tokens) else "UNK"
    if atom_num < 3 or res_type_name in ["PAD", "UNK", "-"]:
        return False
    names = [a.name for a in token_atoms]
    present = [a.is_present for a in token_atoms]
    if mol_type == chain_type_ids["PROTEIN"] and res_name in ref_atoms:
        try:
            ref = ref_atoms[res_name]
            idx_a = ref.index("N")
            idx_b = ref.index("CA")
            idx_c = ref.index("C")
            if max(idx_a, idx_b, idx_c) < len(present):
                return bool(present[idx_a] and present[idx_b] and present[idx_c])
        except (ValueError, KeyError):
            pass
        idx_n = next((i for i, n in enumerate(names) if n == "N"), -1)
        idx_ca = next((i for i, n in enumerate(names) if n == "CA"), -1)
        idx_c = next((i for i, n in enumerate(names) if n == "C"), -1)
        if idx_n >= 0 and idx_ca >= 0 and idx_c >= 0:
            return bool(present[idx_n] and present[idx_ca] and present[idx_c])
        return False
    if mol_type in (chain_type_ids["DNA"], chain_type_ids["RNA"]) and res_name in ref_atoms:
        try:
            ref = ref_atoms[res_name]
            idx_a = ref.index("C1'")
            idx_b = ref.index("C3'")
            idx_c = ref.index("C4'")
            if max(idx_a, idx_b, idx_c) < len(present):
                return bool(present[idx_a] and present[idx_b] and present[idx_c])
        except (ValueError, KeyError):
            pass
        idx_c1 = next((i for i, n in enumerate(names) if n == "C1'"), -1)
        idx_c3 = next((i for i, n in enumerate(names) if n == "C3'"), -1)
        idx_c4 = next((i for i, n in enumerate(names) if n == "C4'"), -1)
        if idx_c1 >= 0 and idx_c3 >= 0 and idx_c4 >= 0:
            return bool(present[idx_c1] and present[idx_c3] and present[idx_c4])
        return False
    return False


def _compute_collinear_mask(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """OSS featurizerv2 compute_collinear_mask: True where frame is not collinear."""
    norm1 = np.linalg.norm(v1, axis=1, keepdims=True)
    norm2 = np.linalg.norm(v2, axis=1, keepdims=True)
    v1_n = v1 / (norm1 + 1e-6)
    v2_n = v2 / (norm2 + 1e-6)
    mask_angle = np.abs(np.sum(v1_n * v2_n, axis=1)) < 0.9063
    mask_overlap1 = norm1.reshape(-1) > 1e-2
    mask_overlap2 = norm2.reshape(-1) > 1e-2
    return (mask_angle & mask_overlap1 & mask_overlap2).astype(np.float32)


class AtomNameChars(NamedTuple):
    """An atom name's four ``ord(character) - 32`` codes, space-padded."""

    char0: int
    char1: int
    char2: int
    char3: int

    @classmethod
    def from_str(cls, name: str) -> AtomNameChars:
        """Encode ``name``, stripped of surrounding whitespace."""
        return cls(*encode_atom_name_chars(name, strip=True))


def _contact_conditioning(
    tokens: list[Token],
    conditioning: np.ndarray,
    threshold: np.ndarray,
    pocket_constraints: list[dict] | None,
    contact_constraints: list[dict] | None,
) -> None:
    """Fill unpadded views of the output buffers. Pockets match all tokens, contacts only the first per site."""
    cc_info = contact_conditioning_info
    conditioning.fill(cc_info["UNSELECTED"])
    sites = [token_site(token) for token in tokens]
    if pocket_constraints:
        asym = np.asarray([t.asym_id for t in tokens])
        for pocket in pocket_constraints:
            binder = asym == int(pocket["binder"])
            contacts = {(int(a), int(i)) for a, i in pocket["contacts"]}
            for idx, site in enumerate(sites):
                if site in contacts:
                    conditioning[binder, idx] = cc_info["BINDER>POCKET"]
                    conditioning[idx, binder] = cc_info["POCKET>BINDER"]
                    threshold[binder, idx] = threshold[idx, binder] = pocket["max_distance"]

    if contact_constraints:
        first = {}
        for idx, site in enumerate(sites):
            first.setdefault(site, idx)
        for contact in contact_constraints:
            i, j = (first.get(tuple(map(int, contact[key]))) for key in ("token1", "token2"))
            if i is not None and j is not None:
                conditioning[i, j] = conditioning[j, i] = cc_info["CONTACT"]
                threshold[i, j] = threshold[j, i] = contact["max_distance"]

    if np.all(conditioning == cc_info["UNSELECTED"]):
        conditioning.fill(cc_info["UNSPECIFIED"])


def process_token_features(
    tokens: list[Token],
    token_bonds: list[TokenBond],
    structure: Structure,
    override_method: str | None = None,
    max_tokens: int | None = None,
    compact: bool = False,
    pocket_constraints: list[dict] | None = None,
    contact_constraints: list[dict] | None = None,
) -> dict[str, torch.Tensor]:
    """Build token-level feature tensors.

    Args:
        tokens: Tokens in feature order, with their original structure indices.
        token_bonds: Bonds between tokens identified by their original token indices.
        structure: Source structure. The tokens already carry the indices needed here.
        override_method: Experimental method to encode. Defaults to X-ray diffraction.
        max_tokens: Padded token count. Defaults to the number of tokens.
        compact: Store contact classes as indices and bond types as unsigned bytes.
        pocket_constraints: Resolved binder chain IDs and contact sites from
            :func:`bionemo_ir.models.boltz2.components.constraints.resolve_contact_options`. Each site pairs an
            ``asym_id`` with a zero-based residue index within the chain or a global ligand atom index.
        contact_constraints: Pairs of resolved sites using the same index convention, with their distance limits.
    """
    n = len(tokens)
    num_tok = max_tokens if max_tokens is not None else n
    pad_len = (num_tok - n) if max_tokens is not None and n < max_tokens else 0

    token_index = torch.arange(n, dtype=torch.long)
    residue_index = torch.tensor([t.res_idx for t in tokens], dtype=torch.long)
    asym_id = torch.tensor([t.asym_id for t in tokens], dtype=torch.long)
    entity_id = torch.tensor([t.entity_id for t in tokens], dtype=torch.long)
    sym_id = torch.tensor([t.sym_id for t in tokens], dtype=torch.long)
    mol_type = torch.tensor([t.mol_type for t in tokens], dtype=torch.long)
    res_type = torch.tensor([t.res_type for t in tokens], dtype=torch.long)
    res_type = one_hot(res_type, num_classes=num_tokens)
    disto_center = torch.tensor([t.disto_coords for t in tokens], dtype=torch.float32)
    modified = torch.tensor([t.modified for t in tokens], dtype=torch.long)
    cyclic_period = torch.tensor([t.cyclic_period for t in tokens], dtype=torch.long)
    affinity_mask = torch.tensor([t.affinity_mask for t in tokens], dtype=torch.float32)

    method_key = "x-ray diffraction" if override_method is None else override_method.lower()
    method_id = method_types_ids.get(method_key, method_types_ids["other"])
    method_feature = torch.full((n,), method_id, dtype=torch.long)

    pad_mask = torch.ones(n, dtype=torch.float32)
    resolved_mask = torch.tensor([t.resolved_mask for t in tokens], dtype=torch.float32)
    disto_mask = torch.tensor([t.disto_mask for t in tokens], dtype=torch.float32)

    tok_to_idx = {t.token_idx: i for i, t in enumerate(tokens)}
    bonds = torch.zeros(num_tok, num_tok, dtype=torch.float32)
    bonds_type = torch.zeros(num_tok, num_tok, dtype=torch.uint8 if compact else torch.long)
    for tb in token_bonds:
        i1 = tok_to_idx.get(tb.token_1)
        i2 = tok_to_idx.get(tb.token_2)
        if i1 is not None and i2 is not None:
            bonds[i1, i2] = 1
            bonds[i2, i1] = 1
            bonds_type[i1, i2] = tb.type
            bonds_type[i2, i1] = tb.type
    bonds = bonds.unsqueeze(-1)

    contact_threshold = torch.zeros((num_tok, num_tok), dtype=torch.float32)
    constrained = bool(pocket_constraints or contact_constraints)
    if compact or constrained:
        contact_conditioning_idx = torch.zeros((num_tok, num_tok), dtype=torch.uint8)
        if constrained:
            _contact_conditioning(
                tokens,
                contact_conditioning_idx[:n, :n].numpy(),
                contact_threshold[:n, :n].numpy(),
                pocket_constraints,
                contact_constraints,
            )
        else:
            contact_conditioning_idx[:n, :n] = contact_conditioning_info["UNSPECIFIED"]
    if not compact:
        contact_conditioning = torch.zeros((num_tok, num_tok, len(contact_conditioning_info)), dtype=torch.long)
        if constrained:
            contact_conditioning[:n, :n].scatter_(-1, contact_conditioning_idx[:n, :n, None].long(), 1)
        else:
            contact_conditioning[:n, :n, contact_conditioning_info["UNSPECIFIED"]] = 1

    if pad_len > 0:
        token_index = pad_dim(token_index.unsqueeze(0), 1, pad_len).squeeze(0)
        residue_index = pad_dim(residue_index.unsqueeze(0), 1, pad_len).squeeze(0)
        asym_id = pad_dim(asym_id.unsqueeze(0), 1, pad_len).squeeze(0)
        entity_id = pad_dim(entity_id.unsqueeze(0), 1, pad_len).squeeze(0)
        sym_id = pad_dim(sym_id.unsqueeze(0), 1, pad_len).squeeze(0)
        mol_type = pad_dim(mol_type.unsqueeze(0), 1, pad_len).squeeze(0)
        res_type = pad_dim(res_type.unsqueeze(0), 1, pad_len).squeeze(0)
        disto_center = pad_dim(disto_center.unsqueeze(0), 1, pad_len).squeeze(0)
        modified = pad_dim(modified.unsqueeze(0), 1, pad_len).squeeze(0)
        cyclic_period = pad_dim(cyclic_period.unsqueeze(0), 1, pad_len).squeeze(0)
        affinity_mask = pad_dim(affinity_mask.unsqueeze(0), 1, pad_len).squeeze(0)
        method_feature = pad_dim(method_feature.unsqueeze(0), 1, pad_len).squeeze(0)
        pad_mask = pad_dim(pad_mask.unsqueeze(0), 1, pad_len).squeeze(0)
        resolved_mask = pad_dim(resolved_mask.unsqueeze(0), 1, pad_len).squeeze(0)
        disto_mask = pad_dim(disto_mask.unsqueeze(0), 1, pad_len).squeeze(0)

    out = {
        "token_index": token_index,
        "residue_index": residue_index,
        "asym_id": asym_id,
        "entity_id": entity_id,
        "sym_id": sym_id,
        "mol_type": mol_type,
        "res_type": res_type,
        "disto_center": disto_center,
        "token_bonds": bonds,
        "type_bonds": bonds_type,
        "token_pad_mask": pad_mask,
        "token_resolved_mask": resolved_mask,
        "token_disto_mask": disto_mask,
        "contact_threshold": contact_threshold,
        "method_feature": method_feature,
        "modified": modified,
        "cyclic_period": cyclic_period,
        "affinity_token_mask": affinity_mask,
    }
    if compact:
        out["contact_conditioning_idx"] = contact_conditioning_idx
    else:
        out["contact_conditioning"] = contact_conditioning
    return out


def process_ensemble_features() -> dict[str, torch.Tensor]:
    """Single conformer: ensemble_ref_idxs = [0]."""
    return {"ensemble_ref_idxs": torch.tensor([0], dtype=torch.long)}


def process_atom_features(
    structure: Structure,
    tokens: list[Token],
    molecules: dict[str, Any],
    ensemble_ref_idxs: torch.Tensor,
    num_bins: int = 64,
    min_dist: float = 2.0,
    max_dist: float = 22.0,
    atoms_per_window_queries: int = 32,
    max_atoms: int | None = None,
    max_tokens: int | None = None,
    compact: bool = False,
) -> dict[str, torch.Tensor]:
    """Build atom-level feature tensors from structure and tokens."""
    n_tokens = len(tokens)
    # OSS-aligned: use structure.coords + ensemble offsets (ensemble_ref_idxs)
    ensemble_atom_starts = [int(structure.ensemble[int(e)]["atom_coord_idx"]) for e in ensemble_ref_idxs]
    atom_to_token = []
    token_to_rep_atom = []
    ref_space_uid = []
    atom_name_list = []
    atom_element_list = []
    atom_charge_list = []
    atom_conformer_list = []
    atom_chirality_list = []
    atom_bfactor_list = []  # OSS-aligned: atom_data["bfactor"] built in token iteration order
    atom_plddt_list = []  # OSS-aligned: atom_data["plddt"] built in token iteration order
    backbone_feat_index = []
    frame_data = []
    resolved_frame_data = []
    coord_data_list = []
    atom_idx = 0
    chain_res_ids = {}
    res_index_to_conf_id = {}
    # Per residue name, the ``_reference_atoms`` of its molecule, read from RDKit at its first token only.
    res_name_to_reference: dict[str, dict[str, Any]] = {}
    # Per atom name, its ``AtomNameChars.from_str`` encoding.
    atom_name_to_chars: dict[str, AtomNameChars] = {}
    # Per (res_name, conf_id, mol_type) for standard canonical polymer tokens: pre-packed atom attribute lists.
    std_token_atom_cache: dict[tuple[str, int, int], tuple[list, list, list, list, list, list]] = {}
    prot_mol_type = chain_type_ids["PROTEIN"]
    na_mol_types = (chain_type_ids["DNA"], chain_type_ids["RNA"])
    prot_bb_offset = len(protein_backbone_atom_index)

    is_contiguous_atoms = True
    disto_idx_list: list[int] = []

    for token_id, token in enumerate(tokens):
        chain_idx, res_id = token.asym_id, token.res_idx
        key = (chain_idx, res_id)
        if key not in chain_res_ids:
            chain_res_ids[key] = len(chain_res_ids)
        new_idx = chain_res_ids[key]
        res_name = token.res_name
        mol = molecules.get(res_name)
        if mol is None:
            raise ValueError(f"Missing molecule for residue: {res_name}")
        reference = res_name_to_reference.get(res_name)
        if reference is None:
            reference = res_name_to_reference[res_name] = _reference_atoms(mol)
        conf_ids = reference["conf_ids"]
        if (chain_idx, res_id) not in res_index_to_conf_id:
            res_index_to_conf_id[(chain_idx, res_id)] = int(_python_rng().choice(conf_ids)) if conf_ids else 0
        conf_id = res_index_to_conf_id[(chain_idx, res_id)]
        # The conformer's positions by RDKit atom index, [n_mol_atoms][3], read from RDKit once per conformer.
        positions = reference["positions"].get(conf_id)
        if positions is None:
            positions = reference["positions"][conf_id] = mol.GetConformer(conf_id).GetPositions().tolist()

        start = token.atom_idx
        end = start + token.atom_num
        if start != atom_idx:
            is_contiguous_atoms = False
        token_atoms = structure.atoms[start:end]
        chain = structure.chains[token.asym_id]
        mol_type = chain.mol_type

        ref_space_uid.extend([new_idx] * token.atom_num)
        atom_to_token.extend([token_id] * token.atom_num)

        if not is_contiguous_atoms:
            atom_bfactor_list.extend(structure.bfactor[start:end].tolist())
            atom_plddt_list.extend(structure.plddt[start:end].tolist())

        ref_atom_names = ref_atoms.get(res_name)
        use_std_cache = (
            ref_atom_names is not None
            and token.atom_num == len(ref_atom_names)
            and all(a.name == rn for a, rn in zip(token_atoms, ref_atom_names, strict=True))
        )
        if use_std_cache:
            cache_key = (res_name, conf_id, mol_type)
            cached = std_token_atom_cache.get(cache_key)
            if cached is None:
                c_names, c_elems, c_charges, c_confs, c_chirs, c_bb = [], [], [], [], [], []
                ref_index = reference["index"]
                for a in token_atoms:
                    nc = atom_name_to_chars.get(a.name)
                    if nc is None:
                        nc = atom_name_to_chars[a.name] = AtomNameChars.from_str(a.name)
                    c_names.append(nc)
                    ri = ref_index.get(a.name)
                    if ri is not None:
                        c_elems.append(reference["element"][ri])
                        c_charges.append(reference["charge"][ri])
                        c_confs.append(positions[ri])
                        c_chirs.append(reference["chirality"][ri])
                    else:
                        c_elems.append(a.element)
                        c_charges.append(a.charge)
                        c_confs.append(a.conformer)
                        c_chirs.append(a.chirality)
                    if mol_type == prot_mol_type:
                        c_bb.append(protein_backbone_atom_index.get(a.name, -1) + 1)
                    elif mol_type in na_mol_types:
                        bi = nucleic_backbone_atom_index.get(a.name, -1)
                        c_bb.append(bi + 1 + prot_bb_offset if bi >= 0 else 0)
                    else:
                        c_bb.append(0)
                cached = std_token_atom_cache[cache_key] = (c_names, c_elems, c_charges, c_confs, c_chirs, c_bb)
            atom_name_list.extend(cached[0])
            atom_element_list.extend(cached[1])
            atom_charge_list.extend(cached[2])
            atom_conformer_list.extend(cached[3])
            atom_chirality_list.extend(cached[4])
            backbone_feat_index.extend(cached[5])
        else:
            ref_index = reference["index"]
            for a in token_atoms:
                name_chars = atom_name_to_chars.get(a.name)
                if name_chars is None:
                    name_chars = atom_name_to_chars[a.name] = AtomNameChars.from_str(a.name)
                atom_name_list.append(name_chars)
                ref_idx = ref_index.get(a.name)
                if ref_idx is not None:
                    atom_element_list.append(reference["element"][ref_idx])
                    atom_charge_list.append(reference["charge"][ref_idx])
                    atom_conformer_list.append(positions[ref_idx])
                    atom_chirality_list.append(reference["chirality"][ref_idx])
                else:
                    atom_element_list.append(a.element)
                    atom_charge_list.append(a.charge)
                    atom_conformer_list.append(a.conformer)
                    atom_chirality_list.append(a.chirality)
            if mol_type == prot_mol_type:
                for a in token_atoms:
                    backbone_feat_index.append(protein_backbone_atom_index.get(a.name, -1) + 1)
            elif mol_type in na_mol_types:
                for a in token_atoms:
                    bi = nucleic_backbone_atom_index.get(a.name, -1)
                    backbone_feat_index.append(bi + 1 + prot_bb_offset if bi >= 0 else 0)
            else:
                backbone_feat_index.extend([0] * token.atom_num)

        token_to_rep_atom.append(atom_idx + token.disto_idx - start)
        disto_idx_list.append(token.disto_idx)

        if not is_contiguous_atoms:
            token_coords = np.array(
                [structure.coords[ea_start + start : ea_start + end] for ea_start in ensemble_atom_starts],
                dtype=np.float32,
            )
            coord_data_list.append(token_coords)

        if token.atom_num < 3 or _TOKEN_NAMES[token.res_type] in ("PAD", "UNK", "-"):
            # OSS gives a token with no frame the first atom of itself three times, and the frame is masked out.
            frame_data.append([start, start, start])
        elif ref_atom_names is not None and ref_atom_names[:3] == ["N", "CA", "C"]:
            frame_data.append([start, start + 1, start + 2])
        elif token.atom_num >= 3 and ref_atom_names is not None and mol_type in na_mol_types:
            try:
                idx_c1 = ref_atom_names.index("C1'")
                idx_c3 = ref_atom_names.index("C3'")
                idx_c4 = ref_atom_names.index("C4'")
                frame_data.append([start + idx_c1, start + idx_c3, start + idx_c4])
            except ValueError:
                frame_data.append([token.center_idx, token.center_idx, token.center_idx])
        elif mol_type == prot_mol_type or mol_type in na_mol_types:
            # A modified residue: OSS looks the frame atoms up by name in the residue, takes the first match, and
            # the first atom of the residue for a name it does not find. The protein triple is (CA, N, C).
            wanted = ("CA", "N", "C") if mol_type == prot_mol_type else ("C1'", "C3'", "C4'")
            names = [a.name for a in token_atoms]
            frame_data.append([start + (names.index(n) if n in names else 0) for n in wanted])
        else:
            frame_data.append([token.center_idx, token.center_idx, token.center_idx])
        resolved_frame_data.append(
            _frame_resolved_mask_oss(token_atoms, mol_type, res_name, token.atom_num, token.res_type)
        )
        atom_idx += token.atom_num

    # Upstream compute_frames path:
    # frame_resolved_mask = resolved_frame_data & mask_collinear
    if is_contiguous_atoms:
        coord_data = np.stack(
            [structure.coords[ea_start : ea_start + atom_idx] for ea_start in ensemble_atom_starts],
            axis=0,
        ).astype(np.float32, copy=False)
    else:
        # Backfill contiguous prefix if contiguity broke mid-way.
        if len(coord_data_list) < n_tokens:
            coord_data_list = [
                np.array(
                    [
                        structure.coords[ea_start + t.atom_idx : ea_start + t.atom_idx + t.atom_num]
                        for ea_start in ensemble_atom_starts
                    ],
                    dtype=np.float32,
                )
                for t in tokens
            ]
        coord_data = np.concatenate(coord_data_list, axis=1)
    frame_data_arr = np.array(frame_data, dtype=np.int64)

    # OSS compute_frames_nonpolymer: for each NONPOLYMER chain, replace the
    # per-token frame with (closest1, self, closest2) based on intra-chain
    # pairwise distances. Resolved-mask atoms are preferred (unresolved pairs
    # get distance += inf).
    _fill_nonpolymer_frames(
        tokens=tokens,
        structure=structure,
        coord_data=coord_data,
        frame_data_arr=frame_data_arr,
        resolved_frame_data=resolved_frame_data,
    )

    frames_expanded = coord_data[0][frame_data_arr]  # (n_tokens, 3, 3)
    v1 = frames_expanded[:, 1] - frames_expanded[:, 0]
    v2 = frames_expanded[:, 1] - frames_expanded[:, 2]
    mask_collinear = _compute_collinear_mask(v1, v2)
    resolved_frame_data_np = np.array([float(x) for x in resolved_frame_data], dtype=np.float32)
    resolved_frame_data_np = resolved_frame_data_np * mask_collinear

    disto_idx_arr = np.asarray(disto_idx_list, dtype=np.intp)
    disto_coords_ensemble = torch.from_numpy(
        np.stack(
            [structure.coords[ea_start + disto_idx_arr] for ea_start in ensemble_atom_starts],
            axis=0,
        ).astype(np.float32, copy=False)
    )

    atom_name_arr = np.array(atom_name_list, dtype=np.int32)
    atom_element_arr = np.array(atom_element_list, dtype=np.int64)
    atom_charge_arr = np.array(atom_charge_list, dtype=np.float32)
    atom_conformer_arr = np.array(atom_conformer_list, dtype=np.float32)
    atom_chirality_arr = np.array(atom_chirality_list, dtype=np.int64)
    backbone_feat_index = np.array(backbone_feat_index, dtype=np.int64)
    ref_space_uid = np.array(ref_space_uid, dtype=np.int64)
    # OSS-aligned: atom_data built in token iteration order (featurizerv2 atom_data.append(token_atoms); atom_data = np.concatenate(atom_data))
    # resolved_mask = atom_data["is_present"]; bfactor/plddt = atom_data["bfactor"], atom_data["plddt"]
    resolved_mask = torch.tensor(
        [structure.atoms[i].is_present for i in range(atom_idx)],
        dtype=torch.float32,
    )
    pad_mask = torch.ones(atom_idx, dtype=torch.float32)
    if is_contiguous_atoms:
        bfactor = torch.from_numpy(np.array(structure.bfactor[:atom_idx], dtype=np.float32, copy=True))
        plddt = torch.from_numpy(np.array(structure.plddt[:atom_idx], dtype=np.float32, copy=True))
    else:
        if len(atom_bfactor_list) < atom_idx:
            atom_bfactor_list = [
                v for t in tokens for v in structure.bfactor[t.atom_idx : t.atom_idx + t.atom_num].tolist()
            ]
            atom_plddt_list = [
                v for t in tokens for v in structure.plddt[t.atom_idx : t.atom_idx + t.atom_num].tolist()
            ]
        bfactor = torch.tensor(atom_bfactor_list, dtype=torch.float32)
        plddt = torch.tensor(atom_plddt_list, dtype=torch.float32)

    ref_pos = torch.from_numpy(atom_conformer_arr).float()
    ref_atom_name_chars = torch.from_numpy(atom_name_arr).long()
    ref_element = torch.from_numpy(atom_element_arr).long()
    ref_charge = torch.from_numpy(atom_charge_arr).float()
    ref_chirality = torch.from_numpy(atom_chirality_arr).long()
    ref_space_uid_t = torch.from_numpy(ref_space_uid).long()
    coords = torch.from_numpy(coord_data).float()
    # OSS featurizerv2: apply center_random_augmentation per ref_space (deterministic under seed).
    ref_pos = _augment_reference_conformers(ref_pos, resolved_mask, ref_space_uid_t)
    # Center ground-truth coords by resolved_mask (match OSS featurizerv2).
    # Note: coords values differ from OSS refs when refs are from YAML/sequence-only:
    # OSS schema builds StructureV2.coords from atoms["coords"], which is (0,0,0) in parse_polymer;
    # we build structure.coords from CCD conformer, so our coords are the ideal positions.
    center = (coords * resolved_mask[None, :, None]).sum(dim=1)
    center = center / resolved_mask.sum().clamp(min=1)
    coords = coords - center[:, None]
    backbone_feat_index_t = torch.from_numpy(backbone_feat_index).long()

    # Pad the atoms to a multiple of the window size, or to max_atoms if given. Computed before the one-hots
    # since the atom-token maps are built at the padded size. If atom_idx exceeds max_atoms, pad_len_atom is
    # negative and nothing is padded or truncated.
    pad_len_atom = ((atom_idx - 1) // atoms_per_window_queries + 1) * atoms_per_window_queries - atom_idx
    if max_atoms is not None:
        pad_len_atom = max_atoms - atom_idx
    n_padded_atoms = atom_idx + max(pad_len_atom, 0)

    if compact:
        backbone_feat_idx_t = backbone_feat_index_t.to(torch.uint8)
        ref_atom_name_chars_idx_t = ref_atom_name_chars.to(torch.uint8)
        ref_element_idx_t = ref_element.to(torch.uint8)
        atom_to_token_idx_t = torch.zeros(n_padded_atoms, dtype=torch.int32)
        atom_to_token_idx_t[:atom_idx] = torch.tensor(atom_to_token, dtype=torch.int32)
        token_to_rep_atom_idx_t = torch.tensor(token_to_rep_atom, dtype=torch.int32)
    else:
        backbone_feat_index_t = one_hot(
            backbone_feat_index_t,
            num_classes=1 + len(protein_backbone_atom_index) + len(nucleic_backbone_atom_index),
        )
        ref_atom_name_chars = one_hot(ref_atom_name_chars, num_classes=64)
        ref_element = one_hot(ref_element, num_classes=num_elements)
        # The atom-token maps are N_atom x N_token: built at their padded size, as padding would copy them.
        # atom_to_token is [n_padded_atoms, n_tokens] and token_to_rep_atom [n_tokens, n_padded_atoms]; their padded
        # atom rows and columns are zero, as pad_dim would leave them.
        atom_to_token_t = torch.zeros(n_padded_atoms, n_tokens, dtype=torch.long)
        atom_to_token_t[torch.arange(atom_idx), torch.tensor(atom_to_token, dtype=torch.long)] = 1
        token_to_rep_atom_t = one_hot(torch.tensor(token_to_rep_atom, dtype=torch.long), num_classes=n_padded_atoms)

    if pad_len_atom > 0:
        pad_mask = pad_dim(pad_mask, 0, pad_len_atom)
        ref_pos = pad_dim(ref_pos, 0, pad_len_atom)
        resolved_mask = pad_dim(resolved_mask, 0, pad_len_atom)
        if compact:
            ref_atom_name_chars_idx_t = pad_dim(ref_atom_name_chars_idx_t, 0, pad_len_atom)
            ref_element_idx_t = pad_dim(ref_element_idx_t, 0, pad_len_atom)
            backbone_feat_idx_t = pad_dim(backbone_feat_idx_t, 0, pad_len_atom)
        else:
            ref_atom_name_chars = pad_dim(ref_atom_name_chars, 0, pad_len_atom)
            ref_element = pad_dim(ref_element, 0, pad_len_atom)
            backbone_feat_index_t = pad_dim(backbone_feat_index_t, 0, pad_len_atom)
        ref_charge = pad_dim(ref_charge, 0, pad_len_atom)
        ref_chirality = pad_dim(ref_chirality, 0, pad_len_atom)
        ref_space_uid_t = pad_dim(ref_space_uid_t, 0, pad_len_atom)
        coords = pad_dim(coords, 1, pad_len_atom)
        bfactor = pad_dim(bfactor, 0, pad_len_atom)
        plddt = pad_dim(plddt, 0, pad_len_atom)
        atom_idx += pad_len_atom

    frames_idx = torch.from_numpy(frame_data_arr).long().unsqueeze(0)
    frame_resolved_mask = torch.from_numpy(resolved_frame_data_np).float().unsqueeze(0)
    if max_tokens is not None and n_tokens < max_tokens:
        pl = max_tokens - n_tokens
        disto_coords_ensemble = pad_dim(disto_coords_ensemble, 1, pl)
        frames_idx = pad_dim(frames_idx, 1, pl)
        frame_resolved_mask = pad_dim(frame_resolved_mask, 1, pl)
        if compact:
            token_to_rep_atom_idx_t = pad_dim(token_to_rep_atom_idx_t, 0, pl)

    out = {
        "ref_pos": ref_pos,
        "atom_resolved_mask": resolved_mask,
        "ref_charge": ref_charge,
        "ref_chirality": ref_chirality,
        "ref_space_uid": ref_space_uid_t,
        "coords": coords,
        "atom_pad_mask": pad_mask,
        "disto_coords_ensemble": disto_coords_ensemble,
        "bfactor": bfactor,
        "plddt": plddt,
        "frames_idx": frames_idx,
        "frame_resolved_mask": frame_resolved_mask,
    }
    if compact:
        out["ref_atom_name_chars_idx"] = ref_atom_name_chars_idx_t
        out["ref_element_idx"] = ref_element_idx_t
        out["atom_backbone_feat_idx"] = backbone_feat_idx_t
        out["atom_to_token_idx"] = atom_to_token_idx_t
        out["token_to_rep_atom_idx"] = token_to_rep_atom_idx_t
    else:
        out["ref_atom_name_chars"] = ref_atom_name_chars
        out["ref_element"] = ref_element
        out["atom_backbone_feat"] = backbone_feat_index_t
        out["atom_to_token"] = atom_to_token_t
        out["token_to_rep_atom"] = token_to_rep_atom_t
    return out


def _msa_from_parsed(
    msa_parsed: Any | None,
    num_residues: int,
    prot_letter_to_token: dict,
    default_query: list[int] | None = None,
    visited: set[str] | None = None,
    limit: int | None = None,
    first_row_is_query: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
    """Build (msa, deletion, paired, keys) from MSAParsed.

    ``first_row_is_query``: row 0 of the alignment is the query, as OSS ``parse_a3m`` takes it whatever its letters,
    and the canonical query row built from ``default_query`` replaces it. Without a ``default_query`` there is no
    canonical row, so every row is kept. ``False`` keeps row 0 unless its letters equal the canonical query.

    The output always starts with a canonical query row built from
    ``default_query`` (the chain's residue token ids) and then appends
    non-query rows after dedup. This mirrors how the OSS combined CSV
    pipeline collapses duplicate queries across paired and unpaired pools
    while still surfacing the canonical query as row 0.

    ``visited``: optional caller-owned dedup set. Non-query keys are added
    here so subsequent calls can avoid producing rows the caller has
    already accepted (used for cross-pool dedup between paired+unpaired
    MSAs). The canonical query key is always inserted up-front so neither
    pool re-emits it as a non-query row.

    ``limit``: optional cap on non-query rows. Scanning stops once the cap
    is reached, so later rows are neither decoded nor added to ``visited``.
    """

    if default_query is not None:
        if len(default_query) != num_residues:
            raise ValueError(f"default_query length {len(default_query)} does not match num_residues {num_residues}")
        query_row = torch.tensor([default_query], dtype=torch.long)
    else:
        query_row = torch.zeros(1, num_residues, dtype=torch.long)
    query_del = torch.zeros(1, num_residues, dtype=torch.float32)
    query_paired = torch.ones(1, num_residues, dtype=torch.float32)

    # Canonical key for the query so that file-query rows are dropped as dups.
    query_key = "".join(_unkable_letter(t) for t in (default_query or []))
    local_visited = visited if visited is not None else set()
    if query_key:
        local_visited.add(query_key)

    def _empty():
        return query_row, query_del, query_paired, [query_key]

    seqs = msa_parsed.get("sequences") if msa_parsed is not None else None
    if seqs is None or (hasattr(seqs, "__len__") and len(seqs) == 0):
        return _empty()
    raw_val = msa_parsed.get("raw")
    raw_list = raw_val if raw_val is not None else msa_parsed["sequences"]
    if default_query is not None and first_row_is_query:
        # The canonical query row above replaces row 0, so a query with a modified residue (whose token is not the
        # letter in the file) is not kept twice.
        raw_list = raw_list[1:]

    def _residue(char: str) -> int:
        return token_ids.get(prot_letter_to_token.get(char.upper(), "UNK"), token_ids["UNK"])

    residue_lookup = np.array([_residue(chr(c)) for c in range(128)], dtype=np.int64)
    kept_keys = [query_key]
    res_blocks: list[np.ndarray] = []
    del_blocks: list[np.ndarray] = []
    n_body = 0
    # With a cap, decode in cap-sized chunks so deep MSAs stop early.
    step = max(len(raw_list), 1) if limit is None else max(limit, 1)
    for start in range(0, len(raw_list), step):
        if limit is not None and n_body >= limit:
            break
        candidates: list[str] = []
        candidate_keys: list[str] = []
        for raw in raw_list[start : start + step]:
            s = str(raw)
            key = s.replace("-", "").upper()
            if key in local_visited:
                continue
            local_visited.add(key)
            candidates.append(s)
            candidate_keys.append(key)
        if not candidates:
            continue
        codes, deletions, counts = a3m_columns(candidates)
        accepted = counts == num_residues
        n_accepted = int(accepted.sum())
        if not n_accepted:
            continue
        if n_accepted < len(candidates):
            columns = np.repeat(accepted, counts)
            codes, deletions = codes[columns], deletions[columns]
        res_blocks.append(map_code_points(codes, residue_lookup, _residue).reshape(n_accepted, num_residues))
        del_blocks.append(deletions.astype(np.float32).reshape(n_accepted, num_residues))
        kept_keys += [key for key, ok in zip(candidate_keys, accepted, strict=True) if ok]
        n_body += n_accepted
    if not n_body:
        return _empty()
    if limit is not None and n_body > limit:
        kept_keys = kept_keys[: 1 + limit]
    body = torch.as_tensor(np.concatenate(res_blocks)[:limit], device=query_row.device)
    body_del = torch.as_tensor(np.concatenate(del_blocks)[:limit], device=query_del.device)
    msa = torch.cat([query_row, body], dim=0)
    deletion = torch.cat([query_del, body_del], dim=0)
    n_rows = msa.shape[0]
    paired = torch.zeros(n_rows, num_residues, dtype=torch.float32)
    paired[0, :] = 1.0  # canonical query row is always paired
    return msa, deletion, paired, kept_keys


_TOKEN_TO_ONE = None


def _unkable_letter(token_id: int) -> str:
    """Map a Boltz2 token id back to a 1-letter MSA char.

    Used to build the dedup key for the canonical query row so it
    collapses with file-query rows that were tokenised the same way.
    """
    global _TOKEN_TO_ONE
    if _TOKEN_TO_ONE is None:
        # Lazy build: invert prot/rna/dna letter→token maps; use the first
        # one-letter symbol that maps to each token id.
        from bionemo_ir.models.boltz2.const import (
            dna_letter_to_token,
            prot_letter_to_token,
            rna_letter_to_token,
            token_ids,
        )

        candidates = {}
        for letter, three in prot_letter_to_token.items():
            tid = token_ids.get(three)
            if tid is not None:
                candidates.setdefault(tid, letter)
        for letter, t in rna_letter_to_token.items():
            tid = token_ids.get(t)
            if tid is not None:
                candidates.setdefault(tid, letter)
        for letter, t in dna_letter_to_token.items():
            tid = token_ids.get(t)
            if tid is not None:
                candidates.setdefault(tid, letter)
        _TOKEN_TO_ONE = candidates
    return _TOKEN_TO_ONE.get(int(token_id), "X").upper()


def _query_token(token: Token) -> int:
    """The residue type of a token in the query row of its MSA.

    OSS builds the row from the residues of the structure, whose type is the unknown protein token for a modified
    residue. The token's own ``res_type`` is the unknown token of the chain's molecule type, which differs for RNA
    and DNA.
    """
    return token.res_type if not token.modified else unk_token_ids["PROTEIN"]


def process_msa_features(
    tokens: list[Token],
    msa_parsed_per_chain: list[Any | None] | None = None,
    paired_msa_per_chain: list[Any | None] | None = None,
    max_seqs: int = 16384,
    max_paired: int = 8192,
    max_tokens: int | None = None,
    pad_to_max_seqs: bool = False,
    compact: bool = False,
) -> dict[str, torch.Tensor]:
    """Build MSA feature tensors with optional taxonomy-paired rows."""
    from bionemo_ir.models.boltz2.const import prot_letter_to_token

    num_residues = len(tokens)
    # Per-chain default query rows (used when a chain has no MSA): take the
    # chain's token res_types in order. Matches OSS ``dummy_msa``.
    num_chains = max((t.asym_id for t in tokens), default=-1) + 1
    chain_tokens: list[list[int]] = [[] for _ in range(num_chains)]
    for t in tokens:
        chain_tokens[t.asym_id].append(_query_token(t))

    if msa_parsed_per_chain is None or (hasattr(msa_parsed_per_chain, "__len__") and len(msa_parsed_per_chain) == 0):
        default_q = [_query_token(t) for t in tokens] if num_chains > 0 else None
        msa, deletion, paired, _ = _msa_from_parsed(None, num_residues, prot_letter_to_token, default_query=default_q)
    else:
        residues_per_chain = [len(c) for c in chain_tokens]

        # Per-chain dedup set covers BOTH the paired and unpaired pools so
        # sequences in the paired pool are not double-counted in the
        # unpaired pool (matches OSS main.py CSV-combined behavior).
        chain_visited: list[set[str]] = [set() for _ in range(num_chains)]

        # Parse paired (taxonomy) MSA FIRST so rows that appear in BOTH pools
        # land in the paired pool (with paired=1) rather than being absorbed
        # into the unpaired pool.
        paired_parts_msa, paired_parts_del = [], []
        n_taxonomy_pairs = 0
        if paired_msa_per_chain is not None and len(paired_msa_per_chain) > 0:
            for i in range(num_chains):
                Lc = residues_per_chain[i]
                pp = paired_msa_per_chain[i] if i < len(paired_msa_per_chain) else None
                pm, pd, _, _ = _msa_from_parsed(
                    pp, Lc, prot_letter_to_token, default_query=chain_tokens[i], visited=chain_visited[i]
                )
                paired_parts_msa.append(pm)
                paired_parts_del.append(pd)
            n_taxonomy_pairs = max((pm.shape[0] - 1 for pm in paired_parts_msa), default=0)

        # Parse unpaired MSA per chain; the shared dedup set already
        # contains the paired keys so duplicates are filtered out.
        parts_msa, parts_del, parts_paired = [], [], []
        for i in range(num_chains):
            Lc = residues_per_chain[i]
            mp = msa_parsed_per_chain[i] if i < len(msa_parsed_per_chain) else None
            # The body keeps at most max_seqs - 1 rows, paired rows first, so
            # later unpaired rows never reach the output.
            n_paired_body = paired_parts_msa[i].shape[0] - 1 if paired_parts_msa else 0
            m, d, p, _ = _msa_from_parsed(
                mp,
                Lc,
                prot_letter_to_token,
                default_query=chain_tokens[i],
                visited=chain_visited[i],
                limit=max(max_seqs - 1 - n_paired_body, 0),
            )
            parts_msa.append(m)
            parts_del.append(d)
            parts_paired.append(p)

        # OSS ``parse_csv`` assigns taxonomy=0 to the query row (``key=0``
        # in the production CSV); ``construct_paired_msa`` then groups those
        # tax=0 entries cross-chain and emits one "query self-pair" row after
        # the initial query. That tax=0 marking only exists when the OSS
        # pre-processing reads paired CSV input — a3m parsing leaves
        # taxonomy=-1, ``taxonomy_map`` ends up empty (``construct_paired_msa``
        # filters tax==-1, then drops single-occurrence groups), and upstream
        # emits NO self-pair row.
        #
        # Gate on the presence of actual taxonomy pairs (n_taxonomy_pairs>0)
        # rather than chain count: if no paired MSA contributed any rows,
        # we're in the a3m-only no-taxonomy case and must NOT emit the
        # self-pair row. Otherwise multi-chain a3m inputs over-count by one.
        has_query_self_pair = n_taxonomy_pairs > 0 and min(max_paired, max_seqs) > 1
        paired_header_rows = 1 + int(has_query_self_pair)
        # OSS counts the canonical query and optional taxonomy=0 self-pair
        # toward both limits. Reserve those rows before capping taxonomy pairs
        # so a saturated paired MSA cannot produce max_seqs + 1 or +2 rows.
        n_taxonomy_pairs = min(
            n_taxonomy_pairs,
            max(max_paired - paired_header_rows, 0),
            max(max_seqs - paired_header_rows, 0),
        )

        # OSS quirk: ``construct_paired_msa`` builds ``available[c]`` using a
        # malformed ``visited`` set (the comprehension nests tax_id and
        # (chain, seq_idx) so the membership test never matches). The result
        # is that paired sequences also flow into the "unpaired body". Match
        # that: per-chain body = paired_non_query ++ unpaired_non_query in
        # the order they were parsed.
        body_msa = []
        body_del = []
        for i in range(num_chains):
            parts = []
            parts_d = []
            if paired_parts_msa and paired_parts_msa[i].shape[0] > 1:
                parts.append(paired_parts_msa[i][1:])
                parts_d.append(paired_parts_del[i][1:])
            if parts_msa[i].shape[0] > 1:
                parts.append(parts_msa[i][1:])
                parts_d.append(parts_del[i][1:])
            if parts:
                body_msa.append(torch.cat(parts, dim=0))
                body_del.append(torch.cat(parts_d, dim=0))
            else:
                body_msa.append(torch.zeros((0, residues_per_chain[i]), dtype=torch.long))
                body_del.append(torch.zeros((0, residues_per_chain[i]), dtype=torch.float32))
        max_non_query = max((b.shape[0] for b in body_msa), default=0)

        n_header = 1 + (1 if has_query_self_pair else 0) + n_taxonomy_pairs
        max_unpaired = max(max_seqs - n_header, 0)
        max_non_query = min(max_non_query, max_unpaired)
        total_rows = n_header + max_non_query
        gap_id = token_ids["-"]
        msa = torch.full((total_rows, num_residues), gap_id, dtype=torch.long)
        deletion = torch.zeros(total_rows, num_residues, dtype=torch.float32)
        paired = torch.zeros(total_rows, num_residues, dtype=torch.float32)

        # Per-chain MSA presence flag (used in the self-pair row to mask out
        # ligand / no-MSA chains the way OSS does).
        chain_has_msa = [
            (
                i < len(msa_parsed_per_chain)
                and msa_parsed_per_chain[i] is not None
                and msa_parsed_per_chain[i].get("raw")
            )
            or (
                paired_msa_per_chain is not None
                and i < len(paired_msa_per_chain)
                and paired_msa_per_chain[i] is not None
                and paired_msa_per_chain[i].get("raw")
            )
            for i in range(num_chains)
        ]

        col = 0
        for i in range(num_chains):
            Lc = residues_per_chain[i]
            # Row 0: canonical query (always — every chain contributes its
            # own residue tokens here, even ligand-only chains).
            msa[0, col : col + Lc] = parts_msa[i][0]
            deletion[0, col : col + Lc] = parts_del[i][0]
            paired[0, col : col + Lc] = 1.0

            r_off = 1

            # Query self-pair (OSS taxonomy=0 cross-chain row).
            # Only chains in the taxonomy=0 group (i.e. those that have an
            # MSA contributing a tax=0 query) get the canonical query here;
            # ligand / no-MSA chains receive gaps and paired=0, matching
            # OSS ``construct_paired_msa`` behavior for missing chains in a
            # taxonomy group.
            if has_query_self_pair:
                if chain_has_msa[i]:
                    msa[r_off, col : col + Lc] = parts_msa[i][0]
                    deletion[r_off, col : col + Lc] = parts_del[i][0]
                    paired[r_off, col : col + Lc] = 1.0
                # else: leave gap (msa is gap-initialised) and paired=0.
                r_off += 1

            # Taxonomy-paired rows from paired MSA non-query seqs.
            # OSS marks ``paired=1`` only for chains that are *in* the
            # taxonomy group (i.e. chains whose paired MSA actually has a
            # sequence at that index). Chains without an MSA entry receive
            # gaps and ``paired=0``.
            if paired_parts_msa:
                pm = paired_parts_msa[i]
                pd = paired_parts_del[i]
                n_avail = pm.shape[0] - 1
                for j in range(n_taxonomy_pairs):
                    if j < n_avail:
                        msa[r_off + j, col : col + Lc] = pm[1 + j]
                        deletion[r_off + j, col : col + Lc] = pd[1 + j]
                        paired[r_off + j, col : col + Lc] = 1.0
                    # else: chain doesn't contribute to this taxonomy → leave
                    # msa as gap and paired as 0.
            r_off += n_taxonomy_pairs

            # Unpaired (body) rows: per-chain available pool after cross-pool
            # dedup. Each chain pops sequentially; chains with fewer rows are
            # padded with gaps for the remaining columns.
            n_body = min(body_msa[i].shape[0], max_non_query)
            if n_body > 0:
                msa[r_off : r_off + n_body, col : col + Lc] = body_msa[i][:n_body]
                deletion[r_off : r_off + n_body, col : col + Lc] = body_del[i][:n_body]
            col += Lc
    # Keep layout (N_MSA, L) to match Boltz2 featurizerv2; do not transpose.
    msa_mask = torch.ones_like(msa, dtype=torch.float32)
    profile = msa_profile(msa, num_tokens)

    # Real per-row deletion counts, matching the reference implementation in
    # the upstream Boltz project (an external dependency, not vendored here:
    # https://github.com/jwohlwend/boltz), file
    # ``src/boltz/data/feature/featurizerv2.py`` — its
    # ``construct_paired_msa`` reads the full ``all_deletions`` array per
    # chain.
    #
    # NOTE — historical upstream bug: an older ``construct_paired_msa``
    # reassigned ``chain_deletions`` to a slice of itself inside the inner
    # loop, e.g.::
    #
    #     chain_deletions = chain_msa.deletions
    #     for sequence in chain_msa.sequences:
    #         ...
    #         chain_deletions = chain_deletions[del_start:del_end]
    #
    # After the first sequence, ``chain_deletions`` was a slice of itself, so
    # every subsequent ``[del_start:del_end]`` indexed into the already-shortened
    # array and came out empty — silently dropping all non-query deletion counts
    # (``deletion_value`` became all zero). That bug is fixed in current
    # upstream Boltz, so we compute and use the real deletions here. Zeroing
    # them diverges from upstream and measurably degrades lDDT on MSA-bearing
    # protein samples.
    has_deletion = deletion > 0
    deletion_val = np.pi / 2 * np.arctan(deletion.numpy() / 3)
    deletion_val = torch.from_numpy(deletion_val.astype(np.float32))
    deletion_mean = deletion_val.mean(dim=0)
    if pad_to_max_seqs and msa.shape[0] < max_seqs:
        pl = max_seqs - msa.shape[0]
        msa = pad_dim(msa, 0, pl, token_ids["-"])
        paired = pad_dim(paired, 0, pl)
        msa_mask = pad_dim(msa_mask, 0, pl)
        has_deletion = pad_dim(has_deletion.float(), 0, pl).bool()
        deletion_val = pad_dim(deletion_val, 0, pl)
        deletion_mean = pad_dim(deletion_mean.unsqueeze(0), 0, pl).squeeze(0)
    if max_tokens is not None and num_residues < max_tokens:
        pl = max_tokens - num_residues
        msa = pad_dim(msa, 1, pl, token_ids["-"])
        paired = pad_dim(paired, 1, pl)
        msa_mask = pad_dim(msa_mask, 1, pl)
        has_deletion = pad_dim(has_deletion.float(), 1, pl).bool()
        deletion_val = pad_dim(deletion_val, 1, pl)
        profile = pad_dim(profile, 0, pl)
        deletion_mean = pad_dim(deletion_mean, 0, pl)
    return {
        "msa": msa.to(torch.uint8) if compact else msa,
        "msa_paired": paired.bool() if compact else paired,
        "deletion_value": deletion_val,
        "has_deletion": has_deletion,
        "deletion_mean": deletion_mean,
        "profile": profile,
        "msa_mask": msa_mask.bool() if compact else msa_mask,
    }


def load_dummy_templates_features(tdim: int, num_tokens_val: int) -> dict[str, torch.Tensor]:
    """Dummy template features (no templates)."""
    res_type = torch.zeros(tdim, num_tokens_val, dtype=torch.long)
    res_type = one_hot(res_type, num_classes=num_tokens)
    frame_rot = torch.zeros(tdim, num_tokens_val, 3, 3, dtype=torch.float32)
    frame_t = torch.zeros(tdim, num_tokens_val, 3, dtype=torch.float32)
    cb_coords = torch.zeros(tdim, num_tokens_val, 3, dtype=torch.float32)
    ca_coords = torch.zeros(tdim, num_tokens_val, 3, dtype=torch.float32)
    frame_mask = torch.zeros(tdim, num_tokens_val, dtype=torch.float32)
    cb_mask = torch.zeros(tdim, num_tokens_val, dtype=torch.float32)
    template_mask = torch.zeros(tdim, num_tokens_val, dtype=torch.float32)
    query_to_template = torch.zeros(tdim, num_tokens_val, dtype=torch.long)
    visibility_ids = torch.zeros(tdim, num_tokens_val, dtype=torch.float32)
    return {
        "template_restype": res_type,
        "template_frame_rot": frame_rot,
        "template_frame_t": frame_t,
        "template_cb": cb_coords,
        "template_ca": ca_coords,
        "template_mask_cb": cb_mask,
        "template_mask_frame": frame_mask,
        "template_mask": template_mask,
        "query_to_template": query_to_template,
        "visibility_ids": visibility_ids,
    }


def _stack_idx(items: list[dict], expected_arity: int) -> torch.Tensor:
    """Stack per-constraint ``atom_idxs`` tuples into a ``(arity, N)`` tensor."""
    if not items:
        return torch.empty((expected_arity, 0), dtype=torch.long)
    rows = []
    for c in items:
        idxs = list(c["atom_idxs"])
        if len(idxs) != expected_arity:
            raise ValueError(f"constraint atom_idxs arity mismatch: expected {expected_arity}, got {len(idxs)} for {c}")
        rows.append(idxs)
    arr = np.asarray(rows, dtype=np.int64).T  # (arity, N)
    return torch.from_numpy(arr).long()


def process_residue_constraint_features(
    constraints: dict | None = None,
) -> dict[str, torch.Tensor]:
    """Build constraint feature tensors from per-residue RDKit constraints.

    ``constraints`` is a dict with optional keys ``rdkit_bounds``,
    ``chiral_atoms``, ``stereo_bonds``, ``planar_bonds``, ``planar_ring_5``,
    and ``planar_ring_6``. Each value is a list of per-constraint dicts whose
    ``atom_idxs`` are already shifted to global atom indices. Missing or
    empty keys fall through to zero-sized tensors that the model consumes
    safely.
    """
    c = constraints or {}
    rdkit_bounds = c.get("rdkit_bounds") or []
    chiral_atoms = c.get("chiral_atoms") or []
    stereo_bonds = c.get("stereo_bonds") or []
    planar_bonds = c.get("planar_bonds") or []
    planar_ring_5 = c.get("planar_ring_5") or []
    planar_ring_6 = c.get("planar_ring_6") or []

    rdkit_bounds_index = _stack_idx(rdkit_bounds, expected_arity=2)
    if rdkit_bounds:
        rdkit_bounds_bond_mask = torch.tensor([bool(c["is_bond"]) for c in rdkit_bounds], dtype=torch.bool)
        rdkit_bounds_angle_mask = torch.tensor([bool(c["is_angle"]) for c in rdkit_bounds], dtype=torch.bool)
        rdkit_upper_bounds = torch.tensor([float(c["upper_bound"]) for c in rdkit_bounds], dtype=torch.float32)
        rdkit_lower_bounds = torch.tensor([float(c["lower_bound"]) for c in rdkit_bounds], dtype=torch.float32)
    else:
        rdkit_bounds_bond_mask = torch.empty(0, dtype=torch.bool)
        rdkit_bounds_angle_mask = torch.empty(0, dtype=torch.bool)
        rdkit_upper_bounds = torch.empty(0, dtype=torch.float32)
        rdkit_lower_bounds = torch.empty(0, dtype=torch.float32)

    chiral_atom_index = _stack_idx(chiral_atoms, expected_arity=4)
    chiral_reference_mask = (
        torch.tensor([bool(c["is_reference"]) for c in chiral_atoms], dtype=torch.bool)
        if chiral_atoms
        else torch.empty(0, dtype=torch.bool)
    )
    chiral_atom_orientations = (
        torch.tensor([bool(c["is_r"]) for c in chiral_atoms], dtype=torch.bool)
        if chiral_atoms
        else torch.empty(0, dtype=torch.bool)
    )

    stereo_bond_index = _stack_idx(stereo_bonds, expected_arity=4)
    stereo_reference_mask = (
        torch.tensor([bool(c["is_reference"]) for c in stereo_bonds], dtype=torch.bool)
        if stereo_bonds
        else torch.empty(0, dtype=torch.bool)
    )
    stereo_bond_orientations = (
        torch.tensor([bool(c["is_e"]) for c in stereo_bonds], dtype=torch.bool)
        if stereo_bonds
        else torch.empty(0, dtype=torch.bool)
    )

    planar_bond_index = _stack_idx(planar_bonds, expected_arity=6)
    planar_ring_5_index = _stack_idx(planar_ring_5, expected_arity=5)
    planar_ring_6_index = _stack_idx(planar_ring_6, expected_arity=6)

    return {
        "rdkit_bounds_index": rdkit_bounds_index,
        "rdkit_bounds_bond_mask": rdkit_bounds_bond_mask,
        "rdkit_bounds_angle_mask": rdkit_bounds_angle_mask,
        "rdkit_upper_bounds": rdkit_upper_bounds,
        "rdkit_lower_bounds": rdkit_lower_bounds,
        "chiral_atom_index": chiral_atom_index,
        "chiral_reference_mask": chiral_reference_mask,
        "chiral_atom_orientations": chiral_atom_orientations,
        "stereo_bond_index": stereo_bond_index,
        "stereo_reference_mask": stereo_reference_mask,
        "stereo_bond_orientations": stereo_bond_orientations,
        "planar_bond_index": planar_bond_index,
        "planar_ring_5_index": planar_ring_5_index,
        "planar_ring_6_index": planar_ring_6_index,
    }


def process_chain_feature_constraints(
    structure: Structure | None,
) -> dict[str, torch.Tensor]:
    """Upstream-aligned: connected_chain/atom_index from bonds;
    symmetric_chain_index from entity_id. Mirrors
    ``process_chain_feature_constraints``
    (``boltz/data/feature/featurizerv2.py``).
    """
    empty_2_0 = torch.empty((2, 0), dtype=torch.long)
    if structure is None:
        return {
            "connected_chain_index": empty_2_0,
            "connected_atom_index": empty_2_0,
            "symmetric_chain_index": empty_2_0,
        }
    if structure.bonds and len(structure.bonds) > 0:
        connected_chain_index, connected_atom_index = [], []
        for bond in structure.bonds:
            if bond.chain_1 == bond.chain_2:
                continue
            connected_chain_index.append([bond.chain_1, bond.chain_2])
            connected_atom_index.append([bond.atom_1, bond.atom_2])
        if connected_chain_index:
            connected_chain_index = torch.tensor(connected_chain_index, dtype=torch.long).T
            connected_atom_index = torch.tensor(connected_atom_index, dtype=torch.long).T
        else:
            connected_chain_index = torch.empty((2, 0), dtype=torch.long)
            connected_atom_index = torch.empty((2, 0), dtype=torch.long)
    else:
        connected_chain_index = torch.empty((2, 0), dtype=torch.long)
        connected_atom_index = torch.empty((2, 0), dtype=torch.long)

    symmetric_chain_index_list: list[list[int]] = []
    chains = structure.chains
    for i in range(len(chains)):
        for j in range(i + 1, len(chains)):
            if chains[i].entity_id == chains[j].entity_id:
                symmetric_chain_index_list.append([i, j])
    if symmetric_chain_index_list:
        symmetric_chain_index = torch.tensor(symmetric_chain_index_list, dtype=torch.long).T
    else:
        symmetric_chain_index = torch.empty((2, 0), dtype=torch.long)
    return {
        "connected_chain_index": connected_chain_index,
        "connected_atom_index": connected_atom_index,
        "symmetric_chain_index": symmetric_chain_index,
    }


def process_contact_feature_constraints(
    tokens: list[Token] | None = None,
    structure: Structure | None = None,
    pocket_constraints: list[dict] | None = None,
    contact_constraints: list[dict] | None = None,
) -> dict[str, torch.Tensor]:
    """Atom-pair features of the contact potential for the pocket and contact constraints with ``force``.

    A forced pocket pairs every binder atom with the atoms of each pocket token. A forced contact pairs the atoms
    of its two tokens. The returned pair indices refer to the original structure's global atom order. Each group
    of pairs shares a union index, and every pair has its negation mask set. Unforced constraints add no pairs.

    Args:
        tokens: Tokens with resolved structure sites and global atom ranges. Without tokens the pair list is empty.
        structure: Source structure used to look up binder atom ranges. Required only for forced pockets.
        pocket_constraints: Resolved binder ``asym_id`` values and pocket sites. Each site pairs an ``asym_id`` with
            a zero-based residue index within the chain or a global ligand atom index.
        contact_constraints: Pairs of resolved sites with a distance limit. Only entries with ``force=True`` apply.
    """
    pair_index: list[torch.Tensor] = []
    union_index: list[torch.Tensor] = []
    thresholds: list[torch.Tensor] = []

    def add(rows: range, cols: range, max_distance: float) -> None:
        pairs = torch.cartesian_prod(torch.arange(rows.start, rows.stop), torch.arange(cols.start, cols.stop)).T
        pair_index.append(pairs)
        union_index.append(torch.full((pairs.shape[1],), len(union_index), dtype=torch.long))
        thresholds.append(torch.full((pairs.shape[1],), max_distance, dtype=torch.float32))

    for pocket in pocket_constraints or []:
        if not pocket["force"] or structure is None or tokens is None:
            continue
        binder_chain = structure.chains[int(pocket["binder"])]
        binder_atoms = range(binder_chain.atom_idx, binder_chain.atom_idx + binder_chain.atom_num)
        sites = {(int(a), int(i)) for a, i in pocket["contacts"]}
        for token in tokens:
            if token_site(token) in sites:
                add(binder_atoms, range(token.atom_idx, token.atom_idx + token.atom_num), pocket["max_distance"])

    for contact in contact_constraints or []:
        if not contact["force"] or tokens is None:
            continue
        site1, site2 = (tuple(int(v) for v in contact[k]) for k in ("token1", "token2"))
        token1 = next((t for t in tokens if token_site(t) == site1), None)
        token2 = next((t for t in tokens if token_site(t) == site2), None)
        if token1 is not None and token2 is not None:
            add(
                range(token1.atom_idx, token1.atom_idx + token1.atom_num),
                range(token2.atom_idx, token2.atom_idx + token2.atom_num),
                contact["max_distance"],
            )

    if not pair_index:
        return {
            "contact_pair_index": torch.empty((2, 0), dtype=torch.long),
            "contact_union_index": torch.empty(0, dtype=torch.long),
            "contact_negation_mask": torch.empty(0, dtype=torch.bool),
            "contact_thresholds": torch.empty(0, dtype=torch.float32),
        }
    union = torch.cat(union_index)
    return {
        "contact_pair_index": torch.cat(pair_index, dim=1),
        "contact_union_index": union,
        "contact_negation_mask": torch.ones_like(union, dtype=torch.bool),
        "contact_thresholds": torch.cat(thresholds),
    }
