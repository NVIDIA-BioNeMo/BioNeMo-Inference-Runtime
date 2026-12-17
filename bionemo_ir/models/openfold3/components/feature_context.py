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
"""OpenFold3 ContextGenerator: parse InputParsed into structural context.

Builds per-token and per-atom structural data from protein sequences using
Biotite CCD for accurate atom arrays, parses MSA files, and stores
everything in a context dict for downstream feature generators.
"""

from __future__ import annotations

import logging
import os
import random
import threading
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import cache, lru_cache, partial
from typing import TYPE_CHECKING, Any

import numpy as np

from bionemo_ir._extras import pipeline_extra
from bionemo_ir.data.features.rng import _python_rng
from bionemo_ir.data.schemas.basic import InputParsed
from bionemo_ir.experimental.workflows.components import ContextGeneratorBase
from bionemo_ir.models.openfold3.const import (
    _PROTEIN_1TO3,
    DNA_RESTYPE_1TO3,
    GAP_IDX,
    MOL_TYPE_DNA,
    MOL_TYPE_LIGAND,
    MOL_TYPE_PROTEIN,
    MOL_TYPE_RNA,
    MSA_CHAR_TO_IDX,
    POLYMER_TYPE_TO_MOL_TYPE,
    RNA_1_TO_IDX,
    RNA_RESTYPE_1TO3,
    UNK_IDX,
)

if TYPE_CHECKING:
    import biotite.structure as struc
    from rdkit import Chem
    from rdkit.Chem.rdDistGeom import EmbedParameters


@cache
def _ensure_chem_deps() -> None:
    """Load optional modules at first use. Python serializes imports of the same module."""
    global AllChem, Chem, Point3D, biotite_to_mol, rdBase, struc_info
    with pipeline_extra():
        import biotite.structure.info as struc_info
        from biotite.interface.rdkit import to_mol as biotite_to_mol
        from rdkit import Chem, rdBase
        from rdkit.Chem import AllChem
        from rdkit.Geometry import Point3D


def __getattr__(name: str) -> Any:
    """Keep the module's chemistry tools accessible before the first feature request."""
    if name in {"AllChem", "Chem", "Point3D", "biotite_to_mol", "rdBase", "struc_info"}:
        _ensure_chem_deps()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# MSA character dispatch
# ---------------------------------------------------------------------------

# Module-level set to suppress repeated warnings for the same (char, mol_type)
# pair, so malformed input cannot flood the log.
_seen_unknown_msa_chars: set[tuple[str, int]] = set()


def _resolve_msa_char(char: str, mol_type: int) -> int:
    """Polymer-type-aware MSA char -> 32-class restype index dispatch.

    Args:
        char: Single MSA character (e.g. 'A', 'U', '-').
        mol_type: Molecule type integer (MOL_TYPE_PROTEIN/RNA/DNA/LIGAND).

    Returns:
        Restype index in the 32-class vocabulary.

    Dispatch rules:
      - Gap chars ('-', '.') -> GAP_IDX for all mol_types.
      - MOL_TYPE_PROTEIN -> MSA_CHAR_TO_IDX.get(char.upper(), UNK_IDX)
        (backward compat).
      - MOL_TYPE_RNA -> RNA_1_TO_IDX.get(char.upper(), UNK_IDX); unknown
        chars log a WARNING once per unique (char, mol_type) pair.
      - MOL_TYPE_DNA / MOL_TYPE_LIGAND -> GAP_IDX unconditionally (zero-fill:
        DNA never has an MSA, and ligands are always atomized).
    """
    if char in ("-", "."):
        return GAP_IDX

    c_upper = char.upper()

    if mol_type == MOL_TYPE_PROTEIN:
        return MSA_CHAR_TO_IDX.get(c_upper, UNK_IDX)

    if mol_type == MOL_TYPE_RNA:
        idx = RNA_1_TO_IDX.get(c_upper)
        if idx is not None:
            return idx
        # Unknown RNA MSA char — warn once per unique (char, mol_type)
        key = (c_upper, mol_type)
        if key not in _seen_unknown_msa_chars:
            _seen_unknown_msa_chars.add(key)
            _logger.warning("Unknown RNA MSA char %r; falling back to UNK_IDX", char)
        return UNK_IDX

    if mol_type in (MOL_TYPE_DNA, MOL_TYPE_LIGAND):
        # DNA/LIGAND positions are always zero-filled — no MSA for these.
        return GAP_IDX

    # Unknown mol_type — warn and return UNK_IDX
    _logger.warning("Unknown mol_type %d in _resolve_msa_char; returning UNK_IDX", mol_type)
    return UNK_IDX


# ---------------------------------------------------------------------------
# Biotite CCD helpers (cached)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=500)
def _get_residue_from_ccd(ccd_code: str) -> struc.AtomArray:
    """Get a residue AtomArray from Biotite CCD, heavy atoms only, no OXT."""
    _ensure_chem_deps()
    res = struc_info.residue(ccd_code)
    res = res[res.element != "H"]
    res = res[res.atom_name != "OXT"]
    return res


@lru_cache(maxsize=500)
def _get_residue_from_ccd_with_oxt(ccd_code: str) -> struc.AtomArray:
    """Get a residue AtomArray with OXT kept (for RDKit conformer gen)."""
    _ensure_chem_deps()
    res = struc_info.residue(ccd_code)
    res = res[res.element != "H"]
    return res


# ---------------------------------------------------------------------------
# Nucleotide CCD helpers
# ---------------------------------------------------------------------------


@lru_cache(maxsize=500)
def _get_nucleotide_from_ccd(ccd_code: str) -> struc.AtomArray:
    """Heavy atoms only, phosphate leaving groups removed (OP3, O3P).

    RNA/DNA polymer linkage leaving atoms are OP3 and O3P. The @lru_cache
    bounds biotite CCD disk-read overhead.
    """
    _ensure_chem_deps()
    res = struc_info.residue(ccd_code)
    res = res[res.element != "H"]
    res = res[~np.isin(res.atom_name, ["OP3", "O3P"])]
    return res


@lru_cache(maxsize=500)
def _get_nucleotide_from_ccd_with_leaving(ccd_code: str) -> struc.AtomArray:
    """Heavy atoms only, leaving groups kept (for RDKit topology).

    Leaving groups (OP3/O3P) are retained for correct bond topology during
    RDKit conformer generation, then filtered out in structure building. The
    @lru_cache bounds biotite CCD disk-read overhead.
    """
    _ensure_chem_deps()
    res = struc_info.residue(ccd_code)
    res = res[res.element != "H"]
    return res


@lru_cache(maxsize=500)
def _nucleotide_rdkit_topology(ccd_code: str) -> tuple[Chem.Mol, np.ndarray]:
    """Cache sanitized CCD connectivity without sharing a conformer."""
    _ensure_chem_deps()
    res_full = _get_nucleotide_from_ccd_with_leaving(ccd_code)
    mol = biotite_to_mol(res_full, kekulize=True)
    Chem.SanitizeMol(mol)
    mol.RemoveConformer(0)
    crop_mask = np.array([name not in ("OP3", "O3P") for name in res_full.atom_name], dtype=bool)
    return mol, crop_mask


# Embedding releases the GIL; gains flatten past 16.
_CONFORMER_WORKERS = min(16, len(os.sched_getaffinity(0)))
_STDLIB_THREAD_POOL_EXECUTOR = ThreadPoolExecutor
_CONFORMER_POOL_LOCK = threading.Lock()
_CONFORMER_POOL: tuple[int, ThreadPoolExecutor] | None = None


def _get_conformer_pool() -> ThreadPoolExecutor:
    """Return a process-local persistent conformer pool, recreated after fork."""
    global _CONFORMER_POOL
    with _CONFORMER_POOL_LOCK:
        pid = os.getpid()
        if _CONFORMER_POOL is None or _CONFORMER_POOL[0] != pid:
            _CONFORMER_POOL = (
                pid,
                _STDLIB_THREAD_POOL_EXECUTOR(max_workers=_CONFORMER_WORKERS, thread_name_prefix="bioir-conformer"),
            )
        return _CONFORMER_POOL[1]


def _reset_conformer_pool() -> None:
    global _CONFORMER_POOL_LOCK, _CONFORMER_POOL
    _CONFORMER_POOL_LOCK = threading.Lock()
    _CONFORMER_POOL = None


def _acquire_conformer_pool_lock() -> None:
    _CONFORMER_POOL_LOCK.acquire()


def _release_conformer_pool_lock() -> None:
    _CONFORMER_POOL_LOCK.release()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_acquire_conformer_pool_lock,
        after_in_parent=_release_conformer_pool_lock,
        after_in_child=_reset_conformer_pool,
    )


def _etkdg_params(random_seed: int) -> EmbedParameters:
    _ensure_chem_deps()
    params = AllChem.ETKDGv3()
    params.randomSeed = random_seed
    params.clearConfs = False
    return params


def _params_key(params: EmbedParameters) -> tuple:
    """Every scalar embedding setting except the seed, plus the RDKit version.

    Bounds matrices, CPCI and coordinate maps are write-only on
    ``EmbedParameters`` and so are not part of the key; no caller sets them.
    """
    _ensure_chem_deps()
    settings = []
    for name in dir(params):
        if name.startswith("_") or name == "randomSeed":
            continue
        value = getattr(params, name)
        if isinstance(value, (bool, int, float, str)):
            settings.append((name, value))
    return (rdBase.rdkitVersion, *settings)


_FINGERPRINTS: dict[tuple, tuple] = {}


def _etkdg_fingerprint() -> tuple:
    """Key the settings ``_etkdg_params`` gives every embedding now, so a changed setting misses.

    Equal fingerprints come back as one object: cache keys holding it then
    compare by identity instead of field by field on every lookup.
    """
    fingerprint = _params_key(_etkdg_params(0))
    return _FINGERPRINTS.setdefault(fingerprint, fingerprint)


_CONFORMER_CACHE_SIZE = 16384


class _ConformerCache:
    """Process-wide LRU of embedded reference conformers.

    ETKDG is deterministic for a topology, parameter set and seed, and the
    request RNG hands every request with the same seed the same seed
    sequence. Repeated requests, and requests sharing a leading chain, thus
    re-embed the same keys; this cache returns the earlier result instead.

    Entries hold conformer coordinates only. The first mol stored for a
    (kind, CCD code) is kept as that code's template, and a hit is a copy
    of the template with the entry's coordinates written in: embeddings of
    one topology differ only in coordinates. A template leaves with the
    last entry of its code. Callers get copies, never stored objects.

    Args:
        maxsize: Most entries kept; least recently used ones are evicted.
    """

    def __init__(self, maxsize: int) -> None:
        self.maxsize = maxsize
        self._entries: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self._templates: dict[tuple, list] = {}
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, key: tuple) -> tuple[Chem.Mol, np.ndarray] | None:
        with self._lock:
            positions = self._entries.get(key)
            if positions is None:
                return None
            self._entries.move_to_end(key)
            template, crop_mask, _ = self._templates[key[:2]]
            mol = Chem.Mol(template)
        mol.GetConformer().SetPositions(positions)
        return mol, crop_mask.copy()

    def put(self, key: tuple, mol: Chem.Mol, crop_mask: np.ndarray) -> None:
        self.put_many([(key, mol, crop_mask)])

    def put_many(self, items: list[tuple[tuple, Chem.Mol, np.ndarray]]) -> None:
        if self.maxsize <= 0:
            return
        _ensure_chem_deps()
        entries = [(key, mol.GetConformer().GetPositions(), mol, crop_mask) for key, mol, crop_mask in items]
        with self._lock:
            for key, positions, mol, crop_mask in entries:
                if key not in self._entries:
                    template = self._templates.get(key[:2])
                    if template is None:
                        self._templates[key[:2]] = [Chem.Mol(mol), crop_mask.copy(), 1]
                    else:
                        template[2] += 1
                self._entries[key] = positions
                self._entries.move_to_end(key)
            while len(self._entries) > self.maxsize:
                evicted, _ = self._entries.popitem(last=False)
                template = self._templates[evicted[:2]]
                template[2] -= 1
                if template[2] == 0:
                    del self._templates[evicted[:2]]

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._templates.clear()


_CONFORMERS = _ConformerCache(_CONFORMER_CACHE_SIZE)


def _conformer_key(kind: str, ccd_code: str, random_seed: int | None, fingerprint: tuple) -> tuple:
    return (kind, ccd_code, random_seed, fingerprint)


def _embed_conformer(
    mol_h: Chem.Mol,
    random_seed: int | None = None,
    *,
    retry_seed: Callable[[], int] | None = None,
) -> tuple[int, bool]:
    """Embed one 3-D conformer into *mol_h*.

    Returns:
        The conformer id (-1 on failure), and whether it came from the first,
        seeded attempt; only such a conformer is a function of the seed alone.
    """
    _ensure_chem_deps()
    if mol_h.GetNumAtoms() == 1:
        conf = Chem.Conformer(1)
        conf.SetAtomPosition(0, Point3D(0.0, 0.0, 0.0))
        mol_h.RemoveAllConformers()
        return mol_h.AddConformer(conf, assignId=True), True

    params = _etkdg_params(_python_rng().randint(0, 10**9) if random_seed is None else random_seed)
    conf_id = AllChem.EmbedMolecule(mol_h, params)
    if conf_id != -1:
        return conf_id, True
    params.useRandomCoords = True
    if retry_seed is not None:
        params.randomSeed = retry_seed()
    else:
        params.randomSeed = (
            _python_rng().randint(0, 10**9) if random_seed is None else random.Random(random_seed).randint(0, 10**9)
        )
    return AllChem.EmbedMolecule(mol_h, params), False


def _embed_conformer_inplace(
    mol_h: Chem.Mol,
    random_seed: int | None = None,
    *,
    retry_seed: Callable[[], int] | None = None,
) -> int:
    """Embed one 3-D conformer into *mol_h*; return its id (-1 on failure).

    Monatomic species — e.g. metal-ion ligands like CD (cadmium), CO
    (cobalt), ZN, NA, K, MG — have no geometry to embed. Calling
    ``AllChem.EmbedMolecule`` on them still "succeeds" (the lone atom lands
    at the origin) but makes RDKit's UFF typer log noisy
    ``UFFTYPER: Unrecognized atom type`` warnings for the unparameterised
    metal. Short-circuit single-atom mols by placing the atom at the origin
    directly — numerically identical to what ETKDG produces for one atom,
    without the warning or the wasted embedding attempt.
    """
    return _embed_conformer(mol_h, random_seed, retry_seed=retry_seed)[0]


@lru_cache(maxsize=500)
def _conformer_templates(
    topology: Callable[[str], tuple[Chem.Mol, np.ndarray]], ccd_code: str
) -> tuple[Chem.Mol, Chem.Mol, np.ndarray, int]:
    """Pre-compute hydrogenated and heavy-atom RDKit templates once per (topology, code).

    Avoids calling GIL-holding ``Chem.AddHs`` and ``Chem.RemoveHs`` on every
    residue during parallel ETKDG embedding while remaining bit-identical in
    both ``ToBinary`` and ``MolToMolBlock``.
    """
    _ensure_chem_deps()
    mol, in_crop_mask = topology(ccd_code)
    mol_h_tmpl = Chem.AddHs(Chem.Mol(mol))
    heavy_tmpl = Chem.RemoveHs(Chem.Mol(mol_h_tmpl))
    n_heavy = heavy_tmpl.GetNumAtoms()
    heavy_tmpl.RemoveAllConformers()
    heavy_tmpl.AddConformer(Chem.Conformer(n_heavy), assignId=True)
    return mol_h_tmpl, heavy_tmpl, in_crop_mask, n_heavy


@lru_cache(maxsize=500)
def _hydrogenated_atom_count(topology: Callable[[str], tuple[Chem.Mol, np.ndarray]], ccd_code: str) -> int:
    return _conformer_templates(topology, ccd_code)[0].GetNumAtoms()


def _embed_topology(
    kind: str,
    topology: Callable[[str], tuple[Chem.Mol, np.ndarray]],
    ccd_code: str,
    random_seed: int | None,
    retry_seed: Callable[[], int] | None,
    pending: list | None = None,
    fingerprint: tuple | None = None,
) -> tuple[Chem.Mol, np.ndarray]:
    """Return a heavy-atom copy of a CCD topology with one embedded conformer.

    An unseeded call draws its seed here, where ``_embed_conformer`` would
    draw it, so the request RNG advances exactly as without the cache.
    With *pending*, the caller has looked the key up already, and a new
    conformer is appended there for the caller to store. *fingerprint* is
    the caller's ``_etkdg_fingerprint()`` for this request.
    """
    mol_h_tmpl, heavy_tmpl, in_crop_mask, n_heavy = _conformer_templates(topology, ccd_code)
    if random_seed is None and mol_h_tmpl.GetNumAtoms() > 1:
        random_seed = _draw_conformer_seed()
        retry_seed = retry_seed or _draw_conformer_seed
    key = _conformer_key(kind, ccd_code, random_seed, _etkdg_fingerprint() if fingerprint is None else fingerprint)
    cached = None if pending is not None else _CONFORMERS.get(key)
    if cached is not None:
        return cached
    mol_h = Chem.Mol(mol_h_tmpl)
    conf_id, reproducible = _embed_conformer(mol_h, random_seed, retry_seed=retry_seed)
    if conf_id != -1 and mol_h.GetNumConformers() > 0:
        positions = mol_h.GetConformer(conf_id).GetPositions()[:n_heavy]
        heavy_mol = Chem.Mol(heavy_tmpl)
        heavy_mol.GetConformer().SetPositions(positions)
    else:
        heavy_mol = Chem.RemoveHs(mol_h)
    if reproducible:
        if pending is None:
            _CONFORMERS.put(key, heavy_mol, in_crop_mask)
        else:
            pending.append((key, heavy_mol, in_crop_mask))
    return heavy_mol, in_crop_mask.copy()


def _build_nucleotide_rdkit_mol(
    ccd_code: str,
    random_seed: int | None = None,
    *,
    retry_seed: Callable[[], int] | None = None,
    pending: list | None = None,
    fingerprint: tuple | None = None,
) -> tuple[Chem.Mol | None, np.ndarray]:
    """Convert a CCD nucleotide residue to an RDKit Mol with 3D conformer.

    Matches OSS: keeps OP3/O3P in the mol for correct bond topology during
    conformer generation, then returns a mask indicating which atoms to
    include in the final features (OP3/O3P masked out). Mirrors
    _build_residue_rdkit_mol but uses the nucleotide leaving-atom policy.

    Returns:
        (mol, in_crop_mask): mol with conformer, boolean mask over mol atoms.
        in_crop_mask[i] = True for atoms to keep (non-leaving).
    """
    try:
        return _embed_topology(
            "nucleotide", _nucleotide_rdkit_topology, ccd_code, random_seed, retry_seed, pending, fingerprint
        )
    except Exception as e:
        _logger.debug("Failed to build RDKit mol for nucleotide %s: %s", ccd_code, e)
        return None, np.array([], dtype=bool)


def _embed_smiles_mol(mol: Chem.Mol) -> Chem.Mol:
    """Add ETKDGv3 conformer to an RDKit Mol built from SMILES.

    Matches the ETKDGv3 seeded pattern used by _build_residue_rdkit_mol:
    adds Hs, embeds, removes Hs. Falls back to useRandomCoords if the
    initial embedding fails.

    Args:
        mol: Heavy-atom RDKit Mol (no conformer, no Hs).

    Returns:
        mol with one 3-D conformer (heavy atoms only).

    Raises:
        ValueError: If embedding fails even with useRandomCoords.
    """
    _ensure_chem_deps()
    mol_h = Chem.AddHs(mol)
    conf_id = _embed_conformer_inplace(mol_h)
    if conf_id == -1:
        raise ValueError("ETKDGv3 conformer embedding failed for SMILES molecule")
    return Chem.RemoveHs(mol_h)


@lru_cache(maxsize=500)
def _residue_rdkit_topology(ccd_code: str) -> tuple[Chem.Mol, np.ndarray]:
    _ensure_chem_deps()
    res_full = _get_residue_from_ccd_with_oxt(ccd_code)
    mol = biotite_to_mol(res_full, kekulize=True)
    Chem.SanitizeMol(mol)
    mol.RemoveConformer(0)
    return mol, np.asarray(res_full.atom_name != "OXT", dtype=bool)


def _draw_conformer_seed() -> int:
    return _python_rng().randint(0, 10**9)


def _defer_conformer_retry() -> int:
    raise RuntimeError("Conformer retry requires serial seed allocation")


def _build_residue_rdkit_mol(
    ccd_code: str,
    random_seed: int | None = None,
    *,
    retry_seed: Callable[[], int] = _draw_conformer_seed,
    pending: list | None = None,
    fingerprint: tuple | None = None,
) -> tuple[Chem.Mol | None, np.ndarray]:
    """Convert a CCD residue to an RDKit Mol with 3D conformer.

    Matches OSS: keeps OXT in the mol for correct bond topology during
    conformer generation, then returns a mask indicating which atoms to
    include in the final features (OXT masked out).

    Returns:
        (mol, in_crop_mask): mol with conformer, boolean mask over mol atoms.
        in_crop_mask[i] = True for atoms to keep (non-OXT).
    """
    # Preserve missing-CCD error propagation.
    _get_residue_from_ccd_with_oxt(ccd_code)

    try:
        return _embed_topology(
            "residue", _residue_rdkit_topology, ccd_code, random_seed, retry_seed, pending, fingerprint
        )
    except Exception as e:
        _logger.debug("Failed to build RDKit mol for %s: %s", ccd_code, e)
        return None, np.array([], dtype=bool)


def _build_parallel(
    kind: str,
    builder: Callable[..., tuple[Chem.Mol | None, np.ndarray]],
    ccd_codes: list[str],
    seeds: list[int],
    fingerprint: tuple | None = None,
    **kwargs: Any,
) -> list[tuple[Chem.Mol | None, np.ndarray]]:
    """Build one mol per (code, seed): cached conformers inline, the rest on the conformer pool.

    Pool workers only embed; the new conformers enter the cache after the
    pool joins. Copying them in from the workers, while the other workers
    embed, makes a fully uncached request about a quarter slower.
    """
    if fingerprint is None:
        fingerprint = _etkdg_fingerprint()
    results = [
        _CONFORMERS.get(_conformer_key(kind, code, seed, fingerprint))
        for code, seed in zip(ccd_codes, seeds, strict=True)
    ]
    misses = [index for index, result in enumerate(results) if result is None]
    if misses:
        pending: list = []
        build = partial(builder, pending=pending, fingerprint=fingerprint, **kwargs)
        miss_codes = [ccd_codes[index] for index in misses]
        miss_seeds = [seeds[index] for index in misses]
        # Reuse the persistent pool unless a test monkeypatched ThreadPoolExecutor.
        if ThreadPoolExecutor is _STDLIB_THREAD_POOL_EXECUTOR:
            built = _get_conformer_pool().map(build, miss_codes, miss_seeds)
            for index, result in zip(misses, built, strict=True):
                results[index] = result
        else:
            with ThreadPoolExecutor(max_workers=_CONFORMER_WORKERS) as executor:
                built = executor.map(build, miss_codes, miss_seeds)
                for index, result in zip(misses, built, strict=True):
                    results[index] = result
        _CONFORMERS.put_many(pending)
    return results


def _prefetch_protein_mols(
    ccd_codes: list[str], fingerprint: tuple | None = None
) -> list[tuple[Chem.Mol | None, np.ndarray]] | None:
    return _prefetch_serial_mols(ccd_codes, "residue", _residue_rdkit_topology, _build_residue_rdkit_mol, fingerprint)


def _prefetch_serial_mols(
    ccd_codes: list[str],
    kind: str,
    topology: Callable[[str], tuple[Chem.Mol, np.ndarray]],
    builder: Callable[..., tuple[Chem.Mol | None, np.ndarray]],
    fingerprint: tuple | None = None,
) -> list[tuple[Chem.Mol | None, np.ndarray]] | None:
    """Speculate primary embeddings; commit draws in order.

    Failed speculation and shifted seeds replay serially. Workers never draw
    from the global RNG, and replay never restores its state.
    """
    if fingerprint is None:
        fingerprint = _etkdg_fingerprint()
    try:
        for ccd_code in dict.fromkeys(ccd_codes):
            mol, _ = topology(ccd_code)
            if mol.GetNumAtoms() < 2:
                return None
        predictor = random.Random()
        predictor.setstate(_python_rng().getstate())
        seeds = [predictor.randint(0, 10**9) for _ in ccd_codes]
        speculative = _build_parallel(
            kind, builder, ccd_codes, seeds, fingerprint=fingerprint, retry_seed=_defer_conformer_retry
        )
    except Exception as e:
        _logger.debug("Conformer prefetch failed: %s", e)
        return None

    results = []
    for ccd_code, predicted_seed, result in zip(ccd_codes, seeds, speculative, strict=True):
        if result[0] is None:
            result = builder(ccd_code, retry_seed=_draw_conformer_seed, fingerprint=fingerprint)
        else:
            # Never rewind another caller's random draws.
            seed = _draw_conformer_seed()
            if seed != predicted_seed:
                result = builder(ccd_code, seed, retry_seed=_draw_conformer_seed, fingerprint=fingerprint)
        results.append(result)
    return results


# ---------------------------------------------------------------------------
# Structure building
# ---------------------------------------------------------------------------


def _build_structure_from_polymers(
    polymers: list[dict],
) -> dict[str, Any]:
    """Build atom-level and token-level structure data from polymer list
    using Biotite CCD for accurate atom arrays.

    For protein inputs, each standard amino acid residue = one token.
    For RNA/DNA inputs, each standard nucleotide residue = one token.
    Atom names, elements, and counts come directly from the CCD.

    Dispatch behaviour:
      - The nucleotide CCD path mirrors upstream OpenFold-3 (biotite
        ``struc_info.residue``).
      - Protein residues drop OXT; RNA/DNA residues drop OP3/O3P.
      - All CCD lookup helpers are @lru_cache'd.
      - Unknown residues log a WARNING and fall back to a type-specific
        placeholder.
    """
    token_resnames: list[str] = []
    _ensure_chem_deps()
    token_chain_ids: list[str] = []
    token_entity_ids: list[int] = []
    token_mol_types: list[int] = []
    token_res_ids: list[int] = []
    atom_names: list[str] = []
    atom_elements: list[str] = []
    atom_token_idx: list[int] = []
    atoms_per_token: list[int] = []
    token_start_atoms: list[int] = []

    # Per-residue RDKit mols for conformer generation
    residue_mols: list[Chem.Mol | None] = []
    residue_crop_masks: list[np.ndarray] = []
    residue_atom_charges: list[list[int]] = []

    token_idx = 0
    atom_idx = 0
    # mol_idx_counter: tracks the unique conformer instance ID for ref_space_uid.
    # Upstream ``featurize_reference_conformers_of3`` sets
    # ref_space_uid = mol_idx (the index into
    # processed_ref_mol_list). One molecule per non-atomized residue or one
    # per atomized ligand chain. We track it explicitly per token so that
    # the ConformerFeatureGenerator can emit ref_space_uid by lookup.
    token_mol_idx: list[int] = []
    next_mol_idx = 0

    # Assign entity IDs: same "entity representation" → same entity, with
    # IDs assigned by ALPHABETICAL SORT ORDER of unique representations.
    # This mirrors upstream ``structure_with_ref_mols_from_query``
    # (``core/data/primitives/structure/query.py``):
    #     all_entities = sorted(all_entities)
    #     entity_to_id = {e: i + 1 for i, e in enumerate(all_entities)}
    # Assigning IDs by first-appearance order instead would break equivalence
    # on multimers where the first-appearing sequence is not the
    # alphabetically-first one.
    #
    # Entity representation per polymer type (also from
    # ``structure_with_ref_mols_from_query``):
    #   - PROTEIN / RNA / DNA   : the sequence string
    #   - LIGAND_CCD            : the CCD code (stored in `sequence`)
    #   - LIGAND_SMILES         : the SMILES string (stored in `sequence`)
    def _entity_repr(poly: dict) -> str:
        return poly.get("sequence", "") or ""

    all_entities = sorted({_entity_repr(p) for p in polymers})
    entity_to_id: dict[str, int] = {e: i + 1 for i, e in enumerate(all_entities)}
    fingerprint = _etkdg_fingerprint()

    for poly in polymers:
        sequence = poly.get("sequence", "")
        chain_id = poly.get("chain_id")
        polymer_type = poly.get("polymer_type", "protein")
        mol_type = POLYMER_TYPE_TO_MOL_TYPE.get(polymer_type, 0)

        if isinstance(chain_id, list):
            chain_ids = chain_id
        elif chain_id is not None:
            chain_ids = [chain_id]
        else:
            chain_ids = ["A"]

        entity_id = entity_to_id[_entity_repr(poly)]

        # Determine per-polymer-type residue lookup strategy
        match polymer_type:
            case "protein":
                resname_1_to_3 = _PROTEIN_1TO3
                unk_res_3 = "UNK"
                _get_ccd_fn = _get_residue_from_ccd
                _build_mol_fn = _build_residue_rdkit_mol
            case "rna":
                resname_1_to_3 = RNA_RESTYPE_1TO3
                unk_res_3 = "N"  # RNA unknown placeholder
                _get_ccd_fn = _get_nucleotide_from_ccd
                _build_mol_fn = _build_nucleotide_rdkit_mol
            case "dna":
                resname_1_to_3 = DNA_RESTYPE_1TO3
                unk_res_3 = "DN"  # DNA unknown placeholder
                _get_ccd_fn = _get_nucleotide_from_ccd
                _build_mol_fn = _build_nucleotide_rdkit_mol
            case "ccd_ligand":
                # CCD ligand: the entire chain is a single atomized token.
                # No leaving atoms are removed for ligands — upstream uses
                # MoleculeType.LIGAND, which has no leaving-atom list.
                # Reuse the protein CCD helper which
                # only removes OXT — for a CCD ligand code (e.g. "ATP") there
                # is no OXT, so _get_residue_from_ccd is safe.
                ccd_code = sequence.strip()
                if not ccd_code:
                    raise ValueError(f"LIGAND_CCD chain {chain_ids} has empty sequence/ccd_code")
                resname_3 = ccd_code  # e.g. "ATP", "ZN"

                # Get atom array (heavy atoms — keep ALL atoms including
                # OXT). Upstream does NOT strip OXT for ligands: the
                # leaving-atom list for MoleculeType.LIGAND is empty (see
                # MOLECULE_TYPE_TO_LEAVING_ATOMS in ``residues.py``). Some CCD
                # ligands like SAH include an OXT that must be retained —
                # stripping it makes the per-ligand-chain atom count off by
                # one.
                try:
                    ccd_res = _get_residue_from_ccd_with_oxt(resname_3)
                    res_atom_names = list(ccd_res.atom_name)
                    res_elements = list(ccd_res.element)
                except Exception as e:
                    raise ValueError(f"CCD lookup failed for ligand CCD code {ccd_code!r}: {e}") from e

                # Build RDKit mol with ETKDGv3 conformer. The RDKit mol-
                # builder helper internally also retains OXT for conformer
                # topology — we pass an all-ones crop mask so no atoms are
                # excluded post-conformer-gen (ligands keep every atom).
                mol, _proto_crop_mask = _build_residue_rdkit_mol(resname_3, fingerprint=fingerprint)
                # Override crop mask to all-ones — keep every atom including
                # any OXT, matching OSS LIGAND_CCD behavior.
                in_crop_mask = np.ones(len(res_atom_names), dtype=bool)

                # Extract formal charges from RDKit mol
                charges = []
                if mol is not None:
                    for ai, atom in enumerate(mol.GetAtoms()):
                        if ai < len(in_crop_mask) and in_crop_mask[ai]:
                            charges.append(atom.GetFormalCharge())
                if len(charges) != len(res_atom_names):
                    charges = [0] * len(res_atom_names)

                # Upstream atomizes ligands: each atom becomes its own token.
                # See ``tokenize_atom_array`` in
                # ``core/data/primitives/structure/tokenization.py``. Treating
                # the whole ligand as one token instead yields an N-token vs
                # N-atom-token mismatch on multi-atom ligands like SAH
                # (26 atoms) → 1 vs 26.
                #
                # ref_space_uid: each ligand CHAIN is one conformer instance
                # → all atom-tokens of a chain share the same mol_idx
                # (matches upstream ``featurize_reference_conformers_of3``,
                # where ref_space_uid = mol_idx and mol_idx enumerates
                # processed_ref_mol_list, which has one entry per ligand
                # chain).
                len(res_atom_names)
                for cid in chain_ids:
                    chain_mol_idx = next_mol_idx
                    next_mol_idx += 1
                    for ai_in_ligand, (aname, elem) in enumerate(zip(res_atom_names, res_elements, strict=True)):
                        token_resnames.append(resname_3)
                        token_chain_ids.append(cid)
                        token_entity_ids.append(entity_id)
                        token_mol_types.append(mol_type)
                        # res_id is 1 for all atoms of a CCD ligand (single
                        # residue), matching OSS atom_array_from_ccd_code.
                        token_res_ids.append(1)
                        token_start_atoms.append(atom_idx)
                        atoms_per_token.append(1)
                        token_mol_idx.append(chain_mol_idx)
                        atom_names.append(aname)
                        atom_elements.append(elem)
                        atom_token_idx.append(token_idx)
                        atom_idx += 1

                        # Per-atom mini-mol entries so that ref_pos uses the
                        # full conformer coordinates of THIS atom (extracted
                        # via the per-atom crop mask). We attach the full
                        # ligand mol to each per-atom token and use a one-hot
                        # crop mask to select the right atom in
                        # ConformerFeatureGenerator.
                        per_atom_mask = np.zeros(len(in_crop_mask), dtype=bool)
                        per_atom_mask[ai_in_ligand] = bool(in_crop_mask[ai_in_ligand])
                        residue_mols.append(mol)
                        residue_crop_masks.append(per_atom_mask)
                        residue_atom_charges.append([charges[ai_in_ligand]] if ai_in_ligand < len(charges) else [0])
                        token_idx += 1

                # Ligand case handled — skip the inner residue loop below
                continue

            case "smiles_ligand":
                # SMILES ligand: one atomized token per chain.
                # Pipeline: RDKit MolFromSmiles → AddHs → ETKDGv3 → RemoveHs
                # → per-element 1-indexed atom names.
                smiles = sequence.strip()
                if not smiles:
                    raise ValueError(f"LIGAND_SMILES chain {chain_ids} has empty SMILES string")

                mol_raw = Chem.MolFromSmiles(smiles)
                if mol_raw is None:
                    raise ValueError(
                        f"Failed to parse SMILES {smiles!r} for smiles_ligand "
                        f"chain {chain_ids}. Check that the SMILES string is valid."
                    )

                # Add ETKDGv3 conformer (a None from RDKit is handled above)
                try:
                    mol_embedded = _embed_smiles_mol(mol_raw)
                except ValueError as e:
                    raise ValueError(f"SMILES conformer embedding failed for {smiles!r}: {e}") from e

                # Build per-element 1-indexed atom names (C1, C2, O1, O2, ...)
                element_counts: dict[str, int] = {}
                smiles_atom_names: list[str] = []
                smiles_atom_elements: list[str] = []
                smiles_charges: list[int] = []
                for rdkit_atom in mol_embedded.GetAtoms():
                    symbol = rdkit_atom.GetSymbol()  # e.g. "C", "O", "N"
                    element_counts[symbol] = element_counts.get(symbol, 0) + 1
                    atom_label = f"{symbol}{element_counts[symbol]}"  # "C1", "O1"
                    smiles_atom_names.append(atom_label)
                    smiles_atom_elements.append(symbol)
                    smiles_charges.append(rdkit_atom.GetFormalCharge())

                resname_3 = "LIG"  # RESNAME_TO_IDX.get("LIG", UNK_IDX) → 20

                # Upstream atomizes ligands: each atom becomes its own token.
                # Mirror the same pattern used for LIGAND_CCD above. Each
                # SMILES ligand chain is ONE conformer instance — all atom-
                # tokens of a chain share the same mol_idx (ref_space_uid).
                n_smiles_atoms = len(smiles_atom_names)
                for cid in chain_ids:
                    chain_mol_idx = next_mol_idx
                    next_mol_idx += 1
                    for ai_in_ligand in range(n_smiles_atoms):
                        token_resnames.append(resname_3)
                        token_chain_ids.append(cid)
                        token_entity_ids.append(entity_id)
                        token_mol_types.append(mol_type)
                        token_res_ids.append(1)
                        token_start_atoms.append(atom_idx)
                        atoms_per_token.append(1)
                        token_mol_idx.append(chain_mol_idx)
                        atom_names.append(smiles_atom_names[ai_in_ligand])
                        atom_elements.append(smiles_atom_elements[ai_in_ligand])
                        atom_token_idx.append(token_idx)
                        atom_idx += 1

                        # Per-atom mol entry: full SMILES mol + per-atom crop
                        # mask so ConformerFeatureGenerator extracts the
                        # right atom's coords.
                        per_atom_mask = np.zeros(n_smiles_atoms, dtype=bool)
                        per_atom_mask[ai_in_ligand] = True
                        residue_mols.append(mol_embedded)
                        residue_crop_masks.append(per_atom_mask)
                        residue_atom_charges.append([smiles_charges[ai_in_ligand]])
                        token_idx += 1

                # Ligand case handled — skip the inner residue loop below
                continue

            case _:
                raise ValueError(
                    f"Unsupported polymer_type for structure building: "
                    f"{polymer_type!r}. Supported types: "
                    f"protein, rna, dna, ccd_ligand, smiles_ligand"
                )

        for cid in chain_ids:
            prebuilt_mols = None
            if polymer_type == "protein" and len(sequence) >= 8 and all(char in resname_1_to_3 for char in sequence):
                prebuilt_mols = _prefetch_protein_mols([resname_1_to_3[char] for char in sequence], fingerprint)
            if (
                polymer_type in ("rna", "dna")
                and 8 <= len(sequence) < 32
                and all(char in resname_1_to_3 for char in sequence)
            ):
                prebuilt_mols = _prefetch_serial_mols(
                    [resname_1_to_3[char] for char in sequence],
                    "nucleotide",
                    _nucleotide_rdkit_topology,
                    _build_nucleotide_rdkit_mol,
                    fingerprint,
                )
            # Retain legacy retry seeds for long nucleotides.
            if (
                polymer_type in ("rna", "dna")
                and len(sequence) >= 32
                and all(char in resname_1_to_3 for char in sequence)
            ):
                ccd_codes = [resname_1_to_3[char] for char in sequence]
                try:
                    for ccd_code in set(ccd_codes):
                        _nucleotide_rdkit_topology(ccd_code)
                except Exception as e:
                    _logger.debug("Nucleotide topology prefetch failed: %s", e)
                else:
                    seeds = [_python_rng().randint(0, 10**9) for _ in sequence]
                    prebuilt_mols = _build_parallel(
                        "nucleotide", _build_nucleotide_rdkit_mol, ccd_codes, seeds, fingerprint=fingerprint
                    )
            for res_idx, res_char in enumerate(sequence):
                # Resolve 3-letter residue code
                if res_char in resname_1_to_3:
                    resname_3 = resname_1_to_3[res_char]
                else:
                    # Unknown residue → WARNING + placeholder
                    _logger.warning(
                        "Unknown %s residue %r at chain %s position %d; using placeholder %r",
                        polymer_type,
                        res_char,
                        cid,
                        res_idx + 1,
                        unk_res_3,
                    )
                    resname_3 = unk_res_3

                # Get atom array from Biotite CCD
                try:
                    ccd_res = _get_ccd_fn(resname_3)
                    res_atom_names = list(ccd_res.atom_name)
                    res_elements = list(ccd_res.element)
                except Exception as e:
                    # Fallback for CCD lookup failures
                    _logger.debug(
                        "CCD lookup failed for %s, using backbone fallback: %s",
                        resname_3,
                        e,
                    )
                    if polymer_type == "protein":
                        res_atom_names = ["N", "CA", "C", "O"]
                        res_elements = ["N", "C", "C", "O"]
                    else:
                        # Minimal nucleotide backbone: P, C4', C3'
                        res_atom_names = ["P", "C4'", "C3'"]
                        res_elements = ["P", "C", "C"]

                # Build RDKit mol for conformer generation
                if prebuilt_mols is None:
                    mol, in_crop_mask = _build_mol_fn(resname_3, fingerprint=fingerprint)
                else:
                    mol, in_crop_mask = prebuilt_mols[res_idx]
                residue_mols.append(mol)
                residue_crop_masks.append(in_crop_mask)

                # Extract formal charges from RDKit mol (only for kept atoms)
                charges = []
                if mol is not None:
                    for ai, atom in enumerate(mol.GetAtoms()):
                        if ai < len(in_crop_mask) and in_crop_mask[ai]:
                            charges.append(atom.GetFormalCharge())
                if len(charges) != len(res_atom_names):
                    charges = [0] * len(res_atom_names)
                residue_atom_charges.append(charges)

                token_resnames.append(resname_3)
                token_chain_ids.append(cid)
                token_entity_ids.append(entity_id)
                token_mol_types.append(mol_type)
                token_res_ids.append(res_idx + 1)
                token_start_atoms.append(atom_idx)
                # Each non-atomized residue is its own conformer instance.
                token_mol_idx.append(next_mol_idx)
                next_mol_idx += 1

                n_atoms_token = len(res_atom_names)
                atoms_per_token.append(n_atoms_token)

                for aname, elem in zip(res_atom_names, res_elements, strict=True):
                    atom_names.append(aname)
                    atom_elements.append(elem)
                    atom_token_idx.append(token_idx)
                    atom_idx += 1

                token_idx += 1

    return {
        "token_resnames": token_resnames,
        "token_chain_ids": token_chain_ids,
        "token_entity_ids": token_entity_ids,
        "token_mol_types": token_mol_types,
        "token_res_ids": token_res_ids,
        "atom_names": atom_names,
        "atom_elements": atom_elements,
        "atom_token_idx": atom_token_idx,
        "n_tokens": token_idx,
        "n_atoms": atom_idx,
        "atoms_per_token": atoms_per_token,
        "token_start_atoms": token_start_atoms,
        "residue_mols": residue_mols,
        "residue_crop_masks": residue_crop_masks,
        "residue_atom_charges": residue_atom_charges,
        # token_mol_idx: per-token conformer instance ID used as
        # ref_space_uid for each atom (upstream
        # ``featurize_reference_conformers_of3``).
        # Non-atomized residues bump per-residue; ligand chains share
        # one mol_idx across all atomized tokens of the chain.
        "token_mol_idx": token_mol_idx,
    }


def _compute_sym_ids(
    entity_ids: list[int],
    chain_ids: list[str],
) -> list[int]:
    """Compute symmetry IDs: enumerate chains within each entity."""
    entity_chain_counter: dict[int, dict[str, int]] = {}
    sym_ids = []
    for eid, cid in zip(entity_ids, chain_ids, strict=True):
        if eid not in entity_chain_counter:
            entity_chain_counter[eid] = {}
        chain_map = entity_chain_counter[eid]
        if cid not in chain_map:
            chain_map[cid] = len(chain_map) + 1
        sym_ids.append(chain_map[cid])
    return sym_ids


def _renumber_chain_ids(chain_ids: list[str]) -> list[int]:
    """Renumber chain IDs to 1-based integers, sorted alphabetically.

    Mirrors upstream ``featurize_structure_of3``
    (``core/data/pipelines/featurization/structure.py``), which uses
    ``np.unique(chain_ids_token, return_inverse=True)`` — i.e. unique chain
    IDs are sorted alphabetically and renumbered starting at 1. Numbering by
    first-appearance order instead would break multimer equivalence whenever
    chain_ids in the input JSON do not appear alphabetically (e.g.
    hemoglobin's [A, C, B, D]).
    """
    unique_sorted = sorted(set(chain_ids))
    chain_to_num: dict[str, int] = {cid: i + 1 for i, cid in enumerate(unique_sorted)}
    return [chain_to_num[cid] for cid in chain_ids]


def _parse_msa_entry(msas: list | None) -> dict | None:
    """Load and parse a single MSA entry."""
    if not msas:
        return None
    first = msas[0]
    if first is None:
        return None
    if first.get("sequences") or first.get("raw"):
        return first
    content = first.get("content") if isinstance(first, dict) else None
    if content:
        from io import StringIO

        from bionemo_ir.data.parsers.a3m import parse_a3m_content

        return parse_a3m_content(StringIO(content))
    return None


class OpenFold3ContextGenerator(ContextGeneratorBase):
    """Build OpenFold3 context dict from InputParsed using Biotite CCD."""

    def __init__(
        self,
        config: Any | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ):
        super().__init__(config, metadata)
        self._required_kwargs = ["parsed"]

    @property
    def required_kwargs(self) -> list[str]:
        return self._required_kwargs

    @required_kwargs.setter
    def required_kwargs(self, value: list[str]) -> None:
        self._required_kwargs = value

    def prepare(self) -> None:
        # Biotite decodes its whole bundled CCD on first access, about a second.
        _get_residue_from_ccd_with_oxt("ALA")

    def __call__(self, parsed: InputParsed) -> dict[str, Any]:
        polymers = parsed.get("polymers")
        if not polymers:
            raise ValueError("No polymers in input")

        struct = _build_structure_from_polymers(polymers)

        msa_per_chain: list[dict | None] = []
        paired_msa_per_chain: list[dict | None] = []
        for poly in polymers:
            chain_id = poly.get("chain_id")
            n_chains = len(chain_id) if isinstance(chain_id, list) else 1
            msa_entry = _parse_msa_entry(poly.get("msas"))
            paired_entry = _parse_msa_entry(poly.get("paired_msas"))
            for _ in range(n_chains):
                msa_per_chain.append(msa_entry)
                paired_msa_per_chain.append(paired_entry)

        chain_sequences: list[str] = []
        for poly in polymers:
            sequence = poly.get("sequence", "")
            chain_id = poly.get("chain_id")
            n_chains = len(chain_id) if isinstance(chain_id, list) else 1
            for _ in range(n_chains):
                chain_sequences.append(sequence)

        # Per-chain template records + query sequences for the direct-CIF path
        # (protein only), keyed by the original chain_id string.
        templates_per_chain: dict[str, list] = {}
        template_query_seq: dict[str, str] = {}
        for poly in polymers:
            if poly.get("polymer_type", "protein") != "protein":
                continue
            templates = poly.get("templates")
            if not templates:
                continue
            chain_id = poly.get("chain_id")
            if isinstance(chain_id, list):
                cids = chain_id
            elif chain_id is not None:
                cids = [chain_id]
            else:
                cids = ["A"]
            for cid in cids:
                templates_per_chain[cid] = list(templates)
                template_query_seq[cid] = poly.get("sequence", "") or ""

        return {
            "structure": struct,
            "msa_per_chain": msa_per_chain,
            "paired_msa_per_chain": paired_msa_per_chain,
            "chain_sequences": chain_sequences,
            "templates_per_chain": templates_per_chain,
            "template_query_seq": template_query_seq,
        }
