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

"""Boltz2 ContextGenerator.

Builds the per-row context for the downstream feature pipeline:

* Constructs a :class:`Structure` from :class:`InputParsed` (protein, RNA, DNA,
  CCD ligand, SMILES ligand).
* Tokenizes the structure to produce :class:`Token` / :class:`TokenBond` lists.
* Loads the per-residue RDKit molecules required for atom-level features. CCD
  components are loaded from ``mol_dir``; SMILES ligands are generated on the
  fly inside :mod:`structure` and injected directly into the molecules dict.
* Parses one MSA entry per chain — non-protein chains get an empty/None entry
  which the MSA featurizer interprets as single-sequence mode.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import stat
import tempfile
from collections import ChainMap
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import torch

from bionemo_ir._extras import pipeline_extra
from bionemo_ir.data.schemas.basic import InputParsed
from bionemo_ir.data.utils import load_component_mol
from bionemo_ir.experimental.workflows.components import ContextGeneratorBase

# isort: off
from bionemo_ir.models.boltz2.const import (
    Atom,
    canonical_tokens,
    dna_letter_to_token,
    prot_letter_to_token,
    rna_letter_to_token,
)
from .structure import _parse_polymer_residue, build_structure_from_input
from .tokenizer_logic import tokenize_structure

with pipeline_extra():
    from rdkit import Chem
# isort: on

_CANONICAL_POLYMER_CODES: frozenset[str] = frozenset(
    {
        *prot_letter_to_token.values(),
        *rna_letter_to_token.values(),
        *dna_letter_to_token.values(),
        "UNK",
        "N",
        "DN",
    }
)
# Only build the canonical polymer sidecar for production-sized ccd.pkl (>5 MiB).
_SIDECAR_MIN_BYTES = 5 * 1024 * 1024


def _load_ccd(ccd_path: str | Path) -> dict[str, Any]:
    with open(ccd_path, "rb") as f:
        return pickle.load(f)


class _LazyPolymerCCD(Mapping[str, Any]):
    """Lazy wrapper around large ``ccd.pkl`` backed by a ~30 KB pre-parsed canonical polymer sidecar.

    Avoids unpickling the 345 MB ``ccd.pkl`` (~3.4s) on worker startup when all
    residues are canonical polymers and ligands are served from ``mol_dir``.
    Any lookup outside the pre-parsed canonical polymers transparently lazy-loads
    the full ``ccd.pkl`` on demand.
    """

    def __init__(self, ccd_path: Path) -> None:
        self._ccd_path = ccd_path
        self._full: dict[str, Any] | None = None
        self.preparsed_polymers: dict[str, list[Atom]] = self._load_or_build_canonical()

    def _private_cache_dir(self) -> Path | None:
        """Return an owner-verified private directory for canonical polymer JSON sidecars."""
        xdg_cache = os.environ.get("XDG_CACHE_HOME")
        if xdg_cache:
            root = Path(xdg_cache)
        else:
            try:
                root = Path.home() / ".cache"
            except RuntimeError:
                return None
        base = root / "bionemo_ir" / "boltz2_ccd_sidecars"
        try:
            base.mkdir(parents=True, exist_ok=True, mode=0o700)
            st = base.lstat()
            if not stat.S_ISDIR(st.st_mode) or stat.S_ISLNK(st.st_mode):
                return None
            if hasattr(os, "getuid") and st.st_uid != os.getuid():
                return None
            if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
                os.chmod(base, 0o700)
                st = base.lstat()
                if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
                    return None
            return base
        except OSError:
            return None

    def _sidecar_path(self) -> Path | None:
        cache_dir = self._private_cache_dir()
        if cache_dir is None:
            return None
        resolved = self._ccd_path.resolve()
        st = resolved.stat()
        path_hash = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:16]
        filename = f"canonical_polymers_v2_{path_hash}_{st.st_size}_{st.st_mtime_ns}.json"
        return cache_dir / filename

    def _load_or_build_canonical(self) -> dict[str, list[Atom]]:
        sidecar = self._sidecar_path()
        if sidecar is not None and sidecar.is_file() and not sidecar.is_symlink():
            try:
                st = sidecar.lstat()
                if not (hasattr(os, "getuid") and st.st_uid != os.getuid()) and not (
                    st.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
                ):
                    raw = json.loads(sidecar.read_text(encoding="utf-8"))
                    if isinstance(raw, dict) and raw:
                        return {
                            code: [
                                Atom(
                                    name=str(a["name"]),
                                    element=int(a["element"]),
                                    charge=int(a["charge"]),
                                    coords=(float(a["coords"][0]), float(a["coords"][1]), float(a["coords"][2])),
                                    conformer=(
                                        float(a["conformer"][0]),
                                        float(a["conformer"][1]),
                                        float(a["conformer"][2]),
                                    ),
                                    is_present=bool(a["is_present"]),
                                    chirality=int(a["chirality"]),
                                )
                                for a in atoms
                            ]
                            for code, atoms in raw.items()
                        }
            except (OSError, ValueError, IndexError, KeyError, TypeError):
                pass

        full = self._ensure_full()
        preparsed: dict[str, list[Atom]] = {}
        for code in sorted(_CANONICAL_POLYMER_CODES):
            if code in full:
                try:
                    preparsed[code] = _parse_polymer_residue(code, full)
                except (KeyError, ValueError):
                    continue
        if preparsed and sidecar is not None:
            tmp_path: Path | None = None
            try:
                payload = {code: [a.to_dict() for a in atoms] for code, atoms in preparsed.items()}
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=sidecar.parent,
                    prefix=f".{sidecar.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as handle:
                    tmp_path = Path(handle.name)
                    json.dump(payload, handle, separators=(",", ":"))
                os.chmod(tmp_path, 0o600)
                os.replace(tmp_path, sidecar)
            except OSError:
                if tmp_path is not None:
                    try:
                        tmp_path.unlink(missing_ok=True)
                    except OSError:
                        pass
        return preparsed

    def _ensure_full(self) -> dict[str, Any]:
        if self._full is None:
            self._full = _load_ccd(self._ccd_path)
        return self._full

    def __getitem__(self, key: str) -> Any:
        return self._ensure_full()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._ensure_full())

    def __len__(self) -> int:
        return len(self._ensure_full())

    def get(self, key: str, default: Any = None) -> Any:
        return self._ensure_full().get(key, default)


def _load_molecules(mol_dir: str | Path, names: list[str]) -> dict[str, Any]:
    out = {}
    for name in names:
        mol = load_component_mol(mol_dir, name)
        if mol is not None:
            out[name] = mol
    return out


class Boltz2ContextGenerator(ContextGeneratorBase):
    """Generate Boltz2 feature dict from InputParsed using CCD and mols/.

    CCD and molecules are loaded lazily on first call and cached for reuse.
    SMILES-derived ligand molecules are generated per-call (they are
    request-dependent) and merged into the returned molecules map.

    CCD-coded ligands are parsed from ``mol_dir`` (aromatic bonds, no explicit
    hydrogens), as OSS Boltz-2 does. ``ccd.pkl`` holds kekulized molecules with
    explicit hydrogens and is used only for canonical residues and for any
    ligand code absent from ``mol_dir``. Boltz-1 keeps ``ccd.pkl`` for ligands,
    as OSS Boltz-1 does (``_ligands_from_mol_dir = False``).
    """

    _ligands_from_mol_dir: bool = True

    def __init__(
        self,
        config: Any | None = None,
        metadata: dict[str, Any] | None = None,
        ccd_path: str | Path | None = None,
        mol_dir: str | Path | None = None,
        **kwargs: Any,
    ):
        super().__init__(config)
        meta = metadata or {}
        ccd = ccd_path or meta.get("ccd_path")
        mol = mol_dir or meta.get("mol_dir")
        self._ccd_path = Path(ccd) if ccd else None
        self._mol_dir = Path(mol) if mol else None
        self._required_kwargs = ["parsed"]
        self._ccd: dict[str, Any] | None = None
        self._molecules_cache: dict[str, Any] = {}
        self._molecules_binary_cache: dict[str, bytes] = {}

    @property
    def required_kwargs(self) -> list[str]:
        return self._required_kwargs

    @required_kwargs.setter
    def required_kwargs(self, value: list[str]) -> None:
        self._required_kwargs = value

    def prepare(self) -> None:
        if self._ccd_path is not None:
            self._get_ccd()

    def _get_ccd(self) -> Mapping[str, Any]:
        if self._ccd is None:
            if (
                self._ligands_from_mol_dir
                and self._ccd_path is not None
                and self._ccd_path.is_file()
                and self._ccd_path.stat().st_size >= _SIDECAR_MIN_BYTES
            ):
                self._ccd = _LazyPolymerCCD(self._ccd_path)
            else:
                self._ccd = _load_ccd(self._ccd_path)
        return self._ccd

    def _load_ccd_ligands(self, parsed: InputParsed) -> dict[str, Any]:
        """Load the ``ccd_ligand`` components of ``parsed`` from ``mol_dir``; absent codes are skipped."""
        codes = {
            code
            for poly in parsed.get("polymers") or []
            if (poly.get("polymer_type") or "").lower() == "ccd_ligand"
            for code in str(poly.get("sequence") or "").split("_")
            if code
        }
        return _load_molecules(self._mol_dir, sorted(codes))

    def _get_molecules(self, names: set[str]) -> dict[str, bytes]:
        """Return binary-serialized molecules, loading uncached ones from mol_dir and falling back to ccd."""
        missing = names - self._molecules_cache.keys()
        if missing:
            loaded = _load_molecules(self._mol_dir, list(missing))
            self._molecules_cache.update(loaded)
            for k, v in loaded.items():
                self._molecules_binary_cache[k] = self._serialize_mol(v)
        result = {k: self._molecules_binary_cache[k] for k in names if k in self._molecules_binary_cache}
        if self._ccd is not None:
            for k in names - result.keys():
                if k in self._ccd:
                    result[k] = self._serialize_mol(self._ccd[k])
        return result

    @staticmethod
    def _serialize_mol(mol) -> bytes:
        return mol.ToBinary(Chem.PropertyPickleOptions.AllProps)

    def __call__(self, parsed: InputParsed) -> dict[str, torch.Tensor]:
        if not parsed.get("polymers"):
            raise ValueError("No polymers in input")
        if self._ccd_path is None or not self._ccd_path.exists():
            raise ValueError("ccd_path must be set and exist")
        if self._mol_dir is None or not self._mol_dir.is_dir():
            raise ValueError("mol_dir must be set and exist")

        ccd = self._get_ccd()
        if self._ligands_from_mol_dir:
            ccd = ChainMap(self._load_ccd_ligands(parsed), ccd)
        structure, extra_mols, constraints = build_structure_from_input(parsed, ccd)
        tokens, token_bonds = tokenize_structure(structure)

        # CCD-backed mol names (canonical tokens + per-residue ligand codes).
        mol_names = set(canonical_tokens)
        extra_names = set(extra_mols.keys())
        for t in tokens:
            if t.res_name not in extra_names:
                mol_names.add(t.res_name)
        molecules_bin = self._get_molecules(mol_names)
        missing = [n for n in mol_names if n not in molecules_bin]
        if missing:
            raise ValueError(f"Missing molecules in mol_dir: {missing}")

        # Merge SMILES-derived mols (serialised same way as disk-loaded ones).
        for name, mol in extra_mols.items():
            molecules_bin[name] = self._serialize_mol(mol)

        msa_per_chain = []
        paired_msa_per_chain = []
        # Iterate in the SAME entity-grouped order build_structure_from_input uses
        # (it set ``_entity_id`` on each polymer above), so these per-chain MSA
        # lists line up positionally with the reordered chains that
        # process_msa_features indexes — otherwise interleaved homo-oligomers
        # (e.g. 1a3n A,C,B,D) would pick up the wrong MSA rows.
        for poly in sorted(parsed.get("polymers") or [], key=lambda p: p.get("_entity_id", 0)):
            chain_ids = poly.get("chain_id") or ["_"]
            n_chains_in_poly = len(chain_ids) if isinstance(chain_ids, list) else 1
            ptype = (poly.get("polymer_type") or "protein").lower()
            # Only protein chains carry MSAs in Boltz2; for nucleic acids /
            # ligands fall through to the gap-only "single-sequence" path.
            if ptype == "protein":
                msa_entry = self._load_msa_entry(poly.get("msas"))
                paired_entry = self._load_msa_entry(poly.get("paired_msas"))
            else:
                msa_entry = None
                paired_entry = None
            for _ in range(n_chains_in_poly):
                msa_per_chain.append(msa_entry)
                paired_msa_per_chain.append(paired_entry)
        if not msa_per_chain:
            msa_per_chain = [None]
            paired_msa_per_chain = [None]

        # Thread structural templates into the row for the template feature
        # generator. One entry per PROTEIN polymer that carries templates
        # (templates are protein-only), giving the query chain names, the query
        # sequence, and the polymer's list of TemplateParsed (content/format/
        # chain_id). If no polymer has templates, the key is omitted so the
        # generator falls through to the byte-identical dummy path.
        templates_row = []
        for poly in parsed.get("polymers") or []:
            ptype = (poly.get("polymer_type") or "protein").lower()
            if ptype != "protein":
                continue
            tmpls = poly.get("templates")
            if not tmpls:
                continue
            chain_ids = poly.get("chain_id")
            if chain_ids is None:
                chain_ids = ["A"]  # matches build_structure_from_input default
            if isinstance(chain_ids, str):
                chain_ids = [chain_ids]
            templates_row.append(
                {
                    "chain_ids": list(chain_ids),
                    "sequence": poly.get("sequence") or "",
                    "templates": list(tmpls),
                }
            )

        row = {
            "structure": structure.to_dict(),
            "tokens": [t.to_dict() for t in tokens],
            "token_bonds": [tb.to_dict() for tb in token_bonds],
            "molecules": molecules_bin,
            "msa_parsed_per_chain": msa_per_chain,
            "paired_msa_per_chain": paired_msa_per_chain,
            "residue_constraints": constraints,
        }
        if templates_row:
            row["templates"] = templates_row
            # mol_dir lets the template generator load CCD components for
            # modified template residues (mirrors OSS parse_ccd_residue).
            if self._mol_dir is not None:
                row["mol_dir"] = str(self._mol_dir)
        return row

    @staticmethod
    def _load_msa_entry(msas: list | None):
        """Load and parse a single MSA entry from a list of MSA descriptors."""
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
