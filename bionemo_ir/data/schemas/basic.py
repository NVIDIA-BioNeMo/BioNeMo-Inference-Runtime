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

import logging
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional

import numpy as np

from bionemo_ir.data.path import resolve_input_path

_logger = logging.getLogger(__name__)


class PolymerType(str, Enum):
    """Polymer kind. Tells consumers how to interpret ``Polymer.sequence``.

    Sequence convention by type:

    - ``PROTEIN``: 1-letter amino-acid sequence (e.g. ``"ACDE"``).
    - ``RNA`` / ``DNA``: 1-letter nucleotide sequence (e.g. ``"AUGC"``).
    - ``CCD_LIGAND``: one CCD code or an underscore-joined list of CCD
      codes from the Chemical Component Dictionary (e.g. ``"ATP"`` or
      ``"ATP_FAD"`` for a multi-component ligand). Matches the
      Protenix lossless convention; upstream AF3/OF3 ``ccd_codes``
      lists round-trip through ``sequence.split("_")``.
    - ``SMILES_LIGAND``: a SMILES string for a custom small molecule
      (e.g. ``"CCO"`` for ethanol).
    """

    PROTEIN = "protein"
    RNA = "rna"
    DNA = "dna"
    CCD_LIGAND = "ccd_ligand"
    SMILES_LIGAND = "smiles_ligand"


@dataclass
class AtomType:
    name: str

    def __eq__(self, other):
        if not isinstance(other, AtomType):
            return False
        return self.name == other.name


class AtomTypes:
    """Atom-name universe used by FoldingOutput / writers.

    Indices 0-36 cover the 37 AlphaFold-style protein atoms. Newer indices
    37+ cover nucleic-acid backbones, nucleobase atoms, and the common
    PDB/CCD ligand atom names (numeric suffixes on C/N/O/S/P, primed
    sugar names). Adding entries here is additive — the protein order
    stays fixed so existing models that consume the 37-slot layout keep
    their indices, and the new entries simply extend the universe for
    non-protein chains.
    """

    # ----- Protein (indices 0-36) — DO NOT REORDER ---------------------
    N = AtomType(name="N")
    CA = AtomType(name="CA")
    C = AtomType(name="C")
    CB = AtomType(name="CB")
    O = AtomType(name="O")
    CG = AtomType(name="CG")
    CG1 = AtomType(name="CG1")
    CG2 = AtomType(name="CG2")
    OG = AtomType(name="OG")
    OG1 = AtomType(name="OG1")
    SG = AtomType(name="SG")
    CD = AtomType(name="CD")
    CD1 = AtomType(name="CD1")
    CD2 = AtomType(name="CD2")
    ND1 = AtomType(name="ND1")
    ND2 = AtomType(name="ND2")
    OD1 = AtomType(name="OD1")
    OD2 = AtomType(name="OD2")
    SD = AtomType(name="SD")
    CE = AtomType(name="CE")
    CE1 = AtomType(name="CE1")
    CE2 = AtomType(name="CE2")
    CE3 = AtomType(name="CE3")
    NE = AtomType(name="NE")
    NE1 = AtomType(name="NE1")
    NE2 = AtomType(name="NE2")
    OE1 = AtomType(name="OE1")
    OE2 = AtomType(name="OE2")
    CH2 = AtomType(name="CH2")
    NH1 = AtomType(name="NH1")
    NH2 = AtomType(name="NH2")
    OH = AtomType(name="OH")
    CZ = AtomType(name="CZ")
    CZ2 = AtomType(name="CZ2")
    CZ3 = AtomType(name="CZ3")
    NZ = AtomType(name="NZ")
    OXT = AtomType(name="OXT")

    # ----- Nucleic-acid backbone (sugar + phosphate) ------------------
    P = AtomType(name="P")
    OP1 = AtomType(name="OP1")
    OP2 = AtomType(name="OP2")
    OP3 = AtomType(name="OP3")
    O5_prime = AtomType(name="O5'")
    C5_prime = AtomType(name="C5'")
    C4_prime = AtomType(name="C4'")
    O4_prime = AtomType(name="O4'")
    C3_prime = AtomType(name="C3'")
    O3_prime = AtomType(name="O3'")
    C2_prime = AtomType(name="C2'")
    O2_prime = AtomType(name="O2'")
    C1_prime = AtomType(name="C1'")
    S5_prime = AtomType(name="S5'")  # SAM/SAH-style methionine-adenosine link

    # ----- Nucleobase atoms (purines + pyrimidines + thymine methyl) --
    N1 = AtomType(name="N1")
    N2 = AtomType(name="N2")
    N3 = AtomType(name="N3")
    N4 = AtomType(name="N4")
    N6 = AtomType(name="N6")
    N7 = AtomType(name="N7")
    N9 = AtomType(name="N9")
    N11 = AtomType(name="N11")  # e.g. PRF (a CASP15 RNA-ligand cofactor)
    C2 = AtomType(name="C2")
    C4 = AtomType(name="C4")
    C5 = AtomType(name="C5")
    C6 = AtomType(name="C6")
    C7 = AtomType(name="C7")  # thymine methyl
    C8 = AtomType(name="C8")
    O2 = AtomType(name="O2")
    O4 = AtomType(name="O4")
    O6 = AtomType(name="O6")

    # ----- Common ligand atom names (carbohydrates, cofactors, etc.) --
    C1 = AtomType(name="C1")
    C3 = AtomType(name="C3")
    C9 = AtomType(name="C9")
    C10 = AtomType(name="C10")
    C11 = AtomType(name="C11")
    C12 = AtomType(name="C12")
    C13 = AtomType(name="C13")
    C14 = AtomType(name="C14")
    C15 = AtomType(name="C15")
    C16 = AtomType(name="C16")
    C17 = AtomType(name="C17")
    C18 = AtomType(name="C18")
    C19 = AtomType(name="C19")
    C20 = AtomType(name="C20")
    O1 = AtomType(name="O1")
    O3 = AtomType(name="O3")
    O5 = AtomType(name="O5")
    O7 = AtomType(name="O7")
    O8 = AtomType(name="O8")
    O9 = AtomType(name="O9")
    N5 = AtomType(name="N5")
    N8 = AtomType(name="N8")
    N10 = AtomType(name="N10")
    S1 = AtomType(name="S1")
    S2 = AtomType(name="S2")
    P1 = AtomType(name="P1")
    P2 = AtomType(name="P2")

    # ----- Nucleotide-triphosphate ligand atoms ----------------------
    PA = AtomType(name="PA")
    PB = AtomType(name="PB")
    PG = AtomType(name="PG")
    O1A = AtomType(name="O1A")
    O2A = AtomType(name="O2A")
    O3A = AtomType(name="O3A")
    O1B = AtomType(name="O1B")
    O2B = AtomType(name="O2B")
    O3B = AtomType(name="O3B")
    O1G = AtomType(name="O1G")
    O2G = AtomType(name="O2G")
    O3G = AtomType(name="O3G")

    _all_types = [
        # protein (indices 0-36)
        N,
        CA,
        C,
        CB,
        O,
        CG,
        CG1,
        CG2,
        OG,
        OG1,
        SG,
        CD,
        CD1,
        CD2,
        ND1,
        ND2,
        OD1,
        OD2,
        SD,
        CE,
        CE1,
        CE2,
        CE3,
        NE,
        NE1,
        NE2,
        OE1,
        OE2,
        CH2,
        NH1,
        NH2,
        OH,
        CZ,
        CZ2,
        CZ3,
        NZ,
        OXT,
        # nucleic backbone (37-50)
        P,
        OP1,
        OP2,
        OP3,
        O5_prime,
        C5_prime,
        C4_prime,
        O4_prime,
        C3_prime,
        O3_prime,
        C2_prime,
        O2_prime,
        C1_prime,
        S5_prime,
        # nucleobases (51-68)
        N1,
        N2,
        N3,
        N4,
        N6,
        N7,
        N9,
        N11,
        C2,
        C4,
        C5,
        C6,
        C7,
        C8,
        O2,
        O4,
        O6,
        # common ligand atoms (69-)
        C1,
        C3,
        C9,
        C10,
        C11,
        C12,
        C13,
        C14,
        C15,
        C16,
        C17,
        C18,
        C19,
        C20,
        O1,
        O3,
        O5,
        O7,
        O8,
        O9,
        N5,
        N8,
        N10,
        S1,
        S2,
        P1,
        P2,
        # nucleotide-triphosphate ligands
        PA,
        PB,
        PG,
        O1A,
        O2A,
        O3A,
        O1B,
        O2B,
        O3B,
        O1G,
        O2G,
        O3G,
    ]
    _by_name = {atom.name: atom for atom in _all_types}

    @staticmethod
    def from_string(s: str) -> AtomType:
        return AtomTypes._by_name.get(s, None)

    @staticmethod
    def num_types() -> int:
        return len(AtomTypes._by_name)

    @staticmethod
    def all_types() -> list[AtomType]:
        return AtomTypes._all_types


# Using dataclass instead of BaseModel to avoid validation overhead
@dataclass
class ResType:
    name: str
    canonical_name: str

    def __eq__(self, other):
        if not isinstance(other, ResType):
            return False
        return self.name == other.name

    def is_gap(self) -> bool:
        return self.name == "-"


class ResTypes:
    A = ResType(name="A", canonical_name="ALA")
    R = ResType(name="R", canonical_name="ARG")
    N = ResType(name="N", canonical_name="ASN")
    D = ResType(name="D", canonical_name="ASP")
    C = ResType(name="C", canonical_name="CYS")
    Q = ResType(name="Q", canonical_name="GLN")
    E = ResType(name="E", canonical_name="GLU")
    G = ResType(name="G", canonical_name="GLY")
    H = ResType(name="H", canonical_name="HIS")
    I = ResType(name="I", canonical_name="ILE")
    L = ResType(name="L", canonical_name="LEU")
    K = ResType(name="K", canonical_name="LYS")
    M = ResType(name="M", canonical_name="MET")
    F = ResType(name="F", canonical_name="PHE")
    P = ResType(name="P", canonical_name="PRO")
    S = ResType(name="S", canonical_name="SER")  # codespell:ignore
    T = ResType(name="T", canonical_name="THR")
    W = ResType(name="W", canonical_name="TRP")
    Y = ResType(name="Y", canonical_name="TYR")
    V = ResType(name="V", canonical_name="VAL")
    X = ResType(name="X", canonical_name="UNK")
    RA = ResType(name="RA", canonical_name="A")  # RNA: Adenine
    RC = ResType(name="RC", canonical_name="C")  # RNA: Cytosine
    RG = ResType(name="RG", canonical_name="G")  # RNA: Guanine
    RU = ResType(name="RU", canonical_name="U")  # RNA: Uracil
    RX = ResType(name="RX", canonical_name="RX")  # RNA: Unknown
    DA = ResType(name="DA", canonical_name="DA")  # DNA: Adenine
    DC = ResType(name="DC", canonical_name="DC")  # DNA: Cytosine
    DG = ResType(name="DG", canonical_name="DG")  # DNA: Guanine
    DT = ResType(name="DT", canonical_name="DT")  # DNA: Thymine
    DX = ResType(name="DX", canonical_name="DX")  # DNA: Unknown
    GAP = ResType(name="-", canonical_name="GAP")  # Gap
    PAD = ResType(name="<PAD>", canonical_name="PAD")  # Unknown

    _by_name = {
        res.name: res
        for res in [
            A,
            R,
            N,
            D,
            C,
            Q,
            E,
            G,
            H,
            I,
            L,
            K,
            M,
            F,
            P,
            S,
            T,
            W,
            Y,
            V,
            RA,
            RC,
            RG,
            RU,
            RX,
            DA,
            DC,
            DG,
            DT,
            DX,
            GAP,
            PAD,
        ]
    }
    _by_canonical_name = {
        res.canonical_name: res
        for res in [
            A,
            R,
            N,
            D,
            C,
            Q,
            E,
            G,
            H,
            I,
            L,
            K,
            M,
            F,
            P,
            S,
            T,
            W,
            Y,
            V,
            RA,
            RC,
            RG,
            RU,
            RX,
            DA,
            DC,
            DG,
            DT,
            DX,
            GAP,
            PAD,
        ]
    }

    @staticmethod
    def basic_20_residue_types() -> list[ResType]:
        return [
            ResTypes.A,
            ResTypes.R,
            ResTypes.N,
            ResTypes.D,
            ResTypes.C,
            ResTypes.Q,
            ResTypes.E,
            ResTypes.G,
            ResTypes.H,
            ResTypes.I,
            ResTypes.L,
            ResTypes.K,
            ResTypes.M,
            ResTypes.F,
            ResTypes.P,
            ResTypes.S,
            ResTypes.T,
            ResTypes.W,
            ResTypes.Y,
            ResTypes.V,
        ]

    @staticmethod
    def rna_nucleotide_types() -> list[ResType]:
        return [ResTypes.RA, ResTypes.RC, ResTypes.RG, ResTypes.RU]

    @staticmethod
    def dna_nucleotide_types() -> list[ResType]:
        return [ResTypes.DA, ResTypes.DC, ResTypes.DG, ResTypes.DT]

    @staticmethod
    def from_string(s: str, return_unknown: bool = False, construct: bool = False) -> ResType:
        if construct:
            return ResType(name=s, canonical_name=s)
        ret = ResTypes._by_name.get(s, None)
        if ret is None:
            ret = ResTypes._by_canonical_name.get(s, None)
        if ret is None:
            if return_unknown:
                return ResTypes.X
        return ret

    @staticmethod
    def is_peptide(res: ResType) -> bool:
        if isinstance(res, str):
            res = ResTypes.from_string(res, construct=True)
        return res in ResTypes.basic_20_residue_types()

    @staticmethod
    def is_nucleotide(res: ResType) -> bool:
        if isinstance(res, str):
            res = ResTypes.from_string(res, construct=True)
        return res in ResTypes.rna_nucleotide_types() or res in ResTypes.dna_nucleotide_types()


class MSARecord(dict):
    def __init__(
        self,
        content: str | None = None,
        path: str | None = None,
        format: str = "a3m",
    ):
        super().__init__(
            content=content,
            path=path,
            format=format,
        )

    def is_file(self) -> bool:
        return self["path"] is not None

    def get_content(self, allowed_root: str | Path | None = None) -> str:
        """Return inline content or read it from an optionally confined path."""
        if self["content"] is not None:
            return self["content"]
        if self["path"] is not None:
            path = resolve_input_path(self["path"], allowed_root)
            with path.open() as f:
                self["content"] = f.read()
                return self["content"]
        raise ValueError("No content or file available")


class Template(dict):
    def __init__(
        self,
        content: str | None = None,
        path: str | None = None,
        format: str = "cif",  # noqa: A002 — public field name mirrors the JSON schema "format" key; callers pass format=
        chain_id: str | None = None,
    ):
        # ``chain_id`` selects which chain of a multi-chain template CIF to use;
        # ``None`` = auto-select the best-aligning chain.
        super().__init__(content=content, path=path, format=format, chain_id=chain_id)

    def is_file(self) -> bool:
        return self["path"] is not None

    def get_content(self, allowed_root: str | Path | None = None) -> str:
        """Return inline content or read it from an optionally confined path."""
        if self["content"] is not None:
            return self["content"]
        if self["path"] is not None:
            path = resolve_input_path(self["path"], allowed_root)
            with path.open() as f:
                self["content"] = f.read()
                return self["content"]
        raise ValueError("No content or file available")


class Polymer(dict):
    def __init__(
        self,
        polymer_type: PolymerType | str = PolymerType.PROTEIN,
        chain_id: str | list[str] | None = None,
        sequence: str | None = None,
        msas: list[MSARecord] | None = None,
        paired_msas: list[MSARecord] | None = None,
        templates: list[Template] | None = None,
        modifications: list[dict] | None = None,
        cyclic: bool = False,
    ):
        if isinstance(polymer_type, str):
            polymer_type = PolymerType(polymer_type)

        self._validate_chain_id(chain_id)
        self._validate_polymer_fields(polymer_type, sequence, templates)
        sequence = self._normalize_polymer_sequence(polymer_type, chain_id, sequence)
        modifications = self._normalize_modifications(polymer_type, sequence, modifications)
        if cyclic and polymer_type.value not in Polymer._SEQUENCE_ALPHABETS:
            raise ValueError(f"'cyclic' applies to protein, rna and dna polymers, not {polymer_type.value}")

        super().__init__(
            polymer_type=polymer_type.value if isinstance(polymer_type, PolymerType) else polymer_type,
            chain_id=chain_id,
            sequence=sequence,
            msas=msas,
            paired_msas=paired_msas,
            templates=templates,
        )
        # Set only when used, so a polymer without them keeps the shape every consumer already reads.
        if modifications:
            self["modifications"] = modifications
        if cyclic:
            self["cyclic"] = True

    _MODIFICATION_CODE = re.compile(r"^[A-Z0-9]{1,5}$")

    @staticmethod
    def _normalize_modifications(
        polymer_type: PolymerType, sequence: str | None, modifications: list[dict] | None
    ) -> list[dict] | None:
        """Validate chemical modifications: ``[{"ccd": "SEP", "position": 5}]``, ``position`` one-based.

        The residue at ``position`` is replaced by the CCD component ``ccd``, as OSS Boltz does for a polymer's
        ``modifications``. The sequence keeps its own letter there, for the MSA.
        """
        if modifications is None or len(modifications) == 0:
            return None
        if polymer_type.value not in Polymer._SEQUENCE_ALPHABETS:
            raise ValueError(f"'modifications' apply to protein, rna and dna polymers, not {polymer_type.value}")
        out: list[dict] = []
        seen: set[int] = set()
        for i, mod in enumerate(modifications):
            if not isinstance(mod, dict) or mod.keys() != {"ccd", "position"}:
                raise ValueError(f"modifications[{i}] must be a dict with 'ccd' and 'position', got {mod!r}")
            code, position = mod["ccd"], mod["position"]
            if not isinstance(code, str) or not Polymer._MODIFICATION_CODE.match(code):
                raise ValueError(f"modifications[{i}]: 'ccd' must be a CCD code (1-5 of A-Z0-9), got {code!r}")
            if isinstance(position, bool) or not isinstance(position, int | np.integer) or position < 1:
                raise ValueError(f"modifications[{i}]: 'position' is one-based and must be a positive integer")
            if sequence is not None and position > len(sequence):
                raise ValueError(f"modifications[{i}]: position {position} is beyond the {len(sequence)}-residue chain")
            if int(position) in seen:
                raise ValueError(f"modifications[{i}]: position {position} is modified twice")
            seen.add(int(position))
            out.append({"ccd": code, "position": int(position)})
        return out

    @staticmethod
    def _validate_chain_id(chain_id: str | list[str] | None) -> None:
        if chain_id is None:
            return

        pattern = re.compile(r"^[A-Za-z0-9]{1,4}$")

        if isinstance(chain_id, str):
            if not pattern.match(chain_id):
                raise ValueError(f"Chain ID '{chain_id}' is invalid. Must be 1-4 alphanumeric characters.")
        elif isinstance(chain_id, list):
            if len(chain_id) == 0:
                raise ValueError("Chain ID list cannot be empty.")
            for idx, cid in enumerate(chain_id):
                if not isinstance(cid, str):
                    raise ValueError(f"Chain ID at index {idx} must be a string, got {type(cid).__name__}")
                if not pattern.match(cid):
                    raise ValueError(
                        f"Chain ID '{cid}' at index {idx} is invalid. Must be 1-4 alphanumeric characters."
                    )
        else:
            raise ValueError(f"Chain ID must be a string or list of strings, got {type(chain_id).__name__}")

    _CCD_LIGAND_PATTERN = re.compile(r"^[A-Z0-9]{1,5}(?:_[A-Z0-9]{1,5})*$")

    # (canonical, ambiguous, unknown) per sequence polymer type. Ambiguous
    # letters are rewritten to the unknown residue with a warning: no backend
    # models them, and OpenFold2 indexes its restype table directly, so passing
    # one through reaches feature generation as a KeyError.
    _SEQUENCE_ALPHABETS = {
        PolymerType.PROTEIN.value: ("ACDEFGHIKLMNPQRSTVWXY", "BJOUZ", "X"),
        PolymerType.RNA.value: ("ACGNU", "BDHKMRSTVWXY", "N"),
        PolymerType.DNA.value: ("ACGNT", "BDHKMRSUVWXY", "N"),
    }

    @staticmethod
    def _normalize_polymer_sequence(
        polymer_type: PolymerType, chain_id: str | list[str] | None, sequence: str | None
    ) -> str | None:
        """Normalise a sequence polymer and reject letters outside its alphabet.

        Only ``PROTEIN`` / ``RNA`` / ``DNA`` are touched. A SMILES string is
        case-sensitive (``C`` is aliphatic carbon, ``c`` aromatic) and a CCD code
        has its own pattern, so both are returned unchanged.

        Without this check a stray character reached the backends and was folded
        into the unknown residue -- silently in the Boltz-2 path, with a log line
        in the OpenFold3 one -- so malformed input produced a plausible-looking
        structure instead of an error.

        Raises:
            ValueError: A character outside the polymer's alphabet.
        """
        alphabets = Polymer._SEQUENCE_ALPHABETS.get(polymer_type.value)
        if alphabets is None or sequence is None:
            return sequence
        canonical, ambiguous, unknown = alphabets

        where = f" of chain {chain_id!r}" if chain_id is not None else ""
        residues: list[str] = []
        invalid: list[tuple[int, str]] = []
        lowered = False
        degraded: set[str] = set()

        for position, original in enumerate(sequence, start=1):
            # Upper-case one ASCII letter at a time. str.upper() over the whole
            # string folds 'ß' to 'SS' and 'ﬃ' to 'FFI', which would turn
            # rejected input into accepted residues and change the chain length.
            letter = original.upper() if "a" <= original <= "z" else original
            lowered = lowered or letter != original
            if letter in canonical:
                residues.append(letter)
            elif letter in ambiguous:
                degraded.add(letter)
                residues.append(unknown)
            else:
                invalid.append((position, original))

        if invalid:
            detail = ", ".join(f"{c!r} at position {i}" for i, c in invalid[:5])
            if len(invalid) > 5:
                detail += f", and {len(invalid) - 5} more"
            raise ValueError(
                f"Invalid {polymer_type.value} sequence{where}: {detail}. "
                f"A {polymer_type.value} sequence must use the one-letter residue codes "
                f"{canonical} (ambiguity codes {ambiguous} "
                f"are accepted and read as unknown)."
            )

        if lowered:
            _logger.warning(
                "Lower-case residues in the %s sequence%s were upper-cased; a primary "
                "sequence carries no alignment case convention.",
                polymer_type.value,
                where,
            )
        if degraded:
            _logger.warning(
                "Ambiguity codes %s in the %s sequence%s were replaced with %r.",
                ", ".join(repr(c) for c in sorted(degraded)),
                polymer_type.value,
                where,
                unknown,
            )

        return "".join(residues)

    @staticmethod
    def msa_row_alphabet(polymer_type: PolymerType) -> frozenset[str] | None:
        """Characters an A3M row may carry, or ``None`` for a non-sequence polymer.

        The residue codes of the primary-sequence contract, their lower-case
        forms, and the gap. Derived from the same table so the two paths cannot
        drift apart.
        """
        alphabets = Polymer._SEQUENCE_ALPHABETS.get(polymer_type.value)
        if alphabets is None:
            return None
        canonical, ambiguous, _ = alphabets
        letters = canonical + ambiguous
        return frozenset(letters + letters.lower() + "-")

    @staticmethod
    def validate_msa_row(
        polymer_type: PolymerType, chain_id: str | list[str] | None, row: int, sequence: str | None
    ) -> None:
        """Reject symbols an A3M row may not carry, without rewriting it.

        Case is load-bearing here and must survive untouched: an upper-case
        letter is an aligned residue, a lower-case one an insertion relative to
        the query that ``generate_deletion_matrix`` counts, and ``-`` an aligned
        gap. So this only rejects. Left unchecked, a stray symbol reaches the
        backends as an unknown residue under Boltz-2 and OpenFold3 and as a
        ``KeyError`` under OpenFold2 -- the split this validation exists to end.

        Raises:
            ValueError: A character outside the polymer's MSA alphabet.
        """
        allowed = Polymer.msa_row_alphabet(polymer_type)
        if allowed is None or not sequence:
            return
        invalid = [(position, c) for position, c in enumerate(sequence, start=1) if c not in allowed]
        if not invalid:
            return
        detail = ", ".join(f"{c!r} at position {position}" for position, c in invalid[:5])
        if len(invalid) > 5:
            detail += f", and {len(invalid) - 5} more"
        raise ValueError(
            f"Invalid {polymer_type.value} MSA row {row} of chain {chain_id!r}: {detail}. "
            f"An MSA row may carry the residue codes {''.join(sorted(allowed - {'-'}))}, "
            f"their lower-case forms for insertions, and '-' for a gap."
        )

    @staticmethod
    def _validate_polymer_fields(polymer_type: PolymerType, sequence: str | None, templates: list | None) -> None:
        if sequence is None:
            raise ValueError(f"{polymer_type.value} must have 'sequence'")

        # Guard every polymer type, not just the ones with an alphabet: a
        # non-string otherwise reaches re.match as a TypeError for a CCD code,
        # str.upper as an AttributeError for a sequence polymer, and nothing at
        # all for SMILES. Only ValueError carries the input id added downstream.
        if not isinstance(sequence, str):
            raise ValueError(f"{polymer_type.value} 'sequence' must be a string, got {type(sequence).__name__}")

        if polymer_type == PolymerType.CCD_LIGAND:
            if not Polymer._CCD_LIGAND_PATTERN.match(sequence):
                raise ValueError(
                    f"ccd_ligand sequence {sequence!r} must be one CCD code "
                    f"or an underscore-joined list of CCD codes "
                    f"(uppercase A-Z0-9, each token 1-5 chars), "
                    f"e.g. 'ATP' or 'ATP_FAD'."
                )

        if templates is not None and len(templates) > 0:
            if polymer_type != PolymerType.PROTEIN:
                raise ValueError(
                    f"Templates are only allowed for protein molecules. "
                    f"Polymer type is '{polymer_type.value}' but templates were provided."
                )


DEFAULT_CONSTRAINT_MAX_DISTANCE = 6.0
"""Default contact distance in angstrom of a pocket or contact constraint (OSS Boltz-2 default)."""


def _normalize_site(site: object, *, where: str, atom_required: bool = False) -> dict:
    """Normalise one residue or atom reference of a constraint to a dict.

    Accepts the OSS Boltz YAML form, a sequence ``[chain, residue]``, ``[chain, atom_name]`` (a ligand atom) or
    ``[chain, residue, atom_name]``, and the dict form ``{"chain_id", "residue_index", "atom_name"}``. ``residue_index``
    is one-based. A polymer site names a ``residue_index``. A ligand site names an ``atom_name``. A bond atom names
    both for a polymer and only ``atom_name`` for a ligand, whose single residue is ``1``.
    """
    if isinstance(site, dict):
        unknown = set(site) - {"chain_id", "residue_index", "atom_name"}
        if unknown:
            raise ValueError(f"{where}: unknown keys {sorted(unknown)}")
        chain_id, residue_index, atom_name = site.get("chain_id"), site.get("residue_index"), site.get("atom_name")
    elif isinstance(site, list | tuple):
        if len(site) == 2:
            chain_id, other = site
            residue_index, atom_name = (None, other) if isinstance(other, str) else (other, None)
        elif len(site) == 3:
            chain_id, residue_index, atom_name = site
        else:
            raise ValueError(
                f"{where}: expected [chain, residue], [chain, atom] or [chain, residue, atom], got {site!r}"
            )
    else:
        raise ValueError(f"{where}: expected a dict or a sequence, got {type(site).__name__}")

    if not isinstance(chain_id, str) or not chain_id:
        raise ValueError(f"{where}: 'chain_id' must be a non-empty string, got {chain_id!r}")
    if residue_index is not None and (
        isinstance(residue_index, bool) or not isinstance(residue_index, int | np.integer) or residue_index < 1
    ):
        raise ValueError(f"{where}: 'residue_index' is one-based and must be a positive integer, got {residue_index!r}")
    if atom_name is not None and (not isinstance(atom_name, str) or not atom_name):
        raise ValueError(f"{where}: 'atom_name' must be a non-empty string, got {atom_name!r}")
    if residue_index is None and atom_name is None:
        raise ValueError(f"{where}: give a 'residue_index' (polymer) or an 'atom_name' (ligand)")
    if atom_required and atom_name is None:
        raise ValueError(f"{where}: 'atom_name' is required")

    out: dict = {"chain_id": chain_id}
    if residue_index is not None:
        out["residue_index"] = int(residue_index)
    if atom_name is not None:
        out["atom_name"] = atom_name
    return out


def _normalize_distance(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
        raise ValueError(f"{where}: 'max_distance' must be a number, got {value!r}")
    if not 0 < float(value) <= 100.0:
        raise ValueError(f"{where}: 'max_distance' must be in (0, 100] angstrom, got {value!r}")
    return float(value)


class PocketConstraint(dict):
    """Boltz-2 pocket constraint: the ``binder`` chain should sit within ``max_distance`` of every ``contacts`` site.

    ``contacts`` lists polymer residues (``{"chain_id": "A", "residue_index": 10}``, one-based) or ligand atoms
    (``{"chain_id": "B", "atom_name": "C1"}``). ``force`` turns on the steering potential that pushes the sampled
    structure to satisfy the constraint, as in OSS Boltz-2.
    """

    def __init__(
        self,
        binder: str,
        contacts: list[dict | list | tuple],
        max_distance: float = DEFAULT_CONSTRAINT_MAX_DISTANCE,
        force: bool = False,
    ):
        where = "pocket constraint"
        if not isinstance(binder, str) or not binder:
            raise ValueError(f"{where}: 'binder' must be a non-empty chain id, got {binder!r}")
        if not contacts:
            raise ValueError(f"{where}: 'contacts' must list at least one site")
        super().__init__(
            constraint_type="pocket",
            binder=binder,
            contacts=[_normalize_site(c, where=f"{where} contact") for c in contacts],
            max_distance=_normalize_distance(max_distance, where),
            force=bool(force),
        )


class ContactConstraint(dict):
    """Boltz-2 contact constraint: two sites (``token1``, ``token2``) within ``max_distance``. Site form as in
    :class:`PocketConstraint` ``contacts``."""

    def __init__(
        self,
        token1: dict | list | tuple,
        token2: dict | list | tuple,
        max_distance: float = DEFAULT_CONSTRAINT_MAX_DISTANCE,
        force: bool = False,
    ):
        where = "contact constraint"
        super().__init__(
            constraint_type="contact",
            token1=_normalize_site(token1, where=f"{where} token1"),
            token2=_normalize_site(token2, where=f"{where} token2"),
            max_distance=_normalize_distance(max_distance, where),
            force=bool(force),
        )


class BondConstraint(dict):
    """Boltz-2 covalent bond between two atoms, each ``{"chain_id", "residue_index", "atom_name"}`` (one-based
    residue; a ligand's single residue is ``1`` and may be omitted)."""

    def __init__(self, atom1: dict | list | tuple, atom2: dict | list | tuple):
        where = "bond constraint"
        super().__init__(
            constraint_type="bond",
            atom1=_normalize_site(atom1, where=f"{where} atom1", atom_required=True),
            atom2=_normalize_site(atom2, where=f"{where} atom2", atom_required=True),
        )


_CONSTRAINT_TYPES = {"pocket": PocketConstraint, "contact": ContactConstraint, "bond": BondConstraint}


def _plain(value: object) -> object:
    """Numpy arrays and scalars of a row that went through Arrow, as lists and Python numbers."""
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    return value


def normalize_constraints(constraints: list | tuple | None) -> list[dict] | None:
    """Validate request constraints and return them as plain dicts, or ``None`` when there are none.

    An entry is a :class:`PocketConstraint`, :class:`ContactConstraint` or :class:`BondConstraint`, or a dict with a
    ``constraint_type`` of ``pocket``, ``contact`` or ``bond`` (or, as in OSS Boltz YAML, one key of that name holding
    the fields).
    """
    if constraints is None:
        return None
    constraints = _plain(constraints)
    if not isinstance(constraints, list | tuple):
        raise ValueError(f"constraints must be a list, got {type(constraints).__name__}")
    out: list[dict] = []
    for i, raw in enumerate(constraints):
        if not isinstance(raw, dict):
            raise ValueError(f"constraints[{i}] must be a dict, got {type(raw).__name__}")
        kind = raw.pop("constraint_type", None)
        if kind is None:
            named = [k for k in _CONSTRAINT_TYPES if raw.get(k) is not None]
            if len(named) != 1 or not isinstance(raw[named[0]], dict):
                raise ValueError(f"constraints[{i}] needs a 'constraint_type' of {sorted(_CONSTRAINT_TYPES)}")
            kind = named[0]
            raw = raw[kind]
        # Arrow fills absent fields with nulls in both flat and named constraints.
        fields = {k: v for k, v in raw.items() if v is not None}
        if kind not in _CONSTRAINT_TYPES:
            raise ValueError(
                f"constraints[{i}]: unknown constraint_type {kind!r}, expected one of {sorted(_CONSTRAINT_TYPES)}"
            )
        try:
            out.append(dict(_CONSTRAINT_TYPES[kind](**fields)))
        except TypeError as e:
            raise ValueError(f"constraints[{i}] ({kind}): {e}") from e
    return out or None


def _chain_ids_of_polymers(polymers: list | None) -> set[str]:
    ids: set[str] = set()
    # ``polymers`` is an array when the request came back from an Arrow batch, so never test it for truth.
    for poly in () if polymers is None else polymers:
        chain_id = poly.get("chain_id") if isinstance(poly, dict) else None
        if chain_id is None:
            ids.add("A")  # the featurizers name a chain without an id "A"
        elif isinstance(chain_id, str):
            ids.add(chain_id)
        else:
            ids.update(str(c) for c in chain_id)
    return ids


def _constraint_chain_ids(constraint: dict) -> list[str]:
    kind = constraint["constraint_type"]
    if kind == "pocket":
        return [constraint["binder"], *(c["chain_id"] for c in constraint["contacts"])]
    if kind == "contact":
        return [constraint["token1"]["chain_id"], constraint["token2"]["chain_id"]]
    return [constraint["atom1"]["chain_id"], constraint["atom2"]["chain_id"]]


class InputRequest(dict):
    """One prediction input: polymers and, for Boltz-2, optional pocket, contact and bond ``constraints``.

    ``constraints`` is validated here and stored as plain dicts under the ``constraints`` key, only when given. Every
    chain a constraint names must be a ``chain_id`` of ``polymers``. Residue and atom names resolve at featurization.
    """

    def __init__(
        self,
        input_id: str | None = None,
        polymers: list[Polymer] | None = None,
        constraints: list[PocketConstraint | ContactConstraint | BondConstraint | dict] | None = None,
        distance_constraint: dict[str, object] | None = None,
    ):
        super().__init__(
            input_id=input_id,
            polymers=polymers,
        )
        normalized = normalize_constraints(constraints)
        if normalized is not None:
            known = _chain_ids_of_polymers(polymers)
            for i, constraint in enumerate(normalized):
                missing = sorted({c for c in _constraint_chain_ids(constraint) if c not in known})
                if missing:
                    raise ValueError(
                        f"constraints[{i}] ({constraint['constraint_type']}) names chain(s) {missing} "
                        f"that are not a chain_id of any polymer (known: {sorted(known)})"
                    )
            self["constraints"] = normalized
        if distance_constraint is not None:
            self["distance_constraint"] = distance_constraint


class MSAParsed(dict):
    """Parsed A3M MSA file.

    Contains:
        sequences: aligned sequences (lowercase deletions removed)
        raw: original sequences with lowercase letters (deletion info)
        descriptions: sequence descriptions
        comments: optional list of comment lines (starting with '#') from the file
    """

    def __init__(
        self,
        sequences: list[str],
        raw: list[str],
        descriptions: list[str] | None = None,
        comments: list[str] | None = None,
    ):
        super().__init__(sequences=sequences, raw=raw, descriptions=descriptions, comments=comments)

    @staticmethod
    def concat(msas: list["MSAParsed"] | None) -> Optional["MSAParsed"]:
        # Validate for falsy input
        if not msas:
            return None

        # Return the sole element when only one MSA
        if len(msas) == 1:
            return msas[0]

        # Flatten all sequences
        sequences = [seq for msa in msas for seq in msa["sequences"]]

        # Flatten all raw strings
        raw = [raw_seq for msa in msas for raw_seq in msa["raw"]]

        # Concatenate descriptions - None only when no descriptions exist
        has_any_descriptions = any(msa["descriptions"] is not None for msa in msas)

        if has_any_descriptions:
            descriptions = []
            for msa in msas:
                if msa["descriptions"] is not None:
                    descriptions.extend(msa["descriptions"])
                else:
                    # Add empty strings as placeholders for MSAs without descriptions
                    descriptions.extend([""] * len(msa["sequences"]))
        else:
            descriptions = None

        return MSAParsed(sequences=sequences, raw=raw, descriptions=descriptions)


class TemplateParsed(dict):
    def __init__(
        self,
        content: str | None = None,
        format: str = "cif",  # noqa: A002 — public field name mirrors the JSON schema "format" key; callers pass format=
        chain_id: str | None = None,
    ):
        super().__init__(content=content, format=format, chain_id=chain_id)


class PolymerParsed(dict):
    def __init__(
        self,
        polymer_type: PolymerType | str = PolymerType.PROTEIN,
        chain_id: str | list[str] | None = None,
        sequence: str | None = None,
        msas: list[MSAParsed] | None = None,
        paired_msas: list[MSAParsed] | None = None,
        templates: list[TemplateParsed] | None = None,
        modifications: list[dict] | None = None,
        cyclic: bool = False,
    ):
        super().__init__(
            polymer_type=polymer_type.value if isinstance(polymer_type, PolymerType) else polymer_type,
            chain_id=chain_id,
            sequence=sequence,
            msas=msas,
            paired_msas=paired_msas,
            templates=templates,
        )
        if modifications:
            self["modifications"] = [dict(m) for m in modifications]
        if cyclic:
            self["cyclic"] = True


class InputParsed(dict):
    """Parsed input. ``constraints`` and ``distance_constraint`` are set only when given."""

    def __init__(
        self,
        input_id: str | None = None,
        polymers: list[PolymerParsed] | None = None,
        constraints: list[dict] | None = None,
        distance_constraint: dict[str, object] | None = None,
    ):
        super().__init__(input_id=input_id, polymers=polymers)
        if constraints:
            self["constraints"] = constraints
        if distance_constraint is not None:
            self["distance_constraint"] = distance_constraint


# Canonical mol-type encoding used by ``FoldingOutput.mol_types``. Producers
# whose internal encoding differs must remap to this convention in their
# postprocessor so downstream writers can rely on a single contract.
MOL_TYPE_PROTEIN = 0
MOL_TYPE_RNA = 1
MOL_TYPE_DNA = 2
MOL_TYPE_LIGAND = 3


class FoldingOutput(dict):
    def __init__(
        self,
        atom_positions: np.ndarray,
        residue_types: np.ndarray,
        atom_mask: np.ndarray,
        residue_indices: np.ndarray,
        b_factors: np.ndarray | None = None,
        chain_indices: np.ndarray | None = None,
        plddt: np.ndarray | None = None,
        ptm: float | None = None,
        iptm: float | None = None,
        pae: np.ndarray | None = None,
        max_pae: float | None = None,
        residue_names: list[str] | None = None,
        mol_types: np.ndarray | None = None,
        atom_names: np.ndarray | None = None,
        atom_elements: np.ndarray | None = None,
        atom_token_rank: np.ndarray | None = None,
    ):
        """
        Args:
            atom_positions: (num_res, num_atom_type, 3)
                Cartesian coordinates of atoms in angstroms
            residue_types: (num_res)
                Amino-acid type for each residue represented as an integer between 0 and
                20, where 20 is 'X'.
            atom_mask: (num_res, num_atom_type)
                Binary float mask to indicate presence of a particular atom. 1.0 if an atom
                is present and 0.0 if not. This should be used for loss masking.
            residue_indices: (num_res)
                Residue index as used in PDB. It is not necessarily continuous or 0-indexed.
            b_factors: (num_res, num_atom_type)
                B-factors, or temperature factors, of each residue (in sq. angstroms units),
                representing the displacement of the residue from its ground truth mean value.
            chain_indices: (num_res)
                Chain indices for multi-chain predictions.
            plddt: (num_res)
                Predicted Local Distance Difference Test score per residue, ranging
                from 0 to 100. Higher values indicate greater confidence in the
                predicted position of each residue. Scores above 90 are considered
                high confidence, 70-90 moderate, and below 70 low confidence.
            ptm: scalar
                Predicted Template Modeling (pTM) score between 0 and 1, estimating
                the overall global quality of the predicted structure. Higher values
                indicate better predicted alignment to the true structure.
            iptm: scalar
                Interface predicted Template Modeling (ipTM) score between 0 and 1,
                estimating the accuracy of predicted inter-chain interfaces in
                multimer predictions. Only meaningful for multi-chain structures.
            pae: (num_res, num_res)
                Predicted Aligned Error matrix in angstroms. Entry (i, j) represents
                the expected positional error at residue i when the predicted and
                true structures are aligned on residue j. Lower values indicate
                higher confidence in the relative positioning of residue pairs.
            max_pae: scalar
                Maximum possible Predicted Aligned Error value in angstroms, used
                for normalizing the PAE matrix.
            residue_names: (num_res,) list of strings, optional
                Per-residue CCD/PDB three-letter codes (``"ALA"``, ``"TYR"``,
                ``"SAH"``, ``"DA"``, ``"A"`` for RNA adenine, …). When
                provided, the CIF writer uses these for HETATM identity and
                Entity ``ChemComp`` construction instead of the protein
                heuristic. Producers that don't preserve CCD identity (e.g.
                AlphaFold2-style pipelines) leave this as ``None``.
            mol_types: (num_res,) integer ndarray, optional
                Per-residue molecule-type id (0=protein, 1=RNA, 2=DNA,
                3=ligand). Lets the writer classify chains explicitly rather
                than inferring from residue letters. When ``None``, writers
                fall back to the legacy classification heuristics.
            atom_names: (num_res, num_atom_type) string ndarray, optional
                Per-slot atom name as the producer named it. ``AtomTypes`` is a
                fixed vocabulary, so ligand atoms whose names fall outside it
                occupy overflow slots whose canonical name is unrelated to the
                atom. When provided, writers emit these names instead of the
                slot's ``AtomTypes`` name. Entries are empty where the
                ``atom_mask`` is zero, and writers fall back to the slot name
                for any empty entry.
            atom_elements: (num_res, num_atom_type) string ndarray, optional
                Per-slot element symbol. Writers otherwise derive the element
                from the first character of the atom name, which is wrong for
                two-letter elements (CL, FE, MG, ZN, ...).
            atom_token_rank: (num_res, num_atom_type) integer ndarray, optional
                Order of occupied slots within each token in the source model.
        """
        super().__init__(
            atom_positions=atom_positions,
            residue_types=residue_types,
            atom_mask=atom_mask,
            residue_indices=residue_indices,
            b_factors=b_factors,
            chain_indices=chain_indices,
            plddt=plddt,
            ptm=ptm,
            iptm=iptm,
            pae=pae,
            max_pae=max_pae,
            residue_names=residue_names,
            mol_types=mol_types,
            atom_names=atom_names,
            atom_elements=atom_elements,
        )
        if atom_token_rank is not None:
            self["atom_token_rank"] = atom_token_rank

    def get_score_values(self) -> dict[str, np.ndarray | float | None]:
        """Score fields as stored: arrays for ``plddt`` and ``pae``, floats otherwise.

        ``plddt`` and ``pae`` are reported only when they are NumPy arrays; the
        scalar scores are ``None`` when missing or NaN.
        """
        values: dict[str, np.ndarray | float | None] = {
            "plddt": None,
            "ptm": None,
            "iptm": None,
            "pae": None,
            "max_pae": None,
        }
        for key in ("plddt", "pae"):
            if isinstance(self[key], np.ndarray):
                values[key] = self[key]
        for key in ("ptm", "iptm", "max_pae"):
            if self[key] is not None and not np.isnan(self[key]):
                values[key] = float(self[key])
        return values

    def get_scores(self) -> dict:
        """JSON-able scores: :meth:`get_score_values` with arrays as nested lists."""
        return {
            key: value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in self.get_score_values().items()
        }
