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
"""The stereochemistry an atomized ligand reaches the design model with.

A ligand reaches the model one atom at a time, and the arrangement of its atoms in space would otherwise be the
only thing the batch says about its handedness. The four features here state it outright, for the atoms of a ligand
and for nothing else: a protein residue is one token and carries its stereochemistry in its atom37 layout.

* ``chirality`` holds, for each atom, six blocks of three numbers: a unit vector per neighbour of a stereogenic
  centre, taken from the ideal polyhedron of the centre's geometry rather than from the input's own coordinates, so
  that only the handedness survives. The blocks an atom does not fill repeat the ones it does.
* ``chiral_frame_atoms`` names the tokens of each frame: two origin tokens, then the neighbours.
* ``chiral_slot_owner`` names, per block, the centre that wrote it.
* ``tetrahedral_vertices`` names the four tokens of a tetrahedral centre, the centre itself standing in for a
  missing fourth neighbour.

Which centres count is the chemistry of the component, which only its chemical dictionary states: an input gives
coordinates, and a coordinate alone cannot say whether a centre is stereogenic at all. The component tables of the
input state the ideal conformer of each ligand, the same conformer the upstream code reads out of its dictionary,
and RDKit assigns the stereo tags from it, as upstream does.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from functools import cache
from itertools import permutations
from typing import Final

import numpy as np

from bionemo_ir._extras import pipeline_extra

with pipeline_extra():
    from rdkit import Chem, RDLogger

#: Blocks of three numbers each atom carries, and the width of the feature.
BLOCKS: Final = 6
WIDTH: Final = BLOCKS * 3

#: Unit vectors of each coordination geometry, which a stereogenic centre's neighbours are read onto.
_IDEAL_POLYHEDRA: Final[dict[str, np.ndarray]] = {
    "tetrahedral": np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=np.float32) / np.sqrt(3),
    "square_planar": np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], dtype=np.float32),
    "trigonal_bipyramidal": np.array(
        [[1, 0, 0], [-0.5, np.sqrt(3) / 2, 0], [-0.5, -np.sqrt(3) / 2, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float32
    ),
    "octahedral": np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float32),
}

#: Geometry of each RDKit stereo tag that names one, by the tag's own number.
_GEOMETRY_OF_TAG: Final = {
    1: "tetrahedral",
    2: "tetrahedral",
    6: "square_planar",
    7: "trigonal_bipyramidal",
    8: "octahedral",
}

#: Elements whose centres a near-planar or metal-bonded arrangement would call tetrahedral by mistake.
_PHOSPHORUS_AND_SULPHUR: Final = (15, 16)
_PLANARITY_THRESHOLD: Final = 0.05
_METAL_NUMBERS: Final = frozenset(
    [
        3,
        11,
        19,
        37,
        55,
        87,
        4,
        12,
        20,
        38,
        56,
        88,
        21,
        22,
        23,
        24,
        25,
        26,
        27,
        28,
        29,
        30,
        39,
        40,
        41,
        42,
        43,
        44,
        45,
        46,
        47,
        48,
        72,
        73,
        74,
        75,
        76,
        77,
        78,
        79,
        80,
        13,
        31,
        49,
        50,
        81,
        82,
        83,
        *range(57, 72),
        *range(89, 104),
    ]
)


@dataclass(frozen=True)
class Component:
    """The chemistry of one ligand component, as its input's ``chem_comp_atom`` and ``chem_comp_bond`` state it."""

    name: str
    atoms: tuple[str, ...]
    elements: tuple[int, ...]
    charges: tuple[int, ...]
    ideal: tuple[tuple[float, float, float], ...]
    bonds: tuple[tuple[int, int, int], ...]  #: ``(atom, atom, bond type)`` in the dictionary's codes


@dataclass(frozen=True)
class Stereochemistry:
    """What the ideal conformer of a component says about its handedness."""

    centers: dict[str, str]  #: geometry of each stereogenic centre, by atom name
    double_bonds: tuple[tuple[str, str], ...]  #: the two ends of each stereogenic double bond, by atom name


#: RDKit bond order of each dictionary bond type, and whether that type is aromatic.
_RDKIT_BOND: Final = {
    1: (Chem.BondType.SINGLE, False),
    2: (Chem.BondType.DOUBLE, False),
    3: (Chem.BondType.TRIPLE, False),
    4: (Chem.BondType.QUADRUPLE, False),
    5: (Chem.BondType.SINGLE, True),
    6: (Chem.BondType.DOUBLE, True),
    7: (Chem.BondType.TRIPLE, True),
    8: (Chem.BondType.DATIVE, False),
    9: (Chem.BondType.AROMATIC, True),
}


@cache
def stereochemistry(component: Component) -> Stereochemistry:
    """Return the stereogenic centres and double bonds of a component, assigned from its ideal conformer.

    The assignment is RDKit's, from the three-dimensional conformer the dictionary states, which is how the upstream
    pipeline assigns it. A centre a near-planar arrangement, a phosphate or a sulphate would otherwise claim is left
    out: those interconvert, and the model is not asked to hold them.
    """
    RDLogger.DisableLog("rdApp.*")
    try:
        molecule = _molecule(component)
        Chem.AssignAtomChiralTagsFromStructure(molecule)
        Chem.AssignStereochemistryFrom3D(molecule)
    except (ValueError, RuntimeError):
        return Stereochemistry(centers={}, double_bonds=())
    finally:
        RDLogger.EnableLog("rdApp.*")

    centers = {}
    for atom in molecule.GetAtoms():
        geometry = _GEOMETRY_OF_TAG.get(int(atom.GetChiralTag()))
        if geometry is None or (geometry == "tetrahedral" and _is_false_tetrahedral(atom, molecule)):
            continue
        centers[component.atoms[atom.GetIdx()]] = geometry
    double_bonds = []
    for bond in molecule.GetBonds():
        stereo = str(bond.GetStereo())
        if bond.GetBondType() == Chem.BondType.DOUBLE and stereo in ("STEREOE", "STEREOZ", "STEREOCIS", "STEREOTRANS"):
            double_bonds.append((component.atoms[bond.GetBeginAtomIdx()], component.atoms[bond.GetEndAtomIdx()]))
    return Stereochemistry(centers=centers, double_bonds=tuple(double_bonds))


def _molecule(component: Component) -> Chem.Mol:
    """Return the component as an RDKit molecule with its ideal conformer, hydrogens and all."""
    molecule = Chem.RWMol()
    for number, charge in zip(component.elements, component.charges, strict=True):
        atom = Chem.Atom(number)
        atom.SetFormalCharge(charge)
        molecule.AddAtom(atom)
    conformer = Chem.Conformer(len(component.atoms))
    conformer.SetPositions(np.ascontiguousarray(component.ideal, dtype=np.float64))
    molecule.AddConformer(conformer, assignId=True)
    for first, second, kind in component.bonds:
        order, _ = _RDKIT_BOND[kind]
        molecule.AddBond(first, second, order=order)
    try:
        Chem.SanitizeMol(molecule)
    except Chem.MolSanitizeException:
        pass  # an unsanitized molecule still carries the geometry the tags come from
    return molecule.GetMol()


def _is_false_tetrahedral(atom: Chem.Atom, molecule: Chem.Mol) -> bool:
    """Whether a tetrahedral tag is one of the three arrangements that only look like a centre."""
    neighbours = [(bond.GetOtherAtom(atom), bond.GetOtherAtomIdx(atom.GetIdx())) for bond in atom.GetBonds()]
    if atom.GetAtomicNum() in _PHOSPHORUS_AND_SULPHUR and sum(1 for a, _ in neighbours if a.GetAtomicNum() == 8) >= 2:
        return True  # a phosphate or a sulphate interconverts
    if atom.GetIsAromatic() and any(a.GetAtomicNum() in _METAL_NUMBERS for a, _ in neighbours):
        return True  # a ring bonded to a metal is not a centre
    if len(neighbours) >= 3 and molecule.GetNumConformers() > 0:
        positions = molecule.GetConformer()
        center = np.array(positions.GetAtomPosition(atom.GetIdx()))
        vectors = [np.array(positions.GetAtomPosition(neighbours[i][1])) - center for i in range(3)]
        volume = abs(np.dot(vectors[0], np.cross(vectors[1], vectors[2])))
        norms = np.prod([np.linalg.norm(vector) for vector in vectors])
        return bool(volume / max(norms, 1e-8) < _PLANARITY_THRESHOLD)
    return False


@cache
def _templates(geometry: str, count: int) -> tuple[np.ndarray, ...] | None:
    """Return one labelling of the ideal polyhedron per handedness: the labellings no rotation relates."""
    polyhedron = _IDEAL_POLYHEDRA.get(geometry)
    if polyhedron is None or not 3 <= count <= len(polyhedron):
        return None
    chosen: list[np.ndarray] = []
    from scipy.spatial.transform import Rotation

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Optimal rotation is not uniquely or poorly defined")
        for order in permutations(range(count)):
            candidate = polyhedron[:count][list(order)]
            if not any(Rotation.align_vectors(candidate, kept)[1] < 1e-5 for kept in chosen):
                chosen.append(candidate)
    return tuple(chosen)


def _idealized(neighbours: np.ndarray, geometry: str) -> np.ndarray:
    """Return the ideal polyhedron of ``geometry``, labelled as ``neighbours`` are and turned onto them."""
    templates = _templates(geometry, len(neighbours))
    if templates is None or not np.isfinite(neighbours).all():
        return neighbours.astype(np.float32)
    from scipy.spatial.transform import Rotation

    unit = neighbours / np.maximum(np.linalg.norm(neighbours, axis=1, keepdims=True), 1e-8)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Optimal rotation is not uniquely or poorly defined")
        residuals = [Rotation.align_vectors(unit, template)[1] for template in templates]
        template = templates[int(np.argmin(residuals))]
        rotation, _ = Rotation.align_vectors(unit, template)
    return rotation.apply(template).astype(np.float32)


#: Planar frames of a double bond, by ``(side, neighbours left, neighbours right)``. The bond lies on the x axis,
#: every bond is one unit long and every angle is 120 degrees; ``side`` is +1 when the first neighbour of each end
#: is on the same side of the bond and -1 when it is not.
@cache
def _double_bond_template(side: int, left: int, right: int) -> np.ndarray:
    return np.array(
        [[-0.5, 0, 0], [0.5, 0, 0]]
        + [[-1, np.sqrt(3) / 2, 0], [-1, -np.sqrt(3) / 2, 0]][:left]
        + [[1, side * np.sqrt(3) / 2, 0], [1, -side * np.sqrt(3) / 2, 0]][:right],
        dtype=np.float32,
    )


def _side_of_double_bond(coords: np.ndarray) -> int | None:
    """Return +1 when the two substituents lie on one side of the bond, -1 when they do not, and ``None`` when the
    arrangement says neither: the rows are the two ends and then one substituent of each."""
    if not np.isfinite(coords).all():
        return None
    axis = coords[1] - coords[0]
    length = float(np.linalg.norm(axis))
    if length < 1e-6:
        return None
    axis = axis / length
    substituents = coords[2:] - coords[:2]
    projected = substituents - (substituents @ axis)[:, None] * axis
    lengths = np.linalg.norm(projected, axis=1)
    if np.any(lengths < 1e-6):
        return None
    cosine = float(np.dot(projected[0], projected[1]) / np.prod(lengths))
    return None if abs(cosine) < 0.5 else (1 if cosine > 0 else -1)


def features(
    coord: np.ndarray,
    token: np.ndarray,
    is_atomized: np.ndarray,
    neighbours: dict[int, list[int]],
    centers: list[tuple[int, str]],
    double_bonds: list[tuple[int, int]],
) -> dict[str, np.ndarray]:
    """Return the four stereochemistry features, per atom.

    Args:
        coord: ``[atoms, 3]`` coordinates of the structure.
        token: the token each atom belongs to.
        is_atomized: per atom, whether its token is the atom itself.
        neighbours: the atoms each atom is bonded to, by atom.
        centers: ``(atom, geometry)`` of every stereogenic centre of the structure.
        double_bonds: the two ends of every stereogenic double bond of the structure.

    Returns:
        ``chirality`` ``[atoms, 18]``, ``chiral_frame_atoms`` ``[atoms, 6, 8]``, ``chiral_slot_owner``
        ``[atoms, 6]`` and ``tetrahedral_vertices`` ``[atoms, 4]``.
    """
    n = len(token)
    vectors = np.zeros((n, WIDTH), dtype=np.float32)
    frames = np.full((n, BLOCKS, 8), -1, dtype=np.int64)
    owners = np.full((n, BLOCKS), -1, dtype=np.int64)
    vertices = np.full((n, 4), -1, dtype=np.int64)
    # Only a ligand atom is a token of its own, which is what a frame can name.
    alone = is_atomized & (np.bincount(token, minlength=n)[token] == 1)

    eligible: list[tuple[int, str, list[int]]] = []
    for center, geometry in centers:
        bonded = sorted(neighbours.get(center, []))
        if _templates(geometry, len(bonded)) is None:
            continue
        eligible.append((center, geometry, bonded))
        support = [center, *bonded]
        if geometry == "tetrahedral" and len(bonded) in (3, 4) and alone[support].all():
            vertices[center] = token[[*bonded, center] if len(bonded) == 3 else bonded]

    blocks_of: dict[int, list[int]] = {}
    for is_center, center, bonded, rotated in [(True, *frame) for frame in _center_frames(coord, eligible)] + [
        (False, *frame) for frame in _double_bond_frames(coord, neighbours, double_bonds)
    ]:
        for block in range(BLOCKS):
            if np.any(vectors[bonded, block * 3 : block * 3 + 3]):
                continue
            origin = (center, center) if is_center else (int(bonded[0]), int(bonded[1]))
            if alone[[*origin, *bonded]].all():
                frames[center, block, : 2 + len(bonded)] = token[[*origin, *bonded]]
                owners[bonded, block] = token[center] * BLOCKS + block
            vectors[bonded, block * 3 : block * 3 + 3] = rotated
            for atom in bonded:
                blocks_of.setdefault(int(atom), []).append(block)
            break

    # An atom whose blocks are not all written repeats the ones that are, in turn.
    packed = vectors.reshape(n, BLOCKS, 3)
    for atom, written in blocks_of.items():
        empty = [block for block in range(BLOCKS) if block not in written]
        for position, block in enumerate(empty):
            source = sorted(written)[position % len(written)]
            packed[atom, block] = packed[atom, source]
            owners[atom, block] = owners[atom, source]
    return {
        "chirality": vectors,
        "chiral_frame_atoms": frames,
        "chiral_slot_owner": owners,
        "tetrahedral_vertices": vertices,
    }


def _center_frames(coord: np.ndarray, centers: list[tuple[int, str, list[int]]]):
    """Yield ``(centre, neighbours, ideal coordinates)`` for every stereogenic centre."""
    for center, geometry, bonded in centers:
        yield center, bonded, _idealized(coord[bonded] - coord[center], geometry)


def _double_bond_frames(coord: np.ndarray, neighbours: dict[int, list[int]], double_bonds: list[tuple[int, int]]):
    """Yield ``(left end, the atoms of the frame, ideal coordinates)`` for every stereogenic double bond."""
    for pair in double_bonds:
        left, right = sorted(pair)
        left_neighbours = sorted(atom for atom in neighbours.get(left, []) if atom != right)
        right_neighbours = sorted(atom for atom in neighbours.get(right, []) if atom != left)
        if not (1 <= len(left_neighbours) <= 2 and 1 <= len(right_neighbours) <= 2):
            continue
        indices = [left, right, *left_neighbours, *right_neighbours]
        if not np.isfinite(coord[indices]).all():
            continue
        side = _side_of_double_bond(coord[[left, right, left_neighbours[0], right_neighbours[0]]])
        if side is None:
            continue
        template = _double_bond_template(side, len(left_neighbours), len(right_neighbours))
        centered = coord[indices] - (coord[left] + coord[right]) / 2
        from scipy.spatial.transform import Rotation

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Optimal rotation is not uniquely or poorly defined")
            rotation, _ = Rotation.align_vectors(centered, template)
        yield left, indices, rotation.apply(template).astype(np.float32)


__all__ = ["BLOCKS", "WIDTH", "Component", "Stereochemistry", "features", "stereochemistry"]
