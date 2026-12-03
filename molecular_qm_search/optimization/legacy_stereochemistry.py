"""Stereochemistry helpers for the legacy ga-select port.

This module vendors the simstack-crest ``conformer_generator.stereochemistry``
logic **verbatim** (same functions, same behavior) but wrapped at the
Molecule boundary: everything below ``detect_SR``/``switch_configuration_at_center``
operates on RDKit molecules built from ``molecular_qm_models.Molecule`` via
``molecular_qm_util.molecule_to_rdkit``; the ``*_molecule`` functions convert
back so the GA core and the node only ever see the new molecule type (decision
D5 of ``mastertask_port_updated_legacy_node.md``).
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

from molecular_qm_models import Molecule
from molecular_qm_util import molecule_to_rdkit, rdkit_to_molecule

__all__ = [
    "detect_SR",
    "detect_SR_molecule",
    "rs_assignment_for_centers",
    "rs_assignment_for_molecule",
    "rs_values",
    "switch_configuration_at_center",
    "switch_configuration_molecule",
    "classify_pair",
    "is_enantiomer",
    "filter_enantiomer_duplicates",
    "filter_molecules_by_stereo",
]


def _get_3d_mol(mol: Chem.Mol) -> Chem.Mol:
    """Copy of *mol* with a single 3D conformer (never modifies input)."""
    working = Chem.Mol(mol)
    if working.GetNumConformers() == 0:
        raise ValueError("Molecule has no 3D conformer.")
    for i in range(working.GetNumConformers() - 1, 0, -1):
        working.RemoveConformer(i)
    return working


def detect_SR(mol: Chem.Mol) -> List[Tuple[int, str]]:
    """Detect all tetrahedral R/S stereocenters of a 3D RDKit structure.

    ``'R'``/``'S'`` from the 3D coordinates; ``'?'`` for potential but
    unassignable centers (logged). Verbatim port of the old engine function.
    """
    working = _get_3d_mol(mol)
    Chem.AssignStereochemistryFrom3D(working, replaceExistingTags=True)
    centers = Chem.FindMolChiralCenters(working, includeUnassigned=True)
    result: List[Tuple[int, str]] = []
    for atom_idx, label in centers:
        if label not in ("R", "S", "?"):
            label = "?"
        if label == "?":
            print(
                f"[detect_SR] warning: atom {atom_idx} is a potential stereocenter "
                f"({_get_atom_label(working, atom_idx)}) but could not be assigned an "
                f"R/S configuration from the 3D coordinates."
            )
        result.append((atom_idx, label))
    return result


def detect_SR_molecule(molecule: Molecule) -> List[Tuple[int, str]]:
    """``detect_SR`` at the Molecule boundary (atom indices preserved)."""
    return detect_SR(molecule_to_rdkit(molecule))


def rs_assignment_for_centers(
    mol: Chem.Mol,
    center_indices: Sequence[int],
) -> Tuple[str, ...]:
    """Re-detect the ordered R/S labels of *center_indices* from ``mol``'s 3D."""
    cmap = {idx: label for idx, label in detect_SR(mol)}
    return tuple(cmap.get(idx, "?") for idx in center_indices)


def rs_assignment_for_molecule(
    molecule: Molecule,
    center_indices: Sequence[int],
) -> Tuple[str, ...]:
    """``rs_assignment_for_centers`` at the Molecule boundary."""
    return rs_assignment_for_centers(molecule_to_rdkit(molecule), center_indices)


def rs_values(centers: Sequence[Tuple[int, str]]) -> Tuple[str, ...]:
    """Ordered R/S values of ``detect_SR`` output (unassigned kept as ``'?'``)."""
    return tuple(label for _idx, label in centers)


def _get_atom_label(mol: Chem.Mol, atom_idx: int) -> str:
    atom = mol.GetAtomWithIdx(atom_idx)
    symbol = atom.GetSymbol()
    h_count = atom.GetTotalNumHs()
    return f"{symbol}H{h_count}" if h_count else symbol

# ------------------------------------------------------------------------
# switch_configuration_at_center (verbatim port of the old engine function)
# ------------------------------------------------------------------------

def _attached_fragment(mol: Chem.Mol, center_idx: int, start_idx: int) -> set:
    seen = {center_idx, start_idx}
    stack = [start_idx]
    fragment = {start_idx}
    while stack:
        cur = stack.pop()
        for nbr in mol.GetAtomWithIdx(cur).GetNeighbors():
            idx = nbr.GetIdx()
            if idx not in seen:
                seen.add(idx)
                fragment.add(idx)
                stack.append(idx)
    return fragment


def _rotation_mapping(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-9 or n2 < 1e-9:
        raise ValueError("Degenerate geometry: zero-length bond vector at stereocenter.")
    u1 = v1 / n1
    u2 = v2 / n2
    dot = float(np.clip(np.dot(u1, u2), -1.0, 1.0))
    cross = np.cross(u1, u2)
    norm_cross = float(np.linalg.norm(cross))

    if norm_cross > 1e-8:
        axis = cross / norm_cross
        angle = np.arctan2(norm_cross, dot)
    else:
        if dot > 0.99:
            raise ValueError("Degenerate geometry: two substituent directions coincide.")
        basis = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(u1, basis)) > 0.9:
            basis = np.array([0.0, 1.0, 0.0])
        axis = np.cross(u1, basis)
        axis /= np.linalg.norm(axis)
        angle = np.pi

    kx, ky, kz = axis
    k_mat = np.array(
        [
            [0.0, -kz, ky],
            [kz, 0.0, -kx],
            [-ky, kx, 0.0],
        ]
    )
    identity = np.eye(3)
    rotation = (
        identity
        + np.sin(angle) * k_mat
        + (1.0 - np.cos(angle)) * (k_mat @ k_mat)
    )
    return rotation


def _swap_two_substituents(mol: Chem.Mol, center_idx: int, nb_a: int, nb_b: int) -> None:
    conf = mol.GetConformer()
    center_pos = np.array(conf.GetAtomPosition(center_idx), dtype=float)
    pos_a = np.array(conf.GetAtomPosition(nb_a), dtype=float)
    pos_b = np.array(conf.GetAtomPosition(nb_b), dtype=float)

    rotation = _rotation_mapping(pos_a - center_pos, pos_b - center_pos)
    inv_rotation = rotation.T

    frag_a = _attached_fragment(mol, center_idx, nb_a)
    frag_b = _attached_fragment(mol, center_idx, nb_b)
    if frag_a & frag_b:
        raise ValueError(
            f"Substituent fragments of atoms {nb_a} and {nb_b} overlap; "
            "cannot perform the geometric exchange."
        )

    for idx in frag_a:
        if idx == center_idx:
            continue
        old = np.array(conf.GetAtomPosition(idx), dtype=float)
        new_pos = center_pos + rotation @ (old - center_pos)
        conf.SetAtomPosition(idx, Point3D(*(new_pos.tolist())))

    for idx in frag_b:
        if idx == center_idx:
            continue
        old = np.array(conf.GetAtomPosition(idx), dtype=float)
        new_pos = center_pos + inv_rotation @ (old - center_pos)
        conf.SetAtomPosition(idx, Point3D(*(new_pos.tolist())))



def switch_configuration_at_center(
    mol: Chem.Mol,
    index_of_stereocenter: int,
    optimize: bool = False,
    forcefield: str = "mmff",
    max_iters: int = 500,
) -> Chem.Mol:
    """Invert the R/S configuration at one stereocenter (verbatim port)."""
    working = _get_3d_mol(mol)

    centers = detect_SR(working)
    center_map = {idx: label for idx, label in centers}
    if index_of_stereocenter not in center_map:
        raise ValueError(
            f"Atom {index_of_stereocenter} is not a detected stereocenter. "
            "Run detect_SR() first."
        )
    original_label = center_map[index_of_stereocenter]
    if original_label not in ("R", "S"):
        raise ValueError(
            f"Atom {index_of_stereocenter} has unassigned stereochemistry "
            f"('{original_label}'); cannot switch it reliably."
        )
    target_label = "S" if original_label == "R" else "R"

    if working.GetAtomWithIdx(index_of_stereocenter).GetTotalNumHs() > 0:
        working = Chem.AddHs(working, addCoords=True)  # keeps coords + indices

    center_atom = working.GetAtomWithIdx(index_of_stereocenter)
    neighbors = [nbr.GetIdx() for nbr in center_atom.GetNeighbors()]
    if len(neighbors) < 3:
        raise RuntimeError(
            f"Atom {index_of_stereocenter} has only {len(neighbors)} neighbors; "
            "not a tetrahedral center."
        )

    fragments = {
        nb: _attached_fragment(working, index_of_stereocenter, nb) for nb in neighbors
    }
    candidate_pairs = []
    for i, nb_a in enumerate(neighbors):
        for nb_b in neighbors[i + 1:]:
            if fragments[nb_a] & fragments[nb_b]:
                continue
            candidate_pairs.append(
                (len(fragments[nb_a]) + len(fragments[nb_b]), nb_a, nb_b)
            )
    candidate_pairs.sort(key=lambda item: item[0])
    if not candidate_pairs:
        raise RuntimeError(
            f"No two disjoint substituent fragments found at atom "
            f"{index_of_stereocenter}; cannot exchange fragments geometrically."
        )

    swapped = None
    errors = []
    for _size, nb_a, nb_b in candidate_pairs:
        trial = Chem.Mol(working)
        try:
            _swap_two_substituents(trial, index_of_stereocenter, nb_a, nb_b)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        trial_centers = {idx: label for idx, label in detect_SR(trial)}
        if trial_centers.get(index_of_stereocenter) == target_label:
            swapped = trial
            break
        errors.append(
            f"swap of {nb_a} <-> {nb_b} did not produce the target configuration "
            f"(got {trial_centers.get(index_of_stereocenter)!r})."
        )
    if swapped is None:
        raise RuntimeError(
            "switch_configuration_at_center: could not invert the configuration at "
            f"atom {index_of_stereocenter} after trying all disjoint fragment pairs. "
            + " | ".join(errors)
        )

    if optimize:
        if forcefield == "mmff":
            AllChem.MMFFOptimizeMolecule(swapped, mmffVariant="MMFF94", maxIters=max_iters)
        else:
            AllChem.UFFOptimizeMolecule(swapped, maxIters=max_iters)
        after = {idx: label for idx, label in detect_SR(swapped)}
        if after.get(index_of_stereocenter) != target_label:
            raise RuntimeError(
                "switch_configuration_at_center: forcefield cleanup re-inverted the "
                f"configuration at atom {index_of_stereocenter} "
                f"(got {after.get(index_of_stereocenter)!r}, expected {target_label!r})."
            )
    return swapped


def switch_configuration_molecule(
    molecule: Molecule,
    index_of_stereocenter: int,
) -> Molecule:
    """``switch_configuration_at_center`` at the Molecule boundary."""
    return rdkit_to_molecule(
        switch_configuration_at_center(
            molecule_to_rdkit(molecule), index_of_stereocenter
        )
    )

# ---------------------------------------------------------------------------
# relationship matrix (identical / enantiomer / diastereomer) -- verbatim port
# ---------------------------------------------------------------------------

REL_IDENTICAL = "identical"
REL_ENANTIOMER = "enantiomer"
REL_DIASTEREOMER = "diastereomer"


def _validate_rs_config(config: Sequence[str]) -> None:
    if not isinstance(config, (tuple, list)):
        raise TypeError(
            f"Expected an R/S configuration as a sequence, got {type(config).__name__!r}."
        )
    for item in config:
        if item not in ("R", "S"):
            raise ValueError(
                f"Invalid R/S label {item!r}; only 'R' and 'S' are allowed."
            )


def _invert_rs(label: str) -> str:
    return "S" if label == "R" else "R"


def classify_pair(rs_a: Sequence[str], rs_b: Sequence[str]) -> str:
    _validate_rs_config(rs_a)
    _validate_rs_config(rs_b)
    if len(rs_a) != len(rs_b):
        raise ValueError(
            f"Configurations have different numbers of stereocenters: "
            f"{len(rs_a)} vs {len(rs_b)}."
        )
    n = len(rs_a)
    if n == 0:
        return REL_IDENTICAL
    inverted = sum(1 for a, b in zip(rs_a, rs_b) if _invert_rs(a) == b)
    if inverted == 0:
        return REL_IDENTICAL
    if inverted == n:
        return REL_ENANTIOMER
    return REL_DIASTEREOMER


def is_enantiomer(list_of_RS_values: Sequence[Sequence[str]]) -> List[List[str]]:
    configs = [tuple(c) for c in list_of_RS_values]
    n_configs = len(configs)
    for config in configs:
        _validate_rs_config(config)
    if n_configs > 1:
        lengths = {len(c) for c in configs}
        if len(lengths) > 1:
            raise ValueError(
                f"Configurations must all describe the same number of "
                f"stereocenters, got {sorted(lengths)}."
            )
    matrix = []
    for i in range(n_configs):
        row = []
        for j in range(i + 1, n_configs):
            row.append(classify_pair(configs[i], configs[j]))
        matrix.append(row)
    return matrix


def filter_enantiomer_duplicates(
    list_of_RS_values: Sequence[Sequence[str]],
) -> List[Tuple[str, ...]]:
    configs = [tuple(c) for c in list_of_RS_values]
    matrix = is_enantiomer(configs)
    skipped = set()
    kept: List[Tuple[str, ...]] = []
    for i, _ in enumerate(configs):
        if i in skipped:
            continue
        kept.append(configs[i])
        for k, rel in enumerate(matrix[i]):
            j = i + 1 + k
            if rel in (REL_ENANTIOMER, REL_IDENTICAL):
                skipped.add(j)
    return kept


# ---------------------------------------------------------------------------
# Molecule-list stereo filter (old filter_ranked_conformers_by_stereo analogue)
# ---------------------------------------------------------------------------

def filter_molecules_by_stereo(
    ranked: Sequence[Molecule],
    template_molecule: Molecule,
    expected: Optional[Sequence[str]] = None,
) -> List[Molecule]:
    """Drop conformers whose re-detected R/S assignment does not match *expected*.

    Every molecule in ``ranked`` is validated individually against its own 3D
    coordinates (RDKit-domain re-detection). The center list is fixed by the
    **template** molecule. ``expected=None`` keeps the template's own
    assignment (the result must not have jumped). Achiral templates pass all.
    """
    template_centers = detect_SR(molecule_to_rdkit(template_molecule))
    center_indices = sorted(idx for idx, label in template_centers if label in ("R", "S"))
    if not center_indices:
        return list(ranked)

    if expected is None:
        expected_tpl = tuple(
            label for _idx, label in template_centers if label in ("R", "S")
        )
    else:
        expected_tpl = tuple(expected)

    if len(expected_tpl) != len(center_indices):
        raise ValueError(
            f"expected R/S assignment {expected_tpl!r} has {len(expected_tpl)} labels "
            f"but the structure has {len(center_indices)} stereocenters "
            f"{center_indices}."
        )

    kept: List[Molecule] = []
    for molecule in ranked:
        actual = rs_assignment_for_molecule(molecule, center_indices)
        if "?" in actual or actual != expected_tpl:
            print(
                f"[filter_molecules_by_stereo] rejecting conformer "
                f"rank={molecule.properties.get('rank', '?')}: actual R/S "
                f"{''.join(actual)} != expected {''.join(expected_tpl)}"
            )
            continue
        kept.append(molecule)

    print(
        f"[filter_molecules_by_stereo] kept {len(kept)}/{len(list(ranked))} "
        f"conformers (expected {''.join(expected_tpl)})."
    )
    return kept

