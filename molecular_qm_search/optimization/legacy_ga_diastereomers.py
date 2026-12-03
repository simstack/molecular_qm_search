"""Diastereomer-aware orchestration for the legacy ga-select port.

Same enumeration workflow as the old engine's
``conformer_generator.ga_diastereomers.generate_all_diastereomers``:

1. Template = the (relaxed) input Molecule.
2. Detect all R/S stereocenters from the 3D coordinates. None -> single GA run.
3. Enumerate ``2**N`` R/S permutations, build each variant's 3D geometry by
   swapping two substituent fragments, dedupe identical stereoisomers by
   canonical isomeric SMILES (meso-safe), and filter enantiomer pairs.
4. Optional ``keep_rs`` restriction.
5. Run the unchanged ``generate_ga_select_legacy`` once per remaining
   diastereomer **in-process** (the ported engine produces no per-run output
   files, so no per-run working directories are needed).

The returned conformer lists carry the ``diastereomer`` property (e.g. ``RS``).
"""
from __future__ import annotations

import copy
import itertools
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from rdkit import Chem

from molecular_qm_models import Molecule
from molecular_qm_util import molecule_to_rdkit, rdkit_to_molecule

from molecular_qm_search.optimization.legacy_ga import generate_ga_select_legacy
from molecular_qm_search.optimization.legacy_stereochemistry import (
    detect_SR,
    filter_enantiomer_duplicates,
    switch_configuration_at_center,
)

__all__ = [
    "DiastereomerLegacyResult",
    "generate_all_diastereomers_legacy",
    "write_diastereomer_sdf_legacy",
]


class DiastereomerLegacyResult:
    """One diastereomer GA run: R/S assignment, centers and conformers."""

    def __init__(self, rs_assignment: Sequence[str], atom_indices: Sequence[int],
                 conformers: Sequence[Molecule]):
        self.rs_assignment = tuple(rs_assignment)
        self.atom_indices = tuple(atom_indices)
        self.conformers = list(conformers)


def _rs_string(rs: Sequence[str]) -> str:
    return "".join(rs)


def _canonical_stereo_smiles(mol: Chem.Mol) -> str:
    Chem.AssignStereochemistryFrom3D(mol)
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def _actual_rs_in_order(mol: Chem.Mol, center_indices: Sequence[int]) -> Tuple[str, ...]:
    cmap = {idx: label for idx, label in detect_SR(mol)}
    labels = []
    for idx in center_indices:
        label = cmap.get(idx)
        if label not in ("R", "S"):
            raise RuntimeError(
                f"Stereocenter at atom {idx} became unassigned ({label!r}) while "
                "building a diastereomer variant."
            )
        labels.append(label)
    return tuple(labels)


def _build_variant(
    base_mol: Chem.Mol,
    centers: Sequence[Tuple[int, str]],
    target_rs: Sequence[str],
) -> Chem.Mol:
    """Return a copy of *base_mol* switched to the target R/S assignment."""
    center_indices = [idx for idx, _ in centers]
    variant = Chem.Mol(base_mol)
    current = _actual_rs_in_order(variant, center_indices)
    for idx_pos, target in enumerate(target_rs):
        if current[idx_pos] != target:
            variant = switch_configuration_at_center(variant, center_indices[idx_pos])
            current = _actual_rs_in_order(variant, center_indices)
    return variant

def generate_all_diastereomers_legacy(
    initial_molecule: Molecule,
    out_root: str = "ga_diastereomers",
    max_centers: int = 8,
    **ga_kwargs,
) -> List[DiastereomerLegacyResult]:
    """Run the ported ga-select GA once per diastereomer of the input structure.

    ``ga_kwargs`` are forwarded verbatim to ``generate_ga_select_legacy``.
    ``validate_stereo`` / ``keep_rs`` are handled here (``keep_rs`` restricts
    which diastereomers run). Returns one result per run diastereomer in
    deterministic order; achiral inputs produce a single result with an empty
    ``rs_assignment``.
    """
    keep_rs = ga_kwargs.pop("keep_rs", None)
    validate_stereo = bool(ga_kwargs.pop("validate_stereo", False))

    # Template = the force-field-relaxed input (old ga_class.setup behavior).
    from molecular_qm_util import evaluate_molecules_rdkit

    relaxed = evaluate_molecules_rdkit(
        [copy.deepcopy(initial_molecule)],
        forcefield=str(ga_kwargs.get("forcefield", "mmff")),
        optimize=True,
        max_iters=int(ga_kwargs.get("max_iters", 500)),
    )
    base_mol = molecule_to_rdkit(relaxed[0])
    all_centers = detect_SR(base_mol)
    centers = [(idx, label) for idx, label in all_centers if label in ("R", "S")]
    n_centers = len(centers)
    print(f"[generate_all_diastereomers_legacy] stereocenters: {centers}")

    target_rs = None
    if keep_rs is not None:
        target_rs = tuple(keep_rs)
        if len(target_rs) != n_centers:
            raise ValueError(
                f"--keep-rs {keep_rs!r} must provide exactly one R/S label per "
                f"stereocenter (detected {n_centers} centers)."
            )

    run_kwargs = dict(ga_kwargs)
    if validate_stereo:
        run_kwargs["validate_stereo"] = True

    if n_centers == 0:
        if target_rs is not None:
            raise ValueError(
                f"--keep-rs {keep_rs!r} was requested but the molecule has no "
                "detectable R/S stereocenter."
            )
        print("[generate_all_diastereomers_legacy] no stereocenters detected -> "
              "single GA run (unchanged behavior).")
        ranked = generate_ga_select_legacy(initial_molecule, **run_kwargs)
        for molecule in ranked:
            molecule.properties["diastereomer"] = ""
        return [DiastereomerLegacyResult(rs_assignment=(), atom_indices=(), conformers=ranked)]

    if n_centers > max_centers:
        raise ValueError(
            f"{n_centers} stereocenters detected (max_centers={max_centers}): "
            f"2**{n_centers} = {2 ** n_centers} diastereomer GA runs would be "
            "required. Increase max_centers explicitly if you really want this."
        )
    if n_centers >= 6:
        print(
            f"[generate_all_diastereomers_legacy] WARNING: {n_centers} stereocenters "
            f"-> up to {2 ** n_centers} separate GA runs; consider a smaller "
            "molecule or raising max_centers."
        )

    permutations = list(itertools.product("RS", repeat=n_centers))
    variants: List[Tuple[Tuple[str, ...], Chem.Mol]] = []
    seen_smiles = set()
    for perm in permutations:
        variant = _build_variant(base_mol, centers, perm)
        canonical = _canonical_stereo_smiles(variant)
        actual = _actual_rs_in_order(variant, [idx for idx, _ in centers])
        if actual != tuple(perm):
            raise RuntimeError(
                f"Diastereomer build failed: requested {tuple(perm)} but the "
                f"3D structure carries {actual}."
            )
        if canonical in seen_smiles:
            print(
                f"[generate_all_diastereomers_legacy] dropping {_rs_string(perm)}: "
                "identical stereoisomer (e.g. meso) already present."
            )
            continue
        seen_smiles.add(canonical)
        variants.append((perm, variant))

    configs = [perm for perm, _ in variants]
    kept_set = set(filter_enantiomer_duplicates(configs))
    final_variants = [(perm, v) for perm, v in variants if perm in kept_set]
    print(
        f"[generate_all_diastereomers_legacy] after enantiomer filtering: "
        f"{len(final_variants)} diastereomer run(s): "
        f"{[_rs_string(p) for p, _ in final_variants]}"
    )

    if target_rs is not None:
        selected = [(perm, v) for perm, v in final_variants if perm == target_rs]
        if not selected:
            print(
                f"[generate_all_diastereomers_legacy] WARNING: --keep-rs "
                f"{_rs_string(target_rs)} matches no diastereomer of this molecule "
                "-> no conformers written."
            )
        final_variants = selected

    # 7) Run the unchanged GA once per diastereomer (in-process).
    results: List[DiastereomerLegacyResult] = []
    for i, (perm, variant) in enumerate(final_variants):
        label = _rs_string(perm)
        workdir = Path(out_root) / f"diastereomer_{i:02d}_{label}"
        print(f"[generate_all_diastereomers_legacy] running ga-select for {label}")
        ranked = generate_ga_select_legacy(
            rdkit_to_molecule(variant), **run_kwargs
        )
        for molecule in ranked:
            molecule.properties["diastereomer"] = label
        results.append(
            DiastereomerLegacyResult(
                rs_assignment=tuple(perm),
                atom_indices=tuple(idx for idx, _ in centers),
                conformers=ranked,
            )
        )
        workdir.mkdir(parents=True, exist_ok=True)

    print(
        f"[generate_all_diastereomers_legacy] finished: {len(results)} diastereomer "
        f"run(s)"
    )
    return results

def write_diastereomer_sdf_legacy(
    results: Sequence[DiastereomerLegacyResult],
    out_path: Path,
    top_n: Optional[int] = 20,
) -> None:
    """Write all diastereomer conformers into one labeled SDF (old layout).

    Every entry gets the title ``'<RS> conf<NN> E=<energy> kcal/mol'`` and the
    properties ``DIASTEREOMER``, ``RANK``, ``CONF_ID``, ``ENERGY_KCAL_MOL``.
    """
    from rdkit import Chem as _Chem

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = _Chem.SDWriter(str(out))
    try:
        for diast in results:
            for i, molecule in enumerate(diast.conformers):
                if top_n is not None and i >= top_n:
                    break
                label = _rs_string(diast.rs_assignment)
                rank = i + 1
                rdkit_mol = _Chem.Mol(molecule_to_rdkit(molecule))
                energy = float(molecule.properties["energy"])
                rdkit_mol.SetProp("_Name", f"{label} conf{rank:02d} E={energy:.4f} kcal/mol")
                rdkit_mol.SetProp("DIASTEREOMER", label)
                rdkit_mol.SetProp("RANK", str(rank))
                rdkit_mol.SetProp("CONF_ID", "0")
                rdkit_mol.SetProp("ENERGY_KCAL_MOL", f"{energy:.8f}")
                writer.write(rdkit_mol, confId=0)
    finally:
        writer.close()

