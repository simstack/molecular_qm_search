"""ORCA-independent energy + RMSD clustering of conformer molecules.

Behavioral analogue of the old simstack-crest engine's
``cluster_and_write_for_smiles`` (``many_orca_jobs_from_smiles.py``): given a
set of conformers annotated with an energy, cluster them deterministically so
that members of one cluster lie within ``energy_delta_ev`` of their cluster
leader **and** within ``rmsd_delta_angstrom`` (Kabsch-aligned RMSD of the
atom-ordered coordinates).

No ORCA / quantum-chemistry dependency: only ``molecular_qm_models``
(``Molecule`` / ``MoleculeList`` / ``align_molecules``), ``molecular_qm_util``
and rdkit are used, so the helper can live in ``molecular_qm_search`` while
keeping the package independent of ``molecular_qm_orca`` (decision D1a of the
``conformer-optimization-testing`` mastertask ``mastertask_orca_integration.md``).

Semantics
---------

- Deterministic order: conformers are sorted by ascending energy (stable, ties
  by original index); every cluster is created by its lowest-energy (first)
  member, which acts as the cluster leader.
- A new conformer joins the *first* cluster whose leader is within the energy
  window **and** whose aligned RMSD to the leader is within the RMSD window;
  otherwise it opens a new cluster.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence

from molecular_qm_models import Molecule, MoleculeList
from molecular_qm_models.align_molecules import align_molecules

# 1 eV in kcal/mol (energies are stored in kcal/mol throughout the legacy GA).
EV_TO_KCAL_MOL = 23.0605419453


def _energy(molecule: Molecule, energy_key: str) -> float:
    try:
        return float(molecule.properties[energy_key])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"conformer misses a numeric '{energy_key}' property for clustering"
        ) from exc

def _aligned_rmsd(first: Molecule, second: Molecule) -> float:
    """Kabsch-aligned RMSD (Angstrom) between two atom-ordered Molecule objects."""
    _, _, rmsd = align_molecules(first, second)
    return float(rmsd)


def cluster_conformers_by_energy_and_rmsd(
    conformers: Sequence[Molecule],
    *,
    energy_key: str = "energy",
    energy_delta_ev: float = 0.02,
    energy_in_kcal_per_mol: bool = True,
    rmsd_delta_angstrom: float = 0.5,
) -> List[List[Molecule]]:
    """Greedily cluster conformers by energy window + aligned RMSD window.

    Args:
        conformers: Iterable of ``Molecule`` objects that each carry a numeric
            ``properties[energy_key]`` (unit chosen by the caller).
        energy_key: Name of the energy property on every molecule.
        energy_delta_ev: Maximum |energy difference| inside a cluster,
            expressed in eV. When ``energy_in_kcal_per_mol`` is set (default),
            the threshold is converted to kcal/mol before comparison.
        energy_in_kcal_per_mol: Whether ``properties[energy_key]`` is in
            kcal/mol (convert the eV threshold via ``EV_TO_KCAL_MOL``).
        rmsd_delta_angstrom: Maximum Kabsch-aligned RMSD inside a cluster.

    Returns:
        List of clusters (each a list of molecules in ascending energy order);
        the outer order follows the first member's energy, so the result is
        deterministic for a fixed input order and energy set.

    Raises:
        ValueError: if a conformer misses a numeric ``energy_key`` property.
    """
    if not conformers:
        return []

    window = float(energy_delta_ev)
    if energy_in_kcal_per_mol:
        window *= EV_TO_KCAL_MOL

    ordered = sorted(
        enumerate(conformers),
        key=lambda item: (_energy(item[1], energy_key), item[0]),
    )
    sorted_molecules = [molecule for _, molecule in ordered]

    clusters: List[List[Molecule]] = []
    for molecule in sorted_molecules:
        energy = _energy(molecule, energy_key)
        target: List[Molecule] | None = None
        for cluster in clusters:
            leader = cluster[0]
            leader_energy = _energy(leader, energy_key)
            if abs(leader_energy - energy) <= window and (
                _aligned_rmsd(leader, molecule) <= rmsd_delta_angstrom
            ):
                target = cluster
                break
        if target is None:
            clusters.append([molecule])
        else:
            target.append(molecule)

    return clusters



def select_representatives(clusters: Sequence[Sequence[Molecule]]) -> MoleculeList:
    """Return the lowest-energy member of every cluster as a ``MoleculeList``.

    Members are cluster leaders (clusters are energy-sorted), so the returned
    list is already ordered by ascending energy.
    """
    result = MoleculeList()
    for cluster in clusters:
        if cluster:
            result.add_molecule(cluster[0])
    return result


def write_cluster_sdfs(
    clusters: Sequence[Sequence[Molecule]],
    *,
    out_dir: str = "clusters",
    energy_key: str = "energy",
) -> List[str]:
    """Write one multi-conformer SDF per cluster into ``out_dir``.

    Every written molecule carries the legacy property layout
    (``_Name`` label ``conf## E=<energy>``, ``CLUSTER``, ``RANK``) via rdkit's
    ``SDWriter``. Returns the list of written paths (``cluster_001.sdf``, ...).
    """
    from rdkit import Chem as _Chem
    from molecular_qm_util import molecule_to_rdkit

    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    paths: List[str] = []
    for cluster_index, cluster in enumerate(clusters, start=1):
        path = root / f"cluster_{cluster_index:03d}.sdf"
        writer = _Chem.SDWriter(str(path))
        try:
            for rank, molecule in enumerate(cluster, start=1):
                rdkit_mol = _Chem.Mol(molecule_to_rdkit(molecule))
                energy = _energy(molecule, energy_key)
                rdkit_mol.SetProp("_Name", f"conf{rank:02d} E={energy:.6f}")
                rdkit_mol.SetProp("CLUSTER", str(cluster_index))
                rdkit_mol.SetProp("RANK", str(rank))
                writer.write(rdkit_mol, confId=0)
        finally:
            writer.close()
        paths.append(str(path))
    return paths
