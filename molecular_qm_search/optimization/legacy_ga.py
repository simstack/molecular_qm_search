"""Legacy ga-select engine ported from the simstack-crest generation.

Behavioral analogue of ``conformer_generator.ga_conformers.DiversityGA``
(engine v0.5.0) implemented on the new molecule types
(``molecular_qm_models.Molecule`` / ``InternalCoordinatesList``). The algorithm
is ported faithfully (chromosome = per-dihedral angle in degrees; pure-LJ or
force-field single-point breeding score; 20% elite; ``min+0.1|min|`` accept
window; reproduction to ``2*pop_size`` with the old operator odds; MaxMin
diverse half; archive prune every ``n_prune`` with full force-field relaxation).
The returned archive conformers carry force-field energies in both score modes,
exactly like the old node.

See ``mastertask_port_updated_legacy_node.md`` (decisions D2-D5) and
``subtask_legacy_port_03_engine.md``.
"""
from __future__ import annotations

import concurrent.futures
import copy
import math
import random
from typing import List, Optional, Sequence, Tuple

import numpy as np

try:
    from rdkit import Chem
except ImportError:  # pragma: no cover - environment without rdkit
    Chem = None

from molecular_qm_models import InternalCoordinatesList, Molecule
from molecular_qm_models.internal_coordinates import InternalCoordinateBondType
from molecular_qm_util import get_rotatable_bonds

from molecular_qm_search.optimization.models.ga_models import DoubleBondTreatment

__all__ = [
    "calculate_lj_energy",
    "LegacyDiversityGA",
    "generate_ga_select_legacy",
    "prune_conformers_legacy",
    "_angle_from_xyz",
    "_molecule_xyz_matrix",
    "_element_sigma_sq",
]


def _require_rdkit():
    if Chem is None:
        raise RuntimeError("rdkit is required for the legacy ga-select engine")


def calculate_lj_energy(coords: np.ndarray, sigma_sq: np.ndarray, epsilon: float = 0.1) -> float:
    """Pure Lennard-Jones clash energy on a coordinate matrix (verbatim port).

    Mirrors ``conformer_generator.ga_conformers.calculate_lj_energy``.
    """
    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    dist_sq = np.sum(diff**2, axis=-1)
    np.fill_diagonal(dist_sq, 1.0)
    sigma_sq_over_dist_sq = sigma_sq / dist_sq
    term6 = sigma_sq_over_dist_sq**3
    term12 = term6**2
    energy_matrix = 4.0 * epsilon * (term12 - term6)
    total_energy = np.triu(energy_matrix, k=1).sum()
    return float(total_energy)


def _angle_from_xyz(atom1, atom2, atom3, atom4) -> float:
    """Signed dihedral angle in degrees from four atom positions (old convention)."""
    p0 = np.array([atom1.x, atom1.y, atom1.z])
    p1 = np.array([atom2.x, atom2.y, atom2.z])
    p2 = np.array([atom3.x, atom3.y, atom3.z])
    p3 = np.array([atom4.x, atom4.y, atom4.z])
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = np.dot(v, w)
    y = np.dot(np.cross(b1, v), w)
    return float(math.degrees(math.atan2(y, x)))


def _molecule_xyz_matrix(molecule: Molecule) -> np.ndarray:
    return np.array([[a.x, a.y, a.z] for a in molecule.atoms], dtype=float)


def _element_sigma_sq(molecule: Molecule) -> np.ndarray:
    """Squared LJ sigma matrix from atomic VDW radii (engine ``DiversityGA.setup``)."""
    _require_rdkit()
    table = Chem.GetPeriodicTable()
    radii = np.array([table.GetRvdw(table.GetAtomicNumber(a.element)) for a in molecule.atoms])
    sigma = (radii[:, np.newaxis] + radii[np.newaxis, :]) * 0.5
    return sigma**2

class LegacyDiversityGA:
    """ga-select engine port (DiversityGA) operating on ``Molecule`` instances."""

    def __init__(
        self,
        initial_molecule: Molecule,
        num_confs: int = 50,
        pop_size: int = 100,
        generations: int = 50,
        mutation_rate: float = 0.2,
        crossover_rate: float = 0.5,
        dihedral_interval: float = 30.0,
        seed: int = 42,
        forcefield: str = "mmff",
        max_iters: int = 500,
        threads: int = 4,
        score_method: str = "lj",
        n_prune: int = 10,
        prune_rms_thresh: float = 0.1,
        db_treatment: str = "180+step",
    ):
        if score_method not in ("lj", "ff"):
            raise ValueError(
                f"score_method must be 'lj' (legacy Lennard-Jones) or 'ff' "
                f"(full force-field single-point); got {score_method!r}"
            )
        if db_treatment not in ("ignore", "180+step", "treat-as-single"):
            raise ValueError(f"Unknown double-bond treatment: {db_treatment!r}")
        if not isinstance(initial_molecule, Molecule) or not initial_molecule.atoms:
            raise ValueError("LegacyDiversityGA requires an initial_molecule with atoms")
        _require_rdkit()
        self.initial_molecule = copy.deepcopy(initial_molecule)
        self.num_confs = int(num_confs)
        self.pop_size = int(pop_size)
        self.generations = int(generations)
        self.mutation_rate = float(mutation_rate)
        self.crossover_rate = float(crossover_rate)
        self.dihedral_interval = float(dihedral_interval)
        self.seed = int(seed)
        self.forcefield = forcefield
        self.max_iters = int(max_iters)
        self.threads = int(threads)
        self.score_method = score_method
        self.n_prune = int(n_prune)
        self.prune_rms_thresh = float(prune_rms_thresh)
        self.db_treatment = db_treatment

        self.random = random.Random(seed)
        self.mol: Optional[Molecule] = None
        self.coordinates: Optional[InternalCoordinatesList] = None
        self.sigma_sq: Optional[np.ndarray] = None
        self.best_stored: List[Molecule] = []
        self.best_energy_seen = float("inf")
        self.success_stats = {
            "mutation": [0, 0],
            "crossover": [0, 0],
            "copy": [0, 0],
            "initial": [0, 0],
            "ga-select": [0, 0],
        }
        self.rmsd_history: List[dict] = []

    @property
    def num_dihedrals(self) -> int:
        return 0 if self.coordinates is None else len(self.coordinates.elements)

    # ------------------------------------------------------------------ setup
    def setup(self):
        """Relax the template and build the rotatable-dihedral coordinate set."""
        from molecular_qm_util import evaluate_molecules_rdkit

        optimized = evaluate_molecules_rdkit(
            [copy.deepcopy(self.initial_molecule)],
            forcefield=self.forcefield,
            optimize=True,
            max_iters=self.max_iters,
            threads=self.threads,
        )
        self.mol = optimized[0]

        self.coordinates = get_rotatable_bonds(
            self.mol, match_double_bonds=True, min_value=-180.0, max_value=180.0
        )
        if self.db_treatment == "ignore":
            self.coordinates.elements = [
                c for c in self.coordinates.elements
                if c.bond_type != InternalCoordinateBondType.DOUBLE
            ]
        elif self.db_treatment == "treat-as-single":
            for coord in self.coordinates.elements:
                coord.bond_type = InternalCoordinateBondType.SINGLE
        for coord in self.coordinates.elements:
            coord.compute(self.mol)
        self.sigma_sq = _element_sigma_sq(self.mol)


    # ----------------------------------------------- chromosome <-> geometry
    def _chromosome_from_molecule(self, molecule: Molecule) -> List[float]:
        """Read the current dihedral angles (degrees, [0, 360)).

        Uses the same convention as the coordinate type's own ``compute`` so
        that chromosome -> geometry -> chromosome round trips faithfully.
        """
        angles = []
        coords = copy.deepcopy(self.coordinates)
        for coord in coords.elements:
            coord.compute(molecule)
            angles.append(float(coord.real_values[0]) % 360.0)
        return angles

    def _molecule_from_chromosome(
        self, chromosome: Sequence[float], template: Optional[Molecule] = None
    ) -> Molecule:
        """Build a geometry from a degree chromosome on the new coordinate types.

        Angles are wrapped into each coordinate's valid range; the geometry is
        realized by the new-repo ``PopulationGenerator`` machinery so that the
        built structure is exactly what the new engine would produce.
        """
        from molecular_qm_search.optimization.ga_population import PopulationGenerator

        base = copy.deepcopy(template if template is not None else self.mol)
        target = copy.deepcopy(self.coordinates)
        for coord, angle in zip(target.elements, chromosome):
            low = float(coord.min_values[0])
            high = float(coord.max_values[0])
            span = high - low
            if span <= 0:
                raise ValueError("Coordinate bounds must have positive width")
            wrapped = (float(angle) - low) % span + low
            coord.value = (wrapped - low) / span
            coord.real_values = [wrapped]
        generator = PopulationGenerator(
            base,
            coordinates=target,
            seed=self.seed,
            mutation_rate=self.mutation_rate,
            dihedral_interval=self.dihedral_interval,
            db_treatment=self.db_treatment,
        )
        return generator.molecule_from_coordinates(target)

    def _initial_chromosomes(self):
        """Engine BaseGA initial population: input dihedrals + uniform(-180,180)."""
        initial = self._chromosome_from_molecule(self.mol)
        population = [(copy.deepcopy(initial), "initial")]
        for _ in range(self.pop_size - 1):
            dev = [self.random.uniform(-180, 180) for _ in initial]
            new = []
            for a, d, coord in zip(initial, dev, self.coordinates.elements):
                if self.db_treatment == "ignore" and coord.bond_type == InternalCoordinateBondType.DOUBLE:
                    new.append(a)
                else:
                    new.append((a + d) % 360.0)
            population.append((new, "initial"))
        return population


    # ------------------------------------------------------------ evaluation
    def evaluate_population(self, population: List[List[float]]):
        """Return parallel (energy, chromosome) for every individual."""
        if self.num_dihedrals == 0:
            raise ValueError("LegacyDiversityGA requires at least one rotatable dihedral")

        if self.score_method == "lj":
            results = []
            for ind in population:
                coords = _molecule_xyz_matrix(self._molecule_from_chromosome(ind))
                results.append((calculate_lj_energy(coords, self.sigma_sq), ind))
            return results

        # full force-field single-point score, threaded (engine --score ff path)
        from molecular_qm_util import evaluate_molecules_rdkit

        molecules = [self._molecule_from_chromosome(ind) for ind in population]
        scored = evaluate_molecules_rdkit(
            molecules, forcefield=self.forcefield, threads=max(1, self.threads)
        )
        results = []
        for molecule, ind in zip(scored, population):
            energy = float(molecule.properties["energy"])
            if energy < self.best_energy_seen:
                self.best_energy_seen = energy
            results.append((energy, ind))
        return results

    # ----------------------------------------------------- reproduction
    def reproduce(self, best_individuals: List[Tuple[List[float], str]], target_size: int):
        """Port of engine ``BaseGA.reproduce`` (old per-child operator odds)."""
        new_pop = copy.deepcopy(best_individuals)
        n_dihedrals = self.num_dihedrals
        parent_vectors = [ind for ind, _ in best_individuals]
        while len(new_pop) < target_size:
            if self.random.random() < self.crossover_rate and len(best_individuals) >= 2:
                p1, p2 = self.random.sample(parent_vectors, 2)
                point = self.random.randint(0, n_dihedrals - 1)
                child = list(p1[:point]) + list(p2[point:])
                new_pop.append((child, "crossover"))
            elif self.random.random() < self.mutation_rate:
                p = copy.deepcopy(self.random.choice(parent_vectors))
                idx = self.random.randint(0, n_dihedrals - 1)
                coord = self.coordinates.elements[idx]
                step = self.random.uniform(-self.dihedral_interval, self.dihedral_interval)
                if coord.bond_type == InternalCoordinateBondType.DOUBLE:
                    p[idx] = (180.0 + step) % 360.0
                else:
                    p[idx] = (p[idx] + step) % 360.0
                new_pop.append((p, "mutation"))
            else:
                p = self.random.choice(parent_vectors)
                new_pop.append((copy.deepcopy(p), "copy"))
        return new_pop

    def _pairwise_distance_matrix(self, population: List[List[float]]) -> np.ndarray:
        data = np.deg2rad(np.asarray(population, dtype=float))
        diffs = data[:, np.newaxis, :] - data[np.newaxis, :, :]
        diffs = (diffs + np.pi) % (2 * np.pi) - np.pi
        return np.sqrt(np.mean(np.square(np.rad2deg(diffs)), axis=-1))

    def _maxmin_select(self, doubled_population: List[List[float]]) -> List[List[float]]:
        """Greedy MaxMin selection of the diverse half (engine steps 3-5)."""
        n = len(doubled_population)
        target_size = int(n * 0.5)
        if target_size < 1:
            return [copy.deepcopy(doubled_population[0])]
        dist = self._pairwise_distance_matrix(doubled_population)
        selected_indices = [0]
        remaining_indices = list(range(1, n))
        while len(selected_indices) < target_size:
            min_dists = np.min(
                dist[np.asarray(remaining_indices)][:, np.asarray(selected_indices)], axis=1
            )
            best_idx_in_remaining = int(np.argmax(min_dists))
            selected_indices.append(remaining_indices.pop(best_idx_in_remaining))
        return [copy.deepcopy(doubled_population[i]) for i in selected_indices]


    # ------------------------------------------------------------ selection
    def selection(self, scored_pop, gen: int):
        """Port of engine ``DiversityGA.selection`` (window + MaxMin half)."""
        if not scored_pop:
            raise RuntimeError("LegacyDiversityGA.selection received an empty population")

        scored_pop.sort(key=lambda x: x[0])
        elite_size = min(len(scored_pop), max(1, int(self.pop_size * 0.2)))
        for i in range(elite_size):
            origin = scored_pop[i][2]
            self.success_stats[origin][0] += 1
        for _, _, origin in scored_pop:
            self.success_stats[origin][1] += 1

        min_energy = min(scored_pop, key=lambda x: x[0])[0]
        threshold = min_energy + 0.1 * abs(min_energy)
        accepted = [ind for energy, ind, _origin in scored_pop if energy <= threshold]
        if not accepted:
            accepted = [min(scored_pop, key=lambda x: x[0])[1]]

        doubled_population = self.reproduce([(ind, "ga-select") for ind in accepted], 2 * self.pop_size)
        doubled_population = [ind for ind, _origin in doubled_population]

        before = self._pairwise_distance_matrix(doubled_population)
        selected = self._maxmin_select(doubled_population)
        after = self._pairwise_distance_matrix(selected)
        self.rmsd_history.append({
            "gen": gen,
            "high_before": float(np.max(before)) if len(before) else 0.0,
            "low_before": float(np.min(before)) if len(before) else 0.0,
            "high_after": float(np.max(after)) if len(after) else 0.0,
            "low_after": float(np.min(after)) if len(after) else 0.0,
        })
        label = "LJ" if self.score_method == "lj" else "FF"
        print(
            f"\rGen {gen:3d} | RMSD before "
            f"[low={(np.min(before) if len(before) else 0):8.4f}, "
            f"high={(np.max(before) if len(before) else 0):8.4f}] | after "
            f"[low={(np.min(after) if len(after) else 0):8.4f}, "
            f"high={(np.max(after) if len(after) else 0):8.4f}] | "
            f"Min {label} = {min_energy:10.4f}, Acc = {len(accepted):3d}",
            end="", flush=True,
        )
        return [(ind, "ga-select") for ind in selected]

    # ------------------------------------------------------- archive/pruning
    def post_generation_hook(self, population: List[List[float]], gen: int):
        """Full FF relaxation + archive merge/prune every ``n_prune`` generations."""
        if gen <= 0 or gen % self.n_prune != 0:
            return
        from molecular_qm_util import evaluate_molecules_rdkit

        candidates = [self._molecule_from_chromosome(ind) for ind in population]
        optimized = evaluate_molecules_rdkit(
            candidates,
            forcefield=self.forcefield,
            optimize=True,
            max_iters=self.max_iters,
            threads=self.threads,
        )
        temp_ranked = []
        for molecule in optimized:
            energy = float(molecule.properties["energy"])
            if energy < self.best_energy_seen:
                self.best_energy_seen = energy
            temp_ranked.append(molecule)

        combined = list(self.best_stored) + temp_ranked
        combined.sort(key=lambda m: float(m.properties["energy"]))
        self.best_stored = prune_conformers_legacy(
            combined, self.prune_rms_thresh, self.coordinates
        )[: self.num_confs]

    # ------------------------------------------------------------ run/finalize
    def run(self):
        self.setup()
        if self.num_dihedrals == 0:
            raise ValueError(
                "Legacy ga-select requires a template with at least one rotatable dihedral"
            )
        print(
            f"\n--- GA Parameters ---\nPopulation:     {self.pop_size}\n"
            f"Generations:    {self.generations}\n"
            f"Mutation Rate:  {self.mutation_rate}\n"
            f"Crossover Rate: {self.crossover_rate}\n"
            f"Dihedral Step:  {self.dihedral_interval}\n"
            f"Forcefield:     {self.forcefield} (Max Iters: {self.max_iters})\n"
            f"Threads:        {self.threads}\n"
            f"Seed:           {self.seed}\n"
            f"Prune Every:    {self.n_prune}\n"
            f"Prune RMS:      {self.prune_rms_thresh}\n"
            f"Score Function: {self.score_method} "
            f"({'legacy Lennard-Jones' if self.score_method == 'lj' else 'full force-field single-point'})\n"
            f"Rotatable Bonds: {self.num_dihedrals}\n---------------------"
        )

        population = self._initial_chromosomes()
        for gen in range(self.generations + 1):
            pop_coords = [ind for ind, _origin in population]
            scored_pop = self.evaluate_population(pop_coords)
            scored_with_labels = [
                (scored_pop[i][0], scored_pop[i][1], population[i][1])
                for i in range(len(population))
            ]
            population = self.selection(scored_with_labels, gen)
            self.post_generation_hook([ind for ind, _origin in population], gen)
        print()
        return self.finalize([ind for ind, _origin in population])

    def finalize(self, population: List[List[float]]):
        """Engine ``DiversityGA.finalize``: ensure a final archive prune exists."""
        if self.generations % self.n_prune != 0:
            self.post_generation_hook(population, self.generations - 1)
        print("\n--- GA Success Rates (Elite Survival) ---")
        for origin, counts in self.success_stats.items():
            rate = (counts[0] / counts[1] * 100) if counts[1] > 0 else 0
            print(f"{origin:<15}: {rate:6.2f}% ({counts[0]}/{counts[1]})")
        return list(self.best_stored)


def prune_conformers_legacy(
    ranked: List[Molecule],
    rms_thresh: float,
    coordinates: InternalCoordinatesList,
) -> List[Molecule]:
    """Greedy energy-ordered dihedral-RMSD prune (engine ``prune_conformers``).

    Conformers are kept in energy order when their circular dihedral RMSD to
    every already-kept conformer is at least the threshold. Thresholds below
    2.0 (angstrom-scale legacy default 0.1) are rescaled by 150 to degrees,
    exactly like the old engine.
    """
    if not ranked or rms_thresh <= 0:
        return ranked
    sorted_molecules = sorted(ranked, key=lambda m: float(m.properties["energy"]))
    effective_thresh = rms_thresh * 150.0 if rms_thresh < 2.0 else rms_thresh

    if not coordinates.elements:
        return sorted_molecules

    def angle_vector(molecule: Molecule):
        coords = copy.deepcopy(coordinates)
        values = []
        for coord in coords.elements:
            coord.compute(molecule)
            values.append(float(coord.real_values[0]) % 360.0)
        return np.array(values)

    angle_vectors = [angle_vector(m) for m in sorted_molecules]
    kept: List[int] = []
    for i in range(len(sorted_molecules)):
        is_unique = True
        for j in kept:
            diffs = np.abs(angle_vectors[i] - angle_vectors[j]) % 360.0
            diffs = np.where(diffs > 180, 360 - diffs, diffs)
            if float(np.sqrt(np.mean(np.square(diffs)))) < effective_thresh:
                is_unique = False
                break
        if is_unique:
            kept.append(i)
    return [sorted_molecules[i] for i in kept]


def _attach_legacy_properties(molecules: Sequence[Molecule], energy_method: str = "ff") -> List[Molecule]:
    """Set ``energy``/``energy_method``/``rank``/``conf_id``/``diastereomer``."""
    result: List[Molecule] = []
    for rank, molecule in enumerate(molecules, start=1):
        molecule.properties["energy"] = float(molecule.properties["energy"])
        molecule.properties["energy_method"] = energy_method
        molecule.properties["energy_unit"] = "kcal/mol"
        molecule.properties["rank"] = int(rank)
        molecule.properties["conf_id"] = 0
        molecule.properties.setdefault("diastereomer", "")
        result.append(molecule)
    return result


def _apply_stereo_filter(ga: LegacyDiversityGA, ranked: Sequence[Molecule], validate_stereo: bool, keep_rs):
    """Post-process *ranked* with the stereochemistry filter (engine wrapper)."""
    if not (validate_stereo or keep_rs):
        return list(ranked)
    from molecular_qm_search.optimization.legacy_stereochemistry import filter_molecules_by_stereo

    return filter_molecules_by_stereo(list(ranked), ga.mol, expected=keep_rs)


def generate_ga_select_legacy(
    initial_molecule: Molecule,
    *,
    num_confs: int = 50,
    pop_size: int = 100,
    generations: int = 50,
    mutation_rate: float = 0.2,
    crossover_rate: float = 0.5,
    dihedral_interval: float = 30.0,
    seed: int = 42,
    forcefield: str = "mmff",
    max_iters: int = 500,
    threads: int = 4,
    score_method: str = "lj",
    n_prune: int = 10,
    prune_rms: float = 0.1,
    db_treatment: str = "180+step",
    validate_stereo: bool = False,
    keep_rs=None,
) -> List[Molecule]:
    """Run the ported ga-select engine and return energy-ranked Molecule list."""
    ga = LegacyDiversityGA(
        initial_molecule=initial_molecule,
        num_confs=num_confs,
        pop_size=pop_size,
        generations=generations,
        mutation_rate=mutation_rate,
        crossover_rate=crossover_rate,
        dihedral_interval=dihedral_interval,
        seed=seed,
        forcefield=forcefield,
        max_iters=max_iters,
        threads=threads,
        score_method=score_method,
        n_prune=n_prune,
        prune_rms_thresh=prune_rms,
        db_treatment=db_treatment,
    )
    ranked = ga.run()
    ranked = _apply_stereo_filter(ga, ranked, validate_stereo, keep_rs)
    ranked.sort(key=lambda m: float(m.properties["energy"]))
    return _attach_legacy_properties(ranked)

