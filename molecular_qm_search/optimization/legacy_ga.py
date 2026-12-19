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

import copy
import logging
import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

try:
    from rdkit import Chem
except ImportError:  # pragma: no cover - environment without rdkit
    Chem = None

from molecular_qm_models import InternalCoordinatesList, Molecule, MoleculeList
from molecular_qm_models.internal_coordinates import InternalCoordinateBondType
from molecular_qm_search.optimization.ga_method import BaseGA, _to_molecule_list
from molecular_qm_search.optimization.lib.ga_evaluation import RDKitEvaluator

__all__ = [
    "calculate_lj_energy",
    "LegacySelectGA",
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

class LegacySelectGA(BaseGA):
    """Legacy ga-select policy using the shared BaseGA preparation and lifecycle."""

    def __init__(
        self,
        initial_molecule: Molecule,
        node_runner=None,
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
        evaluator=None,
        coordinates: Optional[InternalCoordinatesList] = None,
        artifact_loop=None,
    ):
        if score_method not in ("lj", "ff"):
            raise ValueError(
                f"score_method must be 'lj' (legacy Lennard-Jones) or 'ff' "
                f"(full force-field single-point); got {score_method!r}"
            )
        if db_treatment not in ("ignore", "180+step", "treat-as-single"):
            raise ValueError(f"Unknown double-bond treatment: {db_treatment!r}")
        if not isinstance(initial_molecule, Molecule) or not initial_molecule.atoms:
            raise ValueError("LegacySelectGA requires an initial_molecule with atoms")
        if score_method == "lj":
            _require_rdkit()
        self.forcefield = forcefield
        self.threads = int(threads)
        self.score_method = score_method
        self.n_prune = int(n_prune)
        if self.n_prune < 1:
            raise ValueError("n_prune must be positive")
        self.crossover_rate = float(crossover_rate)
        if not 0 <= self.crossover_rate <= 1:
            raise ValueError("crossover_rate must lie in [0, 1]")
        legacy_evaluator = evaluator or RDKitEvaluator(
            forcefield=forcefield, threads=max(1, self.threads),
        )
        super().__init__(
            initial_mol=initial_molecule,
            node_runner=node_runner or logging.getLogger("legacy-ga"),
            num_confs=num_confs,
            pop_size=pop_size,
            generations=generations,
            mutation_rate=mutation_rate,
            dihedral_interval=dihedral_interval,
            prune_rms_thresh=prune_rms_thresh,
            seed=seed,
            max_iters=max_iters,
            parallel_children=max(1, self.threads),
            evaluator=legacy_evaluator,
            coordinates=coordinates,
            artifact_loop=artifact_loop,
            db_treatment=db_treatment,
            match_double_bonds=True,
            rotatable_bond_min=-180.0,
            rotatable_bond_max=180.0,
        )
        self.initial_molecule = self.initial_mol
        self.mol: Optional[Molecule] = None
        self.coordinates: Optional[InternalCoordinatesList] = None
        self.sigma_sq: Optional[np.ndarray] = None
        self.random = None
        self.success_stats = {name: [0, 0] for name in (
            "mutation", "crossover", "copy", "initial", "ga-select",
        )}
        self.rmsd_history: List[dict] = []
        self.archive_generations: List[int] = []
        self._last_archive_generation: Optional[int] = None

    @property
    def num_dihedrals(self) -> int:
        return 0 if self.coordinates is None else len(self.coordinates.elements)

    # ------------------------------------------------------------------ setup
    def setup(self):
        super().setup()
        self.mol = self.initial_mol
        self.coordinates = self.template_coords
        self.random = self.population_generator.random
        self.sigma_sq = (
            _element_sigma_sq(self.initial_mol) if self.score_method == "lj" else None
        )

    def _replace_search_geometry(self, molecule: Molecule) -> None:
        super()._replace_search_geometry(molecule)
        self.initial_molecule = molecule
        self.mol = molecule
        self.coordinates = self.template_coords
        if self.score_method == "lj":
            self.sigma_sq = _element_sigma_sq(molecule)

    def evaluate_rigid_population(self) -> List[Molecule]:
        return [self.initial_mol]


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
        generator = self.population_generator
        if [atom.element for atom in base.atoms] != [atom.element for atom in generator.molecule.atoms]:
            raise ValueError("Chromosome template does not match the GA atom sequence")
        return generator.molecule_from_coordinates(target)

    def _coordinates_from_chromosome(self, chromosome: Sequence[float]) -> InternalCoordinatesList:
        return self.coordinates_from_molecule(self._molecule_from_chromosome(chromosome))

    # ------------------------------------------------------------ evaluation
    def evaluate_population(self, population):
        """Evaluate coordinate individuals with the selected legacy breeding score."""
        molecules = [self.molecule_from_coordinates(ind) for ind in population]
        if self.score_method == "lj":
            if self.sigma_sq is None:
                raise ValueError("Lennard-Jones radii are not initialized")
            energies = [
                calculate_lj_energy(_molecule_xyz_matrix(molecule), self.sigma_sq)
                for molecule in molecules
            ]
            self.evaluated_molecules = molecules
        else:
            self.evaluated_molecules = self.evaluate_molecules(molecules)
            energies = [float(molecule.properties["energy"]) for molecule in self.evaluated_molecules]
        for energy in energies:
            if not np.isfinite(energy):
                raise ValueError(f"Legacy score is not finite: {energy}")
            self.best_energy_seen = min(self.best_energy_seen, float(energy))
        return [(float(energy), coords) for energy, coords in zip(energies, population)]

    def _create_initial_population(self):
        if self._history:
            raise ValueError("GA history was already started")
        initial = self._chromosome_from_molecule(self.initial_mol)
        generated = []
        for index in range(self.pop_size):
            if index == 0:
                coords = self.coordinates_from_molecule(self.initial_mol)
            else:
                deviations = [self.random.uniform(-180.0, 180.0) for _ in initial]
                chromosome = []
                for angle, deviation, coord in zip(initial, deviations, self.coordinates.elements):
                    if self.db_treatment == "ignore" and coord.bond_type == InternalCoordinateBondType.DOUBLE:
                        chromosome.append(angle)
                    else:
                        chromosome.append((angle + deviation) % 360.0)
                coords = self._coordinates_from_chromosome(chromosome)
            history_index = len(self._history)
            self._history.append({"op": "I", "index": history_index})
            generated.append((coords, "initial", None, history_index))
        return generated

    # ----------------------------------------------------- reproduction
    def reproduce(self, best_individuals, target_size: int):
        """Port of engine ``BaseGA.reproduce`` (old per-child operator odds)."""
        new_pop = copy.deepcopy(best_individuals)
        n_dihedrals = self.num_dihedrals
        has_history = bool(best_individuals and len(best_individuals[0]) == 3)
        parent_vectors = [ind[0] for ind in best_individuals]

        def append_child(chromosome, origin, operation, parents, details=None):
            if has_history:
                history_index = len(self._history)
                record = {"op": operation}
                if operation == "M":
                    record.update({
                        "ancestor": parents[0],
                        "dihedral": details[0],
                        "angle": details[1],
                    })
                elif operation == "X":
                    record.update({"a1": parents[0], "a2": parents[1], "cut": details})
                else:
                    record["ancestor"] = parents[0]
                self._history.append(record)
                new_pop.append((chromosome, origin, history_index))
            else:
                new_pop.append((chromosome, origin))

        while len(new_pop) < target_size:
            if self.random.random() < self.crossover_rate and len(best_individuals) >= 2:
                first, second = self.random.sample(best_individuals, 2)
                p1, p2 = first[0], second[0]
                point = self.random.randint(0, n_dihedrals - 1)
                child = list(p1[:point]) + list(p2[point:])
                parents = (first[2], second[2]) if has_history else (None, None)
                append_child(child, "crossover", "X", parents, point)
            elif self.random.random() < self.mutation_rate:
                parent = self.random.choice(best_individuals)
                p = copy.deepcopy(parent[0])
                idx = self.random.randint(0, n_dihedrals - 1)
                coord = self.coordinates.elements[idx]
                step = self.random.uniform(-self.dihedral_interval, self.dihedral_interval)
                if coord.bond_type == InternalCoordinateBondType.DOUBLE:
                    p[idx] = (180.0 + step) % 360.0
                else:
                    p[idx] = (p[idx] + step) % 360.0
                angle = p[idx]
                parent_index = parent[2] if has_history else None
                append_child(p, "mutation", "M", (parent_index,), (idx, angle))
            else:
                parent = self.random.choice(best_individuals)
                p = copy.deepcopy(parent[0])
                parent_index = parent[2] if has_history else None
                append_child(p, "copy", "C", (parent_index,))
        return new_pop

    def _pairwise_distance_matrix(self, population: List[List[float]]) -> np.ndarray:
        data = np.deg2rad(np.asarray(population, dtype=float))
        diffs = data[:, np.newaxis, :] - data[np.newaxis, :, :]
        diffs = (diffs + np.pi) % (2 * np.pi) - np.pi
        return np.sqrt(np.mean(np.square(np.rad2deg(diffs)), axis=-1))

    def _maxmin_select(self, doubled_population: List[List[float]]) -> List[List[float]]:
        """Greedy MaxMin selection of the diverse half (engine steps 3-5)."""
        return [
            copy.deepcopy(doubled_population[index])
            for index in self._maxmin_indices(doubled_population)
        ]

    def _maxmin_indices(self, doubled_population: List[List[float]]) -> List[int]:
        n = len(doubled_population)
        target_size = int(n * 0.5)
        if target_size < 1:
            return [0]
        dist = self._pairwise_distance_matrix(doubled_population)
        selected_indices = [0]
        remaining_indices = list(range(1, n))
        while len(selected_indices) < target_size:
            min_dists = np.min(
                dist[np.asarray(remaining_indices)][:, np.asarray(selected_indices)], axis=1
            )
            best_idx_in_remaining = int(np.argmax(min_dists))
            selected_indices.append(remaining_indices.pop(best_idx_in_remaining))
        return selected_indices


    # ------------------------------------------------------------ selection
    def selection(self, scored_pop, gen: int):
        """Apply the legacy energy window, operator odds, and MaxMin selection."""
        if not scored_pop:
            raise RuntimeError("LegacySelectGA.selection received an empty population")
        scored_pop = sorted(scored_pop, key=lambda item: float(item[0]))
        elite_size = min(len(scored_pop), max(1, int(self.pop_size * 0.2)))
        for index, (_, _coords, origin, _history_index) in enumerate(scored_pop):
            self._count_origin(origin, elite=index < elite_size)

        min_energy = float(scored_pop[0][0])
        threshold = min_energy + 0.1 * abs(min_energy)
        accepted = [
            (self._chromosome_from_molecule(self.molecule_from_coordinates(coords)), history_index)
            for energy, coords, _origin, history_index in scored_pop
            if float(energy) <= threshold
        ]
        if not accepted:
            energy, coords, _origin, history_index = scored_pop[0]
            accepted = [(
                self._chromosome_from_molecule(self.molecule_from_coordinates(coords)),
                history_index,
            )]

        parents = [(chromosome, "ga-select", history_index) for chromosome, history_index in accepted]
        doubled = self.reproduce(parents, 2 * self.pop_size)
        chromosomes = [item[0] for item in doubled]
        coordinates = [self._coordinates_from_chromosome(chromosome) for chromosome in chromosomes]
        outcomes = self.evaluate_population(coordinates)
        if len(outcomes) != len(doubled):
            raise ValueError(
                f"Evaluator returned {len(outcomes)} energies for {len(doubled)} legacy offspring"
            )
        scored_candidates = [
            (energy, coords, item[1], item[2])
            for (energy, coords), item in zip(outcomes, doubled)
        ]
        before = self._pairwise_distance_matrix(chromosomes)
        selected_indices = self._maxmin_indices(chromosomes)
        selected_chromosomes = [chromosomes[index] for index in selected_indices]
        after = self._pairwise_distance_matrix(selected_chromosomes)
        self.rmsd_history.append({
            "gen": gen,
            "high_before": float(np.max(before)) if len(before) else 0.0,
            "low_before": float(np.min(before)) if len(before) else 0.0,
            "high_after": float(np.max(after)) if len(after) else 0.0,
            "low_after": float(np.min(after)) if len(after) else 0.0,
        })
        self._report(
            f"Legacy generation {gen}: best breeding score {min_energy:.6g}; "
            f"{len(accepted)} accepted within the legacy energy window; "
            f"MaxMin selected {len(selected_indices)} of {len(doubled)} candidates."
        )
        return [
            (coords, origin, energy, history_index)
            for energy, coords, origin, history_index in (
                scored_candidates[index] for index in selected_indices
            )
        ]

    # ------------------------------------------------------- archive/pruning
    def post_generation_hook(self, population, gen: int, force_prune: bool = False):
        """Relax selected geometries and merge them into the legacy archive."""
        if not force_prune and (gen <= 0 and self._last_archive_generation is not None):
            return
        if not force_prune and gen > 0 and gen % self.n_prune != 0:
            return
        candidates = [self.molecule_from_coordinates(coords) for coords in population]
        optimized = self.evaluate_molecules(candidates, optimize=True, max_iters=self.max_iters)
        temp_ranked = [
            molecule for molecule in optimized if not self._force_field_discarded(molecule)
        ]
        for molecule in temp_ranked:
            molecule.properties["energy_method"] = "ff"
            molecule.properties["energy_unit"] = "kcal/mol"
            self.best_energy_seen = min(
                self.best_energy_seen, float(molecule.properties["energy"]),
            )
        combined = list(self.best_stored) + temp_ranked
        combined.sort(key=lambda m: float(m.properties["energy"]))
        if not combined:
            raise ValueError("Legacy force-field relaxation produced no archive conformers")
        self.best_stored = _to_molecule_list(prune_conformers_legacy(
            combined, self.prune_rms_thresh, self.coordinates
        )[: self.num_confs])
        self._last_archive_generation = gen
        self.archive_generations.append(gen)
        self._report(
            f"Legacy conformer archive updated at generation {gen}: "
            f"{len(self.best_stored)} unique optimized conformers."
        )

    # ------------------------------------------------------------ run/finalize
    @property
    def energy_provenance(self) -> str:
        return "optimized_geometry"

    @property
    def seed_population_description(self) -> str:
        return (
            "Legacy seed population randomized around the minimized input geometry. "
            "Mutation, crossover, and copy retain the legacy operator odds."
        )

    def run(self) -> MoleculeList:
        return super().run()

    def finalize(self, population) -> MoleculeList:
        """Ensure the final generation reaches the archive, even off cadence."""
        if self._last_archive_generation != self.generations:
            self.post_generation_hook(
                [coords for coords, _, _, _ in population],
                self.generations,
                force_prune=True,
            )
        if not self.best_stored:
            raise ValueError("Legacy conformer archive is empty")
        molecules = sorted(
            list(self.best_stored), key=lambda molecule: float(molecule.properties["energy"]),
        )[: self.num_confs]
        for molecule in molecules:
            molecule.properties["energy_method"] = "ff"
            molecule.properties["energy_unit"] = "kcal/mol"
        return _to_molecule_list(molecules)


LegacyDiversityGA = LegacySelectGA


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


def _apply_stereo_filter(ga: LegacySelectGA, ranked: Sequence[Molecule], validate_stereo: bool, keep_rs):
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
    evaluator=None,
    coordinates: Optional[InternalCoordinatesList] = None,
    node_runner=None,
    artifact_loop=None,
) -> List[Molecule]:
    """Run the ported ga-select engine and return energy-ranked Molecule list."""
    ga = LegacySelectGA(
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
        evaluator=evaluator,
        coordinates=coordinates,
        node_runner=node_runner,
        artifact_loop=artifact_loop,
    )
    ranked = ga.run()
    ranked = _apply_stereo_filter(ga, ranked, validate_stereo, keep_rs)
    ranked.sort(key=lambda m: float(m.properties["energy"]))
    return _attach_legacy_properties(ranked)

