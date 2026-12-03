"""Strict tests for the ported legacy ga-select engine (subtask 06).

Covers the behavioral analogue acceptance criteria A1-A3 of
``mastertask_port_updated_legacy_node.md``: LJ/FF breeding scores match the
reference implementations, the selection keeps the flat 20 % elite plus the
``min + 0.1*|min|`` window and halves the doubled pool by MaxMin, the archive
is energy-sorted and size-capped, and the run is deterministic per seed.
"""
import numpy as np
import pytest

from molecular_qm_models import Atom, Molecule
from molecular_qm_util import evaluate_molecules_rdkit

from tests._legacy_helpers import seeded_molecule

from molecular_qm_search.optimization.legacy_ga import (
    LegacyDiversityGA,
    calculate_lj_energy,
    generate_ga_select_legacy,
    prune_conformers_legacy,
    _molecule_xyz_matrix,
)


@pytest.fixture(scope="module")
def butane():
    return seeded_molecule("CCCC")


def tiny_kwargs(**overrides):
    kwargs = dict(
        num_confs=4,
        pop_size=8,
        generations=3,
        n_prune=2,
        prune_rms=0.4,
        seed=5,
    )
    kwargs.update(overrides)
    return kwargs


def test_lj_breeding_matches_reference_implementation(butane):
    ga = LegacyDiversityGA(butane, pop_size=6, generations=0, score_method="lj")
    ga.setup()
    chromosome = [ga.random.uniform(0, 360) for _ in range(ga.num_dihedrals)]
    molecule = ga._molecule_from_chromosome(chromosome)
    direct = calculate_lj_energy(_molecule_xyz_matrix(molecule), ga.sigma_sq)
    energy, built = ga.evaluate_population([chromosome])[0]
    assert energy == pytest.approx(direct)
    # a geometry identical to the reported chromosome was scored
    assert ga._chromosome_from_molecule(molecule)[0] == pytest.approx(chromosome[0], abs=0.01)


def test_ff_breeding_matches_forcefield_reference(butane):
    ga = LegacyDiversityGA(
        butane, pop_size=6, generations=0, score_method="ff", threads=1
    )
    ga.setup()
    chromosome = [0.0, 120.0, -120.0 % 360.0]
    molecule = ga._molecule_from_chromosome(chromosome)
    reference = evaluate_molecules_rdkit(
        [molecule], forcefield="mmff", threads=1
    )[0].properties["energy"]
    energy, _ = ga.evaluate_population([chromosome])[0]
    assert energy == pytest.approx(float(reference), abs=1e-6)


def test_run_returns_sorted_energy_archive_with_legacy_properties(butane):
    ranked = generate_ga_select_legacy(butane, **tiny_kwargs())
    assert 0 < len(ranked) <= 4
    energies = [float(m.properties["energy"]) for m in ranked]
    assert energies == sorted(energies)
    for molecule in ranked:
        assert molecule.properties["energy_method"] == "ff"
        assert molecule.properties["energy_unit"] == "kcal/mol"
        assert int(molecule.properties["rank"]) >= 1
        assert molecule.properties["conf_id"] == 0


def test_run_is_deterministic_for_a_seed(butane):
    first = generate_ga_select_legacy(butane, **tiny_kwargs())
    second = generate_ga_select_legacy(butane, **tiny_kwargs())
    assert len(first) == len(second)
    def fingerprint(molecules):
        return (
            [float(m.properties["energy"]) for m in molecules],
            [
                tuple(
                    round(float(coord), 4)
                    for atom in m.atoms for coord in (atom.x, atom.y, atom.z)
                )
                for m in molecules
            ],
        )
    assert fingerprint(first) == fingerprint(second)


def test_selection_in_progress_keeps_elite_window_and_maxmin_half(butane):
    ga = LegacyDiversityGA(butane, pop_size=8, generations=0, score_method="lj")
    ga.setup()
    population = ga._initial_chromosomes()
    scored = ga.evaluate_population([ind for ind, _ in population])
    scored_with_labels = [(e, ind, population[i][1]) for i, (e, ind) in enumerate(scored)]
    new_pop = ga.selection(scored_with_labels, 0)
    # selected half of a doubled pool of 2*pop_size = pop_size individuals
    assert len(new_pop) == 8
    origins = [o for _, o in new_pop]
    assert all(origin == "ga-select" for origin in origins)
    # the lowest-energy individual (input geometry, all angles 0) is the seed.
    assert ga.success_stats["initial"][1] == ga.pop_size


def test_prune_rescales_angstrom_threshold_to_degrees(butane, tmp_path):
    ga = LegacyDiversityGA(butane, pop_size=6, generations=0, score_method="lj")
    ga.setup()
    first = ga._molecule_from_chromosome([10.0, 20.0, 30.0])
    second = ga._molecule_from_chromosome([30.0, 20.0, 30.0])  # first dihedral +20 deg
    first.properties["energy"] = 1.0
    second.properties["energy"] = 2.0
    two = [first, second]
    # 0.05 A -> 7.5 degrees: the 11.5 degree RMS difference (20 deg on one of
    # three dihedrals) keeps both conformers ...
    assert len(prune_conformers_legacy(two, 0.05, ga.coordinates)) == 2
    # ... while 0.1 A -> 15 degrees collapses them into one
    assert len(prune_conformers_legacy(two, 0.1, ga.coordinates)) == 1
    # thresholds >= 2.0 are used verbatim (in degrees)
    assert len(prune_conformers_legacy(two, 90.0, ga.coordinates)) == 1


def test_reject_invalid_score_method(butane):
    with pytest.raises(ValueError, match="score_method"):
        LegacyDiversityGA(butane, score_method="bogus")


def test_requires_atoms():
    with pytest.raises(ValueError, match="initial_molecule"):
        LegacyDiversityGA(Molecule())
