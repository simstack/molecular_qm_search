"""Strict tests for the ported stereochemistry helpers (subtask 06).

Acceptance A4/A5 of ``mastertask_port_updated_legacy_node.md``: Molecule-level
R/S detection, R<->S switching at one center, the enantiomer/identical
relationship logic, and the conformer stereo filter used by
``validate_stereo`` / ``keep_rs``.
"""
import pytest

from molecular_qm_models import Molecule
from tests._legacy_helpers import seeded_molecule

from molecular_qm_search.optimization.legacy_stereochemistry import (
    classify_pair,
    detect_SR_molecule,
    filter_enantiomer_duplicates,
    filter_molecules_by_stereo,
    rs_assignment_for_molecule,
    switch_configuration_molecule,
)


@pytest.fixture(scope="module")
def chiral():
    return seeded_molecule("C[C@H](O)CC", seed=2)


@pytest.fixture(scope="module")
def diole():
    return seeded_molecule("C[C@H](O)[C@@H](O)C", seed=5)


def test_detect_sr_molecule_reports_single_center(chiral):
    centers = detect_SR_molecule(chiral)
    assigned = [label for _idx, label in centers if label in ("R", "S")]
    assert len(assigned) == 1


def test_switch_configuration_molecule_flips_r_to_s(chiral):
    centers = detect_SR_molecule(chiral)
    assigned = [(idx, label) for idx, label in centers if label in ("R", "S")]
    assert len(assigned) == 1
    idx, before = assigned[0]
    switched = switch_configuration_molecule(chiral, idx)
    after = dict(detect_SR_molecule(switched)).get(idx)
    assert after in ("R", "S")
    assert after != before
    # original untouched
    assert dict(detect_SR_molecule(chiral)).get(idx) == before


def test_classify_pair():
    assert classify_pair(("R", "S"), ("R", "S")) == "identical"
    assert classify_pair(("R", "S"), ("S", "R")) == "enantiomer"
    assert classify_pair(("R", "S"), ("R", "R")) == "diastereomer"
    with pytest.raises(ValueError):
        classify_pair(("R", "S"), ("R",))


def test_filter_enantiomer_duplicates_keeps_one_per_pair():
    kept = filter_enantiomer_duplicates([("R", "R"), ("R", "S"), ("S", "R"), ("S", "S")])
    assert kept == [("R", "R"), ("R", "S")]


def test_filter_molecules_by_stereo_keeps_matching_own_geometry(diole):
    centers = [idx for idx, label in detect_SR_molecule(diole) if label in ("R", "S")]
    assert len(centers) == 2
    template = diole
    probe = Molecule.from_molecule(diole)
    probe.properties["energy"] = 1.0
    probe.properties["rank"] = 1
    kept = filter_molecules_by_stereo([probe], template, expected=None)
    assert len(kept) == 1


def test_filter_molecules_by_stereo_rejects_flipped_conformer(diole):
    centers = [idx for idx, label in detect_SR_molecule(diole) if label in ("R", "S")]
    flipped = switch_configuration_molecule(diole, centers[0])
    flipped.properties["energy"] = 1.0
    flipped.properties["rank"] = 1
    kept = filter_molecules_by_stereo([flipped], diole, expected=None)
    assert kept == []


def test_filter_molecules_by_stereo_achiral_passes_through():
    achiral = seeded_molecule("CCCC", seed=9)
    achiral.properties["energy"] = 1.0
    kept = filter_molecules_by_stereo([achiral], achiral, expected=None)
    assert len(kept) == 1


def test_rs_assignment_for_molecule(diole):
    centers = [idx for idx, label in detect_SR_molecule(diole) if label in ("R", "S")]
    assignment = rs_assignment_for_molecule(diole, centers)
    assert set(assignment) <= {"R", "S"}
    assert len(assignment) == 2
