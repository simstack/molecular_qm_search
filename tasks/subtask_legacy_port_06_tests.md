# subtask_legacy_port_06 — strict in-repo tests

> **Note (2026-12-07, D7 of `conformer-optimization-testing` mastertask
> `mastertask_orca_integration.md`):** the port's unit tests (`test_legacy_ga.py`,
> `test_legacy_node.py`, `test_legacy_stereochemistry.py`, `_legacy_helpers.py`)
> were RELOCATED to the user/application repo `conformer-optimization-testing`
> (`../tests`), which pins this branch as its `molecular_qm_search` dependency.
> They now run there via `uv run pytest tests`. This file documents the original
> search-repo-side test work; the app repo's subtask docs carry the current state.

## Plan

Read: mastertask acceptance A1–A6, `../tests/test_ga.py`,
`tests/test_ga_node.py`, `tests/test_ga_evaluation.py` (existing fixtures and
node-test conventions; SimpleNamespace runner + `.__wrapped__` dispatch).

New test modules (all fast: tiny GA settings, single process):

- `tests/test_legacy_ga.py` — engine assertions:
  - LJ breeding energies equal the standalone `calculate_lj_energy` reference
    on a built chromosome geometry;
  - FF breeding energies match `evaluate_molecules_rdkit` reference;
  - selection: top-20 % elite, `min+0.1|min|` window, MaxMin half of the
    doubled pool; archive `<= num_confs` and energy sorted;
  - deterministic per seed (same energies/geometries on rerun);
  - properties: energy/energy_method/rank/conf_id set; returned archive
    energies are force-field (relaxed) energies even in lj mode.
- `tests/test_legacy_node.py` — node dispatch: config→kwargs mapping, returned
  MoleculeList sorted, SDF written with legacy properties; diastereomer runs
  produce labelled conformers; keep_rs restriction + achiral single run;
  config defaults + JSON schema + UI hidden field_name; GAConfig untouched.
- `tests/test_legacy_stereochemistry.py` — detect_SR_molecule on a chiral
  input; switch_configuration_molecule flips R<->S; classify_pair /
  filter_enantiomer_duplicates; filter_molecules_by_stereo keeps matching and
  rejects flipped conformers.

## Result

New test modules: `tests/test_legacy_ga.py` (9), `tests/test_legacy_node.py`
(6) and `tests/test_legacy_stereochemistry.py` (8) — **21 tests, all green**.
A deterministic `seeded_molecule` helper (`tests/_legacy_helpers.py`) replaces
the flaky unseeded `smiles_to_molecule` embedding in all legacy tests
(pytest run once produced an empty Molecule from an unseeded embed). Full
suite: `133 passed, 8 failed, 1 skipped` — the 8 failures are the identical
pre-existing missing-`../data/test1.xyz` fixture errors (verified unchanged from
`main`; no regressions).
