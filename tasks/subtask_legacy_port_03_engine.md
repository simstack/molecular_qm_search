# subtask_legacy_port_03 — LegacyDiversityGA engine

## Plan

Read: mastertask D3/D4/D5, old engine `ga_conformers.py` (BaseGA/DiversityGA,
`calculate_lj_energy`, `prune_conformers_prune_conformers`), new repo
`ga_population.py` (`PopulationGenerator`, `dihedral_rmsd`), `lib/ga_evaluation.py`
(`MoleculeEvaluator`, `RDKitEvaluator`, `validate_results`).

New module `../molecular_qm_search/optimization/legacy_ga.py`:

- `calculate_lj_energy(coords, sigma_sq, epsilon=0.1)` — verbatim port.
- `LegacyDiversityGA`:
  - attribution: template from `initial_molecule`; optimize template with the
    chosen force field (`max_iters`) like engine `BaseGA.setup`.
  - coordinates: `molecular_qm_util.get_rotatable_bonds(molecule, ...)`
    → `InternalCoordinatesList`; apply `db_treatment` (ignore drops DOUBLE,
    treat-as-single relabels, 180+step keeps); chromosome = per-dihedral angle
    in degrees stored in `[0, 360)`.
  - `evaluate_population`: `lj` → own LJ from built-geometry atom positions with
    per-element VDW `sigma_sq`; `ff` → threaded `RDKitEvaluator.score`
    (`mmff`/`uff`, un-relaxed single point, kcal/mol).
  - `selection`: port (20 % elite stats, `min+0.1|min|` window, `reproduce` to
    `2*pop_size` with old operator odds incl. `180+step` DB handling, MaxMin
    diverse half on circular dihedral RMSD).
  - `post_generation_hook`: every `n_prune` → full FF relaxation of the current
    candidates, append to `best_stored`, sort by energy, greedy prune
    (`< 2.0 Å → *150°`), cap at `num_confs`.
  - `finalize`: if `generations % n_prune != 0` run the hook on
    `generations - 1`; return `best_stored` (Molecule list sorter by energy).
  - properties on returned molecules: `energy` (kcal/mol), `energy_method="ff"`,
    `rank`, `conf_id` (the archive energies are force-field energies in both
    score modes — the breeding LJ score is never written).
- `generate_ga_select_legacy(...)` public entry point popping
  `validate_stereo`/`keep_rs` (stereo filter applied via
  `legacy_stereochemistry` — subtask 04) and convenience
  `prune_conformers_legacy` + angle helpers operating on Molecule geometry.

## Result

`optimization/legacy_ga.py` implemented (`~550 lines`): `calculate_lj_energy`
(verbatim), `LegacyDiversityGA` (faithful DiversityGA port on new types),
`prune_conformers_legacy` (Å→deg rescale at < 2.0), `generate_ga_select_legacy`
entry point with the stereo-filter hook. Self-consistent dihedral convention
(round trips use `coord.compute()`, NOT a separate atan2 — initial fix found
via the round-trip unit test). FF path uses
`evaluate_molecules_rdkit(..., optimize=False/True)` (signatures verified in
the installed molecular_qm_util 0.5.3). Smoke checks: butane LJ run
deterministic, returns ≤ num_confs archive with `energy`/`energy_method`/
`rank`/`conf_id`/`diastereomer`; FF brewing (gen 1 → tight basin). Success
stats show the same `initial`/`ga-select`-only pattern as the old engine.
