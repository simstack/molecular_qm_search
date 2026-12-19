# mastertask_port_updated_legacy_node

Tracking document for porting the **simstack-crest ga-select engine + energy-node
structure** into `molecular_qm_search` as a self-contained **legacy** node on the
new molecule types. *Read and update this document before/after every modification
(see the workflow note at the end).*

---

## 1. Purpose

The new `molecular_qm_search` GA node (`run_ga_conformer_gen`, `GAConfig`) has
**intentional behavioral differences** from the legacy simstack-crest GA (MaxMin
vs energy-topped breeding, genetic-operator odds, prune units/semantics, no
diastereomer orchestration, no pure-LJ scoring, etc.). Workflows that depend on the
established simstack-crest behavior currently cannot reproduce it on the new stack.

This branch adds a **behavioral analogue of the simstack-crest energy node**:
essentially the old **ga-select / DiversityGA** engine and the old
`generate_conformers_ga_generalized_energy` node structure (energy reporting,
`--generate-all-diastereomers`, `--validate-stereo` / `--keep-rs`,
`--score lj|ff`) — but implemented **on the new molecule type definitions**
(`molecular_qm_models.Molecule` / `InternalCoordinatesList`) and exposed as a
legacy node so the existing new GA node is not impacted.

Additionally, per user decision (option 1), an **ORCA multi-job plan** is written
into this branch (old `orca_jinja` / `many_orca_jobs_from_single_xyz_cluster_gather`
functionality mapped onto the new `molecular_qm_orca` nodes). The wrapper itself is
not implemented in this pass; the plan lives in `subtask_legacy_port_07`.

## 2. Repos / branches / sources of truth

| item | location |
|---|---|

## 3. Decisions

- **D1 Input contract**: `initial_molecule: Molecule = Reference()` (the new repo
  input style). The old SMILES / file-upload / xyz / sdf entry points are *not*
  ported; the new Molecule carries the 3D geometry.
- **D2 Scope**: only **ga-select** (`DiversityGA`) is ported. `ga` / `ga-min`
  remain on the new node.
- **D3 Faithful algorithm port** (`LegacyDiversityGA`): chromosome = one angle per
  rotatable dihedral in degrees `[0, 360)`; initial = input dihedrals
  + `uniform(-180, 180)` per bond (`ignore` db-treatment keeps double bonds fixed);
  20 % elite; accept window `min + 0.1*|min|`; `reproduce()` to `2 * pop_size`
  with the old per-child operator odds (`crossover_rate` → single-point crossover,
  else `mutation_rate` → `±dihedral_interval`, else copy; `180+step` for double
  bonds); MaxMin greedy selection of the diverse half over circular dihedral RMSD;
  archive prune every `n_prune` (and final) with full FF relaxation (`max_iters`),
  greedy prune with `prune_rms < 2.0 Å → *150 degrees`, capped at `num_confs`;
  `finalize()` returns `best_stored`.
- **D4 Scoring**: `score_method ∈ {lj, ff}`; `lj` = pure Lennard-Jones clash energy
  (own implementation, mirrors `calculate_lj_energy`); `ff` = un-relaxed single-point
  MMFF94/UFF energy via the repo's `MoleculeEvaluator` / `RDKitEvaluator`
  (`properties['energy']` in kcal/mol). Same semantics as engine v0.5.0 `--score`.
- **D5 Stereochemistry boundary**: `detect_SR`, `switch_configuration_at_center`,
  `filter_enantiomer_duplicates`, `filter_ranked_conformers_by_stereo` and the
  diastereomer variant builder stay **RDKit-domain** (verbatim old code paths).
  `Molecule ↔ RDKit` conversion happens only at that boundary; the GA core never
  sees RDKit. (The base `molecular_qm_models.Molecule` has no bond graph; geometry
  is carried by `atoms[].x/y/z`.)
- **D6 Naming / isolation**: node `run_ga_conformer_gen_legacy`
  (`optimization/ga_legacy.py`), config `GALegacyConfig` (`models/ga_models.py`).
  The existing `GAConfig` / `run_ga_conformer_gen` are **not modified**.
- **D7 Node outputs**: `node_runner.molecules = MoleculeList` sorted by energy with
  `properties`: `energy` (kcal/mol), `energy_method`, `rank` (1-based), `conf_id`,
  `diastereomer` (label); optional `out` SDF / combined diastereomer SDF written as
  `FileStack` (legacy layouts, `ENERGY_KCAL_MOL` / `RANK` / `CONF_ID` /
  `DIASTEREOMER` property block).
- **D8 ORCA multi-jobs**: plan only (see `subtask_legacy_port_07`). `molecular_qm_orca`
  is not a dependency of `molecular_qm_search`; the wrapper node would run the
  legacy GA then submit one `orca(qm_input, ...)` child per conformer and gather
  `QMResult`s (old `generate_conformers_ga_generalized_energy` +
  `many_orca_jobs_from_single_xyz_cluster_and_gather` pattern).


| this repo / branch | `/home_w/dullinger/confgen/molecular_qm_search` @ `feature/legacy-ga-select-port` |
| base commit | `main` `2bb40c0` "feat: save energy-versus-iteration charts for discarded force-field optimizations" |
| engine source of truth | `/home_w/dullinger/confgen/simstack-crest` v0.5.0 (`conformer_generator/ga_conformers.py`, `ga_diastereomers.py`, `stereochemistry.py`, `prune_conformers.py`) |
| old model node source of truth | `simstack-model/applications/electronic_structure/conformer_generation/conformer_generation.py` (`ConformerGenerationGAConfigEnergy`, `generate_conformers_ga_generalized_energy`) |
| new node conventions | `../molecular_qm_search/optimization/ga.py`, `models/ga_models.py`, `lib/ga_evaluation.py`, `optimization/ga_population.py` |
| ORCA plan source of truth | old `orca.py` `orca_jinja` / `many_orca_jobs_from_smiles.py` `many_orca_jobs_from_single_xyz_cluster_and_gather`; new `molecular_qm_orca/orca.py` `@node orca` |

## 4. Tracking table

| # | step | files | status |
|---|---|---|---|
| 1 | branch + mastertask + subtask 01 baseline | docs | ✅ done |
| 2 | `GALegacyConfig` config model | `../molecular_qm_search/optimization/models/ga_models.py` | ✅ done |
| 3 | `LegacyDiversityGA` engine | `../molecular_qm_search/optimization/legacy_ga.py` | ✅ done |
| 4 | stereochemistry + diastereomer orchestration | `optimization/legacy_stereochemistry.py`, `optimization/legacy_ga_diastereomers.py` | ✅ done |
| 5 | node `run_ga_conformer_gen_legacy` | `../molecular_qm_search/optimization/ga_legacy.py` | ✅ done |
| 6 | strict in-repo tests | `tests/test_legacy_*.py` (+ config/UI checks) | ✅ done (21 new, full suite green +8 pre-existing env failures unchanged) |
| 7 | ORCA multi-job plan (old orca_jinja → new molecular_qm_orca) | `subtask_legacy_port_07_*.md` | ✅ done |
| 8 | full pytest run, docs update, commit + push | repo | ✅ done (133 passed / 8 pre-existing failures; branch `0b49582` pushed) |

## 5. Validation

```bash
cd /home_w/dullinger/confgen/molecular_qm_search
uv run python -m pytest tests -q            # full suite incl. new legacy tests
```

Acceptance:

- A1 Legacy ga-select replicates the engine's numerical behavior on reference
  cases (LJ energies match the old `calculate_lj_energy`; FF matches
  `RDKitEvaluator.score`; selection keeps best 20 %, accepts `≤ min+0.1|min|`,
  MaxMin half of a `2*pop_size` pool; prune threshold Å→deg; archive `≤ num_confs`).
- A2 Deterministic per seed (same molecules/energies on repeat).
- A3 `properties`: `energy`, `energy_method`, `rank`, `conf_id`, `diastereomer`.
- A4 Diastereomer orchestration: 2-center molecule → ≥ 2 labeled runs; meso dedupe;
  enantiomer filtering; `keep_rs` restriction; achiral → single run.
- A5 `validate_stereo` rejects conformers whose own 3D assignment flipped.
- A6 Existing tests (`../tests`) still green; `GAConfig` untouched.
- A7 ORCA plan maps old `orca_jinja` inputs/templates → new `QMInput` +
  `molecular_qm_orca.orca` + gather/cluster from old `cluster_and_gather`.

## 6. Workflow note (read/write discipline)

- **Before** any modification, read this mastertask + the newest
  `subtask_legacy_port_*` and write the next subtask's *plan* section.
- **After** the modification (tests green), update the tracking table and write the
  subtask's *result* section (what changed, validation, diffs).
- Commit the subtask docmes along with the code so the branch always documents itself.

