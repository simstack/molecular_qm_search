# subtask_legacy_port_02 — GALegacyConfig

## Plan

Read: mastertask (decisions D1–D8), `../molecular_qm_search/optimization/models/ga_models.py`
(new repo config conventions).

Add to `ga_models.py` (the existing `GAConfig` / `GAConformerParameters` stay
untouched):

- `LegacyScoreMethod(str, Enum)`: `lj` (default, legacy pure-LJ breeding score),
  `ff` (full force-field single-point). Mirrors engine v0.5.0 `--score {lj,ff}`.
- `LegacyForceField(str, Enum)`: `mmff`, `uff` (the only force fields the old node
  exposed via `--ff`).
- `GALegacyConfig(Model)` marked with `@simstack_model`,
  `initial_molecule: Molecule = Reference()`, then the old energy-node fields:
  `num_confs=50`, `seed=42`, `pop_size=100`, `generations=50`,
  `mutation_rate=0.2`, `crossover_rate=0.5`, `dihedral_interval=30.0`,
  `forcefield="mmff"`, `max_iters=500`, `threads=4`, `score_method="lj"`,
  `db_treatment="180+step"` (reuse `DoubleBondTreatment`), `prune_rms=0.1` (Å),
  `n_prune=10`, `validate_stereo=False`, `keep_rs=""`,
  `generate_all_diastereomers=False`, `dia_out_root="ga_diastereomers"`,
  `out="ga_conformers.sdf"`, `max_centers=8` (safety cap for `2**N` runs).
- `ui_schema()` generated like `GAConfig` with `field_name` hidden.

Fields `restart` / `profile` of the old node are intentionally NOT ported (the
in-process GA has no pickle state and no profiling output).

## Result

`GALegacyConfig` added to `models/ga_models.py` with `LegacyScoreMethod`
(lj/ff) and `LegacyForceField` (mmff/uff) enums, `initial_molecule` reference
input, the old energy-node field set, `ui_schema` (hidden field_name) and
`json_schema` with 23 properties. Verified via a config/UI check in the venv
(default score lj, default ff mmff, seed 42, threads 4, prune_rms 0.1;
`schema["$defs"]["LegacyScoreMethod"]["enum"] == ["lj","ff"]`).
`GAConfig` / `GAConformerParameters` untouched.
