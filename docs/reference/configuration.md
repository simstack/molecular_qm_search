# Configuration

This page owns defaults and validation rules for non-export settings. The
corresponding model entries describe their role and link here for field detail.
See [workflow configuration in Learn](../learn/index.md#workflow-configuration).

## Python and checkout

`pyproject.toml` requires Python `>=3.12,<3.13`. The supported developer path is
the repository checkout managed with `uv` and `uv.lock`; its molecular-QM
dependencies come from Git sources. The project does not declare a standalone
PyPI installation path.

`uv sync --locked` uses the pinned dependency revisions. The `docs` dependency
group adds MkDocs and its Markdown extensions without changing package runtime
dependencies. The development group is separate.

## SimStack project configuration

The RDKit Python quick start does not need a SimStack project. Running a
workflow node, submitting xTB/DFTB children, or regenerating SimStack tables
does. `SIMSTACK_PROJECT_ROOT` may point to a directory containing
`simstack.toml`; the context also searches for a project root when one is not
provided. The local project must have a reachable database and the configured
runner/runtime for the selected calculator.

The dependency maintenance script uses `SIMSTACK_PROJECT_ROOT` when generating
tables. Its other actions and exact commands remain in the repository
[maintenance section of the README](https://github.com/simstack/molecular_qm_search/blob/main/README.md#updating-dependencies).

## Genetic-algorithm settings

These defaults come from [GAConfig](models.md#gaconfig) and
[GAConformerParameters](models.md#gaconformerparameters) in
`optimization/models/ga_models.py`. `initial_molecule` is required on
[GAConfig](models.md#gaconfig); [GAConformerParameters](models.md#gaconformerparameters)
omits it because the comparison workflow supplies its molecule. See
[search families in Learn](../learn/index.md#search-families).

| Field | Default | Meaning |
| --- | --- | --- |
| `num_confs` | `50` | Maximum returned conformers for the archive modes. |
| `seed` | `1` | Search random seed. |
| `parallel_children` | `0` | RDKit worker count; `0` leaves RDKit's default. Quantum backends use child nodes. |
| `mode` | `ga` | Modern policy: `ga`, `ga-min`, or `ga-select`. |
| `pop_size` | `100` | Population size. |
| `generations` | `50` | Number of search generations. |
| `mutation_rate` | `0.2` | Per-child mutation probability. |
| `dihedral_interval` | `30.0` | Maximum mutation step in degrees. |
| `optimization_method` | `RDKIT/mmff` | `RDKIT/mmff`, `RDKIT/mmff94s`, `RDKIT/uff`, `XTB`, or `DFTB`. |
| `backend_options` | `{}` | Options passed to the selected evaluator. |
| `max_iters` | `500` | Maximum evaluator optimization iterations. |
| `smart_opt` | `false` | Enable adaptive relaxation decisions where supported. |
| `n_prune` | `10` | Archive optimization cadence for `ga-select`. |
| `prune_rms_thresh` | `20.0` | Dihedral RMSD separation threshold in degrees. |
| `heavy_atom_rmsd_thresh` | `0.1` | Heavy-atom aligned RMSD separation threshold in Å. |
| `db_treatment` | `180+step` | `ignore`, `180+step`, or `treat-as-single`. |
| `match_double_bonds` | `true` | Include double bonds during torsion discovery. |
| `rotatable_bond_min` | `-180.0` | Lower torsion bound in degrees. |
| `rotatable_bond_max` | `180.0` | Upper torsion bound in degrees; must exceed the minimum. |

## Voronoi search settings

Defaults come from [VoronoiConfig](models.md#voronoiconfig) in
`optimization/models/voronoi_models.py`. Its shared GA fields use the same
defaults as the GA table above except that it has no `mode`, `smart_opt`, or
`n_prune` field. `initial_molecule` is required. See
[search families in Learn](../learn/index.md#search-families).

| Field | Default | Meaning |
| --- | --- | --- |
| `weight_temperature` | `1.0` | Positive energy scale for weighted Voronoi sites. |
| `n_witnesses` | `4096` | Uniform samples used to detect neighbor edges. |
| `neighbor_gap` | `0.05` | Relative tolerance used when a witness votes for an edge. |

The weighted site value is `exp(-(energy - min_energy) / weight_temperature)`.
A lower energy increases its weight. An insufficient witness count can miss a
thin Voronoi face.

## Legacy GA settings

Defaults come from [GALegacyConfig](models.md#galegacyconfig) in
`optimization/models/ga_models.py`. `initial_molecule` is required.
See [compatibility and migration in Learn](../learn/index.md#compatibility-and-migration).

| Field | Default | Meaning |
| --- | --- | --- |
| `num_confs` | `50` | Maximum archive size. |
| `seed` | `42` | Random seed retained from the old node. |
| `pop_size` | `100` | Population size. |
| `generations` | `50` | Search generations. |
| `mutation_rate` | `0.2` | Mutation probability when crossover is not drawn. |
| `crossover_rate` | `0.5` | Crossover probability. |
| `dihedral_interval` | `30.0` | Maximum mutation step in degrees. |
| `forcefield` | `mmff` | `mmff` or `uff`; used for scores and archive relaxation. |
| `max_iters` | `500` | Archive relaxation iterations. |
| `threads` | `4` | Force-field workers; `0` uses RDKit's default. |
| `score_method` | `lj` | `lj` or `ff` for the breeding score. |
| `n_prune` | `10` | Archive relaxation cadence. |
| `prune_rms` | `0.1` | Legacy archive threshold; values below `2.0` are rescaled by `150` to degrees. |
| `db_treatment` | `180+step` | Double-bond mutation policy. |
| `validate_stereo` | `false` | Recheck returned structures against their own R/S labels. |
| `keep_rs` | `""` | Optional ordered R/S assignment filter. |
| `generate_all_diastereomers` | `false` | Run one search per unique diastereomer. |
| `dia_out_root` | `ga_diastereomers` | Output root for diastereomer files. |
| `out` | `ga_conformers.sdf` | Optional SDF output path. |

## Method-comparison settings

Defaults come from [CompareConformers](models.md#compareconformers) and
[XTBListCalculatorParameters](models.md#xtblistcalculatorparameters) in
`optimization/compare_optimization_methods.py`.
See [comparing search methods in Learn](../learn/index.md#comparing-search-methods).

| Field | Default | Meaning |
| --- | --- | --- |
| `use_ga` | `true` | Include the genetic-algorithm generator. |
| `ga_config` | `null` | GA options without an input molecule; required when `use_ga` is true. |
| `use_babel` | `true` | Include the OpenBabel generator. |
| `use_rdkit` | `false` | Include the RDKit generator. |
| `use_crest` | `false` | Include CREST and its input model instead of `molecule`. |
| `comparison_count` | `3` | Number of lowest-energy RMSD-distinct references. Must be at least `1`. |
| `rmsd_threshold` | `0.5` | Structural match threshold in Å. |
| `relaxation_method` | `dftb` | `off`, `xtb`, or `dftb`; selected calculators must optimize. |
| `XTBListCalculatorParameters.compute_gradients` | `false` | Request xTB gradients. |
| `XTBListCalculatorParameters.optimize` | `true` | Required to relax conformers. |
| `XTBListCalculatorParameters.additional_keywords` | `null` | Extra CREST/xTB command-line arguments. |

Validation also requires a molecule when CREST is off, GA settings when GA is
on, and the matching calculator parameters for xTB or DFTB. With relaxation
off, every input energy needs an explicit supported unit and a common unit.

## GA-relaxation settings

Defaults come from [GARelaxInput](models.md#garelaxinput) and
[XTBOptimizerParameters](models.md#xtboptimizerparameters) in
`optimization/ga_relax.py`.
See [relaxing a GA population in Learn](../learn/index.md#relaxing-a-ga-population).

| Field | Default | Meaning |
| --- | --- | --- |
| `optimizer` | `dftb` | `xtb` or `dftb`. |
| `ga_config` | `null` | Required modern GA configuration. |
| `xtb_parameters` | `null` | Required only when xTB is selected. |
| `dftb_parameters` | `null` | Required only when DFTB is selected; `optimization` must be true. |
| `XTBOptimizerParameters.compute_gradients` | `false` | Request xTB gradients. |
| `XTBOptimizerParameters.additional_keywords` | `null` | Extra xTB command-line arguments. |

The selected optimizer's settings are conditional. The xTB level-of-theory
default comes from the dependency's `CrestLevelOfTheory` model. The node builds
its DFTB default with optimization enabled and `max_optimization_steps=1000`.

## Delta-force settings

Defaults come from `extra/delta_force_learning.py`. See
[delta-force learning in Learn](../learn/index.md#delta-force-learning).

| Model field | Default | Meaning |
| --- | --- | --- |
| `DeltaForceDatasetInput.cheap_qm_input` | required | Gradient-enabled single-point QM template. |
| `DeltaForceDatasetInput.expensive_qm_input` | required | A different gradient-enabled single-point QM template. |
| `DeltaForceDatasetInput.held_out_smiles` | required | Molecule held out for testing. |
| `DeltaForceDatasetInput.holdout_fraction` | `0.2` | Fraction of remaining pairs assigned to validation. |
| `DeltaForceDatasetInput.random_seed` | `0` | Split shuffle seed. |
| `MaceTrainInput.train_xyz` | required | Training extxyz file. |
| `MaceTrainInput.valid_xyz` | required | Validation extxyz file. |
| `MaceTrainInput.r_max` | `5.0` | MACE cutoff radius. |
| `MaceTrainInput.energy_weight` | `1.0` | Energy loss weight. |
| `MaceTrainInput.forces_weight` | `100.0` | Force loss weight. |
| `MaceTrainInput.max_num_epochs` | `100` | Training epoch limit. |
| `MaceTrainInput.batch_size` | `4` | Training batch size. |
| `MaceTrainInput.hidden_irreps` | `128x0e + 128x1o` | Hidden representation. |
| `MaceTrainInput.seed` | `42` | Training seed. |
| `MaceTrainInput.use_e0s` | `false` | Pass isolated-atom reference energies. |
| `MaceTrainInput.e0s` | `null` | Required when `use_e0s` is true; omitted otherwise. |
| `MaceEvalInput.model` | required | Trained checkpoint. |
| `MaceEvalInput.test_xyz` | required | Test extxyz file. |

The labeling templates must have `gradients=true` and `optimization=false`.
The dataset node also requires nonempty train and validation splits.

## Harmonic-ensemble settings

`HarmonicEnsembleInput` in `extra/harmonic_ensemble.py` requires all five
fields: `smiles`, `qm_input`, `n_conformers`, `temperature_K`, and
`random_seed`. The node requires `n_conformers >= 1` and `temperature_K > 0`.
The input QM model is copied and forced to request optimization and
frequencies. See [harmonic ensembles in Learn](../learn/index.md#harmonic-ensembles).