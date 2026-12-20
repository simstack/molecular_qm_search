# Registered workflow nodes

Each node is registered through the package's SimStack entry point. Its input
model, field defaults, and conditional validation are documented in the
[configuration reference](configuration.md); use the Learn link for the
concept behind the task.

## run_ga_conformer_gen
<!-- export: molecular_qm_search.optimization.ga.run_ga_conformer_gen -->

```text
async def run_ga_conformer_gen(config: GAConfig, **kwargs) -> SimstackResult
```

Runs one of the modern GA policies and publishes the surviving population as
`molecules`. It also publishes energy and acceptance charts, dihedral
histograms, diversity data, operator statistics, and ranked conformation
energy rows. Missing `initial_molecule`, unknown modes, invalid settings, or a
missing required diagnostic raise `ValueError`.

Use this node for the workflow path in the [SimStack quick start](../quick-start/simstack.md)
and the [workflow configuration concept](../learn/index.md#workflow-configuration).

## run_voronoi_conformer_gen
<!-- export: molecular_qm_search.optimization.voronoi.run_voronoi_conformer_gen -->

```text
async def run_voronoi_conformer_gen(config: VoronoiConfig, **kwargs) -> SimstackResult
```

Runs weighted Voronoi crossover on the periodic dihedral space. Results are
published as `molecules` with energy charts, acceptance and diversity
diagnostics, operator statistics, ranked energies, and `neighbor_graph`.
Missing input, invalid weights, no neighbor edge, or missing result artifacts
raise `ValueError`. Returned search geometries are not relaxed.

See [search families in Learn](../learn/index.md#search-families) and the
[Voronoi settings](configuration.md#voronoi-search-settings).

## run_ga_conformer_gen_legacy
<!-- export: molecular_qm_search.optimization.ga_legacy.run_ga_conformer_gen_legacy -->

```text
async def run_ga_conformer_gen_legacy(config: GALegacyConfig, **kwargs) -> SimstackResult
```

Runs the legacy ga-select policy, optionally enumerating stereochemical
variants and writing an SDF. It publishes an energy-ranked `MoleculeList` with
`energy`, `energy_unit`, `energy_provenance`, `energy_method`, `rank`,
`conf_id`, and `diastereomer` properties. A missing or empty input molecule
raises `ValueError`; SDF write failures are warnings and do not hide a
successful search.

See [compatibility and migration in Learn](../learn/index.md#compatibility-and-migration)
and the [legacy migration Guide](../guides/legacy-migration.md).

## inspect_ga_generations
<!-- export: molecular_qm_search.optimization.ga_generations.inspect_ga_generations -->

```text
async def inspect_ga_generations(molecule: Molecule, **kwargs) -> SimstackResult
```

Captures the prepared input and later scored populations as `generation_0`,
`generation_1`, and `generation_2`. Each is a `MoleculeList` sorted by energy.
It uses population size `10` and two search generations. A molecule without
atoms, a missing `node_runner`, or an uncaptured generation raises `ValueError`.

See [diagnostics and generation inspection in Learn](../learn/index.md#diagnostics-and-generation-inspection).

## scan_dihedral_steps
<!-- export: molecular_qm_search.optimization.dihedral_scan.scan_dihedral_steps -->

```text
async def scan_dihedral_steps(molecule: Molecule, **kwargs) -> SimstackResult
```

Creates one `MoleculeList` per rotatable dihedral. Each list has seven
geometries from −30° through +30° in 10° steps; all other torsions remain at
their input angles. Lists are exposed as `dihedral_scan_0`,
`dihedral_scan_1`, and so on. Missing atoms or rotatable dihedrals raise
`ValueError`.

See [geometry and torsions in Learn](../learn/index.md#geometry-and-torsions).

## optimize_mutated_dihedrals
<!-- export: molecular_qm_search.optimization.dihedral_mutation.optimize_mutated_dihedrals -->

```text
async def optimize_mutated_dihedrals(molecule: Molecule, **kwargs) -> MoleculeList
```

Mutates the input's rotatable dihedrals, then submits the mutants to the DFTB
list calculator with optimization enabled and a 25-step limit. Returns the
optimized `MoleculeList` in submitted order with `dihedral_indices`,
`dihedral_delta`, `energy_hartree`, converted `energy`, and optimization
properties. It raises `ValueError` if DFTB results are missing, fail, cannot be
paired to inputs, or omit final structures/finite energies. A configured DFTB
runtime is required.

See [geometry and torsions in Learn](../learn/index.md#geometry-and-torsions).

## compare_optimization_methods
<!-- export: molecular_qm_search.optimization.compare_optimization_methods.compare_optimization_methods -->

```text
async def compare_optimization_methods(opts: CompareConformers, **kwargs) -> Union[MoleculeList, SimstackResult]
```

Runs the selected GA, OpenBabel, RDKit, or CREST generators, then optionally
relaxes the results with xTB or DFTB. A node result publishes `molecule_list`,
`comparison_table`, and `method_success_table`; direct use without a
`node_runner` returns a `MoleculeList`. Missing input, incompatible energy
units, or invalid selected-calculator settings raise `ValueError`. Calculator
failures are logged per generator and leave that method with an empty list.

See [comparing search methods in Learn](../learn/index.md#comparing-search-methods)
and [comparison settings](configuration.md#method-comparison-settings).

## ga_relax
<!-- export: molecular_qm_search.optimization.ga_relax.ga_relax -->

```text
async def ga_relax(opts: GARelaxInput, **kwargs) -> SimstackResult
```

Runs the configured GA, then relaxes its population with xTB or DFTB and
publishes the sorted result as `molecules`. The selected calculator's
parameters must be supplied; DFTB optimization must be enabled. Missing GA
settings, empty populations, failed calculator results, or missing energies
raise `ValueError`. The selected external calculator runtime and configured
SimStack project are required.

See [relaxing a GA population in Learn](../learn/index.md#relaxing-a-ga-population)
and [GA-relaxation settings](configuration.md#ga-relaxation-settings).

## delta_force_label
<!-- export: molecular_qm_search.extra.delta_force_learning.delta_force_label -->

```text
async def delta_force_label(molecules: MoleculeList, cheap_qm_input: QMInput, expensive_qm_input: QMInput, **kwargs) -> SimstackResult
```

Submits paired single-point Psi4 force calculations for each geometry. Both QM
templates must request gradients and must not optimize. The result includes a
submission `table` and the task dataset. Empty input or invalid QM templates
raise `ValueError`; a configured Psi4 runtime is required.

See [delta-force learning in Learn](../learn/index.md#delta-force-learning)
and [delta-force settings](configuration.md#delta-force-settings).

## delta_force_dataset
<!-- export: molecular_qm_search.extra.delta_force_learning.delta_force_dataset -->

```text
async def delta_force_dataset(opts: DeltaForceDatasetInput, **kwargs) -> SimstackResult
```

Pairs stored force snapshots by molecule, geometry, and QM level, then writes
train, validation, and held-out test extxyz files. Results are `train_xyz`,
`valid_xyz`, `test_xyz`, and `split_table`. Missing pairs or empty train or
validation splits raise `ValueError`.

See [delta-force learning in Learn](../learn/index.md#delta-force-learning)
and [delta-force settings](configuration.md#delta-force-settings).

## delta_force_train
<!-- export: molecular_qm_search.extra.delta_force_learning.delta_force_train -->

```text
async def delta_force_train(opts: MaceTrainInput, **kwargs) -> SimstackResult
```

Runs `mace_run_train` with the selected train/validation files and publishes a
model checkpoint and captured log. Missing input, invalid E0 settings, a
nonzero command result, or a missing checkpoint raises `ValueError`. The MACE
training command must be installed in the SimStack execution environment.

See [delta-force learning in Learn](../learn/index.md#delta-force-learning)
and [delta-force settings](configuration.md#delta-force-settings).

## delta_force_eval
<!-- export: molecular_qm_search.extra.delta_force_learning.delta_force_eval -->

```text
async def delta_force_eval(opts: MaceEvalInput, **kwargs) -> SimstackResult
```

Runs `mace_eval_configs`, compares the cheap-only baseline with the
cheap-plus-MACE predictions, and publishes a metrics table and force-error
plot. A missing input file, failed command, or incomplete predicted frame
raises `ValueError`; the MACE evaluation command must be installed.

See [delta-force learning in Learn](../learn/index.md#delta-force-learning)
and [delta-force settings](configuration.md#delta-force-settings).

## harmonic_ensemble
<!-- export: molecular_qm_search.extra.harmonic_ensemble.harmonic_ensemble -->

```text
async def harmonic_ensemble(opts: HarmonicEnsembleInput, **kwargs) -> SimstackResult
```

Builds and optimizes a geometry from SMILES, requests a Psi4 frequency
calculation, then samples the harmonic Wigner distribution. Results include
`molecules` and `vibrational_frequencies`. Invalid settings, missing optimized
structure, or missing wavefunction/frequency data raise `ValueError`. A
configured Psi4 runtime is required.

See [harmonic ensembles in Learn](../learn/index.md#harmonic-ensembles)
and [harmonic-ensemble settings](configuration.md#harmonic-ensemble-settings).