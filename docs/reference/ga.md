# GA, evaluator, and Voronoi exports

Each entry gives the callable signature or enum values, then links to the Learn
concept that explains when to use it. Configuration defaults live in the
[configuration reference](configuration.md).

## StandardGA
<!-- export: molecular_qm_search.optimization.ga_method.StandardGA -->

```text
StandardGA(initial_mol: Molecule, node_runner: NodeRunner, num_confs: int = 50, pop_size: int = 100, generations: int = 50, mutation_rate: float = 0.2, dihedral_interval: float = 30.0, prune_rms_thresh: float = 20.0, heavy_atom_rmsd_thresh: float = 0.1, seed: int = 1, max_iters: int = 500, parallel_children: int = 0, profile: bool = False, smart_opt: bool = False, restart: bool = False, db_treatment: str = '180+step', match_double_bonds: bool = True, rotatable_bond_min: float = -180.0, rotatable_bond_max: float = 180.0, evaluator: MoleculeEvaluator | None = None, coordinates: InternalCoordinatesList | None = None, optimization_method: GAOptimizationMethod = GAOptimizationMethod.RDKIT_MMFF, backend_options=None, artifact_loop: asyncio.AbstractEventLoop | None = None)
```

Minimizes the input during shared preparation, then scores the search population
without relaxing each returned member. `run()` returns an energy-ranked
`MoleculeList` with `energy_unit="kcal/mol"` and single-point score provenance.
The result limit is `pop_size`. The logger-style `node_runner` pattern is used
by the [Python quick start](../quick-start/python.md).

Use this class for the non-relaxing search policy described in
[scoring and optimization](../learn/index.md#scoring-and-optimization).

## MinimizingGA
<!-- export: molecular_qm_search.optimization.ga_method.MinimizingGA -->

```text
MinimizingGA(*args, **kwargs)
```

Forwards the [BaseGA constructor options](#standardga) and optimizes each
candidate through the selected evaluator. `run()` returns an energy-ranked
`MoleculeList` capped at `num_confs`, with optimized geometries. Invalid
population settings or failed/missing optimization results raise `ValueError`.

See [scoring and optimization](../learn/index.md#scoring-and-optimization).

## SelectGA
<!-- export: molecular_qm_search.optimization.ga_method.SelectGA -->

```text
SelectGA(*args, n_prune: int = 10, **kwargs)
```

Uses score-based selection, a diverse population, and a relaxed archive. The
archive is updated at its first opportunity, every `n_prune` generations, and
at the final generation when the cadence would otherwise omit it. `run()`
returns an optimized, energy-ranked `MoleculeList` capped at `num_confs`.
`n_prune < 1` raises `ValueError`.

See the [search-family concept](../learn/index.md#search-families) and the
[archive settings](configuration.md#genetic-algorithm-settings).

## DiversityGA
<!-- export: molecular_qm_search.optimization.ga_method.DiversityGA -->

```text
DiversityGA = SelectGA
```

Compatibility alias for [SelectGA](#selectga). It has the same constructor,
search policy, and result contract.

See [compatibility and migration](../learn/index.md#compatibility-and-migration).

## generate_ga_conformers
<!-- export: molecular_qm_search.optimization.ga_method.generate_ga_conformers -->

```text
generate_ga_conformers(initial_mol: Molecule, **kwargs)
```

Dispatches `ga`, `ga-min`, `ga-select`, or the compatibility mode
`ga-select-legacy` to its corresponding search engine and returns a
`MoleculeList`. Unknown mode values raise `ValueError`.

See the [search-family concept](../learn/index.md#search-families).

## generate_ga_min_conformers
<!-- export: molecular_qm_search.optimization.ga_method.generate_ga_min_conformers -->

```text
generate_ga_min_conformers(initial_mol: Molecule, **kwargs)
```

Convenience wrapper for `generate_ga_conformers(..., mode="ga-min")`.
Returns the minimizing search result as a `MoleculeList`.

See [scoring and optimization](../learn/index.md#scoring-and-optimization).

## generate_ga_select_conformers
<!-- export: molecular_qm_search.optimization.ga_method.generate_ga_select_conformers -->

```text
generate_ga_select_conformers(initial_mol: Molecule, **kwargs)
```

Convenience wrapper for `generate_ga_conformers(..., mode="ga-select")`.
Returns the selected policy's optimized archive as a `MoleculeList`.

See the [search-family concept](../learn/index.md#search-families).

## LegacySelectGA
<!-- export: molecular_qm_search.optimization.legacy_ga.LegacySelectGA -->

```text
LegacySelectGA(initial_molecule: Molecule, node_runner=None, num_confs: int = 50, pop_size: int = 100, generations: int = 50, mutation_rate: float = 0.2, crossover_rate: float = 0.5, dihedral_interval: float = 30.0, seed: int = 42, forcefield: str = 'mmff', max_iters: int = 500, threads: int = 4, score_method: str = 'lj', n_prune: int = 10, prune_rms_thresh: float = 0.1, db_treatment: str = '180+step', evaluator=None, coordinates: InternalCoordinatesList | None = None, artifact_loop=None)
```

Ports the legacy ga-select policy onto the current `Molecule` type. `score_method="lj"`
uses Lennard-Jones values for breeding only; the returned archive is relaxed
with the chosen force field. Results are energy-ranked and include legacy
properties such as `energy_method`, `rank`, `conf_id`, and `diastereomer`.
Invalid score methods, double-bond policies, or `n_prune` values raise
`ValueError`.

See [compatibility and migration](../learn/index.md#compatibility-and-migration)
and the [legacy settings](configuration.md#legacy-ga-settings).

## LegacyDiversityGA
<!-- export: molecular_qm_search.optimization.legacy_ga.LegacyDiversityGA -->

```text
LegacyDiversityGA = LegacySelectGA
```

Compatibility alias for [LegacySelectGA](#legacyselectga), with the same
constructor and legacy archive behavior.

See [compatibility and migration](../learn/index.md#compatibility-and-migration).

## calculate_lj_energy
<!-- export: molecular_qm_search.optimization.legacy_ga.calculate_lj_energy -->

```text
calculate_lj_energy(coords: np.ndarray, sigma_sq: np.ndarray, epsilon: float = 0.1)
```

Computes the legacy Lennard-Jones clash score for a geometry and its squared
van-der-Waals radii matrix. It is a scoring helper for the legacy engine, not a
relaxation method.

See [scoring and optimization](../learn/index.md#scoring-and-optimization).

## generate_ga_select_legacy
<!-- export: molecular_qm_search.optimization.legacy_ga.generate_ga_select_legacy -->

```text
generate_ga_select_legacy(initial_molecule: Molecule, *, num_confs: int = 50, pop_size: int = 100, generations: int = 50, mutation_rate: float = 0.2, crossover_rate: float = 0.5, dihedral_interval: float = 30.0, seed: int = 42, forcefield: str = 'mmff', max_iters: int = 500, threads: int = 4, score_method: str = 'lj', n_prune: int = 10, prune_rms: float = 0.1, db_treatment: str = '180+step', validate_stereo: bool = False, keep_rs=None, evaluator=None, coordinates: InternalCoordinatesList | None = None, node_runner=None, artifact_loop=None) -> List[Molecule]
```

Runs the legacy archive policy and returns a Python list sorted by energy.
Each result receives legacy energy and rank properties. See
[GALegacyConfig](models.md#galegacyconfig) for the node configuration and
[legacy settings](configuration.md#legacy-ga-settings) for defaults.

See [compatibility and migration](../learn/index.md#compatibility-and-migration).

## prune_conformers_legacy
<!-- export: molecular_qm_search.optimization.legacy_ga.prune_conformers_legacy -->

```text
prune_conformers_legacy(ranked: List[Molecule], rms_thresh: float, coordinates: InternalCoordinatesList) -> List[Molecule]
```

Greedily retains energy-ordered conformers separated by circular dihedral RMSD.
Thresholds below `2.0` are treated as legacy Å-scale values and multiplied by
`150` before comparison. Empty input or a nonpositive threshold returns the
input sequence unchanged.

See [geometry and torsions](../learn/index.md#geometry-and-torsions).

## GenerationSnapshotGA
<!-- export: molecular_qm_search.optimization.ga_generations.GenerationSnapshotGA -->

```text
GenerationSnapshotGA(*args, **kwargs)
```

Subclass of [StandardGA](#standardga) that captures scored populations as
`MoleculeList` snapshots. Each copied molecule receives `energy`,
`energy_unit`, `origin`, `generation`, and `label` properties. The node-oriented
helper uses population size `10` and two generations; rigid inputs produce one
snapshot.

See [diagnostics and generation inspection](../learn/index.md#diagnostics-and-generation-inspection).

## GAOptimizationMethod
<!-- export: molecular_qm_search.optimization.models.ga_models.GAOptimizationMethod -->

```text
GAOptimizationMethod = {'RDKIT/mmff', 'RDKIT/mmff94s', 'RDKIT/uff', 'XTB', 'DFTB'}
```

Selects the force-field or quantum evaluator. The three RDKit values run in
process; xTB and DFTB use SimStack child nodes.

See [backend requirements](../learn/index.md#backend-requirements).

## GAMode
<!-- export: molecular_qm_search.optimization.models.ga_models.GAMode -->

```text
GAMode = {'ga', 'ga-min', 'ga-select'}
```

Values accepted by the modern GA configuration. The legacy policy is exposed
through the separate compatibility entry point, not this enum.

See the [search-family concept](../learn/index.md#search-families).

## DoubleBondTreatment
<!-- export: molecular_qm_search.optimization.models.ga_models.DoubleBondTreatment -->

```text
DoubleBondTreatment = {'ignore', '180+step', 'treat-as-single'}
```

Controls how discovered double bonds participate in torsion mutation.

See [geometry and torsions](../learn/index.md#geometry-and-torsions).

## LegacyScoreMethod
<!-- export: molecular_qm_search.optimization.models.ga_models.LegacyScoreMethod -->

```text
LegacyScoreMethod = {'lj', 'ff'}
```

Selects the breeding score for the legacy policy. It does not change the fact
that the returned archive is force-field relaxed.

See [scoring and optimization](../learn/index.md#scoring-and-optimization).

## LegacyForceField
<!-- export: molecular_qm_search.optimization.models.ga_models.LegacyForceField -->

```text
LegacyForceField = {'mmff', 'uff'}
```

Selects the legacy force field for scoring or archive optimization.

See [backend requirements](../learn/index.md#backend-requirements).

## MoleculeEvaluator
<!-- export: molecular_qm_search.optimization.lib.ga_evaluation.MoleculeEvaluator -->

```text
score(molecules: list[Molecule]) -> list[Molecule]
optimize(molecules: list[Molecule], *, max_iters: int) -> list[Molecule]
```

The batch contract preserves input order and atom order. `score` preserves
coordinates; `optimize` returns evaluated Cartesian geometry. Every result
must have a finite energy in `kcal/mol`.

See [scoring and optimization](../learn/index.md#scoring-and-optimization).

## RDKitEvaluator
<!-- export: molecular_qm_search.optimization.lib.ga_evaluation.RDKitEvaluator -->

```text
RDKitEvaluator(forcefield: str = 'mmff', threads: int = 0)
```

Scores or optimizes batches with RDKit MMFF94, MMFF94s, or UFF. When bound to
input connectivity, later conformers are evaluated on that bond graph. Missing
force-field parameters, atom-count changes, or atom-order changes raise
`ValueError`.

See [backend requirements](../learn/index.md#backend-requirements).

## CallableEvaluator
<!-- export: molecular_qm_search.optimization.lib.ga_evaluation.CallableEvaluator -->

```text
CallableEvaluator(score_batch: Callable[[list[Molecule]], list[Molecule]], optimize_batch: Callable[..., list[Molecule]])
```

Adapts two batch callbacks to the [MoleculeEvaluator](#moleculeevaluator)
contract. The optimization callback receives `max_iters` as a keyword and
must return finite `kcal/mol` energies.

See [scoring and optimization](../learn/index.md#scoring-and-optimization).

## DFTBEvaluator
<!-- export: molecular_qm_search.optimization.lib.ga_evaluation.DFTBEvaluator -->

```text
DFTBEvaluator(options=None, *, loop=None, node_kwargs=None)
```

Submits one DFTB list-calculator call per batch. It converts Hartree energies
to `kcal/mol`, stores the source value as `energy_hartree`, and preserves input
ordering. It requires an initialized SimStack context and a configured DFTB
runtime.

See [energy units and provenance](../learn/index.md#energy-units-and-provenance)
and [backend requirements](../learn/index.md#backend-requirements).

## XTBEvaluator
<!-- export: molecular_qm_search.optimization.lib.ga_evaluation.XTBEvaluator -->

```text
XTBEvaluator(options=None, *, loop=None, node_kwargs=None)
```

Submits xTB scoring or optimization child nodes. It converts Hartree energies
to `kcal/mol`, stores the source value as `energy_hartree`, and validates the
returned batch against the input order. It requires an initialized SimStack
context and a configured xTB runtime.

See [energy units and provenance](../learn/index.md#energy-units-and-provenance)
and [backend requirements](../learn/index.md#backend-requirements).

## generate_voronoi_conformers
<!-- export: molecular_qm_search.optimization.voronoi_method.generate_voronoi_conformers -->

```text
generate_voronoi_conformers(initial_mol: Molecule, **kwargs)
```

Runs the weighted dihedral-neighbor search and returns its energy-ranked
`MoleculeList`. The node-level options are listed under
[Voronoi search settings](configuration.md#voronoi-search-settings). Invalid
weights or a generation with no neighbor edge raise `ValueError`.

See the [search-family concept](../learn/index.md#search-families).