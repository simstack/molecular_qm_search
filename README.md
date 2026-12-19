# Molecular QM search

SimStack nodes for conformer searches, minima, and transition states. The GA
operates on `Molecule`, `MoleculeList`, and `InternalCoordinatesList` from
`molecular_qm_models`.

## Shared GA lifecycle

All four search modes use `BaseGA` for input validation, torsion discovery,
evaluator connectivity, initial geometry preparation, pending-result handling,
checkpoints, reporting, and output validation. A new search copies the input,
establishes its bond connectivity and torsions, minimizes the input through the
selected evaluator, then recomputes torsion values from the prepared geometry.
Restarts restore the saved minimized geometry and do not minimize it again.

The prepared geometry is the common starting point, but population initialization
remains policy-specific: `StandardGA`, `MinimizingGA`, and `SelectGA` start from
the single prepared seed; `LegacySelectGA` keeps its legacy randomized generation
zero around that seed. A rigid molecule still follows shared preparation and
returns a single conformer without requiring any rotatable torsions.

Each returned path provides a `MoleculeList` with finite `energy` values in
`kcal/mol`, an `energy_unit`, and `energy_provenance` (`single_point_score` or
`optimized_geometry`). The standard mode returns up to `pop_size`; the other
modes return up to `num_confs`. Geometries, counts, and energies need not match
between modes because their scoring, selection, and archive policies differ.

## Search modes

| Mode / class | Search and scoring behavior | Returned conformers |
| --- | --- | --- |
| `ga` / `StandardGA` | Scores the evolving population without relaxing its members after the shared input preparation. | Last scored population, energy-ranked, up to `pop_size`; output geometry remains unrelaxed by the search. |
| `ga-min` / `MinimizingGA` | Optimizes new candidates during the search and carries their relaxed geometries forward. | Ranked, pruned optimized conformers, up to `num_confs`. |
| `ga-select` / `SelectGA` | Score-based selection with a diverse population and periodic force-field archive relaxation. | Optimized, energy-ranked archive, up to `num_confs`. `n_prune` controls cadence; the archive is also populated at the first opportunity and updated for an off-cadence final generation. |
| Legacy ga-select / `LegacySelectGA` | Retains the legacy energy window, operator odds, MaxMin selection, and archive pruning, but uses the shared preparation and generation lifecycle. | Force-field-relaxed, energy-ranked archive, up to `num_confs`. `score_method="lj"` uses Lennard-Jones values for breeding only; returned archive energies always come from force-field relaxation. |

The modern SimStack `GAConfig` exposes `ga`, `ga-min`, and `ga-select` through
`GAMode`. The legacy node is `run_ga_conformer_gen_legacy` with `GALegacyConfig`;
its stereo enumeration and SDF writing remain optional node adapters. Direct
callers can also use `generate_ga_conformers(..., mode="ga-select-legacy")`.

## Compatibility entry points

Use the consistently named classes `StandardGA`, `MinimizingGA`, `SelectGA`,
and `LegacySelectGA` for new code. `DiversityGA` and `LegacyDiversityGA` remain
class aliases. Existing wrappers remain available: `generate_ga_conformers`,
`generate_ga_min_conformers`, `generate_ga_select_conformers`, and
`generate_ga_select_legacy`. The node names and `GALegacyConfig` are unchanged,
so saved workflows continue to use their existing entry points.

`GenerationSnapshotGA` observes scored populations before selection and handles
rigid molecules as a one-generation search. It does not change the search policy.

## Evaluators

`optimization.lib.ga_evaluation.MoleculeEvaluator` defines two ordered batch
methods:

```python
score(molecules: list[Molecule]) -> list[Molecule]
optimize(molecules: list[Molecule], *, max_iters: int) -> list[Molecule]
```

Both return new molecules in input order, retaining atom order. `score` preserves
geometry; `optimize` returns the evaluated Cartesian geometry. Results must have
finite energies in `kcal/mol`. Backends are:

- `RDKitEvaluator` for MMFF94, MMFF94s, and UFF force fields.
- `DFTBEvaluator` for `molecular_qm_dftb.nodes.dftb_list_calculator`.
- `XTBEvaluator` for the xTB molecule-list nodes in `molecular_qm_psi4`.
- `CallableEvaluator` to adapt compatible batch functions.

DFTB and xTB adapters convert Hartree to kcal/mol and preserve the original
value as `energy_hartree`. Quantum evaluators require the configured SimStack
context and calculator runtime; their adapters are imported lazily. A supplied
`evaluator` takes precedence over `optimization_method`.

```python
from molecular_qm_search.optimization.ga_method import StandardGA

ga = StandardGA(
    initial_mol=molecule,
    node_runner=node_runner,
    optimization_method="XTB",
    backend_options={"level_of_theory": {"method": "gfn2", "charge": 0}},
    pop_size=20,
    generations=10,
)
conformers = ga.run()
```

`run_ga_conformer_gen(GAConfig(...))` publishes the result as
`node_runner.molecules` and shares energy, acceptance, diversity, and dihedral
diagnostics across the modern modes. The legacy node publishes these common
diagnostics as well as its legacy molecule properties and optional SDF file.
Quantum child nodes use the parent event loop while the synchronous GA runs in a
worker thread.

`db_treatment` controls rotatable double bonds: `ignore` drops them,
`180+step` adds 180 degrees to double-bond mutations, and `treat-as-single`
mutates them like single bonds. `rotatable_bond_min` and
`rotatable_bond_max` configure modern torsion discovery.

## Tests

Run `uv run --locked python -m pytest tests` to synchronize dependencies from
`uv.lock` before testing. Tests cover population generation, shared seed and
output contracts, modern and legacy GA paths, checkpoints, node dispatch,
generation inspection, evaluator contracts, and quantum energy conversion.
Quantum adapter tests use stub nodes; they do not launch DFTB+ or xTB binaries.

## Updating dependencies

Run `scripts\update_packages.ps1` from any working directory to upgrade the
locked revisions of `simstack` and the four molecular QM packages, sync the
environment, and regenerate the SimStack model and node tables for
`molecular_qm_search`. The script updates `uv.lock`, the uv-managed environment,
and the generated tables; it does not change the dependency source declarations
in `pyproject.toml`.

Table generation requires a configured SimStack project root; set
`SIMSTACK_PROJECT_ROOT` to a directory containing `simstack.toml` if this
checkout does not have one.
