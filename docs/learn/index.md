# Learn

One starting geometry is not always enough to describe the conformations a
molecule can adopt. This package generates and compares candidate geometries
for a supplied molecular structure. Start with the [Python quick start](../quick-start/python.md)
or the [SimStack quick start](../quick-start/simstack.md) when you want to run
one search now.

## Molecular input and conformer output

The first problem is getting a molecule into a search and understanding what
comes back. A `Molecule` carries atoms and their three-dimensional coordinates.
The search returns a `MoleculeList`: one molecule per retained geometry, with
energy and provenance properties where the selected search supplies them.

Both quick starts build a small butane geometry and return a readable list.
Next, learn how the search represents changes to that geometry.

## Geometry and torsions

Rotating a bond changes a molecule without changing its atom sequence. A
dihedral describes the angle around a bond using four atom indices. The search
discovers rotatable dihedrals from the input connectivity and applies changes
in degrees; a rigid molecule can still return a single result.

The [configuration reference](../reference/configuration.md#genetic-algorithm-settings)
defines double-bond handling and the lower and upper torsion bounds. The
[torsion scan node](../reference/nodes.md#scan_dihedral_steps) makes stepped
geometries for inspection; the [mutation node](../reference/nodes.md#optimize_mutated_dihedrals)
also relaxes its generated geometries with DFTB.

This geometry model unlocks several search policies.

## Search families

The problem is to explore different torsion arrangements without changing the
molecular input. The modern genetic-algorithm classes are [StandardGA](../reference/ga.md#standardga),
[MinimizingGA](../reference/ga.md#minimizingga), and [SelectGA](../reference/ga.md#selectga).
[DiversityGA](../reference/ga.md#diversityga) remains an alias for the selected
archive policy. The [legacy classes](../reference/ga.md#legacyselectga) preserve
the older ga-select policy when that behavior is required.

The [Voronoi node](../reference/nodes.md#run_voronoi_conformer_gen) chooses
crossover partners from weighted neighboring regions on the periodic torsion
space. Its settings live in [VoronoiConfig](../reference/models.md#voronoiconfig)
and the [Voronoi configuration section](../reference/configuration.md#voronoi-search-settings).

These families differ in how they evaluate and carry geometries. Learn that
distinction before choosing a backend.

## Scoring and optimization

An energy score answers how a geometry ranks under an evaluator. An
optimization changes the coordinates to find a lower-energy geometry. A score
does not imply that the returned geometry was optimized.

The standard GA minimizes its input during shared preparation, then scores the
search population without relaxing each returned member. The minimizing policy
optimizes candidates during the search. The selected policy scores candidates
while maintaining a separately relaxed archive. The legacy selected policy
can use Lennard-Jones values to breed, but its returned archive is relaxed with
the selected force field. The [GA entries](../reference/ga.md#standardga)
describe each result contract.

The [MoleculeEvaluator contract](../reference/ga.md#moleculeevaluator)
separates batch scoring from batch optimization. That distinction explains the
energy fields stored on each result.

## Energy units and provenance

Comparing results fails when numbers have no declared unit or source. GA
results store finite `energy` values in `kcal/mol`, an `energy_unit`, and an
`energy_provenance` value. A single-point score records `single_point_score`;
an optimized structure records `optimized_geometry`.

Quantum backends return Hartree values. The [DFTB evaluator](../reference/ga.md#dftbevaluator)
and [xTB evaluator](../reference/ga.md#xtbevaluator) convert the ranking energy
to `kcal/mol` and retain the original value as `energy_hartree`. The [comparison node](../reference/nodes.md#compare_optimization_methods)
also requires compatible energy units when it ranks pre-existing results.

## Backend requirements

The next decision is whether the calculation runs in process or submits a
calculator node. RDKit force fields run in process and power the Python quick
start. The [RDKit evaluator](../reference/ga.md#rdkitevaluator) supports MMFF94,
MMFF94s, and UFF.

xTB and DFTB use SimStack child nodes and need a configured project plus the
external calculator runtime. They are not required for either RDKit quick
start. See the [xTB](../reference/ga.md#xtbevaluator) and
[DFTB](../reference/ga.md#dftbevaluator) evaluator entries before selecting one.

This backend boundary determines how a workflow must be configured.

## Workflow configuration

A workflow node needs an input molecule, a mode, and backend settings. The
[SimStack quick start](../quick-start/simstack.md) calls the decorated
[run_ga_conformer_gen](../reference/nodes.md#run_ga_conformer_gen) node with
[GAConfig](../reference/models.md#gaconfig). The [GA settings](../reference/configuration.md#genetic-algorithm-settings)
and [Voronoi settings](../reference/configuration.md#voronoi-search-settings)
document defaults against their schemas.

Quantum calculators need a configured SimStack project and the matching
runtime. The [configuration reference](../reference/configuration.md#simstack-project-configuration)
explains `SIMSTACK_PROJECT_ROOT`; the RDKit path does not need it.

## Diagnostics and generation inspection

When a search looks surprising, its diagnostics show whether energies,
selection, torsion coverage, and diversity changed as expected. The modern GA
node publishes energy and acceptance charts, dihedral histograms, operator
statistics, and ranked energy rows. The [generation inspection node](../reference/nodes.md#inspect_ga_generations)
captures the first scored populations; its direct class is
[GenerationSnapshotGA](../reference/ga.md#generationsnapshotga).

Use the [node reference](../reference/nodes.md#run_ga_conformer_gen) for the
result fields and [Learn’s geometry concept](#geometry-and-torsions) for the
meaning of torsion diagnostics.

## Compatibility and migration

Changing a search policy can change both the selected structures and their
energy provenance. Keep the compatibility names when a saved workflow depends
on the older behavior, and migrate only when the algorithm change is intended.
The [migration Guide](../guides/legacy-migration.md) compares the modern and
legacy paths. The [compatibility exports](../reference/ga.md#diversityga)
remain available to existing Python callers.

## Stereochemistry and diastereomers

Some workflows must preserve a stereochemical assignment while changing
conformations. The [stereochemistry helpers](../reference/chemistry.md#detect_sr)
read R/S labels from three-dimensional structures, and
[generate_all_diastereomers](../reference/chemistry.md#generate_all_diastereomers)
builds separate variants for the legacy search. The legacy node can validate
its own returned conformers; its accepted options are in the
[legacy configuration](../reference/configuration.md#legacy-ga-settings).

## Comparing search methods

The question can also be which generator finds a low-energy geometry most
reliably. [compare_optimization_methods](../reference/nodes.md#compare_optimization_methods)
combines selected generators, optionally relaxes their conformers, and reports
energy ranking and structural coverage. Its generator and relaxation choices
are defined in [comparison settings](../reference/configuration.md#method-comparison-settings).

## Relaxing a GA population

An RDKit search can be followed by a higher-level calculator when the task
requires it. [ga_relax](../reference/nodes.md#ga_relax) submits the GA result to
xTB or DFTB and returns the relaxed `MoleculeList`; its conditional settings
are documented under [GA relaxation](../reference/configuration.md#ga-relaxation-settings).

## Harmonic ensembles

When the goal is a thermal sample near an optimized structure, a conformer
search is not the same task as sampling vibrational modes.
[harmonic_ensemble](../reference/nodes.md#harmonic_ensemble) optimizes a SMILES
input, requests a Psi4 frequency calculation, and samples a harmonic Wigner
distribution. It therefore needs a configured Psi4 runtime and the required
frequency result files.

## Delta-force learning

When a force-field or low-cost quantum result needs correction from a more
expensive calculation, the extra delta-force workflow pairs snapshots at two
QM levels, builds molecule-held-out train/validation/test files, trains MACE,
and reports energy and force errors. The registered steps are
[delta_force_label](../reference/nodes.md#delta_force_label),
[delta_force_dataset](../reference/nodes.md#delta_force_dataset),
[delta_force_train](../reference/nodes.md#delta_force_train), and
[delta_force_eval](../reference/nodes.md#delta_force_eval). Their input models
and defaults are described in [delta-force settings](../reference/configuration.md#delta-force-settings).
This workflow requires Psi4 for labeling and the MACE command-line runtime for
training and evaluation; it is separate from the RDKit conformer quick starts.

??? info "Optional: double-bond and restart details"

    The double-bond policies are `ignore`, `180+step`, and `treat-as-single`.
    The upper torsion bound must be greater than the lower bound. Restarted searches restore their saved
    prepared geometry instead of minimizing it again. The exact fields and
    defaults are in [GA settings](../reference/configuration.md#genetic-algorithm-settings).