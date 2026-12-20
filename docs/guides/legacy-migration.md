# Migrate from the legacy GA node

Keep the legacy node when a saved workflow depends on its ga-select selection,
score, archive, or stereochemistry behavior. Use the modern node for the
current `ga`, `ga-min`, or `ga-select` modes.

## What this assumes

The choices below use the [search-family concepts](../learn/index.md#search-families),
[scoring and optimization](../learn/index.md#scoring-and-optimization), and
[energy provenance](../learn/index.md#energy-units-and-provenance).

## Choose whether to keep or change the workflow

1. Keep [run_ga_conformer_gen_legacy](../reference/nodes.md#run_ga_conformer_gen_legacy)
   and [GALegacyConfig](../reference/models.md#galegacyconfig) when you need the
   compatibility node for existing workflows.
2. Keep the legacy search class when direct Python code relies on its
   selection policy. [LegacySelectGA](../reference/ga.md#legacyselectga) and
   its [LegacyDiversityGA alias](../reference/ga.md#legacydiversityga) remain
   supported.
3. Choose the modern node only when changing the search policy is intended.
   [run_ga_conformer_gen](../reference/nodes.md#run_ga_conformer_gen) accepts
   [GAConfig](../reference/models.md#gaconfig), which offers the modern modes.
4. For direct callers that dispatch by mode, keep
   [generate_ga_conformers](../reference/ga.md#generate_ga_conformers) and its
   legacy mode when you need that compatibility behavior. The separately named
   [generate_ga_select_legacy](../reference/ga.md#generate_ga_select_legacy)
   remains available as well.

## Keep the compatibility contract explicit

The legacy node accepts one 3D `Molecule` through its `initial_molecule`
reference. It does not restore the former SMILES/file/XYZ input adapters. Its
legacy score and result-property behavior is described in the
[legacy node entry](../reference/nodes.md#run_ga_conformer_gen_legacy); set
configuration values from the [legacy settings table](../reference/configuration.md#legacy-ga-settings).

The [porting record](https://github.com/simstack/molecular_qm_search/blob/main/tasks/mastertask_port_updated_legacy_node.md) marks
the ORCA multi-job wrapper as a plan, not an implemented workflow. Do not treat
it as an available node.

## Check the migrated workflow

Run the workflow with the RDKit backend first if the goal is only to compare
the new input/output contract. Select xTB or DFTB only when the project has the
matching calculator runtime. Compare the returned `MoleculeList` properties
and SDF output against the contracts in the legacy Reference entry rather than
assuming the modern node has identical results.