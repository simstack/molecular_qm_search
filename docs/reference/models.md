# Registered SimStack models

Each model is registered for SimStack configuration or data exchange. Its
fields, defaults, and conditional validators live in the
[configuration reference](configuration.md).

## GAConfig
<!-- export: molecular_qm_search.optimization.models.ga_models.GAConfig -->

```text
class GAConfig(Model)
```

Modern GA configuration model. It requires `initial_molecule`; its modes,
evaluator settings, defaults, and validation rules are listed under
[genetic-algorithm settings](configuration.md#genetic-algorithm-settings).

See [workflow configuration in Learn](../learn/index.md#workflow-configuration).

## GAConformerParameters
<!-- export: molecular_qm_search.optimization.models.ga_models.GAConformerParameters -->

```text
class GAConformerParameters(Model)
```

GA options without an input molecule. The method-comparison workflow supplies
the starting structure. Its defaults match the GA configuration fields
documented in [genetic-algorithm settings](configuration.md#genetic-algorithm-settings).

See [comparing search methods in Learn](../learn/index.md#comparing-search-methods).

## GALegacyConfig
<!-- export: molecular_qm_search.optimization.models.ga_models.GALegacyConfig -->

```text
class GALegacyConfig(Model)
```

Legacy ga-select settings on the current molecule input contract. It requires
`initial_molecule` and preserves legacy score, archive, stereo, and output
options; see [legacy GA settings](configuration.md#legacy-ga-settings).

See [compatibility and migration in Learn](../learn/index.md#compatibility-and-migration).

## VoronoiConfig
<!-- export: molecular_qm_search.optimization.models.voronoi_models.VoronoiConfig -->

```text
class VoronoiConfig(Model)
```

Input model for the weighted dihedral-neighbor workflow. `initial_molecule` is
required. Search and Voronoi-specific defaults are listed in
[Voronoi search settings](configuration.md#voronoi-search-settings).

See [search families in Learn](../learn/index.md#search-families).

## XTBListCalculatorParameters
<!-- export: molecular_qm_search.optimization.compare_optimization_methods.XTBListCalculatorParameters -->

```text
class XTBListCalculatorParameters(Model)
```

xTB list-calculator options without a molecule list. The comparison node
supplies generated conformers. See [method-comparison settings](configuration.md#method-comparison-settings).

See [comparing search methods in Learn](../learn/index.md#comparing-search-methods).

## CompareConformers
<!-- export: molecular_qm_search.optimization.compare_optimization_methods.CompareConformers -->

```text
class CompareConformers(Model)
```

Selects conformer generators, input source, final relaxation, and comparison
thresholds. Its validators require the input and settings for selected
generators and calculators. See [method-comparison settings](configuration.md#method-comparison-settings).

See [comparing search methods in Learn](../learn/index.md#comparing-search-methods).

## XTBOptimizerParameters
<!-- export: molecular_qm_search.optimization.ga_relax.XTBOptimizerParameters -->

```text
class XTBOptimizerParameters(Model)
```

xTB list-optimization settings for the GA relaxation workflow. The GA node
supplies the molecule list and always requests optimization. See
[GA-relaxation settings](configuration.md#ga-relaxation-settings).

See [relaxing a GA population in Learn](../learn/index.md#relaxing-a-ga-population).

## GARelaxInput
<!-- export: molecular_qm_search.optimization.ga_relax.GARelaxInput -->

```text
class GARelaxInput(Model)
```

Combines modern GA settings with a selected xTB or DFTB relaxer. Validation
requires the GA model and parameters for the selected optimizer. See
[GA-relaxation settings](configuration.md#ga-relaxation-settings).

See [relaxing a GA population in Learn](../learn/index.md#relaxing-a-ga-population).

## DeltaForceDatasetInput
<!-- export: molecular_qm_search.extra.delta_force_learning.DeltaForceDatasetInput -->

```text
class DeltaForceDatasetInput(Model)
```

Selects paired QM templates and molecule-level data splits for delta-force
training. Both templates must be gradient-enabled single-point inputs. See
[delta-force settings](configuration.md#delta-force-settings).

See [delta-force learning in Learn](../learn/index.md#delta-force-learning).

## MaceTrainInput
<!-- export: molecular_qm_search.extra.delta_force_learning.MaceTrainInput -->

```text
class MaceTrainInput(Model)
```

Selects train/validation files and MACE hyperparameters. `use_e0s` controls
whether the optional `e0s` value is accepted. See
[delta-force settings](configuration.md#delta-force-settings).

See [delta-force learning in Learn](../learn/index.md#delta-force-learning).

## MaceEvalInput
<!-- export: molecular_qm_search.extra.delta_force_learning.MaceEvalInput -->

```text
class MaceEvalInput(Model)
```

References the trained checkpoint and held-out test file used by the MACE
evaluation node. See [delta-force settings](configuration.md#delta-force-settings).

See [delta-force learning in Learn](../learn/index.md#delta-force-learning).

## HarmonicEnsembleInput
<!-- export: molecular_qm_search.extra.harmonic_ensemble.HarmonicEnsembleInput -->

```text
class HarmonicEnsembleInput(Model)
```

Supplies SMILES, a QM template, conformer count, temperature, and random seed
for harmonic sampling. All fields are required; see
[harmonic-ensemble settings](configuration.md#harmonic-ensemble-settings).

See [harmonic ensembles in Learn](../learn/index.md#harmonic-ensembles).