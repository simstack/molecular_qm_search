# Run a conformer search from Python

Run the standalone genetic algorithm with RDKit and print each conformer's
finite energy in `kcal/mol`. This path does not need a configured SimStack
project or an external calculator runtime.

## Before you start

Use Python 3.12, Git, and `uv`. The package and its molecular-QM dependencies
come from the locked repository checkout; there is no standalone PyPI install.

```powershell
git clone https://github.com/simstack/molecular_qm_search.git
Set-Location molecular_qm_search
uv python install 3.12
uv sync --locked
```

The example uses [molecular input and conformer output](../learn/index.md#molecular-input-and-conformer-output)
and [StandardGA](../reference/ga.md#standardga) with the RDKit mode listed in
[GAOptimizationMethod](../reference/ga.md#gaoptimizationmethod).

## Run the search

The checked source constructs a small four-carbon geometry, runs an RDKit
force-field calculation, and prints its results.

```powershell
uv run --locked python .\docs\examples\python_quick_start.py
```

The geometry helper is included from its source file.

```python
--8<-- "examples/example_molecule.py"
```

The complete search script is included from its source file.

```python
--8<-- "examples/python_quick_start.py"
```