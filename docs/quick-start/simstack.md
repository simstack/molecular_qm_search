# Run a conformer node in SimStack

Submit the RDKit-backed conformer node from a configured SimStack project and
read its `MoleculeList` result. The node uses RDKit in process; xTB and DFTB
are not required.

## Before you start

Use Python 3.12, Git, and `uv`. Install the checkout with its locked Git-sourced
dependencies, and configure a SimStack project with a reachable database and
local runner. Set `SIMSTACK_PROJECT_ROOT` to the directory containing that
project's `simstack.toml`.

```powershell
git clone https://github.com/simstack/molecular_qm_search.git
Set-Location molecular_qm_search
uv python install 3.12
uv sync --locked
$env:SIMSTACK_PROJECT_ROOT = 'C:\path\to\configured-simstack-project'
```

This example uses [workflow configuration](../learn/index.md#workflow-configuration)
and submits [run_ga_conformer_gen](../reference/nodes.md#run_ga_conformer_gen)
with [GAConfig](../reference/models.md#gaconfig). It does not
call `__wrapped__`; it submits the decorated SimStack node.

## Submit the node

Run this from the configured project context. The code initializes the
SimStack context, submits a small RDKit search, and prints the returned
conformers.

```powershell
uv run --locked python .\docs\examples\simstack_quick_start.py
```

The shared geometry helper is included from its source file.

```python
--8<-- "examples/example_molecule.py"
```

The complete submission script is included from its source file. A
configured local runner is required to execute it; this repository's stubbed
node tests do not verify an end-to-end SimStack submission.

```python
--8<-- "examples/simstack_quick_start.py"
```