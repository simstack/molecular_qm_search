# Molecular QM search

Python 3.12 package and SimStack plugin for molecular conformer searches and
related geometry workflows. The supported developer installation is the
repository checkout synchronized with the locked `uv.lock`; molecular-QM
dependencies come from Git sources. There is no standalone PyPI installation
path.

Start with the [developer documentation](docs/index.md), then choose the
[Python quick start](docs/quick-start/python.md) or
[SimStack quick start](docs/quick-start/simstack.md). The RDKit paths do not
need xTB or DFTB. Quantum calculator nodes require a configured SimStack project
and the selected external calculator runtime.

## Shared GA lifecycle

The shared preparation, restart, geometry, and output contracts are described
in [Learn](docs/learn/index.md#scoring-and-optimization). The hand-written
[GA Reference](docs/reference/ga.md) lists each class and compatibility entry.

## Search modes

The policies differ in scoring, optimization, and archive behavior. Learn the
distinction in [Search families](docs/learn/index.md#search-families), then use
the [Python quick start](docs/quick-start/python.md) or
[SimStack quick start](docs/quick-start/simstack.md).

## Compatibility entry points

Keep or migrate names according to the [legacy migration Guide](docs/guides/legacy-migration.md).
The Reference lists the [modern and legacy entries](docs/reference/ga.md) and
[registered nodes and models](docs/reference/nodes.md).

## Evaluators

RDKit force fields run in process. xTB and DFTB use SimStack child nodes and
require their external calculator runtimes. See [backend requirements in
Learn](docs/learn/index.md#backend-requirements) and the [evaluator Reference](docs/reference/ga.md#moleculeevaluator)
for the energy contract and adapter behavior.

## Tests

Run `uv run --locked python -m pytest tests` to synchronize dependencies from
`uv.lock` before testing. Tests cover search policies, output contracts,
checkpoints, evaluator behavior, and node dispatch. Quantum adapter tests use
stub nodes; they do not launch DFTB+ or xTB binaries. Build the documentation
with `uv run --locked --group docs mkdocs build --strict`.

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
