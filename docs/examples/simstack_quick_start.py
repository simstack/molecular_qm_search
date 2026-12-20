import asyncio
import os
from math import isfinite

from example_molecule import example_molecule
from molecular_qm_search.optimization.ga import run_ga_conformer_gen
from molecular_qm_search.optimization.models.ga_models import (
    GAConfig,
    GAOptimizationMethod,
    GAMode,
)
from simstack.core.context import context


async def main() -> None:
    project_root = os.environ.get("SIMSTACK_PROJECT_ROOT")
    if not project_root:
        raise RuntimeError("Set SIMSTACK_PROJECT_ROOT to a configured SimStack project")
    await context.initialize(project_root=project_root)

    result = await run_ga_conformer_gen(
        GAConfig(
            initial_molecule=example_molecule(),
            mode=GAMode.GA,
            optimization_method=GAOptimizationMethod.RDKIT_MMFF,
            pop_size=4,
            num_confs=4,
            generations=0,
            seed=42,
            max_iters=100,
            parallel_children=1,
        )
    )
    conformers = list(result.molecules)
    if not conformers:
        raise RuntimeError("The node returned no conformers")

    print(f"Found {len(conformers)} conformers")
    for rank, conformer in enumerate(conformers, start=1):
        energy = float(conformer.properties["energy"])
        if not isfinite(energy):
            raise ValueError(f"Conformer {rank} has a non-finite energy")
        if conformer.properties["energy_unit"] != "kcal/mol":
            raise ValueError(f"Conformer {rank} has an unexpected energy unit")
        print(f"{rank}: {energy:.4f} kcal/mol")


if __name__ == "__main__":
    asyncio.run(main())