import logging
from math import isfinite

from example_molecule import example_molecule
from molecular_qm_search.optimization.ga_method import StandardGA
from molecular_qm_search.optimization.models.ga_models import GAOptimizationMethod


def main() -> None:
    search = StandardGA(
        initial_mol=example_molecule(),
        node_runner=logging.getLogger("molecular-qm-search-example"),
        pop_size=4,
        num_confs=4,
        generations=0,
        seed=42,
        max_iters=100,
        parallel_children=1,
        optimization_method=GAOptimizationMethod.RDKIT_MMFF,
    )
    conformers = list(search.run())
    if not conformers:
        raise RuntimeError("The search returned no conformers")

    print(f"Found {len(conformers)} conformers")
    for rank, conformer in enumerate(conformers, start=1):
        energy = float(conformer.properties["energy"])
        if not isfinite(energy):
            raise ValueError(f"Conformer {rank} has a non-finite energy")
        if conformer.properties["energy_unit"] != "kcal/mol":
            raise ValueError(f"Conformer {rank} has an unexpected energy unit")
        print(f"{rank}: {energy:.4f} kcal/mol")


if __name__ == "__main__":
    main()