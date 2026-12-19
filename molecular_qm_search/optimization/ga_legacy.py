"""Legacy ga-select conformer-generation node (behavioral analogue of the
simstack-crest energy node).

This node runs the ported ``generate_ga_select_legacy`` /
``generate_all_diastereomers_legacy`` engines on the new molecule types and
returns the results with the legacy property layout (``energy`` kcal/mol,
``energy_method``, ``rank``, ``conf_id``, ``diastereomer``) plus an SDF output
file in the old layout (``ENERGY_KCAL_MOL`` / ``RANK`` / ``CONF_ID`` /
``DIASTEREOMER``), exactly like ``generate_conformers_ga_generalized_energy``
did. It is deliberately separate from ``run_ga_conformer_gen`` (see
``mastertask_port_updated_legacy_node.md`` decisions D2/D6).
"""
from __future__ import annotations

import asyncio
import copy
from pathlib import Path

from simstack.core.node import node
from simstack.core.simstack_result import SimstackResult

from molecular_qm_models import Molecule, MoleculeList
from molecular_qm_util import molecule_to_rdkit

from molecular_qm_search.optimization.legacy_ga import generate_ga_select_legacy
from molecular_qm_search.optimization.legacy_ga_diastereomers import (
    generate_all_diastereomers_legacy,
    write_diastereomer_sdf_legacy,
)
from molecular_qm_search.optimization.models.ga_models import GALegacyConfig

__all__ = ["run_ga_conformer_gen_legacy"]


def _legacy_kwargs(config: GALegacyConfig) -> dict:
    keep_rs = str(config.keep_rs or "").strip()
    return {
        "num_confs": config.num_confs,
        "pop_size": config.pop_size,
        "generations": config.generations,
        "mutation_rate": config.mutation_rate,
        "crossover_rate": config.crossover_rate,
        "dihedral_interval": config.dihedral_interval,
        "seed": config.seed,
        "forcefield": config.forcefield.value,
        "max_iters": config.max_iters,
        "threads": config.threads,
        "score_method": config.score_method.value,
        "n_prune": config.n_prune,
        "prune_rms": config.prune_rms,
        "db_treatment": config.db_treatment.value,
        "validate_stereo": config.validate_stereo,
        "keep_rs": tuple(keep_rs) if keep_rs else None,
    }


def _write_molecules_sdf(molecules: list[Molecule], out_path: str) -> Path:
    """Write molecules with the legacy SDF property layout."""
    from rdkit import Chem as _Chem

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = _Chem.SDWriter(str(out))
    try:
        for rank, molecule in enumerate(molecules, start=1):
            rdkit_mol = _Chem.Mol(molecule_to_rdkit(molecule))
            energy = float(molecule.properties["energy"])
            label = str(molecule.properties.get("diastereomer", ""))
            rdkit_mol.SetProp("_Name", f"{label} conf{rank:02d} E={energy:.4f} kcal/mol")
            rdkit_mol.SetProp("DIASTEREOMER", label)
            rdkit_mol.SetProp("RANK", str(rank))
            rdkit_mol.SetProp("CONF_ID", str(molecule.properties.get("conf_id", 0)))
            rdkit_mol.SetProp("ENERGY_KCAL_MOL", f"{energy:.8f}")
            writer.write(rdkit_mol, confId=0)
    finally:
        writer.close()
    return out

@node
async def run_ga_conformer_gen_legacy(config: GALegacyConfig, **kwargs) -> SimstackResult:
    """Generate conformers with the ported legacy ga-select engine.

    Behavioral analogue of the simstack-crest
    ``generate_conformers_ga_generalized_energy`` node: the old ga-select
    (DiversityGA) algorithm - including the pure-LJ or force-field
    single-point breeding score (``score_method``), the ``n_prune`` archive
    relaxation, the diastereomer enumeration (``generate_all_diastereomers``)
    and ``validate_stereo`` / ``keep_rs`` - running on the new ``Molecule``
    types. The shared lifecycle publishes the same charts, tables, and diagnostics
    as the modern node; stereo enumeration and SDF writing remain legacy adapters.

    Raises:
        ValueError: missing or empty initial molecule

    SimstackResult:
        molecules (MoleculeList): Archive sorted by energy, with properties
            ``energy`` (kcal/mol), ``energy_unit``, ``energy_provenance``,
            ``energy_method`` (\"ff\"), ``rank``,
            ``conf_id`` and ``diastereomer`` (label, empty for achiral).
    """
    node_runner = kwargs.get("node_runner")
    if config.initial_molecule is None or not config.initial_molecule.atoms:
        raise ValueError("GALegacyConfig must provide an initial_molecule with atoms.")

    start_message = "Starting legacy ga-select conformer generation."
    if hasattr(node_runner, "info"):
        node_runner.info(start_message)

    ga_kwargs = _legacy_kwargs(config)
    ga_kwargs["node_runner"] = node_runner
    ga_kwargs["artifact_loop"] = asyncio.get_running_loop()

    if config.generate_all_diastereomers:
        results = await asyncio.to_thread(
            generate_all_diastereomers_legacy,
            config.initial_molecule,
            out_root=config.dia_out_root,
            max_centers=config.max_centers,
            **ga_kwargs,
        )
        molecules = [
            copy.deepcopy(m) for result in results for m in result.conformers
        ]
    else:
        molecules = await asyncio.to_thread(
            generate_ga_select_legacy, config.initial_molecule, **ga_kwargs
        )

    molecules.sort(key=lambda m: float(m.properties["energy"]))

    item = MoleculeList()
    for molecule in molecules:
        item.add_molecule(molecule)
    node_runner.molecules = item

    if config.out:
        out_path = Path(config.out)
        try:
            if config.generate_all_diastereomers:
                write_diastereomer_sdf_legacy(
                    results, out_path, top_n=config.num_confs
                )
            else:
                _write_molecules_sdf(molecules, str(out_path))
            if hasattr(node_runner, "files"):
                from simstack.models.files import FileStack

                node_runner.files.append(
                    FileStack.from_local_file(
                        str(out_path), in_memory=True, is_hashable=True,
                        secure_source=True,
                    )
                )
            node_runner.info(f"Generated {out_path}")
        except Exception as exc:  # file output must not hide a successful search
            node_runner.warning(f"Could not write {config.out}: {exc}")

    return node_runner.succeed()

