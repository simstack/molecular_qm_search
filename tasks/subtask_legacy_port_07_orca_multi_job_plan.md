# subtask_legacy_port_07 — ORCA multi-job plan (port mapping, not implemented)

## Plan (approved scope: ga-select port + write the ORCA multi-job plan)

Reference sources read: old `many_orca_jobs_from_smiles.py`
(`many_orca_jobs_from_single_xyz_cluster_and_gather`, lines 1952-2433), old
`orca.py` (`orca_jinja` at 1591), new `molecular_qm_orca/orca.py`
(`@node orca(qm_input: QMInput)`).

### What the old node does

1. **GA conformers**: `await generate_conformers_ga_generalized(conf_config)` →
   `MoleculeList` (the generalized GA node; our analogon in the new repo is
   `run_ga_conformer_gen` / the legacy port `run_ga_conformer_gen_legacy`).
2. **Fan-out**: for every conformer build a per-molecule `QMInput`
   (`molecule=conformer` + all fields copied from a molecule-free `dummy_qm_input`
   template), then `asyncio.gather(*orca_jinja(qm_input, ...))` (or the
   no-restart variant).
3. **Gather**: each job returns a `SimstackResult` with `.orca_result`
   (`QMResult`); collect `final_structure` + `final_energy`.
4. **Cluster/gather outputs**: cluster by `energy_delta_ev` + `rmsd_delta_angstrom`
   (`cluster_and_write_for_smiles`) → `selected_structures` (MoleculeList),
   `cluster_structures_per_cluster`, `clustered_struct_files` /
   `selected_struct_files` (FileStacks).

### Target mapping onto the new stack

| old component | new component |
|---|---|
| `generate_conformers_ga_generalized` / `..._energy` | `run_ga_conformer_gen` (new) **or** `run_ga_conformer_gen_legacy` (this branch) |
| `orca_jinja` / `orca_jinja_no_restart_from_gbw` | `molecular_qm_orca.orca` (`@node`, runs one `QMInput` job per child; already retries without restart on failure) |
| `QMInput` (old `applications.electronic_structure`) | `molecular_qm_models.QMInput` (new-repo types) — **blocker**: `molecular_qm_orca.orca` currently imports `QMInput` from the old `applications.electronic_structure`; port the orca node's input handling to `molecular_qm_models` types (or add a thin adapter) before wiring |
| `QMResult.final_structure` / `.final_energy` | `molecular_qm_models.QMResult` (from `molecular_qm_orca.lib.qm_result_from_orca.from_orca_output`) |
| `cluster_and_write_for_smiles` (`orca_rmsd_clustering.py`) | port to the new `Molecule` type (molecular_qm_models has `diversity_analysis`/`prune_conformers`; a small energy+RMSD clustering helper is needed) |
| `many_orca_jobs_from_single_xyz_cluster_and_gather` wrapper | new node, e.g. `run_ga_conformer_gen_legacy_many_orca_jobs` in `molecular_qm_search` (GA + fan-out + gather + cluster) |

### Proposed wrapper-node shape (future work)

```
config: GALegacyConfig            # legacy ga-select (single or all diastereomers)
        + QMInput template        # molecule-free; molecule filled per conformer
        + energy_delta_ev         # FloatData-style config field
        + rmsd_delta_angstrom
        + restart_from_gbw_allowed: bool
```

- Run `generate_all_diastereomers_legacy` / `generate_ga_select_legacy`
  (in-process, as in `run_ga_conformer_gen_legacy`).
- Build one `QMInput(molecule=conformer, **template)` per conformer and
  `asyncio.gather(*[orca(qm_input, **node_kwargs) ...])`.
- Collect `orca_result` (`QMResult`); build MoleculeList of `final_structure`s
  with `final_energy`.
- Cluster (energy + RMSD), attach `selected_structures`, per-cluster lists and
  FileStacks.
- Determinism is inherited from the GA (seeded) + a fixed cluster order.

### Repository/dependency changes required (future)

- `molecular_qm_search/pyproject.toml`: add
  `molecular_qm_orca = { git = "https://github.com/simstack/molecular_qm_orca.git" }`
  (and the models/psi4/dftb sisters are already deps).
- `molecular_qm_orca`: switch `QMInput`/`QMResult` imports from
  `applications.electronic_structure` to `molecular_qm_models`.
- New tests under `../tests` marked `integration` (needs the ORCA container), plus
  unit tests for the fan-out/gather mapping with a stub `orca` node and for the
  RMSD/energy clustering helper.

### Open decisions

- Placing the wrapper in `molecular_qm_search` (user's preferred "core node of
  the new simstack core based repo") vs. in the simstack-model repo next to
  `molecular_qm_orca`. Recommended: `molecular_qm_search` so the GA + fan-out
  live together, keeping `molecular_qm_orca` container-agnostic.
- Whether the *existing* `run_ga_conformer_gen` should get a light
  ``legacy-ga-select`` selector (hinted by the user). Per decision D6 this
  branch does NOT touch `GAConfig`; a follow-up could add an optional
  `ga_variant` enum if a single-entry integration is preferred.

## Result

Plan written; no ORCA wrapper code in this pass (scope of this branch).
