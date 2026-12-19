# subtask_legacy_port_04 — stereochemistry + diastereomer orchestration

## Plan

Read: mastertask D5, old `stereochemistry.py` (all ~633 lines) and
`ga_diastereomers.py` (all ~360 lines).

New module `../molecular_qm_search/optimization/legacy_stereochemistry.py`:

- Vendored verbatim RDKit-domain helpers from the old engine: `_get_3d_mol`,
  `detect_SR`, `rs_assignment_for_centers`, `rs_values`, `_get_atom_label`,
  `_attached_fragment`, `_rotation_mapping`, `_swap_two_substituents`,
  `switch_configuration_at_center`, `REL_*`, `_validate_rs_config`,
  `_invert_rs`, `classify_pair`, `is_enantiomer`,
  `filter_enantiomer_duplicates`.
- Molecule-boundary API (converts with `molecular_qm_util.molecule_to_rdkit` /
  `rdkit_to_molecule`, atom indices stay identical): `detect_SR_molecule`,
  `switch_configuration_molecule`, `rs_assignment_for_molecule`,
  `filter_molecules_by_stereo` (analogue of the old
  `filter_ranked_conformers_by_stereo` over a Molecule list).

New module `../molecular_qm_search/optimization/legacy_ga_diastereomers.py`:

- `DiastereomerLegacyResult` (rs_assignment, atom_indices, conformers
  Molecule list, workdir).
- `generate_all_diastereomers_legacy(initial_molecule, **ga_kwargs)` — same
  enumeration as old `generate_all_diastereomers`: centros detected on the 3D
  input, ``2**N`` permutations built via the switch, canonical-isomeric-SMILES
  meso dedupe, enantiomer-pair filtering, optional `keep_rs` restriction,
  achiral → single run, `max_centers` guard. Each run calls the ported
  `generate_ga_select_legacy` **in-process** (no per-run working dirs; the
  legacy engine has no per-run output files).
- `write_diastereomer_sdf_legacy(results, out_path, top_n)` — SDL labeled with
  DIASTEREOMER / RANK / CONF_ID / ENERGY_KCAL_MOL (old layout).

## Result

`legacy_stereochemistry.py` vendors the old RDKit-domain logic verbatim
(detect_SR, switch_configuration_at_center with fragment swap + verification,
classify_pair/is_enantiomer/filter_enantiomer_duplicates) with Molecule-boundary
wrappers (`detect_SR_molecule`, `switch_configuration_molecule`,
`rs_assignment_for_molecule`, `filter_molecules_by_stereo`). One porting fix:
`_get_3d_mol` removed the `Chem.Conformer(conf)` copy constructor (MemoryError
on rdkit 2024.3.2) in favor of `RemoveConformer`-only trimming.
`legacy_ga_diastereomers.py` implements the old enumeration (2**N variants,
meso dedupe by canonical isomeric SMILES, enantiomer-pair filter, keep_rs
restriction, max_centers guard, achiral single run) plus the legacy labeled
`write_diastereomer_sdf_legacy`. Smoke: (S)-2-butanol → 1 run; meso
(C[C@H](O)[C@@H](O)C) → 2 runs {RR,RS}, SR dropped as meso-identical.
