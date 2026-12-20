# Stereochemistry and diastereomer exports

These helpers operate either on an RDKit molecule or at the `Molecule`
conversion boundary. They describe the stereochemistry operations used by the
[Learn stereochemistry concept](../learn/index.md#stereochemistry-and-diastereomers).

## detect_SR
<!-- export: molecular_qm_search.optimization.stereochemistry.detect_SR -->

```text
detect_SR(mol: Chem.Mol) -> List[Tuple[int, str]]
```

Reads tetrahedral R/S labels from a 3D RDKit structure and returns
`(atom_index, label)` pairs. Potential but unassignable centers use `?`. A
molecule without a 3D conformer raises `ValueError`.

See [stereochemistry and diastereomers in Learn](../learn/index.md#stereochemistry-and-diastereomers).

## detect_SR_molecule
<!-- export: molecular_qm_search.optimization.stereochemistry.detect_SR_molecule -->

```text
detect_SR_molecule(molecule: Molecule) -> List[Tuple[int, str]]
```

Converts a `Molecule` to RDKit form and returns the same indexed labels as
[detect_SR](#detect_sr). Atom indices are preserved.

See [stereochemistry and diastereomers in Learn](../learn/index.md#stereochemistry-and-diastereomers).

## rs_assignment_for_centers
<!-- export: molecular_qm_search.optimization.stereochemistry.rs_assignment_for_centers -->

```text
rs_assignment_for_centers(mol: Chem.Mol, center_indices: Sequence[int]) -> Tuple[str, ...]
```

Returns R/S labels in the supplied center-index order. A requested index that
is not assigned returns `?`.

See [stereochemistry and diastereomers in Learn](../learn/index.md#stereochemistry-and-diastereomers).

## rs_assignment_for_molecule
<!-- export: molecular_qm_search.optimization.stereochemistry.rs_assignment_for_molecule -->

```text
rs_assignment_for_molecule(molecule: Molecule, center_indices: Sequence[int]) -> Tuple[str, ...]
```

`Molecule` boundary for [rs_assignment_for_centers](#rs_assignment_for_centers).

See [stereochemistry and diastereomers in Learn](../learn/index.md#stereochemistry-and-diastereomers).

## rs_values
<!-- export: molecular_qm_search.optimization.stereochemistry.rs_values -->

```text
rs_values(centers: Sequence[Tuple[int, str]]) -> Tuple[str, ...]
```

Extracts labels in the order of `detect_SR` output, preserving `?` values.

See [stereochemistry and diastereomers in Learn](../learn/index.md#stereochemistry-and-diastereomers).

## switch_configuration_at_center
<!-- export: molecular_qm_search.optimization.stereochemistry.switch_configuration_at_center -->

```text
switch_configuration_at_center(mol: Chem.Mol, index_of_stereocenter: int, optimize: bool = False, forcefield: str = 'mmff', max_iters: int = 500) -> Chem.Mol
```

Returns a copy with the selected center's R/S assignment inverted. The input
must have a 3D conformer and the index must be an assigned tetrahedral center.
`optimize=True` performs force-field cleanup; `forcefield="mmff"` selects
MMFF94 and other values use UFF. Invalid centers or geometry that cannot be
swapped raise `ValueError` or `RuntimeError`.

See [stereochemistry and diastereomers in Learn](../learn/index.md#stereochemistry-and-diastereomers).

## switch_configuration_molecule
<!-- export: molecular_qm_search.optimization.stereochemistry.switch_configuration_molecule -->

```text
switch_configuration_molecule(molecule: Molecule, index_of_stereocenter: int) -> Molecule
```

Converts to RDKit form, inverts the selected center without force-field
optimization, and converts the result back to a `Molecule`.

See [stereochemistry and diastereomers in Learn](../learn/index.md#stereochemistry-and-diastereomers).

## classify_pair
<!-- export: molecular_qm_search.optimization.stereochemistry.classify_pair -->

```text
classify_pair(rs_a: Sequence[str], rs_b: Sequence[str]) -> str
```

Returns `identical`, `enantiomer`, or `diastereomer` for two equal-length R/S
sequences. Invalid labels raise `ValueError`; incompatible sequence types
raise `TypeError`.

See [stereochemistry and diastereomers in Learn](../learn/index.md#stereochemistry-and-diastereomers).

## is_enantiomer
<!-- export: molecular_qm_search.optimization.stereochemistry.is_enantiomer -->

```text
is_enantiomer(list_of_RS_values: Sequence[Sequence[str]]) -> List[List[str]]
```

Returns a triangular pairwise relationship matrix, not a boolean. Each cell is
`identical`, `enantiomer`, or `diastereomer`, following the input sequence
order. Invalid or differently sized configurations raise `ValueError`.

See [stereochemistry and diastereomers in Learn](../learn/index.md#stereochemistry-and-diastereomers).

## filter_enantiomer_duplicates
<!-- export: molecular_qm_search.optimization.stereochemistry.filter_enantiomer_duplicates -->

```text
filter_enantiomer_duplicates(list_of_RS_values: Sequence[Sequence[str]]) -> List[Tuple[str, ...]]
```

Keeps the first configuration from each identical/enantiomer pair and returns
tuples in original order. It does not merge diastereomers.

See [stereochemistry and diastereomers in Learn](../learn/index.md#stereochemistry-and-diastereomers).

## filter_molecules_by_stereo
<!-- export: molecular_qm_search.optimization.stereochemistry.filter_molecules_by_stereo -->

```text
filter_molecules_by_stereo(ranked: Sequence[Molecule], template_molecule: Molecule, expected: Optional[Sequence[str]] = None) -> List[Molecule]
```

Keeps conformers whose own 3D assignment matches the expected sequence. When
`expected` is omitted, the template's assignment is used. Achiral templates
pass all conformers; a mismatched number of labels raises `ValueError`.

See [stereochemistry and diastereomers in Learn](../learn/index.md#stereochemistry-and-diastereomers).

## DiastereomerResult
<!-- export: molecular_qm_search.optimization.ga_diastereomers.DiastereomerResult -->

```text
DiastereomerResult(rs_assignment: Sequence[str], atom_indices: Sequence[int], conformers: Sequence[Molecule])
```

Record for one generated stereochemical assignment. It stores the ordered R/S
assignment, source center indices, and that assignment's conformers.

See [stereochemistry and diastereomers in Learn](../learn/index.md#stereochemistry-and-diastereomers).

## generate_all_diastereomers
<!-- export: molecular_qm_search.optimization.ga_diastereomers.generate_all_diastereomers -->

```text
generate_all_diastereomers(initial_molecule: Molecule, out_root: str = 'ga_diastereomers', max_centers: int = 8, **ga_kwargs) -> List[DiastereomerResult]
```

Builds unique stereochemical variants, filters enantiomer duplicates, and runs
the legacy selected search for each retained assignment. An achiral input
produces one result. More than `max_centers` raises `ValueError` to prevent an
unexpected exponential number of searches.

See [stereochemistry and diastereomers in Learn](../learn/index.md#stereochemistry-and-diastereomers)
and [legacy settings](configuration.md#legacy-ga-settings).

## write_diastereomer_sdf
<!-- export: molecular_qm_search.optimization.ga_diastereomers.write_diastereomer_sdf -->

```text
write_diastereomer_sdf(results: Sequence[DiastereomerResult], out_path: Path, top_n: Optional[int] = 20) -> None
```

Writes a labeled SDF containing up to `top_n` conformers per assignment. Each
record has `DIASTEREOMER`, `RANK`, `CONF_ID`, and `ENERGY_KCAL_MOL` properties;
`top_n=None` writes every conformer.

See [stereochemistry and diastereomers in Learn](../learn/index.md#stereochemistry-and-diastereomers).