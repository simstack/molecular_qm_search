"""Deterministic test helpers for the legacy ga-select tests.

``smiles_to_molecule`` embeds with an unseeded ETKDG call, which is flaky in
tests (rarely no conformer -> empty Molecule). This helper embeds with a fixed
random seed so every test molecule is reproducible.
"""
from rdkit import Chem
from rdkit.Chem import AllChem

from molecular_qm_models import Molecule


def seeded_molecule(smiles: str, seed: int = 1) -> Molecule:
    """Build a deterministically embedded Molecule from a SMILES string."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    if AllChem.EmbedMolecule(mol, params) != 0:
        raise RuntimeError(f"EmbedMolecule failed for {smiles!r}")
    return Molecule.from_sdf(Chem.MolToMolBlock(mol))
