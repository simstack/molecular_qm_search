from rdkit import Chem
from rdkit.Chem import AllChem

from molecular_qm_models import Molecule


def example_molecule() -> Molecule:
    molecule = Chem.AddHs(Chem.MolFromSmiles("CCCC"))
    embedding = AllChem.ETKDG()
    embedding.randomSeed = 42
    if AllChem.EmbedMolecule(molecule, embedding) != 0:
        raise RuntimeError("RDKit could not embed the example butane geometry")
    return Molecule.from_sdf(Chem.MolToMolBlock(molecule))