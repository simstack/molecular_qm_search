from enum import Enum
from typing import Any, Dict

from odmantic import Field, Model, Reference
from simstack.models import simstack_model
from simstack.util.cleaned_json_schema import cleaned_json_schema
from simstack.util.generate_ui_schema import generate_ui_schema

from molecular_qm_models import Molecule


class GAOptimizationMethod(str, Enum):
    """Energy and geometry backend for the conformer GA.

    ``RDKIT/mmff`` is MMFF94. ``RDKIT/mmff94s`` and ``RDKIT/uff`` are the other
    RDKit force fields the evaluator can construct.
    """

    RDKIT_MMFF = "RDKIT/mmff"
    RDKIT_MMFF94S = "RDKIT/mmff94s"
    RDKIT_UFF = "RDKIT/uff"
    XTB = "XTB"
    DFTB = "DFTB"


class GAMode(str, Enum):
    """Which conformer search the GA node runs."""

    GA = "ga"
    GA_MIN = "ga-min"
    GA_SELECT = "ga-select"


class DoubleBondTreatment(str, Enum):
    """How rotatable double bonds enter the GA chromosome."""

    IGNORE = "ignore"
    STEP_180 = "180+step"
    TREAT_AS_SINGLE = "treat-as-single"


@simstack_model
class GAConfig(Model):
    # GA starts from a SimStack Molecule provided as the initial structure.
    field_name: str = "GAConfig"
    initial_molecule: Molecule = Reference()

    num_confs: int = 50
    seed: int = 1
    parallel_children: int = Field(
        0,
        title="Parallel children",
        description="RDKit force-field threads. 0 keeps RDKit's default. DFTB and xTB ignore it and evaluate each batch as one child node.",
    )
    mode: GAMode = Field(
        GAMode.GA,
        title="GA mode",
        description=(
            "ga scores every generation and optimizes the final population. "
            "ga-min optimizes every generation. "
            "ga-select scores while breeding and optimizes a diverse archive every n_prune generations."
        ),
    )
    pop_size: int = 100
    generations: int = 50
    mutation_rate: float = 0.2
    dihedral_interval: float = 30.0
    optimization_method: GAOptimizationMethod = Field(
        GAOptimizationMethod.RDKIT_MMFF,
        title="Optimization method",
    )
    backend_options: Dict[str, Any] = {}
    max_iters: int = 500
    smart_opt: bool = False
    n_prune: int = Field(
        10,
        title="Prune every",
        description=(
            "ga-select generations between archive optimizations. "
            "The archive also updates on the first generation and at the end of the run."
        ),
    )
    prune_rms_thresh: float = Field(
        20.0,
        title="Prune RMSD",
        description=(
            "Minimum dihedral RMSD in degrees between conformers that are both kept. "
            "Each generation scores new children and keeps the lower-energy conformer "
            "when one is closer than this to a parent or another child. "
            "Parents and surviving children are sorted by energy and cut at pop_size. "
            "The live population can grow back up to pop_size. "
            "The standard GA returns that population without UFF relaxation. "
            "num_confs caps the returned list of ga-min and ga-select."
        ),
    )
    heavy_atom_rmsd_thresh: float = Field(
        0.1,
        title="Heavy-atom RMSD",
        description=(
            "Minimum heavy-atom Kabsch RMSD in angstroms between conformers that are both kept. "
            "A higher-energy conformer is dropped when its non-hydrogen atoms superimpose "
            "closer than this, including when the dihedral RMSD is above the dihedral prune. "
            "This removes hydrogen rotations of an otherwise identical geometry."
        ),
    )
    db_treatment: DoubleBondTreatment = Field(
        DoubleBondTreatment.STEP_180,
        title="Double bond treatment",
        description=(
            "ignore drops double bonds. "
            "180+step adds 180 degrees to each double-bond mutation. "
            "treat-as-single mutates double bonds like single bonds."
        ),
    )
    match_double_bonds: bool = Field(
        True,
        title="Match double bonds",
        description="Include double bonds when the initial rotatable-bond list is built.",
    )
    rotatable_bond_min: float = Field(
        -180.0,
        title="Rotatable bond minimum",
        description="Lower dihedral bound in degrees for discovered rotatable bonds.",
    )
    rotatable_bond_max: float = Field(
        180.0,
        title="Rotatable bond maximum",
        description="Upper dihedral bound in degrees for discovered rotatable bonds.",
    )

    @classmethod
    def ui_schema(cls):
        ui = generate_ui_schema(cls)
        ui["field_name"] = {"ui:widget": "hidden"}
        return ui


@simstack_model
class GAConformerParameters(Model):
    """GA conformer-generation settings, without the starting molecule.

    ``compare_optimization_methods`` supplies the molecule. Field names and
    defaults match ``GAConfig`` aside from ``initial_molecule``.
    """

    field_name: str = "GAConformerParameters"
    num_confs: int = 50
    seed: int = 1
    parallel_children: int = Field(
        0,
        title="Parallel children",
        description="RDKit force-field threads. 0 keeps RDKit's default. DFTB and xTB ignore it and evaluate each batch as one child node.",
    )
    mode: GAMode = Field(
        GAMode.GA,
        title="GA mode",
        description=(
            "ga scores every generation and optimizes the final population. "
            "ga-min optimizes every generation. "
            "ga-select scores while breeding and optimizes a diverse archive every n_prune generations."
        ),
    )
    pop_size: int = 100
    generations: int = 50
    mutation_rate: float = 0.2
    dihedral_interval: float = 30.0
    optimization_method: GAOptimizationMethod = Field(
        GAOptimizationMethod.RDKIT_MMFF,
        title="Optimization method",
    )
    backend_options: Dict[str, Any] = {}
    max_iters: int = 500
    smart_opt: bool = False
    n_prune: int = Field(
        10,
        title="Prune every",
        description=(
            "ga-select generations between archive optimizations. "
            "The archive also updates on the first generation and at the end of the run."
        ),
    )
    prune_rms_thresh: float = Field(
        20.0,
        title="Prune RMSD",
        description=(
            "Minimum dihedral RMSD in degrees between conformers that are both kept. "
            "Each generation scores new children and keeps the lower-energy conformer "
            "when one is closer than this to a parent or another child. "
            "Parents and surviving children are sorted by energy and cut at pop_size. "
            "The live population can grow back up to pop_size. "
            "The standard GA returns that population without UFF relaxation. "
            "num_confs caps the returned list of ga-min and ga-select."
        ),
    )
    heavy_atom_rmsd_thresh: float = Field(
        0.1,
        title="Heavy-atom RMSD",
        description=(
            "Minimum heavy-atom Kabsch RMSD in angstroms between conformers that are both kept. "
            "A higher-energy conformer is dropped when its non-hydrogen atoms superimpose "
            "closer than this, including when the dihedral RMSD is above the dihedral prune. "
            "This removes hydrogen rotations of an otherwise identical geometry."
        ),
    )
    db_treatment: DoubleBondTreatment = Field(
        DoubleBondTreatment.STEP_180,
        title="Double bond treatment",
        description=(
            "ignore drops double bonds. "
            "180+step adds 180 degrees to each double-bond mutation. "
            "treat-as-single mutates double bonds like single bonds."
        ),
    )
    match_double_bonds: bool = Field(
        True,
        title="Match double bonds",
        description="Include double bonds when the initial rotatable-bond list is built.",
    )
    rotatable_bond_min: float = Field(
        -180.0,
        title="Rotatable bond minimum",
        description="Lower dihedral bound in degrees for discovered rotatable bonds.",
    )
    rotatable_bond_max: float = Field(
        180.0,
        title="Rotatable bond maximum",
        description="Upper dihedral bound in degrees for discovered rotatable bonds.",
    )

    @classmethod
    def json_schema(cls, recursive=True):
        schema = cleaned_json_schema(cls)
        schema["title"] = "GA conformer generation"
        return schema

    @classmethod
    def ui_schema(cls):
        ui = generate_ui_schema(cls)
        ui["field_name"] = {"ui:widget": "hidden"}
        return ui


class LegacyScoreMethod(str, Enum):
    """Breeding-loop score for the legacy ga-select port.

    Mirrors the simstack-crest engine ``--score {lj,ff}`` flag (v0.5.0). ``lj``
    is the historical pure Lennard-Jones clash energy, ``ff`` the full
    force-field single-point energy.
    """

    LJ = "lj"
    FF = "ff"


class LegacyForceField(str, Enum):
    """Force field the legacy ga-select port uses for energy and optimization."""

    MMFF = "mmff"
    UFF = "uff"


@simstack_model
class GALegacyConfig(Model):
    """Behavioral analogue of the simstack-crest energy node (ga-select only).

    Ports the old ``ConformerGenerationGAConfigEnergy`` surface
    (num_confs/pop_size/generations/mutation_rate/crossover_rate/dihedral_step/
    prune_rms/n_prune/seed/ff/max_iters/threads/validate_stereo/keep_rs/
    generate_all_diastereomers/dia_out_root) onto the new repo's molecule input
    contract: a single ``initial_molecule`` reference. ``score_method`` replaces
    the old node's ``lj_score_only`` boolean (lj is the legacy default; ff scores
    the breeding loop with the full force-field single-point energy, matching
    ``--score ff``). Only ga-select semantics are available; the ported engine is
    ``LegacyDiversityGA`` and the node is ``run_ga_conformer_gen_legacy``. See
    ``mastertask_port_updated_legacy_node.md`` for the decisions.
    """

    field_name: str = "GALegacyConfig"
    initial_molecule: Molecule = Reference()

    num_confs: int = Field(
        50,
        title="Number of conformers",
        description="Maximum number of archive conformers written (maps to --n).",
    )
    seed: int = Field(
        42,
        title="Seed",
        description="Random seed (maps to --seed; defaults to 42 like the old GA node).",
    )
    pop_size: int = Field(
        100,
        title="Population size",
        description="GA population size (maps to --pop-size).",
    )
    generations: int = Field(
        50,
        title="Generations",
        description="Number of GA generations (maps to --gens).",
    )
    mutation_rate: float = Field(
        0.2,
        title="Mutation rate",
        description="Per-child mutation probability when no crossover is drawn (maps to --mut-rate).",
    )
    crossover_rate: float = Field(
        0.5,
        title="Crossover rate",
        description="Per-child crossover probability during reproduction (maps to --cross-rate).",
    )
    dihedral_interval: float = Field(
        30.0,
        title="Dihedral step",
        description="Max dihedral mutation step in degrees (maps to --dihedral-step).",
    )
    forcefield: LegacyForceField = Field(
        LegacyForceField.MMFF,
        title="Force field",
        description="Force field for single-point scores and archive relaxation (maps to --ff).",
    )
    max_iters: int = Field(
        500,
        title="Max iterations",
        description="Force-field optimization iterations for the archive prune (maps to --max-iters).",
    )
    threads: int = Field(
        4,
        title="Threads",
        description="Force-field worker threads (maps to --threads). 0 keeps RDKit's default.",
    )
    score_method: LegacyScoreMethod = Field(
        LegacyScoreMethod.LJ,
        title="Score method",
        description=(
            "lj scores the ga-select breeding loop with the legacy pure-LJ clash "
            "energy (engine --score lj, the historical behavior). ff scores with the "
            "full force-field single-point energy (engine --score ff)."
        ),
    )
    db_treatment: DoubleBondTreatment = Field(
        DoubleBondTreatment.STEP_180,
        title="Double bond treatment",
        description="ignore, 180+step, or treat-as-single behavior for double-bond dihedrals.",
    )
    prune_rms: float = Field(
        0.1,
        title="Prune RMS",
        description=(
            "RMSD prune threshold in angströms for the ga-select archive "
            "(maps to --prune-rms; the legacy prune rescales values below 2.0 Å "
            "by 150 to degrees)."
        ),
    )
    n_prune: int = Field(
        10,
        title="Prune every",
        description="Optimize and prune the archive every n_prune generations (maps to --n-prune).",
    )
    validate_stereo: bool = Field(
        False,
        title="Validate stereochemistry",
        description="Re-verify every returned conformer against its own 3D R/S assignment.",
    )
    keep_rs: str = Field(
        "",
        title="Keep R/S",
        description=(
            "Optional ordered R/S string (e.g. 'RS') restricting which diastereomers "
            "run and which conformers are kept."
        ),
    )
    generate_all_diastereomers: bool = Field(
        False,
        title="All diastereomers",
        description="Run the GA once per diastereomer of the input structure.",
    )
    dia_out_root: str = Field(
        "ga_diastereomers",
        title="Diastereomer output folder",
        description="Root output folder for per-diastereomer labeled SDF files.",
    )
    out: str = Field(
        "ga_conformers.sdf",
        title="Output SDF",
        description="Output SDF path for the returned conformers (attached as a FileStack).",
    )
    max_centers: int = Field(
        8,
        title="Max stereocenters",
        description="Safety limit on enumerated stereocenters for generate_all_diastereomers.",
    )

    @classmethod
    def ui_schema(cls):
        ui = generate_ui_schema(cls)
        ui["field_name"] = {"ui:widget": "hidden"}
        return ui

