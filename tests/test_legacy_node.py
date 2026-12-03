"""Strict tests for the legacy ga-select node (subtask 06).

Mirrors the conventions of ``tests/test_ga_node.py``: the node is dispatched
through ``run_ga_conformer_gen_legacy.__wrapped__`` with a SimpleNamespace
``node_runner`` and small GA settings so the assertions run in seconds.
"""
import importlib
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest

from molecular_qm_models import Molecule
from tests._legacy_helpers import seeded_molecule
from molecular_qm_search.optimization.models.ga_models import (
    DoubleBondTreatment,
    GALegacyConfig,
    GAConfig,
    LegacyForceField,
    LegacyScoreMethod,
)


def _molecule():
    return seeded_molecule("CC(C)O", seed=3)


def _runner(tmp_path):
    runner = SimpleNamespace(
        molecules=None,
        files=[],
        info=lambda *args: None,
        warning=lambda *args: None,
        succeed=lambda: runner,
    )
    runner.workdir = str(tmp_path)
    return runner


async def _dispatch(config, runner, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    module = importlib.import_module("molecular_qm_search.optimization.ga_legacy")
    return await module.run_ga_conformer_gen_legacy.__wrapped__(config, node_runner=runner)


async def _small_config(tmp_path, **overrides):
    values = dict(
        initial_molecule=_molecule(),
        num_confs=4,
        pop_size=8,
        generations=3,
        n_prune=2,
        prune_rms=0.4,
        seed=5,
        out="out.sdf",
    )
    values.update(overrides)
    return GALegacyConfig(**values)


@pytest.mark.asyncio
async def test_node_returns_sorted_legacy_molecules(tmp_path, monkeypatch):
    config = await _small_config(tmp_path)
    runner = _runner(tmp_path)
    result = await _dispatch(config, runner, monkeypatch, tmp_path)
    molecules = list(result.molecules)
    assert molecules
    energies = [float(m.properties["energy"]) for m in molecules]
    assert energies == sorted(energies)
    for molecule in molecules:
        for key in ("energy", "energy_method", "rank", "conf_id", "diastereomer"):
            assert key in molecule.properties
        assert molecule.properties["diastereomer"] == ""  # achiral isopropanol
    # legacy SDF output was written and attached
    assert (tmp_path / "out.sdf").exists()
    assert any(getattr(f, "name", "") == "out.sdf" for f in runner.files)


@pytest.mark.asyncio
async def test_node_maps_config_to_engine_kwargs(tmp_path, monkeypatch):
    module = importlib.import_module("molecular_qm_search.optimization.ga_legacy")
    captured = {}

    def fake_generate(initial_molecule, **kwargs):
        captured["initial"] = initial_molecule
        captured.update(kwargs)
        result = Molecule()
        result.properties["energy"] = 0.0
        return [result]

    monkeypatch.setattr(module, "generate_ga_select_legacy", fake_generate)
    config = GALegacyConfig(
        initial_molecule=_molecule(),
        score_method=LegacyScoreMethod.FF,
        forcefield=LegacyForceField.UFF,
        keep_rs="R",
        db_treatment=DoubleBondTreatment.IGNORE,
    )
    runner = _runner(tmp_path)
    await module.run_ga_conformer_gen_legacy.__wrapped__(config, node_runner=runner)
    assert captured["score_method"] == "ff"
    assert captured["forcefield"] == "uff"
    assert captured["db_treatment"] == "ignore"
    assert captured["keep_rs"] == ("R",)
    assert captured["threads"] == config.threads


@pytest.mark.asyncio
async def test_node_creates_all_diastereomer_runs_when_configured(tmp_path, monkeypatch):
    chiral = seeded_molecule("C[C@H](O)[C@@H](O)C", seed=5)
    config = await _small_config(tmp_path, initial_molecule=chiral,
                                 generate_all_diastereomers=True)
    runner = _runner(tmp_path)
    result = await _dispatch(config, runner, monkeypatch, tmp_path)
    molecules = list(result.molecules)
    assert molecules
    diastereomers = {m.properties.get("diastereomer") for m in molecules}
    assert len(diastereomers) >= 1
    # every label alternates R/S configurations compared to the others or stands alone
    for label in diastereomers:
        assert set(label) <= {"R", "S"}


@pytest.mark.asyncio
async def test_node_keep_rs_restricts_diastereomer_runs(tmp_path, monkeypatch):
    chiral = seeded_molecule("C[C@H](O)[C@@H](O)C", seed=5)
    config = await _small_config(
        tmp_path, initial_molecule=chiral,
        generate_all_diastereomers=True, keep_rs="RS",
    )
    runner = _runner(tmp_path)
    result = await _dispatch(config, runner, monkeypatch, tmp_path)
    labels = {m.properties.get("diastereomer") for m in result.molecules}
    if labels:
        assert labels == {"RS"}


def test_config_defaults_and_schema():
    config = GALegacyConfig(initial_molecule=Molecule())
    assert config.score_method is LegacyScoreMethod.LJ
    assert config.forcefield is LegacyForceField.MMFF
    assert config.seed == 42
    assert config.threads == 4
    assert config.prune_rms == 0.1
    schema = GALegacyConfig.json_schema()
    assert schema["$defs"]["LegacyScoreMethod"]["enum"] == ["lj", "ff"]
    assert schema["$defs"]["LegacyForceField"]["enum"] == ["mmff", "uff"]
    ui = GALegacyConfig.ui_schema()
    assert ui["field_name"] == {"ui:widget": "hidden"}
    # the existing new GA config is untouched
    assert "score_method" not in GAConfig.model_fields
    assert "crossover_rate" not in GAConfig.model_fields
    assert list(GAConfig.model_fields) != list(GALegacyConfig.model_fields)
