# subtask_legacy_port_01 — setup, branch, baseline

## Plan

- Read: `mastertask_port_updated_legacy_node.md` (written just now).
- Create branch `feature/legacy-ga-select-port` from `main` (done).
- Establish the working/test environment:
  - `uv sync --dev` from the repo root (git sources: `molecular_qm_models`,
    `molecular_qm_util`, `molecular_qm_dftb`, `molecular_qm_psi4`,
    `simstack` @ `fix-node-submission-logic`). uv cache relocated to
    `/home_w/dullinger/tmp/uv-cache` (symlinked from `~/.cache/uv`) because `/` is
    out of space. Venv `.venv` lives in the repo (on `/home_w`).
- Baseline checks before any code change: clone the working tree on the branch,
  confirm the pre-existing test suite runs (the collection currently fails without
  `molecular_qm_dftb`, which the uv env will provide).
- Commit 1: branch + this doc + mastertask.

## Result

- Branch created from `main` (`2bb40c0`), committed docs baseline `5a32772`.
- Environment: `uv sync --dev` completed; sister packages from github remote.
  `../uv.lock` upgraded `molecular_qm_util` 0.4.0 (pinned `19f8104`) → 0.5.3
  (HEAD `d5b3606`); the pinned commit lacked `get_rotatable_bonds` /
  `evaluate_molecules_rdkit` exports that the repo's own GA code imports
  (the cause of 10 pre-existing test failures). uv cache relocated to
  `/home_w/dullinger/tmp/uv-cache` (symlinked) because `/` ran out of space.
- Baseline pytest: `133 passed / 8 failed` after the util upgrade; all 8
  remaining failures are missing-`../data/test1.xyz` fixture errors (present on
  `main` too; they are not related to this port).
