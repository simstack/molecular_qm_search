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

Filled in after commit.
