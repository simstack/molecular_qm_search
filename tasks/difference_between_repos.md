# Differences between `simstack-crest` (old) and `molecular_qm_search` (new) — GA conformer search

**Date:** 2026-01-12 (updated 2026-03-12: v0.4.0 engine + duplicated energy node in
`simstack-crest` — FF-energy reporting and stereocenter validation, see §6.; v0.5.0
engine — switchable ga-select breeding score `--score {lj,ff}`, see §3.1, §5 and §6.)
**Topic:** differences in the `ga-select` and `ga-min` functionality, the flags and their
functionality, and a parameter-level comparison of the two example configuration
documents (the established `conf_config` GA-Select set vs. the new `GAConfig` GA-MIN set).

## 1. Scope

Two sibling implementations of the same *dihedral genetic algorithm* (GA) conformer
search are compared:

| | `simstack-crest` (old / established) | `molecular_qm_search` (new) |
|---|---|---|
| Repo | `/home_w/dullinger/confgen/simstack-crest` — **branch `bond-aware-approach`**, HEAD `eadc422` (see §1.1 for the branch caveat) | `/home_w/dullinger/confgen/molecular_qm_search` (HEAD `2bb40c0`) |
| How it is run | CLI inside the `simstack-crest` apptainer image; simstack-workflows call it through `generate_conformers_ga_generalized` (`../../simstack_model_for_production_alternative/simstack-model/.../conformer_generation/conformer_generation.py`), which builds a `run_ga.py` command line | Native SimStack node `run_ga_conformer_gen(config: GAConfig)` in `../molecular_qm_search/optimization/ga.py` |
| CLI entry point | `run_ga.py --smiles|--xyz_inp|--sdf_inp --mode {ga,ga-min,ga-select} ...` | n/a (node, no CLI) |
| GA engine | `conformer_generator/ga_conformers.py` (`BaseGA`, `StandardGA`, `MinimizingGA`, `DiversityGA`) | `optimization/ga_method.py` (same class names) + `optimization/ga_population.py` + `optimization/lib/ga_evaluation.py` |
| Molecule representation | RDKit `Chem.Mol` (`RankedConformer` dataclass), 3D built from SMILES (ETKDGv3, OpenBabel fallback) or read from `--xyz_inp`/`--sdf_inp` | `molecular_qm_models.Molecule` / `MoleculeList` / `InternalCoordinatesList` — different molecule definition, as noted, **not** a functional difference |
| Evaluation backends | RDKit **MMFF94 or UFF only** (`--ff {mmff,uff}`) | `optimization_method`: `RDKIT/mmff` (MMFF94), `RDKIT/mmff94s`, `RDKIT/uff`, and **quantum** `XTB` / `DFTB` (submitted as SimStack child nodes); `backend_options` |
| Output | File based: `--out` SDF/XYZ, diversity plots, `conformers-####.xyz`, `ga_state.pkl`, per-diastereomer dirs | `node_runner.molecules` (`MoleculeList`) plus Chart/Tables artifacts added to the node runner |

The two GA modes (and `ga`) share much of the skeleton (same class names, same
`run()` → `selection()` → `post_generation_hook()` → `finalize()` shape, same
`ga_state.pkl` checkpoint file, same E/Z `db_treatment` options), but the
evolutionary strategy, scoring function of `ga-select`, the units of the prune
parameter, and the exposed configuration fields differ substantially.

## 1.1 Branch state of the `simstack-crest` comparison — `bond-aware-approach`, not `main`

The checked-out `simstack-crest` working copy analyzed for this document is on
branch **`bond-aware-approach`** (HEAD `eadc422`,
`origin/bond-aware-approach`), **not** on `main` (`origin/main` is at
`ad3bf04`). This is the version that was in the working tree / is built into
the apptainer image used by the current workflows. The branch caveat is
documented here because the two branches *do* differ in CLI surface and
output, even though the GA core is not affected:

- **GA core is identical in both branches.** `git diff origin/main HEAD`
  shows **no changes** in `conformer_generator/ga_conformers.py` and
  `conformer_generator/prune_conformers.py`. All findings in this document
  about the `ga` / `ga-min` / `ga-select` *algorithms* (LJ scoring of
  `ga-select`, 20 % elitism, MMFF usage only in setup + archive hook,
  `prune_conformers` Å→dihedral conversion, `finalize()` behaviour, …)
  therefore apply to **both** `main` and `bond-aware-approach`.
- **Branch-specific additions (only present on `bond-aware-approach`):**
  - CLI flags `--generate-all-diastereomers` and `--dia-out-root` in
    `run_ga.py` plus the new modules
    `conformer_generator/ga_diastereomers.py` and
    `conformer_generator/stereochemistry.py` (R/S detection/inversion,
    per-diastereomer GA orchestration).
  - `conformer_generator/models.py`: adds the `DiastereomerResult` dataclass
    (`RankedConformer` itself is unchanged).
  - `conformer_generator/write_ranked_sdf.py`: `label`/`DIASTEREOMER`/
    `RANK` SDF properties and readable entry titles (cosmetic output change);
    `conformer_generator/__init__.py` re-exports the new modules; `../README.md`
    documents the diastereomer feature.
  - The GA parameter plumbing in `run_ga.py` was refactored into
    `ga_call_kwargs` when the diastereomer path was added; the kwargs passed
    to the GA functions are identical in both branches.
- **Working-tree note:** `conformer_generator/input_validation.py`
  (`validate_ga_sources`, imported by `ga_conformers.py`) is an **untracked
  file** (present in the working tree that the image is built from, but not
  committed to either branch). It is required by the GA code in both
  branches.


## 2. Mode-by-mode functional differences

### 2.1 `ga` (StandardGA)

| Aspect | old (`simstack-crest`) | new (`molecular_qm_search`) |
|---|---|---|
| Input preparation | `setup()` embeds a 3D structure from SMILES (ETKDGv3, seed, OpenBabel fallback) or loads `--sdf_inp`/`--xyz_inp`; always runs **one** FF minimization of the input | Requires an already-3D `initial_molecule` (Reference). `run()` minimizes the input geometry with the selected evaluator **10 times** (`attempts=10, require_improvement=True`) before the first generation and logs every attempt |
| Initial population | Exactly `pop_size`: the input dihedrals + `pop_size-1` uniformly random permutations (`uniform(-180,180)` per dihedral) | A **single seed conformer** (the minimized input geometry). The population grows only through breeding |
| Scoring during breeding | Single-point force-field energy (MMFF94/UFF, no optimization) of the full `pop_size` population each generation | `evaluator.score()` on newly proposed children only (parents carry their energy). Same concept, but μ+λ breeding below |
| Selection / breeding | **Generational with 20 % elitism**: sort by energy, keep top `int(0.2·pop_size)` as parents, refill to `pop_size` with crossover (prob `cross_rate`), mutation (prob `mut_rate`), or **copy**. Population is always exactly `pop_size` | **(μ+λ)-style carry-over**: all parents are carried, up to `pop_size` children are proposed (mutation with prob `mutation_rate`, otherwise single-point crossover; **no copy operator**), children are scored, parents+children are combined, made unique (dihedral-RMSD *and* heavy-atom-RMSD prune), energy-sorted and cut at `pop_size` |
| Finalization | Re-scores last population, takes top `pop_size`, runs a **full FF optimization** (`max_iters`) per conformer, prunes at cart. `0.1 Å` (≈ 15° dihedral RMSD), aligns all to the lowest-energy structure, returns ≤ `n` | **No final relaxation**: returns the last scored population as-is (single-point energies), up to `pop_size` conformers; `num_confs` does **not** cap `ga` in the new implementation |
| Returned count | capped at `n` (`num_confs`) | up to `pop_size` (`num_confs` ignored for `ga`) |

### 2.2 `ga-min` (MinimizingGA)

| Aspect | old (`simstack-crest`) | new (`molecular_qm_search`) |
|---|---|---|
| Per-generation relaxation | Every member of the (exactly `pop_size`) population is re-built from its chromosome and **fully FF-optimized** (`max_iters`) in each generation; the relaxed dihedrals are written back into the chromosome | Parents keep their relaxed geometry (`self.relaxed` cache); each generation only the **newly proposed children** are optimized (`evaluator.optimize(..., max_iters)`). Overlap-check (VDW) and force-field-gradient checks may discard children |
| `smart_opt` (early discard) | Partial optimization with `max_iters/10`, linear-regression model (`de_initial`, `e_initial` → predicted `e_final`), discard if predicted final energy > `best_energy_seen + 1.0` | Same SmartOptimizer class (only applies in `ga-min`); first scores all, partially relaxes (`max_iters//10`), asks `should_discard`, and fully relaxes only the kept subset |
| Finalization | `finalize()` **re-optimizes** the final population again (inherits `BaseGA.finalize`), prunes at cart. `0.1 Å` (≈ 15° dihedral RMSD), aligns, returns ≤ `n` | Returns the **carried relaxed structures** (no re-optimization), ranked by energy and pruned by `prune_rms_thresh` (dihedral °) + `heavy_atom_rmsd_thresh` (Å), capped at `num_confs` |
| Energy basis | RDKit MMFF94/UFF only | The selected evaluator (RDKit FF / DFTB / xTB), always converted to kcal/mol; `max_iters` is the optimizer budget for all backends |

**Overall:** `ga-min` is the "optimize-everything" mode in both repos and behaves
similarly in spirit. The main differences are the μ+λ cum carry-over breeding
(parents are *not* re-optimized in the new version), the broader backend choice
(incl. DFTB/xTB), and the fact that the new version **never re-relaxes the final
population** (the old version re-optimized once more in `finalize()`).

### 2.3 `ga-select` (DiversityGA)

| Aspect | old (`simstack-crest`) | new (`molecular_qm_search`) |
|---|---|---|
| Scoring during breeding | **A custom Lennard-Jones potential** (`calculate_lj_energy`, VDW radii, ε=0.1) over Cartesian coordinates — *not* a force-field energy. This is true **even when `--ff mmff`/`ff: "mmff"` is set**: `DiversityGA.evaluate_population()` never references `self.forcefield`. With `ff: mmff`, MMFF94 is only used (1) for the one-time input relaxation in `BaseGA.setup()` and (2) for the archive optimization every `n_prune` generations in `post_generation_hook()` — the energies reported in the final `best_stored`/output file are therefore MMFF, but the breeding selection itself is LJ-scored | Single-point energy of the selected evaluator (`evaluator.score()`), e.g. MMFF/MMFF94s/UFF/DFTB/xTB |
| Energy window | Keep conformers with `energy ≤ min + 0.1·|min|` (on the LJ score) | Same rule `min_energy + 0.1·|min_energy|` but on the evaluator energy |
| Diversity selection | Generates a **2× population** from the accepted window and keeps **50 % by an explicit greedy MaxMin** on the pairwise dihedral-RMSD matrix (adds the individual farthest from the already selected set) | Uses the generic μ+λ selection: combine carried survivors + up to `pop_size` scored children, prune duplicates by `prune_rms_thresh` (dihedral °) and `heavy_atom_rmsd_thresh` (Å, Kabsch), energy-sort, cut at `pop_size`. `get_pairwise_rmsd_scores` is used for *statistics/plots* and no explicit MaxMin subsetting is performed in the implementation |
| Archive updates (`n_prune`) | Every `n_prune` generations the current population is FF-optimized (`smart_opt` **honoured**) and merged into `best_stored`, pruned with `prune_conformers(..., prune_rms)` (Å, internally ≈ 15° dihedral per 0.1 Å), snapshot written as `conformers-####.xyz` | Every `n_prune` generations **and additionally on the first generation and at the end** (if the last generation is not a prune generation) the current population is optimized with `evaluator.optimize()` (**`smart_opt` is ignored**) and merged into the `best_stored` archive, ranked/pruned by the two RMSD thresholds, snapshot written as `conformers-####.xyz` |
| Returned population | The pruned `best_stored` archive (≤ `n`) | The ranked `best_stored` archive (≤ `num_confs`) |
| Plots | `rmsd_evolution.png/csv`, `ga_rmsd_debug/dihedral_pca_gen_XXXX.png/csv` | Same plots, plus live `diversity_chart` (PCA of pairwise dihedral RMSD) and per-dihedral histograms published as artifacts |

**Overall:** this is the mode with the largest behavioural change:
1. The breeding **score function is no longer Lennard-Jones** but the selected
   evaluator's single-point energy.
2. The selection is no longer "double-then-MaxMin-half" but the shared μ+λ
   carry-over selection with dihedral + heavy-atom uniqueness pruning.
3. `smart_opt` is no longer honoured by `ga-select` (only `ga-min` uses it).
4. The archive also updates on the first generation and at the very end.


## 3. Flags / parameters and their functionality

### 3.1 CLI flags (`run_ga.py`, old) → `GAConfig` fields (new)

| Old CLI flag / old config key | Default (old) | Function in old | New field | Default (new) | Function / differences in new |
|---|---|---|---|---|---|
| `--mode` / `method` | `ga` (node default `ga-select`) | GA mode selector (`ga`, `ga-min`, `ga-select`) | `mode` (`GAMode` enum) | `ga` | Same three modes; new default is `ga` |
| `--n` / `n` | `50` | Number of conformers to generate; caps returned conformers in **all** modes; also the `top_n` written to `--out` | `num_confs` | `50` | Caps the returned list for `ga-min` and `ga-select` **only**; `ga` returns the full last population (up to `pop_size`) |
| `--pop-size` / `pop_size` | `100` | Population size, kept **exactly** `pop_size` every generation | `pop_size` | `100` | **Maximum** live population: search starts from 1 seed conformer and grows toward `pop_size` |
| `--gens` / `gens` | `50` | Number of generations | `generations` | `50` | Same loop `gen 0 .. generations` (both run `generations+1` iterations) |
| `--mut-rate` / `mut_rate` | `0.2` | Probability that a child is a single-dihedral mutation | `mutation_rate` | `0.2` | Same; also **sets the crossover probability** (see next row) |
| `--cross-rate` / `cross_rate` | `0.5` | Independent probability that a child is a 1-point crossover; remaining ~30 % are **copies** | — (removed) | — | **No independent crossover-rate and no copy operator.** Crossover probability = `1 - mutation_rate`. `mutation_rate = 0` ⇒ all crossover (requires ≥ 2 parents) |
| `--dihedral-step` / `dihedral_step` | `30.0` | Max ±perturbation (degrees) per mutated dihedral | `dihedral_interval` | `30.0` | Same meaning; under `db_treatment = 180+step` both add `+180°` to double-bond deltas |
| `--prune-rms` / `prune_rms` | `0.1` | RMSD prune threshold **in Å** (only `ga-select`): `prune_conformers` converts values < 2.0 Å to dihedral degrees `×150` ⇒ `0.1 Å ≈ 15°` dihedral RMSD, applied to the archive | `prune_rms_thresh` | `20.0` | **Semantics and units changed:** a real **dihedral RMSD in degrees**, used by **all three modes** in *every* generation (child proposals closer than this to a kept conformer are dropped/replaced; also ranking of archives). **Do not copy the old number** (`0.1` would mean 0.1°) |
| — (new) | — | — | `heavy_atom_rmsd_thresh` | `0.1` Å | New: minimum heavy-atom **Kabsch RMSD in Å** between conformers that are both kept (removes e.g. pure H-rotations). This is the closest new counterpart of the old cartesian `prune_rms` value |
| `--n-prune` / `n_prune` | `10` | `ga-select`: optimize + archive the population every `n_prune` generations | `n_prune` | `10` | Same (ga-select only). New additionally archives on the first generation and at the end |
| `--seed` / `seed` | `1` (node default `42`) | Seeds `random.seed`/`np.random.seed` globally and the ETKDGv3 embedding (`randomSeed`) | `seed` | `1` | New keeps a private `random.Random(seed)` in `PopulationGenerator`; no global seeding; no embedding seeding (input already 3D) |
| `--ff` / `ff` | `mmff` | RDKit FF used for scoring/optimization: `mmff` (MMFF94) or `uff` | `optimization_method` | `RDKIT/mmff` | Enum: `RDKIT/mmff` (MMFF94), `RDKIT/mmff94s` (MMFF94s), `RDKIT/uff`, `XTB`, `DFTB`. Quantum backends are SimStack child nodes |
| — (new) | — | — | `backend_options` | `{}` | Passed to `DftbInput` / `XTBInput` for the quantum backends (e.g. `{"level_of_theory": {"method": "gfn2", "charge": 0}}`); ignored by RDKit |
| `--max-iters` / `max_iters` | `500` | Maximization iterations per FF minimization | `max_iters` | `500` | Same; becomes the optimizer budget also for xTB/DFTB child nodes |
| `--smart-opt` / `smart_opt` | off | ML-based early discard; used by `ga-min` **and** `ga-select` (archive) | `smart_opt` | `False` | Same algorithm, but only `ga-min` uses it (ga-select archive ignores it) |
| `--threads` / `threads` | `0` | `ThreadPoolExecutor` workers for FF evaluation (`0` ⇒ `cpu_count()//2`); also ETKDG `numThreads` | `parallel_children` | `0` | RDKit FF thread count (`0` = RDKit default). **Ignored** by DFTB/xTB (each batch is one child node) |
| `--restart` / `restart` | off | Resume from `ga_state.pkl` (permissive load) | — (not in `GAConfig`) | — | `BaseGA` still implements checkpoint/restart (stricter: checkpoints must contain energies, history, relaxed geometries), but the node config does **not** expose it ⇒ node runs always start fresh |
| `--profile` / `profile` | off (node default `True`) | CPU timing profile printout | — (not in `GAConfig`) | — | Removed from the node config (`BaseGA.profile` defaults `False`) |
| `--db_treatment` / `db_treatment` | `180+step` | Double-bond handling: `ignore`, `180+step`, `treat-as-single` | `db_treatment` (`DoubleBondTreatment` enum) | `180+step` | Same three options and same mutation effect |
| `--score` (v0.5.0) | `lj` | In-GA-loop scoring of `ga-select`: `lj` = legacy pure Lennard-Jones clash energy (default, backwards compatible), `ff` = full force-field single-point energy (new; mirrors the new ga-select's energy contract). Ignored by `ga`/`ga-min` (they always score with the FF). The duplicated `_energy` node passes `--score ff` for `ga-select` unless its `lj_score_only` checkbox is set | — (no field) | — | New `ga-select` always scores with the evaluator single-point energy; the old repo (since v0.5.0) can now *match* that by passing `--score ff` |
| `--out` / `out` | `ga_conformers.sdf` | Output SDF or XYZ file | — (no field) | — | No file config; results are returned as `node_runner.molecules` + chart/table artifacts |
| — (new) | — | — | `match_double_bonds` | `True` | Include double bonds during rotatable-bond discovery (`molecular_qm_util.get_rotatable_bonds`) |
| — (new) | — | — | `rotatable_bond_min` / `rotatable_bond_max` | `-180` / `180` | Bounds (degrees) of the discovered rotatable dihedrals |

Input sources: old accepts `--smiles`, `--xyz_inp`, `--sdf_inp` (exactly one, enforced
by `validate_ga_sources`); the old node additionally supports `use_file_upload` /
`uploaded_file` / `uploaded_file_path`. The new `GAConfig` takes a single
`initial_molecule: Molecule = Reference()` — the 3D structure must already exist
(produced by upstream SimStack nodes); SMILES→3D embedding is no longer inside the GA.


## 4. The two example configuration documents compared

### 4.1 Established (current workflows), `field_name: "conf_config"` — **GA-SELECT**

```json
{
  "method": "ga-select",
  "n": 98,
  "pop_size": 100,
  "gens": 50,
  "mut_rate": 0.2,
  "cross_rate": 0.5,
  "dihedral_step": 30,
  "prune_rms": 0.1,
  "n_prune": 10,
  "seed": 42,
  "ff": "mmff",
  "max_iters": 500,
  "out": "ga_conformers.sdf",
  "threads": 0,
  "restart": true,
  "profile": true,
  "id": "6b06931deb1f81cda3c68216",
  "field_name": "conf_config"
}
```

### 4.2 New example, `field_name: "GAConfig"` — **GA-MIN**

```json
{
  "num_confs": 50,
  "seed": 1,
  "parallel_children": 0,
  "mode": "ga-min",
  "pop_size": 100,
  "generations": 50,
  "mutation_rate": 0.8,
  "dihedral_interval": 120,
  "optimization_method": "RDKIT/mmff94s",
  "backend_options": {},
  "max_iters": 500,
  "smart_opt": false,
  "n_prune": 10,
  "prune_rms_thresh": 20,
  "heavy_atom_rmsd_thresh": 0.1,
  "db_treatment": "180+step",
  "match_double_bonds": true,
  "rotatable_bond_min": -180,
  "rotatable_bond_max": 180,
  "id": "6ada20dc2ea908b18f526ca3",
  "field_name": "GAConfig"
}
```

### 4.3 Key-value mapping (old GA-Select → new GAConfig)

| # | old key (value) | new key (value) | Comment |
|---|---|---|---|
| 1 | `method` ("ga-select") | `mode` (must be set to `"ga-select"`) | Example switches the search to `mode: "ga-min"` → the two documents do **not** configure the same method |
| 2 | `n` (98) | `num_confs` (98) | New example uses 50 |
| 3 | `pop_size` (100) | `pop_size` (100) | same |
| 4 | `gens` (50) | `generations` (50) | same |
| 5 | `mut_rate` (0.2) | `mutation_rate` (0.2 → new example 0.8) | Old 0.2 ⇒ in the new scheme crossover prob = 0.8 (no copy). New example: 0.8 mutation ⇒ 0.2 crossover |
| 6 | `cross_rate` (0.5) | **—** | consumed into `1 - mutation_rate`; old behavior (0.5/0.2/0.3 = cross/mut/copy) cannot be reproduced exactly |
| 7 | `dihedral_step` (30) | `dihedral_interval` (30 → new example 120) | New example allows ±120° per mutation (4× larger) |
| 8 | `prune_rms` (0.1 Å) | `prune_rms_thresh` (**≈ 15 if you want the old effective degree value**, new example uses 20) **and** `heavy_atom_rmsd_thresh` (0.1 Å) | Old 0.1 Å ≈ 15° dihedral RMSD in the old `prune_conformers`. Do **not** copy 0.1 into `prune_rms_thresh`; 0.1° is far too aggressive. New default 20° is the typical value |
| 9 | `n_prune` (10) | `n_prune` (10) | same |
| 10 | `seed` (42) | `seed` (42 → new example 1) | Same role; old used global + embedding seed, new uses a private `random.Random` |
| 11 | `ff` ("mmff") | `optimization_method` (`"RDKIT/mmff"` — old MMFF94; new example uses `"RDKIT/mmff94s"`, a **different MMFF variant**) | See force-field note in §6 |
| 12 | `max_iters` (500) | `max_iters` (500) | same |
| 13 | `out` ("ga_conformers.sdf") | **—** (node returns `node_runner.molecules`) | File output no longer configurable |
| 14 | `threads` (0) | `parallel_children` (0) | similar intent (threads), RDKit-only in new |
| 15 | `restart` (true) | **—** | New `GAConfig` does not expose it; BaseGA default `False` ⇒ equivalent to `restart: false` |
| 16 | `profile` (true) | **—** | New `GAConfig` does not expose it ⇒ equivalent to `profile: false` |
| 17 | (absent ⇒ `smart_opt` False) | `smart_opt` (false) | same |
| 18 | (absent ⇒ `db_treatment` `180+step`) | `db_treatment` ("180+step") | same |
| 19 | — | `backend_options` {} | only relevant for XTB/DFTB |
| 20 | — | `heavy_atom_rmsd_thresh` 0.1 | new (see #8) |
| 21 | — | `match_double_bonds` true, `rotatable_bond_min/max` −180/180 | new rotatable-bond discovery controls |

> **Bottom line:** a fair *functional* port of the established GA-Select job is
> `mode: "ga-select"`, `num_confs: 98`, `mutation_rate: 0.2`,
> `dihedral_interval: 30`, `prune_rms_thresh: ~15`, `heavy_atom_rmsd_thresh: 0.1`,
> `n_prune: 10`, `seed: 42`, `optimization_method: "RDKIT/mmff"`, `max_iters: 500`,
> `smart_opt: false`, `db_treatment: "180+step"`, `parallel_children: 0`.
> It will *not* be bit-identical (new seeding model, no copy operator, no LJ
> scoring, no MaxMin doubling, μ+λ selection, different prune mechanics) but it is
> the closest parameter mapping. The new example document instead targets `ga-min`
> with a very different search profile (high mutation 0.8, wide ±120° steps,
> MMFF94s, 50 conformers).


## 5. Summary of algorithmic differences

1. **Population dynamics.** Old: fixed-size `pop_size`, full random initial
   population, generational 20 % elitism, copy operator. New: starts from 1
   minimized seed, **μ+λ** carry-over selection (all parents + `pop_size`
   children, energy-sorted truncation), no copy, no separate crossover rate.
2. **`ga-select` score.** Old: Lennard-Jones VDW scoring **by default**; since v0.5.0
   switchable to the **full force-field single-point energy** via `--score ff` (and the
   duplicated `_energy` node passes `--score ff` for `ga-select` by default, only its
   `lj_score_only` checkbox restores the legacy LJ score). New: true single-point
   energy of the selected evaluator (FF or QM). The `min + 0.1·|min|` energy
   window exists in both.
3. **Prune parameters.** Old nominal "Å" value (internally `×150` to dihedral
   degrees in `prune_conformers`); New: real degrees `prune_rms_thresh` plus a
   separate `heavy_atom_rmsd_thresh` in Å (Kabsch). Units ⇒ **0.1 (old) must not
   be copied verbatim**.
4. **Finalization.** Old `ga`/`ga-min` re-optimize the final population and align
   to the lowest conformer; New `ga` returns the *unrelaxed* last-scored
   population and `ga-min` returns carried relaxed geometry, both pruned by the
   two RMSD thresholds.
5. **Breeding operators.** Old `mut_rate` and `cross_rate` independent (+copy);
   New `crossover = 1 - mutation_rate` (no copy); children closer than
   `prune_rms_thresh` to a kept conformer are rejected during breeding (`pop_size`
   consecutive rejections ⇒ population shrinks).
6. **Evaluation backend.** Old: RDKit MMFF94/UFF. New: MMFF94 / MMFF94s / UFF /
   DFTB / xTB, kcal/mol energy contract, `backend_options`, `parallel_children`
   only for RDKit, quantum batches via child nodes.
7. **Restart/checkpoint.** Both write `ga_state.pkl` every 5 generations and at the
   end. Old load is permissive; New is strict (requires energies, history,
   accepted-ids, relaxed-geometry maps, generator random-state) and the node
   config does not expose `restart`.
8. **Output.** Old: `--out` file (SDF/XYZ) + plots + snapshots + success-rate
   printout. New: `MoleculeList` + live chart artifacts (energy chart, energy and
   accepted histograms, diversity PCA, per-dihedral histograms) + tables
   (operator survival stats, conformation energies with full ancestry history).
9. **Loop quirk retained in both:** the generation loop runs `generations + 1`
   iterations (`gen 0 .. generations` inclusive).

## 6. What is only in one repo (migration caveats)

- **Diastereomers/enantiomers:** only the **`bond-aware-approach` branch** of
  `simstack-crest` has the `--generate-all-diastereomers` / `--dia-out-root`
  orchestration (`ga_diastereomers.py` + `stereochemistry.py`; separate GA per
  R/S stereoisomer, labelled combined SDF). `simstack-crest` `main` does
  **not** have it (§1.1). The container *CLI/backend* provides it and, since v0.4.0,
  the duplicated energy node `generate_conformers_ga_generalized_energy` forwards it
  (`--generate-all-diastereomers` + `--dia-out-root` + `--validate-stereo` /
  `--keep-rs`); the original node `generate_conformers_ga_generalized` does not. The
  `molecular_qm_search` GA has **no** stereoisomer
  orchestration at all — a per-stereoisomer workflow would have to be built in
  SimStack itself.
- **File upload (`--xyz_inp` / `--sdf_inp` / `use_file_upload`):** supported in
  the old backend and old node; the new node consumes a SimStack `Molecule`
  reference only (which itself comes from upstream upload/embedding nodes).
- **`restart` / `profile`:** present in the old node and CLI; not exposed by the
  new `GAConfig`. In the new implementation they are only internal `BaseGA`
  constructor options (used by tests).
- **`smart_opt` in `ga-select`:** worked in the old archive optimization; is
  silently ignored by new `ga-select` (only `ga-min` honours it).
- **Output file semantics:** `out` is gone; workflows must consume
  `node_runner.molecules` and the chart/table artifacts instead of a file.
- **Force-field variant note:** old `mmff` ⇒ `MMFF94`; new example uses
  `RDKIT/mmff94s` (MMFF94*s*), which is a different parameter set and gives
  different energies/minima — not a 1:1 switch if you want to preserve the old
  force-field results.
- **FF-energy reporting:** simstack-crest v0.4.0's duplicated node
  `generate_conformers_ga_generalized_energy` re-extracts the GA's force-field
  energies from the SDF property block / XYZ comment (`ENERGY_KCAL_MOL`, `RANK`,
  `CONF_ID`, `DIASTEREOMER`) and attaches `properties["energy"]` (kcal/mol),
  `energy_method="ff"`, `rank`, `conf_id`, `diastereomer` to every molecule in
  `node_runner.molecule_list` — the same energy contract that
  `molecular_qm_search`'s `ga_method.py` sets directly. (Before v0.4.0 the old
  node dropped these during parsing.)
- **Stereocenter validation:** only simstack-crest has it (v0.4.0, opt-in via
  `--validate-stereo` / `--keep-rs`): re-detects each output conformer's R/S from
  its own 3D geometry, drops diastereomer jumps, and (with `--keep-rs`) restricts
  to one target assignment; the `_energy` node enables `--validate-stereo` by
  default. `molecular_qm_search`'s GA does **not** check stereochemistry.
- **ga-select in-GA scoring switch:** simstack-crest v0.5.0 allows `--score {lj,ff}`
  for `ga-select`. `lj` (default) keeps the legacy pure-LJ breeding score (runs stay
  byte-identical to v0.4.0); `ff` scores the breeding loop with the full FF
  single-point energy — the same score the new `ga-select` has always used — which
  is what the duplicated `_energy` node passes by default (`lj_score_only: False`).
  `molecular_qm_search` has no LJ mode at all (only the evaluator single-point score).

## 7. References

- Old backend: `simstack-crest` (branch **`bond-aware-approach`**, HEAD
  `eadc422`; GA core `conformer_generator/ga_conformers.py` is identical to
  `origin/main` `ad3bf04` — §1.1), classes `BaseGA`, `StandardGA`,
  `MinimizingGA`, `DiversityGA`, and `run_ga.py` (v0.4.0 flags
  `--validate-stereo` / `--keep-rs`; v0.5.0 `--score {lj,ff}`); old node models
  `ConformerGenerationGAConfig`, `ConformerGenerationGAConfigWithFile` plus the
  duplicated v0.4.0 config `ConformerGenerationGAConfigEnergy` (standalone
  duplicate, **not** a subclass — see plan-MD decision #8; v0.5.0 adds its
  `lj_score_only` scoring toggle) and node
  `generate_conformers_ga_generalized_energy` in
  `simstack_model_for_production_alternative/.../conformer_generation.py`.
- New backend: `../molecular_qm_search/optimization/ga_method.py`,
  `ga_population.py`, `models/ga_models.py` (`GAConfig`, `GAConformerParameters`),
  `lib/ga_evaluation.py`, `lib/ga_smart_optimizer.py`, node
  `molecular_qm_search/optimization/ga.py` (`run_ga_conformer_gen`).

