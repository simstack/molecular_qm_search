# subtask_legacy_port_05 — node run_ga_conformer_gen_legacy

## Plan

Read: mastertask D6/D7, new `optimization/ga.py` node conventions
(``@node`` + ``asyncio.to_thread`` + ``node_runner.molecules``), old
``generate_conformers_ga_generalized_energy`` (config→engine mapping, output
layout).

New module ``../molecular_qm_search/optimization/ga_legacy.py``:

- ``run_ga_conformer_gen_legacy(config: GALegacyConfig, **kwargs) ->
  SimstackResult``:
  - validates ``initial_molecule``;
  - maps config -> ported engine kwargs (incl. ``score_method`` lj/ff,
    ``prune_rms``, ``validate_stereo``, ``keep_rs``);
  - ``generate_all_diastereomers_legacy`` when configured (else single
    ``generate_ga_select_legacy``), both inside ``asyncio.to_thread``;
  - returns ``node_runner.molecules`` = `MoleculeList` sorted by energy with
    legacy properties (``energy``/``energy_method``/``rank``/``conf_id``/
    ``diastereomer``);
  - writes ``config.out`` SDF (old `ENERGY_KCAL_MOL`/`RANK`/`CONF_ID`/
    `DIASTEREOMER` layout) and attaches it as a FileStack when possible
    (older node behavior; combined labeled SDF for diastereomer runs).
- No charts (the old energy node had none); the legacy node is a structural
  analogue, not a reimplementation of the new GA artifacts.

## Result

`optimization/ga_legacy.py` node `run_ga_conformer_gen_legacy` implemented and
covered by `tests/test_legacy_node.py` (40+ assertions): config→engine kwargs
mapping incl. `score_method`/`keep_rs`/`db_treatment`, MoleculeList sorted by
energy with legacy properties, SDF output with the old property layout +
FileStack attach, per-diastereomer runs, keep_rs restriction and schema/UI
checks. `GAConfig` untouched (asserted in tests).
