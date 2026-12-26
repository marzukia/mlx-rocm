# R454 Gate 6c evidence manifest

- Raw regime: SCRUB-POST. Raw originals remain outside the repository at `<VAR_TMP>/r454-g6c-output`; path-neutralized copies are tracked here.
- Card: four gemma-4-e4b processes, two per arm, alternating order, prefill target, cold rep 0 retained and excluded. START and DONE stamps are in `session.log` and `driver.log`.
- Provenance: `PROVENANCE.json` names the record base, engine tree head, wheel, harness, engine, QMM, probe, finalizer, runner, and analyzer digests. `build/NOT-RUN.txt` and `build/session.env` record the no-build and recipe-pin configuration.
- Results: four JSON result files and four per-run logs are tracked. `analysis.json` contains steady and cold-inclusive comparisons, per-replicate diagnostics, recipe control, and the pre-registered disagreement verdict. `RUN-DIGESTS.json` contains per-run bank digests.
- Verdict: `DISAGREEMENT_RE_READ_BEFORE_PREP`; steady difference `-3.138872` per cent, outside 2 per cent. The cold-inclusive `+0.520946` per cent diagnostic is separately labelled and does not replace the steady result.
- Integrity: see `INTEGRITY.json`, `IDENTIFIER-SCAN.json`, `LINE-WRAP.json`, `MD5SUMS`, `RAW-FILE-LIST.json`, and `FILE-COUNT.txt`. C13, board, and answer key are unchanged.
