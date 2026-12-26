# R454 Gate 6c-R evidence manifest

- Raw regime: SCRUB-POST. Raw originals remain outside the repository at `<VAR_TMP>/r454-g6cr-output`; path-neutralized copies are tracked here.
- Card: ten gemma-4-e4b processes, five per arm, alternating order, prefill target, cold rep 0 retained and excluded. START and DONE stamps are in `session.log` and `driver.log`.
- Provenance: `PROVENANCE.json` names the record base, engine tree head, wheel, harness, engine, QMM, probe, finalizer, runner, and analyzer digests. `build/NOT-RUN.txt` and `build/session.env` record the no-build and recipe-pin configuration.
- Results: ten JSON result files and ten per-run logs are tracked. `analysis.json` contains the n=5 control spread, three-SE ruler, paired diagnostics, recipe control, and the `UNMEASURABLE_AT_THIS_COST` verdict. `RUN-DIGESTS.json` contains per-run bank digests.
- Verdict: the full-off three-SE is `36.995929` ms, above the 15 ms limit. The median paired delta is `+5.379586` ms and is below that bar, but the required unmeasurable outcome is published without declaring a winner.
- Integrity: see `INTEGRITY.json`, `IDENTIFIER-SCAN.json`, `LINE-WRAP.json`, `MD5SUMS`, `RAW-FILE-LIST.json`, and `FILE-COUNT.txt`. C13, board, and answer key are unchanged.
