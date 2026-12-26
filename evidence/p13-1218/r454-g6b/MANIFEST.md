# R454 Gate 6b evidence manifest

- Raw regime: SCRUB-POST. Raw originals remain outside the repository at `<VAR_TMP>/r454-g6b-output`; path-neutralized copies are tracked here.
- Card: twelve single-arm processes, two processes per arm, two faces, three arms, 512-token board window. Cold rep 0 is retained and excluded; START and DONE stamps are in `session.log` and `driver.log`.
- Provenance: `PROVENANCE.json` names the head, wheel, harness, engine, QMM, probe, finalizer, runner, and analyzer digests. `build/NOT-RUN.txt` and `build/session.env` record that no build was performed.
- Results: twelve JSON result files and twelve per-run logs are tracked. `analysis.json` contains arm aggregates, prediction comparisons, branch readouts, and algorithm-controlled pair statuses. `RUN-DIGESTS.json` contains per-run bank digests.
- Verdict: twelve valid arm files; zero valid word-output treatment pairs; six common-dense phi4 treatment pairs on a separately labelled basis. C13, board, and answer key are unchanged.
- Integrity: see `INTEGRITY.json`, `IDENTIFIER-SCAN.json`, `LINE-WRAP.json`, `MD5SUMS`, `RAW-FILE-LIST.json`, and `FILE-COUNT.txt`.
