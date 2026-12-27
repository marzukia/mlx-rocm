# R454 Gate 10 evidence manifest

- This bank records the completed Cloudy-ordered Gate 10 dual-ruler diagnostic and its candidate table only. The published board rows, chart, answer key, frozen anchors, and next-word-prediction legs are unchanged.
- `raw/` contains the scrubbed copy of the Neon output tree, the original and resume driver logs, 35 per-face result JSON files, and 35 per-sample logs. The source raw tree remains outside the repository at `<VAR_TMP>/r454-g10-output`; `scrub-manifest.json` records every content replacement and pre-scrub MD5.
- `PRE-REGISTRATION.md` fixes the battery and statistics before analysis. `ACCEPT-CONDITIONS.md` is the gatekeeper's pre-number conditions card. `PROVENANCE.json` records source head, wheel, harness, engine, QMM, launcher, analyzer, publisher, attempt, and raw-source digests.
- `analysis-launched.json` preserves the launched analyzer output. `analysis.json` adds the acceptance fields, and `candidate-table.json` contains only the three eligible candidate rows; four stream-defect faces remain ineligible and are named in `TERMINAL.md`.
- `RAW-FILE-LIST.json` identifies the scrub-post raw regime and file inventory. `FILE-COUNT.txt`, `MD5SUMS`, `INTEGRITY.json`, `IDENTIFIER-SCAN.json`, and `LINE-WRAP.json` are the integrity surfaces.
