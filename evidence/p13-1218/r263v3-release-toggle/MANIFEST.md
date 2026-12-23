# R263v3 release-toggle evidence bank

- Purpose: preserve the clean four-process v3 round, the separate BrokenPipe attempt, and the dry-run evidence ordered by RULING-4390.
- Clean sessions: `s1` and `s2-attempt2`; both COMPLETE with rc=0, identity MATCH, 60 steady repetitions per process, and no resume.
- Separate failed attempt: `s2-attempt1`; OFF-2 has GATE_FAIL rc=1 with BrokenPipeError and no DONE, while its probe log contains ARM-DONE and the exit witness. It is not pooled with the clean round.
- Contents: result JSON, logs, session logs, run plans, dry-run records, launcher logs, per-process payloads, `WITNESS-LEDGER.json`, `EVALUATION.json`, and `TERMINAL.md`.
- Witness evidence: each successful process has 61 `R263V3-REP-RELEASE` log records with the expected release count and an outside-region memory value. The driver result-schema gap is preserved rather than hidden; hall-monitor #1167 tracks it.
- Evaluation: pooled contrast, both rulers, same-state controls, round directions, outlier counts, and the provisional UNCLASSIFIED fall-through are recorded in `EVALUATION.json`. Cloudy retains verdict authority.
- Scrub: content-only home-path neutralization to `<HOME>`; git authorship is untouched. `scrub-manifest.json` records original MD5, banked MD5, and replacement count for every copied artifact.
- Scans: `path-scan.json` and `line-wrap.json` report zero hits. `FILE-COUNT.txt` and `MD5SUMS` provide count and digest coverage; `MD5SUMS` excludes itself and the manifest.
