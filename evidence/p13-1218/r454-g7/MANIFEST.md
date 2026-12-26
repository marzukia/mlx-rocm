# R454 Gate 7 evidence manifest

- Zero-card written read; no new GPU job, build, answer-key proof package, or board restatement.
- `GATE-7.md` is the terminal finding. `FIRST-CALL.json` contains the thirteen per-process reads, line references, mode labels, and summary counts. `SOURCE-DIGESTS.json` records the record base and every source-log MD5.
- `scripts/r454_g7_analyze.py` is the deterministic stdlib analyzer. It reads only the banked source logs and result files; it does not run the engine or alter the source banks.
- Raw originals remain outside this bank under the source regimes listed in `RAW-FILE-LIST.json`. The banked source copies remain in `r454-g6cr/` and `r454-g5b/`.
- Integrity metadata is generated after the authored files are written. See `MD5SUMS`, `INTEGRITY.json`, `IDENTIFIER-SCAN.json`, and `LINE-WRAP.json`.
