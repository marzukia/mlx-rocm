# R454 Gate 8 evidence manifest

- Diagnostic card completed on Neon in 235 s; no build, no new GPU job during analysis, and no answer-key proof package or board restatement.
- `PRE-REGISTRATION.md` fixes the design, slope, paired-difference bar, direction precedence, and descriptive mode label before launch.
- `TERMINAL.md` is the verdict card. `raw/` contains the 12 process result files, 12 logs, session log, analysis, and run digests. `driver.log` is the launcher log.
- `scripts/r454_g8_probe.py` is the exact probe used by the runner, MD5 `c546f1b963f9f6ff936987cafadafccb`. `r454_g8_finalize.py`, `r454_g8_analyze.py`, and `r454_g8.sh` are the staged driver, finalizer, and analyzer. `scripts/expected_pins.json` is the pin source used for output checks.
- `analysis.json` and `RUN-DIGESTS.json` at the bank root are copies of the recomputed analysis for convenient review. `PROVENANCE.json` records source and script digests. Raw originals remain outside the repository under the regime in `RAW-FILE-LIST.json`.
- Integrity metadata is generated after all authored files are present. See `MD5SUMS`, `INTEGRITY.json`, `IDENTIFIER-SCAN.json`, and `LINE-WRAP.json`.
