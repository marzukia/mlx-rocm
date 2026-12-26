# R454 Gate 8B evidence manifest

- Diagnostic card completed on Neon in 349 s for attempt 2; attempt 1 is preserved separately as a 34 s execution-defect diagnostic. No build was performed.
- `PRE-REGISTRATION.md` fixes the design before launch. `TERMINAL.md` is the corrected publication under RULING-4522. `analysis.json` is the three-comparison publication; `raw-attempt2/analysis.json` and `raw-attempt2/RUN-DIGESTS.json` remain the launched analyzer output.
- `raw-attempt2/` contains 12 OS processes' 36 arm-labelled result files and 36 logs, plus the launched session and analyzer metadata. `raw-attempt1/` contains the separate six-arm-file stopped attempt and its driver log. Both raw regimes are SCRUB-POST copies; raw originals remain outside the repository.
- `scripts/r454_g8b_probe.py`, `r454_g8b_finalize.py`, `r454_g8b_analyze.py`, and `r454_g8b.sh` are the exact launched files. Their MD5 values match the launcher records in `PROVENANCE.json`. `r454_g8b_publish.py` is the separate RULING-4522 publication step.
- `RAW-FILE-LIST.json` enumerates the raw sources and arm-file sets. `MD5SUMS`, `INTEGRITY.json`, `IDENTIFIER-SCAN.json`, and `LINE-WRAP.json` are generated after the authored files are present.
- No board row, answer key, anchor, pull request, merge, deploy, or vLLM change is claimed. C13 remains `FAIL_C13 / EXACTNESS_BLOCKED`.
