# R447 main build-path audit

- Scope: file-only audit of merged main `5708a002`; no fix, build, card run, speed sentence, or PR head move. The R432 restoration decision remains with the operator.
- Raw evidence: `raw/r447-dry-run.txt` records the clean-main dry run and exit code 2; `raw/r447-reference-audit.txt` records two direct references, one present and one missing; `raw/r447-overlay-dry.log` records the copy-only restore.
- Counts: `R447-EVIDENCE.txt` records the failure line, reference counts, overlay function and line numbers, variant defaults, and before/after MD5s. No other direct script or harness reference is missing.
- Variant proof: `main()` at line 79 is called at line 148. The fresh path uses `INJECT` at line 134 and the upgrade path uses `INJECT` at line 112; both produce default OFF at lines 64-65. The copy-only dry run returned rc=0 and changed MD5 `b6d0fc67...` to `4ad7ae0a...`.
- Scrub: copied raw text uses `<HOME>` and other placeholders; original card-box files remain under `/var/tmp`.
- Payload hashes: `MD5SUMS` covers every payload file except this manifest and `MD5SUMS` itself.
