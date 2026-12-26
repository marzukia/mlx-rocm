# R454 Gate 9B evidence manifest

- This bank records the five reference repeats and the commit-pinned timing-definition read ordered after Gate 10. The result is `ONE_SAMPLE_MISS`; no anchor, board row, chart, answer key, or engine file is changed.
- `raw/` contains the scrubbed Neon output, the driver log, five per-start JSON results and logs, command/help records, the leg-B quote, and the generated analysis. The source raw tree remains outside the repository at `<VAR_TMP>/r454-g9b-output`; `scrub-manifest.json` records content replacements and pre-scrub MD5s.
- `PRE-REGISTRATION.md` fixes the ingredients, five-start battery, 60 s bounds, median/spread rules, first-start variants, and dispositions. `PROVENANCE.json` records the CLI banner, GGUF and prompt digests, start records, source commit, and runner/probe/analyzer MD5s.
- `TERMINAL.md` is the verdict card. `LEG-B.md` and `raw/leg-b.json` carry the source quotes and the first-token nuance. `analysis.json` is generated from the five raw start records.
- `RAW-FILE-LIST.json`, `FILE-COUNT.txt`, `MD5SUMS`, `INTEGRITY.json`, `IDENTIFIER-SCAN.json`, and `LINE-WRAP.json` are the inventory and integrity surfaces.
