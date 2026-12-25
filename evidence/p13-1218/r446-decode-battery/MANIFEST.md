# R446 merged-main build and decode bank

- Source: merged main `5708a0027ab31b2afe987d608d0153f8447451f5`. The isolated `setup.py build_ext` recipe built the exact main tree; `scripts/build.sh` remains a separate R447 finding because its `p7_overlay.py` reference is absent on main.
- Build: start `2026-12-25T04:21:19Z`, done `2026-12-25T04:24:17Z`, elapsed 178 s. Library MD5 `7561f76800808802b65e8e639e4d7b42`, core MD5 `446b2524e095173b0aa5e4412bebf499`; config, symbol, dependency, and import gates passed. Build records are under `build/`.
- Decode: attempt 2 ran from `2026-12-25T04:29:05Z` to `2026-12-25T04:39:09Z`, elapsed 604 s. Seven faces, 11 repetitions per face, first excluded as cold. The bank contains 77/77 per-run files, 70/70 steady files, and 7/7 summaries; malloc deaths are zero. `TERMINAL.txt` carries per-face medians, spreads, dependency digests, library MD5, and file counts without percentages.
- Provenance: every arm has `instrument_provenance=PROVEN`, 37 environment knobs, and no missing required knobs. Per-repetition recomputation matches every summary median and spread.
- Attempts: the failed offline cache-lookup attempt is preserved under `attempts/failed-cache-lookup/`; the two-repetition preflight is preserved under `attempts/preflight/`.
- Scrub: `SCRUB-REGIME.md` records the content-only replacements. `MD5SUMS` covers every payload file except this manifest and `MD5SUMS` itself.
- Scope: no percentage, gate, anchor, answer-key, vLLM, or PR head change.
