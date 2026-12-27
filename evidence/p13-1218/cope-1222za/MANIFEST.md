# cope-1222za evidence manifest

COPE-check of the R40r denominator board and the window-A grading recommendation (mlx-rocm lane, 2026-12-22). Verdict: BROKEN. MD5 checks are in MD5SUMS; MD5SUMS excludes itself by design.

## Files

- `card.md` - the verdict card: VERDICT, PER ASSERTION (A1-A8) with file:line sources and the arithmetic written out, COPES FOUND, ADDITIONAL FINDINGS, REFUTED BY EXAMPLE, THE GAP, CHEAPEST NEXT TEST.
- `recompute.json` - the machine-readable re-derivation behind the card: the anchor form check, the 20 phi4 window-A/window-B cells with medians, means, percentages, the phase-field anchor-form band, the per-face token-count check, the pr-vs-restored output comparison, the window-term terms, the strict-churn table, and the board endpoints with their per-run sources.
- `path-scan.json` - identifier scan, ten classes, zero occurrences, PASS.
- `line-wrap.json` - scripts/line_wrap_check.py result, hard-wrapped prose scan, 0 hits, PASS.
- `FILE-COUNT.txt` - file count and digest coverage statement.

## Provenance of the sources read

- harness/pins/llama-anchors-9070xt-1209.json (the frozen anchor; values used as given, never re-derived against the reference engine, never re-stamped)
- evidence/p13-1218/r40r-denominator-board-attempt3/ (ruling.md, terminal.md, PROVENANCE.md, analysis.json, scripts/r40r_driver.py, r115_probe.py, r70_probe.py, scripts/expected_pins.json, raw/*/results/*.json)
- evidence/p13-1218/r40r-denominator-board/raw/attempt2/raw/*/results/*.json
- evidence/p13-1218/r40k-paired-phi4/paired/*/results/phi4-mini.json
- evidence/p13-1218/r40m-invocation/raw/round*-*/results/phi4-mini.json
- evidence/p13-1218/r40n-control/raw/*/results/phi4-mini.json
- evidence/p13-1218/r40o-clears/raw/*/results/phi4-mini.json
- evidence/p13-1218/r40q-post-yield-clear/ (ruling.md, diff-hunk.txt, raw/*/results/phi4-mini.json)
- evidence/p13-1218/r40p-generate-step-inventory/inventory.md
- harness/run.py (identity_run, chat_closed_ids)
- GATE-CHANGELOG.md rows 22, 296, 637-671 (the rows added 2026-12-22 03:30Z on)
- git: 573233c9 (restore known-good attention kernel) and its parent ff7bb258

## Scope guards honoured

No build, no GPU, no run, no PR, no merge, no vLLM change, no decode-leg verdict. Raw per-repetition walls were accepted as instrument output; only the statistics and the labels are in dispute. The anchor values were taken as frozen data.
