# RULING-4983 — prefill regression and chart provenance

VERDICT: HOLD. The displayed prefill regression is confirmed; the chart is VOID as a same-harness performance verdict. PR #23 remains held.

Operator callouts banked verbatim:
- msgId 1588845059875536942: `Oi what the fuck happened to all the prefill speeds!!`
- msgId 1588845289190719488: `the numbers as at the last pr merge were significant better this is a huge regression`

Baseline and candidate:
- Known-good merge: PR #22 merged at a68409628a769bb6d9ee3f14f82cfd6a63b69f55.
- Baseline board: record head 6862d11fa604ad95e86666f091aae3f1d6b3baa8, manifest evidence/p13-1218/BOARD-MANIFEST.json, originally banked at a2abb35f80eae5008f78ed647eeb1ca667b2806a.
- Candidate presentation: chart/latest-packed-diagnostic at 88d51b536e1bf79942e5723586f342720cd59caa, manifest evidence/p13-1218/BOARD-MANIFEST.json and source evidence/p13-1218/r4960-latest-analysis.json.

Displayed prefill differences, old to new tok/s:
- gemma-4-e4b: 5967.990000 to 4938.028944, -17.258090%.
- llama31-8b: 4817.740000 to 3865.078174, -19.774040%.
- nemotron-e4b: 6015.070000 to 4938.718650, -17.894245%.
- qwen35-4b: 4180.900000 to 481.150318, -88.491705%.
- llama32-3b: 9585.780000 to 7779.092601, -18.847578%.
- mistral-7b: 4596.280000 to 3745.417392, -18.511984%.
- phi4-mini: 8698.160000 to 5859.977078, -32.629693%.
- The three MTP prefill rows are unchanged derived values, not a new measured MTP prefill result.

Provenance findings:
- The candidate AR rows change generation_wheel and prompt_wheel to c3b59f3e while mixed_builds remains false; the wheel field still names the old 7561f76800808802b65e8e639e4d7b42 and 30e46526 pair. The rows therefore do not establish a same-build comparison.
- r4960-latest-analysis.json is a copy of the manifest, not an independent raw measurement source. The 10/10 manifest gate proves arithmetic and row completeness only.
- PR #23 check runs returned green or skipped statuses; no check runs were returned for the record or chart heads. CI does not clear the performance or exactness gates.

Required action:
- Hold PR #23. Jimmy must run a same-harness prefill A/B against known-good a68409628a769bb6d9ee3f14f82cfd6a63b69f55 with the candidate head named in the run log, identical prompts, flags, wheels and device, at least five distinct processes per arm, raw payloads and per-run result files.
- Default repair is rollback to known-good a68409628a769bb6d9ee3f14f82cfd6a63b69f55 plus minimal rebuild under C9; fix-forward requires an explicit operator order.
- No merge or deploy until decode, prefill and exactness gates pass.
