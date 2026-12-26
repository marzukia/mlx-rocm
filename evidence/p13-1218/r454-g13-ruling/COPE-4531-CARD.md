VERDICT: BROKEN

The GATE13 terminal at record head 8f6648f7adfa86f2451d6ca9048384bdee953eea is not admissible as executed performance evidence. The raw bank is defect evidence only.

## PER ASSERTION

- A1 — YES. `raw/session.log:1` and `PROVENANCE.json` name source head `5708a0027ab31b2afe987d608d0153f8447451f5`; local ancestry returns 1 and GitHub compare `5708a0027ab31b2afe987d608d0153f8447451f5...8f6648f7adfa86f2451d6ca9048384bdee953eea` returns `diverged`, `ahead_by=1443`, `behind_by=2`, `merge_base=49898b4e1a185f6b8d4cb999577532cb79140dc1`. The record tip does not contain the executed head.
- A2 — YES. The fresh `f895b09d554a605f8bb681a9973f7ffc66231961` archive contains 35 process JSON files and 35 logs; `RAW-SOURCES.json` declares 73 raw sources; `MD5SUMS` has 90 entries with 0 missing files and 0 digest failures; `session.log:1` names wheel `7561f76800808802b65e8e639e4d7b42`.
- A3 — YES. `PROVENANCE.json` records launched analyzer MD5 `21123a15d2a5dc4b0ef46ab6bcbbfbeb` and banked analyzer MD5 `22ac6cf3e93a95ac31b06eaee29ef8a2`; the banked script’s MD5 recomputes to `22ac6cf3e93a95ac31b06eaee29ef8a2`. The launched host file was not re-read, so the launched value is provenance evidence, not a fresh host measurement.
- A4 — YES. `candidate-table.json` has 7 rows, all `n=5` and `stream_match=true`; `analysis.json:947` declares `mixed_builds=false`; `BOARD-MANIFEST.json` has 10 rows, all `mixed_builds=true`, with separate generation and prompt wheels. Prompt numerator deltas are llama32-3b +1 token, mistral-7b +2 tokens, and llama31-8b +1 token versus the frozen pins.
- A5 — YES. GitHub check-runs for `8f6648f7adfa86f2451d6ca9048384bdee953eea` total 0 and commit status is pending with an empty statuses array. `ruff check` on the Python GATE13 scripts returns 9 errors; `ruff format --check` returns 2 unformatted files. `VERIFICATION.json` records pre-commit with 629 modified files, black failing on 3 files, and isort passing.
- A6 — YES. `IDENTIFIER-SCAN.json` reports 0 hits; the cited detector outputs report 1 diff hit in `scripts/p7_overlay.py` and 8 engine-tree hits in 4 files. Full-repo detection timed out; fallback counts are not a clean-tree verdict.

## COPES FOUND

- C22 off-branch execution; C15 instrument fork; C17/C5 mixed-build and moved-numerator comparability; C3 negative faces; C7 identifier scope; C20 missing CI evidence; format and lint failures; open content-only identifier work.

## REFUTED BY EXAMPLE

- Merged main `a68409628a769bb6d9ee3f14f82cfd6a63b69f55` is not an ancestor of record tip `8f6648f7adfa86f2451d6ca9048384bdee953eea` (local ancestry returns 1), so a green main cannot stand in for the executed head.
- Frozen anchor table `harness/pins/llama-anchors-9070xt-1209.json` supplies the printed denominators; candidate prompt numerators differ on three faces, so matched-token-basis values are consistency checks only.
- Board manifest raw rows declare `mixed_builds=true` and separate wheels; the candidate analysis declares `mixed_builds=false`, so the board is not like-for-like.
- The llama.cpp reference class does not cure the analyzer digest fork; matching repo-path instrument and digest proof are required.

## RECOMPUTED DIAGNOSTIC ROWS

All rows have n=5, stream_match=true, and C13=FAIL_C13 / EXACTNESS_BLOCKED. Rates are tok/s; deltas are percentage points against each published board row divided by that row’s own anchor.

- llama32-3b — graded decode 114.799992 tok/s = 60.262463% of pin 190.5 tok/s; FAST decode 118.105496 tok/s = 61.997636%; prefill 7111.650280 tok/s = 84.175488% of pin 8448.6 tok/s; board deltas -0.048403 / +1.686769 / -29.284494 points.
- phi4-mini — graded decode 72.115926 tok/s = 64.562154% of pin 111.7 tok/s; FAST decode 74.208248 tok/s = 66.435316%; prefill 5239.362780 tok/s = 54.525010% of pin 9609.1 tok/s; board deltas -0.353961 / +1.519201 / -35.995017 points.
- mistral-7b — graded decode 86.128093 tok/s = 79.016599% of pin 109.0 tok/s; FAST decode 88.481159 tok/s = 81.175376%; prefill 4102.045932 tok/s = 97.716619% of pin 4197.9 tok/s; board deltas -0.227713 / +1.931064 / -11.773364 points.
- llama31-8b — graded decode 70.671539 tok/s = 68.018805% of pin 103.9 tok/s; FAST decode 72.420807 tok/s = 69.702413%; prefill 4083.230936 tok/s = 141.793622% of pin 2879.7 tok/s; board deltas +0.129585 / +1.813192 / -25.506444 points.
- gemma-4-e4b — graded decode 50.118541 tok/s = 46.492153% of pin 107.8 tok/s; FAST decode 49.434354 tok/s = 45.857471%; prefill 5171.918167 tok/s = 132.348589% of pin 3907.8 tok/s; board deltas -0.129832 / -0.764514 / -20.371356 points.
- qwen35-4b — graded decode 72.822942 tok/s = 54.671878% of pin 133.2 tok/s; FAST decode 70.451104 tok/s = 52.891219%; prefill 3764.355341 tok/s = 94.863045% of pin 3968.2 tok/s; board deltas -0.062206 / -1.842865 / -10.497068 points.
- nemotron-e4b — graded decode 50.092669 tok/s = 52.453056% of pin 95.5 tok/s; FAST decode 49.364008 tok/s = 51.690060%; prefill 5191.786773 tok/s = 114.502818% of pin 4534.2 tok/s; board deltas -0.175635 / -0.938631 / -18.157188 points.

Six of seven graded decode rows are below the published board baseline. FAST decode is below that baseline on gemma-4-e4b, qwen35-4b, and nemotron-e4b. These negatives are retained.

## THE GAP

- No executed performance pass, no board row, no merge gate, and no score pass. The 1179 s is time spent, not a valid measurement result. C13 remains `FAIL_C13 / EXACTNESS_BLOCKED`; the answer key is not re-staged.
- Required rerun only after the record branch contains the executed head, or an explicit operator order names a different on-record head. Launch the analyzer by repo path with matching launched and banked digests. Pre-register timed regions, numerator bases, mixed-build declaration, and both rulers. Preserve this bank unchanged as defect evidence. Fix format and lint findings and complete the content-only identifier work item before any candidate row is presented.

## CHEAPEST NEXT TEST

- Run a static containment and digest preflight, not another full benchmark. Expected PASS: the executed head is contained in the record branch and launched/banked analyzer MD5 values match; only then schedule the rerun. Expected FAIL: keep the terminal VOID and do not launch a candidate row.

Persona-leak check: HIT COUNT 0.
Changed-document line-wrap hit count: 0.
