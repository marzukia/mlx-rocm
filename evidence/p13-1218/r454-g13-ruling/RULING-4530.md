# RULING-4530 — GATE 13 terminal

VERDICT: VOID WITH RERUN.

The terminal is delivered on the record branch, but its numbers do not count as executed evidence. The run's own source head is not contained in that branch. The bank remains useful as defect evidence; it is not a performance pass, a board row, or a merge gate.

## Four-fetch completed

1. Commit and diff: terminal head f895b09d554a605f8bb681a9973f7ffc66231961, parent 017fdee03585611499722bc40884f552c97753bf. The commit adds only evidence/p13-1218/r454-g13/. Hosted and mirror refs both read f895b09d554a605f8bb681a9973f7ffc66231961; the hosted TERMINAL.md blob has md5 0627ca4ddd15fee07082adb4caa3e6f4, identical to the fresh archive extraction. Open PR count is zero.
2. Files at tip: a fresh git-archive extraction contains 35 per-process JSON result files, 35 per-process logs, and 73 raw sources. MD5SUMS has 90 entries with zero failures; r454_bank_check.py passes with zero missing tracked files and zero digest failures. All 73 original raw-source hashes match the remote originals. All 35 raw files name repo head 5708a0027ab31b2afe987d608d0153f8447451f5 and wheel 7561f76800808802b65e8e639e4d7b42.
3. CI and checks: GitHub check-runs for the terminal head = 0; commit status = pending with an empty statuses array; open PRs = 0. The workflow triggers do not cover this record branch, so there is no CI-green claim. The terminal card and hosted blob were fetched successfully. pre-commit run --all-files fails: clang-format, black, and isort modified files, with 629 modified files in the scratch check; three GATE13 scripts were among them. On the clean terminal tip, black fails on three GATE13 scripts and isort passes. ruff check reports 9 errors and ruff format --check reports 2 unformatted files. Changed-document line-wrap scan = 0 hits. The record board checker returns 17 faults and the main strict checker returns 20 faults on the existing board manifest; those are pre-existing board-gate failures, not new GATE13 rows.
4. Numbers: independent recomputation from the raw steady records reproduces all seven candidate rows, all seven n=5 medians, all spreads, and all printed percentages. All 35 processes have matching GRADED and FAST token streams. START=2026-12-26T12:26:55Z, DONE=2026-12-26T12:46:34Z, elapsed_s=1179, rc=0, result_files=35/35. C13 remains FAIL_C13 / EXACTNESS_BLOCKED; answer key not re-staged; no score pass claimed.

## Forced findings

- C22 OFF-BRANCH EXECUTION: the run log prints head 5708a0027ab31b2afe987d608d0153f8447451f5. GitHub API compare 5708a0027ab31b2afe987d608d0153f8447451f5...f895b09d554a605f8bb681a9973f7ffc66231961 returns status=diverged, ahead_by=1442, behind_by=2, merge_base=49898b4e1a185f6b8d4cb999577532cb79140dc1. Local ancestry agrees. Hosted main a68409628a769bb6d9ee3f14f82cfd6a63b69f55 is also not contained in the record tip. Under C22 every speed row is VOID AS EXECUTED; the 1179 s is time spent, not a valid measurement result.
- Gatekeeper violation: BRIEF-GATE-13 named source head 5708a002 without proving containment on the record branch before launch. Correction: this ruling voids the execution and requires an on-record head before any rerun.
- C15 INSTRUMENT FORK: the launched analyzer md5 is 21123a15d2a5dc4b0ef46ab6bcbbfbeb; the banked analyzer md5 is 22ac6cf3e93a95ac31b06eaee29ef8a2. AST comparison shows the difference is formatting-only, and independent recomputation reproduces the rows, but the required repo-path launch and matching-digest proof is absent. A rerun must use the repo instrument by path and print matching digests.
- C17/C5 COMPARABILITY: the candidate analysis declares mixed_builds=false, while every published board row declares mixed_builds=true and names separate generation and prompt wheels. The comparison is not like-for-like. Prompt numerator also differs from the frozen pin on llama32-3b (1022 versus 1021), mistral-7b (1079 versus 1077), and llama31-8b (1022 versus 1021). The printed prefill percentages use the actual numerator against the frozen pin; matched-token-basis values are consistency checks only, not a new ruler. No board is called settled.
- C3 NEGATIVE CLASS: six of seven graded decode rows are below the published board baseline. FAST decode is below that baseline on gemma-4-e4b, qwen35-4b, and nemotron-e4b. These negatives are retained, not renamed as follow-ups or hidden by the rc=0 terminal.
- C7 IDENTIFIER SCOPE: the bank's own scan reports zero, but the repo diff detector reports 1 line and the engine-tree detector reports 8 lines in 4 files. The full repo detector did not finish within 300 s; a bounded tracked-tree grep fallback reported 2,887 matching lines, 3,564 occurrences, and 1,268 files. These are counts only, not a clean-tree verdict. A content-only tree-scrub work item remains open on this branch; git authorship is unchanged.

## Recomputed diagnostic rows

Candidate percentages use the frozen printed pins. Board deltas are percentage points against each published board row divided by that row's own anchor. Absolute rates are tok/s. Every row has n=5, stream_match=true, and C13=FAIL_C13 / EXACTNESS_BLOCKED. These are diagnostic shapes only because of the C22 void.

- llama32-3b: graded decode 114.799992 tok/s = 60.262463% of pin 190.5 tok/s; board 60.310866%, gap -0.048403 points. FAST decode 118.105496 tok/s = 61.997636%, gap +1.686769 points. Prefill 7111.650280 tok/s = 84.175488% of pin 8448.6 tok/s; board 113.459982%, gap -29.284494 points.
- phi4-mini: graded decode 72.115926 tok/s = 64.562154% of pin 111.7 tok/s; board 64.916115%, gap -0.353961 points. FAST decode 74.208248 tok/s = 66.435316%, gap +1.519201 points. Prefill 5239.362780 tok/s = 54.525010% of pin 9609.1 tok/s; board 90.520028%, gap -35.995017 points.
- mistral-7b: graded decode 86.128093 tok/s = 79.016599% of pin 109.0 tok/s; board 79.244312%, gap -0.227713 points. FAST decode 88.481159 tok/s = 81.175376%, gap +1.931064 points. Prefill 4102.045932 tok/s = 97.716619% of pin 4197.9 tok/s; board 109.489983%, gap -11.773364 points.
- llama31-8b: graded decode 70.671539 tok/s = 68.018805% of pin 103.9 tok/s; board 67.889220%, gap +0.129585 points. FAST decode 72.420807 tok/s = 69.702413%, gap +1.813192 points. Prefill 4083.230936 tok/s = 141.793622% of pin 2879.7 tok/s; board 167.300066%, gap -25.506444 points.
- gemma-4-e4b: graded decode 50.118541 tok/s = 46.492153% of pin 107.8 tok/s; board 46.621985%, gap -0.129832 points. FAST decode 49.434354 tok/s = 45.857471%, gap -0.764514 points. Prefill 5171.918167 tok/s = 132.348589% of pin 3907.8 tok/s; board 152.719945%, gap -20.371356 points.
- qwen35-4b: graded decode 72.822942 tok/s = 54.671878% of pin 133.2 tok/s; board 54.734084%, gap -0.062206 points. FAST decode 70.451104 tok/s = 52.891219%, gap -1.842865 points. Prefill 3764.355341 tok/s = 94.863045% of pin 3968.2 tok/s; board 105.360113%, gap -10.497068 points.
- nemotron-e4b: graded decode 50.092669 tok/s = 52.453056% of pin 95.5 tok/s; board 52.628691%, gap -0.175635 points. FAST decode 49.364008 tok/s = 51.690060%, gap -0.938631 points. Prefill 5191.786773 tok/s = 114.502818% of pin 4534.2 tok/s; board 132.660006%, gap -18.157188 points.

Instrument provenance only: the frozen anchor class names ROCm RX 9070 XT; no hardware cause is inferred.

Matched-token-basis consistency, not a candidate ruler: llama32-3b graded/FAST decode = 60.392958/62.131888% of the exact re-derived anchor and prefill = 84.093125% of the printed prefill pin; mistral-7b = 79.264490/81.430040% and 97.535494%; llama31-8b = 68.171434/69.858819% and 141.654881%. The other faces have matching prompt numerators, but their decode numerator basis still differs from the anchor; the full recomputation is retained in VERIFICATION.json. None of these values changes the void or the C13 block.

## Required rerun and record duties

Re-run only after the record branch contains the executed head, or an explicit operator order names a different on-record head. Launch the analyzer by repo path with matching launched and banked digests. Pre-register the timed regions, numerator bases, mixed-build declaration, and both rulers. Preserve this bank unchanged as defect evidence. Fix the format and lint findings and complete the content-only identifier work item before any candidate row is presented. No gate change, anchor change, answer-key re-stage, board edit, PR, merge, deploy, or vLLM change is ordered by this ruling.

## Evidence index

- Terminal: https://github.com/marzukia/mlx-rocm/blob/f895b09d554a605f8bb681a9973f7ffc66231961/evidence/p13-1218/r454-g13/TERMINAL.md
- Raw bank: evidence/p13-1218/r454-g13/raw/ at f895b09d554a605f8bb681a9973f7ffc66231961
- Provenance and analyzer hashes: evidence/p13-1218/r454-g13/PROVENANCE.json and scripts/r454_g13_analyze.py at the same head
- Board basis: evidence/p13-1218/BOARD-MANIFEST.json and harness/pins/llama-anchors-9070xt-1209.json at the same head
- Recomputed values: evidence/p13-1218/r454-g13-ruling/VERIFICATION.json
- API containment: GitHub compare 5708a0027ab31b2afe987d608d0153f8447451f5...f895b09d554a605f8bb681a9973f7ffc66231961, status=diverged, merge_base=49898b4e1a185f6b8d4cb999577532cb79140dc1
