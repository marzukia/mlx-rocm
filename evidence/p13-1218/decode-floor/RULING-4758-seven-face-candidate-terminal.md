# RULING-4758 — seven-face candidate terminal

VERDICT: FAIL-WITH-FINDINGS for the merge gate; diagnostic speed rows only. Pull request #23 remains open and is not merge-ready. The published board remains 0/10, exactness remains blocked, and the MTP gate is not judged.

This ruling adds the labelled seven-face terminal and supersedes only the pending-status statement in RULING-4756 for that terminal. It does not supersede the exactness finding or any earlier ruling.

## Four-fetch evidence read this turn

- Actual commit: 7d8c14679048234784af77bcd32516ef5c6daf56 is contained in candidate/r242-repeat-control. Its diff is the CI formatter commit; the relevant source change is the packed word-output default in harness/f32_logits.py, changed from 0 to 1 by b07fa38027b379f4fd36a655d93be12dc6a49977. The executed tip reads the default as 1 with the environment flag absent. Pull request head 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 is not contained in the record branch.
- Files at tip: the git tree contains 18482 tracked files, including the board manifest, frozen pins, harness/f32_logits.py, mlx/backend/rocm/quantized/qmm.hip, and the board scripts.
- Checks: the open pull-request count is one, #23. GitHub reports nine check runs at the pull request head: five successful and four skipped; the pull request is open with mergeable state blocked and zero reviews. The current record head has no check runs.
- Numbers: Jimmy’s terminal and analysis were fetched from his links. The session says GATE13_DONE at 2026-12-29T06:59:13Z, elapsed 987 seconds, 35/35 result files, and seven candidate rows. I independently counted 75 unique raw-manifest entries and 35 per-process JSON paths. The downloaded analysis MD5 matches its manifest entry; the remaining raw payload was not independently readable, so the card’s 75/75 MD5 claim is not independently re-run here.
- Every percentage was recomputed from the absolutes in the analysis and the frozen printed pins. Graded rows at or above 80% decode: 2/7. Fast rows at or above 80%: 4/7. The banked board remains 0/7 autoregressive rows at or above 80%, and no candidate row was published into it.

## Candidate rows against the banked baseline

- llama32-3b: graded decode from 60.310866% to 78.127756% of the frozen reference; decode deficit 41.666626 tok/s; fast decode 80.846576%; prefill 6941.570951 tok/s = 82.162381% of the frozen reference; device ROCm RX 9070 XT.
- phi4-mini: graded decode from 64.916115% to 79.803896% of the frozen reference; decode deficit 22.559049 tok/s; fast decode 82.068293%; prefill 5516.290405 tok/s = 57.406941% of the frozen reference; device ROCm RX 9070 XT.
- mistral-7b: graded decode from 79.244312% to 83.865559% of the frozen reference; decode deficit 17.586541 tok/s; fast decode 86.456610%; prefill 3967.499798 tok/s = 94.511537% of the frozen reference; device ROCm RX 9070 XT.
- llama31-8b: graded decode from 67.889220% to 83.576849% of the frozen reference; decode deficit 17.063654 tok/s; fast decode 86.202796%; prefill 4050.628270 tok/s = 140.661467% of the frozen reference; device ROCm RX 9070 XT.
- gemma-4-e4b: graded decode from 46.621985% to 55.944187% of the frozen reference; decode deficit 47.492166 tok/s; fast decode 54.991062%; prefill 5347.619405 tok/s = 136.844757% of the frozen reference; device ROCm RX 9070 XT.
- qwen35-4b: graded decode from 54.734084% to 71.060664% of the frozen reference; decode deficit 38.547196 tok/s; fast decode 68.080036%; prefill 3911.267240 tok/s = 98.565275% of the frozen reference; device ROCm RX 9070 XT.
- nemotron-e4b: graded decode from 52.628691% to 63.114531% of the frozen reference; decode deficit 35.225623 tok/s; fast decode 62.052058%; prefill 5371.223695 tok/s = 118.460229% of the frozen reference; device ROCm RX 9070 XT.

## Ruling

Accept only the candidate speed rows as diagnostic evidence. The graded ruler fails five faces, the fast ruler is not a substitute for the graded ruler, full-stream logits were not measured in this speed round, and C13 remains FAIL_C13 / EXACTNESS_BLOCKED. No score pass, chart, answer-key change, board publication, merge, or pull-request readiness is claimed. The MTP gate remains pending and the three MTP legs remain unjudged.
