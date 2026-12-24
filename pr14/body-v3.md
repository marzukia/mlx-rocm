# Crash fix: stop holding a full-width weight copy (two models no longer die mid-run)

Packaging re-cut of the same change, at the operator's size order. Head `3bb833cbf45aa097a0c6d6849f821dfe6e28f4d2`, base `main` (`b5251cb7`). Cloudy verified engine byte-identity himself: `git diff 2614117e..3bb833cb -- mlx/ python/` prints nothing, and the subtree hashes match (`mlx` `0f2861ba`, `python` `9028a814` at both heads). Every graded number below was measured on these exact bytes (library `30e46526`, source `3bb833cb`) in three sessions on one probe build: `evidence/p13-1218/r431-graded-region/attempt2-clean/` (9 arms, 66 s), `r433-reproducibility/attempt1-clean/` (7 arms, 51 s) and `r434-paired-graded/attempt1-clean/` (4 arms, 26 s) on the record branch — 20 timed arms, 143 seconds of card. Nothing on this pull request changes what ships relative to the previous head — only what a reviewer scrolls through.

## What the change is

- Engine: 12 files, +2,305 added / −177 deleted. One new GPU kernel (`mlx/backend/rocm/gated_delta_update.hip`, 1,029 lines); the other 11 are edits to existing files.
- Test instruments: 16 new programs (+3,956 lines) plus 2 edited harness files; 14 test-data files are rewrites with equal added and deleted lines (net zero, +2,606/−2,606).
- Tools and register: `GATE-CHANGELOG.md` +324, `scripts/build.sh` +11, `scripts/line_wrap_check.py` +155.
- Total: 47 files, +9,357 / −2,785. The previous head showed +4,039,445 because the measurement archive (4,030,253 added lines over 4,979 files) sat inside the diff; it now lives on the record branch `candidate/r242-repeat-control` under `evidence/p13-1218/`, and the instruments named above reproduce the board from it.

## The graded region, measured on this build

The operator's ruling of 12-18 11:09:50Z grades the reading leg on this harness's own wall **with the one-token step, first-decode enqueue and first-token sync included** (`gen_tokens = 1`), and rules the prompt-only wall context only. Both columns are below; the gate verdict is stated against the graded column.

| face | prompt tokens | graded wall | per cent of frozen reference | 80 per cent gate | prompt-only wall (context) | prompt-only per cent |
|---|---:|---:|---:|---|---:|---:|
| llama31-8b | 1022 | 233.7226 ms | 151.85% | PASS | 212.1358 ms | 167.30% |
| gemma-4-e4b | 982 | 186.7520 ms | 134.56% | PASS | 164.5404 ms | 152.72% |
| nemotron-e4b | 982 | 185.4611 ms | 116.78% | PASS | 163.2559 ms | 132.66% |
| llama32-3b | 1022 | 116.8759 ms | 103.50% | PASS | 106.6120 ms | 113.46% |
| mistral-7b | 1079 | 254.9019 ms | 100.84% | PASS | 234.7513 ms | 109.49% |
| qwen35-4b | 1005 | 259.6604 ms | 97.54% | PASS | 240.3745 ms | 105.36% |
| phi4-mini | 978 | seven arms, observed range 134.0993-137.5081 ms (mean 135.8116 ms) | 74.02-75.90% (mean 74.94%) | **FAIL, short by 6.88-10.28 ms in every reading** | 112.4325 ms | 90.52% |

Percentages are rate-over-rate against the frozen per-face anchors in `harness/pins/llama-anchors-9070xt-1209.json`; the 80 per cent wall for phi4-mini is 127.2232 ms and its parity wall is 101.7785 ms. For the six passing faces the graded column is the mean of the two board sessions (R431 and R433, two arms each); for phi4-mini the row is quoted as a range because it has seven graded arms across three sessions. Cross-session agreement, measured: the six faces moved 0.20-2.20 ms between the two board sessions, and the paired round on phi4-mini widened its observed graded spread to 3.41 ms across seven arms. That is an OBSERVED spread, not a confidence interval: the two-standard-error working band on the same arms is about plus or minus 5.3 ms, so no stability claim tighter than that is being made, and no verdict in this table depends on one. The phi4-mini graded wall also carries a same-session control arm at 135.0697 ms (0.970 ms repeat spread). Its region term was read in that session at 16.0056 ms, which is CONSISTENT with — not a replacement for — the 17.9-19.5 ms term banked on 12-22, since the record's own paired windows from 12-23 bracket it at 13.6361 and 17.2943 ms; a paired prompt-only/graded round is running to settle the term, and the gate verdict does not depend on it.

**Honest headline, verdict first: six of seven models clear the 80 per cent line on the operator's graded region; the seventh, phi4-mini, FAILS in every reading ever taken on this build — 74.02 to 75.90 per cent, 6.88 to 10.28 ms short of the line.** It is not a statistic-selection artifact: all 70 individual graded repetitions across three sessions and seven timed arms sit above the wall, and the fastest single repetition recorded anywhere on that face (128.9688 ms) still misses the line by 1.7455 ms. The six passing faces sit 34.2-210.0 ms inside their own walls.

Two caveats travel with the table and are stated here rather than in a footnote: the PROMPT-ONLY column comes from a single earlier session whose own standard errors on gemma-4-e4b and nemotron-e4b were ±13.6-14.0 ms, so that column is context with soft precision while the graded column is the two-session mean described above; and our board prompt digests differ from the anchor rows' token counts by one token on three faces (llama31-8b 1022 against 1021, llama32-3b 1022 against 1021, mistral-7b 1079 against 1077, banked at `GATE-CHANGELOG.md:552`), a 0.1 per cent effect, while phi4-mini matches exactly at 978 both sides.

## Correctness and candidate status

- Answers: the pinned output streams and score digests match on every graded arm; the two faces that previously died mid-run (mistral-7b, llama31-8b) complete their repetitions on this build.
- Candidate not included here (measured, `evidence/p13-1218/r430-powered-transfer/` at 9cf3d770 on the record branch): a scaling-step skip gains 1.95 / 1.71 / 2.47 / 1.95 ms on phi4-mini / llama31-8b / qwen35-4b / mistral-7b prompt walls — 32 paired same-session comparisons, 31 of 32 positive, answers bit-identical in all 64 arms, no face slower than its control. The transfer is CONFIRMED, but three of four faces land 0.05-0.29 ms below the 2.0 ms acceptance bar set for levers in this lane, and applied to the graded wall above it still leaves phi4-mini failing (132.88 ms, 76.59 per cent, still 5.66 ms short of the line), so it stays branch work and is not part of this pull request. It also rides a different library build, so shipping it requires its own build and a re-measured board.
- Generation identity: the reference stream and our build's stream agree for 20 of 512 tokens, then differ; the stored answer key follows our stream. Which stream is authoritative is the operator's act, and no performance verdict on this pull request depends on it.

Persona-leak hit counts, with their scopes stated because an earlier version of this line conflated two scans: 9 added lines in the engine diff (19 such lines in the shipped engine tree), 169 added lines across the whole pull-request diff (434 in the full PR-visible tree, dominated by the lane register and instrument headers). A content-only scrub is queued after the merge decision, because re-editing engine comments would cross the wheel boundary these numbers were measured on.

Reviewer-path note, held for the operator's decision: `scripts/build.sh:40` calls `scripts/p7_overlay.py`, which this re-cut deleted, so the reproduce instruction fails from a clean checkout of this head. A verified one-file fix exists and is NOT folded in here — `candidate/r432-p7-overlay` at `9ac9530b` restores the byte-identical 148-line instrument (engine untouched; the pull request would become 48 files, +9,505 / −2,785). It waits for the operator's word: fold it before the merge, or land it as the first follow-up.
