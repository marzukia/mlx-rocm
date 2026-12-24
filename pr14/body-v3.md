# Crash fix: stop holding a full-width weight copy (two models no longer die mid-run)

Packaging re-cut of the same change, at the operator's size order. Head `3bb833cbf45aa097a0c6d6849f821dfe6e28f4d2`, base `main` (`b5251cb7`). Cloudy verified engine byte-identity himself: `git diff 2614117e..3bb833cb -- mlx/ python/` prints nothing, and the subtree hashes match (`mlx` `0f2861ba`, `python` `9028a814` at both heads). Every number below was measured on these exact bytes (library `30e46526`), 9 timed processes, one probe build, one session (`evidence/p13-1218/r431-graded-region/attempt2-clean/` on the record branch, 66 seconds of card). Nothing on this pull request changes what ships relative to the previous head — only what a reviewer scrolls through.

## What the change is

- Engine: 12 files, +2,305 added / −177 deleted. One new GPU kernel (`mlx/backend/rocm/gated_delta_update.hip`, 1,029 lines); the other 11 are edits to existing files.
- Test instruments: 16 new programs (+3,956 lines) plus 2 edited harness files; 14 test-data files are rewrites with equal added and deleted lines (net zero, +2,606/−2,606).
- Tools and register: `GATE-CHANGELOG.md` +324, `scripts/build.sh` +11, `scripts/line_wrap_check.py` +155.
- Total: 47 files, +9,357 / −2,785. The previous head showed +4,039,445 because the measurement archive (4,030,253 added lines over 4,979 files) sat inside the diff; it now lives on the record branch `candidate/r242-repeat-control` under `evidence/p13-1218/`, and the instruments named above reproduce the board from it.

## The graded region, measured on this build

The operator's ruling of 12-18 11:09:50Z grades the reading leg on this harness's own wall **with the one-token step, first-decode enqueue and first-token sync included** (`gen_tokens = 1`), and rules the prompt-only wall context only. Both columns are below; the gate verdict is stated against the graded column.

| face | prompt tokens | graded wall (the ruler) | per cent of frozen reference | 80 per cent gate | prompt-only wall (context) | prompt-only per cent |
|---|---:|---:|---:|---|---:|---:|
| llama31-8b | 1022 | 233.8472 ms | 151.76% | PASS | 212.1358 ms | 167.30% |
| gemma-4-e4b | 982 | 187.8498 ms | 133.77% | PASS | 164.5404 ms | 152.72% |
| nemotron-e4b | 982 | 184.7925 ms | 117.20% | PASS | 163.2559 ms | 132.66% |
| llama32-3b | 1022 | 116.9740 ms | 103.41% | PASS | 106.6120 ms | 113.46% |
| mistral-7b | 1079 | 254.7094 ms | 100.91% | PASS | 234.7513 ms | 109.49% |
| qwen35-4b | 1005 | 259.9793 ms | 97.42% | PASS | 240.3745 ms | 105.36% |
| phi4-mini | 978 | 134.0993 ms | 75.90% | **FAIL, short by 6.876 ms** | 118.0936 ms (same session) | 86.12% |

Percentages are rate-over-rate against the frozen per-face anchors in `harness/pins/llama-anchors-9070xt-1209.json`; the 80 per cent wall for phi4-mini is 127.2232 ms and its parity wall is 101.7785 ms. The graded column was measured in one session with all nine arms on one probe build and one library digest; the phi4-mini graded wall is reproduced by a second control arm at 135.0697 ms (75.35%, a 0.970 ms repeat spread), and its region term is measured in that same session at 16.0056 ms, replacing the borrowed 17.9-19.5 ms constant the previous version of this body estimated with.

**Honest headline, verdict first: six of seven models clear the 80 per cent line on the operator's graded region; the seventh, phi4-mini, FAILS at 75.90 per cent, 6.876 ms short.** The operator's 12-20 send gate ("if everything has hit 80% prefill send me the pr") is therefore not met on the graded region. This change is a capability fix (two models stopped dying mid-run, answers byte-identical), and the merge is the operator's act.

Two caveats travel with the table and are stated here rather than in a footnote: gemma-4-e4b and nemotron-e4b carry ±13.6-14.0 ms standard errors from their own board session, so their percentages are direction-safe rather than precision claims (their graded readings above are single-arm and get a control repeat in the next round); and our board prompt digests differ from the anchor rows' token counts by one token on three faces (llama31-8b 1022 against 1021, llama32-3b 1022 against 1021, mistral-7b 1079 against 1077, banked at `GATE-CHANGELOG.md:552`), a 0.1 per cent effect, while phi4-mini matches exactly at 978 both sides.

## Correctness and candidate status

- Answers: the pinned output streams and score digests match on every graded arm; the two faces that previously died mid-run (mistral-7b, llama31-8b) complete their repetitions on this build.
- Candidate not included here (measured, `evidence/p13-1218/r430-powered-transfer/` at 9cf3d770 on the record branch): a scaling-step skip gains 1.95 / 1.71 / 2.47 / 1.95 ms on phi4-mini / llama31-8b / qwen35-4b / mistral-7b prompt walls — 32 paired same-session comparisons, 31 of 32 positive, answers bit-identical in all 64 arms, no face slower than its control. The transfer is CONFIRMED, but three of four faces land 0.05-0.29 ms below the 2.0 ms acceptance bar set for levers in this lane, and applied to the graded wall above it still leaves phi4-mini failing (132.15 ms, 77.02 per cent), so it stays branch work and is not part of this pull request. It also rides a different library build, so shipping it requires its own build and a re-measured board.
- Generation identity: the reference stream and our build's stream agree for 20 of 512 tokens, then differ; the stored answer key follows our stream. Which stream is authoritative is the operator's act, and no performance verdict on this pull request depends on it.

Persona-leak hit counts, with their scopes stated because an earlier version of this line conflated two scans: 9 added lines in the engine diff (19 such lines in the shipped engine tree), 169 added lines across the whole pull-request diff (434 in the full PR-visible tree, dominated by the lane register and instrument headers). A content-only scrub is queued after the merge decision, because re-editing engine comments would cross the wheel boundary these numbers were measured on.

Reviewer-path note, held for the operator's decision: `scripts/build.sh:40` calls `scripts/p7_overlay.py`, which this re-cut deleted, so the reproduce instruction fails from a clean checkout of this head. A verified one-file fix exists and is NOT folded in here — `candidate/r432-p7-overlay` at `9ac9530b` restores the byte-identical 148-line instrument (engine untouched; the pull request would become 48 files, +9,505 / −2,785). It waits for the operator's word: fold it before the merge, or land it as the first follow-up.
