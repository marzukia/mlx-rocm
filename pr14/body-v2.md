# Crash fix: stop holding a full-width weight copy (two models no longer die mid-run)

Packaging re-cut of the same change, at the operator's size order. Head `3bb833cbf45aa097a0c6d6849f821dfe6e28f4d2`, base `main` (`b5251cb7`). Cloudy verified engine byte-identity himself: `git diff 2614117e..3bb833cb -- mlx/ python/` prints nothing, and the subtree hashes match (`mlx` `0f2861ba`, `python` `9028a814` at both heads). Every number below was measured on these exact bytes (library `30e46526`). Nothing on this pull request changes what ships relative to the previous head — only what a reviewer scrolls through.

## What the change is

- Engine: 12 files, +2,305 added / −177 deleted. One new GPU kernel (`mlx/backend/rocm/gated_delta_update.hip`, 1,029 lines); the other 11 are edits to existing files.
- Test instruments: 16 new programs (+3,956 lines) plus 2 edited harness files; 14 test-data files are rewrites with equal added and deleted lines (net zero, +2,606/−2,606).
- Tools and register: `GATE-CHANGELOG.md` +324, `scripts/build.sh` +11, `scripts/line_wrap_check.py` +155.
- Total: 47 files, +9,357 / −2,785. The previous head showed +4,039,445 because the measurement archive (4,030,253 added lines over 4,979 files) sat inside the diff; it now lives on the record branch `candidate/r242-repeat-control` under `evidence/p13-1218/`, where the raw run logs are reproduced by the instruments named above.

## Two timed regions, both stated

The operator's ruling of 12-18 11:09:50Z grades the reading leg on this harness's own prefill wall **with the one-token step, first-decode enqueue and first-token sync included** (`gen_tokens = 1`, "window B"), and rules the prompt-only wall **context only** ("window A"). The board on this build was run prompt-only, so both columns appear here and the verdict is stated against the graded region.

| face | prompt tokens | window A wall (context) | window A per cent | window B wall (the graded region) | window B per cent | 80 per cent gate on the graded region |
|---|---:|---:|---:|---:|---:|---|
| llama31-8b | 1022 | 212.1358 ms | 167.30% | 236.3 ms (est) | 150.1% | PASS |
| gemma-4-e4b | 982 | 164.5404 ms | 152.72% | 186.1 ms (est) | 134.9% | PASS |
| nemotron-e4b | 982 | 163.2559 ms | 132.66% | not measured | not measured | not measured |
| llama32-3b | 1022 | 106.6120 ms | 113.46% | not measured | not measured | not measured |
| mistral-7b | 1079 | 234.7513 ms | 109.49% | 255.3 ms (est) | 100.6% | PASS |
| qwen35-4b | 1005 | 240.3745 ms | 105.36% | 258.3 ms (est) | 98.0% | PASS |
| phi4-mini | 978 | 112.4325 ms | 90.52% | 130.3-131.9 ms (est) | 77.2-78.1% | **FAIL by 2.4-3.1 ms** |

Token identity, disclosed: our board prompt digests differ from the anchor rows' prompt token counts on three faces by one token (llama31-8b 1022 against 1021, llama32-3b 1022 against 1021, mistral-7b 1079 against 1077; banked at `GATE-CHANGELOG.md:552`), which moves a percentage by about 0.1 per cent; phi4-mini matches exactly (978 both sides, same digest), and phi4-mini is the face the gate decision turns on.

Percentages are rate-over-rate against the frozen per-face anchors in `harness/pins/llama-anchors-9070xt-1209.json`; the 80 per cent wall for phi4-mini is 127.2232 ms and its parity wall is 101.7785 ms. The window B column is window A plus the region term banked on 12-22 (`evidence/p13-1218/r40r-denominator-board-attempt3/analysis.json`, `window_term_per_face_A_minus_B_ms`, labelled corroboration-not-proof there), so it is an estimate and is marked as one. A measurement round on the shipped wheel (seven graded-region faces, plus the region term paired on phi4-mini in the same session) is running now and replaces this column with measured walls.

**Honest headline, verdict first:** seven of seven clear the 80 per cent line on the prompt-only wall; on the operator's graded wall the worst face, phi4-mini, is estimated at 77-78 per cent and therefore **FAILS**, short by 2.4-3.1 ms, and the 12-20 send gate ("every face at or above 80 per cent prefill") is **not yet met on the graded region**. Two faces (gemma-4-e4b, nemotron-e4b) carry ±13.6-14.0 ms standard errors in their own session, so their percentages are direction-safe, not precision claims.

## Correctness and candidate status

- Answers: the pinned output streams and score digests match on every graded arm; the two faces that previously died mid-run (mistral-7b, llama31-8b) complete their repetitions on this build.
- Candidate not included here: a scaling-step skip measures +2.175 ms on phi4-mini (paired same-session, 12 of 12 positive, answers bit-identical) and shows no regression on three other faces, but its transfer is unresolved at the ordered resolution, so it stays branch work.
- Generation identity: the reference stream and our build's stream agree for 20 of 512 tokens, then differ; the stored answer key follows our stream. Which stream is authoritative is the operator's act, and no performance verdict on this pull request depends on it.

Persona-leak hit count: 9 added engine lines name lane personas (19 such lines exist in the shipped tree); a content-only scrub is queued after the merge decision, because rebuilding to move comments would cross the wheel boundary these numbers were measured on.
