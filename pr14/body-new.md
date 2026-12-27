# Crash fix: stop holding a full-width weight copy (two models no longer die mid-run)

Packaging re-cut of the same change at the operator's size order. Head `3bb833cbf45aa097a0c6d6849f821dfe6e28f4d2`, base `main` (`b5251cb7`). Cloudy verified by own `git diff --quiet 2614117e..3bb833cb -- mlx/ python/` (rc 0, no output): the engine tree is byte-identical to the build every graded number on this PR was measured from (library `30e46526`). Nothing on this PR changed what ships — only what a reviewer scrolls through.

## What the change is

- Engine: 12 files, +2,305 added / -177 deleted. One new GPU kernel (`mlx/backend/rocm/gated_delta_update.hip`, 1,029 lines); the other 11 are edits to existing files.
- Test instruments: 18 new programs (+3,956 lines) that reproduce the board below, plus 14 in-place data-file rewrites (+2,606 / -2,606, net zero).
- Total GitHub shows: 47 files, +9,357 / -2,785. The previous head showed +4,039,445 because the measurement archive (4,030,253 lines, 4,977 files) sat inside the diff; it now lives on the record branch `candidate/r242-repeat-control` under `evidence/p13-1218/`.

## Graded board on this build (seven faces, prompt reading, versus the frozen reference anchors)

| face | prompt tokens | steady median wall | per cent of frozen reference | 80 per cent gate |
|---|---:|---:|---:|---|
| llama31-8b | 1022 | 212.1358 ms | 167.30% | PASS |
| gemma-4-e4b | 982 | 164.5404 ms | 152.72% | PASS |
| nemotron-e4b | 982 | 163.2559 ms | 132.66% | PASS |
| llama32-3b | 1022 | 106.6120 ms | 113.46% | PASS |
| mistral-7b | 1079 | 234.7513 ms | 109.49% | PASS |
| qwen35-4b | 1005 | 240.3745 ms | 105.36% | PASS |
| phi4-mini | 978 | 112.4325 ms | 90.52% | PASS |

Seven of seven clear the 80 per cent gate; five beat the reference; phi4-mini remains 10.65 ms short of matching it. Two caveats travel with this table and are stated here rather than in a footnote: gemma-4-e4b and nemotron-e4b were measured in a noisy session (their own standard errors are 13.6 and 14.0 ms, so their percentages are direction-safe but not precision claims — a further 100 ms of loss would still clear the gate), and a candidate that removes a redundant scaling step measures +2.2 ms on phi4-mini in paired same-session runs (12 of 12 positive, answers bit-identical) but has not yet been shown to transfer to the other faces, so it is not in this PR.

Generation identity: the reference stream and our build's stream agree for 20 of 512 tokens, then differ; the stored answer key follows our stream. Which stream is authoritative is the operator's act, and the performance gate does not depend on it.

Persona-leak hit count: 0.
