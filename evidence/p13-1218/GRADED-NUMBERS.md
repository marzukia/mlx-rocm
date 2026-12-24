# GRADED NUMBERS — the one place a graded number lives (machine-checked)

Ordered by the operator 2026-12-24, 00:33Z, msgId 1585456381341868174, verbatim: **"Fix the fucking number in the record, harden the build and chart png me so we don't slip back again"** (with **"Cope check ton"** in the same burst). This file is the fix; `scripts/graded_numbers_check.py` is the hardening: it recomputes every percentage below from the wall and the frozen anchor table, refuses any row that lacks the fields that make a number gradeable, refuses a percentage whose session yardstick drifted more than 1.5 ms, and refuses a face whose own between-process spread exceeds the 2.11 ms reproduction band. Run it before any percentage goes into a ruling, a pull-request body or an operator line.

- **Region** is the operator's answer-key region (2026-12-18 11:09:50Z): the frozen r115 timed path, prompt plus one-token step plus first-token sync, generation attached, `max_tokens=1`.
- **State** is the memory-release switch as resolved inside the installed library: `PRESENT` (default ON) is the state PR #14 ships today; `REMOVED` is the deletion candidate.
- **Session** names the bank; `yardstick_delta_ms` is that session's reference-prefill reading against the 12-23 noon pair (91.267 / 91.393 ms); `spread_ms` is the between-process spread of the medians in that bank.
- Percentages of the frozen per-face prefill anchors in `harness/pins/llama-anchors-9070xt-1209.json`. The 80 per cent line is the pull-request gate (operator 2026-12-20 07:0xZ); 100 per cent is the goal (operator 2026-12-20 05:2xZ).

## Current graded numbers (R279, session 2026-12-24T00:22Z–00:27:04Z, 294 s of card, 33 processes, 0 deaths, output digests identical between states)


| ROW 01 | face=gemma-4-e4b | state=PRESENT | region=answer-key-A | wall_ms=167.8604 | prompt_tokens=982 | anchor_key=gemma 4 e4b | pct_of_anchor=149.70 | verdict_vs_80=PASS | session=r279-attempt1 | yardstick_delta_ms=1.031 | spread_ms=0.873 | bank=evidence/p13-1218/r279-region-a-board/attempt1/ |
| ROW 02 | face=llama31-8b | state=PRESENT | region=answer-key-A | wall_ms=222.3518 | prompt_tokens=1022 | anchor_key=llama-3.1-8b | pct_of_anchor=159.61 | verdict_vs_80=PASS | session=r279-attempt1 | yardstick_delta_ms=1.031 | spread_ms=1.388 | bank=evidence/p13-1218/r279-region-a-board/attempt1/ |
| ROW 03 | face=nemotron-e4b | state=PRESENT | region=answer-key-A | wall_ms=169.1345 | prompt_tokens=982 | anchor_key=nemotron | pct_of_anchor=128.05 | verdict_vs_80=PASS | session=r279-attempt1 | yardstick_delta_ms=1.031 | spread_ms=0.110 | bank=evidence/p13-1218/r279-region-a-board/attempt1/ |
| ROW 04 | face=llama32-3b | state=PRESENT | region=answer-key-A | wall_ms=108.6774 | prompt_tokens=1022 | anchor_key=llama-3.2-3b | pct_of_anchor=111.31 | verdict_vs_80=PASS | session=r279-attempt1 | yardstick_delta_ms=1.031 | spread_ms=0.532 | bank=evidence/p13-1218/r279-region-a-board/attempt1/ |
| ROW 05 | face=mistral-7b | state=PRESENT | region=answer-key-A | wall_ms=251.4684 | prompt_tokens=1079 | anchor_key=mistral-7b | pct_of_anchor=102.21 | verdict_vs_80=PASS | session=r279-attempt1 | yardstick_delta_ms=1.031 | spread_ms=0.792 | bank=evidence/p13-1218/r279-region-a-board/attempt1/ |
| ROW 06 | face=qwen35-4b | state=PRESENT | region=answer-key-A | wall_ms=249.8141 | prompt_tokens=1005 | anchor_key=qwen3.5 | pct_of_anchor=101.38 | verdict_vs_80=PASS | session=r279-attempt1 | yardstick_delta_ms=1.031 | spread_ms=0.391 | bank=evidence/p13-1218/r279-region-a-board/attempt1/ |
| ROW 07 | face=phi4-mini | state=PRESENT | region=answer-key-A | wall_ms=121.8805 | prompt_tokens=978 | anchor_key=phi-4-mini | pct_of_anchor=83.51 | verdict_vs_80=PASS | session=r279-attempt1 | yardstick_delta_ms=1.031 | spread_ms=0.696 | bank=evidence/p13-1218/r279-region-a-board/attempt1/ |
| ROW 08 | face=phi4-mini | state=REMOVED | region=answer-key-A | wall_ms=115.7883 | prompt_tokens=978 | anchor_key=phi-4-mini | pct_of_anchor=87.90 | verdict_vs_80=PASS | session=r279-attempt1 | yardstick_delta_ms=1.031 | spread_ms=0.208 | bank=evidence/p13-1218/r279-region-a-board/attempt1/ |

## Superseded numbers (kept visible, never deleted, and not machine-graded)

> SUPERSEDED-01 phi4-mini `wall_ms=128.9090` `pct_of_anchor=78.95` (SE 0.3180, wheel 2c9dfd4e, region A, state PRESENT) — bank `evidence/p13-1218/r251-pair-repeats/RESULT.md`, session 2026-12-23 11:34Z. This is the row the operator locked. It is superseded for grading, not deleted, and the reason is its own audit line, verbatim from that bank: **"Raw three-SE decision: FAIL. Final decision: UNRESOLVED. Within-arm range: 24.782846914604306 ms; scatter unresolved: true"** with **"controls in band: false"**. That session declined to decide; tonight's session decides with tighter internals (six processes agreeing to 0.696 ms) and a yardstick inside 1.1 ms of that same noon pair.

> SUPERSEDED-02 phi4-mini `wall_ms=134.6331 – 136.1432` `pct_of_anchor=74.76 – 75.60` (shipping build, region A, state PRESENT) — banks `r40m` / `r40r`, 2026-12-22, labelled there as churned / configured-state readings.

> NOT-GRADED phi4-mini `wall_ms=132.5972` `pct=76.76` — that figure came from the heavier region (the driver that also times an enqueued next step plus a post-yield cache release) and was struck as a gate figure by RULING-4416; it stands only as a measurement of that other region.

## The stability fact this file exists to keep in front of everyone

State PRESENT on one build, four internally-tight sessions: 134.6–136.1 (12-22), 128.9 (12-23 noon), 121.8–122.8 (12-23 night, three banks). Cross-session spread **7.11 ms**, larger than the 5.34 ms margin by which the same state passes tonight. State REMOVED, three sessions: 116.2483 (R267), 115.7299 (R278), 115.7883 (R279). Cross-session spread **0.52 ms**, tonight's two sessions agreeing to **0.0094 ms**. The wander lives with the memory-release line (within-process repetition scatter: 10.97–16.78 ms with the line in, 3.82–4.40 ms with it out); the mechanism is named but unmeasured until R283 prints the allocator cache counters per repetition.

## Rules attached to this file

1. A percentage that is not in this file may not be presented as a gate verdict. Add the row, run the checker, then quote it.
2. A row whose `yardstick_delta_ms` exceeds 1.5 ms or whose `spread_ms` exceeds 2.11 ms is **UNRESOLVED** regardless of its value, and the checker enforces that.
3. Superseding a number is an act with a named line: the old row moves to the superseded section with the evidence that displaced it. Nothing is deleted (operator 2026-12-23: a sent number is permanent).
