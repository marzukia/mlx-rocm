# GRADED NUMBERS — the one place a graded number lives (machine-checked)

Ordered by the operator 2026-12-24, 00:33Z, msgId 1585456381341868174, verbatim: **"Fix the fucking number in the record, harden the build and chart png me so we don't slip back again"** (with **"Cope check ton"** in the same burst). This file is the fix; `scripts/graded_numbers_check.py` is the hardening: it recomputes every percentage below from the wall and the frozen anchor table, refuses any row that lacks the fields that make a number gradeable, refuses a percentage whose session yardstick drifted more than 1.5 ms, and refuses a face whose own between-process spread exceeds the 2.11 ms reproduction band. Run it before any percentage goes into a ruling, a pull-request body or an operator line.

- **Wheel** names the library binary the row was measured on, and `pr_ships` says whether that binary is what PR #14 builds today. This field exists because of a real error: rows 01-08 were measured on `2c9dfd4e…`, which is the pull-request head PLUS the 42-insertion "Candidate A, Q-in-registers" attention change on `candidate/r230-candidate-a` at head `17b7e495` (`evidence/p13-1218/briefs/r255.md:7`, my own order, and `evidence/p13-1218/r40r-denominator-board/PROVENANCE.md:5` records the pull-request head `ff7bb258` as wheel `637ff91e…`). Calling `2c9dfd4e` "the build the pull request ships" was my mistake, caught by cope-check 4340 (job 4340, BROKEN, 2026-12-24), and row 09 is the pull request's own binary for contrast.
- **Region** is the operator's answer-key region (2026-12-18 11:09:50Z): the frozen r115 timed path, prompt plus one-token step plus first-token sync, generation attached, `max_tokens=1`.
- **State** is the memory-release switch as resolved inside the installed library: `PRESENT` (default ON) is the state PR #14 ships today; `REMOVED` is the deletion candidate.
- **Session** names the bank; `yardstick_delta_ms` is that session's reference-prefill reading against the 12-23 noon pair (91.267 / 91.393 ms); `spread_ms` is the between-process spread of the medians in that bank.
- Percentages of the frozen per-face prefill anchors in `harness/pins/llama-anchors-9070xt-1209.json`. The 80 per cent line is the pull-request gate (operator 2026-12-20 07:0xZ); 100 per cent is the goal (operator 2026-12-20 05:2xZ).

## Current graded numbers (R279, session 2026-12-24T00:22Z–00:27:04Z, 294 s of card, 33 processes, 0 deaths, output digests identical between states)


| ROW 01 | face=gemma-4-e4b | state=PRESENT | region=answer-key-A | wall_ms=167.8604 | prompt_tokens=982 | anchor_key=gemma 4 e4b | pct_of_anchor=149.70 | verdict_vs_80=PASS | session=r279-attempt1 | yardstick_delta_ms=1.031 | spread_ms=0.873 | wheel=2c9dfd4e5611b5defd39e3d745d4c95d | pr_ships=NO (pull-request wheel is 637ff91e27b1ed966bec41335bd6e674) | bank=evidence/p13-1218/r279-region-a-board/attempt1/ | raw_glob=evidence/p13-1218/r279-region-a-board/attempt1/board_gemma-4-e4b_*.json |

| ROW 02 | face=llama31-8b | state=PRESENT | region=answer-key-A | wall_ms=222.3518 | prompt_tokens=1022 | anchor_key=llama-3.1-8b | pct_of_anchor=159.61 | verdict_vs_80=PASS | session=r279-attempt1 | yardstick_delta_ms=1.031 | spread_ms=1.388 | wheel=2c9dfd4e5611b5defd39e3d745d4c95d | pr_ships=NO (pull-request wheel is 637ff91e27b1ed966bec41335bd6e674) | bank=evidence/p13-1218/r279-region-a-board/attempt1/ | token_delta=+1 | raw_glob=evidence/p13-1218/r279-region-a-board/attempt1/board_llama31-8b_*.json |

| ROW 03 | face=nemotron-e4b | state=PRESENT | region=answer-key-A | wall_ms=169.1345 | prompt_tokens=982 | anchor_key=nemotron | pct_of_anchor=128.05 | verdict_vs_80=PASS | session=r279-attempt1 | yardstick_delta_ms=1.031 | spread_ms=0.110 | wheel=2c9dfd4e5611b5defd39e3d745d4c95d | pr_ships=NO (pull-request wheel is 637ff91e27b1ed966bec41335bd6e674) | bank=evidence/p13-1218/r279-region-a-board/attempt1/ | raw_glob=evidence/p13-1218/r279-region-a-board/attempt1/board_nemotron-e4b_*.json |

| ROW 04 | face=llama32-3b | state=PRESENT | region=answer-key-A | wall_ms=108.6774 | prompt_tokens=1022 | anchor_key=llama-3.2-3b | pct_of_anchor=111.31 | verdict_vs_80=PASS | session=r279-attempt1 | yardstick_delta_ms=1.031 | spread_ms=0.532 | wheel=2c9dfd4e5611b5defd39e3d745d4c95d | pr_ships=NO (pull-request wheel is 637ff91e27b1ed966bec41335bd6e674) | bank=evidence/p13-1218/r279-region-a-board/attempt1/ | token_delta=+1 | raw_glob=evidence/p13-1218/r279-region-a-board/attempt1/board_llama32-3b_*.json |

| ROW 05 | face=mistral-7b | state=PRESENT | region=answer-key-A | wall_ms=251.4684 | prompt_tokens=1079 | anchor_key=mistral-7b | pct_of_anchor=102.21 | verdict_vs_80=PASS | session=r279-attempt1 | yardstick_delta_ms=1.031 | spread_ms=0.792 | wheel=2c9dfd4e5611b5defd39e3d745d4c95d | pr_ships=NO (pull-request wheel is 637ff91e27b1ed966bec41335bd6e674) | bank=evidence/p13-1218/r279-region-a-board/attempt1/ | token_delta=+2 | raw_glob=evidence/p13-1218/r279-region-a-board/attempt1/board_mistral-7b_*.json |

| ROW 06 | face=qwen35-4b | state=PRESENT | region=answer-key-A | wall_ms=249.8141 | prompt_tokens=1005 | anchor_key=qwen3.5 | pct_of_anchor=101.38 | verdict_vs_80=PASS | session=r279-attempt1 | yardstick_delta_ms=1.031 | spread_ms=0.391 | wheel=2c9dfd4e5611b5defd39e3d745d4c95d | pr_ships=NO (pull-request wheel is 637ff91e27b1ed966bec41335bd6e674) | bank=evidence/p13-1218/r279-region-a-board/attempt1/ | raw_glob=evidence/p13-1218/r279-region-a-board/attempt1/board_qwen35-4b_*.json |

| ROW 07 | face=phi4-mini | state=PRESENT | region=answer-key-A | wall_ms=121.8805 | prompt_tokens=978 | anchor_key=phi-4-mini | pct_of_anchor=83.51 | verdict_vs_80=PASS | session=r279-attempt1 | yardstick_delta_ms=1.031 | spread_ms=0.696 | wheel=2c9dfd4e5611b5defd39e3d745d4c95d | pr_ships=NO (pull-request wheel is 637ff91e27b1ed966bec41335bd6e674) | bank=evidence/p13-1218/r279-region-a-board/attempt1/ | raw_glob=evidence/p13-1218/r279-region-a-board/attempt1/board_phi4-mini_*.json,evidence/p13-1218/r279-region-a-board/attempt1/pair_r*_on/phi4-mini-ON.json |

| ROW 08 | face=phi4-mini | state=REMOVED | region=answer-key-A | wall_ms=115.7883 | prompt_tokens=978 | anchor_key=phi-4-mini | pct_of_anchor=87.90 | verdict_vs_80=PASS | session=r279-attempt1 | yardstick_delta_ms=1.031 | spread_ms=0.208 | wheel=2c9dfd4e5611b5defd39e3d745d4c95d | pr_ships=NO (pull-request wheel is 637ff91e27b1ed966bec41335bd6e674) | bank=evidence/p13-1218/r279-region-a-board/attempt1/ | raw_glob=evidence/p13-1218/r279-region-a-board/attempt1/pair_r*_off/phi4-mini-OFF.json |

| ROW 09 | face=phi4-mini | state=PRESENT | region=answer-key-A | wall_ms=141.2471 | prompt_tokens=978 | anchor_key=phi-4-mini | pct_of_anchor=72.06 | verdict_vs_80=FAIL | session=r251-attempt1 | yardstick_delta_ms=0.000 | spread_ms=3.4809 | wheel=637ff91e27b1ed966bec41335bd6e674 | pr_ships=NO_LONGER (this was the pull request at head ff7bb258; the head moved to ec9afe46 on 2026-12-24, so that wheel is a prior state, not what the pull request builds today) | bank=evidence/p13-1218/r251-pair-repeats/ | raw_glob=evidence/p13-1218/r251-pair-repeats/attempt1/G*/phi4-mini-unprofiled.json |

Row 09's `yardstick_delta_ms=0.000` is zero **by construction**: that session's own reference phases (91.267 / 91.393 ms) are the pair every later session is compared against, so it cannot be offset from itself. It is not a claim of perfect stability; the noon session's within-process scatter was 11.69–19.22 ms and its own audit called the run UNRESOLVED.

| ROW 10 | face=phi4-mini | state=PRESENT | region=answer-key-A | wall_ms=133.5311 | prompt_tokens=978 | anchor_key=phi-4-mini | pct_of_anchor=76.22 | verdict_vs_80=FAIL | session=r289-attempt1 | yardstick_delta_ms=0.716 | spread_ms=0.310 | wheel=637ff91e27b1ed966bec41335bd6e674 | pr_ships=NO_LONGER (this was the pull request at head ff7bb258; the head moved to ec9afe46 on 2026-12-24, so that wheel is a prior state, not what the pull request builds today) | bank=evidence/p13-1218/r289-pr-wheel/attempt1/ | raw_glob=evidence/p13-1218/r289-pr-wheel/attempt1/graded/r289_on_*/phi4-mini-ON.json |

| ROW 11 | face=phi4-mini | state=REMOVED | region=answer-key-A | wall_ms=127.1291 | prompt_tokens=978 | anchor_key=phi-4-mini | pct_of_anchor=80.06 | verdict_vs_80=UNRESOLVED | session=r289-attempt1 | yardstick_delta_ms=0.498 | spread_ms=0.128 | wheel=637ff91e27b1ed966bec41335bd6e674 | pr_ships=NO_LONGER (this was the pull request at head ff7bb258; the head moved to ec9afe46 on 2026-12-24, so that wheel is a prior state, not what the pull request builds today) | bank=evidence/p13-1218/r289-pr-wheel/attempt1/ | raw_glob=evidence/p13-1218/r289-pr-wheel/attempt1/graded/r289_off_*/phi4-mini-OFF.json |

## Superseded numbers (kept visible, never deleted, and not machine-graded)

> SUPERSEDED-01 phi4-mini `wall_ms=128.9090` `pct_of_anchor=78.95` (SE 0.3180, wheel 2c9dfd4e, region A, state PRESENT) — bank `evidence/p13-1218/r251-pair-repeats/RESULT.md`, session 2026-12-23 11:34Z. This is the row the operator locked. It is superseded for grading, not deleted, and the reason is its own audit line, verbatim from that bank: **"Raw three-SE decision: FAIL. Final decision: UNRESOLVED. Within-arm range: 24.782846914604306 ms; scatter unresolved: true"** with **"controls in band: false"**. That session declined to decide; tonight's session decides with tighter internals (six processes agreeing to 0.696 ms) and a yardstick inside 1.1 ms of that same noon pair.

> SUPERSEDED-02 phi4-mini `wall_ms=134.6331 – 136.1432` `pct_of_anchor=74.76 – 75.60` (shipping build, region A, state PRESENT) — banks `r40m` / `r40r`, 2026-12-22, labelled there as churned / configured-state readings.

> NOT-GRADED phi4-mini `wall_ms=132.5972` `pct=76.76` — that figure came from the heavier region (the driver that also times an enqueued next step plus a post-yield cache release) and was struck as a gate figure by RULING-4416; it stands only as a measurement of that other region.

### What R289 settled about the pull request's own binary (session 2026-12-24 01:11Z-01:17Z, 83 s of card, 6 graded processes, 0 deaths, output digest `adc48af7…` identical in all six)

- Row 10 is the pull request **exactly as it stands**: **133.5311 ms = 76.22 per cent — FAIL, 6.3079 ms short** of the 127.2232 ms line.
- Row 11 is the pull request **plus the memory-clear deletion and nothing else**: 127.1291 ms = **80.06 per cent**, which is **0.0941 ms inside the line — 2.3 standard errors of its own three-process median, and one tenth of that state's measured cross-session wander (0.52 ms)**. The honest word is **UNRESOLVED at the line**, not pass; a pass would be a coin toss decided by the last digit.
- The paired deletion step measured inside this session is **6.4020 ms** (round-matched 6.4611 ms), the third independent confirmation of a ~6.2-6.7 ms cost, on a third session and a second binary.

## The build term, so nobody mixes the two again

Within one session, alternating arms, the pull-request wheel `637ff91e…` and the candidate wheel `2c9dfd4e…` differ by **12.945257 ms (SE 0.735063)** on phi4-mini (`evidence/p13-1218/r251-pair-repeats/RESULT.md:11`). That is the Q-in-registers attention change, and it is NOT in the pull request. The same-build session wander is **7.1110 ms** (`evidence/p13-1218/r273-original-graded-driver/terminal.md:8`, the noon locked row against tonight). An earlier line in this file called 13.7 ms a session spread; that was a cross-build subtraction with the build term folded in — corrected here, kept visible as an error.

## The stability fact this file exists to keep in front of everyone

State PRESENT on the candidate wheel `2c9dfd4e`, three internally-tight sessions: 128.9 (12-23 noon), 121.8–122.8 (12-23 night, two banks). Cross-session spread **7.11 ms**, larger than the 5.34 ms margin by which the same state passes tonight. State REMOVED, three sessions: 116.2483 (R267), 115.7299 (R278), 115.7883 (R279). Cross-session spread **0.52 ms**, tonight's two sessions agreeing to **0.0094 ms**. The wander lives with the memory-release line (within-process repetition scatter: 10.97–16.78 ms with the line in, 3.82–4.40 ms with it out); the mechanism is named but unmeasured until R283 prints the allocator cache counters per repetition.

## Rules attached to this file

1. A percentage that is not in this file may not be presented as a gate verdict. Add the row, run the checker, then quote it.
2. A row whose `yardstick_delta_ms` exceeds 1.5 ms or whose `spread_ms` exceeds 2.11 ms is **UNRESOLVED** regardless of its value, and the checker enforces that.
3. Superseding a number is an act with a named line: the old row moves to the superseded section with the evidence that displaced it. Nothing is deleted (operator 2026-12-23: a sent number is permanent).


### Build-label move, 2026-12-24 02:38:43Z (my own scan of the remote, written before any new number)

Pull request #14's head moved from `ff7bb258` to `ec9afe46` (`4108bb36` carrying the 42-line attention change, `ec9afe46` carrying the default-OFF overlay). **Consequence for this file:** `637ff91e…` is the wheel of the pull request's PRIOR state, so rows 09, 10 and 11 are labelled `pr_ships=NO_LONGER` — they remain the graded numbers for that state and for that wheel, and nothing may call them today's shipped number. `2c9dfd4e…` (rows 01-08) was the candidate build, now the content the pull request carries, but the pull request's own **rebuilt** wheel has not been measured yet; that measurement is R294 leg 2 and until it lands no row in this file may be labelled as what the pull request ships today. A head move changes the binary, so it changes the label — the numbers themselves are untouched.
