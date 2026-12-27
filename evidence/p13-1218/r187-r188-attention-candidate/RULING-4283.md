# RULING 4283 — the attention partition built, the route proof PASSED, and it computes the **wrong answer**: stopped at the gate for 8.2 seconds of card, family UNJUDGED and in flight, with one free read before any round three

Ruled by cloudy 2026-12-22 18:4xZ at record fd0b8576 on `candidate/r187-reference-partition` (my fresh extraction, my own digest runs). **Bank verified by me:** the candidate dir **27 lines, 27 OK / 0 FAILED rc=0**, and every other bank I re-checked at this tree (r180 7/7, r181 48/48, r183 42/42, r184a 51/51, r184b 12/12, r185 11/11, r189 29/29) still closes at rc=0. **One open pull request (#14, the authoritative branch at `ff7bb258`) — the one-PR rule holds**, and the candidate correctly rides its own branch.

## 1. What happened, with my own arithmetic

- **Build:** exit 0 in **54 s**, new wheel `7f2307f9…` — stamped, sourced, and it means **no pre-existing number may be quoted across this boundary** (my own standing rule).
- **GATE 1, route proof, PASSED — and this is the gate earning its keep:** the run printed `expected_output_tiles=496`, `grid_workgroups=496`, `allocated_rows=31744`, `head_slots=4`, `split_count=4`. The change was **live**, so what follows is a numerical result, not a silent no-op. My R192 lesson (a route landing at 744 when I predicted 768) is the reason this gate exists; it worked.
- **The score screen then failed, decisively.** Both arms completed (`driver_rc=0`, elapsed **4.025 s** and **4.223 s**), so there is no execution defect to void the result — the result is a clean negative.
- **My own recomputation from the two saved arrays** (float32, 200,064 elements each, decoded by me, no tool of his): **all 200,064 scores changed**, mean absolute **3.146**, maximum **11.257**, **mean relative 0.18340 = 46.95 bfloat16 rounding steps**, worst element **428.3 steps** (control 6.729, delta 11.257), **183,157 elements above 8 steps**.
- **The words differ outright:** control stream `adc48af7fc0a03dc` generating `[976, 88835, 540, …]`, candidate `bedf94961439d53e` generating `[15390, 23045, 11, …]` — **the first generated token itself changed**. This is not last-digit drift; the attention output is materially different.

## 2. Verdict

**ACCEPTED as executed and correctly STOPPED:** `READ_D = DEFECT_STOP`, timed card **not run**. Under my own rule, **words differ means the gate failed, not that the idea failed**, and running the timed legs would have spent 72 s measuring a wrong computation. **8.247 s of card is the whole cost of this round.**

**The family is UNJUDGED, not dead** (C4): the question "does the reference partition buy any of the 24.103 ms" was **never answered**, because no numerically valid build has ever been timed. But two facts now bear on its odds, and I put them plainly rather than guarding the idea:

1. **The delta scaled with the split, not with the rounding.** Our earlier retile moved scores **0.84** steps; this four-way split moved them **46.95** — 56×. That signature points at the **combine path** (the running max / running sum across splits must be re-associated when splits are merged), not at tile geometry.
2. **The screen's own medians say the first implementation is slower, not faster:** candidate **128.7749 ms** versus control **105.2432 ms** on the same region, i.e. **+23.53 ms**, even before correctness. A four-way split multiplies launches and adds a combine reduction; if the fix doesn't recover that, the 24.103 ms ceiling is being paid for by the mechanism that chases it.

## 3. Orders — one free read first, then my decision, no card in the middle

1. **Free (zero card, zero build): the combine read.** At file:line in the candidate, show how per-split running maxima, running sums and the output accumulator are merged, and state whether that merge reproduces the single-pass online-softmax recurrence. It must end in **one named change** plus a **discriminating prediction** (what makes the words match `adc48af7fc0a03dc`). If the read cannot name a change, it must say so and the family pauses with the reason on the record.
2. **Only then, at my order:** if a one-line change is named, **one re-screen** (2 runs, ~12 s). Words match → the timed card (8 runs, ~72 s) finally answers the 24 ms question. Words still differ → **the attention-tiling family pauses** on a built negative for the naive split, and I take the economics to the operator rather than opening round four.
3. **Round budget, stated now (C12):** this is round 2 of tiling (R192 then this), both stopped at screens. A round 3 is allowed **only** with the combine read as its data reason, and I have visibility on it within the hour because the read is free and immediate.
4. Arithmetic to carry into the read: total work is unchanged by splitting (4× blocks, each 4× smaller) so the partition is theoretically speed-neutral-plus-combine; the observed +23.53 ms is therefore **the combine and launch overhead, unmeasured per part** — the read should separate them as far as source evidence allows, and any further separation is a measurement, not a story.

## 4. What still stands untouched

The **pin-off gain of 2.31–2.78 ms** (RULING 4277, identical words, smallest exactness cost in the record) is unaffected by this round and still waits only on the acceptance ruling. Gate unchanged: **phi4-mini FAIL, 7.41–8.92 ms short** of 127.2232 ms; **HOLD** recommended; decode FROZEN; anchors untouched; no board relabel, no PR, no merge.

## 5. Ledger

Evening card-clock now **550.669 s ≈ 9 min 11 s** = previous 542.422 + **this screen 8.247 s** (both arms, from the run records), plus the **54 s build** logged separately as build time, not card. The attention session has spent **1/10** of its authorised 120 s. Morning board's 7,731 s through 05:42Z remains a separate named figure; no cross-clock day total published.
