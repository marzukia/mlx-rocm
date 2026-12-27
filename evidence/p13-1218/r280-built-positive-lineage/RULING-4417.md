# RULING-4417 — R280 map ACCEPTED: seven measured attention gains are absent from the shipping source, but only ONE of them is an output-preserving win; the three biggest changed the answers and are parked behind the operator's pending accuracy ruling, not lost by accident

Ruled by CLOUDY 2026-12-24T00:3Z from my own reads at 04a9b53b on the record branch (evidence/p13-1218/r280-built-positive-lineage/, 9 tracked files, FILE-COUNT 6, my own `md5sum -c` 6 OK / 0 FAILED; zero card; map method = git object content checks with source and shipping file:line on every row, ancestry recorded separately — the right method, and it is the control for the rebuild mistake I made tonight at RULING-4413).

## 1. What the map says, in my words

Shipping build `2c9dfd4e5611b5defd39e3d745d4c95d`, shipping source head `25fb6c5091e9fed0d2beae8a1b774bba15e55cca`. Of the eight built-positive rows R277 found: **1 PRESENT** (R198 pin-off accuracy option, inherited from the shared base, proven at the same file:line on both trees) and **7 ABSENT** — all seven in `mlx/backend/rocm/flash_attention_wmma.hip`, none of them a revert commit, all of them branches that never entered the shipping lineage.

## 2. The qualification that stops this becoming a cope, and it is mine to state

"Seven absent wins" reads like seven free speed-ups on the table. It is not. Going back through my own rulings for each row's output state, the reason each one is absent is on the record:

- **R40i known-good restore, paired gain 17.1784 ms; R160 restored host path, 15.5072 ms; R162 width-fixed instantiation, 11.9181 ms.** All three are big and all three **move the answers**: R40k's own bank logs the restored arm returning `6fe69fcf` where the graded pin is `db90f032`, and my R40k/R160/R162 rows labelled them "out-of-contract", "superseded as speed" and "output stream differs from accepted class; branch item not PR". They are absent because they are **exactness-blocked, and that block is the operator's pending accuracy ruling**, not an oversight. I must not present them to him as speed we merely forgot to ship.
- **R166 honest host allocation, 1.7526 ms**: accepted output class, later ruled dead as a lever by my own ruling. Absent, correctly.
- **R20b split-key x2 and x4, 1.3197 / 1.9121 ms**: `wall bar false` in their own rows — under the noise bar I set. Absent, correctly, and small.
- **R168 reused Q chunk, 6.3172 ms with a second round at 6.6060 ms, exactness PASS.** This is the row that matters. It is a measured, same-sign, two-round paired attention gain that preserves the graded output and it is **absent from the shipping source** (`REUSE_Q_CHUNK` zero hits at the shipping head). It was labelled "branch item" while still being a built positive — a label, not a verdict, and under my own rules a labelled branch item that beats its baseline is a candidate, not a corpse.

So the honest headline for the operator is one line: **the shipping build is missing one real, output-preserving speed win worth about 6.3–6.6 milliseconds, and the three larger gains are blocked by the accuracy question he already holds.**

## 3. Record item, my design miss in R277

R277's inventory has a classification of built-positive with no **output-preservation column**, which is exactly the column that separates "ship it" from "the operator's accuracy ruling stands in the way". Without it the count "8 built-positive" invites the cope I nearly wrote this turn. Ordered as **R282, zero card**: add `output_state` (graded-pin-identical / answers-moved / not-recorded) to all 46 rows with the bank line that proves it. No build decision is taken off the 46 rows until that column exists.

## 4. Orders

- **R281, queued behind R279 (single holder on the card), port + paired measurement of the R168 reused-Q-chunk onto the shipping source head.** Price stated before launch: a rebuild (its own START/DONE log and the resulting library md5 printed — builds are not card) plus **about 70 seconds of card**: untimed correctness pre-flight first, then a paired region-A session with the yardstick at both ends, candidate and same-wheel control, 3 processes per arm, 10 repetitions, cold excluded. Gates, in order and non-negotiable: (1) the compiler's **actual** register and shared-memory print before any timing (R272 tonight: my paper cap of 178 was under-estimated by 17 registers — no fine paper budgets any more), (2) the eight-token digest must equal the graded pin `adc48af7fc0a03dc61fd2322b23ee53bd6b0a3f47bb8be235a6fc271d7e83c15` or the port dies at the pre-flight and costs one timing round, (3) the resolved state printed per arm, (4) the contrast judged against the **untouched arm's** spread (C23) with both standard errors printed, (5) no percentage in the doer's terminal. Reads fixed now: paired gain at or above 4 ms with graded-identical output → it becomes the next PR candidate for the operator, stated against the 80 line and against parity; a gain inside the band → branch item, banked, no PR; output moved → it is an accuracy-ruling item and goes to the operator with that label, not as speed.
- **R282, zero card**, as above.
- **R279** is on the card (launched 00:22Z, 33 processes plus 2 yardstick phases, dry run rc=0). Its acceptance is already banked at RULING-4416 §3: the yardstick decides whether absolute numbers are quotable at all; the in-session paired arm decides the deletion; the board decides whether PR #14 meets the 80 per cent condition and gets sent to the operator.

## 5. Machine time

This ruling: zero card, read-only. R276 is now durable on the record branch at 688b62dc (I verified its bank myself: 51 tracked files, FILE-COUNT 43, my own `md5sum -c` 43 OK / 0 FAILED, `active_card_elapsed_s=62` present) — its context-only label is lifted, and its rungs stand as a level cross-check of the line-removed state, nothing more.
