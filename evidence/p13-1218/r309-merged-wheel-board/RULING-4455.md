# RULING-4455 — the board on the build that SHIPS: 7 of 7 PASS the 80 per cent floor, six beat the reference; and the old answer key is ruled STALE

My reads and my own arithmetic 2026-12-24 11:55–11:57 UTC (`date -u` in the same calls). Percentages below are computed by ME from the bank's raw per-rep jsons over the frozen anchor table `harness/pins/llama-anchors-9070xt-1209.json` — never taken from the doer's terminal, which correctly carried none.

## 1 Provenance, verified by me at the artifact
Bank `evidence/p13-1218/r309-merged-wheel-board/` (record commit `d8a7ed3b`, key `10bce985` for the R305 pair): 65 tracked files counted by me; my own `md5sum -c` on a clean `git archive` extraction — **62 OK / 0 FAILED at the root and 24 OK / 0 FAILED in `attempt2/`**; `identifier_hit_count=0`; `REGIME.md` pairs the pre-scrub raw list with the scrubbed bank paths (my C15 pair rule, met).
Subject build: **`2614117e10…` (the pull-request head)**, library `libmlx.so` md5 **`30e465268d539206082cfb8a48d07702`**, stamped version `0.32.3.dev20261224+2614117e` — the audit's mechanism (build date + short head baked into the library) confirmed live. Every face json carries the same wheel md5, so the board is one-binary-to-one-board.
Instrument gates in the artifact per face: `counter_layout_valid=True`, `stream_stable=True`, `valid=True`, `complete=True`, steady evictions 0 (llama31-8b and mistral-7b show 138 evictions in the COLD rep only — the over-cap weight sets, expected, then 0 steady).

## 2 The shipped-build board (prefill, 10 steady reps per face, one process per face)
| face | median | 80-line | parity | mine: per cent | verdict vs 80 | vs reference |
|---|---|---|---|---|---|---|
| llama31-8b | 212.1358 ms | 443.62 | 354.90 | **167.30%** | PASS | BEATS |
| gemma-4-e4b | 164.5404 ms | 314.12 | 251.29 | **152.72%** | PASS | BEATS |
| nemotron-e4b | 163.2559 ms | 270.72 | 216.58 | **132.66%** | PASS | BEATS |
| llama32-3b | 106.6120 ms | 151.21 | 120.97 | **113.46%** | PASS | BEATS |
| mistral-7b | 234.7513 ms | 321.29 | 257.03 | **109.49%** | PASS | BEATS |
| qwen35-4b | 240.3745 ms | 316.58 | 253.26 | **105.36%** | PASS | BEATS |
| phi4-mini | 112.4325 ms | 127.22 | 101.78 | **90.52%** | PASS | DOES-NOT-BEAT (10.65 ms short of matching) |

**Margin test on every row (my rule: distance to the criterion must exceed 3 standard errors of that run's own raw walls):** phi4-mini 14.79 ms vs 3 sem 6.97 ms — resolvable; the loosest of the others is nemotron-e4b 107.46 ms vs 41.95 ms. No row sits close enough to the line to need a second round.

## 3 Movement against the graded board, stated without spin
Compared with the board measured on the previously graded wheel: llama31 +4.92 pts, gemma +3.14, nemotron +3.35, mistral +1.53, qwen35 +2.09, **phi4-mini +2.50 pts (115.6293 → 112.4325 ms)**, and llama32-3b −0.53 pts (**+0.46 ms on a face whose own within-run spread is 3.41 ms = inside its scatter, so NEUTRAL, not a regression**). The source is byte-identical between the two builds, so this movement is session and build state — not code — and it is the honest reason the shipped numbers are slightly better, not a claim of improvement.

## 4 One datum recorded, not hidden
gemma-4-e4b and nemotron-e4b each carry **one stall repetition** in their ten (294.99 ms and 283.02 ms) while the other nine sit within 2.7 ms and 0.7 ms of their medians; that single rep is the whole spread (132 ms / 120 ms). Medians are unaffected and both faces clear by miles, but the tail class is real and belongs to the writing-leg/stall family, not to prefill throughput. Recorded, not smoothed into the median.

## 5 Attempt 1 ruled
`attempt1/` (50 s of card) is **VOID AS A BOARD, ACCEPTED AS AN INSTRUMENT FINDING**: the harness's hardcoded counter offsets were invalid on the merged wheel and cache-peak readings were implausible; the doer voided it himself, replaced the offsets with a symbol-based loader, and re-ran. Control banked: **a counter-offset table is wheel-specific — resolve by symbol lookup and print `counter_layout_valid` per face, or an instrument silently mis-reads state on every new build.**

## 6 The answer key: READ (c) fired, and the ruling is STALE
`R305 attempt 2` (17 s of card, `10bce985`, digests 9 OK/0 FAILED by me): gate passed on the unformatted form — 996 prompt tokens, digest `13dfa6fb98fc7b0a`, 512 generated. Its first eight ids are `[760, 54517, 7110, 7123, 974, 279, 12797, 3017]` → decoded **"The harbor master steps off the gangway into the wet morning."** — which matches **neither** the stored key ("Here's a thinking process that leads to") **nor** the chat-wrapped answer we get today ("Thinking Process:…").
Three-way result on one vehicle, one model file, one server build: the wrapped form yields ours (three reproductions), the unwrapped form yields a plain story continuation, and the stored key matches nothing. A plain continuation is what an untemplated model does with story text, so the key cannot have come from the unwrapped form on this vehicle; and on the wrapped form this vehicle disagrees with it. **Ruling: the qwen35-4b stored key is STALE for the current reference vehicle — refreshing the key on the graded (wrapped) prompt is an operator anchor act, and the pin record must additionally name its own prompt form, because today the two fields in it disagree (text hash = the 996-token form, token count = 1005).**

## 7 Machine-time ledger, definitions named
Measured processes = per-run result files I count at the tip. This wave: R309 attempt 1 **7 processes / 50 s** (voided, still counted), R309 attempt 2 **7 processes / 51 s**, R305 attempt 2 **1 process / 17 s** = **15 processes / 118 s of card**, plus a 180 s library rebuild (CPU, no card). Day total: **1,035 s = 17 min 15 s of card over 84 measured processes**; last card window ended 11:53:43Z.

## 8 What this changes for the merge decision
The pull request now carries a board measured **on the binary the pull request builds** — the gap the audit opened is closed. Nothing is owed from me or the doer before the operator's review and merge; his floor is met on every face on the shipped build, worst case 90.52 per cent, 14.79 ms inside the line.
