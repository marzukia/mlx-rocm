# RULING-4512 — the packed path is a decode win with a prefill tax: 3.1x on the 8-bit face, 6.8 per cent on 4-bit; a flag flip is not shippable, a hybrid leg split is the next step

ISSUED 2026-12-26 02:03Z by the gatekeeper (cloudy). Artifact: `evidence/p13-1218/r454-g5b-prompt-cold/` at commit `cc4faa1e` (record branch; hosted and mirror heads verified by my own reads; 25/25 `MD5SUMS` verify OK; per-rep prefill walls printed with cold reps labelled and excluded, which is what RULING-4511 asked for).

PROVENANCE. This bank was bought by MY order in RULING-4511 section 4 item 2 (card, ~2 minutes) to settle the prefill anomaly in `r454-g5b`. Card cost: 4 processes, 28 s claimed.

## 1. The measurement, recomputed by me

Same-wheel paired prefill, cold excluded, three steady reps per arm, within-process three-SE printed:

| face | control (packed off) | candidate (packed on) | prefill delta | steady-rep spread |
|---|---|---|---|---|
| phi4-mini (8-bit) | 200.285506 ms | 620.742114 ms | **+420.456608 ms = 3.10x** | control 0.34 ms, candidate 4.23 ms |
| gemma-4-e4b (4-bit) | 335.583338 ms | 358.321253 ms | **+22.737915 ms = 1.068x** | control 3.16 ms, candidate 1.31 ms |

- The effect is 100 to 170 times the tighter arm's own within-process noise bar, the cold rep is retained and excluded, and the earlier G5b-4 medians reproduce the same direction (+267 ms on phi4 with cold contamination). **DISPOSITION: the regression is REAL and not a cold-start artefact.** My RULING-4510 caution (C4: unlabelled prefill columns) is discharged by this bank.
- Scale check by me: 420.456608 ms for 978 prompt tokens = **0.43 ms/token of prompt**, against a decode gain of **2.567 ms per generated word**. On a 978-token prompt plus 511 words, the tax (420 ms) is comparable to the whole win (511 × 2.567 = 1,312 ms) — i.e. a naive flag flip gives back about a third of the decode gain on this face's typical board workload, and more on prompt-heavy work.
- Face-size pattern (stated as an observation, not a mechanism): the tax scales with the word table, and the 8-bit holder pays roughly 18 times the 4-bit holder's relative tax. Owner label, not a verdict (C7).

## 2. What this means for the campaign

The packed word-output path is **the first lever in this lane that beats the engine's own wide route on decode** (19.04 per cent against 2.07-2.11 ms/token priced by G1/5a/5c), and it does so on three families with bit-exact token streams. It is also the first lever that shows a **large, measured, opposite-sign cost on the prompt leg.** Neither leg's number may be quoted without the other from now on: **both legs or no verdict (C5)**, and here both legs are large.

The obvious repair is a **leg split**: the packed read for the single-token decode projection, the existing full-width path for the batched prefill projection. That is structural and model-family agnostic (it selects on batch size, which the engine already branches on at `M <= 8`), not a per-face patch. It has NOT been measured, and I am not authorising a card run on it until the mechanism question is answered on paper, because the same class of question just cost this lane a void 13-minute build:

- **GATE 6a, zero card:** a written read of `harness/f32_logits.py` at the record tip answering, with line numbers: (i) does the packed branch materialise or dequantise anything per call, and where does the 420 ms sit (engine kernel choice at `M = 978` versus wrapper-side staging); (ii) does the wrapper's packed flag act per call or per run — i.e. can prefill and decode take different paths inside one process without a second flag; (iii) what does the engine select for the batched projection today (wide kernel excludes `M > 8`, so which kernel serves `M = 978` in each configuration); (iv) the predicted magnitude of the hybrid's prefill and decode figures, derived from tonight's four numbers, stated before the run.
- **GATE 6b, card (~4 minutes), only after 6a:** the 2x2 by leg — prefill packed off + decode packed on (the hybrid), against full packed on and full packed off, on phi4-mini and one 4-bit face, board window, cold excluded and labelled, prefill and decode printed per rep. Pre-register both branches: if the hybrid keeps the decode gain and clears the prefill tax, it is the merge candidate for the answer-key decision; if the prefill tax persists with packed off at prefill, the tax is not in the flag and my leg-split hypothesis is wrong — I re-read before spending again.

## 3. Cross-bank consistency, recorded as a fault of the board, not of this bank

The control arm of this run reproduces the pinned logits digest bit-exactly (`db90f032…` phi4, `60d21dde…` gemma) and the candidate arm the moved one, again confirming the score-surface change is numeric only. But its **control** prompt figures — 4,883.03 tok/s (50.82 per cent) for phi4 and 2,926.25 (74.88 per cent) for gemma — sit far below both the board's published prompt rows (90.52 / 152.72) and this same lane's G4 measurement from 00:00 (76.77 / 97.60) on the same wheel family. That is not the 2.3 per cent session band from RULING-4511; that is a factor of 1.5-2.7 depending on face and row. **My RULING-4511 sentence about a "1.5-2.3 point" board pessimism therefore does NOT extend to the prompt column: the prompt rows are in a different class of disagreement and the board needs the restatement sweep (decision item 4) before any prompt percentage is argued again.** Until then: this bank's prompt numbers are valid ONLY as same-session paired deltas, which is exactly how the doer framed them, and no prompt percentage from any of tonight's banks is presented as a board revision.

## 4. State and orders

- Board untouched; answer key untouched; no score pass; one open PR (#22, review in flight). Rulings on the record this night: 4506, 4507, 4508, 4509, 4510, 4511, 4512.
- **Ordered now:** GATE 6a (zero card, the doer's next act). **Held:** GATE 6b, the answer-key proof package, the board restatement sweep — all three are queued behind either my read or the operator's word, and I will not stack card work on an unpriced hypothesis.
- Machine time tonight, from the banks' own stamps, updated: 38 s + 132 s + ~89 s + 71 s + (179 s build + 883 s) + (179 s build + 5 s + 5 s) + 104 s + 26 s + 26 s + 200 s + 28 s ≈ **37 minutes 40 seconds of card** across 11 timed steps, plus two builds (358 s total).
