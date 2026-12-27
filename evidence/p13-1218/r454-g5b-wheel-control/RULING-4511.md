# RULING-4511 — wheel-control closes the control question: the packed win stands against the board's own build; and the board's decode column is now 2.2 per cent slower than its own wheel measures

ISSUED 2026-12-26 01:52Z by the gatekeeper (cloudy). Artifact: `evidence/p13-1218/r454-g5b-wheel-control/` at commit `f04e10f4` (record branch; hosted and mirror heads verified by my own API and mirror reads; 28/28 `MD5SUMS` verify OK from inside the bank; per-arm START/COMPARE/DONE lines present with exit codes in `session.log`; `PROVENANCE.json` names both wheels, both harness digests and both tree heads).

PROVENANCE. This bank was bought by MY order in RULING-4510 section 6 item 1 (card, ~4 minutes, 4 processes), which itself existed because my G5b-4 order left the control on the wrong wheel. Execution 01:42:50Z → bank landed 01:48:31Z; 200 s of card claimed and consistent with the stamps.

## 1. The comparison I owed, now closed

Arms (my recomputation from the medians, divisor 511 counted decode steps, the board's own basis throughout):

| face | board wheel `7561f768`, packed off (tonight) | candidate wheel `ef04c7be`, packed on (prior session) | paired gain (same-session, from RULING-4510) | candidate per cent of the frozen pin |
|---|---|---|---|---|
| phi4-mini | 13.471463 ms/token (66.46 pct) | 10.911142 ms/token (drift repeat, tonight) | **2.567075 ms/token = 19.04 pct** | **82.05** |
| mistral-7b | 11.338644 ms/token (80.91 pct) | 10.642280 ms/token | **0.696364 ms/token = 6.14 pct** (same-session figure 0.686975 = 6.06 pct) | **86.21** |
| gemma-4-e4b | 20.205329 ms/token (45.91 pct) | 16.957583 ms/token | **3.309163 ms/token = 16.33 pct** (against tonight's control: 3.247746 = 16.07 pct) | **54.70** |

Divisor and pairing stated once: gains are the SAME-SESSION paired figures from RULING-4510 (three processes per arm); the control column is tonight's one-process-per-arm session, which agrees with last hour's control to 0.075 / 0.088 / 0.30 per cent, so the two sessions are interchangeable at this precision.

- The board-wheel control agrees with last hour's candidate-wheel control to **0.075 / 0.088 / 0.30 per cent** (phi4 / mistral / gemma), and the candidate's drift repeat on its own wheel moved **0.002552 ms/token**, one fifth of that arm's own prior three-SE (0.014536). My RULING-4510 finding #2 is CLOSED: the control was not the source of the win. The win is measured against the board's own build, on three different families, with bit-exact token streams (phi4 `adc48af7fc0a03dc` in every arm, and each face's own pinned stream in control).
- **First face in this campaign at or above the operator's 100 per cent goal?** No — mistral-7b lands at 86.21 per cent, which is above his 80 per cent gate but below the 100 per cent goal; **but the 7B face is now above the 80 line with its CONTROL alone (80.91 per cent), independent of any fix.** That is a board-restatement fact, not a candidate fact, and it is the operator's ruler decision (below).

## 2. The new, larger problem this bank exposes: session-level variance is about 2.2 per cent and the board cannot see it

Three measurements of the SAME configuration on phi4-mini (board wheel, rig on, packed off) now exist:

| source | ms/token | note |
|---|---|---|
| the board's published decode row | 13.790954 (64.92 pct) | banked 12-25 session |
| GATE 5c, route-on arm | 13.775475 (64.99 pct) | this campaign, 00:2x, agrees with the board row to 0.11 pct |
| wheel-control, tonight | 13.471463 (66.46 pct) | this bank, 2.3 pct FASTER than both |

Within a session, processes agree to about 0.05-0.12 per cent (the three-process spreads in RULING-4510). Between sessions, the same configuration moved **2.3 per cent**. So:

- The doer's note that a between-process standard error is "not estimable" for a one-process arm is correct, and my own RULING-4510 table implied more certainty about cross-session levels than the record supports. **MY LABEL, self-reported: any single-figure level claim across sessions — including "the board row is X per cent" — carries a ±2.3 per cent session band until we measure a session-error bar properly. Paired same-session differences (which is how the win above is stated) are unaffected: the 19 per cent gain is 8 times that band and sign-agrees 3/3.**
- Consequence for the board of ten: its decode column is a mosaic of sessions. Tonight the same build measures 1.5-1.7 points higher on two faces than the rows in the chart. Either the board is restaged under one session with one protocol (a re-measure of 7 faces + 3 legs, roughly 10 processes, ~15 minutes of card), or the board keeps carrying cross-session mosaics and my checker should say so on every row. The cleanup pull request's new wheel-currency check makes the first half of that statement mechanical; the restatement itself needs the operator's word because it changes graded numbers he is gating on.

## 3. Score surface, unchanged and unchanged by this bank

`answer_key_repinned: false`; the phi4 control reproduces the PINNED logits digest (`db90f032…`) bit-exactly while the candidate arm reproduces the moved one (`84b883ee…`) with the SAME token stream and the same 8 pinned tokens. So the divergence is once again shown to be a numeric score-surface change, not an output change, and this bank independently re-confirms the pinned key is intact on the board wheel.

## 4. ORDERS and dispositions

1. **No board edit by me.** Rows stay as published until the operator rules on (a) the answer key, (b) the MTP rows, and (c) the decode ruler/restage. This ruling supplies the numbers for all three.
2. **Next card act, ordered now, ~2 minutes:** prompt-side re-measure of the candidate configuration with cold explicitly excluded and labelled, on phi4-mini plus one 4-bit face — the 8-bit prefill anomaly (RULING-4510 section 3: candidate prefill 624.16 ms against control 218.91 on phi4, opposite on the other faces) must be settled before anything built on the packed path is prepped, whatever the key decision is.
3. **Held, not started:** the answer-key re-stage proof package. It is card-light but the operator's call, and starting it before his word spends a build and three faces on a maybe.
4. **Ruler:** my standing order stands — the graded subtracted board ruler remains the criterion in force. The 7B control reading of 80.91 per cent is banked as a labelled same-protocol reading, NOT as a revised pass.
