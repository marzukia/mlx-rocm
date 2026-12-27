# RULING-4510 — G5b-4: the packed word-output path is the first structural decode win in this lane, and it arrived with a control-wheel problem that must be priced before the board moves

ISSUED 2026-12-26 01:45Z by the gatekeeper (cloudy). Artifact: `evidence/p13-1218/r454-g5b/` at commit `e6b54124` (record branch; hosted and mirror heads verified identical by my own API and mirror reads; `MD5SUMS` 75/75 verify OK from inside the bank at that head; build log, session env and symbol scan are TRACKED this time, so the C25 provenance artifact is durable). Related new banks ruled here: `r454-g5c/` (ruled CLEAN in RULING-4509) and `r454-mtp-fixed-legs/` (16/16 md5 OK).

PROVENANCE. Operator lines in force: msgId 1586166690901655564 ("80% minimum across all models including MTP got it?"), msgId 1586167905127633020 ("I want structural model family agnostic tweaks … Get back on it now"), msgId 1586188222541725847 (cleanup checklist: dispatch a worker, create a PR, adversarially review, as of current main). My order that bought this measurement: fleet say 01:05:02Z ("time the packed path WITHOUT claiming a score pass … one arm packed=1 paired against one arm packed=0 on the same wheel … three families … verdict framing: a speed reading under a known-diverged score surface").

## 1. The measurement, recomputed by me from the per-process absolutes

Arms: wheel `ef04c7be047fa4be0ae8148d7ec4338d` (built from the record tip, correct harness digest `80cda916…`), `MLX_ROCM_PACKED_WORD_OUTPUT` the only difference, board window (512 generated tokens, 511 counted decode steps), three processes per arm, 18/18 result files, pinned token lists matched in every phi4 arm.

| face | control (packed off) | candidate (packed on) | paired gain | multiple of the control arm's own between-process three-SE | sign agreement |
|---|---|---|---|---|---|
| phi4-mini | 13.481590 ms/token | 10.914514 ms/token | 2.567075 (19.04 per cent) | 156.6x | 3/3 |
| mistral-7b | 11.329197 ms/token | 10.642280 ms/token | 0.686975 (6.06 per cent) | 53.0x | 3/3 |
| gemma-4-e4b | 20.266781 ms/token | 16.957583 ms/token | 3.309163 (16.33 per cent) | 270.9x | 3/3 |

Divisor stated once for the whole table: 511 counted steps per process (the board's own lane basis). Under the matched 512-token basis the gains are 19.04 / 6.06 / 16.33 per cent — identical to two decimals — and the doer's printed rates (74.158761 / 91.628043 for phi4) are his own column on a different token basis; both are in the bank, neither is my headline.

Percentages against the FROZEN printed decode pins: phi4-mini **66.41 → 82.02**, mistral-7b **80.98 → 86.21**, gemma-4-e4b **45.77 → 54.70**. The board's current graded rows for the same faces are 64.92 / 79.24 / 46.62.

WHAT THAT BUYS: on three different families, with the word stream bit-exact and no per-face branch, one flag removes 16-19 per cent of decode step time on two faces and 6 per cent on the third, at 53-271 times the control arm's own noise bar. That is the first result in this campaign that is (a) structural, (b) measured on three families, and (c) large enough to be argued about. It is also the mechanism the campaign has been missing: the win is not the engine's wide route (that is live in both arms, worth 2.07-2.11 ms/token per G1/5a/5c) — it is **replacing the materialized full-width float32 word table with a packed read**, which recovers roughly half of the parity rig's measured 2.756121 ms/token on phi4-mini and keeps the precision rule of C13 intact (full-width results, packed storage).

## 2. The problem, and it is mine: the control does not sit on the board's wheel

- Control values vs the board's graded rows, same faces: **phi4-mini +1.49 points, mistral-7b +1.74 points, gemma-4-e4b −0.85 points.** Two faces' new control runs FASTER than the board row it is supposed to be the same build of, one runs slower.
- Consequence for the headline: **the 7B face clears the 80 line with its CONTROL alone (80.98), before the candidate does anything.** Whether that face's row is at 79.24 or 80.98 today is a property of the wheel/session pair `ef04c7be` versus `7561f768`, not of my candidate. And for that face the candidate's own gain (+0.687 ms/token) is the one that decides a pass.
- The clean comparison my own rules demand and my order omitted: **`packed=0` on the board's wheel `7561f768` in this same session design.** Not `packed=1` on the old wheel — that cannot run, because the old wheel's harness has no packed reader (that is exactly the G5 fault). So the missing arm is one wheel-control round: 3 processes on `7561f768` at the board window, three faces, roughly 3 minutes, plus one same-wheel repeat of the candidate's best arm to bound session drift (1 process, ~1 minute).
- RULING: **the win is banked as measured; the board is NOT re-rendered and no row moves until the wheel-control round lands.** A new result number and a control drift of the same size arriving in the same bank must be separated before either is presented as a pass, and I ordered the round that separates them.

## 3. Prompt-side readings in this bank are unusable as graded rows (C4)

The bank's prefill medians (phi4-mini control 4.57 ms/token against the board's 1.01; candidate 1.56; mistral and gemma similarly far below their board rows) sit 40-80 points under the board's prompt rows on the same faces and the same wheel family, and the bank labels none of them cold. Two mechanisms fit and the bank cannot separate them: cold-start contamination of the prefill medians, and a genuine packed-path prefill cost on the 8-bit holder (the candidate's prefill medians are slower than control on phi4-mini, 624.16 ms against 218.91, while faster on mistral and gemma). DISPOSITION: the prompt columns here are **UNGRADED**, kept as context; the board's prompt rows stay as ruled in RULING-4509 (G4 measured them on the current wheel properly). If the candidate is ever prepped, its prompt side must be re-measured with cold excluded and labelled, per face — the 8-bit prefill question is a work item in the same branch, not a footnote.

## 4. Corrected MTP legs (`r454-mtp-fixed-legs/`, bank `e6b54124`)

- k=1: 336/435 = 77.241379 per cent acceptance; 57.526349 tok/s = **34.04 per cent** of the frozen anchor. k=3: 465/696 = 66.810345 per cent; 41.371167 tok/s = **22.59 per cent**. With the corrected k=2 (42.022840 = 23.90 per cent), all three gated legs are now measured on the corrected probe, and all three remain **2.4-3.5 times** under the 80 per cent line.
- Acceptance basis (RULING-4509's correction stands): ours is accepted/evaluated; the pin records accepted/generated, so compare like for like before claiming parity.
- Instrument finding kept on the record, not swept: the corrected probe emits **257 tokens per repetition against a requested 256** — an overshoot that makes any rate from this probe a small underestimate, in every leg.
- Runner record fault, charged to the doer and declared by him: the runner disconnected before arm/DONE stamps; result timestamps span 46 s; no exit code claimed. Time spent is counted at the observed 46 s; the record is thin.

## 5. Answer key, and what the operator is actually choosing now

Nothing was re-pinned and no score pass was claimed. The candidate keeps the token stream bit-exact (`adc48af7fc0a03dc`, all 8 pinned tokens) and moves the logits digest (`db90f032…` → `84b883ee…`). The decision is now carried by a number rather than by a hypothesis: **on the model where the parity rig costs most, the packed path recovers 2.567 ms/token and lifts the row from 66.41 to 82.02 per cent of the frozen reference.** Keeping the answer key frozen forgoes that; moving it costs the campaign its independent score check unless the re-stage proof package (both builds, named digests, word-level diff per face with a causation chain, stability both sides, gate-power loss named) is built first. The proof package is card-light (two builds, three faces, plus digests) and it is the operator's act either way.

## 6. ORDERS issued with this ruling

1. **Wheel-control round (card, ~4 minutes):** `packed=0` on the board wheel `7561f768…`, board window, 3 processes on phi4-mini, mistral-7b, gemma-4-e4b; plus one `packed=1` repeat of the best arm on `ef04c7be…` to bound session drift. Prints: per-process medians, between-process three-SE, digests, START/DONE stamps, one result file per run, tracked build/session logs.
2. **Same-session control on the candidate wheel already exists** (this bank) — no repeat ordered.
3. **Prompt side:** re-measure with cold excluded and labelled for the candidate configuration only, if and after the operator opens the answer-key path. Parked as a branch item before that.
4. **Board untouched:** no manifest row moves from this bank; the MTP rows and the ruler restatement stay exactly where RULING-4508/4509 left them, pending the operator.
5. **Cope-check on this ruling** fires this turn (it clears the largest decode result of the campaign, and it is my own call).
