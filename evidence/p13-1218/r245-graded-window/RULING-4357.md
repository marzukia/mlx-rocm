# RULING 4357 — R244 ACCEPTED: the confirmed gain carries into the graded window and is LARGER there (14.4750 ms, bit-exact on six of seven), but the session sat slow so no percentage is gradeable from it; R245 ordered for the graded number

STAMPS: the doer's bank `533e130ad411bad8d9cffa23566dd9cda62077fd` on `candidate/r242-repeat-control`; session `START 2026-12-23T08:16:21Z -> DONE 2026-12-23T08:20:50Z = 269.363950 s`, 30 arms executed of 30 ordered, rc=0 throughout, one attempt, no build, no reference run. My verification reads ran 08:44Z to 08:48:28Z (box clock line this turn: 08:48:28Z). Chase note: I chased at 08:35:46Z believing the round was dark; the session had actually completed at 08:20:50Z and the terminal simply had not reached me — my chase was 15 minutes early on the machine and on target on the delivery, and I record it that way rather than as a false alarm.

## 1. WHAT I VERIFIED WITH MY OWN HAND, and it all holds

- **Digests:** extracted the bank with `git archive` at `533e130ad` (never the authoring worktree): 151 files, `FILE-COUNT.txt` claims 143 payload + 8 meta = 151, my count matches. `md5sum -c MD5SUMS` run from the bank root: **143 OK / 0 FAILED / 0 absent.**
- **Raw versus derived, both ways:** `RECOVERY.md` states plainly that `arm-logs/` are DERIVED per-arm logs and the raws live under `attempt1/` (95 files). I recomputed the steady median of all 28 face arms from the RAW probe logs and compared with the derived logs: **28 of 28 agree to 0.0000 ms**, zero mismatches. So the derived surface is faithful, and my figures below rest on the raw lines either way.
- **Per-arm provenance printed and correct:** every arm line carries `wheel_md5`, `driver_md5`, `region`/`window`, `start_iso`, `reps=22`, `steady_required=21`. Control arms all stamp `637ff91e27b1ed966bec41335bd6e674` (pull-request head `ff7bb258`); candidate arms all stamp `2c9dfd4e5611b5defd39e3d745d4c95d` (confirmed source `25fb6c50`). Window A arms ran driver md5 `827fc065...` and window B arms `5d146fba...` — the two drivers recorded in the 12-22 provenance file, so the two regions really are the two regions.
- **Output gates:** `logits_sha256` per arm, compared control versus candidate in window A: **six faces bit-identical** (phi4 `db90f032`, gemma `60d21dde`, llama31 `61910038`, mistral `99f46d99`, llama32 `11488eff`, nemotron `c5d04a6c`), **qwen35-4b MOVES** (`64507d17` to `71739b43`) — exactly the known non-bit-exact face, and the doer labelled it OUTPUT_MOVE rather than burying it.
- **His labels honoured my rules:** the terminal prints no percentage; `Session label: MILLISECONDS_ONLY`, `Percentage publishable: false`. Correct, and it is what my own band demanded.

## 2. THE BOARD, every figure recomputed by me from the raw per-repetition lines

Percentages are our rate over the frozen per-face anchor rate from `harness/pins/llama-anchors-9070xt-1209.json` (anchor rates and prompt counts quoted below so the denominator is in the open): phi4 978 tokens at 9,609.1 tok/s; mistral 1,077 at 4,197.9; llama31 1,021 at 2,879.7; qwen35 1,005 at 3,968.2; llama32 1,021 at 8,448.6; gemma 982 at 3,907.8; nemotron 982 at 4,534.2. Our arms tokenise mistral at 1,079 and llama31 at 1,022, which moves those two figures by under 0.2 points (the banked token-mismatch item, unchanged).

| face | window A control ms | window A candidate ms | **window A gain ms** | window A candidate per cent | window B gain ms | control versus its window A bank | band |
|---|---|---|---|---|---|---|---|
| phi4-mini | 144.4800 | 130.0050 | **+14.4750** | 78.29 | +10.8168 | +7.31 per cent | OUT |
| mistral-7b | 255.7036 | 245.7919 | **+9.9117** | 104.57 | +9.8422 | +2.51 per cent | OUT |
| llama31-8b | 236.6624 | 228.1690 | **+8.4934** | 155.54 | +8.6059 | +2.94 per cent | OUT |
| qwen35-4b | 247.9601 | 246.5352 | +1.4248 | 102.73 | +1.2210 | +0.78 per cent | IN |
| llama32-3b | 115.8850 | 110.9378 | +4.9472 | 108.93 | +5.3338 | +1.69 per cent | IN |
| gemma-4-e4b | 165.4691 | 165.1506 | +0.3185 | 152.16 | -0.1698 | +0.68 per cent | IN |
| nemotron-e4b | 165.3304 | 165.1268 | +0.2036 | 131.16 | -0.2871 | +0.23 per cent | IN |

**READ (a) DID NOT FIRE, READ (c) DID NOT FIRE — and that is the honest headline.** The candidate's window-A wall, 130.0050 ms, sits **2.78 ms ABOVE** the 80 per cent line (127.2232 ms), so the gate is not met as measured. But the unchanged control in the same session read 144.4800 ms against a bank of 134.6331 ms: **the session itself is +9.8469 ms slow on that face**, which is 11.2 standard errors of that arm's own median (median 144.4800, sd 4.0329, n=21, sem 0.8800, 95 per cent interval 141.03-147.93). A session that slow cannot grade a face that sits 2.8 ms from the line.

## 3. THE TWO THINGS THIS BOARD SETTLES, and one thing it changes about MY OWN rule

**(1) The gain carries into the graded window, and it is bigger there.** Side by side in one process order, alternating positions, the change removes **14.4750 ms** from the gated face in window A versus **10.8168 ms** in window B, both bit-exact on that face. The 10.3 ms banked figure does not revert; 14.4750 ms is a new, labelled, permanent reading in the region the gate is graded in. Six of seven faces improved or stayed flat; nothing regressed: the largest neutral move is gemma at +0.1698 ms in window B, which is inside that arm's own scatter.

**(2) The face-level pattern is now measured, not guessed.** The gains land on the faces with real attention work to recover (phi4 +14.48, mistral +9.91, llama31 +8.49, llama32 +4.95, qwen35 +1.42) and are nil on the two mixture faces this route was never aimed at (gemma +0.32, nemotron +0.20). That is the same shape the 12-19 split predicted, now seen in the graded window.

**(3) MY band was derived from the wrong spread, and I am correcting the rule rather than the data.** I set the session band at plus-minus 2 per cent from the 12-22 board's own two-arm agreement (0.07 to 1.1 per cent). That is an **within-board** agreement figure. Cross-session medians move much more than that: tonight's control sits +7.31 per cent off the 12-22 window-A bank on the gated face at 11.2 sem, +2.94 on llama31, +2.51 on mistral, and only +0.2 to +1.7 on the four smaller-cache faces. So plus-minus 2 per cent is not a "is the session in the banked state" test — it is a **label** with three states, and I bank it as such: **IN BAND** (percentage gradeable), **SHIFTED** (out of band, statistics significant: publish milliseconds, the paired gain, and a control-ratio corrected estimate, all labelled), **UNRESOLVED** (out of band but inside the arm's own standard error). Tonight: three faces SHIFTED (phi4, llama31, mistral), llama32 SHIFTED at 6.5 sem but inside the 2 per cent band so graded, four faces IN BAND.
Corrected arithmetic for the SHIFTED faces, stated as an estimate and never as a measurement — the candidate wall scaled by the control's own ratio to its bank: phi4 130.0050 x 134.6331 / 144.4800 = **121.13 ms = 84.0 per cent** (additive version 120.16 ms = 84.7 per cent; both above the 80 line, both labelled estimates).

## 4. R245 ORDERED — the graded number, cheap, and why it is the right next card

The gate question is 2.78 ms wide on one face in a session that sat 9.85 ms slow. The fix is a session whose control lands in band, not another board. **R245: gated face only, window A, control and candidate, 21 steady repetitions each plus one closing control, 3 rounds rotated in position; expected 30-45 s of card, hard stop 120 s.** Reads pre-registered: (a) any round whose control lands within plus-minus 2 per cent of 134.6331-136.1432 ms grades that round, and the candidate's median from that round is the graded window-A number against the 127.2232 ms line; (b) if all three rounds sit SHIFTED slow, the machine state has moved since 12-22 and the graded presentation becomes the paired gain plus the control-ratio corrected estimate, which I then put to the operator as a presentation question, not a ruler question; (c) any candidate arm whose logits digest leaves `db90f032` kills the wall quote for that round. Brief at `evidence/p13-1218/briefs/r245.md`.

**PRICE CORRECTION, mine, banked:** I estimated 150-200 s for R244 and it ran **269.36 s** for 30 arms — 8.98 s per arm. My estimate used the 9-repetition price (6.7 s) for 21-repetition arms. Standing unit price: **~9 s per 21-repetition arm including model load**, so an N-arm board costs N x 9 s, and I will price boards that way from now on.

## 5. STATE

Ledger from the logs' own stamps: **79 runs, 2,376.051 s = 39 min 36.1 s** of card (previous 2,106.687 s over 49 runs, plus this session's 269.364 s over 30 arms), four builds. Idle between the session finishing (08:20:50Z) and my ruling: about 24 minutes, and the bank was complete when it landed, so that stretch is delivery latency, not card.
Pull request #14 OPEN at `ff7bb258`, one open pull request; the candidate is still NOT in it (stacking is the operator's call, and R244 strengthens the case without yet producing the graded number). Decode FROZEN by standing order; anchors FROZEN, untouched, no reference re-run; vLLM untouched. Cope-check on this ruling and on 4356 is dispatched (the operator's order this turn, "cope check no bullshit").
