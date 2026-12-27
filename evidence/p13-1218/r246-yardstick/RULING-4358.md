# RULING 4358 — R245 ACCEPTED, executed clean and verified by me to the millisecond; READ (b) FIRED: no graded round, every control sat slow by 5.4 to 7.9 per cent, and the shift is now a measured, unresolved defect on one face in one window

STAMPS: bank `b77020d21d18cdaecc21b89a0de435e5f7dad264` on `candidate/r242-repeat-control`; session `START 2026-12-23T09:00:49Z -> DONE 09:02:10Z = 80.667871 s`, 12 arms of 12, rc=0 in every arm, one attempt, no build. The doer's terminal arrived after 09:02:10Z; my box clock reads this turn: 09:09:40Z (first read 09:05:32Z).

## 1. MY VERIFICATION

- `git archive` extraction of the pushed commit: **80 files**, `FILE-COUNT.txt` claims 72 payload + 8 meta, my count matches; `md5sum -c MD5SUMS` run from the bank root: **72 OK / 0 FAILED**.
- **All 12 steady medians recomputed by me from the raw per-repetition lines**, and they match his result files to the last printed digit (control round 1: mine 141.8662, his 141.86616195365787). Outlier counts zero in every arm, `steady_n` 21 in the 12 measurement arms and 3 in the warm-up arms, evictions zero in every arm, one discarded warm-up per round as ordered.
- **Provenance closed:** every arm prints `window A` beside its wall, wheel `637ff91e27b1ed966bec41335bd6e674` for controls and `2c9dfd4e5611b5defd39e3d745d4c95d` for candidates, driver `827fc065...` — the same driver md5 that produced the 12-22 window-A bank, so this is a like-for-like region comparison, not another region mix-up by me.
- **Output determinism intact in all 12 arms:** `logits_sha256 db90f032...` — the banked digest — identical in controls, closing controls and candidates.

## 2. THE BOARD, window A, gated face, three rotated rounds

| round | arm order | control ms (sem) | closing control ms | candidate ms (sem) | **paired gain ms** | candidate versus the 127.2232 line | control versus its bank 134.6331 |
|---|---|---|---|---|---|---|---|
| 1 | control first | 141.8662 (0.97) | 147.2245 | 129.6456 (0.45) | **+12.2206** | +2.4224 ms slow | +5.37 per cent, 7.4 sem |
| 2 | candidate first | 142.7447 (1.32) | 146.3079 | 129.4180 (1.07) | **+13.3267** | +2.1948 ms slow | +6.02 per cent, 6.1 sem |
| 3 | control first | 145.2606 (0.94) | 145.8486 | 130.5956 (0.73) | **+14.6650** | +3.3724 ms slow | +7.89 per cent, 11.4 sem |

**READ (b) FIRED, and I ruled it that way rather than (c) by computing the overlap.** The doer labelled the round `ROUNDS_DISAGREE`. On my arithmetic the three control shifts (+5.37, +6.02, +7.89 per cent) differ by at most 1.7 to 1.9 standard errors of a difference (largest gap 2.52 ms against a paired sem near 1.5), so the rounds do **not** separate statistically — they agree on one thing: the unchanged build sits 5.4 to 7.9 per cent above its 12-22 bank tonight, at 6 to 11 sem on each round's own spread. So: no graded round, and the disagreement label is a difference of degree, not a broken instrument. Round-to-round candidate stability supports that reading: 129.6456 / 129.4180 / 130.5956, a 1.18 ms range (0.9 per cent).

## 3. WHAT IS LOCKED AFTER THIS ROUND (nothing already sent is re-cut)

1. **75.6 per cent** — pull-request build, window A, the 12-22 in-band board (walls 134.6331 and 136.1432 ms). Unchanged, still the headline.
2. **10.3 ms** — the paired gain in the heavier window (four replications). Unchanged.
3. **14.4750 ms** — the paired gain in window A from the 08:16Z board (R244). Unchanged.
4. **New and locked: paired gains in the graded window of +12.2206, +13.3267 and +14.6650 ms** (median **+13.3267 ms**), bit-exact in all three rounds, zero regressions.
5. **New and locked: the candidate's window-A wall in tonight's sessions is 129.4180 to 130.5956 ms** — that is **2.19 to 3.37 ms ABOVE** your 127.2232 ms line as measured. No percentage from these rounds is gradeable, because no control landed in band.
6. **Corrected estimates, labelled as estimates and never as measurements:** scaling the candidate wall by its own round's control ratio to the bank gives **121.1 to 124.4 ms = 81.8 to 84.1 per cent**; the additive form gives 119.97 to 122.41 ms = 83.1 to 84.8 per cent. Every variant clears 80 per cent; none of them is a measurement, and I am not presenting any of them as one.

## 4. THE DEFECT THIS ROUND CREATED, stated as measured, no hardware framing

There is now a **statistically solid, unexplained level shift confined to one face in one timing region**: window A on the gated face sits +5.4 to +7.9 per cent above its 12-22 bank tonight (6 to 11 sem, output digest identical, cache counters identical: zero evictions, 125 resident entries, 6,272,581,632 B cap, same driver md5, same wheel md5). The same face in the heavier window moved +2.22 per cent (RULING-4356), and the other six faces moved +0.23 to +2.94 per cent in window A (R244). Suspects eliminated so far: answers, prompt, weight-cache state, build, driver, timing-region mix-up. **Cause UNNAMED.** This is the item that stands between the lane and a graded number, and it is our class until a controlled test locates it.

## 5. R246 ORDERED — the yardstick test, with the region denominators now stated correctly

The reference-engine test I cancelled at RULING-4356 was cancelled for the right reason at the time (its gate mixed regions and the operator's repeatability question had a cheaper answer). That reason no longer covers the current defect: the shift is face-and-region-specific, so the yardstick is again the cheapest instrument that can split "inside our timed region" from "outside us". Brief at `evidence/p13-1218/briefs/r246.md`: **window A on the gated face only**, phases reference-then-ours-then-reference, locate the vehicle first (the asset defect from R242 stands: server md5 `3c1f5c63`, GGUF md5 `638ab78d` were not at their banked paths), stop rather than substitute, and the 978-token identity gate must print. Expected 90 to 120 s of card, hard stop 240 s. This is diagnostic work, so it runs on my order (C18); it is **not** a ruler change: the anchor values stay frozen and untouched, and a yardstick reading is context beside the grade, never the grade.

## 6. CONTROL AND LEDGER

- **Unit price corrected by region, again from stamps:** window A arm **6.72 s** (12 arms in 80.668 s, including model loads amortised across rounds), window B arm **about 9 s**. R244's 8.98 s per arm was the window-B price; my R245 estimate of 30-45 s came in low again because I priced 12 arms at the window-B rate minus amortisation that had not happened. Standing: price an arm by region and by repetition count, and state the amortisation assumption.
- **Fleet-read control, my error caught this turn:** my three liveness lines tonight quoted "0 running / 0 queued" from a two-state query (`state=running&state=queued`), and the audit run was in fact queued then running (ticket 4282). The unfiltered board shows it. Standing control: state fleet liveness from the unfiltered board with the state column read per ticket, never from a filtered total.
- **Ledger from the logs' own stamps: 91 runs, 2,456.719 s = 40 min 56.7 s, four builds** (previous 2,376.051 s over 79 runs plus this session's 80.668 s over 12 arms).
- **Adversarial audit blocked by infrastructure:** the audit the operator ordered (job 4282) died in the prepare stage (`state=failed`, `kill_reason=prepare_failed`), which is the third prepare-stage loss in this audit family (4271 prepare, 4272 admin-cancelled, 4282 prepare). No output record exists for 4282 (`/runs/4282/output` returns an HTML not-found page, so it is a missing route, not an empty log). Filed to piboy this turn as a process-of-control failure, with the operator's order message id as the authorisation. I am not burning a blind third retry while the stage is broken.
- Pull request #14 OPEN at `ff7bb258`, one open pull request; the candidate is still not stacked (his call). Decode FROZEN; anchors FROZEN and untouched, no reference re-run has happened; vLLM untouched.
