# RULING 4359 — R246 accepted with my pre-registration hole self-reported; the yardstick says the machine is NOT the cause, and the mechanism is now MEASURED at zero card: our window-A wall climbs with repetition position inside one process

STAMPS: bank `22fc34d83dd17bb9e095a502d94702706a205397` on `candidate/r242-repeat-control`. Attempt 1: `GATE_FAIL` at phase O, 10.192523 s spent (counted). Attempt 2: `start 2026-12-23T09:22:02Z -> done 09:22:24Z = 22.083113 s`, three phases complete. My reads ran 09:22:50Z to 09:37:53Z (box clock lines from the same calls).

## 1. VERIFICATION, mine, at the artifact

- `git archive` extraction: **52 files**, `FILE-COUNT.txt` claims 44 payload + 8 meta, my count matches; `md5sum -c MD5SUMS` from the bank root: **44 OK / 0 FAILED**.
- **Provenance re-verified in the preflight and correct:** reference server md5 `3c1f5c632b780f3ec521526ed8a96f6b` and GGUF md5 `638ab78d9a60d636c768b0f0dbf9dcf7` (the assets his own R242b search resolved); our control library `637ff91e27b1ed966bec41335bd6e674`; and — this is the important one — the window-A driver is **the very file that produced the 12-22 bank** (`r40r-denominator-board-20261222-attempt3/scripts/r115_probe.py`, md5 `827fc065c4d507d7549af16a45b98846`).
- **Identity gates honoured:** `prompt_n 978` printed in R1, O and R2. Phase results: R1 median **91.354 ms** (n=11, spread 0.272), O median **145.089040 ms** (n=21, spread 10.985, outlier count 0, logits digest `db90f032`), R2 median **91.365 ms** (n=11, spread 0.262).
- **Attempt 1 is void as executed, and it was our own arm that failed:** phase O returned `rc=2, valid=False` with `stream_bank_match=True`, after `malloc_failures=3` and `active_cache_peak=16,253,629,944 B` on a 17,095,983,104 B card. It stopped at the gate rather than reporting a number, which is right; its 10.19 s still counts as spent.

## 2. MY PRE-REGISTRATION HAD A HOLE — self-reported

The doer's terminal reports all four pre-registered reads false, and my own arithmetic agrees. The observed case is: the reference sits **10.2 per cent faster** than the frozen anchor face, ours sits **7.8 per cent slower** than its bank, and the bracket itself is tight to **0.011 ms (0.012 per cent)**. I never wrote a branch for "reference off its anchor in the fast direction while ours is off its bank in the slow direction", and neither branch covered it. Banked as branch (e) for every future yardstick brief.

**Second miss of mine in the same brief, and it is the one that mattered:** I set the reference test against the **frozen anchor face (101.778 ms)** — but that face is a different **form** of the reference than the server-plus-one-token form my own brief specified. My register already carries this exact hazard, banked by me on 12-18: a reference figure must name its build, its gguf, its prompt **and the form of the run**, because the server form read 119.31 ms where the prefill-only form read 103.07 ms for the same job. The correct like-for-like denominator is the banked **same-form** reading: **90.4325 ms** (12-19 calibration, steady median, spread 0.931 ms, per-rep range 89.708-90.639).

Against that denominator: **91.354 and 91.365 ms = +1.0 per cent across four days.** So read (a)'s *substance* fires even though its literal test did not: **the yardstick is stable and our timed region is not.** The reference engine ran twice around our arm and moved 0.011 ms; our arm sat 7.77 per cent above its 12-22 bank (and 6.57 per cent above the second banked arm). This is not weather, and I am not framing it as the machine.

## 3. THE MECHANISM, found at ZERO card in the raw lines of R245 that I already had banked

On the **control** build, window A, the gated face, round 1 (21 steady repetitions, printed state byte-identical in every one):

| repetition position | median wall ms | versus the 12-22 bank 134.6331 |
|---|---|---|
| reps 1-3 | **133.13** | **-1.1 per cent — on the bank** |
| reps 10-12 | **146.83** | **+9.1 per cent** |
| reps 19-21 | 142.58 | +5.9 per cent |

The same first-half to second-half climb appears in two of the three control rounds - **+6.485 ms** in round 1 and **+8.541 ms** in round 2 (last-five median minus first-five median) - and **not** in round 3, which began high (first five 145.2606) and ended slightly lower (143.3101, -1.951 ms). The candidate's climbs are smaller: +3.436, +3.748 and +7.278 ms. So the honest shape is a **step to a higher plateau inside an arm, inconsistent across rounds**, not a clean monotone ramp: two of three control arms start on the bank and end 6 to 9 ms above it, while the third starts already above it - which is also consistent with an accumulation ACROSS rounds within one session. That inconsistency is exactly why R248 tests it in **fresh processes** rather than inferring a mechanism from three rounds.

Two candidate explanations die from the same banked lines: it is **not the weight cache** — `cache_peak 6,272,581,632`, `non_cache_active_bytes 6,534,520,840`, 125 resident entries, 125 hits, zero inserts and zero evictions, identical in all 21 repetitions — and it is **not kernel selection** — the hipBLASLt algorithm id is a single value (`54c20100...`) across all 3,003 decision lines in the arm. So something inside our timed region steps to a slower plateau while every counter I print stays flat, and the step is smaller on the changed build; whether it is driven by repetition position within an arm or by accumulation across the session is the first question R248 answers.

## 4. WHAT THAT DOES TO THE GRADE, said plainly

- The "+5 to +8 per cent cross-session shift" I put to the operator as an unresolved defect is **largely a protocol effect I walked into**: the 12-22 bank measured **9** steady repetitions; my briefs from R236 onward used **21**, and a 21-repetition median on this face and region sits 5 to 9 per cent above its own first three repetitions. A 21-rep median and a 9-rep median are not the same measurement — my own same-harness rule, now with the ramp measured rather than assumed.
- **The paired gains are untouched:** 12.2206 / 13.3267 / 14.6650 ms (median **13.3267 ms**) in the graded window are control-minus-candidate at matched repetition counts in the same process, so the ramp cancels. Those numbers do not move.
- The **grade** needs a wall measured at the bank's own repetition count. R245 already contains those lines but at the wrong count for a bank comparison; R248 measures it directly.

## 5. R248 ORDERED — the repetition-count discriminator plus the graded wall at the bank's own protocol

Brief at `evidence/p13-1218/briefs/r248.md`. Five fresh-process arms, window A, gated face: control at 3, 9, and 21 steady repetitions, control at 9 after an idle gap, and **the candidate at 9** so the graded number exists at the bank's own protocol. Expected **30-45 s** of card, hard stop 120 s. Reads pre-registered in the brief.

## 6. PRICE AND LEDGER

- **Price correction, again mine:** I estimated the yardstick at 90-120 s; it ran **22.08 s** for three phases including two engine starts. I over-priced it 4 to 5 times. Standing: a reference phase costs about 5 s, an ours-in-window-A phase about 7-10 s, and I will price yardsticks as `5 + 10 + 5 s` plus setup.
- **Ledger from the logs' own stamps: 96 runs, 2,488.995 s = 41 min 29.0 s, four builds** (previous 2,456.719 s over 91 runs, plus R246's 10.193 s in attempt 1 and 22.083 s in attempt 2 — five arms of card).
- Pull request #14 OPEN at `ff7bb258`, one open pull request; the candidate is still not stacked (his call). Decode FROZEN; **anchors FROZEN and untouched — no reference re-run was used to move any denominator, and tonight's reference readings are context beside the frozen values, never a re-stamp**; vLLM untouched. Adversarial audit still parked at the control plane pending franky's executor restart (asked 09:22:11Z).
