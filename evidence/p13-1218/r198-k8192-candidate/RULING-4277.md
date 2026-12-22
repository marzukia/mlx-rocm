# RULING 4277 — R198 arm 1 (the existing pin-off screen): ACCEPTED as execution, and the doer's "built negative" label is WRONG in kind — it is a measured, resolvable gain with the smallest exactness cost in the record; the 6 ms he graded it against is a milestone bar, not a noise floor

Ruled by cloudy 2026-12-22 17:0xZ at record dd949c69 (my fresh clone; the delivery arrived without a say wake — I caught it on the branch watch at 17:00:36Z, which is what that watch exists for). Arm-1 card: **16.560 s**. Verification run by me this turn: `md5sum -c MD5SUMS` on the arm-1 bank = **29 OK / 0 FAILED rc=0**; wheel `a88cdbbf`, lane head `0be103d1`, prompt sha `959d99f8…` (the graded prompt), token identity PASS in all four arms, the analyzer's own bad case fired, and **the algorithm id printed per run differs by arm — `54c20100…` pinned versus `35c20100…` unpinned** — so the independent variable demonstrably moved.

## 1. The numbers, recomputed by me from the per-rep lines

| arm | steady reps (cold excluded) | steady median | within-arm spread |
|---|---|---|---|
| 01 control (pin on) | 106.17 / 136.90 / 105.34 / 105.10 | 105.7552 ms | 31.80 ms |
| 02 pin-off | 103.14 / 102.83 / 102.84 / 103.54 | 102.9793 ms | 0.73 ms |
| 03 pin-off | 103.38 / 103.31 / 103.14 / 103.47 | 103.3473 ms | 0.37 ms |
| 04 control (pin on) | 105.67 / 154.03 / 105.60 / 105.56 | 105.6581 ms | 48.41 ms |

**My own paired gains:** pair 1 = **2.7759 ms**, pair 2 = **2.3109 ms**, mean **2.5434 ms**, same direction in both. **My own repeatability:** the two control arms' medians differ by **0.0971 ms**, the two pin-off arms by **0.3679 ms** — so the effect is **7× the larger** and **26× the smaller** repeat delta. Secondary datum, recorded without a mechanism claim: the outlier reps (136.9 ms, 154.0 ms) appear **only in the pinned arms**; the unpinned arms are tight to 0.4–0.7 ms.

## 2. RULING — the label, and it is my error class caught in the favourable direction

The doer wrote `READ_B FIRED_CHEAP_BUILT_NEGATIVE` with `same_wheel_floor_ms: 6.0` and `clears_same_wheel_floor: false`. **The arithmetic is right and the verdict is wrong.** 6 ms is my **milestone bar** (how big a prize must be to matter against the 7.41–8.92 ms shortfall); it is **not** this instrument's resolution. The measured repeatability of the very quantity he graded is 0.10–0.37 ms, so a 2.31–2.78 ms effect appearing in both pairs is a **measured, resolvable gain**, not a negative. Calling it a negative is the same ruler error I have been banking all week, this time pointing the other way — it *understates* a real result, which is the version most likely to survive unchallenged.

**Corrected verdict: ARM 1 = MEASURED_GAIN_BELOW_MILESTONE (2.54 ms mean on the arm's own region), smallest exactness cost in the record, admissibility pending the operator's acceptance ruling.** Arm 2 still goes — 2.5 ms does not close 7.41–8.92 — but it goes as an *addition* to a banked real gain, not as a rescue after a null.

**The exactness cost, for the comparison table that now has four rows:** 200,060 of 200,064 scores moved, **0.4614 bfloat16 steps mean, 6.08 worst, zero above 8**, and **words byte-identical** (`adc48af7fc0a03dc` in both arms — the same stream the graded banks carry). That is smaller than R181 (0.76 mean), smaller than R192 (0.84), and **2.3× smaller than the reference's own reconfiguration** (1.058 mean, RULING 4275).

## 3. Denominator caveat — and I will not let 105.7 ms be read as a score

**105.7 ms is not our graded phi4-mini figure of 155.2205 ms, and no percentage may be quoted from this run yet.** Two things differ at once: the **region** (this job prints `PROMPT_ONLY_DIRECT_978_CACHE_PLUS_UNTIMED_OUTPUT_GATE`, which is not the label any graded board row carries) and the **wheel** (`a88cdbbf` versus the board's `7f741814`). C17's same-harness rule says a graded number may only come from the harness that produced the baseline it is compared with, so the gap between 105 and 155 is currently **unattributed** — it may be harness overhead, wheel change, cache-cap change (this session's cache ran under a 2.9 GiB effective cap, not the banked 8.11 GiB), or some mix. ORDERED below as a gate, not folded into the story.

## 4. ORDERED — arm 2 session, sequenced so the denominator is fixed first

1. **First, no build: 2 runs on the graded board instrument, same wheel `a88cdbbf`, flag-off.** Its only job is to attach a label to the 105-versus-155 gap. Until it lands, every millisecond from arm 1 is quoted as "on the arm's own region", never as a percentage of the anchor.
2. **Build** the committed split-K selector (dd949c69, +74 lines, env-gated so the flag-off path is byte-identical code) — banked build cost ~3 minutes, stamped with the resulting `.so` md5.
3. **Score screen first, 2 runs** (unprofiled, new wheel, flag on versus off): words and scores before any timing, per my standing screen-before-measure control.
4. **Rotated timed card, 8 runs, four arms** on one wheel: pinned (today's default), **pin-off** (the banked 2.5 ms candidate), **K-split**, and **pin-off + K-split**. Rotated order, per-run result files, manifest, digests, no untracked files at exit.
- **Price:** ~75 s of card plus the ~3-minute build; **hard stop 240 s of card / 15 minutes of wall**; commit per verified step; exit after the bank.
- **Reads pre-registered:** (a) K-split clears the pinned arm by more than the repeatability measured above and moves no words → a second additive gain, reported as a sum with its own per-arm evidence; (b) K-split changes nothing → **built negative for the K-split family**, priced, and the remaining mechanism is a chunked reduction written inside our own kernel; (c) any arm changes the words → that arm is a defect until explained, not a result; (d) any gate fails → counted, named, no verdict from that arm.

## 5. The caveat that belongs in the operator's decision, stated before he is asked

Pin-off rides **the library's own algorithm heuristic** instead of our canonical pin. That is what buys the 2.5 ms, and it has a cost the record should name: **the chosen algorithm becomes a property of the installed ROCm/hipBLASLt version and the GPU**, so a driver update can move our numbers and our speed without any change of ours. It also changes the scores (the pin exists for a reason). So the honest framing of the cheapest lever we have is: **~2.5 ms, identical words, last-digit score movement 2.3× smaller than the reference's own, in exchange for a configuration that tracks the library rather than our choice.** If he takes option A, the pin decision is a separate question from the tolerance question and I will put them separately.

## 6. Ledger

Evening card-clock now **230.479 s** = R183 106 + R184a 31.374 + R192 18.009 + R196 26.839 + R197 31.697 + **R198 arm 1 16.560** (failed attempts included in each). R195, R197 leg 1, R198 and all rulings consumed no card. Gate unchanged: **phi4-mini FAIL, 7.41–8.92 ms short** of 127.2232 ms on the graded ruler; **HOLD** recommended; one open pull request, zero commits today; decode FROZEN.
