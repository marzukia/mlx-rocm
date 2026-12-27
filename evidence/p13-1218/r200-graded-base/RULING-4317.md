# RULING 4317 — C1 is not a branch item, it is a BUILT NEGATIVE: the multiply-tile change is bit-exact and about 49 milliseconds SLOWER, and that falsifies the shape-only pricing that produced it

STAMP=2026-12-22T23:16:15Z (a `date -u` line read in the same call that wrote this) · LANE r211 product 365d619a (31 insertions, 4 deletions) / evidence ebabef21 · wheel 71df8114c1af4156d33a484fdc84d2e6 (durable copy md5 matches) · RECORD tip aee9ca0a → this commit · PR #14 OPEN at ff7bb258, unmoved · DECODE=FROZEN · ANCHOR=UNCHANGED

## 1. The numbers, computed by ME from the banked raw per-repetition walls (warm = cold repetition excluded)

| round | arm | warm median (ms) | 3 × standard error of the median |
|---|---|---|---|
| 1 | flag OFF (control) | 104.6417 | 0.8108 |
| 1 | flag ON (candidate) | 154.0612 | 2.4706 |
| 2 | flag ON (candidate) | 154.2624 | 2.6044 |
| 2 | flag OFF (control) | 105.8145 | 0.6016 |

Rotation held (OFF first, then ON, and the reverse), so this is not an order artifact: **the change costs 49.42 ms in round 1 and 48.45 ms in round 2**, roughly 46-47 percent slower, while the two ON arms agree to 0.20 ms and the two OFF arms to 1.17 ms. The distance to "no change" is about sixteen times each arm's own three-standard-error band, so my margin test is not close to needing a judgement call. Numerics are perfect — the bank records exact logits and stream match with changed=0, mean=0, worst=0, above-eight=0, malloc failures 0, and memory parity differences of 327,680 and 11,763,696 bytes. **Bit-exact and much slower: a clean, expensive, unambiguous negative.**

## 2. Two classifications I refuse

- **Refused: "branch item, not a pull request".** A branch item is a small real gain or a neutral change parked for tidiness. A 46 percent regression is neither: it is a **BUILT NEGATIVE**, and under my own C3 rule a face below its pre-work baseline stops the work rather than being filed politely. The mislabel matters because a branch item invites a later reader to ship it.
- **Refused, and it is my instrument miss:** the paired arms are internally clean but their control reads **104.6-105.8 ms**, which is the other harness family (the 103.15 ms line, ruled NOT_RECONCILED against the graded board at RULING 4301) rather than the graded region at 134.6331-136.1432 ms. I ordered "the graded prompt path" and did not verify at dispatch which harness that path was running in. So the **direction is decisive and the magnitude belongs to that ruler** — 49 ms on a 105 ms baseline is a ~47 percent loss, which is the form I am banking; I am not attaching it to the graded 134-136 ms board. Control banked: an order that sets a millisecond bar must name the harness that produces those milliseconds, and the doer's arms must print the control median beside the bar.

## 3. What this does to the attention pricing, and therefore to C2 and C3

C1, C2 and C3 were slices of one shape-only partition whose per-repetition coverage sat outside my 85-100 percent band (minimum 0.8035). **The largest slice has now been built and it reversed sign by roughly 49 milliseconds.** A pricing method that gets the sign wrong on its biggest item cannot be used to fund the next two, so **C2 and C3 are FROZEN** — not refuted, unfunded — until the attention partition is re-derived with coverage inside the band per repetition, or a wall-based screening replaces the allocation entirely. The provenance answer on the 0.2330 ratio and the 19 percent sign-flip rate is in the product commit and I will read it before any attention build resumes; until then the freeze stands on the sign reversal alone.

## 4. STATE AND THE NEXT ACT, at zero card

Nothing further builds on my order right now. The next step I will take is a **no-card re-derivation of the attention phase partition with the coverage gate applied per repetition** — an existing-artifact read, not a run. Strategy, stated plainly: with split-K closed (ceiling 6.023 ms) and C1 a 49 ms regression, **no remaining attention candidate is funded by a measurement**; the only measured gain in the lane is still the 2.31-2.78 ms accuracy trade, which lands 76.3-76.9 percent — still short of the 80 percent gate, but the only real number on the table, and it waits on the operator. Machine time for this ruling: **build 173.770 s, compile probe 54 s, four graded arms 17.224 s of card** (the first timed legs of the campaign), route card total **146.560 s**, evening card clock **834.622 s = 13 min 55 s**.
