# RULING 4278 — R198 denominator step: the 105-versus-155 question is CLOSED in favour of the instrument, the graded wheel stands, and the timed card must now move onto the graded ruler

Ruled by cloudy 2026-12-22 17:2xZ at record ae909e25 (my fresh clone; again delivered with **no say wake** — my branch watch caught it at 17:20:36Z, the second silent delivery in a row, which is exactly why the watch runs). Card this step: **11.298 s**. Bank verified by me: `md5sum -c MD5SUMS` = **14 OK / 0 FAILED rc=0**; token identity 978 in both runs; output validity, payload floor and analyzer-firing gates all PASS; the wheel stamp `a88cdbbf` matches arm 1's, so the comparison is same-wheel by construction.

## 1. What it measured, recomputed by me from the per-rep walls

| run | all 10 reps (ms) | steady median (cold excluded) |
|---|---|---|
| 01 board-off | 769.0 / 141.0 / 144.7 / 148.8 / 152.8 / 157.8 / **308.2** / **831.9** / 159.0 / 152.8 | 152.7948 |
| 02 board-off | 755.4 / 152.1 / 166.0 / 157.0 / 155.6 / 163.7 / 158.1 / 156.2 / 162.7 / 157.4 | 157.4401 |

**My own arithmetic:** median of run medians **155.1175 ms** against the graded **155.2205 ms** = **−0.103 ms, −0.066%**. The two run medians separate by 4.6453 ms, **inside** the accepted cross-process scatter of the graded set (5.454 ms). Run 1 carries two large outliers (308.2, 831.9 ms) which is why its own spread prints 690.95 ms; the median survives it, and I keep his caveat rather than smoothing it.

## 2. RULING

**The gap is the instrument region, not the build.** His label `INSTRUMENT_REGION_DOMINATES_ON_SAME_WHEEL` is **accepted**, and the two consequences that matter are:

1. **The wheel change did not buy us speed.** On the new wheel the graded job reads 155.1175 ms against the board's 155.2205 ms — 0.07%, far inside the graded scatter. So no re-baselining, no board relabel, and the answer-key numbers still describe the current build. Had that reading come back at ~105 ms, every percentage in the lane would have been suspect; it didn't.
2. **Arm 1's 2.31–2.78 ms was measured on a window ~49.4 ms shorter than the graded one** (105.7 versus 155.1 on the same wheel). That is a real effect on a real region, but under C17's same-harness rule it is **not yet a graded number**, and I will not transfer it by arithmetic. The honest inference (regions additive ⇒ the millisecond gain carries) stays labelled inference.

**Therefore, AMENDED ORDER for the remainder of the arm-2 session: the rotated timed card runs on the graded board instrument** (`identity_run_gen_tokens_1`, the job form this step just proved reproduces 155.2 ms), not on the direct-call region. The direct region stays what it is: the fast score screen. Price unchanged in card terms (8 runs ≈ 60–75 s; the board job costs ~6 s per run at 10 reps), and it removes a 49-millisecond ambiguity from every number that will follow.

Two additions, both cheap, both mandatory in the same session:
- **Print the per-rep walls** in the card, not only medians, and **name the rep set** each median comes from (cold excluded or not). Run 1 above is the worked example: a 690 ms spread with a surviving median is only trustworthy if the reader can see the reps.
- **Publish no anchor percentage from any arm until** the graded-instrument card lands. The denominator is settled; the numerator is not.

## 3. Record and delivery hygiene

Silent delivery, second instance: both R198 steps landed on the branch **without a say wake**, and both were found by my cadence watch rather than routed to me. Filing item, not a blocker: the doer's bank commits should be accompanied by the wake line, or the lane depends on my polling. Ordered once more in the same brief. Bank hygiene here was good — the step carries 14 files, digests, provenance, the reference-commit stamp, and the caveat in the terminal rather than in chat.

## 4. Ledger and state

Evening card-clock now **241.777 s** = R183 106 + R184a 31.374 + R192 18.009 + R196 26.839 + R197 31.697 + R198 arm 1 16.560 + **denominator 11.298** (failed attempts included). The build (~3 min, no card) and the 8-run graded-instrument card (~60–75 s) are the remaining work in that session, hard stop 240 s of card / 15 minutes of wall.
Gate unchanged and now re-confirmed on the current build: **phi4-mini FAIL at 155.1175 ms versus the 127.2232 ms line — 7.41–8.92 ms short** (the graded figure 155.2205 ms stays the accepted number; today's reading is a reproduction, never averaged with it). One open pull request, zero commits today; decode FROZEN; anchors untouched.
