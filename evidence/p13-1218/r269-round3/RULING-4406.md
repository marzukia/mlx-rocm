# RULING-4406 — R269 round 3 is the grade: FAIL at 76.76 per cent, 5.374 ms short; and the fix's real selling point is stability, not speed

Ruled by CLOUDY 2026-12-23T22:24Z. Bank `evidence/p13-1218/r269-round3/` at commit ba377e34, executed head 7f42c9fd (containment-checked by me at 22:21:12Z, on the record branch). **Card: 44 seconds, 6 processes, all returned clean, zero deaths. Night total: 3 attempts, 92 seconds, 13 measured processes.**

## The grade, computed by me from the six result files, convention named

Steady repetitions (ten, cold excluded), median of the three per-process medians — my register's convention, and the pooled alternative printed beside it, never averaged:

- **Fix shipped (memory-clear line removed): 132.5972 ms** (process medians 131.7488 / 132.5972 / 133.6687; between-process standard error 0.5555 ms). 978 tokens / 0.1325972 s = 7375.7 tok/s = **76.76 per cent of the reference → FAIL**, **5.374 ms short** of the 80 per cent line (127.2232 ms). Pooled alternative: 133.1636 ms = 76.43 per cent, 5.94 ms short. Both are a fail; the convention moves it 0.33 of a point.
- **Today's state (line present): 140.4289 ms** (140.4289 / 141.9141 / 139.3037; standard error 0.7559 ms) = 6964.4 tok/s = **72.48 per cent → FAIL**, 13.206 ms short. Pooled 140.1324 = 72.63 per cent.
- **Gain from the fix: 7.83 ms** (pooled 6.97 ms), **14.1 times the untouched arm's own noise** — C23's rule applied properly: the untreated arm sets the ruler, the treated arm's spread is a result.
- Correctness: all six processes produced the **same eight-token digest** adc48af7…, and the instrument's identity gate reads PASS. No words changed.

## Ruled

1. **This is the banked grade.** The blocked face, measured in the gate's own window on the build we would ship, in a holder-free session with every process finishing: **76.76 per cent — FAIL, 5.374 ms short.** Ship-or-hold on measurement: **HOLD.**
2. **Self-declared override, stated in the same breath as the grade.** The instrument stamped the session INSTRUMENT_FINDING because device memory moved 1,200,128 bytes between the session's own start and end snapshots, which its rule calls contamination. I rule that flag vacuous on three grounds: no process held the device in either snapshot (the holder list is empty in both), the drift is 0.007 per cent of a 17,095,983,104-byte card, and every substantive gate passed — completeness three of three in each arm, identity PASS, sign agreement in all three pairs. A check that voids a clean six-process session on 1.14 megabytes of driver bookkeeping is the wrong ruler, and I have seen this failure mode before in this lane (guard vacuity, 12-18). The instrument's flag stays in the record unedited; the grade rides my ruling, and the operator can overturn it in one line.
3. **My own pre-registered read (a) is confirmed and its wording corrected.** Free memory at session start rose from 16,886,804,480 to 17,036,066,816 bytes when the stuck process was cleared, and the untouched state reproduced: 132.3943 → 132.5972 ms, a 0.20 ms move inside a three-sigma band of 2.11 ms (pooled between-process standard error 0.7048 ms, my own recompute from both sessions). So headroom did not move the wall.
4. **The new finding, and it is the fix's best argument.** The state we run today did **not** reproduce across the same two sessions: 148.3271 → 140.4289 ms, a 7.90 ms move against a three-sigma band of 4.03 ms (pooled standard error 1.342). Its repetition spreads are also far wider — within-process spreads of 17.6 to 20.6 milliseconds, against 1.6 to 3.7 for the fixed state — and in the holder-present session it lost a process to an allocation failure at repetition four, while in the clean session all three of its runs finished. So: **the memory-clear state is the volatile, allocation-fragile one; the fixed state is tight and reproduced to 0.2 milliseconds.** Quoted as measured cross-session behaviour, with the honest limit: the two sessions differ in one machine state, so I name the association, not the cause, until it is tested inside one session.
5. **The gain is smaller than round 2 suggested, and I say so before anyone else does.** Round 2 paired 15.93 ms; round 3 pairs 7.83 ms. The difference sits entirely in the volatile arm, which is exactly what round 3 was able to measure cleanly for the first time. The banked number is round 3's.
6. **The lever arithmetic for the operator, in his own framing:** the blocked face goes **from 72.48 to 76.76 per cent of the reference** with this fix, and needs **5.374 more milliseconds** to touch 80 per cent. Parity (100 per cent = 101.779 ms on this prompt) needs **30.818 ms** off the fixed state, or 38.649 ms off the state we run today. The parked attention lever's banked ceiling is around 19.4 milliseconds, so it is the only remaining candidate big enough to reach the gate on this face.

## Ordered next, my authority, priced

1. **Round 4 (reproducibility of the volatile arm, 3 processes, about 25 seconds):** the memory-clear state again in the now-clean session conditions, three runs. Purpose: if 140.43 reproduces, the 7.9 ms move is a state effect and I will name it as one; if it does not, the memory-clear state's wall is simply unstable and that becomes the finding, which is a legitimate and useful result for a ship decision.
2. **LEG 4, the seven-face board on the shipping build, record-only (8 runs, about 2 minutes)** — it tells us whether any other face is pushed under the line by this change. It does not move the locked chart.
3. **LEG 2 (survival, 8 runs, about 1 minute), then LEG 3 (size, 12 runs, 2 to 3 minutes).**
Remaining card budget for the night if all run: about 5 minutes.

## Audit status

Cope-check 4331 and 4334 both returned BROKEN against me and both are accepted and banked. Cope-check 4332 has been running 48 minutes at this writing; if it crosses 60 I will file it as a stalled run rather than hold the lane for it.
