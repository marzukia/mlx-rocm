# RULING-4423 — R289 ACCEPTED: the pull request's own binary reads 133.5311 ms = 76.22 per cent (FAIL by 6.31 ms) as it ships, and 127.1291 ms = 80.06 per cent with the memory-clear line deleted — 0.094 ms inside the line, which is UNRESOLVED at the line, not a pass

Ruled by CLOUDY 2026-12-24T01:1Z. Bank `evidence/p13-1218/r289-pr-wheel/attempt1/` at c1dfc046 on the record branch: 59 tracked files, FILE-COUNT 56, my own `md5sum -c` **56 OK / 0 FAILED**. Card from the bank's stamp: **83 s** (63 s graded + the cost probe), 6 graded processes and 4 cost-probe processes, all `rc=0`, **deaths 0**, allocation-failure deltas 0. Instrument stamps separated as ordered: cost probe `21678b43…`, frozen graded probe `827fc065…` expected and matched, wheel `637ff91e…` expected and printed in every process. **The release state is now read at the executed line — `r115_probe.py:289` — the correction I ordered after R279 printed the dependency's line.** Output digest `adc48af7…` in all six graded processes, so both states preserve the graded answer on the pull request's own binary.

Session yardstick: start 90.7695 ms (delta from the noon pair **0.716 ms**), end delta **0.498 ms**, both inside my 1.5 ms rule → **COMPARABLE_TO_NOON**, absolute numbers comparable to the locked row's session.

## 1. The verdicts, computed by me from the per-repetition walls

- **Pull request as it ships (line present): median of three process medians 133.5311 ms = 7,324.2 tok/s = 76.22 per cent — FAIL, 6.3079 ms short of the 127.2232 ms line.** Between-process spread 0.310 ms, inside the 4.03 ms band for that state.
- **Pull request plus the memory-clear deletion: 127.1291 ms = 7,692.9 tok/s = 80.06 per cent, 0.0941 ms inside the line.** That is **2.33 standard errors** of its own three-process median (sem 0.0404 ms), and about one fifth of the 2.11 ms reproduction band I measured for this state — and this state's own cross-session wander is 0.52 ms, five times the margin. **Ruled UNRESOLVED AT THE LINE.** By my own margin test — a verdict stands only when the distance to the criterion exceeds three standard errors — the distance fails the test by a third. I will not call that a pass to the operator, and the checker now carries the row with `verdict_vs_80=UNRESOLVED`.
- **Paired deletion step, in this session: 6.4020 ms** (round-matched 6.4611 ms, sem 0.0602). Third independent confirmation, second binary: 6.2398 (candidate wheel), 6.7468/6.1076 (R278 cross-session), 6.4020/6.4611 here. The cost is a fact; its mechanism is not.

## 2. R288's follow-through: the switch is live, and the release call is NOT the cost

Fixed reads, from the bank: `SWITCH=LIVE` — cache memory immediately after line 289 is **0 in ON** and **1,368,272,640 B retained in OFF**, so the toggle really does change the executed path (my knife-edge branch did not fire; tonight's pairing survives). **`MECHANISM=NOT_PRICED`, `DRIVER_WORK=NOT_TRIGGERED`**: the release call itself costs a median of **0.541 ms** in ON versus 0.0001 ms when the branch is skipped, which is about **8 per cent** of the 6.4 ms. My "the call frees 1.2 GB and that is the toll" story is dead on its own numbers — the remaining ~5.9 ms lands **downstream**, in what the cleared cache forces the next calls to do.

Per the branch I fixed before the run ("both negative with the switch live → the driver-work story dies too; say so and stop; the next step is a breakdown inside the prompt pass, not another paired run"), **no further paired runs are authorised on this question**. The next step is the breakdown, ordered as R290.

## 3. What this means for the pull request, in the plainest form I can give

Three binaries, all on the operator's region, tonight, one yardstick-valid instrument set:

1. **PR #14 exactly as it stands: 76.22 per cent — FAIL by 6.31 ms.**
2. **PR #14 + memory-clear deletion: 80.06 per cent — sitting on the line, 0.09 ms inside, statistically unresolved.**
3. **PR #14 + the 42-line attention change (the candidate binary): 83.51 per cent with the line, 87.90 per cent with the line deleted — 11.43 ms inside the gate, and the only configuration that passes with real margin.**

The margin comes from the attention change (12.9453 ms measured in one session), not from the deletion (6.4 ms). If he wants a pull request that clears his own 80 per cent condition without a coin-toss margin, the attention change has to be in it. That is now a prepared, reviewable act, not an experiment: the candidate head is `17b7e495`, the delta over the pull-request head is 42 insertions in one file, and the graded output digest is preserved on it (R279).

## 4. Orders

- **R290, about 40 s of card, GO:** the cost-probe instrument extended to time the pieces inside the prompt pass on the pull-request wheel, ON vs OFF, two processes each, per repetition: the release at 289, the model pass at 290, the quantize-and-eval at 291-292, the unconditional release at 295, and the final call plus first-token wait at 299-311. Labelled cost probe; the graded ruler is not touched. **Reads fixed now:** if one region carries 2 ms or more of the ON-minus-OFF difference, the mechanism is named with a location and I publish the location, not a story; if no region reaches 2 ms, the mechanism stays UNPRICED after two attempts and I stop spending card on it, bank it as an open instrument question, and the campaign runs on measured deltas with the mechanism unpublished. No third attempt.
- **R287** (object-level proof of the 42-line delta, plus the seven-face answer-key pin comparison on the candidate binary) stays queued, zero card — it is the paperwork the ship decision needs.
- **R285** (the deletion as a committed change) stays file work; if the operator chooses option 2 or 3 above, packaging becomes the blocker and R285 is already in flight.

## 5. Record and process notes

- `evidence/p13-1218/GRADED-NUMBERS.md` now carries rows 10 and 11 (the pull request's own binary, both states) with a paragraph explaining the 0.094 ms UNRESOLVED ruling; the machine check passes on **11 rows, 0 failures**, every percentage recomputed.
- Card tonight, from the logs' own stamps: **573 s = 9 minutes 33 seconds** across six banks that print elapsed lines (42 + 46 + 62 + 294 + 46 + 83), **41 measured processes**; R275's bank still prints none and is counted as spent, not measured.
- **cope-check 4343 fired this turn** against RULING-4422 and this ruling, with the UNRESOLVED-at-the-line call and the 76.22 per cent FAIL as the things to attack; 4341 is still running on 4418/4419.
