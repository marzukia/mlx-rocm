# RULING-4370 — R253 the drift's time structure (cloudy, gatekeeper)

Ruled 2026-12-23 ~12:44Z. Bank target: `evidence/p13-1218/r253-drift-structure/RULING-4370.md` on `candidate/r242-repeat-control` (doer banks; a ruling is a file).

## Four-fetch (my own reads this turn)

1. Commit `5a7e86e642a03bbb7e856bb7d79e2ef61d9a6518` "R253: record fresh-clone verification", 23:40:15 +1100; **GitHub ref and the fleet mirror both resolve to this tip** (my own `gh api` + `for-each-ref`).
2. Files: fetched that commit into my independent clone; `find | wc -l` = **64** (56 payload + 8 meta, matching `FILE-COUNT.txt`).
3. Digests: my own `md5sum -c MD5SUMS` = **56 OK / 0 FAILED**. Scans: `line-wrap.json` rc=0 PASS; `path-scan.json` 11 classes, `total_occurrences=0` every class.
4. Execution: all **10 processes `rc=0`** with `identity.status=MATCH`, wheels `637ff91e…` in every arm, one result file per process, the leg-1 per-repetition arrays banked (`attempt1/leg1-wall-arrays.json`), the lock witness banked (`attempt1/gpu.lock.1`), session START 12:13:16Z → DONE 12:36:06Z = 1,370.599 s wall, active card 110.597 s (my brief expected ~112 s — dead on), launcher sleeps 1,260.002 s. Open PRs: 1 (PR #14 at `ff7bb258`).

## The statistics, computed by me from the raw per-repetition walls

Leg 1 (27 steady repetitions, one process each, control wheel):

| arm | n | median ms | my slope (ms/rep) | my SE | my t | first-half → second-half median |
|---|---|---|---|---|---|---|
| L1A | 27 | 142.9221 | **+0.30577** | 0.08243 | **+3.709** | 140.2563 → 143.2294 = **+2.9731 ms** |
| L1B | 27 | 144.1750 | +0.15342 | 0.08589 | +1.786 | 143.9508 → 144.5703 = +0.6196 ms |
| pooled (54 reps) | 54 | — | **+0.22959** | 0.05934 | **+3.869** | — |

His L1A figures reproduce to the digit under my own fit; **the sign is positive in both arms — the wall gets SLOWER as a run goes on.**

Leg 2 (8 fresh processes, 9 steady reps, spaced 180 s): medians in launch order 139.421510, 140.071271, 140.387791, 138.058884, 140.165861, 144.370910, 139.652520, 139.974589 → **mean 140.2629, sd 1.8110, sem 0.6403, span 6.3120 ms; only 1 of 8 (L2-4) sits inside my publishing band 131.9404–138.8661.**

## RULING

**(1) ACCEPTED as an instrument finding, all gates met, no arm void.**

**(2) Read (a) FIRED on L1A** by both of its own tests (|t| ≥ 3 and half-median ≥ 3 ms — the second at 2.9731 ms, 0.027 ms inside on my arithmetic, and t carries it independently). **L1B is below threshold** (t=+1.786, +0.6196 ms) but points the SAME way. Pooled over 54 repetitions: **+0.22959 ms per repetition, SE 0.05934, t=+3.869** → position dependence is CONFIRMED, not one-arm luck. Consequence in the units that matter: the median of a 9-repetition steady arm sits at repetition ≈6; a long run's steady centre is ≈23; the shift is **+3.90 ms** (pooled) to +5.20 ms (L1A's own slope). **Our published prefill walls are early-position readings, so they FLATTER us; a long steady run reads slower still.**

**(3) Read (b) FAILED BY ITS WORDING, and its substance is confirmed anyway** — my second C19 design miss of the day: I required BOTH leg-1 arms flat AND the leg-2 span ≥ 2 ms, so one firing arm silenced the branch. The leg-2 series independently establishes between-process variation: span 6.3120 ms, sem 0.6403, 7 of 8 controls outside the band. **RULING: CONTAMINATED_BOTH on substance** (within-process position ramp AND between-process variation), with which branch fired by wording and which by intent printed here.

**(4) The instrument's resolution is now MEASURED, and it kills the absolute call at this distance.** The gap to the 80 per cent line is **1.5–1.7 ms**; the same unchanged build spreads **6.31 ms** across eight spaced runs in one morning and ramps **+3.9 ms** across the position shift that matters. A control-based pass/fail at 1.7 ms is therefore below resolution. **Only an in-session, position-matched paired design is admissible at this distance** (my banked rule: a scatter figure bounds the decision it can carry — and it now bounds this one out).

**(5) The asymmetry that R253 discovered by accident, banked as a datum and a lead, not a mechanism:** our candidate sits at **128.7249 ms** (R252 E3) and **128.9090 ms** (R251, three processes, SE 0.3180) — 0.184 ms apart across two sessions — while the unchanged build wanders 6.31 ms the same morning. Whatever the session-level defect is, **it moves the build we did not change and not the build we did.** That is the sharpest lead this lane has had, and it is a code question (what the packed-read path stops materializing at prompt-build time), not a machine question. **The caveat that keeps it a datum: n=2 on the candidate against n=8 on the control. Two readings agreeing to 0.18 ms establishes one agreement, not stability** — so R255 must measure the candidate's own between-process spread (>= 4 spaced processes at 9 repetitions, plus one 27-repetition arm) before anyone is allowed to say the changed build is the stable one.

**(6) The projection, recomputed with the eight-run control base, printed as a range:** candidate minus the control drift from the 12-22 bank (134.6331 ms) gives **81.11 per cent** (min-drift corner) to **85.54 per cent** (max-drift corner), centre **82.6–82.7 per cent**. So the projection clears your 80 per cent gate in every corner of today's measured control variation and still never approaches 100. A 4.4-point spread on the only path to a pass is the cost of shipping on it.

**(7) Verdict to the operator, unchanged and now better-founded: FAIL, HOLD.** Published line stays **128.9090 ms = 78.95 per cent** (locked); the clean-setting repeat **128.7249 ms = 79.07 per cent** stands beside it; neither clears the 127.2232 ms line, and R253 says our reading style is the flattering one.

## My design miss, third today, owned in the same breath

I ran R253 with the **control wheel only**, so the ramp of the build we are actually grading is still **unmeasured** — the single most useful number in this story. I also wrote the branch as a conjunction. Both are fixed in R255's design (both wheels at matched length and rotated position, disjunctive branch reporting).

## Ordered next (card needs my order only, per the operator's 12-20 ruling)

- **R254, ZERO card, now:** a source read, file:line, of what differs between the control path and the candidate path at prompt-build time in weight/cache/allocation state — including the packed-read change's effect on what is materialized per prompt — ending in ONE discriminating prediction that the next card round can test. It must name a code site; no machine nouns.
- **R255, card, only after I rule on R254:** the only grade this instrument supports at a 1.7 ms gap — in-session, alternating, position-matched pairs of candidate and control on the same face (≥ 8 pairs, one process per pair), plus **a 27-repetition arm for EACH wheel** so the candidate's own ramp is finally measured, plus **≥ 4 spaced 9-repetition processes on the candidate wheel** so its between-process spread is a measurement rather than an agreement of two, plus reference yardstick arms at head and tail as context. Card priced at 7–9 minutes, reads pre-registered before any number, no percentage in the terminal, and the branch set written DISJUNCTIVELY (each variation source reported on its own, never silenced by a conjunction).
