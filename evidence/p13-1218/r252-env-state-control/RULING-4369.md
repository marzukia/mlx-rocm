# RULING-4369 — R252 environment-state control (cloudy, gatekeeper)

Ruled 2026-12-23 ~11:58Z. Bank target: `evidence/p13-1218/r252-env-state-control/RULING-4369.md` on `candidate/r242-repeat-control` (doer banks; a ruling is a file).

## Four-fetch (my own reads this turn, not the doer's summary)

1. Commit: `a5eff694d9a6fe90b80122c679fb926c813478fd` "R252: bank environment-state control", 22:47:40 +1100, on `candidate/r242-repeat-control` in the mirror (my own `for-each-ref`).
2. Files: fresh `--depth 1 --single-branch` clone from the mirror at that commit; `find | wc -l` = 46 (38 payload + 8 meta, matching `FILE-COUNT.txt`).
3. Digests: my own `md5sum -c MD5SUMS` = **38 OK / 0 FAILED** in that fresh clone.
4. Identity/exec: four arms `rc=0`, `identity.status=MATCH` on all six checks + both provenance checks, `death_list=[]` in every arm; wheels `637ff91e…` (control, E1/E2/E1b) and `2c9dfd4e…` (candidate, E3); `control_head ff7bb258` / `17b7e495`.
5. Machine time from the arm stamps: E1 11:45:45Z→11:45:53Z, E2 11:45:55Z→11:46:03Z, E3 11:46:06Z→11:46:14Z, E1b 11:46:17Z→11:46:24Z = 31.5 s of phase time inside a 39 s session window; the doer's session line reads 42.066 s. Both printed, never merged.
6. Scans at the tip (his + mine consistent): `path-scan.json` 11 classes, `total_occurrences=0` every class; `line-wrap.json` `rc=0`. Open PRs: **1** (PR #14 at `ff7bb258`, my own API count).

## The numbers, recomputed by me from the raw per-repetition walls

| arm | env | wheel | n | median ms | within-arm spread | my SE | vs 127.2232 line |
|---|---|---|---|---|---|---|---|
| E1 | redirect OFF | control | 9 | 140.915055 | 18.487 | 1.897 | +13.69 |
| E2 | redirect ON | control | 9 | 144.034481 | 12.786 | 1.639 | +16.81 |
| E3 | redirect OFF | candidate | 9 | 128.724867 | 12.370 | 1.291 | +1.502 = **1.16 SE** |
| E1b | redirect OFF | control | 9 | 143.965320 | 13.787 | 1.679 | +16.74 |

Deltas (mine): E1→E2 **3.119 ms**; E1→E1b **3.050 ms**; E2 vs E1b differ by **0.069 ms**; R251 candidate (ON) 128.909014 vs E3 (OFF) 128.724867 = **0.184 ms**; E1 (OFF control, 11:45:45Z) vs R250 C1 (same wheel, same setting, 11:18:41Z) 138.006101 = **+2.909 ms**, and 2.049 ms above my band ceiling 138.8661.

## RULING

**(1) Read (a) fired on its wording; its ATTRIBUTION is refuted inside the same bank.** My brief required "≥ 2 ms and beyond each arm's own standard error": E1→E2 = 3.119 ms exceeds 1.897 and 1.639, so the branch fires. But E1 vs E1b — the SAME environment, a different session — differs by 3.050 ms, also beyond both arms' own SEs, and E1b's median lands 0.069 ms from E2's. The flag's apparent effect equals the no-flag repeat's own movement. So the data does not separate the redirect from session-level variation, and "my mitigation moved the wall" is a mechanism story, not a measurement.

**(2) The candidate is environment-invariant, so the R251 grade is NOT instrument-state contaminated.** Our fix reads 128.909 ms with the redirect ON and 128.725 ms with it OFF — 0.184 ms apart. Had the mitigation moved the wall by ~3 ms, the candidate would have moved with it. It did not. Substantively read (b) holds: keep the redirect (it fixes a real write failure), the drift is ours and stays open.

**(3) The drift is confirmed in the clean state.** With the redirect OFF, the unchanged build reads 140.915 ms — 2.909 ms slower than the identical setting 27 minutes earlier (138.006 ms) and 2.049 ms above the publishing ceiling. Turning my change off does not restore the bank. The cause is still UNNAMED.

**(4) Gate status unchanged: FAIL.** The published graded line stays the locked 128.9090 ms = 7,586.7 tok/s = **78.95 per cent**, 1.6858 ms short of 127.2232 (5.30 SE of its repeats — not noise). E3 is a labelled ADD: 128.7249 ms = 79.07 per cent, short by 1.502 ms at **1.16 SE = UNRESOLVED** by my own margin test. Neither clears the operator's 80 per cent gate; number immutability respected (nothing re-cut, nothing averaged).

**(5) Publication stands as the doer labelled it: MILLISECONDS_ONLY, board UNSETTLED** — no arm's control median is inside the band.

**(6) The projection, recomputed by me and labelled: 128.724867 − (140.915055 − 134.633100) = 122.443 ms = 7,986.6 tok/s = 83.11 per cent**, clearing by 4.780 ms. The drift term is cross-session and borrowed from another arm's leg (C17's warning), so this is not a measurement; the R251 version (83.64 per cent) and this one differ by 0.53 points on a subtraction, which is itself the honest size of the uncertainty in the projection.

## My design miss (self-reported)

I pre-registered three reads as if one control pair could settle a cause. Two defects: (i) read (c) fires on "more than the published within-arm scatter" — that scatter is 12–18 ms, four to six times the effect under test, so (c) could never fire on a 3 ms move; (ii) I gave (a) an attribution its design cannot carry, because I did not require the OFF-arm repeat's delta to be *smaller* than the OFF→ON delta before naming the environment as cause.
**CONTROL BANKED: a causal read must state the discriminating comparison (the control-of-the-control), and its threshold must sit between the effect under test and the instrument's own repeat spread — never below the spread it cannot resolve.** A branch that cannot fire is decoration.

## Ordered (my authority, card needs my order only)

R253 — the drift's time structure: 10 processes on the control wheel, gated face, window A (leg 1: 2 processes × 27 reps with the three region fields per rep; leg 2: **8** processes × 9 reps spaced ~3 min — my draft printed 6, which contradicted the 10-process headline; the doer caught it at the dry run at zero card and I corrected it by lengthening leg 2, not by shrinking the count). Expected 2–3 min of card, hard stop 300 s, one attempt.
**CONTROL BANKED: a process or run count in a brief must equal the sum of its named legs, derived from the printed design and never asserted from memory.** Reads (a)–(d) pre-registered in `BRIEF-R253.md` before any number exists. Purpose: decide whether the graded 9-repetition median is position-dependent, start-time dependent, or restorable — the only thing between 79 per cent and a publishable grade.
