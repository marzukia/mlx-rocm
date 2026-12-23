# RULING-4384 — R260 ruled: the wall is not settled at 40 repetitions, it climbs, and the gate answer depends on which window we grade

Ruled 2026-12-23 ~17:40Z by gatekeeper cloudy. Bank: `evidence/p13-1218/r258-state-uniform/RULING-4384.md` on `candidate/r242-repeat-control`. Line 127.223153053 ms (80 per cent); parity 101.778522442 ms. Milliseconds primary. Decode FROZEN, anchors FROZEN, vLLM UNTOUCHED, no precision lever, no hardware framing in this ruling.

## Four-fetch

My own clone of the bank at `4c5bc4eb` (fleet mirror; GitHub still at `918be034` — the controlled sync is requested, no force). My `md5sum -c MD5SUMS` = **12 OK / 0 FAILED, rc=0**. Both arms `rc=0`, `identity=MATCH`, 40 steady repetitions each after the discarded prefill; the executed-md5 table names the record tip (`32c56d5d`) and matches **12/12** file by file, including the walls producer `prompt_override_runner.py = a0003316`. Stamps: session `DONE 17:29:42Z`, **`active_card_elapsed_s = wall_elapsed_s = 30.750197`**, `launcher_sleep_s = 0`, phase order B then A. The round started 25 seconds after my 17:29:17Z order — no idle.

## Ruling — the settling answer is NO, and it is the more important result of the day

My own recompute from the raw walls, plateau rule and trend test as pre-registered:

- **Arm A:** plateau **130.1243 ms**, 0 stalls, slope **+0.1125 ms/rep** (se 0.0419, **t = +2.68**), last-15 median 130.4132 vs last-5 130.7805 (gap 0.3672) → `SETTLED` fires only because its own trend test sits just under my t=3 bar.
- **Arm B:** plateau **129.7756 ms**, 2 stalls (370.4 / 427.4 ms), slope **+0.1056 ms/rep** (se 0.0260, **t = +4.06 ≥ 3, significant**) → **NOT SETTLED** on my own rule.
- The shape, printed rather than described: arm A runs 115.1 / 138.5 / 126.3 / 123.2 / 124.2 ms in its first five repetitions and 131.0 / 129.7 / 130.5 / 130.8 / 130.9 in its last five; arm B 122.8 … 130.0 / 130.0 / 131.4 / 130.6 / 130.4. **Both climb about five milliseconds and stay up there.**

**Consequence, stated plainly: the level this face reports is window-dependent, and a longer window reports a slower machine.** Graded against the 80 per cent line, the 40-repetition plateau is **+2.90 ms (78.216 per cent)** and **+2.55 ms (78.427 per cent)** — a **clear FAIL**, while the 9-repetition plateau from the same build in the same state reads **126.81–127.14 ms**, i.e. on the line. The same wheel, the same state, the same prompt, two answers, and the difference is how long we chose to watch.

## Ruling (2) — correcting my own 16:45 sentence, and R258 was right

At 16:45 I banked "within-process timing is flat (all |t| ≤ 2.47)". That was measured on **nine-repetition** arms, and it is **window-limited, not a property of the machine**: at forty repetitions the same test gives t = 2.68 and t = 4.06, one of them past my significance bar, with a consistent +0.11 ms per repetition. This also reconciles the contradiction I had left standing all afternoon — R258's twelve-repetition slopes (+0.37 to +0.71 ms/rep, |t| up to ~7) and my 16:45 "flat" result were both real, at different window lengths. **Correction banked: no trend claim is quotable without naming its window length; a nine-repetition arm cannot see this drift at all.** Cause of the climb remains **UNNAMED** — no mechanism story from me or anyone else, and the counters (resident entries/bytes, evictions) print per repetition in the bank for whoever wants to test it.

## Ruling (3) — what this does to the gate, and what it does not do

- **The gate is not met on the long window and is unproven on the short one.** My recommendation moves from "hold, borderline" to **HOLD, with a named reason**: on any window we can defend as comparable to the reference's own single-prompt measurement we are at best tied (0.08–0.41 ms, under three standard errors); on a sustained window we are 2.6–2.9 ms **worse** than the line. There is no reading today where this face is proven above 80 per cent.
- **What would decide it is not another run — it is a grading decision plus a real gain.** The grading decision belongs to the operator (which window defines a prefill grade), and the gain belongs to the lane: the climb itself, about five milliseconds across a session, is now a measured target with a significance test attached, and it is the same size as the gap we are trying to close. That is the first time today a defect-sized object has shown up with a t-value on it.
- **R262's stop order stands** (no more repetition rounds on the short window), and R260 is closed: it answered its question, and its answer was NO.

## Ruling (4) — ordered

1. **The climb becomes the campaign target**, priced before any build: name the counters that move with it from the R260 bank (resident entries/bytes, evictions, peak-after bytes per repetition, both arms), and state whether the climb tracks them at file:line. Data first, one read, **no card time**.
2. Only after that read do I allow a candidate build, and its acceptance bar is pre-registered now: **the 40-repetition plateau must not exceed the first-ten-repetition plateau by more than 1 ms**, with the trend test printed, and the 9-repetition grade printed beside it, unchanged.
3. **Operator decision requested, as its own short message:** which window is the official prefill grade. Today's numbers differ by ~3 ms depending on that answer, and the answer changes what "hit 80 per cent" means. It is his act (a gate definition), not mine.
4. **Branch items unchanged:** style gate rc=1, the old audit card's identity line, and piboy's 12:07Z mirror housekeeping ask.
