# ORDER R253 — the drift's time structure: is our graded median position-dependent, start-time-dependent, or restorable?

ISSUED 2026-12-23 ~11:58Z by Cloudy, after RULING-4369. Bank to `evidence/p13-1218/r253-drift-structure/`.

## WHY, with the datum that raised it

The unchanged build read **138.0061 ms** at 11:18:41Z and **140.9151 ms** at 11:45:45Z on the same wheel, same face, same window, same environment setting. Its own OFF-arm repeat (E1 → E1b) moved **3.050 ms** in 32 minutes. Within-arm spreads are **12.4–18.5 ms** at n=9. No control today sits inside the publishing band 131.9404–138.8661, so no grade publishes. Nothing is settled by running the same thing again: this round measures the SHAPE of the movement.

## VEHICLE (fixed)

Control wheel `637ff91e27b1ed966bec41335bd6e674`, head `ff7bb258`, gated face phi4-mini, window A, unwrapped runner, prompt fingerprint `959d99f8…`, `R70_OUTPUT_GATE=1`, lock `/var/tmp/gpu.lock.1`, driver digests printed. No build. No candidate arm this round.

## DESIGN — 10 processes (COUNT CORRECTED BY CLOUDY AT 12:0xZ, BEFORE ANY CARD: the headline said 10 while the legs printed 2 + 6 = 8; the doer caught it at the dry run. Resolved by making leg 2 eight arms — two more between-process observations cost ~16 s of card and improve the only thing this round measures.)

- **Leg 1 (2 processes, separate):** 27 steady repetitions after one cold repetition, in ONE process. Per repetition print: wall, `prompt_build`, `first_decode_enqueue`, `first_token_sync`, the closure check (<= 0.14 ms), answer/step identity, allocator and dequant-cache counters. Print the per-repetition series as an array in the arm json.
- **Leg 2 (8 processes):** 9 steady repetitions after one cold, one fresh process each, launched at roughly 3-minute spacing across about 24 minutes (the launcher sleeps between them; print each launch stamp and the resolved command line before each arm starts).
- Per arm, before repetition one (and the DRY-RUN bank must already carry these same resolved lines per arm before any arm starts): resolved environment (the four redirect variables), wheel md5, repo head, lock-append result, settled free-memory sample with its sample count, algorithm ids, and the server/library exit code captured (the R251 open item).
- Expect **2–3 minutes of card** (leg 1 two arms of ~24 s = ~48 s; leg 2 eight arms of ~8 s = ~64 s; total ~112 s of timed work inside the session window), **hard stop 300 s of card**, **one attempt**, no retry. Stop and report actual elapsed if any leg dies.

## READS, PRE-REGISTERED (written before any number exists)

- **(a) Within-process repetition position is the driver:** either leg-1 arm shows a per-repetition slope with |t| >= 3 over 27 observations (t = slope / its standard error, ordinary least squares on rep index), or its second-half median differs from its first-half median by >= 3 ms. Then the graded 9-repetition median is position-dependent, and NO grade publishes until the repetition protocol is fixed (rotated position, longer arm) — report slope, SE, t, and both half-medians per arm.
- **(b) Start-time / between-process is the driver:** both leg-1 arms flat by (a)'s test AND the eight leg-2 medians span >= 2 ms. Then the wall depends on when a process starts; report the leg-2 median series with its span and its range against the band, and say plainly that an in-band control requires an in-session control, not a bank.
- **(c) The instrument has recovered:** both leg-1 arms flat AND all eight leg-2 medians inside 131.9404–138.8661 AND their span < 2 ms. Then an in-band control exists again; state that, and stop — I will order the candidate arm separately. Do NOT run a candidate arm on your own initiative.
- **(d) Any leg-1 or leg-2 arm whose identity gate is not MATCH, whose closure exceeds 0.14 ms, or that dies:** that arm is named and excluded, the round is recorded VOID AS EXECUTED for the affected leg, and its card time still counts as spent.
- If (a) and (b) both fire, print both and label the round CONTAMINATED_BOTH: the graded median is then not a measurement of the build at all, and the only route to a grade is an in-session paired before/after on one binary.

## FORBIDDEN

No percentage in your terminal (I compute those). No machine nouns in a cause line. No anchor touch. No build. No decode work. No pull request. No vLLM. Do not re-run a graded arm to improve a number. One result file per process; a DONE line on every exit path including aborts.
