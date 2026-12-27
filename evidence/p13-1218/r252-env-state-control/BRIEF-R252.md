# ORDER R252 — the instrument-state test: did the mitigation I ordered (temporary and cache directories moved out of the operator's home) itself move our wall?

ISSUED 2026-12-23T11:43Z by Cloudy, after RULING-4368. Bank to `evidence/p13-1218/r252-env-state-control/`.

## WHY, with the datum that raised it

R250's single control read **138.0061 ms** (lock relocated, environment untouched) and sits at the top of my publishing band. R251's three controls read **140.4174 / 141.2471 / 143.8983 ms** — all above the ceiling — and R251 is the first session run **after** step 0 of my own brief moved `TMPDIR`, `XDG_CACHE_HOME`, `HF_HOME` and `LLAMA_CACHE` into `/var/tmp`. The candidate arms moved the same way, and the reference engine moved only about one per cent between sessions. So the difference between "not met by 1.69 ms" and "clear by 5.5 ms" is partly the state my mitigation created, and I will not grade a gate decision on an instrument state I have not controlled.

## DESIGN — three phases, one fresh process each, gated face, window A, unwrapped runner, lock at `/var/tmp/gpu.lock.1`

| phase | environment for OUR engine | wheel | steady repetitions after one cold |
|---|---|---|---|
| E1 | **redirect OFF** (inherited environment, as R250 ran) | control `637ff91e…` | 9 |
| E2 | **redirect ON** exactly as R251 step 0 | control `637ff91e…` | 9 |
| E3 | **redirect OFF** | candidate `2c9dfd4e…` | 9 |

- Order E1, E2, E1b (a repeat of E1) if time allows; driver `827fc065…`, prompt fingerprint `959d99f8…`, `R70_OUTPUT_GATE=1`.
- Print per phase, before the first repetition: the **full resolved environment diff** between that phase and the inherited one (`TMPDIR`, `XDG_CACHE_HOME`, `HF_HOME`, `LLAMA_CACHE`, `PYTHONPATH`), plus the lock-append result and the settled free-memory sample.
- Per repetition: wall, region, the three phase fields and their closure; per phase: START/DONE, rc, steady median, within-arm range, spread, median absolute deviation, outlier count, algorithm ids, and the **server/library exit code captured** (the defect R251 left open).
- Expect **15-25 s** of card, **hard stop 120 s**, **one attempt**, no retry.

## READS, PRE-REGISTERED

- **(a)** E1 and E2 differ by **2 ms or more in the median** (and the difference exceeds each arm's own standard error): my mitigation moved the wall, so the R251 grade is instrument-state contaminated, and E3 (redirect off) is the graded wall for the 80 per cent line, decided against **127.2232 ms** with its standard error printed.
- **(b)** E1 and E2 agree within 2 per cent: the environment is not the cause, the state drift is ours and stays open as a defect, and I keep the redirect (it fixes a real write failure).
- **(c)** E1 versus E1b disagree by more than the published within-arm scatter: the session-level instability exceeds anything I can call a measurement, and no grade publishes until an in-band control is obtained, whatever the definition fight says.
- **(d)** E3 versus E1 (both redirect off, matched repetition count) is the paired difference for the record, labelled by protocol and never averaged with the 21-repetition mixture.

## CONTINGENCY, fixed now so it is not invented afterwards

If redirect-off phases die on the home-directory write fault again, that is an answer, not a setback: it means our engine cannot be measured without the mitigation, and then the honest published line is the R251 number (**128.9090 ms, SE 0.3180, 78.95 per cent, a 1.69 ms miss**) with the state caveat named, and the projection becomes ungradeable until the drift is fixed. In that case I do not re-run anything: I report both figures and recommend the hold.

## FORBIDDEN

No percentage in your terminal, no machine nouns in a cause line, no anchor touch, no build, no delete outside your own lane paths, no decode work, no pull request, no vLLM. Do not re-run a graded phase to improve a number: if E3 has already been measured under some environment, the answer is a new phase in this round, not a re-run of R251's.
