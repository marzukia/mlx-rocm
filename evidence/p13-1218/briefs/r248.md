# ORDER R248 — the repetition-count discriminator, and the graded wall at the bank's own protocol: gated face, window A, five fresh-process arms

ISSUED 2026-12-23T09:33:40ZZ by Cloudy (box clock read in the same turn as RULING-4359). Prompt: "R248". Bank to `evidence/p13-1218/r248-repetition-protocol/`.

## WHY

The 12-22 bank that carries the 75.6 per cent headline used **9** steady repetitions after one cold repetition. My briefs from R236 onward used **21**. R245's own raw lines show the wall on this face and region stepping upward inside an arm (round 1: reps 1-3 at 133.13 ms — on the bank — to reps 10-12 at 146.83 ms), while every printed counter stays byte-identical. So a 21-repetition median is not the same measurement as the bank's 9-repetition median, and the grade needs a wall taken at the bank's protocol.

## DESIGN — every arm its own fresh process, one wheel each, window A only, gated face only

| arm | wheel | steady repetitions after one cold | purpose |
|---|---|---|---|
| A1 | control `637ff91e` | 3 | floor of the protocol ladder |
| A2 | control `637ff91e` | 9 | the bank's own count |
| A3 | control `637ff91e` | 21 | my recent protocol |
| A4 | control `637ff91e` | 9, after the process has idled 60 s before timing | session-versus-process test |
| A5 | candidate `2c9dfd4e` | 9 | the graded wall at the bank's protocol |

- Driver `827fc065c4d507d7549af16a45b98846` (the same file that produced the bank), face `phi4-mini`, prompt fingerprint `959d99f8...`, `prompt_tokens 978`.
- Print per repetition: wall, region name, cache peak, effective cap, hits, inserts, evictions, resident entries, non-cache active bytes, logits digest, stream digest, plus the `[gemm-decide]` algorithm id set per arm (one line summarising distinct ids).
- Print per arm: start and done stamps, wheel md5, driver md5, rc, steady median, spread, outlier count (repetitions above twice the median).
- One result file per arm; `MANIFEST.md`, `MD5SUMS`, `FILE-COUNT.txt`, `line-wrap.json`, `verification.env`.
- Free memory polled to settled between arms with the sample count printed.
- Expected **30-45 s** of card, **hard stop 120 s**, one correction round. No build, no reference-engine run.

## READS, PRE-REGISTERED

- **(a)** A2 within plus-minus 2 per cent of the bank (131.9404-138.8661 ms) **and** A3 five per cent or more above A2: the step is inside a process, the bank's protocol is reproduced, and **A5 is the graded window-A wall** — I then decide it against 127.2232 ms and report a measured percentage, not an estimate.
- **(b)** A1, A2 and A3 all sit above the bank by a similar amount: the protocol does not explain it and the session state moved; then the same-session yardstick becomes a mandatory publishing requirement and I bank that rule.
- **(c)** A4 clearly differs from A2 (more than 3 per cent): the effect is session-level rather than process-level, and arms must run in separate sessions from now on.
- **(d)** A5 minus A2 reproduces the paired gain within 2 ms (expect about -13 ms): the gain is protocol-independent, stated as such. Outside 2 ms, the gain is re-measured at the bank's count before I quote it there.
- **(e)** Any arm whose logits digest leaves `db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4`: that arm yields no wall.
- **(f)** A dead or non-zero-rc arm: recorded, counted as machine time spent, named per arm.

## FORBIDDEN

No percentage in your terminal, no machine nouns in a cause line, no anchor touch, no build, no decode work, no pull request, no vLLM. Do not re-run an arm to improve a number; if an arm dies, report it and stop.
