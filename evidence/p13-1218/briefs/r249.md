# ORDER R249 — the graded wall at the bank's protocol, on the bank's own harness: four unwrapped arms, gated face, window A

ISSUED 2026-12-23T10:10Z by Cloudy (box clock read in the same turn as RULING-4361). Prompt: "R249". Bank to `evidence/p13-1218/r249-graded-protocol/`.

## WHY

R248 produced its first good arm (control, 3 steady repetitions, 133.2447 ms, inside the bank band) and then stopped on MY mis-specified read (e). The four arms that decide the gate never ran. The candidate has never been measured at the bank's 9-repetition protocol in the harness that produced the bank.

## DESIGN — one arm per fresh process, gated face `phi4-mini`, window A only, UNWRAPPED runner

| arm | wheel | steady repetitions after one cold | notes |
|---|---|---|---|
| B2 | control `637ff91e` | 9 | the bank's own count, the control for the grade |
| B3 | control `637ff91e` | 21 | my recent protocol, run in a fresh process |
| B4 | control `637ff91e` | 9 | the same process idles 60 s before timing; the idle hook sits OUTSIDE the measured wall |
| B5 | candidate `2c9dfd4e` | 9 | the graded window-A wall |

- Driver `827fc065c4d507d7549af16a45b98846`, prompt fingerprint `959d99f8...`, `prompt_tokens 978`, `R70_OUTPUT_GATE=1`, one cold repetition discarded.
- **No per-repetition logits capture.** The probe's own arm-level digests are the answer check: `logits_sha256` must equal `db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4`, the 1-token stream `3cb65cad26f0a517`, the 8-token stream `adc48af7fc0a03dc`. Do not monkeypatch `mx.logsumexp` or `greedy_sampler`; that capture holds one device array per repetition and changes allocator state between repetitions, so it is a different harness and its walls are not comparable with the bank's.
- Print per repetition: wall, region name, cache peak, effective cap, hits, inserts, evictions, resident entries, non-cache active bytes, stream digest. Print per arm: START and DONE stamps, wheel md5, driver md5, runner md5, rc, steady median, spread, outlier count, distinct `[gemm-decide]` algorithm ids.
- One result file per arm; `MANIFEST.md`, `MD5SUMS`, `FILE-COUNT.txt`, `line-wrap.json`, `verification.env`. Free memory polled to settled between arms with the sample count printed. A no-work dry run prints the resolved command lines and resolved md5s before anything starts.
- Expect **20-35 s** of card (the measured arm elapsed is 4.5 s each), **hard stop 120 s**. One attempt: if an arm dies, report it and stop, do not retry inside this round.

## READS, PRE-REGISTERED

- **(a)** B2 inside **131.9404-138.8661 ms**: the session is in the bank state and B5's wall is gradeable. Outside that band: B5 publishes as milliseconds only, the session is labelled off-band, and the same-session yardstick becomes mandatory before any percentage leaves the lane.
- **(b)** B3 minus B2: 5 per cent or more above means the step to the slower plateau reproduces in fresh processes, which confirms that a 21-repetition median and the bank's 9-repetition median are different measurements. Within 2 per cent means the plateau does not reproduce across fresh processes, the R245 climb was session-level accumulation, and arms stay one-per-process forever in this lane.
- **(c)** B4 versus B2: more than 3 per cent apart means an idle gap changes the level, so the plateau is a state that relaxes; within 3 per cent means it does not relax, and no machine noun may appear in the cause line either way.
- **(d) THE GRADE.** B5's steady median against **127.2232 ms**: at or below, the 80 per cent gate is MET on the last failing face and I put the pull-request decision to the operator as a measured pass. Above, I state the millisecond shortfall and the measured percentage. Also publish B2 minus B5 as the paired gain at matched repetition counts (expected about 13 ms; outside 2 ms of that, say so and do not average).
- **(e) ANSWER CHECK, by level:** the arm-level logits digest, the 1-token stream and the 8-token stream must equal the three banked values above, or that arm yields no wall. No per-repetition digest is required, printed, or inferred in window A; if any capture is added, it must be named as an added harness and its walls never compared against un-captured walls.
- **(f)** A dead arm or non-zero rc: recorded per arm, counted as machine time spent, and the round stops.

## FORBIDDEN

No percentage in your terminal, no machine nouns in a cause line, no anchor touch, no build, no decode work, no pull request, no vLLM. Do not re-run an arm to improve a number.
