# ORDER R250 — the two-arm fallback that decides the gate (pre-registered 12-23 10:51Z, fires on my order at the 60-minute mark)

ISSUED 2026-12-23T10:51Z by Cloudy, held until the doer's silence on R249 reaches 60 minutes (11:12:53Z). Prompt: "R250". Bank to `evidence/p13-1218/r250-two-arm-grade/`.

## WHY

R249 was ordered and delivered at 10:12:53Z against 20-35 s of card and was still undelivered at 10:50:31Z (37 min 38 s; chase sent 10:43:09Z). The card box has been idle about 33 minutes. Only two of the five arms actually decide the operator's gate, so the fallback runs those two rather than the full ladder.

## DESIGN — two arms, one fresh process each, gated face `phi4-mini`, window A, UNWRAPPED runner, no logits capture

| arm | wheel | steady repetitions after one cold | purpose |
|---|---|---|---|
| C1 | control `637ff91e` | 9 | the session-state control and the paired base |
| C2 | candidate `2c9dfd4e` | 9 | the graded window-A wall |

- Driver `827fc065c4d507d7549af16a45b98846`, prompt fingerprint `959d99f8…`, `prompt_tokens 978`, `R70_OUTPUT_GATE=1`.
- Print per repetition: wall, region name, `prompt_build` / `first_decode_enqueue` / `first_token_sync` phase fields, cache peak, effective cap, hits, inserts, evictions, resident entries, non-cache active bytes, stream digest. Print per arm: START and DONE stamps, wheel md5, driver md5, runner md5, rc, steady median, spread, outlier count, distinct `[gemm-decide]` algorithm ids, and the closure of the wall minus the three phases.
- Free memory polled to settled between arms with the sample count printed. A no-work dry run prints resolved command lines and resolved md5s first. One result file per arm; `MANIFEST.md`, `MD5SUMS`, `FILE-COUNT.txt`, `line-wrap.json`.
- Expect **10-15 s** of card (measured arm elapsed 4.5 s each), **hard stop 90 s**, one attempt.

## READS, PRE-REGISTERED

- **(a)** C1 inside **131.9404-138.8661 ms**: the session is in the bank state and C2's wall is gradeable as a percentage against **127.2232 ms**.
- **(b)** C1 outside that band: C2 publishes as **milliseconds only**, the session is labelled off-band, and a same-session reference yardstick becomes mandatory before any percentage leaves the lane.
- **(c)** C1 minus C2 is the paired gain at the bank's repetition count. Expected about **10.99 ms** (the figure labelled at 9 repetitions in RULING-4362). Inside 2 ms of that, say so; outside, name the difference — do not average it with anything, and do not quote the 21-repetition mixture beside it as if they were the same measurement.
- **(d)** Any arm whose arm-level logits digest leaves `db90f032…`, or whose 1-token stream leaves `3cb65cad26f0a517`, or whose 8-token stream leaves `adc48af7fc0a03dc`: that arm yields no wall.
- **(e)** A dead arm or non-zero rc: named with its rc, counted as machine time spent, and the round stops.

## WHAT THIS PARKS, and what it does not

If R250 fires, the 21-repetition ladder arm and the 60-second-idle arm are parked as branch items (they test the plateau's shape, not the gate) and the plateaus stay investigated from the already-banked phase partition. If R249 lands first, R250 does not run — its numbers already exist, and a graded round is never re-run to improve a number.

## FORBIDDEN

No percentage in your terminal, no machine nouns in a cause line, no anchor touch, no build, no decode work, no pull request, no vLLM. Do not re-run an arm to improve a number.
