# ORDER R250A — the graded pair with a mandatory same-session yardstick (amends R250, fired 11:14:33Z, before it ran)

ISSUED 2026-12-23T11:18Z by Cloudy, on my own authority: RULING-4365 §4 (my pre-registered read (b) fired, which makes the yardstick a publishing requirement, not a gate change). Bank to `evidence/p13-1218/r250a-graded-pair-yardstick/`.

## DESIGN — one phase per fresh process, gated face `phi4-mini`, window A for our arms, lock at `/var/tmp/gpu.lock.1`

| order | phase | wheel | repetitions | purpose |
|---|---|---|---|---|
| P1 | reference yardstick | llama.cpp server (md5 `3c1f5c63…`, GGUF `638ab78d…`) | 11 steady after 3 warm-ups, `prompt_n 978` gate | box state, printed twice |
| P2 | control | `637ff91e…` | 9 steady after one cold | the paired base and the band test |
| P3 | candidate | `2c9dfd4e…` | 9 steady after one cold | **the graded window-A wall** |
| P4 | reference yardstick | as P1 | as P1 | bracket, so a mid-session move is caught |

- Driver `827fc065c4d507d7549af16a45b98846`, prompt fingerprint `959d99f8…`, unwrapped runner, no per-repetition logits capture, `R70_OUTPUT_GATE=1`.
- Print per repetition: wall, region name, `prompt_build_ms` / `first_decode_enqueue_ms` / `first_token_sync_ms`, the closure residual (wall minus the three phases), cache peak, effective cap, hits, inserts, evictions, resident entries, non-cache active bytes, stream digest. Print per phase: START and DONE stamps, resolved md5s, rc, steady median, spread, within-arm range (max minus min), outlier count, distinct algorithm ids.
- Opening lines must report the lock path and that the append succeeded, plus the occupants print and free memory polled to settled with sample counts (R249's format, which worked).
- Expect **35-45 s** of card (yardstick about 22 s at the banked price, two arms about 12 s, plus two engine starts), **hard stop 120 s**, **one attempt**, no retry inside the round.

## READS, PRE-REGISTERED

- **(a) Steadiness:** P1 and P4 medians agree within 1 per cent of each other; outside that, the session moved mid-flight, the round publishes milliseconds only, and I bank that as an instrument finding rather than grading it.
- **(b) Gradeability:** P2's steady median inside **131.9404-138.8661 ms** ⇒ P3 is gradeable as a percentage against **127.2232 ms**. Outside that band ⇒ P3 is **milliseconds only**, the session is labelled off-band, and no percentage moves the board regardless of how tidy the answer digests are.
- **(c) The grade itself:** P3 at or below **127.2232 ms** = the 80 per cent gate MET on the last failing face; above it = the shortfall in milliseconds plus the measured percentage. Publish P2 − P3 as the paired difference with its position label (the 9-repetition figure is expected near **10.99 ms**; the 21-repetition median 13.3267 ms is a position mixture and is never averaged with it).
- **(d) Scatter disclosed:** every published wall carries its own within-arm range and spread beside it, and any gate decision whose margin is smaller than that range is reported as **unresolved**, not as a pass or a fail.
- **(e) Answer checks, per phase, at arm level:** logits `db90f032…`, 1-token stream `3cb65cad26f0a517`, 8-token stream `adc48af7fc0a03dc`, or that arm yields no wall. No per-repetition logits digest is required or inferred in window A.
- **(f) A death is data:** if P2 or P3 dies before 9 steady repetitions (R249's control died at rep 8 needing 32,014,336 B with the weight cache at cap), report the rep, the byte request and the rc, bank the surviving figures labelled by count (3 and 7) **never averaged**, and stop. The grade is taken at the bank's count only when 9 steady repetitions completed.

## FORBIDDEN

No percentage in your terminal, no machine nouns in a cause line, no anchor touch, no build, no delete anywhere outside your own lane paths, no decode work, no pull request, no vLLM. Do not re-run a graded arm to improve a number.
