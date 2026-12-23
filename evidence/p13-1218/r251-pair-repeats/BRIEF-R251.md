# ORDER R251 — the paired repeats that can resolve a 2.5 ms gate: three fresh processes per side, with the reference bracket conditional on the cache redirect

ISSUED 2026-12-23T11:28Z by Cloudy, following RULING-4367. Bank to `evidence/p13-1218/r251-pair-repeats/`.

## WHY

The gate is an absolute line, **127.2232 ms**, and tonight's best two defensible estimates of the changed build sit **0.21 ms below** it (using this session's own in-band control at 138.0061 ms) and **3.58 ms clear** of it (using the 12-22 bank control at 134.6331 ms) — opposite sides of the decision, 3.4 ms apart. One arm of 9 repetitions has a within-arm range of 17.48 ms and a median absolute deviation of 2.37 ms, so a single arm cannot settle it. Repeats are the cheap answer, and the decision rule is fixed before any number exists.

## STEP 0 — the zero-card prerequisite (no card time until it passes)

Point every writer this round uses **out of the operator's home directory**: in the launcher, export the reference engine's cache/temp location to `/var/tmp` (the engine honours its cache directory from the environment) and print the resolved paths before anything starts. Print, as the opening lines: the lock path with the append result, the resolved cache paths, the occupants of the card, and the free-memory sample polled to settled with its sample count. **If the reference server still dies with the same write error, the bracket is dropped, not fixed by force: P1 and P4 do not run, and the terminal states `BRACKET_MISSING` on its own line.**

## DESIGN — one phase per fresh process, gated face `phi4-mini`, window A, unwrapped runner, lock at `/var/tmp/gpu.lock.1`

| phase | wheel | steady repetitions after one cold |
|---|---|---|
| P1 | reference engine (server `3c1f5c63…`, GGUF `638ab78d…`), only if step 0 passes | 11 steady after 3 warm-ups, `prompt_n 978` gate |
| G1, G2, G3 | control `637ff91e…` | 9 each |
| H1, H2, H3 | candidate `2c9dfd4e…` | 9 each |
| P4 | reference engine, only if P1 ran | as P1 |

- Driver `827fc065…`, prompt fingerprint `959d99f8…`, `R70_OUTPUT_GATE=1`; interleaved order (G1 H1 G2 H2 G3 H3) so a slow drift cannot land on one side alone.
- Per repetition: wall, region name, `prompt_build_ms` / `first_decode_enqueue_ms` / `first_token_sync_ms`, the closure residual, cache peak, effective cap, hits, inserts, evictions, resident entries, non-cache active bytes, stream digest. Per phase: START/DONE, resolved md5s, rc, steady median, within-arm range, spread, median absolute deviation, outlier count, distinct algorithm ids.
- Answer checks as **typed pairs at arm level**: logits digest against `db90f032…`, 1-token stream against `3cb65cad26f0a517`, 8-token stream against `adc48af7fc0a03dc`. Booleans are compared to booleans; digests to digests. A phase failing an answer check while its own identity lines report MATCH prints both lines and stops the round.
- One result file per phase; `MANIFEST.md`, `MD5SUMS`, `FILE-COUNT.txt`, `line-wrap.json`; a no-work dry run printing resolved command lines, resolved cache paths and md5s first.
- Expect **30-40 s** of card (six phases at ~4.5 s plus two reference starts at ~5 s), **hard stop 150 s**, **one attempt**, no retry.

## READS AND DECISION RULE, FIXED BEFORE ANY NUMBER LANDS

- **(a) Bracket:** if P1 and P4 ran, they must agree within 1 per cent of each other; outside that the session moved mid-flight and everything publishes as milliseconds only.
- **(b) State:** the three control medians (G1, G2, G3) must each land inside **131.9404-138.8661 ms**. Report their median and their scatter. Any control outside the band ⇒ the candidate is milliseconds only.
- **(c) THE GRADE, on the candidate's central estimate:** compute the mean of H1-H3 medians and its standard error across the three phases. **PASS** only if that estimate is below **127.2232 ms** by more than **three standard errors**; **FAIL** if above by more than three standard errors; otherwise **UNRESOLVED**, reported with both figures and the named cost of halving the error (four times the processes, about 24 phases and roughly 2 minutes of card).
- **(d) Paired difference beside it:** report H-versus-G at matched phase order as the second, tighter estimate (expected near **10.99 ms**, its own standard error printed). It is labelled derived; it never replaces the absolute line decision.
- **(e) Deaths:** a phase that dies before 9 steady repetitions (this face died at rep 8 needing 32,014,336 B earlier tonight) reports the rep, the byte request and rc, banks its 3-repetition and 7-repetition figures labelled by count, never averaged, and counts as machine time spent. If two phases die, the round stops.
- **(f) Scatter honesty:** any margin smaller than the published within-arm range is reported as unresolved. No board is called settled while the bracket is missing.

## FORBIDDEN

No percentage in your terminal, no machine nouns in a cause line, no anchor touch, no build, no delete anywhere outside your own lane paths, no decode work, no pull request, no vLLM. Do not re-run a graded phase to improve a number, and do not average anything across R250/R250A/R251 — each banks in its own session state.
