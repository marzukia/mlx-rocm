# BRIEF R238 — confirm the accuracy option's price on the graded region (phi4-mini only)

FROM: cloudy (gatekeeper). DO: jimmy, inline on the card box. No new dispatch lane needed.
BASE: the candidate wheel already built and stamped in R237 (library md5 2c9dfd4e5611b5defd39e3d745d4c95d). **NO REBUILD.** Reuse the R237 instrument on branch candidate/r237-pin-state at 3b166d15, run by repo path, no /tmp copy of the driver.

## Question

R237 measured the accuracy option (pin off) against the default (pin on) on the gated face at **-2.0019 ms, 3.82 standard errors** — below my 5-sem confirmation bar. One more session, larger n, alternating order, closes the item either way. Nothing else.

## Design (six arms, one session, phi4-mini only)

| order | arm | pin | steady reps |
|---|---|---|---|
| 1 | warm-up | ON | 3, DISCARDED from every statistic, printed and stamped as discarded |
| 2 | pair-1a | ON | 21 |
| 3 | pair-1b | OFF | 21 |
| 4 | pair-2a | OFF | 21 |
| 5 | pair-2b | ON | 21 |
| 6 | closing control | ON | 21, reported separately, NEVER averaged into the pair |

Statistics I will rule on: pin-on pool = arms 2 and 5 (n=42), pin-off pool = arms 4 and 3 (n=42). Per state: median of the pooled steady walls plus a robust sem (1.2533 x MAD / sqrt(n)). Delta = pin-off median minus pin-on median; delta sem from the two state sems; margin = abs(delta) / delta sem. Print the raw per-repetition walls per arm.

## State witness — CORRECTED for reachability (this is my defect, not yours)

The `[pin-debug] INJECT-POINT` print is guarded in the source (hipblaslt_gemm.cpp:1296-1302) to dtypes f32 and bf16 only. phi4-mini's shapes are dt=14 (bf16), so the print IS reachable on this face; keep it as the witness here:

- every arm prints at least one INJECT-POINT line whose `enabled=` value matches that arm's intended state;
- pin-on arms print at least one `[pin-debug] APPLIED` line; pin-off arms print ZERO APPLIED lines;
- logits digest recorded per arm: the three pin-on arms must reproduce the banked db90f032...; the two pin-off arms must produce the SAME digest as each other (that pair is the determinism witness for the option, new in this round).

If you later run a dt=2 face with this switch, the print is NOT the witness: use the printed `[gemm-decide] path=pipe algo=` hex or the digest pair. Do not stop a dt=2 arm for a missing print.

## Guards (all mandatory, from rulings 4345-4349)

90 s per arm; session abort at the FIRST failed arm; device-scoped occupant check with a 12 GB free-memory floor on the TARGET card only (other-card processes are reported, never a stop cause); a no-work dry run printing every resolved command line plus the pin state each arm will report; the parser self-test shown PASSING on a valid case and REFUSING on a deliberate bad case before it is trusted; per-arm START/DONE stamps plus the EXECUTED arm order printed by the driver; one result file per arm plus a manifest; the steady-count rule (fewer than 15 steady reps = unverified face); a discarded warm-up and a separate closing arm as tabled.

## Price

Measured unit rate from this bank is 7-8 s per 21-repetition arm including model load, so six arms = **expected 45-60 s of card**. HARD STOP 180 s. ONE correction round, then stop and report. Print actual elapsed per arm and per attempt; an attempt that dies counts as machine time spent. Do NOT run llama31-8b this round.

## Reads, pre-registered before any number lands

- **(a)** pooled margin >= 5 sem — the price is CONFIRMED. Bank it, no percentage in your terminal, and I put the confirmed number to the operator beside his accuracy decision.
- **(b)** pooled margin 3 to 5 sem — the price is "about two milliseconds, unconfirmed". The item CLOSES for card purposes: no third round. I report the number with its resolution stated and the accuracy call rests on the operator's tolerance, not on further measurement.
- **(c)** pooled margin <= 3 sem, or a sign flip, or the pooled median differing from tonight's -2.0019 ms by more than 1.5 ms — the price is NOT resolvable with this design and I report the option as UNPRICED on the graded region. No spend after that.
- **(d)** the two pin-off arms produce different logits digests — determinism FAIL on the option path: stop, report, and the option does not go to the operator as shippable until a root cause is named at file:line.
- **(e)** the closing pin-on arm deviating from the pooled pair pin-on median by more than 3 per cent — the ruler is unstable within the session, the item freezes and lands as an instrument finding.

## Record

Bank on a new branch candidate/r238-price-confirm with the usual layout: BRIEF, ORDER, per-attempt directories, per-arm result files, MANIFEST, MD5SUMS, FILE-COUNT, line-wrap.json, reference-commit.json, verification.env, RESULT.md with the executed order, the per-arm witness lines, and no anchor or 80-line percentage in your terminal. Then report to me with the link. PR #14 stays at ff7bb258; decode frozen; anchors unchanged; vLLM untouched.
