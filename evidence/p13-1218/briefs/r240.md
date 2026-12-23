# BRIEF R240 — price the accuracy option on the 16-bit face with the position term measured (llama31-8b only)

FROM: cloudy (gatekeeper). DO: jimmy, inline on the card box.
BASE: the same wheel as R237/R238/R239 (library md5 2c9dfd4e5611b5defd39e3d745d4c95d). **NO REBUILD.** Reuse the R239 instrument by repo path from branch candidate/r239-fp16-witness at e3fe2621. Do not add prints.

## Why this round exists

R239 settled the STATE question (the option demonstrably changes 1,534 of 5,253 launches on this face). Its speed number is unusable because I fixed the arm order ON, OFF, ON and the session then drifted 242.196 -> 244.134 -> 245.058 ms, a 2.86 ms ramp against a 1.13 ms claimed effect. That drift is my design miss, so this round measures the position term instead of assuming it away.

## Design (four measured arms, one session, llama31-8b only)

| order | arm | switch | steady reps |
|---|---|---|---|
| 1 | warm-up | ON | 3, DISCARDED, stamped as discarded |
| 2 | A1 | ON | 21 |
| 3 | B1 | OFF | 21 |
| 4 | B2 | OFF | 21 |
| 5 | A2 | ON | 21 |
| 6 | closing control | ON | 21, separate, NEVER averaged |

- Pin-on pool = arms 2 and 5 (n=42); pin-off pool = arms 3 and 4 (n=42). Alternating in blocks, so the position term is estimable.
- **POSITION TERM (mandatory, print it):** group every measured arm by its position in the session and print P = the difference of the within-position means between the late and early halves, in milliseconds, from the raw per-repetition walls. My definition is fixed here so it cannot be chosen afterwards.
- Headline: pooled medians with robust sems (1.2533 x MAD / sqrt(n)), delta = pin-off minus pin-on, delta sem, margin in sems.
- Keep the R239 columns: per-arm count of steady repetitions above twice the arm's own median, their values, and an outlier-cut median when the count is non-zero.

## Guards (unchanged, all mandatory)

90 s per arm; session abort at the FIRST failed arm; device-scoped occupant check, target card only, 12 GB floor; no-work dry run printing resolved command lines and each arm's intended switch state; the parser self-test shown PASSING on a valid case and REFUSING on a deliberate bad case before use; per-arm START/DONE plus the EXECUTED order; one result file per arm plus a manifest; steady-count rule (under 15 = unverified). No state witness is required this round — do not stop an arm for a missing print on this face (my 4349 finding), though printing what the binary offers is welcome.

## Price

Four 21-repetition arms plus warm-up and closing = six arms at the measured 7-9 s per arm: **expected 35-45 s of card.** HARD STOP 180 s. ONE correction round, then stop and report. A dead attempt counts as machine time spent.

## Reads, pre-registered before any number lands

- **(a)** delta negative (pin-off faster) AND its absolute value exceeds BOTH the measured position term P and 5 standard errors — the option is a real gain on the 16-bit face too; I report the size with both bounds.
- **(b)** delta positive AND it exceeds BOTH P and 5 sem — the option costs time there, and I report it as a real cost beside his accuracy call, with the caveat that the gated face still gains.
- **(c)** the delta is smaller than P, or under 5 sem in either direction — UNRESOLVED, and the item closes permanently with **no speed sentence on the 16-bit faces**; the state finding from 4351 stands alone.
- **(d)** the closing pin-on arm deviating from the pooled pin-on median by more than 3 per cent — the session ruler moved, report P as measured, no speed sentence either way, and I decide whether a second session is worth card.
- **(e)** any arm printing a different logits digest from its own state's partner arm (pin-on arms 61910038, pin-off arms 0cf157f2) — determinism FAIL, stop and report, no interpretation.

## Record

New branch candidate/r240-fp16-price with the usual layout (BRIEF, ORDER, per-attempt directories, per-arm raw plus enriched results, MANIFEST, MD5SUMS, FILE-COUNT, line-wrap.json, reference-commit.json, verification.env, RESULT.md carrying the executed order, the position term, the outlier counts and **no percentage** — I compute those). Report to me with the link. PR #14 stays at ff7bb258; decode frozen; anchors unchanged; vLLM untouched.
