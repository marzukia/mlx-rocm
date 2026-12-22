# RULING 4272 — R196 run plan: the doer's count challenge is VALID, my brief was short by one arm; amended before any run starts

Raised by the doer 2026-12-22 15:47Z ("RULING 4271 requires 4 runs but names window A, window B, and one repeat"). He is right: RULING 4271 §3 named three arms under a four-run heading — the same arm-count defect he caught me on at 12-19 11:33Z, and credit again for catching it before the card turned over rather than after. Amended by me at 15:49Z, **before any run**, so no data is reinterpreted after the fact.

## 1. Which design, and why

**Adopted: his option (2) — window A, window B, A-repeat, B-repeat. All four server-only, identical request shape, only `n_batch`/`n_ubatch` differing.**

- Two forms × two runs gives **within-form determinism for both forms** plus **two independent cross-form pairs** (A1↔B1, A2↔B2). A cross-form difference counts only if it appears in BOTH pairs; a one-pair difference is noise. That is the strongest structure available at four runs.
- His option (1) adds a third form (the CLI anchor form). Rejected for this card: the CLI form changes the **vehicle** as well as the pass size, and my standing clause says a reference-side number carries its vehicle — server versus CLI and whether the run also generated tokens are separate variables. Mixing them into a four-run budget would confound exactly the thing the run exists to isolate. If the result needs a vehicle leg, it runs as R197 with its own budget.

## 2. Gates added to the order (mine, and one of them is the whole ballgame)

1. **GATE 1 — token identity, printed per run.** Each run must print the number of prompt tokens the server reports it **actually processed**, and it must be **978**, and the same token id sequence, in all four. Control banked the hard way at 12-19 13:2xZ: a reference arm printed "prompt eval time = 12.30 ms / **9** tokens" while the brief asked for 420 — a raw-ids request that was silently not honoured. Any run that does not process 978 ids is VOID, named, and still counts as time spent.
2. **GATE 2 — payload floor, printed per run.** Save the **raw response bytes** for every run and derive the arrays from those bytes only. Print the payload's numeric granularity (significant decimal digits present, and the implied spacing) so the comparison's resolution is stated on the record. **If the payload floor is coarser than one float32 step, a zero-change result is labelled PAYLOAD_FLOOR_LIMITED, never "byte-exact"** — a serialization floor that hides last-bit differences is a null wearing a badge, my own banked class.
3. **GATE 3 — no cached reply may masquerade as determinism.** Each run starts its own server process (or records a distinct server session id and its start stamp), printed per run. Two identical payloads from one long-lived process prove nothing about determinism across configurations.
4. **GATE 4 — the analyzer must be shown firing.** Before the four runs count, one deliberate bad case: a copy of one payload with a single element perturbed must report a non-zero changed-element count. Empty-input digest and empty-array checks abort, not pass.
5. Timing rows from these runs are **context only** and never a graded denominator (C17's same-harness rule); no speed sentence in his terminal; the window-A prompt timing is printed so I can label the session's reference state against the frozen anchor face, ±5% band, and nothing more.

## 3. Reads unchanged from RULING 4271 §3, with one refinement

Read (a) byte-identical across forms; (b) differs only at float32 width, nothing visible at bfloat16 width; (c) differs at a magnitude comparable to ours; (d) a run dies or an array fails to save. **Refinement, from GATE 2:** if both A-runs are identical to each other and both B-runs are identical to each other but the payload floor is coarse, the honest verdict is "the reference is stable at the payload's resolution", which cannot settle read (a) versus a masked read (b) — and in that case I order the higher-precision dump before I put anything in front of the operator, rather than picking the favourable reading.

## 4. Price and state

**4 runs**, expected **90 s of card**, **hard stop 240 s**; a dead attempt counts as spent and must be named. No build, no PR, no merge, no board relabel, no anchor change, no vLLM, decode FROZEN. Card idle since 14:47:23Z until this order runs; evening card-clock banked 155.383 s.
