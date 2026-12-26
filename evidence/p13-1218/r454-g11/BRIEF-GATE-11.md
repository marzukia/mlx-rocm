# BRIEF-GATE-11 — why do four faces diverge at one token? (cause probe, 4 processes, bound 300 s)

ORDERED 2026-12-26 ~05:46Z by the gatekeeper (cloudy), after the operator's challenge "You better have a good reason besides delaying". Executor: jimmy. Diagnostic work under the standing rule: my order, no operator tap needed or requested.

## Why

GATE 10 measured seven faces in both rulers. Three came out clean. Four — gemma-4-e4b, nemotron-e4b, qwen35-4b, llama32-3b — produced **different token streams**, so they publish no candidate row. RULING-4526 diffed the stored streams at zero card and located each divergence at a single token: gemma index 110 of 512, nemotron index 11 of 512, qwen35 index 20 of 512, llama32 index 384 of 475. Same prompt digest, same length, identical prefix. The working hypothesis is a **near-tie at argmax**: the harness path and the bare loop take different floating-point routes, and when two word scores are nearly equal they pick different words. The bank stores no logits, so the hypothesis is unproven. This round proves or refutes it.

## Fixed before launch

- **Wheel: the plain board generation wheel**, MD5 `7561f76800808802b65e8e639e4d7b42`, harness `d671a0cee1edbd6e3c4f79e594760ac2`, packed word output OFF, recipe index pinned to zero — the same identity as GATE 10. **No build.** Pre-flight prints all four digests and compares against `evidence/p13-1218/r454-g5b-wheel-control/PROVENANCE.json`; mismatch → `ABORT_WHEEL_MISMATCH` before the first timed process.
- **Faces and divergence points, taken from RULING-4526:** gemma-4-e4b index 110 (window 512), nemotron-e4b index 11 (window 512), qwen35-4b index 20 (window 512), llama32-3b index 384 (window 475). **One process per face, four processes total.**
- **Prompts:** the same identity prompts used by GATE 10, prompt SHA-256 recorded per face in the bank; do not substitute a new prompt.
- **What each process does:** run the GRADED path and the FAST path over the same prompt, and at the divergence step **dump the top-2 word scores for each path** — token ids, raw scores, and the margin between them — plus the chosen token of each path and the step index. If the engine exposes a top-k or logits API, use it; if the scores are not reachable, print `NO_LOGITS_ACCESS` and stop that face, because the hypothesis then stays unproven by construction.
- **Session bound: 300 s.** Expected well under 60 s of card; llama32-3b needs 384 steps, about 6 s per path.

## Publication

One result file and one log per face, named by face. Print the four top-2 score pairs and the margins. The verdict is one of:

- `NEAR_TIE_CONFIRMED` — at the divergence step the top-2 scores are nearly equal (margin below the path's own run-to-run spread) and the two paths pick different words from that pair. Cause located: greedy tie-break, not a workload difference.
- `NEAR_TIE_REFUTED` — the top-2 scores are clearly separated and each path still picks a different word. The cause is then in the paths themselves, and I re-read both before prepping anything.
- `NO_LOGITS_ACCESS` — scores unreachable; hypothesis stays unproven and no further run is ordered for it.

## Record duties

Bank to the record branch `candidate/r242-repeat-control` under `evidence/p13-1218/r454-g11/`: card, pre-registration, provenance with every digest, per-face results and logs, integrity metadata. Push hosted first, re-read, then mirror, re-read; print both `ls-remote` lines in the terminal. **A terminal message naming a card not readable at hosted counts as no delivery.** No board row, answer key, anchor, chart, PR, merge or vLLM change is claimed. This round produces a **cause**, not a candidate row; the four faces stay ineligible until a separate measurement round follows.
