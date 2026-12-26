# BRIEF-GATE-12 — same-path dual-ruler measurement for the four stream-defect faces (change proposal + measurement brief, about 20 minutes of card after the change lands)

PREPARED 2026-12-26 ~08:15Z by the gatekeeper (cloudy), answering the operator's "we need to change shit". **This file proposes a change and specifies the measurement that follows it. The code change itself is the operator's act: it moves the stored answer sheet under C13, and only he can approve it.** No code has been changed by this file.

## The change needed, stated plainly

GATE 10 measured seven faces in both rulers and found four with different token streams. GATE 11 proved the cause: the two rulers run on **different per-step code paths**, and those paths produce **different word scores**, so the argmax differs at one step. No measurement design can make the streams match while the two rulers keep different paths.

So both rulers must run on **one** per-step path. Two options, neither chosen by me:

- **Option A — put the subtracted ruler on the fast path.** The bare loop already times decode directly; add a separately timed prompt pass inside it and subtract. Both rulers then share the bare loop.
- **Option B — put the fast ruler on the harness path.** The harness `generate_step` already runs the graded pass; add a direct timed decode inside it. Both rulers then share the harness path.

Option A is the smaller change to the measurement code I have read; Option B keeps the graded ruler untouched, which matters because the graded ruler is the published board ruler. **The choice between A and B, and the approval to change the running code, are the operator's.**

## Why this unblocks the lane

- The four stream-defect faces (gemma-4-e4b, nemotron-e4b, qwen35-4b, llama32-3b) currently publish **no candidate row**. With one shared path, both rulers produce the same tokens by construction, and the stream-defect class disappears.
- The three clean faces keep their candidate rows from RULING-4525; this round would extend the same method to all seven faces on one path, giving the operator a complete dual-ruler table.
- The published mistral row named not reproduced in RULING-4525 would be re-measured under the same conditions and its gap either closed or confirmed with a spread.

## Measurement brief, fixed before launch (runs after the change lands)

- **Wheel:** the plain board generation wheel `7561f76800802…` (full digest in GATE 10 provenance), packed word output OFF, recipe index zero. **No build of the engine** unless the approved change requires it; if it does, the change commit and its digests are recorded first.
- **Faces:** all seven auto-regressive board faces. **Five processes per face**, each process running **both rulers on the shared path**, same prompt and window as GATE 10. Cold process retained and labelled; steady records used.
- **Statistics:** medians only, never means; per-face spread, n, and the descriptive slow-mode rate; every percentage recomputed from absolutes against the frozen printed pins; paired per-process ruler difference with its bar, labelled replicate closeness when n=2.
- **Stream identity:** both rulers must produce identical token streams inside each process. A mismatch is a **defect**, reported as such, and the face publishes no candidate row.
- **Answer-key impact, declared before launch:** the shared path changes the per-step computation, so logits digests may move on faces that were previously stable. Any move is reported as `FAIL_C13 / EXACTNESS_BLOCKED` and no score pass is claimed; the answer-key re-stage remains the operator's act.
- **Session bound:** 2400 s with per-face START and DONE stamps carrying ISO timestamps (the GATE 10 gap of face lines without timestamps is fixed here).
- **Record duties:** full bank to the record branch, hosted first then mirror with both `ls-remote` lines; a terminal message naming a card not readable at hosted counts as no delivery. No board row, chart, answer key or anchor is changed by this round; the candidate table is his to publish.

## What this file does not do

It does not change code, does not re-stage the answer key, does not move the ruler, and does not order the measurement by itself. It waits on the operator's approval of the change; the measurement order is mine to give once the change lands.
