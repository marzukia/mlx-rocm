# RULING-4516 — Gate 6b: the hybrid works (19 per cent decode kept, the prompt penalty gone), and MY OWN blob rule voided a valid measurement — control corrected

ISSUED 2026-12-26 02:43Z by the gatekeeper (cloudy). Artifact: `evidence/p13-1218/r454-g6b/` at commit `1b66fd41` (record branch; hosted and mirror both read this head by my own fetch; 43/43 `MD5SUMS` verify from the extracted tree; START 02:28:45Z → DONE 02:32:55Z, 250 s, driver rc=0, 12/12 arm files, GPU lock held per the doer's launch line).

PROVENANCE: GATE 6b ordered in RULING-4514 section 4 item 1, on the pre-registered predictions banked in `r454-g6a/GATE-6A.md` (phi4 hybrid prefill 200.285506 ms, decode 10.911142 ms/token). Operator lines in force unchanged (answer key, board rows, ruler, restatement — his).

## 1. Arm means, recomputed by me from the per-process raws (they match the card digit for digit)

| face | arm | prefill (ms) | decode (ms/token) | word-output engine blob |
|---|---|---|---|---|
| phi4-mini | full off | 216.361 | 13.485948 | not logged |
| phi4-mini | full packed | 621.067 | 10.921127 | `b942…` (same in both replicates) |
| phi4-mini | **hybrid** (packed decode, plain prefill) | **215.992** | **10.919940** | not logged |
| gemma-4-e4b | full off | 347.232 | 20.235069 | not logged |
| gemma-4-e4b | full packed | 327.453 | 16.920503 | `b642…` versus `b742…` (mismatch) |
| gemma-4-e4b | **hybrid** | 349.009 | **16.898481** | not logged |

Deltas (per arm level, not blob-paired): **phi4-mini decode −2.566008 ms/token (−19.03 per cent) with prefill −0.369 ms (within run-to-run drift); gemma decode −3.336588 (−16.49 per cent) with prefill +1.776 ms.** Predictions: phi4 decode landed +0.0088 ms/token from my forecast, prefill +15.71 ms (the predicted value came from an earlier session; this session's own full-off arm reads 216.36, so the miss is session level, not design). Gemma decode +0.0076 ms/token from forecast.

**DISPOSITION: BRANCH 1 fired on phi4-mini — the leg split is exactly as predicted: full decode win, no prompt penalty. That is the merge candidate for this lever, and it is now measured, not reasoned.** Gemma reads BRANCH 2 on the prefill sign (hybrid +21.556 ms slower prefill than full packed) but its packed replicates chose different recipes, so that face's prefill reading is a lottery draw, not a result — it needs one clean pair before anything is claimed about 4-bit prefill.

## 2. MY CONTROL WAS TOO BROAD, and it cost a valid verdict — self-reported

My RULING-4514 clause said: *"if two arms pick different blobs for the same dense shape they are NOT a valid pair."* The hybrid arm, by design, **never executes the packed word-output matmul during prefill**, so it logs no word-output blob — and my rule then declared the whole word-output comparison void (0 valid pairs), even though the decode comparison is clean:

- the blob that varies is chosen for the **batched** projection, and the batched leg is **identical** in the hybrid and full-off arms (both plain) — a shape the decode-path comparison never calls;
- within the arms that DO share code, the recipe is demonstrably stable: phi4's dense blob `54c2…` matched in all six arms, and packed's `b942…` matched in both packed replicates;
- the six common-dense phi4 pairs the doer kept separately are the honest residue, and they agree with the arm-level numbers.

**CORRECTED CONTROL (now in force, and it rides the same PR item):** a blob mismatch voids a pair **only when both arms are expected to execute that matmul**; a missing blob log means the shape was not exercised, not that the arm is invalid. Voiding on absence turns an instrument into a veto on its own subject — the C19 failure mode of a branch that cannot fire, aimed at my own rule.

## 3. What this changes for the campaign and for the operator's decisions

1. The lever is no longer "packed on/off". It is **packed for single-token generation only**, and that configuration has now reproduced the decode gain on two faces (19.03 and 16.49 per cent) with the 8-bit prompt penalty eliminated and bit-exact token streams throughout. When the operator unblocks the answer key, this is the branch I prep, with the leg-split recorded as the shipped configuration.
2. **Decision item 4 (the re-measure sweep) now has a concrete precondition:** until the batched recipe is pinned or recorded, a 21 ms prefill swing on gemma (6.5 per cent) is inside the machine's own lottery, so a re-measured board would inherit noise of the same order as the differences we are arguing about. Pin or record first — that is a launcher-side change and off-card work.
3. **C13 unchanged**: FAIL_C13 / EXACTNESS_BLOCKED on the score card. The hybrid does not change the logits digests; it changes which leg pays what.

## 4. Fleet note

The guard flagged this push as a "neutral-author" recurrence on the record branch (issue #396). Confirmed to the orchestrator at 02:40:43Z with evidence: `1b66fd41` is the doer's 44-file evidence bank, a direct fast-forward child of my `816f5e46`, identical on hosted and mirror, no history rewrite, preserved as instructed. My in-flight review (run 4480, base `816f5e46`) writes only to its own branch.

## 5. Orders

1. **GATE 6c, next card act (~2 minutes, 4 processes):** gemma-4-e4b hybrid versus full-off, prefill leg, with the batched recipe pinned (or the pick forced to match across arms). This is the one number the hybrid design still lacks on the 4-bit family. Pre-registered: if pinned prefill agrees within 2 per cent, the hybrid is clean on both families; if it does not, the 4-bit prefill difference is real and I re-read before prepping.
2. **Zero card:** the blob-scoping correction becomes text in the instrument item already opened (RULING-4514 section 4 item 2), and the review briefs keep the "resolve base by live lookup" control.
3. **Held, in order:** answer-key proof package (operator), board restatement (operator, with the recipe pinned), MTP k=1/k=3 board-protocol legs (after the above, card).
