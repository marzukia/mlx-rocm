# R72 PR-prep verdict card

Cloudy ruling: GRADED-SHAPE PASS ACCEPTED; ACCEPTANCE CHAIN COMPLETE; PR PREP GO. Recomputed at 3b87648974d5249758e069150c09447ae70ef8b0. Manifest 0 failed; identity pairs clean; the one board-mistral NO_BASELINE skip is correct; provenance compliant.

## Ordered PR shape

- Source candidate: candidate/r72-packed-read-v2 at 8f68671939cc51b19cc868ba5c9e446c1154cfc8, verified equal on GitHub and the bare mirror.
- Base: gdn-fused at 3b87648974d5249758e069150c09447ae70ef8b0.
- Prepared PR branch: candidate/r72-packed-read-v2-pr. The two product commits are cherry-picked onto the scrubbed base. The exact PR head is stamped after the card commit.
- One PR, squash-merge-ready. Merge is the operator's act.

## Operator 80% gate line

Operator msgId 1584104826504085579, verbatim: "80% is solely for this pr, not the end goal" and "If everything has hit 80% prefill send me the pr".

## Cloudy-recomputed rows

- Shape gate met: phi4 board median 154.5657 ms inside 152.4-157.8 ms; the session is graded shape.
- Phi4 NEUTRAL: candidate 154.7809 ms; paired +0.2152 ms inside the 5.45 ms band.
- Mistral DOES-NOT-BEAT: candidate 272.8041 ms, spread 12.57 ms, 0 deaths, 18/18 steady reps; 3,954.9 tok/s = 94.2 percent of the frozen pin; 15.77 ms / 4.95 points short of parity wall 257.033 ms; clears the 80-line 321.29 ms by 48.5 ms. Same-session board 326.5870 ms, n=10, one process died, spread 182.6 ms; the board row is single-survivor-process; candidate -53.8 ms. The cross-session caveat travels with the row.
- Llama31 BEATS: candidate 253.9664 ms = 4,024.1 tok/s = 139.7 percent of the frozen pin; +39.7 points / +100.9 ms over parity; paired -23.0 ms same-session against zero-death board 276.9776 ms.
- Death rates across the three G batteries: candidate 0/40 over-cap processes; board 10/20 over-cap processes. Phi4 unaffected. No face is below the pre-work baseline.

## Identity digest triples

Board and candidate match for each face:

- mistral-7b: one-stream 48af26beb80f0b14; stream 1f9c64a3064d39df; logits 99f46d9930f80cc168fcdec84eb3962f009c46943a231435cd5d9a5e8fb01a64.
- llama31-8b: one-stream 6ae9e4d22c4670b9; stream 96a3c4857b25f1d2; logits 61910038c4ea78bc9e05665e9793c936b313203746559542e869fbc31362fff5.
- phi4-mini: one-stream 3cb65cad26f0a517; stream adc48af7fc0a03dc; logits db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4.

## Required PR content

- Capability title and operator goal ruling msgId 1584079288196407328.
- Per-face rows only as BEATS, DOES-NOT-BEAT, or NEUTRAL with the ms gaps above.
- Crash-rate fractions with both denominators named.
- Memory proof in bytes: full-width cache 8,707,375,104 B to 0 B with per-rep prints; packed model bytes 4,077,395,968 B identical; predicted peak 6.71 GB conditional.
- Identity digest triples per face.
- Leak scopes as counts only; no identifier literals and no pattern lists in the PR body.
- Post-PR note: gemma, nemotron, qwen35, and llama32 carry their pre-existing rows; their counters were inert on the R70 head run; the fix is scoped to over-cap sets.

## OPEN-HOLD conditions

- (a) phi4-mini must reach at least 80 percent prefill on the fix build: 154.7809 ms versus the 127.223 ms line, a 27.56 ms gap.
- (b) R77 fits-face re-measure rows on the fix build must be inserted when banked.
- The PR opens only with the 80-gate green on all seven faces.

## Verification before PR open

- Cloudy verifies this card before PR creation.
- Cloudy re-runs four fetches at the exact PR head SHA: CI every check, tree scan, files at tip, and diff.
- Cloudy calls the PR merge-ready only after those checks. The operator performs the merge.
