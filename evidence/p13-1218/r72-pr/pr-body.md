## Capability

R72 packed-read scratch staging for over-cap dequant sets.

## Goal

Operator goal ruling msgId 1584079288196407328: goal = beat the reference; above 100 percent is the bar. Percentage versus the reference remains printed context.

## Operator 80% gate line

Operator msgId 1584104826504085579, verbatim: "80% is solely for this pr, not the end goal" and "If everything has hit 80% prefill send me the pr".

## OPEN-HOLD conditions

- (a) phi4-mini must reach at least 80 percent prefill on the fix build: 154.7809 ms versus the 127.223 ms line, a 27.56 ms gap.
- (b) R77 fits-face re-measure rows on the fix build must be inserted when banked.
- The PR opens only with the 80-gate green on all seven faces.

## Gate rows

- mistral-7b: DOES-NOT-BEAT - candidate 272.8041 ms = 3,954.9 tok/s = 94.2 percent of the frozen pin; 15.77 ms / 4.95 points short of parity wall 257.033 ms; clears the 80-line 321.29 ms by 48.5 ms. Same-session board 326.5870 ms, n=10, one process died, spread 182.6 ms; the board row is single-survivor-process; candidate -53.8 ms. The cross-session caveat applies.
- llama31-8b: BEATS - candidate 253.9664 ms = 4,024.1 tok/s = 139.7 percent of the frozen pin; +39.7 points / +100.9 ms over parity; paired -23.0 ms same-session against zero-death board 276.9776 ms.
- phi4-mini: NEUTRAL - candidate 154.7809 ms; paired +0.2152 ms inside the 5.45 ms band.

## Crash rates

Across the three G batteries: candidate 0/40 over-cap processes; board 10/20 over-cap processes. Phi4 is unaffected. No face is below the pre-work baseline.

## Memory proof

- Full-width cache: 8,707,375,104 B to 0 B with per-rep prints.
- Packed model bytes: 4,077,395,968 B identical.
- Predicted peak: 6.71 GB conditional; this is not a measured peak.

## Identity digest triples

Board and candidate match for each face:

- mistral-7b: one-stream 48af26beb80f0b14; stream 1f9c64a3064d39df; logits 99f46d9930f80cc168fcdec84eb3962f009c46943a231435cd5d9a5e8fb01a64.
- llama31-8b: one-stream 6ae9e4d22c4670b9; stream 96a3c4857b25f1d2; logits 61910038c4ea78bc9e05665e9793c936b313203746559542e869fbc31362fff5.
- phi4-mini: one-stream 3cb65cad26f0a517; stream adc48af7fc0a03dc; logits db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4.

## Leak scopes

Tree scan: 0 hits. Diff scan: 0 hits. Commit scan: 0 hits. No identifier literals or pattern lists appear in this body.

## Post-PR scope note

Gemma, nemotron, qwen35, and llama32 carry their pre-existing rows. Their counters were inert on the R70 head run; the fix is scoped to over-cap sets.

## Evidence

See the full evidence manifest comment and evidence/p13-1218/r72-pr/cloudy-verdict-card.md. Answer key untouched. The PR remains OPEN-HOLD until the 80-gate is green on all seven faces. Merge is the operator's act.
