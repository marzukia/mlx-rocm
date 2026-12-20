# R72 PR-prep verdict card

Cloudy ruling: GRADED-SHAPE PASS ACCEPTED; ACCEPTANCE CHAIN COMPLETE; PR PREP GO. Recomputed at 3b87648974d5249758e069150c09447ae70ef8b0. Manifest 0 failed; identity pairs clean; the one board-mistral NO_BASELINE skip is correct; provenance compliant.

## Ordered PR shape

- Source candidate: candidate/r72-packed-read-v2 at 8f68671939cc51b19cc868ba5c9e446c1154cfc8, verified equal on GitHub and the bare mirror.
- Base: gdn-fused at 3b87648974d5249758e069150c09447ae70ef8b0.
- Prepared PR branch: candidate/r72-packed-read-v2-pr. The two product commits are cherry-picked onto the scrubbed base. The exact PR head is stamped after the card commit.
- One PR, squash-merge-ready. Merge is the operator's act.

## Operator 80% gate line

Operator msgId 1584104826504085579, verbatim: "80% is solely for this pr, not the end goal" and "If everything has hit 80% prefill send me the pr".

Operator decision msgId 1584146057908985859, verbatim: "Crash fix but I'm not merging pr til everything is 80% min then cope check go". PR opens now; merge remains withheld until every face is at or above 80 percent prefill, then cope check go.

## Cloudy-recomputed rows

- Shape gate met: phi4 board median 154.5657 ms inside 152.4-157.8 ms; the session is graded shape.
- Phi4 NEUTRAL under the lane-derived 5.454 ms cross-process band, the span of six banked medians at GATE-CHANGELOG.md line 341; this is not an external bar and not the operator's standing plus-minus 5 percent rule: candidate 154.7809 ms; paired +0.2152 ms inside that lane band.
- Mistral DOES-NOT-BEAT: candidate 272.8041 ms at run tokens 1079 versus pin tokens 1077, spread 12.57 ms, 0 deaths, 18/18 steady reps; 3,954.9 tok/s = 94.2 percent of the frozen rate; 15.77 ms / 5.8 points short of parity wall 257.033 ms at the run-token basis; clears the 80-line 321.29 ms by 48.5 ms. Same-session board 326.5870 ms, n=10, one process died, spread 182.6 ms; the board row is single-survivor-process; candidate -53.8 ms. The cross-session caveat travels with the row.
- Llama31 BEATS: candidate 253.9664 ms at run tokens 1022 versus pin tokens 1021 = 4,024.1 tok/s = 139.7 percent of the frozen rate; +39.7 points / +100.9 ms over parity on the run-token basis; paired -23.0 ms same-session against zero-death board 276.9776 ms.
- Crash populations are published per bank in crash-populations.md; the legacy 10/20 and 8/20 aggregates are not used. The canonical rc-file total is 7/48 failed processes, with a separate malloc_positive count of 8/48; candidate rc failures are 0/24. The paired-baseline statement is restricted to mistral-7b, llama31-8b, and phi4-mini, which have paired G5 rows. Gemma-4-e4b, nemotron-e4b, qwen35-4b, and llama32-3b are pin-graded only because R77 ran no known-good arms for those faces.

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
- Post-PR note: gemma, nemotron, qwen35, and llama32 carry their pre-existing rows. For gemma, nemotron, and qwen35, cache counters do not instrument this route on either build; phi4-mini and llama32-3b retain their counter-verified inertness proofs. The fix is scoped to over-cap sets.

## OPEN-HOLD conditions

- (a) phi4-mini must reach at least 80 percent prefill on the fix build: 154.7809 ms versus the 127.223 ms line, a 27.56 ms gap.
- (b) R77 fits-face re-measure rows on the fix build must be inserted when banked.
- The PR opens now on the operator's new head. Merge remains withheld until every face is at or above 80 percent prefill, then cope check go.

## Verification before PR open

- Cloudy verifies this card before PR creation.
- Cloudy re-runs four fetches at the exact PR head SHA: CI every check, tree scan, files at tip, and diff.
- Tree counts at the new tip: hostname=0; box-name lane=0; box-name upstream=1 in the CPU SIMD header. Counts only; no pattern list is reproduced here.
- Cloudy calls the PR merge-ready only after those checks. The operator performs the merge.

## R89 and COPES-CHECK 4171 update

- Cloudy accepted R89 attempt 2 and voided attempt 1 on controls. The accepted verdict is NO FASTER EXISTING ATTENTION PATH; the moved logits license "no free swap exists" and nothing else. R90 is a zero-card file read and R91 is a same-branch file correction. No build, PR merge, decode, answer-key, vLLM, or anchor change.
- The corrected phi4 requirement is 27.557733 ms on fix wheel 6552c32444b5a7a4edced958511af1e9. The attention ceiling is 34.63 ms/pass from 38.2 versus 3.5688 ms/pass; the old 21.95 ms requirement and mixed 9.45 ms reference label are superseded.
- R90 records OUTCOME_A_MASKED from the causal source, the WMMA Scratch_Size=288 B versus flash_opt LDS_Block_Size=32768 B reconciliation, and the independent reference grid split. R91 banks the PR-body addendum and the identifier-family register and scan at evidence/p13-1218/r91-identifier-families.txt and evidence/p13-1218/r91-identifier-scan.json.
- The three non-evidence paths remain qmm.hip, scripts/line_wrap_check.py, and GATE-CHANGELOG.md; 0 .patch files. Final scope and wrap results are banked with the R91 artifacts.

## R80 and R81 status

- R80 is CONTESTED twice with no speed sentence and no third attempt. Cloudy's instrument fact is that per-arm spreads of 6.23 to 24.50 ms put the 20.26 ms screen at the tail of this face's distribution; a 12-process session trips it about once per six arms. This is not a doer failure.
- R81 applies all eight packet corrections in the same branch. The audit card is evidence/p13-1218/cope-1220j.md. R79's 149 ms value stays out of the PR body until the operator answers the gate question.
