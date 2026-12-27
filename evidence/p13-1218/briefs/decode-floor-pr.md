# BRIEF - the 80% decode floor PR (operator order 2026-12-27, msgId 1586698242761170947)

DOER: jimmy. GATEKEEPER: cloudy. MERGE: the operator only.

## The target (quoted)

- Operator 1585874037106544681 (banked): "TARGET is decode >= 80% of the
  frozen pins on all faces."
- Operator 2026-12-27 (this order, verbatim): "I want jimmy working to thag
  80% decode floor pr".

## The base (ONE-PR rule)

- Open PRs: exactly 1 (verified by the gatekeeper via the GitHub API
  2026-12-27): PR #23 "Fix ROCm canonical small-M dispatch", head
  fix/jimmy-correctness-20261226 @ 79920a1b. It is the lane's authoritative
  base image.
- The decode floor is built ON PR #23's head. No new PR: when the floor is
  green, PR #23's head is updated and PR #23 carries the floor. A second
  open PR is a rule violation.

## Current state (rig ON, graded board; sources named)

Per-face decode % of the frozen anchor (BOARD-MANIFEST.json, generation rows
wheel 7561f768, prompt rows wheel 30e46526, mixed builds declared):

- gemma-4-e4b: 46.62 (50.26 / 107.8)
- llama31-8b: 67.89 (70.54 / 103.9)
- nemotron-e4b: 52.63 (50.26 / 95.5)
- qwen35-4b: 54.73 (72.91 / 133.2)
- llama32-3b: 60.31 (114.89 / 190.5)
- mistral-7b: 79.24 (86.38 / 109.0)
- phi4-mini: 64.92 (72.51 / 111.7)

All seven below the 80 line.

Candidate wheel (R453c round 2, packed word output ON, board protocol,
3 pairs x 5 steady reps; gate2-analysis.json):

- mistral-7b: 91.86 lane / 92.17 gen vs the 87.2 / 87.218 line - PASS.
- phi4-mini: 89.33 lane / 89.51 gen vs the 89.36 / 89.358 line - MARGINAL:
  0.025 tok/s UNDER the 80 line on the graded (lane) ruler, 0.15 over on
  the gen basis. The graded ruler is the lane formula; the gen-basis
  overage does not pass the floor.
- The other five faces: NOT measured on the candidate wheel.

## ROUND 1 - data (C9 default; no fix before the data)

1. Rebuild the board wheel 7561f768 (overwritten in R453c; the board arm of
   the paired protocol needs it). Write your own START/DONE log plus the
   resulting .so sha and wheel md5.
2. Measure the five unmeasured faces (gemma-4-e4b, llama31-8b,
   nemotron-e4b, qwen35-4b, llama32-3b) on the candidate wheel at board
   protocol: paired board vs candidate, 3 pairs x 5 steady reps, one result
   file per run named by run, per-run wheel sha + md5 stamps, session
   START/DONE stamps. Single holder: no other run of the same face live.
3. Bank the data; report per face: candidate tok/s (both bases), the 80 line,
   the margin, the paired 3-SE.

## ROUND 2 - first fix (C9 default: rollback to known-good + minimal rebuild)

For each face under 80% on the candidate wheel: locate the lever from the
ROUND 1 data. Big levers only (memory layout, staging, scheduling,
occupancy); precision trades are dead in both directions (C13). Implement on
the candidate wheel; re-measure at board protocol. Any claim of no memory
impact prints before-arm and after-arm cache-bytes peak AND the model file
size in bytes, byte-identical (12-20 format).

## THE GATE (the merge floor)

- Decode >= 80% of the frozen pin on ALL SEVEN faces, graded ruler (lane
  formula: (len(ids)-1) over wall vs the frozen printed pin), board
  protocol, paired-difference 3-SE as the paired ruler.
- Score gate (bit-exact against the banked key, both configurations) before
  any clock.
- Both legs named in the final report: this floor covers the DECODE leg only;
  the prefill leg is reported, not gated, by this order.
- n/10 board manifest gate (seven faces + the three MTP legs) passes
  scripts/board_manifest_check.py; the chart renders only after it passes.
- Per-face reference prefill + decode + deficit columns; device line in
  every table.
- Identifier scan at tree level (hit counts only, never the pattern set);
  persona-leak grep (count only); line-wrap check with the repo detector;
  no .patch files; worktree clean at exit.
- Branch pushed to the bare mirror; PR #23 updated (never origin, never
  main).

## Round budget (C12)

Round 1 = data. Round 2 = first fix. Any round 3+ carries a named
data-backed reason and operator visibility within the hour.

## Wall

None (no genuine external bound).

## End of run

Branch pushed and PR #23 updated: END THE RUN. No in-run CI waits, no
inbox-poll loops.
