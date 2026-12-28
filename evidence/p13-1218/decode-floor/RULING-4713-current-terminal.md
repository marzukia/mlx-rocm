# RULING-4713 — current pull request terminal

VERDICT: FAIL-WITH-FINDINGS / HOLD. The pull request is not merge-ready.

## Four-fetch

1. Actual diff: the new head f0c806afb8a4c53d440a11841b0badb9c94580af changes only mlx/backend/rocm/quantized/qmm.hip, with 21 insertions and 6 deletions from 2debeb94c63aa4d684fdb0a5e5c501bfed65f007. No gate, pin, answer-key, board, or manifest path changed.
2. Tip files: the changed source was read at f0c806afb8a4c53d440a11841b0badb9c94580af. It admits float32 operands and changes wide-route selection, but no executed-route artifact or new benchmark is present.
3. Checks: at f0c806afb8a4c53d440a11841b0badb9c94580af, five check runs succeeded and four were skipped; commit status is pending with zero statuses; formal reviews equal 0; merge state is BLOCKED and review decision is REVIEW_REQUIRED.
4. Numbers: recomputation from evidence/p13-1218/BOARD-MANIFEST.json at record head 5afac6459e15e61cca9b7c00bf7060740079e27c gives 10 rows and 0 rows at or above 80% of the frozen decode anchors. The pull request body still names 2debeb94c63aa4d684fdb0a5e5c501bfed65f007 and FAIL_C13 / EXACTNESS_BLOCKED; no new evidence bank or terminal card landed with f0c806afb8a4c53d440a11841b0badb9c94580af.

## Findings

- Decode uplift is unproven: the banked board remains at 0 of 10 rows at or above 80% of the frozen decode anchors, and the new commit supplies no new graded measurement.
- Exactness is not cleared: the exactness-gate files are unchanged, but the code path changed and no fresh whole-output pair exists at f0c806afb8a4c53d440a11841b0badb9c94580af. The existing FAIL_C13 / EXACTNESS_BLOCKED label is not a pass.
- CI and review controls remain open: commit status is pending, formal reviews equal 0, and the pull request is blocked.
- Evidence provenance is stale: the pull request body names the prior head and does not describe the new code diff.

## Required next work

Jimmy must bank same-wheel decode evidence and a fresh whole-output/exactness pair at f0c806afb8a4c53d440a11841b0badb9c94580af or its successor, then obtain a fresh peer review. No gate, anchor, answer-key, board-row, merge, deploy, or vLLM change is ordered.

## Checks

- Format: git diff --check passed.
- Persona leak: new diff hits 0; tree family hits 25 pre-existing; content scrub remains a branch item.
- Line wrap: the repository detector passed.
- Worktree cleanliness: clean after push; the verdict surface is this tracked ruling and the peer-review request.
