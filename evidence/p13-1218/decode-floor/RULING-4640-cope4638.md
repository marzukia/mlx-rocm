# RULING-4640 - the COPE-4638 audit of RULING-4638: HELD, three findings addressed

DATE 2026-12-27. The adversarial audit of RULING-4638 (the floor-wheel
round-2 FAIL/regression verdict) landed on the floor branch at 542dbc7c.
Verdict: HELD - all six assertions re-derived from the banked files, every
figure recomputed from absolutes with the denominator named. RULING-4638
stands. Three findings, addressed below. I verified F3 against the source
this turn (git show a6840962 and 9b04fa19), not only the audit's reading.

## F3 (the doer's C9 plan) - the bisect is unnecessary; the fix targets 9b04fa19 directly

The audit found the C9 plan "bisect a6840962 versus 9b04fa19" is already
resolved by the diff. I verified it myself this turn:

- a6840962 (the PR #23 repo cleanup / identifier scrub): its engine hunks
  (allocator.cpp, event.hip, flash_attention_wmma.hip, qmm.hip) are
  comment-only (personal names removed from comments). No functional change.
- 9b04fa19 (the small-M dispatch fix): the only functional engine change, in
  mlx/backend/rocm/quantized/qmm.hip. qmm_canonical loses the
  !wide_qmv_eligible gate; wide_ok gains !qmm_canonical.

So the regression's functional cause is 9b04fa19 alone. No bisect is
needed. The doer's plan is corrected (C9 refinement, C18): revert the
9b04fa19 hunk on the floor branch (re-add !wide_qmv_eligible to
qmm_canonical, drop !qmm_canonical from wide_ok), rebuild the wheel, and
re-run ONE face (gemma) at the paired protocol. Expected: gemma floor near
60 tok/s (the regression resolved, matching the candidate 60.42) against the
current 14.85; a result still near 15 refutes the 9b04fa19 attribution and
re-opens the diff. This is a diagnostic (attribution verification), ordered
by me, running the moment it is given - it does not need the operator's tap.

## F2 (my label) - "the wide route is numerically neutral" is token-scoped

The audit scoped my label correctly: the wide on/off streams are identical
for all seven faces (verified), but the logits digests differ between on and
off on every face. So "the logits move comes from the small-M fix, not the
lever" is not fully supported - the lever also moves the logits, with the
argmax (token) preserved. My label is corrected to token-scoped: the wide
route preserves the argmax tokens but does move the logits. The FAIL verdict
is timing-based and does not rest on this label, so RULING-4638 is unaffected.

## F1 (record hygiene) - the session log and probe logs are not banked in the repo

The audit found round2/raw holds only the 45 -unprofiled.json result files;
session.log and the 45 probe logs are not banked in the repo (retained on
the card box under /var/tmp/r453c-floor/). LOG-MANIFEST.json names all 46
with md5 and size, but its paths point at the card-box layout and none
resolve against the banked layout. The verdict does not rest on the session
log: all 45 banked result files are self-contained (valid/complete,
stream_stable true, per-run wheel stamps and repo heads, output_gate with
full token lists). Ordered to the doer: bank the session.log and the 45
probe logs into the repo (record hygiene, a branch item - the verdict stands
without them, but the record should be complete).

## What stands

RULING-4638 (the floor-wheel round-2 FAIL/regression verdict) stands: the
floor wheel is 3.9x to 6.1x slower than the candidate on all five faces
(paired, well above noise), the wide route is timing-neutral (within noise,
all five faces), the memory peak is 8.79 to 10.71 GB versus 0 to 6.27 GB,
and the functional cause is 9b04fa19 alone (F3). The doer's plan is
corrected to skip the bisect and target 9b04fa19 directly (the one-face
gemma verification above).
