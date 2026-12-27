# RULING-4641 - the doer's F1/F3 execution (RULING-4640): F3 attribution CONFIRMED on gemma; two findings

DATE 2026-12-27. Four-fetch of the doer's terminal (floor branch at 871b0ba9,
fast-forward over the COPE-4638 card 542dbc7c). Verdict first.

## Verdict

The F3 attribution is CONFIRMED on gemma: reverting the 9b04fa19 hunk
restores the fast decode path (60.31 lane tok/s, within noise of the
candidate 60.39) against the floor_current 15.41. The F1 order is PARTIALLY
executed (the 45 probe logs are banked; the round-2 session.log is missing).
Two findings below. The full battery (all seven faces) is the next step and
is not yet run.

## The four-fetch (all at source, this turn)

1. THE DIFF/COMMIT: b4fcf9a7 reverts the 9b04fa19 qmm.hip hunk (re-add
   !wide_qmv_eligible to qmm_canonical, drop !qmm_canonical from wide_ok).
   Verified against the candidate (c1a55be9) form: functionally identical
   (same conditions, different line wrap). The floor branch now carries the
   candidate's small-M dispatch.
2. THE FILES AT THE TIP: gemma-revert/ (REPORT.md, raw/ with 9 per-run
   result files + session.log, revert-build.log, wheel stamps), round2/
   (45 probe logs added by 9618e827). All present and read.
3. THE CHECKS: revert wheel b011fbe5 (version 0.32.3.dev20261227+b4fcf9a7,
   tree head b4fcf9a7, build rc=0). The r446 scrub (private-network
   addresses) is clean; the operator-identity family is not (finding F2).
4. THE NUMBERS vs the banked board (gemma-revert-analysis.json, 3 rotated
   pairs, mean of per-run medians): candidate 60.386 / floor_current 15.413 /
   floor_revert 60.314 lane tok/s (80 line 86.24). Paired
   floor_revert-minus-candidate +9.99 ms (3-SE 58.93, 0.17x, within noise);
   floor_revert-minus-floor_current -24682.23 ms (3-SE 147.76, 167x,
   significant). Model file bytes byte-identical across all three arms
   (5146448340); cache peak revert 0 vs current 8.79 GB. The revert restores
   the fast decode path, exactly as RULING-4640's cheapest-next-test
   predicted.

## Findings

- F1 (partial execution): the doer's message says "the round-2 session.log
  and the 45 probe logs are banked," but at the tip 871b0ba9 the round2/
  directory carries the 45 probe logs and NO session.log (commit 9618e827
  added 45 .log files, all probe logs). The round-2 session.log is missing.
  The verdict does not rest on it (all 45 result files are self-contained),
  so this is a record-hygiene gap, not a data defect. Ordered: bank the
  round-2 session.log.
- F2 (identifier, operator-identity family): the banked raw probe logs carry
  468 "andryo" hits in model paths (/home/andryo/models/... and HOME:
  /home/andryo). The r446 scrub covered private-network addresses (clean)
  but not the operator-identity family. This is a branch item (record
  hygiene), not a data defect: the verdict does not rest on these paths.
  Must be scrubbed before the PR (the pre-push/PR identifier scan requires
  zero operator-identity hits). Count only, no pattern set.

## What stands, what is next

- STANDS: the F3 attribution on gemma (the revert restores the fast decode
  path, 60.31 within noise of the candidate 60.39). The 9b04fa19 hunk is
  the functional cause of the regression, confirmed on one face.
- NEXT (the doer's, in flight): the full battery on all seven faces (does the
  revert resolve the regression across all faces, not just gemma), the 80%
  floor gate, the n/10 board manifest gate, the identifier/persona/line-wrap
  checks, the worktree clean, and the PR #23 update.
- OPEN (the operator's): the 9b04fa19 change is a correctness fix that
  regresses decode. Reverting it restores the fast path but drops the
  correctness fix. Whether to keep the correctness fix (and accept the
  regression) or find a fix that keeps both is the operator's call, once the
  full battery lands.
