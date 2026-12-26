# RULING-4532 — run 4547 terminal

VERDICT: VOID WITH RERUN.

Run 4547 ended unclean with mem-soft at 14:09:43Z. The run record reports exit 143, a 16G effective cap, and a 15,822,708,736 B peak (14.7G as printed by the service). It has no pushed head, no artifacts, no gate results, and no pull-request URL. The output log contains service and salvage lines only.

## Four-fetch

- Commit and diff: the run head is db4bcf4356ba398cb6323b9cc61c0e5cbec1ba5e; its stat shows only the operator-order file. The record has pushed=false and artifacts=null; no new audit commit exists.
- Files at tip and salvage: the current tip contains the earlier COPE-4531 card and RULING-4531. Salvage ref fleetwork-salvage/4547 points to 4d8ba220a4ecf01885509e218fa7651737046709 and contains a 2,428,180,480 B tar, not a new card. The worktree has one untracked scratch file under .tmp/.
- CI and links: GitHub reports zero check-runs, pending status with zero statuses, and zero open pull requests. The run record has gate_results=null and pr_url=null; no link-check pass is claimed.
- Numbers: a fresh read of the existing bank found 35 raw JSON files, 35 logs, 90 MD5 entries with zero failures, seven rows with n=5 and stream matches, and maximum percentage recomputation error 0.0. These are the old bank’s values; run 4547 produced no new performance rows.

## Ruling

C4 makes this terminal void with a rerun. The earlier BROKEN card and VOID WITH RERUN ruling remain unchanged. No gate, frozen anchor, answer key, board row, pull request, merge, deploy, or vLLM change is made.

## Continuation

One read-only continuation is ordered with a 24G memory cap because the 16G run peaked at 14.7G. The brief forbids full-tree scans, recursive greps, whole-repository history dumps, and unbounded output. The card must be pushed hosted first and then the mirror, with both refs re-read and its URL recorded. No merge or deploy follows automatically.
