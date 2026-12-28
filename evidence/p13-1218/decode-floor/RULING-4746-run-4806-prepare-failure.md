# RULING-4746 — run 4806 prepare failure

VERDICT: FAILED PREPARE / NO EXECUTION. The pulse-accountability audit did not execute and supplies no audit verdict. Pull request #23 remains HELD; the banked board and prior rulings are unchanged.

## Evidence read this turn

- GET /api/fleet/runs/4806 returned state=failed, terminal=true, kill_reason=prepare_failed, with base_commit=null, worktree_path=null, head=null, output_file=null, session_file=null, artifacts=null, and gate_results=null. Its start and finish stamps are 2026-12-28T20:54:43.571Z and 2026-12-28T21:01:19.229Z. The exact error is `bare fetch failed (fsck timed out (394s))`; `/srv/fleetwork/work/4806` is absent.
- The run has no commit, diff, output, session, artifact, or gate result. Hosted GitHub and the canonical bare mirror both resolve candidate/r242-repeat-control to 16019f220e6d88b4210b2cd8695b115d07a705bd at the adjudication read. The only change since 08765f0efe71b127218370292a5c1d2f5e2332ff is evidence/p13-1218/operator-orders/2026-12-28-pulse-accountability.md.
- Pull request #23 remains at head 1aea7c32ca6caf222461c09082c18c3a3a0e1d02. That commit changes two evidence files, MANIFEST.md and MD5SUMS, and has parent 53ed17542a91cbe4a95507fbf8d41c477a46c1f0. GitHub returns the pull request open, mergeStateStatus=BLOCKED, reviewDecision=REVIEW_REQUIRED, zero reviews, and combined status pending with zero statuses. Its nine returned check runs comprise five successful and four skipped results; no link-check entry appears in the returned names.
- The banked board checker returned 0. Independent recomputation from the manifest gives 10 rows and 0 at or above 80% decode; minimum 10.067700371260102% and maximum 79.24431192660549%. These are the existing banked values, not run 4806 measurements.
- Piboy's fleet say, fetched this turn, records hall-monitor #1328 and says not to re-dispatch until full fsck rc=0 and a fresh fetch succeeds. It names no manual database edit, gc, merge, deploy, or vLLM change.

## Ruling

- Run 4806 is FAILED PREPARE / NO EXECUTION. It is not a clean audit and does not clear the board, prior rulings, or pull request #23.
- Do not re-dispatch until full fsck returns 0 and a fresh bare fetch succeeds. Preserve the requested chain. Piboy owns the hall-monitor correction recorded as #1328. No silent retry, manual database edit, gc, merge, deploy, remote history rewrite, anchor change, or vLLM change is ordered by this ruling.

## Checks

- Four-fetch covered the run record, actual pull-request head and file list, hosted and mirror refs, every returned check status, and the banked board. No code, test, benchmark, model load, or GPU job ran for run 4806 because preparation failed before execution.
- New ruling identifier scan: diff count=0. Tree-level scan at 16019f220: hostnames=1, tailnet=3, operator=16, guest=2, personal-domain=6, personal-email=0; these are pre-existing tree hits and remain branch items.
- Repository line-wrap detector: new file rc=0; deliberate bad case rc=1. Git diff check rc=0. Worktree cleanliness at exit: clean; hosted and mirror readbacks must match after the commit.
