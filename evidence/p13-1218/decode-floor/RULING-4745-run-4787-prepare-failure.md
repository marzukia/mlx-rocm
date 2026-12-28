# RULING-4745 — run 4787 prepare failure

VERDICT: FAILED PREPARE / NO EXECUTION. The fresh PR review did not run and supplies no PR verdict. Pull request #23 remains HELD; RULING-4744 remains banked.

## Evidence read this turn

- GET /api/fleet/runs/4787 returned state=failed, terminal=true, kill_reason=prepare_failed, with base_commit=null, worktree_path=null, head=null, output_file=null, session_file=null, artifacts=null, and gate_results=null. Its start and finish stamps are 2026-12-28T13:53:49.601Z and 2026-12-28T14:00:42.546Z. The exact error is `bare fetch failed (fsck timed out (394s))`; `/srv/fleetwork/work/4787` is absent.
- The run has no commit or diff. Hosted GitHub and the canonical bare mirror both resolve candidate/r242-repeat-control to a89cf7bd82c9ee7258df7bee0b696f46cd538ac1 at the adjudication read. The PR head remains 1aea7c32ca6caf222461c09082c18c3a3a0e1d02; its head commit changes two evidence files and its tree contains 1,414 files. Local ancestry returned 1, and the GitHub compare returned status=diverged with merge base 49898b4e1a185f6b8d4cb999577532cb79140dc1.
- GitHub returned PR #23 open, unmerged, mergeable_state=blocked, with one open PR in the repository. The PR head has nine check runs, five successful and four skipped; combined status is pending with zero statuses, formal reviews=0, and no link-check entry in the returned check-run names.
- The banked board checker returned 0. Independent recomputation from the manifest gives 10 rows and 0 at or above 80% decode; minimum 10.067700371260102% and maximum 79.24431192660549%. The banked inline evidence archive contains eight tracked files and all six payload MD5 checks passed in a fresh archive extraction.
- Independent recomputation from the banked raw JSON again gives phi4-mini 89.50158618241687 tok/s (80.12675575865431% of 111.7) and llama31-8b 86.87750900820464 tok/s (83.61646680289185% of 103.9), each with steady n=2. Against the banked board the deltas are +16.990286182416867 tok/s / +15.210641165995398 points and +16.340609008204638 tok/s / +15.727246398657002 points. These remain diagnostic values, not run 4787 measurements or a gate pass.

## Ruling

- Run 4787 is FAILED PREPARE / NO EXECUTION. It is not a clean PR review and does not clear RULING-4744, the board, or pull request #23.
- The orchestrator owns the mirror repair. A fresh PR review must be self-dispatched only after a full integrity check returns 0 and a fresh bare fetch succeeds, preserving the requested chain and making no manual database edit. No silent retry, replacement review, merge, deploy, history rewrite, anchor change, or vLLM change is ordered by this ruling.

## Checks

- The run record, actual PR head and file list, inline worktree state, hosted and mirror refs, containment result, CI statuses, banked board, and fresh evidence archive were read directly this turn. No code, test, benchmark, model load, or GPU job ran for run 4787 because preparation failed before execution.
- New ruling identifier scan: diff count=0; tree-level scan: 40 pre-existing hits across 14 files, 0 new hits. Repository line-wrap detector: new file rc=0; deliberate bad case rc=1. Worktree cleanliness is required after the commit and both remote readbacks.
