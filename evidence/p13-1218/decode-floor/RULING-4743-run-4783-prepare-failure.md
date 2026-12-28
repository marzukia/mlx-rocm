# RULING-4743 — run 4783 prepare failure

VERDICT: FAILED PREPARE / NO EXECUTION. The independent audit did not run and supplies no clearance. Pull request #23 remains HELD.

## Evidence read this turn

- GET /api/fleet/runs/4783 returned state=failed, terminal=true, kill_reason=prepare_failed, with base_commit=null, worktree_path=null, head=null, output_file=null, artifacts=null, and gate_results=null. Its start and finish stamps are 2026-12-28T13:19:20.359Z and 2026-12-28T13:25:56.049Z. Its parse error is `bare fetch failed (fsck timed out (394s))`; the run produced no audit execution.
- The run has no commit or diff. Hosted GitHub and the canonical bare mirror both resolve candidate/r242-repeat-control to 93e3fa08768bc150f61a46197adf0b66d9fdb21e at the adjudication read. `git show --stat` at that tip shows only the previously banked operator-order file, not a run 4783 audit card. `/srv/fleetwork/work/4783` is absent; the branch tip contains 18,453 tracked files and the operator artifact is present.
- GitHub returned one open pull request, #23, unmerged at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 with mergeable_state=blocked. Its head has nine check runs, five successful and four skipped; combined status is pending with zero statuses. The returned check-run names contain no link-check entry.
- The banked board checker returned 0. Independent recomputation from the manifest absolutes gives 10 rows, 0 at or above 80% decode; the minimum is qwen35-4b k=3 (MTP) at 10.067700% and the maximum is mistral-7b at 79.244312%. These are banked diagnostics, not run 4783 measurements.

## Ruling

- Run 4783 is FAILED PREPARE / NO EXECUTION. It is not a clean cope pass and does not clear any pending ruling or pull request #23.
- The orchestrator owns the mirror repair. A continuation must be self-dispatched only after a full integrity check returns 0 and a fresh bare fetch succeeds, preserving the requested chain and making no manual database edit. No silent retry, replacement audit, merge, deploy, history rewrite, anchor change, or vLLM change is ordered by this ruling.
- The banked operator order remains a record artifact; this failed audit terminal does not erase it.

## Checks

- The run record, branch-tip commit and file list, remote refs, pull-request checks, and banked board were read directly this turn. No code, test, benchmark, model load, or GPU job ran for run 4783 because preparation failed before execution.
- New ruling identifier scan: diff count=0; tree-level scan: 40 pre-existing hits across 14 files, 0 new hits. Repository line-wrap detector: new file rc=0; deliberate bad case rc=1. Worktree cleanliness is required after the commit and both remote readbacks.
