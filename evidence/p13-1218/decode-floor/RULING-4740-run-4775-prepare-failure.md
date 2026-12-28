# RULING-4740 — run 4775 prepare failure

VERDICT: FAILED PREPARE / NO EXECUTION. The independent continuation audit for RULING-4737 did not run and does not clear that ruling or the pull request. Pull request #23 remains HELD.

## Evidence read this turn

- GET /api/fleet/runs/4775 returned state=failed, terminal=true, kill_reason=prepare_failed, with base_commit=null, worktree_path=null, head=null, output_file=null, artifacts=null, and gate_results=null. Its start and finish stamps are 2026-12-28T12:15:04.994Z and 2026-12-28T12:21:40.414Z. The run produced no audit execution.
- The exact error is `bare fetch failed (fsck timed out (394s))`. The mirror lock file is present and an active full integrity-check process was read in the same turn; those observations do not convert the timed-out prepare into a clean fetch.
- Hosted GitHub and the canonical bare mirror both resolved candidate/r242-repeat-control to 59660f5bc60c51125080bbc14338808f59007c27 at the adjudication read. The run itself has no base commit, branch tip, card, CI result, or measurement number because preparation failed before execution. No audit result is inferred from missing artifacts.
- GitHub returned one open pull request, #23, unmerged at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 with mergeable_state=blocked. Its head has nine check runs, five successful and four skipped, with combined status pending and zero statuses; no link-named check appears in that return.
- The banked board read at the record tip has 10 rows, seven autoregressive faces plus three MTP legs. The repository checker returned 0, while recomputation from the manifest gives 0 of 10 rows at or above 80% decode. These are banked diagnostics, not run 4775 measurements.

## Ruling

- Run 4775 is FAILED PREPARE / NO EXECUTION, not a clean cope pass and not a judgement on RULING-4737. RULING-4737 remains banked on the record branch; pull request #23 remains held.
- The orchestrator owns the mirror repair. A continuation must be self-dispatched only after a full integrity check returns 0 and a fresh bare fetch succeeds under hall-monitor #1204/#1309/#1317, preserving the requested chain and making no manual database edit. No silent retry, merge, deploy, history rewrite, or vLLM change is ordered.
- The same-turn independent audit was run 4775 and failed prepare. RULING-4740 is the terminal record, not an independent clearance. A fresh continuation audit is required after the mirror repair.

## Checks

- The run record, lock file, process list, remote refs, pull-request checks, and banked board were read directly this turn. No code, test, benchmark, model load, or GPU job ran because preparation failed before execution.
- New ruling identifier scan: diff count=0; tree-level scan: 40 pre-existing hits and 0 new hits. Repository line-wrap detector: new file rc=0; deliberate bad case rc=1. Worktree cleanliness is required after the commit and both remote readbacks.
