# RULING-4741 — run 4771 audit terminal

VERDICT: VOID WITH RERUN as a clean terminal. The audit's BROKEN finding and the pull-request HOLD are supported, but run 4771 is not a clean terminal and does not independently clear RULING-4735.

## Evidence read this turn

- GET /api/fleet/runs/4771 returned state=completed, terminal=true, kill_reason=null, head=362b097aa1569fb1c238e0ba6d0115ba2f20e0bd, base_commit=a26a0ebf8dcfa8d986d98587f1806d2192b05531, pushed=false, push_verified=null, pr_url=null, and dirty_at_end=false. It finished at 2026-12-28T12:25:33.874Z. The record contains an output file, a card artifact, and seven gate entries, including two failed Ruff gates.
- The actual commit changes one card file, and `git diff --check HEAD^ HEAD` returned 0. The run record's files_changed list contains six paths, so the record and the commit diff disagree. The card blob is byte-identical at the run head, the mirror ref read at 59660f5bc60c51125080bbc14338808f59007c27, and the hosted ref read at b80a18d4ceec4b5083f26a54837623e96ea32f84; this proves containment, not a clean run record.
- The worktree at /srv/fleetwork/work/4771 has one untracked entry, `.tmp/clean-stop`, while the record says dirty_at_end=false and its gate list marks worktree-cleanliness passed. The footnote that does the void's job is present: C4 makes this execution defect VOID WITH RERUN.
- The durable output contains stale-context handoff diagnostics and an unhandled Python exception. The requested model helium/qwen3.8-27b differs from observed model hydrogen/mistral-5-nano. These configuration and complication findings are not cleared by the completed label.
- GitHub returned one open pull request, #23, unmerged at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 with mergeable_state=blocked. The pull-request head has nine check runs, five successful and four skipped, combined status pending with zero statuses, and zero formal reviews. The run head and the later hosted record head each returned zero check runs and pending combined status with zero statuses; no link-named check appears in the pull-request return.
- The banked board read at the record tip has 10 rows, seven autoregressive faces plus three MTP legs. The repository checker returned 0, while recomputation from the manifest gives 0 of 10 rows at or above 80% decode. These are banked diagnostics, not a fresh product measurement from run 4771.

## Ruling

- Run 4771 is VOID WITH RERUN as a clean terminal. Its BROKEN audit verdict is preserved as a finding, but it is not an independent clearance; RULING-4735 and pull request #23 remain held.
- The orchestrator owns the remaining mirror and record-lane repairs. A fresh continuation must be self-dispatched only after the active audits drain and a full integrity check plus a fresh bare fetch succeed under hall-monitor #1204/#1309/#1317. No silent retry, manual database edit, merge, deploy, history rewrite, or vLLM change is ordered.
- The same-turn audit was run 4771. RULING-4741 is the terminal record, not a clean pass. A fresh continuation audit is required before clearance.

## Checks

- The run record, actual commit, worktree status, durable output, remote refs, card blobs, pull-request checks, and banked board were read directly this turn. No code, test, benchmark, model load, or GPU job ran for this adjudication.
- New ruling identifier scan: diff count=0; tree-level scan: 40 pre-existing hits and 0 new hits. Repository line-wrap detector: new file rc=0; deliberate bad case rc=1. Worktree cleanliness is required after the commit and both remote readbacks.
