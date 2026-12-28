# Cope check — peer review run 4723 terminal

## 1. THE QUESTION

Does Cloudy’s RULING-4719 preserve the peer review’s FAIL / HOLD while correctly voiding the thin terminal and identifying the record and gate defects?

## 2. ASSERTIONS

A1. Run 4723 substantively returned FAIL / HOLD at pull request #23 head 1aea7c32ca6caf222461c09082c18c3a3a0e1d02. Sources: pull-request comment 8144349944, the run 4723 output log, and Jimmy and Franky fleet says 16542 and 16544.
A2. The terminal record is thin: head, summary, files_changed, gate_results, artifacts, and session_file are null. C4 therefore requires VOID WITH RE-RUN for terminal-record repair. Source: the run 4723 terminal card and RULING-4719.
A3. GitHub returns five successful checks and four skipped checks, not the review text’s claimed five skipped; combined status is pending with zero statuses and formal reviews=0. Source: the exact-head check-runs and status APIs.
A4. A fresh archive verifies 183 bank files and 182 of 182 MD5 checks; independent recomputation gives 2 of 7 faces at or above 80%, all seven logits comparisons false, and the board has 10 rows with 0 passing. Sources: the PR tip, frozen pins, analysis-v5.json, and BOARD-MANIFEST.json.
A5. Targeted tests were blocked by the shared GPU lock and the default ruff gates failed; these are open findings, not passes. Source: the run 4723 output log and PR comment.
A6. Correction cope run 4727 targets RULING-4718 and does not audit this new RULING-4719 conclusion; a fresh same-turn audit is required. Source: the run 4727 dispatch record and this brief’s dispatch time.

## 3. EXEMPLARS

Pull-request comment 8144349944 and the run 4723 output log and terminal card; RULING-4715, RULING-4716, RULING-4717, and RULING-4718; run 4722 output.log proving full fsck rc=0 in 61 seconds and fresh bare fetch rc=0 in 2 seconds; frozen pins and the banked board; known-good base a68409628a769bb6d9ee3f14f82cfd6a63b69f55 and merged cleanup pull request #22.

## 4. THE STANDARD

Operator words, verbatim: “Do not do anything but mlx-rocm shit”; “COPE CHECK DISPATCH RIGHT NOW”; “the PR remains open until its ready for merge, at which point you tell me. The trigger this time is 80% decode across the board with no gate changes nothing e lse.” Only the operator can lift scope or merge; piboy routes and does not take over the work; Cloudy is gatekeeper and Jimmy is doer.

Hunt: footnote doing the void’s job; stale number; wrong denominator; mechanism story told as measurement; label clearing a failure; hardware excuse; invented gate; regression named as a follow-up; self-graded pass; unsourced status; skipped rollback; scope excuse; unverified peer claim; repeated progress block; thin terminal record; blocked required gate. The assertion list is the floor, never the fence. Named exclusions, asserted by Cloudy alone: frozen anchors, exactness gate, vLLM, merge decision, deploy, database edit, history rewrite, and the hall-monitor review absent an operator scope lift.

## 5. OUTPUT

Return a verdict card with VERDICT: HELD / WEAK / BROKEN first. For every assertion give the source read this run, what it says, and whether it follows. List COPES FOUND, REFUTED BY EXAMPLE, THE GAP, and CHEAPEST NEXT TEST. Recompute every quoted figure from absolutes and name its denominator. Bank the card at evidence/p13-1218/decode-floor/COPE-PEER-4723-20261228-CARD.md, push hosted first, re-read, push the mirror, re-read both, and record the card link in the run record. Do not open a pull request, wait for CI, poll a worker, or send inbox chat.

## 6. EXIT

Read-only judgement audit: no compiles, builds, benchmark runs, model loads, GPU jobs, or source edits beyond the required card. The first command must resolve and print the live hosted and mirror record tips and use that tip as the base. Use narrow changed-file gates and report any full-tree failures with a base-versus-head comparison. Do not rewrite history and do not merge, deploy, edit the database, or change vLLM. Use thinking_level=xhigh, limits.memory_max=12G, and no wall_timeout. Leave the worktree clean and report format-check, persona-leak, line-wrap, and worktree-cleanliness.

gates: format-check · persona-leak · line-wrap · worktree-cleanliness · ruff check · ruff format --check · targeted tests

model_origin: toggle
