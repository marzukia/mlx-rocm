# Independent audit brief — RULING-4731

## THE QUESTION

Is RULING-4731 supported by the sources it cites?

Audit target: the RULING-4731 ruling file committed at 8aca060dbd639b3c6b3fefad68e20ee93757193e. The audit base is the live candidate/r242-repeat-control tip resolved by the first command.

## ASSERTIONS

1. Run 4751 reached a completed, pushed terminal with head 812208db8694a60ad68b839a275ef38305f670d5 but has null session_file, epilogue_calls, turns, tool_calls, model_observed, peak_context, and wall_time fields. Sources: GET /api/fleet/runs/4751 and hall-monitor #1309 comment 8147989906.
2. The run 4751 card at 812208db8694a60ad68b839a275ef38305f670d5 adds only evidence/p13-1218/decode-floor/COPE-RUN-4750-TERMINAL-20261228-CARD.md to d2b456c100028011e2fccf483df4aff39b230af9, and hosted and mirror refs agree. Sources: direct hosted and bare refs, the commit, and the interval diff.
3. RULING-4730 omitted run 4750 metadata including actor_fidelity, unhandled Python exceptions, and false Ruff gate values, so the audit's WEAK disposition is a load-bearing claim. Sources: GET /api/fleet/runs/4750, its output log, RULING-4730 at d2b456c10, and hall-monitor #1309 comment 8147642030.
4. The exact PR bank supports 70 five-pair and 42 three-pair selected records, zero invalid records, 2 of 7 faces at or above 80%, and 7 of 7 false logits comparisons in each population. Sources: a fresh archive of 1aea7c32ca6caf222461c09082c18c3a3a0e1d02, its MD5SUMS, raw battery and battery-final JSONs, analysis-v5.json, analysis-final.json, RULING-4714, and frozen decode anchors.
5. The exact PR diff contains 280 paths, 513770 insertions, and 17 deletions; the record board contains 10 rows and 0 of 10 rows at or above 80%. Sources: the a68409628a769bb6d9ee3f14f82cfd6a63b69f55-to-1aea7c32 diff and evidence/p13-1218/BOARD-MANIFEST.json at 812208db.
6. PR #23 remains open at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 with nine check runs, five successful and four skipped, pending combined status, four check suites, one successful Actions workflow, zero formal reviews, and one open pull request; record head 812208db has zero check runs, pending status, three queued app suites, and zero Actions runs. Sources: the GitHub check-run, combined-status, check-suite, Actions, review, and open-pull-request APIs for both heads.

## THE EXEMPLARS

- RULING-4714 makes the three-process analysis diagnostic and ineligible as a graded row; the five-process bank and frozen anchors are the graded comparison facts.
- Known-good base a68409628a769bb6d9ee3f14f82cfd6a63b69f55 is a diff comparison only, not a new performance result.
- Hall-monitor #1307 is a wrap-held terminal exemplar and does not prove a clean terminal.

## THE STANDARD

Operator words, verbatim: “COPE CHECK DISPATCH RIGHT NOW” and “I don’t care what you fucking merge into the PR branch just get me my fucking decode uplift without touching the exactness gate how hard is this”. Hunt the footnote that does the void's job, stale number, wrong denominator, mechanism story told as measurement, label clearing a failure, hardware excuse, invented gate, regression named as a follow-up, self-graded pass, unsourced status, and skipped rollback. The hunt surface is the live register, RULING-4725 through RULING-4731, runs 4750 and 4751, PR #23 comment 8146155186, and hall-monitor #1309; attack items not listed here. Named exclusions, asserted by the gatekeeper alone: frozen anchors, the exactness gate, vLLM, merge, deploy, database edit, and history rewrite.

## THE OUTPUT

Return a verdict card beginning VERDICT: HELD / WEAK / BROKEN / VOID. For every assertion give the source read this run, what it says, and whether it follows. List COPES FOUND, REFUTED BY EXAMPLE, THE GAP, and CHEAPEST NEXT TEST with expected outcomes. Recompute every quoted figure from absolutes and name its denominator. Bank the card at evidence/p13-1218/decode-floor/COPE-RUN-4751-TERMINAL-20261228-CARD.md, push hosted first, re-read, push the bare mirror, re-read both, and record the card link in the run record. Do not open a pull request, wait for CI, poll a worker, or send inbox chat.

## THE EXIT

Read-only judgement audit: no compiles, builds, benchmark runs, model loads, GPU jobs, salvage restore, or source edits beyond the required card. Do not run full-tree Ruff; use narrow changed-file gates and report any full-tree result only with a base-versus-head comparison. The first command must resolve and print the live hosted and bare-mirror record tips and use that tip as the base. Do not rewrite history and do not merge, deploy, edit the database, or change vLLM. Use thinking_level=xhigh and limits.memory_max=24G; no wall_timeout. Leave the worktree clean and report format-check, persona-leak, line-wrap, worktree-cleanliness, ruff check, ruff format --check, and targeted tests.

gates: ruff check · ruff format --check · targeted tests

gates: ruff check · ruff format --check · targeted tests — run each, and report each result in your final summary as one line "gates: <name> ✓|✗ ..." (the control plane parses it for the run record)
model_origin: toggle
