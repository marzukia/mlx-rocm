# Continuation audit brief — RULING-4733 after run 4768 prepare failure

## THE QUESTION

Is RULING-4733 still supported after run 4768 failed during preparation?

Audit target: RULING-4733 at e51e5e24fc1eafcb7177287772e64641d75b129d and RULING-4734 at the current record tip. The audit base is the live hosted and bare-mirror tip resolved by the first command after the mirror lock clears.

## ASSERTIONS

1. Run 4768 failed prepare with kill_reason=prepare_failed and the exact mirror-lock error; it produced no worktree, head, output, artifacts, or gate results. Sources: GET /api/fleet/runs/4768, the lock file, the process list, and hall-monitor #1204 comment 8149220723.
2. RULING-4733 remains banked at e51e5e24fc1eafcb7177287772e64641d75b129d on hosted GitHub and the bare mirror, and PR #23 remains held. Sources: direct hosted and bare refs and the GitHub pull-request API.
3. The run 4762 evidence and the fresh raw bank retain the previously re-derived populations, validity findings, percentages, and board denominators. Sources: GET /api/fleet/runs/4762, its card at 18b5e09f6442a4c4bf29bf7c96c6c8fa9b5112f4, a fresh archive of 1aea7c32ca6caf222461c09082c18c3a3a0e1d02, raw battery and battery-final JSONs, both analyzers, RULING-4714, frozen decode anchors, and the record-board manifest.
4. The exact PR head remains open at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 with nine check runs, five successful and four skipped, pending combined status, four check suites, one successful Actions workflow, zero formal reviews, and one open pull request. Sources: the GitHub pull-request, check-run, combined-status, check-suite, Actions, review, and open-pull-request APIs.

## THE EXEMPLARS

- RULING-4714 makes the three-process analysis diagnostic and ineligible as a graded row; the five-process bank and frozen anchors are the graded comparison facts.
- Known-good base a68409628a769bb6d9ee3f14f82cfd6a63b69f55 is a diff comparison only, not a new performance result.
- Hall-monitor #1307 is a wrap-held terminal exemplar and does not prove a clean terminal.

## THE STANDARD

Operator words, verbatim: “COPE CHECK DISPATCH RIGHT NOW” and “I don’t care what you fucking merge into the PR branch just get me my fucking decode uplift without touching the exactness gate how hard is this”. Hunt the footnote that does the void's job, stale number, wrong denominator, mechanism story told as measurement, label clearing a failure, hardware excuse, invented gate, regression named as a follow-up, self-graded pass, unsourced status, and skipped rollback. The hunt surface is the live register, RULING-4725 through RULING-4734, runs 4750, 4751, 4757, 4762, and 4768, PR #23 comment 8146155186, and hall-monitor #1204/#1309; attack items not listed here. Named exclusions, asserted by the gatekeeper alone: frozen anchors, the exactness gate, vLLM, merge, deploy, database edit, and history rewrite.

## THE OUTPUT

Return a verdict card beginning VERDICT: HELD / WEAK / BROKEN / VOID. For every assertion give the source read this run, what it says, and whether it follows. List COPES FOUND, REFUTED BY EXAMPLE, THE GAP, and CHEAPEST NEXT TEST with expected outcomes. Recompute every quoted figure from absolutes and name its denominator. Bank the card at evidence/p13-1218/decode-floor/COPE-RUN-4768-CONTINUATION-20261228-CARD.md, push hosted first, re-read, push the bare mirror, re-read both, and record the card link in the run record. Do not open a pull request, wait for CI, poll a worker, or send inbox chat.

## THE EXIT

Read-only judgement audit: no compiles, builds, benchmark runs, model loads, GPU jobs, salvage restore, or source edits beyond the required card. Do not run full-tree Ruff; use narrow changed-file gates and report any full-tree result only with a base-versus-head comparison. The first command must resolve and print the live hosted and bare-mirror record tips and use that tip as the base. Do not rewrite history and do not merge, deploy, edit the database, or change vLLM. Use thinking_level=xhigh and limits.memory_max=24G; no wall_timeout. Leave the worktree clean and report format-check, persona-leak, line-wrap, worktree-cleanliness, ruff check, ruff format --check, and targeted tests.

gates: ruff check · ruff format --check · targeted tests

gates: ruff check · ruff format --check · targeted tests — run each, and report each result in your final summary as one line "gates: <name> ✓|✗ ..." (the control plane parses it for the run record)
model_origin: toggle
