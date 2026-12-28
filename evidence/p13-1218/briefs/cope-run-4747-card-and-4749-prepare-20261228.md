# Independent audit brief — RULING-4729

## THE QUESTION

Does RULING-4729 correctly reject the run 4747 audit card's denominator finding and preserve the run 4749 prepare failure without inventing a gate or clearing the pull-request hold?

## ASSERTIONS

1. The run 4747 card's F2 claim that the raw bank supports only 56 of 70 selected records, with final-arm medians resting on 3 of 5 files, is false. Source: a fresh archive of the exact pull-request bank; count the battery and battery-final probe files and recompute every selected median.
2. The card's other findings are dispositioned without clearing the terminal or the hold. Sources: public comment 8146155186, hall-monitor issue #1307, the run 4742 output log, the current pull-request API, and the card blob; re-derive each finding rather than accepting its label.
3. Run 4749 executed no audit. Source: GET /api/fleet/runs/4749, its terminal fields, and the absence of its output file and worktree; the exact error is bare fetch fsck timeout 377 seconds.
4. The pull request remains held on independent evidence. Sources: the exact base and head commits, a fresh archive and MD5SUMS, the GitHub check-run, status, check-suite, Actions, review, and open-pull-request APIs, the raw analysis, frozen pins, and the record board manifest. Recompute every figure and name its denominator.
5. RULING-4729 preserves the card and the salvage records, does not rewrite history, and does not duplicate Janky run 4747 or create a continuation without fleet control-plane routing. Sources: the card commit, direct hosted and mirror refs, the run records, and piboy's process messages.

## THE EXEMPLARS

- The fresh archive's complete current/final probe set and the frozen reference anchors are measurement exemplars; the record board manifest is a separate denominator.
- Known-good base a68409628a769bb6d9ee3f14f82cfd6a63b69f55 is a comparison fact, not a new performance result.
- Hall-monitor issue #1307 is the wrap-held terminal exemplar; it is not proof of a clean terminal.

## THE STANDARD

Operator words, verbatim: “COPE CHECK DISPATCH RIGHT NOW” and “I don’t care what you fucking merge into the PR branch just get me my fucking decode uplift without touching the exactness gate how hard is this”. Hunt the footnote that does the void's job, stale number, wrong denominator, mechanism story told as measurement, label clearing a failure, hardware excuse, invented gate, regression named as a follow-up, self-graded pass, unsourced status, and skipped rollback. Attack items not listed here; the assertion list is the floor, never the fence. Named exclusions, asserted by the gatekeeper alone: frozen anchors, the exactness gate, vLLM, merge, deploy, database edit, and history rewrite.

## THE OUTPUT

Return a verdict card beginning VERDICT: HELD / WEAK / BROKEN / VOID. For every assertion give the source read this run, what it says, and whether it follows. List COPES FOUND, REFUTED BY EXAMPLE, THE GAP, and CHEAPEST NEXT TEST with expected outcomes. Recompute every quoted figure from absolutes and name its denominator. Bank the card at evidence/p13-1218/decode-floor/COPE-DECODE-UPLIFT-TERMINAL-CORRECTION-20261228-CARD.md, push hosted first, re-read, push the bare mirror, re-read both, and record the card link in the run record. Do not open a pull request, wait for CI, poll a worker, or send inbox chat.

## THE EXIT

Read-only judgement audit: no compiles, builds, benchmark runs, model loads, GPU jobs, salvage restore, or source edits beyond the required card. Do not run full-tree Ruff; use narrow changed-file gates and report any full-tree result only with a base-versus-head comparison. The first command must resolve and print the live hosted and bare-mirror record tips and use that tip as the base. Do not rewrite history and do not merge, deploy, edit the database, or change vLLM. Use thinking_level=xhigh and limits.memory_max=24G; no wall_timeout. Leave the worktree clean and report format-check, persona-leak, line-wrap, worktree-cleanliness, ruff check, ruff format --check, and targeted tests.

gates: ruff check · ruff format --check · targeted tests
