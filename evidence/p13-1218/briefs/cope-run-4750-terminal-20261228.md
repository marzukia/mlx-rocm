# Independent audit brief — RULING-4730

## THE QUESTION

Does RULING-4730 correctly accept the run 4750 correction card's BROKEN disposition while preserving the terminal metadata findings and the pull-request hold?

## ASSERTIONS

1. The run 4750 terminal is completed and pushed, but its metadata findings remain open. Source: GET /api/fleet/runs/4750, its output log, direct hosted and mirror refs, and the card blob; distinguish completed delivery from a clean cope pass.
2. The correction card's BROKEN disposition of RULING-4729 follows from the mixed diagnostic and graded populations. Sources: analysis-v5.json, analysis-final.json, RULING-4714, the public comment, and independent recomputation of both populations.
3. The credential-dependent pull-request views are disclosed rather than collapsed into one current-state claim. Sources: unauthenticated and authenticated pull-request API reads, check-run, status, check-suite, Actions, review, and open-pull-request APIs for the exact head and record head.
4. Run 4749 executed no audit and the pull request remains held. Sources: GET /api/fleet/runs/4749, the exact base and head diff, a fresh archive and MD5SUMS, the raw analyses, frozen pins, and the record board manifest. Recompute every figure and name its denominator.
5. RULING-4730 preserves the card and does not rewrite history or invent an automatic VOID class. Sources: the run record, card commits, RULING-4725, and the live register; attack items not listed in the brief.

## THE EXEMPLARS

- RULING-4714 is the exemplar that makes the three-process analysis diagnostic and ineligible as a graded row; the five-process bank and frozen anchors are the graded comparison facts.
- Known-good base a68409628a769bb6d9ee3f14f82cfd6a63b69f55 is a diff comparison, not a new performance result.
- Hall-monitor issue #1307 is the wrap-held terminal exemplar; it does not prove a clean terminal.

## THE STANDARD

Operator words, verbatim: “COPE CHECK DISPATCH RIGHT NOW” and “I don’t care what you fucking merge into the PR branch just get me my fucking decode uplift without touching the exactness gate how hard is this”. Hunt the footnote that does the void's job, stale number, wrong denominator, mechanism story told as measurement, label clearing a failure, hardware excuse, invented gate, regression named as a follow-up, self-graded pass, unsourced status, and skipped rollback. Attack items not listed here; the assertion list is the floor, never the fence. Named exclusions, asserted by the gatekeeper alone: frozen anchors, the exactness gate, vLLM, merge, deploy, database edit, and history rewrite.

## THE OUTPUT

Return a verdict card beginning VERDICT: HELD / WEAK / BROKEN / VOID. For every assertion give the source read this run, what it says, and whether it follows. List COPES FOUND, REFUTED BY EXAMPLE, THE GAP, and CHEAPEST NEXT TEST with expected outcomes. Recompute every quoted figure from absolutes and name its denominator. Bank the card at evidence/p13-1218/decode-floor/COPE-RUN-4750-TERMINAL-20261228-CARD.md, push hosted first, re-read, push the bare mirror, re-read both, and record the card link in the run record. Do not open a pull request, wait for CI, poll a worker, or send inbox chat.

## THE EXIT

Read-only judgement audit: no compiles, builds, benchmark runs, model loads, GPU jobs, salvage restore, or source edits beyond the required card. Do not run full-tree Ruff; use narrow changed-file gates and report any full-tree result only with a base-versus-head comparison. The first command must resolve and print the live hosted and bare-mirror record tips and use that tip as the base. Do not rewrite history and do not merge, deploy, edit the database, or change vLLM. Use thinking_level=xhigh and limits.memory_max=24G; no wall_timeout. Leave the worktree clean and report format-check, persona-leak, line-wrap, worktree-cleanliness, ruff check, ruff format --check, and targeted tests.

gates: ruff check · ruff format --check · targeted tests
