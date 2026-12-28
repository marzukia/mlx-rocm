# Independent audit brief — RULING-4728

## THE QUESTION

Does RULING-4728 correctly disposition the run 4748 terminal without duplicating Janky run 4747 or inventing a gate?

## ASSERTIONS

1. The run 4748 terminal is unclean: its record says mem-soft, summary=null, gate_results=null, and its output log has no verdict or gate lines. Source: GET /api/fleet/runs/4748 and the run output log; re-read the fields rather than accepting the summary.
2. The salvage ref is preserved even though the API salvage_head field is null. Source: direct refs/heads/fleetwork-salvage/4748 read and the run record.
3. RULING-4728 uses the live register and the banked operator order for provenance and does not reverse RULING-4725's earlier retraction. Sources: the register C4 and C10 paragraphs, the operator-order artifact, and RULING-4725.
4. Janky run 4747 remains the separate RULING-4727 independent peer audit. Sources: piboy say pWGBiNTtC4Vy, the run 4747 brief, and the dispatch records; do not count it as this audit or as a continuation.
5. The pull request remains held on the banked evidence. Sources: the exact base and head commits, a fresh archive and MD5SUMS, the GitHub check-run, status, check-suite, Actions, review, and open-pull-request APIs, the raw analysis, frozen pins, and the record board manifest. Recompute every figure and name its denominator.

## THE EXEMPLARS

- The live register C4 and C10 paragraphs and the banked operator order are provenance exemplars.
- Known-good base a68409628a769bb6d9ee3f14f82cfd6a63b69f55, the frozen reference anchors, and the banked raw arm records are comparison facts, not new measurements.
- The run 4747 independent peer-audit record is a separation exemplar; it is not evidence for this terminal.

## THE STANDARD

Operator words, verbatim: “COPE CHECK DISPATCH RIGHT NOW” and “I don’t care what you fucking merge into the PR branch just get me my fucking decode uplift without touching the exactness gate how hard is this”. Hunt the footnote that does the void's job, stale number, wrong denominator, mechanism story told as measurement, label clearing a failure, hardware excuse, invented gate, regression named as a follow-up, self-graded pass, unsourced status, and skipped rollback. Attack items not listed here; the assertion list is the floor, never the fence. Named exclusions, asserted by the gatekeeper alone: frozen anchors, the exactness gate, vLLM, merge, deploy, database edit, and history rewrite.

## THE OUTPUT

Return a verdict card beginning VERDICT: HELD / WEAK / BROKEN / VOID. For every assertion give the source read this run, what it says, and whether it follows. List COPES FOUND, REFUTED BY EXAMPLE, THE GAP, and CHEAPEST NEXT TEST with expected outcomes. Recompute every quoted figure from absolutes and name its denominator. Bank the card at evidence/p13-1218/decode-floor/COPE-RUN-4748-20261228-CARD.md, push hosted first, re-read, push the bare mirror, re-read both, and record the card link in the run record. Do not open a pull request, wait for CI, poll a worker, or send inbox chat.

## THE EXIT

Read-only judgement audit: no compiles, builds, benchmark runs, model loads, GPU jobs, salvage restore, or source edits beyond the required card. Do not run full-tree Ruff; use narrow changed-file gates and report any full-tree result only with a base-versus-head comparison. The first command must resolve and print the live hosted and bare-mirror record tips and use that tip as the base. Do not rewrite history and do not merge, deploy, edit the database, or change vLLM. Use thinking_level=xhigh and limits.memory_max=24G; no wall_timeout. Leave the worktree clean and report format-check, persona-leak, line-wrap, worktree-cleanliness, ruff check, ruff format --check, and targeted tests.

gates: ruff check · ruff format --check · targeted tests
