# Independent audit brief — RULING-4727

## THE QUESTION

Does RULING-4727 correctly adjudicate the replacement decode-uplift cope check and the current peer-review and audit terminals without inventing a gate or losing the pull-request hold?

## ASSERTIONS

1. The operator order at evidence/p13-1218/operator-orders/2026-12-28-decode-uplift-exactness.md supplies the scope and the decode-uplift-without-exactness-change requirement, with message ids 1586963847535919207 and 1586964027999780896. Source: that artifact and RULING-4727's provenance section.
2. The replacement cope check remains WEAK rather than a clean pass. Sources: the run 4724 and run 4727 cards and RULING-4718 through RULING-4726; re-derive the terminal and provenance findings rather than accepting the labels.
3. Run 4742 posted public comment 8146155186 with FAIL / HOLD at pull-request head 1aea7c32ca6caf222461c09082c18c3a3a0e1d02, but its own context-threshold handoff and missing final summary do not provide a clean terminal. Sources: the public comment, the run 4742 handoff and session evidence, and the run record where visible to the reviewer.
4. Run 4743 ended unclean after a memory stop at the 12G cap, with no verdict or gate results and a preserved salvage ref. Sources: GET /api/fleet/runs/4743, its output log, and refs/heads/fleetwork-salvage/4743.
5. Run 4746 failed during prepare with bare fetch fsck timeout 354 seconds and executed no audit. Sources: GET /api/fleet/runs/4746 and its terminal record fields.
6. The pull-request diff, tip archive, CI surfaces, and banked numbers support HOLD, not merge readiness. Sources: the exact base and head commits, a fresh archive and MD5SUMS, the GitHub check-run, status, check-suite, Actions, review, and open-pull-request APIs, the raw analysis, frozen pins, and the record board manifest. Recompute every figure and name its denominator.

## THE EXEMPLARS

- Known-good base a68409628a769bb6d9ee3f14f82cfd6a63b69f55 and the frozen reference anchors at harness/pins/llama-anchors-9070xt-1209.json are comparison facts, not new measurements.
- The banked raw arm records and analysis-v5.json are the measurement exemplar; the record board manifest is the separate board denominator.
- The public peer-review comment is the verdict-surface exemplar; it is not proof of a clean terminal record.

## THE STANDARD

Operator words, verbatim: “I don’t care what you fucking merge into the PR branch just get me my fucking decode uplift without touching the exactness gate how hard is this” and “Llama cpp can do it so fucking figure it out”. The scope order also says “What the fuck are you talking about I’m not changing my scope” and “COPE CHECK DISPATCH RIGHT NOW”. Hunt the footnote that does the void's job, stale number, wrong denominator, mechanism story told as measurement, label clearing a failure, hardware excuse, invented gate, regression named as a follow-up, self-graded pass, unsourced status, and skipped rollback. Attack items not listed here; the assertion list is the floor, never the fence. Named exclusions, asserted by the gatekeeper alone: frozen anchors, the exactness gate, vLLM, merge, deploy, database edit, and history rewrite.

## THE OUTPUT

Return a verdict card beginning VERDICT: HELD / WEAK / BROKEN / VOID. For every assertion give the source read this run, what it says, and whether it follows. List COPES FOUND, REFUTED BY EXAMPLE, THE GAP, and CHEAPEST NEXT TEST with expected outcomes. Recompute every quoted figure from absolutes and name its denominator. Bank the card at evidence/p13-1218/decode-floor/COPE-DECODE-UPLIFT-TERMINAL-20261228-CARD.md, push hosted first, re-read, push the bare mirror, re-read both, and record the card link in the run record. Do not open a pull request, wait for CI, poll a worker, or send inbox chat.

## THE EXIT

Read-only judgement audit: no compiles, builds, benchmark runs, model loads, GPU jobs, or source edits beyond the required card. The first command must resolve and print the live hosted and bare-mirror record tips and use that tip as the base. Use narrow changed-file gates and report full-tree failures only with a base-versus-head comparison. Do not rewrite history and do not merge, deploy, edit the database, or change vLLM. Use thinking_level=xhigh and memory_max=16G; no wall_timeout. Leave the worktree clean and report format-check, persona-leak, line-wrap, worktree-cleanliness, ruff check, ruff format --check, and targeted tests.

gates: ruff check · ruff format --check · targeted tests
