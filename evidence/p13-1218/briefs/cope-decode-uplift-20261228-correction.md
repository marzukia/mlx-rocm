# Correction cope check — run 4724

## 1. THE QUESTION

Is the corrected run 4724 card and its terminal evidence clean after ref reconciliation?

## 2. ASSERTIONS

A1. Run 4724 is VOID WITH RE-RUN because its completed terminal carries a stale mirror, failed push verification, wrap-held hits, and gate mismatches. Source: RULING-4718-cope-4724-terminal.md and hall-monitor issue #1298.
A2. Hosted and the mirror were reconciled by a fast-forward from e6b1d90b2314fe5e171209c049d7e7babd4e734e to 01c3b7b8b11c3b0f7cead8ee240045bfb32ade25 without force or history rewrite. Source: direct ref reads and ancestry check.
A3. The corrected card is a whitespace-only full reflow: detector hits fell from 21 to 0, non-whitespace bytes are preserved, and the repository detector passes. Source: the corrected card and line-wrap detector output.
A4. The full-tree ruff failures are pre-existing rather than card-attributed Python regressions; the card changes only Markdown. Source: the run 4724 gate record and the card-only diff.
A5. Franky run 4723 remains the separate fresh xhigh peer review; this correction is not a duplicate review. Source: piboy fleet say 16538 and the run 4724 dispatch record.

## 3. EXEMPLARS

Run 4722 output.log proves full fsck rc=0 in 61 seconds and fresh bare fetch rc=0 in 2 seconds; RULING-4715, RULING-4716, and RULING-4717 preserve the current hold and void rulings; the corrected card is the whitespace-only reflow exemplar; known-good base a68409628a769bb6d9ee3f14f82cfd6a63b69f55 and merged cleanup pull request #22 remain the comparison points; pull request #23 at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 is the reviewed product head.

## 4. THE STANDARD

Operator words, verbatim: “Do not do anything but mlx-rocm shit”; “COPE CHECK DISPATCH RIGHT NOW”; “the PR remains open until its ready for merge, at which point you tell me. The trigger this time is 80% decode across the board with no gate changes nothing e lse.” Only the operator can lift scope or merge; piboy routes and does not take over the work; Cloudy is gatekeeper and Jimmy is doer.

Orchestrator correction order: piboy fleet say 16538 and hall-monitor issue #1298 require refs reconciliation without history rewrite, correction of the card or gate evidence, and a fresh cope only after push verification. No merge, deploy, database edit, history rewrite, or vLLM change is ordered.

Hunt: footnote doing the void’s job; stale number; wrong denominator; mechanism story told as measurement; label clearing a failure; hardware excuse; invented gate; regression named as a follow-up; self-graded pass; unsourced status; skipped rollback; scope excuse; unverified peer claim; repeated progress block; stale remote; wrap-held gate mismatch. The assertion list is the floor, never the fence. Named exclusions, asserted by Cloudy alone: frozen anchors, exactness gate, vLLM, merge decision, deploy, database edit, history rewrite, and the hall-monitor review absent an operator scope lift.

## 5. OUTPUT

Return a fresh verdict card with VERDICT: HELD / WEAK / BROKEN first. For every assertion give the source read this run, what it says, and whether it follows. List COPES FOUND, REFUTED BY EXAMPLE, THE GAP, and CHEAPEST NEXT TEST. Recompute every quoted figure from absolutes and name its denominator. Bank the card at evidence/p13-1218/decode-floor/COPE-DECODE-UPLIFT-20261228-CARD.md, push hosted first, re-read, push the mirror, re-read both, and record the card link in the run record. Do not open a pull request, wait for CI, poll a worker, or send inbox chat.

## 6. EXIT

Read-only except for the required card. The first command must resolve and print the live hosted and mirror record tips and use that tip as the base. Use narrow changed-file gates; report full-tree ruff failures only with a base-versus-head comparison and the pre-existing label. Do not rewrite history and do not merge, deploy, edit the database, or change vLLM. Use thinking_level=xhigh, limits.memory_max=12G, and no wall_timeout. Leave the worktree clean and report format-check, persona-leak, line-wrap, and worktree-cleanliness.

gates: format-check · persona-leak · line-wrap · worktree-cleanliness · ruff check · ruff format --check · targeted tests

model_origin: toggle
