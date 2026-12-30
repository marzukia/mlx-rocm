# RULING-4796 — run 4921 and run 4928 terminal adjudication

VERDICT: VOID WITH RERUN / EXECUTION-DEFECT / TERMINAL-FIDELITY. Run 4921 ended through salvage with no verdict. Run 4928's REVIEW-PASS is not a clean terminal because its output contains an unhandled Python exception and its verdict card is not tracked at the record tip. The evidence-chain findings remain findings, but no performance pass or merge-ready claim is created.

## Four-fetch evidence read this turn

- Actual diffs and commits: run 4921 reviewed the run-4917 evidence commit 9abc90f208f862c6834266e9e57c2fd03d0f6ca0; its output log records exit-143, salvage and no final verdict. Run 4928 reviewed 36de4c57f86c02c5d12346c1f967c39752fa10bf, whose only diff adds RULING-4795. Hosted GitHub and the bare mirror both resolve the record branch to 36de4c57, so neither terminal supplies a current clean head.
- Files at the branch tip: read the run-4917 card and RULING-4792, RULING-4795 at 36de4c57 and the current tree. No run-4928 verdict card is tracked at the tip; the peer card exists only in scratch. Run 4928's output also contains an unhandled Python exception.
- CI and checks: PR #23 remains open at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 with five SUCCESS and four SKIPPED checks, combined status pending and no link-check entry. The record and feature heads have zero check runs. A pending head status is not a green current-head gate.
- Numbers against the banked baseline: the board manifest has ten rows, all mixed_builds=true. The independently banked rerun recomputes candidate-versus-base 511-token decode changes of phi4-mini -0.014863%, gemma-4-e4b +10.798376% and nemotron-e4b +10.795154%, with five of seven faces negative and two divergent streams. Those are candidate/base changes, not current reference-anchor gains; the peer review's PASS covers only its evidence chain.

## Ruling

Runs 4921 and 4928 are VOID WITH RERUN / EXECUTION-DEFECT / TERMINAL-FIDELITY under C4, C6, C15, C17 and C22. RULING-4792 and RULING-4795 remain as previously ruled. Preserve all output, raw evidence, run rows and salvage. No merge, deploy, direct database edit, remote-history rewrite, anchor, gate, answer-key, precision or vLLM change is authorized. A fresh review requires the current hosted record base, a faithful terminal, a tracked verdict card, a working targeted-test environment and visible cross-agent records.

## Provenance

Sources read this turn: the run-4921 and run-4928 output logs and handoffs, actual commits and diffs, files at the reviewed and current tips, hosted and mirror refs, PR #23 and commit check/status APIs, the banked board manifest, RULING-4792, RULING-4795 and the run-4917 card. Cope classes checked: stale head, execution defect, missing tracked card, pending CI, wrong denominator, unsourced status and exactness preservation.
