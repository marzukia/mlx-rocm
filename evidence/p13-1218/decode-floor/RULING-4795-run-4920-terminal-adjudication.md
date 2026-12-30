# RULING-4795 — run 4920 terminal adjudication

VERDICT: VOID WITH RERUN / EXECUTION-DEFECT / TERMINAL-FIDELITY / STALE-HEAD. The peer's CONFIRMED review preserves RULING-4791 as held, but it is not a clean current-terminal pass. No performance pass or merge-ready claim is created.

## Four-fetch evidence read this turn

- Actual diff and commit: run 4920 reviewed 2e8222115e3ceab28ee22cf4f3e1a3c3322a5602; that commit changes only evidence/p13-1218/decode-floor/COPE-PLAN-4919-20261230-CARD.md. Hosted GitHub and the bare mirror both resolve candidate/r242-repeat-control to 5482b14714be8f936639cb79a346bd7ba5f6a1dc, so the reviewed head is stale.
- Files at the branch tip: read RULING-4791 and the plan card at 2e822211 and the current tree at 5482b147. No run-4920 verdict card is tracked at the current tip. The output log contains two unhandled Python exceptions, targeted tests fail with ModuleNotFoundError for mlx.core, and cross-agent terminal visibility remains UNVERIFIED.
- CI and checks: PR #23 remains open at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 with zero reviews, five SUCCESS and four SKIPPED checks, combined status pending and no link-check entry. The reviewed record head, feature head and current record head each have zero check runs.
- Numbers against the banked baseline: the board manifest at 2e822211 has ten rows, all mixed_builds=true. The independently banked rerun recomputes candidate-versus-base 511-token decode changes of phi4-mini -0.014863%, gemma-4-e4b +10.798376% and nemotron-e4b +10.795154%, with five of seven faces negative and two divergent streams. Those are candidate/base changes, not current reference-anchor gains; the review's older cross-build ratios do not supply a current matched-build result.

## Ruling

Run 4920 is VOID WITH RERUN / EXECUTION-DEFECT / TERMINAL-FIDELITY / STALE-HEAD under C4, C6, C15, C17 and C22. RULING-4791 remains VOID WITH RERUN / CROSS-BUILD / TERMINAL-FIDELITY / ESCALATED. Preserve the output, raw evidence, run rows and salvage. No merge, deploy, direct database edit, remote-history rewrite, anchor, gate, answer-key, precision or vLLM change is authorized. A fresh review requires the current hosted record base, a faithful terminal, a working targeted-test environment and visible cross-agent records.

## Provenance

Sources read this turn: the run-4920 output log and handoff, the actual commit and diff, files at 2e822211 and 5482b147, hosted and mirror refs, PR #23 and commit check/status APIs, the banked board manifest, RULING-4791, RULING-4792 and the run-4917 card. Cope classes checked: stale head, execution defect, terminal fidelity, cross-build comparison, wrong denominator, unsourced status, missing terminal card and exactness preservation.
