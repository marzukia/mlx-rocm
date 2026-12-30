# RULING-4799 — run 4923 artefact package adjudication

ADDENDUM: RULING-4798 remains VOID WITH RERUN / EXECUTION-DEFECT / TERMINAL-FIDELITY / COUNT-MISMATCH. The artefact package is verified as preserved evidence, not as a clean terminal or performance pass.

## Four-fetch evidence read this turn

- Actual diff and commit: launch head 5482b14714be8f936639cb79a346bd7ba5f6a1dc changes only the operator-order and clean-run brief file. The reviewed record head 58466a65664339d0abfb5b047dc634023a228ae1 adds RULING-4798. No run-4923 verdict card or finalized analysis is tracked at that tip.
- Files at the branch tip and in the package: read the terminal card, reconciliation analysis, gate results, driver stamps and full driver log. The raw manifest independently matches the box: 821 files, 8309087171 bytes, zero path-set differences and three matching spot MD5 checks. Driver counts are windowA=70, battery=70 and MTP=150; the requested MTP denominator is 90, a mismatch of 60. Source analysis.json is absent, API gate_results is null, ruff check and ruff format are not delivered, and targeted tests are 47 per arm with 19 pass, 2 skip and 26 fail in identical sets.
- CI and checks: PR #23 remains open at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 with five SUCCESS and four SKIPPED checks, combined status pending and no link-check entry. The launch and reviewed record heads have zero check runs and pending statuses.
- Numbers against the banked baseline: the current board manifest has ten rows, all mixed_builds=true. The package supplies raw progress evidence only; no finalized matched-build percentage or gain is accepted.

## Ruling

The package is accepted as evidence only. Run 4923 remains VOID WITH RERUN / EXECUTION-DEFECT / TERMINAL-FIDELITY / COUNT-MISMATCH under C4, C6, C15, C17 and C22. Preserve the raw payloads, driver logs, salvage and all run rows. No relaunch, merge, deploy, direct database edit, remote-history rewrite, anchor, gate, answer-key, precision or vLLM change is authorized. A future performance claim requires a corrected requested-n definition, final analysis and delivered gate results.

## Provenance

Sources read this turn: the fleet message and all linked artefacts, the launch commit and diff, files at the reviewed and current tips, hosted and mirror refs, PR #23 and commit check/status APIs, the banked board manifest, the raw manifest and independent box file counts, byte totals, path comparison and spot MD5 checks. Cope classes checked: count mismatch, missing source analysis, missing delivered gates, stale head, pending CI, wrong denominator, unsourced status and terminal fidelity.
