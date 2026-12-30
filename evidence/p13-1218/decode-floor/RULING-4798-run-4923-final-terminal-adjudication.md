# RULING-4798 — run 4923 final terminal adjudication

VERDICT: VOID WITH RERUN / EXECUTION-DEFECT / TERMINAL-FIDELITY / COUNT-MISMATCH. The driver reached DONE, but its own count line reports mtp=150/90, no analysis.json or final verdict card exists, and the wrapper had already ended through salvage. No performance pass is accepted.

## Four-fetch evidence read this turn

- Actual diff and commit: launch head 5482b14714be8f936639cb79a346bd7ba5f6a1dc changes only the operator-order and clean-run brief file. Hosted GitHub and the bare mirror both resolve the record branch to d5a2ded434072cdee067ee32fef7f71d4fc1c1ac; the run worktree remains at 5482b147, so its terminal head is not current.
- Files at the branch tip: no run-4923 verdict card, analysis.json or finalized manifest is tracked at the launch or current tip. The salvage ref contains only salvage.tar. The wrapper output records exit-143+stop-signal and failed exit-code. The Neon driver log records DONE at 2026-12-30T10:17:03Z and the count line windowA=70/70, battery=70/70, mtp=150/90; analysis.json is absent.
- CI and checks: PR #23 remains open at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 with five SUCCESS and four SKIPPED checks, combined status pending and no link-check entry. The launch and current record heads have zero check runs and pending statuses.
- Numbers against the banked baseline: the current board manifest has ten rows, all mixed_builds=true. The driver-log and file counts are progress evidence only: ten battery completion lines, 70 window-A JSON files, 70 battery JSON files and 150 speculative JSON files. The requested-n mismatch is 150 against 90, so no finalized matched-build percentage or gain is accepted.

## Ruling

Run 4923's final terminal is VOID WITH RERUN / EXECUTION-DEFECT / TERMINAL-FIDELITY / COUNT-MISMATCH under C4, C6, C15, C17 and C22. Preserve the raw payloads, driver log, salvage and all run rows. Do not launch a duplicate until the requested-n definition and finalization path are corrected. A faithful terminal requires driver START and DONE stamps, a final manifest, gate results and a count of surviving results against the corrected requested n. No merge, deploy, direct database edit, remote-history rewrite, anchor, gate, answer-key, precision or vLLM change is authorized.

## Provenance

Sources read this turn: the run-4923 output log and handoff, the launch commit and diff, files at the launch and current tips, hosted and mirror refs, PR #23 and commit check/status APIs, the banked board manifest, the salvage tree, the Neon driver log, finalizer and file counts. Cope classes checked: count mismatch, missing final analysis, stale head, execution defect, pending CI, wrong denominator, unsourced status and terminal fidelity.
