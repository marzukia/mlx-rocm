# RULING-4797 — run 4923 terminal adjudication

VERDICT: VOID WITH RERUN / EXECUTION-DEFECT / TERMINAL-FIDELITY. The wrapper ended through salvage while the driver was still active. No final performance claim is accepted; the existing driver may continue without a duplicate launch.

## Four-fetch evidence read this turn

- Actual diff and commit: launch head 5482b14714be8f936639cb79a346bd7ba5f6a1dc changes only the operator-order and clean-run brief file. Hosted GitHub and the bare mirror both resolve the record branch to 0e5313d4671650a1d86fbcc5003808f2164db16d; the run worktree remains at 5482b147, so its terminal head is not current.
- Files at the branch tip: no run-4923 verdict card or finalized manifest is tracked at the launch or current tip. The salvage ref contains only salvage.tar. The output log records exit-143+stop-signal and failed exit-code, with no gates or final verdict.
- CI and checks: PR #23 remains open at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 with five SUCCESS and four SKIPPED checks, combined status pending and no link-check entry. The launch and current record heads have zero check runs and pending statuses.
- Numbers against the banked baseline: the current board manifest has ten rows, all mixed_builds=true. At the 2026-12-30T10:15:37Z source read, the driver log had ten battery completion lines, 70 window-A JSON files, 70 battery JSON files and 145 speculative JSON files; the final speculative leg was still active. These are driver-log and file counts, not performance measurements, and no finalized matched-build percentage is accepted.

## Ruling

Run 4923's terminal is VOID WITH RERUN / EXECUTION-DEFECT / TERMINAL-FIDELITY under C4, C6, C15, C17 and C22. Preserve the active driver, raw payloads, salvage and all run rows. Do not launch a duplicate; the existing driver is the continuation. A faithful terminal requires driver START and DONE stamps, a final manifest, gate results and a count of surviving results against requested n. No merge, deploy, direct database edit, remote-history rewrite, anchor, gate, answer-key, precision or vLLM change is authorized.

## Provenance

Sources read this turn: the run-4923 output log and handoff, the launch commit and diff, files at the launch and current tips, hosted and mirror refs, PR #23 and commit check/status APIs, the banked board manifest, the salvage tree and the Neon driver log and file counts. Cope classes checked: stale head, execution defect, missing tracked card, pending CI, wrong denominator, unsourced status and terminal fidelity.
