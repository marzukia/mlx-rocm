# RULING-4801 — run 4929 terminal adjudication

VERDICT: VOID WITH RERUN / EXECUTION-DEFECT / TERMINAL-FIDELITY / STALE-HEAD / COUNT-MISMATCH. Cancel-80 does not make the terminal clean. The remote driver remains active with no DONE stamp, final collection is pending, and no final analysis or delivered gates exist. RULING-4800 controls remain in force.

## Four-fetch evidence read this turn

- Actual diff and commit: launch head 11ccf6a778b4c1c3a1da97b637dedb93f2080033 adds only the next ROI brief; current record tip a0370396226782bfe9e195a166a902ac9696d660 adds RULING-4800. Run 4929's worktree is at 11ccf6a7, but both Neon build trees resolve to 5482b14714be8f936639cb79a346bd7ba5f6a1dc and carry uncommitted decode_battery.py edits; the candidate also has a qmm.hip edit. The API row is not visible to my credential; the terminal card reports cancelled/cancel-80.
- Files at the branch tip: no run-4929 verdict card or finalized analysis is tracked at the record tip. The salvage ref contains only salvage.tar, which is readable. The terminal card and wrapper output record exit-143+stop-signal and failed exit-code; the remote driver log has no DONE line.
- CI and checks: PR #23 remains open at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 with five SUCCESS and four SKIPPED checks, combined status pending and no link-check entry. The launch and current record heads have zero check runs and pending statuses. API gate_results is null in the terminal card and is not independently re-derived.
- Numbers against the banked baseline: the board manifest has ten rows, all mixed_builds=true. At the 2026-12-30T15:49:19Z source read, the driver log had nine battery completion lines and 135 speculative completion lines; raw output contained 70 window-A JSON files, 67 battery JSON files, 135 speculative JSON files and 335 total JSON files, totaling 7519272503 bytes. These are snapshot counts, not final counts. The terminal card's earlier snapshot was windowA=70, battery=66, MTP=135, all_json=334 and output bytes=7421816944. No final matched-build percentage is accepted.

## Ruling

Run 4929's terminal is VOID WITH RERUN / EXECUTION-DEFECT / TERMINAL-FIDELITY / STALE-HEAD / COUNT-MISMATCH under C4, C6, C15, C17 and C22. Preserve the active driver, raw payloads, salvage and all run rows. Do not launch a duplicate or a new cope-check dispatch until the provenance items are resolved or explicitly op-parked. A faithful terminal requires matching build-tree head and diff, a driver DONE stamp, final analysis, delivered gate results and a corrected requested-n definition. No merge, deploy, direct database edit, remote-history rewrite, anchor, gate, answer-key, precision, hardware, board or vLLM change is authorized.

## Provenance

Sources read this turn: the fleet message and terminal card, the run-4929 API response, wrapper output and handoff, launch and current commits and diffs, hosted and mirror refs, PR #23 and commit check/status APIs, the salvage tree, the Neon driver log, test logs and file and byte counts, the banked board manifest and RULING-4800. Cope classes checked: execution defect, terminal fidelity, stale head, count mismatch, missing final analysis, missing delivered gates, unsourced status and pending CI.
