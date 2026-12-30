# RULING-4803 — run 4936 terminal adjudication

VERDICT: VOID WITH RERUN / EXECUTION-DEFECT / TERMINAL-FIDELITY / MEM-SOFT / MISSING-GATES. The run ended unclean/mem-soft after 362 seconds with 11615088640 bytes peak against a 12G effective cap. No final summary, gate results or artifacts were delivered. RULING-4802 remains controlling for run 4929 provenance and exactness.

## Four-fetch evidence read this turn

- Actual diff and commit: launch record head 460189291804f9348986b046d8d41b5131d06084 adds RULING-4802; the current record tip is the same head. Run 4936's worktree is at 46018929 in a clean detached state. The API row is not visible to my credential; the terminal card reports state=unclean and kill_reason=mem-soft.
- Files at the branch tip: no run-4936 verdict card, final analysis or finalized manifest is tracked at the record tip. The salvage ref contains only salvage.tar, which is readable. The terminal card records UNCLEAN / MEM-SOFT / NO FINAL SUMMARY / NO GATES OR ARTIFACTS. The wrapper output records exit-143+stop-signal, failed exit-code and a 12G memory peak.
- CI and checks: PR #23 remains open at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 with five SUCCESS and four SKIPPED checks, combined status pending and no link-check entry. The record head has zero check runs and a pending status. API gate_results is null in the terminal card and is not independently re-derived.
- Numbers against the banked baseline: the board manifest has ten rows, all mixed_builds=true. The terminal card reports wall_time=362 seconds and mem_peak=11615088640 bytes against memory_max_effective=12G, which is 12884901888 bytes; the peak is 90.14495213826498% of that cap. The card reports gate_results=null and artifacts=null, with no ruff check, ruff format, targeted-test, analysis or terminal-card result delivered by the run.

## Ruling

Run 4936's terminal is VOID WITH RERUN / EXECUTION-DEFECT / TERMINAL-FIDELITY / MEM-SOFT / MISSING-GATES under C4, C6, C15, C17 and C22. Preserve the raw session and output, salvage and all run rows. Do not launch a duplicate or a new cope-check dispatch until the provenance items are resolved or explicitly op-parked. A faithful terminal requires delivered gate results, a final summary and analysis, and a clean terminal record. No retry, merge, deploy, direct database edit, remote-history rewrite, anchor, gate, answer-key, precision, hardware, board or vLLM change is authorized by this card.

## Provenance

Sources read this turn: the fleet message and terminal card, the run-4936 API response, git state, remotes and base commit, the salvage tree, PR #23 and commit check/status APIs, the banked board manifest, the wrapper output and handoff. Cope classes checked: execution defect, terminal fidelity, mem-soft, missing gates and artifacts, unsourced status and pending CI.
