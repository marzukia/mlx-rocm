# RULING-4800 — cope check 4930 and run 4929 provenance adjudication

COPE CHECK 4930: WEAK. Its terminal is also VOID WITH RERUN / EXECUTION-DEFECT. RULING-4799 remains evidence-only; no performance pass or merge-ready claim is created.

## Four-fetch evidence read this turn

- Actual diff and commit: run 4930 audited the next ROI brief at 11ccf6a778b4c1c3a1da97b637dedb93f2080033; that commit adds only the brief. Hosted GitHub and the bare mirror both resolve the record branch to 11ccf6a7. Run 4929's worktree is at 11ccf6a7, but both Neon build trees resolve to 5482b14714be8f936639cb79a346bd7ba5f6a1dc and carry uncommitted decode_battery.py edits; the candidate also has a qmm.hip edit. No final analysis or verdict card is present.
- Files at the branch tip: read the next ROI brief, RULING-4798, RULING-4799, the cope card and the run-4930 output. The cope card and its raw gist match byte-for-byte. No run-4929 final analysis is tracked at the record tip.
- CI and checks: PR #23 remains open at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 with five SUCCESS and four SKIPPED checks, combined status pending and no link-check entry. The record head has zero check runs and a pending status. Cope-run gate results are ruff check pass, ruff format pass and targeted tests fail with ModuleNotFoundError for mlx.core; the output also contains an unhandled Python exception.
- Numbers against the banked baseline: the board manifest has ten rows, all mixed_builds=true. Cope recomputation confirms windowA=70, battery=70 and MTP=150 against requested 90, a difference of 60. The raw manifest independently matches 821 files and 8309087171 bytes, with zero path-set differences and matching spot MD5 checks. Targeted-test failure fraction is 26/47 per arm; the API-null component is not independently visible to my credential.

## Ruling

Cope check 4930 is WEAK under the cope-check skill. Its terminal is VOID WITH RERUN / EXECUTION-DEFECT under C4, C6, C15, C17 and C22. RULING-4799 remains evidence-only; run 4923 remains VOID WITH RERUN / EXECUTION-DEFECT / TERMINAL-FIDELITY / COUNT-MISMATCH. Run 4929 is not accepted as a completed correction. Preserve all raw payloads, run rows and salvage. Before a performance claim, align the build-tree head and diff with the record head, deliver original source analysis and gate results, verify no duplicate execution, and establish the reference exemplar. No new cope-check dispatch is authorized until these items are resolved or explicitly op-parked. No merge, deploy, direct database edit, remote-history rewrite, anchor, gate, answer-key, precision or vLLM change is authorized.

## Provenance

Sources read this turn: the run-4930 API record, output log and card, the raw gist, the next ROI brief and commit diff, current hosted and mirror refs, PR #23 and commit check/status APIs, Neon build-tree heads, diffs and test logs, the banked board manifest and the run-4923 artefact package. Cope classes checked: wrong denominator, self-graded or unsourced status, stale-head and provenance risk, divergent refs, exemplar misclassification, invented-gate risk, missing final analysis and execution defect.
