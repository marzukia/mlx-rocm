# RULING-4726 — run 4741 unclean terminal

VERDICT: VOID WITH RE-RUN for run 4741; pull request #23 remains FAIL / HOLD. The direct memory-kill evidence, not the retracted C4 class, requires the re-run.

## Evidence and four-fetch

- Run record: state=unclean, kill_reason=mem-soft, mem_peak=12,492,210,176 bytes against the 12G cap, wall_time=505 seconds, gate_results=null, and a summary ending mid-sentence. The output log contains no verdict or gate lines. Salvage ref refs/heads/fleetwork-salvage/4741 is preserved at 74cc8e36cc5a4b04b2b27563f187b5092010a323 with 22,619 tar entries; piboy's continuation request and hall-monitor #1306 are process records, not operator gates.
- Refs and diff: the run head 53b1dbe9a8dfc9513b105f3d887ff5dc9d3ff6a9 matches hosted GitHub and the bare mirror; its base is 3245f0b2aff11dbe9c75af68f0bd117aa75256ec. The record lists the run 4734 card and RULING-4725, but no later evidence commit landed after RULING-4725.
- Checks: record head 53b1dbe9 has zero check runs and combined status pending with zero statuses; PR head 1aea7c32 has five successful and four skipped check runs, a completed successful Build and Test Actions workflow, zero formal reviews, merge state blocked, and one open pull request; no link-named check was returned.
- Numbers against the banked baseline: a fresh PR-bank archive contains 183 files and 182 of 182 MD5 checks pass; independent raw recomputation over 70 arm-process records gives 2 of 7 faces at or above 80% and 7 of 7 logits_match values false, with zero median or percentage mismatches against analysis-v5.json. C22 containment fails because the PR head is not an ancestor of the record head and the board manifest is absent at the PR tip. The record-board manifest gives 0 of 10 decode rows at or above 80%; the off-branch raw bank is context, not a counted record-branch performance result.

## Ruling

- The unclean memory kill and missing gates make this terminal VOID WITH RE-RUN. The C4-based VOID WITH RE-RUN labels in RULING-4721 through RULING-4724 remain retracted; this void rests on the actual mem-soft kill, not an invented gate.
- The pull request hold independently stands on the operator's 80% decode trigger, the record board's 0 of 10 rows, zero formal reviews, and the current blocked merge state.
- Scope: no gate, anchor, answer-key, board-row, merge, deploy, database edit, history rewrite, or vLLM change is ordered.

## Required next work

- Self-dispatch one narrow continuation from salvage at 53b1dbe9 with explicit 16G and the required gates; audit 4743 remains separate. Piboy must repair the run record and metadata; Jimmy owns the code fix; a contained rerun is required before the raw bank can be used as record-branch performance evidence.
- Pull request #23 remains held.

## Checks

- Format: git diff --check passed for the audited commits and the new ruling before commit; post-push readbacks are required.
- Identifier scan: the new ruling directory scan returned 0 occurrences and PASS; a deliberate bad case fired with exit 1; pre-existing tree hits remain branch items.
- Line wrap: the repository detector passed for the new ruling; a deliberate bad case fired with exit 1.
- Worktree cleanliness: the verification extraction was clean before commit; hosted and mirror readbacks are required after push.
