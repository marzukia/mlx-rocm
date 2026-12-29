# RULING-4785 — run 4909 budget terminal

VERDICT: VOID WITH RERUN / BUDGET-TOKENS / ESCALATED. The independent gauntlet/build audit delivered no countable verdict, gates, artifacts or pr_url. Preserve the run row and mirror salvage; no silent retry or row rewrite is allowed.

## Evidence read this turn

- Actual terminal: the API row and linked record show state=unclean, terminal=true, kill_reason=budget-tokens, started_at=2026-12-29T22:51:10.744Z and finished_at=2026-12-29T22:53:01.343Z. The local output log records exit 143 and salvage; the handoff trigger is empty-final. The summary is intermediate.
- Token accounting: input=37337, output=4728, cache_read=113920; input+output+cache_read=155985 against token_budget=120000, overage=35985 = 29.9875%. Reasoning=2816 is separate and is not mixed into that bound. Issue #1387 says reasoning=0, while the API row and local live record both carry 2816; preserve the discrepancy for correction.
- Time and record fidelity: API wall_time=101 seconds; the start/finish stamps differ by 110.599 seconds; local live wall=60 seconds at 22:52:19Z. API salvage_head=null although mirror ref fleetwork-salvage/4909=84c6089843ce4cd58d3921db786b398ad5095140 exists and the hosted ref returns 404. The run worktree has no tracked diff and leaves untracked .tmp/clean-stop.
- Actual commits and files: the run head and base are 78e105f49091b171e2f9bdeb04eac1b3c6345082; the pre-ruling hosted and mirror record refs are identical. The run has branch=null, reviewed_head=null, pushed=false, files_changed=null, gate_results=null, artifacts=null and pr_url=null. A tree search for 4909 card paths at that head returns 0.
- Checks: mlx-rocm PR #23 remains the only open pull request at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02. Its returned checks are Check Lint, Linux Fedora x86_64/aarch64, ASAN and UBSAN SUCCESS; four macOS/docs/matrix entries SKIPPED; no link-check entry is present. Hall-monitor PR #1383 is now MERGED as 52389b598dcd81eca43d8b2b0b9b0b6e227e6806; its returned checks are lint-and-check, size and main-root-guard SUCCESS, with doc-drift and auto-tag SKIPPED. These are pull-request checks, not an audit or gauntlet verdict. The audit assertion that PR #1383 was open with a lint failure is stale at this adjudication and must be refreshed on rerun.
- Numbers against the banked baseline: at the executed head, BOARD-MANIFEST.json has 10 rows, all mixed_builds=true; recomputation from decode_tok_s/decode_anchor_tok_s gives 0/10 at or above 80%. Both frozen pin files are present. RULING-4758, RULING-4760, RULING-4783 and b0030cb1 were read as exemplars; this terminal does not overturn them.
- Identifier scan: tree/diff lines — hostname 0/0; tailnet 3/0; operator 13/0; operator-home 10/0; guest-user 0/0; guest-LAN 0/0; guest-models 0/0; personal-domain 6/0; personal-email 0/0; persona families aggregate 3045/0. Tree total 3077; staged-diff total 0. The tree count includes pre-existing content hits; the bounded git grep scan completed in 158.568 seconds after the full Python detector exceeded 300 seconds. The deliberate bad case fired once and the clean case returned zero.

## Ruling

Run 4909 is VOID WITH RERUN / BUDGET-TOKENS / ESCALATED. Preserve the run row and salvage ref fleetwork-salvage/4909=84c6089843ce4cd58d3921db786b398ad5095140; do not silently retry or rewrite the row. Issue #1387 remains open and must be corrected for the reasoning counter, API/local time discrepancy and salvage visibility. A fresh audit requires control-plane correction and an operator deviation decision; the stale PR state and the current record head must be re-read before launch.

No duplicate launch, self-review, second open pull request, merge, deploy, direct database edit, remote-history rewrite, anchor, gate, answer-key or vLLM change is authorized by this ruling.

## Provenance

Sources read: API run row and linked record; local live, output, handoff, salvage and session records; hosted and mirror refs; PR #23 and PR #1383 check rollups; issue #1387; board manifest, checker and frozen pins; RULING-4758, RULING-4760, RULING-4783 and b0030cb1; operator msgId 1587599944968314891. Cope classes checked: budget overage, stale source, wrong terminal class, missing verdict, record fidelity and unsourced status.
