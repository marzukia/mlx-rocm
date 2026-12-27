# Decode-floor gate status

## 80% floor

**FAIL: 2 of 7 faces pass.** `llama31-8b` and `mistral-7b` pass on the published lane ruler. `gemma-4-e4b`, `nemotron-e4b`, `qwen35-4b`, `llama32-3b`, and `phi4-mini` remain under the 80% line.

The universal paired-3-SE claim is false. `llama32-3b` has `+1.469568349 ms` against `1.393507277 ms` 3-SE; `mistral-7b` has `+8.514428822 ms` against `8.246617150 ms` 3-SE. See `battery7/COPE-4652-ADDENDUM.md` and Cloudy RULING-4644.

## Score gate

**OPEN.** All 42 battery7 result JSONs have `stream_bank_match=false`; `rc=0` does not clear the score gate. The separate GATE0b rerun passes both output gates with `valid=true` and `stream_bank_match=true`, but it does not clear the battery7 score gate. See `gate0b-rerun/REPORT.md`.

## n/10 manifest

**PASS: 10/10 rows.** `scripts/board_manifest_check.py` recomputes all percentages and anchors and reports zero digested-but-untracked files. The three MTP rows remain labelled older measurements; this is structural provenance validation, not a current MTP decode-floor pass.

## Record checks

- Authored PR #23 diff: zero identifier hits, zero line-wrap hits, clean diff check.
- New GATE0b and partial-screen banks: zero identifier hits after scrub; line-wrap checks pass.
- Worktree: clean at the banked floor ref.

## Open delivery item

PR #23 remains open. The floor branch is on the bare mirror; hosted GitHub has no floor ref. PR #23 must be updated before the run can end.
