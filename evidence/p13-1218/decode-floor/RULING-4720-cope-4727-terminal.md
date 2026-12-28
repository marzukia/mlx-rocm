# RULING-4720 — cope run 4727 terminal

VERDICT: FAIL-with-findings / HOLD for pull request #23; run 4727 is a WEAK audit with findings, not a clean cope pass. No new execution-defect VOID is ordered. The specific defects from hall-monitor issue #1298 are repaired, and the full-tree ruff failures are proven pre-existing branch items rather than card-attributed regressions.

## Provenance and four-fetch

- Sources: run 4727 terminal card v2F6sdTvItp1, the run 4727 API record and output log, direct hosted and mirror reads, the card blobs, and fresh repository checks at 2026-12-28T08:43Z.
- Actual diff and commit: the interval from e0501680133cb5c01319ae78718b3c8892fd7ed2 to 83ec7a7f0aa39020d9104d61637e36218c4ca94e contains the correction brief, RULING-4719, and the verdict card. The immediate 83ec7a7f commit changes only the card, with 23 insertions and 131 deletions; no product code or gate file changes.
- Tip files and integrity: hosted and the mirror both resolve to 83ec7a7f0aa39020d9104d61637e36218c4ca94e. The current card has 43 lines and zero detector hits. Historical blob checks independently reproduce 178 lines with 27 hits, 172 lines with 21 hits, and 151 lines with zero hits; the first three blobs preserve 8,722 non-whitespace bytes, while the new condensed verdict card has 6,973. The corrected-card identifier scan returns 0 and git diff --check passes.
- Checks at the product head: pull request #23 remains open at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 with five successful checks, four skipped, zero in progress, combined status pending with zero statuses, formal reviews=0, and merge state BLOCKED. The run record has push_verified=true and wrap_held=false; its pr_url_gap is expected under the explicit no-PR cope brief and is escalated as a control-plane metadata anomaly, not a product-code defect.
- Numbers against the banked baseline: independent recomputation gives 2 of 7 faces at or above 80% with zero mismatches and all seven logits comparisons false; the board has 10 rows with 0 passing. Fresh full-tree ruff runs at aac9350a and 83ec7a7f both return 6,743 diagnostics and 669 unformatted files with identical logs and exit code 1. Only Markdown changes, so these are pre-existing branch items. The run record reports four targeted card-contract tests passing; I did not independently rerun that test command and do not present it as my own fresh pass.

## Copes and limits

- Hardware-frame strike: no hardware cause is claimed; the mirror repair is an infrastructure proof, not a hardware explanation.
- Clearing label: WEAK is preserved; no clean pass is inferred from the completed state or from the pre-existing ruff failures.
- Wrong denominator: detector counts are per one card blob, ruff counts are for the full Python tree, the board denominator is 10 rows, and the newer analysis denominator is 7 autoregressive faces; they are not mixed.
- Argument from absence: unavailable peer API records remain CANNOT TELL in the audit; direct output logs and the PR comment prove FAIL / HOLD but do not prove a clean terminal record.
- Stale number: the current hosted and mirror tips and the product CI state were read again for this ruling; no earlier ref or CI count is presented as current.

## Required next work

- Complete and four-fetch run 4729 before calling the RULING-4719 audit closed. Its current running state is not a terminal result.
- Piboy must repair run 4723's thin terminal record and correct the skipped-count statement; a fresh peer review is required after that record repair under C4.
- Keep the full-tree ruff failures as pre-existing branch items and the pull request on hold. No merge, deploy, database edit, history rewrite, gate change, anchor change, answer-key change, board-row change, or vLLM change is ordered.

## Checks

- Format: git diff --check passed.
- Identifier scan: indexed-tree hit count 28 by bounded git grep; corrected-card directory hit count 0; deliberate bad case fired; all tree hits are pre-existing and remain a branch item.
- Line wrap: the current card passed; deliberate bad cases fired as expected.
- Worktree cleanliness: clean after push; the verdict surface is this tracked ruling and the existing WEAK card.
