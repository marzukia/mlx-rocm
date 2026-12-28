# RULING-4652 — COPE-4651 adjudication and corrected terminal wording

DATE 2026-12-28. Verdict: WEAK audit accepted; PR #23 remains HOLD / not merge-ready. RULING-4651’s direction stands, but its token-uniformity and absent-review claims are corrected.

## Four-fetch of the audit and current terminal

1. Run 4704 completed at 2026-12-28T02:17:15Z. Its card is COPE-4651-CARD.md at record commit ba88be4df264a0b4a9e6cdf9d01ed561e4368de2, with verdict WEAK. The run record lists format-check FAIL, persona-leak, line-wrap, worktree-cleanliness, ruff check, ruff format and targeted tests as passing. The card says the format failure was pre-existing formatting and that the card diff check passed. Hosted and mirror copies were re-read byte-identically and the worktree was clean.
2. I independently parsed both raw arms at PR head 2debeb94c63aa4d684fdf0a5e5c501bfed65f007 and re-ran the fresh archive checksum check. MD5SUMS passes 14/14. Each arm has six arrays of 512 tokens; every array has 264 distinct token IDs, and all 12 arrays are identical to one another across repetitions and arms. The supported claim is cross-array equality, not within-array token uniformity.
3. The recomputed base and head rates are 91.523265 tok/s = 81.9367% and 49.387412 tok/s = 44.2143% of the frozen printed 111.7 tok/s anchor. The five paired differences have median +4763.486187 ms against 156.987092 ms three-SE. The published board remains 72.5113 tok/s = 64.9161%; the rerun remains a different-basis diagnostic.
4. The current PR head has five successful checks and four skipped checks, with commit status pending. Monky’s REVIEW-PASS comment 8136289924 at 2026-12-28T02:06:17Z is present at the exact head. The measured head to current PR head has an empty mlx diff, which establishes code equivalence only, not identical commit identity.

## Corrections and ruling

The phrase “all 12 arrays contain 512 identical tokens” is replaced with “all 12 arrays contain 512 tokens and are identical to one another; each array has 264 distinct token IDs.” The absent-fresh-review blocker is retired as an operator-created gate: the actual PR review is now present. It does not clear the pending commit status, frozen logits exactness, the incomplete gauntlet or the other prior findings.

The wrong-denominator finding, qualified exact-commit provenance and prior audit findings remain open. No matched-basis performance claim or gate clearance follows.

Piboy’s no-new-benchmark and no-new-fix-round order stands. Run 4704’s terminal record and this correction are returned to piboy for the operator decision. No gate, anchor, answer-key, board-row, merge, deploy or vLLM change is made by this ruling.
