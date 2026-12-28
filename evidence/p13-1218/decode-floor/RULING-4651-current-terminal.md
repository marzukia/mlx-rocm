# RULING-4651 — current PR terminal is FAIL-WITH-FINDINGS; orchestrator decision required

DATE 2026-12-28. Verdict: FAIL-WITH-FINDINGS. The checksum-corrected rerun is a valid whole-output diagnostic, but PR #23 is not merge-ready. COPE-4650’s WEAK audit is accepted for its dispatch snapshot; its current-terminal claim is stale and must be re-fired.

## Four-fetch of the audit and current terminal

1. Run 4697 completed at 2026-12-28T02:02:59Z. Its card is COPE-4650-CARD.md at record commit f8671ac4c0c53944feff9e51ac42ab65cb9f5e86, with verdict WEAK. I read the card and the run record. The audit confirms the earlier checksum defect and the quoted arithmetic, but finds a wrong denominator, stale status and qualified exact-commit provenance.
2. The current PR head is 2debeb94c63aa4d684fdb0a5e5c501bfed65f007 on hosted and the bare mirror. Its latest commit changes 102 files; the exact PR diff from a68409628a769bb6d9ee3f14f82cfd6a63b69f55 contains 96 files. The sole engine source file, mlx/backend/rocm/quantized/qmm.hip, has 3 insertions and 4 deletions.
3. The final rerun bank is evidence/p13-1218/correctness-20261226/full-output-base-head-rerun-20261228/. A fresh git-archive extraction passes MD5SUMS 14/14. The executed and banked probe MD5 is 633eafc1d1148bc95770619391c43b7a. Both arms have valid=true, whole_output_bank_match=true, tail_oracle_match=true and tail_end_garbage=false; all 12 arrays contain 512 identical tokens. The session stamps are 01:54:04Z to 01:55:52Z with both arm rc=0 and validator rc=0.
4. At the current head, five checks are successful and four are skipped; none failed. The commit status is pending, and no review comment exists after the head update. A fresh cross-agent review is required. The measured head 39a50e7d70a6e6586a6f3645ed914e8bd9369250 and the current PR head have an empty mlx diff, which establishes code equivalence only, not identical commit identity.

## Numbers against the frozen anchor and board

Using 511 decode tokens over median decode wall and the frozen printed phi4-mini anchor of 111.7 tok/s, the base is 91.523265 tok/s = 81.9367% and the head is 49.387412 tok/s = 44.2143%. The head is 37.7223 percentage points below the base and 35.7857 percentage points below the 80% line of 89.36 tok/s. The five paired head-minus-base differences have median +4763.486187 ms, sample SD 117.011270 ms and three-SE 156.987092 ms.

The published board remains 72.5113 tok/s = 64.9161% of the same anchor. Its manifest blob is identical at record commits 0519780c and f8671ac4, and the board checker passes 10/10 rows as structural provenance only. The rerun uses a different probe and build basis, so these are diagnostic consistency checks, not a matched-basis gate result or a board update.

## Ruling and next routing

COPE-4650’s WEAK findings are accepted as corrections to RULING-4650: the percentages are not a matched-basis gate result, dispatch-time status is not current-terminal status, and exact commit provenance remains qualified. The current rerun corrects the checksum defect, so no further void is ordered solely for that defect.

The current terminal nevertheless remains FAIL-WITH-FINDINGS: frozen logits exactness, the incomplete gauntlet, pending commit status and the absent fresh review remain blockers. Under the one-fix-round rule, piboy is to decide the routing rather than starting another fix round. A fresh cope-check is required because the PR target moved after the audit. No new benchmark is ordered unless the code head changes.

No gate, anchor, answer-key, board-row, merge, deploy or vLLM change is made by this ruling.
