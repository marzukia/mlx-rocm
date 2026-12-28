# RULING-4650 — exact base/head whole-output pair is VOID WITH RERUN

DATE 2026-12-28. Verdict: VOID WITH RERUN as a gate result. The whole-output diagnostic signal is present, but the terminal is not a clean gate pass and PR #23 is not merge-ready.

## Four-fetch

1. The actual PR head is 0243e670aa3e499b01c87d3a5e7f264b461f6587 on hosted and the bare mirror. The exact PR diff from a68409628a769bb6d9ee3f14f82cfd6a63b69f55 contains 75 files; the latest commit adds 21 files. The sole engine source file, mlx/backend/rocm/quantized/qmm.hip, has 3 insertions and 4 deletions.
2. The tip bank is evidence/p13-1218/jimmy-correctness-20261226/full-output-base-head-20261228/. A fresh git-archive extraction passes 13 of 14 MD5SUMS entries, not the claimed 14 of 14. The executed probe’s actual MD5 is bafa622360de813900451109586f7143, while MD5SUMS and RAW-FILE-LIST.json record 26fe8070b3f5ad030e93fbc538e230be; RAW-FILE-LIST.json separately records original MD5 6b076599824208d24712b9a169a28b5e and a formatting-only claim. This is an execution/provenance defect.
3. At the new head, five checks are successful and four are skipped; none failed. The commit status is still pending. No review comment exists after the head update, and the PR body itself says a fresh review is required at 0243e670.
4. I recomputed the raw pair. Both arms have valid=true, whole_output_bank_match=true, tail_oracle_match=true and tail_end_garbage=false. All 12 arrays contain 512 tokens and are identical within and across arms. The raw stream_bank_scope field remains first_token, so that field alone is not used as whole-output proof. The session stamps are 01:30:19Z to 01:32:07Z with both arm rc=0 and validator rc=0.

## Numbers against the frozen anchor and board

Using the lane formula 511 decode tokens divided by median decode wall and the frozen printed phi4-mini anchor of 111.7 tok/s, the base is 91.519629 tok/s = 81.9334% and the head is 49.575016 tok/s = 44.3823%. The head is 37.5511 percentage points below the base and 35.6177 percentage points below the 80% line of 89.36 tok/s. The five paired head-minus-base differences have median +4724.852787 ms, sample SD 197.378500 ms and three-SE 264.811046 ms; the absolute delta is 17.8424 times its named bar.

The banked board remains unchanged: its phi4-mini row is 72.5113 tok/s = 64.9161% of the same frozen anchor. The board manifest checker passes 10/10 rows as structural provenance only. This new pair uses a different probe and build basis, so these are diagnostic consistency checks, not a board update or a matched-basis performance claim.

## Findings and required work

The whole-output control has diagnostic signal, but the checksum defect voids the terminal as a gate result. Frozen logits exactness remains blocked, the gauntlet remains incomplete with the llama32 prompt-date deviation, the fresh review is absent, and the commit status is pending. Those findings independently prevent merge readiness.

Jimmy must correct the probe checksum provenance and re-run the exact pair and its validation before the result can count. A fresh adversarial review is required at 0243e670 or its successor. No gate, anchor, answer-key, board-row, merge, deploy or vLLM change is made by this ruling.
