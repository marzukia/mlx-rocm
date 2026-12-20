# R120 re-tile defect page

STATUS: DEFECT_NAMED; ZERO_CARD; R121_PENDING. No build or card run was started for this page.

DEFECT: in the re-tiled kernel, Q is staged once per D chunk into the same `Q_sh` allocation at `mlx/backend/rocm/flash_attention_wmma.hip:212-218`. The S-GEMM then consumes that shared tile at `:252-278`. For D=128 and the R116 DW=64 setting, `N_DCHUNKS=2`; the second Q staging overwrites the first instead of preserving a separate chunk. The shipped BM=64/BN=64/DW=128 path has `N_DCHUNKS=1`, so it does not have this overwrite. The wrong S values then enter the online-softmax running max/sum and O rescale at `:324-446`.

RUNNING_MAX_SUM_RESCALE: each K block computes `new_m=max(old_m,local_max)`, `scale_old=exp2f((old_m-new_m)*LOG2E)` when `old_m>-1e29`, then `l_reg=old_l*scale_old+local_sum`; the O accumulators are multiplied by `scale_reg` before P@V. The first block has a zero old-state factor. Later factors are data-dependent and are not printed by the current kernel. The recurrence is therefore applied 16 times at BM=64/BN=64 and 31 times at BM=32/BN=32 for the 978-token shape.

BLOCK_COMPARISON: the shipped single-tile path produces 16 K blocks at BM=64/BN=64. The re-tiled path produces 31 K blocks at BM=32/BN=32. The re-tile also has two D chunks, while the shipped path has one. The extra K-block and rescale work does not prove a correct speed gain.

WORK_SKIPPED: YES_AT_THE_MATH_LEVEL. The intended Q D-chunk-0 contribution is never evaluated because `Q_sh` is overwritten before the S-GEMM; the K-block loop itself is not skipped. The measured 8.7 ms is therefore partly bought by the defective build, not a completed correct-attention result.

IDENTITY_EVIDENCE: R116 token streams and logits digests differ. The same-wheel capture has max absolute logit delta 42.14625930786133 and max relative delta 2.7780310771702927. Profiler trace_file_count=0, so actual VGPR, profiler LDS, measured blocks-per-CU, and untouched-class ratios remain unavailable this round.

DISCRIMINATING_PREDICTION: the corrected R121 build must produce token stream 3cb65cad26f0a517 and logits max_abs <= 1e-3 against the same-wheel flag-off control. Digests must be printed per arm before either paired wall session is priced.

R120-SESSION-DONE failed=0 card_minutes=0
