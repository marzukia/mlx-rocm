# R120 re-tile defect page

STATUS: DEFECT_NAMED; ZERO_CARD; R121_ATTEMPT8_IDENTITY_FAIL; R123_AXIS_SWEEP_COMPLETE; R124_GATED.
EVIDENCE_HEAD: b3b24076bd25325de26fad9a713fc01bd37c6134. KERNEL_HEAD: 530fb20a7a6f800cf2891488a063e39ce4d51aa0. PATCH_FIX: 50d449a38c783c882beea4e2107c3eeb8b553af9.

DEFECT: in the re-tiled kernel, Q is staged per D chunk into the same `Q_sh` allocation at `mlx/backend/rocm/flash_attention_wmma.hip:212-218`. The S-GEMM then consumes that shared tile at `:252-278`. For D=128 and the R116 DW=64 setting, `N_DCHUNKS=2`; the second Q staging overwrites the first instead of preserving a separate chunk. The shipped BM=64/BN=64/DW=128 path has `N_DCHUNKS=1`, so it does not have this overwrite. The wrong S values then enter the online-softmax running max/sum and O rescale at `:324-446`.

PATCH_FIX: the R121 patch at 50d449a gives separate Q chunk offsets at `:214` and matching reads at `:273-277`, and adds the re-tiled shared-memory size function at `:602-604`. This fixes the named overwrite site, but attempt8 did not restore identity.

RUNNING_MAX_SUM_RESCALE: each K block computes `new_m=max(old_m,local_max)`, `scale_old=exp2f((old_m-new_m)*LOG2E)` when `old_m>-1e29`, then `l_reg=old_l*scale_old+local_sum`; the O accumulators are multiplied by `scale_reg` before P@V. The first block has a zero old-state factor. Later factors are data-dependent and are not printed by the current kernel. The recurrence is therefore applied 16 times at BM=64/BN=64 and 31 times at BM=32/BN=32 for the 978-token shape.

BLOCK_COMPARISON: the shipped single-tile path produces 16 K blocks at BM=64/BN=64. The re-tiled path produces 31 K blocks at BM=32/BN=32. The re-tile also has two D chunks, while the shipped path has one. The extra K-block and rescale work does not prove a correct speed gain.

R121_ATTEMPT8: build elapsed 3 s, rc=0; wheel MD5 fd2a7c5e25c04bc2017d517acd7a3687; load smoke passed; no timed arm ran. Control token stream 3cb65cad26f0a517 generated 976. Candidate token stream 81eff02dc644266c generated 13225. Control logits SHA db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4. Candidate logits SHA 674df5aab80eeb3c894749c020541333f970b3db9d04a882179e0dc09d1922d1. Max absolute logit delta 75.69130897521973; max relative delta 5.820039701472592. The earlier attempt5 pair was 42.14625930786133, so identity got worse after the chunk fix.

OCCUPANCY: attempt8 measured candidate dynamic_smem=12288 B with 5 blocks per CU versus control dynamic_smem=32768 B with 2 blocks per CU, a 2.5x concurrency ratio. This is a measured launch property attached to a broken kernel, not a valid performance result by itself.

WORK_SKIPPED: YES_AT_THE_MATH_LEVEL for the pre-fix defective build. The intended Q D-chunk-0 contribution was never evaluated because `Q_sh` was overwritten before the S-GEMM; the K-block loop itself was not skipped. The measured 8.700717 ms was partly bought by that skipped contribution and is not yet a performance result. The 7.901281 ms movement is likewise not priced until identity passes.

R123_GRADED_SHAPE: the first same-wheel direct-op probe used Q/K/V shapes [1,24,978,128], [1,8,978,128], [1,8,978,128], causal, with matching input digest 34f4a115589076aa8774caafe646dc8491dfdf7d5b2cab893119a17915a300b2. Full output max absolute difference 0.404754638671875 at row 80, head 23, head-dim 116; 1000160 entries exceeded 1e-3. The last eight rows had max absolute difference 0.08770751953125 and 2101 entries above 1e-3. Differences were spread across rows, not confined to the trailing rows or the second D chunk.

R123_AXIS_SWEEP: no build; the same wheel and two flag arms ran in 2 s. All 11 paired cases had matching input digests and the same wheel MD5. D sweep at 978 rows and 24/8 heads: D=32 max_abs=0; D=64 max_abs=0.31640625; D=96 max_abs=0; D=128 max_abs=0.3759765625. Row sweep at D=128 and 24/8 heads: rows=32 max_abs=0.103515625; 64 max_abs=0.353515625; 128 max_abs=0.34912109375; 512 max_abs=0.33642578125; 978 max_abs=0.31396484375. Head sweep at 128 rows and D=128: single-head max_abs=0.30224609375; model 24/8 grouped heads max_abs=0.344970703125.

R123_READ: the pre-registered D<=64 identity read did not hold because D=64 differs; D=96 is bitwise equal while D=128 differs. Every row case differs, including rows=32, so this is not a trailing/padded-row-only defect. Both head cases differ, including single-head, so this is not a grouped-KV-only defect. The sweep rejects the simple one-axis explanations and leaves a second defect or an incorrect chunk fix.

SECOND_DEFECT_OR_CHUNK_FIX_WRONG: YES. The named Q overwrite defect is confirmed, but the chunk fix is not sufficient; attempt8 is direct evidence that another defect exists or that the fix itself is wrong.

DISCRIMINATING_PREDICTION: if the next build retains only the existing Q-chunk fix, the direct-op pair at rows=32, D=128, single-head must become bitwise equal. A remaining difference there falsifies the chunk fix as a complete repair and requires a second named site outside the Q overwrite. R124 acceptance remains identical token stream 3cb65cad26f0a517 and logits max_abs <= 1e-3 against the same-wheel flag-off control before any wall number is priced.

R120-SESSION-DONE failed=0 card_minutes=0
