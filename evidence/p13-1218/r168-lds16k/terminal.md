R168-BUILD-START iso=2026-12-21T05:28:58Z head=302af976edfd968fb74879b793f2ef7651f8d93a
R168-WHEEL-MD5 md5=d673edeaeae294fa9144e516dd30063d

STATUS: B_SINGLE_DIGIT_GAIN_C11_BRANCH_ITEM_MATRIX_CLASS; SESSION_RC=0; FAILED=0; CAP_STOPPED=0.
PROVENANCE: wheel=d673edeaeae294fa9144e516dd30063d; source_head=302af976edfd968fb74879b793f2ef7651f8d93a; build_elapsed_s=45; run_elapsed_s=29; cap_s=480; build=true; gpu_used=true.
METHOD: mechanism and exactness arms use one rep; paired wall arms use ten reps with cold excluded and nine steady reps; two rotated rounds; no percentages published here.
GATE 0 PASS: wheel_md5=d673edeaeae294fa9144e516dd30063d flag=MLX_ROCM_R159 value=1 compiled_flag=MLX_ROCM_R159=1
GATE 1 PASS: dynamic_smem=16384 blocks_per_CU=4 source=hipOccupancyMaxActiveBlocksPerMultiprocessor
GATE 2 PASS: stream=3cb65cad26f0a517 logits=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 control_and_candidate_identical=true
OUTPUT_DIR_REFUSAL PASS: rc=2; a non-empty output directory was rejected before launch.
ROUND 1: control_median_ms=151.05370990931988 candidate_median_ms=144.7365030180663 candidate_saved_ms=6.317206891253591 paired_rep_n=9
ROUND 2: control_median_ms=151.91043098457158 candidate_median_ms=145.30443493276834 candidate_saved_ms=6.605996051803231 paired_rep_n=9
READ: B_SINGLE_DIGIT_GAIN_C11_BRANCH_ITEM_MATRIX_CLASS; battery_run=false; attention_axis_closes_for_this_shape=true; campaign_moves_to_matrix_class=true.
