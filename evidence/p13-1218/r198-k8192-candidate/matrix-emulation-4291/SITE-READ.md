# RULING 4291 matrix site read and CPU emulation

STATUS=EMULATION_PASS; BUILD=AUTHORISED_BY_RULING_4291; CARD=NOT_RUN_YET; DECODE=FROZEN; NO_SPEED_SENTENCE.
REDUCTION_SITE=mlx/backend/rocm/quantized/qmm.hip:1529-1577, function dequant_rocblas_gemm; partial-combine call context at line 1570, rocm::hipblaslt_gemm_raw.
CHUNK_RANGES_K=[0,2048], [2048,4096], [4096,6144], [6144,8192]; packed uint32 column ranges=[0,512], [512,1024], [1024,1536], [1536,2048]; affine scale-group ranges=[0,32], [32,64], [64,96], [96,128].
MERGE=sum of four unnormalized partial outputs in ascending K-chunk order; no normalization or averaging is inserted.
EMULATION=device=CPU; dtype=float64; input=real captured last-position down-projection input with shape (1,8192); output=one step across 3072 slots, not per-position; random rank baseline=1535.5.
FIELDS=changed=0/3072; mean_bfloat16_steps=0; worst_bfloat16_steps=0; above8=0; sign_flips=0; argmax=900 unchanged; top64_inside=64/64; median_rank=31.5; worst_rank=63; magnitude_ratio_p5=p95=1.0; spread=1.0; all four chunk dequantization errors=0.
NEGATIVE_CONTROL=mean of partials instead of sum; gate failed and the negative control fired, so the four-field instrument is not vacuous.
BUILD=NEXT: at most three configuration attempts; screen two runs about 12 s; timed card 72 to 96 s; HARD STOP 150 s of card; stop after ONE reproduction on a failed gate; delta board and winner/rank check in every timed arm.
SCOPE=emulation=COMPLETE; build= authorised; card=NOT_RUN; decode=FROZEN; pr=NONE; merge=NONE; anchor=UNCHANGED; board_relabel=NONE; vllm=UNTOUCHED.
