# R39 S GEMM and P convert no-card reads

STATUS: FILE_READ_COMPLETE; NO_CARD; NO_BUILD; NO_GPU_RUN; NO_DTYPE_CHANGE; R39_TWO_READS.

PROVENANCE: code read at approved repair 9ef251253ffb42bd22033c41cfca1efd49fdd78e; record tip a0c13b2b1c196f97e06e9ca085cb73d7ded17bf3. Source excerpts and computed bounds are included in this directory.

RANKING BASIS: corrected R35 phase shares are S GEMM=40.11003371478663% and P convert=9.575632559918539%. These are RANKING_ONLY_NOT_PRICE. The existing graded attention-class context is 27.502008 ms with a 28.500 ms upper context; neither is a candidate saving. PREDICTED_SAVING_MS=UNPRICED for both reads.

READ A - S GEMM:
- Source: the graded non-KEY128 loop is at mlx/backend/rocm/flash_attention_wmma.hip:519-534. Each D tile loads q_frag and the N loop calls rocwmma::mma_sync(s_acc[n], q_frag, k_frag, s_acc[n]). The alternate KEY128 loop is at :323-332 and is not the graded path.
- Structural member: D-chunk loop unrolling with fragment-load scheduling, status BUILD_CANDIDATE_UNBUILT_EXACTNESS_FILTER_DECLARED. It changes loop structure only and is not key tile x2, M-tile 128, split x2/x4, the memory-pipeline family, or the register-resident class.
- Mechanism bound: phase-share ceiling=40.11003371478663% x 28.500 ms=11.431360 ms. This is a ranking ceiling for the whole phase, not a member price; the unroll's actual overhead bound is UNPRICED_WITHIN_THAT_CEILING.
- Exactness filter at design: preserve the MMA order, scale application, prompt, model, and weights. Require bit-exact logits db90f032 and streams 3cb65cad/adc48af7. Any dtype or numerics change is C13 rejection.
- Discriminating prediction: the candidate preserves MMA count and bit-exact pins while reducing S GEMM phase cost. A gain greater than 3x the in-session band with pins held is a real stack item; otherwise the member closes.

READ B - P convert:
- Source work: the main non-register path converts f32 scores to bf16 at mlx/backend/rocm/flash_attention_wmma.hip:768-786, specifically :781 `KV_sh[...] = static_cast<T>(S_global[...]);`. The register-score path instead calls convert_acc_to_matrix_a at :764-767. P@V loads P and V fragments and calls mma_sync at :799-835. The KEY128 scalar conversion is also present at :412-421.
- Work count: CHUNK_M*CHUNK_N=64*64=4096 conversions per key chunk per workgroup. NTHREADS=128 and per_t=32 for the graded non-KEY128 path. At the supplied 384 workgroups and 31 launches, this is 1,572,864 conversions per launch and 48,758,784 conversions total.
- Mechanism bound: at 6 bytes per conversion and the supplied 1.79 TB/s bandwidth, the byte-traffic upper bound is 292,552,704 bytes / 1.79e12 B/s = 0.163437 ms. This is BANDWIDTH_EQUIVALENT_UPPER_BOUND, not a measurement. The separate phase-share ceiling is 9.575632559918539% x 28.500 ms = 2.729055 ms, also ranking only.
- Structure removal: the register-score path removes the scalar conversion through fragment conversion, but that family is CLOSED_NOT_DELIVERABLE. In the remaining non-register path, P must be converted to bf16 before the WMMA P@V fragment loads. With dtype changes forbidden by C13, there is no independent structure removal: P_CONVERT_MEMBER=NONE_INDEPENDENT_STRUCTURE_REMOVAL and P_CONVERT_STATUS=STRUCTURALLY_REQUIRED_IN_NON_REGISTER_PATH.
- Discriminating prediction: a future non-register structure must reduce conversion count while preserving bit-exact logits and both streams. A dtype change or any logits move rejects it under C13.

CLOSE CONDITION: the S GEMM member is absent from the built-negative list and has its exactness filter declared at design, so the attention-family priced-and-exhausted report is not triggered yet. P convert has no independent surviving member. R39 authorizes no build, card, PR, merge, anchor percentage, decode, or vLLM change.
- SUPPLIED_RATE_NOT_MEASURED correction: the same 292,552,704 B at 556,863,422,598.1176 B/s is 0.52535808984375 ms; the original 0.1634372648044693 ms used the supplied 1.79e12 B/s rate.
