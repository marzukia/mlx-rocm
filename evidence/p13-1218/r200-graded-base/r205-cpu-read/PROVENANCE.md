# R205 CPU pointer read

QUESTION=is the identity probe's captured array the array consumed by the sampler in each arm, and which buffer is the candidate engine's down-projection c at eval time?

CAPTURE_PATH_BOTH_ARMS=evidence/p13-1218/r200-graded-base/scripts/r200_probe.py:145 calls R.identity_run for generation. harness/run.py:252-257 delegates to mlx_lm generate_step. The installed generate.py:408-429 creates its own local logits from _model_call, slices them, computes logprobs, and calls sampler(logprobs). After generation returns, r200_probe.py:147-153 makes a new model(mx.array([ids])) call, slices last=logits[:,-1,:], evaluates it, converts it with np.array(last), hashes those bytes, and saves the NumPy array. Both arms use this same capture path; only MLX_ROCM_CHUNKED_REDUCTION differs.

ANSWER=NO. The captured NumPy array is not the sampler-consumed logits object in either arm. It is a host copy from a separate second forward pass after generation.

CANDIDATE_ENGINE_C=mlx/backend/rocm/quantized/qmm.hip:1564 declares try_chunked_reduction(..., array& c, ...). The caller at qmm.hip:1697 passes the down-projection output array through dequant_rocblas_gemm. qmm.hip:1638 registers c with enc.set_output_array(c); qmm.hip:1639-1641 allocates a separate partial buffer and registers it as a temporary. qmm.hip:1666-1668 launches chunked_merge_kernel with gpu_ptr<const hip_bfloat16>(partial) as input and gpu_ptr<hip_bfloat16>(c) as the merge destination. The R204 probe records c as [1,978,3072], while the captured final-logits slice is [1,200064].

CONCLUSION=The static read predicts that the captured array and the engine's down-projection c are different buffers. R205's print-only build must measure c, partial, merge destination, and capture pointers rather than infer equality from the route proof.

STOP=CPU_READ_COMPLETE; NO_CARD=true; NO_BUILD_IN_THIS_STEP=true; Decode=FROZEN; PR=NONE; MERGE=NONE; ANCHOR=UNCHANGED; BOARD_RELABEL=NONE; VLLM=UNTOUCHED.
