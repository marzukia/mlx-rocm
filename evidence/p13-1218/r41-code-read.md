# R41 code read and discriminating prediction

The dequant+rocBLAS branch reads and populates the QMM dequant cache. The cache key is constructed at qmm.hip:4215; a live hit increments hits and reuses w_dequant at qmm.hip:4233; a miss dequantizes and inserts at qmm.hip:4286. The branch calls dequant_rocblas_gemm at qmm.hip:4366, which reaches hipblaslt_gemm_raw at qmm.hip:1429.

The hipBLASLt pipe cache is a separate layer. It looks up GemmPipeKey at hipblaslt_gemm.cpp:590-609, emits path=pipe at hipblaslt_gemm.cpp:648 on a successful cached matmul, and promotes a miss at hipblaslt_gemm.cpp:1188-1223. The pin_first/pin/cache/heuristic label is selected at hipblaslt_gemm.cpp:1254. A QMM cache hit supplies dequantized weights; it does not itself select the Cijk or pipe kernel family.

Discriminating prediction: the corrected Mrun == 419 arm should enter dequant+rocBLAS, populate the QMM cache during discarded warmups, and show hits=125, inserts=0, evictions=0 with DEQUANT and gemm:pipe paths in steady measured reps. The observed corrected arm instead reached hits=125 and the expected paths, but its logits checksum changed, so the output gate fails and no speed claim is allowed.
