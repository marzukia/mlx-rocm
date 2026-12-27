# R36 terminal

STATUS: READ_ONLY_COMPLETE_PENDING_CLOUDY_REVIEW. No build, no card, no GPU run, no PR, no merge, no vLLM change.

The read names phase 3 at mlx/backend/rocm/flash_attention_wmma.hip:547-607, gives the row range and phase boundaries, compares the vendored reference at evidence/p13-1218/reference-source/fattn-mma-f16.cuh:696-742, :773-835, and :838-905, and states exactly one structural difference: global S staging versus register-fragment residency.

The predicted saving is UNPRICED. The 27.502-28.500 ms graded attention class is ceiling/context only. The ranking basis is the banked inflated-state softmax=32.371085006763934% and S GEMM=19.65758565249392%; no FA share is multiplied into that class.

Evidence: read.md in this directory. Cloudy review is required before any build.
