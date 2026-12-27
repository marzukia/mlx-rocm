# M-419 algorithm-selection read and prediction

- The current 419 boundary is explicit: qmm_prefill_use_wmma returns false for Mrun == 419 at qmm.hip:3851-3852, and the dequant condition at qmm.hip:4125-4129 can therefore select dequant+rocBLAS when the default dequant knob is enabled.
- Mapped lengths use the nearest-M selector at qmm.hip:3857-3885. The hipBLASLt NN bucket is at hipblaslt_gemm.cpp:880-929, and the exact-M pipe key is at hipblaslt_gemm.cpp:590-605. These are separate algorithm-selection layers.
- Observed evidence: old-engine 420 takes fused WMMA with hits=0; corrected 419 takes dequant+rocBLAS/pipe with hits=125. The 978 production cold and warm records both take pipe, with cold first-use pin_first work and warm pipe reuse.
- PREDICTION: 419 can ride the same dequant/pipe family as mapped lengths if the 419 guard uses the same mapped algorithm-selection policy. With identical inputs and the same exact-M algorithm bucket, the 419 result should be bit-exact to that bucket's pipe result. This is a family prediction, not a claim that different M values must be bit-exact across lengths.
- The current 419 versus old-420 difference is consistent with M-dependent algorithm/bucket behavior. It does not prove that the true-quantized path is less faithful, and it does not supply a true-WMMA witness at 978.
