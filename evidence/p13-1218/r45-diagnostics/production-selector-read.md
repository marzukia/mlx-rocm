# Production 978 selector read

- Under production defaults with no knob, qmm_prefill_use_wmma at qmm.hip:3845-3885 performs the mapped-M selection. The explicit 419 guard is at qmm.hip:3851-3852. The nearest-M map is at qmm.hip:3857-3885.
- The fused WMMA branch is gated at qmm.hip:4046-4065. The dequant+rocBLAS branch is at qmm.hip:4125-4129 and is enabled by default through use_rocblas_dequant_path at qmm.hip:486-497. The dequant preference helper is should_use_dequant_gemm_path at qmm.hip:788-829.
- The QMV fallback begins at qmm.hip:4427-4435. It is reached when the WMMA and dequant branches do not return.
- Production cold evidence at 978 is r35b38a3/cold.json: hits=0, inserts=125, decide_lines=125, path_counts={pin_first:4, pipe:121}. Production warm evidence is r35b38a3/warm.json: hits=125, inserts=0, decide_lines=125, path_counts={pipe:125}. Both are pipe-family executions; cold includes first-use pin_first work before the warm pipe path.
- Selector read: a mapped-M prefill at 978 selects DEQUANT through qmm_prefill_use_wmma, then takes the dequant+rocBLAS/pipe branch. QMV is the fallback, not the production 978 path.
- PREDICTION: the graded 978 board face equals the BF16 pipe, not true-quantized arithmetic. This is a code-and-bank prediction, not a board result. No true-quantized witness exists at 978.
