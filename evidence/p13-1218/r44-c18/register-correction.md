# R38 vacuity correction and R41 pipe-family read

- Cloudy R44 22:32Z owns the R38 register correction. In r35b38a3, cold path_counts are pin_first=4 and pipe=121; warm is pipe=125. Both arms rode the same pipe family. R38 was warm-pipe versus cold-pipe, not pipe versus WMMA.
- R38's bit-identical result is path identity by construction. The earlier sentence that the fast path costs no precision was never proven by that comparison.
- The same shape in R41 is ruled as M-dependent algorithm/bucket behaviour inside the pipe family, not pipe versus WMMA. The relevant bucket and exact-M pipe-key sites are hipblaslt_gemm.cpp:880-929 and :590-605.
- Consequence: the 15.64% faithfulness gap is a 419-pipe versus 419-pipe-cold versus f64 comparison. It does not rank the true-quantized path. True WMMA at 419 and 978 remains unmeasured until the C18 path gate is resolved.
