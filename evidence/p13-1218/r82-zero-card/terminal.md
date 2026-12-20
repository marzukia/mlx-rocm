# R82 zero-card warm-path source read

STATUS: R82_ZERO_CARD_READ. No build, GPU run, decode, PR, merge, answer-key change, precision move, anchor change, or vLLM touch. The source read used the pinned reference revision f10ff3b, not the newer checkout.

## Source differences

- Our algorithm selection is at mlx/backend/rocm/quantized/qmm.hip:4183-4202: a static nearest-M map chooses WMMA or the dequant path. Our packed-read path is at qmm.hip:1150-1176 and 4390-4405: a 64x64 tile reads packed 4-bit bytes and writes bf16 before dequant_rocblas_gemm at qmm.hip:4530-4545. Our hipBLASLt heuristic is at mlx/backend/rocm/gemms/hipblaslt_gemm.cpp:1009-1035, with workspace allocation at 1164-1176 and the decision record at 1249-1264.
- The reference selects algorithms at runtime in f10ff3b ggml/src/ggml-cuda/ggml-cuda.cu:2252-2299. Its tile-width selection is in ggml/src/ggml-cuda/mmq.cu:140-167, its RDNA4 MMQ policy is at 490-516, and its packed-row loads are in mmq-few.cu:15-18 and 746-760. The reference cache records GGML_HIP=ON, GGML_HIP_MMQ_MFMA=ON, GGML_HIP_GRAPHS=ON, and CMAKE_HIP_ARCHITECTURES=gfx1201;gfx1036.

## Two candidate mechanisms considered

1. Tile-or-algorithm selection: our static nearest-M WMMA/dequant choice can select a different kernel and tile geometry from the reference's runtime MMQ policy. This is a candidate, not a proven cause of the rate gap.
2. Packed-weight reads into the tile: our dequant path materializes a full bf16 64x64 tile before GEMM, while the reference MMQ path loads packed rows into its MMA tile and decodes during the kernel. This is the second candidate, not a proven cause.

## One discriminating prediction

The original prediction was that one existing-wheel warm run with MLX_ROCM_WMMA_QMM=0 would move the matrix class from 91.77773450000001 ms to <=79.5884708371948 ms and the rate into 77-87 TFLOP/s if algorithm selection were dominant. Cloudy's R82 ruling supersedes the two-way rejection rule. WMMA_QMM=0 selects a different fallback kernel family, not the reference design, so an off-arm slower wall does not refute selection dominance. The registered read is three-way: (a) off-arm matrix wall <=79.5884708371948 ms, rate in 77-87 TFLOP/s, and identical digests confirms selection as a live route; (b) an off-arm slower wall with identical digests leaves the mechanism UNJUDGED and makes packed rows decoded inside the tile the build candidate; (c) moved digests make the arm a different job, with no rate sentence and the knob route dead as a discriminator. The test is one existing-wheel process with 10 reps, cold excluded, phi4-mini at the graded shape, an off-arm and its own default-route control in the same session, one result file per run, OS START/DONE stamps with epoch, TMPDIR on the root filesystem, and the identity triple printed for both arms. Budget one card minute. If the control median is outside 152.4-157.8 ms, the session is SHAPE_NON_GRADED and yields nothing. No percentage is printed in the terminal. No build is required before Cloudy's R83 ruling.

## Price arithmetic and denominators

- FLOPs per rep = 6.128312254464 TFLOP. Current matrix rate = 66.77381410637882 TFLOP/s. Reference band = 77-87 TFLOP/s. Rate gap below the band = 77-66.77381410637882 = 10.226185893621178 TFLOP/s to 87-66.77381410637882 = 20.226185893621178 TFLOP/s.
- Current matrix wall = 91.77773450000001 ms. Reference time at 77 TFLOP/s = 6.128312254464 TFLOP/rep / 77 TFLOP/s * 1000 ms/s = 79.5884708371948 ms. Reference time at 87 TFLOP/s = 6.128312254464 / 87 * 1000 = 70.44037074096553 ms.
- Saving at the 77 TFLOP/s end = 91.77773450000001 - 79.5884708371948 = 12.189263662805203 ms. Saving at the 87 TFLOP/s end = 91.77773450000001 - 70.44037074096553 = 21.337363759034474 ms. The wall denominator is the current matrix median, not the full fix wall.
- As a share of the 154.780886 ms fix wall, those savings are 12.189263662805203 / 154.780886 * 100 = 7.875173723198098 percent and 21.337363759034474 / 154.780886 * 100 = 13.78552889213625 percent. The 27.557746947164688 ms gap to the 80 line leaves 15.368483284359485-6.220383188130214 ms after those savings.

## Missing controls required by the R82 ruling

The flag-absent null is mandatory. Each arm must print the venv path, wheel version, .so md5, import check, grep count for the flag string in the installed package, the flag value read at call time, and the route actually taken. The contrary source is recorded on the card: the 2026-12-19 route-flip knob experience cost 5x and moved scores. The digest leg is mandatory and this knob is not exempt.

## Standing instrument pre-registration

For any future claim under 8 ms on this face, use 6 processes per arm, medians-of-process-medians as the statistic, one process per arm-run, and print per-arm spread for EVERY arm. Exclude any arm above the arm spread limit from analysis but record it. Commit the exclusion rule BEFORE the run. Publish the gain only beyond 3 sem of the resulting distribution. This rule applies to future sessions only.

Cross-build context stays separate from this zero-card read: candidate 1 is LIVE, DIRECTION CONFIRMED, SIZE UNPRICED. The fix-build to attention-build context is 154.780886 to 149.169200 ms = 5.611686 ms, 29.3 percent of its 19.176551 ms price. R80 is contested twice and supplies no speed sentence.
