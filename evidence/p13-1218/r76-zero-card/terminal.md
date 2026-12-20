# R76 zero-card pricing read

STATUS: R76_ZERO_CARD_READ. No build, GPU run, decode, PR, merge, answer-key change, precision move, anchor change, or vLLM touch. No phi4 candidate run before Cloudy's ruling.

## Fix-build price

- Fix wall 154.7809 ms; 80 line 127.22315305283531 ms; gap 27.557746947164688 ms, reported as 27.56 ms.
- R25 fit: wall(L)=5.8116652376308195+4.54128743548135*L ms; depth-32 work=145.3211979354032 ms.
- R26: X=1.4048580051166937 ms/layer and C=4.5413 ms/layer. At 32 layers, X=44.9554561637342 ms and non-X=100.36614383626579 ms; fix overhead=9.459300000000013 ms. R26 read=READ_C_NOT_MATMUL_BOUND, X/C=0.3093515084043542, coverage=94.4%.
- R33 N=978 warm partition coverage=0.8733528893351913. Fix-wall equivalents are scaled shares, not new measurements: matrix_quant=84.74455057369032 ms, attention=36.48447593622846 ms, cache_write=3.219060700136237 ms, other=10.730259018846287 ms, unprofiled/host=19.60255377109869 ms.

## Warm-path matrix rate gap

- FLOPs per rep=6.128312254464 TFLOP. Median matrix rate=66.77381410637882 TFLOP/s. Reference band=77-87 TFLOP/s; gap below band=10.226185893621178-20.226185893621178 TFLOP/s. Rate is against the criterion; hardware framing is refused.
- Current matrix median=91.77773450000001 ms. Reference-band times=70.44037074096553-79.5884708371948 ms; predicted saving=12.189263662805203-21.337363759034474 ms.

## Parked attention lever: only live member

- The only configuration family at or below 32768 B keeps softmax state in registers rather than LDS or global scratch (cope-1220i.md:111). The 49,924 B and 33,540 B layouts still exceed the limit.
- R69 budget: 60420-8448-17408-1024-772=32768 B. Sites: flash_attention_wmma.hip:177-190,264-342,492-575,681-700. Baseline=160 VGPR or 20480 registers per 128-thread block; the two-block prediction requires final VGPR <=256.
- Conditional two-workgroup prediction: attention 38.353102 ms to 19.176551 ms, saving 19.176551 ms; residual gap=8.381195947164688 ms. This is a capacity prediction, not a measured win.

## Ranked candidates

1. Register-only softmax state attention: predicted saving=19.176551 ms; residual gap=8.381195947164688 ms. One variable: softmax state in registers with dynamic LDS <=32768 B and final VGPR <=256, with no arithmetic-order change. File backing: cope-1220i.md:111, r69-occupancy-read/terminal.md:11, flash_attention_wmma.hip:177-190,264-342,492-575,681-700. Discriminating prediction: the next profiler shows dynamic LDS <=32768 B, VGPR <=256, attention blocks-per-SM=2, and attention class <=19.176551 ms/step; larger LDS, larger VGPR, one block, or arithmetic reorder fails the hypothesis.
2. Matrix/quant rate path: predicted saving=12.189263662805203-21.337363759034474 ms; residual gap=15.368483284359485-6.220383188130214 ms. One variable: matrix/quant kernel rate only, with attention and memory unchanged. File backing: r26a5/analysis.json:1-120, r33a2/analysis.json:1098-1119, qmm.hip:1079-1210,4349-4522. Discriminating prediction: the next warm-path profile shows matrix rate within 77-87 TFLOP/s and matrix class <=79.5884708371948 ms with attention unchanged; rate below 77 or matrix median above 91.7777345 ms fails.
3. Small-op/staging bucket: upper-bound saving=13.949319718982522 ms; residual gap=13.608427228182165 ms. One variable: small-op/staging launch overhead only, with matrix and attention unchanged. File backing: r33a2/analysis.json:1098-1119 and r33a2/profile_kernel_trace.csv. Discriminating prediction: the next profile shows other+cache_write fix-equivalent <=13.949319718982524 ms with matrix and attention unchanged; no fall or a wall rise fails the upper-bound case.

Ranking uses midpoint predicted saving; ranges and upper bounds are not win claims.

## Ruling requested

Cloudy to rule build order. No phi4 candidate run before that ruling. Decode remains out until the 80 gate is met.
