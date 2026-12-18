# P1 terminal (12-18, cloudy priority re-point 09:20Z, the op milestone "min 80% pp across all models"): the phi4 prefill dequant share + the library-chained ceiling, at the battery's own prefill wall

## The setup
- Face: phi4-mini (Phi-4-mini-instruct-q8full, 8-bit affine, group 64, 32 layers x 4 fused GEMM classes: qkv [5120, 3072], o [3072, 3072], gate_up [16384, 3072], down [3072, 8192]).
- Build: the db23de31 base (the c2b venv, the A2 instrument on). The battery wall (the banked M2 base arm, 12-18): 5628.63 tok/s = 58.6% of the 9609.1 reference = 173.8 ms (978 tokens). The probe wall (this session, med3, 8-warm): 143.8 ms = 6800.6 tok/s, the offset -17.3% vs the banked battery wall (the warmup/clock-state class, named on every use; the 12-17 pattern was +10.5% the other way).
- Method: two profile runs in one process (the prefill phase table + the per-class component probe), the w3decode/w2gemm discipline: functional measurement, all medians of 3 clean runs, no profiler. The launcher + script committed before the first run (5024a35, the fix c99a548). The first run died at RUN 1 (rc=1, the 8-bit packed class: uint32 with 4 values per element, the n_in formula corrected; the failed output banked as p1_run1_failed.out).

## The phase table (the probe wall W = 143.8 ms)
| bucket | ms | % of W |
|---|---|---|
| attention (the SDPA, 32 layers, 2.04 ms/layer) | 65.2 | 45.3% |
| GEMM (the full QMM per class, the steady-state cache-amortized) | 62.1 | 43.2% |
| rest (norms, rope, kv-cache, copies, elementwise) | 16.6 | 11.5% |

The 12-17 paper's probe (the fa1459c class, 240.5 ms) split attn 43.1 (17.9%) / gemm 62.7 (26.1%) / rest 110.9 (51.2%): the 12-18 build moved 100 ms out of the rest bucket (the serialized-trace distortion class, the section-7 caveat) and 22 ms into attention (the kernel-class difference, the probe offset named). The component probe (RUN 2) is the datum, not the bucket arithmetic.

## The component probe (per class, per layer call, M=978, med3)
| class | N x K | T_mat (the materialize alone, bf16 out) | T_gemm_full (the full-K Cijk alone) | T_chain (the 1024-block composition GEMM part) | T_deq_block (measured, the strided-slice caveat) | nblocks |
|---|---|---|---|---|---|---|
| qkv | 5120 x 3072 | 0.1716 | 0.3162 | 2.5221 | 0.1050 | 3 |
| o | 3072 x 3072 | 0.1138 | 0.2162 | 1.5218 | 0.0807 | 3 |
| gate_up | 16384 x 3072 | 0.6309 | 0.8263 | 8.4841 | 0.2846 | 3 |
| down | 3072 x 8192 | 0.3323 | 0.6375 | 4.3530 | 0.0827 | 8 |

The T_chain vs T_gemm_full ratio = 6.8-8.0x (the banked w2gemm 7.26x at the down class, consistent): the 1024-block composition (the 8x per-block Cijk + the f32 partials + the one bf16 cast) is ~7x the full-K Cijk. The measured block dequant exceeds the linear-work value (T_mat/nblocks) on all four classes (the strided-slice copy overhead, the caveat named; the ceiling uses the linear-work value, the conservative bound).

## The dequant share of the battery prefill wall (the P1 deliverable)
- The cold first prefill (no cache): sum(T_mat x 32) = 39.95 ms = 23.0% of the banked battery wall (173.8 ms), 27.8% of the probe wall.
- The steady-state battery wall (the GATE2 med3, 8-warm): ~0% - the 12-18 build's effective cap (6.27 GB, the dcache line: effective_cap=6272581632 = the working set, 0 evictions, 125 retained) RETAINS phi4's working set across prefills (the hits=2658 in this run; the M2 bank: hits=1500). The 12-17 churn (129/129 re-materialized every prefill) was the fa1459c class's 12-12 HBM-aware cap (~3.4 GiB < the 7.145 GiB working set) - the mis-sizing the paper's t4090 retraction named. On the db23de31 build the cache already does the fusion's job.

## The ceiling (the library-chained route, the section-9 bit-identical class, B DENIED per the 12-18 op ruling)
Per prefill: current (steady state) = 32 x sum(T_gemm_full) + sum(T_mat)/32 (the cold amortization) + attn + rest; chaining = 32 x sum(T_chain) + sum(T_mat) (the per-block dequant is per call) + attn + rest. The measured wall_new = 620.1 ms vs W = 143.8 ms: the CEILING = 0.23x (the ratio is the offset-invariant datum). The required 1.37x (58.6% -> 80% of the reference: 173.8/127.25) is 6x away. The theoretical max of the materialize-elimination class (the B route, DENIED: eliminate the 39.95 ms cold materialize, keep the GEMM) = 1/(1-0.23) = 1.30x on the cold wall, ~1.0x steady state - under the 1.37x requirement either way.

## The verdict line (the paper's own bar, section 12 gate 4: under ~1.4x = a miss, said as a miss)
STATED MISS. The library-chained fusion (the only surviving bit-identical route) is a net LOSS: the 1024-block GEMM composition is ~7x the full-K Cijk, and the dequant work it replaces is ~0% of the steady-state battery wall (the 12-18 cap retains the working set). The phi4 prefill deficit (58.6% -> the 80% floor, 1.37x) is NOT a dequant-fusion problem: the live buckets are the GEMM itself (43.2% of the probe wall, the 12-17 GEMM-DELTA class: prefill compute-bound, the WMMA arm via the M=978 map miss, the dispatch lever) and attention (45.3%). The dequant-fusion class is CLOSED for phi4 prefill: no GPU minutes, no build, the section-12 spec stays parked (B denied, the library-chained route measured and a miss).
