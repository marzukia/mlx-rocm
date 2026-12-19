# P11 + P11b terminal (12-18, the floor-sensitivity arm + the repeat arm + the W3 floor correction + the P11.3 launch enumeration)

## THE RUNS

### P11 (14:50:16 -> 14:51:29 UTC, 4 runs, 72 s of card)

- k1b1 + k1b2 (the K=1 repeat arm, build-rocm-perf2 md5 1be67146, GGML_PERF_SYNC=1 + GGML_CUDA_DISABLE_GRAPHS=1): offload 3/3 each, [cap] = 0 each, 60030 per-op lines each (59324 in R2 = 231.7/step), decode-only walls 3435.44 / 3491.97 ms (R2 total 3449.94 / 3507.20 including the cache-hit prefill class 14.50 / 15.23 ms), 74.52 / 73.31 tok/s, instrument cost +1091.70 / +1148.96 ms. THE REPEAT ARM REPRODUCES P10: coverage 98.53% / 98.49% = PARTITION (the 85-100% band; the remainders 50.58 / 52.85 ms printed), MUL_MAT 68.97% / 68.47% vs P10 a1 68.96%, the small-op per-call cluster 20.8-26.6 / 21.3-27.0 us (the THIRD floor measurement, the P10 class 20.1-22.8 us). The serialized column is now reproduced in three separate sessions.
- k8a1 + k8a2 (the K=8 sensitivity arm, the a1 build 49f3b547): VOID AS EXECUTED - a CPU build (the fresh cmake without the HIP flags; "no usable GPU found", offload 0/0, [cap] = 0, 0 per-op lines, prefill 5099.93 / 5103.99 ms = 191 tok/s, decode 18813.10 / 18812.41 ms = 13.61 tok/s). The 48 s of card is on the record as the wrong-vehicle instrument cost. The standing offload-line gate caught it (printed per arm, never assumed). The a1 k8 arm is NOT a K=8 reading.
- The read-script defect on the record: the P11 analysis crashed on the k8-cost line (r2wall called with the tag string) before the per-op tables printed; the k1 tables + spread + the floor-corrected columns were re-derived by a one-shot log parse of the same gated runs (the walls json + the per-op lines, the same R2 boundary, the same arithmetic).

### P11b (15:05:30 -> 15:05:38 UTC, 1 run, 8 s of card)

- The rebuild (p11b2, the perf2 cache flag set: GGML_HIP=ON, CMAKE_HIP_ARCHITECTURES=gfx1201;gfx1036, GGML_HIP_GRAPHS=ON, GGML_HIP_MMQ_MFMA=ON, GGML_HIP_NO_VMM=ON, GGML_HIP_RCCL=OFF, Release): md5 051d6fd11def855b329fa84ac4820b24 - DIFFERS from the stamped 2ce781e4ce56be56c8bb7c9539676599 (stated: the stamped build is gone from the box, the build dir was cleaned between sessions; the rebuild is the same source 9ad28c3 + the same flag set; the functional gates decide).
- GATES: offload line present (3), [cap] = 0, per-op lines 60030 (59324 in R2 = 231.7/step) - the GPU build verified, graphs OFF verified.
- THE WALL (before any per-op number): R2 2499.55 ms (9.76 ms/step over 256), 102.87 tok/s, instrument cost +141.31 ms (vs the banked unpatched 2358.24).
- PRE-REGISTERED (i) LANDS: the K=8 instrument cost 141.31 ms vs the K=1 1091.10 ms = 7.72x drop (the expectation: ~8x, the cost is per-sync).
- THE PER-OP TABLE (K=8, the 8-op chunk walls; the group-position bias stated - the pre-ruling's amendment: the k=8 arm does not give per-class GPU shares, the class column is biased by group position): MUL_MAT 809.19 ms (37.21% of op-sum), FLASH_ATTN_EXT 289.88 (13.33%), SET_ROWS 264.22 (12.15%), ROPE 263.23 (12.10%), GLU 261.00 (12.00%), SCALE 260.98 (12.00%), ADD 16.19 (0.74%), GET_ROWS 10.20 (0.47%).
- THE OPS ARITHMETIC (the standing control): ops_seen = 59324 / 256 = 231.7 per step vs ops_expected 232 (the P10 data-derived class, 32 x 7.1 + 3.5) = 99.9% op coverage.
- PRE-REGISTERED (b) LANDS: the aggregate per-op sum 2174.90 ms vs the ~94% target of the un-instrumented wall (2216.75 ms) = -1.9% (within 10%); the coverage 87.01% with the remainder 324.65 ms always printed.
- THE FLOOR-CORRECTED SIDE-BY-SIDE (the K=8 per-op floor 18.2/8 = 2.275 us, the chunk floor 18.2 us / 8 ops; the K=1 P10 a1 per-op floor 18.2 us; the assumption named: the uniform per-op floor): K=8 MUL_MAT 37.75% / FLASH_ATTN_EXT 13.29% / SET_ROWS 12.03% / ROPE 11.98% / GLU 11.87% / SCALE 11.87% / ADD 0.75% / GET_ROWS 0.44% vs K=1 P10a1 MUL_MAT 87.60% / FLASH_ATTN_EXT 7.07% / SET_ROWS 1.68% / ROPE 1.42% / GLU 1.08% / SCALE 0.95% / ADD 0.14% / GET_ROWS 0.06% - the per-class K=8 column DIVERGES from the K=1 floor-corrected column (the group-position bias, stated: it is not a per-class reading; the amended pre-registration rules on (a)+(b) only, and both land).
- DECISION (the amended pre-registration, applied by name): (a) + (b) land -> the floor-corrected shares (matmul ~87.6-91%, attention ~7%, rest ~2.5%) are CONFIRMED ON A THIRD, INDEPENDENT BASIS (the instrument cost 1091.10/60030 = 18.2 us; the small-op cluster 20.1-22.8 us; the k1 repeat cluster 20.8-27.0 us; the k=8 aggregate test). The floor model is robust. Per the standing status: the corrected column is an estimate (a thrice-instrumented one), not settled.

## THE PER-CLASS SPREAD (the (max-min)/mean, the P10 a1 banked + k1b1 + k1b2)

- MUL_MAT 0.89%, FLASH_ATTN_EXT 3.09%, SET_ROWS 6.65%, ROPE 0.91%, GLU 3.29%, SCALE 2.26%, GET_ROWS 2.47%, ADD 1.30% (the max 6.65% = SET_ROWS, the kv-cache write class, the box-state class, stated)

## P11.2 (the W3 floor correction, no GPU - the banked probe + the arithmetic)

- THE PROBE (the 1-run allowance, the artifact banked in w3_callcount.out): N = 200 ops per decode step (3/3 consistent: 16.7187 / 16.9329 / 16.3563 ms, the med 16.3772 ms); the per-call floor = (the W3 probe total 16.0942 - the battery real step wall 13.74 = the 2.3542 ms offset) / 200 = 11.77 us/call (measured; the P10 ruling's 26 us/call estimate from 5.2/200 is SUPERSEDED by the measured probe offset, stated).
- THE W3 TABLE (BOTH columns, the assumption named: the uniform per-wrapped-call floor; the 200 wrapped calls are the rest-class ops - the GEMM classes are nn.Linear and the attention is mx.fast.scaled_dot_product_attention, not in the wrapped set, no probe overhead on those phases - the P7 structural-miss class, stated):
  - serialized (the probe walls): attention 1.36 ms (8.5%), GEMM 6.33 ms (39.7%; qkv 1.41 / o 1.28 / gate_up 2.02 / down 1.61), rest 8.40 ms (52.2%), total 16.09 ms
  - floor-corrected (the 2.3542 ms offset subtracted from the rest phase): attention 1.36 ms (9.9%), GEMM 6.33 ms (46.1%), rest 6.05 ms (44.0%), total 13.74 ms (= the battery wall by construction)
- THE FLOOR-CORRECTED REST = 6.05 ms (not the P10 ruling's ~5.2 estimate; the deviation stated with the arithmetic: 8.40 - 2.3542 = 6.05)

## P11.3 (the launch enumeration for our decode step, the code read, no GPU)

- THE CALL SITES (quoted file:line, the lane-box installed mlx_lm, the venv site-packages path, the phi3 model file - the phi4 class, 32 layers, n_heads 24 / n_kv_heads 8 / head_dim 128):
  - GEMM: phi3.py:95 (qkv_proj, the fused q/k/v Linear), phi3.py:118 (o_proj), phi3.py:128 (gate_up_proj), phi3.py:130 (down_proj), phi3.py:208 (lm_head)
  - attention (the softmax fused inside the kernel): phi3.py:114 -> base.py:110-133 -> mx.fast.scaled_dot_product_attention (base.py:129-132)
  - rope: phi3.py:107-108 -> positional_encoding.py:44-50 -> mx.fast.rope (positional_encoding.py:45)
  - kv-cache write: phi3.py:109 -> cache.py:347-352 (KVCache.update_and_fetch; the steady-state slice assignment; the growth path = the zeros + the concatenate per 256-step block, cache.py:353-370)
  - norms: phi3.py:152 (input_layernorm), phi3.py:154 (post_attention_layernorm), phi3.py:188 (the final norm) - nn.RMSNorm
  - elementwise: swiglu (activations.py:10-12: nn.silu(gate) * x, the compiled op), the adds (phi3.py:153, phi3.py:155)
  - copies: the transposes (phi3.py:102-104, phi3.py:117); the mx.split calls (phi3.py:97-99, phi3.py:129) = views, no launch
  - the generate side: generate.py:425 (logits - mx.logsumexp(logits, keepdims=True)), the greedy sampler (the argmax)
- THE LAUNCHES PER TOKEN (the code-derived count, 614): GEMM 129 (4 x 32 layer linears + the lm_head), attention 32 (the fused SDPA), rest 453 (rope 64, kv write 64, transpose 128, rmsnorm 33, swiglu 64 (silu 32 + mul 32), add 64, embed 1, the final norm 1, logsumexp 1, sub 1, argmax 1)
- THE RECONCILIATION (stated): the probe's N = 200 counts the wrapped mx.* op-creation calls only; the gap to 614 = the unwrapped classes (nn.Linear 129, nn.RMSNorm 33, mx.fast.rope 64, mx.fast.sdpa 32) + the view-class ops (the mx.split/reshape chains, no kernel) - the P7 structural-miss class

## THE BANKS + THE RECORD

- reports/p11-1218 (13 files: the 5 raw server logs + the 5 walls json + the 3 session logs + the manifest excluding the self-entry) on the box; the tracked scrubbed copy in evidence/p11-1218/raw (the 7 identifier families, 0 hits at the tip)
- the k8 a1 void arm on the record (the 48 s, the CPU-build signature, the gate caught it)
- the p11b md5 difference on the record (051d6fd1 vs the stamped 2ce781e4, the stamped build gone from the box; the offload gate + the [cap]/per-op counts = the functional discriminators)
- the read-script defect on the record (the k8-cost line crash; the k1 data re-derived by the one-shot parse)
