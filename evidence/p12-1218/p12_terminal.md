# P12 terminal (12-18, the per-launch cost measured + the prefill side + the fusion design, the P11+P11b ruling's P12 order)

## P12.1 (the per-launch cost, measured directly; 1 run, ~1 s of card, 15:15:47 -> 15:15:48)

- GATES: the device-bound line present (1), the probe md5 a42495e86496d03618ae39e4cfa7ba98, the wheel core .so md5 56ca6a3b12aa10d78895404f7b93a3dc (the arm-own record - no build for this arm, the installed wheel is the vehicle; the standing fix applied: the md5 is the arm's own record, never a previous arm's build).
- THE MEASUREMENT (our own wheel, the installed battery wheel, the venv python; the dependency chain y = y + 1.0, N tiny elementwise ops on the same 1024-float tensor, med3 each, the wall = the eval of the pre-built chain):
  - N=100: 0.5826 ms (the 3 runs 0.5729 / 0.5826 / 0.5899)
  - N=400: 2.2513 ms (2.2498 / 2.2513 / 2.2516)
  - N=1600: 8.9312 ms (8.8981 / 8.9312 / 9.0858)
  - THE SLOPE: the endpoint (w1600 - w100)/1500 = 5.57 us/op; the 3-point fit = 5.57 us/op (the per-op cost is flat across N: 5.58 / 5.63 / 5.58 us - the launch-dominated class).
- THE KILL: the "13 us each" arithmetic (the 6.05 ms rest / 453 launches) is replaced by the measurement: the GPU-side per-launch cost (launch + execution of the small-op class) = 5.57 us. The 13 us was the total per-launch including the Python dispatch; the decomposition below separates the two.

## THE REST BUCKET DECOMPOSITION (decode, per token, from the measured slope + the banked W3)

- the rest bucket 6.05 ms/token (the W3 floor-corrected rest, the banked P11.2) = 2.52 ms (the GPU-side launch + execution portion: 453 launches x 5.57 us, the measured slope) + 3.53 ms (the Python dispatch: the eager per-token model() call - the C++ forward / the compiled-graph class).
- the fusion lever (the launch portion) = 2.52 ms/token; the graph-capture lever (the Python dispatch portion) = 3.53 ms/token (the dormant decode_capture_* + DecodeArena class).

## P12.2 (the prefill side of the same bucket, no GPU, read only)

- THE PREFILL LAUNCHES PER TOKEN (the code-derived count, the P11.3 call sites, the L=975 prefill step - the battery prompt in one step): the per-layer class is once per step, amortized over L: total 614/975 = 0.63/token; GEMM 129/975 = 0.132/token; attention 32/975 = 0.033/token; rest 453/975 = 0.465/token (rope 64/L, kv write 64/L, transpose 128/L, the two norms 64/L, swiglu 64/L, the adds 64/L, embed 1/L, the final norm 1/L, the generate side 3/L).
- THE BANKED PREFILL TABLE (the 12-17 paper, the section-2 buckets): the prefill wall 216.7 ms (975 tokens), attention 43.1 ms (17.9%), GEMM 62.7 ms (26.1%), rest 110.9 ms (51.2% = 216.7 - 43.1 - 62.7).
- THE READ: the same small-launch class dominates prefill too (the rest 0.465/token = 3.5x the GEMM per-token count; the rest is 51.2% of the prefill wall) - the fusion campaign moves BOTH legs.
- THE PREFILL REST DECOMPOSITION: 110.9 ms = 2.52 ms (the launch portion: 453 x 5.57 us, the measured slope) + 108.4 ms (the execution: the M=975-row ops, the execution-dominated class) - the prefill leg's fusion saving is the launch portion (2.3% of the prefill rest); the execution portion is a different lever (the kernel-efficiency class, not the launch class).

## P12.3 (the design, as a design - no build yet; the candidates in the order the two counts + the measured slope rank them)

- THE PER-CANDIDATE FUSION SAVING (decode, per token, the measured 5.57 us/launch; the launches removed per candidate):
  - the transposes (phi3.py:102-104, :117): 128/token x 5.57 us = 0.712 ms/token (128 launches removed - folded into the GEMM output layouts / the consumers)
  - rope (phi3.py:107-108 -> positional_encoding.py:44-50): 64/token x 5.57 us = 0.356 ms/token (64 removed - the rope'd k/v written directly into the cache buffer)
  - the kv writes (phi3.py:109 -> cache.py:347-352): 64/token x 5.57 us = 0.356 ms/token (64 removed - fused into the rope kernel's output)
  - the silu+mul pair (activations.py:10-12): 64/token x 5.57 us = 0.356 ms/token (64 removed - one fused swiglu kernel)
  - the adds (phi3.py:153, :155): 64/token x 5.57 us = 0.356 ms/token (64 removed - fused into the preceding op's epilogue)
  - the two norms per layer (phi3.py:152, :154): 64/token x 5.57 us = 0.356 ms/token (64 removed - fused into the following GEMM's prologue / the preceding add's epilogue)
  - the remainder (embed 1, the final norm 1, the generate side 3): 3/token x 5.57 us = 0.017 ms/token
  - the rest class TOTAL: 453/token x 5.57 us = 2.523 ms/token (the upper bound if every rest launch is removed)
- THE BAR (>= 2 ms/token, his): NO INDIVIDUAL CANDIDATE CLEARS (the max = the transposes 0.712 ms) - each is a branch item, not a campaign. The campaign-scale items are the two halves of the rest bucket: the whole-class fusion (2.52 ms, the per-layer batched kernel - the small-op class fused into 1-2 kernels per layer) and the Python-dispatch elimination (3.53 ms, the dormant decode_capture_* + DecodeArena graph mechanism).
- THE DESIGN RECOMMENDATION (for his ruling): the campaign is the per-layer batched kernel (the six candidates as one per-layer fusion, 2.52 ms) + the graph capture (3.53 ms) - the two halves together = the 6.05 ms rest bucket; the individual candidates are branch items (each < 2 ms).

## THE BANKS + THE RECORD

- reports/p12-1218 (2 files: the run log + the probe log, the manifest excluding the self-entry) on the box; the tracked scrubbed copy in evidence/p12-1218 (the 7 identifier families, 0 hits at the tip)
- the P12.1 gate defect class is closed by the standing fix (the arm-own md5 record, the P11+P11b ruling's clause 7)
- the 13 us arithmetic is killed by the 5.57 us measurement (the rest bucket decomposed: 2.52 launch + 3.53 Python dispatch)
