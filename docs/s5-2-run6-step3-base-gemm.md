# S5-2 run 6, step 3 — the base-GEMM efficiency (derived) + the per-kernel weight-traffic derivation

Task 3 of RUN 6: the per-bucket GEMM efficiency % (DERIVED — not measured — labeled) from the per-kernel weight-traffic, against the local floor (step 1) at the in-run decode clock (step 2). The efficiency is `eff% = (weight_bytes / READ_bw) / measured_ms × 100`: the ratio of the theoretical weight-streaming minimum (the time to stream the bucket's quantized weights at the read floor) to the measured per-bucket time (run 3). The per-bucket weight bytes come from a model-load census of the actual loaded `.gguf` tensors (the `mx.load` dict, categorized by projection name), so the census matches the run-3 kernel classes exactly (ATTN 68 = 17×4, GDN 144 = 48×3, GEMM_OTHER 195 = 65×3, LMHEAD 1).

## The per-kernel weight-traffic derivation (the census, the exact per-bucket weight bytes)

| bucket | weight bytes | tensors (=layers×projs) | per-step read | run-3 ms/step | read:write |
|---|---|---|---|---|---|
| GEMM_OTHER (MLP) | 5.70286 GB | 195 (65×3) | 5.70 GB | 980.7 | ~1259:1 |
| GDN_GEMM | 1.81666 GB | 144 (48×3) | 1.82 GB | 609.8 | ~1539:1 |
| ATTN_GEMM | 0.58491 GB | 68 (17×4) | 0.58 GB | 139.7 | ~1681:1 |
| LMHEAD | 0.41718 GB | 1 | 0.42 GB | 43.4 | ~420:1 |

Total loaded weights 8.9744 GB (866 tensors) — the `.gguf` file is 8.985 GB, so the weight bytes dominate the file (the metadata/scales are a negligible fraction). The read:write ratio is ~420–1681:1 for every bucket, confirming the GEMM is read-dominated (weight-streaming): each M=1 GEMM streams its full quantized weight matrix and writes a single output row.

## The per-bucket efficiency % (derived, at the in-run decode clock)

Framed at the in-run decode clock (step 2: sclk level-1 ~3300 MHz, mclk 772 MHz, dcefclk 219 MHz). The read floor is scaled to the in-run mclk: `READ_inrun = 584 GB/s × (772/1258) ≈ 358.7 GB/s` (the HBM bandwidth is taken as roughly proportional to the mclk — a first approximation, labeled). The effective read bandwidth of the GEMM is `weight_bytes / measured_ms`.

| bucket | theoretical min (ms) | measured (ms) | eff % (in-run) | eff % (boost 584) | effective read BW |
|---|---|---|---|---|---|
| GEMM_OTHER | 15.9 | 980.7 | 1.62% | 1.00% | 5.81 GB/s |
| GDN_GEMM | 5.06 | 609.8 | 0.83% | 0.52% | 2.98 GB/s |
| ATTN_GEMM | 1.63 | 139.7 | 1.17% | 0.73% | 4.19 GB/s |
| LMHEAD | 1.16 | 43.4 | 2.68% | 1.72% | 9.61 GB/s |

## The efficiency caveat (why the % is low — and what it is and is not)

The efficiency % (the ratio of the pure weight-streaming minimum to the measured GEMM time) is **low (~0.8–2.7%)** because the KQLinear GEMM is a **quantized gather** (`kquant_file_gather`), not a pure contiguous streaming read: it streams the quantized blocks in the kquant-file layout (a scattered/structured read) with the dequant + single-row matmul on top, so its effective read bandwidth is ~3–9.6 GB/s — roughly two orders of magnitude below the pure streaming floor (358.7 GB/s in-run / 584 GB/s boost). The run-3 record's "kernel time is dominated by weight streaming" is still consistent: the time is dominated by *reading the weights*, but the *read* is the gather (a much slower read than a pure streaming read), so the ratio to the pure-streaming minimum is small.

**This is a DERIVED value, not a measurement** — it is the ratio of the (approximate) in-run read floor to the run-3 measured per-bucket time, and the mclk scaling of the read floor is a first approximation. The % should be read as "the KQLinear quantized-gather GEMM runs at ~1–3% of the pure contiguous weight-streaming bandwidth, i.e. ~40–120× the streaming minimum", not as a kernel quality grade. A direct per-kernel measured efficiency (timing the gather itself against a matched streaming read at the same mclk) is the follow-up that would replace the derivation.

Run hygiene: the census is a model-load leg (the `mx.load` of the 8.97 GB of weights, 6.9 s load); it exited RC=0, the box was clean pre/post (kfd free), and the SharedSignalPool teardown warning is the named RUN-7 leak class (non-fatal).
