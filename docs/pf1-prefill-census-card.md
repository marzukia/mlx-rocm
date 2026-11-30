# PF-1 card — the 27B PREFILL parity line: CENSUS leg (helium, GPU[1] pinned, no build)

Date: 2026-11-30 (box session 05:30-05:37Z, helium / box user, 2x gfx1201 "AMD Radeon AI PRO R9700" (Navi 48, 32 CU), ROCm 7.2.0 userland at $HOME/h27b-bench/rocmroot; battery card = HIP_VISIBLE_DEVICES=1 = kfd agent 1 = PCI 0b = **rocm-smi GPU[0]** per the placement probe; the serve lane (PCI 0e = rocm-smi GPU[1]) was idle at leg start — no vLLM processes, health 000 — and was untouched). Contract: PF-1 CENSUS leg (op order 2026-11-30 parallel lanes; drop.junkyard d4f1a509e5c99f4894e12cd7, binds verbatim).

## LEAD — the dominant consumer, its share of the prefill wall, and the verdict

**The dominant consumer is the mmq_q4k_g64 deep-M Q4_K GEMM class — 83.3% of the record prefill wall (9153.3 of 10981.2 ms, the census window) — and the single largest shape is the gate/up GEMM 512x5120x17408 at 3831.3 ms = 34.9% of the wall.** The non-kernel launch/host/sync bucket is **2.1%** (229.7 ms, an upper bound that includes the instrumentation's own sync overhead).

**VERDICT (smoke-vs-record, with numbers): the 3x lives in the KERNELS, not the pipeline.** On the record invocation the per-shape GEMM faces run at 19.0-24.4 GB/s = **3.3-4.2% of the 583 GB/s sustained memory floor** (177.1 GB/pass of GEMM traffic would move in 304 ms at the floor = 30.1x faster than the measured 9153 ms) and at 21.3-25.8 TFLOPS = **30-36% of the FMA roofline at the measured sustained sclk** (the prefill M=512 class is deep past the WAVE-21 crossover M~2.3-3.0 = the compute-bound regime, and the kernel is at a third of that yard). The anchor itself is the control: 1159.98 t/s = 4096 in 3.531 s must deliver the same 209.9 TFLOP of GEMM plus attention/GDN/glue in 3.531 s = an implied GEMM-only rate >=59.4 TFLOPS = >=83.4% of the 71.3 TFLOPS peak at the measured clock — so roofline-class prefill is reachable on this die, and the 3.01x gap (10.73 s vs 3.53 s) is kernel-bound: >=5.6 s in per-shape GEMM efficiency (9153 ms measured vs <=3531 ms at the anchor-implied rate) plus the attention/GDN/glue kernel classes, with ~2% of the wall in the pipeline bucket. The pipeline (chunked-512 eval+clear protocol, launches, host glue) is NOT the 3x.

## G1 canary (the record face reproduced, VERBATIM invocation)

The record battery = gauntlet-mlx-bench/t3376_arm_rows.sh OFFICIAL (the 385.4 leg): PYTHONPATH=$HOME/wheel-t3368/staged (lib 2d68ac6ef664908cccbbda5aa70be988, core 10c1b83112d5c85c9565def3a61c2dcc), T3298_PREWARM=1 T3298_ROUNDS=4 T3298_CLEAR_BEFORE_DECODE=1 T3298_CHUNK_SIZE=512 MLX_MTP=4 MTP6_PREFILL_FILL=1 MTP_4BIT=1 MTP_MAX_TOKENS=256 MTP6_DRAFT_HEAD=bf16 MTP6_HEAD_H=postnorm MLX_ROCM_SDPA_S4VA=1 MLX_MMQ_CFG=1 MLX_ROCM_M4ROWEXACT=0, model $HOME/models/Qwen3.8-27B-4bit, prompt p4096.txt (4096 tokens).

| prefill face (t/s) | prewarm (cold) | round 1 | round 2 | round 3 | round 4 | median |
|---|---|---|---|---|---|---|
| S1 this run (record wheel) | 312.7 | **384.9** | **380.7** | **381.7** | **382.1** | 381.9 |
| banked t3376 (11-22) | 321.1 | 385.4 | 381.0 | 384.8 | 386.9 | 385.1 |
| banked t3372 (11-22) | 359.3 | 383.5 | 383.7 | 387.2 | 385.4 | 384.6 |
| S3 this run (d89 bare) | 252.0 | 291.5 | 290.5 | 291.7 | 292.7 | 291.6 |

**G1 PASS**: the record face 385.4 +/- session class (381-387) reproduced on GPU[1] — 384.9/380.7/381.7/382.1, median 381.9 (this run) vs 385.1/384.6 (banked); the decode trajectory is bit-identical class (D1ACC=123 D2ACC=44 D3ACC=3, TOK_PER_STEP=2.328, same as the t3376 bank); the [cfgq4k] dispatch counts are 16040 per 5 passes = identical to the t3376 bank (the mmq_q4k routing is verbatim).

**Wheel-confounder arm (named, quantified)**: the contract's G1 names the "d89 wheel"; the verbatim record invocation stages the t3368 wheel (that is how 385.4 was produced). The d89-bare arm (same invocation, PYTHONPATH staging removed, venv lib d89fe540817c454b138026a65ab1456d) lands at **291.6 median = -23.6% vs the record wheel** (banked L1b d89 face 294.4-295.1, same class). The clock does not explain it (S3 ran at a HIGHER compute-median sclk, 3202-3231 MHz, than S1's 3121-3158). The mechanism is the mmq_q4k band dispatch class: per-call GEMM ms, t3368 vs d89 (this census vs the banked L1b d89 per-shape): gate/up 3.742 vs 5.136 (-27.1%), down 3.765 vs 5.336 (-29.4%), qkv 2.377 vs 3.189 (-25.5%), out/o 1.512 vs 2.193 (-31.0%), in_z 1.437 vs 1.974 (-27.2%), q_proj 2.743 vs 4.017 (-31.7%), k/v 0.378 vs 0.629 (-40.0%), lm_head 50.55 vs 69.35 (-27.1%) — while the N=48 wmma-dense band is unchanged (0.395 vs 0.382, +3.4% = session noise) and d89 routes 3-4% of the M=512 calls off the mmq band (cfgq4k lines 15525 vs 16040 per 5 passes). The t3368 lib is the "stream-311 mr3" build (11-22) over the d89 W3.1.1 lib (11-21): the delta is the mmq_q4k band tuning.

## The record invocation (what the 385.4 face is)

The `T3298-PREFILL` face (t3298-k2arm-gate.py `_t3298_run_round`) = the trunk prefill of the 4096-token prompt in **8 chunks of 512 rows**: per chunk one `lm(...)` forward (embed + 64 layers + final norm + lm_head) with `mx.eval` + `mx.clear_cache()` between chunks. The face = 4096/wall. It EXCLUDES the MTP catch-up fill (`PREFILL_FILL rows=4096`, ~1.0 s uninstrumented) and the decode rounds. Model (measured config.json, the record): **64 layers (48 GDN linear-attention + 16 full-attention, full_attention_interval=4), hidden 5120, head_dim 256, 24 q / 4 kv heads (GQA 6:1), intermediate 17408, linear heads 16 k / 48 v (128/128 dims), conv kernel 4, vocab 248320** — the contract's "32 layers, 24 GDN + 8 full-attn" is half of the measured geometry; the census uses the measured one.

## Phase 0 — the prefill path on main 3e84320e (code-first read, off-box)

### (a) The large-M GEMM dispatch (qmm.hip)

Entry: the quantized_matmul op (vendor/mlx-rocm-upstream/mlx/backend/rocm/quantized/qmm.hip, dispatch block :3605-3920; `should_prefer_dequant` at :3743). For the record prefill (M=512, Q4_K gs64 affine, bf16 x, transpose, batch 1, native WMMA on gfx1201), the routing is:

1. **mmq_q4k_g64** (ggml mmq Q4_K x Q8_1 INT8-WMMA port, "P1 plan-B (2026-11-16)", default ON; gate: M>8, N%16==0, gs64, K%64==0, bits 4/6/8 + **K%256==0 && N%128==0** — qmm.hip:~3762-3802, call at :3795). Recipe R6: I=128/J=128/nthreads=256, smem 57856 B (the wheel's own [cfgq4k] line: `J=128 nthreads=256 cfg.I=128 nbytes=57856`). The band the M=512 prefill lives in — x is pre-quantized to Q8_1 in-op (the xquant launch the 9c lever-1 dedup targeted).
2. **qmm_wmma_dense_kernel** (64x128 tile, block 128 — qmm.hip:3803-3827) for the shapes the mmq band can't serve: **N=48 (in_proj_a/b): 48%128 != 0 -> this band, a 128-wide column tile on a 48-wide matrix (62.5% of the tile wasted)**.
3. **Dequant + rocBLAS GEMM** (qmm.hip:3829+; LRU DequantCache; fp8 e4m3 sub-path for M>=64) — when `force_dequant_gemm` or M >= crossover.
4. **QMV decode kernels** (M below crossover): `select_qmv_qmm_crossover_m_threshold` (qmm.hip:786) with Rdna4 tuning `{tile 32, small 40, medium 28, large 18}` (rocm/device/config.h:148-149); the opt-in rows/mr3 band (M=2..4, N>=16384) at qmm.hip:4300-4470 (MLX_ROCM_M4ROWEXACT variants :4318-4351) — DECODE-only; the record run carries MLX_ROCM_M4ROWEXACT=0.

At M=512 every prefill GEMM is far past the crossover (18-40): the mmq band takes 7 of 8 shapes (all K=5120/6144/17408 with N%128==0), wmma-dense takes N=48. Confirmed on the record log: [cfgq4k] M=512 per-shape counts (this S1 run): N=17408 x5120, N=5120(K=6144) x2560, N=5120(K=17408) x2560, N=6144 x1920, N=10240 x1920, N=1024 x1280, N=12288 x640, N=248320 (lm_head) x40, per 5 passes — **N=48 absent = the wmma-dense band** (identical counts to the t3376 bank).

### (b) The attention path

`scaled_dot_product_attention.cpp` use_fallback ladder (:175-215). Prefill chunk (qL=512, D=256, bf16, no array mask): the vector gate `supports_sdpa_vector` (scaled_dot_product_attention.hip:237, `query_sequence_length < 4` — FALSE at qL=512) rejects; **sdpa_flash_wmma is taken** (the wmma_ok gate :194-199; supports flash_attention_wmma.hip:560-574, D in {64,128,256}; kernel sdpa_flash_wmma flash_attention_wmma.hip:592, BM=BN=64 WMMA flash; kL grows 512->4096 across the 8 chunks). Decode (qL<=4; qL==4 only under the record's MLX_ROCM_SDPA_S4VA=1): **kernel_sdpav_1pass** (scaled_dot_product_attention.hip:72, dispatch :335, grid (H,qL,B), block 1024). The fattn port (MLX_SDPA_FATTN) is OFF on the record env.

### (c) The GDN scan

GatedDeltaNet.__call__ (qwen3_5_tree.py:251-563): in_proj GEMMs -> conv1d(10240ch, k=4, grouped)+silu on [conv_state|qkv] -> split/reshape -> normalize_qk (2x mx.fast.rms_norm + scale, gated_delta.py:34-46) -> **gated_delta_update** -> RMSNormGated -> out_proj. Prefill T=512 (Dk=Dv=128, bf16, ratio 3): the C++ **chunked scan** (gated_delta_update.cpp:299-365 under the T>8 prefill gate at :261; R4D port: r4d_gdn_gate_prep_c64_bf16 + r4d_gdn_kkt_solve_k128_c64_bf16 + r4d_gdn_chunk_scan_k128_v128_c64_bf16, one launch-triple per GDN layer per chunk; 8 serial 64-token chunks per T=512); the per-token op-loop is the geometry-out/mask fallback. Decode T<=4: the gdn_fused_step_tape C-op (runtime-confirmed this leg: GDN_TAPE_CALLS=384 prewarm = 48 layers x 8 steps, 0 in the prefill window).

### (d) The non-GEMM glue

embed_tokens (248320x5120 gather, bf16), RMSNorm x2/layer + RMSNormGated x48, swiglu, KV-cache append on the 16 full-attn layers (queued before the SDPA call -> drained into the attn bucket by the INSTR method), the MTP fill (4096 x 1-layer MTP forwards, separate face, EXCLUDED from the T3298-PREFILL wall), and the driver-level per-chunk `mx.eval` + `mx.clear_cache()` (the inter-chunk host gap — the record protocol's pool-trim class, t3298-k2arm-gate.py:~560-600).

## Phase 1 — the census on the record invocation (INSTR class, the L1b pattern)

S2 = the same record vehicle + env through l1b_wrap.py (the banked t3316 per-op sync-boundary wrap, PREWARM=1 ROUNDS=1 -> the round-1 window = exactly 1 prefill pass, 8 chunks; per-(scope,M,K,N) gemm ms, class buckets, scope walls; no build). INSTR wall 10.982 s (373.0 t/s) vs the uninstrumented record 10.74 s median (10.641 s round-1) = +2.3-3.2% instrumentation overhead (the banked L1b class). Roofline cited at the census window's measured compute-median sclk = 2864 MHz (section sustained 3087 MHz; see the clock faces below — WAVE-21 F2).

### The per-shape table (the census deliverable; record wheel, round-1 window)

| shape (M,K,N) | calls | ms/pass | ms/call | GB/s | %floor (583) | TFLOPS | roof% @2.864GHz |
|---|---|---|---|---|---|---|---|
| 512,5120,17408 (gate+up, mmq_q4k) | 1024 | 3831.3 | 3.742 | 19.6 | 3.4 | 24.4 | 36.9 |
| 512,17408,5120 (down, mmq_q4k) | 512 | 1927.4 | 3.765 | 19.4 | 3.3 | 24.2 | 36.7 |
| 512,5120,10240 (in_proj_qkv, mmq_q4k) | 384 | 912.8 | 2.377 | 19.0 | 3.3 | 22.6 | 34.2 |
| 512,6144,5120 (out_proj+o_proj, mmq_q4k) | 512 | 774.1 | 1.512 | 19.3 | 3.3 | 21.3 | 32.3 |
| 512,5120,6144 (in_proj_z, mmq_q4k) | 384 | 551.8 | 1.437 | 20.3 | 3.5 | 22.4 | 34.0 |
| 512,5120,248320 (lm_head, mmq_q4k; init scope) | 8 | 404.4 | 50.553 | 19.3 | 3.3 | 25.8 | 39.1 |
| 512,5120,12288 (q_proj, mmq_q4k) | 128 | 351.1 | 2.743 | 19.4 | 3.3 | 23.5 | 35.6 |
| 512,5120,48 (in_proj_a/b, wmma_dense; N%128 fail) | 768 | 303.5 | 0.395 | 13.7 | 2.4 | 0.6 | 0.9 |
| 512,5120,1024 (k+v_proj, mmq_q4k) | 256 | 96.8 | 0.378 | 24.4 | 4.2 | 14.2 | 21.5 |
| **GEMM total** | **3976** | **9153.2** | — | 19.4 (wtd) | 3.3 | 21.8 | 33.0 |

GEMM traffic per pass = 177.1 GB -> **304 ms at the floor (30.1x the measured 9153 ms)**; GEMM FLOPs per pass = 209.9 TFLOP (the per-shape 2*M*K*N sum over the 9 shapes + lm_head init) -> the anchor's 3.531 s implies >=59.4 TFLOPS GEMM-only (>=83.4% of the 71.3 TFLOPS peak at 3.087 GHz). Yardsticks: floor 579.3-586.7 GB/s sustained (L1-PRE of record, cited, not re-measured; 16 GB 581.0-581.7 / 32 GB 586.4-586.7); roofline = Navi 48 32-CU bf16 spec-anchored 55.4 TFLOPS @ 2.4 GHz linear in the MEASURED sclk (36.9% at the census round's 2864 MHz; 30.6% at the section sustained 3087 MHz — same class).

### The class buckets + the non-kernel bucket (the smoke-vs-record discriminator)

| bucket | ms/pass | % of wall (10981.2) | mechanism class |
|---|---|---|---|
| gemm (trunk, prefill scope) | 8748.9 | 79.7 | the 9 shapes above |
| gemm (lm_head, init scope) | 404.4 | 3.7 | mmq_q4k, outside the trunk scope by construction (qwen3_5_tree.py:689-716) |
| attn (SDPA flash_wmma D=256) | 1069.1 | 9.7 | 128 calls (8 chunks x 16 full layers); drains q/k-norm+rope |
| gdnstate (normalize_qk + gated_delta_update chunked scan) | 337.3 | 3.1 | 384 layer-chunks x 2 ops; the C64 scan triple inside |
| conv (conv1d+silu) | 108.5 | 1.0 | 384 calls |
| mlp (swiglu) | 81.5 | 0.7 | 512 calls |
| norm (RMSNorm) + gdnmisc + model | 1.8 | <0.1 | 1288+384+8 calls |
| **kernel sum** | **10751.5** | **97.9** | — |
| **non-kernel residual (launch/host/sync)** | **229.7** | **2.1** | upper bound: includes the instrumentation's per-op-group sync overhead (the INSTR wall is +2.3-3.2% over the uninstrumented record wall, so the production residual is <= this) |

### Top-5 dominant ms consumers (record invocation, per prefill pass)

1. **GEMM 512,5120,17408 (gate+up)** — mmq_q4k_g64 (qmm.hip:3795, mmq/mmq.cuh + mmq-config-rdna4.cuh R6 recipe) — 3831.3 ms = 34.9% of the wall.
2. **GEMM 512,17408,5120 (down)** — same kernel class — 1927.4 ms = 17.5%.
3. **SDPA flash_wmma D=256 (BM=BN=64 WMMA flash)** — flash_attention_wmma.hip:592 — 1069.1 ms = 9.7%.
4. **GEMM 512,5120,10240 (in_proj_qkv)** — mmq_q4k_g64 — 912.8 ms = 8.3%.
5. **GEMM 512,6144,5120 (out_proj+o_proj)** — mmq_q4k_g64 — 774.1 ms = 7.0%.

(top-5 = 8514.7 ms = 77.5% of the wall; top-2 = 52.4%; all five are the two kernel classes: the deep-M mmq Q4_K GEMM and the D=256 WMMA flash.)

### Clock face per round (WAVE-21 F2; battery card, 150 ms sampler, the compute sub-window median)

| round | prefill face (t/s) | sclk compute min/med/max (MHz) | mclk |
|---|---|---|---|
| S1 r0 (prewarm, cold) | 312.7 | 41/2858/2866 (mixed load+compute) | 875 (cold) |
| S1 r1 | 384.9 | 41/3158/3241 | 1258 (max) |
| S1 r2 | 380.7 | 41/3131/3204 | 1258 |
| S1 r3 | 381.7 | 41/3139/3194 | 1258 |
| S1 r4 | 382.1 | 41/3121/3212 | 1258 |
| S2 census round | 373.0 | 2845/2864/3225 | 1258 |
| S3 r1-r4 (d89) | 291.5-292.7 | 41/3202-3231/3331 | 1258 |

The 41 MHz rows = the inter-round DPM dips (the sampler straddles the ~1 s fill + host phases); the sustained compute face is the reference state (3.09-3.23 GHz class, mclk at the 1258 max). The banked record smi log (5 s cadence) shows the same class (2508-3127 under compute). The d89 arm ran at a HIGHER sclk (3.20-3.23) yet 23.6% slower -> the wheel delta is dispatch-class, not clock.

### CU-count named source (WAVE-21 F1)

The wheel's own bound line, printed at every vehicle start (S1/S2/S3): `[mlx-rocm] bound HIP device 0: gfx1201 (AMD Radeon AI PRO R9700) cus=32 warp=32 lds=64KB` = **32 CUs, wave 32, LDS 64 KB**. Cross-checks this leg: hipDeviceGetAttribute(13)=0 and (16)=0 in userland (the L3 banked probe's class — the on-box attribute enums read 0), so the wheel bound line is the named source of record; the roofline % above uses 32 CUs x the spec-anchored per-GHz peak.

## Smoke-vs-record verdict (with numbers)

- **Pipeline owns: 2.1% of the wall** (229.7 ms non-kernel residual on the record invocation; the chunked-512 eval+clear protocol, launches, host glue — an upper bound including instrumentation syncs).
- **Kernels own: 97.9% of the wall**, of which **GEMM = 83.3%** (9153 ms at 3.3-4.2% of the memory floor / 30-37% of the FMA roofline), attention 9.7%, GDN+conv 4.1%, glue 0.8%.
- The open question — "where does the 3x live, in the kernel shapes or in the pipeline?" — resolves to **the kernel shapes**: the record invocation's per-shape faces are 30.1x off the memory floor and 2.7x below the anchor's implied GEMM rate (21.8 vs >=59.4 TFLOPS), while the non-kernel bucket (2.1%) cannot carry a 3.01x.
- The contract's banked control (the 9c vehicle's "smoke-class faces 1134.16 WIP-SMOKE + 1142.13 BASE-16 = 97.8-98.5% of the anchor"): the 9c logs of record (s52run9c WIP-SMOKE/BASE-16) show these numbers are the 9c vehicle's **decode MS-STEP p50 faces** (the ledger column header; the ab3 re-runs reproduce the exact values: 1131.457/1140.566 ms/step, decode 0.87-0.88 t/s), while that vehicle's own PREFILL face is `PREFILL-OK prefill_wall=190.3s` = **21.5 t/s = 1.9% of the anchor**. The "98% of the anchor" framing is a units artifact of the 9c ledger (the decode ms/step values happen to sit numerically near the 1159.98 pp anchor). It does not re-litigate 9c (parked); it matters here because it removes the premise "the smoke-class kernels reach anchor prefill": BOTH vehicle lines (4bit record 385.4 = 33%, Q2_K-file 9c 21.5 = 1.9%) sit at/under the 3x-class below the anchor in prefill, and the census shows the record line's 3x is kernel-shape efficiency (the 9c line's larger gap is the same class plus the file-vecdot vehicle).
- Both gap classes are code, per the op's standing order: the mmq_q4k_g64 deep-M efficiency (GEMM) and the D=256 WMMA flash (attention) are the named code targets.

## The named fix stack (ranked by expected e2e ms on the record prefill wall, 10981 ms)

| # | fix (code class) | file:line mechanism | ms addressed | expected e2e share | face impact | gate served |
|---|---|---|---|---|---|---|
| 1 | **mmq_q4k_g64 deep-M GEMM efficiency** (Q4_K x Q8_1 INT8-WMMA port at M=512: the 7 mmq-band shapes + lm_head; the per-shape uniform 19-24 GB/s / 21-26 TFLOPS class = a per-tile fixed-cost class in the deep-M regime, ~33% of the FMA roofline) | mmq/mmq.cuh (the MmulQ kernel body) + mmq/mmq-config-rdna4.cuh (R6 tile constants I=J=128, nthreads=256, smem 57856) + the dispatch qmm.hip:3795; the 9c carry (b) binds as the mechanism class (the 2-call cross-launch overlap beat the in-kernel prefetch on the file-vecdot analog) | 9153 | **51.2%** (to the anchor's implied >=83.4%-of-peak GEMM class, 21.8 -> >=59.4 TFLOPS: 9153 -> ~3531 ms) | 381 -> ~764 t/s (2.0x) | the 3x line; the G1 face becomes the regression gate |
| 2 | **SDPA flash_wmma D=256 tile/occupancy** (BM=BN=64 at qL=512->4096 causal growth, 16 layers x 24 heads; or the gated fattn port) | flash_attention_wmma.hip:592 (sdpa_flash_wmma) + flash_attention_fattn.hip (MLX_SDPA_FATTN, present, default OFF) + the use_fallback gate scaled_dot_product_attention.cpp:185 | 1069 | 2.7-4.9% (x1.4-1.7 class) | +30-55 t/s | the attention face of the anchor class |
| 3 | **GDN chunked scan + conv** (the C64 scan triple: 8 serial 64-token chunks per T=512, 384 layer-chunks; the inter-chunk dependency chain) | gated_delta_update.cpp:161+ (r4d_gdn_gate_prep/kkt_solve/chunk_scan C64) + the conv1d kernel | 445.8 | 2.0-2.7% (x1.5-2 class) | +15-25 t/s | the GDN face |
| 4 | **N=48 in_a/in_b band** (wmma_dense 128-column tile on 48-wide = 62.5% waste; 768 calls/pass) | qmm.hip:3803-3827 (qmm_wmma_dense_kernel) OR the in-tree W1 in_ba fusion (qwen3_5_tree.py:262-300, MLX_ROCM_W1_INBA_FUSE=1, default OFF -> 384 N=96 calls) | 303.5 | 1.1-1.6% (x2 class) | +9-13 t/s | the skinny-N dispatch |
| 5 | **non-kernel residual** (per-chunk mx.eval + mx.clear_cache host gap + the allocator trim) | t3298-k2arm-gate.py:~580 (the chunk protocol) + the wheel allocator clear/trim (allocator.cpp) | 229.7 | <=2.1% (upper bound) | +8-10 t/s | the 16 GB VRAM retention class (the trim is load-bearing) |

Stack total: **59.1-62.5% of the wall -> face ~910-1000 t/s = 79-86% of the anchor** at the anchor-implied GEMM class. Closing the final 13-21% needs the GEMM above the 80%-of-peak class and attention/GDN at full anchor efficiency (the same fix classes #1-#3 pushed to roofline) — the census names the classes and the file:line mechanisms; it does not pre-build them.

## RECORD — inline verification (jimmy, 2026-11-30; op order: the prefill line runs inline — the worker draft = 98b2f31/7fbb0d7/098aacc, this session's parse is the record)

Verified against the raw box artifacts (pulled from the results dir and md5-compared):

- **G1 faces exact**: the raw official.log T3298-PREFILL lines = 312.7 / 384.9 / 380.7 / 381.7 / 382.1 (median 381.9) and the raw official-d89.log = 252.0 / 291.5 / 290.5 / 291.7 / 292.7 (median 291.6) — both exact to the card. The decode trajectory (D1ACC=123 D2ACC=44 D3ACC=3, TOK_PER_STEP=2.328) exact from the raw INSTR log.
- **Dump integrity**: the raw T3316-PROF-DUMP (pf1-prof.json) + battery.log are md5-identical to the box copies (cab3a437... / dc2a0728...).
- **Dispatch counts exact from the raw logs**: S1 cfgq4k M=512 = 16040, S2 = 6416, S3 (d89) = 15525 (the d89 off-band delta 515 = 3.2%); the per-shape call counts (1024/512/384/... per pass) re-derive exactly.
- **Arithmetic re-derived from the raw dump**: kernel sum 10751.5 ms (97.9%), non-kernel residual 229.7 ms (2.1%), GEMM 9153.3 ms (83.3%), top shape 34.9% — all match; the 177.1 GB/pass traffic and the 30.1x floor comparison re-check.
- **Clock faces**: the section sclk medians re-derived from the raw clocks.log sampler (S1 2922 / S2 2872 / S3 2875 MHz vs the analysis JSON 2921/2871/2873 = boundary noise); the per-round compute bursts corroborate the card's rows, and the d89-higher-clock face holds (S3 burst medians 3191-3231 > S1 3115-3184) — the wheel delta is dispatch-class, not clock.
- **file:line checked against main 3e84320e**: qmm.hip:3795 (the mmq call), :3743, :786, :4318 (M4ROWEXACT), flash_attention_wmma.hip:592 + :560-574, scaled_dot_product_attention.hip:72 / :335, qwen3_5_tree.py:251 (md5 8d016ec2, the record vehicle) — exact. Four line references corrected in this commit (the cpp wmma gate :185 -> :194-199 under use_fallback :175; the hip supports-vector :240 -> :237; config.h :156-160 -> :148-149; the GDN chunked triple :161+ -> :299-365 under the T>8 gate :261). The mechanisms are unchanged.
- **The 9c units artifact verified on the box of record**: WIP-SMOKE PREFILL-OK prefill_wall=190.3 s (21.5 t/s = 1.9% of the anchor), MS-STEP p50=1131.457 ms/step (the decode face); BASE-16 PREFILL-OK prefill_wall=191.1 s, MS-STEP p50=1140.566 — the 1134.16/1142.13 banked faces are decode ms/step, confirmed.
- **Two corrections from this verification**: (1) the FLOP total — the draft's 200.0 TFLOP/pass undercounted (three shapes left out of the sum: 8.25 + 1.37 + 0.19); the correct total is 209.9 TFLOP, so the anchor-implied GEMM rate is >=59.4 TFLOPS = >=83.4% of the 71.3 TFLOPS peak (the draft's >56.7 / >80% direction holds, the numbers are corrected through the fix stack); (2) persona — the pre-scrub draft carried 53 pattern-hit lines across the card, the runner, and battery.log; neutralized in this commit (content-only, no re-authorship).

## Box discipline ledger

- Locks: gpu.lock.1 (created by this leg, per-card lock for the GPU[1] battery card; held for the whole leg, released at exit); the legacy gpu.lock + gauntlet-gpu-t3298.lock pre-checked FREE (the other lanes' files — untouched, mtimes unchanged at exit: 04:52:56 / 11-29 09:09).
- Serve: no vLLM processes at leg start (health 000; both cards VRAM 59916288 B, 0% use); nothing serve-like on the box, nothing touched (piboy's lane intact).
- Vehicles: all md5s pre=post (both wheels, the 5 vehicle files, the prompt, the model index, the gauntlet tree 17954c273208dd0a9a4c9e08198168c6 = the 11-29 banked tree). No build, no install, no venv writes (the INSTR wrapper runs from the results dir; the wheel/venv are read-only).
- Box exit byte-identical: post boxstat = pre boxstat (VRAM/use both cards, hostmem 27G, /home 25G free); /var/tmp/mlxbench removed; the results dir carries only this leg's files.
- Artifacts on the box: $HOME/gauntlet-results/t34XX-prefill-parity-pf1-census/ (battery.log, clocks.log, official.log, instr.log, official-d89.log, pf1-prof.json, dispatch-s{1,2,3}.txt, place-probe.py/.out, cu-probe.py, the copied l1b_wrap.py/t3316prof.py, pf1-census-run.sh).
- Repo: this card + docs/pf1-census/ (pf1-prof.json, pf1-analysis.json, dispatch tables, battery.log) + scripts/pf1-census-run.sh (the runner) + scripts/pf1-analyze.py (the analysis). Commits: leg 1 (runner + Phase 0, 35a45ca) / leg 2 (census + verdict).

Checks: persona 0 (post-scrub, this commit — the pre-scrub draft carried 53 pattern-hit lines; the scrub is content-only) / wrap 0 / format (ruff check + ruff format --check + hermetic pytest + size gate all green at each commit).
