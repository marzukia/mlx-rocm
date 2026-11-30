# PF-1 card — the 27B PREFILL parity line: CENSUS leg (helium, GPU[1] pinned, no build)

Date: 2026-11-30 (box session, marzuki-helium / andryo, 2x gfx1201 "AMD Radeon AI PRO R9700" (Navi 48), ROCm 7.2.0 userland at /home/andryo/h27b-bench/rocmroot; battery card = HIP_VISIBLE_DEVICES=1). Contract: PF-1 CENSUS leg (op order 2026-11-30 parallel lanes; the drop.junkyard contract d4f1a509e5c99f4894e12cd7, binds verbatim). Line: prefill 385.4 tok/s = 33% of the 1159.98 same-card llama.cpp pp4096 anchor (t3272, MTP K=3, Qwen3.8-27B-UD-Q4_K_M, the mlx p4096 prompt md5-identical) = the 3.01x gap. The census on the RECORD invocation decides where the 3x lives: kernel shapes vs pipeline/launch/host buckets.

## Vehicles (read-only, md5-verified)

- Record wheel (the 385.4 leg's wheel): /home/andryo/wheel-t3368/staged — libmlx.so `2d68ac6ef664908cccbbda5aa70be988`, core.cpython-314 `10c1b83112d5c85c9565def3a61c2dcc` (the t3368 "stream-311 mr3" build, 11-22).
- d89 wheel (the vehicle venv): /home/andryo/gauntlet-vehicle-venv — libmlx.so `d89fe540817c454b138026a65ab1456d`, core `10c1b831...` (the 11-21 W3.1.1 class). Both share the core.so; the lib is the variable.
- Record battery (verbatim): gauntlet-mlx-bench/t3376_arm_rows.sh OFFICIAL env — `PYTHONPATH=wheel-t3368/staged`, T3298_PREWARM=1 T3298_ROUNDS=4 T3298_CLEAR_BEFORE_DECODE=1 T3298_CHUNK_SIZE=512 MLX_MTP=4 MTP6_PREFILL_FILL=1 MTP_4BIT=1 MTP_MAX_TOKENS=256 MTP6_DRAFT_HEAD=bf16 MTP6_HEAD_H=postnorm MLX_ROCM_SDPA_S4VA=1 MLX_MMQ_CFG=1 MLX_ROCM_M4ROWEXACT=0; driver mlx-rocm-dev/t3298-k2arm-gate.py (894099db) via wrap_mtp27b.py (32dac05c); tree qwen3_5_tree.py (8d016ec2); model /home/andryo/models/Qwen3.8-27B-4bit; prompt h27b-bench/prompts/p4096.txt (69852886, 4096 tokens).
- Banked record faces (control): t3376 385.4/381.0/384.8/386.9 (rounds 1-4); t3372 383.5/383.7/387.2/385.4; both legs' smi logs: prefill/decode at sclk 2508-3127 MHz, mclk 1258 (level 5, max), use 98-100%.
- Banked census control (decode line): L1b INSTR on the d89 lib (11-29): prefill gemm 12065.3 ms (round-1 window); t3372 INSTR on the t3368 lib (11-22): prefill|gemm 8915.7 ms, attn 1074.1, gdnstate 338.1, conv 107.6, mlp 79.4, norm 1.5, model 0.0, init|512|5120|248320 (lm_head) 405.2.

## The record invocation (what the 385.4 face is)

The `T3298-PREFILL` face (t3298-k2arm-gate.py `_t3298_run_round`) = the trunk prefill of the 4096-token prompt in **8 chunks of 512 rows**: per chunk one `lm(...)` forward (embed + 64 layers + final norm + lm_head) with `mx.eval` + `mx.clear_cache()` between chunks. The face = 4096 / wall. It EXCLUDES the MTP catch-up fill (`PREFILL_FILL rows=4096`, banked ~1.0 s) and the decode rounds. Model (measured config.json, the record): **64 layers (48 GDN linear-attention + 16 full-attention, full_attention_interval=4), hidden 5120, head_dim 256, 24 q / 4 kv heads (GQA 6:1), intermediate 17408, linear heads 16 k / 48 v (128/128 dims), conv kernel 4, vocab 248320** — the contract's "32 layers, 24 GDN + 8 full-attn" is half of the measured geometry; the census uses the measured one (the 9c vehicle's 65-layer 9B-class tree is a different vehicle).

## Phase 0 — the prefill path on main 3e84320e (code-first read, off-box)

### (a) The large-M GEMM dispatch (qmm.hip)

Entry: the quantized_matmul op (vendor/mlx-rocm-upstream/mlx/backend/rocm/quantized/qmm.hip, dispatch block at :3605-3920; `should_prefer_dequant` computed at :3743). For the record prefill (M=512, Q4_K gs64 affine, bf16 x, transpose, batch 1, native WMMA on gfx1201), the routing is:

1. **mmq_q4k_g64** (ggml mmq Q4_K x Q8_1 INT8-WMMA port, "P1 plan-B (2026-11-16)", default ON; gate: M>8, N%16==0, gs64, K%64==0, bits 4/6/8 + **K%256==0 && N%128==0** — qmm.hip:~3762-3802, call at :3795). Recipe R6: I=128/J=128/nthreads=256, smem 57856 B (the wheel's own [cfgq4k] line: `J=128 nthreads=256 cfg.I=128 nbytes=57856`). This is the band the M=512 prefill lives in — x is pre-quantized to Q8_1 in-op (the xquant launch; the 9c lever-1 dedup targeted exactly this launch).
2. **qmm_wmma_dense_kernel** (64x128 tile, block 128 — qmm.hip:3803-3827) for the WMMA-eligible shapes the mmq band can't serve: **N=48 (in_proj_a/b): 48%128 != 0 -> this band, a 128-wide column tile on a 48-wide matrix (62.5% of the tile wasted)**.
3. **Dequant + rocBLAS GEMM** (qmm.hip:3829+; LRU DequantCache on (w,scales,biases,stream,...); fp8 e4m3 sub-path for M>=64 on fp8-capable devices) — taken when `force_dequant_gemm` or M >= crossover.
4. **QMV decode kernels** (M below the crossover): `select_qmv_qmm_crossover_m_threshold` (qmm.hip:786) with the Rdna4 tuning `{tile 32, small 40, medium 28, large 18}` (device/config.h:156-160); the opt-in rows/mr3 band (M=2..4, N>=16384) at qmm.hip:4300-4470 (MLX_ROCM_QMV_ROWS / MLX_ROCM_M4ROWEXACT variant A/B at :4318-4351) — DECODE-only; the record run carries MLX_ROCM_M4ROWEXACT=0.

At M=512 every prefill GEMM is far past the crossover (18-40): the mmq_q4k band takes 7 of the 8 shapes (all K=5120/6144/17408 shapes with N%128==0), the wmma-dense band takes N=48. Confirmed on the record log: the [cfgq4k] M=512 per-shape counts (t3376 kprof-official.log): N=17408 x5120, N=5120 (K=6144) x2560, N=5120 (K=17408) x2560, N=6144 x1920, N=10240 x1920, N=1024 x1280, N=12288 x640, N=248320 (lm_head) x40, per 5 prefill passes — **N=48 absent from the tag = the wmma-dense band**.

### (b) The attention path

`scaled_dot_product_attention.cpp` use_fallback ladder (:165-215). Prefill chunk (qL=512, D=256, bf16, no array mask): the vector gate `supports_sdpa_vector` (scaled_dot_product_attention.hip:240, `query_sequence_length < 4` — FALSE at qL=512) rejects; **sdpa_flash_wmma is taken** (gate :185; supports flash_attention_wmma.hip:560-574, D in {64,128,256}; kernel sdpa_flash_wmma flash_attention_wmma.hip:592, BM=BN=64 WMMA flash, the kL grows 512->4096 across the 8 chunks). Decode (qL<=4; qL==4 only under the record's MLX_ROCM_SDPA_S4VA=1): **kernel_sdpav_1pass** (scaled_dot_product_attention.hip:72, dispatch :335, grid (H,qL,B), block 1024 = 32 tiles x 32). The fattn port (MLX_SDPA_FATTN) is OFF on the record env.

### (c) The GDN scan

GatedDeltaNet.__call__ (qwen3_5_tree.py:251-563): in_proj GEMMs -> conv1d(10240ch, k=4, grouped)+silu on [conv_state|qkv] -> split/reshape -> normalize_qk (2x mx.fast.rms_norm + scale, gated_delta.py:34-46) -> **gated_delta_update** -> RMSNormGated -> out_proj. Prefill T=512 (Dk=Dv=128, bf16, ratio 3): the C++ **chunked scan** (gated_delta_update.cpp:161+; R4D port: gate_prep + kkt_solve_k128_c64 + chunk_scan_k128_v128_c64, one launch-triple per GDN layer per chunk); the per-token op-loop is the geometry-out/mask fallback (MLX_ROCM_GDN_FALLBACK=1 A/B). Decode T<=4: the gdn_fused_step* tape/slot/slot2/seq C-ops (env-gated; the record env sets MLX_ROCM_GDN_FUSE/T3/T3298 via the mode-4 tape path).

### (d) The non-GEMM glue

embed_tokens (248320x5120 gather, bf16), RMSNorm x2/layer + RMSNormGated x24, swiglu (gate/up mul + silu), KV-cache append on the 16 full-attn layers (queued before the SDPA call -> drained into the attn bucket by the INSTR method), the MTP fill (4096 x 1-layer MTP forwards, separate face ~1.0 s, EXCLUDED from the T3298-PREFILL wall), and the driver-level per-chunk `mx.eval` + `mx.clear_cache()` (the inter-chunk host gap — the record protocol's pool-trim class, t3298-k2arm-gate.py:~560-600).

### Expected dominant shapes + bucket map (the a-priori list)

Per prefill pass (8x512 chunks, 64 layers; 496 trunk GEMM calls/chunk x8 + 8 lm_head):

| rank (a-priori) | shape (M,K,N) | count/pass | band | class |
|---|---|---|---|---|
| 1 | 512 x 5120 x 17408 (gate+up) | 1024 | mmq_q4k | gemm |
| 2 | 512 x 17408 x 5120 (down) | 512 | mmq_q4k | gemm |
| 3 | 512 x 5120 x 10240 (in_proj_qkv) | 384 | mmq_q4k | gemm |
| 4 | 512 x 6144 x 5120 (out_proj+o_proj) | 512 | mmq_q4k | gemm |
| 5 | 512 x 5120 x 248320 (lm_head) | 8 | mmq_q4k | gemm (init scope) |
| 6 | SDPA flash_wmma D=256, qL=512, kL 512-4096 | 128 | — | attn |
| 7 | 512 x 5120 x 6144 (in_proj_z) | 384 | mmq_q4k | gemm |
| 8 | 512 x 5120 x 12288 (q_proj) | 128 | mmq_q4k | gemm |
| 9 | GDN chunked scan (3 launches) | 384 triples | — | gdnstate |
| 10 | 512 x 5120 x 48 (in_proj_a/b) | 768 | wmma_dense (N%128 fail) | gemm |
| 11 | conv1d + silu | 384 | — | conv |
| 12 | 512 x 5120 x 1024 (k+v) | 256 | mmq_q4k | gemm |
| 13 | swiglu / norms / embed | 64/130/8 | — | mlp/norm/model |

Bucket map to measure: (kernel) gemm/attn/gdnstate/conv/mlp/norm/model per shape vs (non-kernel) host gap = T3298-PREFILL wall - class sum (the INSTR upper bound, incl. instrumentation sync overhead). Yardsticks: the L1-PRE sustained floor 579.3-586.7 GB/s (cited, not re-measured) + the FMA roofline at the measured per-section sclk (named source below).

### The WAVE-21 lessons (bind)

- F1 (CU-count named source): the wheel's own bound line — `[mlx-rocm] bound HIP device 0: gfx1201 (AMD Radeon AI PRO R9700) cus=32 warp=32 lds=64KB` (prints at every vehicle start; the runner also carries the L3-class cu-probe: hipDeviceGetAttribute(13) — the on-box L3 run returned CU_COUNT=0 for attr 13, so the wheel line is the primary named source; hipGetDeviceProperties cross-check in this leg). 32 CUs, wave 32, LDS 64 KB.
- F2 (clock face per round): 150 ms rocm-smi sampler (the L1-PRE/L1b banked clock-sampler.py) over the whole leg + section/round epoch markers in battery.log; the roofline % is cited at the section's measured sustained sclk, NOT at a nominal boost. The banked record ran at sclk 2508-3127 / mclk 1258 under compute (its smi log); the 11-29 L1-PRE sustained probe reached sclk 3200 / mclk 1258 on this card.

## Phase 1 — the census on the record invocation

(Runner: scripts/pf1-census-run.sh; results dir /home/andryo/gauntlet-results/t34XX-prefill-parity-pf1-census; lock gpu.lock.1 (created; the legacy gpu.lock is the other lanes' file, pre-checked free).)

- S1 OFFICIAL RECORD (the G1 canary): the t3376 invocation verbatim.
- S2 INSTR CENSUS: the L1b pattern (l1b_wrap.py + t3316prof.py 85e06ea8, byte-identical copies from the L1b dir; per-op sync-boundary walls, per-(scope,M,K,N) gemm ms, class buckets, scope walls; PREWARM=1 ROUNDS=1 -> the round-1 window = 1 prefill pass, 8 chunks).
- S3 OFFICIAL D89-BARE: the t3376 env minus the PYTHONPATH staging (the d89 venv lib) = the wheel-confounder arm.

(Faces + tables + verdict land in the next commits.)
