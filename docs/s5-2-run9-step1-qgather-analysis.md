# S5-2 RUN 9 - step 1: quantized-gather access pattern + occupancy (scope ii + iii, source-banked)

Box: neon (`andryo@100.78.68.72`, dGPU gfx1201 16GB, ROCm 10.1 guest userland).
Source of record: `/home/andryo/build-p2seq @ b9cb137` + WIP diff of record + run-5b fix
+ run-7 leak fix (the state the vehicle venv-r7 lib `bfbb8b01` was built from;
allocator.cpp md5 `1e3f5b0c`, 13 leak-fix markers).
Files pulled to `/tmp/s52r9/` for this analysis (md5-verified against the box):
`qmm.hip` `4c550788…`, `mmq-vec-dot.cuh` `2009af93…`, `mmq.cuh`, `mmq.hip`,
`mmq.cu` (the host config functions), `mmq-config-rdna4.cuh`.

The measurement of record (run 6 step 3, banked): the KQLinear GEMM runs
**61.7x the pure streaming minimum in the GEMM_OTHER bucket** (5.70 GB,
980.7 ms/step, effective **5.82 GB/s** vs the 359 GB/s READ floor at the
in-run mclk 772 state). This step derives, from the kernel source, (ii) the
weight access pattern (contiguity, granularity, prefetch) and (iii) the
occupancy at the in-run clock state - the inputs to the guardrail
discrimination (step 2, the dequant-ALU probe A/B).

## 1. The active path (M = 1 decode, all 408 KQLinear GEMMs/step)

`kquant_file_gemm.hip` -> `mmq_q2k_file` (`qmm.hip` L77-133):
- ktype 10 / mode 0 / axis 0 / M <= 16 (the `MLX_KQFILE_MMQ_M1` gate, the
  as-run env) -> the mmq path is tried.
- `J_best = ggml_cuda_mmq_get_J_best(GGML_TYPE_Q2_K, M=1, fallback, …)`.
  For M = 1 every J gives `ntiles_x = (1 + J - 1)/J = 1`, so `J_best` is the
  **first** J with a valid fallback config that fits `smpbo` - the rdna4
  fallback configs for Q2_K exist only at J = 16/32/64
  (`mmq-config-rdna4.cuh` L96-103, the `CASE(…, fallback_=true)` rows), hence
  **J_best = 16** -> `x_file = true` (`qmm.hip` L148), `stride_kbx = N/256`,
  `stride_row_x = 1` (L154-163) - the P1D-FORKB option-B file layout: the
  weight buffer is read as **[K, N/256] K-major 84B blocks** (the file order),
  no x sram staging.
- `mul_mat_q_case<Q2_K, Q8>` -> `mul_mat_q` kernel (the `x_file` branch,
  `mmq.cuh` L1029-1070) -> per 256-K `kb0`: two
  `ggml_cuda_mmq_vec_dot_q2_K_file` calls (the 0-127 and 128-255 K halves).

So on the vehicle, **every** M=1 KQLinear GEMM (195 GEMM_OTHER + 144 GDN +
68 ATTN + 1 LMHEAD per step) runs the single kernel
`ggml_cuda_mmq_vec_dot_q2_K_file` (`mmq-vec-dot.cuh` L1017-1080). The
"quantized gather" of the run-6 record is this kernel: the Q2_K 84B blocks
are read per-element (2-bit codes, 1 byte per element) by the vecdot threads
directly from global - the gather is the byte-level code extraction, not a
scatter (the blocks themselves stream contiguously).

## 2. Weight access pattern (scope ii) - source-derived

The 84B block (one per 256 n-values per 128-K): 16 scale bytes (4-bit `sc` +
4-bit `mn` per 16 elements), 64 code bytes (1 byte per element, 2 bits each,
6 unused), `d` f16 @80, `dmin` f16 @82. File order = K-major: block (k, c) at
offset `(k*(N/256) + c)*84` (the P1D-FORKB comment, `qmm.hip` L155-160).

Per warp (16 n-rows = one 256-block window, 128 serial k iterations per
128-K half, `mmq-vec-dot.cuh` L1017-1053):

```
const uint32_t dd   = *(uint32*)(blk + 80);        // d + dmin, one 4B aligned
const int sc        = blk[sci];                    // 1-byte SCALAR load
const uint32_t b4a  = *(uint32*)(blk + cbb + 8h);  // 4B scalar (8 code bytes)
const uint32_t b4b  = *(uint32*)(blk + cbb + 8h+4);// 4B scalar (8 code bytes)
...  w8[l] = (float)(q*(sc&15))*d - c2;           // ~5-6 dequant ALU ops/element
...  sum[...] += w8[l]*v;                         // 1 FMA/element (the core)
```

Derived facts:
1. **Contiguity: full stream.** Per warp-k the 16 code bytes are 16
   consecutive bytes of the block (`cbb..cbb+15`, the `16*((b/16)&1)` +
   `32*(b/128)` mapping, L1029-1032); per CTA-k the 4 warps read the whole
   84B block exactly once (64 code bytes + 4x(dd+sc)). J = 16 -> 16
   consecutive blocks = **1344B contiguous** per warp-kb0-k. Nothing about the
   layout forces a scatter: the format is a pure contiguous 84B stream.
2. **Granularity: 4B scalar + 1B scalar, by explicit choice.** The comment at
   L1046-1048 records the gfx1201 finding: an unrolled 8-byte sequence read
   ZEROS on this silicon, so the port keeps 4B scalar loads + a 1-byte scale
   load. **No 16B vectorization, no 128-bit access anywhere in the weight
   path.** Per warp-k: 32 lanes issue 3x4B + 1x1B loads = 128 load
   instructions for 21 unique bytes (16 code + 4 dd + 1 sc); the 16 lanes of
   each h-group read identical addresses (15x issue redundancy, L1-serviced -
   instruction cost, not HBM traffic).
3. **No cross-iteration prefetch.** The 128-k loop is serial: each k's global
   loads (dd/sc/b4a/b4b) are exposed to the full global->register latency;
   there is no double-buffering, no software pipeline spanning k, and no LDS
   staging of the weights (unlike the non-file path's `load_tiles`, and unlike
   the in-tree `kqfg_mr_gemm_kernel` which LDS-stages weights with
   128-bit `ds_read_b128` + double-buffering on the 64-row path).
4. **y side (the "xquant butterfly").** The activations are pre-quantized per
   GEMM call by `mmq_quant_in_q8_1_mmq` (the separate kernel, `mmq.hip` L314,
   launched at L1080-1088) into the 36-word (144B per 128-K) packed q8_1-mmq
   layout - the "d2s6" header (d0/d1 f16 + 6 group sums). Then, per kb0 (256
   K), the GEMM does **two** global->LDS tile loads (J x 40-word region, 36
   valid + 4 zeroed words, `mmq.cuh` L1038-1056) with **four `__syncthreads`**
   per 256-K - a full CTA-wide barrier stall between every 128-K of compute.
5. **Per-call overhead, per KQLinear GEMM (M = 1):**
   - `hipMalloc(xq81, x_total*36)` **per call** (the GFX1201-POOL-BYPASS,
     `mmq.hip` L1055-1060 area; the persistent scratch "exposed the
     intermittent kernel-loss", so the pool was bypassed) + the free;
   - one extra kernel launch (the xquant, K/128 tiles x 144B) before the GEMM;
   - the GEMM kernel itself.
   For M = 1, K = 5120: xq81 = 40 tiles x 144B = 5.76 KB; the xquant traffic
   (read 20KB + write 5.76KB) is small, but the launch + malloc + free are
   ~3 per GEMM call x 408 calls/step = ~1224 extra host/device ops/step.

**The access-pattern verdict:** the 61.7x gap is NOT a contiguity defect of the
Q2_K format (the stream is fully contiguous and read exactly once per CTA-k).
It is the kernel's load structure: 4B/1B scalar granularity (no 16B
vectorization), no cross-iteration prefetch (serial 128-k loop, each k's loads
exposed), 4 CTA-wide barriers + 2 global->LDS loads per 256-K, per-call
xquant kernel + per-call malloc, at the occupancy of section 3.

## 3. Occupancy at the in-run clock (scope iii) - source-derived

`CASE` macro (`mmq.cuh` L208): `(type, nthreads, occupancy, I, J, sram,
K_vram, stream_k, fallback)`. The Q2_K rdna4 rows (`mmq-config-rdna4.cuh`
L96-103): **nthreads = 128, occupancy = 2 waves/CU, I = 64, J = 16,
K_vram = MMQ_ITER_K, stream_k = false** (fallback = true row; the
non-fallback row is the same config). `__launch_bounds__(128, 2)`
(`mmq.cuh` L1127).

For the fattest bucket's shape (N = 17408, K = 5120, M = 1):
- grid: `ntx = ceil(1/16) = 1`, `nty = N/(I/2) = 17408/32 = 544` CTA;
- slots: 29 CU x 2 waves = 58 CTA slots -> **9.38 waves of CTA**;
- per CTA: K/256 = 20 kb0 x [2 x (36-word global->LDS load + 2 barriers +
  128-iteration serial vecdot)] = 5120 inner k iterations, each with 4
  4B/1B global loads exposed;
- per CU: 2 waves x 128 threads = 256 threads -> at most ~256 x (a few)
  loads in flight.

The latency-bound bookkeeping: the 359 GB/s READ floor (banked, mclk 772) is
~110 B/cycle at the ~3.3 GHz in-run sclk state (run 6 card, sclk ~3300 /
mclk 772 / dcef 219). Hiding a ~200-cycle global round trip at that rate
needs ~22 KB of bytes in flight per CU - i.e. ~2000+ outstanding 4B loads -
vs ~256 threads x a small issue-ahead factor at 2 waves/CU. That is the
structural shape of a **load-latency-bound** kernel, and it is the expected
signature of the observed 5.82 GB/s effective (5.82/359 = 1.6% of the floor).

The T3388 banked dp4a port record (trunk 1.42 GB/s vs >= 238 GB/s target,
**6 waves/CU**, serial K-loop latency-bound) is the same class of wall - the
as-run option-B file kernel is the latency-bound shape at 2 waves, and the
trunk dp4a port is the same shape (worse) at 6 waves. Neither is
bandwidth-bound on the HBM side.

Clock state: `rocprofv3` on the box is broken (fleet memory - the run-6
finding); the in-run clock state therefore comes from the 15 s cadence
sampler on the `rocm-smi` busy face (the SYSFS `pp_dpm_sclk` is EBUSY on
this box; the banked state: sclk ~3300 / mclk 772 / dcef 219). The run-9
legs (step 2) carry the same sampler.

## 4. Guardrail framing for the discrimination (step 2 decides)

- **Format/structure class (guardrail 2) is not supported by the source:** the
  Q2_K format streams contiguously; the 2-bit extraction is ALU (O(1) per
  element), not a memory-access-pattern defect; a properly structured kernel
  (16B-vectorized LDS staging of the 1344B contiguous window,
  double-buffered across kb0 - the pattern the in-tree `kqfg_mr_gemm_kernel`
  already implements for the 64-row path - plus higher occupancy) can stream
  the blocks at near-HBM speed. The 61.7x gap sits in the kernel's access
  structure, not in the format.
- The dequant-ALU probe (step 2, scope i) splits the wall between (a)
  dequant ALU (the `q` extract + the `(q*sc)*d - c2` chain, ~5-6 ALU ops per
  element vs 1 FMA core) and (b) the gather/latency structure (section 2.3, 3).
  Small delta -> the wall is the load-latency structure (the named fixable
  cause = restructure the weight fetch: LDS-stage + 16B vectorize +
  double-buffer + occupancy, in-family, guardrail 1). Large delta -> the wall
  is dequant ALU (still fixable in-family: dequant from LDS at wider
  granularity / pre-dequant into registers over a larger k window; guardrail
  1 either way). Either outcome names a fixable cause; the format class
  (guardrail 2) is the fallback only if the probe shows the ALU-free kernel
  still cannot move the wall - which the source says it can, since the
  ALU-free kernel then is a pure contiguous stream at 4B granularity.

Probe of record (built step 2): the `S52R9-DEQKILL` patch on
`mmq-vec-dot.cuh` (the dequant chain removed, the weight loads + the FMA core
+ the y side kept); the probe arm is a timing arm (tokens not gated).

## 5. Leg plan of record (step 2)

- **WIP-SMOKE** (gate 0): 16 tokens, vehicle venv-r7 (`bfbb8b01`, the
  clean-exit variant `c7leak-r7.py`), env unset (the default-on release path,
  mirroring SMOKE-R7), `HIP_VISIBLE_DEVICES=0 HCC_AMDGPU_TARGET=gfx1201
  MLX_KQFILE_MMQ_M1=1`, 15 s clock sampler, one flock holder, box clean pre /
  post. PASS before any GPU investment beyond this leg.
- **Probe build** (gate 1, CPU - runs parallel to the smoke): `cp -a` of the
  as-run tree + the `S52R9-DEQKILL` patch (applied clean, 2 markers); wheel =
  the run-7 recipe (fresh build dir, `/opt/rocm` prefix, gfx1201); probe venv
  = venv-r7 base + probe wheel. Gate: probe lib md5 != vehicle lib md5 +
  import OK.
- **A/B** (gate 2): arm A = vehicle venv-r7 16 tokens; arm B = probe
  venv-r9probe 16 tokens; same env / harness / sampler. A - B = the
  dequant-ALU share of the KQLinear GEMM wall.
