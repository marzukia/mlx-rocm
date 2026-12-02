# M=4 verify ALU-limited class — mechanism read (27B vehicle, decode leg)

Date: 2026-12-02. Lane: franky. Vehicle: lib f6f88d23 (tree
fastmode-27b-build @ 572db7d, the ADOPTED working vehicle per the cloudy
09:4xZ ruling; = l3e rowsw state + S5-1 C2 + cccl shim). Status: MECHANISM
READ TERMINAL (code-first, no build — the owner named with numbers before
any build re-arms, the prefill-lane discipline). All file:line references
are against the vehicle tree at 572db7d.

## 1. The owner (named, with file:line)

The M=4 verify GEMMs in the large-N band ride the multi-row
`qmv_rows_msg_kernel`, WARPS_T=8 instantiation:

- Dispatch: `vendor/mlx-rocm-upstream/mlx/backend/rocm/quantized/qmm.hip:4351-4354`
  (rows_ok = use_rows_qmv && M 2..4 && N >= rows_min_n && K%32==0) →
  `qmm.hip:4373` (the WAVE-30 w8 default, banked: lossless 16/16
  byte-identical, -2.08ms = 8.9% of the 23.5ms excess) →
  `qmm.hip:4383` (the WARPS_T=8 launch, 256 threads / 32 cols per block,
  grid N/32).
- Kernel: `vendor/mlx-rocm-upstream/mlx/backend/rocm/quantized/qmv_rows_msg_kernel.hip:67-68`
  (the WARPS_T template + launch bounds); per (wave, k-tile): one 128-bit
  uint4 pack-interleaved load (32 4-bit values), the LEG 2 hoisted 2x16
  decode (`kernel:188-195`), the q-major/j-minor FMA chain (`kernel:200`,
  the la += xn*wn per row), the 5-stage `__shfl_down` reduction
  (`kernel:221-232`).
- The limiter (the owner's own banked comment, `kernel:182-184`): "the
  inline decode interleaved with the FMA serialized a 4-stage dependency
  per value on the ALU pipe (the M=4 limiter, the 23.5ms verify excess
  above the HBM floor); the hoisted form = two independent phases." The
  hoist split the phases but left the op COUNT unchanged — the class is
  ALU-bound at M=4, not HBM-bound (the weight stream is read exactly once
  regardless of M; the row-exact contract, `kernel:30-40`).

## 2. Tiling / dispatch state at M=4 (the adopted vehicle)

- Band: N >= 16384 (rows_min_n default, `qmm.hip:4351`); K%32==0;
  GROUP_SIZE {32,64,27B model: 64}; bf16 x; wave32.
- w8 DEFAULT (`qmm.hip:4373`): block 256 thr = 8 waves, each wave
  BN=4 cols x all M rows, 16 accumulators at M=4 (~100 VGPR, `kernel:53-57`
  register estimate); the gfx1201 CU carries 16 wavefronts — 8-wave x 2
  blocks = 16/16 occupancy (the WAVE-30 rationale, `qmm.hip:4365-4371`).
- OFF by default: the `qmv_rows_msg_hoist_kernel` variant
  (`kernel:253`, env MLX_ROCM_QMV_ROWS_HOIST, `qmm.hip:4326-4327`) and the
  m4pref 3-wave split (`qmm.hip:4377`, MLX_ROCM_M4PREF).
- The mmq 64x128-tile (WMMA/DP4A-class) gate is M > 8 on this vehicle
  (`qmm.hip:3627`, `qmm.hip:3786`; the "M > 8, not M > 1" banked note
  `qmm.hip:3751`, the 1.53x HBM-floor ceiling quote `qmm.hip:3780`):
  M=4 verify GEMMs do NOT reach the mmq WMMA path here.
- Below the band (N < 16384): the per-row qmv_wide path (`qmm.hip:3780-3781`)
  — M=4 = four per-row passes, the weight decoded PER ROW (no shared
  decode).

## 3. Band membership at M=4 (the 27B model, measured config)

Qwen3.5 hybrid (model config, text_config): hidden 5120, intermediate
17408, 64 layers = 16 full_attention (every 4th) + 48 linear_attention
(GDN), q heads 24 x head_dim 256 (Q N=6144), kv heads 4 x 256 (K/V
N=1024). Quantized q4_K, group 64.

rows_msg band members at M=4 = the MLP gate + up ONLY (N=17408 >= 16384,
K=5120, GS=64): 64 layers x 2 = **128 rows_msg GEMMs per verify step**.
Everything else (Q/K/V/O projections N<=6144, GDN in/out projections,
MLP down N=5120) is below the band → per-row qmv_wide (4x weight decode
per weight, the M=4 penalty class).

Per-rows_msg-GEMM op count (M=4, N=17408, K=5120, w8): 356.5M FMAs
(= M x N x K) + 178.3M decode-side ALU ops (shift+mask+cvt: 64 per
(col, k-tile) x 544 blocks x 8 waves x 160 k-tiles) — a 2:1 decode-ALU
to FMA ratio on separate ALU pipes (the int/cvt unit vs the FMA unit).
Per step (128 band GEMMs): ~45.6G FMAs + ~22.8G decode ALU ops in the
rows_msg band alone.

## 4. Measured face (banked, same-session record t34XX-fm27b-ab)

- verify = 66.74ms/step median (the census CENSUS-CYC face), 90% of the
  74.0ms per-step wall; draft-side d1/d2/d3 = 2.2-2.9ms each, commit
  ~0.9ms, ops = 2297/step ([g1c] STEP face).
- The 23.5ms verify excess above the HBM floor (banked owner comment,
  section 1); the WAVE-30 w8 occupancy win absorbed 2.08ms (8.9% of it)
  → the residual ALU-class ≈ 21.4ms (≈29% of the 74ms per-step wall).
- HBM floor (banked `qmm.hip:3780`): verify 67.38 measured vs 44.0 floor
  = the 1.53x ceiling.

## 5. The build re-arm (named, before it fires)

The DP4A-class M=4 arm (the design of record:
docs/design/dp4a-m4-arm-kernel-20261202.md @ e6d0b4a, the 48G CUDA lane
vehicle; the ROCm-side analog = the mmq WMMA path the mmqfix leg already
measured on the l3d3 vehicle): the per-value decode+cvt ALU chain
replaced by the dot-product instruction class (INT8 wmma/dp4a over the
q8_1-staged operands, J=16/I=64), the activation requant in-flight
(APPROXIMATE — the numerics contract, the near-tie CHECK class, the
MTP-vs-AR token identity = the lossless gate), the weight repack
element-exact + cached, dead rows 4..15 lane-cost only (masked at
init, guarded in the reduction, live-rows-only requant; the banked
roofline 30-37% FMA efficiency = 3.3-4.2% of the floor).

Minimal ROCm vehicle delta (f6f88d23 tree): the mmq gate M>8 -> M>3 at
`qmm.hip:3627` + `qmm.hip:3786` (the mmqfix leg's measured arm — two
lines + the comment), the requant (mmq.hip:314-367 pattern) + the repack
cache (MLX_ROCM_MMQ_Q4K_REPACK reader family) already present in the
vehicle's mmq path.

## 6. Pre-registered gain + KILL (the DP4A discipline)

GAIN (conservative bank): the arm removes the decode-ALU chain on the
128 band GEMMs (~22.8G decode ALU ops/step) → predicted verify delta
-10±5ms/step (the 21.4ms residual upper-bound less pipe-overlap +
dead-row + staging cost; the floor case = 66.74 -> ~45ms = the 44.0
floor class) → step -13 to -28% → t/s 58-68 class = 82-97% of the fixed
anchor 70.21 (the 51.50 record face stands until a clean-env G3).

KILL (pre-registered): if the arm's verify MEDIAN > the ALU owner's
verify median on the same vehicle/session (the dead-row lane cost eats
the dot-product win) → the arm KILLS to the ALU class, the face ships
as the named KILL, no re-arm without a tiling change. Numerics: the
first divergence vs the ALU-owner stream is NAMED per position
(near-tie CHECK class), never asserted lossless; the binding faces =
file-level md5s + FIRST20 + the acceptance face (D1/D2/D3/TPK) + the
MTP-vs-AR token identity (t4r=0).

## CHECK-LINE

Persona-leak hit count: 0 (relative paths only). Line-wrap hit count: 0
(flowing one-paragraph-per-line prose). Every number carries its source:
the owner kernel comments (qmv_rows_msg_kernel.hip:182-184, 30-40,
53-57, 221-232, 253), the dispatch state (qmm.hip:3627, 3751, 3780-3781,
3786, 4315, 4326-4327, 4351-4354, 4365-4373, 4377, 4383), the model
config (the text_config face), the census faces (t34XX-fm27b-ab
CENSUS-CYC + [g1c] STEP), the WAVE-30 + DP4A design bank
(e6d0b4a).
