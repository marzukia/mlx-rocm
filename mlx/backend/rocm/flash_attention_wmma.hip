// WMMA-accelerated flash attention for RDNA 3+ (gfx1100+)
//
// Uses rocwmma 16x16x16 bf16→f32 tiles for Q@K^T and P@V matmuls.
// Implements FlashAttention-2 online softmax.
//
// BLOCK_M=64, BLOCK_N=64, 128 threads (4 waves), each wave owns 16 query rows.
// Shared memory ~50 KB for D=128.

#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/rocm/device.h"
#include "mlx/backend/rocm/allocator.h"
#include "mlx/backend/rocm/device/config.h"
#include "mlx/backend/rocm/kernel_utils.hpp"
#include "mlx/dtype_utils.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <cstdio>

#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
#define ROCM_FA_WMMA 1
#include <rocwmma/rocwmma.hpp>
#else
#define ROCM_FA_WMMA 0
#endif

namespace mlx::core {
namespace rocm {

struct FAWmmaParams {
  int B, H, D, qL, kL, gqa_factor;
  float scale;
  int64_t Q_strides[3], K_strides[3], V_strides[3], O_strides[3];
  // Optional LSE output strides for shape [B, H, qL, 1] (float32). Unused when
  // LSE ptr is null. Contiguous layout: LSE_strides[0]=H*qL, [1]=qL, [2]=1.
  int64_t LSE_strides[3];
  int pmode; // 0 off, 3 = phase profiling (the dbg buffer is allocated by the host)
  const float* dbg; // 4096 floats (the FA phase profiling, block 0 only)
  float* scratch; // per-block global S/V staging, outside dynamic LDS
};

// Helper: collaborative load from global to shared memory
// Vectorized (8B = 4 x bf16): the per-element idx/cols + idx%cols division
// prevented the global-load pipelining (the per-load latency serialized the
// pass - the 9.3K-cycle V stage). The 8B vector path has explicit
// preconditions (cloudy finding 1, 7a89200 audit): cols is a multiple of
// 4 (full coverage - no un-loaded tail columns, no groups=0 divide-by-
// zero), the row stride is a multiple of 4 elements (per-row global
// addresses stay 8B-aligned), the base pointer is 8B-aligned (a sliced /
// non-contiguous view is not guaranteed to be), and the LDS row stride
// (STRIDE) is a multiple of 4 elements (LDS row offsets stay 8B-aligned).
// Any precondition unmet falls back to the scalar per-element path (the
// pre-7a89200 staging, safe for any shape). The thread-to-element mapping
// changes, the values do not (bit-exact where the vector path engages).
template <typename T, int STRIDE>
__device__ void load_tile(
    T* __restrict__ dst,
    const T* __restrict__ src_base,
    int64_t row_stride,
    int rows,
    int cols,
    int valid_rows,
    int tid,
    int nthreads) {
  constexpr int VEC = 4;
  const bool vec_ok =
      (cols >= VEC) && (cols % VEC == 0) && (row_stride % VEC == 0) &&
      (reinterpret_cast<uintptr_t>(src_base) % 8 == 0) && (STRIDE % VEC == 0);
  if (vec_ok) {
    const int groups = cols / VEC;
    const int tpr = nthreads / groups;
    const int cg = tid % groups;
    const int r0 = tid / groups;
    for (int r = r0; r < rows; r += tpr) {
      const bool ok = (r < valid_rows);
      uint2 v = ok ? *reinterpret_cast<const uint2*>(
          &src_base[r * row_stride + cg * VEC]) : make_uint2(0, 0);
      *reinterpret_cast<uint2*>(&dst[r * STRIDE + cg * VEC]) = v;
    }
  } else {
    const int total = rows * cols;
    const int per_t = (total + nthreads - 1) / nthreads;
    for (int i = 0; i < per_t; i++) {
      int idx = i * nthreads + tid;
      if (idx < total) {
        int r = idx / cols;
        int c = idx % cols;
        dst[r * STRIDE + c] =
            (r < valid_rows) ? src_base[r * row_stride + c] : static_cast<T>(0.0f);
      }
    }
  }
  // Zero padding columns
  const int pad = STRIDE - cols;
  if (pad > 0) {
    const int total_pad = rows * pad;
    const int per_p = (total_pad + nthreads - 1) / nthreads;
    for (int i = 0; i < per_p; i++) {
      int idx = i * nthreads + tid;
      if (idx < total_pad) {
        int r = idx / pad;
        dst[r * STRIDE + cols + (idx % pad)] = static_cast<T>(0.0f);
      }
    }
  }
}

template <
    typename T,
    bool do_causal,
    int D,
    int BLOCK_M = 64,
    int BLOCK_N = 64>
__global__ void __launch_bounds__(256)
    kernel_sdpa_flash_wmma(
        const T* __restrict__ Q,
        const T* __restrict__ K,
        const T* __restrict__ V,
        T* __restrict__ O,
        // Optional logsumexp output (float32), shape [B,H,qL,1]. Null → skip.
        // Written as LSE_i = m_i + log(l_i) for FlashAttention-2 VJP.
        float* __restrict__ LSE,
        const FAWmmaParams params) {
#if ROCM_FA_WMMA
  constexpr int WT = 16; // WMMA tile size
  // Stage Q/K/V one DW-wide head-dim slice at a time. S and V use global
  // scratch; K2 retains its full D<=128 layout for the requested-LDS budget.
  constexpr int DW = (D < 64) ? D : 64;
  constexpr int K2_DW = (D < 128) ? D : 128;
  constexpr int N_DCHUNKS = (D + DW - 1) / DW;
  constexpr int Q_PAD = DW + 4;
  constexpr int KV_PAD = DW + 4;
  constexpr int K2_PAD = K2_DW + 4;
  constexpr int S_PAD = BLOCK_N + 4;
  constexpr int P_PAD = BLOCK_N + 4;
  constexpr int M_TILES = BLOCK_M / WT;
  constexpr int N_TILES = BLOCK_N / WT;
  constexpr int DW_TILES = DW / WT;
  constexpr int D_TILES = (D + WT - 1) / WT;
  // Wavefront-size-aware threading. A rocWMMA 16x16x16 fragment op is executed
  // collectively by one full hardware wavefront: 64 lanes on CDNA (gfx9xx,
  // MFMA) and 32 lanes on RDNA (gfx10/11/12, incl. gfx1151/1152 WMMA). The
  // block launches one full wavefront per 16-row M-tile (M_TILES waves), so
  // NTHREADS = M_TILES*WAVE (256 on CDNA, 128 on RDNA).
  //
  // CRITICAL: use WARP_SIZE from device/config.h (arch macros), NOT a bare
  // __AMDGCN_WAVEFRONT_SIZE__ fallback to 64. On some hipcc/gfx115x toolchains
  // that macro is missing in device TU and the old `#else 64` path made
  // wave=tid/64 with a 128-thread RDNA launch — only rows 0..31 were produced
  // (L<=32 OK, L>=33 diverge). Matches host launch: (BM/WT)*device.warp_size().
  constexpr int WAVE = WARP_SIZE;
  static_assert(WAVE == 32 || WAVE == 64, "unexpected wavefront size");
  const int NTHREADS = blockDim.x; // = M_TILES * WAVE

  // Phase profiling (FA_PROFILE=1): the per-phase cycles (all K blocks),
  // block (0,0,0) only. Phases: 0 Q+K stage, 1 S GEMM, 2 S store + flush,
  // 3 softmax, 4 rescale, 5 P convert, 6 V stage, 7 O GEMM, 8 block sync,
  // 9 finalize.
  const bool prof_write = (params.dbg != nullptr) && (params.pmode == 3);
  const bool prof_print = prof_write && (blockIdx.x == 0) && (blockIdx.y == 0) && (blockIdx.z == 0);
  uint64_t pstart = 0;
  auto pbegin = [&]() { if (prof_write) pstart = clock64(); };
  auto pend = [&](int ph) { if (prof_write) const_cast<float*>(params.dbg)[128 + ph] += (float)(clock64() - pstart); };

  const int bid_b = blockIdx.z;
  const int bid_h = blockIdx.x;
  const int bid_kv_h = bid_h / params.gqa_factor;
  const int q_start = blockIdx.y * BLOCK_M;
  const int tid = threadIdx.x;
  const int wave = tid / WAVE;
  const int lane = tid % WAVE;

  if (q_start >= params.qL) return;

  // ---- Shared memory layout ----
  // m/l, Q, KV, and K2 remain in dynamic LDS. Q, S, and V use per-block
  // global scratch so repeated K blocks do not restage Q into LDS.
  extern __shared__ char smem[];
  float* m_arr = reinterpret_cast<float*>(smem);
  float* l_arr = m_arr + BLOCK_M;
  T* Q_sh = reinterpret_cast<T*>(l_arr + BLOCK_M);
  T* KV_sh = Q_sh + BLOCK_M * Q_PAD;
  T* K2_sh = reinterpret_cast<T*>(KV_sh + BLOCK_N * KV_PAD);
  const size_t block_linear =
      (static_cast<size_t>(blockIdx.z) * gridDim.x * gridDim.y) +
      static_cast<size_t>(blockIdx.y) * gridDim.x + blockIdx.x;
  constexpr int Q_GLOBAL_PAD = D + 4;
  constexpr int S_FLOATS = BLOCK_M * S_PAD;
  float* S_sh = params.scratch + block_linear * S_FLOATS;
  T* Q_global = reinterpret_cast<T*>(
      params.scratch + gridDim.x * gridDim.y * gridDim.z * S_FLOATS);
  // Rescale-skip flags: 4 bytes (one per wave), published per K block in the
  // softmax section, read before the conditional batched rescale.
  float* wave_scale = reinterpret_cast<float*>(K2_sh + 32 * K2_PAD);
  unsigned char* flag_sh = reinterpret_cast<unsigned char*>(
      reinterpret_cast<char*>(wave_scale) + BLOCK_M * sizeof(float));

  // Fragment types
  using frag_a     = rocwmma::fragment<rocwmma::matrix_a,   WT, WT, WT, T, rocwmma::row_major>;
  using frag_b_col = rocwmma::fragment<rocwmma::matrix_b,   WT, WT, WT, T, rocwmma::col_major>;
  using frag_b_row = rocwmma::fragment<rocwmma::matrix_b,   WT, WT, WT, T, rocwmma::row_major>;
  using frag_acc   = rocwmma::fragment<rocwmma::accumulator, WT, WT, WT, float>;

  // Output accumulators: each wave owns D_TILES [16x16] f32 tiles
  frag_acc o_acc[D_TILES];
  for (int d = 0; d < D_TILES; d++)
    rocwmma::fill_fragment(o_acc[d], 0.0f);

  // Init online softmax state
  if (tid < BLOCK_M) {
    m_arr[tid] = -1e30f;
    l_arr[tid] = 0.0f;
  }
  __syncthreads();

  const T* Q_base = Q + bid_b * params.Q_strides[0]
                      + bid_h * params.Q_strides[1]
                      + q_start * params.Q_strides[2];
  const int q_valid = min(BLOCK_M, params.qL - q_start);

  // Stage the full Q tile once into global scratch. WMMA reads it directly
  // during the K loop, avoiding a global-to-LDS Q pass for every K block.
  if (q_valid < BLOCK_M) {
    for (int dc = 0; dc < N_DCHUNKS; dc++) {
      const int d0 = dc * DW;
      const int dwid = min(DW, D - d0);
      load_tile<T, Q_GLOBAL_PAD>(
          Q_global + d0, Q_base + d0, params.Q_strides[2], BLOCK_M, dwid,
          q_valid, tid, NTHREADS);
    }
  }
  __threadfence();
  rocwmma::synchronize_workgroup();

  // ---- K/V block loop ----
  for (int k_start = 0; k_start < params.kL; k_start += BLOCK_N) {
    pbegin();

    // Causal skip: if entire K block is after all queries' causal limits
    if constexpr (do_causal) {
      int last_q = q_start + min(BLOCK_M, params.qL - q_start) - 1;
      int max_k_allowed = (params.kL - params.qL) + last_q;
      if (k_start > max_k_allowed) break;
    }

    int k_valid = min(BLOCK_N, params.kL - k_start);

    const T* K_base = K + bid_b * params.K_strides[0]
                        + bid_kv_h * params.K_strides[1]
                        + k_start * params.K_strides[2];
    pend(0);

    // ---- S = Q @ K^T via WMMA, accumulated over the head dim in DW slices ----
    // Each wave computes S[wave*16 : (wave+1)*16, 0:BLOCK_N]. For D>DW the Q/K
    // slices are staged and consumed one DW-wide chunk at a time so LDS stays
    // bounded; s_acc carries the partial dot products across chunks.
    {
      frag_acc s_acc[N_TILES];
      for (int n = 0; n < N_TILES; n++)
        rocwmma::fill_fragment(s_acc[n], 0.0f);

      for (int dc = 0; dc < N_DCHUNKS; dc++) {
        const int d0 = dc * DW;
        const int dwid = min(DW, D - d0);
        // K2 (the partial K double buffer): the first block stages all 64 rows
        // into KV_sh; every later block stages only rows 32-63 (rows 0-31
        // were prefetched into K2_sh by the previous block, hidden behind the
        // P-convert + P GEMM + O GEMM). Rows beyond k_valid are zeroed by the
        // load_tile valid-row handling. K2 engages only for the single-chunk
        // shapes (N_DCHUNKS == 1, D <= DW): the double-chunk D=256 shape would
        // need a 32 x (D+4) tile (16.6KB, 67.0KB total, over the 64KB cap),
        // and the D=256 faces (gemma/qwen35/nemotron) already clear 80%, so
        // they keep the original full-load path.
        if (k_start == 0 || N_DCHUNKS > 1) {
          load_tile<T, KV_PAD>(
              KV_sh, K_base + d0, params.K_strides[2], BLOCK_N, dwid, k_valid,
              tid, NTHREADS);
        } else {
          load_tile<T, KV_PAD>(
              KV_sh + 32 * KV_PAD,
              K_base + 32 * params.K_strides[2] + d0,
              params.K_strides[2], 32, dwid, max(0, k_valid - 32), tid,
              NTHREADS);
        }
        // Class fix (the RCA 12-17 site audit): the K_sh scalar write is read
        // by the k_frag load_matrix_sync (a WMMA-unit read); the workgroup
        // sync carries the scalar-to-matrix-unit flush.
        rocwmma::synchronize_workgroup();

        for (int d = 0; d < DW_TILES; d++) {
          frag_a q_frag;
          const int dglobal = dc * DW_TILES + d;
          const T* q_row = q_valid == BLOCK_M
              ? Q_base + wave * WT * params.Q_strides[2] + dglobal * WT
              : Q_global + wave * WT * Q_GLOBAL_PAD + dglobal * WT;
          const int q_stride = q_valid == BLOCK_M ? params.Q_strides[2]
                                                  : Q_GLOBAL_PAD;
          rocwmma::load_matrix_sync(q_frag, q_row, q_stride);

          for (int n = 0; n < N_TILES; n++) {
            frag_b_col k_frag;
            // K2: the first block (and the double-chunk D=256 shape) reads
            // all four 16-row tiles from KV_sh; later single-chunk blocks
            // read tiles 0-1 (rows 0-31) from K2_sh and tiles 2-3 (rows
            // 32-63) from KV_sh at the 32-row offset.
            const T* k_row =
                (k_start == 0 || N_DCHUNKS > 1)
                    ? KV_sh + n * WT * KV_PAD
                    : (n < 2 ? K2_sh + n * WT * K2_PAD
                            : KV_sh + 32 * KV_PAD + (n - 2) * WT * KV_PAD);
            rocwmma::load_matrix_sync(
                k_frag, k_row + d * WT, KV_PAD);
            rocwmma::mma_sync(s_acc[n], q_frag, k_frag, s_acc[n]);
          }
        }
        __syncthreads();
      }
      pend(1);
      pbegin();

      // Scale and store S to shared memory
      for (int n = 0; n < N_TILES; n++) {
        for (int e = 0; e < s_acc[n].num_elements; e++)
          s_acc[n].x[e] *= params.scale;
        rocwmma::store_matrix_sync(
            S_sh + wave * WT * S_PAD + n * WT, s_acc[n], S_PAD,
            rocwmma::mem_row_major);
      }
    }
    __threadfence();
    // rocWMMA store_matrix_sync to LDS does NOT guarantee visibility to other
    // waves (or even to scalar loads) with a plain __syncthreads(). Flush the
    // matrix-unit LDS traffic before the online-softmax scalar readers run.
    //
    // Row ownership MUST match the WMMA writer: wave w owns rows [w*16, w*16+16).
    // The old "if (tid < BLOCK_M)" softmax had wave0 lanes 16..31 read rows
    // 16..31 written by wave1 — a cross-wave LDS read of WMMA stores. That is
    // why L<=16 (single wave of real query rows) passed while L>=32 diverged.
    rocwmma::synchronize_workgroup();
    pend(2);
    pbegin();
    // Dynamic smem slot for per-row scale_old (avoids static/dynamic LDS aliasing).
    // Cooperative wave-32 online softmax.
    // All 32 lanes of the wave cooperate on each of the 16 rows owned by this
    // wave, instead of one lane serially scanning all BLOCK_N keys per row.
    // BLOCK_N=64 / 32 lanes = 2 vals/lane; max and sum reduce via __shfl_xor
    // butterfly (1+2+4+8+16). Rows are processed sequentially within the wave.
    // exp2f + LOG2E fold is used instead of expf (maps to a native RDNA SFU
    // instruction and is the standard FlashAttention-2 optimization).
    float* wave_scale = reinterpret_cast<float*>(
        reinterpret_cast<char*>(S_sh) + BLOCK_M * S_PAD * sizeof(float));
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr int VALS_PER_LANE = BLOCK_N / 32; // 2 for BLOCK_N=64
    bool wave_need = false;
    #pragma unroll 1
    for (int r_local = 0; r_local < WT; ++r_local) {
      int row = wave * WT + r_local;
      int q_idx = q_start + row;
      bool valid = q_idx < params.qL;
      // Per-lane local max over VALS_PER_LANE columns.
      float local_max = -1e30f;
      #pragma unroll
      for (int k = 0; k < VALS_PER_LANE; ++k) {
        int j = lane + k * 32;
        bool use = valid && (k_start + j) < params.kL;
        if constexpr (do_causal)
          use = use && ((k_start + j) <= (params.kL - params.qL + q_idx));
        if (use)
          local_max = fmaxf(local_max, S_sh[row * S_PAD + j]);
      }
      // Wave butterfly max.
      local_max = fmaxf(local_max, __shfl_xor(local_max, 1));
      local_max = fmaxf(local_max, __shfl_xor(local_max, 2));
      local_max = fmaxf(local_max, __shfl_xor(local_max, 4));
      local_max = fmaxf(local_max, __shfl_xor(local_max, 8));
      local_max = fmaxf(local_max, __shfl_xor(local_max, 16));
      float old_m = m_arr[row];
      float old_l = l_arr[row];
      // Running max across tiles: m must be non-decreasing so that
      // (old_m - new_m) <= 0 and scale_old = exp(old_m - new_m) can never
      // overflow to inf. With new_m = current-tile max only, a row whose
      // score max drops sharply between tiles (e.g. 227 -> 0) overflowed
      // scale_old, rescaled the O accumulator by inf (0*inf = NaN) and
      // poisoned the output row (T3, 12-07: phi4-mini/gemma idfull loops).
      float new_m = fmaxf(old_m, local_max);
      float scale_old =
          (old_m > -1e29f) ? exp2f((old_m - new_m) * LOG2E) : 0.0f;
      wave_need = wave_need || (new_m > old_m);

      // Per-lane local sum-of-exp (writes exp back to LDS for P@V).
      float local_sum = 0.0f;
      #pragma unroll
      for (int k = 0; k < VALS_PER_LANE; ++k) {
        int j = lane + k * 32;
        bool use = valid && (k_start + j) < params.kL;
        if constexpr (do_causal)
          use = use && ((k_start + j) <= (params.kL - params.qL + q_idx));
        if (use) {
          float p = exp2f((S_sh[row * S_PAD + j] - new_m) * LOG2E);
          S_sh[row * S_PAD + j] = p;
          local_sum += p;
        } else {
          S_sh[row * S_PAD + j] = 0.0f;
        }
      }
      // Wave butterfly sum.
      local_sum += __shfl_xor(local_sum, 1);
      local_sum += __shfl_xor(local_sum, 2);
      local_sum += __shfl_xor(local_sum, 4);
      local_sum += __shfl_xor(local_sum, 8);
      local_sum += __shfl_xor(local_sum, 16);

      if (lane == 0) {
        m_arr[row] = new_m;
        l_arr[row] = old_l * scale_old + local_sum;
        wave_scale[row] = scale_old;
      }
    }
    __threadfence();
    // Workgroup-wide rescale flag (the conditional skip, below): any row whose
    // running max increased this block needs a rescale; if none, every
    // scale_old is 1.0 and the rescale is a bit-exact no-op (the all-masked-row
    // edge, old_m = new_m = -1e30 with scale_old = 0.0f, is harmless to skip:
    // that row's O accumulator is 0, 0 * 0.0f == 0 * 1.0).
    wave_need = wave_need || __shfl_xor(wave_need, 1);
    wave_need = wave_need || __shfl_xor(wave_need, 2);
    wave_need = wave_need || __shfl_xor(wave_need, 4);
    wave_need = wave_need || __shfl_xor(wave_need, 8);
    wave_need = wave_need || __shfl_xor(wave_need, 16);
    if (lane == 0)
      flag_sh[wave] = wave_need ? 1 : 0;
    __syncthreads();
    pend(3);
    pbegin();
    const bool do_rescale =
        (flag_sh[0] | flag_sh[1] | flag_sh[2] | flag_sh[3]) != 0;

    // ---- Rescale O accumulators by scale_old (conditional + batched) ----
    // Since the fragment layout is opaque, store→scale→reload via shared
    // memory. ATTN lever: the 2-wave batch (the 4-wave batch's 20.5KB footprint
    // left no room for the V prefetch buffer; the 2-wave batch's 10.2KB fits
    // the KV_sh region next to the V buffer (the Q_sh region)). The
    // per-element scale is unchanged (bit-exact).
    if (do_rescale) {
      constexpr int TILES_PER_BATCH = (D <= 64) ? 2 : 4;
      constexpr int OT_PAD = WT + 4;
      constexpr int TILE_F32 = WT * OT_PAD;
      constexpr int WAVE_F32 = TILES_PER_BATCH * TILE_F32;
      // The 2-wave footprint (10.2KB at D=128) sits in the KV_sh region
      // (K is dead after the S GEMM; the Q_sh region must stay the hoisted Q
      // across K blocks - the old 4-wave batch overflowed the Q_sh + KV_sh
      // region into S_sh at D=256, the 2-wave batch fits KV_sh alone).
      float* o_tmp = reinterpret_cast<float*>(KV_sh);

      for (int wp = 0; wp < 2; wp++) {
        for (int b = 0; b * TILES_PER_BATCH < D_TILES; b++) {
          const int t0 = b * TILES_PER_BATCH;
          const int tn = min(TILES_PER_BATCH, D_TILES - t0);
          const bool in_pair = (wave == 2 * wp) || (wave == 2 * wp + 1);
          if (in_pair) {
            for (int t = 0; t < tn; t++)
              rocwmma::store_matrix_sync(
                  o_tmp + (wave % 2) * WAVE_F32 + t * TILE_F32, o_acc[t0 + t],
                  OT_PAD, rocwmma::mem_row_major);
          }
          rocwmma::synchronize_workgroup();

          // Scale rows (16 threads per wave, all tiles of the batch)
          if (in_pair && lane < WT) {
            int row = wave * WT + lane;
            float s = wave_scale[row];
            for (int t = 0; t < tn; t++)
              for (int c = 0; c < WT; c++)
                o_tmp[(wave % 2) * WAVE_F32 + t * TILE_F32 + lane * OT_PAD + c] *= s;
          }
          // The scalar RMW above writes LDS; the load_matrix_sync below is a
          // WMMA-unit read. A plain __syncthreads() does not flush the
          // scalar-to-matrix-unit visibility (the same requirement the S-store
          // flush above documents in the opposite direction): the rescale
          // readout was timing-dependent (the pin-class vs 67/478-class
          // divergence, RCA 12-17). The workgroup sync carries the flush.
          rocwmma::synchronize_workgroup();

          if (in_pair) {
            for (int t = 0; t < tn; t++)
              rocwmma::load_matrix_sync(
                  o_acc[t0 + t],
                  o_tmp + (wave % 2) * WAVE_F32 + t * TILE_F32,
                  OT_PAD, rocwmma::mem_row_major);
          }
          __syncthreads();
        }
      }
      pend(4);
      pbegin();
    }

    // ---- K2 prefetch: the first half (rows 0-31) of the next K block,
    //      hidden behind the P-convert + P GEMM + O GEMM of this block.
    //      (The partial K double buffer; the next block's K stage then
    //      loads only rows 32-63, halving the per-block K staging. The
    //      K2_sh scalar write is read by the next block's k_frag
    //      load_matrix_sync (a WMMA-unit read): the P-convert sync + the
    //      block-boundary syncs separate them, the class-fix flush at the
    //      K stage covers the final handoff.)
    if (N_DCHUNKS == 1 && k_start + BLOCK_N < params.kL) {
      const int k2_valid = min(32, params.kL - k_start - BLOCK_N);
      for (int dc = 0; dc < N_DCHUNKS; dc++) {
        const int d0 = dc * DW;
        const int dwid = min(DW, D - d0);
        load_tile<T, K2_PAD>(
            K2_sh, K_base + BLOCK_N * params.K_strides[2] + d0,
            params.K_strides[2], 32, dwid, k2_valid, tid, NTHREADS);
        rocwmma::synchronize_workgroup();
      }
    }

    // ---- Convert P (f32 in S_sh) to bf16 in KV_sh for WMMA P@V ----
    // Next lever (the same-day A/B verdict: the vreg V-merge is not a wall
    // win - the 512B/thread vreg pressure + the extra barrier cost the V
    // load latency it hides; the old standalone V stage is restored, the Q
    // hoist + the 2-wave rescale stay).
    {
      int total = BLOCK_M * BLOCK_N;
      int per_t = (total + NTHREADS - 1) / NTHREADS;
      for (int i = 0; i < per_t; i++) {
        int idx = i * NTHREADS + tid;
        if (idx < total) {
          int r = idx / BLOCK_N;
          int c = idx % BLOCK_N;
          KV_sh[r * P_PAD + c] = static_cast<T>(S_sh[r * S_PAD + c]);
        }
      }
      // Zero padding
      int pad_total = BLOCK_M * 4;
      int pad_per_t = (pad_total + NTHREADS - 1) / NTHREADS;
      for (int i = 0; i < pad_per_t; i++) {
        int idx = i * NTHREADS + tid;
        if (idx < pad_total)
          KV_sh[(idx / 4) * P_PAD + BLOCK_N + (idx % 4)] = static_cast<T>(0.0f);
      }
    }
    __threadfence();
    // Class fix (the RCA 12-17 site audit): the P_sh scalar write is read by
    // the p_frag load_matrix_sync (a WMMA-unit read); the workgroup sync
    // carries the scalar-to-matrix-unit flush.
    rocwmma::synchronize_workgroup();
    pend(5);
    pbegin();

    // ---- O += P @ V via WMMA, output head dim tiled in DW slices ----
    // P (bf16) stays resident in KV_sh; V is streamed one DW-wide slice into
    // S_sh (the f32 scores are no longer needed) and consumed immediately, so
    // a full D=256 V tile never has to coexist with P in LDS.
    {
      T* P_sh = KV_sh;
      T* V_sh = reinterpret_cast<T*>(S_sh);
      const T* V_base = V + bid_b * params.V_strides[0]
                          + bid_kv_h * params.V_strides[1]
                          + k_start * params.V_strides[2];

      for (int dc = 0; dc < N_DCHUNKS; dc++) {
        const int d0 = dc * DW;
        const int dwid = min(DW, D - d0);
        load_tile<T, KV_PAD>(
            V_sh, V_base + d0, params.V_strides[2], BLOCK_N, dwid, k_valid, tid,
            NTHREADS);
        __threadfence();
        // Class fix (the RCA 12-17 site audit): the V_sh scalar write is read
        // by the v_frag load_matrix_sync (a WMMA-unit read); the workgroup
        // sync carries the scalar-to-matrix-unit flush.
        rocwmma::synchronize_workgroup();

        for (int dl = 0; dl < DW_TILES; dl++) {
          const int dglobal = dc * DW_TILES + dl;
          if (dglobal >= D_TILES)
            break;
          for (int n = 0; n < N_TILES; n++) {
            frag_a p_frag;
            frag_b_row v_frag;
            rocwmma::load_matrix_sync(
                p_frag, P_sh + wave * WT * P_PAD + n * WT, P_PAD);
            rocwmma::load_matrix_sync(
                v_frag, V_sh + n * WT * KV_PAD + dl * WT, KV_PAD);
            rocwmma::mma_sync(o_acc[dglobal], p_frag, v_frag, o_acc[dglobal]);
          }
          __syncthreads();
        }
      }
    }
    pend(6);
    pbegin();
    __syncthreads();
    pend(7);
  } // end K/V loop

  // ---- Finalize: normalize O and write to global ----
  pbegin();
  {
    float* o_tmp = S_sh; // Reuse global scratch after the K/V loop
    constexpr int OT_PAD = WT + 4;

    for (int d = 0; d < D_TILES; d++) {
      rocwmma::store_matrix_sync(
          o_tmp + wave * WT * OT_PAD, o_acc[d], OT_PAD,
          rocwmma::mem_row_major);
      __threadfence();
      rocwmma::synchronize_workgroup();

      if (lane < WT) {
        int row = wave * WT + lane;
        int q_idx = q_start + row;
        if (q_idx < params.qL) {
          float inv_l = (l_arr[row] > 0.0f) ? (1.0f / l_arr[row]) : 0.0f;
          T* dst = O + bid_b * params.O_strides[0]
                     + bid_h * params.O_strides[1]
                     + q_idx * params.O_strides[2]
                     + d * WT;
          float* src = o_tmp + wave * WT * OT_PAD + lane * OT_PAD;
          for (int c = 0; c < WT && (d * WT + c) < D; c++)
            dst[c] = static_cast<T>(src[c] * inv_l);
        }
      }
      __syncthreads();
    }

    // FlashAttention-2 stats: LSE = m + log(l). Required for fused VJP; written
    // once after O is normalized so m/l match the final online softmax state.
    if (LSE != nullptr && lane < WT) {
      int row = wave * WT + lane;
      int q_idx = q_start + row;
      if (q_idx < params.qL) {
        float m = m_arr[row];
        float l = l_arr[row];
        float lse = (l > 0.0f) ? (m + logf(l)) : -1e30f;
        LSE[bid_b * params.LSE_strides[0] + bid_h * params.LSE_strides[1] +
            q_idx * params.LSE_strides[2]] = lse;
      }
    }
  }
  pend(9);
  if (prof_print) {
    printf("FAPHASE D=%d qL=%d kL=%d: %f %f %f %f %f %f %f %f %f %f\n",
           D, params.qL, params.kL, params.dbg[128], params.dbg[129],
           params.dbg[130], params.dbg[131], params.dbg[132],
           params.dbg[133], params.dbg[134], params.dbg[135],
           params.dbg[136], params.dbg[137]);
  }
#endif // ROCM_FA_WMMA
}

} // namespace rocm

// ---- Host interface ----

bool supports_sdpa_flash_wmma(
    const array& q, const array& k, const array& v,
    bool has_arr_mask, bool output_logsumexp) {
  // Host-side check: always enabled when compiled for WMMA-capable targets.
  // The kernel itself guards with #if ROCM_FA_WMMA for device code.
  // output_logsumexp is supported (LSE write in finalize); required for fused
  // VJP but harmless for inference when stats are not requested.
  if (has_arr_mask) return false;
  if (q.dtype() != bfloat16 && q.dtype() != float16) return false;
  int D = q.shape(-1);
  if (D != v.shape(-1) || D != k.shape(-1)) return false;
  if (q.shape(1) % k.shape(1) != 0) return false; // GQA factor integer
  (void)output_logsumexp;
  return (D == 64 || D == 128 || D == 256);
}

// Shared-memory (LDS) bytes the WMMA flash kernel needs for a given head dim.
// The kernel stages Q/K/V one DW=min(D,128)-wide head-dim slice at a time, so
// the footprint is capped at the D=128 layout regardless of D. Callers compare
// this against the running device's LDS budget before selecting the kernel.
int sdpa_flash_wmma_smem(int D) {
  constexpr int BM = 64, BN = 64;
  const int DW = (D < 64) ? D : 64;
  const int K2_DW = (D < 128) ? D : 128;
  // S and V use global scratch. Q/KV use DW-wide slices; K2 retains its full
  // D<=128 layout. At D=128 the request is 26,628 B, below 32,768 B.
  return 2 * BM * (int)sizeof(float)
       + BM * (DW + 4) * (int)sizeof(uint16_t)
       + BN * (DW + 4) * (int)sizeof(uint16_t)
       + 32 * (K2_DW + 4) * (int)sizeof(uint16_t)
       + BM * (int)sizeof(float)
       + 4; // flag_sh (rescale-skip, one byte per wave)
}

void sdpa_flash_wmma(
    const array& q,
    const array& k,
    const array& v,
    float scale,
    array& o,
    bool do_causal,
    Stream s,
    array* lse /* nullable float32 [B,H,qL,1] */) {
  auto& d = rocm::device(s.device);
  auto& enc = d.get_command_encoder(s);

  int B = q.shape(0), H = q.shape(1), qL = q.shape(2), kL = k.shape(2);
  int D = q.shape(3);

  o.set_data(rocm::malloc_async(o.nbytes(), enc));
  if (lse != nullptr) {
    lse->set_data(rocm::malloc_async(lse->nbytes(), enc));
  }

  rocm::FAWmmaParams p{};
  p.B = B; p.H = H; p.D = D; p.qL = qL; p.kL = kL;
  p.gqa_factor = H / k.shape(1);
  p.scale = scale;
  for (int i = 0; i < 3; i++) {
    p.Q_strides[i] = q.strides(i);
    p.K_strides[i] = k.strides(i);
    p.V_strides[i] = v.strides(i);
    p.O_strides[i] = o.strides(i);
  }
  // Contiguous [B,H,qL,1] layout for LSE.
  p.LSE_strides[0] = static_cast<int64_t>(H) * qL;
  p.LSE_strides[1] = qL;
  p.LSE_strides[2] = 1;

  constexpr int BM = 64, BN = 64;
  constexpr int WT = 16;
  dim3 grid(H, (qL + BM - 1) / BM, B);
  // One full hardware wavefront per 16-row M-tile: 64 lanes on CDNA (MFMA),
  // 32 on RDNA (WMMA). rocWMMA maps the 16x16x16 fragment op onto the whole
  // wavefront, so the launched block width must track the device warp size.
  dim3 block((BM / WT) * d.warp_size());

  // Shared memory: m/l + Q + KV + K2, with Q/KV sized to one DW-wide slice.
  int smem = sdpa_flash_wmma_smem(D);
  const size_t scratch_floats = static_cast<size_t>(BM) * (BN + 4);
  const size_t scratch_bytes = static_cast<size_t>(grid.x) * grid.y * grid.z *
                                   scratch_floats * sizeof(float) +
                               (qL % BM != 0
                                    ? static_cast<size_t>(BM) * (D + 4) *
                                          sizeof(float)
                                    : 0);
  array scratch({static_cast<int>(scratch_bytes / sizeof(float))}, float32,
                nullptr, {});
  scratch.set_data(rocm::malloc_async(scratch.nbytes(), enc));
  enc.add_temporary(scratch);
  p.scratch = gpu_ptr<float>(scratch);
  if (std::getenv("R94_PRINT_LAUNCH") != nullptr) {
    std::printf("R94_LAUNCH D=%d grid=%u,%u,%u block=%u,%u,%u requested_dynamic_lds_bytes=%d scratch_bytes=%zu\n",
                D, grid.x, grid.y, grid.z, block.x, block.y, block.z, smem,
                scratch_bytes);
  }

  enc.set_input_array(q);
  enc.set_input_array(k);
  enc.set_input_array(v);
  enc.set_output_array(o);
  if (lse != nullptr) {
    enc.set_output_array(*lse);
  }

  float* lse_ptr = lse ? gpu_ptr<float>(*lse) : nullptr;

  // Phase profiling (FA_PROFILE=1): the dbg buffer (4096 floats, the same
  // pattern as the GDN profiling; the kernel accumulates the per-phase
  // cycles, block 0 prints).
  float* fa_dbg = nullptr;
  if (std::getenv("FA_PROFILE") != nullptr) {
    auto dbg_alloc = rocm::malloc_async(4096 * sizeof(float), enc);
    fa_dbg = (float*)dbg_alloc.raw_ptr();
    p.pmode = 3;
    p.dbg = fa_dbg;
  }

  auto launch = [&](auto type_tag, auto causal_tag, auto dim_tag) {
    using DT = decltype(type_tag);
    constexpr bool C = decltype(causal_tag)::value;
    constexpr int DD = decltype(dim_tag)::value;
    enc.add_kernel_node_ex(
        &rocm::kernel_sdpa_flash_wmma<DT, C, DD, BM, BN>,
        grid, block, static_cast<uint32_t>(smem),
        gpu_ptr<const DT>(q), gpu_ptr<const DT>(k),
        gpu_ptr<const DT>(v), gpu_ptr<DT>(o), lse_ptr, p);
  };

  auto dispatch_dim = [&](auto tt, auto ct) {
    if (D == 64)  launch(tt, ct, std::integral_constant<int, 64>());
    else if (D == 128) launch(tt, ct, std::integral_constant<int, 128>());
    else if (D == 256) launch(tt, ct, std::integral_constant<int, 256>());
  };

  if (o.dtype() == bfloat16) {
    if (do_causal) dispatch_dim(hip_bfloat16(), std::true_type());
    else dispatch_dim(hip_bfloat16(), std::false_type());
  } else {
    if (do_causal) dispatch_dim(__half(), std::true_type());
    else dispatch_dim(__half(), std::false_type());
  }
}

} // namespace mlx::core
