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
#include <chrono>
#include <cstdio>
#include <cstdlib>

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
  int r159; // 1 selects the register-resident rescale and halved staging path
  int reference_partition; // 1 selects the 16-row GQA-derived reference grid
  int split_index_override; // reference split launch index; default uses blockIdx.z
  const float* dbg; // 4096 floats (the FA phase profiling, block 0 only)
  float* partial_o; // split-key unnormalized partial O, float32
  float* partial_meta; // split-key interleaved m/l state, float32
  unsigned long long* counters; // R214 aggregate phase counters; null when off
};

struct R214CounterState {
  unsigned long long* device = nullptr;
  unsigned long long host[6] = {};
  unsigned long long calls = 0;
  unsigned long long sampled_windows = 0;
  double sampled_wall_ms = 0.0;
  unsigned long long last_sample_cycles = 0;
  double cycles_per_ms = 0.0;
  std::chrono::steady_clock::time_point last_sample_time{};
  bool ready = false;
  bool registered = false;
};

inline R214CounterState& r214_counter_state() {
  static R214CounterState state;
  return state;
}

inline void r214_counter_dump() {
  R214CounterState& s = r214_counter_state();
  if (!s.ready) return;
  hipError_t sync_status = hipDeviceSynchronize();
  int copy_status = 0;
  if (sync_status == hipSuccess) {
    copy_status = hipMemcpy(s.host, s.device, sizeof(s.host), hipMemcpyDeviceToHost);
  }
  if (sync_status != hipSuccess || copy_status != 0) {
    std::fprintf(stderr, "[r214-counter-error] sync_error=%d copy_error=%d\n",
                 static_cast<int>(sync_status), copy_status);
  }
  if (s.sampled_windows > 0 && s.last_sample_time != std::chrono::steady_clock::time_point{}) {
    const double final_wall_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - s.last_sample_time).count();
    const unsigned long long final_cycles = s.host[4] - s.last_sample_cycles;
    if (final_wall_ms > 0.0 && final_cycles > 0) {
      s.cycles_per_ms = final_cycles / final_wall_ms;
    }
  }
  const double amortised = s.sampled_windows > 0 ?
      s.sampled_wall_ms / (s.sampled_windows * 16.0) : 0.0;
  const double estimated = s.cycles_per_ms > 0.0 ?
      s.host[4] / s.cycles_per_ms : 0.0;
  std::fprintf(stderr,
      "[r214-counter-final] sampled_call_count=%llu sampled_windows=%llu sampled_wall_ms=%.6f amortised_cost_per_call_ms=%.6f cycles_per_ms=%.6f estimated_total_wall_ms=%.6f multiply_cycles=%llu softmax_rescale_cycles=%llu combine_cycles=%llu other_cycles=%llu total_cycles=%llu phase_events=%llu\n",
      s.calls, s.sampled_windows, s.sampled_wall_ms, amortised, s.cycles_per_ms,
      estimated, s.host[0], s.host[1], s.host[2], s.host[3], s.host[4], s.host[5]);
}

inline void r214_counter_init(R214CounterState& s) {
  if (s.ready) return;
  hipError_t malloc_status = hipMalloc(reinterpret_cast<void**>(&s.device),
                                       6 * sizeof(unsigned long long));
  if (malloc_status != hipSuccess) {
    std::fprintf(stderr, "[r214-counter-init] malloc_error=%d %s\n",
                 static_cast<int>(malloc_status), hipGetErrorString(malloc_status));
    return;
  }
  hipError_t memset_status = hipMemset(s.device, 0, 6 * sizeof(unsigned long long));
  if (memset_status != hipSuccess) {
    std::fprintf(stderr, "[r214-counter-init] memset_error=%d %s\n",
                 static_cast<int>(memset_status), hipGetErrorString(memset_status));
    (void)hipFree(s.device);
    s.device = nullptr;
    return;
  }
  s.ready = true;
  if (!s.registered) {
    std::atexit(r214_counter_dump);
    s.registered = true;
  }
}

inline void r214_counter_sample(CommandEncoder& enc, R214CounterState& s) {
  if (!s.ready) return;
  ++s.calls;
  if (s.calls % 16 != 0) return;
  const auto start = std::chrono::steady_clock::now();
  enc.commit();
  hipError_t sync_status = hipDeviceSynchronize();
  const auto end = std::chrono::steady_clock::now();
  int copy_status = 0;
  if (sync_status == hipSuccess) {
    copy_status = hipMemcpy(s.host, s.device, sizeof(s.host), hipMemcpyDeviceToHost);
  }
  if (sync_status != hipSuccess || copy_status != 0) {
    std::fprintf(stderr, "[r214-counter-error] call=%llu sync_error=%d copy_error=%d\n",
                 s.calls, static_cast<int>(sync_status), copy_status);
    return;
  }
  const double wall_ms = std::chrono::duration<double, std::milli>(end - start).count();
  ++s.sampled_windows;
  s.sampled_wall_ms += wall_ms;
  const unsigned long long total_cycles = s.host[4];
  const unsigned long long window_cycles = total_cycles - s.last_sample_cycles;
  if (wall_ms > 0.0 && window_cycles > 0) {
    s.cycles_per_ms = window_cycles / wall_ms;
  }
  s.last_sample_cycles = total_cycles;
  s.last_sample_time = end;
  const double amortised = s.sampled_wall_ms / (s.sampled_windows * 16.0);
  const double estimated = s.cycles_per_ms > 0.0 ? total_cycles / s.cycles_per_ms : 0.0;
  std::fprintf(stderr,
      "[r214-counter-sample] sampled_call_count=%llu sampled_windows=%llu sampled_wall_ms=%.6f amortised_cost_per_call_ms=%.6f cycles_per_ms=%.6f estimated_total_wall_ms=%.6f multiply_cycles=%llu softmax_rescale_cycles=%llu combine_cycles=%llu other_cycles=%llu total_cycles=%llu phase_events=%llu\n",
      s.calls, s.sampled_windows, s.sampled_wall_ms, amortised, s.cycles_per_ms,
      estimated, s.host[0], s.host[1], s.host[2], s.host[3], s.host[4], s.host[5]);
}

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
    int BLOCK_N = 64,
    int BLOCK_DW = 128, bool KEY128 = false, int M_CHUNKS = 1, int SPLIT_COUNT = 1>
__global__ void __launch_bounds__(128, 4)
    kernel_sdpa_flash_wmma(
        const T* __restrict__ Q,
        const T* __restrict__ K,
        const T* __restrict__ V,
        T* __restrict__ O,
        // Optional logsumexp output (float32), shape [B,H,qL,1]. Null → skip.
        // Written as LSE_i = m_i + log(l_i) for FlashAttention-2 VJP.
        float* __restrict__ LSE,
        float* scratch,
        const FAWmmaParams params) {
#if ROCM_FA_WMMA
  constexpr int WT = 16; // WMMA tile size
  constexpr int CHUNK_M = BLOCK_M / M_CHUNKS;
  static_assert(M_CHUNKS == 1 || M_CHUNKS == 2, "unsupported M chunk count");
  static_assert(BLOCK_M % M_CHUNKS == 0, "M chunks must be equal");
  static_assert(CHUNK_M % WT == 0, "M chunk must contain whole WMMA tiles");
  // Stage Q/K/V one DW-wide head-dim slice at a time so the LDS footprint is
  // capped at the D=128 layout for any head dim (D=256 needs two slices). This
  // keeps the kernel within RDNA's 64 KB LDS budget while still using WMMA.
  constexpr int DW = (BLOCK_DW < D) ? BLOCK_DW : D;
  constexpr int N_DCHUNKS = (D + DW - 1) / DW;
  constexpr bool RETILE_LAYOUT = (BLOCK_M == 32 && BLOCK_N == 32 && BLOCK_DW == 64);
  // Full-width WMMA fragments need padding columns. Keep the shipped path
  // unchanged and restore the proven pads only in the re-tiled template.
  // R14: KEY128 serializes two 64-column chunks through one staging region.
  constexpr int KEY_CHUNKS = KEY128 ? 2 : 1;
  constexpr int CHUNK_N = KEY128 ? 64 : BLOCK_N;
  constexpr int Q_PAD = RETILE_LAYOUT ? DW + 4 : DW;
  constexpr int KV_PAD = RETILE_LAYOUT ? DW + 4 : DW;
  constexpr int S_PAD = KEY128 ? CHUNK_N : (RETILE_LAYOUT ? BLOCK_N + 4 : BLOCK_N);
  constexpr int P_PAD = KEY128 ? CHUNK_N : (RETILE_LAYOUT ? BLOCK_N + 4 : BLOCK_N);
  constexpr int M_TILES = CHUNK_M / WT;
  constexpr int N_TILES = BLOCK_N / WT;
  constexpr int CHUNK_TILES = CHUNK_N / WT;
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
  const bool counter_write = params.counters != nullptr;
  uint64_t pstart = 0;

  const int bid_b = blockIdx.z % params.B;
  const int head_slot = params.reference_partition ? threadIdx.y : 0;
  const int split_index = params.reference_partition ? params.split_index_override : blockIdx.z / params.B;
  const int reference_head = blockIdx.x * params.gqa_factor + head_slot;
  const int bid_h = params.reference_partition ? (reference_head < params.H ? reference_head : params.H - 1) : blockIdx.x;
  const int bid_kv_h = params.reference_partition ? blockIdx.x : bid_h / params.gqa_factor;
  const int q_block_start = blockIdx.y * BLOCK_M;
  const int tid = threadIdx.x;
  const int wave = tid / WAVE;
  const int lane = tid % WAVE;

  // ---- Shared memory layout ----
  // Q and K/P use unpadded LDS tiles. Scores and V use the temporary global
  // scratch buffer. The online-softmax state stays in per-lane registers.
  extern __shared__ char smem[];
  T* Q_sh = reinterpret_cast<T*>(smem);
  // R168: the D=128 R159 path reuses one 64-wide Q chunk. Other paths keep
  // their existing chunk layout and accumulation order.
  constexpr bool REUSE_Q_CHUNK = (BLOCK_DW == 64 && CHUNK_M == 64 && D == 128);
  constexpr int Q_CHUNKS = REUSE_Q_CHUNK ? 1 : ((BLOCK_DW == 64) ? N_DCHUNKS : 1);
  T* KV_sh = Q_sh + CHUNK_M * Q_PAD * Q_CHUNKS;
  constexpr int V_FLOATS = (CHUNK_N * KV_PAD * (int)sizeof(T) + (int)sizeof(float) - 1) / (int)sizeof(float);
  constexpr int SCORE_FLOATS = CHUNK_M * S_PAD;
  constexpr int STAGING_FLOATS = (SCORE_FLOATS > V_FLOATS) ? SCORE_FLOATS : V_FLOATS;
  constexpr size_t V_STRIDE = STAGING_FLOATS;
  const int head_slots = params.reference_partition ? params.gqa_factor : 1;
  const size_t block_linear =
      ((static_cast<size_t>(blockIdx.z) * gridDim.x * gridDim.y) +
       static_cast<size_t>(blockIdx.y) * gridDim.x + blockIdx.x) * head_slots + head_slot;
  float* S_global = scratch + block_linear * V_STRIDE;
  T* V_global = reinterpret_cast<T*>(S_global);

  // Fragment types
  using frag_a     = rocwmma::fragment<rocwmma::matrix_a,   WT, WT, WT, T, rocwmma::row_major>;
  using frag_b_col = rocwmma::fragment<rocwmma::matrix_b,   WT, WT, WT, T, rocwmma::col_major>;
  using frag_b_row = rocwmma::fragment<rocwmma::matrix_b,   WT, WT, WT, T, rocwmma::row_major>;
  using frag_acc   = rocwmma::fragment<rocwmma::accumulator, WT, WT, WT, float>;

  for (int m_chunk = 0; m_chunk < M_CHUNKS; ++m_chunk) {
    const int q_start = q_block_start + m_chunk * CHUNK_M;
    if (q_start >= params.qL) continue;

  // Output accumulators: each wave owns D_TILES [16x16] f32 tiles
  frag_acc o_acc[D_TILES];
  for (int d = 0; d < D_TILES; d++)
    rocwmma::fill_fragment(o_acc[d], 0.0f);

  // R150 fallback: make the phase boundary depend on the accumulator registers.
  volatile float phase_sink = 0.0f;
  auto pbegin = [&]() { if (prof_write || counter_write) pstart = clock64(); };
  auto pend = [&](int ph) {
    if (prof_write) {
      __threadfence();
      __builtin_amdgcn_sched_barrier(0x0008);
      __syncthreads();
      float sink = phase_sink;
      for (int d = 0; d < D_TILES; ++d)
        for (int e = 0; e < o_acc[d].num_elements; ++e)
          sink += o_acc[d].x[e];
      phase_sink = sink;
      __threadfence();
      const_cast<float*>(params.dbg)[128 + ph] += (float)(clock64() - pstart);
    }
    if (counter_write) {
      const unsigned long long elapsed = clock64() - pstart;
      const int slot = (ph == 1 || ph == 7) ? 0 : ((ph == 3 || ph == 4) ? 1 : 3);
      atomicAdd(&params.counters[slot], elapsed);
      atomicAdd(&params.counters[4], elapsed);
      atomicAdd(&params.counters[5], 1);
    }
  };

  // Each lane owns the state for its row within its wave. The owner is
  // lane r_local for row r_local; other lanes receive it by shuffle.
  float m_reg = -1e30f;
  float l_reg = 0.0f;
  float scale_reg[WT];
  #pragma unroll
  for (int init_lane = 0; init_lane < WT; ++init_lane) scale_reg[init_lane] = 0.0f;

  const T* Q_base = Q + bid_b * params.Q_strides[0]
                      + bid_h * params.Q_strides[1]
                      + q_start * params.Q_strides[2];
  const int q_valid = min(CHUNK_M, params.qL - q_start);

  // ---- Hoisted Q staging (the ATTN lever: Q is constant across K blocks;
  //      the per-K-block Q stage was a redundant global->LDS pass) ----
  if constexpr (!REUSE_Q_CHUNK) {
    for (int dc = 0; dc < N_DCHUNKS; dc++) {
      const int d0 = dc * DW;
      const int dwid = min(DW, D - d0);
      load_tile<T, Q_PAD>(
          Q_sh + ((BLOCK_DW == 64) ? dc * CHUNK_M * Q_PAD : 0), Q_base + d0,
          params.Q_strides[2], CHUNK_M, dwid, q_valid, tid, NTHREADS);
    }
  }
  // Class fix (the RCA 12-17 site audit): the Q_sh scalar write is read by the
  // S-GEMM load_matrix_sync (a WMMA-unit read); the workgroup sync carries the
  // scalar-to-matrix-unit flush (the same requirement the rescale readout fix
  // applied at its site).
  rocwmma::synchronize_workgroup();

  if constexpr (KEY128) {
    // R14: each 64-column chunk completes K/S, softmax, rescale, P and PV
    // before the next chunk reuses the same S/V and K/P storage.
    for (int k_start = 0; k_start < params.kL; k_start += BLOCK_N) {
      if constexpr (do_causal) {
        int last_q = q_start + min(CHUNK_M, params.qL - q_start) - 1;
        int max_k_allowed = (params.kL - params.qL) + last_q;
        if (k_start > max_k_allowed) break;
      }
      const T* K_base = K + bid_b * params.K_strides[0]
                          + bid_kv_h * params.K_strides[1]
                          + k_start * params.K_strides[2];
      for (int half = 0; half < KEY_CHUNKS; ++half) {
        const int chunk_start = k_start + half * CHUNK_N;
        if (chunk_start >= params.kL) continue;
        const int chunk_valid = min(CHUNK_N, params.kL - chunk_start);
        const T* K_chunk_base = K_base + half * CHUNK_N * params.K_strides[2];
        {
          frag_acc s_acc[CHUNK_TILES];
          for (int n = 0; n < CHUNK_TILES; n++)
            rocwmma::fill_fragment(s_acc[n], 0.0f);
          for (int dc = 0; dc < N_DCHUNKS; dc++) {
            const int d0 = dc * DW;
            const int dwid = min(DW, D - d0);
            if constexpr (REUSE_Q_CHUNK) {
              load_tile<T, Q_PAD>(
                  Q_sh, Q_base + d0, params.Q_strides[2], CHUNK_M, dwid, q_valid,
                  tid, NTHREADS);
              rocwmma::synchronize_workgroup();
            }
            load_tile<T, KV_PAD>(
                KV_sh, K_chunk_base + d0, params.K_strides[2], CHUNK_N, dwid,
                chunk_valid, tid, NTHREADS);
            rocwmma::synchronize_workgroup();
            for (int d = 0; d < DW_TILES; d++) {
              frag_a q_frag;
              rocwmma::load_matrix_sync(
                  q_frag, Q_sh + ((BLOCK_DW == 64 && !REUSE_Q_CHUNK) ? dc * CHUNK_M * Q_PAD : 0) +
                      wave * WT * Q_PAD + d * WT, Q_PAD);
              for (int n = 0; n < CHUNK_TILES; n++) {
                frag_b_col k_frag;
                const T* k_row = KV_sh + n * WT * KV_PAD;
                rocwmma::load_matrix_sync(k_frag, k_row + d * WT, KV_PAD);
                rocwmma::mma_sync(s_acc[n], q_frag, k_frag, s_acc[n]);
              }
            }
            __syncthreads();
          }
          for (int n = 0; n < CHUNK_TILES; n++) {
            for (int e = 0; e < s_acc[n].num_elements; e++)
              s_acc[n].x[e] *= params.scale;
            rocwmma::store_matrix_sync(
                S_global + wave * WT * S_PAD + n * WT, s_acc[n], S_PAD,
                rocwmma::mem_row_major);
          }
        }
        __threadfence();
        rocwmma::synchronize_workgroup();
        constexpr float LOG2E = 1.4426950408889634f;
        constexpr int VALS_PER_LANE = CHUNK_N / 32;
        #pragma unroll 1
        for (int r_local = 0; r_local < WT; ++r_local) {
          int row = wave * WT + r_local;
          int q_idx = q_start + row;
          bool valid = q_idx < params.qL;
          float local_max = -1e30f;
          #pragma unroll
          for (int k = 0; k < VALS_PER_LANE; ++k) {
            int j = lane + k * 32;
            bool use = valid && (chunk_start + lane + k * 32) < params.kL;
            if constexpr (do_causal)
              use = use && ((chunk_start + lane + k * 32) <= (params.kL - params.qL + q_idx));
            if (use)
              local_max = fmaxf(local_max, S_global[row * S_PAD + j]);
          }
          local_max = fmaxf(local_max, __shfl_xor(local_max, 1));
          local_max = fmaxf(local_max, __shfl_xor(local_max, 2));
          local_max = fmaxf(local_max, __shfl_xor(local_max, 4));
          local_max = fmaxf(local_max, __shfl_xor(local_max, 8));
          local_max = fmaxf(local_max, __shfl_xor(local_max, 16));
          float old_m = (lane == r_local) ? m_reg : 0.0f;
          old_m = __shfl_sync(__activemask(), old_m, r_local);
          float old_l = (lane == r_local) ? l_reg : 0.0f;
          old_l = __shfl_sync(__activemask(), old_l, r_local);
          float new_m = fmaxf(old_m, local_max);
          float scale_old =
              (old_m > -1e29f) ? exp2f((old_m - new_m) * LOG2E) : 0.0f;
          float local_sum = 0.0f;
          #pragma unroll
          for (int k = 0; k < VALS_PER_LANE; ++k) {
            int j = lane + k * 32;
            bool use = valid && (chunk_start + lane + k * 32) < params.kL;
            if constexpr (do_causal)
              use = use && ((chunk_start + lane + k * 32) <= (params.kL - params.qL + q_idx));
            if (use) {
              float p = exp2f((S_global[row * S_PAD + j] - new_m) * LOG2E);
              S_global[row * S_PAD + j] = p;
              local_sum += p;
            } else {
              S_global[row * S_PAD + j] = 0.0f;
            }
          }
          local_sum += __shfl_xor(local_sum, 1);
          local_sum += __shfl_xor(local_sum, 2);
          local_sum += __shfl_xor(local_sum, 4);
          local_sum += __shfl_xor(local_sum, 8);
          local_sum += __shfl_xor(local_sum, 16);
          if (lane == r_local) {
            m_reg = new_m;
            l_reg = old_l * scale_old + local_sum;
          }
          scale_reg[r_local] = __shfl_sync(__activemask(), scale_old, r_local);
        }
        __threadfence();
        rocwmma::synchronize_workgroup();
        if (params.r159) {
          for (int d = 0; d < D_TILES; d++) {
            for (int e = 0; e < o_acc[d].num_elements; e++) {
              const int local_row = (lane < 16) ? e : 8 + e;
              o_acc[d].x[e] *= scale_reg[local_row];
            }
          }
        }
        {
          int total = CHUNK_M * CHUNK_N;
          int per_t = (total + NTHREADS - 1) / NTHREADS;
          for (int i = 0; i < per_t; i++) {
            int idx = i * NTHREADS + tid;
            if (idx < total) {
              int r = idx / CHUNK_N;
              int c = idx % CHUNK_N;
              KV_sh[r * P_PAD + c] = static_cast<T>(S_global[r * S_PAD + c]);
            }
          }
        }
        __threadfence();
        rocwmma::synchronize_workgroup();
        {
          T* P_sh = KV_sh;
          T* V_sh = V_global;
          const T* V_base = V + bid_b * params.V_strides[0]
                              + bid_kv_h * params.V_strides[1]
                              + chunk_start * params.V_strides[2];
          for (int dc = 0; dc < N_DCHUNKS; dc++) {
            const int d0 = dc * DW;
            const int dwid = min(DW, D - d0);
            load_tile<T, KV_PAD>(
                V_sh, V_base + d0, params.V_strides[2], CHUNK_N, dwid, chunk_valid,
                tid, NTHREADS);
            __threadfence();
            rocwmma::synchronize_workgroup();
            for (int dl = 0; dl < DW_TILES; dl++) {
              const int dglobal = dc * DW_TILES + dl;
              if (dglobal >= D_TILES) break;
              for (int n = 0; n < CHUNK_TILES; n++) {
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
        __syncthreads();
        __threadfence();
        rocwmma::synchronize_workgroup();
      }
    }
  } else {
  // ---- K/V block loop ----
  const int k_blocks = (params.kL + BLOCK_N - 1) / BLOCK_N;
  const int blocks_per_split = (k_blocks + SPLIT_COUNT - 1) / SPLIT_COUNT;
  const int k_begin = split_index * blocks_per_split * BLOCK_N;
  const int k_end = min(params.kL, (split_index + 1) * blocks_per_split * BLOCK_N);
  for (int k_start = k_begin; k_start < k_end; k_start += BLOCK_N) {
    pbegin();

    // Causal skip: if entire K block is after all queries' causal limits
    if constexpr (do_causal) {
      int last_q = q_start + min(CHUNK_M, params.qL - q_start) - 1;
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
        if constexpr (REUSE_Q_CHUNK) {
          load_tile<T, Q_PAD>(
              Q_sh, Q_base + d0, params.Q_strides[2], CHUNK_M, dwid, q_valid,
              tid, NTHREADS);
          rocwmma::synchronize_workgroup();
        }
        // K2 (the partial K double buffer): the first block stages all 64 rows
        // into KV_sh; every later block stages only rows 32-63 (rows 0-31
        // were prefetched into K2_sh by the previous block, hidden behind the
        // P-convert + P GEMM + O GEMM). Rows beyond k_valid are zeroed by the
        // load_tile valid-row handling. K2 engages only for the single-chunk
        // shapes (N_DCHUNKS == 1, D <= DW): the double-chunk D=256 shape would
        // need a 32 x (D+4) tile (16.6KB, 67.0KB total, over the 64KB cap),
        // and the D=256 faces (gemma/qwen35/nemotron) already clear 80%, so
        // they keep the original full-load path.
        load_tile<T, KV_PAD>(
            KV_sh, K_base + d0, params.K_strides[2], BLOCK_N, dwid, k_valid,
            tid, NTHREADS);
        // Class fix (the RCA 12-17 site audit): the K_sh scalar write is read
        // by the k_frag load_matrix_sync (a WMMA-unit read); the workgroup
        // sync carries the scalar-to-matrix-unit flush.
        rocwmma::synchronize_workgroup();

        for (int d = 0; d < DW_TILES; d++) {
          frag_a q_frag;
          rocwmma::load_matrix_sync(
              q_frag, Q_sh + ((BLOCK_DW == 64 && !REUSE_Q_CHUNK) ? dc * CHUNK_M * Q_PAD : 0) +
                  wave * WT * Q_PAD + d * WT, Q_PAD);

          for (int n = 0; n < N_TILES; n++) {
            frag_b_col k_frag;
            // K2: the first block (and the double-chunk D=256 shape) reads
            // all four 16-row tiles from KV_sh; later single-chunk blocks
            // read tiles 0-1 (rows 0-31) from K2_sh and tiles 2-3 (rows
            // 32-63) from KV_sh at the 32-row offset.
            const T* k_row = KV_sh + n * WT * KV_PAD;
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
            S_global + wave * WT * S_PAD + n * WT, s_acc[n], S_PAD,
            rocwmma::mem_row_major);
      }
    }
    // rocWMMA store_matrix_sync to LDS does NOT guarantee visibility to other
    // waves (or even to scalar loads) with a plain __syncthreads(). Flush the
    // matrix-unit LDS traffic before the online-softmax scalar readers run.
    //
    // Row ownership MUST match the WMMA writer: wave w owns rows [w*16, w*16+16).
    // The old "if (tid < CHUNK_M)" softmax had wave0 lanes 16..31 read rows
    // 16..31 written by wave1 — a cross-wave LDS read of WMMA stores. That is
    // why L<=16 (single wave of real query rows) passed while L>=32 diverged.
    __threadfence();
    rocwmma::synchronize_workgroup();
    pend(2);
    pbegin();
    for (int half = 0; half < KEY_CHUNKS; ++half) {
      const int chunk_start = k_start + half * CHUNK_N;
      if (chunk_start >= params.kL) continue;
      const int chunk_valid = min(CHUNK_N, params.kL - chunk_start);
    // Cooperative wave-32 online softmax. Lane r_local owns row r_local's
    // m/l/scale state in registers; all lanes participate in the reductions.
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr int VALS_PER_LANE = CHUNK_N / 32; // 2 for BLOCK_N=64
    #pragma unroll 1
    for (int r_local = 0; r_local < WT; ++r_local) {
      int row = wave * WT + r_local;
      int q_idx = q_start + row;
      bool valid = q_idx < params.qL;
      float local_max = -1e30f;
      #pragma unroll
      for (int k = 0; k < VALS_PER_LANE; ++k) {
        int j = half * CHUNK_N + lane + k * 32;
        bool use = valid && (chunk_start + lane + k * 32) < params.kL;
        if constexpr (do_causal)
          use = use && ((chunk_start + lane + k * 32) <= (params.kL - params.qL + q_idx));
        if (use)
          local_max = fmaxf(local_max, S_global[row * S_PAD + j]);
      }
      local_max = fmaxf(local_max, __shfl_xor(local_max, 1));
      local_max = fmaxf(local_max, __shfl_xor(local_max, 2));
      local_max = fmaxf(local_max, __shfl_xor(local_max, 4));
      local_max = fmaxf(local_max, __shfl_xor(local_max, 8));
      local_max = fmaxf(local_max, __shfl_xor(local_max, 16));
      float old_m = (lane == r_local) ? m_reg : 0.0f;
      old_m = __shfl_sync(__activemask(), old_m, r_local);
      float old_l = (lane == r_local) ? l_reg : 0.0f;
      old_l = __shfl_sync(__activemask(), old_l, r_local);
      float new_m = fmaxf(old_m, local_max);
      float scale_old =
          (old_m > -1e29f) ? exp2f((old_m - new_m) * LOG2E) : 0.0f;

      float local_sum = 0.0f;
      #pragma unroll
      for (int k = 0; k < VALS_PER_LANE; ++k) {
        int j = half * CHUNK_N + lane + k * 32;
        bool use = valid && (chunk_start + lane + k * 32) < params.kL;
        if constexpr (do_causal)
          use = use && ((chunk_start + lane + k * 32) <= (params.kL - params.qL + q_idx));
        if (use) {
          float p = exp2f((S_global[row * S_PAD + j] - new_m) * LOG2E);
          S_global[row * S_PAD + j] = p;
          local_sum += p;
        } else {
          S_global[row * S_PAD + j] = 0.0f;
        }
      }
      local_sum += __shfl_xor(local_sum, 1);
      local_sum += __shfl_xor(local_sum, 2);
      local_sum += __shfl_xor(local_sum, 4);
      local_sum += __shfl_xor(local_sum, 8);
      local_sum += __shfl_xor(local_sum, 16);

      if (lane == r_local) {
        m_reg = new_m;
        l_reg = old_l * scale_old + local_sum;
      }
      // R144: broadcast each row's scale to every lane and retain it for
      // that row's later rescale.
      scale_reg[r_local] = __shfl_sync(__activemask(), scale_old, r_local);
    }
    __threadfence();
    rocwmma::synchronize_workgroup();
    pend(3);
    pbegin();
    // A scale of one is a bit-exact no-op, so the rescale can stay unconditional
    // without a workgroup flag in shared or global memory.
    const bool do_rescale = true;

    // ---- Rescale O accumulators by scale_old (conditional + batched) ----
    // Since the fragment layout is opaque, store→scale→reload via shared
    // memory. R142 keeps the requested batch and grows the re-tile launch
    // window so the complete two-wave staging fits after KV_sh. The
    // per-element scale is unchanged (bit-exact).
    if (do_rescale && params.r159) {
      // R159: scale each accumulator element in its register fragment. The
      // lane/element mapping is the banked R136 mapping; multiplication order
      // per element is unchanged and no O accumulator tile enters LDS.
      for (int d = 0; d < D_TILES; d++) {
        for (int e = 0; e < o_acc[d].num_elements; e++) {
          const int local_row = (lane < 16) ? e : 8 + e;
          o_acc[d].x[e] *= scale_reg[local_row];
        }
      }
    }
    if (do_rescale && !params.r159) {
      constexpr int TILES_PER_BATCH = (D <= 64) ? 2 : 4;
      constexpr int OT_PAD = WT + 4;
      constexpr int TILE_F32 = WT * OT_PAD;
      constexpr int WAVE_F32 = TILES_PER_BATCH * TILE_F32;
      // K is dead after the S GEMM; Q_sh stays hoisted across K blocks.
      // The host allocation reserves the larger of KV_sh and this staging.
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
            float s = scale_reg[lane];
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

    // ---- Convert P (f32 in S_sh) to bf16 in KV_sh for WMMA P@V ----
    // Next lever (the same-day A/B verdict: the vreg V-merge is not a wall
    // win - the 512B/thread vreg pressure + the extra barrier cost the V
    // load latency it hides; the old standalone V stage is restored, the Q
    // hoist + the 2-wave rescale stay).
    {
      int total = CHUNK_M * CHUNK_N;
      int per_t = (total + NTHREADS - 1) / NTHREADS;
      for (int i = 0; i < per_t; i++) {
        int idx = i * NTHREADS + tid;
        if (idx < total) {
          int r = idx / CHUNK_N;
          int c = idx % CHUNK_N;
          KV_sh[r * P_PAD + half * CHUNK_N + c] = static_cast<T>(S_global[r * S_PAD + half * CHUNK_N + c]);
        }
      }
    }
    // Class fix (the RCA 12-17 site audit): the P_sh scalar write is read by
    // the p_frag load_matrix_sync (a WMMA-unit read); the workgroup sync
    // carries the scalar-to-matrix-unit flush.
    __threadfence();
    rocwmma::synchronize_workgroup();
    pend(5);
    pbegin();

    // ---- O += P @ V via WMMA, output head dim tiled in DW slices ----
    // P (bf16) stays resident in KV_sh; V is streamed one DW-wide slice into
    // S_sh (the f32 scores are no longer needed) and consumed immediately, so
    // a full D=256 V tile never has to coexist with P in LDS.
    {
      T* P_sh = KV_sh;
      T* V_sh = V_global;
      const T* V_base = V + bid_b * params.V_strides[0]
                          + bid_kv_h * params.V_strides[1]
                          + chunk_start * params.V_strides[2];

      for (int dc = 0; dc < N_DCHUNKS; dc++) {
        const int d0 = dc * DW;
        const int dwid = min(DW, D - d0);
        load_tile<T, KV_PAD>(
            V_sh, V_base + d0, params.V_strides[2], CHUNK_N, dwid, chunk_valid, tid,
            NTHREADS);
        // Class fix (the RCA 12-17 site audit): the V_sh scalar write is read
        // by the v_frag load_matrix_sync (a WMMA-unit read); the workgroup
        // sync carries the scalar-to-matrix-unit flush.
        __threadfence();
        rocwmma::synchronize_workgroup();

        for (int dl = 0; dl < DW_TILES; dl++) {
          const int dglobal = dc * DW_TILES + dl;
          if (dglobal >= D_TILES)
            break;
          for (int n = 0; n < CHUNK_TILES; n++) {
            frag_a p_frag;
            frag_b_row v_frag;
            rocwmma::load_matrix_sync(
                p_frag, P_sh + wave * WT * P_PAD + (half * CHUNK_TILES + n) * WT, P_PAD);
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
    }
  } // end K/V loop
  } // end non-serial path

  // ---- Finalize: normalize O and write to global ----
  pbegin();
  {
    float* o_tmp = reinterpret_cast<float*>(Q_sh); // Reuse Q_sh
    constexpr int OT_PAD = WT + 4;

    for (int d = 0; d < D_TILES; d++) {
      rocwmma::store_matrix_sync(
          o_tmp + wave * WT * OT_PAD, o_acc[d], OT_PAD,
          rocwmma::mem_row_major);
      rocwmma::synchronize_workgroup();

      if (lane < WT) {
        int row = wave * WT + lane;
        int q_idx = q_start + row;
        if (q_idx < params.qL) {
          float inv_l = (l_reg > 0.0f) ? (1.0f / l_reg) : 0.0f;
          float* src = o_tmp + wave * WT * OT_PAD + lane * OT_PAD;
          if constexpr (SPLIT_COUNT > 1) {
            const size_t partial_index =
                ((((bid_b * SPLIT_COUNT + split_index) * params.H + bid_h) * params.qL + q_idx) * D + d * WT);
            float* partial_dst = params.partial_o + partial_index;
            for (int c = 0; c < WT && (d * WT + c) < D; c++)
              partial_dst[c] = src[c];
            float* meta_dst = params.partial_meta +
                (((bid_b * SPLIT_COUNT + split_index) * params.H + bid_h) * params.qL + q_idx) * 2;
            meta_dst[0] = m_reg;
            meta_dst[1] = l_reg;
          } else {
            T* dst = O + bid_b * params.O_strides[0]
                       + bid_h * params.O_strides[1]
                       + q_idx * params.O_strides[2]
                       + d * WT;
            for (int c = 0; c < WT && (d * WT + c) < D; c++)
              dst[c] = static_cast<T>(src[c] * inv_l);
          }
        }
      }
      __syncthreads();
    }

    // FlashAttention-2 stats: LSE = m + log(l). Required for fused VJP; written
    // once after O is normalized so m/l match the final online softmax state.
    if (LSE != nullptr && lane < WT && SPLIT_COUNT == 1) {
      int row = wave * WT + lane;
      int q_idx = q_start + row;
      if (q_idx < params.qL) {
        float m = m_reg;
        float l = l_reg;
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
  } // end serial M chunks
#endif // ROCM_FA_WMMA
}

template <typename T, int D, int SPLIT_COUNT>
__global__ void __launch_bounds__(D, 1)
kernel_sdpa_flash_wmma_combine(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_meta,
    T* __restrict__ O,
    float* __restrict__ LSE,
    const FAWmmaParams params) {
  const int q = blockIdx.x;
  const int h = blockIdx.y;
  const int b = blockIdx.z;
  const int d = threadIdx.x;
  if (d >= D) return;
  const bool counter_write = params.counters != nullptr;
  const uint64_t counter_start = counter_write ? clock64() : 0;
  auto counter_end = [&]() {
    if (counter_write) {
      const unsigned long long elapsed = clock64() - counter_start;
      atomicAdd(&params.counters[2], elapsed);
      atomicAdd(&params.counters[4], elapsed);
      atomicAdd(&params.counters[5], 1);
    }
  };
  int nonempty = 0;
  int only = -1;
  float max_m = -1e30f;
  for (int s = 0; s < SPLIT_COUNT; ++s) {
    const float* meta = partial_meta +
        (((b * SPLIT_COUNT + s) * params.H + h) * params.qL + q) * 2;
    const float m = meta[0];
    const float l = meta[1];
    if (l > 0.0f && m > -1e29f) {
      ++nonempty;
      only = s;
      max_m = fmaxf(max_m, m);
    }
  }
  T* dst = O + b * params.O_strides[0] + h * params.O_strides[1] +
      q * params.O_strides[2] + d;
  float* lse_dst = LSE == nullptr ? nullptr :
      LSE + b * params.LSE_strides[0] + h * params.LSE_strides[1] + q * params.LSE_strides[2];
  if (nonempty == 0) {
    dst[0] = static_cast<T>(0.0f);
    if (lse_dst != nullptr) *lse_dst = -1e30f;
    counter_end();
    return;
  }
  if (nonempty == 1) {
    const float* src = partial_o +
        ((((b * SPLIT_COUNT + only) * params.H + h) * params.qL + q) * D + d);
    const float* meta = partial_meta +
        (((b * SPLIT_COUNT + only) * params.H + h) * params.qL + q) * 2;
    const float l = meta[1];
    const float inv_l = 1.0f / l;
    dst[0] = static_cast<T>(src[0] * inv_l);
    if (lse_dst != nullptr) *lse_dst = max_m + logf(l);
    counter_end();
    return;
  }
  float numerator = 0.0f;
  float denominator = 0.0f;
  constexpr float LOG2E = 1.4426950408889634f;
  for (int s = 0; s < SPLIT_COUNT; ++s) {
    const float* meta = partial_meta +
        (((b * SPLIT_COUNT + s) * params.H + h) * params.qL + q) * 2;
    const float m = meta[0];
    const float l = meta[1];
    if (l <= 0.0f || m <= -1e29f) continue;
    const float scale = exp2f((m - max_m) * LOG2E);
    const float* src = partial_o +
        ((((b * SPLIT_COUNT + s) * params.H + h) * params.qL + q) * D + d);
    numerator += scale * src[0];
    denominator += scale * l;
  }
  dst[0] = static_cast<T>(denominator > 0.0f ? numerator / denominator : 0.0f);
  if (lse_dst != nullptr) *lse_dst = max_m + logf(denominator);
  counter_end();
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
int sdpa_flash_wmma_smem(int D, int BM, int BN, int DW_MAX) {
  const int DW = (D < DW_MAX) ? D : DW_MAX;
  // Q and K/P are unpadded. Scores, V, and all online-softmax state are outside
  // LDS, so the D=128 workgroup requests exactly 32,768 B at the default tile.
  return (BM + BN) * DW * (int)sizeof(uint16_t);
}

int sdpa_flash_wmma_smem(int D) { return sdpa_flash_wmma_smem(D, 64, 64, 128); }

int sdpa_flash_wmma_smem_r159(int D, int BM, int BN, int DW_MAX) {
  const int DW = (D < DW_MAX) ? D : DW_MAX;
  const int N_DCHUNKS = (D + DW - 1) / DW;
  const int Q_CHUNKS = (D == 128 && DW == 64) ? 1 : N_DCHUNKS;
  return (BM * DW * Q_CHUNKS + BN * DW) * (int)sizeof(uint16_t);
}

int sdpa_flash_wmma_smem_retile(int D, int BM, int BN, int DW_MAX) {
  const int DW = (D < DW_MAX) ? D : DW_MAX;
  const int N_DCHUNKS = (D + DW - 1) / DW;
  const int Q_PAD = DW + 4;
  const int KV_PAD = DW + 4;
  const int Q_REGION_BYTES =
      BM * Q_PAD * N_DCHUNKS * (int)sizeof(uint16_t);
  const int KV_REGION_BYTES = BN * KV_PAD * (int)sizeof(uint16_t);
  constexpr int WT = 16;
  const int REQUESTED_BATCH = (D <= 64) ? 2 : 4;
  const int STAGING_BYTES =
      2 * REQUESTED_BATCH * WT * (WT + 4) * (int)sizeof(float);
  // R142: retain the requested rescale batch and grow the on-chip window
  // instead of reducing the batch to fit the old KV-only allocation.
  return Q_REGION_BYTES +
         (KV_REGION_BYTES > STAGING_BYTES ? KV_REGION_BYTES : STAGING_BYTES);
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
  const char* reference_env = std::getenv("MLX_ROCM_REFERENCE_PARTITION");
  const bool reference_partition = reference_env && reference_env[0] == '1' && reference_env[1] == '\0';
  const char* retile_env = std::getenv("MLX_ROCM_RETILE_ATTENTION");
  const bool retile = !reference_partition && retile_env && retile_env[0] == '1' && retile_env[1] == '\0';
  const char* r159_env = std::getenv("MLX_ROCM_R159");
  const bool r159 = !reference_partition && !retile && r159_env && r159_env[0] == '1' && r159_env[1] == '\0';
  const char* key128_env = std::getenv("MLX_ROCM_ATTENTION_KEY_TILE_128");
  const bool key128 = !retile && r159 && key128_env &&
      key128_env[0] == '1' && key128_env[1] == '\0';
  const char* m128_env = std::getenv("MLX_ROCM_ATTENTION_M128");
  const bool m128 = !retile && r159 && !key128 && D == 128 && m128_env &&
      m128_env[0] == '1' && m128_env[1] == '\0';
  const char* split_env = std::getenv("MLX_ROCM_ATTENTION_SPLIT_KEY");
  int split_count = reference_partition ? 4 : (split_env ? std::atoi(split_env) : 1);
  if (!reference_partition && (split_count < 1 || split_count > 4)) split_count = 1;
  const bool split_active = reference_partition || (split_count > 1 && !retile && r159 && !key128 && !m128);
  const int key_bn = key128 ? 128 : 64;
  if (key128) {
    std::fprintf(stderr,
                 "[attention-key128] flag=MLX_ROCM_ATTENTION_KEY_TILE_128 value=1 key_tile=128\n");
  }
  p.r159 = r159 ? 1 : 0;
  p.reference_partition = reference_partition ? 1 : 0;
  const int grid_bm = reference_partition ? 16 : (retile ? 32 : (m128 ? 128 : BM));
  const int grid_bn = reference_partition ? 64 : (retile ? 32 : key_bn);
  const int chunk_bm = reference_partition ? 16 : (m128 ? 64 : grid_bm);
  const int dw_max = reference_partition ? 128 : (retile ? 64 : (r159 ? 64 : 128));
  const int grid_split = reference_partition ? 1 : (split_active ? split_count : 1);
  dim3 grid(reference_partition ? k.shape(1) : H, (qL + grid_bm - 1) / grid_bm, B * grid_split);
  // One full hardware wavefront per 16-row M-tile: 64 lanes on CDNA (MFMA),
  // 32 on RDNA (WMMA). rocWMMA maps the 16x16x16 fragment op onto the whole
  // wavefront, so the launched block width must track the device warp size.
  dim3 block((chunk_bm / WT) * d.warp_size(), reference_partition ? p.gqa_factor : 1);

  // Q and K/P use unpadded LDS tiles. The global scratch holds S and V only.
  int smem = reference_partition ? sdpa_flash_wmma_smem(D, 16, grid_bn, dw_max)
                    : retile ? sdpa_flash_wmma_smem_retile(D, grid_bm, grid_bn, dw_max)
                    : (r159 ? sdpa_flash_wmma_smem_r159(D, BM, key128 ? 64 : key_bn, dw_max)
                            : sdpa_flash_wmma_smem(D, BM, key_bn, dw_max));
  const int DW = D < dw_max ? D : dw_max;
  const int score_pad = retile ? grid_bn + 4 : (key128 ? 64 : grid_bn);
  const int kv_pad = retile ? DW + 4 : DW;
  const int rescale_tile_f32 = WT * (WT + 4);
  const int rescale_kv_sh_bytes = grid_bn * kv_pad * (int)sizeof(uint16_t);
  const int rescale_requested_batch = r159 ? 0 : ((D <= 64) ? 2 : 4);
  const int rescale_kv_only_max_batch = rescale_requested_batch ?
      rescale_kv_sh_bytes / (2 * rescale_tile_f32 * (int)sizeof(float)) : 0;
  const int rescale_staging_bytes = rescale_requested_batch ?
      2 * rescale_requested_batch * rescale_tile_f32 * (int)sizeof(float) : 0;
  const int rescale_rounds = rescale_requested_batch ?
      ((D + WT - 1) / WT + rescale_requested_batch - 1) / rescale_requested_batch : 0;
  static bool rescale_batch_printed[2][3] = {};
  const int rescale_arm = retile ? 1 : 0;
  const int rescale_dim_index = D <= 64 ? 0 : (D <= 128 ? 1 : 2);
  if (!rescale_batch_printed[rescale_arm][rescale_dim_index]) {
    const int rescale_q_pad = retile ? DW + 4 : DW;
    const int rescale_q_region_bytes = chunk_bm * rescale_q_pad *
        ((D + DW - 1) / DW) * (int)sizeof(uint16_t);
    std::fprintf(stderr,
                 "[rescale-batch] retile=%d D=%d tile_floats=%d kv_sh_bytes=%d requested_batch=%d kv_only_max_batch=%d chosen_batch=%d staging_bytes=%d rounds=%d q_region_bytes=%d smem_bytes=%d\n",
                 retile ? 1 : 0, D, rescale_tile_f32, rescale_kv_sh_bytes,
                 rescale_requested_batch, rescale_kv_only_max_batch,
                 rescale_requested_batch, rescale_staging_bytes,
                 rescale_rounds, rescale_q_region_bytes, smem);
    rescale_batch_printed[rescale_arm][rescale_dim_index] = true;
  }
  const size_t score_floats = (size_t)chunk_bm * score_pad;
  const size_t v_floats = ((size_t)(key128 ? 64 : grid_bn) * kv_pad * sizeof(uint16_t) + sizeof(float) - 1) / sizeof(float);
  const size_t staging_floats = score_floats > v_floats ? score_floats : v_floats;
  const size_t workgroups = (size_t)grid.x * grid.y * grid.z;
  const size_t launched_workgroups = workgroups * (reference_partition ? p.gqa_factor : 1);
  const size_t scratch_stride = staging_floats;
  const size_t scratch_floats = launched_workgroups * scratch_stride;
  array scratch({(int)scratch_floats}, float32, nullptr, {});
  scratch.set_data(rocm::malloc_async(scratch.nbytes(), enc));
  enc.add_temporary(scratch);
  const size_t partial_floats = split_active ?
      (size_t)B * split_count * H * qL * D : 0;
  const size_t meta_floats = split_active ?
      (size_t)B * split_count * H * qL * 2 : 0;
  array partial_o({(int)partial_floats}, float32, nullptr, {});
  array partial_meta({(int)meta_floats}, float32, nullptr, {});
  if (split_active) {
    partial_o.set_data(rocm::malloc_async(partial_o.nbytes(), enc));
    partial_meta.set_data(rocm::malloc_async(partial_meta.nbytes(), enc));
    enc.add_temporary(partial_o);
    enc.add_temporary(partial_meta);
    enc.set_output_array(partial_o);
    enc.set_output_array(partial_meta);
    p.partial_o = gpu_ptr<float>(partial_o);
    p.partial_meta = gpu_ptr<float>(partial_meta);
  }
  static bool layout_printed = false;
  if (!layout_printed) {
    std::fprintf(stderr, "[wmma-layout] dynamic_smem=%d local_shared_bytes=%d per_workgroup_scratch_bytes=%zu global_scratch_bytes=%zu state_lds_bytes=0 retile_flag=MLX_ROCM_RETILE_ATTENTION retile_value=%d r159_flag=MLX_ROCM_R159 r159_value=%d m128_flag=MLX_ROCM_ATTENTION_M128 m128_value=%d grid_bm=%d grid_workgroups=%zu\n", smem, smem, staging_floats * sizeof(float), scratch.nbytes(), retile ? 1 : 0, r159 ? 1 : 0, m128 ? 1 : 0, grid_bm, workgroups);
    layout_printed = true;
  }
  if (reference_partition) {
    const int kv_heads = (int)k.shape(1);
    const size_t query_tiles = (qL + 15) / 16;
    const size_t output_tiles = query_tiles * kv_heads;
    const size_t query_head_slots = (size_t)kv_heads * (size_t)p.gqa_factor;
    const bool exact_pairing = p.gqa_factor > 0 && query_head_slots == (size_t)H;
    std::fprintf(stderr,
                 "[attention-reference-partition] flag=MLX_ROCM_REFERENCE_PARTITION value=1 query_rows=16 kv_heads=%d head_slots=%d derived_slots=%d slots_x_kv_heads=%zu query_heads=%d query_tiles=%zu expected_output_tiles=%zu grid_workgroups=%zu launched_workgroups=%zu allocated_rows=%zu split_count=%d exact_pairing=%s clamp_can_fire=%s\n",
                 kv_heads, p.gqa_factor, p.gqa_factor, query_head_slots, H, query_tiles,
                 output_tiles, workgroups, launched_workgroups, launched_workgroups * 16,
                 split_count, exact_pairing ? "true" : "false", exact_pairing ? "false" : "true");
  }
  if (m128) {
    std::fprintf(stderr,
                 "[attention-m128] flag=MLX_ROCM_ATTENTION_M128 value=1 block_m=128 chunk_m=64 grid_bm=128 expected_wmma_launches_per_rep=16 expected_wmma_workgroups=%zu\n",
                 workgroups);
  }
  if (split_active) {
    std::fprintf(stderr,
                 "[attention-split-key] flag=MLX_ROCM_ATTENTION_SPLIT_KEY value=%d split_count=%d grid_workgroups=%zu dynamic_smem=%d\n",
                 split_count, split_count, workgroups, smem);
  }

  const char* r214_env = std::getenv("R214_COUNTERS");
  const bool r214_enabled = r214_env && r214_env[0] == '1' && r214_env[1] == '\0';
  rocm::R214CounterState& r214_state = rocm::r214_counter_state();
  if (r214_enabled) rocm::r214_counter_init(r214_state);
  p.counters = (r214_enabled && r214_state.ready) ? r214_state.device : nullptr;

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
    hipError_t zero_status = hipMemsetAsync(
        fa_dbg, 0, 4096 * sizeof(float),
        static_cast<hipStream_t>(enc.stream()));
    if (zero_status != hipSuccess) {
      std::fprintf(stderr, "[fa-profile] memset_error=%d %s\n",
                   static_cast<int>(zero_status), hipGetErrorString(zero_status));
    }
    p.pmode = 3;
    p.dbg = fa_dbg;
  }

  auto print_occupancy = [&](const void* kernel, int block_size, uint32_t dynamic_smem) {
    int blocks = 0;
    hipError_t status = hipOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks, kernel, block_size, dynamic_smem);
    hipFuncAttributes attributes{};
    hipError_t attribute_status = hipFuncGetAttributes(&attributes, kernel);
    if (status == hipSuccess && attribute_status == hipSuccess) {
      std::fprintf(stderr,
                   "[wmma-layout] blocks_per_CU=%d source=hipOccupancyMaxActiveBlocksPerMultiprocessor dynamic_smem=%u registers=%d shared_size_bytes=%zu\n",
                   blocks, dynamic_smem, attributes.numRegs,
                   attributes.sharedSizeBytes);
    } else if (status == hipSuccess) {
      std::fprintf(stderr,
                   "[wmma-layout] blocks_per_CU=%d source=hipOccupancyMaxActiveBlocksPerMultiprocessor dynamic_smem=%u registers=unavailable attribute_error=%d\n",
                   blocks, dynamic_smem, static_cast<int>(attribute_status));
    } else {
      std::fprintf(stderr,
                   "[wmma-layout] blocks_per_CU=unavailable dynamic_smem=%u hip_error=%d attribute_error=%d\n",
                   dynamic_smem, static_cast<int>(status),
                   static_cast<int>(attribute_status));
    }
  };

  auto launch = [&](auto type_tag, auto causal_tag, auto dim_tag) {
    using DT = decltype(type_tag);
    constexpr bool C = decltype(causal_tag)::value;
    constexpr int DD = decltype(dim_tag)::value;
    print_occupancy(reinterpret_cast<const void*>(&rocm::kernel_sdpa_flash_wmma<DT, C, DD, BM, BN>), block.x, smem);
    enc.add_kernel_node_ex(
        &rocm::kernel_sdpa_flash_wmma<DT, C, DD, BM, BN>,
        grid, block, static_cast<uint32_t>(smem),
        gpu_ptr<const DT>(q), gpu_ptr<const DT>(k),
        gpu_ptr<const DT>(v), gpu_ptr<DT>(o), lse_ptr, gpu_ptr<float>(scratch), p);
  };

  auto launch_r159 = [&](auto type_tag, auto causal_tag, auto dim_tag) {
    using DT = decltype(type_tag);
    constexpr bool C = decltype(causal_tag)::value;
    constexpr int DD = decltype(dim_tag)::value;
    print_occupancy(reinterpret_cast<const void*>(&rocm::kernel_sdpa_flash_wmma<DT, C, DD, BM, BN, 64>), block.x, smem);
    enc.add_kernel_node_ex(
        &rocm::kernel_sdpa_flash_wmma<DT, C, DD, BM, BN, 64>,
        grid, block, static_cast<uint32_t>(smem),
        gpu_ptr<const DT>(q), gpu_ptr<const DT>(k),
        gpu_ptr<const DT>(v), gpu_ptr<DT>(o), lse_ptr, gpu_ptr<float>(scratch), p);
  };

  auto launch_retile = [&](auto type_tag, auto causal_tag, auto dim_tag) {
    using DT = decltype(type_tag);
    constexpr bool C = decltype(causal_tag)::value;
    constexpr int DD = decltype(dim_tag)::value;
    print_occupancy(reinterpret_cast<const void*>(&rocm::kernel_sdpa_flash_wmma<DT, C, DD, 32, 32, 64>), block.x, smem);
    enc.add_kernel_node_ex(
        &rocm::kernel_sdpa_flash_wmma<DT, C, DD, 32, 32, 64>,
        grid, block, static_cast<uint32_t>(smem),
        gpu_ptr<const DT>(q), gpu_ptr<const DT>(k),
        gpu_ptr<const DT>(v), gpu_ptr<DT>(o), lse_ptr, gpu_ptr<float>(scratch), p);
  };

  auto launch_key128 = [&](auto type_tag, auto causal_tag, auto dim_tag) {
    using DT = decltype(type_tag);
    constexpr bool C = decltype(causal_tag)::value;
    constexpr int DD = decltype(dim_tag)::value;
    print_occupancy(reinterpret_cast<const void*>(&rocm::kernel_sdpa_flash_wmma<DT, C, DD, BM, 128, 64, true>), block.x, smem);
    enc.add_kernel_node_ex(
        &rocm::kernel_sdpa_flash_wmma<DT, C, DD, BM, 128, 64, true>,
        grid, block, static_cast<uint32_t>(smem),
        gpu_ptr<const DT>(q), gpu_ptr<const DT>(k),
        gpu_ptr<const DT>(v), gpu_ptr<DT>(o), lse_ptr, gpu_ptr<float>(scratch), p);
  };

  auto launch_m128 = [&](auto type_tag, auto causal_tag, auto dim_tag) {
    using DT = decltype(type_tag);
    constexpr bool C = decltype(causal_tag)::value;
    constexpr int DD = decltype(dim_tag)::value;
    print_occupancy(reinterpret_cast<const void*>(&rocm::kernel_sdpa_flash_wmma<DT, C, DD, 128, BN, 64, false, 2>), block.x, smem);
    enc.add_kernel_node_ex(
        &rocm::kernel_sdpa_flash_wmma<DT, C, DD, 128, BN, 64, false, 2>,
        grid, block, static_cast<uint32_t>(smem),
        gpu_ptr<const DT>(q), gpu_ptr<const DT>(k),
        gpu_ptr<const DT>(v), gpu_ptr<DT>(o), lse_ptr, gpu_ptr<float>(scratch), p);
  };

  auto launch_split_impl = [&](auto type_tag, auto causal_tag, auto dim_tag, auto split_tag) {
    using DT = decltype(type_tag);
    constexpr bool C = decltype(causal_tag)::value;
    constexpr int DD = decltype(dim_tag)::value;
    constexpr int S = decltype(split_tag)::value;
    if (reference_partition) {
      for (int s = 0; s < S; ++s) {
        p.split_index_override = s;
        print_occupancy(reinterpret_cast<const void*>(&rocm::kernel_sdpa_flash_wmma<DT, C, DD, 16, BN, 128, false, 1, S>), block.x * block.y, smem);
        enc.add_kernel_node_ex(
            &rocm::kernel_sdpa_flash_wmma<DT, C, DD, 16, BN, 128, false, 1, S>,
            grid, block, static_cast<uint32_t>(smem),
            gpu_ptr<const DT>(q), gpu_ptr<const DT>(k),
            gpu_ptr<const DT>(v), gpu_ptr<DT>(o), lse_ptr, gpu_ptr<float>(scratch), p);
      }
    } else {
      print_occupancy(reinterpret_cast<const void*>(&rocm::kernel_sdpa_flash_wmma<DT, C, DD, BM, BN, 64, false, 1, S>), block.x * block.y, smem);
      enc.add_kernel_node_ex(
          &rocm::kernel_sdpa_flash_wmma<DT, C, DD, BM, BN, 64, false, 1, S>,
          grid, block, static_cast<uint32_t>(smem),
          gpu_ptr<const DT>(q), gpu_ptr<const DT>(k),
          gpu_ptr<const DT>(v), gpu_ptr<DT>(o), lse_ptr, gpu_ptr<float>(scratch), p);
    }
    dim3 combine_grid(qL, H, B);
    enc.add_kernel_node_ex(
        &rocm::kernel_sdpa_flash_wmma_combine<DT, DD, S>,
        combine_grid, dim3(DD), 0,
        gpu_ptr<const float>(partial_o), gpu_ptr<const float>(partial_meta),
        gpu_ptr<DT>(o), lse_ptr, p);
  };

  auto launch_split = [&](auto type_tag, auto causal_tag, auto dim_tag) {
    if (split_count == 2) {
      launch_split_impl(type_tag, causal_tag, dim_tag, std::integral_constant<int, 2>());
    } else if (split_count == 3) {
      launch_split_impl(type_tag, causal_tag, dim_tag, std::integral_constant<int, 3>());
    } else {
      launch_split_impl(type_tag, causal_tag, dim_tag, std::integral_constant<int, 4>());
    }
  };

  auto dispatch_dim = [&](auto tt, auto ct) {
    if (split_active) {
      if (D == 64) launch_split(tt, ct, std::integral_constant<int, 64>());
      else if (D == 128) launch_split(tt, ct, std::integral_constant<int, 128>());
      else if (D == 256) launch_split(tt, ct, std::integral_constant<int, 256>());
      return;
    }
    if (m128) {
      launch_m128(tt, ct, std::integral_constant<int, 128>());
      return;
    }
    if (key128) {
      if (D == 64)  launch_key128(tt, ct, std::integral_constant<int, 64>());
      else if (D == 128) launch_key128(tt, ct, std::integral_constant<int, 128>());
      else if (D == 256) launch_key128(tt, ct, std::integral_constant<int, 256>());
      return;
    }
    if (retile) {
      if (D == 64)  launch_retile(tt, ct, std::integral_constant<int, 64>());
      else if (D == 128) launch_retile(tt, ct, std::integral_constant<int, 128>());
      else if (D == 256) launch_retile(tt, ct, std::integral_constant<int, 256>());
      return;
    }
    if (r159) {
      if (D == 64)  launch_r159(tt, ct, std::integral_constant<int, 64>());
      else if (D == 128) launch_r159(tt, ct, std::integral_constant<int, 128>());
      else if (D == 256) launch_r159(tt, ct, std::integral_constant<int, 256>());
      return;
    }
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
  if (p.counters != nullptr) {
    rocm::r214_counter_sample(enc, r214_state);
  }
}

} // namespace mlx::core
