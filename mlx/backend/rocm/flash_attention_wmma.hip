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

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
#define ROCM_FA_WMMA 1
#include <rocwmma/rocwmma.hpp>
#else
#define ROCM_FA_WMMA 0
#endif

namespace mlx::core {
namespace rocm {

constexpr unsigned int R216_PHASE_COUNT = 10;

struct R216Record {
  unsigned long long start_units;
  unsigned long long end_units;
  unsigned long long host_launch_ns;
  unsigned long long launch_seq;
  unsigned long long class_id;
  unsigned long long phase_id;
  unsigned long long tick_start_units;
  unsigned long long tick_end_units;
  unsigned long long grid_x;
  unsigned long long grid_y;
  unsigned long long grid_z;
  unsigned long long total_blocks;
};

struct R216CounterBlock {
  unsigned long long slot;
  unsigned long long overflow;
};

struct R216RecordParams {
  R216Record* records;
  R216CounterBlock* counters;
  unsigned long long* arrivals;
  unsigned long long* completions;
  unsigned long long capacity;
  unsigned long long host_launch_ns;
  unsigned long long launch_seq;
  unsigned long long class_id;
  unsigned int grid_x;
  unsigned int grid_y;
  unsigned int grid_z;
  unsigned int total_blocks;
};

#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
__device__ inline bool r216_slot_valid(const R216RecordParams& p, unsigned int phase, unsigned long long& slot) {
  if (p.records == nullptr || p.counters == nullptr || p.arrivals == nullptr || p.completions == nullptr) return false;
  if (threadIdx.x != 0) return false;
  if (p.class_id == 255) slot = p.launch_seq - 1;
  else slot = (p.launch_seq - 1) * R216_PHASE_COUNT + phase;
  if (slot >= p.capacity) {
    atomicAdd(&p.counters->overflow, 1ULL);
    return false;
  }
  return true;
}

__device__ inline void r216_device_begin(const R216RecordParams& p, unsigned int phase) {
  unsigned long long slot = 0;
  if (!r216_slot_valid(p, phase, slot)) return;
  const unsigned long long arrival = atomicAdd(&p.arrivals[slot], 1ULL);
  if (arrival != 0) return;
  const unsigned long long tick_start = static_cast<unsigned long long>(wall_clock64());
  const unsigned long long tick_end = static_cast<unsigned long long>(wall_clock64());
  R216Record& record = p.records[slot];
  record.tick_start_units = tick_start;
  record.tick_end_units = tick_end;
  record.start_units = tick_end;
  record.host_launch_ns = p.host_launch_ns;
  record.launch_seq = p.launch_seq;
  record.class_id = p.class_id;
  record.phase_id = phase;
  record.grid_x = p.grid_x;
  record.grid_y = p.grid_y;
  record.grid_z = p.grid_z;
  record.total_blocks = p.total_blocks;
}

__device__ inline void r216_device_end(const R216RecordParams& p, unsigned int phase, bool final) {
  unsigned long long slot = 0;
  if (!r216_slot_valid(p, phase, slot)) return;
  if (!final) return;
  const unsigned long long completion = atomicAdd(&p.completions[slot], 1ULL);
  if (completion != p.total_blocks - 1) return;
  p.records[slot].end_units = static_cast<unsigned long long>(wall_clock64());
  atomicAdd(&p.counters->slot, 1ULL);
}
#endif

__global__ void kernel_r216_noop(const R216RecordParams p) {
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
  if (threadIdx.x == 0) {
    r216_device_begin(p, 0);
    r216_device_end(p, 0, true);
  }
#endif
}

struct FAWmmaParams {
  int B, H, D, qL, kL, gqa_factor;
  float scale;
  int64_t Q_strides[3], K_strides[3], V_strides[3], O_strides[3];
  int64_t LSE_strides[3];
  int pmode;
  const float* dbg;
  R216RecordParams r216;
};

constexpr size_t R216_CAPACITY = 65536;

struct R216HostState {
  R216Record* device_records = nullptr;
  R216CounterBlock* device_counters = nullptr;
  unsigned long long* device_arrivals = nullptr;
  unsigned long long* device_completions = nullptr;
  size_t capacity = R216_CAPACITY;
  std::atomic<unsigned long long> requested{0};
  bool ready = false;
  bool registered = false;
  bool floor_mode = false;
};

inline R216HostState& r216_host_state() {
  static R216HostState state;
  return state;
}

inline void r216_dump_records();

inline void r216_ensure_init(R216HostState& s) {
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  if (s.ready) return;
  hipError_t record_status = hipMalloc(reinterpret_cast<void**>(&s.device_records), s.capacity * sizeof(R216Record));
  if (record_status != hipSuccess) {
    std::fprintf(stderr, "[r216-init-error] records_error=%d %s\n", static_cast<int>(record_status), hipGetErrorString(record_status));
    return;
  }
  hipError_t counter_status = hipMalloc(reinterpret_cast<void**>(&s.device_counters), sizeof(R216CounterBlock));
  if (counter_status != hipSuccess) {
    std::fprintf(stderr, "[r216-init-error] counters_error=%d %s\n", static_cast<int>(counter_status), hipGetErrorString(counter_status));
    (void)hipFree(s.device_records);
    s.device_records = nullptr;
    return;
  }
  hipError_t arrival_status = hipMalloc(reinterpret_cast<void**>(&s.device_arrivals), R216_PHASE_COUNT * 2 * s.capacity * sizeof(unsigned long long));
  if (arrival_status != hipSuccess) {
    std::fprintf(stderr, "[r216-init-error] arrivals_error=%d %s\n", static_cast<int>(arrival_status), hipGetErrorString(arrival_status));
    (void)hipFree(s.device_records);
    (void)hipFree(s.device_counters);
    s.device_records = nullptr;
    s.device_counters = nullptr;
    return;
  }
  s.device_completions = s.device_arrivals + R216_PHASE_COUNT * s.capacity;
  hipError_t records_clear = hipMemset(s.device_records, 0, s.capacity * sizeof(R216Record));
  hipError_t counters_clear = hipMemset(s.device_counters, 0, sizeof(R216CounterBlock));
  hipError_t arrivals_clear = hipMemset(s.device_arrivals, 0, R216_PHASE_COUNT * 2 * s.capacity * sizeof(unsigned long long));
  if (records_clear != hipSuccess || counters_clear != hipSuccess || arrivals_clear != hipSuccess) {
    std::fprintf(stderr, "[r216-init-error] memset records=%d counters=%d arrivals=%d\n", static_cast<int>(records_clear), static_cast<int>(counters_clear), static_cast<int>(arrivals_clear));
    (void)hipFree(s.device_records);
    (void)hipFree(s.device_counters);
    (void)hipFree(s.device_arrivals);
    s.device_records = nullptr;
    s.device_counters = nullptr;
    s.device_arrivals = nullptr;
    s.device_completions = nullptr;
    return;
  }
  s.ready = true;
  if (!s.registered) {
    std::atexit(r216_dump_records);
    s.registered = true;
  }
  std::fprintf(stderr, "[r216-init] capacity=%zu record_bytes=%zu clock=wall_clock64 owner=FIRST_TO_LAST_BLOCK\n", s.capacity, s.capacity * sizeof(R216Record));
}

inline unsigned long long r216_host_ns() {
  return static_cast<unsigned long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

inline void r216_dump_records() {
  R216HostState& s = r216_host_state();
  if (!s.ready) return;
  hipError_t sync_status = hipDeviceSynchronize();
  R216CounterBlock counters{};
  hipError_t copy_status = hipSuccess;
  if (sync_status == hipSuccess) copy_status = hipMemcpy(&counters, s.device_counters, sizeof(counters), hipMemcpyDeviceToHost);
  if (sync_status != hipSuccess || copy_status != hipSuccess) {
    std::fprintf(stderr, "[r216-final-error] sync_error=%d copy_error=%d\n", static_cast<int>(sync_status), static_cast<int>(copy_status));
    return;
  }
  const unsigned long long delivered = counters.slot < s.capacity ? counters.slot : s.capacity;
  std::vector<R216Record> all_records(s.capacity);
  copy_status = hipMemcpy(all_records.data(), s.device_records, s.capacity * sizeof(R216Record), hipMemcpyDeviceToHost);
  if (copy_status != hipSuccess) {
    std::fprintf(stderr, "[r216-final-error] records_copy_error=%d\n", static_cast<int>(copy_status));
    return;
  }
  std::vector<R216Record> records;
  records.reserve(delivered);
  for (const auto& record : all_records) {
    if (record.start_units != 0 || record.end_units != 0) records.push_back(record);
  }
  if (records.size() != delivered) {
    std::fprintf(stderr, "[r216-final-error] record_population_mismatch=delivered:%llu occupied:%zu\n", delivered, records.size());
  }
  bool dead_clock = delivered == 0;
  bool all_start_identical = delivered > 1;
  bool all_end_identical = delivered > 1;
  unsigned long long zero_duration = 0;
  unsigned long long attention_records = 0;
  unsigned long long noop_records = 0;
  unsigned long long floor_duration_units = 0;
  unsigned long long device_min = ~0ULL, device_max = 0, host_min = ~0ULL, host_max = 0;
  for (size_t i = 0; i < records.size(); ++i) {
    const auto& r = records[i];
    if (r.end_units <= r.start_units) {
      dead_clock = true;
      ++zero_duration;
    }
    if (i > 0) {
      all_start_identical = all_start_identical && r.start_units == records[0].start_units;
      all_end_identical = all_end_identical && r.end_units == records[0].end_units;
    }
    if (r.class_id == 1) {
      ++attention_records;
      device_min = std::min(device_min, r.start_units);
      device_max = std::max(device_max, r.end_units);
      host_min = std::min(host_min, r.host_launch_ns);
      host_max = std::max(host_max, r.host_launch_ns);
    }
    if (r.class_id == 255) {
      ++noop_records;
      if (s.floor_mode && floor_duration_units == 0) floor_duration_units = r.end_units - r.start_units;
    }
  }
  if (all_start_identical || all_end_identical) dead_clock = true;
  const unsigned long long device_advance = device_max > device_min ? device_max - device_min : 0;
  const unsigned long long host_advance = host_max > host_min ? host_max - host_min : 0;
  const double device_host_ratio = host_advance > 0 ? static_cast<double>(device_advance) / static_cast<double>(host_advance) : 0.0;
  const double tick_size_ns = device_host_ratio > 0.0 ? 1.0 / device_host_ratio : 0.0;
  const unsigned long long requested_records = s.floor_mode ? s.requested.load() : s.requested.load() * R216_PHASE_COUNT;
  std::fprintf(stderr, "[r216-calibration] device_advance_units=%llu host_advance_ns=%llu device_host_ratio=%.12f tick_size_ns=%.9f\n", device_advance, host_advance, device_host_ratio, tick_size_ns);
  std::fprintf(stderr, "[r216-final] requested_launch_count=%llu requested_record_count=%llu delivered_record_count=%llu overflow_count=%llu capacity=%zu dead_clock=%d zero_duration_records=%llu all_start_identical=%d all_end_identical=%d attention_records=%llu noop_records=%llu floor_duration_units=%llu device_unit=COUNTER_UNITS\n", s.requested.load(), requested_records, delivered, counters.overflow, s.capacity, dead_clock ? 1 : 0, zero_duration, all_start_identical ? 1 : 0, all_end_identical ? 1 : 0, attention_records, noop_records, floor_duration_units);
  for (size_t i = 0; i < records.size(); ++i) {
    const auto& r = records[i];
    std::fprintf(stderr, "[r216-record] slot=%zu launch_seq=%llu class_id=%llu phase_id=%llu host_launch_ns=%llu grid_x=%llu grid_y=%llu grid_z=%llu total_blocks=%llu start_units=%llu end_units=%llu duration_units=%llu tick_start_units=%llu tick_end_units=%llu tick_duration_units=%llu\n", i, r.launch_seq, r.class_id, r.phase_id, r.host_launch_ns, r.grid_x, r.grid_y, r.grid_z, r.total_blocks, r.start_units, r.end_units, r.end_units - r.start_units, r.tick_start_units, r.tick_end_units, r.tick_end_units - r.tick_start_units);
  }
}

inline void r216_prepare_params(FAWmmaParams& p) {
  if (std::getenv("R216_INSTRUMENT") == nullptr) return;
  R216HostState& s = r216_host_state();
  r216_ensure_init(s);
  const unsigned long long sequence = s.requested.fetch_add(1) + 1;
  if (!s.ready) return;
  p.r216.records = s.device_records;
  p.r216.counters = s.device_counters;
  p.r216.arrivals = s.device_arrivals;
  p.r216.completions = s.device_completions;
  p.r216.capacity = s.capacity;
  p.r216.host_launch_ns = r216_host_ns();
  p.r216.launch_seq = sequence;
  p.r216.class_id = 1;
}

inline void r216_noop_floor_impl() {
  R216HostState& s = r216_host_state();
  s.floor_mode = true;
  r216_ensure_init(s);
  const unsigned long long sequence = s.requested.fetch_add(1) + 1;
  if (!s.ready) return;
  R216RecordParams p{};
  p.records = s.device_records;
  p.counters = s.device_counters;
  p.arrivals = s.device_arrivals;
  p.completions = s.device_completions;
  p.capacity = s.capacity;
  p.host_launch_ns = r216_host_ns();
  p.launch_seq = sequence;
  p.class_id = 255;
  p.grid_x = p.grid_y = p.grid_z = p.total_blocks = 1;
  void* args[] = {&p};
  hipError_t launch_status = hipLaunchKernel((const void*)kernel_r216_noop, dim3(1), dim3(1), args, 0, hipStreamDefault);
  if (launch_status != hipSuccess) std::fprintf(stderr, "[r216-floor-error] launch_error=%d %s\n", static_cast<int>(launch_status), hipGetErrorString(launch_status));
  hipError_t sync_status = hipDeviceSynchronize();
  if (sync_status != hipSuccess) std::fprintf(stderr, "[r216-floor-error] sync_error=%d %s\n", static_cast<int>(sync_status), hipGetErrorString(sync_status));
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
        float* scratch,
        const FAWmmaParams params) {
#if ROCM_FA_WMMA
  constexpr int WT = 16; // WMMA tile size
  // Stage Q/K/V one DW-wide head-dim slice at a time so the LDS footprint is
  // capped at the D=128 layout for any head dim (D=256 needs two slices). This
  // keeps the kernel within RDNA's 64 KB LDS budget while still using WMMA.
  constexpr int DW = (D < 128) ? D : 128;
  constexpr int N_DCHUNKS = (D + DW - 1) / DW;
  constexpr int Q_PAD = DW;
  constexpr int KV_PAD = DW;
  constexpr int S_PAD = BLOCK_N;
  constexpr int P_PAD = BLOCK_N;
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
  const bool r216_phase_record = params.r216.records != nullptr;
  uint64_t pstart = 0;
  auto pbegin = [&](int ph) {
    if (prof_write) pstart = clock64();
    if (r216_phase_record) r216_device_begin(params.r216, ph);
  };
  auto pend = [&](int ph, bool final) {
    if (prof_write) const_cast<float*>(params.dbg)[128 + ph] += (float)(clock64() - pstart);
    if (r216_phase_record) r216_device_end(params.r216, ph, final);
  };

  const int bid_b = blockIdx.z;
  const int bid_h = blockIdx.x;
  const int bid_kv_h = bid_h / params.gqa_factor;
  const int q_start = blockIdx.y * BLOCK_M;
  const int tid = threadIdx.x;
  const int wave = tid / WAVE;
  const int lane = tid % WAVE;

  if (q_start >= params.qL) {
    if (r216_phase_record) {
      for (int ph = 0; ph < R216_PHASE_COUNT; ++ph) {
        pbegin(ph);
        pend(ph, true);
      }
    }
    return;
  }

  // ---- Shared memory layout ----
  // Q and K/P use unpadded LDS tiles. Scores and V use the temporary global
  // scratch buffer. The online-softmax state stays in per-lane registers.
  extern __shared__ char smem[];
  T* Q_sh = reinterpret_cast<T*>(smem);
  T* KV_sh = Q_sh + BLOCK_M * Q_PAD;
  constexpr int V_FLOATS = (BLOCK_N * DW * (int)sizeof(T) + (int)sizeof(float) - 1) / (int)sizeof(float);
  constexpr int STAGING_FLOATS = (BLOCK_M * BLOCK_N > V_FLOATS) ? BLOCK_M * BLOCK_N : V_FLOATS;
  const size_t block_linear =
      (static_cast<size_t>(blockIdx.z) * gridDim.x * gridDim.y) +
      static_cast<size_t>(blockIdx.y) * gridDim.x + blockIdx.x;
  float* S_global = scratch + block_linear * STAGING_FLOATS;
  T* V_global = reinterpret_cast<T*>(S_global);

  // Fragment types
  using frag_a     = rocwmma::fragment<rocwmma::matrix_a,   WT, WT, WT, T, rocwmma::row_major>;
  using frag_b_col = rocwmma::fragment<rocwmma::matrix_b,   WT, WT, WT, T, rocwmma::col_major>;
  using frag_b_row = rocwmma::fragment<rocwmma::matrix_b,   WT, WT, WT, T, rocwmma::row_major>;
  using frag_acc   = rocwmma::fragment<rocwmma::accumulator, WT, WT, WT, float>;

  // Output accumulators: each wave owns D_TILES [16x16] f32 tiles
  frag_acc o_acc[D_TILES];
  for (int d = 0; d < D_TILES; d++)
    rocwmma::fill_fragment(o_acc[d], 0.0f);

  // Each lane owns the state for its row within its wave. The owner is
  // lane r_local for row r_local; other lanes receive it by shuffle.
  float m_reg = -1e30f;
  float l_reg = 0.0f;
  float scale_reg = 0.0f;

  const T* Q_base = Q + bid_b * params.Q_strides[0]
                      + bid_h * params.Q_strides[1]
                      + q_start * params.Q_strides[2];
  const int q_valid = min(BLOCK_M, params.qL - q_start);

  // ---- Hoisted Q staging (the ATTN lever: Q is constant across K blocks;
  //      the per-K-block Q stage was a redundant global->LDS pass) ----
  for (int dc = 0; dc < N_DCHUNKS; dc++) {
    const int d0 = dc * DW;
    const int dwid = min(DW, D - d0);
    load_tile<T, Q_PAD>(
        Q_sh, Q_base + d0, params.Q_strides[2], BLOCK_M, dwid, q_valid, tid,
        NTHREADS);
  }
  // Class fix (the RCA 12-17 site audit): the Q_sh scalar write is read by the
  // S-GEMM load_matrix_sync (a WMMA-unit read); the workgroup sync carries the
  // scalar-to-matrix-unit flush (the same requirement the rescale readout fix
  // applied at its site).
  rocwmma::synchronize_workgroup();

  if (params.kL == 0 && r216_phase_record) {
    for (int ph = 0; ph < 8; ++ph) {
      pbegin(ph);
      pend(ph, true);
    }
  }

  // ---- K/V block loop ----
  for (int k_start = 0; k_start < params.kL; k_start += BLOCK_N) {
    // Causal skip: if entire K block is after all queries' causal limits
    if constexpr (do_causal) {
      int last_q = q_start + min(BLOCK_M, params.qL - q_start) - 1;
      int max_k_allowed = (params.kL - params.qL) + last_q;
      if (k_start > max_k_allowed) {
        if (r216_phase_record) {
          for (int ph = 0; ph < 8; ++ph) {
            pbegin(ph);
            pend(ph, true);
          }
        }
        break;
      }
    }

    const bool last_k = (k_start + BLOCK_N >= params.kL);
    pbegin(0);
    int k_valid = min(BLOCK_N, params.kL - k_start);

    const T* K_base = K + bid_b * params.K_strides[0]
                        + bid_kv_h * params.K_strides[1]
                        + k_start * params.K_strides[2];
    pend(0, last_k);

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
              q_frag, Q_sh + wave * WT * Q_PAD + d * WT, Q_PAD);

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
      pend(1, last_k);
      pbegin(2);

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
    // The old "if (tid < BLOCK_M)" softmax had wave0 lanes 16..31 read rows
    // 16..31 written by wave1 — a cross-wave LDS read of WMMA stores. That is
    // why L<=16 (single wave of real query rows) passed while L>=32 diverged.
    __threadfence();
    rocwmma::synchronize_workgroup();
    pend(2, last_k);
    pbegin(3);
    // Cooperative wave-32 online softmax. Lane r_local owns row r_local's
    // m/l/scale state in registers; all lanes participate in the reductions.
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr int VALS_PER_LANE = BLOCK_N / 32; // 2 for BLOCK_N=64
    #pragma unroll 1
    for (int r_local = 0; r_local < WT; ++r_local) {
      int row = wave * WT + r_local;
      int q_idx = q_start + row;
      bool valid = q_idx < params.qL;
      float local_max = -1e30f;
      #pragma unroll
      for (int k = 0; k < VALS_PER_LANE; ++k) {
        int j = lane + k * 32;
        bool use = valid && (k_start + j) < params.kL;
        if constexpr (do_causal)
          use = use && ((k_start + j) <= (params.kL - params.qL + q_idx));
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
        bool use = valid && (k_start + j) < params.kL;
        if constexpr (do_causal)
          use = use && ((k_start + j) <= (params.kL - params.qL + q_idx));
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
        scale_reg = scale_old;
      }
    }
    __threadfence();
    rocwmma::synchronize_workgroup();
    pend(3, last_k);
    pbegin(4);
    // A scale of one is a bit-exact no-op, so the rescale can stay unconditional
    // without a workgroup flag in shared or global memory.
    const bool do_rescale = true;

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
            float s = scale_reg;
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
      pend(4, last_k);
      pbegin(5);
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
          KV_sh[r * P_PAD + c] = static_cast<T>(S_global[r * S_PAD + c]);
        }
      }
    }
    // Class fix (the RCA 12-17 site audit): the P_sh scalar write is read by
    // the p_frag load_matrix_sync (a WMMA-unit read); the workgroup sync
    // carries the scalar-to-matrix-unit flush.
    __threadfence();
    rocwmma::synchronize_workgroup();
    pend(5, last_k);
    pbegin(6);

    // ---- O += P @ V via WMMA, output head dim tiled in DW slices ----
    // P (bf16) stays resident in KV_sh; V is streamed one DW-wide slice into
    // S_sh (the f32 scores are no longer needed) and consumed immediately, so
    // a full D=256 V tile never has to coexist with P in LDS.
    {
      T* P_sh = KV_sh;
      T* V_sh = V_global;
      const T* V_base = V + bid_b * params.V_strides[0]
                          + bid_kv_h * params.V_strides[1]
                          + k_start * params.V_strides[2];

      for (int dc = 0; dc < N_DCHUNKS; dc++) {
        const int d0 = dc * DW;
        const int dwid = min(DW, D - d0);
        load_tile<T, KV_PAD>(
            V_sh, V_base + d0, params.V_strides[2], BLOCK_N, dwid, k_valid, tid,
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
    pend(6, last_k);
    pbegin(7);
    __syncthreads();
    pend(7, last_k);
  } // end K/V loop

  if (r216_phase_record) {
    pbegin(8);
    __syncthreads();
    pend(8, true);
  }

  // ---- Finalize: normalize O and write to global ----
  pbegin(9);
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
        float m = m_reg;
        float l = l_reg;
        float lse = (l > 0.0f) ? (m + logf(l)) : -1e30f;
        LSE[bid_b * params.LSE_strides[0] + bid_h * params.LSE_strides[1] +
            q_idx * params.LSE_strides[2]] = lse;
      }
    }
  }
  pend(9, true);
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
  const int DW = (D < 128) ? D : 128;
  // Q and K/P are unpadded. Scores, V, and all online-softmax state are outside
  // LDS, so the D=128 workgroup requests exactly 32,768 B.
  return (BM + BN) * DW * (int)sizeof(uint16_t);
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

  // Q and K/P use unpadded LDS tiles. The global scratch holds S and V only.
  int smem = sdpa_flash_wmma_smem(D);
  const int DW = D < 128 ? D : 128;
  const size_t score_floats = (size_t)BM * BN;
  const size_t v_floats = ((size_t)BN * DW * sizeof(uint16_t) + sizeof(float) - 1) / sizeof(float);
  const size_t staging_floats = score_floats > v_floats ? score_floats : v_floats;
  const size_t workgroups = (size_t)grid.x * grid.y * grid.z;
  const size_t scratch_floats = workgroups * staging_floats;
  array scratch({(int)scratch_floats}, float32, nullptr, {});
  scratch.set_data(rocm::malloc_async(scratch.nbytes(), enc));
  enc.add_temporary(scratch);
  static bool layout_printed = false;
  if (!layout_printed) {
    std::fprintf(stderr, "[wmma-layout] dynamic_smem=%d local_shared_bytes=%d per_workgroup_scratch_bytes=%zu global_scratch_bytes=%zu state_lds_bytes=0\n", smem, smem, staging_floats * sizeof(float), scratch.nbytes());
    layout_printed = true;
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

  r216_prepare_params(p);
  p.r216.grid_x = grid.x;
  p.r216.grid_y = grid.y;
  p.r216.grid_z = grid.z;
  p.r216.total_blocks = static_cast<unsigned int>(workgroups);

  auto launch = [&](auto type_tag, auto causal_tag, auto dim_tag) {
    using DT = decltype(type_tag);
    constexpr bool C = decltype(causal_tag)::value;
    constexpr int DD = decltype(dim_tag)::value;
    enc.add_kernel_node_ex(
        &rocm::kernel_sdpa_flash_wmma<DT, C, DD, BM, BN>,
        grid, block, static_cast<uint32_t>(smem),
        gpu_ptr<const DT>(q), gpu_ptr<const DT>(k),
        gpu_ptr<const DT>(v), gpu_ptr<DT>(o), lse_ptr, gpu_ptr<float>(scratch), p);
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

extern "C" __attribute__((visibility("default"))) void r216_noop_floor() {
#if !defined(__HIP_DEVICE_COMPILE__)
  mlx::core::rocm::r216_noop_floor_impl();
#endif
}
