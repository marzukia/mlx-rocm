// Copyright © 2025 Apple Inc.
//
// ROCm memory management — structured to match mlx/backend/cuda/allocator.cpp.
// hip* replaces cuda*; discrete-GPU host access uses host_shadow instead of
// CUDA's move_to_unified_memory. No custom grow/shrink HBM pool, no multi-tier
// slab freelist — only BufferCache + hipMallocAsync + 8-byte SmallSizePool.

#include "mlx/backend/rocm/allocator.h"
#include "mlx/backend/rocm/device.h"
#include "mlx/backend/rocm/utils.h"
#include "mlx/backend/rocm/w1probe.h"
#include "mlx/device.h"
#include "mlx/memory.h"
#include "mlx/utils.h"

#include <hip/hip_runtime.h>
#include "mlx/backend/rocm/g1_hiplog.h"
#include <unistd.h>

#include <atomic>
#include <cassert>
#include <map>
#include <mutex>
#include <vector>

// B97-HBMFIX diagnostics: live-buffer size histogram (debug only).
static std::map<size_t, long> g_live_hist;
static std::mutex g_live_mu;

// STATIC LAYOUT (B-substrate in-pass reclaim): env gate.
static bool g_sl_on = [] {
  const char* e = getenv("MLX_ROCM_STATIC_LAYOUT");
  return e != nullptr && e[0] == '1';
}();

static inline void dbg_live_add(size_t size, long delta) {
  if (!getenv("MLX_WORKER_DEBUG"))
    return;
  std::lock_guard<std::mutex> g(g_live_mu);
  auto& v = g_live_hist[size];
  v += delta;
  if (v <= 0)
    g_live_hist.erase(size);
}
static inline void dbg_live_dump(const char* tag) {
  if (!getenv("MLX_WORKER_DEBUG"))
    return;
  std::lock_guard<std::mutex> g(g_live_mu);
  long total = 0;
  std::vector<std::pair<size_t, long>> e;
  for (auto& [sz, b] : g_live_hist) {
    if (b >= 16 * 1024 * 1024)
      e.push_back({sz, b});
    total += b;
  }
  std::sort(e.begin(), e.end(),
            [](auto& a, auto& b) { return a.second > b.second; });
  fprintf(stderr, "[worker] LIVE-DUMP %s total=%ld big=%ld\n", tag, total,
          e.empty() ? 0 : e[0].second);
  for (auto& [sz, b] : e)
    fprintf(stderr, "  size=%zu bytes=%ld count=%ld\n", sz, b,
            sz ? b / (long)sz : 0);
}
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <algorithm>

// Plan-D (2026-11-18, 3.7K lane): bounded staging/arena retention budget.
// MLX_ROCM_STAGING_RETAIN_CAP = byte budget (plain bytes or a k/m/g
// suffix; 0 = unlimited; unset = disabled = legacy unbounded retention)
// on the retained (freed-but-held) device memory: the buffer-cache
// freelist + graph-deferred frees + the decode-arena capacity. When the
// retained bytes exceed the budget the excess is released to the pool
// (release_cached_buffers -> hipFree/hipFreeAsync), bounding the steady
// post-clear_cache retention floor (P1B24: 0.94GB-class runtime
// retention; the b97-hbmfix reclaim/fallback/arena surface is the cap
// surface).
static size_t retain_cap_bytes() {
  static const size_t cap = [] {
    const char* e = std::getenv("MLX_ROCM_STAGING_RETAIN_CAP");
    if (!e) {
      return static_cast<size_t>(0);
    }
    char* end = nullptr;
    unsigned long long v = std::strtoull(e, &end, 10);
    if (end && *end != '\0') {
      size_t mult = 1;
      switch (*end) {
        case 'k':
        case 'K':
          mult = 1024;
          break;
        case 'm':
        case 'M':
          mult = 1024 * 1024;
          break;
        case 'g':
        case 'G':
          mult = 1024ULL * 1024 * 1024;
          break;
        default:
          return static_cast<size_t>(0);
      }
      return static_cast<size_t>(v) * mult;
    }
    return static_cast<size_t>(v);
  }();
  return cap;
}
static volatile char PLAN_D_RETAINCAP_CANARY[] = "PLAND-RETAINCAP-20261118";
extern "C" const volatile char* mlx_rocm_plan_d_retaincap_canary() {
  return PLAN_D_RETAINCAP_CANARY;
}
#include <sstream>
#include <string>
#include <vector>

namespace mlx::core {

namespace rocm {

// G1 first-error tracking (defined in device.cpp).
extern void g1_check_hip(const char* call, hipError_t err, const char* phase = nullptr);
extern void g1_check_status(
    const char* call, int code, const char* msg, const char* phase = nullptr);
extern std::atomic<bool> g_decode_capturing;

constexpr int page_size = 16384;

// Any allocations smaller than this will try to use the small pool (CUDA).
constexpr int small_block_size = 8;

// The small pool size in bytes. Multiple of page_size and small_block_size.
constexpr int small_pool_size = 4 * page_size;

// ---------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------

static bool rocm_available() {
  static int available = -1;
  if (available < 0) {
    int device_count = 0;
    hipError_t err = hipGetDeviceCount(&device_count);
    available = (err == hipSuccess && device_count > 0) ? 1 : 0;
  }
  return available == 1;
}

static bool managed_memory_supported() {
  static int supported = -1;
  if (supported < 0) {
    if (!rocm_available()) {
      supported = 0;
    } else {
      void* test_ptr = nullptr;
      hipError_t err = hipMallocManaged(&test_ptr, 64);
      if (err == hipSuccess) {
        (void)hipFree(test_ptr);
        supported = 1;
      } else {
        supported = 0;
      }
    }
  }
  return supported == 1;
}

static bool device_is_integrated(int dev) {
  static int cache[16] = {
      -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
  if (dev < 0 || dev >= 16)
    return false;
  if (cache[dev] < 0) {
    hipDeviceProp_t p;
    cache[dev] =
        (hipGetDeviceProperties(&p, dev) == hipSuccess && p.integrated == 1)
        ? 1
        : 0;
  }
  return cache[dev] == 1;
}

// Fine-grained = host-coherent device mem (APU). On discrete (MI300X) default
// OFF — coarse hipMalloc VRAM. Override with MLX_ROCM_FINEGRAINED=1/0.
static bool use_finegrained() {
  if (const char* e = std::getenv("MLX_ROCM_FINEGRAINED"))
    return std::atoi(e) != 0;
  int dev = 0;
  if (hipGetDevice(&dev) == hipSuccess && !device_is_integrated(dev))
    return false;
  return true;
}

// Stream-ordered hipMallocAsync. Default OFF on ROCm: the host BufferCache is
// the CUDA-style recycle path; hipMemPool + hipFreeAsync has caused gfx page
// faults / IMA 700 on MI300X when buffers are retagged across streams.
// Set MLX_ROCM_USE_ASYNC_POOL=1 to enable (CUDA-like device pools).
// MLX_ROCM_NO_ASYNC_POOL=1 forces off (legacy name).
static bool use_async_pool() {
  static const bool forced_off =
      std::getenv("MLX_ROCM_NO_ASYNC_POOL") != nullptr;
  static const bool forced_on =
      std::getenv("MLX_ROCM_USE_ASYNC_POOL") != nullptr ||
      std::getenv("MLX_ROCM_FORCE_ASYNC_POOL") != nullptr;
  if (forced_off)
    return false;
  if (forced_on)
    return true;
  return false; // safe default on ROCm
}

static void ensure_mlx_device_current() {
  mlx::core::Device dd = mlx::core::default_device();
  if (dd.type == mlx::core::Device::gpu) {
    int cur = -1;
    if (hipGetDevice(&cur) == hipSuccess && cur != dd.index)
      (void)hipSetDevice(dd.index);
  }
}

// CUDA unified_malloc: managed if supported else host pinned.
// ROCm discrete training: prefer real VRAM (hipMalloc) so we never spill GTT.
// APU: fine-grained coherent. Managed only as explicit fallback.
//
// Workaround: on discrete RDNA GPUs without XNACK (gfx10/11/12, incl. gfx1200),
// hipMalloc returns CPU-inaccessible VRAM. MLX's array::init / array::data<T>()
// do direct CPU access, which segfaults. Use hipMallocManaged (which falls back
// to hipMallocHost on non-XNACK systems) so CPU access works. GPU access is
// PCIe-bound but correct. Override with MLX_ROCM_USE_VRAM=1 to force raw VRAM.
inline void* unified_malloc(size_t size, bool& is_managed) {
  void* data = nullptr;
  hipError_t err;
  ensure_mlx_device_current();

  static const bool force_vram =
      std::getenv("MLX_ROCM_USE_VRAM") != nullptr;
  static const bool use_managed =
      std::getenv("MLX_ROCM_FINEGRAINED") != nullptr;

  if (force_vram) {
    err = hipMalloc(&data, size);
    g1_check_hip("hipMalloc (unified, force_vram)", err);
    if (err == hipSuccess) {
      is_managed = true;
      return data;
    }
  } else if (use_finegrained() && !use_managed) {
    err = hipExtMallocWithFlags(&data, size, hipDeviceMallocFinegrained);
    g1_check_hip("hipExtMallocWithFlags (unified, finegrained)", err);
    if (err == hipSuccess) {
      is_managed = true;
      return data;
    }
  } else {
    err = hipMalloc(&data, size);
    g1_check_hip("hipMalloc (unified)", err);
    if (err == hipSuccess) {
      is_managed = true;
      return data;
    }
  }

  // Discrete: do not fall back to managed/GTT unless opted in (CUDA managed
  // on discrete is different; on ROCm it spills system RAM → thrash).
  {
    int dev = 0;
    (void)hipGetDevice(&dev);
    const bool allow =
        std::getenv("MLX_ROCM_ALLOW_MANAGED_FALLBACK") != nullptr;
    const bool forbid =
        std::getenv("MLX_ROCM_NO_MANAGED_FALLBACK") != nullptr ||
        (!allow && !device_is_integrated(dev));
    if (forbid) {
      std::ostringstream oss;
      oss << "hipMalloc failed (device VRAM exhausted); managed/GTT fallback "
             "disabled: "
          << hipGetErrorString(err) << " size=" << size << ".";
      throw std::runtime_error(oss.str());
    }
  }

  if (managed_memory_supported()) {
    err = hipMallocManaged(&data, size);
    g1_check_hip("hipMallocManaged (unified fallback)", err);
    is_managed = true;
  } else {
    err = hipHostMalloc(&data, size, hipHostMallocDefault);
    g1_check_hip("hipHostMalloc (unified fallback)", err);
    is_managed = false;
  }
  if (err != hipSuccess) {
    std::ostringstream oss;
    oss << "hipMalloc (unified) failed: " << hipGetErrorString(err) << ".";
    throw std::runtime_error(oss.str());
  }
  return data;
}

inline void unified_free(void* data, bool is_managed) {
  if (is_managed) {
    (void)hipFree(data);
  } else {
    (void)hipHostFree(data);
  }
}

// ---------------------------------------------------------------------------
// SmallSizePool — CUDA-identical structure
// ---------------------------------------------------------------------------

SmallSizePool::SmallSizePool() {
  if (!rocm_available()) {
    return;
  }
  auto num_blocks = small_pool_size / small_block_size;
  buffer_ = new Block[num_blocks];
  next_free_ = buffer_;

  // Scalars (≤8 B) are written directly by the CPU via array::init / data<T>()
  // — no raw_ptr()/host_shadow staging. On a non-XNACK discrete GPU hipMalloc
  // returns CPU-inaccessible VRAM, so those writes would segfault. Use pinned
  // host RAM (hipHostMalloc) instead: CPU can write it directly, and the GPU
  // accesses it via zero-copy over PCIe (fine for 8-byte scalars).
  ensure_mlx_device_current();
  hipError_t err =
      hipHostMalloc(&data_, small_pool_size, hipHostMallocDefault);
  if (err != hipSuccess || data_ == nullptr) {
    // Fallback to the normal path if pinned alloc fails.
    data_ = unified_malloc(small_pool_size, data_managed_);
  } else {
    data_managed_ = false; // host-pinned, not managed/VRAM
  }

  auto curr = next_free_;
  for (size_t i = 1; i < static_cast<size_t>(num_blocks); ++i) {
    curr->next = buffer_ + i;
    curr = curr->next;
  }
  curr->next = nullptr;
}

SmallSizePool::~SmallSizePool() {
  if (data_) {
    unified_free(data_, data_managed_);
  }
  delete[] buffer_;
}

RocmBuffer* SmallSizePool::malloc() {
  if (next_free_ == nullptr) {
    return nullptr;
  }
  Block* b = next_free_;
  uint64_t i = static_cast<uint64_t>(next_free_ - buffer_);
  next_free_ = next_free_->next;
  b->buf.data = static_cast<char*>(data_) + i * small_block_size;
  b->buf.size = small_block_size;
  b->buf.device = -1;
  b->buf.is_managed = data_managed_;
  b->buf.host_backed = !data_managed_;
  b->buf.host_shadow = nullptr;
  b->buf.host_dirty = false;
  b->buf.alloc_stream = nullptr;
  // STATIC LAYOUT: a recycled block owes no stale trace index.
  b->buf.sl_idx = -1;
  return &b->buf;
}

void SmallSizePool::free(RocmBuffer* buf) {
  auto* b = reinterpret_cast<Block*>(buf);
  b->next = next_free_;
  next_free_ = b;
}

bool SmallSizePool::in_pool(RocmBuffer* buf) {
  if (!buffer_) {
    return false;
  }
  constexpr int num_blocks = (small_pool_size / small_block_size);
  auto* b = reinterpret_cast<Block*>(buf);
  int64_t block_num = b - buffer_;
  return block_num >= 0 && block_num < num_blocks;
}

// ---------------------------------------------------------------------------
// RocmAllocator — CUDA control flow
// ---------------------------------------------------------------------------

static void free_rocm_buffer_cb(RocmBuffer* buf);

RocmAllocator::RocmAllocator()
    : buffer_cache_(
          page_size,
          [](RocmBuffer* buf) { return buf->size; },
          [](RocmBuffer* buf) { free_rocm_buffer_cb(buf); },
          // Exact-size freelist only (min util 1.0). Fixed-shape train reuses
          // the same rounded sizes every step → 100% fill of recycled blocks.
          // Oversized 2× reuse left half the allocation idle and fragmented
          // HBM; those slabs are never handed out and get reclaimed via
          // hipFree/hipFreeAsync when we need room.
          /*min_utilization=*/1.0f),
      memory_limit_(0),
      free_limit_(0),
      max_pool_size_(0),
      active_memory_(0),
      peak_memory_(0) {
  if (!rocm_available()) {
    return;
  }

  size_t free = 0;
  hipError_t err = hipMemGetInfo(&free, &total_memory_);
  if (err != hipSuccess) {
    return;
  }

  // CUDA: memory_limit_ = total * 0.95; max_pool_size_ = memory_limit_.
  int dev = 0;
  (void)hipGetDevice(&dev);
  if (device_is_integrated(dev)) {
    // APU unified pool draws from system RAM; hipMemGetInfo is a tiny carveout.
    size_t sys_ram = static_cast<size_t>(sysconf(_SC_PHYS_PAGES)) *
        static_cast<size_t>(sysconf(_SC_PAGE_SIZE));
    memory_limit_ = std::max(
        static_cast<size_t>(total_memory_ * 0.8),
        static_cast<size_t>(sys_ram * 0.8));
  } else {
    memory_limit_ = static_cast<size_t>(total_memory_ * 0.95);
  }
  free_limit_ =
      total_memory_ > memory_limit_ ? total_memory_ - memory_limit_ : 0;
  max_pool_size_ = memory_limit_;

  // CUDA: per-device default mem pool + free stream when pools supported.
  if (use_async_pool()) {
    int n = 0;
    (void)hipGetDeviceCount(&n);
    mem_pools_.resize(n, nullptr);
    free_streams_.resize(n, nullptr);
    int saved = 0;
    (void)hipGetDevice(&saved);
    for (int i = 0; i < n; ++i) {
      int supported = 0;
      (void)hipDeviceGetAttribute(
          &supported, hipDeviceAttributeMemoryPoolsSupported, i);
      if (!supported) {
        continue;
      }
      // gfx1201: ROCm async pool stream-order bugs (see history). Leave null
      // so malloc_async falls back to unified (device=-1). Override:
      // MLX_ROCM_FORCE_ASYNC_POOL=1.
      {
        hipDeviceProp_t props{};
        if (hipGetDeviceProperties(&props, i) == hipSuccess &&
            std::string(props.gcnArchName).find("gfx1201") !=
                std::string::npos &&
            !std::getenv("MLX_ROCM_FORCE_ASYNC_POOL")) {
          continue;
        }
      }
      (void)hipSetDevice(i);
      hipMemPool_t pool = nullptr;
      if (hipDeviceGetDefaultMemPool(&pool, i) == hipSuccess) {
        mem_pools_[i] = pool;
        // CUDA does not set ReleaseThreshold. On ROCm the default can pin
        // nearly all HBM after fat steps → GTT spill. Release aggressively (0).
        uint64_t threshold = 0;
        (void)hipMemPoolSetAttribute(
            pool, hipMemPoolAttrReleaseThreshold, &threshold);
        hipStream_t s = nullptr;
        if (hipStreamCreateWithFlags(&s, hipStreamNonBlocking) == hipSuccess) {
          free_streams_[i] = s;
        }
      }
    }
    (void)hipSetDevice(saved);
  }
  // scalar_pool_ constructs itself (CUDA: member default-init).
}

// CUDA free_async
void RocmAllocator::free_async(RocmBuffer& buf, void* stream_v) {
  if (buf.host_shadow) {
    (void)hipHostFree(buf.host_shadow);
    buf.host_shadow = nullptr;
  }
  if (!buf.data) {
    return;
  }
  if (buf.sync_alloc) {
    // B97-HBMFIX: synchronous hipMalloc buffer (not pool memory):
    // immediate hipFree is the only valid free.
    if (getenv("MLX_WORKER_DEBUG")) {
      fprintf(stderr, "[worker] FREE-SYNCALLOC ptr=%p size=%zu\n",
              buf.data, buf.size);
    }
    hipError_t fs = hipFree(buf.data);
    g1_check_hip("hipFree (sync_alloc)", fs, "worker");
    buf.data = nullptr;
    return;
  }
  if (buf.device == -1) {
    unified_free(buf.data, buf.is_managed);
  } else if (
      buf.device >= 0 && buf.device < static_cast<int>(mem_pools_.size()) &&
      mem_pools_[buf.device]) {
    hipStream_t stream = static_cast<hipStream_t>(stream_v);
    if (!stream) {
      stream = static_cast<hipStream_t>(buf.alloc_stream);
    }
    if (!stream && buf.device < static_cast<int>(free_streams_.size())) {
      stream = static_cast<hipStream_t>(free_streams_[buf.device]);
    }
    if (stream) {
      // G1f: a cross-thread stream-ordered free on the capture stream
      // invalidates the capture. Log every free that happens while
      // g_decode_capturing is true, with the stream, to name the actor.
      if (g_decode_capturing.load(std::memory_order_relaxed) &&
          getenv("MLX_WORKER_DEBUG")) {
        fprintf(stderr,
                "[worker] free_async DURING CAPTURE: stream=%p "
                "alloc_stream=%p size=%zu\n",
                static_cast<void*>(stream),
                static_cast<void*>(buf.alloc_stream), buf.size);
      }
      if (getenv("MLX_WORKER_DEBUG")) {
        fprintf(stderr, "[worker] FREEASYNC ptr=%p size=%zu stream=%p\n",
                buf.data, buf.size, (void*)stream);
      }
      hipError_t fa = hipFreeAsync(buf.data, stream);
      g1_check_hip("hipFreeAsync (free_async, worker thread)", fa, "worker");
    } else {
      if (getenv("MLX_WORKER_DEBUG")) {
        fprintf(stderr, "[worker] FREE-IMMEDIATE ptr=%p size=%zu\n",
                buf.data, buf.size);
      }
      hipError_t ff = hipFree(buf.data);
      w1probe::note_free(buf.data, buf.size);
      g1_check_hip("hipFree (free_async, worker thread)", ff, "worker");
    }
  } else {
    if (getenv("MLX_WORKER_DEBUG")) {
      fprintf(stderr, "[worker] FREE-IMMEDIATE ptr=%p size=%zu\n",
                buf.data, buf.size);
    }
    hipError_t ff = hipFree(buf.data);
    g1_check_hip("hipFree (free_async, worker thread)", ff, "worker");
  }
  buf.data = nullptr;
}

// CUDA free_cuda_buffer (must be called with mutex_ for scalar pool)
void RocmAllocator::free_rocm_buffer(RocmBuffer* buf) {
  if (!buf) {
    return;
  }
  if (scalar_pool_.in_pool(buf)) {
    scalar_pool_.free(buf);
  } else {
    free_async(*buf);
    delete buf;
  }
}

static void free_rocm_buffer_cb(RocmBuffer* buf) {
  allocator().free_rocm_buffer(buf);
}

// CUDA: Buffer malloc(size) { return malloc_async(size, -1, nullptr); }
Buffer RocmAllocator::malloc(size_t size) {
  if (!rocm_available()) {
    throw std::runtime_error(
        "Cannot allocate ROCm memory: no ROCm-capable device detected. "
        "Please use CPU backend instead.");
  }
  return malloc_impl(size, /*device=*/-1, /*stream=*/nullptr,
                     sl_trace_malloc(size));
}

// CUDA malloc_async — mirrored with hip names.
Buffer RocmAllocator::malloc_async(size_t size, int device, void* stream_v) {
  return malloc_impl(size, device, stream_v, sl_trace_malloc(size));
}

Buffer RocmAllocator::malloc_impl(size_t size, int device, void* stream_v,
                                  int64_t sl_idx) {
  if (decode_arena_.active && size > 0) {
    std::lock_guard lock(mutex_);
    // 843 R3b: a pass-gate rejection (untraced + not in-capture + not
    // layout) is not an overflow - skip arena_alloc + the fallback log
    // (it was thousands of lines per load, mislabeling the gate).
    const bool gated =
        decode_arena_.layout_mode != DecodeArena::LayoutMode::Layout &&
        sl_idx < 0 && !decode_arena_.capture_active;
    if (!gated) {
      if (RocmBuffer* b = arena_alloc(size, sl_idx)) {
        return Buffer{b};
      }
      fprintf(stderr, "[g1t] arena fallback (overflow) size=%zu\n", size);
    }
  }

  if (size == 0) {
    return Buffer{new RocmBuffer{
        nullptr,
        0,
        /*is_managed=*/true,
        /*device=*/-1,
        nullptr,
        false,
        nullptr}};
  }

  hipStream_t stream = static_cast<hipStream_t>(stream_v);

  // CUDA size rounding.
  if (size <= static_cast<size_t>(small_block_size)) {
    size = 8;
  } else if (size < static_cast<size_t>(page_size)) {
    size = static_cast<size_t>(next_power_of_2(static_cast<int>(size)));
  } else {
    size = page_size * ((size + page_size - 1) / page_size);
  }

  // CUDA: tiny or no stream → unified path (device = -1).
  if (size <= static_cast<size_t>(small_block_size) || stream == nullptr ||
      !use_async_pool()) {
    device = -1;
  }
  if (device >= 0 &&
      (device >= static_cast<int>(mem_pools_.size()) || !mem_pools_[device])) {
    device = -1;
  }

  // Find available buffer from cache.
  std::unique_lock lock(mutex_);
  RocmBuffer* buf = buffer_cache_.reuse_from_cache(size);
  if (buf)
    w1probe::note_reuse(size, buf->data);
  if (!buf) {
    // Scalar pool first (CUDA).
    if (size <= static_cast<size_t>(small_block_size)) {
      buf = scalar_pool_.malloc();
    }
    lock.unlock();

    auto try_device_alloc = [&]() -> RocmBuffer* {
      void* data = nullptr;
      bool is_managed = true;
      if (device == -1) {
        try {
          data = unified_malloc(size, is_managed);
        } catch (...) {
          return nullptr;
        }
        // unified fallback to hipHostMalloc (is_managed == false) is
        // host-pinned: host_backed.
        return new RocmBuffer{
            data,
            size,
            is_managed,
            /*device=*/-1,
            nullptr,
            false,
            nullptr,
            !is_managed};
      }
      (void)hipSetDevice(device);
      hipError_t err = hipMallocAsync(&data, size, stream);
      g1_check_hip("hipMallocAsync (try_device_alloc)", err);
      if (err != hipSuccess || !data) {
        (void)hipGetLastError();
        return nullptr;
      }
      return new RocmBuffer{
          data,
          size,
          /*is_managed=*/false,
          device,
          nullptr,
          false,
          stream};
    };

    // Fixed-shape training reuses the same rounded sizes every step. Policy:
    //   1) exact BufferCache hit — no HIP (100% fill of recycled blocks)
    //   2) reclaim freelist if active+cache would exceed ~85% HBM (leave room
    //      so hipMalloc never runs the device to 0 MB free — that hangs KFD)
    //   3) hipMalloc / hipMallocAsync
    //   4) on failure, hipFreeAsync-capable reclaim more and retry
    // Soft memory_limit_ is NOT used for reclaim (caused free/alloc storms).
    if (!buf) {
      // Leave ≥15% HBM free so the driver/TTM never hits 0 MB free (OOR hang).
      const size_t hbm_cap = static_cast<size_t>(total_memory_ * 0.85);
      auto reclaim = [&](size_t need) {
        int64_t over = static_cast<int64_t>(get_active_memory()) +
            static_cast<int64_t>(get_cache_memory()) +
            static_cast<int64_t>(need) - static_cast<int64_t>(hbm_cap);
        // Plan-D: retention-cap pressure (in addition to the 85% HBM
        // cap); the excess is released to the pool by the existing
        // release_cached_buffers path below.
        const size_t rcap = retain_cap_bytes();
        if (rcap) {
          size_t retained = get_cache_memory() + graph_deferred_bytes() +
              (decode_arena_.active ? decode_arena_.capacity : 0);
          if (retained > rcap) {
            int64_t o2 =
                static_cast<int64_t>(retained) - static_cast<int64_t>(rcap);
            if (o2 > over) {
              over = o2;
            }
          }
        }
        // A3FIX-KFD-GATE (W42 face 5, 2026-12-03): the over>0 policy is
        // KFD-blind (r44a: over=-6.4 GB while hbm_free=1.09 GB at death,
        // 3.65 GB cache unreleased -> the GDN gate-prep launch OOM(2)).
        // Read the actual KFD free every alloc and release the cache to a
        // low-water mark (2 GB or 10% of total) when KFD is low, in addition
        // to the policy headroom gate.
        size_t _ff = 0, _tt = 0;
        (void)hipMemGetInfo(&_ff, &_tt);
        const size_t kfd_low_water = std::max<size_t>(2ull << 30, _tt / 10);
        if (getenv("MLX_WORKER_DEBUG")) {
          fprintf(stderr,
              "[worker] RECLAIM over=%ld cache=%zu active=%zu peak=%zu "
              "hbm_free=%zu hbm_total=%zu lowwater=%zu arena=%zu\n",
              (long)over, get_cache_memory(), get_active_memory(),
              peak_memory_, _ff, _tt, kfd_low_water,
              decode_arena_.capacity);
        }
        const int64_t kfd_over =
            (static_cast<int64_t>(kfd_low_water) > static_cast<int64_t>(_ff))
                ? static_cast<int64_t>(kfd_low_water) - static_cast<int64_t>(_ff)
                : 0;
        if ((over > 0 || kfd_over > 0) && get_cache_memory() > 0) {
          // free_ callback → free_rocm_buffer → hipFreeAsync when pool path.
          if (getenv("MLX_WORKER_DEBUG")) {
            fprintf(stderr,
                "[worker] RECLAIM fire over=%ld kfd_over=%ld cache=%zu\n",
                (long)over, (long)kfd_over, get_cache_memory());
          }
          buffer_cache_.release_cached_buffers(
              static_cast<size_t>(std::max<int64_t>(over, kfd_over)));
        }
      };


      lock.lock();
      reclaim(size);
      lock.unlock();

      buf = try_device_alloc();
      if (!buf) {
        lock.lock();
        size_t want = std::max(size * 2, size_t(1) << 30);
        if (get_cache_memory() > 0) {
          buffer_cache_.release_cached_buffers(
              std::min(want, get_cache_memory()));
        }
        if (size <= static_cast<size_t>(small_block_size)) {
          buf = scalar_pool_.malloc();
        }
        lock.unlock();
        if (!buf) {
          buf = try_device_alloc();
        }
        if (!buf) {
          // B97-HBMFIX: the HSA async pool (memory pool) can fail to extend
          // even with HBM physically free (BlockAllocator::alloc failed);
          // fall back to synchronous hipMalloc (regular driver path).
          void* sdata = nullptr;
          hipError_t se = hipMalloc(&sdata, size);
          if (getenv("MLX_WORKER_DEBUG")) {
            size_t _ff = 0, _tt = 0;
            (void)hipMemGetInfo(&_ff, &_tt);
            fprintf(stderr,
                "[worker] SYNCFALLBACK size=%zu se=%d (%s) "
                "hbm_free=%zu hbm_total=%zu active=%zu cache=%zu "
                "arena=%zu peak=%zu\n",
                size, (int)se, hipGetErrorString(se), _ff, _tt,
                get_active_memory(), get_cache_memory(),
                decode_arena_.capacity, peak_memory_);
          }
          (void)hipGetLastError();
          if (se == hipSuccess && sdata) {
            buf = new RocmBuffer{
                sdata,
                size,
                /*is_managed=*/false,
                device,
                nullptr,
                false,
                nullptr,
                false,
                true /*sync_alloc*/};
          }
        }
        if (!buf) {
          dbg_live_dump("THROW");
          throw std::runtime_error(
              "[malloc_async] Unable to allocate " + std::to_string(size) +
              " bytes (HBM full after cache reclaim).");
        }
      }
    }
    lock.lock();
  } else {
    // Cache hit. Never retag device=-1 as stream-pool (hipFreeAsync on
    // hipMalloc → page faults).
    if (buf->device >= 0 && device >= 0 && buf->device != device) {
      void* data = nullptr;
      bool is_managed = true;
      lock.unlock();
      data = unified_malloc(buf->size, is_managed);
      hipError_t mc = hipMemcpy(data, buf->data, buf->size, hipMemcpyDeviceToDevice);
      w1probe::api_log("hipMemcpy(retag_d2d)", data, buf->data, buf->size, (int)mc);
      g1_check_hip("hipMemcpy D2D (try_device_alloc retag)", mc);
      free_async(*buf);
      buf->data = data;
      buf->is_managed = is_managed;
      buf->device = -1;
      buf->alloc_stream = nullptr;
      lock.lock();
    } else if (buf->device >= 0 && stream && !buf->is_managed) {
      buf->alloc_stream = stream;
    }
  }

  active_memory_ += buf->size;
  dbg_live_add(buf->size, +1);
  peak_memory_ = std::max(active_memory_, peak_memory_);
  buf->sl_idx = sl_idx;
  // No eager max_pool_size_ trim here — that was the free/alloc storm.
  // clear_cache() / set_cache_limit() still shrink explicitly.
  return Buffer{buf};
}

// ---------------------------------------------------------------------------
// Graph deferred free (HIP graph capture — not in CUDA backend; required so
// graph-referenced buffers stay live until the generation retires).
// ---------------------------------------------------------------------------

static std::mutex g_deferred_mutex;
static std::vector<std::pair<uint64_t, Buffer>> g_deferred_frees;
static std::atomic<uint64_t> g_graph_gen{1};
static std::atomic<size_t> g_deferred_bytes{0};

size_t graph_deferred_bytes() {
  return g_deferred_bytes.load(std::memory_order_relaxed);
}

uint64_t graph_current_gen() {
  return g_graph_gen.load(std::memory_order_relaxed);
}
void graph_advance_gen() {
  g_graph_gen.fetch_add(1, std::memory_order_relaxed);
}

void free_graph_generation(uint64_t gen) {
  std::vector<Buffer> to_free;
  {
    std::lock_guard<std::mutex> lk(g_deferred_mutex);
    std::vector<std::pair<uint64_t, Buffer>> keep;
    keep.reserve(g_deferred_frees.size());
    for (auto& p : g_deferred_frees) {
      if (p.first <= gen) {
        to_free.push_back(p.second);
      } else {
        keep.push_back(p);
      }
    }
    g_deferred_frees.swap(keep);
  }
  static const bool poison = std::getenv("MLX_GRAPH_POISON_FREE") != nullptr;
  for (auto b : to_free) {
    auto* buf = static_cast<RocmBuffer*>(b.ptr());
    if (buf) {
      g_deferred_bytes.fetch_sub(buf->size, std::memory_order_relaxed);
    }
    if (poison) {
      if (buf && buf->data) {
        (void)hipMemset(buf->data, 0x7F, buf->size);
      }
      continue;
    }
    allocator().free(b, /*force=*/true);
  }
}

void flush_graph_deferred_frees() {
  free_graph_generation(~uint64_t(0));
}

void free_graph_generation_async(uint64_t gen) {
  std::vector<Buffer> to_free;
  {
    std::lock_guard<std::mutex> lk(g_deferred_mutex);
    std::vector<std::pair<uint64_t, Buffer>> keep;
    keep.reserve(g_deferred_frees.size());
    for (auto& p : g_deferred_frees) {
      auto* buf = static_cast<RocmBuffer*>(p.second.ptr());
      bool stream_ordered = buf && buf->device >= 0 && !buf->is_managed &&
          buf->alloc_stream != nullptr;
      if (p.first <= gen && stream_ordered) {
        g_deferred_bytes.fetch_sub(buf->size, std::memory_order_relaxed);
        to_free.push_back(p.second);
      } else {
        keep.push_back(p);
      }
    }
    g_deferred_frees.swap(keep);
  }
  for (auto b : to_free) {
    allocator().free(b, /*force=*/true);
  }
}

// CUDA free + ROCm graph defer / arena / alien sentinels.
void RocmAllocator::free(Buffer buffer, bool force) {
  auto* buf = static_cast<RocmBuffer*>(buffer.ptr());
  if (!buf) {
    return;
  }
  if (buf->size == 0) {
    delete buf;
    return;
  }
  // STATIC LAYOUT: record the free order for the traced window (pool and
  // arena buffers alike; sl_idx == -1 is not traced).
  if (g_sl_on && buf->sl_idx >= 0) {
    std::lock_guard lock(mutex_);
    auto& a = decode_arena_;
    if (a.trace_open && static_cast<size_t>(buf->sl_idx) < a.t_free.size() &&
        a.t_free[buf->sl_idx] < 0) {
      a.t_free[buf->sl_idx] = a.t_global_seq++;
    }
  }
  if (buf->data && decode_arena_.contains(buf->data)) {
    // Arena window check: the HBM is arena-owned (never freed here).
    // The deque-owned wrappers (arena_alloc returns &wrappers[i]; the Buffer wrapping it is non-owning) need a no-op free - a delete there frees a pointer into the deque storage (glibc "free(): invalid pointer", t1095 p1). Heap RocmBuffers whose data merely falls inside the 2 GB arena window (unified-pool buffers; t1097: two distinct heap structs for the same 2 B gather out, both deleted -> UAF, SEGV in CopyableHipEvent::record with this in a reused HIP error string) must NOT be deleted either: contains() cannot tell true arena data from pool addresses in the window.
    // The 1cf60ec plain return is the safe behavior; the per-free 56 B struct leak for false-positive pool buffers is accepted (the a8fd141 item-1 delete is reverted by this round).
    return;
  }
  if (getenv("MLX_WORKER_DEBUG")) {
    fprintf(stderr, "[worker] FREE ptr=%p size=%zu (recycled)\n",
            buf->data, buf->size);
  }
  // Alien sentinel (make_buffer): shell only.
  if (buf->alloc_stream == reinterpret_cast<void*>(static_cast<uintptr_t>(1))) {
    std::lock_guard lock(mutex_);
    if (active_memory_ >= buf->size) {
      active_memory_ -= buf->size;
      dbg_live_add(buf->size, -1);
    }
    delete buf;
    return;
  }
  static const bool nodefer = std::getenv("MLX_GRAPH_NODEFER") != nullptr;
  if (!force && !nodefer && graph_active()) {
    g_deferred_bytes.fetch_add(buf->size, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(g_deferred_mutex);
    g_deferred_frees.push_back(
        {g_graph_gen.load(std::memory_order_relaxed), buffer});
    return;
  }

  std::unique_lock lock(mutex_);
  active_memory_ -= buf->size;
  dbg_live_add(buf->size, -1);
  // Always recycle; never hipFree on the free() path.
  //
  // rocprof: 90–500 ms GPU idle gaps right before fused_adamw were almost
  // 100% hipFree. CUDA frees immediately when cache >= max_pool_size_; on
  // ROCm that is catastrophic — the bwd→Adam transition drops tens of GB of
  // same-sized activations that the *next* step needs, and hipFree is a
  // blocking drain. Bound HBM only from malloc_async (memory_limit_ pressure
  // + max_pool_size_ trim there), where a miss already has to wait.
  w1probe::note_recycle(buf->size, buf->data);
  buffer_cache_.recycle_to_cache(buf);
  // Plan-D: bounded retention - after this buffer lands in the freelist,
  // release the excess (over the cap) to the pool (lock is held).
  // Deferred/arena bytes count into the budget but are not released here
  // (the deferred path retires by generation; the arena resets per step).
  const size_t rcap = retain_cap_bytes();
  if (rcap) {
    size_t retained = buffer_cache_.cache_size() + graph_deferred_bytes() +
        (decode_arena_.active ? decode_arena_.capacity : 0);
    if (retained > rcap && buffer_cache_.cache_size() > 0) {
      buffer_cache_.release_cached_buffers(
          std::min(retained - rcap, buffer_cache_.cache_size()));
    }
  }
}

Buffer RocmAllocator::make_buffer(void* ptr, size_t size) {
  if (!ptr || size == 0) {
    return Buffer{nullptr};
  }
  auto* rb = new RocmBuffer{
      ptr,
      size,
      /*is_managed=*/true,
      /*device=*/-1,
      nullptr,
      false,
      reinterpret_cast<void*>(static_cast<uintptr_t>(1))}; // alien sentinel
  std::lock_guard lock(mutex_);
  active_memory_ += size;
  peak_memory_ = std::max(active_memory_, peak_memory_);
  return Buffer{rb};
}

void RocmAllocator::release(Buffer buffer) {
  auto* buf = static_cast<RocmBuffer*>(buffer.ptr());
  if (!buf) {
    return;
  }
  {
    std::lock_guard lock(mutex_);
    if (active_memory_ >= buf->size) {
      active_memory_ -= buf->size;
      dbg_live_add(buf->size, -1);
    }
  }
  const bool alien =
      buf->alloc_stream == reinterpret_cast<void*>(static_cast<uintptr_t>(1));
  if (alien) {
    delete buf;
    return;
  }
  free(buffer, /*force=*/true);
}

size_t RocmAllocator::size(Buffer buffer) const {
  auto* buf = static_cast<RocmBuffer*>(buffer.ptr());
  if (!buf) {
    return 0;
  }
  return buf->size;
}

// --- Decode arena (graph decode only; not used by CUDA or train default) ----

RocmBuffer* RocmAllocator::arena_alloc(size_t size, int64_t sl_idx,
                                        bool slot_carve) {
  auto& a = decode_arena_;
  if (!a.active || !a.base || size == 0) {
    return nullptr;
  }
  // 843 R3+R3b (12-03): carve only PASS mallocs unless in-capture.
  // Load-time mallocs (weights, GDN conv-state) arrive with sl_idx < 0
  // while layout_mode == Off and the stream is NOT capturing; they are
  // unified-pool buffers and must survive the arena re-allocation
  // (carving them was the 843 tail UAF: the doubling hipFree of the old
  // base killed the terminal weights, face 7). In-capture mallocs still
  // carve: a raw pool hipMalloc in-capture is the 900 class
  // (hipErrorStreamCaptureUnsupported - the arming small-step 40MB GDN
  // out_proj materialization, face 8); the carve needs no hip call, and
  // any persistent in-capture materialization survives via the
  // retired-base fallback in decode_arena_begin.
  if (a.layout_mode != DecodeArena::LayoutMode::Layout && sl_idx < 0 &&
      !a.capture_active && !slot_carve) {
    return nullptr;
  }
  size_t aligned = (size + 255) & ~size_t(255);
  // STATIC LAYOUT: the Nth pass malloc gets its pre-assigned slot (no bump,
  // no free-list - the liveness layout already assigned disjoint slots).
  // Mallocs before layout_slot_base are the slot-region allocations (the
  // 6 value/zero/token slots + idx materialization) and bump normally.
  if (a.layout_mode == DecodeArena::LayoutMode::Layout) {
    size_t idx = a.next_wrapper - a.layout_slot_base;
    if (idx >= a.layout_offsets.size() ||
        a.layout_prefix + a.layout_offsets[idx] + aligned > a.capacity) {
      a.overflowed = true;
      static std::atomic<int> n_sl{0};
      int n = n_sl.fetch_add(1) + 1;
      if (n <= 16) {
        fprintf(stderr,
                "[sl] slot-miss #d: wrapper=%zu idx=%zu n_slots=%zu "
                "prefix=%zu off=%zu aligned=%zu cap=%zu\n",
                n, a.next_wrapper, idx, a.layout_offsets.size(),
                a.layout_prefix,
                idx < a.layout_offsets.size() ? a.layout_offsets[idx] : 0,
                aligned, a.capacity);
      }
      return nullptr;
    }
    RocmBuffer* rb;
    if (a.next_wrapper < a.wrappers.size()) {
      rb = &a.wrappers[a.next_wrapper];
    } else {
      a.wrappers.emplace_back();
      rb = &a.wrappers.back();
    }
    a.next_wrapper++;
    size_t off = a.layout_prefix + a.layout_offsets[idx];
    rb->data = static_cast<char*>(a.base) + off;
    rb->size = size;
    rb->is_managed = true;
    rb->device = -1;
    rb->host_backed = a.base_host;
    rb->host_shadow = nullptr;
    rb->host_dirty = false;
    rb->alloc_stream = nullptr;
    rb->sl_idx = -1;
    a.high_water = std::max(a.high_water, off + aligned);
    return rb;
  }
  if (a.offset + aligned > a.capacity) {
    a.overflowed = true;
    {
      static std::atomic<int> n_ov{0};
      int n = n_ov.fetch_add(1) + 1;
      if (n <= 32 || n % 1000 == 0) {
        fprintf(stderr,
                "[g1t] arena overflow #%d size=%zu aligned=%zu offset=%zu cap=%zu\n",
                n, size, aligned, a.offset, a.capacity);
      }
    }
    return nullptr;
  }
  RocmBuffer* rb;
  if (a.next_wrapper < a.wrappers.size()) {
    rb = &a.wrappers[a.next_wrapper];
  } else {
    a.wrappers.emplace_back();
    rb = &a.wrappers.back();
  }
  a.next_wrapper++;
  rb->data = static_cast<char*>(a.base) + a.offset;
  rb->size = size;
  rb->is_managed = true;
  rb->device = -1;
  rb->host_backed = a.base_host;
  rb->host_shadow = nullptr;
  rb->host_dirty = false;
  rb->alloc_stream = nullptr;
  rb->sl_idx = sl_idx;
  a.offset += aligned;
  a.high_water = std::max(a.high_water, a.offset);
  // Cross-key boundary guard (multi-class decode arena): this step's class
  // (current_key) may reclaim only its own prefix; growing past the next
  // class' live prefix floor means the arena is too small for this class
  // (mark overflowed: the pilot grows the arena and re-captures the step
  // instead of clobbering the other class' prefix, whose VAs that class'
  // exec baked in). The floors are chained (each key's floor is the
  // previous key's prefix end, at capture time), so the next class' floor
  // is exactly this class' prefix bound.
  if (a.current_key >= 0 && a.key_floor_frozen[a.current_key]) {
    size_t bound = a.capacity;
    for (int k = 0; k < DecodeArena::kNumKeys; ++k) {
      if (k != a.current_key && a.key_floor_frozen[k] &&
          a.key_floor[k] > a.key_floor[a.current_key] &&
          a.key_floor[k] < bound) {
        bound = a.key_floor[k];
      }
    }
    if (a.offset > bound) {
      a.overflowed = true;
    }
  }
  return rb;
}

bool RocmAllocator::decode_arena_begin(
    size_t capacity,
    int device,
    void* stream) {
  (void)device;
  (void)stream;
  std::lock_guard lock(mutex_);
  bool base_reallocated = false;
  if (!decode_arena_.base || decode_arena_.capacity < capacity) {
    // 843 R3b (12-03): free the PREVIOUSLY-retired bases first - two
    // reallocations apart, with the gd_step_prepare stream sync covering
    // all work in between: their carve-outs are dead by construction.
    for (auto& rb : decode_arena_.retired) {
      hipError_t rf = hipFree(rb.first);
      g1_check_hip("hipFree (decode_arena_begin, retired)", rf);
      active_memory_ -= rb.second;
    }
    decode_arena_.retired.clear();
    if (decode_arena_.base) {
      // 843 R3b (12-03): RETIRE the old base, do not free it. The old
      // base may hold LIVE carve-outs (persistent weights materialized
      // in-capture; the contains() free-path no-op keeps them
      // arena-owned). Freeing it here was the 843 tail UAF (face 7: the
      // terminal M3 read a weight carved in the freed old arena). Freed
      // at the next reallocation or process exit (hipFinalize).
      // active_memory_ unchanged (the retired HBM is still in use).
      decode_arena_.retired.emplace_back(decode_arena_.base,
                                         decode_arena_.capacity);
      decode_arena_.base = nullptr;
      decode_arena_.capacity = 0;
    }
    void* p = nullptr;
    bool arena_managed = false;
    p = unified_malloc(capacity, arena_managed);
    if (!p) {
      // G1f: name the arena alloc failure in the first-error log.
      g1_check_status(
          "decode_arena_begin: unified_malloc", 1, "arena alloc failed",
          "arena");
      (void)hipGetLastError();
      return false;
    }
    decode_arena_.base = p;
    decode_arena_.capacity = capacity;
    decode_arena_.base_host = !arena_managed;
    active_memory_ += capacity;
    peak_memory_ = std::max(active_memory_, peak_memory_);
    base_reallocated = true;
  }
  decode_arena_session_reset(base_reallocated);
  decode_arena_.active = true;
  return true;
}

void RocmAllocator::decode_arena_capture_set(bool on) {
  std::lock_guard lock(mutex_);
  decode_arena_.capture_active = on;
  fprintf(stderr, "[g1t] capture-active=%d\n", on ? 1 : 0);
}

// A new arena session (begin without a reallocation after a deferred
// teardown, or a full reset): the slot wrappers are reclaimed with the
// reset; their pinned host buffers are freed so the next session's slots
// re-allocate fresh (the previous session's exec was destroyed by the
// teardown, so a re-use of the stale host buffers buys nothing - the next
// capture re-records the slot H2D anyway). The per-key prefix floors
// survive a non-reallocation reset (the base is the same, so the recorded
// floor VAs are still valid for the next session's same-class steps); a
// reallocated base invalidates them (the new base has no prefixes).
void RocmAllocator::decode_arena_session_reset(bool base_reallocated) {
  // STATIC LAYOUT: a (re)allocated base invalidates the traced sequence and
  // any computed layout (their VAs die with the old base).
  if (base_reallocated) {
    auto& ar = decode_arena_;
    ar.t_alloc.clear();
    ar.t_sizes.clear();
    ar.t_free.clear();
    ar.t_global_seq = 0;
    ar.layout_offsets.clear();
    ar.layout_aligned.clear();
    ar.layout_prefix = 0;
    ar.layout_slot_base = 0;
    ar.layout_peak = 0;
    ar.layout_valid = false;
    ar.layout_mode = DecodeArena::LayoutMode::Off;
    ar.trace_open = false;
  }
  // The caller holds the lock.
  auto& a = decode_arena_;
  a.offset = 0;
  a.next_wrapper = 0;
  a.overflowed = false;
  a.high_water = 0;
  a.slots_allocated = false;
  a.current_key = -1;
  decode_slot3_cursor_ = 0;
  for (auto& st : decode_value_slot_state_) {
    if (st.host) {
      (void)hipFree(st.host);
      st = DecodeValueSlotState{};
    }
  }
  decode_zero_state_ = DecodeValueSlotState{};
  decode_token_state_ = DecodeValueSlotState{};
  if (base_reallocated) {
    for (int k = 0; k < DecodeArena::kNumKeys; ++k) {
      a.key_floor[k] = 0;
      a.key_floor_wrapper[k] = 0;
      a.key_floor_frozen[k] = false;
    }
  }
}

void RocmAllocator::decode_arena_reset() {
  std::lock_guard lock(mutex_);
  decode_arena_session_reset(false);
  // GD-idx (R4-fix): the in-step gather ordinal resets with the arena so
  // capture and replay steps map gather k -> staging buffer k. The slot arm
  // is NOT cleared here: it is set by the token Load in the previous step's
  // tail (BEFORE this step's prepare) and must survive to the step's first
  // single-row gather, which consumes it.
  decode_idx_stage_seq_ = 0;
}

void RocmAllocator::decode_arena_freeze_floor() {
  std::lock_guard lock(mutex_);
  decode_arena_.floor_offset = decode_arena_.offset;
  decode_arena_.floor_wrapper = decode_arena_.next_wrapper;
}

void RocmAllocator::decode_arena_reset_to_floor() {
  std::lock_guard lock(mutex_);
  decode_arena_.offset = decode_arena_.floor_offset;
  decode_arena_.next_wrapper = decode_arena_.floor_wrapper;
  decode_arena_.overflowed = false;
}

void RocmAllocator::decode_arena_reset_to_floor(int key) {
  std::lock_guard lock(mutex_);
  auto& a = decode_arena_;
  if (key < 0 || key >= DecodeArena::kNumKeys || !a.key_floor_frozen[key]) {
    return;
  }
  a.offset = a.key_floor[key];
  a.next_wrapper = a.key_floor_wrapper[key];
  a.overflowed = false;
}

void RocmAllocator::decode_arena_freeze_floor(int key) {
  std::lock_guard lock(mutex_);
  auto& a = decode_arena_;
  if (key < 0 || key >= DecodeArena::kNumKeys) {
    return;
  }
  a.key_floor[key] = a.offset;
  a.key_floor_wrapper[key] = a.next_wrapper;
  a.key_floor_frozen[key] = true;
}

bool RocmAllocator::decode_arena_floor_frozen(int key) const {
  if (key < 0 || key >= DecodeArena::kNumKeys) {
    return false;
  }
  return decode_arena_.key_floor_frozen[key];
}

void RocmAllocator::decode_arena_set_current_key(int key) {
  std::lock_guard lock(mutex_);
  decode_arena_.current_key = key;
}

void RocmAllocator::decode_arena_offset_to_high_water() {
  std::lock_guard lock(mutex_);
  auto& a = decode_arena_;
  // Start an unfrozen key's first capture above everything live: the shared
  // slot region (6 wrappers, when allocated) and the other keys' live
  // prefixes (which end at the arena high water when this key captures
  // first after them in the session). The prefix then takes fresh wrappers
  // (a new RocmBuffer each) so the other keys' live prefix buffers are not
  // overwritten.
  size_t start = a.high_water;
  if (a.slots_allocated && 6 * 4096 > start) {
    start = 6 * 4096;
  }
  a.offset = start;
  a.next_wrapper = a.wrappers.size();
  a.overflowed = false;
}

void RocmAllocator::decode_arena_end() {
  std::lock_guard lock(mutex_);
  decode_arena_.active = false;
}

RocmAllocator::DecodeValueSlot
RocmAllocator::decode_value_slot(int index) {
  if (index < 0 || index >= 4) {
    return {Buffer{nullptr}, nullptr};
  }
  std::lock_guard lock(mutex_);
  if (!decode_arena_.active) {
    return {Buffer{nullptr}, nullptr};
  }
  DecodeValueSlotState& st = decode_value_slot_state_[index];
  if (st.host && st.base != decode_arena_.base) {
    // The arena base was reallocated (capacity growth / deferred teardown): the old device slot is gone with it, and the captured exec that referenced it was destroyed by the same event. The Buffer is non-owning; the device memory is part of the arena base (freed whole).
    st.buf = Buffer{nullptr};
    (void)hipFree(st.host);
    st.host = nullptr;
    st.data = nullptr;
    st.base = nullptr;
  }
  if (!st.host) {
    // Buffer is non-owning; the arena's wrappers own the RocmBuffer (and free() is a no-op for arena-allocated memory).
    // 4 KB wrapper: a decode gather writes its whole row into the slot (observed row sizes up to 2 KB, e.g. the 512xint32 lm-head gather). A 256 B wrapper let that row spill into the adjacent wrapper (the idx/zero slot), which a later kernel then read as an index / dyn offset -> off-arena (aperture) fault.
    RocmBuffer* b = arena_alloc(4096, -1, true);
    if (!b) {
      return {Buffer{nullptr}, nullptr};
    }
    int64_t* host = nullptr;
    if (hipHostMalloc(&host, sizeof(int64_t)) != hipSuccess) {
      (void)hipGetLastError();
      return {Buffer{nullptr}, nullptr};
    }
    st.buf = Buffer{b};
    st.data = b->data;
    st.host = host;
    st.base = decode_arena_.base;
    decode_arena_.slots_allocated = true;
  }
  return {st.buf, st.host, st.data};
}

// Reserve `n` wrapper slots (4 KB each, the decode value/zero slot wrapper size) without allocating them: keeps capture and replay steps at identical relative offsets when the reserved slots are only allocated on one side (see gd_step_prepare).
void RocmAllocator::decode_arena_reserve_wrappers(size_t n) {
  auto& a = decode_arena_;
  std::lock_guard lock(mutex_);
  if (!a.active || !a.base || n == 0) {
    return;
  }
  size_t adv = n * 4096;
  if (a.offset + adv > a.capacity) {
    a.overflowed = true;
    return;
  }
  a.offset += adv;
  a.next_wrapper += n;
  a.high_water = std::max(a.high_water, a.offset);
}

// The default stream (the decode graph's stream) is available via the allocator's device; the memset + sync run once per arena incarnation, before the capture window (gd_step_prepare calls this first).
RocmAllocator::DecodeValueSlot
RocmAllocator::decode_zero_slot() {
  std::lock_guard lock(mutex_);
  if (!decode_arena_.active) {
    return {Buffer{nullptr}, nullptr, nullptr};
  }
  DecodeValueSlotState& st = decode_zero_state_;
  if (st.host && st.base != decode_arena_.base) {
    st = DecodeValueSlotState{};
  }
  if (!st.host) {
    RocmBuffer* b = arena_alloc(4096, -1, true);
    if (!b) {
      return {Buffer{nullptr}, nullptr, nullptr};
    }
    hipError_t me = hipMemsetAsync(b->data, 0, sizeof(int64_t), 0);
    (void)hipStreamSynchronize(0);
    (void)hipGetLastError();
    if (me != hipSuccess) {
      (void)hipGetLastError();
      return {Buffer{nullptr}, nullptr, nullptr};
    }
    st.buf = Buffer{b};
    st.data = b->data;
    st.host = reinterpret_cast<int64_t*>(1);  // sentinel: allocated (no pinned host buffer)
    st.base = decode_arena_.base;
    decode_arena_.slots_allocated = true;
  }
  return {st.buf, st.host, st.data};
}

// The per-step token-id slot for the S>1 verify subgraph: a 4 KB stable arena wrapper + a pinned host buffer (up to 64 x int64 token ids). The verify gather's eval fills the pinned buffer each step (a CPU side effect) and H2Ds it to the fixed VA before the launch; the captured graph's gather reads the fixed VA (the recorded H2D node is neutralized at end_record and re-delivered pre-launch with the fresh ids).
RocmAllocator::DecodeValueSlot
RocmAllocator::decode_token_slot() {
  std::lock_guard lock(mutex_);
  if (!decode_arena_.active) {
    return {Buffer{nullptr}, nullptr, nullptr};
  }
  DecodeValueSlotState& st = decode_token_state_;
  if (st.host && st.base != decode_arena_.base) {
    (void)hipFree(st.host);
    st = DecodeValueSlotState{};
  }
  if (!st.host) {
    RocmBuffer* b = arena_alloc(4096, -1, true);
    if (!b) {
      return {Buffer{nullptr}, nullptr, nullptr};
    }
    void* host = nullptr;
    if (hipHostMalloc(&host, 64 * sizeof(int64_t)) != hipSuccess) {
      (void)hipGetLastError();
      return {Buffer{nullptr}, nullptr, nullptr};
    }
    st.buf = Buffer{b};
    st.data = b->data;
    st.host = reinterpret_cast<int64_t*>(host);
    st.base = decode_arena_.base;
    decode_arena_.slots_allocated = true;
  }
  return {st.buf, st.host, st.data};
}

// 843 R3c (12-03, face 8): pre-arm the decode slots (value x4 + zero +
// token) OUTSIDE the capture (the g1 prewarm pattern, called from
// device.cpp before BeginCapture). The lazy in-capture first-allocation
// hipHostMalloc 900s (capture-state gate); the 900'd nil host leaves the
// captured H2D node un-neutralizable (the g1fe code-1 residual) and the
// uncleared error state 901s the NEXT capture (the 2nd-arming fatal).
void RocmAllocator::decode_slots_prewarm() {
  // No lock here: the slot functions take mutex_ themselves; the capture
  // begin is single-threaded per encoder (the g1 prewarm calls are the
  // same pattern).
  if (!decode_arena_.active) {
    return;
  }
  for (int i = 0; i < 4; i++) {
    (void)decode_value_slot(i);
  }
  (void)decode_zero_slot();
  (void)decode_token_slot();
}

RocmAllocator::DecodeValueSlot
RocmAllocator::decode_idx_slot() {
  std::lock_guard lock(mutex_);
  DecodeIdxSlotState& st = decode_idx_state_;
  if (!st.host) {
    decode_idx_slot_locked_materialize();
  }
  return {st.buf, st.host, st.data};
}

// (internal) materialize the 4 KB slot buffer pair; caller holds mutex_
// and is OUTSIDE any capture window (checked by the public accessors).
bool RocmAllocator::decode_idx_slot_locked_materialize() {
  if (decode_idx_state_.data != nullptr) {
    return true;
  }
  void* dev = nullptr;
  void* host = nullptr;
  hipError_t me1 = hipMalloc(&dev, 4096);
  if (me1 != hipSuccess || dev == nullptr) {
    fprintf(stderr, "[gdidx] slot mat FAIL hipMalloc=%d dev=%p\n",
            (int)me1, dev);
    (void)hipGetLastError();
    return false;
  }
  hipError_t me2 = hipHostMalloc(&host, 4096, hipHostMallocDefault);
  if (me2 != hipSuccess || host == nullptr) {
    fprintf(stderr, "[gdidx] slot mat FAIL hipHostMalloc=%d host=%p\n",
            (int)me2, host);
    (void)hipGetLastError();
    (void)hipFree(dev);
    return false;
  }
  fprintf(stderr, "[gdidx] slot mat OK dev=%p host=%p\n", dev, host);
  // Shell-only Buffer (the alien sentinel, exactly as make_buffer builds it;
  // make_buffer itself takes mutex_ and cannot be called here): free()
  // deletes the shell and never hipFrees the 4 KB device buffer, which must
  // stay mapped for the lifetime of the process (the graph bakes its VA).
  auto* rb = new RocmBuffer{
      dev,
      16,
      /*is_managed=*/true,
      /*device=*/-1,
      nullptr,
      false,
      reinterpret_cast<void*>(static_cast<uintptr_t>(1))};
  decode_idx_state_.buf = Buffer{rb};
  decode_idx_state_.data = dev;
  decode_idx_state_.host = static_cast<int64_t*>(host);
  decode_idx_ptrs_init_locked();
  return true;
}

void RocmAllocator::decode_idx_ptrs_init_locked() {
  // The 4 per-gather pointer pairs live in words 1..4 of the persistent
  // 4 KB device buffer and its 4 KB pinned host twin (word 0 is the token
  // slot/shadow). They are fixed offsets into the persistent buffers —
  // nothing to allocate; the device slots are NEVER freed (their VAs are
  // baked into every graph exec that references them).
}

void RocmAllocator::decode_idx_ptrs_materialize() {
  std::lock_guard lock(mutex_);
  // The arm and the prepare call this BEFORE the capture window; a hip*
  // during a capture window would invalidate the exec on ROCm 10.1.
  if (capture_stream() != nullptr) {
    return;
  }
  decode_idx_slot_locked_materialize();
}

void* RocmAllocator::decode_idx_ptr_slot(int i) {
  std::lock_guard lock(mutex_);
  if (i < 0 || i >= 4) {
    return nullptr;
  }
  if (decode_idx_state_.data == nullptr) {
    // Lazy materialization is safe only OUTSIDE a capture window (a hip*
    // during a capture invalidates it on ROCm 10.1); inside the window the
    // caller's gather falls back to the direct per-step idx read.
    if (capture_stream() != nullptr) {
      return nullptr;
    }
    decode_idx_slot_locked_materialize();
  }
  return static_cast<int64_t*>(decode_idx_state_.data) + 1 + i;
}

uint64_t* RocmAllocator::decode_idx_ptr_host(int i) {
  std::lock_guard lock(mutex_);
  if (i < 0 || i >= 4) {
    return nullptr;
  }
  if (decode_idx_state_.host == nullptr) {
    if (capture_stream() != nullptr) {
      return nullptr;
    }
    decode_idx_slot_locked_materialize();
  }
  return reinterpret_cast<uint64_t*>(decode_idx_state_.host + 1 + i);
}

void RocmAllocator::decode_idx_slot_arm() {
  std::lock_guard lock(mutex_);
  idx_slot_armed_ = true;
}

bool RocmAllocator::decode_idx_slot_take() {
  std::lock_guard lock(mutex_);
  bool v = idx_slot_armed_;
  idx_slot_armed_ = false;
  return v;
}

int RocmAllocator::decode_idx_stage_next() {
  std::lock_guard lock(mutex_);
  return decode_idx_stage_seq_++;
}

bool RocmAllocator::is_persistent_staging_host(const void* p) const {
  for (int i = 0; i < 4; ++i) {
    if (decode_value_slot_state_[i].host == p) {
      return true;
    }
  }
  return decode_idx_state_.host == p;
}

size_t RocmAllocator::decode_value_slot3_cursor(size_t size) {
  std::lock_guard lock(mutex_);
  size_t off = decode_slot3_cursor_;
  size_t adv = (size + 255) & ~size_t(255);
  if (off + adv > 4096) {
    return 4096;  // does not fit; the caller falls back
  }
  decode_slot3_cursor_ = off + adv;
  return off;
}

// gfx1201 / ROCm 10.1: a single large host-shadow staging copy (>=300 MB; the 1.2 GB model-weight scale) intermittently hangs in kfd_wait_on_events with the GPU idle (run-444/run-454 lineage). Keep each staging copy at or below the safe size. Override with MLX_ROCM_D2H_CHUNK_MB (0 = single copy, the pre-chunking behavior).
static size_t host_shadow_chunk_bytes() {
  static const size_t chunk = [] {
    const char* e = std::getenv("MLX_ROCM_D2H_CHUNK_MB");
    if (e != nullptr) {
      const long mb = std::strtol(e, nullptr, 10);
      if (mb <= 0) {
        return SIZE_MAX; // single copy (no chunking)
      }
      return static_cast<size_t>(mb) * 1024 * 1024;
    }
    return static_cast<size_t>(100) * 1024 * 1024;
  }();
  return chunk;
}

// run-515 (k3): chunked host-shadow staging copy. Each chunk is issued on its own freshly created stream (hipMemcpyAsync + hipStreamSynchronize) so no chunk inherits a queue with a pending un-retired KFD completion event — the per-chunk queue reset is the hang-avoidance property (run-460).
// run-461-class segfault fix: the run-460 design also DESTROYED the per-chunk stream (hipStreamDestroy). On gfx1201 the KFD completion event of an async copy is not retired promptly; destroying the per-chunk stream while that event is still pending races the runtime stream/event bookkeeping and segfaults in this function (run-506: core x4 in the GDN bf16 D2H, backtrace at the chunked-copy region). The stream is therefore intentionally NOT destroyed: one small bounded leak per chunk per shadow copy (a 1.2 GB copy leaks 12 streams; negligible for a server process) in exchange for no stream-lifecycle race.
static hipError_t shadow_chunked_copy(void* dst, const void* src, size_t size,
                                     hipMemcpyKind kind) {
  // GD-idx (R4): while a graph capture is in progress a blocking hipMemcpy
  // (the small-copy path, or the per-chunk hipStreamSynchronize below)
  // 906s inside the window and taints the stream — the R4 re-capture
  // crash. Pinned->device flushes are instead RECORDED as a single async
  // memcpy on the capture stream (hipMemcpyAsync on a capturing stream is
  // captured and re-executes at every graph launch, reading the pinned
  // source at launch time). Only H2D is gated: an in-window D2H readback
  // would hand the host stale bytes if not actually executed, so D2H
  // keeps the blocking path (callers in-window defer readbacks via the
  // worker).
  if (kind == hipMemcpyHostToDevice && stream_capturing()) {
    hipStream_t cs = capture_stream();
    if (cs != nullptr) {
      hipError_t err = hipMemcpyAsync(dst, src, size, kind, cs);
      g1_check_hip("hipMemcpyAsync H2D (flush, recorded)", err);
      return err;
    }
  }
  const size_t chunk = host_shadow_chunk_bytes();
  // run-517: small copies use the legacy single-shot sync hipMemcpy (no stream, no leak). The run-444/run-454/run-458 hang was size-dependent (>=300 MB single copies in kfd_wait_on_events); the pre-K3 wheel ran 9B loads (1856 small flushes) on plain hipMemcpy with no hang. Large copies keep the run-460 chunked fresh-stream path (hang-avoidance) with the run-515 no-destroy (bounded leak: a few streams per large copy, not per small flush).
  if (size <= chunk) {
    hipError_t w1rc = hipMemcpy(dst, src, size, kind);
    w1probe::api_log("hipMemcpy(cache_copy)", dst, src, size, (int)w1rc);
    return w1rc;
  }
  size_t off = 0;
  int g1_streams_created = 0;
  while (off < size) {
    const size_t n = std::min(chunk, size - off);
    hipStream_t stream = nullptr;
    hipError_t err = hipStreamCreate(&stream);
    if (err == hipSuccess && stream != nullptr) {
      g1_streams_created++;
    }
    if (err != hipSuccess || stream == nullptr) {
      // Fallback: sync hipMemcpy (the legacy path) if stream creation fails.
      err = hipMemcpy(static_cast<char*>(dst) + off,
                     static_cast<const char*>(src) + off, n, kind);
      w1probe::api_log("hipMemcpy(cache_chunk)", dst, src, n, (int)err);
      if (err != hipSuccess) {
        return err;
      }
      off += n;
      continue;
    }
    err = hipMemcpyAsync(static_cast<char*>(dst) + off,
                        static_cast<const char*>(src) + off, n, kind, stream);
    if (err == hipSuccess) {
      err = G1_HL_SYNC("hipStreamSynchronize (shadow_chunked)", hipStreamSynchronize(stream), "shadow_chunked");
    }
    // run-515: no hipStreamDestroy(stream) — see the comment above.
    if (err != hipSuccess) {
      return err;
    }
    off += n;
  }
  if (getenv("MLX_GDN_DEBUG")) {
    fprintf(stderr, "[g1] shadow_chunked_copy size=%zu streams_created=%d", size, g1_streams_created);
  }
  return hipSuccess;
}

void RocmAllocator::ensure_host_shadow(RocmBuffer& buf) {
  if (buf.alloc_stream == reinterpret_cast<void*>(static_cast<uintptr_t>(1))) {
    return;
  }
  if (buf.host_shadow == nullptr) {
    hipError_t err =
        hipHostMalloc(&buf.host_shadow, buf.size, hipHostMallocDefault);
    if (err != hipSuccess) {
      buf.host_shadow = nullptr;
      std::ostringstream oss;
      oss << "hipHostMalloc (host shadow) failed: " << hipGetErrorString(err)
          << ".";
      throw std::runtime_error(oss.str());
    }
  }
  if (!buf.host_dirty) {
    hipError_t err = shadow_chunked_copy(buf.host_shadow, buf.data, buf.size,
                                        hipMemcpyDeviceToHost);
    g1_check_hip("shadow_chunked_copy D2H (ensure_host_shadow)", err);
    if (err != hipSuccess) {
      std::ostringstream oss;
      oss << "hipMemcpy (host shadow) failed: " << hipGetErrorString(err)
          << ".";
      throw std::runtime_error(oss.str());
    }
  }
}

void RocmAllocator::flush_host_shadow(RocmBuffer& buf) {
  if (buf.host_shadow == nullptr || !buf.host_dirty) {
    return;
  }
  hipStream_t cs = rocm::capture_stream();
  if (g_decode_capturing.load(std::memory_order_relaxed) && cs) {
    // In-capture: the blocking legacy hipMemcpy 906s (the legacy stream
    // cannot depend on a capturing stream) and a failed flush is silent -
    // the kernel would read a stale shadow. Record the H2D on the capture
    // stream instead: the node is captured, neutralized at end_record, and
    // re-delivered from the pinned shadow before every launch (the slot
    // re-delivery pattern) - the value reaches VRAM at launch time.
    // 843 v4-diag (12-03): status transition around the in-cap flush
    // H2D (the op6-901 invalidation site) + the flush buffer identity.
    hipStreamCaptureStatus st0 = hipStreamCaptureStatusNone;
    hipStreamCaptureStatus st1 = hipStreamCaptureStatusNone;
    (void)hipStreamIsCapturing(cs, &st0);
    hipError_t mc = hipMemcpyAsync(buf.data, buf.host_shadow, buf.size,
                                  hipMemcpyHostToDevice, cs);
    (void)hipStreamIsCapturing(cs, &st1);
    static std::atomic<long> g_flushcap_n{0};
    const long fc = g_flushcap_n.fetch_add(1, std::memory_order_relaxed) + 1;
    if (fc <= 40 || mc != hipSuccess)
      fprintf(stderr,
              "[flush-cap] n=%ld va=%p sz=%zu managed=%d st_before=%d "
              "st_after=%d memcpy=%d\n",
              fc, buf.data, buf.size, (int)buf.is_managed, (int)st0,
              (int)st1, (int)mc);
    g1_check_hip("hipMemcpyAsync H2D (flush_host_shadow in-capture)", mc);
  } else {
    hipError_t mc = shadow_chunked_copy(buf.data, buf.host_shadow, buf.size,
                                       hipMemcpyHostToDevice);
    g1_check_hip("shadow_chunked_copy H2D (flush_host_shadow)", mc);
  }
  buf.host_dirty = false;
}

void RocmAllocator::mark_dirty_shadow(RocmBuffer* buf) {
  std::lock_guard lock(mutex_);
  dirty_shadows_.insert(buf);
}

void RocmAllocator::flush_all_dirty_shadows() {
  std::lock_guard lock(mutex_);
  for (auto* buf : dirty_shadows_) {
    if (buf && buf->host_shadow && buf->host_dirty) {
      hipError_t mc = shadow_chunked_copy(buf->data, buf->host_shadow, buf->size,
                                         hipMemcpyHostToDevice);
      g1_check_hip("shadow_chunked_copy H2D (flush_all_dirty_shadows)", mc);
      buf->host_dirty = false;
    }
  }
  dirty_shadows_.clear();
}

size_t RocmAllocator::get_active_memory() const {
  return active_memory_;
}

size_t RocmAllocator::get_peak_memory() const {
  return peak_memory_;
}

void RocmAllocator::reset_peak_memory() {
  std::lock_guard lock(mutex_);
  peak_memory_ = 0;
}

size_t RocmAllocator::get_memory_limit() {
  return memory_limit_;
}

size_t RocmAllocator::set_memory_limit(size_t limit) {
  std::lock_guard lock(mutex_);
  std::swap(limit, memory_limit_);
  free_limit_ =
      total_memory_ > memory_limit_ ? total_memory_ - memory_limit_ : 0;
  return limit;
}

size_t RocmAllocator::get_cache_memory() const {
  return buffer_cache_.cache_size();
}

size_t RocmAllocator::set_cache_limit(size_t limit) {
  std::lock_guard lk(mutex_);
  std::swap(limit, max_pool_size_);
  return limit;
}

void RocmAllocator::clear_cache() {
  std::lock_guard lk(mutex_);
  buffer_cache_.clear();
}

RocmAllocator& allocator() {
  // CUDA: heap-allocate so destructor does not run at exit (cache leak OK).
  static auto* allocator_ = new RocmAllocator();
  return *allocator_;
}

Buffer malloc_async(size_t size, CommandEncoder& encoder) {
  return allocator().malloc_async(
      size,
      encoder.device().hip_device(),
      static_cast<hipStream_t>(encoder.stream()));
}

// 843 host class (face v2, cloudy ruling 12-03): the in-capture host read
// (Buffer::raw_ptr in_cap branch) cannot hipHostMalloc during capture -
// ROCm returns 900 (hipErrorStreamCaptureUnsupported) for ANY host alloc
// while a stream is capturing (verified probe: 17.7MB out-capture = err 0,
// 4KB in-capture = 900; size-independent; memlock 8MiB soft==hard is NOT
// the gate). The shadows are therefore pre-armed OUTSIDE the capture as one
// pinned pool (g1_prewarm_host_shadow_pool, called from device.cpp before
// BeginCapture) and carved per-buffer here. Pool blocks are owned by
// cbuf.host_shadow for the WHOLE decode run (slot re-delivery reads them
// before every launch), so the pool is process-lifetime (run-515
// bounded-leak policy), NOT freed at end_record.
namespace {
struct g1_hsp_state {
  char* base = nullptr;
  std::atomic<size_t> used{0};
  std::atomic<int> copy_done{0};
  static constexpr size_t kSize = 512u * 1024u * 1024u; // 512 MB
};
g1_hsp_state g_hsp;
}  // namespace

// 843 host class v3: per-VA shadow registry - the same buffer is host-read
// on EVERY capture cycle (the g1 graph decode re-captures per step); one
// pool block per distinct VA, reused (re-copied) across cycles. The v2
// per-call carve leaked: 11 reads = 236 MB -> EXHAUSTED at read 12.
struct g1_hsp_entry {
  void* block;
  size_t size;
  bool fresh = false; // v4: pre-copied at the current cycle's drain
};
static std::map<const void*, g1_hsp_entry> g_hsp_by_va;
static std::mutex g_hsp_mu;

bool g1_prewarm_host_shadow_pool() {
  if (g_hsp.base)
    return true;
  hipError_t e =
      hipHostMalloc(&g_hsp.base, g1_hsp_state::kSize, hipHostMallocDefault);
  if (e != hipSuccess) {
    (void)hipGetLastError();
    g_hsp.base = nullptr;
    fprintf(stderr,
            "[raw_ptr-in-cap] host-shadow-pool arm FAILED err=%d size=%zu "
            "(in-capture reads fall back to hipHostMalloc)\n",
            (int)e, g1_hsp_state::kSize);
    return false;
  }
  g_hsp.used.store(0, std::memory_order_relaxed);
  fprintf(stderr,
          "[raw_ptr-in-cap] host-shadow-pool armed base=%p size=%zu\n",
          (void*)g_hsp.base, g1_hsp_state::kSize);
  return true;
}

void* g1_host_shadow_pool_alloc(const void* va, size_t size) {
  if (!g_hsp.base)
    return nullptr;
  size = (size + 255u) / 256u * 256u; // 256 B alignment
  {
    std::lock_guard<std::mutex> lk(g_hsp_mu);
    auto it = g_hsp_by_va.find(va);
    if (it != g_hsp_by_va.end() && it->second.size >= size)
      return it->second.block; // per-VA reuse (the caller re-copies)
  }
  size_t u = g_hsp.used.load(std::memory_order_relaxed);
  if (u + size > g1_hsp_state::kSize) {
    fprintf(stderr,
            "[raw_ptr-in-cap] host-shadow-pool EXHAUSTED ask=%zu used=%zu\n",
            size, u);
    return nullptr;
  }
  void* p = nullptr;
  for (;;) {
    if (g_hsp.used.compare_exchange_strong(u, u + size,
                                           std::memory_order_relaxed)) {
      p = g_hsp.base + u;
      break;
    }
    if (u + size > g1_hsp_state::kSize)
      return nullptr;
  }
  {
    std::lock_guard<std::mutex> lk(g_hsp_mu);
    g_hsp_by_va[va] = g1_hsp_entry{p, size};
  }
  return p;
}

// 843 host class v2: the in-cap D2H snapshot completes on the private
// non-blocking stream; the wait cannot use hipStreamSynchronize /
// hipStreamQuery / hipEventQuery / hipEventSynchronize (all 900 while any
// stream on the context is in global capture - probe 12-03) and uses a
// real-time host function instead (hipLaunchHostFunc on a NON-capturing
// stream runs out-of-band: probe P9/P10 err=0, flag in ~1ms).
static void g1_hsp_hostfunc(void* arg) {
  (void)arg;
  g_hsp.copy_done.store(1, std::memory_order_release);
}

hipError_t g1_hsp_wait(hipStream_t ps) {
  if (!g_hsp.base)
    return hipSuccess;
  g_hsp.copy_done.store(0, std::memory_order_relaxed);
  hipError_t e = hipLaunchHostFunc(ps, g1_hsp_hostfunc, nullptr);
  if (e != hipSuccess)
    return e;
  int spins = 0;
  while (!g_hsp.copy_done.load(std::memory_order_acquire) && spins < 2000) {
    usleep(1000); // 1 ms x 2000 = 2 s bound
    spins++;
  }
  if (g_hsp.copy_done.load(std::memory_order_acquire))
    return hipSuccess;
  fprintf(stderr,
          "[raw_ptr-in-cap] hostfunc wait BOUNDED-EXCEEDED spins=%d\n", spins);
  return hipErrorNotReady;
}

// 843 host class v4 (face v3): the in-cap read of a PRE-COPIED VA needs
// zero stream ops during capture - the v3 real-time copy on a private
// stream created during the global capture invalidated the capture (901
// at the next capture-stream op; 48/49 cycles EndCapture-fail -> eager
// fallback -> HBM exhaustion). The snapshot is stable: the step is
// drained before BeginCapture (no in-flight unrecorded GPU work), so the
// pre-copy at the drain is the exact snapshot the in-cap read wants.
void g1_hsp_register(const void* va, void* block, size_t size) {
  size = (size + 255u) / 256u * 256u; // 256 B alignment
  std::lock_guard<std::mutex> lk(g_hsp_mu);
  auto& e = g_hsp_by_va[va];
  if (e.block == block) {
    if (e.size < size)
      e.size = size;
    return;
  }
  e.block = block;
  e.size = size;
  e.fresh = false;
}

void* g1_hsp_precopy_hit(const void* va, size_t size) {
  std::lock_guard<std::mutex> lk(g_hsp_mu);
  auto it = g_hsp_by_va.find(va);
  if (it == g_hsp_by_va.end())
    return nullptr;
  if (it->second.fresh && it->second.size >= size)
    return it->second.block;
  return nullptr;
}

size_t g1_hsp_precopy_all(hipStream_t stream) {
  std::vector<const void*> vas;
  {
    std::lock_guard<std::mutex> lk(g_hsp_mu);
    for (auto& kv : g_hsp_by_va)
      vas.push_back(kv.first);
  }
  size_t n = 0;
  for (auto va : vas) {
    g1_hsp_entry e;
    {
      std::lock_guard<std::mutex> lk(g_hsp_mu);
      auto it = g_hsp_by_va.find(va);
      if (it == g_hsp_by_va.end())
        continue;
      e = it->second;
    }
    hipError_t m = hipMemcpyAsync(e.block, const_cast<void*>(va), e.size,
                                  hipMemcpyDeviceToHost, stream);
    if (m != hipSuccess) {
      // stale VA (freed between cycles): drop the entry, keep going
      (void)hipGetLastError();
      std::lock_guard<std::mutex> lk(g_hsp_mu);
      g_hsp_by_va.erase(va);
      fprintf(stderr,
              "[raw_ptr-in-cap] precopy SKIP va=%p (stale, memcpy err=%d)\n",
              const_cast<void*>(va), (int)m);
      continue;
    }
    n++;
  }
  if (n) {
    hipError_t s = hipStreamSynchronize(stream);
    g1_check_hip("hipStreamSynchronize (precopy drain)", s, "precopy");
    if (s != hipSuccess) {
      fprintf(stderr,
              "[raw_ptr-in-cap] precopy sync FAIL err=%d n=%zu\n", (int)s, n);
      return 0;
    }
    std::lock_guard<std::mutex> lk(g_hsp_mu);
    for (auto& kv : g_hsp_by_va)
      kv.second.fresh = true;
  }
  return n;
}

} // namespace rocm

namespace allocator {

Allocator& allocator() {
  return rocm::allocator();
}

void* Buffer::raw_ptr() {
  if (!ptr_) {
    return nullptr;
  }
  auto& cbuf = *static_cast<rocm::RocmBuffer*>(ptr_);

  // Alien buffer: make_buffer() wrapping an external host pointer.
  // Identified by the alien sentinel alloc_stream == (void*)1.
  // The data pointer is already host-accessible — return it directly.
  if (cbuf.alloc_stream ==
      reinterpret_cast<void*>(static_cast<uintptr_t>(1))) {
    return cbuf.data;
  }

  const bool in_cap =
      rocm::g_decode_capturing.load(std::memory_order_relaxed);
  // CPU-visible without a copy: pinned host (hipHostMalloc: device == -1,
  // is_managed == false) or a host-backed arena wrapper.
  const bool host_visible =
      (cbuf.device == -1 && !cbuf.is_managed) || cbuf.host_backed;

  if (in_cap && host_visible) {
    // S>1 fix (S=3/4 capture 906 hang): the legacy-stream D2H in
    // ensure_host_shadow 906s during capture ("operation would make the
    // legacy stream depend on a capturing blocking stream"); the throw
    // propagates to the eval error path whose synchronize() on the open
    // capture stream hangs forever. A host-visible buffer needs no copy
    // and no sync: during capture there is no in-flight non-recorded GPU
    // work (the step was drained before BeginCapture).
    return cbuf.data;
  }

  if (in_cap) {
    // VRAM during capture: the single-shot legacy hipMemcpy 906s for the
    // same reason. Stage through a private NON-BLOCKING stream (no implicit
    // dependency on the capture stream: no 906, no hang). The read is a
    // snapshot of the pre-capture contents (captured kernels have not run
    // yet) - exactly what an in-capture host read (host-written
    // idx/token-id arrays) needs. No stream destroy (run-515 policy:
    // bounded leak).
    void* shadow = nullptr;
    // 843-diag2 (cloudy ruling (a)/(c), 12-03): the in-capture pinned
    // tracker - cumulative alloc bytes + count, and on failure the headroom
    // readout (VmLck self + Mlocked system): arbitrates a single oversized
    // alloc (cumulative ~= this size -> the pre-arm fix class, same as 843)
    // from cumulative pin growth (cumulative >> size -> the unpin/release
    // fix class).
    static std::atomic<size_t> g_incap_pinned_bytes{0};
    static std::atomic<long> g_incap_pinned_n{0};
    // 843 host class v4 (face v3): prefer the shadow pre-copied at the
    // pre-capture drain (g1_hsp_precopy_all) - ZERO stream ops during
    // capture (the v3 real-time in-cap copy invalidated the global
    // capture: 901 at the next capture-stream op). A miss (new VA) takes
    // the pool + real-time path once; the VA is registered so the next
    // cycle pre-copies it. A hipHostMalloc here 900s (capture-state gate)
    // - on a pool miss it is only the last-resort fallback (diag line).
    shadow = rocm::g1_hsp_precopy_hit(cbuf.data, cbuf.size);
    const bool pre_copied = shadow != nullptr;
    // 843 v4-diag (12-03): per-read classification (pre-copied hit vs
    // real-time path) + the read VA (correlates with the precopy n lines).
    static std::atomic<long> g_readclass_n{0};
    if (g_readclass_n.fetch_add(1, std::memory_order_relaxed) < 40)
      fprintf(stderr,
              "[raw_ptr-in-cap] read va=%p sz=%zu pre_copied=%d\n",
              cbuf.data, cbuf.size, (int)pre_copied);
    hipError_t err = hipSuccess;
    if (!pre_copied) {
      shadow = rocm::g1_host_shadow_pool_alloc(cbuf.data, cbuf.size);
      if (!shadow) {
        err = hipHostMalloc(&shadow, cbuf.size, hipHostMallocDefault);
      }
    }
    if (err != hipSuccess) {
      long vmlck = -1, mlocked = -1;
      FILE* f1 = fopen("/proc/self/status", "r");
      if (f1) {
        char ln[256];
        while (fgets(ln, sizeof(ln), f1)) {
          if (strncmp(ln, "VmLck:", 6) == 0) {
            vmlck = atol(ln + 6);
            break;
          }
        }
        fclose(f1);
      }
      FILE* f2 = fopen("/proc/meminfo", "r");
      if (f2) {
        char ln[256];
        while (fgets(ln, sizeof(ln), f2)) {
          if (strncmp(ln, "Mlocked:", 8) == 0) {
            mlocked = atol(ln + 8);
            break;
          }
        }
        fclose(f2);
      }
      fprintf(stderr,
              "[raw_ptr-in-cap] host-malloc-fail err=%d size=%zu va=%p "
              "device=%d is_managed=%d alloc_stream=%p cum_pinned=%zu "
              "cum_n=%ld vmlck_self_kB=%ld mlocked_sys_kB=%ld\n",
              (int)err, cbuf.size, cbuf.data, (int)cbuf.device,
              (int)cbuf.is_managed, cbuf.alloc_stream,
              g_incap_pinned_bytes.load(std::memory_order_relaxed),
              g_incap_pinned_n.load(std::memory_order_relaxed),
              vmlck, mlocked);
      (void)hipGetLastError();
      err = hipErrorOutOfMemory;
    } else {
      g_incap_pinned_bytes.fetch_add(cbuf.size, std::memory_order_relaxed);
      g_incap_pinned_n.fetch_add(1, std::memory_order_relaxed);
    }
    bool ok = pre_copied;
    if (err == hipSuccess && shadow && !pre_copied) {
      hipStream_t ps = nullptr;
      if (hipStreamCreateWithFlags(&ps, hipStreamNonBlocking) == hipSuccess &&
          ps) {
        err = hipMemcpyAsync(shadow, cbuf.data, cbuf.size,
                            hipMemcpyDeviceToHost, ps);
        // 843 host class v2: hipStreamSynchronize 900s during capture
        // (probe: sync/query/eventQuery/eventSync all gated); wait via the
        // real-time host function (rocm::g1_hsp_wait, bounded 2s).
        if (err == hipSuccess)
          err = rocm::g1_hsp_wait(ps);
        ok = (err == hipSuccess);
      } else {
        (void)hipGetLastError();
      }
    }
    if (ok) {
      cbuf.host_shadow = shadow;
      cbuf.host_dirty = true;
      rocm::allocator().mark_dirty_shadow(&cbuf);
      if (!pre_copied)
        rocm::g1_hsp_register(cbuf.data, shadow, cbuf.size);
      return shadow;
    }
    (void)hipGetLastError();
    std::ostringstream oss;
    oss << "host read of a VRAM buffer during capture failed: "
        << hipGetErrorString(err) << ".";
    throw std::runtime_error(oss.str());
  }

  // run-584: wait for all pending GPU work before ANY host read. The model
  // stream is non-blocking (hipStreamNonBlocking) and is NOT ordered with
  // the default (nullptr) stream; the previous default-stream-only sync
  // let host reads race pending kernels - the token-ID read raced the
  // argmax/logits work on the model stream and returned stale values
  // (run-583: non-deterministic first token across runs, degenerate decode).
  // hipDeviceSynchronize covers every writer stream (the same call the
  // device>=0 branch already made) and is a no-op when the GPU is idle.
  G1_HL_SYNC("hipDeviceSynchronize (raw_ptr)", hipDeviceSynchronize(), "raw_ptr");

  if (host_visible) {
    return cbuf.data;
  }

  // VRAM (hipMalloc device==-1, or hipMallocAsync device>=0):
  // CPU-inaccessible on discrete GPUs. Stage through host_shadow:
  // allocate a pinned host buffer, hipMemcpy VRAM->host, return host ptr.
  // The dirty flag ensures the next GPU access flushes host->VRAM.
  rocm::allocator().ensure_host_shadow(cbuf);
  cbuf.host_dirty = true;
  rocm::allocator().mark_dirty_shadow(&cbuf);
  return cbuf.host_shadow;
}

bool can_reuse_alien_buffer(void* /*ptr*/) {
  return true;
}

} // namespace allocator

size_t get_active_memory() {
  return rocm::allocator().get_active_memory();
}
size_t get_peak_memory() {
  return rocm::allocator().get_peak_memory();
}
void reset_peak_memory() {
  return rocm::allocator().reset_peak_memory();
}
size_t set_memory_limit(size_t limit) {
  return rocm::allocator().set_memory_limit(limit);
}
size_t get_memory_limit() {
  return rocm::allocator().get_memory_limit();
}
size_t get_cache_memory() {
  return rocm::allocator().get_cache_memory();
}
size_t set_cache_limit(size_t limit) {
  return rocm::allocator().set_cache_limit(limit);
}
void clear_cache() {
  rocm::allocator().clear_cache();
}

size_t set_wired_limit(size_t) {
  return 0;
}

bool decode_arena_begin(size_t capacity, int device, void* stream) {
  return rocm::allocator().decode_arena_begin(capacity, device, stream);
}
void decode_arena_reset() {
  rocm::allocator().decode_arena_reset();
}
void decode_arena_freeze_floor() {
  rocm::allocator().decode_arena_freeze_floor();
}
void decode_arena_reset_to_floor() {
  rocm::allocator().decode_arena_reset_to_floor();
}
void decode_arena_end() {
  rocm::allocator().decode_arena_end();
}
bool decode_arena_active() {
  return rocm::allocator().decode_arena_active();
}
size_t decode_arena_high_water() {
  return rocm::allocator().decode_arena_high_water();
}
bool decode_arena_overflowed() {
  return rocm::allocator().decode_arena_overflowed();
}

} // namespace mlx::core


// ---------------------------------------------------------------------------
// w1probe implementation (step 1b; env-gated, default off)
// ---------------------------------------------------------------------------
namespace w1probe {

namespace {
struct RingEv {
  uint64_t seq;
  int kind; // 0 alloc, 1 reuse, 2 recycle, 3 free, 4 api
  size_t size;
  void* ptr;
};
bool on = [] {
  const char* e = std::getenv("MLX_W1_INBA_ALLOC_PROBE");
  return e && e[0] == '1';
}();
std::mutex mx;
std::unordered_set<void*> live;
std::deque<RingEv> ring;
uint64_t n_seq = 0;
unsigned long n_alloc = 0, n_reuse = 0, n_recycle = 0, n_free = 0,
             n_api = 0, n_api_err = 0;
bool atexit_reg = false;

void log_locked(const char* what, int kind, size_t size, void* ptr) {
  if (!on)
    return;
  ring.push_back({++n_seq, kind, size, ptr});
  if (ring.size() > 16384)
    ring.pop_front();
  fprintf(stderr, "[w1inba-pool] %s kind=%d size=%zu ptr=%p\n", what, kind,
          size, ptr);
}

void finish_locked() {
  if (!on)
    return;
  const char* tag = std::getenv("W1_PROBE_TAG");
  char path[300];
  snprintf(path, sizeof(path), "/tmp/w1inba_ap_%s_pool.txt", tag ? tag : "x");
  FILE* f = fopen(path, "wb");
  if (!f)
    return;
  fprintf(f, "w1probe pool log (MLX_W1_INBA_ALLOC_PROBE)\n");
  fprintf(f, "counts: alloc=%lu reuse=%lu recycle=%lu free=%lu api=%lu api_err=%lu live=%zu ring=%zu\n",
          n_alloc, n_reuse, n_recycle, n_free, n_api, n_api_err, live.size(),
          ring.size());
  for (auto& e : ring) {
    fprintf(f, "%llu kind=%d size=%zu ptr=%p\n", (unsigned long long)e.seq,
            e.kind, e.size, e.ptr);
  }
  fclose(f);
  fprintf(stderr, "[w1inba-pool] wrote %s\n", path);
}
} // namespace

bool enabled() {
  return on;
}

void note_alloc(void* ptr, size_t size) {
  std::lock_guard<std::mutex> lk(mx);
  if (!on)
    return;
  live.insert(ptr);
  n_alloc++;
  log_locked("alloc", 0, size, ptr);
  if (!atexit_reg) {
    std::atexit([] {
      std::lock_guard<std::mutex> l2(mx);
      finish_locked();
    });
    atexit_reg = true;
  }
}

void note_reuse(size_t size, void* ptr) {
  std::lock_guard<std::mutex> lk(mx);
  if (!on)
    return;
  live.insert(ptr);
  n_reuse++;
  log_locked("reuse", 1, size, ptr);
}

void note_recycle(size_t size, void* ptr) {
  std::lock_guard<std::mutex> lk(mx);
  if (!on)
    return;
  live.erase(ptr);
  n_recycle++;
  log_locked("recycle", 2, size, ptr);
}

void note_free(void* ptr, size_t size) {
  std::lock_guard<std::mutex> lk(mx);
  if (!on)
    return;
  live.erase(ptr);
  n_free++;
  log_locked("free", 3, size, ptr);
}

void api_log(const char* name, const void* p1, const void* p2, size_t n,
             int rc) {
  if (!on)
    return;
  std::lock_guard<std::mutex> lk(mx);
  bool in_pool = (p1 != nullptr && live.find(const_cast<void*>(p1)) != live.end()) ||
                 (p2 != nullptr && live.find(const_cast<void*>(p2)) != live.end());
  if (!in_pool && rc == 0)
    return;
  n_api++;
  if (rc != 0)
    n_api_err++;
  ring.push_back({++n_seq, 4, n, const_cast<void*>(p1)});
  if (ring.size() > 16384)
    ring.pop_front();
  fprintf(stderr, "[w1inba-poolapi] %s p1=%p p2=%p n=%zu rc=%d pool=%d\n",
          name, p1, p2, n, rc, (int)in_pool);
}

int read_buf(const void* ptr, size_t n, std::vector<unsigned char>& out,
             hipStream_t stream) {
  if (ptr == nullptr || n == 0)
    return 0;
  out.assign(n, 0);
  hipPointerAttribute_t pa;
  hipError_t pa_e = hipPointerGetAttributes(&pa, ptr);
  if (pa_e == hipSuccess && pa.type == hipMemoryTypeDevice) {
    hipError_t e1 = hipMemcpyAsync(out.data(), ptr, n, hipMemcpyDeviceToHost,
                                   stream);
    hipError_t e2 = hipStreamSynchronize(stream);
    return (e1 == hipSuccess && e2 == hipSuccess) ? 0 : 1;
  }
  // host-pinned / managed / unregistered: plain host read (v6 finding)
  memcpy(out.data(), ptr, n);
  return 0;
}

void finish() {
  std::lock_guard<std::mutex> lk(mx);
  finish_locked();
}

} // namespace w1probe

namespace mlx::core::rocm {
// ---------------------------------------------------------------------------
// STATIC LAYOUT (B-substrate in-pass reclaim, ruling bjZGS08rUHEB): the
// pass-trace malloc/free sequence, the first-fit interval layout, and the
// capture/replay slot-forcing mode. All host-side; the arena base is the
// one GPU touch.
// ---------------------------------------------------------------------------
int64_t RocmAllocator::sl_trace_malloc(size_t size) {
  if (!g_sl_on || size == 0) {
    return -1;
  }
  std::lock_guard lock(mutex_);
  auto& a = decode_arena_;
  if (!a.trace_open) {
    return -1;
  }
  a.t_alloc.push_back(a.t_global_seq);
  a.t_global_seq++;
  a.t_sizes.push_back(size);
  a.t_free.push_back(-1);
  return static_cast<int64_t>(a.t_sizes.size()) - 1;
}

void RocmAllocator::sl_trace_begin() {
  std::lock_guard lock(mutex_);
  auto& a = decode_arena_;
  a.t_alloc.clear();
  a.t_sizes.clear();
  a.t_free.clear();
  a.t_global_seq = 0;
  a.layout_offsets.clear();
  a.layout_aligned.clear();
  a.layout_prefix = 0;
  a.layout_slot_base = 0;
  a.layout_peak = 0;
  a.layout_valid = false;
  a.layout_mode = DecodeArena::LayoutMode::Trace;
  a.trace_open = true;
}

void RocmAllocator::sl_trace_end() {
  std::lock_guard lock(mutex_);
  auto& a = decode_arena_;
  a.trace_open = false;
  a.layout_mode = DecodeArena::LayoutMode::Off;
}

// First-fit interval allocation over the traced global event timeline:
// each malloc i lives [alloc_i, free_i); free_i = its free event seq, or the
// pass end (alive at the end of the pass). Slots are aligned 256 B; a slot
// is reused only when its live range is disjoint from the reuser's.
bool RocmAllocator::sl_layout_compute() {
  std::lock_guard lock(mutex_);
  auto& a = decode_arena_;
  if (a.layout_mode != DecodeArena::LayoutMode::Trace || a.t_sizes.empty()) {
    return false;
  }
  const size_t n = a.t_sizes.size();
  struct Ev {
    int seq;
    int idx;
    bool is_alloc;
  };
  std::vector<Ev> evs;
  evs.reserve(2 * n);
  for (size_t i = 0; i < n; i++) {
    evs.push_back({a.t_alloc[i], (int)i, true});
    if (a.t_free[i] >= 0) {
      evs.push_back({a.t_free[i], (int)i, false});
    }
  }
  std::sort(evs.begin(), evs.end(),
            [](const Ev& x, const Ev& y) { return x.seq < y.seq; });
  a.layout_offsets.resize(n);
  a.layout_aligned.resize(n);
  std::vector<std::pair<size_t, size_t>> free_ranges;  // (offset, len)
  free_ranges.reserve(n / 2 + 16);
  size_t hw = 0;
  for (const auto& e : evs) {
    if (e.is_alloc) {
      size_t need = (a.t_sizes[e.idx] + 255) & ~size_t(255);
      a.layout_aligned[e.idx] = need;
      bool placed = false;
      for (auto& r : free_ranges) {
        if (r.second >= need) {
          a.layout_offsets[e.idx] = r.first;
          r = {r.first + need, r.second - need};
          placed = true;
          break;
        }
      }
      if (!placed) {
        a.layout_offsets[e.idx] = hw;
        hw += need;
      }
    } else {
      free_ranges.push_back({a.layout_offsets[e.idx], a.layout_aligned[e.idx]});
    }
  }
  a.layout_peak = hw;
  a.layout_valid = true;
  static std::atomic<int> n_ld{0};
  int no = n_ld.fetch_add(1) + 1;
  if (no <= 8) {
    fprintf(stderr,
            "[sl] layout #%d: mallocs=%zu free_events=%d peak=%zu MB "
            "(cumulative trace=%zu MB)\n",
            no, n, (int)a.t_global_seq, hw >> 20,
            [&] {
              size_t c = 0;
              for (size_t s : a.t_sizes) {
                c += (s + 255) & ~size_t(255);
              }
              return c;
            }() >> 20);
  }
  return true;
}

void RocmAllocator::sl_layout_arm() {
  std::lock_guard lock(mutex_);
  auto& a = decode_arena_;
  if (!a.layout_valid || a.layout_offsets.empty()) {
    return;
  }
  // The slot region (value/zero/token/idx slots) has already bumped the
  // arena this step; the layout slots start after it, at the current
  // offset, and the pass's i-th malloc is the (layout_slot_base + i)-th
  // arena malloc.
  a.layout_prefix = a.offset;
  a.layout_slot_base = a.next_wrapper;
  a.layout_mode = DecodeArena::LayoutMode::Layout;
  a.trace_open = false;
}

void RocmAllocator::sl_layout_release() {
  std::lock_guard lock(mutex_);
  auto& a = decode_arena_;
  if (a.layout_mode == DecodeArena::LayoutMode::Layout) {
    a.layout_mode = DecodeArena::LayoutMode::Off;
  }
}

void RocmAllocator::sl_layout_reset() {
  std::lock_guard lock(mutex_);
  auto& a = decode_arena_;
  a.layout_offsets.clear();
  a.layout_aligned.clear();
  a.layout_prefix = 0;
  a.layout_slot_base = 0;
  a.layout_peak = 0;
  a.layout_valid = false;
  a.layout_mode = DecodeArena::LayoutMode::Off;
}

} // namespace mlx::core::rocm
