// Copyright © 2025 Apple Inc.

#include "mlx/backend/rocm/gemms/hipblaslt_gemm.h"
#include "mlx/backend/rocm/device.h"
#include "mlx/backend/rocm/kernel_utils.hpp"

#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#if __has_include(<hipblaslt/hipblaslt-ext.hpp>)
#include <hipblaslt/hipblaslt-ext.hpp>
#define MLX_ROCM_HAS_HIPBLASLT_EXT 1
#else
#define MLX_ROCM_HAS_HIPBLASLT_EXT 0
#endif

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>

// Older hipBLASLt lacks some *_EXT epilogue enums (notably
// HIPBLASLT_EPILOGUE_SIGMOID_BIAS_EXT). Comparisons below are #ifdef-guarded so
// consumer builds (gfx1152 / 860M) compile against stock ROCm headers.

namespace mlx::core::rocm {

namespace {

// A2 (the code-read instrument, 12-18 t4097 ruling): the 2-line unconditional
// log at the actual decision points. The existing env traces cannot see the
// candidate-1 reroute (MLX_ROCM_GEMM_IMPL_TRACE prints shape/transpose/
// epilogue ONCE per key with NO algo or workspace field; MLX_ROCM_DEQUANT_F32_
// PIN_DEBUG prints pin fetch + PIPE-HIT only) - "turn on the logs" would have
// printed an identical line set for the flipped and clean runs (a dead test).
// This instrument is UNCONDITIONAL (no env gate): the chosen algo identity
// (the full 16-byte opaque blob as hex) + the workspace size ACTUALLY granted
// on every GEMM decision, and one line per transition (the hipMalloc fail,
// the matmul non-SUCCESS + pin-invalid insert, the pipe erase/rebuild).
// The algo identity + the workspace grant are the candidate-1 observable
// (the silent {nullptr, 0} return of ensure_workspace + the sticky
// g_pin_invalid insert). Bit-exact: fprintf to stderr only, no value path
// touched.
inline void algo_hex_str(const hipblasLtMatmulAlgo_t& a, char* out33) {
  for (int i = 0; i < 16; ++i)
    std::snprintf(out33 + 2 * i, 3, "%02x", a.data[i]);
  out33[32] = 0;
}

static int requested_split_k() {
  static const int value = [] {
    const char* e = std::getenv("MLX_ROCM_HIPBLASLT_K_SPLIT");
    if (e == nullptr)
      return 0;
    char* end = nullptr;
    long parsed = std::strtol(e, &end, 10);
    return (end != e && parsed > 0 && parsed <= 65535)
        ? static_cast<int>(parsed)
        : 0;
  }();
  return value;
}

// Maximum workspace size for hipBLASLt algorithms (32 MB).
// hipBLASLt may request scratch memory for certain algorithm choices.
constexpr size_t kMaxWorkspaceBytes = 32u * 1024u * 1024u;

// Per-device hipBLASLt handle cache. Lazily initialised, thread-safe.
struct HipblasltState {
  hipblasLtHandle_t handle{nullptr};
  bool initialized{false};
  bool available{false};
  std::mutex mutex;

  // Persistent workspace allocation (grown as needed, never shrunk).
  void* workspace{nullptr};
  size_t workspace_size{0};
};

// One state per device (indexed by HIP device ordinal).
// 16 devices should be more than enough for any system.
static constexpr int kMaxDevices = 16;
static HipblasltState g_state[kMaxDevices];

HipblasltState& get_state(int device_id) {
  if (device_id < 0 || device_id >= kMaxDevices) {
    throw std::runtime_error(
        "hipBLASLt: device id out of range: " + std::to_string(device_id));
  }
  return g_state[device_id];
}

// Initialise the hipBLASLt handle for the given device.
// Must be called with state.mutex held.
void init_handle(HipblasltState& state, int device_id) {
  if (state.initialized) {
    return;
  }
  state.initialized = true;

  hipblasStatus_t status = hipblasLtCreate(&state.handle);
  if (status != HIPBLAS_STATUS_SUCCESS) {
    state.available = false;
    state.handle = nullptr;
    std::cerr << "Warning: hipBLASLt initialization failed (status "
              << static_cast<int>(status) << ")." << std::endl;
    return;
  }
  state.available = true;

  // Pre-allocate the matmul workspace to the maximum size NOW so that
  // ensure_workspace() never calls hipMalloc during a HIP-graph capture (a
  // device alloc on the capturing stream invalidates the graph). Any algorithm
  // the heuristic returns fits within kMaxWorkspaceBytes, so a single up-front
  // allocation makes hipblasLtMatmul capture-safe.
  int prev_dev = 0;
  (void)hipGetDevice(&prev_dev);
  (void)hipSetDevice(device_id);
  if (hipMalloc(&state.workspace, kMaxWorkspaceBytes) == hipSuccess) {
    state.workspace_size = kMaxWorkspaceBytes;
  } else {
    state.workspace = nullptr;
    state.workspace_size = 0;
    // A2 transition: the pre-allocation failed (the 10-15 GiB pressure
    // point, the silent path) - the workspace falls back to the per-call
    // ensure_workspace; the candidate-1 reroute starts here.
    std::fprintf(
        stderr,
        "[gemm-ws] PREALLOC-FAIL dev=%d size=%zu\n",
        device_id,
        (size_t)kMaxWorkspaceBytes);
  }
  (void)hipSetDevice(prev_dev);
}

hipblasLtHandle_t get_handle(int device_id) {
  auto& state = get_state(device_id);
  if (!state.initialized) {
    std::lock_guard<std::mutex> lock(state.mutex);
    init_handle(state, device_id);
  }
  if (!state.available) {
    throw std::runtime_error("hipBLASLt is not available on this device.");
  }
  return state.handle;
}

// Ensure the per-device workspace is at least `required` bytes.
// Returns the workspace pointer and the actual allocated size.
// Must be called from within a launch_kernel callback (i.e., on the
// stream-submission thread for this device), so no extra locking is needed
// beyond the device serialisation that CommandEncoder already provides.
std::pair<void*, size_t> ensure_workspace(int device_id, size_t required) {
  auto& state = get_state(device_id);
  if (required <= state.workspace_size && state.workspace != nullptr) {
    return {state.workspace, state.workspace_size};
  }
  // Free old allocation (hipFree is a no-op on nullptr).
  if (state.workspace) {
    (void)hipFree(state.workspace);
    state.workspace = nullptr;
    state.workspace_size = 0;
  }
  if (required == 0) {
    return {nullptr, 0};
  }
  hipError_t err = hipMalloc(&state.workspace, required);
  if (err != hipSuccess) {
    state.workspace = nullptr;
    state.workspace_size = 0;
    // A2 transition: the silent {nullptr, 0} return (the candidate-1
    // mechanism point) - now visible.
    std::fprintf(
        stderr,
        "[gemm-ws] hipMalloc FAIL dev=%d required=%zu\n",
        device_id,
        required);
    return {nullptr, 0};
  }
  state.workspace_size = required;
  return {state.workspace, state.workspace_size};
}

static hipblasStatus_t matmul_with_requested_split(
    hipblasLtHandle_t handle,
    int device_id,
    hipblasLtMatmulDesc_t desc,
    const float* alpha,
    const void* a_ptr,
    hipblasLtMatrixLayout_t layout_a,
    const void* b_ptr,
    hipblasLtMatrixLayout_t layout_b,
    const float* beta,
    void* c_ptr,
    hipblasLtMatrixLayout_t layout_c,
    void* d_ptr,
    hipblasLtMatrixLayout_t layout_d,
    const hipblasLtMatmulAlgo_t* algo,
    void* workspace,
    size_t workspace_size,
    size_t workspace_required,
    int M,
    int N,
    int K,
    hipStream_t stream) {
  const int split_k = requested_split_k();
  const char* split_env = std::getenv("MLX_ROCM_HIPBLASLT_K_SPLIT");
  static std::atomic<bool> fallback_printed{false};
  static std::atomic<bool> watchdog_started{false};
  auto print_launch = [&](const char* path, hipblasStatus_t status) {
    char ah[33] = "null";
    if (algo != nullptr)
      algo_hex_str(*algo, ah);
    std::fprintf(
        stderr,
        "[gemm-k-split] env=%s requested=%d path=%s status=%d algo=%s "
        "ws_required=%zu ws_granted=%zu M=%d N=%d K=%d\n",
        split_env != nullptr ? split_env : "unset",
        split_k,
        path,
        (int)status,
        ah,
        workspace_required,
        workspace_size,
        M,
        N,
        K);
  };
  auto start_watchdog = [&]() -> std::shared_ptr<std::atomic<bool>> {
    if (split_k <= 0 || K != 8192 || watchdog_started.exchange(true))
      return nullptr;
    auto done = std::make_shared<std::atomic<bool>>(false);
    std::string env_copy = split_env != nullptr ? split_env : "unset";
    char ah[33] = "null";
    if (algo != nullptr)
      algo_hex_str(*algo, ah);
    std::string algo_copy = ah;
    try {
      std::thread([done,
                   env_copy,
                   split_k,
                   M,
                   N,
                   K,
                   algo_copy,
                   workspace_required,
                   workspace_size]() {
        std::this_thread::sleep_for(std::chrono::seconds(10));
        if (!done->load()) {
          std::fprintf(
              stderr,
              "[gemm-k-split] env=%s requested=%d path=timeout status=-1 "
              "algo=%s ws_required=%zu ws_granted=%zu M=%d N=%d K=%d\n",
              env_copy.c_str(),
              split_k,
              algo_copy.c_str(),
              workspace_required,
              workspace_size,
              M,
              N,
              K);
        }
      }).detach();
    } catch (...) {
      std::fprintf(
          stderr,
          "[gemm-k-split] env=%s requested=%d path=watchdog-unavailable "
          "status=-1 algo=%s ws_required=%zu ws_granted=%zu M=%d N=%d K=%d\n",
          env_copy.c_str(),
          split_k,
          algo_copy.c_str(),
          workspace_required,
          workspace_size,
          M,
          N,
          K);
    }
    return done;
  };
  auto fallback = [&]() -> hipblasStatus_t {
    bool first_fallback = !fallback_printed.exchange(true);
    bool trace = K == 8192 || split_k > 0 || first_fallback;
    auto call_done = trace ? start_watchdog() : nullptr;
    if (trace)
      print_launch("enter", static_cast<hipblasStatus_t>(-1));
    hipblasStatus_t status = hipblasLtMatmul(
        handle,
        desc,
        alpha,
        a_ptr,
        layout_a,
        b_ptr,
        layout_b,
        beta,
        c_ptr,
        layout_c,
        d_ptr,
        layout_d,
        algo,
        workspace,
        workspace_size,
        stream);
    if (call_done)
      call_done->store(true);
    if (trace)
      print_launch("fallback", status);
    return status;
  };
  if (split_k <= 0 || algo == nullptr)
    return fallback();
#if MLX_ROCM_HAS_HIPBLASLT_EXT
  void* split_workspace = workspace;
  size_t split_workspace_size = workspace_size;
  if (split_workspace == nullptr) {
    auto [pointer, size] = ensure_workspace(device_id, kMaxWorkspaceBytes);
    split_workspace = pointer;
    split_workspace_size = size;
  }
  std::shared_ptr<std::atomic<bool>> call_done;
  try {
    call_done = start_watchdog();
    print_launch("enter", static_cast<hipblasStatus_t>(-1));
    hipblaslt_ext::Gemm gemm(
        handle,
        desc,
        alpha,
        a_ptr,
        layout_a,
        b_ptr,
        layout_b,
        beta,
        c_ptr,
        layout_c,
        d_ptr,
        layout_d);
    gemm.setMaxWorkspaceBytes(kMaxWorkspaceBytes);
    hipblaslt_ext::GemmTuning tuning;
    tuning.setSplitK(static_cast<uint16_t>(split_k));
    hipblasStatus_t status =
        gemm.initialize(*algo, tuning, split_workspace, true, stream);
    if (status == HIPBLAS_STATUS_SUCCESS)
      status = gemm.run(stream);
    bool completion_timeout = false;
    if (status == HIPBLAS_STATUS_SUCCESS && split_k > 0 && K == 8192) {
      hipEvent_t completion = nullptr;
      if (hipEventCreate(&completion) == hipSuccess) {
        hipError_t event_status = hipEventRecord(completion, stream);
        if (event_status == hipSuccess) {
          auto deadline =
              std::chrono::steady_clock::now() + std::chrono::seconds(10);
          while (std::chrono::steady_clock::now() < deadline) {
            event_status = hipEventQuery(completion);
            if (event_status == hipSuccess)
              break;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
          }
          completion_timeout = event_status != hipSuccess;
        }
        hipEventDestroy(completion);
      }
    }
    if (completion_timeout) {
      if (call_done)
        call_done->store(true);
      print_launch("timeout", status);
      return status;
    }
    if (call_done)
      call_done->store(true);
    print_launch("extension", status);
    return status;
  } catch (...) {
    if (call_done)
      call_done->store(true);
    print_launch("extension-exception", static_cast<hipblasStatus_t>(-1));
  }
#else
  (void)device_id;
#endif
  return fallback();
}

hipDataType to_hipblaslt_dtype(Dtype dtype) {
  switch (dtype) {
    case float32:
      return HIP_R_32F;
    case float16:
      return HIP_R_16F;
    case bfloat16:
      return HIP_R_16BF;
    default:
      throw std::runtime_error("Unsupported dtype for hipBLASLt GEMM");
  }
}

hipblasOperation_t to_hipblas_op(bool transpose) {
  return transpose ? HIPBLAS_OP_T : HIPBLAS_OP_N;
}

// Per-device GEMM capability table, discovered at load time by asking
// hipBLASLt's heuristic which input types yield kernels on this GPU. This is a
// runtime probe rather than a hardcoded arch list, so it tracks whatever the
// installed Tensile library actually supports.
struct GemmCaps {
  bool probed{false};
  bool bf16{false};
  bool fp8_e4m3{false};
  bool fp8_e5m2{false};
  bool int8{false};
};
static GemmCaps g_caps[kMaxDevices];
static std::mutex g_caps_mutex;

// Does this (input, output, compute) combination have any hipBLASLt algorithm
// on the given handle? AlgoGetHeuristic only inspects descriptors, so no device
// memory is touched. Uses a representative GEMM shape.
bool probe_gemm_combo(
    hipblasLtHandle_t handle,
    hipDataType in_type,
    hipDataType out_type,
    hipblasComputeType_t compute_type) {
  hipblasLtMatmulDesc_t desc = nullptr;
  if (hipblasLtMatmulDescCreate(&desc, compute_type, HIP_R_32F) !=
      HIPBLAS_STATUS_SUCCESS) {
    return false;
  }
  int32_t op_t = HIPBLAS_OP_T, op_n = HIPBLAS_OP_N;
  hipblasLtMatmulDescSetAttribute(
      desc, HIPBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
  hipblasLtMatmulDescSetAttribute(
      desc, HIPBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
  const int M = 2048, N = 512, K = 2048;
  hipblasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr,
                          ld = nullptr;
  hipblasLtMatrixLayoutCreate(&la, in_type, K, M, K);
  hipblasLtMatrixLayoutCreate(&lb, in_type, K, N, K);
  hipblasLtMatrixLayoutCreate(&lc, out_type, M, N, M);
  hipblasLtMatrixLayoutCreate(&ld, out_type, M, N, M);
  hipblasLtMatmulPreference_t pref = nullptr;
  hipblasLtMatmulPreferenceCreate(&pref);
  uint64_t ws = kMaxWorkspaceBytes;
  hipblasLtMatmulPreferenceSetAttribute(
      pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
  hipblasLtMatmulHeuristicResult_t res[4];
  int count = 0;
  hipblasStatus_t st = hipblasLtMatmulAlgoGetHeuristic(
      handle, desc, la, lb, lc, ld, pref, 4, res, &count);
  if (pref)
    hipblasLtMatmulPreferenceDestroy(pref);
  if (ld)
    hipblasLtMatrixLayoutDestroy(ld);
  if (lc)
    hipblasLtMatrixLayoutDestroy(lc);
  if (lb)
    hipblasLtMatrixLayoutDestroy(lb);
  if (la)
    hipblasLtMatrixLayoutDestroy(la);
  if (desc)
    hipblasLtMatmulDescDestroy(desc);
  return st == HIPBLAS_STATUS_SUCCESS && count > 0;
}

const GemmCaps& gemm_caps(int device_id) {
  std::lock_guard<std::mutex> lock(g_caps_mutex);
  GemmCaps& caps = g_caps[device_id];
  if (caps.probed) {
    return caps;
  }
  caps.probed = true;
  hipblasLtHandle_t handle = nullptr;
  try {
    handle = get_handle(device_id);
  } catch (...) {
    return caps;
  }
  caps.bf16 =
      probe_gemm_combo(handle, HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F);
  caps.fp8_e4m3 =
      probe_gemm_combo(handle, HIP_R_8F_E4M3, HIP_R_16BF, HIPBLAS_COMPUTE_32F);
  caps.fp8_e5m2 =
      probe_gemm_combo(handle, HIP_R_8F_E5M2, HIP_R_16BF, HIPBLAS_COMPUTE_32F);
  caps.int8 =
      probe_gemm_combo(handle, HIP_R_8I, HIP_R_32I, HIPBLAS_COMPUTE_32I);

  hipDeviceProp_t props;
  const char* arch = (hipGetDeviceProperties(&props, device_id) == hipSuccess)
      ? props.gcnArchName
      : "?";
  fprintf(
      stderr,
      "[hipBLASLt caps] device %d (%s): bf16=%d fp8_e4m3=%d fp8_e5m2=%d int8=%d\n",
      device_id,
      arch,
      caps.bf16,
      caps.fp8_e4m3,
      caps.fp8_e5m2,
      caps.int8);
  return caps;
}

// Input precision chosen for a GEMM on a given device. The hardware/library
// capability table decides which is reachable; accuracy ranks them e4m3 > bf16
// for our (already-quantized) weights.
enum class GemmPrecision { Bf16, Fp8E4M3, Fp8E5M2, Int8 };

// Highest-throughput input precision this device can run for half-precision
// GEMMs while preserving accuracy: fp8 e4m3 where the library has kernels
// (RDNA4), otherwise bf16 (RDNA3.5 and anything without fp8 Tensile kernels).
GemmPrecision preferred_gemm_precision(int device_id) {
  // fp8 e4m3 activation GEMM loses precision (and may be kernel-buggy on some
  // RDNA4 drivers) — long-context prefill on gfx1201 garbles. Allow forcing
  // bf16.
  static const bool force_bf16 = [] {
    const char* e = std::getenv("MLX_ROCM_GEMM_BF16");
    return e && (e[0] == '1' || e[0] == 'o' || e[0] == 'O');
  }();
  const GemmCaps& caps = gemm_caps(device_id);
  if (caps.fp8_e4m3 && !force_bf16) {
    return GemmPrecision::Fp8E4M3;
  }
  return GemmPrecision::Bf16;
}

// RAII wrappers for hipBLASLt descriptors to avoid leaks on error paths.
struct MatmulDescGuard {
  hipblasLtMatmulDesc_t desc{nullptr};
  ~MatmulDescGuard() {
    if (desc)
      hipblasLtMatmulDescDestroy(desc);
  }
};
struct MatrixLayoutGuard {
  hipblasLtMatrixLayout_t layout{nullptr};
  ~MatrixLayoutGuard() {
    if (layout)
      hipblasLtMatrixLayoutDestroy(layout);
  }
};
struct PreferenceGuard {
  hipblasLtMatmulPreference_t pref{nullptr};
  ~PreferenceGuard() {
    if (pref)
      hipblasLtMatmulPreferenceDestroy(pref);
  }
};

// Persistent GEMM pipeline (layouts + matmul desc + heuristic). Avoids
// create/destroy + AlgoGetHeuristic on every call — the multi-ms host gaps
// between dense GEMMs in train profiles. Exact geometry keys (not bucketed):
// layouts encode real M/N/K. Process-lifetime; never destroyed.
struct GemmPipeKey {
  int M, N, K, lda, ldb, ldc, batch, dt, ta, tb, dev, epi;
  int64_t sa, sb, sc;
  bool operator==(const GemmPipeKey& o) const {
    return M == o.M && N == o.N && K == o.K && lda == o.lda && ldb == o.ldb &&
        ldc == o.ldc && batch == o.batch && dt == o.dt && ta == o.ta &&
        tb == o.tb && dev == o.dev && epi == o.epi && sa == o.sa &&
        sb == o.sb && sc == o.sc;
  }
};
struct GemmPipeKeyHash {
  size_t operator()(const GemmPipeKey& k) const {
    size_t h = 1469598103934665603ULL;
    auto mix = [&](size_t v) { h = (h ^ v) * 1099511628211ULL; };
    for (int v :
         {k.M,
          k.N,
          k.K,
          k.lda,
          k.ldb,
          k.ldc,
          k.batch,
          k.dt,
          k.ta,
          k.tb,
          k.dev,
          k.epi})
      mix(static_cast<size_t>(v));
    mix(static_cast<size_t>(k.sa));
    mix(static_cast<size_t>(k.sb));
    mix(static_cast<size_t>(k.sc));
    return h;
  }
};
struct GemmPipe {
  hipblasLtMatrixLayout_t layout_a{nullptr};
  hipblasLtMatrixLayout_t layout_b{nullptr};
  hipblasLtMatrixLayout_t layout_c{nullptr};
  hipblasLtMatrixLayout_t layout_d{nullptr};
  hipblasLtMatmulDesc_t desc{nullptr};
  hipblasLtMatmulHeuristicResult_t heuristic{};
};
static std::mutex g_pipe_mutex;
static std::unordered_map<GemmPipeKey, GemmPipe, GemmPipeKeyHash> g_pipe_cache;

// ---------------------------------------------------------------------------
// (b) row-count canonicalization (T4 residual, op order 12-08): the dequant
// f32 GEMM family (quantized linear layers) ran the per-shape hipBLASLt
// heuristic, which picks M-dependent tilings: identical input rows at
// M=18(canonical)/128/978 flip 14-15/5120 f32 outputs (bf16 output-cast
// boundary ulps) - the batch-vs-step drift class. Pin ONE algo struct
// (fetched once for the canonical QKV-projection shape m=5120 n=1024 k=3072,
// op_a=T op_b=N, f32) and reuse it for every f32 non-batched default-epilogue
// GEMM: same tiling for every row count -> bit-identical rows across M (a3
// pattern: the small-M path rides the canonical tiling). Per-shape fallback:
// if the pinned algo fails for a shape, that shape records the pin invalid
// and uses its own heuristic for the process (correctness over canonicity).
// Kill-switch: MLX_ROCM_DEQUANT_F32_PIN=0.
// ---------------------------------------------------------------------------
struct PinnedGemmAlgo {
  bool ready = false;
  bool fetch_failed = false;
  hipblasLtMatmulAlgo_t algo{};
  size_t workspaceSize = 0;
};

static bool dequant_f32_pin_enabled() {
  static const int enabled = [] {
    const char* e = std::getenv("MLX_ROCM_DEQUANT_F32_PIN");
    if (e == nullptr)
      return 1; // (b) canonicalization is the default (op order 12-08)
    return (e[0] != '0') ? 1 : 0;
  }();
  return enabled == 1;
}

static std::mutex g_pin_mutex;
static PinnedGemmAlgo g_pin_by_dtype[3];
static std::unordered_set<uint64_t> g_pin_invalid;

static int pin_dtype_slot(hipDataType dt) {
  if (dt == HIP_R_32F)
    return 0;
  if (dt == HIP_R_16F)
    return 1;
  if (dt == HIP_R_16BF)
    return 2;
  return -1;
}

static inline uint64_t dequant_pin_key(int m, int n, int k) {
  return (static_cast<uint64_t>(static_cast<uint32_t>(m)) << 40) |
      (static_cast<uint64_t>(static_cast<uint32_t>(n)) << 20) |
      static_cast<uint32_t>(k);
}

static const PinnedGemmAlgo* get_pinned_gemm_algo(
    hipblasLtHandle_t handle,
    hipDataType dtype) {
  const int slot = pin_dtype_slot(dtype);
  if (slot < 0)
    return nullptr;
  PinnedGemmAlgo& p = g_pin_by_dtype[slot];
  {
    std::lock_guard<std::mutex> lock(g_pin_mutex);
    if (p.ready || p.fetch_failed) {
      return p.ready ? &p : nullptr;
    }
  }
  // Critical section for the one-time fetch (layouts/heuristic are host-side).
  std::lock_guard<std::mutex> lock2(g_pin_mutex);
  if (p.ready || p.fetch_failed) {
    return p.ready ? &p : nullptr;
  }
  auto destroy_all = [](hipblasLtMatmulDesc_t d,
                        hipblasLtMatrixLayout_t a,
                        hipblasLtMatrixLayout_t b,
                        hipblasLtMatrixLayout_t c) {
    if (a)
      hipblasLtMatrixLayoutDestroy(a);
    if (b)
      hipblasLtMatrixLayoutDestroy(b);
    if (c)
      hipblasLtMatrixLayoutDestroy(c);
    if (d)
      hipblasLtMatmulDescDestroy(d);
  };
  hipblasLtMatmulDesc_t desc = nullptr;
  if (hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F) !=
          HIPBLAS_STATUS_SUCCESS ||
      desc == nullptr) {
    p.fetch_failed = true;
    return nullptr;
  }
  int32_t ta = HIPBLAS_OP_T;
  int32_t tb = HIPBLAS_OP_N;
  if (hipblasLtMatmulDescSetAttribute(
          desc, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) !=
          HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatmulDescSetAttribute(
          desc, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) !=
          HIPBLAS_STATUS_SUCCESS) {
    destroy_all(desc, nullptr, nullptr, nullptr);
    p.fetch_failed = true;
    return nullptr;
  }
  hipblasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
  // Mirror the impl layout math for op_a=T op_b=N with impl(M,N) = (5120,1024):
  // A: (K x M_impl) ld K ; B: (K x N_impl) ld K ; C/D: (M_impl x N_impl) ld M
  if (hipblasLtMatrixLayoutCreate(&la, dtype, 3072, 5120, 3072) !=
          HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatrixLayoutCreate(&lb, dtype, 3072, 1024, 3072) !=
          HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatrixLayoutCreate(&lc, dtype, 5120, 1024, 5120) !=
          HIPBLAS_STATUS_SUCCESS) {
    destroy_all(desc, la, lb, lc);
    p.fetch_failed = true;
    return nullptr;
  }
  hipblasLtMatmulPreference_t pref = nullptr;
  if (hipblasLtMatmulPreferenceCreate(&pref) != HIPBLAS_STATUS_SUCCESS) {
    destroy_all(desc, la, lb, lc);
    p.fetch_failed = true;
    return nullptr;
  }
  uint64_t max_ws = kMaxWorkspaceBytes;
  hipblasLtMatmulPreferenceSetAttribute(
      pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));
  hipblasLtMatmulHeuristicResult_t heuristics[1];
  int n_returned = 0;
  hipblasStatus_t st = hipblasLtMatmulAlgoGetHeuristic(
      handle, desc, la, lb, lc, lc, pref, 1, heuristics, &n_returned);
  hipblasLtMatmulPreferenceDestroy(pref);
  destroy_all(desc, la, lb, lc);
  if (st != HIPBLAS_STATUS_SUCCESS || n_returned == 0) {
    p.fetch_failed = true;
    return nullptr;
  }
  p.algo = heuristics[0].algo;
  p.workspaceSize = heuristics[0].workspaceSize;
  p.ready = true;
  if (std::getenv("MLX_ROCM_DEQUANT_F32_PIN_DEBUG") != nullptr) {
    std::cerr << "[pin-debug] canonical fetch ok, ws=" << p.workspaceSize
              << std::endl;
  }
  return &p;
}

// Core implementation: set up descriptors, find the best algorithm, and
// execute the matmul on the given stream.
void hipblaslt_gemm_impl(
    hipblasLtHandle_t handle,
    int device_id,
    hipblasOperation_t op_a,
    hipblasOperation_t op_b,
    int M,
    int N,
    int K,
    const float* alpha,
    const void* a_ptr,
    int lda,
    int64_t stride_a,
    const void* b_ptr,
    int ldb,
    int64_t stride_b,
    const float* beta,
    void* c_ptr,
    int ldc,
    int64_t stride_c,
    int batch_count,
    hipDataType data_type,
    hipStream_t stream,
    const void* bias_ptr = nullptr,
    int epilogue_i = 1 /* HIPBLASLT_EPILOGUE_DEFAULT */) {
  hipblasStatus_t status;
  const char* split_env_at_entry = std::getenv("MLX_ROCM_HIPBLASLT_K_SPLIT");
  if (K == 8192 && split_env_at_entry != nullptr) {
    std::fprintf(
        stderr,
        "[gemm-k-split] env=%s requested=%d path=gemm-enter status=-1 "
        "algo=null ws_required=0 ws_granted=0 M=%d N=%d K=%d\n",
        split_env_at_entry,
        requested_split_k(),
        M,
        N,
        K);
  }
  if (std::getenv("MLX_ROCM_GEMM_IMPL_TRACE") != nullptr) {
    static std::set<std::string> seen;
    std::string kk = std::to_string(M) + "," + std::to_string(N) + "," +
        std::to_string(K) + "," + std::to_string((int)data_type);
    if (seen.insert(kk).second)
      std::fprintf(
          stderr,
          "[gemm-impl] M=%d N=%d K=%d dt=%d ta=%d tb=%d batch=%d bias=%d epi=%d\n",
          M,
          N,
          K,
          (int)data_type,
          (int)op_a,
          (int)op_b,
          batch_count,
          (int)(bias_ptr != nullptr),
          (int)epilogue_i);
  }

  // Discover this device's GEMM capability table on first use (prints once).
  GemmPrecision precision = preferred_gemm_precision(device_id);
  (void)precision;

  hipDataType scale_type = HIP_R_32F;
  int32_t trans_a_val = static_cast<int32_t>(op_a);
  int32_t trans_b_val = static_cast<int32_t>(op_b);

  static const bool no_epi =
      std::getenv("MLX_ROCM_NO_HIPBLASLT_EPILOGUE") != nullptr;
  hipblasLtEpilogue_t epilogue =
      static_cast<hipblasLtEpilogue_t>(no_epi ? 1 : epilogue_i);

  // Fast path: full pipeline cache (no bias). ~all train dense + MoE segment
  // GEMMs hit this after warm-up.
  static const bool no_pipe_cache =
      std::getenv("MLX_HIPBLASLT_NO_PIPE_CACHE") != nullptr;
  if (!no_pipe_cache && bias_ptr == nullptr &&
      epilogue == HIPBLASLT_EPILOGUE_DEFAULT) {
    GemmPipeKey pkey{
        M,
        N,
        K,
        lda,
        ldb,
        ldc,
        batch_count,
        static_cast<int>(data_type),
        trans_a_val,
        trans_b_val,
        device_id,
        static_cast<int>(epilogue),
        stride_a,
        stride_b,
        stride_c};
    GemmPipe* pipe = nullptr;
    {
      std::lock_guard<std::mutex> lock(g_pipe_mutex);
      auto it = g_pipe_cache.find(pkey);
      if (it != g_pipe_cache.end()) {
        pipe = &it->second;
      }
    }
    if (pipe) {
      size_t ws_needed = pipe->heuristic.workspaceSize;
      void* ws_ptr = nullptr;
      size_t ws_actual = 0;
      if (ws_needed > 0) {
        auto [p, s] = ensure_workspace(device_id, ws_needed);
        ws_ptr = p;
        ws_actual = s;
      }
      status = matmul_with_requested_split(
          handle,
          device_id,
          pipe->desc,
          alpha,
          a_ptr,
          pipe->layout_a,
          b_ptr,
          pipe->layout_b,
          beta,
          c_ptr,
          pipe->layout_c,
          c_ptr,
          pipe->layout_d,
          &pipe->heuristic.algo,
          ws_ptr,
          ws_actual,
          ws_needed,
          M,
          N,
          K,
          stream);
      if (status == HIPBLAS_STATUS_SUCCESS) {
        // A2 decision point (the pipe fast path): the chosen algo identity
        // + the workspace size actually granted, unconditional.
        {
          char ah[33];
          algo_hex_str(pipe->heuristic.algo, ah);
          std::fprintf(
              stderr,
              "[gemm-decide] M=%d N=%d K=%d dt=%d batch=%d path=pipe "
              "algo=%s ws_needed=%zu ws_granted=%zu ws_ptr=%s\n",
              M,
              N,
              K,
              (int)data_type,
              batch_count,
              ah,
              (size_t)ws_needed,
              ws_actual,
              ws_ptr ? "ok" : "null");
        }
        if (std::getenv("MLX_ROCM_DEQUANT_F32_PIN_DEBUG") != nullptr)
          std::cerr << "[pin-debug] PIPE-HIT M=" << M << " N=" << N
                    << " K=" << K << std::endl;
        return;
      }
      // A2 transition: the stale pipe entry is dropped and rebuilt below
      // (the pipe erase/rebuild).
      std::fprintf(
          stderr,
          "[gemm-pipe] STALE-ERASE M=%d N=%d K=%d dt=%d status=%d\n",
          M,
          N,
          K,
          (int)data_type,
          (int)status);
      // Stale/incompatible algo (common when bucketed NN algos were reused for
      // TN, or dims changed). Drop the pipe entry and rebuild below.
      {
        std::lock_guard<std::mutex> lock(g_pipe_mutex);
        auto it = g_pipe_cache.find(pkey);
        if (it != g_pipe_cache.end()) {
          (void)hipblasLtMatrixLayoutDestroy(it->second.layout_a);
          (void)hipblasLtMatrixLayoutDestroy(it->second.layout_b);
          (void)hipblasLtMatrixLayoutDestroy(it->second.layout_c);
          (void)hipblasLtMatrixLayoutDestroy(it->second.layout_d);
          (void)hipblasLtMatmulDescDestroy(it->second.desc);
          g_pipe_cache.erase(it);
        }
      }
    }
  }

  // --- Matrix layouts (column-major, as expected by BLAS) ---
  // A is (op_a == N) ? M x K : K x M  in column-major
  // B is (op_b == N) ? K x N : N x K  in column-major
  // C is M x N in column-major
  uint64_t a_rows = (op_a == HIPBLAS_OP_N) ? M : K;
  uint64_t a_cols = (op_a == HIPBLAS_OP_N) ? K : M;
  uint64_t b_rows = (op_b == HIPBLAS_OP_N) ? K : N;
  uint64_t b_cols = (op_b == HIPBLAS_OP_N) ? N : K;

  MatrixLayoutGuard layout_a, layout_b, layout_c, layout_d;

  status = hipblasLtMatrixLayoutCreate(
      &layout_a.layout, data_type, a_rows, a_cols, lda);
  if (status != HIPBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(
        "hipblasLtMatrixLayoutCreate(A) failed: " +
        std::to_string(static_cast<int>(status)));
  }

  status = hipblasLtMatrixLayoutCreate(
      &layout_b.layout, data_type, b_rows, b_cols, ldb);
  if (status != HIPBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(
        "hipblasLtMatrixLayoutCreate(B) failed: " +
        std::to_string(static_cast<int>(status)));
  }

  status = hipblasLtMatrixLayoutCreate(&layout_c.layout, data_type, M, N, ldc);
  if (status != HIPBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(
        "hipblasLtMatrixLayoutCreate(C) failed: " +
        std::to_string(static_cast<int>(status)));
  }

  // D has the same layout as C (in-place: D == C).
  status = hipblasLtMatrixLayoutCreate(&layout_d.layout, data_type, M, N, ldc);
  if (status != HIPBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(
        "hipblasLtMatrixLayoutCreate(D) failed: " +
        std::to_string(static_cast<int>(status)));
  }

  // Set batch attributes when doing strided batched GEMM.
  if (batch_count > 1) {
    int32_t bc = batch_count;
    hipblasLtMatrixLayoutSetAttribute(
        layout_a.layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
    hipblasLtMatrixLayoutSetAttribute(
        layout_a.layout,
        HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
        &stride_a,
        sizeof(stride_a));

    hipblasLtMatrixLayoutSetAttribute(
        layout_b.layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
    hipblasLtMatrixLayoutSetAttribute(
        layout_b.layout,
        HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
        &stride_b,
        sizeof(stride_b));

    hipblasLtMatrixLayoutSetAttribute(
        layout_c.layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
    hipblasLtMatrixLayoutSetAttribute(
        layout_c.layout,
        HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
        &stride_c,
        sizeof(stride_c));

    hipblasLtMatrixLayoutSetAttribute(
        layout_d.layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
    hipblasLtMatrixLayoutSetAttribute(
        layout_d.layout,
        HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
        &stride_c,
        sizeof(stride_c));
  }

  // --- Algorithm selection via heuristic ---
  PreferenceGuard pref_guard;
  status = hipblasLtMatmulPreferenceCreate(&pref_guard.pref);
  if (status != HIPBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(
        "hipblasLtMatmulPreferenceCreate failed: " +
        std::to_string(static_cast<int>(status)));
  }

  uint64_t max_ws = kMaxWorkspaceBytes;
  hipblasLtMatmulPreferenceSetAttribute(
      pref_guard.pref,
      HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
      &max_ws,
      sizeof(max_ws));

  // Request multiple algorithms for better occupancy/performance
  static constexpr int kMaxAlgos = 8;
  hipblasLtMatmulHeuristicResult_t heuristics[kMaxAlgos];
  int returned_algo_count = 0;

  MatmulDescGuard matmul_guard;
  status = hipblasLtMatmulDescCreate(
      &matmul_guard.desc, HIPBLAS_COMPUTE_32F, scale_type);
  if (status != HIPBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(
        "hipblasLtMatmulDescCreate failed: " +
        std::to_string(static_cast<int>(status)));
  }
  hipblasLtMatmulDescSetAttribute(
      matmul_guard.desc,
      HIPBLASLT_MATMUL_DESC_TRANSA,
      &trans_a_val,
      sizeof(trans_a_val));
  hipblasLtMatmulDescSetAttribute(
      matmul_guard.desc,
      HIPBLASLT_MATMUL_DESC_TRANSB,
      &trans_b_val,
      sizeof(trans_b_val));

  // Fused epilogue (bias / GELU / Swish). Bias vector length = D rows after the
  // col-major M/N swap → matches original row-major N (feature dim).
  // no_epi / epilogue already computed above for the pipe-cache fast path.
  if (!no_epi && bias_ptr != nullptr &&
      epilogue != HIPBLASLT_EPILOGUE_DEFAULT) {
    status = hipblasLtMatmulDescSetAttribute(
        matmul_guard.desc,
        HIPBLASLT_MATMUL_DESC_EPILOGUE,
        &epilogue,
        sizeof(epilogue));
    if (status != HIPBLAS_STATUS_SUCCESS) {
      throw std::runtime_error("hipblasLt set EPILOGUE failed");
    }
    status = hipblasLtMatmulDescSetAttribute(
        matmul_guard.desc,
        HIPBLASLT_MATMUL_DESC_BIAS_POINTER,
        &bias_ptr,
        sizeof(bias_ptr));
    if (status != HIPBLAS_STATUS_SUCCESS) {
      throw std::runtime_error("hipblasLt set BIAS_POINTER failed");
    }
    int32_t bias_dt = static_cast<int32_t>(data_type);
    status = hipblasLtMatmulDescSetAttribute(
        matmul_guard.desc,
        HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
        &bias_dt,
        sizeof(bias_dt));
    if (status != HIPBLAS_STATUS_SUCCESS) {
      throw std::runtime_error("hipblasLt set BIAS_DATA_TYPE failed");
    }
  } else if (
      !no_epi && bias_ptr == nullptr &&
      epilogue != HIPBLASLT_EPILOGUE_DEFAULT &&
      epilogue != HIPBLASLT_EPILOGUE_BIAS &&
      epilogue != HIPBLASLT_EPILOGUE_RELU_BIAS &&
      epilogue != HIPBLASLT_EPILOGUE_GELU_BIAS
#ifdef HIPBLASLT_EPILOGUE_SWISH_BIAS_EXT
      && epilogue != HIPBLASLT_EPILOGUE_SWISH_BIAS_EXT
#endif
#ifdef HIPBLASLT_EPILOGUE_SIGMOID_BIAS_EXT
      && epilogue != HIPBLASLT_EPILOGUE_SIGMOID_BIAS_EXT
#endif
  ) {
    // Act-only epilogues (GELU/SWISH/RELU/SIGMOID without bias).
    // Bias-fused EXT variants are excluded when the installed hipBLASLt
    // headers define them; older ROCm omits SIGMOID_BIAS_EXT entirely.
    status = hipblasLtMatmulDescSetAttribute(
        matmul_guard.desc,
        HIPBLASLT_MATMUL_DESC_EPILOGUE,
        &epilogue,
        sizeof(epilogue));
    if (status != HIPBLAS_STATUS_SUCCESS) {
      throw std::runtime_error("hipblasLt set act EPILOGUE failed");
    }
  }

  // Per-(shape,dtype,transpose,device,epilogue) algorithm cache. The chosen
  // heuristic result is reusable across calls with identical problem geometry,
  // so warm calls skip AlgoGetHeuristic — the dominant per-call cost for the
  // many small GEMMs in a forward pass.
  //
  // MoE gather_mm / SegmentedMM change M (or K) every step with routing.
  // Exact-M keys thrash this cache and re-run AlgoGetHeuristic on the host
  // (tens of ms per miss) — that shows up as ~70–80% GPU idle and sawtooth wall
  // tok/s (peaks ~11–12k when the cache is warm, mean ~5–6k when thrashing).
  // Bucket dims upward for the cache key only; the real matmul still uses the
  // exact layouts below. Algos selected for a nearby larger-or-equal size are
  // valid at launch (M/N/K live in the layout descriptors). Workspace is the
  // preallocated 32 MB pool, so a slightly larger bucket never under-allocates.
  // Kill-switch: MLX_HIPBLASLT_EXACT_CACHE=1 restores exact-size keys.
  auto gemm_dim_bucket = [](int x) -> int {
    if (x <= 0)
      return 0;
    if (x <= 16)
      return 16;
    if (x <= 32)
      return 32;
    if (x <= 48)
      return 48;
    if (x <= 64)
      return 64;
    if (x <= 96)
      return 96;
    if (x <= 128)
      return 128;
    if (x <= 192)
      return 192;
    if (x <= 256)
      return 256;
    if (x <= 384)
      return 384;
    if (x <= 512)
      return 512;
    if (x <= 768)
      return 768;
    if (x <= 1024)
      return 1024;
    if (x <= 1536)
      return 1536;
    if (x <= 2048)
      return 2048;
    if (x <= 3072)
      return 3072;
    if (x <= 4096)
      return 4096;
    if (x <= 6144)
      return 6144;
    if (x <= 8192)
      return 8192;
    return ((x + 1023) / 1024) * 1024;
  };
  // Bucket NN only. Transpose (TN/NT/TT) heuristics are NOT portable across
  // nearby sizes — reusing a bucketed algo under train caused
  // hipblasLtMatmul status 3 (INVALID_VALUE) for MoE VJP TN GEMMs.
  // Force exact keys for any transpose; NN keeps bucketing for MoE thrash.
  static const bool exact_cache =
      std::getenv("MLX_HIPBLASLT_EXACT_CACHE") != nullptr;
  const bool has_transpose = (op_a != HIPBLAS_OP_N) || (op_b != HIPBLAS_OP_N);
  const bool use_exact = exact_cache || has_transpose;
  const int cache_M = use_exact ? M : gemm_dim_bucket(M);
  const int cache_N = use_exact ? N : gemm_dim_bucket(N);
  const int cache_K = use_exact ? K : gemm_dim_bucket(K);

  struct AlgoKey {
    int M, N, K, batch, dt, ta, tb, dev, epi;
    bool operator==(const AlgoKey& o) const {
      return M == o.M && N == o.N && K == o.K && batch == o.batch &&
          dt == o.dt && ta == o.ta && tb == o.tb && dev == o.dev &&
          epi == o.epi;
    }
  };
  struct AlgoKeyHash {
    size_t operator()(const AlgoKey& k) const {
      size_t h = 1469598103934665603ULL;
      for (int v : {k.M, k.N, k.K, k.batch, k.dt, k.ta, k.tb, k.dev, k.epi}) {
        h = (h ^ static_cast<size_t>(v)) * 1099511628211ULL;
      }
      return h;
    }
  };
  static std::mutex algo_mutex;
  static std::
      unordered_map<AlgoKey, hipblasLtMatmulHeuristicResult_t, AlgoKeyHash>
          algo_cache;

  AlgoKey key{
      cache_M,
      cache_N,
      cache_K,
      batch_count,
      static_cast<int>(data_type),
      trans_a_val,
      trans_b_val,
      device_id,
      static_cast<int>(epilogue)};
  hipblasLtMatmulHeuristicResult_t heuristic;
  bool cache_hit = false;
  {
    std::lock_guard<std::mutex> lock(algo_mutex);
    auto cached = algo_cache.find(key);
    if (cached != algo_cache.end()) {
      heuristic = cached->second;
      cache_hit = true;
    }
  }

  // Pin-first (12-12 first-call setup lever, op call-out 19:3xZ): the pin (b)
  // replaces the per-shape heuristic for the applicable dtypes (f32/bf16,
  // batch=1, no bias, default epi) - the per-shape query is wasted host work
  // (196 shapes x ~1.8ms = the 353ms first-call delta, the 12-12 microbench:
  // the 4 forwards carry identical GPU work, the delta is host-side). When
  // the pin applies and is not invalid for this shape, use it directly and
  // skip the query; a pin failure records the shape invalid and falls through
  // to the fresh-exact heuristic (the retry path). The pin's ws is the
  // canonical-shape max (>= the per-shape ws).
  bool pin_first = false;
  {
    const int ps = pin_dtype_slot(data_type);
    if (dequant_f32_pin_enabled() && ps >= 0 && batch_count == 1 &&
        bias_ptr == nullptr && epilogue == HIPBLASLT_EPILOGUE_DEFAULT) {
      const uint64_t pk =
          dequant_pin_key(M, N, K) ^ (static_cast<uint64_t>(ps + 1) << 60);
      bool invalid = false;
      {
        std::lock_guard<std::mutex> lock(g_pin_mutex);
        invalid = g_pin_invalid.find(pk) != g_pin_invalid.end();
      }
      if (!invalid) {
        const PinnedGemmAlgo* p = get_pinned_gemm_algo(handle, data_type);
        if (p != nullptr) {
          heuristic.algo = p->algo;
          heuristic.workspaceSize = p->workspaceSize;
          pin_first = true;
          cache_hit = true; // skip the per-shape query
        }
      }
    }
  }

  if (!cache_hit) {
    if (K == 8192 && std::getenv("MLX_ROCM_HIPBLASLT_K_SPLIT") != nullptr) {
      std::fprintf(
          stderr,
          "[gemm-k-split] env=%s requested=%d path=before-heuristic "
          "status=-1 algo=null ws_required=0 ws_granted=0 M=%d N=%d K=%d\n",
          std::getenv("MLX_ROCM_HIPBLASLT_K_SPLIT"),
          requested_split_k(),
          M,
          N,
          K);
    }
    status = hipblasLtMatmulAlgoGetHeuristic(
        handle,
        matmul_guard.desc,
        layout_a.layout,
        layout_b.layout,
        layout_c.layout,
        layout_d.layout,
        pref_guard.pref,
        kMaxAlgos,
        heuristics,
        &returned_algo_count);

    if (status != HIPBLAS_STATUS_SUCCESS || returned_algo_count == 0) {
      throw std::runtime_error(
          "hipblasLtMatmulAlgoGetHeuristic failed (status=" +
          std::to_string(static_cast<int>(status)) +
          ", returned=" + std::to_string(returned_algo_count) + ")");
    }

    int best_algo_idx = 0;

    // Auto-tuning: benchmark all algorithms to find the fastest for each shape.
    // Disabled by default — for quantized models the GEMM path is rarely used
    // and the tuning overhead causes warm prompt regression.
    // Enable with MLX_ROCM_HIPBLASLT_TUNE=1 for non-quantized models.
    static bool do_tune = std::getenv("MLX_ROCM_HIPBLASLT_TUNE") != nullptr;
    const int requested_k_split = requested_split_k();
    if (requested_k_split > 0) {
      std::fprintf(
          stderr,
          "[gemm-k-split] requested=%d M=%d N=%d K=%d\n",
          requested_k_split,
          M,
          N,
          K);
    }

    if (do_tune && returned_algo_count > 1) {
      double best_time = 1e30;
      for (int algo_idx = 0; algo_idx < returned_algo_count; algo_idx++) {
        size_t ws_need = heuristics[algo_idx].workspaceSize;
        void* ws_p = nullptr;
        size_t ws_s = 0;
        if (ws_need > 0) {
          auto [p, s] = ensure_workspace(device_id, ws_need);
          ws_p = p;
          ws_s = s;
          if (!ws_p)
            continue;
        }

        // Warm-up
        (void)hipblasLtMatmul(
            handle,
            matmul_guard.desc,
            alpha,
            a_ptr,
            layout_a.layout,
            b_ptr,
            layout_b.layout,
            beta,
            c_ptr,
            layout_c.layout,
            c_ptr,
            layout_d.layout,
            &heuristics[algo_idx].algo,
            ws_p,
            ws_s,
            stream);
        (void)hipStreamSynchronize(stream);

        // Timed run
        hipEvent_t start_ev, stop_ev;
        (void)hipEventCreate(&start_ev);
        (void)hipEventCreate(&stop_ev);
        (void)hipEventRecord(start_ev, stream);

        static constexpr int kBenchIters = 3;
        for (int r = 0; r < kBenchIters; r++) {
          (void)hipblasLtMatmul(
              handle,
              matmul_guard.desc,
              alpha,
              a_ptr,
              layout_a.layout,
              b_ptr,
              layout_b.layout,
              beta,
              c_ptr,
              layout_c.layout,
              c_ptr,
              layout_d.layout,
              &heuristics[algo_idx].algo,
              ws_p,
              ws_s,
              stream);
        }

        (void)hipEventRecord(stop_ev, stream);
        (void)hipStreamSynchronize(stream);
        float ms = 0;
        (void)hipEventElapsedTime(&ms, start_ev, stop_ev);
        (void)hipEventDestroy(start_ev);
        (void)hipEventDestroy(stop_ev);

        double avg = ms / kBenchIters;
        if (avg < best_time) {
          best_time = avg;
          best_algo_idx = algo_idx;
        }
      }
    }

    heuristic = heuristics[best_algo_idx];
    {
      std::lock_guard<std::mutex> lock(algo_mutex);
      algo_cache[key] = heuristic;
    }
  }

  // (b) pin injection: same tiling for every M (see block above). The pipe
  // fast path already carries the pin baked in at build time; the slow path
  // resolves it here.
  if (std::getenv("MLX_ROCM_DEQUANT_F32_PIN_DEBUG") != nullptr &&
      (data_type == HIP_R_32F || data_type == HIP_R_16BF)) {
    std::cerr << "[pin-debug] INJECT-POINT M=" << M << " N=" << N << " K=" << K
              << " dt=" << (int)data_type << " batch=" << batch_count
              << " bias=" << (bias_ptr != nullptr) << " epi=" << (int)epilogue
              << " DEFAULT=" << (int)HIPBLASLT_EPILOGUE_DEFAULT
              << " enabled=" << dequant_f32_pin_enabled() << std::endl;
  }
  hipblasLtMatmulHeuristicResult_t heuristic_orig = heuristic;
  bool pin_used = false;
  const int pin_slot = pin_dtype_slot(data_type);
  if (dequant_f32_pin_enabled() && pin_slot >= 0 && batch_count == 1 &&
      bias_ptr == nullptr && epilogue == HIPBLASLT_EPILOGUE_DEFAULT) {
    const uint64_t pk =
        dequant_pin_key(M, N, K) ^ (static_cast<uint64_t>(pin_slot + 1) << 60);
    bool invalid = false;
    {
      std::lock_guard<std::mutex> lock(g_pin_mutex);
      invalid = g_pin_invalid.find(pk) != g_pin_invalid.end();
    }
    if (!invalid) {
      const PinnedGemmAlgo* p = get_pinned_gemm_algo(handle, data_type);
      if (p != nullptr) {
        if (std::getenv("MLX_ROCM_DEQUANT_F32_PIN_DEBUG") != nullptr) {
          std::cerr << "[pin-debug] APPLIED M=" << M << " N=" << N << " K=" << K
                    << " dt=" << (int)data_type
                    << " pin_algo0=" << (p->algo.data[0])
                    << " heuristic_algo0=" << (heuristics[0].algo.data[0])
                    << std::endl;
        }
        heuristic.algo = p->algo;
        heuristic.workspaceSize =
            std::max(heuristic.workspaceSize, p->workspaceSize);
        pin_used = true;
      } else if (std::getenv("MLX_ROCM_DEQUANT_F32_PIN_DEBUG") != nullptr) {
        std::cerr << "[pin-debug] pin fetch failed (M=" << M << ",N=" << N
                  << ",K=" << K << ") - heuristic" << std::endl;
      }
    }
  }

  // --- Workspace allocation ---
  size_t ws_needed = heuristic.workspaceSize;
  void* ws_ptr = nullptr;
  size_t ws_actual = 0;
  if (ws_needed > 0) {
    auto [p, s] = ensure_workspace(device_id, ws_needed);
    ws_ptr = p;
    ws_actual = s;
    if (ws_ptr == nullptr && ws_needed > 0) {
      throw std::runtime_error(
          "hipBLASLt: failed to allocate workspace of " +
          std::to_string(ws_needed) + " bytes");
    }
  }

  // Promote this miss into the persistent pipe cache (no-bias default epi
  // only). Steal ownership from RAII guards so layouts/desc outlive this call.
  hipblasLtMatrixLayout_t use_la = layout_a.layout;
  hipblasLtMatrixLayout_t use_lb = layout_b.layout;
  hipblasLtMatrixLayout_t use_lc = layout_c.layout;
  hipblasLtMatrixLayout_t use_ld = layout_d.layout;
  hipblasLtMatmulDesc_t use_desc = matmul_guard.desc;
  if (!no_pipe_cache && bias_ptr == nullptr &&
      epilogue == HIPBLASLT_EPILOGUE_DEFAULT) {
    GemmPipeKey pkey{
        M,
        N,
        K,
        lda,
        ldb,
        ldc,
        batch_count,
        static_cast<int>(data_type),
        trans_a_val,
        trans_b_val,
        device_id,
        static_cast<int>(epilogue),
        stride_a,
        stride_b,
        stride_c};
    GemmPipe entry;
    entry.layout_a = layout_a.layout;
    entry.layout_b = layout_b.layout;
    entry.layout_c = layout_c.layout;
    entry.layout_d = layout_d.layout;
    entry.desc = matmul_guard.desc;
    entry.heuristic = heuristic;
    layout_a.layout = nullptr;
    layout_b.layout = nullptr;
    layout_c.layout = nullptr;
    layout_d.layout = nullptr;
    matmul_guard.desc = nullptr;
    use_la = entry.layout_a;
    use_lb = entry.layout_b;
    use_lc = entry.layout_c;
    use_ld = entry.layout_d;
    use_desc = entry.desc;
    std::lock_guard<std::mutex> lock(g_pipe_mutex);
    // Another thread may have filled the same key; prefer existing, free ours.
    auto [it, inserted] = g_pipe_cache.emplace(pkey, entry);
    if (inserted) {
      // A2 transition: the pipe entry is rebuilt (the pipe fill).
      std::fprintf(
          stderr,
          "[gemm-pipe] FILL M=%d N=%d K=%d dt=%d\n",
          M,
          N,
          K,
          (int)data_type);
    }
    if (!inserted) {
      (void)hipblasLtMatrixLayoutDestroy(entry.layout_a);
      (void)hipblasLtMatrixLayoutDestroy(entry.layout_b);
      (void)hipblasLtMatrixLayoutDestroy(entry.layout_c);
      (void)hipblasLtMatrixLayoutDestroy(entry.layout_d);
      (void)hipblasLtMatmulDescDestroy(entry.desc);
      use_la = it->second.layout_a;
      use_lb = it->second.layout_b;
      use_lc = it->second.layout_c;
      use_ld = it->second.layout_d;
      use_desc = it->second.desc;
      heuristic = it->second.heuristic;
    }
  }

  // A2 decision point (the main path): the chosen algo identity + the
  // workspace size actually granted, unconditional. The path label names the
  // resolution that produced the algo (pin_first > pin > cache > the fresh
  // per-shape heuristic).
  {
    const char* path = pin_first
        ? "pin_first"
        : (pin_used ? "pin" : (cache_hit ? "cache" : "heuristic"));
    char ah[33];
    algo_hex_str(heuristic.algo, ah);
    std::fprintf(
        stderr,
        "[gemm-decide] M=%d N=%d K=%d dt=%d batch=%d path=%s algo=%s "
        "ws_needed=%zu ws_granted=%zu ws_ptr=%s\n",
        M,
        N,
        K,
        (int)data_type,
        batch_count,
        path,
        ah,
        (size_t)ws_needed,
        ws_actual,
        ws_ptr ? "ok" : "null");
  }

  // --- Execute the matmul ---
  status = matmul_with_requested_split(
      handle,
      device_id,
      use_desc,
      alpha,
      a_ptr,
      use_la,
      b_ptr,
      use_lb,
      beta,
      c_ptr,
      use_lc,
      c_ptr, // D == C (in-place)
      use_ld,
      &heuristic.algo,
      ws_ptr,
      ws_actual,
      ws_needed,
      M,
      N,
      K,
      stream);

  // One retry with a fresh exact-size heuristic if the cached algo is bad
  // (bucketed NN hit used on a slightly different geometry); pin-invalid
  // shapes fall back to their own heuristic (first retry) instead.
  if (status != HIPBLAS_STATUS_SUCCESS &&
      (cache_hit || pin_used || pin_first)) {
    if (pin_used || pin_first) {
      {
        std::lock_guard<std::mutex> lock(g_pin_mutex);
        g_pin_invalid.insert(
            dequant_pin_key(M, N, K) ^
            (static_cast<uint64_t>(pin_slot + 1) << 60));
      }
      // A2 transition: the matmul non-SUCCESS + the pin-invalid insert
      // (the process-wide sticky insert under g_pin_mutex).
      std::fprintf(
          stderr,
          "[gemm-retry] MATMUL-FAIL status=%d M=%d N=%d K=%d dt=%d "
          "pin_used=%d pin_first=%d cache_hit=%d -> PIN-INVALID-INSERT\n",
          (int)status,
          M,
          N,
          K,
          (int)data_type,
          (int)pin_used,
          (int)pin_first,
          (int)cache_hit);
      // The pin was injected over a queried per-shape pick - retry with the
      // per-shape pick (heuristic_orig). The pin_first case has no per-shape
      // pick (the query was skipped) - it falls through to the fresh-exact
      // heuristic below.
      if (pin_used && !pin_first) {
        heuristic = heuristic_orig;
        status = hipblasLtMatmul(
            handle,
            use_desc,
            alpha,
            a_ptr,
            use_la,
            b_ptr,
            use_lb,
            beta,
            c_ptr,
            use_lc,
            c_ptr,
            use_ld,
            &heuristic.algo,
            ws_ptr,
            ws_actual,
            stream);
        if (status == HIPBLAS_STATUS_SUCCESS) {
          return;
        }
      }
    }
    {
      std::lock_guard<std::mutex> lock(algo_mutex);
      algo_cache.erase(key);
    }
    status = hipblasLtMatmulAlgoGetHeuristic(
        handle,
        use_desc,
        use_la,
        use_lb,
        use_lc,
        use_ld,
        pref_guard.pref,
        kMaxAlgos,
        heuristics,
        &returned_algo_count);
    if (status == HIPBLAS_STATUS_SUCCESS && returned_algo_count > 0) {
      heuristic = heuristics[0];
      // A2 transition: the fresh-exact heuristic (the reroute event - the
      // cached algo was bad, a new per-shape query picks the algo that
      // actually runs; the identity is the candidate-1 observable).
      {
        char ah[33];
        algo_hex_str(heuristic.algo, ah);
        std::fprintf(
            stderr,
            "[gemm-retry] FRESH-HEURISTIC M=%d N=%d K=%d dt=%d algo=%s "
            "ws=%zu\n",
            M,
            N,
            K,
            (int)data_type,
            ah,
            (size_t)heuristic.workspaceSize);
      }
      {
        std::lock_guard<std::mutex> lock(algo_mutex);
        // Store under exact dims so TN never reuses a neighbor's algo.
        AlgoKey exact_key{
            M,
            N,
            K,
            batch_count,
            static_cast<int>(data_type),
            trans_a_val,
            trans_b_val,
            device_id,
            static_cast<int>(epilogue)};
        algo_cache[exact_key] = heuristic;
      }
      size_t ws2 = heuristic.workspaceSize;
      void* wp2 = nullptr;
      size_t ws2a = 0;
      if (ws2 > 0) {
        auto [p, s] = ensure_workspace(device_id, ws2);
        wp2 = p;
        ws2a = s;
      }
      status = hipblasLtMatmul(
          handle,
          use_desc,
          alpha,
          a_ptr,
          use_la,
          b_ptr,
          use_lb,
          beta,
          c_ptr,
          use_lc,
          c_ptr,
          use_ld,
          &heuristic.algo,
          wp2,
          ws2a,
          stream);
    }
  }

  if (status != HIPBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(
        "hipblasLtMatmul failed: " + std::to_string(static_cast<int>(status)) +
        " MNK=" + std::to_string(M) + "," + std::to_string(N) + "," +
        std::to_string(K) + " lda/b/c=" + std::to_string(lda) + "," +
        std::to_string(ldb) + "," + std::to_string(ldc) +
        " op=" + std::to_string(static_cast<int>(op_a)) + "," +
        std::to_string(static_cast<int>(op_b)) +
        " batch=" + std::to_string(batch_count));
  }
}

} // namespace

bool is_hipblaslt_available() {
  // Diagnostic: force the rocBLAS path everywhere to test whether rocBLAS bf16
  // GEMM is numerically correct for this model.
  static const bool g_force_rocblas =
      std::getenv("MLX_NO_HIPBLASLT") != nullptr;
  if (g_force_rocblas)
    return false;
  // When automatic HIP-graph batching is on, the GEMM is graph-split and run
  // immediately, but hipBLASLt's lazy hipblasLtCreate / AlgoGetHeuristic /
  // workspace hipMalloc are non-capturable and abort the process if the stream
  // is mid-graph. rocBLAS is graph-safe here, so force it whenever graphs are
  // enabled. (rocBLAS == hipBLASLt speed at decode, so this costs nothing.)
  if (use_hip_graphs())
    return false;
  // hipBLASLt's lazy init is non-capturable; force rocBLAS during any capture.
  if (stream_capturing())
    return false;
  int device_id = 0;
  (void)hipGetDevice(&device_id);
  auto& state = get_state(device_id);
  if (!state.initialized) {
    std::lock_guard<std::mutex> lock(state.mutex);
    init_handle(state, device_id);
  }
  return state.available;
}

void hipblaslt_gemm_ptrs(
    CommandEncoder& encoder,
    bool transpose_a,
    bool transpose_b,
    int M,
    int N,
    int K,
    float alpha,
    const void* a_ptr,
    int lda,
    const void* b_ptr,
    int ldb,
    float beta,
    void* c_ptr,
    int ldc,
    Dtype dtype) {
  int device_id = encoder.device().hip_device();
  hipblasLtHandle_t handle = get_handle(device_id);
  hipDataType hip_dtype = to_hipblaslt_dtype(dtype);

  // hipBLASLt uses column-major layout. MLX stores row-major, so we swap A
  // and B and compute C^T = B^T * A^T, just like the rocBLAS path.
  hipblasOperation_t op_a = to_hipblas_op(transpose_b);
  hipblasOperation_t op_b = to_hipblas_op(transpose_a);

  // hipBLASLt may retain host alpha/beta pointers until the stream kernel
  // finishes. Never pass addresses of [=]-captured stack floats — under a
  // full train graph those die before the launch runs (status 3 INVALID).
  // Process-lifetime constants for the common scales (same as
  // rowmajor_on_stream).
  const float* alpha_p;
  const float* beta_p;
  if (alpha == 1.0f && beta == 0.0f) {
    static const float kOne = 1.0f, kZero = 0.0f;
    alpha_p = &kOne;
    beta_p = &kZero;
  } else if (alpha == 1.0f && beta == 1.0f) {
    static const float kOne = 1.0f;
    alpha_p = &kOne;
    beta_p = &kOne;
  } else {
    // Rare scales: leak a stable pair (MoE uses only 1/0 and 1/1).
    float* p = new float[2]{alpha, beta};
    alpha_p = &p[0];
    beta_p = &p[1];
  }

  encoder.launch_kernel([=](hipStream_t stream) {
    hipblaslt_gemm_impl(
        handle,
        device_id,
        op_a,
        op_b,
        N, // swap M/N for col-major trick
        M,
        K,
        alpha_p,
        b_ptr, // swap A/B
        ldb,
        0,
        a_ptr,
        lda,
        0,
        beta_p,
        c_ptr,
        ldc,
        0,
        1,
        hip_dtype,
        stream);
  });
}

void hipblaslt_gemm_rowmajor_on_stream(
    hipStream_t stream,
    int device_id,
    bool transpose_a,
    bool transpose_b,
    int M,
    int N,
    int K,
    float alpha,
    const void* a_ptr,
    int lda,
    const void* b_ptr,
    int ldb,
    float beta,
    void* c_ptr,
    int ldc,
    Dtype dtype) {
  hipblasLtHandle_t handle = get_handle(device_id);
  hipDataType hip_dtype = to_hipblaslt_dtype(dtype);
  hipblasOperation_t op_a = to_hipblas_op(transpose_b);
  hipblasOperation_t op_b = to_hipblas_op(transpose_a);
  // hipBLASLt may keep host alpha/beta pointers until the stream kernel
  // completes. Use process-lifetime constants for the common 1/0 case; heap
  // a pair only for unusual scales (leaked deliberately — rare).
  const float* a_ptr_s;
  const float* b_ptr_s;
  if (alpha == 1.0f && beta == 0.0f) {
    static const float kOne = 1.0f;
    static const float kZero = 0.0f;
    a_ptr_s = &kOne;
    b_ptr_s = &kZero;
  } else if (alpha == 1.0f && beta == 1.0f) {
    static const float kOne = 1.0f;
    a_ptr_s = &kOne;
    b_ptr_s = &kOne;
  } else {
    // Rare path: leak a stable pair (MoE async always uses 1/0).
    float* p = new float[2]{alpha, beta};
    a_ptr_s = &p[0];
    b_ptr_s = &p[1];
  }
  hipblaslt_gemm_impl(
      handle,
      device_id,
      op_a,
      op_b,
      N,
      M,
      K,
      a_ptr_s,
      b_ptr,
      ldb,
      0,
      a_ptr,
      lda,
      0,
      b_ptr_s,
      c_ptr,
      ldc,
      0,
      1,
      hip_dtype,
      stream);
}

void hipblaslt_gemm(
    CommandEncoder& encoder,
    bool transpose_a,
    bool transpose_b,
    int M,
    int N,
    int K,
    float alpha,
    const array& a,
    int lda,
    const array& b,
    int ldb,
    float beta,
    array& c,
    int ldc,
    Dtype dtype) {
  hipblaslt_gemm_epilogue(
      encoder,
      transpose_a,
      transpose_b,
      M,
      N,
      K,
      alpha,
      a,
      lda,
      b,
      ldb,
      beta,
      c,
      ldc,
      dtype,
      /*bias=*/nullptr,
      /*epilogue=*/1);
}

void hipblaslt_gemm_epilogue(
    CommandEncoder& encoder,
    bool transpose_a,
    bool transpose_b,
    int M,
    int N,
    int K,
    float alpha,
    const array& a,
    int lda,
    const array& b,
    int ldb,
    float beta,
    array& c,
    int ldc,
    Dtype dtype,
    const array* bias,
    int epilogue) {
  int device_id = encoder.device().hip_device();
  hipblasLtHandle_t handle = get_handle(device_id);
  hipDataType hip_dtype = to_hipblaslt_dtype(dtype);

  // hipBLASLt uses column-major layout. MLX stores row-major, so we swap A
  // and B and compute C^T = B^T * A^T, just like the rocBLAS path.
  hipblasOperation_t op_a = to_hipblas_op(transpose_b);
  hipblasOperation_t op_b = to_hipblas_op(transpose_a);

  static const bool kGemmDebug = std::getenv("MLX_ROCM_GEMM_DEBUG") != nullptr;
  if (kGemmDebug) {
    fprintf(
        stderr,
        "[hipBLASLt] M=%d N=%d K=%d ta=%d tb=%d epi=%d bias=%d\n",
        M,
        N,
        K,
        (int)transpose_a,
        (int)transpose_b,
        epilogue,
        bias != nullptr);
  }

  const void* a_ptr = gpu_ptr<void>(a);
  const void* b_ptr = gpu_ptr<void>(b);
  void* c_ptr = gpu_ptr<void>(c);
  const void* bias_ptr = bias ? gpu_ptr<void>(*bias) : nullptr;

  // Graph dep bookkeeping (no-op when HIP graphs are off). Bias is an extra
  // read that the DEFAULT GEMM path does not register.
  encoder.set_input_array(a);
  encoder.set_input_array(b);
  if (bias) {
    encoder.set_input_array(*bias);
  }
  encoder.set_output_array(c);

  encoder.launch_kernel([=, &encoder](hipStream_t stream) {
    (void)encoder;
    hipblaslt_gemm_impl(
        handle,
        device_id,
        op_a,
        op_b,
        N, // swap M/N for col-major trick
        M,
        K,
        &alpha,
        b_ptr, // swap A/B
        ldb,
        0,
        a_ptr,
        lda,
        0,
        &beta,
        c_ptr,
        ldc,
        0,
        1,
        hip_dtype,
        stream,
        bias_ptr,
        epilogue);
  });
}

void hipblaslt_gemm_batched(
    CommandEncoder& encoder,
    bool transpose_a,
    bool transpose_b,
    int M,
    int N,
    int K,
    float alpha,
    const array& a,
    int lda,
    int64_t stride_a,
    const array& b,
    int ldb,
    int64_t stride_b,
    float beta,
    array& c,
    int ldc,
    int64_t stride_c,
    int batch_count,
    Dtype dtype) {
  int device_id = encoder.device().hip_device();
  hipblasLtHandle_t handle = get_handle(device_id);
  hipDataType hip_dtype = to_hipblaslt_dtype(dtype);

  // Same column-major swap as above.
  hipblasOperation_t op_a = to_hipblas_op(transpose_b);
  hipblasOperation_t op_b = to_hipblas_op(transpose_a);

  const void* a_ptr = gpu_ptr<void>(a);
  const void* b_ptr = gpu_ptr<void>(b);
  void* c_ptr = gpu_ptr<void>(c);

  encoder.launch_kernel([=, &encoder](hipStream_t stream) {
    hipblaslt_gemm_impl(
        handle,
        device_id,
        op_a,
        op_b,
        N,
        M,
        K,
        &alpha,
        b_ptr,
        ldb,
        stride_b, // swapped: was b, now is "A" in col-major
        a_ptr,
        lda,
        stride_a, // swapped: was a, now is "B" in col-major
        &beta,
        c_ptr,
        ldc,
        stride_c,
        batch_count,
        hip_dtype,
        stream);
  });
}

void hipblaslt_gemm_raw(
    hipStream_t stream,
    int op_a,
    int op_b,
    int M,
    int N,
    int K,
    const float* alpha,
    const void* a_ptr,
    int lda,
    const void* b_ptr,
    int ldb,
    const float* beta,
    void* c_ptr,
    int ldc,
    int data_type_hint,
    int /*compute_type_hint*/) {
  int device_id = 0;
  (void)hipGetDevice(&device_id);
  hipblasLtHandle_t handle = get_handle(device_id);

  // Map data_type_hint: 1=fp16, 2=bf16, 3=fp32
  hipDataType hip_dtype;
  switch (data_type_hint) {
    case 1:
      hip_dtype = HIP_R_16F;
      break;
    case 2:
      hip_dtype = HIP_R_16BF;
      break;
    default:
      hip_dtype = HIP_R_32F;
      break;
  }

  hipblaslt_gemm_impl(
      handle,
      device_id,
      static_cast<hipblasOperation_t>(op_a),
      static_cast<hipblasOperation_t>(op_b),
      M,
      N,
      K,
      alpha,
      a_ptr,
      lda,
      0,
      b_ptr,
      ldb,
      0,
      beta,
      c_ptr,
      ldc,
      0,
      1, // batch_count
      hip_dtype,
      stream);
}

// Static fp8 algo map (12-12 first-call setup lever, op call-out 19:3xZ):
// the per-shape heuristic top pick frozen as compile-time constants (the PR
// #8 choice-map pattern). The first-call per-shape query (16 candidates,
// ~1-2ms) is the first-call delta on the fp8 faces (gemma4/nemotron/qwen35);
// the frozen top pick removes it (deterministic by construction, the c9f469b
// top-pick pattern). A miss = the runtime query (the current path). The
// table is populated by the 12-12 harvest (the MLX_ROCM_ALGO_TRACE pass).
struct Fp8AlgoMapEntry {
  int M, N, K, dev;
  // The FULL hipblasLtMatmulHeuristicResult_t (56 bytes, the
  // /usr/include/hipblaslt/hipblaslt.h layout: algo{data[16],
  // max_workspace_bytes}, workspaceSize, state, wavesCount, reserved[4]).
  // The 12-13 segfault (gauntlet A/B, repro-2, the 0x2f0 null deref in
  // libhipblaslt): the Tensile host init reads the algo struct BEYOND
  // data[16] (the reserved/wavesCount fields) - a partial copy (the
  // build #4/5 form) fails the "Could not initialize Tensile host:
  // unordered_map::at" lookup; the full struct is the runtime path's
  // res[0] verbatim. The single-process probe (algo-probe3) isolates it:
  // full copy passes the host check, the partial copy fails.
  uint8_t result[56];
};
static const Fp8AlgoMapEntry kFp8AlgoMap[] = {
    // the placeholder (dev=-1 never matches) keeps the array non-empty;
    // the 12-13 re-harvest (the generate_step path, the model-level M)
    // collected
    // 69 full-struct top picks, but the probe-4 side-by-side (the same (M,N,K)
    // key, the same process library) shows the top pick is NOT stable across
    // processes (the harvest 0x...0625 vs the probe 0x...0265 in data[0..3])
    // and the frozen ID fails the Tensile host init in the fresh process
    // ("Could not initialize Tensile host: unordered_map::at", the 12-13
    // segfault at 0x2f0): the algo struct is not portable across processes
    // (the Tensile backend). The cross-process freeze is void; the runtime
    // query (the c9f469b path) is the fp8 route's algo source. The lever keeps
    // the dequant pin-first (the 196-shape query delta removed) + the prefill
    // choice map; the fp8 faces carry the per-shape query residual (~1.8ms x
    // 11 shapes on the first call, the algo_cache warms it for the rest).
    {0, 0, 0, -1, {0}},
};

bool device_has_fp8_gemm(int device_id) {
  return gemm_caps(device_id).fp8_e4m3;
}

void hipblaslt_gemm_fp8_raw(
    hipStream_t stream,
    int op_a,
    int op_b,
    int M,
    int N,
    int K,
    const void* a_ptr,
    int lda,
    const void* b_ptr,
    int ldb,
    void* c_ptr,
    int ldc,
    const float* a_scale,
    const float* b_scale) {
  int device_id = 0;
  (void)hipGetDevice(&device_id);
  hipblasLtHandle_t handle = get_handle(device_id);

  MatmulDescGuard desc_guard;
  if (hipblasLtMatmulDescCreate(
          &desc_guard.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F) !=
      HIPBLAS_STATUS_SUCCESS) {
    throw std::runtime_error("fp8 GEMM: descriptor create failed");
  }
  int32_t ta = op_a, tb = op_b;
  hipblasLtMatmulDescSetAttribute(
      desc_guard.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  hipblasLtMatmulDescSetAttribute(
      desc_guard.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  hipblasLtMatmulDescSetAttribute(
      desc_guard.desc,
      HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER,
      &a_scale,
      sizeof(a_scale));
  hipblasLtMatmulDescSetAttribute(
      desc_guard.desc,
      HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER,
      &b_scale,
      sizeof(b_scale));

  hipblasOperation_t oa = static_cast<hipblasOperation_t>(op_a);
  hipblasOperation_t ob = static_cast<hipblasOperation_t>(op_b);
  uint64_t a_rows = (oa == HIPBLAS_OP_N) ? M : K;
  uint64_t a_cols = (oa == HIPBLAS_OP_N) ? K : M;
  uint64_t b_rows = (ob == HIPBLAS_OP_N) ? K : N;
  uint64_t b_cols = (ob == HIPBLAS_OP_N) ? N : K;
  MatrixLayoutGuard la, lb, lc, ld;
  hipblasLtMatrixLayoutCreate(&la.layout, HIP_R_8F_E4M3, a_rows, a_cols, lda);
  hipblasLtMatrixLayoutCreate(&lb.layout, HIP_R_8F_E4M3, b_rows, b_cols, ldb);
  hipblasLtMatrixLayoutCreate(&lc.layout, HIP_R_16BF, M, N, ldc);
  hipblasLtMatrixLayoutCreate(&ld.layout, HIP_R_16BF, M, N, ldc);

  PreferenceGuard pref_guard;
  hipblasLtMatmulPreferenceCreate(&pref_guard.pref);
  uint64_t max_ws = kMaxWorkspaceBytes;
  hipblasLtMatmulPreferenceSetAttribute(
      pref_guard.pref,
      HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
      &max_ws,
      sizeof(max_ws));

  // Best algorithm per (shape, device), tuned once. hipBLASLt's heuristic
  // top-pick is poor for fp8; timing all candidates on the first call and
  // caching the winner is worth the one-time cost (shapes repeat every layer).
  struct Key {
    int M, N, K, dev;
    bool operator==(const Key& o) const {
      return M == o.M && N == o.N && K == o.K && dev == o.dev;
    }
  };
  struct KeyHash {
    size_t operator()(const Key& k) const {
      size_t h = 1469598103934665603ULL;
      for (int v : {k.M, k.N, k.K, k.dev}) {
        h = (h ^ static_cast<size_t>(v)) * 1099511628211ULL;
      }
      return h;
    }
  };
  static std::mutex mtx;
  static std::unordered_map<Key, hipblasLtMatmulHeuristicResult_t, KeyHash>
      algo_cache;

  Key key{M, N, K, device_id};
  // Zero-initialized (12-13, the gauntlet A/B segfault on gemma4 - the first
  // run where the map-hit path executes): the struct carries wavesCount +
  // reserved[4] (the hipBLASLt extension, /usr/include/hipblaslt/hipblaslt.h)
  // that the map-hit copy below does not set; the garbage fields are the
  // crash. The runtime-query path overwrites the whole struct (res[0]).
  hipblasLtMatmulHeuristicResult_t chosen{};
  bool hit = false;
  {
    std::lock_guard<std::mutex> lock(mtx);
    auto it = algo_cache.find(key);
    if (it != algo_cache.end()) {
      chosen = it->second;
      hit = true;
    }
  }

  float alpha = 1.0f, beta = 0.0f;
  // Static map lookup (the 12-12 first-call setup lever): the frozen
  // per-shape top pick skips the first-call heuristic query. The algo struct
  // is trivially serializable (the 16-byte data + the max workspace).
  if (!hit) {
    for (const auto& e : kFp8AlgoMap) {
      if (e.M == M && e.N == N && e.K == K && e.dev == device_id) {
        // The full-struct copy (the 12-13 segfault fix): the runtime path's
        // res[0] verbatim - the Tensile host init reads the algo struct
        // beyond data[16] (the reserved/wavesCount fields).
        std::memcpy(
            &chosen, e.result, sizeof(hipblasLtMatmulHeuristicResult_t));
        hit = true;
        break;
      }
    }
  }
  if (!hit) {
    static constexpr int kNA = 16;
    hipblasLtMatmulHeuristicResult_t res[kNA];
    int cnt = 0;
    if (hipblasLtMatmulAlgoGetHeuristic(
            handle,
            desc_guard.desc,
            la.layout,
            lb.layout,
            lc.layout,
            ld.layout,
            pref_guard.pref,
            kNA,
            res,
            &cnt) != HIPBLAS_STATUS_SUCCESS ||
        cnt == 0) {
      throw std::runtime_error("fp8 GEMM: no algorithm for shape");
    }
    // Timing candidate algos requires synchronizing the stream, which is
    // illegal while it is in HIP-graph capture (the sync invalidates the
    // capture and every following matmul fails). Under capture, take the
    // heuristic's top pick — it records into the captured graph and runs on
    // replay. Benchmark only when not capturing.
    hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
    (void)hipStreamGetCaptureInfo(stream, &cap_st, nullptr);
    if (cap_st != hipStreamCaptureStatusNone) {
      chosen = res[0];
    } else {
      // Determinism (12-12, the margin-band failure: gemma4 id128 29 vs 104,
      // qwen35 id128 172 vs 99 - the top-pick vs timed-winner gap is inside
      // the timing noise, so the 3% band still flipped; a fixed algo is
      // deterministic, the df180e6 suite matched 6/6 on a stable choice):
      // take the heuristic top pick, no first-call timing. The timed
      // candidates sit within the noise band of the top pick (the flip
      // data), so the cost is bounded; the choice is deterministic by
      // construction.
      chosen = res[0];
    }
    if (std::getenv("MLX_ROCM_ALGO_TRACE") != nullptr) {
      std::fprintf(
          stderr, "[fp8-algo] M=%d N=%d K=%d dev=%d | ", M, N, K, device_id);
      const auto* p = reinterpret_cast<const uint8_t*>(&res[0]);
      for (size_t i = 0; i < sizeof(hipblasLtMatmulHeuristicResult_t); ++i)
        std::fprintf(stderr, "%02x", p[i]);
      std::fprintf(stderr, "\n");
    }
    std::lock_guard<std::mutex> lock(mtx);
    algo_cache[key] = chosen;
  }

  size_t need = chosen.workspaceSize;
  void* wp = nullptr;
  size_t ws = 0;
  if (need > 0) {
    auto [p, s] = ensure_workspace(device_id, need);
    wp = p;
    ws = s;
  }
  hipblasStatus_t fst = hipblasLtMatmul(
      handle,
      desc_guard.desc,
      &alpha,
      a_ptr,
      la.layout,
      b_ptr,
      lb.layout,
      &beta,
      c_ptr,
      lc.layout,
      c_ptr,
      ld.layout,
      &chosen.algo,
      wp,
      ws,
      stream);
  if (fst != HIPBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(
        "fp8 GEMM: hipblasLtMatmul failed (status " + std::to_string((int)fst) +
        ")");
  }
}

} // namespace mlx::core::rocm
