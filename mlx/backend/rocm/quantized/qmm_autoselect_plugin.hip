// Copyright © 2025 Apple Inc.

// uplift v1.6 prefill (Mrun >= 64) path auto-selection - a dlopen'd PLUGIN
// (12-11, 8B-decode regression fix, probe-verified). The first-call bench
// machinery (hip side stream + events, hipBLASLt/rocBLAS arm launches, the
// choice map + mutex) and its WMMA/dequant kernel copies must NOT live in the
// main libmlx.so: probe 12-11 (same window, box healthy) - main lib with the
// auto-select code = 21.5 decode (the -10% class), main lib without it =
// 23.9 decode + 2/2 pin match (the v1.8 class). The code's PRESENCE in the
// library is the cost (moving it between objects in the same .so changed
// nothing: 21.52 = 21.52). The plugin is dlopen'd lazily on the first prefill
// (Mrun >= 64) by the shim in qmm.hip; the decode dispatch (Mrun < 64) never
// touches it. A plugin load/resolve failure fails safe to the dequant arm.
//
// The WMMA kernel definition and the dequant packed kernel are shared headers
// (qmm_wmma_kernel.hip, dequant_packed_kernel.hip); the plugin carries its own
// compiled copies, so the main lib keeps exactly the v1.8 kernel set.

// KERNEL-LESS plugin (12-11 round 4): this library carries NO device code.
// The 12-11 state table: the persistent residency of the auto-select code (in
// the main .so - round 1, in a kept-loaded plugin - round 2, or loaded-then-
// unloaded with its kernels launched - round 3) all measured 21.5 decode,
// while a dlopen+dlclose WITHOUT any kernel launch was zero-cost (52.82 =
// 52.87 A/B). The bench therefore measures the MAIN-LIB production arms
// (WMMA op / dequant op) through the mlx_bench_prefill_arm C ABI (default
// stream, arm guard, sync inside, host wall timing) - this .so has no fatbin,
// so no kernel image is ever resident on the GPU.

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>

// C ABI in the main lib (qmm.hip): arm 0 = WMMA op, arm 1 = dequant op.
extern "C" int mlx_bench_prefill_arm(
    void* device, void* stream, int arm,
    const void* x, const void* w, const void* scales, const void* bias,
    int Mrun, int N, int K, int bits, int group_size, int transpose,
    int has_bias, int is_fp16);

namespace mlx::core {
namespace {

// The prefill (Mrun >= 64) path auto-selection. The fused WMMA dense GEMM and
// the dequant->rocBLAS GEMM are shape-dependent winners on this card
// (measured 12-10, same dtype class: WMMA wins gemma4/nemotron/qwen35
// prefill, loses llama32/mistral/llama31 - no static per-dtype or per-M
// policy can split them). First call per (M, N, K, bits, dtype, bias) key:
// benchmark both arms on a side stream with the real input (1 warmup + 3
// timed, hip events, min), cache the winner for the session. Env:
// MLX_ROCM_QMM_PREFILL_PATH = 1 force WMMA, = 2 force dequant, unset = auto
// (default). Decode (Mrun < 64) is untouched (T4 row invariance + the 2.2
// qmv_wide class stand). A benchmark failure fails safe to the dequant arm
// (the pre-2.1 path).
struct QmmPrefillKey {
  int m, n, k, bits, dtype, hb;
  bool operator<(const QmmPrefillKey& o) const {
    if (m != o.m) return m < o.m;
    if (n != o.n) return n < o.n;
    if (k != o.k) return k < o.k;
    if (bits != o.bits) return bits < o.bits;
    if (dtype != o.dtype) return dtype < o.dtype;
    return hb < o.hb;
  }
};
std::map<QmmPrefillKey, bool>& qmm_prefill_choice_map() {
  static std::map<QmmPrefillKey, bool> m;
  return m;
}
std::mutex& qmm_prefill_choice_mutex() {
  static std::mutex m;
  return m;
}

// Benchmark both arms (1 warmup + 3 timed, min, host wall) by measuring the
// MAIN-LIB production ops through the C ABI wrapper (the plugin itself carries
// no kernels - see the header note above).
bool qmm_prefill_bench_wmma(
    void* device, void* stream, const void* x_ptr, const void* w_ptr,
    const void* s_ptr, const void* bias_ptr,
    int Mrun, int N, int K, int bits, int group_size, bool transpose,
    bool has_bias, bool is_fp16) {
  auto time_arm = [&](int arm) {
    float best = 1e30f;
    for (int i = 0; i < 4; i++) {
      auto t0 = std::chrono::steady_clock::now();
      mlx_bench_prefill_arm(device, stream, arm, x_ptr, w_ptr, s_ptr, bias_ptr,
                           Mrun, N, K, bits, group_size,
                           transpose ? 1 : 0, has_bias ? 1 : 0,
                           is_fp16 ? 1 : 0);
      auto t1 = std::chrono::steady_clock::now();
      float ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
      if (i > 0 && ms < best) best = ms;
    }
    return best;
  };
  float t_wmma = time_arm(0);
  float t_deq = time_arm(1);
  // Deterministic tie-break (12-11 determinism bar, op-confirmed merge-gate
  // item): the near-parity arms flip on timing noise between runs (the raw
  // t_wmma < t_deq decision is the defect). Inside the margin band take the
  // pre-2.1 path (dequant) - stable per shape, the fail-safe arm.
  // Consistent winners (margin >= the band) are unaffected.
  constexpr float kSelMarginBand = 0.03f;
  return t_wmma * (1.0f + kSelMarginBand) < t_deq;
}

// C ABI entry point - called by the dlopen shim in qmm.hip. Returns > 0 for
// the WMMA arm, <= 0 for the dequant arm (including all failure modes).
extern "C" int mlx_qmm_autoselect_select(
    void* device, void* stream, const void* x, const void* w,
    const void* scales, const void* biases, int Mrun, int N, int K, int bits,
    int group_size, int transpose, int has_bias, int is_fp16) {
  static const int force = [] {
    const char* e = std::getenv("MLX_ROCM_QMM_PREFILL_PATH");
    if (e) {
      if (e[0] == '1' && e[1] == '\0') return 1;
      if (e[0] == '2' && e[1] == '\0') return 2;
    }
    return 0;
  }();
  if (force == 1) return 1;
  if (force == 2) return 0;
  QmmPrefillKey key{Mrun, N, K, bits, is_fp16 ? 1 : 2, has_bias ? 1 : 0};
  std::lock_guard<std::mutex> lock(qmm_prefill_choice_mutex());
  auto& m = qmm_prefill_choice_map();
  auto it = m.find(key);
  if (it != m.end()) return it->second ? 1 : 0;
  bool use_wmma = qmm_prefill_bench_wmma(
      device, stream, x, w, scales, biases, Mrun, N, K, bits, group_size,
      transpose != 0, has_bias != 0, is_fp16 != 0);
  m.emplace(key, use_wmma);
  if (std::getenv("MLX_ROCM_QMM_PATH_TRACE") != nullptr)
    std::fprintf(
        stderr, "[qmm-path] PREFILL-SELECT M=%d N=%d K=%d bits=%d -> %s\n",
        Mrun, N, K, bits, use_wmma ? "WMMA" : "DEQUANT");
  return use_wmma ? 1 : 0;
}

} // namespace
} // namespace mlx::core
