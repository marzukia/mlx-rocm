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

#include "mlx/backend/rocm/device.h"
#include "mlx/backend/rocm/gemms/naive_gemm.h"
#include "mlx/backend/rocm/gemms/hipblaslt_gemm.h"
#include "mlx/backend/rocm/gemms/rocblas_gemm.h"
#include "mlx/backend/rocm/kernel_utils.hpp"
#include "mlx/backend/rocm/quantized/qmm_wmma_kernel.hip"

namespace rocm {
#include "mlx/backend/rocm/quantized/dequant_packed_kernel.hip"
} // namespace rocm

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_fp8.h>
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>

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

// Benchmark both arms on a side stream with the real (raw) input pointers.
bool qmm_prefill_bench_wmma(
    rocm::Device& d, const void* x_ptr, const void* w_ptr,
    const void* s_ptr, const void* bias_ptr,
    int Mrun, int N, int K, int bits, int group_size, bool transpose,
    bool has_bias, bool is_fp16) {
  int dequant_rows = transpose ? N : K;
  int dequant_cols = transpose ? K : N;

  hipStream_t bs = nullptr;
  if (hipStreamCreate(&bs) != hipSuccess) return false; // fail-safe: dequant
  void* wq_scratch = nullptr;
  void* out_scratch = nullptr;
  if (hipMalloc(&wq_scratch, size_t(dequant_rows) * dequant_cols * 2) !=
          hipSuccess ||
      hipMalloc(&out_scratch, size_t(Mrun) * N * 2) != hipSuccess) {
    hipFree(wq_scratch);
    hipFree(out_scratch);
    hipStreamDestroy(bs);
    return false;
  }

  dim3 wgrid((Mrun + 63) / 64, (N + 127) / 128, 1);
  dim3 wblock(128, 1, 1);
  size_t pack_size = size_t(dequant_rows) * K * bits / 32;
  dim3 dgrid((pack_size + 255) / 256, 1, 1);
  dim3 dblock(256, 1, 1);

#define BENCH_WMMA_LAUNCH(TT, BITS, HB)                     \
  hipLaunchKernelGGL(                                     \
      ((rocm::qmm_wmma_dense_kernel<TT, TT, BITS, 64, HB>)), wgrid, wblock, \
      0, bs, (const TT*)x_ptr, (const uint32_t*)w_ptr,    \
      (const TT*)s_ptr,                                   \
      (HB ? (const TT*)bias_ptr : (const TT*)nullptr),    \
      (TT*)out_scratch, Mrun, N, K)
#define BENCH_WMMA_CASE(TT, BITS)                         \
  if (has_bias) {                                        \
    if (is_fp16) BENCH_WMMA_LAUNCH(TT, BITS, true);      \
    else BENCH_WMMA_LAUNCH(hip_bfloat16, BITS, true);    \
  } else {                                               \
    if (is_fp16) BENCH_WMMA_LAUNCH(TT, BITS, false);     \
    else BENCH_WMMA_LAUNCH(hip_bfloat16, BITS, false);   \
  }
#define BENCH_DEQUANT_LAUNCH(TT, BITS)                   \
  hipLaunchKernelGGL(                                   \
      ((rocm::affine_dequantize_packed_kernel<TT, BITS>)), dgrid, dblock, 0, \
      bs, (const uint8_t*)w_ptr, (const TT*)s_ptr, (const TT*)bias_ptr,      \
      (TT*)wq_scratch, size_t(dequant_rows) * dequant_cols, group_size)
  auto run_wmma_arm = [&]() {
    switch (bits) {
    case 4:
      BENCH_WMMA_CASE(__half, 4);
      break;
    case 6:
      BENCH_WMMA_CASE(__half, 6);
      break;
    case 8:
      BENCH_WMMA_CASE(__half, 8);
      break;
    default:
      break;
    }
  };
  auto run_dequant_arm = [&]() {
    switch (bits) {
    case 4:
      if (is_fp16) BENCH_DEQUANT_LAUNCH(__half, 4);
      else BENCH_DEQUANT_LAUNCH(hip_bfloat16, 4);
      break;
    case 6:
      if (is_fp16) BENCH_DEQUANT_LAUNCH(__half, 6);
      else BENCH_DEQUANT_LAUNCH(hip_bfloat16, 6);
      break;
    case 8:
      if (is_fp16) BENCH_DEQUANT_LAUNCH(__half, 8);
      else BENCH_DEQUANT_LAUNCH(hip_bfloat16, 8);
      break;
    default:
      break;
    }
    // GEMM on the side stream - replicates the dequant_rocblas_gemm body
    // (hipBLASLt first for f16/bf16, rocBLAS fallback per dtype).
    {
      rocblas_handle handle = d.get_rocblas_handle();
      d.set_rocblas_stream(bs);
      rocblas_operation opa = to_rocblas_op(false);
      rocblas_operation opb = to_rocblas_op(transpose);
      int lda = K;
      int ldb = transpose ? K : N;
      int ldc = N;
      float alpha_f = 1.0f;
      float beta_f = 0.0f;
      bool done = false;
      if (rocm::is_hipblaslt_available()) {
        int dt_hint = is_fp16 ? 1 : 2;
        try {
          rocm::hipblaslt_gemm_raw(
              bs, static_cast<int>(opb), static_cast<int>(opa), N, Mrun, K,
              &alpha_f, wq_scratch, ldb, x_ptr, lda, &beta_f, out_scratch,
              ldc, dt_hint, 0);
          done = true;
        } catch (...) {
          // fall through to rocBLAS (mirrors production)
        }
      }
      if (!done) {
        if (is_fp16) {
          rocblas_half alpha_h, beta_h;
          __half alpha_f16 = static_cast<__half>(alpha_f);
          __half beta_f16 = static_cast<__half>(beta_f);
          std::memcpy(&alpha_h, &alpha_f16, sizeof(rocblas_half));
          std::memcpy(&beta_h, &beta_f16, sizeof(rocblas_half));
          rocblas_hgemm(
              handle, opb, opa, N, Mrun, K, &alpha_h,
              reinterpret_cast<const rocblas_half*>(wq_scratch), ldb,
              reinterpret_cast<const rocblas_half*>(x_ptr), lda, &beta_h,
              reinterpret_cast<rocblas_half*>(out_scratch), ldc);
        } else {
          rocblas_gemm_ex(
              handle, opb, opa, N, Mrun, K, &alpha_f, wq_scratch,
              rocblas_datatype_bf16_r, ldb, x_ptr, rocblas_datatype_bf16_r,
              lda, &beta_f, out_scratch, rocblas_datatype_bf16_r, ldc,
              out_scratch, rocblas_datatype_bf16_r, ldc,
              rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
        }
      }
          }
  };
#undef BENCH_WMMA_LAUNCH
#undef BENCH_DEQUANT_LAUNCH

  hipEvent_t e0 = nullptr;
  hipEvent_t e1 = nullptr;
  hipEventCreate(&e0);
  hipEventCreate(&e1);
  auto time_arm = [&](auto fn) {
    float best = 1e30f;
    fn();
    hipStreamSynchronize(bs); // warmup (cold allocs, instruction cache)
    for (int i = 0; i < 3; i++) {
      hipEventRecord(e0, bs);
      fn();
      hipEventRecord(e1, bs);
      hipEventSynchronize(e1);
      float ms = 0;
      hipEventElapsedTime(&ms, e0, e1);
      if (ms < best) best = ms;
    }
    return best;
  };
  float t_wmma = time_arm(run_wmma_arm);
  float t_deq = time_arm(run_dequant_arm);
  hipEventDestroy(e0);
  hipEventDestroy(e1);
  hipFree(wq_scratch);
  hipFree(out_scratch);
  hipStreamSynchronize(bs);
  hipStreamDestroy(bs);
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
    void* device, const void* x, const void* w, const void* scales,
    const void* biases, int Mrun, int N, int K, int bits, int group_size,
    int transpose, int has_bias, int is_fp16) {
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
  auto& d = *static_cast<rocm::Device*>(device);
  QmmPrefillKey key{Mrun, N, K, bits, is_fp16 ? 1 : 2, has_bias ? 1 : 0};
  std::lock_guard<std::mutex> lock(qmm_prefill_choice_mutex());
  auto& m = qmm_prefill_choice_map();
  auto it = m.find(key);
  if (it != m.end()) return it->second ? 1 : 0;
  bool use_wmma = qmm_prefill_bench_wmma(
      d, x, w, scales, biases, Mrun, N, K, bits, group_size,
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
