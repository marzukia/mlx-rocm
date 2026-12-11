// Copyright © 2025 Apple Inc.

// uplift v1.6 prefill (Mrun >= 64) path auto-selection - in its own
// translation unit (12-11, 8B-decode regression fix). The block previously
// lived at file scope in qmm.hip; its first-call bench machinery (hip side
// stream + events, hipBLASLt/rocBLAS arm launches, the choice map + mutex)
// recompiled the qmm hot TU and bloated the host dispatch (241 host-side
// functions differ vs the v1.8 build, eval_gpu +~1.1%) while the 1131/1131
// decode device kernels stayed byte-identical - the 8B decode -10% (21.5 vs
// the 23.9 class, bench exonerated: on = off) was host codegen. Relocating
// it here restores the qmm.o host dispatch to the v1.8 class; the
// auto-decision itself is unchanged. The WMMA kernel definition and the
// dequant packed kernel are shared headers (qmm_wmma_kernel.hip,
// dequant_packed_kernel.hip) so both TUs launch them.

#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/rocm/allocator.h"
#include "mlx/backend/rocm/device.h"
#include "mlx/backend/rocm/gemms/naive_gemm.h"
#include "mlx/backend/rocm/gemms/hipblaslt_gemm.h"
#include "mlx/backend/rocm/gemms/rocblas_gemm.h"
#include "mlx/backend/rocm/kernel_utils.hpp"
#include "mlx/backend/rocm/quantized/quantized.h"
#include "mlx/backend/rocm/quantized/qmm_wmma_kernel.hip"
#include "mlx/primitives.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_fp8.h>
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <cstdio>
#include <map>
#include <mutex>
#include <optional>

namespace mlx::core {

namespace rocm {
#include "mlx/backend/rocm/quantized/dequant_packed_kernel.hip"
} // namespace rocm


// ---------------------------------------------------------------------------
// uplift v1.6 (12-10, op bar: generic, not battery-fit): prefill (Mrun >= 64)
// path auto-selection. The fused WMMA dense GEMM and the dequant->rocBLAS
// GEMM are shape-dependent winners on this card (measured 12-10, same dtype
// class: WMMA wins gemma4/nemotron/qwen35 prefill, loses llama32/mistral/
// llama31 - no static per-dtype or per-M policy can split them). First call
// per (M, N, K, bits, dtype, bias) key: benchmark both arms on a side stream
// with the real input (1 warmup + 3 timed, hip events, min), cache the winner
// for the session. Env: MLX_ROCM_QMM_PREFILL_PATH = 1 force WMMA, = 2 force
// dequant, unset = auto (default). Decode (Mrun < 64) is untouched (T4 row
// invariance + the 2.2 qmv_wide class stand). A benchmark failure fails safe
// to the dequant arm (the pre-2.1 path).
// ---------------------------------------------------------------------------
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
static std::map<QmmPrefillKey, bool>& qmm_prefill_choice_map() {
  static std::map<QmmPrefillKey, bool> m;
  return m;
}
static std::mutex& qmm_prefill_choice_mutex() {
  static std::mutex m;
  return m;
}
static bool qmm_prefill_bench_wmma(
    rocm::Device& d, const array& x, const array& w,
    const array& scales, const std::optional<array>& biases,
    int Mrun, int N, int K, int bits, int group_size, bool transpose,
    bool has_bias, bool is_fp16) {
  const void* x_ptr = gpu_ptr<void>(x);
  const void* w_ptr = gpu_ptr<void>(w);
  const void* s_ptr = gpu_ptr<void>(scales);
  const void* bias_ptr = has_bias ? gpu_ptr<void>(*biases) : nullptr;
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
  size_t pack_size = w.size() / (8 / bits);
  dim3 dgrid((pack_size + 255) / 256, 1, 1);
  dim3 dblock(256, 1, 1);

#define BENCH_WMMA_LAUNCH(TT, BITS, HB)                 \
hipLaunchKernelGGL(                                  \
    ((rocm::qmm_wmma_dense_kernel<TT, TT, BITS, 64, HB>)), wgrid, wblock, \
    0, bs, (const TT*)x_ptr, (const uint32_t*)w_ptr, \
    (const TT*)s_ptr, \
    (HB ? (const TT*)bias_ptr : (const TT*)nullptr), \
    (TT*)out_scratch, Mrun, N, K)
#define BENCH_WMMA_CASE(TT, BITS)                     \
if (has_bias) {                                    \
  if (is_fp16) BENCH_WMMA_LAUNCH(TT, BITS, true);  \
  else BENCH_WMMA_LAUNCH(hip_bfloat16, BITS, true); \
} else {                                           \
  if (is_fp16) BENCH_WMMA_LAUNCH(TT, BITS, false); \
  else BENCH_WMMA_LAUNCH(hip_bfloat16, BITS, false); \
}
#define BENCH_DEQUANT_LAUNCH(TT, BITS)                  \
hipLaunchKernelGGL(                                  \
    ((rocm::affine_dequantize_packed_kernel<TT, BITS>)), dgrid, dblock, 0, bs, \
    (const uint8_t*)w_ptr, (const TT*)s_ptr, (const TT*)bias_ptr, \
    (TT*)wq_scratch, w.size(), group_size)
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
  // Deterministic tie-break (12-11 determinism bar): the near-parity arms
  // flip on timing noise between runs. WMMA is chosen only when it beats
  // dequant by more than the margin band; inside the band take the pre-2.1
  // path (dequant) - stable per shape, bit-identical to the v1.8 class.
  // Consistent winners (margin >= the band) are unaffected.
  constexpr float kSelMarginBand = 0.03f;
  return t_wmma * (1.0f + kSelMarginBand) < t_deq;
}
bool qmm_prefill_use_wmma(
    rocm::Device& d, const array& x, const array& w,
    const array& scales, const std::optional<array>& biases,
    int Mrun, int N, int K, int bits, int group_size, bool transpose,
    bool has_bias, bool is_fp16) {
  static const int force = [] {
    const char* e = std::getenv("MLX_ROCM_QMM_PREFILL_PATH");
    if (e) {
      if (e[0] == '1' && e[1] == '\0') return 1;
      if (e[0] == '2' && e[1] == '\0') return 2;
    }
    return 0;
  }();
  if (force == 1) return true;
  if (force == 2) return false;
  QmmPrefillKey key{Mrun, N, K, bits, is_fp16 ? 1 : 2, has_bias ? 1 : 0};
  std::lock_guard<std::mutex> lock(qmm_prefill_choice_mutex());
  auto& m = qmm_prefill_choice_map();
  auto it = m.find(key);
  if (it != m.end()) return it->second;
  bool use_wmma = qmm_prefill_bench_wmma(
      d, x, w, scales, biases, Mrun, N, K, bits, group_size, transpose,
      has_bias, is_fp16);
  m.emplace(key, use_wmma);
  if (std::getenv("MLX_ROCM_QMM_PATH_TRACE") != nullptr)
    std::fprintf(
        stderr, "[qmm-path] PREFILL-SELECT M=%d N=%d K=%d bits=%d -> %s\n",
        Mrun, N, K, bits, use_wmma ? "WMMA" : "DEQUANT");
  return use_wmma;
}

} // namespace mlx::core
