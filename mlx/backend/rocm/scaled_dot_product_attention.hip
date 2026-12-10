// Copyright © 2025 Apple Inc.

#define _USE_MATH_DEFINES

#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/rocm/device.h"
#include "mlx/backend/rocm/allocator.h"
#include "mlx/backend/rocm/device/config.h"
#include "mlx/backend/rocm/device/utils.hpp"
#include "mlx/backend/rocm/kernel_utils.hpp"
#include "mlx/dtype_utils.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <cmath>

namespace mlx::core {

namespace rocm {

// Virtual warp size for SDPA - always 32 threads for consistent behavior
// across RDNA (32-wide) and CDNA (64-wide) architectures
constexpr int SDPA_TILE_SIZE = 32;

struct AttnParams {
  int B;
  int H;
  int D;
  int qL;
  int kL;
  int gqa_factor;
  float scale;
  int64_t Q_strides[3];
  int64_t K_strides[3];
  int64_t V_strides[3];
  int64_t O_strides[3];
};

// Tile-based reduction for 32-thread groups (works on both RDNA and CDNA)
template <typename T>
__device__ __forceinline__ T tile_reduce_sum_32(T val) {
  // Reduce within a 32-thread tile using shuffle operations
  val += __shfl_xor(val, 16);
  val += __shfl_xor(val, 8);
  val += __shfl_xor(val, 4);
  val += __shfl_xor(val, 2);
  val += __shfl_xor(val, 1);
  return val;
}

template <typename T>
__device__ __forceinline__ T tile_reduce_max_32(T val) {
  // Reduce within a 32-thread tile using shuffle operations
  T other;
  other = __shfl_xor(val, 16);
  val = val > other ? val : other;
  other = __shfl_xor(val, 8);
  val = val > other ? val : other;
  other = __shfl_xor(val, 4);
  val = val > other ? val : other;
  other = __shfl_xor(val, 2);
  val = val > other ? val : other;
  other = __shfl_xor(val, 1);
  val = val > other ? val : other;
  return val;
}

// Single-pass SDPA kernel for short sequences
// Uses 32-thread tiles for consistent behavior across architectures
template <typename T, bool do_causal, int D>
__global__ void kernel_sdpav_1pass(
    const T* Q,
    const T* K,
    const T* V,
    T* O,
    const T* sinks,
    const AttnParams params) {
  // BN = number of 32-thread tiles, BD = tile size (32)
  constexpr int BN = 32; // Number of tiles processing keys in parallel
  constexpr int BD = 32; // Tile size (always 32 for consistency)
  constexpr int v_per_thread = D / BD;

  const int inner_k_stride = BN * params.K_strides[2];
  const int inner_v_stride = BN * params.V_strides[2];

  typedef float U;

  U q[v_per_thread];
  U k[v_per_thread];
  U o[v_per_thread];

  __shared__ U outputs[BN][BD + 1];
  __shared__ U max_scores[BN];
  __shared__ U sum_exp_scores[BN];

  const U scale_log2 = params.scale * 1.44269504089f; // M_LOG2E

  // Use virtual 32-thread tiles instead of hardware warps
  const int lane_idx = threadIdx.x % SDPA_TILE_SIZE; // 0-31 within tile
  const int tile_idx = threadIdx.x / SDPA_TILE_SIZE; // Which tile (0-31)

  const int batch_idx = blockIdx.z;
  const int head_idx = blockIdx.x;
  const int kv_head_idx = head_idx / params.gqa_factor;
  const int q_seq_idx = blockIdx.y;
  const int kv_seq_idx = tile_idx;

  const T* Q_ptr = Q + batch_idx * params.Q_strides[0] +
      head_idx * params.Q_strides[1] + q_seq_idx * params.Q_strides[2];
  const T* K_ptr = K + batch_idx * params.K_strides[0] +
      kv_head_idx * params.K_strides[1] + kv_seq_idx * params.K_strides[2];
  const T* V_ptr = V + batch_idx * params.V_strides[0] +
      kv_head_idx * params.V_strides[1] + kv_seq_idx * params.V_strides[2];
  T* O_ptr = O + batch_idx * params.O_strides[0] +
      head_idx * params.O_strides[1] + q_seq_idx * params.O_strides[2];

// Read query and initialize output
#pragma unroll
  for (int i = 0; i < v_per_thread; i++) {
    q[i] = scale_log2 * static_cast<U>(Q_ptr[v_per_thread * lane_idx + i]);
    o[i] = 0.f;
  }

  U max_score = -__int_as_float(0x7f7fffff); // -FLT_MAX
  U sum_exp_score = 0.f;

  if (sinks && tile_idx == 0) {
    max_score = 1.44269504089f * static_cast<U>(sinks[head_idx]); // M_LOG2E
    sum_exp_score = 1.f;
  }

  // Process keys
  for (int i = kv_seq_idx; i < params.kL; i += BN) {
    bool use_key = true;
    if constexpr (do_causal) {
      use_key = i <= (params.kL - params.qL + q_seq_idx);
    }

    if (use_key) {
#pragma unroll
      for (int j = 0; j < v_per_thread; j++) {
        k[j] = K_ptr[v_per_thread * lane_idx + j];
      }

      U score = 0.f;
#pragma unroll
      for (int j = 0; j < v_per_thread; j++) {
        score += q[j] * static_cast<U>(k[j]);
      }

      // Reduce within 32-thread tile
      score = tile_reduce_sum_32(score);

      U new_max = max(max_score, score);
      U factor = exp2f(max_score - new_max);
      U exp_score = exp2f(score - new_max);

      max_score = new_max;
      sum_exp_score = sum_exp_score * factor + exp_score;

#pragma unroll
      for (int j = 0; j < v_per_thread; j++) {
        o[j] = o[j] * factor +
            exp_score * static_cast<U>(V_ptr[v_per_thread * lane_idx + j]);
      }
    }

    K_ptr += inner_k_stride;
    V_ptr += inner_v_stride;
  }

  // Store per-tile results to shared memory
  if (lane_idx == 0) {
    max_scores[tile_idx] = max_score;
    sum_exp_scores[tile_idx] = sum_exp_score;
  }
  __syncthreads();

  // Cross-tile reduction
  max_score = max_scores[lane_idx % BN];
  U new_max = tile_reduce_max_32(max_score);
  U factor = exp2f(max_score - new_max);
  sum_exp_score = tile_reduce_sum_32(sum_exp_scores[lane_idx % BN] * factor);

// Aggregate outputs across tiles
#pragma unroll
  for (int i = 0; i < v_per_thread; i++) {
    outputs[lane_idx][tile_idx] = o[i];
    __syncthreads();
    U ot = outputs[tile_idx][lane_idx] * factor;
    o[i] = tile_reduce_sum_32(ot);
    o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
    __syncthreads();
  }

  // Write final output
  if (lane_idx == 0) {
#pragma unroll
    for (int i = 0; i < v_per_thread; i++) {
      O_ptr[v_per_thread * tile_idx + i] = static_cast<T>(o[i]);
    }
  }
}

// ---------------------------------------------------------------------------
// N3 (uplift v1.6 phase 2, op order 12-10): split-KV decode attention
// (flash-decode class). The 1-pass kernel runs one block per head and reads
// the entire KV serially (~7-11 GB/s effective, 40-60x off the card class;
// 35-39% of the generation step). Decode (qL == 1, causal mask is a no-op -
// every key <= the last q position) instead splits the KV sequence across S
// blocks; each block computes its partial (max, sumexp, unnormalized O) with
// the same online-softmax loop, and a small reduce merges the partials with
// the standard LSE combine. Math: same accumulation class per chunk + LSE
// merge (Tier-2: changes accumulation order -> re-face required).
// ---------------------------------------------------------------------------
template <typename T, int D>
__global__ void __launch_bounds__(1024) kernel_sdpav_decode_split(
    const T* Q,
    const T* K,
    const T* V,
    T* ws_o,   // (BH, S, D) unnormalized partial O
    float* ws_m, // (BH, S) partial max (log2 domain)
    float* ws_l, // (BH, S) partial sum-exp
    const T* sinks,
    const AttnParams params,
    int S) {
  constexpr int BN = 32;
  constexpr int BD = 32;
  constexpr int v_per_thread = D / BD;
  typedef float U;
  const int inner_k_stride = BN * params.K_strides[2];
  const int inner_v_stride = BN * params.V_strides[2];

  U q[v_per_thread];
  U k[v_per_thread];
  U o[v_per_thread];

  const U scale_log2 = params.scale * 1.44269504089f; // M_LOG2E
  const int lane_idx = threadIdx.x % SDPA_TILE_SIZE;
  const int tile_idx = threadIdx.x / SDPA_TILE_SIZE;

  const int batch_idx = blockIdx.z;
  const int head_idx = blockIdx.x;
  const int chunk = blockIdx.y;
  const int kv_head_idx = head_idx / params.gqa_factor;
  const int bh = (batch_idx * params.H + head_idx);

  const int chunk_start = chunk * (params.kL / S);
  const int chunk_end = (chunk == S - 1) ? params.kL : (chunk + 1) * (params.kL / S);

  const T* Q_ptr = Q + batch_idx * params.Q_strides[0] +
      head_idx * params.Q_strides[1]; // qL == 1: q_seq_idx = 0
  const T* K_ptr = K + batch_idx * params.K_strides[0] +
      kv_head_idx * params.K_strides[1] +
      chunk_start * params.K_strides[2];
  const T* V_ptr = V + batch_idx * params.V_strides[0] +
      kv_head_idx * params.V_strides[1] +
      chunk_start * params.V_strides[2];

#pragma unroll
  for (int i = 0; i < v_per_thread; i++) {
    q[i] = scale_log2 * static_cast<U>(Q_ptr[v_per_thread * lane_idx + i]);
    o[i] = 0.f;
  }

  U max_score = -__int_as_float(0x7f7fffff);
  U sum_exp_score = 0.f;
  if (sinks && chunk == 0) {
    max_score = 1.44269504089f * static_cast<U>(sinks[head_idx]);
    sum_exp_score = 1.f;
  }

  for (int i = chunk_start; i < chunk_end; i += BN) {
    bool in_range = (i + tile_idx) < chunk_end;
    if (in_range) {
#pragma unroll
      for (int j = 0; j < v_per_thread; j++) {
        k[j] = K_ptr[v_per_thread * lane_idx + j];
      }
      U score = 0.f;
#pragma unroll
      for (int j = 0; j < v_per_thread; j++) {
        score += q[j] * static_cast<U>(k[j]);
      }
      score = tile_reduce_sum_32(score);
      U new_max = max(max_score, score);
      U factor = exp2f(max_score - new_max);
      U exp_score = exp2f(score - new_max);
      max_score = new_max;
      sum_exp_score = sum_exp_score * factor + exp_score;
#pragma unroll
      for (int j = 0; j < v_per_thread; j++) {
        o[j] = o[j] * factor +
            exp_score * static_cast<U>(V_ptr[v_per_thread * lane_idx + j]);
      }
    }
    K_ptr += inner_k_stride;
    V_ptr += inner_v_stride;
  }

  // Cross-tile merge (identical structure to the 1-pass kernel), then write
  // the block-level partial (m, l, unnormalized O) - no final normalization.
  __shared__ U tile_max[BN];
  __shared__ U tile_l[BN];
  __shared__ U outputs[BN][BD + 1];
  if (lane_idx == 0) {
    tile_max[tile_idx] = max_score;
    tile_l[tile_idx] = sum_exp_score;
  }
  __syncthreads();
  max_score = tile_max[lane_idx % BN];
  U new_max = tile_reduce_max_32(max_score);
  U factor = exp2f(max_score - new_max);
  sum_exp_score =
      tile_reduce_sum_32(tile_l[lane_idx % BN] * factor);
#pragma unroll
  for (int i = 0; i < v_per_thread; i++) {
    outputs[lane_idx][tile_idx] = o[i];
    __syncthreads();
    U ot = outputs[tile_idx][lane_idx] * factor;
    o[i] = tile_reduce_sum_32(ot);
    __syncthreads();
  }
  if (lane_idx == 0) {
#pragma unroll
    for (int i = 0; i < v_per_thread; i++) {
      ws_o[((bh * S + chunk) * D) + v_per_thread * tile_idx + i] =
          static_cast<T>(o[i]);
    }
  }
  if (threadIdx.x == 0) {
    ws_m[bh * S + chunk] = new_max;
    ws_l[bh * S + chunk] = sum_exp_score;
  }
}

template <typename T, int D>
__global__ void __launch_bounds__(1024) kernel_sdpav_decode_reduce(
    const T* ws_o,   // (BH, S, D)
    const float* ws_m, // (BH, S)
    const float* ws_l, // (BH, S)
    T* O,
    const AttnParams params,
    int S) {
  constexpr int BD = 32;
  constexpr int v_per_thread = D / BD;
  typedef float U;
  const int lane_idx = threadIdx.x % SDPA_TILE_SIZE;
  const int tile_idx = threadIdx.x / SDPA_TILE_SIZE;

  const int batch_idx = blockIdx.z;
  const int head_idx = blockIdx.x;
  const int bh = (batch_idx * params.H + head_idx);
  T* O_ptr = O + batch_idx * params.O_strides[0] + head_idx * params.O_strides[1];

  // LSE merge: M = max_c m_c; O = sum_c O_c * exp2(m_c - M); L = sum_c l_c * exp2(m_c - M)
  U M = -__int_as_float(0x7f7fffff);
  for (int c = 0; c < S; c++) {
    M = fmaxf(M, ws_m[bh * S + c]);
  }
  U L = 0.f;
  U o[v_per_thread];
#pragma unroll
  for (int i = 0; i < v_per_thread; i++) {
    o[i] = 0.f;
  }
  for (int c = 0; c < S; c++) {
    U f = exp2f(ws_m[bh * S + c] - M);
    L += ws_l[bh * S + c] * f;
    const T* oc =
        ws_o + ((bh * S + c) * D) + v_per_thread * lane_idx;
#pragma unroll
    for (int i = 0; i < v_per_thread; i++) {
      o[i] += static_cast<U>(oc[i]) * f;
    }
  }
  if (lane_idx == 0) {
#pragma unroll
    for (int i = 0; i < v_per_thread; i++) {
      O_ptr[v_per_thread * tile_idx + i] =
          static_cast<T>(L > 0.f ? o[i] / L : 0.f);
    }
  }
}

} // namespace rocm

// Forward declarations
bool supports_sdpa_vector(
    const array& q,
    const array& k,
    const array& v,
    bool has_mask,
    bool has_arr_mask,
    bool do_causal,
    bool output_logsumexp);

void sdpa_vector(
    const array& q,
    const array& k,
    const array& v,
    float scale,
    array& o,
    bool do_causal,
    const std::optional<array>& sinks,
    Stream s);

bool supports_sdpa_vector(
    const array& q,
    const array& k,
    const array& v,
    bool has_mask,
    bool has_arr_mask,
    bool do_causal,
    bool output_logsumexp) {
  if (output_logsumexp) {
    return false;
  }

  // Check for supported dtypes
  if (q.dtype() != float32 && q.dtype() != float16 && q.dtype() != bfloat16) {
    return false;
  }

  const int value_head_dim = v.shape(-1);
  const int query_head_dim = q.shape(-1);
  const int query_sequence_length = q.shape(2);

  const bool sdpa_supported_head_dim = query_head_dim == value_head_dim &&
      (query_head_dim == 64 || query_head_dim == 96 || query_head_dim == 128 ||
       query_head_dim == 256);

  const bool supported_vector_config =
      sdpa_supported_head_dim && query_sequence_length < 4;

  return supported_vector_config && !has_arr_mask;
}

void sdpa_vector(
    const array& q,
    const array& k,
    const array& v,
    float scale,
    array& o,
    bool do_causal,
    const std::optional<array>& sinks,
    Stream s) {
  auto& d = rocm::device(s.device);
  auto& encoder = d.get_command_encoder(s);

  int B = q.shape(0);
  int H = q.shape(1);
  int qL = q.shape(2);
  int kL = k.shape(2);
  int D = q.shape(3);
  int gqa_factor = q.shape(1) / k.shape(1);

  // Allocate output
  o.set_data(mlx::core::rocm::malloc_async(o.nbytes(), encoder));

  // Build params struct
  rocm::AttnParams params;
  params.B = B;
  params.H = H;
  params.D = D;
  params.qL = qL;
  params.kL = kL;
  params.gqa_factor = gqa_factor;
  params.scale = scale;
  params.Q_strides[0] = q.strides(0);
  params.Q_strides[1] = q.strides(1);
  params.Q_strides[2] = q.strides(2);
  params.K_strides[0] = k.strides(0);
  params.K_strides[1] = k.strides(1);
  params.K_strides[2] = k.strides(2);
  params.V_strides[0] = v.strides(0);
  params.V_strides[1] = v.strides(1);
  params.V_strides[2] = v.strides(2);
  params.O_strides[0] = o.strides(0);
  params.O_strides[1] = o.strides(1);
  params.O_strides[2] = o.strides(2);

  bool has_sinks = sinks.has_value();

  encoder.set_input_array(q);
  encoder.set_input_array(k);
  encoder.set_input_array(v);
  if (sinks) {
    encoder.set_input_array(*sinks);
  }
  encoder.set_output_array(o);

  // N3 (phase 2, op order 12-10): decode (qL == 1) with a long-enough KV
  // runs the split-KV (flash-declass) path: S blocks share the KV reads
  // (32 CUs get work instead of H blocks serially reading everything), then
  // the LSE reduce merges. Sizing: wave-selectable (MLX_ROCM_SDPA_DECODE_SPLIT:
  // 0 = kill-switch 1-pass, 1 = 2 waves of 32 CUs over H heads [default],
  // 2 = 4-wave decision arm), capped at 32.
  if (qL == 1 && kL >= 256) {
    static const int decode_split_waves = [] {
      const char* e = std::getenv("MLX_ROCM_SDPA_DECODE_SPLIT");
      if (e && e[0] == '0' && e[1] == '\0') return 0; // kill-switch: 1-pass kernel
      if (e && e[0] == '2' && e[1] == '\0') return 4; // 4-wave decision arm (128/H)
      return 2;                                       // default 2-wave (64/H)
    }();
    if (decode_split_waves == 0) {
      // kill-switch: fall through to the 1-pass kernel below
    } else {
    int S = std::min(32, std::max(1, 32 * decode_split_waves / H));
    int BH = B * H;
    array ws_m({BH, (int)S}, float32, nullptr, {});
    ws_m.set_data(mlx::core::rocm::malloc_async(ws_m.nbytes(), encoder));
    encoder.add_temporary(ws_m);
    array ws_l({BH, (int)S}, float32, nullptr, {});
    ws_l.set_data(mlx::core::rocm::malloc_async(ws_l.nbytes(), encoder));
    encoder.add_temporary(ws_l);
    array ws_o({BH, (int)S, D}, q.dtype(), nullptr, {});
    ws_o.set_data(mlx::core::rocm::malloc_async(ws_o.nbytes(), encoder));
    encoder.add_temporary(ws_o);

    dim3 grid(H, (unsigned)S, B);
    dim3 block_dim(1024, 1, 1);
    auto launch_split = [&](auto type_tag, auto headdim_tag) {
      using DataType = decltype(type_tag);
      constexpr int headdim = decltype(headdim_tag)::value;
      encoder.add_kernel_node(
          &rocm::kernel_sdpav_decode_split<DataType, headdim>,
          grid,
          block_dim,
          0,
          gpu_ptr<DataType>(q),
          gpu_ptr<DataType>(k),
          gpu_ptr<DataType>(v),
          gpu_ptr<DataType>(ws_o),
          gpu_ptr<float>(ws_m),
          gpu_ptr<float>(ws_l),
          has_sinks ? gpu_ptr<DataType>(*sinks) : nullptr,
          params,
          S);
      dim3 grid2(H, 1, B);
      encoder.add_kernel_node(
          &rocm::kernel_sdpav_decode_reduce<DataType, headdim>,
          grid2,
          block_dim,
          0,
          gpu_ptr<DataType>(ws_o),
          gpu_ptr<float>(ws_m),
          gpu_ptr<float>(ws_l),
          gpu_ptr<DataType>(o),
          params,
          S);
    };
    if (q.dtype() == bfloat16) {
      if (D == 256) {
        launch_split(hip_bfloat16{}, std::integral_constant<int, 256>{});
      } else if (D == 128) {
        launch_split(hip_bfloat16{}, std::integral_constant<int, 128>{});
      } else if (D == 96) {
        launch_split(hip_bfloat16{}, std::integral_constant<int, 96>{});
      } else {
        launch_split(hip_bfloat16{}, std::integral_constant<int, 64>{});
      }
    } else if (q.dtype() == float16) {
      if (D == 256) {
        launch_split(__half{}, std::integral_constant<int, 256>{});
      } else if (D == 128) {
        launch_split(__half{}, std::integral_constant<int, 128>{});
      } else if (D == 96) {
        launch_split(__half{}, std::integral_constant<int, 96>{});
      } else {
        launch_split(__half{}, std::integral_constant<int, 64>{});
      }
    } else {
      if (D == 256) {
        launch_split(float{}, std::integral_constant<int, 256>{});
      } else if (D == 128) {
        launch_split(float{}, std::integral_constant<int, 128>{});
      } else if (D == 96) {
        launch_split(float{}, std::integral_constant<int, 96>{});
      } else {
        launch_split(float{}, std::integral_constant<int, 64>{});
      }
    }
    return;
    }   // decode_split_on
  }    // qL == 1 && kL >= 256

  {
    dim3 grid_dim(H, qL, B);
    dim3 block_dim(1024, 1, 1); // 32 tiles * 32 threads = 1024

    auto launch_kernel = [&](auto type_tag, auto causal_tag, auto headdim_tag) {
      using DataType = decltype(type_tag);
      constexpr bool causal = decltype(causal_tag)::value;
      constexpr int headdim = decltype(headdim_tag)::value;

      encoder.add_kernel_node(
          &rocm::kernel_sdpav_1pass<DataType, causal, headdim>,
          grid_dim,
          block_dim,
          0,
          gpu_ptr<DataType>(q),
          gpu_ptr<DataType>(k),
          gpu_ptr<DataType>(v),
          gpu_ptr<DataType>(o),
          has_sinks ? gpu_ptr<DataType>(*sinks) : nullptr,
          params);
    };

    // Dispatch based on dtype, causal, and head dimension
    if (o.dtype() == float32) {
      if (do_causal) {
        if (D == 64)
          launch_kernel(
              float(), std::true_type(), std::integral_constant<int, 64>());
        else if (D == 96)
          launch_kernel(
              float(), std::true_type(), std::integral_constant<int, 96>());
        else if (D == 128)
          launch_kernel(
              float(), std::true_type(), std::integral_constant<int, 128>());
        else if (D == 256)
          launch_kernel(
              float(), std::true_type(), std::integral_constant<int, 256>());
      } else {
        if (D == 64)
          launch_kernel(
              float(), std::false_type(), std::integral_constant<int, 64>());
        else if (D == 96)
          launch_kernel(
              float(), std::false_type(), std::integral_constant<int, 96>());
        else if (D == 128)
          launch_kernel(
              float(), std::false_type(), std::integral_constant<int, 128>());
        else if (D == 256)
          launch_kernel(
              float(), std::false_type(), std::integral_constant<int, 256>());
      }
    } else if (o.dtype() == float16) {
      if (do_causal) {
        if (D == 64)
          launch_kernel(
              __half(), std::true_type(), std::integral_constant<int, 64>());
        else if (D == 96)
          launch_kernel(
              __half(), std::true_type(), std::integral_constant<int, 96>());
        else if (D == 128)
          launch_kernel(
              __half(), std::true_type(), std::integral_constant<int, 128>());
        else if (D == 256)
          launch_kernel(
              __half(), std::true_type(), std::integral_constant<int, 256>());
      } else {
        if (D == 64)
          launch_kernel(
              __half(), std::false_type(), std::integral_constant<int, 64>());
        else if (D == 96)
          launch_kernel(
              __half(), std::false_type(), std::integral_constant<int, 96>());
        else if (D == 128)
          launch_kernel(
              __half(), std::false_type(), std::integral_constant<int, 128>());
        else if (D == 256)
          launch_kernel(
              __half(), std::false_type(), std::integral_constant<int, 256>());
      }
    } else if (o.dtype() == bfloat16) {
      if (do_causal) {
        if (D == 64)
          launch_kernel(
              hip_bfloat16(),
              std::true_type(),
              std::integral_constant<int, 64>());
        else if (D == 96)
          launch_kernel(
              hip_bfloat16(),
              std::true_type(),
              std::integral_constant<int, 96>());
        else if (D == 128)
          launch_kernel(
              hip_bfloat16(),
              std::true_type(),
              std::integral_constant<int, 128>());
        else if (D == 256)
          launch_kernel(
              hip_bfloat16(),
              std::true_type(),
              std::integral_constant<int, 256>());
      } else {
        if (D == 64)
          launch_kernel(
              hip_bfloat16(),
              std::false_type(),
              std::integral_constant<int, 64>());
        else if (D == 96)
          launch_kernel(
              hip_bfloat16(),
              std::false_type(),
              std::integral_constant<int, 96>());
        else if (D == 128)
          launch_kernel(
              hip_bfloat16(),
              std::false_type(),
              std::integral_constant<int, 128>());
        else if (D == 256)
          launch_kernel(
              hip_bfloat16(),
              std::false_type(),
              std::integral_constant<int, 256>());
      }
    }
  }
}

} // namespace mlx::core
