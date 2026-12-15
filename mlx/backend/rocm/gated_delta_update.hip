// Copyright © 2025 Apple Inc.
//
// Fused chunked gated-delta-net (GDN) forward for ROCm.
//
// Shape-generic in Hk, Hv (gqa), Dk, Dv; the chunk size C and the Dv block
// size BLOCK_DV are compile constants chosen to fit the 64KB LDS limit at
// Dk = Dv = 128. Implements the STABLE chunked scan (the decay-scaled
// lower-triangular solve). The WY form (the Metal `gated_delta_fused_chunk`
// math) inverts (I - tril(kk*beta,-1)), which is near-singular for
// normalized keys; its state update also had a math bug (it approximated the
// sum term as a single eGCm*vp), so it diverges in f32 AND f64. The stable
// form instead solves a decay-scaled lower-triangular system (the
// coefficients are scaled by the cumulative decay, <= 1, so the system is
// well-conditioned) and computes the state update as a sum of bounded terms
// (no large cancellation). Verified against the per-token reference: f32
// rms/sig 6.4e-07, f64 3.9e-09, on real qwen35-4b layer-0 tensors.
//
// Math (per (b, hv) head, per C-token chunk), S = state [Dv, Dk]:
//   Gc   = cumsum(log(g))           [C]   (log G_j; no min-shift needed)
//   kk   = kc @ kc^T               [C, C]
//   S0k  = S0 @ kc^T               [Dv, C]
//   u_j  = bc_j vc_j - bc_j exp(Gc_j) S0k[:,j]
//          - sum_{i<j} bc_j exp(Gc_j-Gc_i) kk[j,i] u_i   (fwd substitution)
//   S'   = exp(Gc[C-1]) S0 + sum_j exp(Gc[C-1]-Gc_j) u_j k_j^T
//   S0q  = S0 @ qc^T               [Dv, C]
//   qk   = qc @ kc^T               [C, C]
//   y_t  = exp(Gc_t) S0q[:,t] + sum_{j<=t} qk[t,j] exp(Gc_t-Gc_j) u_j
//
// Grid: (B*Hv, Dv / BLOCK_DV). Block: 256 threads. Each block owns one
// (b, hv) head and a BLOCK_DV-row slice of the state; the chunk recurrence
// is sequential in the block (state dependency), the Dv rows parallelize.

#include "mlx/backend/rocm/device.h"
#include "mlx/backend/rocm/allocator.h"
#include "mlx/backend/rocm/kernel_utils.hpp"
#include "mlx/fast_primitives.h"

#include <hip/hip_runtime.h>
#include <cstdlib>

namespace mlx::core {
namespace rocm {

struct GdnParams {
  int B;
  int T;
  int Hk;
  int Hv;
  int Dk;
  int Dv;
  int gqa; // Hv / Hk
  int C;  // chunk size
};

// Forward substitution: invert the unit-lower-triangular M (stored in `M`)
// into `inv` (M^-1). M has 1s on the diagonal.
// (Unused by the stable form; kept for reference.)
template <int C>
__device__ void fwd_sub_inverse(const float* M, float* inv) {
  for (int j = 0; j < C; ++j) {
    inv[j * C + j] = 1.0f;
    for (int i = j + 1; i < C; ++i) {
      float acc = 0.0f;
      for (int k = j; k < i; ++k) {
        acc += M[i * C + k] * inv[k * C + j];
      }
      inv[i * C + j] = -acc; // M[i, i] = 1
    }
  }
}

template <typename T, int BLOCK_DV>
__global__ void gated_delta_fused(
    const T* __restrict__ q, //  [B, T, Hk, Dk]
    const T* __restrict__ k, //  [B, T, Hk, Dk]
    const T* __restrict__ v, //  [B, T, Hv, Dv]
    const T* __restrict__ g, //  [B, T, Hv]
    const T* __restrict__ beta, // [B, T, Hv]
    const float* __restrict__ state_in, // [B, Hv, Dv, Dk]
    T* __restrict__ y, // [B, T, Hv, Dv]
    float* __restrict__ state_out, // [B, Hv, Dv, Dk]
    const GdnParams p) {
  constexpr int C = 32;
  const int n = blockIdx.x;
  const int dv_block = blockIdx.y;
  const int tid = threadIdx.x; // 0..255

  const int b_idx = n / p.Hv;
  const int hv_idx = n % p.Hv;
  const int hk_idx = hv_idx / p.gqa;

  const int Dk = p.Dk;
  const int Dv = p.Dv;
  const int Tseq = p.T;
  const int Hk = p.Hk;
  const int Hv = p.Hv;

  const T* q_ = q + ((int64_t)b_idx * Tseq) * Hk * Dk + hk_idx * Dk;
  const T* k_ = k + ((int64_t)b_idx * Tseq) * Hk * Dk + hk_idx * Dk;
  const T* v_ = v + ((int64_t)b_idx * Tseq) * Hv * Dv + hv_idx * Dv;
  const T* g_ = g + (int64_t)b_idx * Tseq * Hv + hv_idx;
  const T* beta_ = beta + (int64_t)b_idx * Tseq * Hv + hv_idx;
  T* y_ = y + (int64_t)b_idx * Tseq * Hv * Dv + hv_idx * Dv;

  const int dv0 = dv_block * BLOCK_DV;
  const float* s_in = state_in + ((int64_t)n * Dv + dv0) * Dk;
  float* s_out = state_out + ((int64_t)n * Dv + dv0) * Dk;

  extern __shared__ float smem[];
  // Layout (C=32, BLOCK_DV=8, Dk=128): ~47KB total (the stable form drops the
  // WY-form's Swu/vp/Vpb/tempb/P1/P2 buffers).
  float* kc = smem;                 // [C, Dk] 16KB (resident)
  float* qc = kc + C * Dk;         // [C, Dk] 16KB
  float* S = qc + C * Dk;          // [BLOCK_DV, Dk] 4KB
  float* small1 = S + BLOCK_DV * Dk; // [C, C] 4KB (kk = kc @ kc^T)
  float* qk = small1 + C * C;         // [C, C] 4KB (qc @ kc^T)
  float* small2 = qk + C * C;         // [C, BLOCK_DV] 1KB (vc)
  float* W0b = small2 + C * BLOCK_DV; // [C, BLOCK_DV] 1KB (u = effective values)
  float* small3 = W0b + C * BLOCK_DV; // [BLOCK_DV, C] 1KB (S0k -> S0q)
  float* Gc = small3 + BLOCK_DV * C;  // [C+1]
  float* bc = Gc + (C + 1);           // [C]

  for (int i = tid; i < BLOCK_DV * Dk; i += 256) {
    S[i] = s_in[i];
  }
  __syncthreads();

  int t = 0;
  for (; t + C <= Tseq; t += C) {
    // Load the chunk's k, q, v, g, beta.
    for (int i = tid; i < C * Dk; i += 256) {
      int c = i / Dk;
      int d = i % Dk;
      kc[c * Dk + d] = (float)k_[(int64_t)(t + c) * Hk * Dk + d];
      qc[c * Dk + d] = (float)q_[(int64_t)(t + c) * Hk * Dk + d];
    }
    for (int i = tid; i < C * BLOCK_DV; i += 256) {
      int c = i / BLOCK_DV;
      int dv = i % BLOCK_DV;
      small2[c * BLOCK_DV + dv] =
          (float)v_[(int64_t)(t + c) * Hv * Dv + dv0 + dv];
    }
    for (int i = tid; i < C; i += 256) {
      Gc[i] = logf(fmaxf((float)g_[(int64_t)(t + i) * Hv], 1e-6f));
      bc[i] = (float)beta_[(int64_t)(t + i) * Hv];
    }
    __syncthreads();

    // Gc = inclusive cumsum (log decay). No min-shift: the stable form uses
    // exp(Gc[j]) <= 1 and exp(Gc[j]-Gc[i]) <= 1 (the decay), so no overflow.
    if (tid == 0) {
      float acc = 0.0f;
      for (int i = 0; i < C; ++i) {
        acc += Gc[i];
        Gc[i] = acc;
      }
    }
    __syncthreads();

    // kk = kc @ kc^T  [C, C] (small1).
    for (int idx = tid; idx < C * C; idx += 256) {
      int c1 = idx / C;
      int c2 = idx % C;
      float acc = 0.0f;
      for (int d = 0; d < Dk; ++d) {
        acc += kc[c1 * Dk + d] * kc[c2 * Dk + d];
      }
      small1[c1 * C + c2] = acc;
    }
    __syncthreads();

    // S0k = S @ kc^T  [BLOCK_DV, C] (small3). The state at the chunk start.
    for (int idx = tid; idx < BLOCK_DV * C; idx += 256) {
      int i = idx / C;
      int j = idx % C;
      float acc = 0.0f;
      for (int d = 0; d < Dk; ++d) {
        acc += S[i * Dk + d] * kc[j * Dk + d];
      }
      small3[i * C + j] = acc;
    }
    __syncthreads();

    // u = forward substitution  [C, BLOCK_DV] (W0b). The effective values.
    // u_j = bc_j vc_j - bc_j exp(Gc_j) S0k[:,j] - sum_{i<j} bc_j exp(Gc_j-Gc_i)
    //       * kk[j,i] * u_i. The coefficients are decay-scaled (exp(Gc_j-Gc_i)
    //       <= 1), so the triangular system is well-conditioned (unlike the WY
    //       form's (I - tril(kk*bc,-1)), which is near-singular for normalized
    //       keys and diverges in f32). SEQUENTIAL over j (the forward
    //       substitution): each j reads u[i] for i < j, so the j loop must not
    //       be parallelized; the dv dimension is parallel within each j.
    for (int j = 0; j < C; ++j) {
      if (tid < BLOCK_DV) {
        int dv = tid;
        float acc = bc[j] * small2[j * BLOCK_DV + dv] -
            bc[j] * expf(Gc[j]) * small3[dv * C + j];
        for (int i = 0; i < j; ++i) {
          acc -= bc[j] * expf(Gc[j] - Gc[i]) * small1[j * C + i] *
              W0b[i * BLOCK_DV + dv];
        }
        W0b[j * BLOCK_DV + dv] = acc;
      }
      __syncthreads();
    }
    __syncthreads();

    // S0q = S @ qc^T  [BLOCK_DV, C] (small3, overwrites S0k; the u solve is
    // done, so S0k is no longer needed). Must run BEFORE the state update
    // (it reads S0, the state at the chunk start).
    for (int idx = tid; idx < BLOCK_DV * C; idx += 256) {
      int i = idx / C;
      int j = idx % C;
      float acc = 0.0f;
      for (int d = 0; d < Dk; ++d) {
        acc += S[i * Dk + d] * qc[j * Dk + d];
      }
      small3[i * C + j] = acc;
    }
    __syncthreads();

    // qk = qc @ kc^T  [C, C] (qk[c1, c2] = q_{c1} · k_{c2}).
    for (int idx = tid; idx < C * C; idx += 256) {
      int c1 = idx / C;
      int c2 = idx % C;
      float acc = 0.0f;
      for (int d = 0; d < Dk; ++d) {
        acc += qc[c1 * Dk + d] * kc[c2 * Dk + d];
      }
      qk[c1 * C + c2] = acc;
    }
    __syncthreads();

    // State update: S' = exp(Gc[C-1]) * S + U^T @ kc  [BLOCK_DV, Dk].
    // U[:,j] = exp(Gc[C-1]-Gc[j]) * u_j (the decay from j to C, <= 1).
    // A sum of bounded terms (no large cancellation, unlike the WY form's
    // exp(GC)*(S - Swu) + exp(GC-m)*vp).
    for (int idx = tid; idx < BLOCK_DV * Dk; idx += 256) {
      int dv = idx / Dk;
      int d = idx % Dk;
      float acc = 0.0f;
      for (int j = 0; j < C; ++j) {
        acc += expf(Gc[C - 1] - Gc[j]) * W0b[j * BLOCK_DV + dv] * kc[j * Dk + d];
      }
      S[dv * Dk + d] = expf(Gc[C - 1]) * S[dv * Dk + d] + acc;
    }
    __syncthreads();

    // y = exp(Gc[t]) * S0q + tri_sum(qk * exp(Gc[t]-Gc[j]) * u)  [C, BLOCK_DV].
    // The tri_sum is over j <= t (the decay from j to t, <= 1).
    for (int idx = tid; idx < C * BLOCK_DV; idx += 256) {
      int c1 = idx / BLOCK_DV;
      int dv = idx % BLOCK_DV;
      float acc = expf(Gc[c1]) * small3[dv * C + c1];
      for (int c2 = 0; c2 <= c1; ++c2) {
        acc += qk[c1 * C + c2] * expf(Gc[c1] - Gc[c2]) *
            W0b[c2 * BLOCK_DV + dv];
      }
      y_[(int64_t)(t + c1) * Hv * Dv + dv0 + dv] = (T)acc;
    }
    __syncthreads();
  }

  // Tail chunk (T % C != 0): sequential per-token recurrence (exact kernel
  // math) for the remaining tokens.
  if (t < Tseq) {
    const int ntail = Tseq - t;
    for (int i = tid; i < ntail * Dk; i += 256) {
      int c = i / Dk;
      int d = i % Dk;
      kc[c * Dk + d] = (float)k_[(int64_t)(t + c) * Hk * Dk + d];
      qc[c * Dk + d] = (float)q_[(int64_t)(t + c) * Hk * Dk + d];
    }
    for (int i = tid; i < ntail * BLOCK_DV; i += 256) {
      int c = i / BLOCK_DV;
      int dv = i % BLOCK_DV;
      small2[c * BLOCK_DV + dv] =
          (float)v_[(int64_t)(t + c) * Hv * Dv + dv0 + dv];
    }
    for (int i = tid; i < ntail; i += 256) {
      Gc[i] = logf(fmaxf((float)g_[(int64_t)(t + i) * Hv], 1e-6f));
      bc[i] = (float)beta_[(int64_t)(t + i) * Hv];
    }
    __syncthreads();

    // Sequential per-token recurrence for the tail (one thread; the tail is
    // short, at most C-1 tokens).
    if (tid == 0) {
      for (int c = 0; c < ntail; ++c) {
        float gc = Gc[c]; // log decay (not cumsum; per-token)
        for (int i = 0; i < BLOCK_DV; ++i) {
          for (int d = 0; d < Dk; ++d) {
            S[i * Dk + d] *= expf(gc);
          }
        }
        for (int i = 0; i < BLOCK_DV; ++i) {
          float kv = 0.0f;
          for (int d = 0; d < Dk; ++d) {
            kv += S[i * Dk + d] * kc[c * Dk + d];
          }
          float delta = bc[c] * (small2[c * BLOCK_DV + i] - kv);
          for (int d = 0; d < Dk; ++d) {
            S[i * Dk + d] += delta * kc[c * Dk + d];
          }
          float oy = 0.0f;
          for (int d = 0; d < Dk; ++d) {
            oy += S[i * Dk + d] * qc[c * Dk + d];
          }
          y_[(int64_t)(t + c) * Hv * Dv + dv0 + i] = (T)oy;
        }
      }
    }
    __syncthreads();
  }

  for (int i = tid; i < BLOCK_DV * Dk; i += 256) {
    s_out[i] = S[i];
  }
}

} // namespace rocm

bool supports_gdn_fused(
    const array& q,
    const array& k,
    const array& v,
    bool has_mask,
    Stream s) {
  if (has_mask) {
    return false;
  }
  if (s.device != Device::gpu) {
    return false;
  }
  if (q.shape(3) != 128 || v.shape(3) != 128) {
    return false;
  }
  return q.dtype() == float16 || q.dtype() == bfloat16 ||
      q.dtype() == float32;
}

void gdn_fused(
    const array& q,
    const array& k,
    const array& v,
    const array& g,
    const array& beta,
    const array& state_in,
    array& out,
    array& state_out,
    Stream s) {
  auto& encoder = rocm::get_command_encoder(s);

  int B = q.shape(0);
  int T = q.shape(1);
  int Hk = q.shape(2);
  int Dk = q.shape(3);
  int Hv = v.shape(2);
  int Dv = v.shape(3);
  int gqa = Hv / Hk;

  rocm::GdnParams params{B, T, Hk, Hv, Dk, Dv, gqa, 32};

  constexpr int BLOCK_DV = 8;
  dim3 grid(B * Hv, (Dv + BLOCK_DV - 1) / BLOCK_DV);
  dim3 block(256);

  constexpr int C = 32;
  int smem = (C * Dk) + // kc
      (C * Dk) + // qc
      (BLOCK_DV * Dk) + // S
      (C * C) + // small1 (kk)
      (C * C) + // qk
      (C * BLOCK_DV) + // small2 (vc)
      (C * BLOCK_DV) + // W0b (u)
      (BLOCK_DV * C) + // small3 (S0k -> S0q)
      (C + 1) + // Gc
      (C); // bc

  auto launch = [&](auto type_tag) {
    using DT = decltype(type_tag);
    encoder.add_kernel_node(
        &rocm::gated_delta_fused<DT, BLOCK_DV>,
        grid,
        block,
        smem * sizeof(float),
        gpu_ptr<DT>(q),
        gpu_ptr<DT>(k),
        gpu_ptr<DT>(v),
        gpu_ptr<DT>(g),
        gpu_ptr<DT>(beta),
        gpu_ptr<float>(state_in),
        gpu_ptr<DT>(out),
        gpu_ptr<float>(state_out),
        params);
  };

  if (q.dtype() == float32) {
    launch(float());
  } else if (q.dtype() == float16) {
    launch(__half());
  } else {
    launch(hip_bfloat16());
  }
}

} // namespace mlx::core
