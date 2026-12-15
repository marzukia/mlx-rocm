// Copyright © 2025 Apple Inc.
//
// Fused chunked gated-delta-net (GDN) forward for ROCm.
//
// Shape-generic in Hk, Hv (gqa), Dk, Dv; the chunk size C and the Dv block
// size BLOCK_DV are compile constants chosen to fit the 64KB LDS limit at
// Dk = Dv = 128. Implements the WY-form chunked scan (the same math the
// Metal `gated_delta_fused_chunk` kernel and the verified numpy prototype
// use). All decay is handled in the f32-shifted form (shift the per-chunk
// cumsum by its min so exp stays bounded; the chunk ends at its per-head
// min so exp(GC - m) ~ 1 for decaying heads). The identity matrix is built
// explicitly (no mx.eye dependency).
//
// Math (per (b, hv) head, per C-token chunk), S = state [Dv, Dk]:
//   Gc   = cumsum(log(g))           [C]
//   m    = min(Gc);  Gs = Gc - m
//   KKt  = kc @ kc^T               [C, C]
//   M    = I - tril(KKt*beta, -1); Ainv = M^-1   [C, C] (fwd substitution)
//   w    = Ainv @ (beta * kc)      [C, Dk]   (never materialized; see below)
//   Vp   = Ainv @ (exp(-Gs) beta vc) [C, Dv]
//   V0   = exp(-m) * Vp
//   temp = S0 @ w^T = (S0 @ (beta*kc)^T) @ Ainv^T   [Dv, C]  (two-step, no W)
//   Swu  = temp @ kc               [Dv, Dk]
//   vp   = Vp^T @ kc              [Dv, Dk]
//   S'   = exp(GC) (S0 - Swu) + exp(GC - m) vp
//   qs   = S0 @ q^T               [Dv, C]
//   P1   = tri_sum(qk * temp)     [C, Dv]
//   P2   = tri_sum(qk * V0)      [C, Dv]
//   y    = exp(Gc) (qs - P1 + P2)   [C, Dv]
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
  // Layout (C=32, BLOCK_DV=8, Dk=128): ~52KB total.
  float* kc = smem;                 // [C, Dk] 16KB (resident)
  float* qc = kc + C * Dk;         // [C, Dk] 16KB
  float* S = qc + C * Dk;          // [BLOCK_DV, Dk] 4KB
  float* Swu = S + BLOCK_DV * Dk;  // [BLOCK_DV, Dk] 4KB
  float* vp = Swu + BLOCK_DV * Dk; // [BLOCK_DV, Dk] 4KB
  float* small1 = vp + BLOCK_DV * Dk; // [C, C] 4KB (KKt -> Ainv)
  float* qk = small1 + C * C;         // [C, C] 4KB (qc @ kc^T, precomputed)
  float* small2 = qk + C * C;         // [C, BLOCK_DV] 1KB (vc)
  float* W0b = small2 + C * BLOCK_DV; // [C, BLOCK_DV] 1KB (W0 = Ainv@(bc*vc))
  float* Vpb = W0b + C * BLOCK_DV;    // [C, BLOCK_DV] 1KB (Vp = W0*exp(-Gs))
  float* small3 = Vpb + C * BLOCK_DV; // [BLOCK_DV, C] 1KB (temp1)
  float* tempb = small3 + BLOCK_DV * C; // [BLOCK_DV, C] 1KB (temp)
  float* P1 = tempb + BLOCK_DV * C;   // [C, BLOCK_DV] 1KB
  float* P2 = P1 + C * BLOCK_DV;      // [C, BLOCK_DV] 1KB (P2' = tri_sum(qk*exp(Gs diff)*W0))
  float* Gc = P2 + C * BLOCK_DV;      // [C+1]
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

    // Gc = inclusive cumsum; m = min(Gc) in Gc[C]; Gs = Gc - m.
    if (tid == 0) {
      float acc = 0.0f;
      float m = 1e30f;
      for (int i = 0; i < C; ++i) {
        acc += Gc[i];
        Gc[i] = acc;
        m = fminf(m, acc);
      }
      Gc[C] = m;
      for (int i = 0; i < C; ++i) {
        Gc[i] = Gc[i] - m; // Gs
      }
    }
    __syncthreads();

    // qk = qc @ kc^T  [C, C] (qk[c1, c2] = q_{c1} · k_{c2}), precomputed once.
    for (int c1 = tid / C; c1 < C; c1 += 256 / C) {
      for (int c2 = tid % C; c2 < C; c2 += 256 / C) {
        float acc = 0.0f;
        for (int d = 0; d < Dk; ++d) {
          acc += qc[c1 * Dk + d] * kc[c2 * Dk + d];
        }
        qk[c1 * C + c2] = acc;
      }
    }
    __syncthreads();

    const float m = Gc[C];

    // KKt = kc @ kc^T  [C, C] (small1).
    for (int c1 = tid / C; c1 < C; c1 += 256 / C) {
      for (int c2 = tid % C; c2 < C; c2 += 256 / C) {
        float acc = 0.0f;
        for (int d = 0; d < Dk; ++d) {
          acc += kc[c1 * Dk + d] * kc[c2 * Dk + d];
        }
        small1[c1 * C + c2] = acc;
      }
    }
    __syncthreads();

    // M = I - tril(KKt * bc, -1); Ainv = M^-1 (small1, in-place).
    if (tid == 0) {
      for (int i = 0; i < C; ++i) {
        for (int j = 0; j < C; ++j) {
          float ak = (i > j) ? (small1[i * C + j] * bc[i]) : 0.0f;
          small1[i * C + j] = (i == j) ? 1.0f : -ak;
        }
      }
      fwd_sub_inverse<C>(small1, small1);
    }
    __syncthreads();

    // temp1 = S @ (bc * kc)^T  [BLOCK_DV, C] (small3).
    for (int i = tid / C; i < BLOCK_DV; i += 256 / C) {
      for (int j = tid % C; j < C; j += 256 / C) {
        float acc = 0.0f;
        for (int d = 0; d < Dk; ++d) {
          acc += S[i * Dk + d] * bc[j] * kc[j * Dk + d];
        }
        small3[i * C + j] = acc;
      }
    }
    __syncthreads();

    // temp = temp1 @ Ainv^T  [BLOCK_DV, C] (tempb; small3 holds temp1).
    for (int i = tid / C; i < BLOCK_DV; i += 256 / C) {
      for (int j = tid % C; j < C; j += 256 / C) {
        float acc = 0.0f;
        for (int c = 0; c < C; ++c) {
          acc += small3[i * C + c] * small1[j * C + c]; // Ainv^T[c, j] = Ainv[j, c]
        }
        tempb[i * C + j] = acc;
      }
    }
    __syncthreads();

    // Swu = temp @ kc  [BLOCK_DV, Dk] (Swu).
    for (int i = tid / Dk; i < BLOCK_DV; i += 256 / Dk) {
      for (int j = tid % Dk; j < Dk; j += 256 / Dk) {
        float acc = 0.0f;
        for (int c = 0; c < C; ++c) {
          acc += tempb[i * C + c] * kc[c * Dk + j];
        }
        Swu[i * Dk + j] = acc;
      }
    }
    __syncthreads();

    // P1 = tri_sum(qk * temp)  [C, BLOCK_DV] (P1). Uses precomputed qk + tempb.
    for (int c1 = tid / BLOCK_DV; c1 < C; c1 += 256 / BLOCK_DV) {
      for (int dv = tid % BLOCK_DV; dv < BLOCK_DV; dv += 256 / BLOCK_DV) {
        float p1 = 0.0f;
        for (int c2 = 0; c2 <= c1; ++c2) {
          p1 += qk[c1 * C + c2] * tempb[dv * C + c2];
        }
        P1[c1 * BLOCK_DV + dv] = p1;
      }
    }
    __syncthreads();

    // qs = S @ qc^T  [BLOCK_DV, C] (small3, overwrites temp; P1/Swu done).
    for (int i = tid / C; i < BLOCK_DV; i += 256 / C) {
      for (int j = tid % C; j < C; j += 256 / C) {
        float acc = 0.0f;
        for (int d = 0; d < Dk; ++d) {
          acc += S[i * Dk + d] * qc[j * Dk + d];
        }
        small3[i * C + j] = acc;
      }
    }
    __syncthreads();

    // W0 = Ainv @ (bc * vc)  [C, BLOCK_DV] (W0b; reads vc from small2). No exp
    // factor (overflow-safe); Vp is derived from it below.
    for (int i = tid / BLOCK_DV; i < C; i += 256 / BLOCK_DV) {
      for (int j = tid % BLOCK_DV; j < BLOCK_DV; j += 256 / BLOCK_DV) {
        float acc = 0.0f;
        for (int c = 0; c < C; ++c) {
          acc += small1[i * C + c] * bc[c] * small2[c * BLOCK_DV + j];
        }
        W0b[i * BLOCK_DV + j] = acc;
      }
    }
    __syncthreads();

    // P2' = tri_sum(qk * exp(Gs[t]-Gs[j]) * W0)  [C, BLOCK_DV] (P2).
    // exp(Gs[c1]-Gs[c2]) = exp(Gc_orig[c1]-Gc_orig[c2]) <= 1 for c2 <= c1
    // (Gc_orig non-increasing), so this is overflow-safe.
    for (int c1 = tid / BLOCK_DV; c1 < C; c1 += 256 / BLOCK_DV) {
      for (int dv = tid % BLOCK_DV; dv < BLOCK_DV; dv += 256 / BLOCK_DV) {
        float p2 = 0.0f;
        for (int c2 = 0; c2 <= c1; ++c2) {
          p2 += qk[c1 * C + c2] * expf(Gc[c1] - Gc[c2]) *
              W0b[c2 * BLOCK_DV + dv];
        }
        P2[c1 * BLOCK_DV + dv] = p2;
      }
    }
    __syncthreads();

    // Vp = W0 * exp(-Gs)  [C, BLOCK_DV] (Vpb, elementwise; exp(-Gs) in (0,1]).
    for (int i = tid; i < C * BLOCK_DV; i += 256) {
      int c = i / BLOCK_DV;
      Vpb[i] = W0b[i] * expf(-Gc[c]);
    }
    __syncthreads();

    // vp = Vp^T @ kc  [BLOCK_DV, Dk] (vp). Reads Vp from Vpb.
    for (int i = tid / Dk; i < BLOCK_DV; i += 256 / Dk) {
      for (int j = tid % Dk; j < Dk; j += 256 / Dk) {
        float acc = 0.0f;
        for (int c = 0; c < C; ++c) {
          acc += Vpb[c * BLOCK_DV + i] * kc[c * Dk + j];
        }
        vp[i * Dk + j] = acc;
      }
    }
    __syncthreads();

    // State update: S' = exp(GC) (S - Swu) + exp(GC - m) vp.
    // exp(GC) = expf(Gs[C-1] + m) (single exp, finite in (0,1]);
    // exp(GC - m) = expf(Gs[C-1]) (= 1 when the chunk ends at its min).
    for (int i = tid; i < BLOCK_DV * Dk; i += 256) {
      S[i] = expf(Gc[C - 1] + m) * (S[i] - Swu[i]) + expf(Gc[C - 1]) * vp[i];
    }
    __syncthreads();

    // y = exp(Gc_orig) * (qs - P1) + P2'  [C, BLOCK_DV].
    // exp(Gc_orig) = expf(Gs + m) (single exp, finite in (0,1]).
    for (int i = tid; i < C * BLOCK_DV; i += 256) {
      int c1 = i / BLOCK_DV;
      int dv = i % BLOCK_DV;
      float val = expf(Gc[c1] + m) *
          (small3[dv * C + c1] - P1[c1 * BLOCK_DV + dv]) +
          P2[c1 * BLOCK_DV + dv];
      y_[(int64_t)(t + c1) * Hv * Dv + dv0 + dv] = (T)val;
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
      (BLOCK_DV * Dk) + // Swu
      (BLOCK_DV * Dk) + // vp
      (C * C) + // small1
      (C * C) + // qk
      (C * BLOCK_DV) + // small2 (vc)
      (C * BLOCK_DV) + // W0b (W0)
      (C * BLOCK_DV) + // Vpb (Vp)
      (BLOCK_DV * C) + // small3 (temp1)
      (BLOCK_DV * C) + // tempb (temp)
      (C * BLOCK_DV) + // P1
      (C * BLOCK_DV) + // P2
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
