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
//
// The WMMA variant (gated_delta_fused_wmma, 16-bit inputs only) offloads the
// six chunk GEMMs (kk, S0k, S0q, qk, state-update, y) to the gfx1201 matrix
// cores (rocwmma 16x16x16, f32 accumulators); the u-solve stays scalar.
// BLOCK_DV is 16 (one 16-row WMMA M-tile per block); the grid is
// (B*Hv, Dv/16). C is a template constant (32 or 64, host-dispatched).

#include "mlx/backend/rocm/device.h"
#include "mlx/backend/rocm/allocator.h"
#include "mlx/backend/rocm/kernel_utils.hpp"
#include "mlx/fast_primitives.h"
#include "mlx/ops.h"

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
#define ROCM_GDN_WMMA 1
#include <rocwmma/rocwmma.hpp>
#else
#define ROCM_GDN_WMMA 0
#endif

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
  int pmode; // 0 off, 1 alloc-only, 2 write, 3 print, 4 full (the fault bisect)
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

// 2x scan lever: N = M^{-1} for the unit-lower-triangular M (row-stride C),
// via the 2x2 block recursion. M = [[A, 0], [C, B]] ->
// M^{-1} = [[A^{-1}, 0], [-(B^{-1} C A^{-1}), B^{-1}]]. All f32, all 256
// threads (the forward substitution's 32-step serial read-after-write chain
// ran on 16 threads). The HxHxH GEMMs use one output per thread (H=16:
// 256 outputs, H=8: 64, H=4: 16, H=2: 4). `tmp` is an (C/2)x(C/2) block;
// the two sub-inversions get DISJOINT (C/4)x(C/4) quarters of it (no
// cross-call race).
template <int C, int S> // C = block size, S = row stride (S >= C; the sub-calls
__device__ void tri_inverse_split(const float* M, float* N, float* tmp, int tid,
                                  int nthreads) {
  // The two sub-inversions run on HALF the threads each (the groups are
  // parallel; the old sequential version doubled the critical path per
  // level). The GEMM steps spread H*H outputs over the group's threads.
  if constexpr (C == 1) {
    if (tid == 0)
      N[0] = 1.0f; // unit diagonal
  } else {
    constexpr int H = C / 2;
    constexpr int SH = H / 2;
    const int half = nthreads / 2;
    if (tid < half)
      tri_inverse_split<H, S>(M, N, tmp, tid, half);
    else
      tri_inverse_split<H, S>(M + H * S + H, N + H * S + H, tmp + SH * SH, tid - half, half);
    __syncthreads();
    for (int o = tid; o < H * H; o += nthreads) {
      const int r = o / H;
      const int c = o % H;
      float acc = 0.0f;
      for (int k = 0; k < H; ++k)
        acc += N[(H + r) * S + (H + k)] * M[(H + k) * S + c]; // T = Nb @ Cblock
      tmp[r * H + c] = acc;
    }
    __syncthreads();
    for (int o = tid; o < H * H; o += nthreads) {
      const int r = o / H;
      const int c = o % H;
      float acc = 0.0f;
      for (int k = 0; k < H; ++k)
        acc += tmp[r * H + k] * N[k * S + c]; // Nc = -(T @ Na)
      N[(H + r) * S + c] = -acc;
    }
  }
}

template <typename T, int BLOCK_DV>
__global__ void gated_delta_fused(
    const T* __restrict__ q, //  [B, T, Hk, Dk]
    const T* __restrict__ k, //  [B, T, Hk, Dk]
    const T* __restrict__ v, //  [B, T, Hv, Dv]
    const float* __restrict__ g, //  [B, T, Hv] (f32: the decay gate keeps full precision, the bf16 cast degraded the long-gen state)
    const float* __restrict__ beta, // [B, T, Hv] (f32)
    const float* __restrict__ state_in, // [B, Hv, Dv, Dk]
    T* __restrict__ y, // [B, T, Hv, Dv]
    float* __restrict__ state_out, // [B, Hv, Dv, Dk]
    const GdnParams p) {
  const int C = p.C;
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
  const float* g_ = g + (int64_t)b_idx * Tseq * Hv + hv_idx;
  const float* beta_ = beta + (int64_t)b_idx * Tseq * Hv + hv_idx;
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

  // Tail chunk (T % C != 0): parallel per-token recurrence (256 threads;
  // the old single-thread version took ~100us/token). Per token: decay,
  // kv dot (8 dots x 128, 32 lanes per dot), delta update, y dot.
  if (t < Tseq) {
    const int ntail = Tseq - t;
    for (int c = 0; c < ntail; ++c) {
      float gc = logf(fmaxf((float)g_[(int64_t)(t + c) * Hv], 1e-6f));
      float bcv = (float)beta_[(int64_t)(t + c) * Hv];
      for (int i = tid; i < BLOCK_DV * Dk; i += 256)
        S[i] *= expf(gc);
      __syncthreads();
      {
        const int i = tid / 32; // dv row (8 rows)
        const int l = tid % 32; // lane within the dot
        const int e = Dk / 32;  // elements per lane
        float kv = 0.0f;
        for (int d = l * e; d < (l + 1) * e; ++d)
          kv += S[i * Dk + d] * (float)k_[(int64_t)(t + c) * Hk * Dk + d];
        kv += __shfl_xor(kv, 16);
        kv += __shfl_xor(kv, 8);
        kv += __shfl_xor(kv, 4);
        kv += __shfl_xor(kv, 2);
        kv += __shfl_xor(kv, 1);
        float vcv = (float)v_[(int64_t)(t + c) * Hv * Dv + dv0 + i];
        float delta = bcv * (vcv - kv);
        for (int d = l * e; d < (l + 1) * e; ++d)
          S[i * Dk + d] += delta * (float)k_[(int64_t)(t + c) * Hk * Dk + d];
        __syncthreads();
        float oy = 0.0f;
        for (int d = l * e; d < (l + 1) * e; ++d)
          oy += S[i * Dk + d] * (float)q_[(int64_t)(t + c) * Hk * Dk + d];
        oy += __shfl_xor(oy, 16);
        oy += __shfl_xor(oy, 8);
        oy += __shfl_xor(oy, 4);
        oy += __shfl_xor(oy, 2);
        oy += __shfl_xor(oy, 1);
        if (l == 0)
          y_[(int64_t)(t + c) * Hv * Dv + dv0 + i] = (T)oy;
      }
      __syncthreads();
    }
  }

  for (int i = tid; i < BLOCK_DV * Dk; i += 256) {
    s_out[i] = S[i];
  }
}

// WMMA variant: the six chunk GEMMs (kk, S0k, S0q, qk, state-update, y) on the
// gfx1201 matrix cores (rocwmma 16x16x16, 16-bit operands, f32 accumulators).
// The u-solve (the stable decay-scaled lower-triangular form) is unchanged;
// it stays scalar (sequential in j, 16 dv-rows in parallel). BLOCK_DV is 16
// (one 16-row WMMA M-tile per block); the grid is (B*Hv, Dv/16).
//
// Operand staging: k/q fragments load straight from global (the row stride is
// Hk*Dk); the state, u and the y-score matrices stage through 16-bit LDS
// (f32 -> 16-bit rounds at the operand boundary; the recurrent state itself
// stays f32 in LDS). LDS: ~57KB at C=64 Dk=128 (the 64KB RDNA budget).
//
// rocwmma 16x16x16 layout (verified on this box): matrix_a row_major buffer
// is [M][K]; matrix_b row_major buffer is [K][N] (the standard A*B); matrix_b
// col_major buffer is [N][K] (the A*B^T shape). store_matrix_sync row_major
// writes [M][N].
template <typename T, int C>
__global__ void __launch_bounds__(256)
    gated_delta_fused_wmma(
        const T* __restrict__ q, //  [B, T, Hk, Dk]
        const T* __restrict__ k, //  [B, T, Hk, Dk]
        const T* __restrict__ v, //  [B, T, Hv, Dv]
        const float* __restrict__ g, //  [B, T, Hv] (f32: the decay gate keeps full precision)
        const float* __restrict__ beta, // [B, T, Hv] (f32)
        const float* __restrict__ state_in, // [B, Hv, Dv, Dk]
        T* __restrict__ y, // [B, T, Hv, Dv]
        float* __restrict__ state_out, // [B, Hv, Dv, Dk]
        float* __restrict__ dbg, // [128] debug dump (null = off)
        const GdnParams p) {
#if ROCM_GDN_WMMA
  constexpr int BLOCK_DV = 16;
  const int n = blockIdx.x;
  const int dv_block = blockIdx.y;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;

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
  const float* g_ = g + (int64_t)b_idx * Tseq * Hv + hv_idx;
  const float* beta_ = beta + (int64_t)b_idx * Tseq * Hv + hv_idx;
  T* y_ = y + (int64_t)b_idx * Tseq * Hv * Dv + hv_idx * Dv;

  const int dv0 = dv_block * BLOCK_DV;
  const float* s_in = state_in + ((int64_t)n * Dv + dv0) * Dk;
  float* s_out = state_out + ((int64_t)n * Dv + dv0) * Dk;

  // Phase profiling (block 0 only): per-phase cycles in
  // dbg[128 + ph], accumulated over all chunks of the block. Fault bisect:
  // pmode 1 (GDN_P_ALLOC) = the allocation only; 2 (GDN_P_WRITE) = the
  // writes, no printf; 3 (GDN_P_PRINT) = the printf, no writes; 4
  // (GDN_PROFILE) = the full path.
  const int pmode = p.pmode;
  const bool prof_write = (dbg != nullptr) && (pmode >= 2) && (n == 0) && (dv_block == 0);
  const bool prof_print = (dbg != nullptr) && (pmode == 3 || pmode == 4) && (n == 0) && (dv_block == 0);
  const bool prof_dump = (dbg != nullptr) && (pmode == 4) && (n == 0) && (dv_block == 0);
  uint64_t pstart = 0;
  auto pbegin = [&]() { if (prof_write) pstart = clock64(); };
  auto pend = [&](int ph) { if (prof_write) dbg[128 + ph] += (float)(clock64() - pstart); };

  extern __shared__ char ws_mem[];
  // Layout (C=64, Dk=128): ~51KB (the 64KB RDNA LDS budget). The S16 and Up
  // 16-bit stages are gone (the scalar f32 state path made them dead, the
  // 2x scan lever); E/D hold the precomputed decay factors.
  auto align16 = [](char* p) { return reinterpret_cast<char*>((reinterpret_cast<uintptr_t>(p) + 7) & ~uintptr_t(7)); };
  float* S = reinterpret_cast<float*>(ws_mem);                 // [BLOCK_DV][Dk] f32 (resident state)
  char* cp = ws_mem + BLOCK_DV * Dk * sizeof(float);
  float* small1 = reinterpret_cast<float*>(cp);             // [C][C] f32 (kk, then qk)
  cp = reinterpret_cast<char*>(small1) + C * C * sizeof(float);
  float* small3 = reinterpret_cast<float*>(cp);             // [BLOCK_DV][C] f32 (S0k, then S0q)
  cp = reinterpret_cast<char*>(small3) + BLOCK_DV * C * sizeof(float);
  float* vc = reinterpret_cast<float*>(cp);                // [C][BLOCK_DV] f32
  cp = reinterpret_cast<char*>(vc) + C * BLOCK_DV * sizeof(float);
  float* W0b = reinterpret_cast<float*>(cp);                // [C][BLOCK_DV] f32 (u)
  cp = reinterpret_cast<char*>(W0b) + C * BLOCK_DV * sizeof(float);
  float* Y = reinterpret_cast<float*>(cp);                  // [C][BLOCK_DV] f32
  cp = reinterpret_cast<char*>(Y) + C * BLOCK_DV * sizeof(float);
  T* W0b16 = reinterpret_cast<T*>(align16(cp));             // [C][BLOCK_DV] 16-bit (y B operand)
  cp = align16(reinterpret_cast<char*>(W0b16) + C * BLOCK_DV * sizeof(T));
  T* M = reinterpret_cast<T*>(cp);                          // [C][C+4] 16-bit (y A operand)
  cp = align16(reinterpret_cast<char*>(M) + C * (C + 4) * sizeof(T));
  float* Gc = reinterpret_cast<float*>(cp);                 // [C]
  float* bc = Gc + C;                                      // [C]
  // E/D (the decay factors) are C<=32 only: the C=64 layout has no LDS
  // headroom for D (C x C f32 = 16KB over the 64KB budget); the C=64 path
  // keeps the inline expf (the round-0 math).
  float* E = nullptr;
  float* D = nullptr;
  float* Mu = nullptr;   // = small1 (kk is consumed by the Mu materialization;
  // the phase-8 qk GEMM rewrites small1 fresh)
  float* Ninv = nullptr;  // [C][C] f32 (the only new buffer: 4KB)
  float* tri_tmp = nullptr; // the full Y buffer (512 floats): the two 128-thread
  // groups get disjoint 256-float halves (the thread-split tri_inverse)
  if constexpr (C <= 32) {
    E = bc + C;                                            // [C] (expf(Gc[j]))
    D = E + C;                                             // [C][C] (expf(Gc[j]-Gc[i]), j >= i)
    Mu = small1;                                           // [C][C] f32 (in-place over kk)
    Ninv = D + C * C;                                      // [C][C] f32
    tri_tmp = Y;                                          // 512 floats (2 x 256)
  }

  using frag_a = rocwmma::fragment<rocwmma::matrix_a, 16, 16, 16, T, rocwmma::row_major>;
  using frag_b = rocwmma::fragment<rocwmma::matrix_b, 16, 16, 16, T, rocwmma::row_major>;
  using frag_bt = rocwmma::fragment<rocwmma::matrix_b, 16, 16, 16, T, rocwmma::col_major>;
  using frag_acc = rocwmma::fragment<rocwmma::accumulator, 16, 16, 16, float>;

  for (int i = tid; i < BLOCK_DV * Dk; i += 256) {
    S[i] = s_in[i];
  }
  __syncthreads();

  int t = 0;
  for (; t + C <= Tseq; t += C) {
    pbegin();
    // Load the chunk's v, g, beta (the pad tokens: v=0, g=1 (log 0), beta=0).
    for (int i = tid; i < C * BLOCK_DV; i += 256) {
      int c = i / BLOCK_DV;
      int dv = i % BLOCK_DV;
      vc[i] = (float)v_[(int64_t)(t + c) * Hv * Dv + dv0 + dv];
    }
    for (int i = tid; i < C; i += 256) {
      Gc[i] = logf(fmaxf((float)g_[(int64_t)(t + i) * Hv], 1e-6f));
      bc[i] = (float)beta_[(int64_t)(t + i) * Hv];
    }
    __syncthreads();
    pend(0);
    pbegin();

    // Gc = inclusive cumsum (log decay, <= 0, decreasing).
    if (tid == 0) {
      float acc = 0.0f;
      for (int i = 0; i < C; ++i) {
        acc += Gc[i];
        Gc[i] = acc;
      }
    }
    __syncthreads();
    pend(1);
    pbegin();

    // Decay factors precomputed once per chunk (the 2x scan lever, C<=32):
    // E[j] = expf(Gc[j]), D[j][i] = expf(Gc[j] - Gc[i]) (j >= i). The u
    // loop, the state update and the M tri used to recompute these per dv
    // row (16x redundant expf). Bit-identical math (the same expf on the
    // same values). C=64 keeps the inline expf (no E/D, the LDS budget).
    if constexpr (C <= 32) {
      for (int i = tid; i < C; i += 256)
        E[i] = expf(Gc[i]);
      for (int i = tid; i < C * C; i += 256) {
        int j = i / C, jj = i % C;
        D[i] = (jj <= j) ? expf(Gc[j] - Gc[jj]) : 0.0f;
      }
      __syncthreads();
    }
    pend(2);
    pbegin();

    // kk = kc @ kc^T  [C, C] (small1). A [M][K] row, B [N][K] col (kc^T).
    for (int ti = wave; ti < (C / 16) * (C / 16); ti += 8) {
      int mt = ti / (C / 16);
      int nt = ti % (C / 16);
      frag_acc acc;
      rocwmma::fill_fragment(acc, 0.0f);
      for (int s = 0; s < Dk / 16; ++s) {
        frag_a a;
        frag_bt b;
        rocwmma::load_matrix_sync(a, k_ + (int64_t)(t + mt * 16) * Hk * Dk + s * 16, Hk * Dk);
        rocwmma::load_matrix_sync(b, k_ + (int64_t)(t + nt * 16) * Hk * Dk + s * 16, Hk * Dk, rocwmma::mem_col_major);
        rocwmma::mma_sync(acc, a, b, acc);
      }
      rocwmma::store_matrix_sync(small1 + mt * 16 * C + nt * 16, acc, C, rocwmma::mem_row_major);
    }
    rocwmma::synchronize_workgroup();
    pend(3);
    pbegin();

    // S0k = S @ kc^T  [BLOCK_DV, C] (small3). f32 state (no bf16 rounding):
    // the WMMA S16 operand lost the state's low bits on weak-decay heads
    // (the 2.7x divergence); the scalar f32 loop keeps the state exact.
    for (int i = tid; i < BLOCK_DV * C; i += 256) {
      int dv = i / C;
      int j = i % C;
      float acc = 0.0f;
      for (int d = 0; d < Dk; ++d) {
        acc += S[dv * Dk + d] * (float)k_[(int64_t)(t + j) * Hk * Dk + d];
      }
      small3[dv * C + j] = acc;
    }
    __syncthreads();
    pend(4);
    pbegin();

    // u = W0b = Mu^{-1} @ rhs  [C, BLOCK_DV] (the 2x scan lever: the forward
    // substitution's 32-step serial read-after-write chain (16 threads, ~90k
    // cycles/chunk) is replaced by the parallel triangular inverse (the 2x2
    // block recursion, all 256 threads, ~3k cycles) + the f32 GEMM). The u
    // matrix is Mu[j][i] = bc[j]*D[j][i]*kk[j][i] (j >= i, unit diagonal) -
    // the SAME per-term product as the old math (left-to-right); rhs[j][dv] =
    // bc[j]*vc[j][dv] - bc[j]*E[j]*S0k[dv][j]. The summation order changes
    // (the inverse's GEMM chains), so this is in-class, not bit-exact.
    if constexpr (C <= 32) {
      for (int i = tid; i < C * C; i += 256) {
        int j = i / C;
        int ii = i % C;
        // Unit lower-triangular: the diagonal is 1 (the old sum runs i < j
        // only; the diagonal term never appears).
        Mu[i] = (ii == j) ? 1.0f : (ii < j) ? bc[j] * D[i] * small1[i] : 0.0f;
      }
      __syncthreads();
      // Ninv's upper triangle is never written by tri_inverse (the lower
      // triangular inverse + the diagonal only); zero it before the solve
      // (uninitialized LDS garbage poisoned the W0b GEMM on the first run).
      for (int i = tid; i < C * C; i += 256)
        Ninv[i] = 0.0f;
      __syncthreads();
      tri_inverse_split<C, C>(Mu, Ninv, tri_tmp, tid, 256);
      __syncthreads();
      // rhs into Y (the buffer is dead during this phase; the y GEMM
      // rewrites it later).
      for (int i = tid; i < C * BLOCK_DV; i += 256) {
        int j = i / BLOCK_DV;
        int dv = i % BLOCK_DV;
        Y[i] = bc[j] * vc[j * BLOCK_DV + dv] -
            bc[j] * E[j] * small3[dv * C + j];
      }
      __syncthreads();
      // W0b = Ninv @ rhs (the f32 scalar GEMM, K = C; 2 outputs per thread).
      for (int i = tid; i < C * BLOCK_DV; i += 256) {
        int j = i / BLOCK_DV;
        int dv = i % BLOCK_DV;
        float acc = 0.0f;
        for (int k = 0; k < C; ++k)
          acc += Ninv[j * C + k] * Y[k * BLOCK_DV + dv];
        W0b[j * BLOCK_DV + dv] = acc;
      }
    } else {
      // C=64: the old serial forward substitution (the inverse buffers do not
      // fit the LDS budget at C=64; the model path is C=32).
      for (int j = 0; j < C; ++j) {
        if (tid < BLOCK_DV) {
          int dv = tid;
          float acc = bc[j] * vc[j * BLOCK_DV + dv] -
              bc[j] * expf(Gc[j]) * small3[dv * C + j];
          for (int i = 0; i < j; ++i) {
            acc -= bc[j] * expf(Gc[j] - Gc[i]) * small1[j * C + i] * 
                W0b[i * BLOCK_DV + dv];
          }
          W0b[j * BLOCK_DV + dv] = acc;
        }
      }
    }
    __syncthreads();
    pend(5);
    pbegin();

    // Stage the 16-bit y B operand (W0b16 = u). The Up staging is gone (the
    // state update reads the f32 W0b directly, the 2x scan lever).
    for (int i = tid; i < C * BLOCK_DV; i += 256) {
      W0b16[i] = (T)W0b[i];
    }
    __syncthreads();
    pend(6);
    pbegin();

    // S0q = S @ qc^T  [BLOCK_DV, C] (small3, overwrites S0k). f32 state
    // (no bf16 rounding), the same fix as S0k.
    for (int i = tid; i < BLOCK_DV * C; i += 256) {
      int dv = i / C;
      int j = i % C;
      float acc = 0.0f;
      for (int d = 0; d < Dk; ++d) {
        acc += S[dv * Dk + d] * (float)q_[(int64_t)(t + j) * Hk * Dk + d];
      }
      small3[dv * C + j] = acc;
    }
    __syncthreads();
    pend(7);
    pbegin();

    // qk = qc @ kc^T  [C, C] (small1, overwrites kk).
    for (int ti = wave; ti < (C / 16) * (C / 16); ti += 8) {
      int mt = ti / (C / 16);
      int nt = ti % (C / 16);
      frag_acc acc;
      rocwmma::fill_fragment(acc, 0.0f);
      for (int s = 0; s < Dk / 16; ++s) {
        frag_a a;
        frag_bt b;
        rocwmma::load_matrix_sync(a, q_ + (int64_t)(t + mt * 16) * Hk * Dk + s * 16, Hk * Dk);
        rocwmma::load_matrix_sync(b, k_ + (int64_t)(t + nt * 16) * Hk * Dk + s * 16, Hk * Dk, rocwmma::mem_col_major);
        rocwmma::mma_sync(acc, a, b, acc);
      }
      rocwmma::store_matrix_sync(small1 + mt * 16 * C + nt * 16, acc, C, rocwmma::mem_row_major);
    }
    rocwmma::synchronize_workgroup();
    pend(8);
    pbegin();

    // State update: S' = E[C-1] * S + sum_j D[C-1][j] * W0b[j] * k_j (the
    // decay factors from the precomputed E/D, the 2x scan lever). The delta
    // term is a scalar f32 loop over the f32 delta (W0b). The f32 state stays
    // in LDS; kc is read from global (the chunk's k rows are already in L2
    // from the kk GEMM).
    for (int i = tid; i < BLOCK_DV * Dk; i += 256) {
      int dv = i / Dk;
      int d = i % Dk;
      float acc = 0.0f;
      for (int j = 0; j < C; ++j) {
        if constexpr (C <= 32)
          acc += D[(C - 1) * C + j] * W0b[j * BLOCK_DV + dv] * (float)k_[(int64_t)(t + j) * Hk * Dk + d];
        else
          acc += expf(Gc[C - 1] - Gc[j]) * W0b[j * BLOCK_DV + dv] * (float)k_[(int64_t)(t + j) * Hk * Dk + d];
      }
      if constexpr (C <= 32)
        S[dv * Dk + d] = E[C - 1] * S[dv * Dk + d] + acc;
      else
        S[dv * Dk + d] = expf(Gc[C - 1]) * S[dv * Dk + d] + acc;
    }
    __syncthreads();
    pend(9);
    if (prof_dump && t == 0 && tid == 0) {
      // head 0, dv block 0, chunk 0: dump the state-update chain.
      int o = 0;
      for (int dv = 0; dv < 4; ++dv)
        for (int j = 0; j < 4; ++j) {
          dbg[o++] = small3[dv * C + j];  // S0k
        }
      for (int j = 0; j < 4; ++j)
        for (int i = 0; i < 4; ++i)
          dbg[o++] = small1[j * C + i];  // kk
      for (int j = 0; j < 4; ++j)
        for (int dv = 0; dv < 4; ++dv)
          dbg[o++] = W0b[j * BLOCK_DV + dv];  // u
      for (int j = 0; j < 4; ++j)
        for (int jj = 0; jj < 4; ++jj)
          dbg[o++] = D[j * C + jj];  // D (the decay factors)
      for (int dv = 0; dv < 4; ++dv)
        for (int d = 0; d < 4; ++d)
          dbg[o++] = S[dv * Dk + d];  // S' (after chunk 0)
      for (int j = 0; j < 4; ++j)
        dbg[o++] = Gc[j];
      for (int j = 0; j < 4; ++j)
        dbg[o++] = bc[j];
      for (int j = 0; j < 4; ++j)
        for (int dv = 0; dv < 4; ++dv)
          dbg[o++] = vc[j * BLOCK_DV + dv];
    }

    pbegin();
    // M = tri(qk * decay) [C, C] 16-bit: M[t][j] = qk[t][j] * D[t][j]
    // (j <= t, the decay <= 1), 0 above the diagonal (D precomputed; the
    // C=64 path keeps the inline expf).
    for (int i = tid; i < C * C; i += 256) {
      int tt = i / C;
      int jj = i % C;
      if constexpr (C <= 32)
        M[tt * (C + 4) + jj] = (jj <= tt) ?
            (T)(small1[tt * C + jj] * D[i]) : (T)0.0f;
      else
        M[tt * (C + 4) + jj] = (jj <= tt) ?
            (T)(small1[tt * C + jj] * expf(Gc[tt] - Gc[jj])) : (T)0.0f;
    }
    __syncthreads();
    pend(10);
    pbegin();

    // y GEMM: Y = M @ u  [C, BLOCK_DV] (Y). A [M][K] row, B [K][N] row (u
    // stored [token][dv] is the standard B).
    for (int ti = wave; ti < C / 16; ti += 8) {
      int mt = ti;
      frag_acc acc;
      rocwmma::fill_fragment(acc, 0.0f);
      for (int s = 0; s < C / 16; ++s) {
        frag_a a;
        frag_b b;
        rocwmma::load_matrix_sync(a, M + mt * 16 * (C + 4) + s * 16, C + 4);
        rocwmma::load_matrix_sync(b, W0b16 + s * 16, BLOCK_DV);
        rocwmma::mma_sync(acc, a, b, acc);
      }
      rocwmma::store_matrix_sync(Y + mt * 16 * BLOCK_DV, acc, BLOCK_DV, rocwmma::mem_row_major);
    }
    rocwmma::synchronize_workgroup();
    pend(11);
    pbegin();

    // y = exp(Gc[t]) * S0q + Y  [C, BLOCK_DV].
    for (int i = tid; i < C * BLOCK_DV; i += 256) {
      int tt = i / BLOCK_DV;
      int dv = i % BLOCK_DV;
      y_[(int64_t)(t + tt) * Hv * Dv + dv0 + dv] =
          (T)(expf(Gc[tt]) * small3[dv * C + tt] + Y[tt * BLOCK_DV + dv]);
    }
    __syncthreads();
    pend(12);
  }

  // Tail chunk (T % C != 0): parallel per-token recurrence (256 threads;
  // the old single-thread version took ~100us/token). Per token: decay,
  // kv dot (16 dots x 128, 16 lanes per dot), delta update, y dot.
  if (t < Tseq) {
    const int ntail = Tseq - t;
    for (int c = 0; c < ntail; ++c) {
      float gc = logf(fmaxf((float)g_[(int64_t)(t + c) * Hv], 1e-6f));
      float bcv = (float)beta_[(int64_t)(t + c) * Hv];
      for (int i = tid; i < BLOCK_DV * Dk; i += 256)
        S[i] *= expf(gc);
      __syncthreads();
      {
        const int i = tid / 16; // dv row (16 rows)
        const int l = tid % 16; // lane within the dot
        const int e = Dk / 16;  // elements per lane
        float kv = 0.0f;
        for (int d = l * e; d < (l + 1) * e; ++d)
          kv += S[i * Dk + d] * (float)k_[(int64_t)(t + c) * Hk * Dk + d];
        kv += __shfl_xor(kv, 8);
        kv += __shfl_xor(kv, 4);
        kv += __shfl_xor(kv, 2);
        kv += __shfl_xor(kv, 1);
        float vcv = (float)v_[(int64_t)(t + c) * Hv * Dv + dv0 + i];
        float delta = bcv * (vcv - kv);
        for (int d = l * e; d < (l + 1) * e; ++d)
          S[i * Dk + d] += delta * (float)k_[(int64_t)(t + c) * Hk * Dk + d];
        __syncthreads();
        float oy = 0.0f;
        for (int d = l * e; d < (l + 1) * e; ++d)
          oy += S[i * Dk + d] * (float)q_[(int64_t)(t + c) * Hk * Dk + d];
        oy += __shfl_xor(oy, 8);
        oy += __shfl_xor(oy, 4);
        oy += __shfl_xor(oy, 2);
        oy += __shfl_xor(oy, 1);
        if (l == 0)
          y_[(int64_t)(t + c) * Hv * Dv + dv0 + i] = (T)oy;
      }
      __syncthreads();
    }
  }

  for (int i = tid; i < BLOCK_DV * Dk; i += 256) {
    s_out[i] = S[i];
  }

  // Phase profiling readback (block 0 only): the per-phase cycles (all
  // chunks) + the tail. Phases: 0 load, 1 cumsum, 2 E/D, 3 kk, 4 S0k, 5 u,
  // 6 stage, 7 S0q, 8 qk, 9 state, 10 M, 11 y GEMM, 12 y combine.
  if (prof_print && tid == 0) {
    printf("GDNPHASE C=%d T=%d: %f %f %f %f %f %f %f %f %f %f %f %f\n",
           C, Tseq, dbg[128], dbg[129], dbg[130], dbg[131], dbg[132],
           dbg[133], dbg[134], dbg[135], dbg[136], dbg[137], dbg[138]);
  }
#else
  // Host-compile pass: empty body (the FA pattern: one function definition;
  // the device pass carries the real body).
  (void)q;
  (void)k;
  (void)v;
  (void)g;
  (void)beta;
  (void)state_in;
  (void)y;
  (void)state_out;
  (void)dbg;
  (void)p;
#endif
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
  int Dk = q.shape(3);
  int Dv = v.shape(3);
  if (q.dtype() == float32) {
    // The scalar path: the fixed C=32 layout (Dk=Dv=128).
    return Dk == 128 && Dv == 128;
  }
  if (q.dtype() != float16 && q.dtype() != bfloat16) {
    return false;
  }
  // The WMMA path: 16x16x16 tiles need 16-multiple dims; the LDS budget
  // (the ~57KB C=64 layout) caps Dk at 128.
  return Dk % 16 == 0 && Dv % 16 == 0 && Dk <= 128;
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

  // Chunk size: the dispatch input (generic constraint). Default 32 (the r4
  // adoption: the C=32 scan rework is 2.4x the C=64 standalone; the model
  // path default). 64 for the legacy config (MLX_GDN_CHUNK=64).
  int C = 32;
  const char* ce = std::getenv("MLX_GDN_CHUNK");
  if (ce != nullptr) {
    int cv = std::atoi(ce);
    if (cv == 32 || cv == 64) {
      C = cv;
    }
  }

  const bool wmma = (q.dtype() == float16 || q.dtype() == bfloat16);

  // Isolation path (the pin check): MLX_GDN_FORCE_SCALAR casts the 16-bit
  // inputs to f32 so the scalar kernel runs and the WMMA path is bypassed.
  array q2 = q, k2 = k, v2 = v;
  if (std::getenv("MLX_GDN_FORCE_SCALAR") != nullptr) {
    q2 = astype(q2, float32);
    k2 = astype(k2, float32);
    v2 = astype(v2, float32);
  }

  auto launch_scalar = [&](auto type_tag) {
    using DT = decltype(type_tag);
    constexpr int BLOCK_DV = 8;
    // The scalar layout is sized for C=32 (the C=64 variant is ~120KB, over
    // the 64KB RDNA LDS budget); the f32 path keeps C=32.
    constexpr int Csc = 32;
    dim3 grid(B * Hv, (Dv + BLOCK_DV - 1) / BLOCK_DV);
    dim3 block(256);
    int smem = (Csc * Dk) + // kc
        (Csc * Dk) + // qc
        (BLOCK_DV * Dk) + // S
        (Csc * Csc) + // small1 (kk)
        (Csc * Csc) + // qk
        (Csc * BLOCK_DV) + // small2 (vc)
        (Csc * BLOCK_DV) + // W0b (u)
        (BLOCK_DV * Csc) + // small3 (S0k -> S0q)
        (Csc + 1) + // Gc
        (Csc); // bc
    rocm::GdnParams params{B, T, Hk, Hv, Dk, Dv, gqa, Csc};
    encoder.add_kernel_node(
        &rocm::gated_delta_fused<DT, BLOCK_DV>,
        grid,
        block,
        smem * sizeof(float),
        gpu_ptr<DT>(q2),
        gpu_ptr<DT>(k2),
        gpu_ptr<DT>(v2),
        gpu_ptr<float>(g),
        gpu_ptr<float>(beta),
        gpu_ptr<float>(state_in),
        gpu_ptr<DT>(out),
        gpu_ptr<float>(state_out),
        params);
  };

  auto launch_wmma = [&](auto type_tag) {
    using DT = decltype(type_tag);
    if (std::getenv("GDN_DEBUG")) {
      fprintf(stderr, "GDN_DEBUG: launch_wmma DT=%s grid=(%d,%d) smem computed below\n",
              q.dtype() == float16 ? "f16" : "bf16", B * Hv, Dv / 16);
    }
    constexpr int BLOCK_DV = 16;
    dim3 grid(B * Hv, Dv / BLOCK_DV);
    dim3 block(256);
    // Same layout as the kernel's align16 walk (8-byte aligned 16-bit buffers;
    // each align step adds at most 7B of slack, the end carries 16B). The
    // S16/Up 16-bit stages are gone; E/D (the decay factors) are added.
    int smem = (int)BLOCK_DV * Dk * 4 +
        C * C * 4 + (int)BLOCK_DV * C * 4 + C * (int)BLOCK_DV * 4 +
        C * (int)BLOCK_DV * 4 + C * (int)BLOCK_DV * 4 +
        8 + C * (int)BLOCK_DV * 2 + 8 +
        C * (C + 4) * 2 + C * 4 + C * 4 + 16;
    if (C <= 32)
      smem += C * 4 + C * C * 4 +  // E + D (the decay factors)
          C * C * 4;  // Ninv (Mu reuses small1; tri_tmp reuses Y)
    rocm::GdnParams params{B, T, Hk, Hv, Dk, Dv, gqa, C, 0};
    // Phase profiling (fault bisect): the launcher allocates the dbg buffer
    // when any of GDN_PROFILE / GDN_P_ALLOC / GDN_P_WRITE / GDN_P_PRINT is
    // set; the kernel path is gated by pmode (the comment above the prof_*
    // definitions).
    float* dbg_buf = nullptr;
    if (std::getenv("GDN_PROFILE") != nullptr || std::getenv("GDN_P_ALLOC") != nullptr ||
        std::getenv("GDN_P_WRITE") != nullptr || std::getenv("GDN_P_PRINT") != nullptr) {
      auto dbg_alloc = rocm::malloc_async(4096 * sizeof(float), encoder);
      dbg_buf = (float*)dbg_alloc.raw_ptr();
      params.pmode = std::getenv("GDN_P_ALLOC") != nullptr ? 1 :
          std::getenv("GDN_P_WRITE") != nullptr ? 2 :
          std::getenv("GDN_P_PRINT") != nullptr ? 3 : 4;
    }
    if (C == 64) {
      encoder.add_kernel_node(
          &rocm::gated_delta_fused_wmma<DT, 64>,
          grid,
          block,
          smem,
          gpu_ptr<DT>(q2),
          gpu_ptr<DT>(k2),
          gpu_ptr<DT>(v2),
          gpu_ptr<float>(g),
          gpu_ptr<float>(beta),
          gpu_ptr<float>(state_in),
          gpu_ptr<DT>(out),
          gpu_ptr<float>(state_out),
          dbg_buf, // dbg (GDN_PROFILE)
          params);
    } else {
      encoder.add_kernel_node(
          &rocm::gated_delta_fused_wmma<DT, 32>,
          grid,
          block,
          smem,
          gpu_ptr<DT>(q2),
          gpu_ptr<DT>(k2),
          gpu_ptr<DT>(v2),
          gpu_ptr<float>(g),
          gpu_ptr<float>(beta),
          gpu_ptr<float>(state_in),
          gpu_ptr<DT>(out),
          gpu_ptr<float>(state_out),
          dbg_buf, // dbg (GDN_PROFILE)
          params);
    }
  };

  if (std::getenv("GDN_DEBUG")) {
    fprintf(stderr, "GDN_DEBUG: dtype=%s Dk=%d Dv=%d B=%d T=%d Hk=%d Hv=%d gqa=%d C=%d wmma=%d\n",
            q.dtype() == float32 ? "f32" : (q.dtype() == float16 ? "f16" : "bf16"),
            Dk, Dv, B, T, Hk, Hv, gqa, C, (int)wmma);
  }
  if (wmma) {
    if (q.dtype() == float16) {
      launch_wmma(__half());
    } else {
      launch_wmma(hip_bfloat16());
    }
  } else if (q.dtype() == float32) {
    launch_scalar(float());
  } else if (q.dtype() == float16) {
    launch_scalar(__half());
  } else {
    launch_scalar(hip_bfloat16());
  }

  if (std::getenv("GDN_DEBUG")) {
    hipError_t se = hipDeviceSynchronize();
    fprintf(stderr, "GDN_DEBUG: sync err %s (%d)\n", hipGetErrorString(se), (int)se);
  }
}

} // namespace mlx::core
