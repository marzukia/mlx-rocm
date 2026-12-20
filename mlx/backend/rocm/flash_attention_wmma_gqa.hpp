#pragma once

// R58: one block stages K/V once for three query heads. BM=16 keeps the
// complete grouped Q/K/V/P layout within the RDNA shared-memory limit. The
// WMMA tile order, BN=64, D=128, dtypes, and per-row accumulation order match
// the existing kernel. Other GQA factors and head dimensions use the original
// kernel.
template <typename T, bool do_causal>
__global__ void __launch_bounds__(96)
kernel_sdpa_flash_wmma_gqa3(
    const T* __restrict__ Q,
    const T* __restrict__ K,
    const T* __restrict__ V,
    T* __restrict__ O,
    float* __restrict__ LSE,
    const FAWmmaParams params) {
#if ROCM_FA_WMMA
  constexpr int WT = 16;
  constexpr int BM = 16;
  constexpr int BN = 64;
  constexpr int D = 128;
  constexpr int GQA = 3;
  constexpr int Q_PAD = D + 4;
  constexpr int KV_PAD = D + 4;
  constexpr int S_PAD = BN + 4;
  constexpr int P_PAD = BN + 4;
  constexpr int N_TILES = BN / WT;
  constexpr int D_TILES = D / WT;
  constexpr int WAVE = WARP_SIZE;
  if (WAVE != 32) return;
  const int NTHREADS = blockDim.x;
  const int tid = threadIdx.x;
  const int group = tid / WAVE;
  const int lane = tid % WAVE;
  const int bid_b = blockIdx.z;
  const int bid_kv_h = blockIdx.x;
  const int bid_h = bid_kv_h * GQA + group;
  const int q_start = blockIdx.y * BM;
  if (q_start >= params.qL) return;

  extern __shared__ char smem[];
  float* m_arr = reinterpret_cast<float*>(smem);
  float* l_arr = m_arr + GQA * BM;
  T* Q_sh = reinterpret_cast<T*>(l_arr + GQA * BM);
  T* K_sh = Q_sh + GQA * BM * Q_PAD;
  T* V_sh = K_sh + BN * KV_PAD;
  float* S_sh = reinterpret_cast<float*>(V_sh + BN * KV_PAD);
  T* P_sh = reinterpret_cast<T*>(S_sh + BM * S_PAD);
  T* K2_sh = P_sh + BM * P_PAD;
  float* wave_scale = reinterpret_cast<float*>(K2_sh + 32 * KV_PAD);
  unsigned char* flag_sh = reinterpret_cast<unsigned char*>(wave_scale + GQA * BM);

  using frag_a = rocwmma::fragment<rocwmma::matrix_a, WT, WT, WT, T, rocwmma::row_major>;
  using frag_b_col = rocwmma::fragment<rocwmma::matrix_b, WT, WT, WT, T, rocwmma::col_major>;
  using frag_b_row = rocwmma::fragment<rocwmma::matrix_b, WT, WT, WT, T, rocwmma::row_major>;
  using frag_acc = rocwmma::fragment<rocwmma::accumulator, WT, WT, WT, float>;

  frag_acc o_acc[D_TILES];
  for (int d = 0; d < D_TILES; d++) rocwmma::fill_fragment(o_acc[d], 0.0f);

  if (lane < BM) {
    const int row = group * BM + lane;
    m_arr[row] = -1e30f;
    l_arr[row] = 0.0f;
  }
  __syncthreads();

  const T* Q_base = Q + bid_b * params.Q_strides[0]
                      + bid_h * params.Q_strides[1]
                      + q_start * params.Q_strides[2];
  const int q_valid = min(BM, params.qL - q_start);
  load_tile<T, Q_PAD>(
      Q_sh + group * BM * Q_PAD, Q_base, params.Q_strides[2], BM, D, q_valid,
      lane, WAVE);
  rocwmma::synchronize_workgroup();

  for (int k_start = 0; k_start < params.kL; k_start += BN) {
    if constexpr (do_causal) {
      const int last_q = q_start + min(BM, params.qL - q_start) - 1;
      const int max_k_allowed = (params.kL - params.qL) + last_q;
      if (k_start > max_k_allowed) break;
    }
    const int k_valid = min(BN, params.kL - k_start);
    const T* K_base = K + bid_b * params.K_strides[0]
                        + bid_kv_h * params.K_strides[1]
                        + k_start * params.K_strides[2];
    const T* V_base = V + bid_b * params.V_strides[0]
                        + bid_kv_h * params.V_strides[1]
                        + k_start * params.V_strides[2];

    if (k_start == 0) {
      load_tile<T, KV_PAD>(
          K_sh, K_base, params.K_strides[2], BN, D, k_valid, tid, NTHREADS);
    } else {
      load_tile<T, KV_PAD>(
          K_sh + 32 * KV_PAD, K_base + 32 * params.K_strides[2],
          params.K_strides[2], 32, D, max(0, k_valid - 32), tid, NTHREADS);
    }
    load_tile<T, KV_PAD>(
        V_sh, V_base, params.V_strides[2], BN, D, k_valid, tid, NTHREADS);
    rocwmma::synchronize_workgroup();
    if (tid < GQA) flag_sh[tid] = 0;
    __syncthreads();

    for (int g = 0; g < GQA; g++) {
      __syncthreads();
      if (group == g) {
        frag_acc s_acc[N_TILES];
        for (int n = 0; n < N_TILES; n++) rocwmma::fill_fragment(s_acc[n], 0.0f);
        for (int d = 0; d < D_TILES; d++) {
          frag_a q_frag;
          rocwmma::load_matrix_sync(
              q_frag, Q_sh + group * BM * Q_PAD + d * WT, Q_PAD);
          for (int n = 0; n < N_TILES; n++) {
            frag_b_col k_frag;
            const T* k_row = (k_start == 0)
                ? K_sh + n * WT * KV_PAD
                : (n < 2 ? K2_sh + n * WT * KV_PAD
                        : K_sh + 32 * KV_PAD + (n - 2) * WT * KV_PAD);
            rocwmma::load_matrix_sync(k_frag, k_row + d * WT, KV_PAD);
            rocwmma::mma_sync(s_acc[n], q_frag, k_frag, s_acc[n]);
          }
        }
        for (int n = 0; n < N_TILES; n++) {
          for (int e = 0; e < s_acc[n].num_elements; e++) s_acc[n].x[e] *= params.scale;
          rocwmma::store_matrix_sync(
              S_sh + n * WT, s_acc[n], S_PAD, rocwmma::mem_row_major);
        }
      }
      rocwmma::synchronize_workgroup();

      if (group == g) {
        bool wave_need = false;
        #pragma unroll 1
        for (int r_local = 0; r_local < WT; r_local++) {
          const int row = group * BM + r_local;
          const int q_idx = q_start + r_local;
          const bool valid = q_idx < params.qL;
          float local_max = -1e30f;
          #pragma unroll
          for (int k = 0; k < BN / 32; k++) {
            const int j = lane + k * 32;
            bool use = valid && (k_start + j) < params.kL;
            if constexpr (do_causal) use = use && ((k_start + j) <= (params.kL - params.qL + q_idx));
            if (use) local_max = fmaxf(local_max, S_sh[r_local * S_PAD + j]);
          }
          local_max = fmaxf(local_max, __shfl_xor(local_max, 1));
          local_max = fmaxf(local_max, __shfl_xor(local_max, 2));
          local_max = fmaxf(local_max, __shfl_xor(local_max, 4));
          local_max = fmaxf(local_max, __shfl_xor(local_max, 8));
          local_max = fmaxf(local_max, __shfl_xor(local_max, 16));
          const float old_m = m_arr[row];
          const float old_l = l_arr[row];
          __syncwarp();
          const float new_m = fmaxf(old_m, local_max);
          const float scale_old = (old_m > -1e29f) ? exp2f((old_m - new_m) * 1.4426950408889634f) : 0.0f;
          wave_need = wave_need || (new_m > old_m);
          float local_sum = 0.0f;
          #pragma unroll
          for (int k = 0; k < BN / 32; k++) {
            const int j = lane + k * 32;
            bool use = valid && (k_start + j) < params.kL;
            if constexpr (do_causal) use = use && ((k_start + j) <= (params.kL - params.qL + q_idx));
            if (use) {
              const float p = exp2f((S_sh[r_local * S_PAD + j] - new_m) * 1.4426950408889634f);
              S_sh[r_local * S_PAD + j] = p;
              local_sum += p;
            } else {
              S_sh[r_local * S_PAD + j] = 0.0f;
            }
          }
          local_sum += __shfl_xor(local_sum, 1);
          local_sum += __shfl_xor(local_sum, 2);
          local_sum += __shfl_xor(local_sum, 4);
          local_sum += __shfl_xor(local_sum, 8);
          local_sum += __shfl_xor(local_sum, 16);
          if (lane == 0) {
            m_arr[row] = new_m;
            l_arr[row] = old_l * scale_old + local_sum;
            wave_scale[row] = scale_old;
          }
          __syncwarp();
        }
        wave_need = wave_need || __shfl_xor(wave_need, 1);
        wave_need = wave_need || __shfl_xor(wave_need, 2);
        wave_need = wave_need || __shfl_xor(wave_need, 4);
        wave_need = wave_need || __shfl_xor(wave_need, 8);
        wave_need = wave_need || __shfl_xor(wave_need, 16);
        if (lane == 0) flag_sh[group] = wave_need ? 1 : 0;
      }
      __syncthreads();
      const bool do_rescale = flag_sh[group] != 0;

      if (group == g) {
        const int total = BM * BN;
        const int per_t = (total + WAVE - 1) / WAVE;
        for (int i = 0; i < per_t; i++) {
          const int idx = i * WAVE + lane;
          if (idx < total) {
            const int r = idx / BN;
            const int c = idx % BN;
            P_sh[r * P_PAD + c] = static_cast<T>(S_sh[r * S_PAD + c]);
          }
        }
        const int pad_total = BM * (P_PAD - BN);
        const int pad_per_t = (pad_total + WAVE - 1) / WAVE;
        for (int i = 0; i < pad_per_t; i++) {
          const int idx = i * WAVE + lane;
          if (idx < pad_total) P_sh[(idx / (P_PAD - BN)) * P_PAD + BN + (idx % (P_PAD - BN))] = static_cast<T>(0.0f);
        }
      }
      rocwmma::synchronize_workgroup();

      constexpr int OT_PAD = WT + 4;
      float* o_tmp = reinterpret_cast<float*>(S_sh);
      for (int d = 0; d < D_TILES; d++) {
        if (group == g && do_rescale) {
          rocwmma::store_matrix_sync(o_tmp, o_acc[d], OT_PAD, rocwmma::mem_row_major);
        }
        rocwmma::synchronize_workgroup();
        if (group == g && do_rescale && lane < WT) {
          const float scale = wave_scale[group * BM + lane];
          for (int c = 0; c < WT; c++) o_tmp[lane * OT_PAD + c] *= scale;
        }
        rocwmma::synchronize_workgroup();
        if (group == g && do_rescale) {
          rocwmma::load_matrix_sync(o_acc[d], o_tmp, OT_PAD, rocwmma::mem_row_major);
        }
        __syncthreads();
      }

      for (int dl = 0; dl < D_TILES; dl++) {
        if (group == g) {
          for (int n = 0; n < N_TILES; n++) {
            frag_a p_frag;
            frag_b_row v_frag;
            rocwmma::load_matrix_sync(p_frag, P_sh + n * WT, P_PAD);
            rocwmma::load_matrix_sync(v_frag, V_sh + n * WT * KV_PAD + dl * WT, KV_PAD);
            rocwmma::mma_sync(o_acc[dl], p_frag, v_frag, o_acc[dl]);
          }
        }
        __syncthreads();
      }
      __syncthreads();
    }

    __syncthreads();
    if (k_start + BN < params.kL) {
      const int k2_valid = min(32, params.kL - k_start - BN);
      load_tile<T, KV_PAD>(
          K2_sh, K_base + BN * params.K_strides[2], params.K_strides[2],
          32, D, k2_valid, tid, NTHREADS);
      rocwmma::synchronize_workgroup();
    }
  }

  __syncthreads();
  constexpr int OT_PAD = WT + 4;
  float* o_tmp = reinterpret_cast<float*>(Q_sh + group * BM * Q_PAD);
  for (int d = 0; d < D_TILES; d++) {
    rocwmma::store_matrix_sync(o_tmp, o_acc[d], OT_PAD, rocwmma::mem_row_major);
    rocwmma::synchronize_workgroup();
    if (lane < WT) {
      const int q_idx = q_start + lane;
      if (q_idx < params.qL) {
        const float inv_l = (l_arr[group * BM + lane] > 0.0f) ? (1.0f / l_arr[group * BM + lane]) : 0.0f;
        T* dst = O + bid_b * params.O_strides[0]
                   + bid_h * params.O_strides[1]
                   + q_idx * params.O_strides[2] + d * WT;
        const float* src = o_tmp + lane * OT_PAD;
        for (int c = 0; c < WT; c++) dst[c] = static_cast<T>(src[c] * inv_l);
      }
    }
    __syncthreads();
  }
  if (LSE != nullptr && lane < WT) {
    const int q_idx = q_start + lane;
    if (q_idx < params.qL) {
      const float m = m_arr[group * BM + lane];
      const float l = l_arr[group * BM + lane];
      const float lse = (l > 0.0f) ? (m + logf(l)) : -1e30f;
      LSE[bid_b * params.LSE_strides[0] + bid_h * params.LSE_strides[1] + q_idx * params.LSE_strides[2]] = lse;
    }
  }
#endif
}

int sdpa_flash_wmma_gqa3_smem() {
  constexpr int GQA = 3, BM = 16, BN = 64, D = 128;
  constexpr int Q_PAD = D + 4, KV_PAD = D + 4, S_PAD = BN + 4, P_PAD = BN + 4;
  return 2 * GQA * BM * static_cast<int>(sizeof(float))
       + GQA * BM * Q_PAD * static_cast<int>(sizeof(uint16_t))
       + 2 * BN * KV_PAD * static_cast<int>(sizeof(uint16_t))
       + BM * S_PAD * static_cast<int>(sizeof(float))
       + BM * P_PAD * static_cast<int>(sizeof(uint16_t))
       + 32 * KV_PAD * static_cast<int>(sizeof(uint16_t))
       + GQA * BM * static_cast<int>(sizeof(float)) + GQA;
}
