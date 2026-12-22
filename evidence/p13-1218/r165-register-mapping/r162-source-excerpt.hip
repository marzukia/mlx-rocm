# R162 comparison source: 61b9b3f1d62fa8ec3e213259f033ae1e0ae1f4db mlx/backend/rocm/flash_attention_wmma.hip

126:   constexpr int WT = 16; // WMMA tile size
127:   // Stage Q/K/V one DW-wide head-dim slice at a time so the LDS footprint is
128:   // capped at the D=128 layout for any head dim (D=256 needs two slices). This
129:   // keeps the kernel within RDNA's 64 KB LDS budget while still using WMMA.
130:   constexpr int DW = (BLOCK_DW < D) ? BLOCK_DW : D;
131:   constexpr int N_DCHUNKS = (D + DW - 1) / DW;
132:   constexpr bool RETILE_LAYOUT = (BLOCK_M == 32 && BLOCK_N == 32 && BLOCK_DW == 64);
133:   // Full-width WMMA fragments need padding columns. Keep the shipped path
134:   // unchanged and restore the proven pads only in the re-tiled template.
135:   constexpr int Q_PAD = RETILE_LAYOUT ? DW + 4 : DW;
136:   constexpr int KV_PAD = RETILE_LAYOUT ? DW + 4 : DW;
137:   constexpr int S_PAD = RETILE_LAYOUT ? BLOCK_N + 4 : BLOCK_N;
138:   constexpr int P_PAD = RETILE_LAYOUT ? BLOCK_N + 4 : BLOCK_N;
139:   constexpr int M_TILES = BLOCK_M / WT;
140:   constexpr int N_TILES = BLOCK_N / WT;
141:   constexpr int DW_TILES = DW / WT;
142:   constexpr int D_TILES = (D + WT - 1) / WT;

176:   // ---- Shared memory layout ----
177:   // Q and K/P use unpadded LDS tiles. Scores and V use the temporary global
178:   // scratch buffer. The online-softmax state stays in per-lane registers.
179:   extern __shared__ char smem[];
180:   T* Q_sh = reinterpret_cast<T*>(smem);
181:   constexpr int Q_CHUNKS = RETILE_LAYOUT ? N_DCHUNKS : 1;
182:   T* KV_sh = Q_sh + BLOCK_M * Q_PAD * Q_CHUNKS;
183:   constexpr int V_FLOATS = (BLOCK_N * KV_PAD * (int)sizeof(T) + (int)sizeof(float) - 1) / (int)sizeof(float);

234:   // ---- Hoisted Q staging (the ATTN lever: Q is constant across K blocks;
235:   //      the per-K-block Q stage was a redundant global->LDS pass) ----
236:   for (int dc = 0; dc < N_DCHUNKS; dc++) {
237:     const int d0 = dc * DW;
238:     const int dwid = min(DW, D - d0);
239:     load_tile<T, Q_PAD>(
240:         Q_sh + (RETILE_LAYOUT ? dc * BLOCK_M * Q_PAD : 0), Q_base + d0,
241:         params.Q_strides[2], BLOCK_M, dwid, q_valid, tid, NTHREADS);
242:   }

292:         // by the k_frag load_matrix_sync (a WMMA-unit read); the workgroup
293:         // sync carries the scalar-to-matrix-unit flush.
294:         rocwmma::synchronize_workgroup();
295: 
296:         for (int d = 0; d < DW_TILES; d++) {
297:           frag_a q_frag;
298:           rocwmma::load_matrix_sync(
299:               q_frag, Q_sh + (RETILE_LAYOUT ? dc * BLOCK_M * Q_PAD : 0) +
300:                   wave * WT * Q_PAD + d * WT, Q_PAD);
301: 

792:   auto launch = [&](auto type_tag, auto causal_tag, auto dim_tag) {
793:     using DT = decltype(type_tag);
794:     constexpr bool C = decltype(causal_tag)::value;
795:     constexpr int DD = decltype(dim_tag)::value;
796:     print_occupancy(reinterpret_cast<const void*>(&rocm::kernel_sdpa_flash_wmma<DT, C, DD, BM, BN>), block.x, smem);
797:     enc.add_kernel_node_ex(
798:         &rocm::kernel_sdpa_flash_wmma<DT, C, DD, BM, BN, 64>,
799:         grid, block, static_cast<uint32_t>(smem),
800:         gpu_ptr<const DT>(q), gpu_ptr<const DT>(k),
801:         gpu_ptr<const DT>(v), gpu_ptr<DT>(o), lse_ptr, gpu_ptr<float>(scratch), p);
