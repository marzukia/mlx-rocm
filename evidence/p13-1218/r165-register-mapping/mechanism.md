# R165 register-rescale mapping read

STATUS=R165_SOURCE_READ_COMPLETE GPU_RUN=false BUILD=false CARD=false PRODUCT_CHANGE=NONE VLLM=UNTOUCHED ANCHOR=UNCHANGED.
ANSWER=NO_BLOCK_DW_DEPENDENCE. The mapping assumes the fixed 16x16 WMMA accumulator fragment layout, not the default BLOCK_DW=128 head-dim layout.
CORRECT_64_WIDE_BUILD_COULD_REPRODUCE_REFERENCE_WORDS=YES, provided full D=128 two-chunk accumulation and host/device staging are correct.
R162_QUALIFICATION=The one-line launch change did not establish that path: BM=64 and BN=64 keep RETILE_LAYOUT=false, Q_CHUNKS=1 while N_DCHUNKS=2, and Q staging is not chunked.
PREDICTION=A contract-correct 64-wide two-chunk build with matching host/device allocation emits adc48af7fc0a03dc and first8=[976,88835,540,52186,382,261,9800,3675]; another stream requires another computed-value contract to be investigated.

## Restored register-rescale lines

```hip
414:     if (do_rescale && params.r159) {
415:       // R159: scale each accumulator element in its register fragment. The
416:       // lane/element mapping is the banked R136 mapping; multiplication order
417:       // per element is unchanged and no O accumulator tile enters LDS.
418:       for (int d = 0; d < D_TILES; d++) {
419:         for (int e = 0; e < o_acc[d].num_elements; e++) {
420:           const int local_row = (lane < 16) ? e : 8 + e;
421:           o_acc[d].x[e] *= scale_reg[local_row];
422:         }
423:       }
424:     }
```

## Fragment and width constants

```hip
107: template <
108:     typename T,
109:     bool do_causal,
110:     int D,
111:     int BLOCK_M = 64,
112:     int BLOCK_N = 64,
113:     int BLOCK_DW = 128>
114: __global__ void __launch_bounds__(128, 4)
115:     kernel_sdpa_flash_wmma(
116:         const T* __restrict__ Q,
117:         const T* __restrict__ K,
118:         const T* __restrict__ V,
119:         T* __restrict__ O,
120:         // Optional logsumexp output (float32), shape [B,H,qL,1]. Null → skip.
121:         // Written as LSE_i = m_i + log(l_i) for FlashAttention-2 VJP.
122:         float* __restrict__ LSE,
123:         float* scratch,
124:         const FAWmmaParams params) {
125: #if ROCM_FA_WMMA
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
192:   // Fragment types
193:   using frag_a     = rocwmma::fragment<rocwmma::matrix_a,   WT, WT, WT, T, rocwmma::row_major>;
194:   using frag_b_col = rocwmma::fragment<rocwmma::matrix_b,   WT, WT, WT, T, rocwmma::col_major>;
195:   using frag_b_row = rocwmma::fragment<rocwmma::matrix_b,   WT, WT, WT, T, rocwmma::row_major>;
196:   using frag_acc   = rocwmma::fragment<rocwmma::accumulator, WT, WT, WT, float>;
197: 
198:   // Output accumulators: each wave owns D_TILES [16x16] f32 tiles
199:   frag_acc o_acc[D_TILES];
200:   for (int d = 0; d < D_TILES; d++)
201:     rocwmma::fill_fragment(o_acc[d], 0.0f);
202: 
203:   // R150 fallback: make the phase boundary depend on the accumulator registers.
204:   volatile float phase_sink = 0.0f;
205:   auto pbegin = [&]() { if (prof_write) pstart = clock64(); };
206:   auto pend = [&](int ph) {
207:     if (prof_write) {
208:       __threadfence();
209:       __builtin_amdgcn_sched_barrier(0x0008);
210:       __syncthreads();
211:       float sink = phase_sink;
212:       for (int d = 0; d < D_TILES; ++d)
213:         for (int e = 0; e < o_acc[d].num_elements; ++e)
214:           sink += o_acc[d].x[e];
215:       phase_sink = sink;
216:       __threadfence();
217:       const_cast<float*>(params.dbg)[128 + ph] += (float)(clock64() - pstart);
218:     }
219:   };
220: 
221:   // Each lane owns the state for its row within its wave. The owner is
222:   // lane r_local for row r_local; other lanes receive it by shuffle.
223:   float m_reg = -1e30f;
224:   float l_reg = 0.0f;
225:   float scale_reg[WT];
226:   #pragma unroll
227:   for (int init_lane = 0; init_lane < WT; ++init_lane) scale_reg[init_lane] = 0.0f;
```

## Host width and launch

```hip
688:   constexpr int BM = 64, BN = 64;
689:   constexpr int WT = 16;
690:   const char* retile_env = std::getenv("MLX_ROCM_RETILE_ATTENTION");
691:   const bool retile = retile_env && retile_env[0] == '1' && retile_env[1] == '\0';
692:   const char* r159_env = std::getenv("MLX_ROCM_R159");
693:   const bool r159 = !retile && r159_env && r159_env[0] == '1' && r159_env[1] == '\0';
694:   p.r159 = r159 ? 1 : 0;
695:   const int grid_bm = retile ? 32 : BM;
696:   const int grid_bn = retile ? 32 : BN;
697:   const int dw_max = retile ? 64 : (r159 ? 64 : 128);
698:   dim3 grid(H, (qL + grid_bm - 1) / grid_bm, B);
699:   // One full hardware wavefront per 16-row M-tile: 64 lanes on CDNA (MFMA),
700:   // 32 on RDNA (WMMA). rocWMMA maps the 16x16x16 fragment op onto the whole
701:   // wavefront, so the launched block width must track the device warp size.
702:   dim3 block((grid_bm / WT) * d.warp_size());
703: 
704:   // Q and K/P use unpadded LDS tiles. The global scratch holds S and V only.
705:   int smem = retile ? sdpa_flash_wmma_smem_retile(D, grid_bm, grid_bn, dw_max)
706:                     : sdpa_flash_wmma_smem(D, BM, BN, dw_max);
707:   const int DW = D < dw_max ? D : dw_max;
792:   auto launch = [&](auto type_tag, auto causal_tag, auto dim_tag) {
793:     using DT = decltype(type_tag);
794:     constexpr bool C = decltype(causal_tag)::value;
795:     constexpr int DD = decltype(dim_tag)::value;
796:     print_occupancy(reinterpret_cast<const void*>(&rocm::kernel_sdpa_flash_wmma<DT, C, DD, BM, BN>), block.x, smem);
797:     enc.add_kernel_node_ex(
798:         &rocm::kernel_sdpa_flash_wmma<DT, C, DD, BM, BN>,
799:         grid, block, static_cast<uint32_t>(smem),
800:         gpu_ptr<const DT>(q), gpu_ptr<const DT>(k),
801:         gpu_ptr<const DT>(v), gpu_ptr<DT>(o), lse_ptr, gpu_ptr<float>(scratch), p);
```
