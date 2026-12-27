# R193 source excerpt; line numbers are from the execution source

## lines 95-105
95:   // Zero padding columns
96:   const int pad = STRIDE - cols;
97:   if (pad > 0) {
98:     const int total_pad = rows * pad;
99:     const int per_p = (total_pad + nthreads - 1) / nthreads;
100:     for (int i = 0; i < per_p; i++) {
101:       int idx = i * nthreads + tid;
102:       if (idx < total_pad) {
103:         int r = idx / pad;
104:         dst[r * STRIDE + cols + (idx % pad)] = static_cast<T>(0.0f);
105:       }

## lines 110-150
110: template <
111:     typename T,
112:     bool do_causal,
113:     int D,
114:     int BLOCK_M = 64,
115:     int BLOCK_N = 64,
116:     int BLOCK_DW = 128, bool KEY128 = false, int M_CHUNKS = 1, int SPLIT_COUNT = 1>
117: __global__ void __launch_bounds__(128, 4)
118:     kernel_sdpa_flash_wmma(
119:         const T* __restrict__ Q,
120:         const T* __restrict__ K,
121:         const T* __restrict__ V,
122:         T* __restrict__ O,
123:         // Optional logsumexp output (float32), shape [B,H,qL,1]. Null → skip.
124:         // Written as LSE_i = m_i + log(l_i) for FlashAttention-2 VJP.
125:         float* __restrict__ LSE,
126:         float* scratch,
127:         const FAWmmaParams params) {
128: #if ROCM_FA_WMMA
129:   constexpr int WT = 16; // WMMA tile size
130:   constexpr int CHUNK_M = BLOCK_M / M_CHUNKS;
131:   static_assert(M_CHUNKS == 1 || M_CHUNKS == 2, "unsupported M chunk count");
132:   static_assert(BLOCK_M % M_CHUNKS == 0, "M chunks must be equal");
133:   static_assert(CHUNK_M % WT == 0, "M chunk must contain whole WMMA tiles");
134:   // Stage Q/K/V one DW-wide head-dim slice at a time so the LDS footprint is
135:   // capped at the D=128 layout for any head dim (D=256 needs two slices). This
136:   // keeps the kernel within RDNA's 64 KB LDS budget while still using WMMA.
137:   constexpr int DW = (BLOCK_DW < D) ? BLOCK_DW : D;
138:   constexpr int N_DCHUNKS = (D + DW - 1) / DW;
139:   constexpr bool RETILE_LAYOUT = (BLOCK_M == 32 && BLOCK_N == 32 && BLOCK_DW == 64);
140:   // Full-width WMMA fragments need padding columns. Keep the shipped path
141:   // unchanged and restore the proven pads only in the re-tiled template.
142:   // R14: KEY128 serializes two 64-column chunks through one staging region.
143:   constexpr int KEY_CHUNKS = KEY128 ? 2 : 1;
144:   constexpr int CHUNK_N = KEY128 ? 64 : BLOCK_N;
145:   constexpr int Q_PAD = RETILE_LAYOUT ? DW + 4 : DW;
146:   constexpr int KV_PAD = RETILE_LAYOUT ? DW + 4 : DW;
147:   constexpr int S_PAD = KEY128 ? CHUNK_N : (RETILE_LAYOUT ? BLOCK_N + 4 : BLOCK_N);
148:   constexpr int P_PAD = KEY128 ? CHUNK_N : (RETILE_LAYOUT ? BLOCK_N + 4 : BLOCK_N);
149:   constexpr int M_TILES = CHUNK_M / WT;
150:   constexpr int N_TILES = BLOCK_N / WT;

## lines 186-204
186:   // ---- Shared memory layout ----
187:   // Q and K/P use unpadded LDS tiles. Scores and V use the temporary global
188:   // scratch buffer. The online-softmax state stays in per-lane registers.
189:   extern __shared__ char smem[];
190:   T* Q_sh = reinterpret_cast<T*>(smem);
191:   // R168: the D=128 R159 path reuses one 64-wide Q chunk. Other paths keep
192:   // their existing chunk layout and accumulation order.
193:   constexpr bool REUSE_Q_CHUNK = (BLOCK_DW == 64 && CHUNK_M == 64 && D == 128);
194:   constexpr int Q_CHUNKS = REUSE_Q_CHUNK ? 1 : ((BLOCK_DW == 64) ? N_DCHUNKS : 1);
195:   T* KV_sh = Q_sh + CHUNK_M * Q_PAD * Q_CHUNKS;
196:   constexpr int V_FLOATS = (CHUNK_N * KV_PAD * (int)sizeof(T) + (int)sizeof(float) - 1) / (int)sizeof(float);
197:   constexpr int SCORE_FLOATS = CHUNK_M * S_PAD;
198:   constexpr int STAGING_FLOATS = (SCORE_FLOATS > V_FLOATS) ? SCORE_FLOATS : V_FLOATS;
199:   constexpr size_t V_STRIDE = STAGING_FLOATS;
200:   const size_t block_linear =
201:       (static_cast<size_t>(blockIdx.z) * gridDim.x * gridDim.y) +
202:       static_cast<size_t>(blockIdx.y) * gridDim.x + blockIdx.x;
203:   float* S_global = scratch + block_linear * V_STRIDE;
204:   T* V_global = reinterpret_cast<T*>(S_global);

## lines 443-457
443:   const int k_blocks = (params.kL + BLOCK_N - 1) / BLOCK_N;
444:   const int blocks_per_split = (k_blocks + SPLIT_COUNT - 1) / SPLIT_COUNT;
445:   const int k_begin = split_index * blocks_per_split * BLOCK_N;
446:   const int k_end = min(params.kL, (split_index + 1) * blocks_per_split * BLOCK_N);
447:   for (int k_start = k_begin; k_start < k_end; k_start += BLOCK_N) {
448:     pbegin();
449: 
450:     // Causal skip: if entire K block is after all queries' causal limits
451:     if constexpr (do_causal) {
452:       int last_q = q_start + min(CHUNK_M, params.qL - q_start) - 1;
453:       int max_k_allowed = (params.kL - params.qL) + last_q;
454:       if (k_start > max_k_allowed) break;
455:     }
456: 
457:     int k_valid = min(BLOCK_N, params.kL - k_start);

## lines 464-518
464:     // ---- S = Q @ K^T via WMMA, accumulated over the head dim in DW slices ----
465:     // Each wave computes S[wave*16 : (wave+1)*16, 0:BLOCK_N]. For D>DW the Q/K
466:     // slices are staged and consumed one DW-wide chunk at a time so LDS stays
467:     // bounded; s_acc carries the partial dot products across chunks.
468:     {
469:       frag_acc s_acc[N_TILES];
470:       for (int n = 0; n < N_TILES; n++)
471:         rocwmma::fill_fragment(s_acc[n], 0.0f);
472: 
473:       for (int dc = 0; dc < N_DCHUNKS; dc++) {
474:         const int d0 = dc * DW;
475:         const int dwid = min(DW, D - d0);
476:         if constexpr (REUSE_Q_CHUNK) {
477:           load_tile<T, Q_PAD>(
478:               Q_sh, Q_base + d0, params.Q_strides[2], CHUNK_M, dwid, q_valid,
479:               tid, NTHREADS);
480:           rocwmma::synchronize_workgroup();
481:         }
482:         // K2 (the partial K double buffer): the first block stages all 64 rows
483:         // into KV_sh; every later block stages only rows 32-63 (rows 0-31
484:         // were prefetched into K2_sh by the previous block, hidden behind the
485:         // P-convert + P GEMM + O GEMM). Rows beyond k_valid are zeroed by the
486:         // load_tile valid-row handling. K2 engages only for the single-chunk
487:         // shapes (N_DCHUNKS == 1, D <= DW): the double-chunk D=256 shape would
488:         // need a 32 x (D+4) tile (16.6KB, 67.0KB total, over the 64KB cap),
489:         // and the D=256 faces (gemma/qwen35/nemotron) already clear 80%, so
490:         // they keep the original full-load path.
491:         load_tile<T, KV_PAD>(
492:             KV_sh, K_base + d0, params.K_strides[2], BLOCK_N, dwid, k_valid,
493:             tid, NTHREADS);
494:         // Class fix (the RCA 12-17 site audit): the K_sh scalar write is read
495:         // by the k_frag load_matrix_sync (a WMMA-unit read); the workgroup
496:         // sync carries the scalar-to-matrix-unit flush.
497:         rocwmma::synchronize_workgroup();
498: 
499:         for (int d = 0; d < DW_TILES; d++) {
500:           frag_a q_frag;
501:           rocwmma::load_matrix_sync(
502:               q_frag, Q_sh + ((BLOCK_DW == 64 && !REUSE_Q_CHUNK) ? dc * CHUNK_M * Q_PAD : 0) +
503:                   wave * WT * Q_PAD + d * WT, Q_PAD);
504: 
505:           for (int n = 0; n < N_TILES; n++) {
506:             frag_b_col k_frag;
507:             // K2: the first block (and the double-chunk D=256 shape) reads
508:             // all four 16-row tiles from KV_sh; later single-chunk blocks
509:             // read tiles 0-1 (rows 0-31) from K2_sh and tiles 2-3 (rows
510:             // 32-63) from KV_sh at the 32-row offset.
511:             const T* k_row = KV_sh + n * WT * KV_PAD;
512:             rocwmma::load_matrix_sync(
513:                 k_frag, k_row + d * WT, KV_PAD);
514:             rocwmma::mma_sync(s_acc[n], q_frag, k_frag, s_acc[n]);
515:           }
516:         }
517:         __syncthreads();
518:       }

## lines 547-606
547:     // Cooperative wave-32 online softmax. Lane r_local owns row r_local's
548:     // m/l/scale state in registers; all lanes participate in the reductions.
549:     constexpr float LOG2E = 1.4426950408889634f;
550:     constexpr int VALS_PER_LANE = CHUNK_N / 32; // 2 for BLOCK_N=64
551:     #pragma unroll 1
552:     for (int r_local = 0; r_local < WT; ++r_local) {
553:       int row = wave * WT + r_local;
554:       int q_idx = q_start + row;
555:       bool valid = q_idx < params.qL;
556:       float local_max = -1e30f;
557:       #pragma unroll
558:       for (int k = 0; k < VALS_PER_LANE; ++k) {
559:         int j = half * CHUNK_N + lane + k * 32;
560:         bool use = valid && (chunk_start + lane + k * 32) < params.kL;
561:         if constexpr (do_causal)
562:           use = use && ((chunk_start + lane + k * 32) <= (params.kL - params.qL + q_idx));
563:         if (use)
564:           local_max = fmaxf(local_max, S_global[row * S_PAD + j]);
565:       }
566:       local_max = fmaxf(local_max, __shfl_xor(local_max, 1));
567:       local_max = fmaxf(local_max, __shfl_xor(local_max, 2));
568:       local_max = fmaxf(local_max, __shfl_xor(local_max, 4));
569:       local_max = fmaxf(local_max, __shfl_xor(local_max, 8));
570:       local_max = fmaxf(local_max, __shfl_xor(local_max, 16));
571:       float old_m = (lane == r_local) ? m_reg : 0.0f;
572:       old_m = __shfl_sync(__activemask(), old_m, r_local);
573:       float old_l = (lane == r_local) ? l_reg : 0.0f;
574:       old_l = __shfl_sync(__activemask(), old_l, r_local);
575:       float new_m = fmaxf(old_m, local_max);
576:       float scale_old =
577:           (old_m > -1e29f) ? exp2f((old_m - new_m) * LOG2E) : 0.0f;
578: 
579:       float local_sum = 0.0f;
580:       #pragma unroll
581:       for (int k = 0; k < VALS_PER_LANE; ++k) {
582:         int j = half * CHUNK_N + lane + k * 32;
583:         bool use = valid && (chunk_start + lane + k * 32) < params.kL;
584:         if constexpr (do_causal)
585:           use = use && ((chunk_start + lane + k * 32) <= (params.kL - params.qL + q_idx));
586:         if (use) {
587:           float p = exp2f((S_global[row * S_PAD + j] - new_m) * LOG2E);
588:           S_global[row * S_PAD + j] = p;
589:           local_sum += p;
590:         } else {
591:           S_global[row * S_PAD + j] = 0.0f;
592:         }
593:       }
594:       local_sum += __shfl_xor(local_sum, 1);
595:       local_sum += __shfl_xor(local_sum, 2);
596:       local_sum += __shfl_xor(local_sum, 4);
597:       local_sum += __shfl_xor(local_sum, 8);
598:       local_sum += __shfl_xor(local_sum, 16);
599: 
600:       if (lane == r_local) {
601:         m_reg = new_m;
602:         l_reg = old_l * scale_old + local_sum;
603:       }
604:       // R144: broadcast each row's scale to every lane and retain it for
605:       // that row's later rescale.
606:       scale_reg[r_local] = __shfl_sync(__activemask(), scale_old, r_local);

## lines 616-677
616:     // ---- Rescale O accumulators by scale_old (conditional + batched) ----
617:     // Since the fragment layout is opaque, store→scale→reload via shared
618:     // memory. R142 keeps the requested batch and grows the re-tile launch
619:     // window so the complete two-wave staging fits after KV_sh. The
620:     // per-element scale is unchanged (bit-exact).
621:     if (do_rescale && params.r159) {
622:       // R159: scale each accumulator element in its register fragment. The
623:       // lane/element mapping is the banked R136 mapping; multiplication order
624:       // per element is unchanged and no O accumulator tile enters LDS.
625:       for (int d = 0; d < D_TILES; d++) {
626:         for (int e = 0; e < o_acc[d].num_elements; e++) {
627:           const int local_row = (lane < 16) ? e : 8 + e;
628:           o_acc[d].x[e] *= scale_reg[local_row];
629:         }
630:       }
631:     }
632:     if (do_rescale && !params.r159) {
633:       constexpr int TILES_PER_BATCH = (D <= 64) ? 2 : 4;
634:       constexpr int OT_PAD = WT + 4;
635:       constexpr int TILE_F32 = WT * OT_PAD;
636:       constexpr int WAVE_F32 = TILES_PER_BATCH * TILE_F32;
637:       // K is dead after the S GEMM; Q_sh stays hoisted across K blocks.
638:       // The host allocation reserves the larger of KV_sh and this staging.
639:       float* o_tmp = reinterpret_cast<float*>(KV_sh);
640: 
641:       for (int wp = 0; wp < 2; wp++) {
642:         for (int b = 0; b * TILES_PER_BATCH < D_TILES; b++) {
643:           const int t0 = b * TILES_PER_BATCH;
644:           const int tn = min(TILES_PER_BATCH, D_TILES - t0);
645:           const bool in_pair = (wave == 2 * wp) || (wave == 2 * wp + 1);
646:           if (in_pair) {
647:             for (int t = 0; t < tn; t++)
648:               rocwmma::store_matrix_sync(
649:                   o_tmp + (wave % 2) * WAVE_F32 + t * TILE_F32, o_acc[t0 + t],
650:                   OT_PAD, rocwmma::mem_row_major);
651:           }
652:           rocwmma::synchronize_workgroup();
653: 
654:           // Scale rows (16 threads per wave, all tiles of the batch)
655:           if (in_pair && lane < WT) {
656:             int row = wave * WT + lane;
657:             float s = scale_reg[lane];
658:             for (int t = 0; t < tn; t++)
659:               for (int c = 0; c < WT; c++)
660:                 o_tmp[(wave % 2) * WAVE_F32 + t * TILE_F32 + lane * OT_PAD + c] *= s;
661:           }
662:           // The scalar RMW above writes LDS; the load_matrix_sync below is a
663:           // WMMA-unit read. A plain __syncthreads() does not flush the
664:           // scalar-to-matrix-unit visibility (the same requirement the S-store
665:           // flush above documents in the opposite direction): the rescale
666:           // readout was timing-dependent (the pin-class vs 67/478-class
667:           // divergence, RCA 12-17). The workgroup sync carries the flush.
668:           rocwmma::synchronize_workgroup();
669: 
670:           if (in_pair) {
671:             for (int t = 0; t < tn; t++)
672:               rocwmma::load_matrix_sync(
673:                   o_acc[t0 + t],
674:                   o_tmp + (wave % 2) * WAVE_F32 + t * TILE_F32,
675:                   OT_PAD, rocwmma::mem_row_major);
676:           }
677:           __syncthreads();

## lines 684-743
684:     // ---- Convert P (f32 in S_sh) to bf16 in KV_sh for WMMA P@V ----
685:     // Next lever (the same-day A/B verdict: the vreg V-merge is not a wall
686:     // win - the 512B/thread vreg pressure + the extra barrier cost the V
687:     // load latency it hides; the old standalone V stage is restored, the Q
688:     // hoist + the 2-wave rescale stay).
689:     {
690:       int total = CHUNK_M * CHUNK_N;
691:       int per_t = (total + NTHREADS - 1) / NTHREADS;
692:       for (int i = 0; i < per_t; i++) {
693:         int idx = i * NTHREADS + tid;
694:         if (idx < total) {
695:           int r = idx / CHUNK_N;
696:           int c = idx % CHUNK_N;
697:           KV_sh[r * P_PAD + half * CHUNK_N + c] = static_cast<T>(S_global[r * S_PAD + half * CHUNK_N + c]);
698:         }
699:       }
700:     }
701:     // Class fix (the RCA 12-17 site audit): the P_sh scalar write is read by
702:     // the p_frag load_matrix_sync (a WMMA-unit read); the workgroup sync
703:     // carries the scalar-to-matrix-unit flush.
704:     __threadfence();
705:     rocwmma::synchronize_workgroup();
706:     pend(5);
707:     pbegin();
708: 
709:     // ---- O += P @ V via WMMA, output head dim tiled in DW slices ----
710:     // P (bf16) stays resident in KV_sh; V is streamed one DW-wide slice into
711:     // S_sh (the f32 scores are no longer needed) and consumed immediately, so
712:     // a full D=256 V tile never has to coexist with P in LDS.
713:     {
714:       T* P_sh = KV_sh;
715:       T* V_sh = V_global;
716:       const T* V_base = V + bid_b * params.V_strides[0]
717:                           + bid_kv_h * params.V_strides[1]
718:                           + chunk_start * params.V_strides[2];
719: 
720:       for (int dc = 0; dc < N_DCHUNKS; dc++) {
721:         const int d0 = dc * DW;
722:         const int dwid = min(DW, D - d0);
723:         load_tile<T, KV_PAD>(
724:             V_sh, V_base + d0, params.V_strides[2], CHUNK_N, dwid, chunk_valid, tid,
725:             NTHREADS);
726:         // Class fix (the RCA 12-17 site audit): the V_sh scalar write is read
727:         // by the v_frag load_matrix_sync (a WMMA-unit read); the workgroup
728:         // sync carries the scalar-to-matrix-unit flush.
729:         __threadfence();
730:         rocwmma::synchronize_workgroup();
731: 
732:         for (int dl = 0; dl < DW_TILES; dl++) {
733:           const int dglobal = dc * DW_TILES + dl;
734:           if (dglobal >= D_TILES)
735:             break;
736:           for (int n = 0; n < CHUNK_TILES; n++) {
737:             frag_a p_frag;
738:             frag_b_row v_frag;
739:             rocwmma::load_matrix_sync(
740:                 p_frag, P_sh + wave * WT * P_PAD + (half * CHUNK_TILES + n) * WT, P_PAD);
741:             rocwmma::load_matrix_sync(
742:                 v_frag, V_sh + n * WT * KV_PAD + dl * WT, KV_PAD);
743:             rocwmma::mma_sync(o_acc[dglobal], p_frag, v_frag, o_acc[dglobal]);

## lines 930-945
930: int sdpa_flash_wmma_smem_retile(int D, int BM, int BN, int DW_MAX) {
931:   const int DW = (D < DW_MAX) ? D : DW_MAX;
932:   const int N_DCHUNKS = (D + DW - 1) / DW;
933:   const int Q_PAD = DW + 4;
934:   const int KV_PAD = DW + 4;
935:   const int Q_REGION_BYTES =
936:       BM * Q_PAD * N_DCHUNKS * (int)sizeof(uint16_t);
937:   const int KV_REGION_BYTES = BN * KV_PAD * (int)sizeof(uint16_t);
938:   constexpr int WT = 16;
939:   const int REQUESTED_BATCH = (D <= 64) ? 2 : 4;
940:   const int STAGING_BYTES =
941:       2 * REQUESTED_BATCH * WT * (WT + 4) * (int)sizeof(float);
942:   // R142: retain the requested rescale batch and grow the on-chip window
943:   // instead of reducing the batch to fit the old KV-only allocation.
944:   return Q_REGION_BYTES +
945:          (KV_REGION_BYTES > STAGING_BYTES ? KV_REGION_BYTES : STAGING_BYTES);

## lines 983-1031
983:   constexpr int BM = 64, BN = 64;
984:   constexpr int WT = 16;
985:   const char* retile_env = std::getenv("MLX_ROCM_RETILE_ATTENTION");
986:   const bool retile = retile_env && retile_env[0] == '1' && retile_env[1] == '\0';
987:   const char* r159_env = std::getenv("MLX_ROCM_R159");
988:   const bool r159 = !retile && r159_env && r159_env[0] == '1' && r159_env[1] == '\0';
989:   const char* key128_env = std::getenv("MLX_ROCM_ATTENTION_KEY_TILE_128");
990:   const bool key128 = !retile && r159 && key128_env &&
991:       key128_env[0] == '1' && key128_env[1] == '\0';
992:   const char* m128_env = std::getenv("MLX_ROCM_ATTENTION_M128");
993:   const bool m128 = !retile && r159 && !key128 && D == 128 && m128_env &&
994:       m128_env[0] == '1' && m128_env[1] == '\0';
995:   const char* split_env = std::getenv("MLX_ROCM_ATTENTION_SPLIT_KEY");
996:   int split_count = split_env ? std::atoi(split_env) : 1;
997:   if (split_count < 1 || split_count > 4) split_count = 1;
998:   const bool split_active = split_count > 1 && !retile && r159 && !key128 && !m128;
999:   const int key_bn = key128 ? 128 : 64;
1000:   if (key128) {
1001:     std::fprintf(stderr,
1002:                  "[attention-key128] flag=MLX_ROCM_ATTENTION_KEY_TILE_128 value=1 key_tile=128\n");
1003:   }
1004:   p.r159 = r159 ? 1 : 0;
1005:   const int grid_bm = retile ? 32 : (m128 ? 128 : BM);
1006:   const int grid_bn = retile ? 32 : key_bn;
1007:   const int chunk_bm = m128 ? 64 : grid_bm;
1008:   const int dw_max = retile ? 64 : (r159 ? 64 : 128);
1009:   const int grid_split = split_active ? split_count : 1;
1010:   dim3 grid(H, (qL + grid_bm - 1) / grid_bm, B * grid_split);
1011:   // One full hardware wavefront per 16-row M-tile: 64 lanes on CDNA (MFMA),
1012:   // 32 on RDNA (WMMA). rocWMMA maps the 16x16x16 fragment op onto the whole
1013:   // wavefront, so the launched block width must track the device warp size.
1014:   dim3 block((chunk_bm / WT) * d.warp_size());
1015: 
1016:   // Q and K/P use unpadded LDS tiles. The global scratch holds S and V only.
1017:   int smem = retile ? sdpa_flash_wmma_smem_retile(D, grid_bm, grid_bn, dw_max)
1018:                     : (r159 ? sdpa_flash_wmma_smem_r159(D, BM, key128 ? 64 : key_bn, dw_max)
1019:                             : sdpa_flash_wmma_smem(D, BM, key_bn, dw_max));
1020:   const int DW = D < dw_max ? D : dw_max;
1021:   const int score_pad = retile ? grid_bn + 4 : (key128 ? 64 : grid_bn);
1022:   const int kv_pad = retile ? DW + 4 : DW;
1023:   const int rescale_tile_f32 = WT * (WT + 4);
1024:   const int rescale_kv_sh_bytes = grid_bn * kv_pad * (int)sizeof(uint16_t);
1025:   const int rescale_requested_batch = r159 ? 0 : ((D <= 64) ? 2 : 4);
1026:   const int rescale_kv_only_max_batch = rescale_requested_batch ?
1027:       rescale_kv_sh_bytes / (2 * rescale_tile_f32 * (int)sizeof(float)) : 0;
1028:   const int rescale_staging_bytes = rescale_requested_batch ?
1029:       2 * rescale_requested_batch * rescale_tile_f32 * (int)sizeof(float) : 0;
1030:   const int rescale_rounds = rescale_requested_batch ?
1031:       ((D + WT - 1) / WT + rescale_requested_batch - 1) / rescale_requested_batch : 0;

## lines 1163-1172
1163:   auto launch_retile = [&](auto type_tag, auto causal_tag, auto dim_tag) {
1164:     using DT = decltype(type_tag);
1165:     constexpr bool C = decltype(causal_tag)::value;
1166:     constexpr int DD = decltype(dim_tag)::value;
1167:     print_occupancy(reinterpret_cast<const void*>(&rocm::kernel_sdpa_flash_wmma<DT, C, DD, 32, 32, 64>), block.x, smem);
1168:     enc.add_kernel_node_ex(
1169:         &rocm::kernel_sdpa_flash_wmma<DT, C, DD, 32, 32, 64>,
1170:         grid, block, static_cast<uint32_t>(smem),
1171:         gpu_ptr<const DT>(q), gpu_ptr<const DT>(k),
1172:         gpu_ptr<const DT>(v), gpu_ptr<DT>(o), lse_ptr, gpu_ptr<float>(scratch), p);
