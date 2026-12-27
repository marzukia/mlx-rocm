# R254 control/candidate asymmetry read

Status: COMPLETE. Zero card, zero build, zero model load. Analysis script: scripts/r254_analysis.py. Step results: step1.json, step2.json and step3.json.

## STEP 1 - banked repetition ramp

Steady records only: 27 repetitions in each leg-1 arm and 9 repetitions in each leg-2 arm. OLS slope, standard error, t and Spearman rank correlation use repetition index. L2-POOLED contains 72 records; L2-POSITION-MEANS contains nine cross-process means. The closure residual is wall minus prompt_build, first_decode_enqueue and first_token_sync.

| field | arm | n | slope | SE | t | rank correlation | closure abs max ms |
|---|---|---:|---:|---:|---:|---:|---:|
| wall_ms | L1A | 27 | 0.3057672013613931 | 0.08243492446893551 | 3.709194899264054 | 0.47435897435897434 | None |
| prompt_build_ms | L1A | 27 | 0.31270278687105585 | 0.08484368962148509 | 3.685633996660486 | 0.46886446886446886 | None |
| first_decode_enqueue_ms | L1A | 27 | 0.03128655804082369 | 0.003821992161291756 | 8.185929410762963 | 0.8778998778998779 | None |
| first_token_sync_ms | L1A | 27 | -0.03832107511040856 | 0.00600981708474375 | -6.376412887455213 | -0.8705738705738706 | None |
| active_after_bytes | L1A | 27 | 0.0 | 0.0 | None | None | None |
| active_before_bytes | L1A | 27 | 0.0 | 0.0 | None | None | None |
| allocator_cache_after_bytes | L1A | 27 | -607.6483516483516 | 1604.2803039105193 | -0.37876694625445206 | -0.07553696200476659 | None |
| allocator_cache_snapshot_ms | L1A | 27 | 9.663964215761576e-05 | 2.141288784348307e-05 | 4.513153147020646 | 0.6532356532356532 | None |
| cache_peak | L1A | 27 | 0.0 | 0.0 | None | None | None |
| cap | L1A | 27 | 0.0 | 0.0 | None | None | None |
| card_total_bytes | L1A | 27 | 0.0 | 0.0 | None | None | None |
| effective_cap | L1A | 27 | 0.0 | 0.0 | None | None | None |
| evictions | L1A | 27 | 0.0 | 0.0 | None | None | None |
| hits | L1A | 27 | 0.0 | 0.0 | None | None | None |
| inserts | L1A | 27 | 0.0 | 0.0 | None | None | None |
| non_cache_active_bytes | L1A | 27 | 0.0 | 0.0 | None | None | None |
| packed_model_file_bytes | L1A | 27 | 0.0 | 0.0 | None | None | None |
| peak_after_bytes | L1A | 27 | 9482695.111111112 | 5474836.575043147 | 1.7320508075688776 | 0.32732683535398854 | None |
| residency_headroom_bytes | L1A | 27 | 0.0 | 0.0 | None | None | None |
| residency_headroom_target | L1A | 27 | 0.0 | 0.0 | None | None | None |
| resident_bytes | L1A | 27 | 0.0 | 0.0 | None | None | None |
| resident_entries | L1A | 27 | 0.0 | 0.0 | None | None | None |
| scratch_bytes_peak | L1A | 27 | 0.0 | 0.0 | None | None | None |
| scratch_pool_bytes | L1A | 27 | 0.0 | 0.0 | None | None | None |
| scratch_uses | L1A | 27 | 0.0 | 0.0 | None | None | None |
| closure_residual_ms | L1A | 27 | 9.893155992213041e-05 | 0.00019094067064437647 | 0.518127225531687 | 0.06532356532356533 | 0.07900083437561989 |
| wall_ms | L1B | 27 | 0.15342032556195762 | 0.08588807858689605 | 1.786281962364972 | 0.18315018315018314 | None |
| prompt_build_ms | L1B | 27 | 0.16646527131434907 | 0.08720627419936293 | 1.9088680584356985 | 0.20757020757020758 | None |
| first_decode_enqueue_ms | L1B | 27 | 0.010825771786117874 | 0.002337624831862789 | 4.63109889942909 | 0.7057387057387058 | None |
| first_token_sync_ms | L1B | 27 | -0.02371892674174501 | 0.004782641690865765 | -4.959377740349049 | -0.8534798534798534 | None |
| active_after_bytes | L1B | 27 | 0.0 | 0.0 | None | None | None |
| active_before_bytes | L1B | 27 | 0.0 | 0.0 | None | None | None |
| allocator_cache_after_bytes | L1B | 27 | 0.0 | 0.0 | None | None | None |
| allocator_cache_snapshot_ms | L1B | 27 | -4.143475740238278e-07 | 1.635447634772287e-05 | -0.025335422866139025 | -0.02564102564102564 | None |
| cache_peak | L1B | 27 | 0.0 | 0.0 | None | None | None |
| cap | L1B | 27 | 0.0 | 0.0 | None | None | None |
| card_total_bytes | L1B | 27 | 0.0 | 0.0 | None | None | None |
| effective_cap | L1B | 27 | 0.0 | 0.0 | None | None | None |
| evictions | L1B | 27 | 0.0 | 0.0 | None | None | None |
| hits | L1B | 27 | 0.0 | 0.0 | None | None | None |
| inserts | L1B | 27 | 0.0 | 0.0 | None | None | None |
| non_cache_active_bytes | L1B | 27 | 0.0 | 0.0 | None | None | None |
| packed_model_file_bytes | L1B | 27 | 0.0 | 0.0 | None | None | None |
| peak_after_bytes | L1B | 27 | 9482695.111111112 | 5474836.575043147 | 1.7320508075688776 | 0.32732683535398854 | None |
| residency_headroom_bytes | L1B | 27 | 0.0 | 0.0 | None | None | None |
| residency_headroom_target | L1B | 27 | 0.0 | 0.0 | None | None | None |
| resident_bytes | L1B | 27 | 0.0 | 0.0 | None | None | None |
| resident_entries | L1B | 27 | 0.0 | 0.0 | None | None | None |
| scratch_bytes_peak | L1B | 27 | 0.0 | 0.0 | None | None | None |
| scratch_pool_bytes | L1B | 27 | 0.0 | 0.0 | None | None | None |
| scratch_uses | L1B | 27 | 0.0 | 0.0 | None | None | None |
| closure_residual_ms | L1B | 27 | -0.00015179079676431323 | 7.485080594038453e-05 | -2.027911321158093 | -0.4004884004884005 | 0.06370036862790585 |
| wall_ms | LEG1-POOLED | 54 | 0.22959376346167537 | 0.05933805169994424 | 3.869250116648018 | 0.31836474291637595 | None |
| prompt_build_ms | LEG1-POOLED | 54 | 0.23958402909270246 | 0.06055388406660828 | 3.956542718699332 | 0.33194138983518645 | None |
| first_decode_enqueue_ms | LEG1-POOLED | 54 | 0.021056164913470784 | 0.0031027860759637936 | 6.786212261485116 | 0.7799707381559321 | None |
| first_token_sync_ms | LEG1-POOLED | 54 | -0.031020000926076784 | 0.004033360831403094 | -7.6908568865349425 | -0.8556338490742467 | None |
| active_after_bytes | LEG1-POOLED | 54 | 0.0 | 0.0 | None | None | None |
| active_before_bytes | LEG1-POOLED | 54 | 0.0 | 0.0 | None | None | None |
| allocator_cache_after_bytes | LEG1-POOLED | 54 | -303.8241758241758 | 795.2501083457433 | -0.38204858149115156 | -0.05290640513915194 | None |
| allocator_cache_snapshot_ms | LEG1-POOLED | 54 | 4.8112647291795965e-05 | 1.61636653881065e-05 | 2.9765926314707105 | 0.2988387788084238 | None |
| cache_peak | LEG1-POOLED | 54 | 0.0 | 0.0 | None | None | None |
| cap | LEG1-POOLED | 54 | 0.0 | 0.0 | None | None | None |
| card_total_bytes | LEG1-POOLED | 54 | 0.0 | 0.0 | None | None | None |
| effective_cap | LEG1-POOLED | 54 | 0.0 | 0.0 | None | None | None |
| evictions | LEG1-POOLED | 54 | 0.0 | 0.0 | None | None | None |
| hits | LEG1-POOLED | 54 | 0.0 | 0.0 | None | None | None |
| inserts | LEG1-POOLED | 54 | 0.0 | 0.0 | None | None | None |
| non_cache_active_bytes | LEG1-POOLED | 54 | 0.0 | 0.0 | None | None | None |
| packed_model_file_bytes | LEG1-POOLED | 54 | 0.0 | 0.0 | None | None | None |
| peak_after_bytes | LEG1-POOLED | 54 | 9482695.111111112 | 3796116.153096869 | 2.4979991993593598 | 0.32732683535398854 | None |
| residency_headroom_bytes | LEG1-POOLED | 54 | 0.0 | 0.0 | None | None | None |
| residency_headroom_target | LEG1-POOLED | 54 | 0.0 | 0.0 | None | None | None |
| resident_bytes | LEG1-POOLED | 54 | 0.0 | 0.0 | None | None | None |
| resident_entries | LEG1-POOLED | 54 | 0.0 | 0.0 | None | None | None |
| scratch_bytes_peak | LEG1-POOLED | 54 | 0.0 | 0.0 | None | None | None |
| scratch_pool_bytes | LEG1-POOLED | 54 | 0.0 | 0.0 | None | None | None |
| scratch_uses | LEG1-POOLED | 54 | 0.0 | 0.0 | None | None | None |
| closure_residual_ms | LEG1-POOLED | 54 | -2.642961842109141e-05 | 0.00012732238943481455 | -0.20758028920453636 | -0.048052177296913474 | None |
| wall_ms | L2-POOLED | 72 | 0.9561937704953986 | 0.17589064451830455 | 5.436296928208081 | 0.5044579733873344 | None |
| wall_ms | L2-POSITION-MEANS | 9 | 0.9561937704953986 | 0.4884386986035125 | 1.957653587296087 | 0.5 | None |
| prompt_build_ms | L2-POOLED | 72 | 0.9614167109248228 | 0.17825327243827693 | 5.393543118585544 | 0.503681485998847 | None |
| prompt_build_ms | L2-POSITION-MEANS | 9 | 0.9614167109248228 | 0.502043278524415 | 1.915007633904749 | 0.5 | None |
| first_decode_enqueue_ms | L2-POOLED | 72 | 0.01180915132863447 | 0.003803591909175991 | 3.1047366832770456 | 0.5212818668045621 | None |
| first_decode_enqueue_ms | L2-POSITION-MEANS | 9 | 0.01180915132863447 | 0.004804120706425205 | 2.458129603787949 | 0.6333333333333333 | None |
| first_token_sync_ms | L2-POOLED | 72 | -0.016565201318978023 | 0.015210131829799713 | -1.0890899240283674 | -0.33259543140211634 | None |
| first_token_sync_ms | L2-POSITION-MEANS | 9 | -0.016565201318978023 | 0.024062804487096613 | -0.6884152397057837 | -0.3 | None |
| active_after_bytes | L2-POOLED | 72 | 0.0 | 0.0 | None | None | None |
| active_after_bytes | L2-POSITION-MEANS | 9 | 0.0 | 0.0 | None | None | None |
| active_before_bytes | L2-POOLED | 72 | 0.0 | 0.0 | None | None | None |
| active_before_bytes | L2-POSITION-MEANS | 9 | 0.0 | 0.0 | None | None | None |
| allocator_cache_after_bytes | L2-POOLED | 72 | 0.0 | 0.0 | None | None | None |
| allocator_cache_after_bytes | L2-POSITION-MEANS | 9 | 0.0 | 0.0 | None | None | None |
| allocator_cache_snapshot_ms | L2-POOLED | 72 | 2.385058905929327e-06 | 3.7689429245003045e-05 | 0.06328190566179889 | -0.12009671608605602 | None |
| allocator_cache_snapshot_ms | L2-POSITION-MEANS | 9 | 2.385058905929327e-06 | 7.477147107532384e-05 | 0.03189798022733361 | 0.05 | None |
| cache_peak | L2-POOLED | 72 | 0.0 | 0.0 | None | None | None |
| cache_peak | L2-POSITION-MEANS | 9 | 0.0 | 0.0 | None | None | None |
| cap | L2-POOLED | 72 | 0.0 | 0.0 | None | None | None |
| cap | L2-POSITION-MEANS | 9 | 0.0 | 0.0 | None | None | None |
| card_total_bytes | L2-POOLED | 72 | 0.0 | 0.0 | None | None | None |
| card_total_bytes | L2-POSITION-MEANS | 9 | 0.0 | 0.0 | None | None | None |
| effective_cap | L2-POOLED | 72 | 0.0 | 0.0 | None | None | None |
| effective_cap | L2-POSITION-MEANS | 9 | 0.0 | 0.0 | None | None | None |
| evictions | L2-POOLED | 72 | 0.0 | 0.0 | None | None | None |
| evictions | L2-POSITION-MEANS | 9 | 0.0 | 0.0 | None | None | None |
| hits | L2-POOLED | 72 | 0.0 | 0.0 | None | None | None |
| hits | L2-POSITION-MEANS | 9 | 0.0 | 0.0 | None | None | None |
| inserts | L2-POOLED | 72 | 0.0 | 0.0 | None | None | None |
| inserts | L2-POSITION-MEANS | 9 | 0.0 | 0.0 | None | None | None |
| non_cache_active_bytes | L2-POOLED | 72 | 0.0 | 0.0 | None | None | None |
| non_cache_active_bytes | L2-POSITION-MEANS | 9 | 0.0 | 0.0 | None | None | None |
| packed_model_file_bytes | L2-POOLED | 72 | 0.0 | 0.0 | None | None | None |
| packed_model_file_bytes | L2-POSITION-MEANS | 9 | 0.0 | 0.0 | None | None | None |
| peak_after_bytes | L2-POOLED | 72 | 65765922.13333333 | 12321935.896053579 | 5.33730435607903 | 0.3145372120569419 | None |
| peak_after_bytes | L2-POSITION-MEANS | 9 | 65765922.13333333 | 37969972.847183965 | 1.7320508075688774 | 0.5477225575051662 | None |
| residency_headroom_bytes | L2-POOLED | 72 | 0.0 | 0.0 | None | None | None |
| residency_headroom_bytes | L2-POSITION-MEANS | 9 | 0.0 | 0.0 | None | None | None |
| residency_headroom_target | L2-POOLED | 72 | 0.0 | 0.0 | None | None | None |
| residency_headroom_target | L2-POSITION-MEANS | 9 | 0.0 | 0.0 | None | None | None |
| resident_bytes | L2-POOLED | 72 | 0.0 | 0.0 | None | None | None |
| resident_bytes | L2-POSITION-MEANS | 9 | 0.0 | 0.0 | None | None | None |
| resident_entries | L2-POOLED | 72 | 0.0 | 0.0 | None | None | None |
| resident_entries | L2-POSITION-MEANS | 9 | 0.0 | 0.0 | None | None | None |
| scratch_bytes_peak | L2-POOLED | 72 | 0.0 | 0.0 | None | None | None |
| scratch_bytes_peak | L2-POSITION-MEANS | 9 | 0.0 | 0.0 | None | None | None |
| scratch_pool_bytes | L2-POOLED | 72 | 0.0 | 0.0 | None | None | None |
| scratch_pool_bytes | L2-POSITION-MEANS | 9 | 0.0 | 0.0 | None | None | None |
| scratch_uses | L2-POOLED | 72 | 0.0 | 0.0 | None | None | None |
| scratch_uses | L2-POSITION-MEANS | 9 | 0.0 | 0.0 | None | None | None |
| closure_residual_ms | L2-POOLED | 72 | -0.00046689043908069533 | 0.0002697206938246186 | -1.7310145263984937 | -0.2218165639779095 | None |
| closure_residual_ms | L2-POSITION-MEANS | 9 | -0.00046689043908069533 | 0.00029405311604765164 | -1.5877758595322458 | -0.43333333333333335 | None |

Closure by arm: {"L1A": {"max_abs_ms": 0.07900083437561989, "mean_ms": 0.058854636908681306, "n": 27}, "L1B": {"max_abs_ms": 0.06370036862790585, "mean_ms": 0.05030112892941192, "n": 27}, "L2-1": {"max_abs_ms": 0.05195685662329197, "mean_ms": 0.05023489292297098, "n": 9}, "L2-2": {"max_abs_ms": 0.06575486622750759, "mean_ms": 0.052840190215243235, "n": 9}, "L2-3": {"max_abs_ms": 0.06664590910077095, "mean_ms": 0.054859892568654485, "n": 9}, "L2-4": {"max_abs_ms": 0.07609417662024498, "mean_ms": 0.056489655334088534, "n": 9}, "L2-5": {"max_abs_ms": 0.07063476368784904, "mean_ms": 0.05286197281546063, "n": 9}, "L2-6": {"max_abs_ms": 0.05713803693652153, "mean_ms": 0.05120447733336025, "n": 9}, "L2-7": {"max_abs_ms": 0.06115669384598732, "mean_ms": 0.051670190360811025, "n": 9}, "L2-8": {"max_abs_ms": 0.06703613325953484, "mean_ms": 0.051658678178985916, "n": 9}}.

Prompt-build fraction of wall, median/min/max: {"L1A": {"max": 0.9007539660211161, "median": 0.8967847957640723, "min": 0.8829512990106643}, "L1B": {"max": 0.9001145983696237, "median": 0.8985402258220548, "min": 0.8842883777982739}, "L2-1": {"max": 0.8990553837414227, "median": 0.8943929120655301, "min": 0.8843307431475901}, "L2-2": {"max": 0.8990203039687749, "median": 0.8943889667672283, "min": 0.8837605878097996}, "L2-3": {"max": 0.8989100267602831, "median": 0.8942260096051493, "min": 0.8889674751435943}, "L2-4": {"max": 0.8993170829299658, "median": 0.8935086452142527, "min": 0.8888731874259829}, "L2-5": {"max": 0.8991907274022428, "median": 0.8954425355450011, "min": 0.8838663165836346}, "L2-6": {"max": 0.8992084520416794, "median": 0.8939128865125008, "min": 0.8879177742750082}, "L2-7": {"max": 0.8988308330429359, "median": 0.8935248125119336, "min": 0.884779635421572}, "L2-8": {"max": 0.8995187428403458, "median": 0.8956290556210662, "min": 0.8842206783699101}}.

The wall and prompt_build ramps are positive. The enqueue ramp is positive and the sync ramp is negative in both leg-1 arms. The tracked current allocator and dequant-cache counters are flat; peak_after_bytes is a high-water probe measurement, not current cache occupancy.

## STEP 2 - code read at file:line

1. PR #14 packed-read path: The base-to-head change removes the full-width w_dequant allocation and its temporary registration on a scratch-mode cache miss. It replaces them with a shared scratch buffer and tiled dequantization; it does not remove the first scratch allocation or the non-scratch fallback.

   - base mlx/backend/rocm/quantized/qmm.hip:4244-4245: if (!cache_hit) { w_dequant.set_data(mlx::core::rocm::malloc_async(w_dequant.nbytes(), enc));
   - base mlx/backend/rocm/quantized/qmm.hip:4353-4354: if (!cache_hit) { enc.add_temporary(w_dequant); }
   - dequant_packed_kernel.hip:5-6: template <typename T, int BITS> __global__ void affine_dequantize_packed_kernel(
   - dequant_packed_kernel.hip:41: output[oindex + i] = static_cast<T>(scale * static_cast<float>(d) + bias);
   - head mlx/backend/rocm/quantized/qmm.hip:4390-4398: packed_read_eligible is mode/bits/dtype conditioned and scratch_mode selects dequant_cache_use_scratch.
   - head mlx/backend/rocm/quantized/qmm.hip:4408: the non-scratch else branch still calls w_dequant.set_data(mlx::core::rocm::malloc_async(w_dequant.nbytes(), enc)).
   - head mlx/backend/rocm/quantized/qmm.hip:4522-4523: if (!cache_hit && !scratch_mode) { enc.add_temporary(w_dequant); }
   - head mlx/backend/rocm/quantized/qmm.hip:1093-1107: dequant_cache_scratch_prepare allocates only when !ready || scratch.nbytes() < bytes.

2. wheel-specific source difference: The qmm blob is identical at control head ff7bb258 and candidate head 17b7e495. The packed-read change is therefore shared by both measured wheels and cannot alone explain their asymmetry. The source difference between those heads is the attention kernel: the candidate hoists Q fragments before the K/V loop, while the control loads Q fragments inside that loop.

   - source/PROVENANCE.json: qmm_at_control_and_candidate=05697910d63bc814792fc9e361b5c9aaf6dd20c3.
   - candidate mlx/backend/rocm/flash_attention_wmma.hip:214-229: q_frag_hoisted is loaded before the K/V loop.
   - control mlx/backend/rocm/flash_attention_wmma.hip:271-274: frag_a q_frag and rocwmma::load_matrix_sync are inside the K/V loop.

3. unchanged-build per-repetition allocation and surviving state: The unchanged prompt-build path allocates an output and, on a cache miss, a full dequantized weight buffer. Allocator buffers, dequant-cache entries, scratch storage and graph executables can survive across repetitions in one process.

   - mlx/backend/rocm/quantized/qmm.hip:4030: out.set_data(mlx::core::rocm::malloc_async(out.nbytes(), enc)).
   - mlx/backend/rocm/quantized/qmm.hip:4408: the cache-miss w_dequant allocation.
   - mlx/backend/rocm/quantized/qmm.hip:4522-4523: temporary registration for a non-scratch, non-hit result.
   - mlx/backend/rocm/allocator.cpp:489 and 532: RocmAllocator::malloc_async calls buffer_cache_.reuse_from_cache(size).
   - mlx/backend/rocm/allocator.cpp:794 and 833: RocmAllocator::free recycles the buffer into buffer_cache_.
   - mlx/backend/rocm/quantized/qmm.hip:1073-1077: the process-lifetime dequant_cache_map.
   - mlx/backend/rocm/quantized/qmm.hip:4368-4374: a live cache hit reuses it->second.weight and sets cache_hit=true.
   - mlx/backend/rocm/quantized/qmm.hip:1085-1107: static scratch and ready state survive until a larger allocation is needed.
   - mlx/backend/rocm/device.cpp:972-995: exec_pool_ reuse is conditioned on graph topology and prefill replay state.
   - mlx/backend/rocm/device.cpp:1101-1109: prefill_key_ is locked after a repeated topology key.

4. predicates and data witness: Cache-residency and shape predicates exist, but no explicit repetition-count predicate was found in the paths read. The tracked steady arms do not show cache growth: hits, inserts, evictions, resident_entries, cache_peak and effective_cap have zero slope. peak_after_bytes ramps, but the probe defines it as mx.get_peak_memory(), a high-water measurement rather than current cache occupancy.

   - mlx/backend/rocm/quantized/qmm.hip:1000-1009: dequant_cache_cap_grow uses insert_bytes, bytes and the growth bound.
   - mlx/backend/rocm/quantized/qmm.hip:1109-1117: dequant_cache_scratch_needed uses the growth bound and cached bytes.
   - mlx/backend/rocm/quantized/qmm.hip:4390-4394: packed_read_eligible and scratch_mode predicates.
   - mlx/backend/rocm/quantized/qmm.hip:4451-4463: LRU eviction predicates use cache size, cache cap and byte cap.
   - mlx/backend/rocm/device.cpp:978-995: prefill replay uses MLX_GRAPH_PREFILL_REPLAY and topology keys, not a repetition counter.
   - scripts/r115_probe.py:460 in the tracked R253 bank: peak_after_bytes is mx.get_peak_memory().
   - step1.json: closure max abs is below 0.14 ms for every steady arm; cache counters are flat while prompt_build and wall ramp.

## STEP 3 - one discriminating prediction

if the mechanism is the full-width dequant allocation at mlx/backend/rocm/quantized/qmm.hip:4408, then forcing scratch_mode at qmm.hip:4393 on the unchanged wheel lands its 9-repetition median within 3 ms of 128.9090 ms, or removes the per-repetition ramp beyond t=3.

## Still unnamed after this round

- The session-level state that moves the unchanged build while leaving the candidate readings close.
- The candidate wheel own between-process spread, which RULING-4370 reserves for R255.
- A causal assignment between the attention-kernel difference and the packed-read scratch path.

## Provenance

- Control head: ff7bb2589018cc079e375d65d5d44e89dc19fffc. Candidate head: 17b7e4953e37187595d783d51704f4fb879998e1. PR #14 base: 3b87648974d5249758e069150c09447ae70ef8b0.
- Source snapshots and blob identities: source/PROVENANCE.json and source/.
- Decode: FROZEN. Anchors: UNCHANGED. vLLM: UNTOUCHED. PR: UNCHANGED. No patch files.
