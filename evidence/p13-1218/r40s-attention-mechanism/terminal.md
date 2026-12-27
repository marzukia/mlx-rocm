# R40s attention mechanism read

STATUS=R40S_FILE_ONLY_ANALYSIS; CARD=NONE; BUILD=NONE; GPU_RUN=NONE; PR_MERGE=NONE; VLLM=UNTOUCHED; ANCHOR=UNCHANGED.
PR_TIP=ff7bb2589018cc079e375d65d5d44e89dc19fffc; RECORD_BRANCH=candidate/r116-retile; BANK_COMMIT=b64c7e0d2060a910cdb6121effacdb40e2044193.
TARGET: best correct route=9.448478 ms; ask=25.63977 ms; remaining=16.191292 ms, displayed as 16.191 ms.
MATRIX_CONTEXT: median-basis gap=4.304190 ms; MATRIX_ALONE_CANNOT_CLOSE_REMAINING=True; this is not an attention member saving.
STATISTIC_CONTROL: kernel enumeration uses median per-launch duration from banked profiled-GPU traces, prefill-only and the same vehicle; no cross-statistic ratio is used. The ordered target separately uses Cloudy's our median=34.041868 ms and corrected reference display=3.5688 ms.
OUR_KERNEL: void mlx::core::rocm::kernel_sdpa_flash_wmma<hip_bfloat16, true, 128, 64, 64, 128>(hip_bfloat16 const*, hip_bfloat16 const*, hip_bfloat16 const*, hip_bfloat16*, float*, float*, mlx::core::rocm::FAWmmaParams); grid_x=3072; launches_per_pass=31; selected_steady_launches=93; median_per_launch_ms=1.092965; median_pass_ms=34.041868; mean_per_launch_ms=1.7841906129032257; mean_pass_ms=55.309909000000005.
REFERENCE_KERNEL: void flash_attn_ext_f16<128, 128, 16, 4, false, false, false, (ggml_type)1, (ggml_type)1>(...); grid_x=8192; launches_per_pass=32; selected_launches=320; median_per_launch_ms=0.1116805; mean_per_launch_ms=0.111526278125; median_pass_ms=3.574276; mean_pass_ms=3.5688409; Cloudy corrected display=3.5688 ms/pass.
EXCLUDED_REFERENCE_ROW: flash_attn_ext_f16 grid_x=7680 is DECODE; launches_per_pass=32; mean_pass_ms=5.8305444; it is not in the corrected prefill denominator.
EXCLUDED_REFERENCE_ROW: flash_attn_tile grid_x=32; launches_per_pass=6.4; mean_pass_ms=0.1001845; it is not in the corrected prefill population.
EXCLUDED_REFERENCE_ROW: flash_attn_combine_results grid_x=256; launches_per_pass=6.4; mean_pass_ms=0.0410563; it is not in the corrected prefill population.
MECHANISM_BOUND: 30.5797725 ms is an upper bound at fixed launch count from medians, not a measured saving; the only measured attempt inside that class, the R159 repair banked at r40r, delivered 9.448478 ms, which is 36.9 percent of the 25.63977 ms ask; the 31 x median construction is an estimate because the medians are of different quantities, per-launch versus per-pass sum.
ORDERED_WHOLE_CLASS_CONTEXT: 34.041868 minus 3.5688 = 30.473068 ms; this shared stack upper bound is not additive with the fixed-launch bound.
RANK=1 NAME=WMMA inner-loop and launch geometry PRESENCE=kernel_sdpa_flash_wmma:2, supports_sdpa_flash_wmma:8, sdpa_flash_wmma:23, MLX_SDPA_NO_WMMA:3, flash_attn_ext_f16:0 DISPOSITION=PRESENT_WMMA; REFERENCE_PORT_ABSENT BOUND_MS=30.5797725 BOUND_TYPE=ESTIMATED_UPPER_BOUND_NOT_MEASURED_SAVING STOP=True.
RANK=2 NAME=Re-tile layout and padding PRESENCE=sdpa_flash_wmma_smem_retile:0 DISPOSITION=PORT_ABSENT BOUND=UNPRICED; historical R124 site and failed gate are recorded below.
RANK=3 NAME=R159 register-resident rescale and halved staging PRESENCE=params.r159:0, MLX_ROCM_R159:0, convert_acc_to_matrix_a:0, register_score:0 DISPOSITION=PORT_ABSENT PINNED_TREE_BOUND_MS=0 PORT_BOUND=UNPRICED.
RANK=4 NAME=Rescale staging and state PRESENCE=scale_reg:3, __shfl_sync:2 DISPOSITION=PRESENT_SCALAR_ROUTE_WITH_RE_TILE_STAGING_ABSENT BOUND=UNPRICED.
RANK=5 NAME=Phase synchronization and profiler PRESENCE=FA_PROFILE:3, threadfence:6, __threadfence:6 DISPOSITION=PRESENT_BUT_PROFILER_GATED DEFAULT_UNPROFILED_BOUND_MS=0 INSTRUMENTED_BOUND=UNPRICED.
RANK=6 NAME=Synchronization PRESENCE=threadfence:6, __threadfence:6 DISPOSITION=PRESENT BOUND=UNPRICED.
RANK=7 NAME=SMEM ABI PRESENCE=sdpa_flash_wmma_smem:5 DISPOSITION=PRESENT_HOST_ABI BOUND=UNPRICED.
RANKING_STOP: rank 1 reaches the remaining 16.191292 ms target; no other listed member has an independent measured member-specific bound reaching that target.
RE_TILE_DISPOSITION=DEFECT_WITH_SITE_IN_HISTORICAL_R124; PORT_ABSENT_AT_PR_TIP; NOT_A_DESIGN_LIMIT_LABEL.
RE_TILE_SITE: mlx/backend/rocm/flash_attention_wmma.hip at R124 commit be75e0a26fa0d036a5c188467ae22f17a36f58e7; Q_CHUNKS, Q_sh chunk offsets, and full-width padding are the named site.
RE_TILE_GATE: R124 has 3 bitwise passes and 8 failures; identity=NOT_RUN and wall=NOT_RUN; no current re-tile saving is claimed.
RE_TILE_NEXT_CANDIDATE: re-tile chunk-layout and full-width padding repair; its mechanism bound remains UNPRICED until a banked measurement exists.
SOURCES: evidence/p13-1218/r153-attention/r153-analysis.json; evidence/p13-1218/r87-attempt1/kernel-table.json; evidence/p13-1218/r87-attempt1/trace-reference/gpu/; evidence/p13-1218/copes-4171/corrections.json; evidence/p13-1218/r124-fullwidth-layout/terminal.md; evidence/p13-1218/r40p-attention-routes/presence.json.
