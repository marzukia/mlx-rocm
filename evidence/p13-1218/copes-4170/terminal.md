# COPES-CHECK 4170 zero-card correction bank

STATUS: FILE_ONLY_CORRECTIONS. No card, build, PR, merge, decode, answer-key, precision, anchor, or vLLM change.
PRICING: the 29.3 percent realisation ratio and the no-priced-combination-reaches-the-gate conclusion are WITHDRAWN. The R79 154.780886-149.169200 difference is cross-wheel and cross-session context only. The 19.176551 ms value is a scaled-share prediction, not a measurement. The prediction-only ceiling 19.176551+21.337364=40.513915 ms exceeds the 27.557747 ms gap; the gate is not proven unreachable. The lever size is UNPRICED and the price sheet is predictions, not measurements.

## R86 POST-HOC zero-card re-analysis

R80 original verdict remains CONTESTED and wall_scored=false. These are analyses of existing records, not new runs. The exclusion rule was written before this re-analysis; only r1-board-p1 in attempt1 and r3-attention-p2 in attempt2 are excluded in the second basis. Attempt1 uses its preserved original aggregate because the canonical per-run files were overwritten by attempt2.
R86_SEM_BASIS: for each basis, paired board-minus-attention process-median deltas on common processes; SEM is sample standard deviation divided by the square root of the paired process count.

R86 attempt1 PRIMARY_GAIN all_arms_pooled_median=2.7316416380926967 ms paired_sem=0.29040199888516605 ms; excluded_medians_of_process_medians=2.344262320548296 ms paired_sem=0.34940867722120234 ms.
R86 attempt1 EXCLUSIONS [{'runid': 'r1-board-p1', 'steady_spread_ms': 22.324485704302788}]; original_status=R80_CONTESTED wall_scored=False.
R86 attempt1 ALL_ARMS pooled_median board=153.41080713551491 attention=150.67916549742222 gain=2.7316416380926967 paired_sem=0.29040199888516605 paired_processes=6.
R86 attempt1 ALL_ARMS median_of_process_medians board=153.77366240136325 attention=150.9547915775329 gain=2.818870823830366 paired_sem=0.29040199888516605 paired_processes=6.
R86 attempt1 EXCLUDED pooled_median board=153.37527100928128 attention=150.67916549742222 gain=2.6961055118590593 paired_sem=0.34940867722120234 paired_processes=5.
R86 attempt1 EXCLUDED median_of_process_medians board=153.29905389808118 attention=150.9547915775329 gain=2.344262320548296 paired_sem=0.34940867722120234 paired_processes=5.
R86 attempt2 PRIMARY_GAIN all_arms_pooled_median=2.2382260067388415 ms paired_sem=0.2945677766692117 ms; excluded_medians_of_process_medians=2.3605029564350843 ms paired_sem=0.3211709603220088 ms.
R86 attempt2 EXCLUSIONS [{'runid': 'r3-attention-p2', 'steady_spread_ms': 24.50307086110115}]; original_status=R80_CONTESTED wall_scored=False.
R86 attempt2 ALL_ARMS pooled_median board=155.053666443564 attention=152.81544043682516 gain=2.2382260067388415 paired_sem=0.2945677766692117 paired_processes=6.
R86 attempt2 ALL_ARMS median_of_process_medians board=155.14803095720708 attention=152.84712496213615 gain=2.3009059950709343 paired_sem=0.2945677766692117 paired_processes=6.
R86 attempt2 EXCLUDED pooled_median board=155.053666443564 attention=152.80363894999027 gain=2.2500274935737252 paired_sem=0.3211709603220088 paired_processes=5.
R86 attempt2 EXCLUDED median_of_process_medians board=155.14803095720708 attention=152.787528000772 gain=2.3605029564350843 paired_sem=0.3211709603220088 paired_processes=5.

INSTRUMENT_DISTRIBUTION arms=24 trips=2 observed_rate=0.08333333333333333 expected_trips_per_12_arm_session=1.0 corrected_rate=one per twelve; previous one per six is withdrawn.
STANDING_RULE: every future session design must state its expected trip rate against the published spread distribution; a design whose acceptance condition is likely to fire on instrument noise must be re-budgeted before it runs.

## Matched-position statistic correction

DEFINITION: mean over matched positions, both arms, positions listed. The paired SEM is computed over the 18 per-rep deltas. A median of nine position means is not a cross-arm counterpart.
R79_PAIR board_mean=194.35819529462606 attention_mean=152.54522867811224 paired_delta=-41.812966616513826 paired_steady_rep_sem=16.07550865231472 positions=[1, 2, 3, 4, 5, 6, 7, 8, 9] paired_reps=18.
R79_OLD_LABEL board_median_of_position_means=199.16664448101074 at_position=7; attention_median_of_position_means=149.55748710781336 at_position=9; these are not the like-for-like pair.
PACKET_STAT face=mistral-7b pooled_median=272.8040525689721 mean_over_matched_positions=273.36047417742924 median_of_position_means_context=272.2390430280939 positions=[1, 2, 3, 4, 5, 6, 7, 8, 9].
PACKET_STAT face=llama31-8b pooled_median=253.9664370706305 mean_over_matched_positions=253.8354442998146 median_of_position_means_context=255.00645046122372 positions=[1, 2, 3, 4, 5, 6, 7, 8, 9].
PACKET_STAT face=phi4-mini pooled_median=154.78088601958007 mean_over_matched_positions=156.3926241878006 median_of_position_means_context=156.04524000082165 positions=[1, 2, 3, 4, 5, 6, 7, 8, 9].
PACKET_STAT face=gemma-4-e4b pooled_median=183.82175348233432 mean_over_matched_positions=183.7972494928787 median_of_position_means_context=183.50716354325414 positions=[1, 2, 3, 4, 5, 6, 7, 8, 9].
PACKET_STAT face=nemotron-e4b pooled_median=183.87610698118806 mean_over_matched_positions=193.0884022731334 median_of_position_means_context=184.08177595119923 positions=[1, 2, 3, 4, 5, 6, 7, 8, 9].
PACKET_STAT face=qwen35-4b pooled_median=262.78350001666695 mean_over_matched_positions=262.7878036841543 median_of_position_means_context=262.5385309802368 positions=[1, 2, 3, 4, 5, 6, 7, 8, 9].
PACKET_STAT face=llama32-3b pooled_median=127.2555774776265 mean_over_matched_positions=125.656797679969 median_of_position_means_context=127.4285449180752 positions=[1, 2, 3, 4, 5, 6, 7, 8, 9].

## R85 per-trace provenance stamps

These stamps do not change the pending R85 ruling. Cache-state labels and multiply classes are separate fields.
R85_STAMP kind=r33a1 wheel_md5=7f741814096164ab1883328c11882965 repo_head=94043d56478fba55464d2645d5f76d5f87f68bd4 repo_head_basis=timestamp-bound registered-probe/finalization commits; no repo_head field in the tracked payload prompt_token_counts=[366, 420, 610, 978] prompt_basis=recorded arm N values; no separate prompt_tokens field pre_rollback=True.
R85_SHAPES kind=r33a1 shapes=[[3072, 609, 3072], [3072, 609, 8192], [3072, 977, 3072], [3072, 977, 8192], [5120, 609, 3072], [5120, 977, 3072], [16384, 609, 3072], [16384, 977, 3072], [3072, 365, 3072], [3072, 365, 8192], [3072, 419, 3072], [3072, 419, 8192], [5120, 365, 3072], [5120, 419, 3072], [16384, 365, 3072], [16384, 419, 3072], 'NOT_RECORDED'].
R85_MATMUL kind=r33a1 family=cijk_dequant_rocblas shape=[3072, 609, 3072] cache_state=PATH_WARM multiply_class=HIPBLASLT_BF16_DENSE_SUBSTITUTE graded_warm_quantized_path=False.
R85_MATMUL kind=r33a1 family=cijk_dequant_rocblas shape=[3072, 609, 8192] cache_state=PATH_WARM multiply_class=HIPBLASLT_BF16_DENSE_SUBSTITUTE graded_warm_quantized_path=False.
R85_MATMUL kind=r33a1 family=cijk_dequant_rocblas shape=[3072, 977, 3072] cache_state=PATH_WARM multiply_class=HIPBLASLT_BF16_DENSE_SUBSTITUTE graded_warm_quantized_path=False.
R85_MATMUL kind=r33a1 family=cijk_dequant_rocblas shape=[3072, 977, 8192] cache_state=PATH_WARM multiply_class=HIPBLASLT_BF16_DENSE_SUBSTITUTE graded_warm_quantized_path=False.
R85_MATMUL kind=r33a1 family=cijk_dequant_rocblas shape=[5120, 609, 3072] cache_state=PATH_WARM multiply_class=HIPBLASLT_BF16_DENSE_SUBSTITUTE graded_warm_quantized_path=False.
R85_MATMUL kind=r33a1 family=cijk_dequant_rocblas shape=[5120, 977, 3072] cache_state=PATH_WARM multiply_class=HIPBLASLT_BF16_DENSE_SUBSTITUTE graded_warm_quantized_path=False.
R85_MATMUL kind=r33a1 family=cijk_dequant_rocblas shape=[16384, 609, 3072] cache_state=PATH_WARM multiply_class=HIPBLASLT_BF16_DENSE_SUBSTITUTE graded_warm_quantized_path=False.
R85_MATMUL kind=r33a1 family=cijk_dequant_rocblas shape=[16384, 977, 3072] cache_state=PATH_WARM multiply_class=HIPBLASLT_BF16_DENSE_SUBSTITUTE graded_warm_quantized_path=False.
R85_MATMUL kind=r33a1 family=qmm_wmma_dense shape=[3072, 365, 3072] cache_state=PATH_COLD multiply_class=FUSED_QUANTIZED_WMMA graded_warm_quantized_path=False.
R85_MATMUL kind=r33a1 family=qmm_wmma_dense shape=[3072, 365, 8192] cache_state=PATH_COLD multiply_class=FUSED_QUANTIZED_WMMA graded_warm_quantized_path=False.
R85_MATMUL kind=r33a1 family=qmm_wmma_dense shape=[3072, 419, 3072] cache_state=PATH_COLD multiply_class=FUSED_QUANTIZED_WMMA graded_warm_quantized_path=False.
R85_MATMUL kind=r33a1 family=qmm_wmma_dense shape=[3072, 419, 8192] cache_state=PATH_COLD multiply_class=FUSED_QUANTIZED_WMMA graded_warm_quantized_path=False.
R85_MATMUL kind=r33a1 family=qmm_wmma_dense shape=[5120, 365, 3072] cache_state=PATH_COLD multiply_class=FUSED_QUANTIZED_WMMA graded_warm_quantized_path=False.
R85_MATMUL kind=r33a1 family=qmm_wmma_dense shape=[5120, 419, 3072] cache_state=PATH_COLD multiply_class=FUSED_QUANTIZED_WMMA graded_warm_quantized_path=False.
R85_MATMUL kind=r33a1 family=qmm_wmma_dense shape=[16384, 365, 3072] cache_state=PATH_COLD multiply_class=FUSED_QUANTIZED_WMMA graded_warm_quantized_path=False.
R85_MATMUL kind=r33a1 family=qmm_wmma_dense shape=[16384, 419, 3072] cache_state=PATH_COLD multiply_class=FUSED_QUANTIZED_WMMA graded_warm_quantized_path=False.
R85_MATMUL kind=r33a1 family=qmv_wide_decode shape=NOT_RECORDED cache_state=DECODE multiply_class=QUANTIZED_DECODE_QMV graded_warm_quantized_path=False.
R85_MATMUL kind=r33a1 family=gemv_single_decode shape=NOT_RECORDED cache_state=DECODE multiply_class=DECODE_GEMV graded_warm_quantized_path=False.
R85_STAMP kind=r33a2 wheel_md5=7f741814096164ab1883328c11882965 repo_head=c2102e7b5db0ff3d6c08c4b643e4456b57db7dcd repo_head_basis=timestamp-bound registered-probe/finalization commits; no repo_head field in the tracked payload prompt_token_counts=[366, 420, 610, 978] prompt_basis=recorded arm N values; no separate prompt_tokens field pre_rollback=True.
R85_SHAPES kind=r33a2 shapes=[[3072, 609, 3072], [3072, 609, 8192], [3072, 977, 3072], [3072, 977, 8192], [5120, 609, 3072], [5120, 977, 3072], [16384, 609, 3072], [16384, 977, 3072], [3072, 365, 3072], [3072, 365, 8192], [3072, 419, 3072], [3072, 419, 8192], [5120, 365, 3072], [5120, 419, 3072], [16384, 365, 3072], [16384, 419, 3072], 'NOT_RECORDED'].
R85_MATMUL kind=r33a2 family=cijk_dequant_rocblas shape=[3072, 609, 3072] cache_state=PATH_WARM multiply_class=HIPBLASLT_BF16_DENSE_SUBSTITUTE graded_warm_quantized_path=False.
R85_MATMUL kind=r33a2 family=cijk_dequant_rocblas shape=[3072, 609, 8192] cache_state=PATH_WARM multiply_class=HIPBLASLT_BF16_DENSE_SUBSTITUTE graded_warm_quantized_path=False.
R85_MATMUL kind=r33a2 family=cijk_dequant_rocblas shape=[3072, 977, 3072] cache_state=PATH_WARM multiply_class=HIPBLASLT_BF16_DENSE_SUBSTITUTE graded_warm_quantized_path=False.
R85_MATMUL kind=r33a2 family=cijk_dequant_rocblas shape=[3072, 977, 8192] cache_state=PATH_WARM multiply_class=HIPBLASLT_BF16_DENSE_SUBSTITUTE graded_warm_quantized_path=False.
R85_MATMUL kind=r33a2 family=cijk_dequant_rocblas shape=[5120, 609, 3072] cache_state=PATH_WARM multiply_class=HIPBLASLT_BF16_DENSE_SUBSTITUTE graded_warm_quantized_path=False.
R85_MATMUL kind=r33a2 family=cijk_dequant_rocblas shape=[5120, 977, 3072] cache_state=PATH_WARM multiply_class=HIPBLASLT_BF16_DENSE_SUBSTITUTE graded_warm_quantized_path=False.
R85_MATMUL kind=r33a2 family=cijk_dequant_rocblas shape=[16384, 609, 3072] cache_state=PATH_WARM multiply_class=HIPBLASLT_BF16_DENSE_SUBSTITUTE graded_warm_quantized_path=False.
R85_MATMUL kind=r33a2 family=cijk_dequant_rocblas shape=[16384, 977, 3072] cache_state=PATH_WARM multiply_class=HIPBLASLT_BF16_DENSE_SUBSTITUTE graded_warm_quantized_path=False.
R85_MATMUL kind=r33a2 family=qmm_wmma_dense shape=[3072, 365, 3072] cache_state=PATH_COLD multiply_class=FUSED_QUANTIZED_WMMA graded_warm_quantized_path=False.
R85_MATMUL kind=r33a2 family=qmm_wmma_dense shape=[3072, 365, 8192] cache_state=PATH_COLD multiply_class=FUSED_QUANTIZED_WMMA graded_warm_quantized_path=False.
R85_MATMUL kind=r33a2 family=qmm_wmma_dense shape=[3072, 419, 3072] cache_state=PATH_COLD multiply_class=FUSED_QUANTIZED_WMMA graded_warm_quantized_path=False.
R85_MATMUL kind=r33a2 family=qmm_wmma_dense shape=[3072, 419, 8192] cache_state=PATH_COLD multiply_class=FUSED_QUANTIZED_WMMA graded_warm_quantized_path=False.
R85_MATMUL kind=r33a2 family=qmm_wmma_dense shape=[5120, 365, 3072] cache_state=PATH_COLD multiply_class=FUSED_QUANTIZED_WMMA graded_warm_quantized_path=False.
R85_MATMUL kind=r33a2 family=qmm_wmma_dense shape=[5120, 419, 3072] cache_state=PATH_COLD multiply_class=FUSED_QUANTIZED_WMMA graded_warm_quantized_path=False.
R85_MATMUL kind=r33a2 family=qmm_wmma_dense shape=[16384, 365, 3072] cache_state=PATH_COLD multiply_class=FUSED_QUANTIZED_WMMA graded_warm_quantized_path=False.
R85_MATMUL kind=r33a2 family=qmm_wmma_dense shape=[16384, 419, 3072] cache_state=PATH_COLD multiply_class=FUSED_QUANTIZED_WMMA graded_warm_quantized_path=False.
R85_MATMUL kind=r33a2 family=qmv_wide_decode shape=NOT_RECORDED cache_state=DECODE multiply_class=QUANTIZED_DECODE_QMV graded_warm_quantized_path=False.
R85_MATMUL kind=r33a2 family=gemv_single_decode shape=NOT_RECORDED cache_state=DECODE multiply_class=DECODE_GEMV graded_warm_quantized_path=False.
R85_STAMP kind=r55-phi4 wheel_md5=7f741814096164ab1883328c11882965 repo_head=d3a97051a34be597917e078ae1734c7ae816497e repo_head_basis=None prompt_token_counts=[978] prompt_basis=raw profile payload prompt_tokens pre_rollback=True.
R85_SHAPES kind=r55-phi4 shapes=[[3072, 977, 3072], [3072, 977, 8192], [5120, 977, 3072], [16384, 977, 3072], 'NOT_RECORDED'].
R85_MATMUL kind=r55-phi4 family=cijk_dequant_rocblas shape=[3072, 977, 3072] cache_state=WARM_QUANTIZED multiply_class=HIPBLASLT_BF16_DENSE_SUBSTITUTE graded_warm_quantized_path=False.
R85_MATMUL kind=r55-phi4 family=cijk_dequant_rocblas shape=[3072, 977, 8192] cache_state=WARM_QUANTIZED multiply_class=HIPBLASLT_BF16_DENSE_SUBSTITUTE graded_warm_quantized_path=False.
R85_MATMUL kind=r55-phi4 family=cijk_dequant_rocblas shape=[5120, 977, 3072] cache_state=WARM_QUANTIZED multiply_class=HIPBLASLT_BF16_DENSE_SUBSTITUTE graded_warm_quantized_path=False.
R85_MATMUL kind=r55-phi4 family=cijk_dequant_rocblas shape=[16384, 977, 3072] cache_state=WARM_QUANTIZED multiply_class=HIPBLASLT_BF16_DENSE_SUBSTITUTE graded_warm_quantized_path=False.
R85_MATMUL kind=r55-phi4 family=qmv_wide_decode shape=NOT_RECORDED cache_state=DECODE multiply_class=QUANTIZED_DECODE_QMV graded_warm_quantized_path=False.
R85_MATMUL kind=r55-phi4 family=gemv_single_decode shape=NOT_RECORDED cache_state=DECODE multiply_class=DECODE_GEMV graded_warm_quantized_path=False.
R85_STAMP kind=r55b-mistral wheel_md5=7f741814096164ab1883328c11882965 repo_head=d3a97051a34be597917e078ae1734c7ae816497e repo_head_basis=None prompt_token_counts=[1079] prompt_basis=raw profile payload prompt_tokens pre_rollback=True.
R85_SHAPES kind=r55b-mistral shapes=[[1024, 1078, 4096], [4096, 1078, 4096], [4096, 1078, 14336], [14336, 1078, 4096], 'NOT_RECORDED'].
R85_MATMUL kind=r55b-mistral family=cijk_dequant_rocblas shape=[1024, 1078, 4096] cache_state=CHURNED_QUANTIZED multiply_class=FP16_DEQUANT_ROCBLAS_DENSE_SUBSTITUTE graded_warm_quantized_path=False.
R85_MATMUL kind=r55b-mistral family=cijk_dequant_rocblas shape=[4096, 1078, 4096] cache_state=CHURNED_QUANTIZED multiply_class=FP16_DEQUANT_ROCBLAS_DENSE_SUBSTITUTE graded_warm_quantized_path=False.
R85_MATMUL kind=r55b-mistral family=cijk_dequant_rocblas shape=[4096, 1078, 14336] cache_state=CHURNED_QUANTIZED multiply_class=FP16_DEQUANT_ROCBLAS_DENSE_SUBSTITUTE graded_warm_quantized_path=False.
R85_MATMUL kind=r55b-mistral family=cijk_dequant_rocblas shape=[14336, 1078, 4096] cache_state=CHURNED_QUANTIZED multiply_class=FP16_DEQUANT_ROCBLAS_DENSE_SUBSTITUTE graded_warm_quantized_path=False.
R85_MATMUL kind=r55b-mistral family=qmv_wide_decode shape=NOT_RECORDED cache_state=DECODE multiply_class=QUANTIZED_DECODE_QMV graded_warm_quantized_path=False.
R85_MATMUL kind=r55b-mistral family=gemv_single_decode shape=NOT_RECORDED cache_state=DECODE multiply_class=DECODE_GEMV graded_warm_quantized_path=False.

## Per-session machine-time ledger

Session windows and timed-loop elapsed fields are separate. R79's 220 s and 257 s values are logged timed-loop elapsed fields, not its 20 s and 12 s OS session windows.
TIME R77 measured session START=2026-12-20T07:15:44Z DONE=2026-12-20T07:16:42Z session_window_s=58 machine_time_s=58 basis=logged elapsed_s; session window agrees measured_arms=10 dry_arms=5 conflict=False.
TIME R79 build window START=2026-12-20T07:34:23Z DONE=2026-12-20T07:34:30Z session_window_s=7 machine_time_s=7 basis=build window measured_arms=0 dry_arms=0 conflict=False.
TIME R79 build window START=2026-12-20T07:34:44Z DONE=2026-12-20T07:37:43Z session_window_s=179 machine_time_s=179 basis=build window measured_arms=0 dry_arms=0 conflict=False.
TIME R79 dry/preflight session START=2026-12-20T07:37:50Z DONE=2026-12-20T07:37:50Z session_window_s=0 machine_time_s=0 basis=session window; no timed-loop elapsed field measured_arms=0 dry_arms=1 conflict=False.
TIME R79 measured session START=2026-12-20T07:38:04Z DONE=2026-12-20T07:38:24Z session_window_s=20 machine_time_s=220 basis=logged timed-loop elapsed_s measured_arms=2 dry_arms=2 conflict=True.
TIME R79 measured session START=2026-12-20T07:38:49Z DONE=2026-12-20T07:39:01Z session_window_s=12 machine_time_s=257 basis=logged timed-loop elapsed_s measured_arms=2 dry_arms=0 conflict=True.
TIME R80 measured session attempt1 START=2026-12-20T08:01:34Z DONE=2026-12-20T08:02:40Z session_window_s=66 machine_time_s=66 basis=logged machine_time_s; session window agrees measured_arms=12 dry_arms=2 conflict=False.
TIME R80 measured session attempt2 START=2026-12-20T08:02:40Z DONE=2026-12-20T08:03:46Z session_window_s=66 machine_time_s=66 basis=logged machine_time_s; session window agrees measured_arms=12 dry_arms=2 conflict=False.
TIME R83 measured session START=2026-12-20T08:26:40Z DONE=2026-12-20T08:27:02Z session_window_s=22 machine_time_s=22 basis=logged machine_time_s; session window agrees measured_arms=2 dry_arms=2 conflict=False.
R83_LAUNCHER_ABORT: launcher-head-mismatch.log is preserved; it has no session timestamp and is not counted as a measured session.
PR remains closed. R80 remains refused as a scored session. No new run was started.
