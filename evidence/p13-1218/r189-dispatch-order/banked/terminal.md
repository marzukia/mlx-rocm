STATUS=VALID READ=B REFERENCE_OVER_OURS=1.1385657693075864
VEHICLE_GATE status=PASS tok_s=9510.843139161723 expected_tok_s=9609.1 tolerance=0.05
ANCHOR source=evidence/p13-1218/r146-reference/attempt2/raw/anchor-form/result.json value=9609.1 tolerance=0.05 copied=true
PROFILER path=<MODELS>/radiance-host-opt-093/rocm/core-7.14/bin/rocprofv3 md5=132cb6a860aa84f0457251da97f6aa73
WHEEL md5=a88cdbbfe172c16a45470531e94c22ef GGUF_SHA256=26188c6050d525376a88b04514c236c5e28a36730f1e936f2a00314212b7ba42 PROMPT_SHA256=959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da
MATCHED_CLASS gflop_per_pass=6134.584836096 reference_ms_per_pass=59.74836925 ours_ms_per_pass=68.02744799999999 reference_rate_tflops=102.6736781790241 ours_rate_tflops=90.17808276588592
SHAPE M_N_K=3072x978x3072 reference_grid=['256x192x1'] ours_grid=['98304x1x1'] reference_lds=[0] ours_lds=[25600] reference_vgpr=[216] ours_vgpr=[256] reference_ms_per_pass=5.64165325 ours_ms_per_pass=12.573765999999999 gflop_per_pass=572.233089024 reference_rate_tflops=101.43003542871055 ours_rate_tflops=45.5100794005551 ratio=2.228737826097341
SHAPE M_N_K=3072x978x8192 reference_grid=['256x192x1'] ours_grid=['98304x1x1'] reference_lds=[0] ours_lds=[25600] reference_vgpr=[216] ours_vgpr=[256] reference_ms_per_pass=14.7946985 ours_ms_per_pass=14.46542675 gflop_per_pass=1525.954904064 reference_rate_tflops=103.14200752816963 ours_rate_tflops=105.4897951119209 ratio=0.9777439364512903
SHAPE M_N_K=5120x978x3072 reference_grid=['256x320x1'] ours_grid=['163840x1x1'] reference_lds=[0] ours_lds=[25600] reference_vgpr=[216] ours_vgpr=[256] reference_ms_per_pass=9.5574405 ours_ms_per_pass=10.1995455 gflop_per_pass=984.48703488 reference_rate_tflops=103.00739354642072 ours_rate_tflops=96.52263768812053 ratio=1.0671837821014944
SHAPE M_N_K=16384x978x3072 reference_grid=['256x1024x1'] ours_grid=['524288x1x1'] reference_lds=[0] ours_lds=[25600] reference_vgpr=[216] ours_vgpr=[256] reference_ms_per_pass=29.754577 ours_ms_per_pass=30.78870975 gflop_per_pass=3051.909808128 reference_rate_tflops=102.56942345804478 ours_rate_tflops=99.12431644291297 ratio=1.0347554176286895
UNMATCHED reference_extra_launches=4 rule=matched-prefix-per-shape
TRAFFIC full_width_read_bytes_per_pass=6357516288.0 formula=banked_insert_bytes/2 full_width_weight_write_bytes_estimate=8151920640 formula=2*packed_model_file_bytes
READS a=NOT_FIRED b=FIRED c=NOT_FIRED
NO SPEED SENTENCE; Cloudy computes. decode=FROZEN build=NOT_RUN PR=NOT_RUN BOARD_RELABEL=NOT_RUN
PHASE order=2026-12-22T13:12:15Z card_start=2026-12-22T13:32:30Z card_done=2026-12-22T13:33:01Z package_done=2026-12-22T13:38:58Z process_exit=2026-12-22T13:38:58Z session_elapsed_s=1603.581635
