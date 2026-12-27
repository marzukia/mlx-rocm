# R250 terminal — evaluator defect with arm healthy

Session=GATE_FAIL attempt=1 start=2026-12-23T11:18:38Z done=2026-12-23T11:18:49Z elapsed_s=11.625594928162172 lock=/var/tmp/gpu.lock.1
Error=ANSWER_CHECK_FAIL:C1
CAUSE=UNNAMED
Publication=MILLISECONDS_ONLY

## C1 terminal

- C1 rc=0 start=2026-12-23T11:18:41Z done=2026-12-23T11:18:46Z wheel_md5=637ff91e27b1ed966bec41335bd6e674 driver_md5=827fc065c4d507d7549af16a45b98846 runner_md5=a000331642195c939c6a850417ff4fb9 steady_n=9 median_ms=138.00610089674592 within_arm_range_ms=17.479771049693227 spread_ms=17.479771049693227 mad_ms=2.3656683042645454 algorithm_ids=["54c20100000000000000000000000000"] phase_closure_median_ms=0.05031959153711796.
- death_list=[]
- old_evaluator={"boolean_stream_1": true, "compared_with": "3cb65cad26f0a517", "result": false}
- fixed_evaluator={"boolean_stream_1": true, "expected_stream_1_digest": "3cb65cad26f0a517", "observed_stream_1_digest": "3cb65cad26f0a517", "result": true}
- arm_identity={"checks": {"logits": true, "prompt_sha": true, "prompt_tokens": true, "stream_1": true, "stream_8": true, "tokens_8": true}, "evaluable": true, "output_move": null, "provenance_checks": {"repo_head": true, "wheel": true}, "status": "MATCH"}

## Per-repetition terminal

- rep=0 cold=true region=A wall_ms=753.2415399327874 prompt_build_ms=677.3621921893209 first_decode_enqueue_ms=52.19439999200404 first_token_sync_ms=21.341401850804687 closure_residual_ms=2.343545900657773 cache_peak=6272581632 effective_cap=6272581632 hits=0 inserts=125 evictions=0 resident_entries=125 non_cache_active_bytes=6534520840 stream_sha=3cb65cad26f0a517
- rep=1 cold=false region=A wall_ms=130.19928196445107 prompt_build_ms=115.64820515923202 first_decode_enqueue_ms=2.0286499056965113 first_token_sync_ms=12.471359921619296 closure_residual_ms=0.05106697790324688 cache_peak=6272581632 effective_cap=6272581632 hits=125 inserts=0 evictions=0 resident_entries=125 non_cache_active_bytes=6534520840 stream_sha=3cb65cad26f0a517
- rep=2 cold=false region=A wall_ms=147.6790530141443 prompt_build_ms=133.0003140028566 first_decode_enqueue_ms=2.2882509510964155 first_token_sync_ms=12.342926114797592 closure_residual_ms=0.047561945393681526 cache_peak=6272581632 effective_cap=6272581632 hits=125 inserts=0 evictions=0 resident_entries=125 non_cache_active_bytes=6534520840 stream_sha=3cb65cad26f0a517
- rep=3 cold=false region=A wall_ms=132.16795912012458 prompt_build_ms=116.721177008003 first_decode_enqueue_ms=2.397448057308793 first_token_sync_ms=12.99999002367258 closure_residual_ms=0.049344031140208244 cache_peak=6272581632 effective_cap=6272581632 hits=125 inserts=0 evictions=0 resident_entries=125 non_cache_active_bytes=6534520840 stream_sha=3cb65cad26f0a517
- rep=4 cold=false region=A wall_ms=134.73620102740824 prompt_build_ms=120.11193507350981 first_decode_enqueue_ms=2.309032017365098 first_token_sync_ms=12.26599095389247 closure_residual_ms=0.049242982640862465 cache_peak=6272581632 effective_cap=6272581632 hits=125 inserts=0 evictions=0 resident_entries=125 non_cache_active_bytes=6534520840 stream_sha=3cb65cad26f0a517
- rep=5 cold=false region=A wall_ms=136.1509191337973 prompt_build_ms=121.4734420645982 first_decode_enqueue_ms=2.3098629899322987 first_token_sync_ms=12.318630935624242 closure_residual_ms=0.048983143642544746 cache_peak=6272581632 effective_cap=6272581632 hits=125 inserts=0 evictions=0 resident_entries=125 non_cache_active_bytes=6534520840 stream_sha=3cb65cad26f0a517
- rep=6 cold=false region=A wall_ms=138.00610089674592 prompt_build_ms=123.35622706450522 first_decode_enqueue_ms=2.3070969618856907 first_token_sync_ms=12.290348066017032 closure_residual_ms=0.05242880433797836 cache_peak=6272581632 effective_cap=6272581632 hits=125 inserts=0 evictions=0 resident_entries=125 non_cache_active_bytes=6534520840 stream_sha=3cb65cad26f0a517
- rep=7 cold=false region=A wall_ms=139.1633211169392 prompt_build_ms=124.31252794340253 first_decode_enqueue_ms=2.367462031543255 first_token_sync_ms=12.433758936822414 closure_residual_ms=0.04957220517098904 cache_peak=6272581632 effective_cap=6272581632 hits=125 inserts=0 evictions=0 resident_entries=125 non_cache_active_bytes=6534520840 stream_sha=3cb65cad26f0a517
- rep=8 cold=false region=A wall_ms=140.37176920101047 prompt_build_ms=125.72466093115509 first_decode_enqueue_ms=2.317155944183469 first_token_sync_ms=12.264257995411754 closure_residual_ms=0.06569433026015759 cache_peak=6272581632 effective_cap=6272581632 hits=125 inserts=0 evictions=0 resident_entries=125 non_cache_active_bytes=6534520840 stream_sha=3cb65cad26f0a517
- rep=9 cold=false region=A wall_ms=140.00750007107854 prompt_build_ms=125.22993399761617 first_decode_enqueue_ms=2.312607830390334 first_token_sync_ms=12.408941052854061 closure_residual_ms=0.0560171902179718 cache_peak=6272581632 effective_cap=6272581632 hits=125 inserts=0 evictions=0 resident_entries=125 non_cache_active_bytes=6534520840 stream_sha=3cb65cad26f0a517

## Reads

- (a) condition_met=false outcome=NOT_EVALUATED
- (b) condition_met=false outcome=NOT_EVALUATED
- (c) condition_met=false outcome=NOT_EVALUATED
- (d) condition_met=true outcome=ARM_WALL_NOT_RUN
- (e) condition_met=false outcome=NOT_MET

## Lock and opening witness

- Lock path: /var/tmp/gpu.lock.1; append succeeded. Pre-arm occupants and ten settled free-memory samples are in attempt1/session.log.
- No retry inside this round. No host state outside the lane paths was changed.

## Provenance

- control_wheel_md5=637ff91e27b1ed966bec41335bd6e674
- candidate_wheel_md5=2c9dfd4e5611b5defd39e3d745d4c95d
- window_a_driver_md5=827fc065c4d507d7549af16a45b98846
- original_runner_md5=a000331642195c939c6a850417ff4fb9
- decode=FROZEN anchors=UNCHANGED vllm=UNTOUCHED pr=UNCHANGED
