# R117 R104-R117 record consolidation

STATUS: R117_RECORD_COMPLETE_PENDING_CLOUDY_RULING. R116 is MEASURED, not gate-pass: IDENTITY_FAIL and PROFILER_TRACE_GAP remain explicit.

R116 product branch candidate/r116-retile resolves at 58616f7daef962a940bfa5b5ede7fa4eef38b8c3 on origin and the bare mirror. Wheel md5=a892e1b192434cd4e81e19e71dbdb027. The attempt5 chain completed build, load smoke, both paired sessions, and the flag-off timer with rc=0 in 56 s. Build-attempt stamps total 275 s; the separate identity capture has two arms.

R116 session 1 unprofiled control_median_ms=149.0986079443246 candidate_median_ms=140.39789116941392 delta_ms=8.700716774910688 n_steady=9 cold_excluded=1.
R116 session 2 unprofiled control_median_ms=150.1895401161164 candidate_median_ms=142.28825899772346 delta_ms=7.901281118392944 n_steady=9 cold_excluded=1.
R116 bar fixed_min_delta_ms=6 same_sign=true bar_met_both_sessions=true classification=6_TO_10_PRICED_PARTIAL.
R116 identity token streams differ and logits digests differ. Max absolute logit delta=42.14625930786133; max relative logit delta=2.7780310771702927. The capture is labelled post_chain_same_wheel_prefill_capture.
R115 timer phase medians: prompt_build_ms=114.90419809706509, first_decode_enqueue_ms=1.880137948319316, first_token_sync_ms=13.949748128652573, allocator_cache_snapshot_ms=0.00786525197327137.
Profiler trace_file_count=0; actual_vgpr=UNAVAILABLE; profiler_lds=UNAVAILABLE; untouched_class_ratios=UNAVAILABLE_NO_PROFILER_TRACES.

R112 and R113 pages carry measured addenda and refreshed packet manifests. R114 remains the R111 primary bank. R117 consolidates the R104-R117 record set on candidate/r116-retile at e138ba52458830b8ce27b4ff06dd4ce88c76cdc3; candidate/r108-r109-zero-card is a side ref and is not the record. PR #14 remains OPEN at ff7bb2589018cc079e375d65d5d44e89dc19fffc.

R117-SESSION-DONE failed=0 card_minutes=0 scan_tip=e138ba52458830b8ce27b4ff06dd4ce88c76cdc3
