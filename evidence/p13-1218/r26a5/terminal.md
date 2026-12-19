# ROUND 26 terminal

Provenance: extract_md5=5febe9c400f9ee8cc166f3399bd517e0; replay_md5=9eed4f5d756bbd4bf988538c93e8e7b1; analyze_md5=664713f0c8c3e795ecc594ff9f3d651f; wheel_so_md5=7f741814096164ab1883328c11882965. Configuration overrides=none.
Machine time: start=09:35:25; done=09:35:32; seconds=7.
SHAPE DIGEST: d0095c751a868b1d452bdfbe1b91d050db3cb17f2208ef869998d042592438be. Closure: 31+31+32+31=125 launches per rep; layer count=32.
RETENTION ARM label=candidate_ip_single status=OK release_per_launch=True launch_limit=1.
RETENTION SAMPLE label=candidate_ip_single rep=0 live_with_outputs_bytes=106676224 live_after_free_bytes=106676224 peak_after_free_bytes=138690560 cache_after_free_bytes=32014352.
RETENTION ARM label=candidate_ip_per_launch status=OK release_per_launch=True launch_limit=0.
RETENTION SAMPLE label=candidate_ip_per_launch rep=0 live_with_outputs_bytes=106676224 live_after_free_bytes=106676224 peak_after_free_bytes=170704896 cache_after_free_bytes=64028688.
RETENTION SAMPLE label=candidate_ip_per_launch rep=1 live_with_outputs_bytes=106676224 live_after_free_bytes=106676224 peak_after_free_bytes=170704896 cache_after_free_bytes=64028688.
CLASS index=0 status=OK M=3072 N=977 K=3072 launches_per_rep=31 launches_per_layer=0.968750 allocation_bytes=30879744 median_full_list_ms=4.814253 spread_full_list_ms=0.784575 per_launch_ms=0.155298 weighted_per_layer_ms=0.150445.
RETENTION class_index=0 release_per_launch=True launch_limit=0 live_with_outputs_bytes=24887296 live_after_free_bytes=24887296.
CLASS index=2 status=OK M=5120 N=977 K=3072 launches_per_rep=32 launches_per_layer=1.000000 allocation_bytes=47464448 median_full_list_ms=8.670683 spread_full_list_ms=0.535063 per_launch_ms=0.270959 weighted_per_layer_ms=0.270959.
RETENTION class_index=2 release_per_launch=True launch_limit=0 live_with_outputs_bytes=37470208 live_after_free_bytes=37470208.
CLASS index=1 status=OK M=3072 N=977 K=8192 launches_per_rep=31 launches_per_layer=0.968750 allocation_bytes=72341504 median_full_list_ms=10.207812 spread_full_list_ms=0.217221 per_launch_ms=0.329284 weighted_per_layer_ms=0.318994.
RETENTION class_index=1 release_per_launch=True launch_limit=0 live_with_outputs_bytes=66338816 live_after_free_bytes=66338816.
CLASS index=3 status=OK M=16384 N=977 K=3072 launches_per_rep=31 launches_per_layer=0.968750 allocation_bytes=138680320 median_full_list_ms=21.262708 spread_full_list_ms=0.124014 per_launch_ms=0.685894 weighted_per_layer_ms=0.664460.
RETENTION class_index=3 release_per_launch=True launch_limit=0 live_with_outputs_bytes=106676224 live_after_free_bytes=106676224.
WEIGHTED SUM: X_ms_per_layer=1.404858; full_list_sum_ms=44.955456; full_list_sum_div_32_ms=1.404858; unit_crosscheck_ok=True; units=ms/layer-equivalent.
COVERAGE: classes_cover=94.4% of layer multiply-add mass; a read-(a) result prices the whole layer with this disclosure.
READ: status=READ_C; X_ms_per_layer=1.4048580051166937; C_ms_per_layer=4.5413; ratio=0.3093515084043542; read=READ_C_NOT_MATMUL_BOUND; action=next instrument is a layer-substitution run at fixed L; no third profiler attempt.
DENSE READ ASSUMPTION: dense bfloat16 full-width weights match the cached dequant read for phi4-mini q8full; packed-weight reads are not reproduced. See r26_root_read.md.
No speed sentence and no anchor percentage. No PR, no battery, no mistral re-run, and no answer-key rows.
