# ROUND 26 terminal

Provenance: extract_md5=5febe9c400f9ee8cc166f3399bd517e0; replay_md5=d90f4ec4cb92ea2ef6ee7e7b46a33135; analyze_md5=9eecee2b9e876bde32c5e17e8fe345c4; wheel_so_md5=7f741814096164ab1883328c11882965. Configuration overrides=none.
Machine time: start=09:25:07; done=09:25:13; seconds=6.
SHAPE DIGEST: d0095c751a868b1d452bdfbe1b91d050db3cb17f2208ef869998d042592438be. Closure: 31+31+32+31=125 launches per rep; layer count=32.
CLASS index=0 status=OK M=3072 N=977 K=3072 launches_per_rep=31 launches_per_layer=0.968750 allocation_bytes=30879744 median_full_list_ms=3.813149 spread_full_list_ms=0.836685 per_launch_ms=0.123005 weighted_per_layer_ms=0.119161.
CLASS index=2 status=OK M=5120 N=977 K=3072 launches_per_rep=32 launches_per_layer=1.000000 allocation_bytes=47464448 median_full_list_ms=7.672456 spread_full_list_ms=0.656443 per_launch_ms=0.239764 weighted_per_layer_ms=0.239764.
CLASS index=1 status=OK M=3072 N=977 K=8192 launches_per_rep=31 launches_per_layer=0.968750 allocation_bytes=72341504 median_full_list_ms=9.216569 spread_full_list_ms=0.352557 per_launch_ms=0.297309 weighted_per_layer_ms=0.288018.
CLASS index=3 status=OK M=16384 N=977 K=3072 launches_per_rep=31 launches_per_layer=0.968750 allocation_bytes=138680320 median_full_list_ms=19.977803 spread_full_list_ms=0.884123 per_launch_ms=0.644445 weighted_per_layer_ms=0.624306.
WEIGHTED SUM: X_ms_per_layer=1.271249; full_list_sum_ms=40.679977; full_list_sum_div_32_ms=1.271249; unit_crosscheck_ok=True; units=ms/layer-equivalent.
COVERAGE: classes_cover=94.4% of layer multiply-add mass; a read-(a) result prices the whole layer with this disclosure.
READ: status=READ_C; X_ms_per_layer=1.2712492753053084; C_ms_per_layer=4.5413; ratio=0.279930697224431; read=READ_C_NOT_MATMUL_BOUND; action=next instrument is a layer-substitution run at fixed L; no third profiler attempt.
DENSE READ ASSUMPTION: dense bfloat16 full-width weights match the cached dequant read for phi4-mini q8full; packed-weight reads are not reproduced. See r26_root_read.md.
No speed sentence and no anchor percentage. No PR, no battery, no mistral re-run, and no answer-key rows.
