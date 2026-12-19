# ROUND 26 terminal

Provenance: extract_md5=5febe9c400f9ee8cc166f3399bd517e0; replay_md5=05f9b9b1dbda15d7f1e7aa13c90b13ce; analyze_md5=77138a0cad2d01774da9746d9972b2b0; wheel_so_md5=7f741814096164ab1883328c11882965. Configuration overrides=none.
Machine time: start=09:12:31; done=09:14:34; seconds=123.
SHAPE DIGEST: d0095c751a868b1d452bdfbe1b91d050db3cb17f2208ef869998d042592438be. Closure: 31+31+32+31=125 launches per rep; layer count=32.
CLASS index=0 status=OK M=3072 N=977 K=3072 launches_per_rep=31 launches_per_layer=0.968750 allocation_bytes=30879744 median_full_list_ms=3.702860 spread_full_list_ms=0.786208 per_launch_ms=0.119447 weighted_per_layer_ms=0.115714.
CLASS index=2 status=MISSING error=missing smoke or timed result.
CLASS index=1 status=OK M=3072 N=977 K=8192 launches_per_rep=31 launches_per_layer=0.968750 allocation_bytes=72341504 median_full_list_ms=11.323027 spread_full_list_ms=0.434713 per_launch_ms=0.365259 weighted_per_layer_ms=0.353845.
CLASS index=3 status=MISSING error=missing smoke or timed result.
COVERAGE: classes_cover=94.4% of layer multiply-add mass; a read-(a) result prices the whole layer with this disclosure.
READ: status=INSTRUMENT_VOID; X_ms_per_layer=missing; C_ms_per_layer=4.5413; ratio=missing; read=NONE; action=none.
INSTRUMENT ERROR: one or more classes failed smoke, timed, shape, wheel, or validity checks; differing fields=['class 2 missing result', 'class 3 missing result'].
DENSE READ ASSUMPTION: dense bfloat16 full-width weights match the cached dequant read for phi4-mini q8full; packed-weight reads are not reproduced. See r26_root_read.md.
No speed sentence and no anchor percentage. No PR, no battery, no mistral re-run, and no answer-key rows.
