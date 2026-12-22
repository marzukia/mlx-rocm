# R205 pointer-build provenance

SOURCE_HEAD=470086ad5d02406ee51e23811ea09d5da290e0c5; BASE_DIFF=qmm.hip only, 158 insertions at that commit; WARM_PROBE=start_iso=2026-12-22T22:03:15Z; done_iso=2026-12-22T22:03:49Z; elapsed_s=34; rc=0; build_temp=/var/tmp/r204-full-build; evidence=provenance/r205-probe-session.env.
BUILD=start_iso=2026-12-22T22:03:56Z; done_iso=2026-12-22T22:06:56Z; elapsed_s=180; build_rc=0; wheel_md5=d5d8b088109041b5ccc904232fed6b72; build_temp=/var/tmp/r205-full-build; scratch=/var/tmp/r205-full-tmp.
SCREEN=start_iso=2026-12-22T22:06:56Z; done_iso=2026-12-22T22:07:05Z; elapsed_s=9.308; rc=0; runs=2/2; route_proof=PASS; probe_count=218 each; fire_count=32; card_runs=0/8; card_allowed=false; accuracy_gate=FAIL; reconciliation=false.
POINTER_READ=merge_eq_c=1 on all 32 fire lines; c_ptr equals merge_dest_ptr per fire; partial_ptr is distinct. Capture lines are host NumPy addresses: control pointer=1119073104, candidate pointer=1200039264; elements=200064; shape=[1,200064]. These host addresses differ from the device c addresses; no device-array pointer was exposed by the temporary capture print.
ACCURACY=winner_unchanged=false; above_8_steps=200060/200064; changed_elements=200064; mean_bfloat16_steps=275.846615090831; worst_bfloat16_steps=946.040386626286; top64_inside=0.
PROVENANCE_NOTE=The round metadata contains a stale probe_log field naming /var/tmp/r205-probe-existing.log; the actual warm probe log is provenance/r205-probe.log, with exact stamps in provenance/r205-probe-session.env. The temporary capture probe is preserved as provenance/r205_probe.py.
RAW_SOURCES=raw/results and raw/logs copied from the Neon screen; provenance/ contains build, probe, round, script, and temporary capture-probe records. Text files were sanitized for fleet identifiers before commit.
STOP=POINTER_TRAIL_BANKED_AWAITING_CLOUDY; Decode=FROZEN; PR=NONE; MERGE=NONE; ANCHOR=UNCHANGED; BOARD_RELABEL=NONE; VLLM=UNTOUCHED. No speed sentence; Cloudy computes percentages.
