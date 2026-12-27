# R248 terminal

Session=GATE_FAIL corrected_round=1 start=2026-12-23T10:02:35Z done=2026-12-23T10:02:43Z elapsed_s=7.696387828094885
Error=LOGITS_MOVE:A1
CAUSE=UNNAMED

## Arm terminal

- A1 rc=0 start=2026-12-23T10:02:35Z done=2026-12-23T10:02:40Z wheel_md5=637ff91e27b1ed966bec41335bd6e674 driver_md5=827fc065c4d507d7549af16a45b98846 measured_median_ms=133.24469421058893 spread_ms=12.741504004225135 outlier_count=0 algorithm_ids=["54c20100000000000000000000000000"] graded_wall=NOT_RUN
- output_gate_logits_sha256=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4
- digest_gate_expected=4 digest_gate_captured=4 digest_gate_pass=true

## Per-repetition terminal

- rep=0 cold=true region=A wall_ms=755.4883691482246 cache_peak=6272581632 effective_cap=6272581632 hits=0 inserts=125 evictions=0 resident_entries=125 non_cache_active_bytes=6535323656 logits_sha256=b4255eeb1a73bb51e499e4773a2228395a4c3297efb5d0ff417eccafd99614e1 stream_sha=3cb65cad26f0a517
- rep=1 cold=false region=A wall_ms=133.24469421058893 cache_peak=6272581632 effective_cap=6272581632 hits=125 inserts=0 evictions=0 resident_entries=125 non_cache_active_bytes=6536126472 logits_sha256=b4255eeb1a73bb51e499e4773a2228395a4c3297efb5d0ff417eccafd99614e1 stream_sha=3cb65cad26f0a517
- rep=2 cold=false region=A wall_ms=145.31799196265638 cache_peak=6272581632 effective_cap=6272581632 hits=125 inserts=0 evictions=0 resident_entries=125 non_cache_active_bytes=6536929288 logits_sha256=b4255eeb1a73bb51e499e4773a2228395a4c3297efb5d0ff417eccafd99614e1 stream_sha=3cb65cad26f0a517
- rep=3 cold=false region=A wall_ms=132.57648795843124 cache_peak=6272581632 effective_cap=6272581632 hits=125 inserts=0 evictions=0 resident_entries=125 non_cache_active_bytes=6537732104 logits_sha256=b4255eeb1a73bb51e499e4773a2228395a4c3297efb5d0ff417eccafd99614e1 stream_sha=3cb65cad26f0a517

## Reads

- (a) condition_met=false outcome=NOT_EVALUATED
- (b) condition_met=false outcome=NOT_EVALUATED
- (c) condition_met=false outcome=NOT_EVALUATED
- (d) condition_met=false outcome=NOT_EVALUATED
- (e) condition_met=true outcome=ARM_WALL_NOT_RUN
- (f) condition_met=false outcome=NOT_MET

## Correction record

- Attempt 1 preserved the inherited ROOT path failure and is void-as-executed on provenance.
- Attempt 2 preserved the capture-count failure after a valid probe; its 13 source positions are audited in capture-audit.json.
- Attempt 3 is pre-ruling evidence and is not averaged with the authorised corrected session.
- Corrected round 1 passed the observational digest gate and stopped on read (e); no attempt 4 ran.

## Provenance

- control_wheel_md5=637ff91e27b1ed966bec41335bd6e674
- candidate_wheel_md5=2c9dfd4e5611b5defd39e3d745d4c95d
- window_a_driver_md5=827fc065c4d507d7549af16a45b98846
- decode=FROZEN anchors=UNCHANGED vllm=UNTOUCHED pr=UNCHANGED
