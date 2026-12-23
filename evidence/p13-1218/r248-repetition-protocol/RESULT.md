# R248 repetition-protocol result

Status: GATE_FAIL. The authorised corrected round stopped at A1 on read (e); elapsed 7.696387828094885 s. No graded wall was produced and no attempt 4 was run.

## Attempts

- Attempt 1: GATE_FAIL after the inherited R245 ROOT path error; elapsed 4.901778663974255 s. Attempts 1 and 2 were banked and pushed at 3fbf6dc2bc8d9339e1ebd7efcfea860db8c23e7f.
- Attempt 2: GATE_FAIL at A1 after R248-DIGEST-COUNT expected=4 captured=13; elapsed 7.852268496993929 s.
- Attempt 3: pre-ruling GATE_FAIL on LOGITS_MOVE:A1; elapsed 7.695703480858356 s.
- Corrected round 1: A1 probe rc=0 and valid=True; digest gate passed; stopped on LOGITS_MOVE:A1; elapsed 7.696387828094885 s.
- No arm was re-run to improve a number. The remaining arms were not run.

## Corrected A1 evidence

- Arm: A1-control-window-A-phi4-mini; rc 0; start 2026-12-23T10:02:35Z; done 2026-12-23T10:02:40Z.
- Wheel md5: 637ff91e27b1ed966bec41335bd6e674; driver md5: 827fc065c4d507d7549af16a45b98846; algorithm ids: ["54c20100000000000000000000000000"].
- Measured median: 133.24469421058893 ms; spread: 12.741504004225135 ms; outlier count: 0.
- Graded wall: NOT_RUN because read (e) fired; per-repetition logits digest differs from db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4.
- Output-gate logits digest: db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4.

## Per-repetition records

- rep 0 cold=true region=A wall_ms=755.4883691482246 cache_peak=6272581632 effective_cap=6272581632 hits=0 inserts=125 evictions=0 resident_entries=125 non_cache_active_bytes=6535323656 logits_sha256=b4255eeb1a73bb51e499e4773a2228395a4c3297efb5d0ff417eccafd99614e1 stream_sha=3cb65cad26f0a517.
- rep 1 cold=false region=A wall_ms=133.24469421058893 cache_peak=6272581632 effective_cap=6272581632 hits=125 inserts=0 evictions=0 resident_entries=125 non_cache_active_bytes=6536126472 logits_sha256=b4255eeb1a73bb51e499e4773a2228395a4c3297efb5d0ff417eccafd99614e1 stream_sha=3cb65cad26f0a517.
- rep 2 cold=false region=A wall_ms=145.31799196265638 cache_peak=6272581632 effective_cap=6272581632 hits=125 inserts=0 evictions=0 resident_entries=125 non_cache_active_bytes=6536929288 logits_sha256=b4255eeb1a73bb51e499e4773a2228395a4c3297efb5d0ff417eccafd99614e1 stream_sha=3cb65cad26f0a517.
- rep 3 cold=false region=A wall_ms=132.57648795843124 cache_peak=6272581632 effective_cap=6272581632 hits=125 inserts=0 evictions=0 resident_entries=125 non_cache_active_bytes=6537732104 logits_sha256=b4255eeb1a73bb51e499e4773a2228395a4c3297efb5d0ff417eccafd99614e1 stream_sha=3cb65cad26f0a517.

## Reads

- (a) condition_met=false outcome=NOT_EVALUATED
- (b) condition_met=false outcome=NOT_EVALUATED
- (c) condition_met=false outcome=NOT_EVALUATED
- (d) condition_met=false outcome=NOT_EVALUATED
- (e) condition_met=true outcome=ARM_WALL_NOT_RUN
- (f) condition_met=false outcome=NOT_MET
- No percentage published.

## Provenance

- Control wheel md5: 637ff91e27b1ed966bec41335bd6e674.
- Candidate wheel md5: 2c9dfd4e5611b5defd39e3d745d4c95d.
- Window A driver md5: 827fc065c4d507d7549af16a45b98846.
- Decode: FROZEN. Anchors: UNCHANGED. vLLM: UNTOUCHED. PR: UNCHANGED.
