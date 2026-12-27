# R255c candidate-state result

Status: COMPLETE. Recomputed evaluation: EVALUATED. Selftest: {'known_good': 'PASS', 'planted_bad': 'PASS', 'per_arm_exclusion': 'PASS', 'leg_failure': 'PASS', 's3_counter': 'PASS', 'reference_absent': 'PASS', 'ruling_4374': 'PASS'}. Cause: UNNAMED.
Session start=2026-12-23T13:44:59Z done=2026-12-23T13:50:36Z.

## Arm terminal

- S3b-1: rc=0 median_ms=128.84858204051852 spread_ms=16.95988397113979 status=NULL identity=MATCH error=R255C_S3_COUNTER_GATE
- S3b-2: rc=0 median_ms=127.26130499504507 spread_ms=15.894181095063686 status=NULL identity=MATCH error=R255C_S3_COUNTER_GATE
- S3b-3: rc=0 median_ms=127.18712515197694 spread_ms=14.630660181865096 status=NULL identity=MATCH error=R255C_S3_COUNTER_GATE
- S3b-4: rc=0 median_ms=128.98006802424788 spread_ms=12.114368146285415 status=NULL identity=MATCH error=R255C_S3_COUNTER_GATE
- S5-ON: rc=0 median_ms=127.8988120611757 spread_ms=13.80642014555633 status=COMPLETE identity=MATCH error=None
- S5-OFF: rc=0 median_ms=129.56202891655266 spread_ms=12.35669618472457 status=COMPLETE identity=MATCH error=None
- S6-TAIL: rc=0 median_ms=91.267 spread_ms=0.6440000000000055 status=COMPLETE identity=NOT_APPLICABLE_REFERENCE error=None

## Disjunctive reads

- a: {"condition_met": false, "differences_ms": [], "first_level_ms": 121.8757, "invalid_arms": [], "null_arms": ["S3b-1", "S3b-2", "S3b-3", "S3b-4"], "outcome": "ARMS_EXCLUDED", "s3b_medians_ms": []}
- b: {"condition_met": false, "expanded_band_ms": [125.0, 133.0], "invalid_arms": [], "null_arms": ["S3b-1", "S3b-2", "S3b-3", "S3b-4"], "outcome": "ARMS_EXCLUDED", "plateau_band_ms": [128.0, 130.0], "s3b_medians_ms": []}
- c: {"amendment": "RULING-4374", "condition_met": true, "knob_family_status": "OPEN_INSTRUMENT_FIX_REQUIRED", "null_arms": ["S3b-1", "S3b-2", "S3b-3", "S3b-4"], "outcome": "INSTRUMENT_STRIPS_KNOB", "residency_question_status": "OPEN"}
- d: {"condition_met": false, "environment_question_closed": true, "invalid_arms": [], "off_se_ms": 1.4183572496551815, "on_se_ms": 1.405927025299235, "outcome": "ENVIRONMENT_QUESTION_CLOSED", "redirect_delta_ms": 1.6632168553769588, "redirect_relative_difference": 0.012837224527011621}
- e: {"absolute_percentages": "NOT_PUBLISHED", "anchor_face_ms": 101.778522, "condition_met": false, "invalid_arms": [], "outcome": "CONTEXT_ONLY", "reference_deviations_fraction": {"S6-TAIL": 0.10327839109316207}}

## Provenance

- Recomputed artifact: analysis-recomputed.json. Stored analysis: analysis.json.
- Analysis amendment: RULING-4374.
- Decode: FROZEN. Anchors: UNCHANGED. vLLM: UNTOUCHED. PR: UNCHANGED. No percentage is published from this round.

