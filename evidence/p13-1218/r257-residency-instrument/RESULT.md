# R257b candidate-state result

Status: COMPLETE. Recomputed evaluation: EVALUATED. Selftest: {'known_good': 'PASS', 'planted_bad': 'PASS', 'load_witness': 'PASS', 'leg_failure': 'PASS', 's3_counter': 'PASS', 'instrument_fix_failure': 'PASS', 'r257_rules': 'PASS'}. Cause: UNNAMED.
Session start=2026-12-23T13:59:36Z done=2026-12-23T14:03:08Z.

## Arm terminal

- R257-MAX: rc=0 median_ms=174.6012307703495 spread_ms=17.170246923342347 status=COMPLETE identity=MATCH error=None
- R257-DEFAULT: rc=0 median_ms=168.25118311680853 spread_ms=10.135321877896786 status=COMPLETE identity=MATCH error=None
- R257-BASELINE: rc=0 median_ms=128.25931189581752 spread_ms=23.76544405706227 status=COMPLETE identity=MATCH error=None

## Disjunctive reads

- a: {"condition_met": false, "first_level_ms": 121.8757, "invalid_arms": [], "max_median_ms": 174.6012307703495, "null_arms": [], "outcome": "RESIDENCY_NOT_PLATEAU_STEP"}
- b: {"condition_met": false, "expanded_band_ms": [124.5, 133.2], "invalid_arms": [], "max_median_ms": 174.6012307703495, "null_arms": [], "outcome": "PLATEAU_HAS_ANOTHER_CAUSE", "plateau_band_ms": [127.5, 130.2]}
- c: {"banked_graded_median_ms": 127.716699, "banked_graded_sem_ms": 0.067829, "baseline_control_pass": true, "baseline_median_ms": 128.25931189581752, "baseline_se_ms": 2.372135644692596, "combined_sem_ms": 2.3731051999568322, "condition_met": false, "delta_ms": 0.5426128958175127, "invalid_arms": [], "outcome": "NO_STATE_TERM_DETECTED"}

## Provenance

- Recomputed artifact: analysis-recomputed.json. Stored analysis: analysis.json.
- Rule amendment: CLOUDY_R257_RULES.
- Decode: FROZEN. Anchors: UNCHANGED. vLLM: UNTOUCHED. PR: UNCHANGED. No percentage is published from this round.

- Reconciliation: payload_files=43 manifest_lines=43 match=true
